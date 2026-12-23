const std = @import("std");
pub const qm31_norm_batch = @import("qm31_norm_batch.zig");
const builtin = @import("builtin");

pub const m31 = @import("m31.zig");
pub const cm31 = @import("cm31.zig");
pub const om31 = @import("om31.zig");
pub const packed_om31 = @import("packed_om31.zig");
pub const qm31 = @import("qm31.zig");
pub const qm31_pointwise = @import("qm31_pointwise.zig");
pub const packed_qm31 = @import("packed_qm31.zig");
/// Four-row AoS-transposing CM31/QM31 kernels (shared with batch inversion).
pub const packed_extensions = @import("packed_extensions.zig");

/// The Stark (felt252) field prime, P = 2^251 + 17 * 2^192 + 1: the one
/// definition the Cairo frontend's felt252 arithmetic and the circuit
/// recursion wire package's felt encoding share.
pub const stark_prime: u256 = (@as(u256, 1) << 251) + (@as(u256, 17) << 192) + 1;

/// Inverts all elements in `column` using Montgomery's trick.
///
/// Preconditions:
/// - `dst.len >= column.len`
/// - all elements in `column` are non-zero.
///
/// Failure modes:
/// - Returns an error if any element inversion fails.
pub fn batchInverseInPlace(comptime F: type, column: []const F, dst: []F) !void {
    std.debug.assert(dst.len >= column.len);
    const n = column.len;

    if (comptime (F == cm31.CM31 or F == qm31.QM31) and builtin.zig_backend != .stage2_c) {
        if (comptime builtin.cpu.arch == .x86_64 and m31.PACK_WIDTH >= 8) {
            if (n >= 4 * m31.PACK_WIDTH and n % m31.PACK_WIDTH == 0) return inverseNormLanes(F, column, dst);
        }
        if (comptime builtin.cpu.arch == .aarch64) {
            inline for (.{ 32, 16, 8 }) |width| {
                if (n >= width and n % width == 0) return batchInversePacked(F, column, dst, width);
            }
        }
    }
    if (n > 8 and (n & 7) == 0) return batchInverseStriped(F, column, dst, 8);
    if (n > 4 and (n & 3) == 0) return batchInverseStriped(F, column, dst, 4);
    return batchInverseClassic(F, column, dst);
}

fn batchInverseStriped(
    comptime F: type,
    column: []const F,
    dst: []F,
    comptime width: usize,
) !void {
    const n = column.len;
    std.debug.assert(n > width and (n & (width - 1)) == 0);
    var cum_prod: [width]F = undefined;
    for (&cum_prod) |*v| v.* = F.one();

    var i: usize = 0;
    while (i < n) : (i += 1) {
        const lane = i & (width - 1);
        cum_prod[lane] = cum_prod[lane].mul(column[i]);
        dst[i] = cum_prod[lane];
    }

    var tail_inverses: [width]F = undefined;
    try batchInverseClassic(F, dst[n - width .. n], tail_inverses[0..]);

    i = n;
    while (i > width) {
        i -= 1;
        const lane = i & (width - 1);
        dst[i] = dst[i - width].mul(tail_inverses[lane]);
        tail_inverses[lane] = tail_inverses[lane].mul(column[i]);
    }

    @memcpy(dst[0..width], tail_inverses[0..]);
}

const C = packed_qm31.PackedCM31;
const Q = packed_qm31.PackedQM31;
const width_native = m31.PACK_WIDTH;

inline fn complexLanes(column: []const cm31.CM31) C {
    var result: C = undefined;
    inline for (0..width_native) |lane| {
        result.a[lane] = column[lane].a.v;
        result.b[lane] = column[lane].b.v;
    }
    return result;
}

inline fn complexSquare(x: C) C {
    const ab = m31.mulPacked(x.a, x.b);
    return .{ .a = m31.mulPacked(m31.addPacked(x.a, x.b), m31.subPacked(x.a, x.b)), .b = m31.addPacked(ab, ab) };
}

/// Descend to M31 before the serial prefix dependency. Each destination tile
/// holds its exclusive prefix and norm; a quartic tile also holds d=a²-Rb².
/// All input coordinates stay live until the reverse sweep. The one checked
/// inversion of the lane products rejects a zero anywhere in the batch.
fn inverseNormLanes(comptime F: type, column: []const F, dst: []F) !void {
    @setEvalBranchQuota(16000);
    const quartic = F == qm31.QM31;
    const w = width_native;
    const words: [*]m31.M31 = @ptrCast(dst.ptr);
    const stride = if (quartic) 4 else 2;
    comptime std.debug.assert(@sizeOf(F) == stride * @sizeOf(m31.M31));
    var prefix: m31.PackedM31 = @splat(1);
    var i: usize = 0;
    while (i < column.len) : (i += w) {
        const tile = words + stride * i;
        const d = if (quartic) blk: {
            const x = Q.fromLanes(column[i..][0..w].*);
            const d = complexSquare(x.c0).sub(complexSquare(x.c1).mulByR());
            m31.storePacked(tile + 2 * w, d.a);
            m31.storePacked(tile + 3 * w, d.b);
            break :blk d;
        } else complexLanes(column[i..]);
        const norm = m31.addPacked(m31.mulPacked(d.a, d.a), m31.mulPacked(d.b, d.b));
        m31.storePacked(tile, prefix);
        m31.storePacked(tile + w, norm);
        prefix = m31.mulPacked(prefix, norm);
    }
    var products: [w]m31.M31 = undefined;
    var reciprocals: [w]m31.M31 = undefined;
    m31.storePacked(&products, prefix);
    try batchInverseClassic(m31.M31, &products, &reciprocals);
    var inverse = m31.loadPacked(&reciprocals);
    while (i != 0) {
        i -= w;
        const tile = words + stride * i;
        const factor = m31.mulPacked(inverse, m31.loadPacked(tile));
        inverse = m31.mulPacked(inverse, m31.loadPacked(tile + w));
        const d = if (quartic) C{ .a = m31.loadPacked(tile + 2 * w), .b = m31.loadPacked(tile + 3 * w) } else complexLanes(column[i..]);
        const r = C{ .a = m31.mulPacked(factor, d.a), .b = m31.mulPacked(factor, m31.subPacked(@splat(0), d.b)) };
        if (quartic) {
            const x = Q.fromLanes(column[i..][0..w].*);
            const result = Q{ .c0 = x.c0.mul(r), .c1 = Q.zero().c1.sub(x.c1.mul(r)) };
            inline for (0..w) |lane| dst[i + lane] = result.lane(lane);
        } else {
            inline for (0..w) |lane| dst[i + lane] = F.fromU32Unchecked(r.a[lane], r.b[lane]);
        }
    }
}

/// Interleave independent four-lane AdvSIMD chains, capped at 32 elements
/// to bound register pressure. CM31 and QM31 use the same schedule.
fn batchInversePacked(comptime F: type, column: []const F, dst: []F, comptime width: usize) !void {
    @setEvalBranchQuota(16000);
    const complex = F == cm31.CM31;
    const load = if (complex) packed_extensions.loadPackedCM31x4 else packed_extensions.loadPackedQM31x4;
    const store = if (complex) packed_extensions.storePackedCM31x4 else packed_extensions.storePackedQM31x4;
    const mul = if (complex) packed_extensions.mulPackedCM31x4 else packed_extensions.mulPackedQM31x4;
    const groups = width / 4;
    const Pack = if (complex) packed_extensions.PackedCM31x4 else packed_extensions.PackedQM31x4;
    var cumulative: [groups]Pack = undefined;
    inline for (0..groups) |g| {
        cumulative[g] = load(column.ptr + 4 * g);
        store(dst.ptr + 4 * g, cumulative[g]);
    }
    var base: usize = width;
    while (base < column.len) : (base += width) {
        inline for (0..groups) |g| {
            cumulative[g] = mul(cumulative[g], load(column.ptr + base + 4 * g));
            store(dst.ptr + base + 4 * g, cumulative[g]);
        }
    }
    var tail: [width]F = undefined;
    try batchInverseClassic(F, dst[column.len - width .. column.len], &tail);
    var inverse: [groups]Pack = undefined;
    inline for (0..groups) |g| inverse[g] = load((&tail).ptr + 4 * g);
    while (base > width) {
        base -= width;
        inline for (0..groups) |g| {
            const out = dst.ptr + base + 4 * g;
            store(out, mul(load(out - width), inverse[g]));
        }
        inline for (0..groups) |g| inverse[g] = mul(inverse[g], load(column.ptr + base + 4 * g));
    }
    inline for (0..groups) |g| store(dst.ptr + 4 * g, inverse[g]);
}

pub fn batchInverse(comptime F: type, allocator: std.mem.Allocator, column: []const F) ![]F {
    const out = try allocator.alloc(F, column.len);
    errdefer allocator.free(out);
    try batchInverseInPlace(F, column, out);
    return out;
}

pub fn batchInverseChunked(
    comptime F: type,
    column: []const F,
    dst: []F,
    chunk_size: usize,
) !void {
    std.debug.assert(chunk_size > 0);
    std.debug.assert(dst.len >= column.len);

    var start: usize = 0;
    while (start < column.len) : (start += chunk_size) {
        const end = @min(start + chunk_size, column.len);
        try batchInverseInPlace(F, column[start..end], dst[start..end]);
    }
}

fn batchInverseClassic(comptime F: type, column: []const F, dst: []F) !void {
    std.debug.assert(dst.len >= column.len);
    const n = column.len;
    if (n == 0) return;

    dst[0] = column[0];
    var i: usize = 1;
    while (i < n) : (i += 1) {
        dst[i] = dst[i - 1].mul(column[i]);
    }

    var curr_inverse = try dst[n - 1].inv();
    i = n;
    while (i > 1) {
        i -= 1;
        dst[i] = dst[i - 1].mul(curr_inverse);
        curr_inverse = curr_inverse.mul(column[i]);
    }
    dst[0] = curr_inverse;
}

fn randNonZeroM31(rng: std.Random) m31.M31 {
    while (true) {
        const x = rng.int(u32) & m31.Modulus;
        if (x != m31.Modulus and x != 0) return m31.M31.fromCanonical(x);
    }
}

fn randNonZeroQM31(rng: std.Random) qm31.QM31 {
    while (true) {
        const value = qm31.QM31.fromU32Unchecked(
            rng.intRangeLessThan(u32, 0, m31.Modulus),
            rng.intRangeLessThan(u32, 0, m31.Modulus),
            rng.intRangeLessThan(u32, 0, m31.Modulus),
            rng.intRangeLessThan(u32, 0, m31.Modulus),
        );
        if (!value.isZero()) return value;
    }
}

test "fields: batch inverse matches scalar inverse (m31)" {
    var prng = std.Random.DefaultPrng.init(0x91f1_7244_6800_5c3a);
    const rng = prng.random();

    var elements: [16]m31.M31 = undefined;
    for (&elements) |*e| e.* = randNonZeroM31(rng);

    const actual = try batchInverse(m31.M31, std.testing.allocator, elements[0..]);
    defer std.testing.allocator.free(actual);

    for (elements, 0..) |e, i| {
        try std.testing.expect(actual[i].eql(try e.inv()));
    }
}

test "fields: batch inverse chunked matches batch inverse (m31)" {
    var prng = std.Random.DefaultPrng.init(0x32c8_4457_f1ab_9920);
    const rng = prng.random();

    var elements: [16]m31.M31 = undefined;
    for (&elements) |*e| e.* = randNonZeroM31(rng);

    const expected = try batchInverse(m31.M31, std.testing.allocator, elements[0..]);
    defer std.testing.allocator.free(expected);

    var actual: [16]m31.M31 = undefined;
    try batchInverseChunked(m31.M31, elements[0..], actual[0..], 4);

    for (expected, 0..) |e, i| {
        try std.testing.expect(actual[i].eql(e));
    }
}

test "fields: packed QM31 batch inverse matches scalar inverse" {
    var prng = std.Random.DefaultPrng.init(0xa44f_977e_7f3d_d21c);
    const rng = prng.random();

    var elements: [64]qm31.QM31 = undefined;
    for (&elements) |*element| element.* = randNonZeroQM31(rng);

    var actual: [64]qm31.QM31 = undefined;
    try batchInverseInPlace(qm31.QM31, &elements, &actual);
    for (elements, actual) |element, inverse| {
        try std.testing.expect(inverse.eql(try element.inv()));
    }
}

test "fields: packed QM31 coordinate load/store preserves each element" {
    const elements = [_]qm31.QM31{
        qm31.QM31.fromU32Unchecked(1, 2, 3, 4),
        qm31.QM31.fromU32Unchecked(5, 6, 7, 8),
        qm31.QM31.fromU32Unchecked(9, 10, 11, 12),
        qm31.QM31.fromU32Unchecked(13, 14, 15, 16),
    };
    var actual: [4]qm31.QM31 = undefined;
    packed_extensions.storePackedQM31x4(&actual, packed_extensions.loadPackedQM31x4(&elements));
    for (elements, actual) |expected, value| try std.testing.expect(value.eql(expected));
}

test "fields: packed QM31 batch inverse covers all widths and memory-sized chunks" {
    var prng = std.Random.DefaultPrng.init(0x8972_d742_682b_4d30);
    const rng = prng.random();
    // Exercise dispatch widths 8/16/32 and the actual sorted36 chunk length.
    for ([_]usize{ 8, 16, 24, 32, 64, 256, 1056, 8448 }) |count| {
        const elements = try std.testing.allocator.alloc(qm31.QM31, count);
        defer std.testing.allocator.free(elements);
        for (elements) |*element| element.* = randNonZeroQM31(rng);
        const actual = try batchInverse(qm31.QM31, std.testing.allocator, elements);
        defer std.testing.allocator.free(actual);
        for (elements, actual) |element, inverse| {
            try std.testing.expect(element.mul(inverse).eql(qm31.QM31.one()));
            try std.testing.expect(inverse.eql(try element.inv()));
        }
    }
}

test "fields: packed QM31 inverse weights match coordinate arithmetic" {
    const row_terms = 33;
    const count = 256 * row_terms;
    var prng = std.Random.DefaultPrng.init(0xc378_d352_b761_0428);
    const rng = prng.random();
    const elements = try std.testing.allocator.alloc(qm31.QM31, count);
    defer std.testing.allocator.free(elements);
    const weights = try std.testing.allocator.alloc(qm31.QM31, count);
    defer std.testing.allocator.free(weights);
    for (elements, weights) |*element, *weight| {
        element.* = randNonZeroQM31(rng);
        weight.* = qm31.QM31.fromBase(m31.M31.fromCanonical(([_]u32{ 0, 1, 2, m31.Modulus - 1 })[rng.uintLessThan(usize, 4)]));
    }
    const inverses = try batchInverse(qm31.QM31, std.testing.allocator, elements);
    defer std.testing.allocator.free(inverses);
    for (0..256) |row| {
        const offset = row * row_terms;
        var actual: [row_terms]qm31.QM31 = undefined;
        for (&actual, 0..) |*value, i| value.* = inverses[offset + i].mul(weights[offset + i]);
        for (actual, 0..) |value, i| {
            const scalar = weights[offset + i].c0.a;
            for (value.toM31Array(), inverses[offset + i].toM31Array()) |coordinate, input|
                try std.testing.expect(coordinate.eql(input.mul(scalar)));
        }
    }
}

test "fields: native norm stripes preserve offset inputs, tails and zero errors" {
    var prng = std.Random.DefaultPrng.init(11667);
    const rng = prng.random();
    inline for (.{ cm31.CM31, qm31.QM31 }) |F| {
        const n = 7 * width_native;
        var storage: [n + 1]F = undefined;
        const input = storage[1..];
        var out = [_]F{F.one()} ** (n + 1);
        for (input) |*x| x.* = if (F == cm31.CM31) cm31.CM31.fromM31(randNonZeroM31(rng), randNonZeroM31(rng)) else randNonZeroQM31(rng);
        const saved = input.*;
        try inverseNormLanes(F, input, &out);
        try std.testing.expectEqualSlices(F, &saved, input);
        for (input, out[0..n]) |x, inv| try std.testing.expect(inv.eql(try x.inv()));
        try std.testing.expect(out[n].eql(F.one()));
        for ([_]usize{ 0, n / 2, n - 1 }) |bad| {
            input[bad] = F.zero();
            try std.testing.expectError(error.DivisionByZero, batchInverseInPlace(F, input, &out));
            input[bad] = saved[bad];
        }
    }
}
