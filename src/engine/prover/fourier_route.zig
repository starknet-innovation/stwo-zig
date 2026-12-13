//! Finite routed binary Fourier template, §§4–5.4, m=3, L=q=D=2.
//! Each label has eight shifts and eight address bits. This is a
//! correctness and call-count experiment, not a sublinear-exponent claim.
const std = @import("std");
const F = @import("stwo_core").fields.m31.M31;
const Row = [256]F;
const Batch = [4][8]Row;
const half = F.fromCanonical(1 << 30);
const norm = F.fromCanonical(1 << 23);
fn sign(x: F, k: usize) F {
    return if (@popCount(k) % 2 == 1) x.neg() else x;
}

const Calls = struct {
    axes: usize = 0,
    fn axis(self: *Calls, row: *Row, d: usize) void {
        self.axes += 1;
        for (0..256) |i| {
            if (i & d != 0) continue;
            const a = row[i];
            row[i] = a.add(row[i + d]);
            row[i + d] = a.sub(row[i + d]);
        }
    }
    fn spectral(self: *Calls, row: *Row) void {
        for (0..8) |i| self.axis(row, @as(usize, 1) << @intCast(i));
    }
    // Q on a pair is a chirp, two binary transforms, a swap and a chirp.
    fn query(self: *Calls, row: *Row, j: usize) void {
        const x = @as(usize, 1) << @intCast(j);
        const y = x << 4;
        for (0..256) |i| if (i & (x | y) == x | y) {
            row[i] = row[i].neg();
        };
        self.axis(row, x);
        self.axis(row, y);
        for (0..256) |i| {
            if (i & (x | y) == x) std.mem.swap(F, &row[i], &row[i ^ x ^ y]);
            if (i & (x | y) == x | y) row[i] = row[i].neg();
        }
        for (row) |*v| v.* = v.mul(half);
    }
};
fn swapPair(k: usize, j: usize) usize {
    const d = @as(usize, 1) << @intCast(j);
    const bit = if ((k & d != 0) != (k & 8 != 0)) d | 8 else 0;
    const high = if ((k & (d << 4) != 0) != (k & 128 != 0)) (d | 8) << 4 else 0;
    return k ^ bit ^ high;
}
fn weight(beta: usize, j: usize) usize {
    return 1 ^ beta ^ ((beta >> @intCast(j)) & 1);
}

// Gamma=1-distance mod 2 has rank two. Even and odd labels have
// opposite distinguished axes. Each charged rectangle fixes one bit,
// hence contains two labels of opposite parity and has weight 1/2.
// The negative off-diagonal rectangles share their auxiliary endpoints.
fn pencil(c: *Calls, x: *Batch) void {
    const source = x.*;
    x.* = std.mem.zeroes(Batch);
    for (0..8) |beta| {
        var first: [4]Row = undefined;
        var last = std.mem.zeroes([4]Row);
        for (0..4) |v| {
            first[v] = source[v][beta];
            c.query(&first[v], 3);
        }
        for (0..4) |v| for ([_]usize{ 1, 2 }) |bit| {
            const w = v ^ bit;
            if (w < v) continue;
            for (0..3) |j| {
                var tmp: Row = undefined;
                for (&tmp, 0..) |*val, k| val.* = source[v][beta][k].add(source[w][beta][swapPair(k, j)]);
                c.query(&tmp, j);
                c.query(&tmp, 3);
                for (0..256) |k| {
                    const l = swapPair(k, j);
                    const z = sign(tmp[k].mul(half), weight(beta, j));
                    x[v][beta][k] = x[v][beta][k].add(z);
                    x[w][beta][l] = x[w][beta][l].add(z);
                    last[v][k] = last[v][k].sub(sign(first[w][l].mul(half), weight(beta, j)));
                    last[w][l] = last[w][l].sub(sign(first[v][k].mul(half), weight(beta, j)));
                }
            }
        };
        for (0..4) |v| {
            c.query(&last[v], 3);
            for (&x[v][beta], last[v]) |*val, z| val.* = val.add(z);
        }
    }
}

fn checks(c: *Calls, x: *const [8]Row) [2]Row {
    var h = std.mem.zeroes([2]Row);
    for (x, 0..) |*r, i| for (r, 0..) |v, k| {
        h[0][k] = h[0][k].add(v);
        h[1][k] = h[1][k].add(v.mul(F.fromCanonical(@intCast(i))));
    };
    for (&h) |*row| c.spectral(row);
    return h;
}
fn repair(c: *Calls, x: *Batch) !void {
    const source = x.*;
    pencil(c, x);
    const px = x.*;
    pencil(c, x);
    pencil(c, x);
    var lift: Batch = undefined;
    for (0..4) |label| {
        const h = checks(c, &source[label]);
        const hp = checks(c, &px[label]);
        var a: [2]Row = undefined;
        var za: [2]Row = undefined;
        for (0..256) |k| {
            const bits = k & (k >> 4);
            const i = (bits & 7) ^ (if (bits & 8 != 0) @as(usize, 7) else 0);
            const u = F.fromCanonical(@intCast(i));
            const v = F.fromCanonical(@intCast(7 - i));
            const inv = try v.sub(u).inv();
            const s = hp[0][k].sub(sign(h[0][k], i));
            const t = hp[1][k].sub(sign(h[1][k], i));
            const left = sign(v.mul(s).sub(t).mul(inv).mul(half), i);
            const right = sign(t.sub(u.mul(s)).mul(inv).mul(half), i);
            a[1][k] = right.sub(left).mul(inv);
            a[0][k] = left.sub(u.mul(a[1][k]));
            for (0..2) |r| za[r][k] = sign(a[r][k], i);
        }
        for (&a, &za) |*ar, *zr| {
            c.spectral(ar);
            c.spectral(zr);
        }
        for (&x[label], 0..) |*row, j| {
            const node = F.fromCanonical(@intCast(j));
            for (row, 0..) |*val, k| {
                lift[label][j][k] = a[0][k].add(node.mul(a[1][k])).mul(norm);
                const fz = za[0][k].add(node.mul(za[1][k])).mul(norm);
                const p = px[label][j][k];
                val.* = p.sub(val.sub(p).mul(half)).add(fz);
            }
        }
    }
    pencil(c, &lift);
    for (x, &lift) |*label, *l| for (label, l) |*row, *r| for (row, r) |*v, w| {
        v.* = v.sub(w);
    };
}

// Apply the two diagonal signs, half exchange and factor 16 from §5.1.
fn transform(c: *Calls, x: *Batch) !void {
    for (x) |*label| for (label) |*row| for (row, 0..) |*v, k| {
        v.* = sign(v.*, k & (k >> 4));
    };
    try repair(c, x);
    for (x) |*label| for (label) |*row| {
        const src = row.*;
        for (row, 0..) |*v, k| v.* = sign(src[(k >> 4) | ((k & 15) << 4)].mul(F.fromCanonical(16)), k & (k >> 4));
    };
}
test "routed Fourier rows are independent, exact and fail the strict saving test" {
    var x: Batch = undefined;
    var oracle = Calls{};
    for (&x, 0..) |*label, v| for (label, 0..) |*row, b| {
        var prng = std.Random.DefaultPrng.init(8 * v + b);
        for (row) |*z| z.* = F.fromU64(prng.random().int(u32));
    };
    var expected = x;
    for (&expected) |*label| for (label) |*row| oracle.spectral(row);
    var c = Calls{};
    try transform(&c, &x);
    try std.testing.expectEqualDeep(expected, x);
    try std.testing.expectEqual(@as(usize, 2304), c.axes);
    try std.testing.expect(c.axes > oracle.axes);
}

// Tile a single binary transform using five spectator bits to supply
// the 32 independent rows. Recurse on the remaining high bits. The
// width stays fixed so this version still takes Θ(N log N) work.
fn recurse(values: []F, stride: usize, n: usize) !void {
    if (n < 8192) {
        var d: usize = 1;
        while (d < n) : (d *= 2) {
            for (0..n) |j| {
                if (j & d != 0) continue;
                const a = values[stride * j];
                const b = values[stride * (j + d)];
                values[stride * j] = a.add(b);
                values[stride * (j + d)] = a.sub(b);
            }
        }
        return;
    }
    var batch: Batch = undefined;
    var c = Calls{};
    var base: usize = 0;
    while (base < n) : (base += 8192) {
        for (&batch, 0..) |*label, v| for (label, 0..) |*row, b| {
            for (row, 0..) |*x, i| x.* = values[stride * (base + (8 * v + b) * 256 + i)];
        };
        try transform(&c, &batch);
        for (&batch, 0..) |*label, v| for (label, 0..) |*row, b| {
            for (row, 0..) |x, i| values[stride * (base + (8 * v + b) * 256 + i)] = x;
        };
    }
    for (0..256) |j| try recurse(values[j * stride ..], stride * 256, n / 256);
}

test "packed spectator digits and recursion preserve the Walsh character table" {
    const n = 1 << 13;
    var values: [n]F = undefined;
    var rng = std.Random.DefaultPrng.init(31);
    for (&values) |*x| x.* = F.fromU64(rng.random().int(u32));
    const src = values;
    try recurse(&values, 1, n);
    for ([_]usize{ 0, 1, 33, 255, 256, 1025, 4097, 8191 }) |k| {
        var sum = F.zero();
        for (src, 0..) |v, i| sum = sum.add(sign(v, i & k));
        try std.testing.expectEqual(sum, values[k]);
    }
    try recurse(&values, 1, n);
    for (src, values) |x, y| try std.testing.expectEqual(x.mul(F.fromCanonical(n)), y);
}

// The prescribed binary §4.1 window [floor(m/2-B),ceil(m/2+B)]
// covers every weight until m=63. This bound is specific to that
// choice of window. The three-query example uses a narrower one.
test "first odd query count with nontrivial paper window" {
    var m: u64 = 3;
    while (m <= 63) : (m += 2) {
        const r = std.math.log2_int_ceil(u64, 2 * m);
        var b: u64 = 0;
        while (b * b < 2 * m * @as(u64, r)) b += 1;
        if (m >= 2 * b + 2) break;
    }
    try std.testing.expectEqual(@as(u64, 63), m);
}

test "two routed levels match all 2^21 Walsh outputs" {
    const n = 1 << 21;
    const a = std.testing.allocator;
    const x = try a.alloc(F, n);
    defer a.free(x);
    var rng = std.Random.DefaultPrng.init(0xaffe);
    for (x) |*v| v.* = F.fromU64(rng.random().int(u32));
    const expected = try a.dupe(F, x);
    defer a.free(expected);
    var step: usize = n / 2;
    while (step > 0) : (step /= 2) {
        var i: usize = 0;
        while (i < n) : (i += step * 2) {
            for (i..i + step) |j| {
                const u = expected[j];
                const v = expected[j + step];
                expected[j] = u.add(v);
                expected[j + step] = u.sub(v);
            }
        }
    }
    try recurse(x, 1, n);
    try std.testing.expectEqualSlices(F, expected, x);
}
