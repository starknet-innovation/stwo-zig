//! Native witness metadata only. AIR/domain/OODS equations still consume the
//! committed polynomial columns. The two planes encode each sliced bit a+8b.
const std = @import("std");
const builtin = @import("builtin");
const T = @import("trace.zig");
const core = @import("stwo_core");
const M = core.fields.m31.M31;
const L = @import("layout.zig");
const Native = pre.keccakf_witness.Row;
pub const PackedRow = struct {
    state_a: [25]u64 = @splat(0),
    state_b: [25]u64 = @splat(0),
    parity_a: [5]u64 = @splat(0),
    parity_b: [5]u64 = @splat(0),
    id: u32 = 0,
    flags: u8 = 0,
    pub fn fromNative(row: *const Native, id: u32) PackedRow {
        var out = PackedRow{ .id = id, .flags = row.in_use_a | (row.in_use_b << 1) };
        inline for (.{ &row.state, &row.parity }, .{ &out.state_a, &out.parity_a }, .{ &out.state_b, &out.parity_b }) |cells, a, b| {
            for (cells, 0..) |v, i| {
                const bit: u6 = @intCast(i % 64);
                a[i / 64] |= @as(u64, v & 1) << bit;
                b[i / 64] |= @as(u64, (v >> 3) & 1) << bit;
            }
        }
        return out;
    }
    pub inline fn stateCell(self: *const PackedRow, i: usize) M {
        const bit: u6 = @intCast(i % 64);
        return M.fromCanonical(@intCast(((self.state_a[i / 64] >> bit) & 1) | (((self.state_b[i / 64] >> bit) & 1) << 3)));
    }
    pub inline fn parityCell(self: *const PackedRow, i: usize) M {
        const bit: u6 = @intCast(i % 64);
        return M.fromCanonical(@intCast(((self.parity_a[i / 64] >> bit) & 1) | (((self.parity_b[i / 64] >> bit) & 1) << 3)));
    }
    fn validate(self: *const PackedRow) !void {
        if (self.id >= core.fields.m31.Modulus or self.flags > 3) return error.InvalidKeccakMetadata;
    }
    pub fn expand(self: *const PackedRow) ![L.MAIN]M {
        try self.validate();
        var row: [L.MAIN]M = undefined;
        for (row[0..L.STATE], 0..) |*v, i| v.* = self.stateCell(i);
        for (row[L.STATE..L.ACTIVE_A], 0..) |*v, i| v.* = self.parityCell(i);
        row[L.ACTIVE_A] = M.fromCanonical(self.flags & 1);
        row[L.ACTIVE_B] = M.fromCanonical((self.flags >> 1) & 1);
        row[L.BASE_ID] = M.fromCanonical(self.id);
        return row;
    }
};

const pre = @import("stwo_riscv_precompiles").air;
const tables = pre.keccakf_tables;
const A = pre.keccakf_authority;
const E = @import("equations.zig");

/// Local row numbers, without the dictionary's xor5 offset. The largest
/// compact index is 13 bits, the largest throughput index is 21 bits.
pub fn Indices(comptime throughput: bool) type {
    const policy = if (throughput) E.BatchPolicy.throughput_v1 else E.BatchPolicy.triple_v2;
    const Key = if (throughput) u32 else u16;
    return struct {
        chi: [policy.chiLookups()]Key,
        xor5: [policy.xor5Lookups()]Key,

        pub fn fill(self: *@This(), trace: *const T.Trace, logical: usize, selectors: *const [24]M) !void {
            // metadataRow performs validation. Preserve its errors and padded
            // successor semantics, and leave arbitrary selectors to the AIR.
            if (builtin.cpu.arch.endian() == .little and logical + 1 < trace.metadata.len) {
                const cur = &trace.metadata[logical];
                const next = &trace.metadata[logical + 1];
                try cur.validate();
                try next.validate();
                if (oneRound(selectors)) |round| return fillPacked(throughput, cur, next, round, self);
            }
            return self.scalar(trace, logical, selectors);
        }

        pub fn scalar(self: *@This(), trace: *const T.Trace, logical: usize, selectors: *const [24]M) !void {
            const main = try trace.metadataRow(logical);
            const next = try trace.metadataRow(logical + 1);
            const state = main[0..L.STATE];
            const parity = main[L.STATE..L.ACTIVE_A];
            const schema = if (throughput) pre.keccakf_throughput_tables else tables;
            for (&self.chi, 0..) |*index, i| {
                const tuple = if (throughput) E.throughputTupleFor(M, state, parity, next[0..L.STATE], selectors, i) else pre.keccakf_lookup_tuples.chi(M, state, parity, next[0..L.STATE], selectors, i);
                index.* = @intCast(try schema.index(.chi, &tuple));
            }
            for (&self.xor5, 0..) |*index, i| {
                const tuple = if (throughput) E.throughputTupleFor(M, state, parity, next[0..L.STATE], selectors, policy.chiLookups() + i) else pre.keccakf_lookup_tuples.xor5(M, state, parity, i);
                index.* = @intCast(try schema.index(.xor5, &tuple));
            }
        }
    };
}

comptime {
    const g = A.geometry;
    if (g.slot_base != 8 or g.chi_digit_radix != 16 or g.xor5_radix != 36 or g.xor5_batch != 3 or
        g.chi_row_width != 5 or A.lane_bits != 64 or A.round_count != 24)
        @compileError("Keccak packed lookup layout changed");
}

const V = @Vector(64, u8);
fn bits(x: u64) V {
    return @select(u8, @as(@Vector(64, bool), @bitCast(x)), @as(V, @splat(1)), @as(V, @splat(0)));
}

// Generate the expected outputs and verify the inverse encoding against
// every canonical table entry. No allocation or table generation at runtime.
fn rowOutputs(comptime kind: tables.Kind) [tables.size(kind)]u8 {
    @setEvalBranchQuota(14_000_000);
    var outputs: [tables.size(kind)]u8 = undefined;
    for (&outputs, 0..) |*expected, i| {
        const t = tables.tupleAt(kind, i) catch unreachable;
        if ((tables.index(kind, &t) catch unreachable) != i) @compileError("Keccak table encoding changed");
        expected.* = @intCast(t[if (kind == .chi) 4 else 5].v);
    }
    return outputs;
}
const chiOutput = rowOutputs(.chi);
const parityOutput = rowOutputs(.xor5);
fn oneRound(selectors: *const [24]M) ?usize {
    var which: ?usize = null;
    for (selectors, 0..) |s, i| {
        if (s.isZero()) continue;
        if (!s.isOne() or which != null) return null;
        which = i;
    }
    return which;
}
fn theta(state: *const [25]u64, parity: *const [5]u64, x: usize, y: usize) V {
    const r = A.rho_offsets[x][y];
    return bits(std.math.rotl(u64, state[A.laneIndex(x, y)], r)) + bits(std.math.rotl(u64, parity[(x + 4) % 5], r)) + bits(std.math.rotl(u64, parity[(x + 1) % 5], r +% 1));
}

fn fillPacked(comptime throughput: bool, cur: *const PackedRow, next: *const PackedRow, round: usize, result: *Indices(throughput)) !void {
    // A theta sum is in 0..3 in each plane. Its table digit is a + 4*b.
    // Carry all 64 bit positions through the same rho/pi permutation.
    for (0..5) |y| {
        var d: [5]V = undefined;
        for (0..5) |x| {
            const sx = (x + 3 * y) % 5;
            d[x] = theta(&cur.state_a, &cur.parity_a, sx, x) |
                (theta(&cur.state_b, &cur.parity_b, sx, x) << @splat(2));
        }
        var wide: @Vector(64, u32) = @splat(0);
        for (0..5) |x| {
            const lane = A.laneIndex(x, y);
            if (throughput) wide |= @as(@Vector(64, u32), @intCast(d[x])) << @splat(@intCast(4 * x));
            const expected: [64]u8 = bits(next.state_a[lane]) | (bits(next.state_b[lane]) << @splat(3));
            const U = @Vector(64, u16);
            var keys: U = @as(U, @intCast(d[x])) | (@as(U, @intCast(d[(x + 1) % 5])) << @splat(4)) |
                (@as(U, @intCast(d[(x + 2) % 5])) << @splat(8));
            if (lane == 0) keys |= @as(U, @intCast(bits(A.round_constants[round]))) << @splat(12);
            const indices: [64]u16 = keys;
            for (indices, expected, 0..) |i, out, z| {
                if (chiOutput[i] != out) return error.InvalidTuple;
                // The compact event varies x first, then z, then y.
                if (!throughput) result.chi[(64 * y + z) * 5 + x] = i;
            }
        }
        if (throughput) {
            if (y == 0) wide |= @as(@Vector(64, u32), @intCast(bits(A.round_constants[round]))) << @splat(20);
            result.chi[64 * y ..][0..64].* = wide;
        }
    }
    // Throughput xor5 groups 320 positions in threes. The last digit is zero.
    var sums: [A.geometry.xor5_batch * A.geometry.xor5_lookups_per_round]u8 = @splat(0);
    for (0..5) |x| {
        var total: V = @splat(0);
        const U = @Vector(64, u16);
        var keys: U = @splat(0);
        inline for (0..5) |y| {
            const lane = A.laneIndex(x, y);
            if (throughput) total += bits(cur.state_a[lane]) + bits(cur.state_b[lane]) * @as(V, @splat(6));
            const digits = bits(cur.state_a[lane]) | (bits(cur.state_b[lane]) << @splat(1));
            keys |= @as(U, @intCast(digits)) << @splat(2 * y);
        }
        const indices: [64]u16 = keys;
        if (throughput) sums[64 * x ..][0..64].* = total else result.xor5[64 * x ..][0..64].* = indices;
        const expected: [64]u8 = bits(cur.parity_a[x]) | (bits(cur.parity_b[x]) << @splat(3));
        for (indices, expected) |i, out| {
            if (parityOutput[i] != out) return error.InvalidTuple;
        }
    }
    if (throughput) {
        for (&result.xor5, 0..) |*index, j| {
            const s = sums[j * 3 ..][0..3];
            index.* = @as(u32, s[0]) + 36 * (@as(u32, s[1]) + 36 * @as(u32, s[2]));
        }
    }
}
