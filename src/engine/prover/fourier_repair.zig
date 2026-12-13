//! Binary instance of §§4–5.1. Eight rows, three independent bit pairs,
//! no auxiliary axes. This computes the Walsh query product, not a Circle FFT.
const std = @import("std");
const bench = @import("fourier_bench.zig");
const F = @import("stwo_core").fields.m31.M31;
const Row = [64]F;
const Batch = [8]Row;
const half = F.fromCanonical(1 << 30);
fn signed(x: F, bits: usize) F {
    return if (@popCount(bits) % 2 == 0) x else x.neg();
}
fn walsh(row: *Row) void {
    var d: usize = 1;
    while (d < 64) : (d *= 2) {
        for (0..64) |i| {
            if (i & d != 0) continue;
            const a = row[i];
            row[i] = a.add(row[i + d]);
            row[i + d] = a.sub(row[i + d]);
        }
    }
}
// Q_j = I - 2 times the projector on the (-,-) character.
fn query(row: *Row, j: usize) void {
    const a = @as(usize, 1) << @intCast(j);
    const b = a << 3;
    for (0..64) |i| {
        if (i & (a | b) != 0) continue;
        const h = row[i].sub(row[i + a]).sub(row[i + b]).add(row[i + a + b]).mul(half);
        row[i] = row[i].sub(h);
        row[i + a] = row[i + a].add(h);
        row[i + b] = row[i + b].add(h);
        row[i + a + b] = row[i + a + b].sub(h);
    }
}
fn direct(x: *Batch) void {
    for (x) |*row| for (0..3) |j| query(row, j);
}
// (-1)^|beta| (2c-3), implemented without spectral conversions.
fn predict(x: *Batch) void {
    for (x, 0..) |*row, beta| {
        const src = row.*;
        @memset(row, F.zero());
        for (0..3) |j| {
            var part = src;
            query(&part, j);
            const sign = beta ^ ((beta >> @intCast(j)) & 1);
            for (row, part) |*v, u| v.* = v.sub(signed(u, sign));
        }
    }
}
fn checks(x: *const Batch) [2]Row {
    var h = std.mem.zeroes([2]Row);
    for (x, 0..) |row, i| {
        const node = F.fromCanonical(@intCast(i));
        for (row, 0..) |v, j| {
            h[0][j] = h[0][j].add(v);
            h[1][j] = h[1][j].add(node.mul(v));
        }
    }
    for (&h) |*row| walsh(row);
    return h;
}
const reciprocals = blk: {
    @setEvalBranchQuota(50000);
    var table: [8]F = undefined;
    for (0..8) |i| table[i] = F.fromCanonical(7 - i).sub(F.fromCanonical(i)).inv() catch unreachable;
    break :blk table;
};
fn repair(x: *Batch) void {
    const hx = checks(x);
    predict(x);
    const hp = checks(x);
    var a: [2]Row = undefined;
    var za: [2]Row = undefined;
    for (0..64) |k| {
        const i = k & (k >> 3);
        const j = 7 - i;
        const u = F.fromCanonical(@intCast(i));
        const v = F.fromCanonical(@intCast(j));
        const inv = reciprocals[i];
        const s = hp[0][k].sub(signed(hx[0][k], i));
        const t = hp[1][k].sub(signed(hx[1][k], i));
        // Exceptional multipliers are -3z. D_z(-3z)=z/2.
        // Solve H_J e = (s,t), then transpose(H_J) a = z e / 2.
        const left = signed(v.mul(s).sub(t).mul(inv).mul(half), i);
        const right = signed(t.sub(u.mul(s)).mul(inv).mul(half), i);
        a[1][k] = right.sub(left).mul(inv);
        a[0][k] = left.sub(u.mul(a[1][k]));
        for (0..2) |r| za[r][k] = signed(a[r][k], i);
    }
    for (&a, &za) |*r, *s| {
        walsh(r);
        walsh(s);
    }
    var lift: Batch = undefined;
    const norm = F.fromCanonical(1 << 25);
    const px = x.*;
    predict(x);
    predict(x);
    for (x, 0..) |*row, i| {
        const node = F.fromCanonical(@intCast(i));
        for (row, 0..) |*value, k| {
            lift[i][k] = a[0][k].add(node.mul(a[1][k])).mul(norm);
            const fz = za[0][k].add(node.mul(za[1][k])).mul(norm);
            const p = px[i][k];
            value.* = p.sub(value.sub(p).mul(half)).add(fz);
        }
    }
    predict(&lift);
    for (x, &lift) |*row, *z| for (row, z) |*v, w| {
        v.* = v.sub(w);
    };
}
fn verify(src: Batch) !void {
    var expected = src;
    for (&expected) |*row| {
        walsh(row);
        for (row, 0..) |*v, k| v.* = signed(v.*, k & (k >> 3)).mul(F.fromCanonical(1 << 25));
        walsh(row);
    }
    var got = src;
    repair(&got);
    try std.testing.expectEqualDeep(expected, got);
    got = src;
    direct(&got);
    try std.testing.expectEqualDeep(expected, got);
}
test "Hermite repair of binary Fourier queries on the full basis" {
    var input = std.mem.zeroes(Batch);
    for (&input) |*row| for (row) |*x| {
        x.* = F.one();
        try verify(input);
        x.* = F.zero();
    };
}
pub fn main() !void {
    var data: Batch = undefined;
    for (&data, 0..) |*row, i| bench.fill(row, i);
    try verify(data);
    var bad = data;
    predict(&bad);
    var exact = data;
    direct(&exact);
    if (std.meta.eql(bad, exact)) return error.MissingExceptionalRows;
    for (0..7) |r| {
        var ns: [2]u64 = undefined;
        for (0..2) |i| {
            const path = i ^ (r % 2);
            var input = data;
            const start = try bench.cpuNs();
            for (0..128) |_| {
                if (path == 0) direct(&input) else repair(&input);
                std.mem.doNotOptimizeAway(&input);
            }
            ns[path] = ((try bench.cpuNs()) - start) / 128;
            try std.testing.expectEqualDeep(data, input);
        }
        if (r != 0) std.debug.print("queries,{d},{d}\n", .{ ns[0], ns[1] });
    }
}
