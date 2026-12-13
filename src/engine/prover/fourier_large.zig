//! Experimental CPU kernels. Never imported by the production prover.
const std = @import("std");
const bench = @import("fourier_bench.zig");
const F = @import("stwo_core").fields.m31.M31;
const alloc = std.heap.page_allocator;
const wide = @import("poly/circle/fft_wide.zig");
const V = wide.V;
const W = wide.W;
const load = wide.load;
const store = wide.store;
const radix = wide.radix;
fn tail(comptime inv: bool, comptime use_wide: bool, v: []F, t: []const F, layers: u32) void {
    wide.tail(inv, use_wide, v, t, layers, 0);
}
pub fn extend(ref: *const bench.Reference, input: []const F, out: []F) !void {
    const n = input.len;
    const log = ref.src.logSize();
    const layers = 3 + log % 3;
    const low = out[0..n];
    @memcpy(low, input);
    const scale = try F.fromCanonical(@intCast(n)).inv();
    tail(true, true, low, ref.a.itwiddles, layers);
    var d: usize = @as(usize, 1) << @intCast(layers);
    while (d < n) : (d *= 8) radix(true, low, ref.a.itwiddles, d, scale);
    @memcpy(out[n..], low);
    while (d > (@as(usize, 1) << @intCast(layers))) {
        d /= 8;
        radix(false, out, ref.b.twiddles, d, F.one());
    }
    tail(false, true, out, ref.b.twiddles, layers);
}
test "wide stages match all three tail geometries" {
    for (6..14) |log| try compare(@intCast(log), false);
}
// Measure the dense analogue of the previous 16-point kernel. Each
// internal block needs its own 16x16 matrix because its twiddles differ.
fn dense(v: []F, mat: []const F) void {
    for (0..v.len / 16) |block| {
        const x = v[block * 16 ..][0..16].*;
        const m = mat[block * 256 ..];
        inline for (0..2) |h| {
            var acc: W = @splat(0);
            inline for (0..16) |i| {
                acc += @as(W, @splat(x[i].v)) * @as(W, load(m[i * 16 + h * 8 ..]));
                if (i % 4 == 3) acc = (acc & @as(W, @splat(0x7fffffff))) + (acc >> @splat(31));
            }
            var y: V = undefined;
            inline for (0..8) |i| y[i] = F.fromU64(acc[i]).v;
            store(v[block * 16 + h * 8 ..], y);
        }
    }
}
fn denseTrial(t: []const F, input: []const F, a: []F, b: []F) !void {
    const mat = try alloc.alloc(F, input.len * 16);
    defer alloc.free(mat);
    for (0..16) |i| {
        @memset(a, F.zero());
        for (0..input.len / 16) |j| a[j * 16 + i] = F.one();
        tail(false, false, a, t, 4);
        for (0..input.len / 16) |j| @memcpy(mat[j * 256 + i * 16 ..][0..16], a[j * 16 ..][0..16]);
    }
    for (0..7) |r| {
        @memcpy(a, input);
        @memcpy(b, input);
        var ns: [2]u64 = undefined;
        for (0..2) |j| {
            const path = j ^ (r % 2);
            const start = try bench.cpuNs();
            for (0..32) |_| {
                if (path == 0) tail(false, false, a, t, 4) else dense(b, mat);
            }
            ns[path] = ((try bench.cpuNs()) - start) / 32;
        }
        try std.testing.expectEqualSlices(F, a, b);
        if (r > 0) std.debug.print("dense,{d},{d}\n", .{ ns[0], ns[1] });
    }
}

fn compare(log: u32, timed: bool) !void {
    var ref = try bench.Reference.init(log);
    defer ref.deinit();
    const n = ref.src.size();
    const input = try alloc.alloc(F, n);
    defer alloc.free(input);
    const a = try alloc.alloc(F, 2 * n);
    defer alloc.free(a);
    const b = try alloc.alloc(F, 2 * n);
    defer alloc.free(b);
    bench.fill(input, log);
    if (log % 3 == 1) {
        @memcpy(a[0..n], input);
        @memcpy(b[0..n], input);
        tail(false, false, a[0..n], ref.a.twiddles, 4);
        tail(false, true, b[0..n], ref.a.twiddles, 4);
        try std.testing.expectEqualSlices(F, a[0..n], b[0..n]);
    }
    try ref.run(input, a);
    try extend(&ref, input, b);
    try std.testing.expectEqualSlices(F, a, b);
    if (!timed) return;
    if (log == 16) try denseTrial(ref.a.twiddles, input, a[0..n], b[0..n]);
    for (0..6) |round| {
        var times: [4]u64 = undefined;
        const count: usize = if (log % 3 == 1) 4 else 2;
        for (0..count) |j| {
            if (j == 2) try std.testing.expectEqualSlices(F, a, b);
            const path = j ^ (round % 2);
            const reps = @max(1, (if (j < 2) @as(usize, 524288) else @as(usize, 4194304)) / n);
            const start = try bench.cpuNs();
            for (0..reps) |_| {
                switch (path) {
                    0 => try ref.run(input, a),
                    1 => try extend(&ref, input, b),
                    2 => tail(false, false, a[0..n], ref.a.twiddles, 4),
                    3 => tail(false, true, b[0..n], ref.a.twiddles, 4),
                    else => unreachable,
                }
                std.mem.doNotOptimizeAway(a.ptr);
                std.mem.doNotOptimizeAway(b.ptr);
            }
            times[path] = ((try bench.cpuNs()) - start) / reps;
        }
        try std.testing.expectEqualSlices(F, a, b);
        std.debug.print("{d},{d},{d},{d}", .{ log, round, times[0], times[1] });
        if (count == 4) std.debug.print(",{d},{d}", .{ times[2], times[3] });
        std.debug.print("\n", .{});
    }
}
pub fn main() !void {
    std.debug.print("log,round,circle_ns,wide_ns,tail_ns,wide_tail_ns\n", .{});
    for (16..25) |log| try compare(@intCast(log), true);
}
