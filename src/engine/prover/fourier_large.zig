//! Experimental CPU kernels. Never imported by the production prover.
const std = @import("std");
const bench = @import("fourier_bench.zig");
const K = @import("poly/circle/fft_kernels.zig");
const F = @import("stwo_core").fields.m31.M31;
const alloc = std.heap.page_allocator;
const V = @Vector(8, u32);
const W = @Vector(8, u64);
const p: V = @splat(0x7fffffff);

inline fn load(a: []const F) V {
    return @bitCast(a[0..8].*);
}
inline fn store(a: []F, x: V) void {
    a[0..8].* = @bitCast(x);
}
inline fn reduce(x: V) V {
    return @min(x, x -% p);
}
inline fn mul(a: V, b: V) V {
    const t = @as(W, a) * @as(W, b);
    return reduce((@as(V, @truncate(t)) & p) + @as(V, @intCast(t >> @splat(31))));
}
inline fn pair(comptime inv: bool, a: V, b: V, w: V) [2]V {
    const t = if (inv) b else mul(b, w);
    const diff = reduce((a + p) - t);
    return .{ reduce(a + t), if (inv) mul(diff, w) else diff };
}

// Gather the lower/upper member of each of eight pairs, then undo that shuffle.
fn mask(comptime stage: usize, comptime upper: bool, comptime back: bool) @Vector(8, i32) {
    var out: @Vector(8, i32) = undefined;
    const d = 1 << stage;
    for (0..8) |i| {
        const j = i + 8 * @as(usize, @intFromBool(upper));
        const k = if (back) (j / (2 * d)) * d + j % d + 8 * ((j / d) % 2) else (i / d) * (2 * d) + i % d + (j / 8) * d;
        out[i] = if (k < 8) @intCast(k) else ~@as(i32, @intCast(k - 8));
    }
    return out;
}

fn tile16(comptime inv: bool, values: []F, t: []const F) void {
    for (0..values.len / 16) |i| {
        const ptr = values[16 * i ..];
        var a = load(ptr);
        var b = load(ptr[8..]);
        const xy = t[4 * i ..];
        const x = xy[0];
        const y = xy[1];
        const u = xy[2];
        const v = xy[3];
        const r = t[t.len / 2 + 2 * i ..];
        const weights = [4]V{
            .{ y.v, y.neg().v, x.neg().v, x.v, v.v, v.neg().v, u.neg().v, u.v },
            .{ x.v, x.v, y.v, y.v, u.v, u.v, v.v, v.v },
            .{ r[0].v, r[0].v, r[0].v, r[0].v, r[1].v, r[1].v, r[1].v, r[1].v },
            @splat(t[t.len * 3 / 4 + i].v),
        };
        inline for (0..4) |step| {
            const s = if (inv) step else 3 - step;
            const q = pair(inv, @shuffle(u32, a, b, mask(s, false, false)), @shuffle(u32, a, b, mask(s, true, false)), weights[s]);
            a = @shuffle(u32, q[0], q[1], mask(s, false, true));
            b = @shuffle(u32, q[0], q[1], mask(s, true, true));
        }
        store(ptr, a);
        store(ptr[8..], b);
    }
}

fn tail(comptime inv: bool, comptime wide: bool, v: []F, t: []const F, layers: u32) void {
    const a = t[t.len / 2 ..];
    const b = t[3 * t.len / 4 ..];
    const c = t[7 * t.len / 8 ..];
    switch (layers) {
        3 => if (inv) K.fftBottomThreeLayersInverseM31(v, a, t) else K.fftBottomThreeLayersForwardM31(v, a, t),
        4 => if (wide) tile16(inv, v, t) else if (inv) K.fftBottomFourLayersInverseM31(v, b, a, t) else K.fftBottomFourLayersForwardM31(v, b, a, t),
        5 => if (inv) K.fftBottomFiveLayersInverseM31(v, c, b, a, t) else K.fftBottomFiveLayersForwardM31(v, c, b, a, t),
        else => unreachable,
    }
}

// Eight u32 products widen into one 512-bit register. Keep the same
// radix-8 groups, stage order and tower suffix as the four-lane reference.
fn radix(comptime inv: bool, v: []F, t: []const F, d: usize, scale: F) void {
    const groups = v.len / (8 * d);
    for (0..groups) |g| {
        var offset: usize = 0;
        while (offset < d) : (offset += 8) {
            const base = v[g * 8 * d + offset ..];
            var x: [8]V = undefined;
            inline for (0..8) |k| x[k] = load(base[k * d ..]);
            inline for (0..3) |step| {
                const span = if (inv) 1 << step else 4 >> step;
                const count = 4 / span;
                const start = t.len - 2 * groups * count + g * count;
                inline for (0..4) |j| {
                    const lo = (j / span) * 2 * span + j % span;
                    const hi = lo + span;
                    const y = pair(inv, x[lo], x[hi], @splat(t[start + j / span].v));
                    x[lo] = y[0];
                    x[hi] = y[1];
                }
            }
            inline for (0..8) |k| store(base[k * d ..], if (inv and groups == 1) mul(x[k], @splat(scale.v)) else x[k]);
        }
    }
}
fn extend(ref: *const bench.Reference, input: []const F, out: []F) !void {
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
