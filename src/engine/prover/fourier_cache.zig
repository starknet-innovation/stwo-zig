//! Interleaved CPU comparison. The unmodified single-buffer route is the oracle.
const std = @import("std");
const bench = @import("fourier_bench.zig");
const previous = @import("fourier_large.zig");
const wide = @import("poly/circle/fft_wide.zig");
const poly = @import("poly/circle/transforms.zig");
const tw = @import("poly/twiddles.zig");
const F = @import("stwo_core").fields.m31.M31;
const alloc = std.heap.page_allocator;
fn view(t: tw.TwiddleTree([]F)) tw.TwiddleTree([]const F) {
    return .init(t.root_coset, t.twiddles, t.itwiddles);
}
fn trial(path: usize, ref: *const bench.Reference, input: []const F, out: []F) !void {
    const low = out[0..input.len];
    const log = ref.src.logSize();
    switch (path) {
        0 => try ref.run(input, out),
        1 => try previous.extend(ref, input, out),
        2 => {
            @memcpy(low, input);
            try poly.interpolateBuffersWithTwiddles(&.{low}, ref.src, view(ref.a));
            try poly.evaluateExtensionBuffersWithTwiddles(&.{out}, ref.dst, view(ref.b));
        },
        3 => {
            @memcpy(low, input);
            wide.transform(true, true, low, ref.a.itwiddles, log, try F.fromCanonical(@intCast(low.len)).inv());
            wide.transform(false, false, out, ref.b.twiddles, log, F.one());
        },
        else => unreachable,
    }
}
fn compare(log: u32, timed: bool) !void {
    var ref = try bench.Reference.init(log);
    defer ref.deinit();
    const n = ref.src.size();
    const input = try alloc.alloc(F, n);
    defer alloc.free(input);
    const expected = try alloc.alloc(F, 2 * n);
    defer alloc.free(expected);
    const actual = try alloc.alloc(F, 2 * n);
    defer alloc.free(actual);
    bench.fill(input, log);
    for (input, 0..) |*x, i| if (i % 5 == 0) {
        x.* = F.fromCanonical(0x7ffffffe);
    };
    try ref.run(input, expected);
    for (1..4) |path| {
        try trial(path, &ref, input, actual);
        try std.testing.expectEqualSlices(F, expected, actual);
    }
    if (!timed) return;
    const reps = @max(1, @as(usize, 524288) / n);
    for (0..4) |round| {
        var times: [4]u64 = undefined;
        for (0..4) |i| {
            const path = (round + i) % 4;
            const start = try bench.cpuNs();
            for (0..reps) |_| {
                try trial(path, &ref, input, actual);
                std.mem.doNotOptimizeAway(actual.ptr);
            }
            times[path] = ((try bench.cpuNs()) - start) / reps;
            try std.testing.expectEqualSlices(F, expected, actual);
        }
        std.debug.print("{d},{d},{d},{d},{d},{d}\n", .{ log, round, times[0], times[1], times[2], times[3] });
    }
}
test "serial CPU dispatch and redundant difference match portable LDE" {
    for (9..19) |l| try compare(@intCast(l), false);
}
pub fn main() !void {
    std.debug.print("log,round,portable,previous,dispatch,lazy\n", .{});
    for ([_]u32{ 16, 17, 18, 19, 20, 21, 22, 23, 24 }) |log| try compare(log, true);
}
