//! The two parity subsequences of the impulse response give two
//! circulant Toeplitz products. Compute each by ordinary polynomial
//! multiplication and fold modulo X^n - 1.
const std = @import("std");
const bench = @import("fourier_bench.zig");
const F = @import("stwo_core").fields.m31.M31;

// n is a power of two. Scratch recurrence S(n)=2n+S(n/2) < 4n.
fn product(x: []const F, y: []const F, out: []F, scratch: []F) void {
    const n = x.len;
    if (n <= 16) {
        @memset(out, F.zero());
        for (x, 0..) |a, i| for (y, 0..) |b, j| {
            out[i + j] = out[i + j].add(a.mul(b));
        };
        return;
    }
    const m = n / 2;
    const xy = scratch[0..n];
    const middle = scratch[n .. 2 * n];
    const rest = scratch[2 * n ..];
    for (0..m) |i| {
        xy[i] = x[i].add(x[i + m]);
        xy[i + m] = y[i].add(y[i + m]);
    }
    product(x[0..m], y[0..m], out[0..n], rest);
    product(x[m..], y[m..], out[n..], rest);
    product(xy[0..m], xy[m..], middle, rest);
    for (middle, 0..) |*v, i| v.* = v.sub(out[i]).sub(out[n + i]);
    for (middle, 0..) |v, i| out[m + i] = out[m + i].add(v);
}

fn recursive(comptime n: usize, input: []const F, kernel: *const [2][n]F, out: []F) void {
    var src: [n]F = undefined;
    for (&src, 0..) |*v, j| v.* = input[bench.index(n, j)];
    for (kernel, 0..) |*k, r| {
        var tmp: [2 * n]F = undefined;
        var scratch: [4 * n]F = undefined;
        product(&src, k, &tmp, &scratch);
        for (0..n) |j| out[bench.index(2 * n, 2 * j + r)] = tmp[j].add(tmp[n + j]);
    }
}
fn compare(comptime n: usize, timed: bool) !void {
    var ref = try bench.Reference.init(@ctz(@as(usize, n)));
    defer ref.deinit();
    var input = [_]F{F.zero()} ** n;
    var a: [2 * n]F = undefined;
    var b: [2 * n]F = undefined;
    var kernel: [2][n]F = undefined;
    // Extract the same exact impulse directly from the reference so
    // large cases do not require a quadratic CM31 setup.
    input[0] = F.one();
    try ref.run(&input, &a);
    for (0..2 * n) |j| kernel[j % 2][j / 2] = a[bench.index(2 * n, j)];
    for (0..if (n <= 64) n else 8) |i| {
        @memset(&input, F.zero());
        input[i] = F.one();
        try ref.run(&input, &a);
        recursive(n, &input, &kernel, &b);
        try std.testing.expectEqualSlices(F, &a, &b);
    }
    bench.fill(&input, n);
    try ref.run(&input, &a);
    recursive(n, &input, &kernel, &b);
    try std.testing.expectEqualSlices(F, &a, &b);
    if (!timed) return;
    for (0..6) |r| {
        var ns: [2]u64 = undefined;
        for (0..2) |i| {
            const path = i ^ (r % 2);
            const reps = if (path == 0) @as(usize, 131072) / n else @max(2, @as(usize, 1048576) / (n * n));
            const start = try bench.cpuNs();
            for (0..reps) |_| {
                if (path == 0) try ref.run(&input, &a) else recursive(n, &input, &kernel, &b);
                std.mem.doNotOptimizeAway(&a);
                std.mem.doNotOptimizeAway(&b);
            }
            ns[path] = ((try bench.cpuNs()) - start) / reps;
        }
        try std.testing.expectEqualSlices(F, &a, &b);
        std.debug.print("{d},{d},{d}\n", .{ n, ns[0], ns[1] });
    }
}
test "recursive Toeplitz matches canonical extension" {
    inline for (.{ 16, 32, 64, 256, 1024 }) |n| try compare(n, false);
}
pub fn main() !void {
    inline for (.{ 16, 32, 64, 256, 1024, 4096 }) |n| try compare(n, true);
}
