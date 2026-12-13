//! Linux CPU experiment for canonical M31 interpolation and 2x extension.
//! Setup is excluded. CSV reports thread CPU nanoseconds per column.
//! Zig 0.15.2 from the repository root (replace build-exe with test for parity):
//! zig build-exe -O ReleaseFast --dep stwo_core -Mroot=src/engine/prover/fourier_bench.zig -Mstwo_core=src/waist/core/fourier_root.zig
//! ./fourier_bench 2> samples.csv

const std = @import("std");
const core = @import("stwo_core");
const F = core.fields.m31.M31;
const C = core.fields.cm31.CM31;
const poly = @import("poly/circle/transforms.zig");
const tw = @import("poly/twiddles.zig");
const Domain = core.poly.circle.domain.CircleDomain;
const Tree = tw.TwiddleTree([]F);

fn view(t: Tree) tw.TwiddleTree([]const F) {
    return .init(t.root_coset, t.twiddles, t.itwiddles);
}
pub const Reference = struct {
    src: Domain,
    dst: Domain,
    a: Tree,
    b: Tree,
    pub fn init(log: u32) !Reference {
        const src = core.poly.circle.canonic.CanonicCoset.new(log).circleDomain();
        const dst = core.poly.circle.canonic.CanonicCoset.new(log + 1).circleDomain();
        var a = try tw.precomputeM31(alloc, src.half_coset);
        errdefer tw.deinitM31(alloc, &a);
        return .{ .src = src, .dst = dst, .a = a, .b = try tw.precomputeM31(alloc, dst.half_coset) };
    }
    pub fn deinit(self: *Reference) void {
        tw.deinitM31(alloc, &self.a);
        tw.deinitM31(alloc, &self.b);
    }
    pub fn run(self: *const Reference, input: []const F, out: []F) !void {
        const low = out[0..input.len];
        @memcpy(low, input);
        try poly.interpolateIntoBufferWithTwiddles(low, self.src, view(self.a));
        poly.evaluateExtensionBufferWithTwiddles(out, self.dst, view(self.b));
    }
};
const alloc = std.heap.page_allocator;
test "canonical extension agrees on basis vectors and dense inputs" {
    inline for (.{ 16, 32, 64, 256 }) |n| {
        var ref = try Reference.init(@ctz(@as(usize, n)));
        defer ref.deinit();
        var plan = try Plan(n).init(ref);
        var input = [_]F{F.zero()} ** n;
        var expected: [2 * n]F = undefined;
        var actual: [2 * n]F = undefined;
        for (0..n + 2) |i| {
            if (i < n) input[i] = F.one() else if (i == n) fill(&input, 0x5eed) else @memset(&input, F.fromCanonical(core.fields.m31.Modulus - 1));
            try ref.run(&input, &expected);
            try plan.run(&input, &actual);
            try std.testing.expectEqualSlices(F, &expected, &actual);
            plan.blocked(&input, &actual);
            try std.testing.expectEqualSlices(F, &expected, &actual);
            plan.fused(&input, &actual);
            try std.testing.expectEqualSlices(F, &expected, &actual);
            if (i < n) input[i] = F.zero();
        }
        plan.kernel[2 * n] = plan.kernel[2 * n].add(F.one());
        plan.fused(&input, &actual);
        try std.testing.expect(!actual[0].eql(expected[0]));
    }
}

pub fn fill(input: []F, seed: u64) void {
    var prng = std.Random.DefaultPrng.init(seed);
    for (input) |*v| v.* = F.fromU64(prng.random().int(u32));
}

// OpenAI, The logarithmic exponent of finite Fourier transforms, Lemma 6.2.
// V = H T diag((-1)^j q^choose(j,2) / H_j) T^t H.
// Direct triangular products deliberately isolate the finite-size cost.
fn Newton(comptime n: usize) type {
    return struct {
        h: [n]C,
        t: [n]C,
        d: [n]C,
        fn init(q: C) !@This() {
            var self: @This() = undefined;
            var h = C.one();
            var sign = C.one();
            var power = C.one();
            for (0..n) |j| {
                self.h[j] = h;
                self.t[j] = try h.inv();
                self.d[j] = sign.mul(self.t[j]);
                sign = sign.mul(power).neg();
                power = power.mul(q);
                h = h.mul(C.one().sub(power));
            }
            return self;
        }
        fn apply(self: *const @This(), v: *[n]C) void {
            for (v, 0..) |*x, i| x.* = x.mul(self.h[i]);
            for (0..n) |i| {
                var s = C.zero();
                for (i..n) |j| s = s.add(v[j].mul(self.t[j - i]));
                v[i] = s.mul(self.d[i]);
            }
            for (0..n) |k| {
                const i = n - 1 - k;
                var s = C.zero();
                for (0..i + 1) |j| s = s.add(v[j].mul(self.t[i - j]));
                v[i] = s.mul(self.h[i]);
            }
        }
    };
}

// Natural powers a*q^j visit the first half on even j and the conjugate
// half in reverse on odd j. The buffers additionally use bit reversal.
pub fn index(comptime n: usize, j: usize) usize {
    const pos = if (j % 2 == 0) j / 2 else n - 1 - j / 2;
    return @bitReverse(pos) >> (@bitSizeOf(usize) - @ctz(@as(usize, n)));
}
fn z(p: core.circle.CirclePointM31) C {
    return C.fromM31(p.x, p.y);
}

fn Plan(comptime n: usize) type {
    return struct {
        inverse: Newton(n),
        forward: Newton(2 * n),
        phase: [n / 2 + 1]C,
        kernel: [4 * n]F,
        fn init(ref: Reference) !@This() {
            const a = ref.src.half_coset.initial;
            const b = ref.dst.half_coset.initial;
            var self: @This() = undefined;
            self.inverse = try Newton(n).init(z(a).square().complexConjugate());
            self.forward = try Newton(2 * n).init(z(b).square());
            const shift = z(b).mul(z(a).complexConjugate());
            var phase = C.fromBase(try F.fromCanonical(n).inv());
            for (&self.phase) |*p| {
                p.* = phase;
                phase = phase.mul(shift);
            }
            // Collapse both matrices once. Shifting an impulse one input step
            // rotates its response two output steps. Duplicate to avoid wrapping.
            var impulse = [_]F{F.zero()} ** n;
            impulse[0] = F.one();
            var out: [2 * n]F = undefined;
            try self.run(&impulse, &out);
            for (0..4 * n) |j| self.kernel[j] = out[index(2 * n, j % (2 * n))];
            return self;
        }
        fn run(self: *const @This(), input: []const F, out: []F) !void {
            var freq: [n]C = undefined;
            for (&freq, 0..) |*v, j| v.* = C.fromBase(input[index(n, j)]);
            self.inverse.apply(&freq);
            var spectrum = [_]C{C.zero()} ** (2 * n);
            spectrum[0] = freq[0].mul(self.phase[0]);
            // The canonical top sine aliases +/- n/2 on the source. Split it
            // equally before extending and restore the conjugate frequencies.
            for (1..n / 2 + 1) |k| {
                var c = freq[k].mul(self.phase[k]);
                if (k == n / 2) c = c.mulM31(F.fromCanonical(1 << 30));
                spectrum[k] = c;
                spectrum[2 * n - k] = c.complexConjugate();
            }
            self.forward.apply(&spectrum);
            for (spectrum, 0..) |v, j| out[index(2 * n, j)] = try v.tryIntoM31();
        }
        // Four canonical products plus the previous folded sum fit in
        // u64: 4*(2^31-2)^2 + 5*2^31 < 2^64. Fold once per group.
        fn blocked(self: *const @This(), input: []const F, out: []F) void {
            const V = @Vector(8, u64);
            const mask: V = @splat(core.fields.m31.Modulus);
            var sums = [_]V{@splat(0)} ** (n / 4);
            var j: usize = 0;
            while (j < n) : (j += 4) {
                for (&sums, 0..) |*sum, k| {
                    var t = sum.*;
                    inline for (0..4) |r| {
                        const x: V = @splat(input[index(n, j + r)].toU32());
                        const start = 2 * n - 2 * (j + r) + 8 * k;
                        var w: V = undefined;
                        inline for (0..8) |lane| w[lane] = self.kernel[start + lane].toU32();
                        t += x * w;
                    }
                    sum.* = (t & mask) + (t >> @splat(31));
                }
            }
            for (sums, 0..) |v, k| {
                inline for (0..8) |lane| out[index(2 * n, 8 * k + lane)] = F.fromU64(v[lane]);
            }
        }
        fn fused(self: *const @This(), input: []const F, out: []F) void {
            var sums = [_]F{F.zero()} ** (2 * n);
            for (0..n) |j| {
                const x = input[index(n, j)];
                const start = 2 * n - 2 * j;
                for (&sums, self.kernel[start..][0 .. 2 * n]) |*s, w| s.* = s.add(w.mul(x));
            }
            for (sums, 0..) |v, j| out[index(2 * n, j)] = v;
        }
    };
}

const Path = enum { circle, newton, fused, blocked };
pub fn cpuNs() !u64 {
    const t = try std.posix.clock_gettime(.THREAD_CPUTIME_ID);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

fn measure(comptime n: usize, comptime path: Path, ref: *const Reference, plan: *const Plan(n), inputs: *const [16][n]F) !u64 {
    const reps = switch (path) {
        .circle => 2097152 / n,
        .newton => @max(16, 524288 / (n * n)),
        .fused, .blocked => @max(16, 67108864 / (n * n)),
    };
    var out: [2 * n]F = undefined;
    const start = try cpuNs();
    for (0..reps) |i| {
        const input = &inputs[i % inputs.len];
        switch (path) {
            .circle => try ref.run(input, &out),
            .newton => try plan.run(input, &out),
            .blocked => plan.blocked(input, &out),
            .fused => plan.fused(input, &out),
        }
        std.mem.doNotOptimizeAway(&out);
    }
    return ((try cpuNs()) - start) / reps;
}

pub fn main() !void {
    std.debug.print("n,round,circle_ns,newton_ns,fused_ns,blocked_ns\n", .{});
    inline for (.{ 16, 32, 64, 256 }) |n| {
        var ref = try Reference.init(@ctz(@as(usize, n)));
        defer ref.deinit();
        const plan = try Plan(n).init(ref);
        var inputs: [16][n]F = undefined;
        for (&inputs, 0..) |*input, i| {
            fill(input, 0x5eed + i);
            var expected: [2 * n]F = undefined;
            var actual: [2 * n]F = undefined;
            try ref.run(input, &expected);
            try plan.run(input, &actual);
            try std.testing.expectEqualSlices(F, &expected, &actual);
            plan.blocked(input, &actual);
            try std.testing.expectEqualSlices(F, &expected, &actual);
            plan.fused(input, &actual);
            try std.testing.expectEqualSlices(F, &expected, &actual);
        }
        for (0..13) |round| {
            var times: [4]u64 = undefined;
            for (0..4) |j| {
                const slot = (j + round) % 4;
                times[slot] = switch (@as(Path, @enumFromInt(slot))) {
                    inline else => |p| try measure(n, p, &ref, &plan, &inputs),
                };
            }
            if (round != 0) std.debug.print("{d},{d},{d},{d},{d},{d}\n", .{ n, round, times[0], times[1], times[2], times[3] });
        }
    }
}
