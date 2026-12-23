//! Compact and throughput histograms share the row gate, checked keys and
//! private worker merge. Only the compact profile stores its bins inline.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("stwo_core");
const engine = @import("stwo_prover_engine");
const Shared = @import("../../providers/native_fill.zig");
const M = core.fields.m31.M31;
const T = @import("trace.zig");
const physical = @import("../../witness.zig").physical;
const E = @import("equations.zig");
const Indices = @import("packed_row.zig").Indices;
const work = engine.work_pool;
pub const HISTOGRAM_BYTES_PER_WORKER: usize = (8192 + 1024) * @sizeOf(u64);
pub const Profile = struct { workers: usize = 1, round_rows: u64 = 0, chi_queries: u64 = 0, xor5_queries: u64 = 0 };
pub const Options = struct { pool: ?*work.WorkPool = null, allocator: ?std.mem.Allocator = null, profile: ?*Profile = null };
pub const Counts = struct {
    chi: [8192]u64 = @splat(0),
    xor5: [1024]u64 = @splat(0),
    pub fn fromTrace(trace: *const T.Trace) !Counts {
        return fromTraceWithOptions(trace, .{ .pool = work.currentScopedPool() });
    }
    pub fn fromTraceWithOptions(trace: *const T.Trace, options: Options) !Counts {
        return countImpl(trace, options, null);
    }
    /// Explicit serial control uses the same row/tuple/index computation.
    pub fn serial(trace: *const T.Trace) !Counts {
        return fromTraceWithOptions(trace, .{});
    }
    fn countImpl(trace: *const T.Trace, options: Options, fail_after: ?usize) !Counts {
        try trace.validateMetadata();
        var result = Counts{};
        try countInto(false, trace, .{ &result.chi, &result.xor5 }, options, fail_after);
        return result;
    }
    pub const testing = if (builtin.is_test) struct {
        pub fn failSubmission(trace: *const T.Trace, options: Options, after: usize) !Counts {
            return countImpl(trace, options, after);
        }
    } else struct {};
};

/// The caller validates the metadata and supplies zeroed bins. A leased wave
/// publishes only after joining and checking the total for both tables.
pub fn countInto(comptime throughput: bool, trace: *const T.Trace, bins: [2][]u64, options: Options, fail_after: ?usize) !void {
    const A = Adapter(throughput);
    const policy = comptime if (throughput) E.BatchPolicy.throughput_v1 else E.BatchPolicy.triple_v2;
    if (options.profile) |p| p.* = .{};
    const n = trace.metadata.len;
    const workers = if (options.pool) |p| @min(p.workerCount(), @max(1, n / 4096)) else 1;
    // Any nonzero selector activates counting, even for noncanonical
    // retained flags/fixed values. LogUp separately uses the selector sum.
    var active_rows: u64 = 0;
    const rows = trace.size();
    if (throughput and n >= rows / 4 and trace.fixed.len >= 26 * rows) {
        // Stream sixteen physical positions per load. The independent mass
        // check needs the union of selectors, including noncanonical values.
        const V = @Vector(16, u32);
        for (0..rows / 16) |block| {
            var any: V = @splat(0);
            for (2..26) |c| any |= @as(V, @bitCast(trace.fixed[c * rows + block * 16 ..][0..16].*));
            for (0..16) |j| {
                const i = core.utils.circleDomainIndexToCosetIndex(core.utils.bitReverseIndex(block * 16 + j, trace.log_size), trace.log_size);
                if (any[j] != 0 and i < n) active_rows += trace.metadata[i].flags & 1;
            }
        }
    } else for (0..n) |logical| {
        active_rows += @intFromBool(activeSelectors(trace, logical) != null);
    }
    const mass = [2]u64{ try std.math.mul(u64, active_rows, policy.chiLookups()), try std.math.mul(u64, active_rows, policy.xor5Lookups()) };
    if (active_rows == 0) return;
    if (options.profile) |p| p.* = .{ .workers = workers, .round_rows = active_rows, .chi_queries = mass[0], .xor5_queries = mass[1] };
    if (workers == 1) return A.addRange(trace, 0, n, bins);
    var failure = std.atomic.Value(u16).init(0);
    const context = A.Context{ .trace = trace, .failure = &failure };
    const a = options.allocator orelse trace.allocator;
    const produced = if (builtin.is_test and fail_after != null)
        Shared.testing.failSubmission(A, a, context, n, bins, mass, options.pool.?, fail_after.?)
    else
        Shared.fill(A, a, context, n, bins, mass, options.pool);
    produced catch |err| {
        if (failure.load(.acquire) != 0) return @errorFromInt(failure.load(.acquire));
        if (err != error.WorkerBudgetUnavailable) return err;
        if (options.profile) |p| p.workers = 1;
        for (bins) |values| @memset(values, 0);
        return A.addRange(trace, 0, n, bins);
    };
    if (failure.load(.acquire) != 0) return @errorFromInt(failure.load(.acquire));
}

fn activeSelectors(trace: *const T.Trace, logical: usize) ?[24]M {
    if (trace.metadata[logical].flags & 1 == 0) return null;
    const r = physical(logical, trace.log_size);
    var selectors: [24]M = undefined;
    var active = false;
    for (&selectors, 0..) |*s, i| {
        s.* = trace.fixed[(2 + i) * trace.size() + r];
        active = active or !s.isZero();
    }
    return if (active) selectors else null;
}
fn Adapter(comptime throughput: bool) type {
    const policy = if (throughput) E.BatchPolicy.throughput_v1 else E.BatchPolicy.triple_v2;
    return struct {
        pub const BINS = [_]usize{ 1 << policy.tableLog(.chi), 1 << policy.tableLog(.xor5) };
        pub const Context = struct { trace: *const T.Trace, failure: *std.atomic.Value(u16) };
        pub fn prepare(_: Context) void {}
        pub fn rows(context: Context, start: usize, end: usize, counts: []u64) void {
            addRange(context.trace, start, end, .{ counts[0..BINS[0]], counts[BINS[0]..] }) catch |err| {
                _ = context.failure.cmpxchgStrong(0, @intFromError(err), .release, .monotonic);
            };
        }
        fn addRange(trace: *const T.Trace, start: usize, end: usize, bins: [2][]u64) !void {
            // Private bins are initially zero. Even one bucket receiving every
            // query fits u32 under this bound. Widen backwards before merging.
            if (throughput and end - start <= std.math.maxInt(u32) / policy.chiLookups()) {
                const narrow: [*]u32 = @ptrCast(bins[0].ptr);
                try fillBins(trace, start, end, narrow[0..bins[0].len], bins[1]);
                for (0..bins[0].len) |j| {
                    const i = bins[0].len - j - 1;
                    bins[0][i] = narrow[i];
                }
            } else try fillBins(trace, start, end, bins[0], bins[1]);
        }
        fn fillBins(trace: *const T.Trace, start: usize, end: usize, chi: anytype, xor5: []u64) !void {
            var keys: Indices(throughput) = undefined;
            for (start..end) |logical| {
                const selectors = activeSelectors(trace, logical) orelse continue;
                try keys.fill(trace, logical, &selectors);
                if (throughput) for (keys.chi) |index| @prefetch(&chi[index], .{ .rw = .write, .locality = 1, .cache = .data });
                for (keys.chi) |index| chi[index] += 1;
                for (keys.xor5) |index| xor5[index] += 1;
            }
        }
    };
}
