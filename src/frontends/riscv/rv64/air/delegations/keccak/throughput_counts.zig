//! Throughput bins are too large for inline storage. Fill them with the same
//! checked row indices as the corresponding LogUp policy.
const std = @import("std");
const work = @import("stwo_prover_engine").work_pool;
const T = @import("trace.zig");
const counts = @import("counts.zig");
pub const CHI_ROWS: usize = 1 << 21;
pub const XOR5_ROWS: usize = 1 << 16;
pub const Options = struct { pool: ?*work.WorkPool = null };
pub const Counts = struct {
    allocator: std.mem.Allocator,
    chi: []u64,
    xor5: []u64,
    pub fn fromTrace(a: std.mem.Allocator, trace: *const T.Trace) !Counts {
        return fromTraceWithOptions(a, trace, .{ .pool = work.currentScopedPool() });
    }
    pub fn fromTraceWithOptions(a: std.mem.Allocator, trace: *const T.Trace, options: Options) !Counts {
        try trace.validateMetadata();
        const chi = try a.alloc(u64, CHI_ROWS);
        errdefer a.free(chi);
        const xor5 = try a.alloc(u64, XOR5_ROWS);
        errdefer a.free(xor5);
        @memset(chi, 0);
        @memset(xor5, 0);
        try counts.countInto(true, trace, .{ chi, xor5 }, .{ .allocator = a, .pool = options.pool }, null);
        return .{ .allocator = a, .chi = chi, .xor5 = xor5 };
    }
    pub fn deinit(self: *Counts) void {
        self.allocator.free(self.chi);
        self.allocator.free(self.xor5);
        self.* = undefined;
    }
};
