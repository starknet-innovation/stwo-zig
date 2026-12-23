//! Private ingress batching. A run never gains authority from adjacency alone.
const std = @import("std");
pub fn hostWords(inputs: anytype, shapes: anytype, offsets: []usize, comptime invalid: anyerror) !usize {
    var words: usize = 0;
    for (inputs, shapes, offsets) |input, shape, *offset| {
        offset.* = words;
        if (input.device != null) continue;
        const log = if (@TypeOf(shape) == u32) shape else shape.log_size;
        if (input.host.len != @as(usize, 1) << @intCast(log)) return invalid;
        words = try std.math.add(usize, words, input.host.len);
    }
    return words;
}
/// Batch at column boundaries in one job-owned slab. Keep large uploads
/// streaming and preserve the original path for already pinned inputs.
pub fn uploadHost(s: anytype, dst: anytype, inputs: anytype, offsets: []const usize) !void {
    const host = s.pinned(dst.words) catch |err| {
        if (err != error.JobFootprintExceedsPinned) return err;
        for (inputs, offsets) |input, at| if (input.device == null) try s.upload(try dst.slice(at, input.host.len), input.host);
        return;
    };
    var start: usize = 0;
    for (inputs, offsets) |input, at| {
        if (input.device != null) continue;
        const end = at + input.host.len;
        @memcpy(host[at..end], input.host);
        if (end == host.len or end - start >= 8 * 1024 * 1024) {
            try s.upload(try dst.slice(start, end - start), host[start..end]);
            start = end;
        }
    }
}
pub const Copy = *const fn (*anyopaque, *anyopaque, *const anyopaque, usize) callconv(.c) c_int;
pub const Validate = *const fn (*anyopaque, *const anyopaque, usize) callconv(.c) c_int;
pub const Runs = struct {
    const Run = struct { dst: usize, src: usize, bytes: usize, stride: usize };
    ctx: *anyopaque,
    copy: Copy,
    validate: ?Validate = null,
    pending: ?Run = null,
    failed: bool = false,
    pub fn push(self: *Runs, dst: [*]u32, src: [*]const u32, words: usize) !void {
        if (self.failed) return error.CudaEnqueueFailed;
        errdefer self.failed = true;
        const bytes = try std.math.mul(usize, words, 4);
        if (bytes == 0) return error.InvalidDeviceAddress;
        const d = @intFromPtr(dst);
        const s = @intFromPtr(src);
        const dend = try std.math.add(usize, d, bytes);
        const send = try std.math.add(usize, s, bytes);
        if (self.pending) |*run| {
            if (self.validate != null and run.dst + run.bytes == d and run.src + run.bytes == s and (dend <= run.src or send <= run.dst)) {
                // Validate the first join eagerly. Equal-width runs can defer
                // further checks because every original boundary is recoverable.
                const uniform = run.stride == bytes;
                if ((uniform and run.bytes > bytes) or try self.owns(run.src, run.dst, dend - run.dst)) {
                    run.bytes = dend - run.dst;
                    if (!uniform) run.stride = 0;
                    return;
                }
            }
            try self.finish();
        }
        self.pending = .{ .dst = d, .src = s, .bytes = bytes, .stride = bytes };
    }
    /// Separate transform input and output must each belong to a single
    /// allocation. Address adjacency alone does not establish that.
    pub fn separate(self: *Runs, src: [*]const u32, dst: [*]u32, words: usize) !bool {
        if (self.validate == null or src == dst) return false;
        const s = @intFromPtr(src);
        const d = @intFromPtr(dst);
        const bytes = try std.math.mul(usize, words, 4);
        const end = try std.math.add(usize, s, bytes);
        const limit = try std.math.add(usize, d, bytes);
        if (s < limit and d < end) return false;
        return self.owns(s, d, bytes);
    }
    fn owns(self: *Runs, src: usize, dst: usize, bytes: usize) !bool {
        for ([_]usize{ src, dst }) |at| switch (self.validate.?(self.ctx, @ptrFromInt(at), bytes)) {
            0 => continue,
            17 => return false,
            else => return error.CudaEnqueueFailed,
        };
        return true;
    }
    pub fn finish(self: *Runs) !void {
        if (self.failed) return error.CudaEnqueueFailed;
        errdefer self.failed = true;
        if (self.pending) |run| {
            self.pending = null; // submission failure is terminal, never retried
            const deferred = run.stride != 0 and run.bytes - run.stride > run.stride;
            const step = if (deferred and !try self.owns(run.src, run.dst, run.bytes)) run.stride else run.bytes;
            var at: usize = 0;
            while (at < run.bytes) : (at += step)
                if (self.copy(self.ctx, @ptrFromInt(run.dst + at), @ptrFromInt(run.src + at), step) != 0) return error.CudaEnqueueFailed;
        }
    }
};
const Fake = struct {
    var copies: usize = 0;
    var validations: usize = 0;
    var status: c_int = 0;
    var copy_status: c_int = 0;
    var destination_status: c_int = 0;
    var bytes: usize = 0;
    fn copy(_: *anyopaque, _: *anyopaque, _: *const anyopaque, n: usize) callconv(.c) c_int {
        copies += 1;
        bytes += n;
        return copy_status;
    }
    fn validate(_: *anyopaque, p: *const anyopaque, _: usize) callconv(.c) c_int {
        validations += 1;
        return if (@intFromPtr(p) == 0x1000) destination_status else status;
    }
    fn init(available: bool) Runs {
        copies = 0;
        validations = 0;
        status = 0;
        copy_status = 0;
        destination_status = 0;
        bytes = 0;
        return .{ .ctx = @ptrFromInt(1), .copy = copy, .validate = if (available) validate else null };
    }
};
test "column copy runs merge only authenticated contiguous spans" {
    var r = Fake.init(true);
    try r.push(@ptrFromInt(0x1000), @ptrFromInt(0x2000), 4);
    try r.push(@ptrFromInt(0x1010), @ptrFromInt(0x2010), 8);
    try r.finish();
    try std.testing.expectEqual(@as(usize, 1), Fake.copies);
    try std.testing.expectEqual(@as(usize, 2), Fake.validations);
    try std.testing.expectEqual(@as(usize, 48), Fake.bytes);
}
test "column copy runs retain gaps reordered columns and absent capability" {
    for ([_]bool{ false, true }) |available| {
        var r = Fake.init(available);
        try r.push(@ptrFromInt(0x1000), @ptrFromInt(0x3000), 4);
        try r.push(@ptrFromInt(0x1020), @ptrFromInt(0x3010), 4);
        try r.push(@ptrFromInt(0x1030), @ptrFromInt(0x2000), 4);
        try r.finish();
        try std.testing.expectEqual(@as(usize, 3), Fake.copies);
    }
    var r = Fake.init(false);
    try r.push(@ptrFromInt(0x1000), @ptrFromInt(0x2000), 4);
    try r.push(@ptrFromInt(0x1010), @ptrFromInt(0x2010), 4);
    try r.finish();
    try std.testing.expectEqual(@as(usize, 2), Fake.copies);
}
test "deferred validation authorizes the entire run or restores every boundary" {
    for ([_]c_int{ 0, 17, 1 }) |rc| {
        var r = Fake.init(true);
        for (0..64) |i| try r.push(@ptrFromInt(0x1000 + i * 16), @ptrFromInt(0x2000 + i * 16), 4);
        Fake.destination_status = rc;
        if (rc == 1) try std.testing.expectError(error.CudaEnqueueFailed, r.finish()) else try r.finish();
        try std.testing.expectEqual(@as(usize, 4), Fake.validations);
        try std.testing.expectEqual(@as(usize, switch (rc) {
            0 => 1,
            17 => 64,
            else => 0,
        }), Fake.copies);
        try std.testing.expectEqual(@as(usize, if (rc == 1) 0 else 1024), Fake.bytes);
    }
}
test "column copy runs refuse adjacent foreign allocations and overlapping unions" {
    for ([_]bool{ false, true }) |src_foreign| {
        var r = Fake.init(true);
        if (src_foreign) Fake.status = 17 else Fake.destination_status = 17;
        try r.push(@ptrFromInt(0x1000), @ptrFromInt(0x2000), 4);
        try r.push(@ptrFromInt(0x1010), @ptrFromInt(0x2010), 4);
        try r.finish();
        try std.testing.expectEqual(@as(usize, 2), Fake.copies);
    }
    var r = Fake.init(true);
    try r.push(@ptrFromInt(0x1000), @ptrFromInt(0x1010), 4);
    try r.push(@ptrFromInt(0x1010), @ptrFromInt(0x1020), 4);
    try r.finish();
    try std.testing.expectEqual(@as(usize, 2), Fake.copies);
    try std.testing.expectEqual(@as(usize, 0), Fake.validations);
}
test "column copy runs fail terminally on overflow validator and copy errors" {
    var r = Fake.init(true);
    try std.testing.expectError(error.Overflow, r.push(@ptrFromInt(0x1000), @ptrFromInt(0x2000), std.math.maxInt(usize)));
    try std.testing.expectError(error.CudaEnqueueFailed, r.finish());
    r = Fake.init(true);
    try std.testing.expectError(error.Overflow, r.push(@ptrFromInt(std.math.maxInt(usize) - 3), @ptrFromInt(0x2000), 4));
    r = Fake.init(true);
    try r.push(@ptrFromInt(0x1000), @ptrFromInt(0x2000), 4);
    Fake.status = 1;
    try std.testing.expectError(error.CudaEnqueueFailed, r.push(@ptrFromInt(0x1010), @ptrFromInt(0x2010), 4));
    try std.testing.expectError(error.CudaEnqueueFailed, r.finish());
    try std.testing.expectEqual(@as(usize, 0), Fake.copies);
    r = Fake.init(true);
    try r.push(@ptrFromInt(0x1000), @ptrFromInt(0x2000), 4);
    Fake.copy_status = 1;
    try std.testing.expectError(error.CudaEnqueueFailed, r.finish());
    try std.testing.expectError(error.CudaEnqueueFailed, r.finish());
    try std.testing.expectEqual(@as(usize, 1), Fake.copies);
}

test "authenticated run copies real column bytes exactly once" {
    const Host = struct {
        src: []const u32,
        dst: []u32,
        calls: usize = 0,
        fn validate(raw: *anyopaque, ptr: *const anyopaque, bytes: usize) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const at = @intFromPtr(ptr);
            for ([_][]const u32{ self.src, self.dst }) |span| {
                const base = @intFromPtr(span.ptr);
                if (at >= base and at - base <= span.len * 4 and bytes <= span.len * 4 - (at - base)) return 0;
            }
            return 17;
        }
        fn copy(raw: *anyopaque, dst: *anyopaque, src: *const anyopaque, bytes: usize) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(raw));
            self.calls += 1;
            const d: [*]u8 = @ptrCast(dst);
            const s: [*]const u8 = @ptrCast(src);
            @memcpy(d[0..bytes], s[0..bytes]);
            return 0;
        }
    };
    const input = [_]u32{ 0, 1, 0xffffffff, 3, 4, 5, 6, 7 };
    var output: [8]u32 = @splat(42);
    var host = Host{ .src = &input, .dst = &output };
    var r = Runs{ .ctx = &host, .copy = Host.copy, .validate = Host.validate };
    try r.push(&output, &input, 3);
    try r.push(output[3..].ptr, input[3..].ptr, 5);
    try r.finish();
    try std.testing.expectEqualSlices(u32, &input, &output);
    try std.testing.expectEqual(@as(usize, 1), host.calls);
}

test "transform spans require two disjoint authenticated allocations" {
    const src: [*]const u32 = @ptrFromInt(0x2000);
    const dst: [*]u32 = @ptrFromInt(0x1000);
    var runs = Fake.init(false);
    try std.testing.expect(!try runs.separate(src, dst, 1024));
    runs = Fake.init(true);
    try std.testing.expect(!try runs.separate(src, dst, 1025));
    try std.testing.expect(try runs.separate(src, dst, 1024));
    Fake.destination_status = 17;
    try std.testing.expect(!try runs.separate(src, dst, 1024));
    Fake.status = 42;
    try std.testing.expectError(error.CudaEnqueueFailed, runs.separate(src, dst, 1024));
}
