// Exercise the real Zig admission boundary, including all semantic checks.
const std = @import("std");
const adapter = @import("cairo").adapter;
const max_size = 64 << 20;

fn admit(bytes: []const u8, scratch: *std.heap.ArenaAllocator) !void {
    // A single request arena avoids one page mapping per opcode group, even
    // on admission failure. No pointers survive the request.
    const allocator = scratch.allocator();
    var input = try adapter.input.parseSlice(allocator, bytes, .{});
    defer input.deinit(allocator);
    const encoded = try adapter.compact_writer.encode(allocator, &input);
    defer allocator.free(encoded);
    if (!std.mem.eql(u8, bytes, encoded)) return error.NonCanonical;
}

pub fn main() !void {
    const allocator = std.heap.page_allocator;
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const stdin = std.fs.File.stdin();
    var args = std.process.args();
    _ = args.skip();
    if (args.next()) |mode| {
        if (!std.mem.eql(u8, mode, "frames")) return error.BadArguments;
        // Optional reference belongs to the consumer. It is never passed to
        // the VM or used to skip decoding, validation, or re-encoding.
        const reference = if (args.next()) |path|
            try std.fs.cwd().readFileAlloc(allocator, path, max_size)
        else
            null;
        defer if (reference) |bytes| allocator.free(bytes);
        if (args.next() != null) return error.BadArguments;
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(allocator);
        while (true) {
            var header: [8]u8 = undefined;
            const n = try stdin.readAll(&header);
            if (n == 0) break;
            if (n != header.len) return error.ShortHeader;
            const size = std.mem.readInt(u64, &header, .little);
            if (size == 0 or size > max_size) return error.InvalidSize;
            try buf.resize(allocator, size);
            if (try stdin.readAll(buf.items) != size) return error.ShortFrame;
            try admit(buf.items, &scratch);
            _ = scratch.reset(.{ .retain_with_limit = 8 << 20 });
            if (reference) |bytes| {
                if (!std.mem.eql(u8, bytes, buf.items)) return error.NativeMismatch;
            }
            try std.fs.File.stdout().writeAll("1");
        }
        return;
    }
    const bytes = try stdin.readToEndAlloc(allocator, max_size);
    defer allocator.free(bytes);
    try admit(bytes, &scratch);
}
