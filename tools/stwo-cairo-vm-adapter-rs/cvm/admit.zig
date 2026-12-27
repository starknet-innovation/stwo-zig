// Exercise the real Zig admission boundary, including all semantic checks.
const std = @import("std");
const adapter = @import("cairo").adapter;

pub fn main() !void {
    const allocator = std.heap.page_allocator;
    const bytes = try std.fs.File.stdin().readToEndAlloc(allocator, 64 << 20);
    defer allocator.free(bytes);
    var input = try adapter.input.parseSlice(allocator, bytes, .{});
    defer input.deinit(allocator);
    const encoded = try adapter.compact_writer.encode(allocator, &input);
    defer allocator.free(encoded);
    if (!std.mem.eql(u8, bytes, encoded)) return error.NonCanonical;
}
