//! Simulated device-resident commitments with the stock lifted opening traversal.
const std = @import("std");
const core = @import("stwo_core");
const Host = @import("stwo_prover_engine").pcs.HostMerkleBackend;
const blake = core.vcs_lifted.blake2_merkle;
const M = core.fields.m31.M31;
const tile_limit = 1024;
const Digest = [32]u8;
const traversal = @import("stwo_prover_engine").vcs_lifted.decommit;
const ReadReceipt = extern struct { cycles: u64, reads: u64 };
extern fn stwo_sim_gather([*]const u8, usize, u32, [*]const u32, u32, [*]u8, *ReadReceipt) c_int;
const Receipt = extern struct { cycles: u64, input_blocks: u64, outputs: u64, store_beats: u64 };
extern fn stwo_sim_subtree([*]const u8, usize, usize, *const [8]u32, *const [8]u32, u32, u32, [*]u8, usize, ?[*]u32, *Digest, *Receipt) c_int;
pub const Stats = struct { leaves: u64 = 0, parents: u64 = 0, cycles: u64 = 0, host_trees: u64 = 0, tiles: u64 = 0, input_blocks: u64 = 0, resident_parents: u64 = 0, reused_digests: u64 = 0, store_beats: u64 = 0, query_hashes: u64 = 0, read_cycles: u64 = 0, read_beats: u64 = 0 };
pub threadlocal var stats: Stats = .{};

pub fn MerkleTree(comptime H: type) type {
    return union(enum) {
        host: Host.MerkleTree(H),
        // The archive models external device memory, in 1-based binary heap order.
        // Only command completions and requested hashes are host responses.
        resident: struct { archive: []H.Hash, cached_root: H.Hash },
        uniform: []H.Hash, // one already-returned digest per height, root first
        const Self = @This();
        pub const DecommitmentResult = traversal.DecommitmentResult(H);

        pub fn deinit(self: *Self, a: std.mem.Allocator) void {
            switch (self.*) {
                .host => |*t| t.deinit(a),
                .resident => |t| a.free(t.archive),
                .uniform => |levels| a.free(levels),
            }
            self.* = undefined;
        }
        pub fn root(self: Self) H.Hash {
            return switch (self) {
                .host => |t| t.root(),
                .resident => |t| t.cached_root,
                .uniform => |levels| levels[0],
            };
        }
        pub fn maxLogSize(self: Self) u32 {
            return switch (self) {
                .host => |t| t.maxLogSize(),
                .resident => |t| std.math.log2_int(usize, t.archive.len / 2),
                .uniform => |levels| @intCast(levels.len - 1),
            };
        }
        pub fn readHashes(self: Self, a: std.mem.Allocator, log: u32, indices: []const u32) ![]H.Hash {
            if (log > self.maxLogSize()) return error.InvalidColumnSize;
            const width = @as(usize, 1) << @intCast(log);
            for (indices) |index| if (index >= width) return error.InvalidColumnSize;
            if (self == .host) return self.host.readHashes(a, log, indices);
            const hashes = try a.alloc(H.Hash, indices.len);
            errdefer a.free(hashes);
            if (indices.len == 0) return hashes;
            if (self == .uniform) {
                @memset(hashes, self.uniform[log]);
            } else {
                var receipt: ReadReceipt = undefined;
                const count = std.math.cast(u32, indices.len) orelse return error.InvalidColumnSize;
                if (stwo_sim_gather(@ptrCast(self.resident.archive.ptr), self.resident.archive.len, log, indices.ptr, count, @ptrCast(hashes.ptr), &receipt) != 0)
                    return error.ShapeMismatch; // incomplete or malformed read response
                stats.read_cycles += receipt.cycles;
                stats.read_beats += receipt.reads;
                stats.query_hashes += indices.len;
            }
            return hashes;
        }
        pub fn decommit(self: Self, a: std.mem.Allocator, positions: []const usize, columns: []const []const M) !DecommitmentResult {
            if (self == .host) return self.host.decommit(a, positions, columns);
            return traversal.decommit(H, self, a, positions, columns);
        }
    };
}

fn subtree(input: []const u8, words: usize, count: usize, seed: [8]u32, parent_seed: [8]u32, prefix: u32, memory: []Digest, base: usize, capture: ?[*]u32) !Digest {
    std.debug.assert(input.len == words * 4 * count);
    var root: Digest = undefined;
    var receipt: Receipt = undefined;
    if (stwo_sim_subtree(input.ptr, words, count, &seed, &parent_seed, prefix, @intCast(base), @ptrCast(memory.ptr), memory.len, capture, &root, &receipt) != 0 or
        receipt.outputs != 1 or receipt.store_beats != count or receipt.input_blocks != count * ((words + 15) / 16))
        return error.FpgaHashTransportFailure;
    stats.tiles += 1;
    stats.cycles += receipt.cycles;
    stats.input_blocks += receipt.input_blocks;
    stats.resident_parents += count - 1;
    stats.store_beats += receipt.store_beats;
    return root;
}

pub fn commit(comptime H: type, a: std.mem.Allocator, columns: []const []const M) !MerkleTree(H) {
    return commitCapture(H, a, columns, null);
}

// The caller owns the row-major buffer and releases it after the first fold.
pub fn commitCapture(comptime H: type, a: std.mem.Allocator, columns: []const []const M, capture: ?*?[]u32) !MerkleTree(H) {
    const supported = H == blake.Blake2sPlainMerkleHasher or H == blake.Blake2sPrefixedMerkleHasher;
    if (!supported or columns.len == 0 or columns.len > 32 or columns[0].len == 0 or columns[0].len > (1 << 30)) {
        stats.host_trees += 1;
        return .{ .host = try Host.commitMerkle(H, a, columns) };
    }
    const rows = columns[0].len;
    for (columns) |col| if (col.len != rows) {
        stats.host_trees += 1;
        return .{ .host = try Host.commitMerkle(H, a, columns) };
    };
    if (rows < 2 or !std.math.isPowerOfTwo(rows)) return error.InvalidColumnSize;
    const plain = [8]u32{ 0x6a09e667 ^ 0x01010020, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    const prefix = H.domainPrefixBytes();
    const leaf_seed = if (prefix == 0) plain else H.leafSeed();
    const parent_seed = if (prefix == 0) plain else H.nodeSeed();
    // Exact field equality across every column is the witness that all leaf
    // preimages coincide. One differing word takes the ordinary tiled path.
    const uniform = uniform: {
        for (columns) |col| for (col[1..]) |word| {
            if (word.v != col[0].v) break :uniform false;
        };
        break :uniform true;
    };
    if (uniform) {
        var buf: [128]u8 = undefined;
        for (columns, 0..) |col, i| std.mem.writeInt(u32, buf[4 * i ..][0..4], col[0].v, .little);
        var level: usize = std.math.log2_int(usize, rows);
        const levels = try a.alloc(Digest, level + 1);
        errdefer a.free(levels);
        var scratch: [2]Digest = undefined;
        levels[level] = try subtree(buf[0 .. 4 * columns.len], columns.len, 1, leaf_seed, parent_seed, prefix, &scratch, 1, null);
        stats.leaves += 1;
        while (level != 0) {
            const children = [2]Digest{ levels[level], levels[level] };
            level -= 1;
            levels[level] = try subtree(std.mem.asBytes(&children), 16, 1, parent_seed, parent_seed, prefix, &scratch, 1, null);
            stats.parents += 1;
        }
        stats.reused_digests += 2 * rows - 1 - levels.len;
        return .{ .uniform = levels };
    }
    const archive = try a.alloc(Digest, 2 * rows);
    errdefer a.free(archive);
    archive[0] = @splat(0); // paired read of the root also fetches the unused lane
    const roots = try a.alloc(Digest, @max(1, rows / tile_limit));
    defer a.free(roots);
    const ingress = if (capture != null and (columns.len == 16 or columns.len == 32))
        try a.alloc(u32, rows * columns.len)
    else
        null;
    errdefer if (ingress) |words| a.free(words);
    var width = rows;
    while (true) {
        const leaf_phase = width == rows;
        const tile: usize = @min(tile_limit, width);
        var start: usize = 0;
        while (start < width) : (start += tile) {
            if (leaf_phase) {
                var buf: [tile_limit * 32 * 4]u8 = undefined;
                for (0..tile) |i| for (columns, 0..) |col, j| {
                    const pos = 4 * (i * columns.len + j);
                    std.mem.writeInt(u32, buf[pos..][0..4], col[start + i].v, .little);
                };
                roots[start / tile] = try subtree(buf[0 .. 4 * tile * columns.len], columns.len, tile, leaf_seed, parent_seed, prefix, archive, width + start, if (ingress) |words| words[start * columns.len ..].ptr else null);
                stats.leaves += tile;
            } else {
                const children = roots[2 * start ..][0 .. 2 * tile];
                roots[start / tile] = try subtree(std.mem.sliceAsBytes(children), 16, tile, parent_seed, parent_seed, prefix, archive, width + start, null);
                stats.parents += tile;
            }
            stats.parents += tile - 1;
        }
        const n_roots = width / tile;
        if (n_roots == 1) {
            if (capture) |slot| slot.* = ingress;
            return .{ .resident = .{ .archive = archive, .cached_root = roots[0] } };
        }
        width = n_roots / 2;
    }
}
