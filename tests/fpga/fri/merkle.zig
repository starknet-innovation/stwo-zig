//! Build equal-height commitments with simulated hardware. Tree allocation,
//! query paths and teardown use the existing lifted tree implementation.
const std = @import("std");
const core = @import("stwo_core");
const Host = @import("stwo_prover_engine").pcs.HostMerkleBackend;
const blake = core.vcs_lifted.blake2_merkle;
const M = core.fields.m31.M31;
const tile_limit = 1024;
const Receipt = extern struct { cycles: u64, input_blocks: u64, outputs: u64 };
extern fn stwo_sim_subtree([*]const u8, usize, usize, *const [8]u32, *const [8]u32, u32, [*]u8, *Receipt) c_int;
pub const Stats = struct { leaves: u64 = 0, parents: u64 = 0, cycles: u64 = 0, host_trees: u64 = 0, tiles: u64 = 0, input_blocks: u64 = 0, resident_parents: u64 = 0, reused_digests: u64 = 0 };
pub threadlocal var stats: Stats = .{};

// Scatter one complete authenticated tile into the normal tree's opening storage.
fn subtree(input: []const u8, words: usize, count: usize, seed: [8]u32, parent_seed: [8]u32, prefix: u32, layers: [][][32]u8, start: usize) !void {
    std.debug.assert(input.len == words * 4 * count);
    var outputs: [2 * tile_limit - 1][32]u8 = undefined;
    var receipt: Receipt = undefined;
    if (stwo_sim_subtree(input.ptr, words, count, &seed, &parent_seed, prefix, @ptrCast(&outputs), &receipt) != 0 or
        receipt.outputs != 2 * count - 1 or receipt.input_blocks != count * ((words + 15) / 16))
        return error.FpgaHashTransportFailure;
    var level = layers.len;
    var width = count;
    var pos = start;
    var offset: usize = 0;
    while (width != 0) : (width >>= 1) {
        level -= 1;
        @memcpy(layers[level][pos..][0..width], outputs[offset..][0..width]);
        offset += width;
        pos >>= 1;
    }
    stats.tiles += 1;
    stats.cycles += receipt.cycles;
    stats.input_blocks += receipt.input_blocks;
    stats.resident_parents += count - 1;
}

pub fn commit(comptime H: type, a: std.mem.Allocator, columns: []const []const M) !Host.MerkleTree(H) {
    const T = Host.MerkleTree(H);
    const supported = H == blake.Blake2sPlainMerkleHasher or H == blake.Blake2sPrefixedMerkleHasher;
    if (!supported or columns.len == 0 or columns.len > 32 or columns[0].len == 0) {
        stats.host_trees += 1;
        return Host.commitMerkle(H, a, columns);
    }
    const rows = columns[0].len;
    for (columns) |col| if (col.len != rows) {
        stats.host_trees += 1;
        return Host.commitMerkle(H, a, columns);
    };
    if (rows < 2 or !std.math.isPowerOfTwo(rows)) return error.InvalidColumnSize;
    const plain = [8]u32{ 0x6a09e667 ^ 0x01010020, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    const prefix = H.domainPrefixBytes();
    const leaf_seed = if (prefix == 0) plain else H.leafSeed();
    const parent_seed = if (prefix == 0) plain else H.nodeSeed();
    const layers = try T.allocateLayers(a, @intCast(std.math.log2_int(usize, rows)));
    errdefer T.freeLayers(a, layers);
    var level = layers.len - 1;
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
        try subtree(buf[0 .. 4 * columns.len], columns.len, 1, leaf_seed, parent_seed, prefix, layers, 0);
        stats.leaves += 1;
        while (true) {
            @memset(layers[level][1..], layers[level][0]);
            stats.reused_digests += layers[level].len - 1;
            if (level == 0) break;
            const children = std.mem.sliceAsBytes(layers[level][0..2]);
            try subtree(children, 16, 1, parent_seed, parent_seed, prefix, layers[0..level], 0);
            stats.parents += 1;
            level -= 1;
        }
        return T.fromLayers(a, layers);
    }
    while (true) {
        const leaf_phase = level == layers.len - 1;
        const width = layers[level].len;
        const tile: usize = @min(tile_limit, width);
        var start: usize = 0;
        while (start < width) : (start += tile) {
            if (leaf_phase) {
                var buf: [tile_limit * 32 * 4]u8 = undefined;
                for (0..tile) |i| for (columns, 0..) |col, j| {
                    const pos = 4 * (i * columns.len + j);
                    std.mem.writeInt(u32, buf[pos..][0..4], col[start + i].v, .little);
                };
                try subtree(buf[0 .. 4 * tile * columns.len], columns.len, tile, leaf_seed, parent_seed, prefix, layers[0 .. level + 1], start);
                stats.leaves += tile;
            } else {
                const children = layers[level + 1][2 * start ..][0 .. 2 * tile];
                try subtree(std.mem.sliceAsBytes(children), 16, tile, parent_seed, parent_seed, prefix, layers[0 .. level + 1], start);
                stats.parents += tile;
            }
            stats.parents += tile - 1;
        }
        const root_level = level - std.math.log2_int(usize, tile);
        if (root_level == 0) break;
        level = root_level - 1;
    }
    return T.fromLayers(a, layers);
}
