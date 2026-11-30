//! Build equal-height commitments with simulated hardware. Tree allocation,
//! query paths and teardown use the existing lifted tree implementation.
const std = @import("std");
const core = @import("stwo_core");
const Host = @import("stwo_prover_engine").pcs.HostMerkleBackend;
const blake = core.vcs_lifted.blake2_merkle;
const M = core.fields.m31.M31;
extern fn stwo_sim_hash([*]const u8, usize, usize, *const [8]u32, u32, [*]u8, *u64) c_int;
pub const Stats = struct { leaves: u64 = 0, parents: u64 = 0, cycles: u64 = 0, host_trees: u64 = 0 };
pub threadlocal var stats: Stats = .{};

fn hash(input: []const u8, words: usize, seed: [8]u32, prefix: u32, output: [][32]u8) !void {
    std.debug.assert(input.len == words * 4 * output.len);
    var cycles: u64 = 0;
    if (stwo_sim_hash(input.ptr, words, output.len, &seed, prefix, @ptrCast(output.ptr), &cycles) != 0)
        return error.FpgaHashTransportFailure;
    stats.cycles += cycles;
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
    if (!std.math.isPowerOfTwo(rows)) return error.InvalidColumnSize;
    const plain = [8]u32{ 0x6a09e667 ^ 0x01010020, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
    const prefix = H.domainPrefixBytes();
    const leaf_seed = if (prefix == 0) plain else H.leafSeed();
    const parent_seed = if (prefix == 0) plain else H.nodeSeed();
    const layers = try T.allocateLayers(a, @intCast(std.math.log2_int(usize, rows)));
    errdefer T.freeLayers(a, layers);
    var level = layers.len - 1;
    var start: usize = 0;
    while (start < rows) {
        var buf: [128 * 32 * 4]u8 = undefined;
        const count: usize = @min(128, rows - start);
        for (0..count) |i| for (columns, 0..) |col, j| {
            const pos = 4 * (i * columns.len + j);
            std.mem.writeInt(u32, buf[pos..][0..4], col[start + i].v, .little);
        };
        try hash(buf[0 .. 4 * count * columns.len], columns.len, leaf_seed, prefix, layers[level][start..][0..count]);
        stats.leaves += count;
        start += count;
    }
    while (level != 0) : (level -= 1) {
        start = 0;
        while (start < layers[level - 1].len) {
            const count: usize = @min(128, layers[level - 1].len - start);
            try hash(std.mem.sliceAsBytes(layers[level][2 * start ..][0 .. 2 * count]), 16, parent_seed, prefix, layers[level - 1][start..][0..count]);
            stats.parents += count;
            start += count;
        }
    }
    return T.fromLayers(a, layers);
}
