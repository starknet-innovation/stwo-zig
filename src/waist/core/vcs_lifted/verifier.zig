const std = @import("std");
const m31 = @import("../fields/m31.zig");
const vcs_hash = @import("../vcs/hash.zig");
const lifted_merkle_hasher = @import("merkle_hasher.zig");

const M31 = m31.M31;

pub const MerkleVerificationError = error{
    WitnessTooShort,
    WitnessTooLong,
    RootMismatch,
    InvalidQueryShape,
    DuplicateQueryMismatch,
};

pub fn MerkleDecommitmentLifted(comptime H: type) type {
    return struct {
        hash_witness: []H.Hash,

        const Self = @This();

        pub fn empty(allocator: std.mem.Allocator) !Self {
            return .{ .hash_witness = try allocator.alloc(H.Hash, 0) };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.hash_witness);
            self.* = undefined;
        }
    };
}

pub fn MerkleDecommitmentLiftedAux(comptime H: type) type {
    return struct {
        all_node_values: [][]NodeValue,

        pub const NodeValue = struct {
            index: usize,
            hash: H.Hash,
        };

        const Self = @This();

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            for (self.all_node_values) |layer_values| allocator.free(layer_values);
            allocator.free(self.all_node_values);
            self.* = undefined;
        }
    };
}

pub fn ExtendedMerkleDecommitmentLifted(comptime H: type) type {
    return struct {
        decommitment: MerkleDecommitmentLifted(H),
        aux: MerkleDecommitmentLiftedAux(H),

        const Self = @This();

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            self.decommitment.deinit(allocator);
            self.aux.deinit(allocator);
            self.* = undefined;
        }
    };
}

/// Full authentication paths reconstructed by a successful multiproof
/// verification. Paths preserve the caller's query order and duplicates; the
/// compressed witness itself remains sorted and deduplicated internally.
pub fn MerklePathCapture(comptime H: type) type {
    return struct {
        positions: []usize,
        path_depth: u32,
        siblings: []H.Hash,

        const Self = @This();

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.positions);
            allocator.free(self.siblings);
            self.* = undefined;
        }

        pub fn path(self: Self, query_index: usize) []const H.Hash {
            std.debug.assert(query_index < self.positions.len);
            const depth: usize = @intCast(self.path_depth);
            const start = query_index * depth;
            return self.siblings[start..][0..depth];
        }
    };
}

pub const TreeHeightError = error{InvalidTreeHeight};

pub fn MerkleVerifierLifted(comptime H: type) type {
    comptime lifted_merkle_hasher.assertMerkleHasherLifted(H);
    return struct {
        root: H.Hash,
        column_log_sizes: []u32,
        /// Number of Merkle layers above the leaves. Every column is lifted to
        /// `2^height` leaves. Height zero also represents a nonempty constant
        /// tree; the column count distinguishes it from an empty commitment.
        height: u32,

        const Self = @This();
        const Decommitment = MerkleDecommitmentLifted(H);

        /// A tree as tall as its largest column (the Native and Cairo lanes).
        pub fn init(
            allocator: std.mem.Allocator,
            root: H.Hash,
            column_log_sizes: []const u32,
        ) !Self {
            return .{
                .root = root,
                .column_log_sizes = try allocator.dupe(u32, column_log_sizes),
                .height = maxLogSize(column_log_sizes),
            };
        }

        /// A tree committed at an explicit lifting height (`MerkleVerifierLifted::new`
        /// of proving@5a7c5ed): `height` must dominate every column and must be
        /// 0 for an empty tree. The height comes from the proof configuration,
        /// so a violation is an error, not an assertion.
        pub fn initWithHeight(
            allocator: std.mem.Allocator,
            root: H.Hash,
            column_log_sizes: []const u32,
            height: u32,
        ) (std.mem.Allocator.Error || TreeHeightError)!Self {
            if (column_log_sizes.len == 0 and height != 0) return error.InvalidTreeHeight;
            if (maxLogSize(column_log_sizes) > height) return error.InvalidTreeHeight;
            return .{
                .root = root,
                .column_log_sizes = try allocator.dupe(u32, column_log_sizes),
                .height = height,
            };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.column_log_sizes);
            self.* = undefined;
        }

        /// `queried_values` is indexed by column, then query index.
        pub fn verify(
            self: Self,
            allocator: std.mem.Allocator,
            query_positions: []const usize,
            queried_values: []const []const M31,
            decommitment: Decommitment,
        ) (std.mem.Allocator.Error || MerkleVerificationError)!void {
            return self.verifyImpl(
                allocator,
                query_positions,
                queried_values,
                decommitment,
                null,
            );
        }

        /// Verifies the compressed multiproof and transactionally publishes
        /// one complete path per input query. `capture` is untouched on any
        /// verification or allocation failure.
        pub fn verifyWithPathCapture(
            self: Self,
            allocator: std.mem.Allocator,
            query_positions: []const usize,
            queried_values: []const []const M31,
            decommitment: Decommitment,
            capture: *MerklePathCapture(H),
        ) (std.mem.Allocator.Error || MerkleVerificationError)!void {
            return self.verifyImpl(
                allocator,
                query_positions,
                queried_values,
                decommitment,
                capture,
            );
        }

        fn verifyImpl(
            self: Self,
            allocator: std.mem.Allocator,
            query_positions: []const usize,
            queried_values: []const []const M31,
            decommitment: Decommitment,
            capture_out: ?*MerklePathCapture(H),
        ) (std.mem.Allocator.Error || MerkleVerificationError)!void {
            if (queried_values.len != self.column_log_sizes.len) {
                return MerkleVerificationError.InvalidQueryShape;
            }
            if (self.column_log_sizes.len == 0) {
                // Empty commitments authenticate one canonical empty leaf,
                // with no queries or witness. Validate before publishing custody.
                if (self.height != 0 or query_positions.len != 0)
                    return MerkleVerificationError.InvalidQueryShape;
                if (decommitment.hash_witness.len != 0)
                    return MerkleVerificationError.WitnessTooLong;
                var empty_leaf = H.defaultWithInitialState();
                if (!vcs_hash.eql(empty_leaf.finalize(), self.root))
                    return MerkleVerificationError.RootMismatch;
                if (capture_out) |destination| {
                    const positions = try allocator.alloc(usize, 0);
                    errdefer allocator.free(positions);
                    const siblings = try allocator.alloc(H.Hash, 0);
                    destination.* = .{ .positions = positions, .path_depth = 0, .siblings = siblings };
                }
                return;
            }

            // Query addresses must fit the tree and the host index width.
            if (self.height >= @bitSizeOf(usize)) return MerkleVerificationError.InvalidQueryShape;
            for (query_positions) |position| {
                if (position >> @intCast(self.height) != 0)
                    return MerkleVerificationError.InvalidQueryShape;
            }

            for (queried_values) |column| {
                if (column.len != query_positions.len) return MerkleVerificationError.InvalidQueryShape;
            }

            const QueryOrder = struct {
                positions: []const usize,

                fn lessThan(context: @This(), lhs: usize, rhs: usize) bool {
                    const lhs_position = context.positions[lhs];
                    const rhs_position = context.positions[rhs];
                    return lhs_position < rhs_position or
                        (lhs_position == rhs_position and lhs < rhs);
                }
            };
            const query_order = try allocator.alloc(usize, query_positions.len);
            defer allocator.free(query_order);
            for (query_order, 0..) |*index, j| index.* = j;
            std.sort.heap(
                usize,
                query_order,
                QueryOrder{ .positions = query_positions },
                QueryOrder.lessThan,
            );

            const Pair = struct { idx: usize, hash: H.Hash };
            const nodes = try allocator.alloc(Pair, query_order.len);
            defer allocator.free(nodes);
            var count: usize = 0;
            // Keep one original row index per distinct address. Check every
            // duplicate against it before consuming any authentication nodes.
            for (query_order) |q| {
                if (count != 0) {
                    const prior = nodes[count - 1].idx;
                    if (query_positions[prior] == query_positions[q]) {
                        for (queried_values) |col| if (!col[q].eql(col[prior]))
                            return MerkleVerificationError.DuplicateQueryMismatch;
                        continue;
                    }
                }
                nodes[count].idx = q;
                count += 1;
            }
            const width = queried_values.len;
            const order = try allocator.alloc(usize, width);
            defer allocator.free(order);
            var offsets = [_]usize{0} ** @bitSizeOf(usize);
            if (maxLogSize(self.column_log_sizes) < offsets.len) {
                for (self.column_log_sizes) |log| offsets[log] += 1;
                var sum: usize = 0;
                for (&offsets) |*next| {
                    const size = next.*;
                    next.* = sum;
                    sum += size;
                }
                for (self.column_log_sizes, 0..) |log, j| {
                    order[offsets[log]] = j;
                    offsets[log] += 1;
                }
            } else {
                for (order, 0..) |*index, j| index.* = j;
                std.sort.heap(usize, order, self.column_log_sizes, lessByLogSize);
            }

            const b = @import("blake2_merkle.zig");
            const batch = H == b.Blake2sMerkleHasher or H == b.Blake2sM31MerkleHasher or
                H == b.Blake2sPlainMerkleHasher or H == b.Blake2sPlainM31MerkleHasher;
            const packed_rows = comptime batch and @import("builtin").cpu.arch.endian() == .little;
            const rows = try allocator.alloc(M31, width * (if (packed_rows and count >= 4) @as(usize, 4) else 1));
            defer allocator.free(rows);
            var start: usize = 0;
            if (comptime packed_rows) {
                const seed = H.leafSeed();
                var messages: [4][]const u8 = undefined;
                if (count >= 4) for (&messages, 0..) |*msg, lane| {
                    msg.* = std.mem.sliceAsBytes(rows[lane * width ..][0..width]);
                };
                while (start + 4 <= count) : (start += 4) {
                    const group = nodes[start..][0..4];
                    for (order, 0..) |col, j| {
                        const values = queried_values[col];
                        inline for (0..4) |lane| rows[lane * width + j] = values[group[lane].idx];
                    }
                    const hashes = H.hashPackedLeavesWithSeed4(seed, &messages);
                    for (group, hashes) |*node, hash| node.* = .{ .idx = query_positions[node.idx], .hash = hash };
                }
            }
            for (nodes[start..count]) |*node| {
                for (order, 0..) |col, j| rows[j] = queried_values[col][node.idx];
                var hasher = H.defaultWithInitialState();
                hasher.updateLeaf(rows[0..width]);
                node.* = .{ .idx = query_positions[node.idx], .hash = hasher.finalize() };
            }

            const paths = if (capture_out != null) try allocator.alloc(H.Hash, query_order.len * self.height) else null;
            errdefer if (paths) |buffer| allocator.free(buffer);
            const seed = if (batch) H.nodeSeed() else {};
            var witness: usize = 0;
            for (0..self.height) |layer| {
                // Parents compact into the consumed prefix. Scatter siblings
                // straight to original query slots, including folded queries.
                var read: usize = 0;
                var written: usize = 0;
                var query: usize = 0;
                while (read < count) {
                    var children: [8]H.Hash = undefined;
                    var used: usize = 0;
                    while (used < (if (batch) 4 else 1) and read < count) : (used += 1) {
                        const first = nodes[read];
                        read += 1;
                        const side = first.idx & 1;
                        children[2 * used + side] = first.hash;
                        const other = 2 * used + (side ^ 1);
                        if (read < count and nodes[read].idx == (first.idx ^ 1)) {
                            children[other] = nodes[read].hash;
                            read += 1;
                        } else {
                            if (witness == decommitment.hash_witness.len) return MerkleVerificationError.WitnessTooShort;
                            children[other] = decommitment.hash_witness[witness];
                            witness += 1;
                        }
                        const parent = first.idx >> 1;
                        nodes[written + used].idx = parent;
                        if (paths) |buffer| {
                            while (query < query_order.len) : (query += 1) {
                                const q = query_order[query];
                                const address = query_positions[q] >> @intCast(layer);
                                if (address >> 1 != parent) break;
                                buffer[q * self.height + layer] = children[2 * used + ((address & 1) ^ 1)];
                            }
                        }
                    }
                    if (batch and used == 4) {
                        const hashes = H.hashChildrenWithSeed4(seed, &children);
                        for (nodes[written..][0..4], hashes) |*node, hash| node.hash = hash;
                    } else for (nodes[written..][0..used], 0..) |*node, lane| {
                        const left = children[2 * lane];
                        const right = children[2 * lane + 1];
                        node.hash = if (batch) H.hashChildrenWithSeed(seed, .{ .left = left, .right = right }) else H.hashChildren(.{ .left = left, .right = right });
                    }
                    written += used;
                }
                count = written;
            }
            if (witness != decommitment.hash_witness.len) return MerkleVerificationError.WitnessTooLong;
            if (count != 1 or !vcs_hash.eql(nodes[0].hash, self.root)) return MerkleVerificationError.RootMismatch;
            if (capture_out) |destination| destination.* = .{
                .positions = try allocator.dupe(usize, query_positions),
                .path_depth = self.height,
                .siblings = paths.?,
            };
        }
    };
}

fn lessByLogSize(log_sizes: []const u32, lhs: usize, rhs: usize) bool {
    const lhs_size = log_sizes[lhs];
    const rhs_size = log_sizes[rhs];
    if (lhs_size == rhs_size) return lhs < rhs;
    return lhs_size < rhs_size;
}

fn maxLogSize(values: []const u32) u32 {
    var max_value: u32 = 0;
    for (values) |v| max_value = @max(max_value, v);
    return max_value;
}

test "vcs_lifted verifier: verifies simple proof" {
    try verifySimpleProofWithAllocator(std.testing.allocator);
}
test "vcs_lifted verifier: empty tree publishes owned destructible capture" {
    try emptyCaptureWithAllocator(std.testing.allocator);
    try std.testing.checkAllAllocationFailures(std.testing.allocator, emptyCaptureWithAllocator, .{});
}
fn emptyCaptureWithAllocator(allocator: std.mem.Allocator) !void {
    const Hasher = @import("blake2_merkle.zig").Blake2sMerkleHasher;
    var empty_leaf = Hasher.defaultWithInitialState();
    var verifier = try MerkleVerifierLifted(Hasher).init(allocator, empty_leaf.finalize(), &.{});
    defer verifier.deinit(allocator);
    var capture = MerklePathCapture(Hasher){ .positions = &.{}, .path_depth = 7, .siblings = &.{} };
    verifier.verifyWithPathCapture(allocator, &.{}, &.{}, .{ .hash_witness = &.{} }, &capture) catch |err| {
        try std.testing.expectEqual(@as(u32, 7), capture.path_depth);
        return err;
    };
    defer capture.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), capture.positions.len);
    try std.testing.expectEqual(@as(u32, 0), capture.path_depth);
    try std.testing.expectEqual(@as(usize, 0), capture.siblings.len);
}

test "vcs_lifted verifier: every allocation failure preserves capture and releases columns" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, verifySimpleProofWithAllocator, .{});
}

fn verifySimpleProofWithAllocator(alloc: std.mem.Allocator) !void {
    const Hasher = @import("blake2_merkle.zig").Blake2sMerkleHasher;
    const Decommitment = MerkleDecommitmentLifted(Hasher);
    const Verifier = MerkleVerifierLifted(Hasher);

    const query_positions = [_]usize{ 1, 3 };
    const queried_values = [_][]const M31{
        &[_]M31{ M31.fromCanonical(10), M31.fromCanonical(30) },
        &[_]M31{ M31.fromCanonical(20), M31.fromCanonical(40) },
    };

    // Build leaf hashes.
    var row0 = [_]M31{ queried_values[0][0], queried_values[1][0] };
    var row1 = [_]M31{ queried_values[0][1], queried_values[1][1] };
    var h0s = Hasher.defaultWithInitialState();
    h0s.updateLeaf(row0[0..]);
    const h0 = h0s.finalize();
    var h1s = Hasher.defaultWithInitialState();
    h1s.updateLeaf(row1[0..]);
    const h1 = h1s.finalize();

    // Sibling witnesses for positions 1 and 3.
    var leaf0s = Hasher.defaultWithInitialState();
    leaf0s.updateLeaf(&[_]M31{ M31.fromCanonical(9), M31.fromCanonical(19) });
    const leaf0 = leaf0s.finalize();
    var leaf2s = Hasher.defaultWithInitialState();
    leaf2s.updateLeaf(&[_]M31{ M31.fromCanonical(29), M31.fromCanonical(39) });
    const leaf2 = leaf2s.finalize();

    const parent0 = Hasher.hashChildren(.{ .left = leaf0, .right = h0 });
    const parent1 = Hasher.hashChildren(.{ .left = leaf2, .right = h1 });
    const root = Hasher.hashChildren(.{ .left = parent0, .right = parent1 });

    var verifier = try Verifier.init(alloc, root, &[_]u32{ 2, 2 });
    defer verifier.deinit(alloc);

    var decommitment = Decommitment{ .hash_witness = try alloc.dupe(Hasher.Hash, &[_]Hasher.Hash{ leaf0, leaf2 }) };
    defer decommitment.deinit(alloc);

    const sentinel = MerklePathCapture(Hasher){ .positions = &.{}, .path_depth = std.math.maxInt(u32), .siblings = &.{} };
    var capture = sentinel;
    verifier.verifyWithPathCapture(
        alloc,
        query_positions[0..],
        queried_values[0..],
        decommitment,
        &capture,
    ) catch |err| {
        try std.testing.expectEqualDeep(sentinel, capture);
        return err;
    };
    defer capture.deinit(alloc);

    try std.testing.expectEqual(@as(u32, 2), capture.path_depth);
    try std.testing.expectEqualSlices(usize, query_positions[0..], capture.positions);
    try std.testing.expect(vcs_hash.eql(capture.path(0)[0], leaf0));
    try std.testing.expect(vcs_hash.eql(capture.path(0)[1], parent1));
    try std.testing.expect(vcs_hash.eql(capture.path(1)[0], leaf2));
    try std.testing.expect(vcs_hash.eql(capture.path(1)[1], parent0));
}

test "vcs_lifted verifier: captured paths preserve input order and duplicates" {
    const Hasher = @import("blake2_merkle.zig").Blake2sMerkleHasher;
    const Decommitment = MerkleDecommitmentLifted(Hasher);
    const Verifier = MerkleVerifierLifted(Hasher);
    const alloc = std.testing.allocator;

    const query_positions = [_]usize{ 3, 1, 3 };
    const queried_values = [_][]const M31{
        &[_]M31{
            M31.fromCanonical(30),
            M31.fromCanonical(10),
            M31.fromCanonical(30),
        },
        &[_]M31{
            M31.fromCanonical(40),
            M31.fromCanonical(20),
            M31.fromCanonical(40),
        },
    };

    var row1 = [_]M31{ M31.fromCanonical(10), M31.fromCanonical(20) };
    var row3 = [_]M31{ M31.fromCanonical(30), M31.fromCanonical(40) };
    var hasher = Hasher.defaultWithInitialState();
    hasher.updateLeaf(row1[0..]);
    const leaf1 = hasher.finalize();
    hasher = Hasher.defaultWithInitialState();
    hasher.updateLeaf(row3[0..]);
    const leaf3 = hasher.finalize();

    var row0 = [_]M31{ M31.fromCanonical(9), M31.fromCanonical(19) };
    var row2 = [_]M31{ M31.fromCanonical(29), M31.fromCanonical(39) };
    hasher = Hasher.defaultWithInitialState();
    hasher.updateLeaf(row0[0..]);
    const leaf0 = hasher.finalize();
    hasher = Hasher.defaultWithInitialState();
    hasher.updateLeaf(row2[0..]);
    const leaf2 = hasher.finalize();

    const parent0 = Hasher.hashChildren(.{ .left = leaf0, .right = leaf1 });
    const parent1 = Hasher.hashChildren(.{ .left = leaf2, .right = leaf3 });
    const root = Hasher.hashChildren(.{ .left = parent0, .right = parent1 });

    var verifier = try Verifier.init(alloc, root, &[_]u32{ 2, 2 });
    defer verifier.deinit(alloc);
    var decommitment = Decommitment{
        .hash_witness = try alloc.dupe(Hasher.Hash, &[_]Hasher.Hash{ leaf0, leaf2 }),
    };
    defer decommitment.deinit(alloc);

    var capture: MerklePathCapture(Hasher) = undefined;
    try verifier.verifyWithPathCapture(
        alloc,
        query_positions[0..],
        queried_values[0..],
        decommitment,
        &capture,
    );
    defer capture.deinit(alloc);

    try std.testing.expectEqualSlices(usize, query_positions[0..], capture.positions);
    try std.testing.expect(vcs_hash.eql(capture.path(0)[0], leaf2));
    try std.testing.expect(vcs_hash.eql(capture.path(0)[1], parent0));
    try std.testing.expect(vcs_hash.eql(capture.path(1)[0], leaf0));
    try std.testing.expect(vcs_hash.eql(capture.path(1)[1], parent1));
    for (capture.path(0), capture.path(2)) |left, right| {
        try std.testing.expect(vcs_hash.eql(left, right));
    }
}

test "vcs_lifted verifier: rejects queried column count mismatch" {
    const Hasher = @import("blake2_merkle.zig").Blake2sMerkleHasher;
    const Decommitment = MerkleDecommitmentLifted(Hasher);
    const Verifier = MerkleVerifierLifted(Hasher);
    const alloc = std.testing.allocator;

    var verifier = try Verifier.init(alloc, [_]u8{0} ** 32, &[_]u32{2});
    defer verifier.deinit(alloc);
    var decommitment = Decommitment{ .hash_witness = try alloc.alloc(Hasher.Hash, 0) };
    defer decommitment.deinit(alloc);
    const queried_values = [_][]const M31{
        &[_]M31{M31.fromCanonical(10)},
        &[_]M31{M31.fromCanonical(20)},
    };

    try std.testing.expectError(
        MerkleVerificationError.InvalidQueryShape,
        verifier.verify(alloc, &[_]usize{1}, queried_values[0..], decommitment),
    );
}

test "vcs_lifted verifier: duplicate mismatch releases only initialized columns" {
    const Hasher = @import("blake2_merkle.zig").Blake2sMerkleHasher;
    const Verifier = MerkleVerifierLifted(Hasher);
    const alloc = std.testing.allocator;
    var verifier = try Verifier.init(alloc, [_]u8{0} ** 32, &.{ 2, 2, 2, 2 });
    defer verifier.deinit(alloc);
    const positions = [_]usize{ 3, 1, 3 };
    const same = [_]M31{ M31.fromCanonical(30), M31.fromCanonical(10), M31.fromCanonical(30) };
    const changed = [_]M31{ M31.fromCanonical(40), M31.fromCanonical(20), M31.fromCanonical(41) };
    // Reject after two complete deduplicated columns, with a fourth slot still
    // uninitialized. This previously freed an arbitrary slice on the error path.
    const columns = [_][]const M31{ &same, &same, &changed, &same };
    const sentinel = MerklePathCapture(Hasher){ .positions = &.{}, .path_depth = std.math.maxInt(u32), .siblings = &.{} };
    var capture = sentinel;
    try std.testing.expectError(error.DuplicateQueryMismatch, verifier.verifyWithPathCapture(alloc, &positions, &columns, .{ .hash_witness = &.{} }, &capture));
    try std.testing.expectEqualDeep(sentinel, capture);
}

test "vcs_lifted verifier: rejects an out-of-domain alias of an authenticated leaf" {
    const Hasher = @import("blake2_merkle.zig").Blake2sMerkleHasher;
    const Decommitment = MerkleDecommitmentLifted(Hasher);
    const Verifier = MerkleVerifierLifted(Hasher);
    const alloc = std.testing.allocator;

    const value = M31.fromCanonical(7);
    var hasher = Hasher.defaultWithInitialState();
    hasher.updateLeaf(&.{value});
    const leaf = hasher.finalize();
    hasher = Hasher.defaultWithInitialState();
    hasher.updateLeaf(&.{M31.fromCanonical(9)});
    const sibling = hasher.finalize();
    const root = Hasher.hashChildren(.{ .left = sibling, .right = leaf });
    var tree = try Verifier.init(alloc, root, &.{1});
    defer tree.deinit(alloc);
    var proof = Decommitment{ .hash_witness = try alloc.dupe(Hasher.Hash, &.{sibling}) };
    defer proof.deinit(alloc);
    const columns = [_][]const M31{&.{value}};

    try tree.verify(alloc, &.{1}, &columns, proof);
    // With one Merkle level, index 3 had the same path bits as index 1.
    // Before the bound check it was accepted against the same root.
    try std.testing.expectError(
        MerkleVerificationError.InvalidQueryShape,
        tree.verify(alloc, &.{3}, &columns, proof),
    );
    const sentinel = MerklePathCapture(Hasher){
        .positions = &.{},
        .path_depth = std.math.maxInt(u32),
        .siblings = &.{},
    };
    var capture = sentinel;
    try std.testing.expectError(
        MerkleVerificationError.InvalidQueryShape,
        tree.verifyWithPathCapture(alloc, &.{3}, &columns, proof, &capture),
    );
    try std.testing.expectEqualDeep(sentinel, capture);

    // The height-zero tree has only leaf index 0.
    var constant = try Verifier.init(alloc, leaf, &.{0});
    defer constant.deinit(alloc);
    try constant.verify(alloc, &.{0}, &columns, .{ .hash_witness = &.{} });
    try std.testing.expectError(
        MerkleVerificationError.InvalidQueryShape,
        constant.verify(alloc, &.{1}, &columns, .{ .hash_witness = &.{} }),
    );
}

test "vcs_lifted verifier: batched paths and scalar tails agree for unsorted repeated queries" {
    const b = @import("blake2_merkle.zig");
    const a = std.testing.allocator;
    inline for (.{ b.Blake2sMerkleHasher, b.Blake2sPlainMerkleHasher, b.Blake2sM31MerkleHasher, b.Blake2sPlainM31MerkleHasher, @import("blake3_merkle.zig").MerkleHasher }) |H| {
        var tree: [32]H.Hash = undefined;
        for (0..16) |i| {
            var leaf = H.defaultWithInitialState();
            leaf.updateLeaf(&.{ M31.one(), M31.fromCanonical(@intCast(i)), M31.zero() });
            tree[16 + i] = leaf.finalize();
        }
        for (1..16) |i| {
            const j = 16 - i;
            tree[j] = H.hashChildren(.{ .left = tree[j * 2], .right = tree[j * 2 + 1] });
        }
        const positions = [_]usize{ 15, 0, 3, 4, 10, 3, 8, 12, 6, 2, 15 };
        var values: [positions.len]M31 = undefined;
        for (&values, positions) |*v, pos| v.* = M31.fromCanonical(@intCast(pos));
        const ones = [_]M31{M31.one()} ** positions.len;
        const zeros = [_]M31{M31.zero()} ** positions.len;
        const cols = [_][]const M31{ &values, &ones, &zeros };
        var verifier = try MerkleVerifierLifted(H).init(a, tree[1], &.{ 4, 2, 4 });
        defer verifier.deinit(a);
        var witness = [_]H.Hash{ tree[17], tree[21], tree[23], tree[25], tree[27], tree[29], tree[30], tree[1] };
        var capture: MerklePathCapture(H) = undefined;
        try verifier.verifyWithPathCapture(a, &positions, &cols, .{ .hash_witness = witness[0..7] }, &capture);
        defer capture.deinit(a);
        for (positions, 0..) |pos, q| for (capture.path(q), 0..) |hash, l| {
            try std.testing.expectEqualDeep(tree[((16 + pos) >> @intCast(l)) ^ 1], hash);
        };
        try std.testing.expectError(error.WitnessTooShort, verifier.verify(a, &positions, &cols, .{ .hash_witness = witness[0..6] }));
        try std.testing.expectError(error.WitnessTooLong, verifier.verify(a, &positions, &cols, .{ .hash_witness = &witness }));
        witness[1] = tree[1];
        try std.testing.expectError(error.RootMismatch, verifier.verify(a, &positions, &cols, .{ .hash_witness = witness[0..7] }));
        values[5] = M31.zero();
        try std.testing.expectError(error.DuplicateQueryMismatch, verifier.verify(a, &positions, &cols, .{ .hash_witness = witness[0..7] }));
    }
}
