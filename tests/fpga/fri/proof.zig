const std = @import("std");
const core = @import("stwo_core");
const engine = @import("stwo_prover_engine");
const merkle = @import("merkle.zig");
const backend = @import("backend.zig");
const M = core.fields.m31.M31;
const H = core.vcs_lifted.blake2_merkle.Blake2sPrefixedMerkleHasher;
const a = std.testing.allocator;

const Case = struct {
    degree_log: u32 = 9,
    blowup_log: u32 = 1,
    queries: usize = 16,
    fixture_id: ?u32 = null,
};
fn roundTrip(comptime S: type, fold_step: u32, comptime case: Case) !void {
    const Fpga = backend.Backend(S);
    const Host = engine.pcs.HostMerkleBackend;
    const F = core.fri.ForField(S);
    const E = engine.fri.ForField(S);
    const Channel = if (S == core.fields.om31.OM31) core.channel.raw_mod_m31.Om31Channel else core.channel.raw_mod_m31.Qm31Channel;
    const Mix = struct {
        pub fn mixRoot(c: *Channel, root: H.Hash) void {
            core.vcs_lifted.blake2_merkle.Blake2sPrefixedMerkleChannel.mixRoot(&c.inner, root);
        }
    };
    const column_log = case.degree_log + case.blowup_log;
    const domain = core.poly.circle.canonic.CanonicCoset.new(column_log).circleDomain();
    var config = try F.FriConfig.init(0, case.blowup_log, case.queries);
    config.fold_step = fold_step;
    const width = @typeInfo(@TypeOf(S.zero().toM31Array())).array.len;
    const values = try a.alloc(S, 1 << column_log);
    defer a.free(values);
    var prng = std.Random.DefaultPrng.init(if (case.fixture_id) |id| 0xf11d001 + id else 520);
    for (0..width) |k| {
        const coefficients = try a.alloc(M, 1 << case.degree_log);
        defer a.free(coefficients);
        for (coefficients) |*v| v.* = M.fromU64(prng.random().int(u32));
        const poly = try engine.poly.circle.CircleCoefficients.initBorrowed(coefficients);
        const eval = try poly.evaluate(a, domain);
        defer a.free(eval.values);
        for (values, eval.values) |*v, coordinate| {
            var coords = if (k == 0) S.zero().toM31Array() else v.toM31Array();
            coords[k] = coordinate;
            v.* = S.fromM31Array(coords);
        }
    }
    const Column = engine.secure_column.SecureColumnByCoordsFor(S);
    var initial = Channel.init();
    if (case.fixture_id) |id| initial.mixU32s(&.{ 0x52564652, 1, id });
    var host_channel = initial;
    var host = try E.FriProver(Host, H, Mix).commit(a, &host_channel, config, domain, try Column.fromSecureSlice(a, values));
    var reference = try host.decommit(a, &host_channel);
    defer reference.deinit(a);
    Fpga.counters = .{};
    Fpga.fused_first_groups = 0;
    merkle.stats = .{};
    var device_channel = initial;
    var device = try Fpga.commitFri(H, Mix, a, &device_channel, config, domain, try Column.fromSecureSlice(a, values));
    try std.testing.expectEqual(@as(u64, @intFromBool(fold_step >= 2 and fold_step <= 4)), Fpga.fused_first_groups);
    if (case.fixture_id == null and fold_step == 4) {
        const Prover = E.FriProver(Fpga, H, Mix);
        const measured = Fpga.counters;
        const measured_hash = merkle.stats;
        Fpga.counters = .{};
        var audit: Prover.ProtocolWorkAudit = .{};
        var replay = initial;
        Mix.mixRoot(&replay, device.first_layer.merkle_tree.root());
        var separate = try Prover.commitInnerLayers(a, &replay, config, device.first_layer, &audit);
        defer {
            for (separate.inner_layers) |*layer| layer.deinit(a);
            a.free(separate.inner_layers);
            separate.last_layer_evaluation.deinit(a);
        }
        var terminal = try Prover.commitLastLayer(a, &replay, config, &separate.last_layer_evaluation, &audit);
        defer terminal.deinit(a);
        try std.testing.expectEqualDeep(device.last_layer_poly.coefficients(), terminal.coefficients());
        try std.testing.expectEqual(replay.digestBytes(), device_channel.digestBytes());
        try std.testing.expectEqual(measured.pairs, Fpga.counters.pairs);
        try std.testing.expect(measured.out_beats < Fpga.counters.out_beats and measured.in_beats < Fpga.counters.in_beats);
        try std.testing.expect(!audit.complete);
        try std.testing.expectEqual(@as(u64, 1), Fpga.fused_first_groups);
        Fpga.counters = measured;
        merkle.stats = measured_hash;
    }
    var output = try device.decommit(a, &device_channel);
    defer output.deinit(a);
    try std.testing.expectEqual(values.len - (@as(usize, 1) << case.blowup_log), Fpga.counters.pairs);
    try std.testing.expectEqual(if (fold_step >= 2 and fold_step <= 4) values.len / 2 else 0, Fpga.counters.local_row_beats);
    if (case.fixture_id == 5) {
        // Fixed native fixture, fixed stalls. Reintroducing the intermediate
        // host copy or serializing the two arithmetic lanes breaks a ceiling.
        try std.testing.expect((2 * Fpga.counters.in_beats + Fpga.counters.out_beats) * width * 4 <= 22_000_000);
        try std.testing.expect(Fpga.counters.cycles <= 510_000);
        try std.testing.expect(merkle.stats.host_trees == 0 and merkle.stats.query_hashes > 0);
        try std.testing.expect(merkle.stats.cycles <= 485_000 and merkle.stats.read_cycles <= 13_000);
        const host_hash_bytes = (merkle.stats.tiles + merkle.stats.query_hashes) * 32 + merkle.stats.query_hashes * 4;
        try std.testing.expect(host_hash_bytes <= 350_000);
    }
    try std.testing.expectEqualDeep(reference.fri_proof.proof, output.fri_proof.proof);
    try std.testing.expectEqual(host_channel.digestBytes(), device_channel.digestBytes());

    for ([_]bool{ false, true }) |corrupt| {
        var receiver_channel = initial;
        var verifier = try F.FriVerifier(H, Mix).commit(a, &receiver_channel, config, output.fri_proof.proof, F.CirclePolyDegreeBound.init(case.degree_log));
        defer verifier.deinit(a);
        const queries = try verifier.sampleQueryPositions(a, &receiver_channel);
        defer a.free(queries);
        const answers = try a.alloc(S, queries.len);
        defer a.free(answers);
        for (queries, answers) |q, *answer| answer.* = values[q];
        if (corrupt) {
            answers[0] = answers[0].add(S.one());
            try std.testing.expectError(error.FirstLayerCommitmentInvalid, verifier.decommit(a, answers));
        } else try verifier.decommit(a, answers);
    }
    try std.testing.expect(merkle.stats.parents > 0 and merkle.stats.leaves > 0);
    std.debug.print("hash leaves={d} parents={d} hash_cycles={d} delegated_trees={d} tiles={d} external_blocks={d} resident_parents={d} reused={d} store_beats={d} root_responses={d} opening_hashes={d} read_beats={d} read_cycles={d}\n", .{ merkle.stats.leaves, merkle.stats.parents, merkle.stats.cycles, merkle.stats.host_trees, merkle.stats.tiles, merkle.stats.input_blocks, merkle.stats.resident_parents, merkle.stats.reused_digests, merkle.stats.store_beats, merkle.stats.tiles, merkle.stats.query_hashes, merkle.stats.read_beats, merkle.stats.read_cycles });
    const local_bytes = Fpga.counters.local_row_beats * width * 8;
    const fold_bytes = (2 * Fpga.counters.in_beats + Fpga.counters.out_beats) * width * 4;
    const host_bytes = fold_bytes - local_bytes + 64 * merkle.stats.input_blocks + 32 * merkle.stats.tiles + 36 * merkle.stats.query_hashes;
    if (case.fixture_id == 5) try std.testing.expect(host_bytes < 23_200_000);
    std.debug.print("first_layer_local_bytes={d} host_payload={d}\n", .{ local_bytes, host_bytes });
    std.debug.print("FPGA-SIM rows={d} width={d} fold_step={d} rtl_pairs={d} stream_bytes={d} cycles={d} verified\n", .{ values.len, width, fold_step, Fpga.counters.pairs, (2 * Fpga.counters.in_beats + Fpga.counters.out_beats) * width * 4, Fpga.counters.cycles });
}

test "FRI prover uses the FPGA stream for every circle and line butterfly" {
    inline for (.{ core.fields.qm31.QM31, core.fields.om31.OM31 }) |S| {
        for ([_]u32{ 1, 2, 3, 4, 5 }) |step| try roundTrip(S, step, .{});
    }
}

test "Cairo register trace uses the RTL backend through the PCS" {
    const cairo = @import("cairo_trace");
    const Fpga = backend.Backend(core.fields.qm31.QM31);
    const config = core.pcs.PcsConfig{ .pow_bits = 0, .fri_config = try core.fri.FriConfig.init(0, 1, 16) };
    Fpga.counters = .{};
    merkle.stats = .{};
    const path = std.posix.getenv("STWO_FPGA_TRACE") orelse "vectors/cairo_traces/fib.trace";
    const output = try cairo.proveCairoTraceFromFile(Fpga, std.heap.page_allocator, config, path);
    try cairo.verifyCairoTrace(std.heap.page_allocator, config, output.statement, output.proof);
    try std.testing.expect(Fpga.counters.pairs > 0);
    try std.testing.expect(merkle.stats.parents > 0 and merkle.stats.leaves > 0);
    std.debug.print("hash leaves={d} parents={d} hash_cycles={d} delegated_trees={d} tiles={d} external_blocks={d} resident_parents={d} reused={d} store_beats={d} root_responses={d} opening_hashes={d} read_beats={d} read_cycles={d}\n", .{ merkle.stats.leaves, merkle.stats.parents, merkle.stats.cycles, merkle.stats.host_trees, merkle.stats.tiles, merkle.stats.input_blocks, merkle.stats.resident_parents, merkle.stats.reused_digests, merkle.stats.store_beats, merkle.stats.tiles, merkle.stats.query_hashes, merkle.stats.read_beats, merkle.stats.read_cycles });
    std.debug.print("FPGA-SIM Cairo trace={s} log_rows={d} rtl_pairs={d} stream_bytes={d} cycles={d} verified\n", .{ path, output.statement.log_size, Fpga.counters.pairs, (2 * Fpga.counters.in_beats + Fpga.counters.out_beats) * 16, Fpga.counters.cycles });
}

test "Merkle RTL matches every layer across block boundaries and host fallback" {
    const blake = core.vcs_lifted.blake2_merkle;
    var storage: [33][8]M = undefined;
    var columns: [33][]const M = undefined;
    var prng = std.Random.DefaultPrng.init(522);
    for (&storage, &columns) |*column, *view| {
        for (column) |*word| word.* = M.fromU64(prng.random().int(u32));
        view.* = column;
    }
    inline for (.{ blake.Blake2sPlainMerkleHasher, blake.Blake2sPrefixedMerkleHasher }) |Hasher| {
        for ([_]usize{ 1, 15, 16, 17, 31, 32, 33 }) |width| {
            merkle.stats = .{};
            var expected = try engine.pcs.HostMerkleBackend.commitMerkle(Hasher, a, columns[0..width]);
            defer expected.deinit(a);
            var actual = try merkle.commit(Hasher, a, columns[0..width]);
            defer actual.deinit(a);
            try checkLayers(expected, actual);
            try std.testing.expectEqual(@as(u64, @intFromBool(width > 32)), merkle.stats.host_trees);
            try std.testing.expectEqual(@as(u64, if (width > 32) 0 else 8), merkle.stats.leaves);
        }
        const mixed = [_][]const M{ columns[0], columns[1][0..4] };
        merkle.stats = .{};
        var expected = try engine.pcs.HostMerkleBackend.commitMerkle(Hasher, a, &mixed);
        defer expected.deinit(a);
        var actual = try merkle.commit(Hasher, a, &mixed);
        defer actual.deinit(a);
        try checkLayers(expected, actual);
        try std.testing.expectEqual(@as(u64, 1), merkle.stats.host_trees);
    }
}

extern fn stwo_sim_protocol4() c_int;
extern fn stwo_sim_protocol8() c_int;
test "both streams reject malformed frames and recover after reset" {
    try std.testing.expectEqual(@as(c_int, 0), stwo_sim_protocol4());
    try std.testing.expectEqual(@as(c_int, 0), stwo_sim_protocol8());
}

extern fn stwo_sim_subtree_reset() c_int;
test "Merkle tile rejects malformed commands, flushes a stalled digest and restarts" {
    try std.testing.expectEqual(@as(c_int, 0), stwo_sim_subtree_reset());
}

test "Merkle tile traffic and full tree match the CPU at tile and spill boundaries" {
    const Hasher = core.vcs_lifted.blake2_merkle.Blake2sPlainMerkleHasher;
    var storage: [4096]M = undefined;
    for (&storage, 0..) |*word, i| word.* = M.fromU64(i * i + 7);
    for ([_]usize{ 1, 3, 127, 129 }) |rows| {
        const columns = [_][]const M{storage[0..rows]};
        try std.testing.expectError(error.InvalidColumnSize, engine.pcs.HostMerkleBackend.commitMerkle(Hasher, a, &columns));
        try std.testing.expectError(error.InvalidColumnSize, merkle.commit(Hasher, a, &columns));
    }
    for ([_]usize{ 2, 4, 64, 128, 256, 512, 1024, 2048, 4096 }) |rows| {
        const columns = [_][]const M{storage[0..rows]};
        merkle.stats = .{};
        var expected = try engine.pcs.HostMerkleBackend.commitMerkle(Hasher, a, &columns);
        defer expected.deinit(a);
        var actual = try merkle.commit(Hasher, a, &columns);
        defer actual.deinit(a);
        try checkLayers(expected, actual);
        const crossing_parents = if (rows > 1024) rows / 2048 else 0;
        try std.testing.expectEqual(rows - 1 - crossing_parents, merkle.stats.resident_parents);
        try std.testing.expectEqual(rows + crossing_parents, merkle.stats.input_blocks);
        try std.testing.expectEqual(rows - 1, merkle.stats.parents);
        // Include command, level drains and deterministic port backpressure.
        if (rows == 1024) try std.testing.expect(merkle.stats.cycles * 2 <= 3 * (2 * rows - 1));
    }
}

test "RV64 native FRI oracle case 1 proves with the FPGA backend" {
    // Match rv64_fri_fixture_main.zig's case 1, including coefficient PRNG,
    // channel domain tag, expansion factor and verifier query count.
    try roundTrip(core.fields.om31.OM31, 4, .{ .degree_log = 12, .blowup_log = 2, .queries = 256, .fixture_id = 1 });
}

test "RV64 native FRI oracle case 5 proves with the FPGA backend" {
    try roundTrip(core.fields.om31.OM31, 4, .{ .degree_log = 17, .blowup_log = 2, .queries = 256, .fixture_id = 5 });
}

test "uniform compression preserves all openings and detects a last-word difference" {
    const blake = core.vcs_lifted.blake2_merkle;
    var tail = [_]M{M.one()} ** 256;
    const zeros = [_]M{M.zero()} ** 256;
    var columns: [17][]const M = @splat(&zeros);
    columns[16] = &tail;
    inline for (.{ blake.Blake2sPlainMerkleHasher, blake.Blake2sPrefixedMerkleHasher }) |Hasher| {
        for ([_]bool{ true, false }) |uniform| {
            tail[255] = if (uniform) M.one() else M.zero();
            merkle.stats = .{};
            var tree = try merkle.commit(Hasher, a, &columns);
            defer tree.deinit(a);
            var expected = try engine.pcs.HostMerkleBackend.commitMerkle(Hasher, a, &columns);
            defer expected.deinit(a);
            try checkLayers(expected, tree);
            try std.testing.expectEqual(@as(u64, if (uniform) 502 else 0), merkle.stats.reused_digests);
            try std.testing.expectEqual(@as(u64, if (uniform) 9 else 511), merkle.stats.leaves + merkle.stats.parents);
        }
    }
}

test "fused FRI cleans up partial commitments on allocation failure" {
    const S = core.fields.qm31.QM31;
    const Channel = core.channel.raw_mod_m31.Qm31Channel;
    const Mix = struct {
        pub fn mixRoot(c: *Channel, root: H.Hash) void {
            core.vcs_lifted.blake2_merkle.Blake2sPrefixedMerkleChannel.mixRoot(&c.inner, root);
        }
    };
    const CaseRunner = struct {
        fn run(allocator: std.mem.Allocator, uniform: bool) !void {
            const domain = core.poly.circle.canonic.CanonicCoset.new(6).circleDomain();
            var input: [64]S = undefined;
            for (&input, 0..) |*v, i| v.* = if (uniform) S.one() else S.fromM31Array(.{ domain.at(core.utils.bitReverseIndex(i, 6)).x, M.zero(), M.zero(), M.zero() });
            const column = try engine.secure_column.SecureColumnByCoordsFor(S).fromSecureSlice(allocator, &input);
            var config = try core.fri.ForField(S).FriConfig.init(0, 1, 3);
            config.fold_step = 3;
            var channel = Channel.init();
            var prover = try backend.Backend(S).commitFri(H, Mix, allocator, &channel, config, domain, column);
            defer prover.deinit(allocator);
        }
    };
    for ([_]bool{ false, true }) |uniform| try std.testing.checkAllAllocationFailures(a, CaseRunner.run, .{uniform});
}

fn checkLayers(expected: anytype, actual: anytype) !void {
    try std.testing.expectEqual(expected.root(), actual.root());
    for (expected.layers, 0..) |layer, log| {
        const indices = try a.alloc(u32, layer.len);
        defer a.free(indices);
        for (indices, 0..) |*index, i| index.* = @intCast(i);
        const hashes = try actual.readHashes(a, @intCast(log), indices);
        defer a.free(hashes);
        try std.testing.expectEqualDeep(layer, hashes);
    }
}

test "resident gather preserves arbitrary order and shares consecutive sibling reads" {
    const Hasher = core.vcs_lifted.blake2_merkle.Blake2sPlainMerkleHasher;
    var data: [64]M = undefined;
    for (&data, 0..) |*word, i| word.* = M.fromU64(i);
    const cols = [_][]const M{&data};
    var ref = try engine.pcs.HostMerkleBackend.commitMerkle(Hasher, a, &cols);
    defer ref.deinit(a);
    var tree = try merkle.commit(Hasher, a, &cols);
    defer tree.deinit(a);
    merkle.stats = .{};
    const indices = [_]u32{ 7, 6, 6, 1, 0, 19, 18, 7 };
    const hashes = try tree.readHashes(a, 6, &indices);
    defer a.free(hashes);
    for (indices, hashes) |i, hash| try std.testing.expectEqual(ref.layers[6][i], hash);
    try std.testing.expectEqual(@as(u64, 4), merkle.stats.read_beats);
    try std.testing.expectEqual(indices.len, merkle.stats.query_hashes);
    try std.testing.expectError(error.InvalidColumnSize, tree.readHashes(a, 6, &.{ 1, 64 }));
    try std.testing.expectError(error.InvalidColumnSize, tree.readHashes(a, 7, &.{}));
    const empty = try tree.readHashes(a, 6, &.{});
    defer a.free(empty);
    try std.testing.expectEqual(@as(usize, 0), empty.len);
    try std.testing.expectEqual(@as(u64, 4), merkle.stats.read_beats);
}

extern fn stwo_sim_gather_protocol() c_int;
test "opening reader bounds queued requests and recovers from malformed commands" {
    try std.testing.expectEqual(@as(c_int, 0), stwo_sim_gather_protocol());
}
