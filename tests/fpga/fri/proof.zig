const std = @import("std");
const core = @import("stwo_core");
const engine = @import("stwo_prover_engine");
const backend = @import("backend.zig");
const M = core.fields.m31.M31;
const H = core.vcs_lifted.blake2_merkle.Blake2sPrefixedMerkleHasher;
const a = std.testing.allocator;

fn roundTrip(comptime S: type, fold_step: u32) !void {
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
    const column_log = 10;
    const domain = core.poly.circle.canonic.CanonicCoset.new(column_log).circleDomain();
    var config = try F.FriConfig.init(0, 1, 16);
    config.fold_step = fold_step;
    const width = @typeInfo(@TypeOf(S.zero().toM31Array())).array.len;
    var values: [1 << column_log]S = undefined;
    var prng = std.Random.DefaultPrng.init(520);
    for (0..width) |k| {
        var coefficients: [1 << (column_log - 1)]M = undefined;
        for (&coefficients) |*v| v.* = M.fromU64(prng.random().int(u32));
        const poly = try engine.poly.circle.CircleCoefficients.initBorrowed(&coefficients);
        const eval = try poly.evaluate(a, domain);
        defer a.free(eval.values);
        for (&values, eval.values) |*v, coordinate| {
            var coords = if (k == 0) S.zero().toM31Array() else v.toM31Array();
            coords[k] = coordinate;
            v.* = S.fromM31Array(coords);
        }
    }
    const Column = engine.secure_column.SecureColumnByCoordsFor(S);
    var host_channel = Channel.init();
    var host = try E.FriProver(Host, H, Mix).commit(a, &host_channel, config, domain, try Column.fromSecureSlice(a, &values));
    var reference = try host.decommit(a, &host_channel);
    defer reference.deinit(a);
    Fpga.pairs_processed = 0;
    var device_channel = Channel.init();
    var device = try E.FriProver(Fpga, H, Mix).commit(a, &device_channel, config, domain, try Column.fromSecureSlice(a, &values));
    var output = try device.decommit(a, &device_channel);
    defer output.deinit(a);
    try std.testing.expectEqual(values.len - 2, Fpga.pairs_processed);
    try std.testing.expectEqualDeep(reference.fri_proof.proof, output.fri_proof.proof);
    try std.testing.expectEqual(host_channel.digestBytes(), device_channel.digestBytes());

    for ([_]bool{ false, true }) |corrupt| {
        var receiver_channel = Channel.init();
        var verifier = try F.FriVerifier(H, Mix).commit(a, &receiver_channel, config, output.fri_proof.proof, F.CirclePolyDegreeBound.init(column_log - 1));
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
    std.debug.print("FPGA-SIM width={d} fold_step={d} rtl_pairs={d} verified\n", .{ width, fold_step, Fpga.pairs_processed });
}

test "FRI prover uses the FPGA stream for every circle and line butterfly" {
    inline for (.{ core.fields.qm31.QM31, core.fields.om31.OM31 }) |S| {
        try roundTrip(S, 1);
        try roundTrip(S, 4);
    }
}

test "Cairo register trace uses the RTL backend through the PCS" {
    const cairo = @import("cairo_trace");
    const Fpga = backend.Backend(core.fields.qm31.QM31);
    const config = core.pcs.PcsConfig{ .pow_bits = 0, .fri_config = try core.fri.FriConfig.init(0, 1, 16) };
    Fpga.pairs_processed = 0;
    const path = std.posix.getenv("STWO_FPGA_TRACE") orelse "vectors/cairo_traces/fib.trace";
    const output = try cairo.proveCairoTraceFromFile(Fpga, std.heap.page_allocator, config, path);
    try cairo.verifyCairoTrace(std.heap.page_allocator, config, output.statement, output.proof);
    try std.testing.expect(Fpga.pairs_processed > 0);
    std.debug.print("FPGA-SIM Cairo trace={s} log_rows={d} rtl_pairs={d} verified\n", .{ path, output.statement.log_size, Fpga.pairs_processed });
}
