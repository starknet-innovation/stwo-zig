//! Small authenticated PCS fixture. The receiver owns the mask, layout,
//! security parameters and query schedule. No Ethereum protocol uses this ID.
const std = @import("std");
const core = @import("stwo_core");
const stack = @import("stacked_opening.zig");
const Source = @import("stacked_commitment.zig");
const PolyOps = @import("poly.zig");
const Poly = PolyOps.CircleCoefficients;
const Twiddles = @import("../twiddles.zig");
const Base = core.fields.m31.M31;
const Secure = core.fields.om31.OM31;
const Point = core.circle.CirclePoint(Secure);
const Channel = core.channel.raw_mod_m31.Om31Channel;
const Hash = core.vcs_lifted.blake2_merkle.Blake2sPrefixedMerkleHasher;
const Host = @import("../../pcs/commitment_tree.zig").HostMerkleBackend;
const Tree = Host.MerkleTree(Hash);
const TreeVerifier = core.vcs_lifted.verifier.MerkleVerifierLifted(Hash);
const FRI = core.fri.ForField(Secure);
const Mix = struct {
    pub fn mixRoot(channel: *Channel, root: Hash.Hash) void {
        core.vcs_lifted.blake2_merkle.Blake2sPrefixedMerkleChannel.mixRoot(&channel.inner, root);
    }
};
const Prover = @import("../../fri_family.zig").ForField(Secure).FriProver(Host, Hash, Mix);
const Verifier = FRI.FriVerifier(Hash, Mix);
const Column = @import("../../secure_column.zig").SecureColumnByCoordsFor(Secure);
const alloc = std.testing.allocator;
const width = 8;
const rows = 16;
const degree_log = std.math.log2_int(usize, rows * width);
const domain_log = degree_log + 2;
const domain = core.poly.circle.canonic.CanonicCoset.new(domain_log).circleDomain();
const groups = 5;
const direct_log = domain_log - 2;
const direct_domain = core.poly.circle.canonic.CanonicCoset.new(direct_log).circleDomain();
const Samples = [2][groups * width]Secure;
const Weights = [3][groups]Secure;
const Row = [groups]Base;

fn config() core.fri.FriConfig {
    var c = core.fri.FriConfig.init(0, 2, 15) catch unreachable;
    c.fold_step = 4;
    return c;
}

fn sourceLayout(tree_ordinal: u32) !Source.Layout {
    const logs: [groups * width]u32 = @splat(std.math.log2_int(usize, rows));
    const masks: [logs.len][]const i32 = @splat(&.{ 0, 1 });
    return (try Source.Layout.init(alloc, &logs, &masks, .{
        .air_log = std.math.log2_int(usize, rows),
        .quotient_log = degree_log,
        .blowup_log = domain_log - degree_log,
        .max_width = width,
        .worker_ordinal = 0,
        .tree_ordinal = tree_ordinal,
    })) orelse error.TestLayoutDidNotPack;
}

fn start(channel: *Channel, roots: [2]Hash.Hash, layout: *const Source.Layout) ![2]Point {
    channel.mixU32s(&.{ 0x53544b50, groups, width, rows, domain_log, direct_log, 0, 1 });
    layout.mixInto(channel);
    for (roots) |root| Mix.mixRoot(channel, root);
    const z = try core.circle.randomSecureFieldPointFor(Secure, channel);
    const step = core.poly.circle.canonic.CanonicCoset.new(4).step();
    return .{ z, z.add(.{ .x = Secure.fromBase(step.x), .y = Secure.fromBase(step.y) }) };
}

fn weights(channel: *Channel, samples: *const Samples, direct_sample: Secure) Weights {
    for (samples) |mask| channel.mixFelts(&mask);
    channel.mixFelts(&.{direct_sample});
    var result: Weights = undefined;
    for (&result) |*stage| for (stage) |*alpha| {
        alpha.* = channel.drawSecureFelt();
    };
    return result;
}

fn rawAnswer(opened: Row, alpha: [groups]Secure) Secure {
    var sum = Secure.zero();
    for (opened, alpha) |v, weight| sum = sum.add(weight.mulM31(v));
    return sum;
}

const Opening = Tree.DecommitmentResult;
const Proof = FRI.FriProof(Hash);
fn directPositions(queries: []const usize) ![]usize {
    const projected = try core.pcs.utils.prepareTreeQueryPositions(alloc, queries, domain_log, direct_log);
    defer alloc.free(projected);
    return core.queries.sortedUniquePositions(alloc, projected);
}

fn receive(comptime random_odd: bool, roots: [2]Hash.Hash, samples: *const Samples, direct_sample: Secure, opening: *const Opening, direct_opening: *const Opening, proof: Proof, layout: *const Source.Layout) !void {
    var channel = Channel.init();
    const z = try start(&channel, roots, layout);
    const alpha = weights(&channel, samples, direct_sample);
    const odd_mix = if (random_odd) channel.drawSecureFelt() else Secure.one();
    const direct_raw = channel.drawSecureFelt();
    const direct_deep = channel.drawSecureFelt();
    var verifier = try Verifier.commit(alloc, &channel, config(), proof, FRI.CirclePolyDegreeBound.init(degree_log));
    defer verifier.deinit(alloc);
    const queries = try verifier.sampleQueryPositions(alloc, &channel);
    defer alloc.free(queries);
    var projection = try layout.projectQueries(alloc, queries);
    defer projection.deinit(alloc);
    var auth = try TreeVerifier.init(alloc, roots[0], layout.column_logs);
    defer auth.deinit(alloc);
    try auth.verify(alloc, projection.positions, opening.queried_values, opening.decommitment.decommitment);

    const direct_indices = try directPositions(queries);
    defer alloc.free(direct_indices);
    var direct_auth = try TreeVerifier.init(alloc, roots[1], &.{direct_log});
    defer direct_auth.deinit(alloc);
    try direct_auth.verify(alloc, direct_indices, direct_opening.queried_values, direct_opening.decommitment.decommitment);
    var direct = try stack.Batch.init(alloc, 1, &.{direct_deep}, z[0], &.{direct_sample});
    defer direct.deinit(alloc);

    var first = try stack.Batch.init(alloc, width, &alpha[1], z[0], &samples[0]);
    defer first.deinit(alloc);
    var second = try stack.Batch.init(alloc, width, &alpha[2], z[1], &samples[1]);
    defer second.deinit(alloc);
    var answers: [15]Secure = undefined;
    for (queries, projection.selections, 0..) |i, selected, j| {
        const at = 2 * selected.pair + @intFromBool(selected.odd);
        var opened: Row = undefined;
        var sibling: Row = undefined;
        for (opening.queried_values, &opened, &sibling) |payload, *v, *s| {
            v.* = payload[at];
            s.* = payload[at ^ 1];
        }
        const w = domain.at(core.utils.bitReverseIndex(i, domain_log));
        answers[j] = rawAnswer(opened, alpha[0]).add((try first.answerPair(w, &opened, &sibling)).mixOdd(odd_mix).value).add((try second.answerPair(w, &opened, &sibling)).mixOdd(odd_mix).value);
        const small_index = (i >> (domain_log - direct_log + 1) << 1) | (i & 1);
        const index = std.mem.indexOfScalar(usize, direct_indices, small_index) orelse return error.InvalidQueryShape;
        const small = direct_opening.queried_values[0][index];
        answers[j] = answers[j].add(direct_raw.mulM31(small)).add(try direct.answer(w.repeatedDouble(domain_log - direct_log), &.{small}, &.{small}));
    }
    try verifier.decommit(alloc, answers[0..queries.len]);
}

fn expandQuotient(coefficients: *const Column) !Column {
    var extended = try Column.uninitialized(alloc, domain.size());
    errdefer extended.deinit(alloc);
    for (extended.columns, coefficients.columns) |out, original| @memcpy(out[0..original.len], original);
    var twiddles = try Twiddles.precomputeM31(alloc, domain.half_coset);
    defer Twiddles.deinitM31(alloc, &twiddles);
    try PolyOps.evaluateDyadicExtensionBuffersWithTwiddlesWithPool(&extended.columns, degree_log, domain, .{
        .root_coset = twiddles.root_coset,
        .twiddles = twiddles.twiddles,
        .itwiddles = twiddles.itwiddles,
    }, null);
    return extended;
}

test "stacked Circle width eight authenticates both siblings and verifies a two-mask OM31 FRI proof" {
    try proveAndReceive(false);
    try proveAndReceive(true);
}

fn proveAndReceive(comptime random_odd: bool) !void {
    var layout = try sourceLayout(1);
    defer layout.deinit(alloc);
    try std.testing.expectEqualSlices(u32, &([_]u32{domain_log} ** groups), layout.column_logs);
    var columns: [groups * width][rows]Base = undefined;
    for (&columns, 0..) |*c, j| for (c, 0..) |*v, i| {
        v.* = Base.fromU64((j + 13) * (i + 5) * (i + 101) + 311 * j * j);
    };
    var logical: [groups * width]Poly = undefined;
    for (&columns, &logical) |*column, *polynomial| polynomial.* = try Poly.initBorrowed(column);
    var traces: [groups][1 << domain_log]Base = undefined;
    var trace_columns: [groups][]const Base = undefined;
    for (&traces, &trace_columns, 0..) |*trace, *column, g| {
        var coefficients: [width * rows]Base = undefined;
        try layout.packColumn(g, &logical, &coefficients);
        const packed_poly = try Poly.initBorrowed(&coefficients);
        for (trace, 0..) |*v, i| {
            const p = domain.at(core.utils.bitReverseIndex(i, domain_log));
            v.* = packed_poly.evalAtPointFor(Secure, .{ .x = Secure.fromBase(p.x), .y = Secure.fromBase(p.y) }).toM31Array()[0];
        }
        column.* = trace;
    }
    var tree = try Tree.commit(alloc, &trace_columns);
    defer tree.deinit(alloc);
    const column_bytes = @sizeOf(Base) * domain.size();
    try std.testing.expectError(error.InvalidPackedSourceGeometry, Source.commit(alloc, &layout, &logical, column_bytes - 1));
    var compact = try Source.commit(alloc, &layout, &logical, column_bytes);
    defer compact.deinit(alloc);
    var wide_wave = try Source.commit(alloc, &layout, &logical, groups * column_bytes);
    defer wide_wave.deinit(alloc);
    try std.testing.expectEqual(tree.root(), compact.root());
    try std.testing.expectEqual(tree.root(), wide_wave.root());
    compact.pruneBottomLayers(2);
    // A separate direct tree uses the shorter source domain and one OODS mask.
    var coefficients: [rows]Base = undefined;
    for (&coefficients, 0..) |*v, i| v.* = Base.fromU64(23 * i * i + 101);
    const direct_poly = try Poly.initBorrowed(&coefficients);
    var small_trace: [1 << direct_log]Base = undefined;
    for (&small_trace, 0..) |*v, i| {
        const w = direct_domain.at(core.utils.bitReverseIndex(i, direct_log));
        v.* = direct_poly.evalAtPointFor(Secure, .{ .x = Secure.fromBase(w.x), .y = Secure.fromBase(w.y) }).toM31Array()[0];
    }
    var small_tree = try Tree.commit(alloc, &.{&small_trace});
    defer small_tree.deinit(alloc);
    const roots = [2]Hash.Hash{ tree.root(), small_tree.root() };
    var channel = Channel.init();
    const z = try start(&channel, roots, &layout);
    var samples: Samples = undefined;
    for (z, &samples) |p, *mask| for (columns, mask) |col, *sample| {
        sample.* = (try Poly.initBorrowed(&col)).evalAtPointFor(Secure, p);
    };
    const direct_sample = direct_poly.evalAtPointFor(Secure, z[0]);
    const alpha = weights(&channel, &samples, direct_sample);
    const odd_mix = if (random_odd) channel.drawSecureFelt() else Secure.one();
    const direct_raw = channel.drawSecureFelt();
    const direct_deep = channel.drawSecureFelt();
    const line = try core.constraints.quadraticConjugateLineCoeffs(Secure, z[0], direct_sample, direct_deep);
    var values = try Column.uninitialized(alloc, traces[0].len);
    var owns_values = true;
    defer if (owns_values) values.deinit(alloc);
    var first = try stack.Batch.init(alloc, width, &alpha[1], z[0], &samples[0]);
    defer first.deinit(alloc);
    var second = try stack.Batch.init(alloc, width, &alpha[2], z[1], &samples[1]);
    defer second.deinit(alloc);
    // The coefficient producer emits the sum of the two sign evaluations.
    // Divide by two to match the separately evaluated quotient's framing.
    const half = Secure.fromBase(Base.fromCanonical(1 << 30));
    var first_coefficients = try stack.buildQuotientCoefficients(alloc, &logical, width, &alpha[1], &.{
        .{ .point = z[0], .values = &samples[0], .mix = half },
    }, odd_mix);
    defer first_coefficients.deinit(alloc);
    var second_coefficients = try stack.buildQuotientCoefficients(alloc, &logical, width, &alpha[2], &.{
        .{ .point = z[1], .values = &samples[1], .mix = half },
    }, odd_mix);
    defer second_coefficients.deinit(alloc);
    var first_evaluations = try expandQuotient(&first_coefficients);
    defer first_evaluations.deinit(alloc);
    var second_evaluations = try expandQuotient(&second_coefficients);
    defer second_evaluations.deinit(alloc);
    for (0..traces[0].len / 2) |pair| {
        const i = pair * 2;
        const point = domain.at(core.utils.bitReverseIndex(i, domain_log));
        var even: Row = undefined;
        var odd: Row = undefined;
        for (trace_columns, &even, &odd) |trace, *lhs, *rhs| {
            lhs.* = trace[i];
            rhs.* = trace[i + 1];
        }
        const current = (try first.answerPair(point, &even, &odd)).mixOdd(odd_mix);
        const shifted = (try second.answerPair(point, &even, &odd)).mixOdd(odd_mix);
        const paired = [2]Secure{ current.value.add(shifted.value), current.conjugate.add(shifted.conjugate) };
        for (paired, 0..) |answer, sign| {
            const position = i + sign;
            const w = if (sign == 0) point else point.conjugate();
            var expected = rawAnswer(if (sign == 0) even else odd, alpha[0]);
            for (trace_columns, 0..) |trace, g| {
                for (z, samples, alpha[1..]) |mask_point, mask, coefficient| {
                    const group = mask[g * width ..][0..width];
                    const q = try stack.quotient(w, trace[position], trace[position ^ 1], mask_point, group);
                    const sibling_q = try stack.quotient(w.conjugate(), trace[position ^ 1], trace[position], mask_point, group);
                    expected = expected.add(coefficient[g].mul(q.add(sibling_q).add(q.sub(sibling_q).mul(odd_mix)).mul(half)));
                }
            }
            const raw = rawAnswer(if (sign == 0) even else odd, alpha[0]);
            try std.testing.expectEqual(expected, answer.add(raw));
            const index = (position >> (domain_log - direct_log + 1) << 1) | sign;
            const p = direct_domain.at(core.utils.bitReverseIndex(index, direct_log));
            try std.testing.expectEqual(p, w.repeatedDouble(domain_log - direct_log));
            const v = small_trace[index];
            const d = core.constraints.quadraticLineDenominator(Secure, z[0], p);
            const q = line.c.mulM31(v).sub(line.a.mulM31(p.y)).sub(line.b).mulInner(try d.inv());
            const from_coefficients = first_evaluations.at(position).add(second_evaluations.at(position));
            try std.testing.expectEqual(answer, from_coefficients);
            values.set(position, from_coefficients.add(raw).add(q).add(direct_raw.mulM31(v)));
        }
    }
    owns_values = false; // commit takes ownership, including on errors.
    const prover = try Prover.commit(alloc, &channel, config(), domain, values);
    var result = try prover.decommit(alloc, &channel);
    defer result.deinit(alloc);
    var projection = try layout.projectQueries(alloc, result.query_positions);
    defer projection.deinit(alloc);
    var reference_opening = try tree.decommit(alloc, projection.positions, &trace_columns);
    defer reference_opening.deinit(alloc);
    // The budget is live packing scratch. One physical column must suffice,
    // even when the compact tree has dropped its bottom levels.
    const coefficient_bytes = @sizeOf(Base) * rows * width;
    try std.testing.expectError(error.PackedCoefficientBudget, Source.open(alloc, &layout, &compact, &logical, projection.positions, coefficient_bytes - 1));
    var opening = try Source.open(alloc, &layout, &compact, &logical, projection.positions, coefficient_bytes);
    defer opening.deinit(alloc);
    try std.testing.expectEqualDeep(reference_opening.queried_values, opening.queried_values);
    try std.testing.expectEqualDeep(reference_opening.decommitment.decommitment, opening.decommitment.decommitment);
    const direct_indices = try directPositions(result.query_positions);
    defer alloc.free(direct_indices);
    var direct_opening = try small_tree.decommit(alloc, direct_indices, &.{&small_trace});
    defer direct_opening.deinit(alloc);
    var independent = try sourceLayout(1);
    defer independent.deinit(alloc);
    try receive(random_odd, roots, &samples, direct_sample, &opening, &direct_opening, result.fri_proof.proof, &independent);
    {
        const Pools = @import("../../work_pool.zig");
        var pool: Pools.WorkPool = undefined;
        try pool.initInPlaceWithOptions(.{ .worker_count = 4 });
        defer pool.deinit();
        var binding = try Pools.ScopedPoolBinding.init(&pool);
        defer binding.deinit();
        for ([_]usize{ 1, 2, groups }) |slots| {
            var parallel = try Source.open(alloc, &layout, &compact, &logical, projection.positions, coefficient_bytes * slots);
            defer parallel.deinit(alloc);
            try std.testing.expectEqualDeep(reference_opening.queried_values, parallel.queried_values);
            try std.testing.expectEqualDeep(reference_opening.decommitment.decommitment, parallel.decommitment.decommitment);
        }
    }
    var malformed = logical;
    malformed[malformed.len - 1] = try Poly.initBorrowed(columns[0][0 .. rows / 2]);
    try std.testing.expectError(error.InvalidPackedSourceShape, Source.open(alloc, &layout, &compact, &malformed, projection.positions, coefficient_bytes));

    var wrong_tree = try sourceLayout(2);
    defer wrong_tree.deinit(alloc);
    if (receive(random_odd, roots, &samples, direct_sample, &opening, &direct_opening, result.fri_proof.proof, &wrong_tree)) |_|
        return error.ChangedTreeIdentityAccepted
    else |_| {}

    const small_word = &direct_opening.queried_values[0][0];
    small_word.* = small_word.add(Base.one());
    try std.testing.expectError(error.RootMismatch, receive(random_odd, roots, &samples, direct_sample, &opening, &direct_opening, result.fri_proof.proof, &layout));
    small_word.* = small_word.sub(Base.one());

    for (0..2) |sign| {
        const word = &opening.queried_values[groups - 1][sign];
        word.* = word.add(Base.one());
        try std.testing.expectError(error.RootMismatch, receive(random_odd, roots, &samples, direct_sample, &opening, &direct_opening, result.fri_proof.proof, &layout));
        word.* = word.sub(Base.one());
    }
    // Changing the shifted mask changes the Fiat-Shamir query set.
    samples[1][width + 2] = samples[1][width + 2].add(Secure.one());
    try std.testing.expectError(if (random_odd) error.WitnessTooLong else error.InvalidQueryShape, receive(random_odd, roots, &samples, direct_sample, &opening, &direct_opening, result.fri_proof.proof, &layout));
    samples[1][width + 2] = samples[1][width + 2].sub(Secure.one());
    // Mutate an unqueried FRI witness under the original transcript. The trace
    // authentication still succeeds, so the FRI verifier must reject it.
    const witness = &result.fri_proof.proof.first_layer.fri_witness[0];
    witness.* = witness.add(Secure.one());
    try std.testing.expectError(error.FirstLayerCommitmentInvalid, receive(random_odd, roots, &samples, direct_sample, &opening, &direct_opening, result.fri_proof.proof, &layout));
}
