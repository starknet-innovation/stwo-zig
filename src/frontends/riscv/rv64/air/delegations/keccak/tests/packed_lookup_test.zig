//! Differential tests against the original byte-sliced slot and the AIR tuple tables.
const std = @import("std");
const core = @import("stwo_core");
const pre = @import("stwo_riscv_precompiles").air;
const M = core.fields.m31.M31;
const K = @import("../mod.zig");
const L = K.layout;
const physical = @import("../../../witness.zig").physical;
const a = std.testing.allocator;

test "Keccak packed CPU trace matches the precompile slot for both geometries" {
    var inputs: [5]K.trace.State = undefined;
    var random = std.Random.DefaultPrng.init(542);
    random.random().bytes(std.mem.asBytes(&inputs));
    inputs[0] = @splat(0);
    inputs[1] = @splat(~@as(u64, 0));
    for ([_]L.Geometry{ .pair29, .pair27 }) |geometry| {
        for ([_]usize{ 0, 1, 2, 5 }) |count| {
            const first = core.fields.m31.Modulus - @as(u32, @intCast(@max(1, count)));
            var trace = try K.trace.Trace.initWithLogGeometry(a, inputs[0..count], first, 7, geometry);
            defer trace.deinit();
            var i: usize = 0;
            while (i < count) : (i += 2) {
                const slot = try pre.keccakf_witness.buildSlot(inputs[i], if (i + 1 < count) inputs[i + 1] else null);
                for (0..geometry.rowsPerPair()) |phase| {
                    const logical = i / 2 * geometry.rowsPerPair() + phase;
                    const row = &slot.rows[geometry.phaseColumn(phase)];
                    var expected = K.trace.PackedRow.fromNative(row, first + @as(u32, @intCast(i)));
                    if (geometry == .pair27 and (phase == 0 or phase == 26)) for (&expected.state_a) |*word| {
                        word.* = ~word.*;
                    };
                    try std.testing.expectEqualDeep(expected, trace.metadata[logical]);
                    try std.testing.expectEqualSlices(M, &try expected.expand(), &trace.mainRow(logical));
                }
            }
            const zero = [_]M{M.zero()} ** L.MAIN;
            for (trace.metadata.len..trace.size()) |logical| try std.testing.expectEqualSlices(M, &zero, &trace.mainRow(logical));
        }
    }
}

fn checkCounts(comptime policy: K.batch_policy.Policy) !void {
    var inputs: [3]K.trace.State = undefined;
    var random = std.Random.DefaultPrng.init(0xc0ffee);
    random.random().bytes(std.mem.asBytes(&inputs));
    var t = try K.trace.Trace.initWithLogGeometry(a, &inputs, 17, 6, policy.geometry());
    defer t.deinit();
    const wide = comptime policy.throughputTables();
    var actual = if (wide) try K.throughput_counts.Counts.fromTrace(a, &t) else try K.interaction.Counts.serial(&t);
    defer if (wide) actual.deinit();
    const chi: []u64 = if (wide) actual.chi else &actual.chi;
    const xor5: []u64 = if (wide) actual.xor5 else &actual.xor5;
    // Consume each scalar event from its actual bin. This includes the zero-padded
    // final throughput triple and detects any extra, missing or misrouted count.
    for (0..2) |pair| {
        const start = pair * policy.geometry().rowsPerPair() + @as(usize, if (policy.geometry() == .pair27) 1 else 2);
        for (0..24) |round| {
            var selectors: [24]M = @splat(M.zero());
            selectors[round] = M.one();
            var keys: @import("../packed_row.zig").Indices(wide) = undefined;
            try keys.fill(&t, start + round, &selectors);
            var scalar: @TypeOf(keys) = undefined;
            try scalar.scalar(&t, start + round, &selectors);
            try std.testing.expectEqualDeep(scalar, keys);
            for (scalar.chi) |index| chi[index] = try std.math.sub(u64, chi[index], 1);
            for (scalar.xor5) |index| xor5[index] = try std.math.sub(u64, xor5[index], 1);
        }
    }
    for (chi) |remaining| try std.testing.expectEqual(0, remaining);
    for (xor5) |remaining| try std.testing.expectEqual(0, remaining);
}

test "Keccak packed histograms agree with every scalar table index" {
    try checkCounts(.triple_v2);
    try checkCounts(.throughput_v1);
    try checkCounts(.throughput_r27_v1);
}

test "Keccak packed lookup preserves errors and noncanonical selector behavior" {
    const inputs = [_]K.trace.State{@splat(1)};
    var t = try K.trace.Trace.init(a, &inputs, 1);
    defer t.deinit();
    try t.releaseMain();
    for (0..5) |i| {
        const original = t.metadata[3];
        defer t.metadata[3] = original;
        switch (i) {
            0 => t.metadata[3].state_a[0] ^= 1,
            1 => t.metadata[3].state_b[24] ^= 1 << 63,
            2 => t.metadata[3].parity_a[4] ^= 1 << 63,
            3 => t.metadata[3].flags = 5,
            4 => t.metadata[3].id = core.fields.m31.Modulus,
            else => unreachable,
        }
        const err = if (i < 3) error.InvalidTuple else error.InvalidKeccakMetadata;
        try std.testing.expectError(err, K.interaction.Counts.serial(&t));
        try std.testing.expectError(err, K.throughput_counts.Counts.fromTrace(a, &t));
    }
    const r = physical(2, t.log_size);
    t.fixed[2 * t.size() + r] = M.fromCanonical(2);
    try std.testing.expectError(error.InvalidTuple, K.interaction.Counts.serial(&t));
    try std.testing.expectError(error.InvalidTuple, K.throughput_counts.Counts.fromTrace(a, &t));
    t.fixed[2 * t.size() + r] = M.zero();
    const skipped = try K.interaction.Counts.serial(&t);
    var total: u64 = 0;
    for (skipped.chi) |n| total += n;
    try std.testing.expectEqual(23 * L.STATE, total);
}

test "Keccak packed zero multiplicity checks the second tile and allows retry" {
    var t = try K.tables.Trace.init(a, .chi, &@as([8192]u64, @splat(0)));
    defer t.deinit();
    var channel = core.channel.blake2s.Blake2sChannel{};
    const good = K.equations.Challenges.draw(&channel);
    var bad = good;
    bad.chi.offset = K.equations.Q.zero();
    for (try K.tables.tupleAt(.triple_v2, .chi, 8191), good.chi.coefficients) |v, c| bad.chi.offset = bad.chi.offset.add(c.mulM31(v));
    try std.testing.expectError(error.DivisionByZero, t.generateInteraction(bad));
    try std.testing.expectEqual(0, t.interaction.len);
    try std.testing.expectEqualDeep(K.equations.Q.zero(), try t.generateInteraction(good));
}

test "Keccak packed table LDE restores the top harmonic for arbitrary polynomials" {
    const engine = @import("stwo_prover_engine");
    const cp = engine.air.component_prover;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const alloc = arena.allocator();
    var channel = core.channel.blake2s.Blake2sChannel{};
    const comp = K.component.Component{ .kind = .xor5, .log_size = 10, .challenges = K.equations.Challenges.draw(&channel), .claim = channel.drawSecureFelt() };
    const rc = channel.drawSecureFelt();
    var ps: [12]cp.Poly = undefined;
    var random = std.Random.DefaultPrng.init(550);
    for (&ps) |*p| {
        const c = try alloc.alloc(M, 1024);
        for (c) |*x| x.* = M.fromU64(random.random().int(u32));
        const poly = try engine.poly.circle.CircleCoefficients.initBorrowed(c);
        const lde = try poly.evaluate(alloc, core.poly.circle.canonic.CanonicCoset.new(11).circleDomain());
        p.* = .{ .log_size = 11, .values = lde.values, .coefficients = poly };
    }
    var cols = [_][]const cp.Poly{ ps[0..7], ps[7..8], ps[8..] };
    const trace = cp.Trace{ .polys = .{ .items = &cols } };
    var both: [2]engine.air.accumulation.DomainEvaluationAccumulator = undefined;
    for (&both) |*acc| {
        acc.* = try engine.air.accumulation.DomainEvaluationAccumulator.init(alloc, rc, 12, 2);
        try comp.evaluateConstraintQuotientsOnDomain(&trace, acc);
        for (&ps) |*p| p.values = &.{};
    }
    for (both[0].sub_accumulations[12].?.columns, both[1].sub_accumulations[12].?.columns) |x, y| try std.testing.expectEqualSlices(M, x, y);
}
