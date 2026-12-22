//! Column-stitching witness: all row/batch deltas close one circular sum.
const std = @import("std");
const core = @import("stwo_core");
const engine = @import("stwo_prover_engine");
const waves = @import("interaction_parallel.zig");
const M = core.fields.m31.M31;
const Q = core.fields.qm31.QM31;
const L = @import("layout.zig");
const E = @import("equations.zig");
const T = @import("trace.zig");
const physical = @import("../../witness.zig").physical;
const tables = @import("stwo_riscv_precompiles").air.keccakf_tables;
const Indices = @import("packed_row.zig").Indices;
const KT = @import("tables.zig");
pub const Counts = @import("counts.zig").Counts;
pub const CountOptions = @import("counts.zig").Options;
pub const CountProfile = @import("counts.zig").Profile;
pub const Options = struct {
    pool: ?*engine.work_pool.WorkPool = null,
    recorder: ?*engine.stage_profile.Recorder = null,
};
pub fn generate(trace: *T.Trace, ch: E.Challenges) !Q {
    return generateWithOptions(trace, ch, .{ .pool = engine.work_pool.currentScopedPool() });
}
pub fn generateWithOptions(trace: *T.Trace, ch: E.Challenges, options: Options) !Q {
    return generateImpl(trace, ch, options, .{}, .triple_v2);
}
/// Explicit experimental profile entry. Existing source/coordinator APIs always
/// call generateWithOptions and retain triple-v2 geometry and transcript.
pub fn generateForPolicy(trace: *T.Trace, ch: E.Challenges, policy: E.BatchPolicy, options: Options) !Q {
    return generateImpl(trace, ch, options, .{}, policy);
}
fn generateImpl(trace: *T.Trace, ch: E.Challenges, options: Options, faults: waves.Faults, policy: E.BatchPolicy) !Q {
    if (trace.interaction.len != 0) return error.KeccakInteractionAlreadyGenerated;
    try trace.validateMetadata();
    const n = trace.size();
    const workers = try waves.workerCount(n, options.pool);
    // Tables and consumer share this exact qualified tuple encoding. Only the
    // native witness recipe uses the dictionary; AIR/OODS equations are unchanged.
    const chi_rows = @as(usize, 1) << @intCast(policy.tableLog(.chi));
    const xor5_rows = @as(usize, 1) << @intCast(policy.tableLog(.xor5));
    const dictionary_size = chi_rows + xor5_rows;
    const dictionary = try trace.allocator.alloc(Q, 2 * dictionary_size);
    defer trace.allocator.free(dictionary);
    const denominators = dictionary[0..dictionary_size];
    const inverses = dictionary[dictionary_size..];
    {
        var dictionary_stage = try engine.stage_profile.StageScope.begin(options.recorder, "keccak_interaction_dictionary", "Keccak inverse dictionary");
        defer dictionary_stage.end();
        for ([_]tables.Kind{ .chi, .xor5 }) |kind| {
            const offset: usize = if (kind == .chi) 0 else chi_rows;
            const challenges = if (kind == .chi) ch.chi else ch.xor5;
            for (denominators[offset..][0..(if (kind == .chi) chi_rows else xor5_rows)], 0..) |*value, i| {
                const base = if (policy.throughputTables()) try KT.tupleAt(policy, if (kind == .chi) .chi else .xor5, i) else try tables.tupleAt(kind, i);
                var tuple: [6]Q = undefined;
                for (&tuple, base) |*v, b| v.* = Q.fromBase(b);
                value.* = challenges.denominator(&tuple);
            }
        }
        try core.fields.batchInverseInPlace(Q, denominators, inverses);
    }
    const data = try trace.allocator.alloc(M, policy.interactionCount() * n);
    errdefer trace.allocator.free(data);
    if (workers > 1) @import("../../native_output_pages.zig").prepare(data);
    const prepared = Prepared{ .trace = trace, .ch = ch, .inverses = inverses, .data = data, .batch_policy = policy };
    const sum = if (workers == 1) blk: {
        var stage = try engine.stage_profile.StageScope.begin(options.recorder, "keccak_interaction_prefix", "Keccak serial lookup prefix");
        defer stage.end();
        break :blk try prepared.fillRange(0, n);
    } else try waves.generate(&prepared, options.pool.?, workers, options.recorder, faults);
    trace.interaction = data;
    return sum;
}
pub const Prepared = struct {
    batch_policy: E.BatchPolicy = .triple_v2,
    trace: *const T.Trace,
    ch: E.Challenges,
    inverses: []const Q,
    data: []M,
    pub fn fillRange(self: *const Prepared, start: usize, end: usize) !Q {
        var sum = Q.zero();
        switch (self.batch_policy) {
            inline else => |policy| for (start..end) |logical| try self.fillRow(policy, logical, &sum),
        }
        return sum;
    }
    // Histograms and LogUp consume the same checked keys. Keep the event
    // order and every prefix boundary, including the final partial batch.
    fn fillRow(self: *const Prepared, comptime policy: E.BatchPolicy, logical: usize, sum: *Q) !void {
        const width = comptime policy.width();
        const n = self.trace.size();
        const r = physical(logical, self.trace.log_size);
        var fixed: [L.FIXED]M = undefined;
        for (&fixed, 0..) |*v, c| v.* = self.trace.fixed[c * n + r];
        const main = try self.trace.metadataRow(logical);
        const state = main[0..L.STATE];
        var row = E.RowFor(M){ .main = &main, .fixed = &fixed, .state_minus_two = state, .state_minus_one = state, .state_plus_one = state, .state_plus_two = state };
        const round = E.roundActiveFor(M, row);
        const chi_rows = @as(usize, 1) << @intCast(policy.tableLog(.chi));
        if (!round.isZero()) {
            var keys: Indices(policy.throughputTables()) = undefined;
            try keys.fill(self.trace, logical, fixed[2..26]);
            for (0..policy.roundBatches()) |batch| {
                for (0..width) |i| {
                    const event = width * batch + i;
                    if (event >= policy.lookups()) continue;
                    const index = if (event < policy.chiLookups()) keys.chi[event] else chi_rows + keys.xor5[event - policy.chiLookups()];
                    const inverse = self.inverses[index];
                    sum.* = sum.*.sub(if (round.isOne()) inverse else inverse.mulM31(round));
                }
                store(self.data, n, r, batch, sum.*);
            }
        } else for (0..policy.roundBatches()) |batch| store(self.data, n, r, batch, sum.*);
        // Evaluate IO directly in M31. Use the AIR's own accessors for
        // both layouts, including the split A/B weights of the 27-row slot.
        const split = comptime policy.geometry() == .pair27;
        const entries = comptime policy.ioLookups();
        var weights: [entries]M = undefined;
        var any = false;
        for (&weights, 0..) |*w, entry| {
            w.* = if (split) E.ioActiveR27For(M, row, entry) else E.ioActiveFor(M, row);
            any = any or !w.isZero();
        }
        var inverses: [entries]Q = undefined;
        if (any) {
            const previous = if (split) try self.trace.metadataRow((logical + n - 1) % n) else {};
            if (split) row.state_minus_one = previous[0..L.STATE];
            var denominators: [entries]Q = undefined;
            for (&denominators, 0..) |*d, i| {
                if (weights[i].isZero()) {
                    d.* = Q.one();
                    continue;
                }
                const tuple = if (split) E.ioTupleR27For(M, row, i) else E.ioTupleFor(M, row, i);
                d.* = self.ch.io.denominatorBase(&tuple);
            }
            try core.fields.batchInverseInPlace(Q, &denominators, &inverses);
        }
        for (0..policy.ioBatches()) |batch| {
            const start = batch * width;
            if (any) for (start..@min(start + width, entries)) |i| {
                sum.* = sum.*.add(inverses[i].mulM31(weights[i]));
            };
            store(self.data, n, r, policy.roundBatches() + batch, sum.*);
        }
    }
};
pub fn store(data: []M, n: usize, row: usize, secure_column: usize, value: Q) void {
    for (value.toM31Array(), 0..) |v, c| data[(4 * secure_column + c) * n + row] = v;
}

pub const testing = if (@import("builtin").is_test) struct {
    pub const Faults = waves.Faults;
    pub fn generateWithFaults(trace: *T.Trace, ch: E.Challenges, options: Options, faults: Faults) !Q {
        return generateImpl(trace, ch, options, faults, .triple_v2);
    }
    pub fn generatePolicyWithFaults(trace: *T.Trace, ch: E.Challenges, policy: E.BatchPolicy, options: Options, faults: Faults) !Q {
        return generateImpl(trace, ch, options, faults, policy);
    }
} else struct {};
