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
const Kind = @import("component.zig").Kind;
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
    const chi_rows = @as(usize, 1) << @intCast(policy.tableLog(.chi));
    const size = chi_rows + (@as(usize, 1) << @intCast(policy.tableLog(.xor5)));
    const inverses = try trace.allocator.alloc(Q, size);
    defer trace.allocator.free(inverses);
    {
        var dictionary_stage = try engine.stage_profile.StageScope.begin(options.recorder, "keccak_interaction_dictionary", "Keccak inverse dictionary");
        defer dictionary_stage.end();
        // Tile denominators, checking even unused rows. Keep the inverses for both waves.
        const ones = [_]M{M.one()} ** 4096;
        const scratch = try trace.allocator.alloc(Q, ones.len);
        defer trace.allocator.free(scratch);
        inline for ([_]Kind{ .chi, .xor5 }, .{ inverses[0..chi_rows], inverses[chi_rows..] }) |kind, output| {
            const lookup = if (kind == .chi) ch.chi else ch.xor5;
            var base: usize = 0;
            while (base < output.len) : (base += scratch.len) {
                const tile = scratch[0..@min(output.len - base, scratch.len)];
                for (tile, base..) |*value, i| {
                    value.* = lookup.offset;
                    inline for (try KT.tupleAt(policy, kind, i), lookup.coefficients) |v, c| value.* = value.sub(c.mulM31(v));
                }
                try core.fields.qm31_norm_batch.invertScaledOwned(tile, output[base..][0..tile.len], ones[0..tile.len]);
            }
        }
    }
    const data = try trace.allocator.alloc(M, policy.interactionCount() * n);
    errdefer trace.allocator.free(data);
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
            inline else => |policy| for (start..end) |logical| try self.fillRow(policy, logical, &sum, self.data, self.trace.size(), physical(logical, self.trace.log_size)),
        }
        return sum;
    }
    pub fn fillPhysical(self: *const Prepared, start: usize, end: usize, offsets: []Q) !void {
        const log = self.trace.log_size;
        switch (self.batch_policy) {
            inline else => |policy| {
                // Stage full lines for throughput and shorter tiles for wider compact profiles.
                const rows = comptime if (policy.throughputTables()) 16 else 4;
                var tile: [rows * policy.interactionCount()]M = undefined;
                var base = start;
                while (base < end) : (base += rows) {
                    const len = @min(rows, end - base);
                    for (0..len) |i| {
                        const logical = core.utils.circleDomainIndexToCosetIndex(core.utils.bitReverseIndex(base + i, log), log);
                        var sum = Q.zero();
                        try self.fillRow(policy, logical, &sum, &tile, rows, i);
                        offsets[logical] = sum;
                    }
                    for (0..policy.interactionCount()) |col| @memcpy(self.data[col * self.trace.size() + base ..][0..len], tile[col * rows ..][0..len]);
                }
            },
        }
    }
    // Preserve every batch boundary, including the partial final group.
    fn fillRow(self: *const Prepared, comptime policy: E.BatchPolicy, logical: usize, sum: *Q, out: []M, stride: usize, pos: usize) !void {
        const width = comptime policy.width();
        const n = self.trace.size();
        const r = physical(logical, self.trace.log_size);
        if (logical >= self.trace.metadata.len) {
            for (0..policy.batches()) |batch| store(out, stride, pos, batch, sum.*);
            return;
        }
        var fixed: [L.FIXED]M = undefined;
        for (&fixed, 0..) |*v, c| v.* = self.trace.fixed[c * n + r];
        // Expand state columns only for active IO. Rounds use headers and packed keys.
        const current = &self.trace.metadata[logical];
        if (current.flags > 3 or current.id >= core.fields.m31.Modulus) return error.InvalidKeccakMetadata;
        var main: [L.MAIN]M = undefined;
        main[L.ACTIVE_A] = M.fromCanonical(current.flags & 1);
        main[L.ACTIVE_B] = M.fromCanonical(current.flags >> 1);
        const state = main[0..L.STATE];
        var row = E.RowFor(M){ .main = &main, .fixed = &fixed, .state_minus_two = state, .state_minus_one = state, .state_plus_one = state, .state_plus_two = state };
        const round = E.roundActiveFor(M, row);
        const chi_rows = @as(usize, 1) << @intCast(policy.tableLog(.chi));
        if (!round.isZero()) {
            var keys: Indices(policy.throughputTables()) = undefined;
            try keys.fill(self.trace, logical, fixed[2..26]);
            if (policy.throughputTables()) for (keys.chi) |index| @prefetch(&self.inverses[index], .{ .rw = .read, .locality = 1, .cache = .data });
            for (0..policy.roundBatches()) |batch| {
                // Four canonical coordinates sum to less than 2^33.
                var accum: @Vector(4, u64) = @splat(0);
                inline for (0..width) |i| {
                    const event = width * batch + i;
                    if (event < policy.lookups()) {
                        const index = if (event < policy.chiLookups()) keys.chi[event] else chi_rows + keys.xor5[event - policy.chiLookups()];
                        const limbs = self.inverses[index].toM31Array();
                        accum += @Vector(4, u64){ limbs[0].v, limbs[1].v, limbs[2].v, limbs[3].v };
                    }
                }
                const p: @Vector(4, u64) = @splat(core.fields.m31.Modulus);
                const folded: @Vector(4, u32) = @truncate((accum & p) + (accum >> @splat(31)));
                const reduced = @min(folded, folded -% @as(@Vector(4, u32), @splat(core.fields.m31.Modulus)));
                const delta = Q.fromM31Array(@bitCast(reduced));
                sum.* = sum.sub(if (round.isOne()) delta else delta.mulM31(round));
                store(out, stride, pos, batch, sum.*);
            }
        } else for (0..policy.roundBatches()) |batch| store(out, stride, pos, batch, sum.*);
        // Each IO plane shares one AIR weight (two planes at R27).
        const split = comptime policy.geometry() == .pair27;
        const entries = comptime policy.ioLookups();
        const weight_a = if (split) E.ioActiveR27For(M, row, 0) else E.ioActiveFor(M, row);
        const weight_b = if (split) E.ioActiveR27For(M, row, L.IO_LANES) else weight_a;
        const any = !weight_a.isZero() or !weight_b.isZero();
        var inverses: [entries]Q = undefined;
        if (any) {
            main = try current.expand();
            const previous = if (split) try self.trace.metadataRow((logical + n - 1) % n) else {};
            if (split) row.state_minus_one = previous[0..L.STATE];
            var denominators: [entries]Q = undefined;
            var weights: [entries]M = undefined;
            for (&denominators, &weights, 0..) |*d, *w, i| {
                w.* = if (i < L.IO_LANES) weight_a else weight_b;
                d.* = if (w.isZero()) Q.one() else self.ch.io.denominatorBase(&if (split) E.ioTupleR27For(M, row, i) else E.ioTupleFor(M, row, i));
            }
            try core.fields.qm31_norm_batch.invertScaledOwned(&denominators, &inverses, &weights);
        }
        for (0..policy.ioBatches()) |batch| {
            const start = batch * width;
            if (any) for (inverses[start..@min(start + width, entries)]) |term| {
                sum.* = sum.add(term);
            };
            store(out, stride, pos, policy.roundBatches() + batch, sum.*);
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
