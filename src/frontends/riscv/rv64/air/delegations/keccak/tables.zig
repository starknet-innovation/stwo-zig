//! Independently sized exact tables; counts sealed before challenge drawing.
const std = @import("std");
const Storage = @import("../main_storage.zig");
const core = @import("stwo_core");
const M = core.fields.m31.M31;
const Q = core.fields.qm31.QM31;
const physical = @import("../../witness.zig").physical;
const engine = @import("stwo_prover_engine");
const scheduler = engine.lookups.row_work;
const I = @import("interaction.zig");
const C = @import("component.zig");
const E = @import("equations.zig");
const schema = @import("stwo_riscv_precompiles").air.keccakf_tables;
/// Throughput-v1 universes (2^21 five-output chi, 2^16 three-position xor5)
/// are the RV32 authority's tables, reused unchanged.
const throughput = @import("stwo_riscv_precompiles").air.keccakf_throughput_tables;
pub const Policy = E.BatchPolicy;
fn tableOf(kind: C.Kind) @import("batch_policy.zig").Table {
    return if (kind == .chi) .chi else .xor5;
}
/// Exact fixed tuple of table row `i` under `policy`.
pub fn tupleAt(policy: Policy, kind: C.Kind, i: usize) ![6]M {
    if (kind == .permutation) return error.InvalidKeccakTable;
    if (policy.throughputTables()) return throughput.tupleAt(if (kind == .chi) .chi else .xor5, i);
    return schema.tupleAt(if (kind == .chi) .chi else .xor5, i);
}
/// Semantic (non-padding) rows; padded xor5 throughput rows must stay unused.
pub fn semanticRows(policy: Policy, kind: C.Kind) usize {
    if (policy.throughputTables()) return throughput.semanticRows(if (kind == .chi) .chi else .xor5);
    return schema.size(if (kind == .chi) .chi else .xor5);
}
pub const Trace = struct {
    allocator: std.mem.Allocator,
    kind: C.Kind,
    log_size: u32,
    fixed: []M,
    main: []M,
    main_allocator: ?std.mem.Allocator = null,
    owns_main: bool = true,
    multiplicities: []u32 = &.{},
    interaction: []M = &.{},
    policy: Policy = .triple_v2,
    pub fn init(a: std.mem.Allocator, kind: C.Kind, counts: []const u64) !Trace {
        return initWithMainAllocator(a, a, kind, counts);
    }
    pub fn initPolicy(a: std.mem.Allocator, kind: C.Kind, policy: Policy, counts: []const u64) !Trace {
        return buildPolicy(a, .{ .owned = a }, kind, policy, counts);
    }
    pub fn initWithMainAllocator(a: std.mem.Allocator, main_allocator: std.mem.Allocator, kind: C.Kind, counts: []const u64) !Trace {
        return buildPolicy(a, .{ .owned = main_allocator }, kind, .triple_v2, counts);
    }
    pub fn initWithMainBuffer(a: std.mem.Allocator, kind: C.Kind, counts: []const u64, main: []M) !Trace {
        return buildPolicy(a, .{ .borrowed = main }, kind, .triple_v2, counts);
    }
    fn buildPolicy(a: std.mem.Allocator, storage: Storage.Buffer, kind: C.Kind, policy: Policy, counts: []const u64) !Trace {
        if (kind == .permutation or policy == .quartet_v3) return error.InvalidKeccakTable;
        const log = policy.tableLog(tableOf(kind));
        const n = @as(usize, 1) << @intCast(log);
        if (counts.len != n) return error.InvalidKeccakTableCounts;
        const valid = semanticRows(policy, kind);
        var total: u64 = 0;
        for (counts, 0..) |count, i| {
            total = try std.math.add(u64, total, count);
            if (total >= core.fields.m31.Modulus or (count != 0 and i >= valid)) return error.InvalidKeccakTableCounts;
        }
        try storage.validate(n);
        if (storage == .borrowed) try Storage.exclude(&.{.{ .values = storage.borrowed, .cells = n }}, std.mem.sliceAsBytes(counts));
        const fixed = try a.alloc(M, 7 * n);
        errdefer a.free(fixed);
        const multiplicities = try a.alloc(u32, n);
        errdefer a.free(multiplicities);
        const main = try storage.acquire(n);
        errdefer storage.release(main);
        for (multiplicities, counts) |*m, count| m.* = @intCast(count);
        const trace = Trace{ .allocator = a, .kind = kind, .log_size = log, .fixed = fixed, .main = main, .main_allocator = storage.allocator(), .owns_main = storage == .owned, .multiplicities = multiplicities, .policy = policy };
        var init_rows = Fixed{ .trace = &trace };
        const used = scheduler.forEachRange(n, &init_rows, .{ .max_shards = workers(n), .min_rows_per_shard = 32768 });
        for (init_rows.errors[0..used]) |err| if (err) |failure| return failure;
        return trace;
    }
    // The policy, kind and exact power-of-two domain were checked by buildPolicy.
    const Fixed = struct {
        trace: *const Trace,
        errors: [scheduler.MAX_SHARDS]?anyerror = @splat(null),
        pub fn runRange(pass: *@This(), worker: usize, start: usize, end: usize) void {
            const t = pass.trace;
            const n = t.size();
            for (start..end) |r| {
                const i = t.logical(r);
                const tuple = tupleAt(t.policy, t.kind, i) catch |err| {
                    pass.errors[worker] = err;
                    return;
                };
                for (tuple, 0..) |v, c| t.fixed[c * n + r] = v;
                t.fixed[6 * n + r] = M.fromCanonical(@intFromBool(i == 0));
                t.main[r] = M.fromCanonical(t.multiplicities[i]);
            }
        }
    };
    fn workers(n: usize) usize {
        const pool = engine.work_pool.currentScopedPool() orelse return 1;
        if (pool.stackSize() < @import("parallel.zig").MIN_STACK) return 1;
        return @min(scheduler.MAX_SHARDS, pool.workerCount(), @max(1, n / 32768));
    }
    fn logical(self: *const Trace, r: usize) usize {
        return core.utils.circleDomainIndexToCosetIndex(core.utils.bitReverseIndex(r, self.log_size), self.log_size);
    }
    pub fn deinit(self: *Trace) void {
        self.allocator.free(self.fixed);
        if (self.owns_main and self.main.len != 0) (self.main_allocator orelse self.allocator).free(self.main);
        self.allocator.free(self.multiplicities);
        self.allocator.free(self.interaction);
        self.* = undefined;
    }
    pub fn size(self: *const Trace) usize {
        return @as(usize, 1) << @intCast(self.log_size);
    }
    pub fn validateMetadata(self: *const Trace) !void {
        if (self.kind == .permutation or self.policy == .quartet_v3 or self.log_size != self.policy.tableLog(tableOf(self.kind)) or self.multiplicities.len != self.size()) return error.InvalidKeccakTableCounts;
        var total: u64 = 0;
        for (self.multiplicities) |count| {
            total = try std.math.add(u64, total, count);
            if (total >= core.fields.m31.Modulus) return error.InvalidKeccakTableCounts;
        }
    }
    pub fn takeMain(self: *Trace) ![]M {
        return Storage.detachKeccak(self, 1, true);
    }
    pub fn releaseMain(self: *Trace) !void {
        const data = try Storage.detachKeccak(self, 1, false);
        if (self.owns_main) (self.main_allocator orelse self.allocator).free(data);
    }
    pub fn generateInteraction(self: *Trace, challenges: E.Challenges) !Q {
        if (self.interaction.len != 0) return error.KeccakInteractionAlreadyGenerated;
        const n = self.size();
        try self.validateMetadata();
        const data = try self.allocator.alloc(M, 4 * n);
        errdefer self.allocator.free(data);
        const scratch = try self.allocator.alloc(Scratch, workers(n));
        defer self.allocator.free(scratch);
        var pass = Invert{ .trace = self, .ch = if (self.kind == .chi) challenges.chi else challenges.xor5, .scratch = scratch, .data = data };
        const used = scheduler.forEachRange(n / tile, &pass, .{ .max_shards = scratch.len, .min_rows_per_shard = 32768 / tile });
        // Workers cover disjoint physical tiles. Reduce their 256 logical
        // run sums only after joining, then scan in the original order.
        const partial = &scratch[0].partial;
        for (scratch[0..used], 0..) |*part, i| {
            if (part.err) |err| return err;
            if (i != 0) for (partial, part.partial) |*v, delta| {
                v.* = v.add(delta);
            };
        }
        var sum = Q.zero();
        for (0..runs) |i| {
            const lane = core.utils.bitReverseIndex(i, std.math.log2_int(usize, runs));
            const total = partial[lane];
            partial[lane] = sum;
            sum = sum.add(total);
        }
        for (0..n / (2 * runs)) |pair| {
            const start = physical(2 * pair, self.log_size);
            for (partial, 0..) |*prefix, lane| {
                const even = start + 2 * lane;
                inline for (.{ even, n - 1 - even }) |r| {
                    prefix.* = prefix.add(Q.fromM31(data[r], data[n + r], data[2 * n + r], data[3 * n + r]));
                    I.store(data, n, r, 0, prefix.*);
                }
            }
        }
        self.interaction = data;
        return sum;
    }
    const tile = 1024;
    const runs = 256;
    const Scratch = struct {
        values: [tile]Q,
        terms: [tile]Q,
        scales: [tile]M,
        partial: [runs]Q,
        err: ?anyerror,
    };
    const Invert = struct {
        trace: *const Trace,
        ch: E.Lookup,
        scratch: []Scratch,
        data: []M,
        pub fn runRange(pass: *@This(), worker: usize, start: usize, end: usize) void {
            const t = pass.trace;
            const n = t.size();
            const s = &pass.scratch[worker];
            s.err = null;
            @memset(&s.partial, Q.zero());
            for (start..end) |block| {
                const base = block * tile;
                for (&s.values, &s.scales, base..) |*d, *weight, r| {
                    d.* = pass.ch.offset;
                    inline for (pass.ch.coefficients, 0..) |c, j| d.* = d.sub(c.mulM31(t.fixed[j * n + r]));
                    weight.* = M.fromCanonical(t.multiplicities[t.logical(r)]);
                }
                // Invert every denominator, even for a zero multiplicity.
                core.fields.qm31_norm_batch.invertScaledOwned(&s.values, &s.terms, &s.scales) catch |err| {
                    s.err = err;
                    return;
                };
                for (s.terms, base..) |term, r| {
                    const lane = ((if (r & 1 == 0) r else n - 1 - r) >> 1) & (runs - 1);
                    s.partial[lane] = s.partial[lane].add(term);
                    I.store(pass.data, n, r, 0, term);
                }
            }
        }
    };
};
