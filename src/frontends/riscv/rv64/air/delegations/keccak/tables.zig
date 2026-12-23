//! Independently sized exact tables; counts sealed before challenge drawing.
const std = @import("std");
const Storage = @import("../main_storage.zig");
const core = @import("stwo_core");
const M = core.fields.m31.M31;
const Q = core.fields.qm31.QM31;
const physical = @import("../../witness.zig").physical;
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
        // Stream all eight destinations in physical order. Only the count read scatters.
        for (main, 0..) |*out, r| {
            const i = core.utils.circleDomainIndexToCosetIndex(core.utils.bitReverseIndex(r, log), log);
            const tuple = try tupleAt(policy, kind, i);
            for (tuple, 0..) |v, c| fixed[c * n + r] = v;
            fixed[6 * n + r] = M.fromCanonical(@intFromBool(i == 0));
            out.* = M.fromCanonical(multiplicities[i]);
        }
        return .{ .allocator = a, .kind = kind, .log_size = log, .fixed = fixed, .main = main, .main_allocator = storage.allocator(), .owns_main = storage == .owned, .multiplicities = multiplicities, .policy = policy };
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
        const ch = if (self.kind == .chi) challenges.chi else challenges.xor5;
        // Fuse the multiplicity into the inversion. Tile boundaries never
        // reset the logical prefix. Zero weights still check the denominator.
        var scales: [4096]M = undefined;
        const work = try self.allocator.alloc(Q, 2 * @as(usize, @min(n, scales.len)));
        defer self.allocator.free(work);
        // 256 equal logical runs, indexed by the reversed run number.
        // Adjacent even physical rows visit adjacent runs at the same step.
        // The odd partner is its mirror across the whole domain.
        const runs = 256;
        var partial = [_]Q{Q.zero()} ** runs;
        std.debug.assert(n % (2 * runs) == 0);
        var base: usize = 0;
        while (base < n) : (base += scales.len) {
            const len: usize = @min(n - base, scales.len);
            for (work[0..len], scales[0..len], base..) |*d, *weight, r| {
                const i = core.utils.circleDomainIndexToCosetIndex(core.utils.bitReverseIndex(r, self.log_size), self.log_size);
                d.* = ch.offset;
                inline for (ch.coefficients, 0..) |coefficient, c| d.* = d.sub(coefficient.mulM31(self.fixed[c * n + r]));
                weight.* = M.fromCanonical(self.multiplicities[i]);
            }
            const terms = work[len..][0..len];
            try core.fields.qm31_norm_batch.invertScaledOwned(work[0..len], terms, scales[0..len]);
            for (terms, base..) |term, r| {
                const lane = ((if (r & 1 == 0) r else n - 1 - r) >> 1) & (runs - 1);
                partial[lane] = partial[lane].add(term);
                I.store(data, n, r, 0, term);
            }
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
            for (&partial, 0..) |*prefix, lane| {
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
};
