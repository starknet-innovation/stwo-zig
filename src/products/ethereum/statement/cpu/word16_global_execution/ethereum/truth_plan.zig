//! Truth-family geometry, bounded spans and service-provider selection.
//! CPU declaration planning stays in plan.zig; canonical truth records stay native.
const std = @import("std");
const A = @import("ethereum_frontend_component").rv64_air;
const W = @import("stwo_riscv_cpu_integration").rv64_execution.services.wire;
const ST = @import("stwo_riscv_cpu_integration").rv64_services_types;
const Capture = @import("capture.zig").Owner;
const Canon = @import("stwo_riscv_cpu_integration").rv64_native_schema;

pub const KeccakPolicy = A.crypto.keccak.equations.BatchPolicy;
/// Exact committed MAIN+INTERACTION cells of one Keccak truth proof
/// (permutation at `log` plus both tables), the quantity the cost proxy counts.
pub fn keccakTruthCells(policy: KeccakPolicy, log: u32) u64 {
    const L = A.crypto.keccak.layout;
    const permutation = (@as(u64, L.MAIN) + policy.interactionCount()) << @intCast(log);
    return permutation + (@as(u64, 5) << @intCast(policy.tableLog(.chi))) + (@as(u64, 5) << @intCast(policy.tableLog(.xor5)));
}
/// v3 profile: each truth takes the throughput tables exactly when that is
/// fewer committed cells (log >= 13), batched four per degree-five batch by
/// default (`KeccakTruthOptions.quartet`). v2 never selects them (receiver
/// policy rejects them there).
pub fn keccakTruthPolicy(v3: bool, log: u32) KeccakPolicy {
    return keccakTruthPolicyFor(.{ .v3 = v3 }, log);
}
/// Producer-only Keccak truth selection. The chosen profile is published in
/// the declaration (`W.keccakProfileWord`) and mixed into the truth
/// transcript; the receiver admits any v3 profile it can rebuild.
pub const KeccakTruthOptions = struct {
    v3: bool = false,
    /// Producer geometry preference, not a new AIR or security construction.
    /// Reuse the qualified throughput family for every span on resident GPUs.
    /// The default preserves the cost-minimized mixed-policy native roster.
    uniform_throughput: bool = false,
    /// One physical truth per active family, bounded by existing source caps.
    /// May require a new canonical truth rung and more backend memory.
    one_per_family: bool = false,
    /// Minimize bounded Keccak shard count and coalesce other families.
    coalesce_families: bool = false,
    /// M8 p-truth-split (`STWO_RV64_M8_TRUTH_SPLIT=1`, default off; coalesced
    /// plans only): a family whose single coalesced truth the profile refuses
    /// (source MAX_LOG, V3 shape, or no admissible canonical rung) is split
    /// into consecutive bounded spans instead. Families that fit keep their
    /// single truth, so every plan the profile admits today is unchanged.
    split_families: bool = false,
    /// Bound split spans by the top canonical rung of their family (set when
    /// the producer pads to rungs: strict roster or STWO_RV64_CANON_RUNGS=1).
    rung_bound: bool = false,
    /// Throughput tables cleared four per degree-five batch
    /// (`throughput_quartet_v1`, 456 instead of 608 interaction columns).
    /// v3 default since it proved and fresh-verified a real 4-packet prefix
    /// of block 24,628,607; `false` keeps `throughput_v1`.
    quartet: bool = true,
    /// Quartet batching on the 27-row slot (`throughput_r27_v1`, 480
    /// interaction columns, 27 rows per pair). Requires `quartet`. v3
    /// default since it proved and fresh-verified the real 4-packet prefix
    /// of block 24,628,607 (Keccak-f truth cells 801,177,600 -> 760,799,232).
    r27: bool = true,
    /// Shared producer resource mapping: keep every partition preference on
    /// the actual capture-to-truth path, rather than only in reporting.
    pub fn fromResources(v3: bool, uniform: bool, resources: anytype) KeccakTruthOptions {
        return .{ .v3 = v3, .uniform_throughput = uniform, .one_per_family = if (resources) |r| r.one_truth_per_family else false, .coalesce_families = if (resources) |r| r.coalesce_truth_families else false, .split_families = truthSplitEnabled(), .rung_bound = canonRungsEnabled() };
    }
    pub fn throughput(self: KeccakTruthOptions) KeccakPolicy {
        if (self.quartet and self.r27) return .throughput_r27_v1;
        return if (self.quartet) .throughput_quartet_v1 else .throughput_v1;
    }
};
pub fn envFlag(name: []const u8) bool {
    const flag = std.posix.getenv(name) orelse return false;
    return std.mem.eql(u8, flag, "1");
}
/// `STWO_RV64_M8_TRUTH_SPLIT=1` (default off): see `KeccakTruthOptions.split_families`.
pub fn truthSplitEnabled() bool {
    return envFlag("STWO_RV64_M8_TRUTH_SPLIT");
}
/// Same predicate gkr_main uses to pad declarations to canonical rungs.
pub fn canonRungsEnabled() bool {
    return @import("stwo_riscv_cpu_integration").rv64_native_policy.strictRoster();
}
pub fn keccakTruthPolicyFor(options: KeccakTruthOptions, log: u32) KeccakPolicy {
    if (!options.v3) return .triple_v2;
    const throughput = options.throughput();
    return if (options.uniform_throughput or keccakTruthCells(throughput, log) < keccakTruthCells(.triple_v2, log)) throughput else .triple_v2;
}
/// Smallest log holding `calls` permutations in `geometry` (>= 5).
pub fn keccakLogFor(geometry: A.crypto.keccak.layout.Geometry, calls: u32) u32 {
    return @intCast(std.math.log2_int_ceil(u32, @max(32, ((calls + 1) / 2) * @as(u32, @intCast(geometry.rowsPerPair())))));
}
pub fn truths(a: std.mem.Allocator, captured: *const Capture) ![]W.TruthDeclaration {
    return truthsForProfile(a, captured, false);
}
pub fn truthsForProfile(a: std.mem.Allocator, captured: *const Capture, v3: bool) ![]W.TruthDeclaration {
    return truthsWithOptions(a, captured, .{ .v3 = v3 }, 18);
}
pub fn truthsForKeccakOptions(a: std.mem.Allocator, captured: *const Capture, options: KeccakTruthOptions) ![]W.TruthDeclaration {
    return truthsWithOptions(a, captured, options, 18);
}
/// Producer geometry experiment only; the receiver admits original call spans.
/// The default entry point remains log18. Smaller shards multiply proof leaves.
/// v2 profile (compact Keccak truth): the OM GKR route is v2-only.
pub fn truthsWithKeccakMaxLog(a: std.mem.Allocator, captured: *const Capture, max_log: u32) ![]W.TruthDeclaration {
    return truthsWithOptions(a, captured, .{}, max_log);
}
pub fn truthsForCounts(a: std.mem.Allocator, total: [3]u32, max_log: u32) ![]W.TruthDeclaration {
    var out: std.ArrayList(W.TruthDeclaration) = .{};
    errdefer out.deinit(a);
    try appendKeccakSecp(a, &out, total, max_log, .{});
    return out.toOwnedSlice(a);
}
/// One planned Keccak truth span: `calls` IDs in one proof of `log` rows.
pub const KeccakPiece = struct { calls: u32, log: u32, policy: KeccakPolicy };
pub const KeccakSplit = struct { pieces: [3]KeccakPiece = undefined, len: usize = 0, cells: u64 = std.math.maxInt(u64) };
/// Calls of a full `log` truth in `geometry` (whole pairs).
pub fn keccakCapacity(geometry: A.crypto.keccak.layout.Geometry, log: u32) u32 {
    return @intCast(((@as(usize, 1) << @intCast(log)) / geometry.rowsPerPair()) * 2);
}
/// v3: the cheapest single truth for `calls` (throughput profile in its slot
/// geometry, or the compact truth in 29-row slots), bounded by `max_log`.
pub fn keccakSingle(options: KeccakTruthOptions, calls: u32, max_log: u32) ?KeccakPiece {
    const throughput = options.throughput();
    const tlog = keccakLogFor(throughput.geometry(), calls);
    const clog = keccakLogFor(.pair29, calls);
    var best: ?KeccakPiece = null;
    if (tlog <= max_log) best = .{ .calls = calls, .log = tlog, .policy = throughput };
    if (!options.uniform_throughput and clog <= max_log and (best == null or keccakTruthCells(.triple_v2, clog) <= keccakTruthCells(throughput, tlog))) best = .{ .calls = calls, .log = clog, .policy = .triple_v2 };
    return best;
}
// Price the same padding canonicalTruths installs. Keep raw logs on the
// pieces so admission and unsupported-profile errors stay with their owners.
fn plannedCells(o: KeccakTruthOptions, policy: KeccakPolicy, log: u32) u64 {
    if (o.rung_bound and o.uniform_throughput) {
        for (@import("stwo_riscv_cpu_integration").rv64_native_rungs.TRUTH) |entry| {
            if (entry.family != .truth_keccak or entry.aux != W.keccakProfileWord(policy)) continue;
            for (entry.logs) |height| if (height >= log) return keccakTruthCells(policy, height);
        }
    }
    return keccakTruthCells(policy, log);
}
/// v3 truth sizing of a remainder of at most one full shard: the cheapest
/// split into at most `depth` spans (each but the last a full throughput
/// truth of some log >= 13), counting every proof's tables. Committed cells
/// only; receivers admit any contiguous span roster.
pub fn keccakBestSplit(options: KeccakTruthOptions, calls: u32, max_log: u32, depth: usize) KeccakSplit {
    var best = KeccakSplit{};
    if (keccakSingle(options, calls, max_log)) |piece| {
        best.pieces[0] = piece;
        best.len = 1;
        best.cells = plannedCells(options, piece.policy, piece.log);
    }
    if (depth <= 1) return best;
    const throughput = options.throughput();
    var log: u32 = 13;
    while (log <= max_log) : (log += 1) {
        const capacity = keccakCapacity(throughput.geometry(), log);
        if (capacity == 0 or capacity >= calls) break;
        const rest = keccakBestSplit(options, calls - capacity, max_log, depth - 1);
        if (rest.len == 0) continue;
        const cells = plannedCells(options, throughput, log) + rest.cells;
        if (cells < best.cells or (options.rung_bound and options.uniform_throughput and cells == best.cells and rest.len + 1 < best.len)) {
            best.cells = cells;
            best.pieces[0] = .{ .calls = capacity, .log = log, .policy = throughput };
            @memcpy(best.pieces[1..][0..rest.len], rest.pieces[0..rest.len]);
            best.len = 1 + rest.len;
        }
    }
    return best;
}
pub fn appendKeccakSecp(a: std.mem.Allocator, out: *std.ArrayList(W.TruthDeclaration), total: [3]u32, max_log: u32, options: KeccakTruthOptions) !void {
    const full_pairs = options.v3 and options.uniform_throughput and options.coalesce_families and !options.rung_bound;
    if (max_log < 16 or max_log > 19 or (max_log == 19 and !full_pairs)) return error.UnsupportedEthereumKeccakShardLog;
    if (options.v3) return appendKeccakV3(a, out, total, max_log, options);
    // Keep full shard lengths even so partitioning preserves paired slots.
    const max_keccak: u32 = ((@as(u32, 1) << @intCast(max_log)) / A.crypto.keccak.layout.ROWS_PER_PAIR) * 2;
    var next: u32 = 1;
    while (next <= total[0]) {
        // Explicit u32: @min with a comptime bound narrows to u15, and the row
        // product below then wraps (latent: logs below 18 were under-sized).
        const calls: u32 = @min(max_keccak, total[0] - next + 1);
        const log: u32 = if (calls > max_keccak / 2) max_log else @intCast(std.math.log2_int_ceil(u32, @max(32, ((calls + 1) / 2) * 29)));
        try out.append(a, .{ .family = .keccak, .first_id = next, .calls = calls, .logs = .{ log, W.keccakProfileWord(keccakTruthPolicyFor(options, log)) } });
        next = try std.math.add(u32, next, calls);
    }
    try appendSecp(a, out, total, options.v3);
}
/// v3 Keccak truths: full shards of the throughput profile's slot geometry,
/// then fit the remainder into one recursive leaf when coalescing. The
/// native-only policy minimizes committed cells across up to three spans.
pub fn appendKeccakV3(a: std.mem.Allocator, out: *std.ArrayList(W.TruthDeclaration), total: [3]u32, max_log: u32, options: KeccakTruthOptions) !void {
    // Keep full shard lengths even so partitioning preserves paired slots.
    const throughput = options.throughput();
    const leaf_log = @min(max_log, 18);
    const max_keccak = keccakCapacity(throughput.geometry(), leaf_log);
    // Above log17 capacity the second shard already pays for log18.
    // Pair only on the flat split route, without adding permutation rows.
    const second_min = if (max_log == 19 and options.split_families) keccakCapacity(throughput.geometry(), 17) + 1 else max_keccak;
    var next: u32 = 1;
    while (next <= total[0]) {
        const remaining = total[0] - next + 1;
        if (max_log == 19 and remaining >= max_keccak + second_min) {
            const calls: u32 = @min(remaining, 2 * max_keccak);
            try A.crypto.keccak.layout.validateGeometryFor(throughput.geometry(), calls, next, max_log);
            _ = try A.crypto.keccak.layout.admitRoster(&.{calls}, &.{});
            try out.append(a, .{ .family = .keccak, .first_id = next, .calls = calls, .logs = .{ max_log, W.keccakProfileWord(throughput) } });
            next = try std.math.add(u32, next, calls);
            continue;
        }
        if (remaining > max_keccak) {
            try out.append(a, .{ .family = .keccak, .first_id = next, .calls = max_keccak, .logs = .{ leaf_log, W.keccakProfileWord(keccakTruthPolicyFor(options, leaf_log)) } });
            next = try std.math.add(u32, next, max_keccak);
            continue;
        }
        // Never buy padded-cell savings with extra recursive leaves. Keep
        // the original declaration on ties to avoid needless class churn.
        var raw = options;
        raw.rung_bound = false;
        var split = keccakBestSplit(raw, remaining, leaf_log, if (options.coalesce_families) 1 else 3);
        if (options.rung_bound and options.uniform_throughput and split.len > 1) {
            const candidate = keccakBestSplit(options, remaining, leaf_log, split.len);
            var cost: u64 = 0;
            for (split.pieces[0..split.len]) |piece| cost += plannedCells(options, piece.policy, piece.log);
            if (candidate.cells < cost or (candidate.cells == cost and candidate.len < split.len)) split = candidate;
        }
        if (split.len == 0) return error.EthereumTruthCapacityExceeded;
        for (split.pieces[0..split.len]) |piece| {
            try A.crypto.keccak.layout.validateGeometryFor(piece.policy.geometry(), piece.calls, next, piece.log);
            try out.append(a, .{ .family = .keccak, .first_id = next, .calls = piece.calls, .logs = .{ piece.log, W.keccakProfileWord(piece.policy) } });
            next = try std.math.add(u32, next, piece.calls);
        }
    }
    try appendSecp(a, out, total, options.v3);
}
pub fn appendSecp(a: std.mem.Allocator, out: *std.ArrayList(W.TruthDeclaration), total: [3]u32, v3: bool) !void {
    for (1..3) |family| {
        const kind: A.crypto.secp256k1.program.Kind = if (family == 1) .add else .double;
        const program = A.crypto.secp256k1.program.get(kind);
        var next: u32 = 1;
        // v3: the row profile wherever it commits fewer cells than the RCB
        // providers for the same span (always, beyond tiny call counts).
        if (v3 and total[family] != 0) {
            const row_capacity: u32 = (@as(u32, 1) << @intCast(SecpRow.MAX_LOG)) - 1;
            var rows: std.ArrayList(W.TruthDeclaration) = .{};
            defer rows.deinit(a);
            var row_cells: u64 = 0;
            var rcb_cells: u64 = 0;
            var at: u32 = 1;
            while (at <= total[family]) {
                const calls = try secpRowSpan(kind, @min(row_capacity, total[family] - at + 1));
                const log = try SecpRow.logSize(kind, calls);
                try rows.append(a, .{ .family = @enumFromInt(family), .first_id = at, .calls = calls, .logs = .{ log, SecpRow.PROFILE_WORD } });
                row_cells += SecpRow.cells(kind, log);
                at = try std.math.add(u32, at, calls);
            }
            rcb_cells = try secpRcbCells(kind, total[family]);
            if (row_cells < rcb_cells) {
                try out.appendSlice(a, rows.items);
                continue;
            }
        }
        while (next <= total[family]) {
            // Bound product and linear workers separately; real call counts
            // select shape without constraining CPU geometry to provider size.
            const capacity = @min(((1 << 18) - 1) / program.rows(true), ((1 << 18) - 1) / program.rows(false));
            const calls: u32 = @intCast(@min(capacity, total[family] - next + 1));
            if (calls == 0) return error.EthereumTruthCapacityExceeded;
            const logs = [2]u32{ try A.crypto.secp256k1.layout.logSize(.product, program, calls), try A.crypto.secp256k1.layout.logSize(.linear, program, calls) };
            try out.append(a, .{ .family = @enumFromInt(family), .first_id = next, .calls = calls, .logs = logs });
            next = try std.math.add(u32, next, calls);
        }
    }
}
pub const SecpRow = @import("stwo_riscv_cpu_integration").rv64_execution.services.secp.row_roster;
/// Calls of the next row span out of `remaining` (<= capacity): one padded
/// power of two, unless splitting at the next smaller one (head of
/// 2^(log-1) - 1 calls, its own padding row included) and covering the rest
/// separately commits at least 1/8 fewer cells. Padding only: every call is
/// still covered exactly once, in order.
pub fn secpRowSpan(kind: A.crypto.secp256k1.program.Kind, remaining: u32) !u32 {
    const log = try SecpRow.logSize(kind, remaining);
    if (log <= A.crypto.curves.layout.MIN_LOG) return remaining;
    const head: u32 = (@as(u32, 1) << @intCast(log - 1)) - 1;
    if (head >= remaining) return remaining;
    const split = SecpRow.cells(kind, log - 1) + SecpRow.cells(kind, try SecpRow.logSize(kind, remaining - head));
    return if (8 * split <= 7 * SecpRow.cells(kind, log)) head else remaining;
}
/// Committed MAIN+INTERACTION cells of the RCB product/linear/BYTE truths
/// covering `calls` (the spans the v2 planner emits).
pub fn secpRcbCells(kind: A.crypto.secp256k1.program.Kind, calls_total: u32) !u64 {
    const S = A.crypto.secp256k1;
    const program = S.program.get(kind);
    const policy = @import("stwo_riscv_cpu_integration").rv64_execution.services.secp.roster.TruthSetup.byte_policy;
    const capacity = @min(((1 << 18) - 1) / program.rows(true), ((1 << 18) - 1) / program.rows(false));
    var cells: u64 = 0;
    var at: u64 = 0;
    while (at < calls_total) {
        const calls: usize = @intCast(@min(capacity, calls_total - at));
        const lp = try S.layout.logSize(.product, program, calls);
        const ll = try S.layout.logSize(.linear, program, calls);
        cells += (@as(u64, S.layout.main(.product) + S.layout.interactionFor(.product, policy)) << @intCast(lp)) + (@as(u64, S.layout.main(.linear) + S.layout.interactionFor(.linear, policy)) << @intCast(ll)) + 9 * 256;
        at += calls;
    }
    return cells;
}
pub fn truthsWithOptions(a: std.mem.Allocator, captured: *const Capture, options: KeccakTruthOptions, max_log: u32) ![]W.TruthDeclaration {
    var total: [ST.FAMILIES]u32 = @splat(0);
    const advice = &captured.advice;
    for (advice.keccak, advice.secp, advice.sha256, advice.arith256_mod, advice.curves, advice.sponge) |keccak, secp, sha256, arith, curves, sponge| {
        // Sponge permutations follow the plain Keccak calls in one ID range.
        const spans = [_]usize{ keccak.len + sponge.inputs.len, secp[0].len, secp[1].len, sha256.len, arith.len };
        for (spans, total[0..ST.FIRST_CURVE]) |calls, *sum| sum.* = try std.math.add(u32, sum.*, std.math.cast(u32, calls) orelse return error.Overflow);
        for (curves, total[ST.FIRST_CURVE..]) |calls, *sum| sum.* = try std.math.add(u32, sum.*, std.math.cast(u32, calls.len) orelse return error.Overflow);
    }
    return truthsForServiceCounts(a, total, options, max_log);
}

/// Plan service proofs from ordered family totals. Keccak includes both
/// direct calls and sponge permutations. The same rules apply to either
/// capture source; the receiver checks coverage against the proved claims.
pub fn truthsForServiceCounts(a: std.mem.Allocator, total: [ST.FAMILIES]u32, options: KeccakTruthOptions, max_log: u32) ![]W.TruthDeclaration {
    if (options.one_per_family and options.coalesce_families) return error.ConflictingTruthFamilyPlans;
    if (options.one_per_family) return oneTruthPerFamily(a, total, options);
    if (options.coalesce_families) return coalesceTruthFamilies(a, total, options, max_log);
    var out: std.ArrayList(W.TruthDeclaration) = .{};
    errdefer out.deinit(a);
    try appendKeccakSecp(a, &out, total[0..3].*, max_log, options);
    // SHA-256, modular arithmetic and curves all reserve one padding row.
    for (ST.V3) |family| {
        const count = total[@intFromEnum(family)];
        const capacity = (@as(u32, 1) << @intCast(sourceMaxLog(family))) - 1;
        var next: u32 = 1;
        while (next <= count) {
            const calls: u32 = @min(capacity, count - next + 1);
            try out.append(a, .{ .family = family, .first_id = next, .calls = calls, .logs = try nonKeccakLogs(family, calls) });
            next = try std.math.add(u32, next, calls);
        }
    }
    return out.toOwnedSlice(a);
}
/// Start each family at ID 1. Fail admission rather than silently splitting.
pub fn oneTruthPerFamily(a: std.mem.Allocator, total: [@import("stwo_riscv_cpu_integration").rv64_services_types.FAMILIES]u32, options: KeccakTruthOptions) ![]W.TruthDeclaration {
    if (!options.v3) return error.OneTruthPerFamilyRequiresV3;
    var out: std.ArrayList(W.TruthDeclaration) = .empty;
    errdefer out.deinit(a);
    for (std.enums.values(ST.Family), total) |family, calls| {
        if (calls == 0) continue;
        const logs: [2]u32 = switch (family) {
            .keccak => block: {
                if (calls > keccakCapacity(options.throughput().geometry(), 22)) return error.OneTruthPerFamilySourceCapacity;
                const piece = keccakSingle(options, calls, 22) orelse return error.OneTruthPerFamilySourceCapacity;
                break :block .{ piece.log, W.keccakProfileWord(piece.policy) };
            },
            else => try nonKeccakLogs(family, calls),
        };
        const declaration = W.TruthDeclaration{ .family = family, .first_id = 1, .calls = calls, .logs = logs };
        try @import("stwo_riscv_cpu_integration").rv64_execution.services.scope.truthDeclaration(declaration);
        try out.append(a, declaration);
    }
    return out.toOwnedSlice(a);
}
/// Wire logs of one non-Keccak V3 truth over `calls` (the single-truth sizing
/// of `oneTruthPerFamily`; source caps return OneTruthPerFamilySourceCapacity).
pub fn nonKeccakLogs(family: @import("stwo_riscv_cpu_integration").rv64_services_types.Family, calls: u32) ![2]u32 {
    const log = switch (family) {
        .keccak => return error.NotV3Truth,
        .add, .double => return .{ try SecpRow.logSize(if (family == .add) .add else .double, calls), SecpRow.PROFILE_WORD },
        .sha256 => try A.crypto.sha256.layout.logSize(calls),
        .arith256_mod => try A.crypto.arith256.layout.logSize(calls),
        else => return .{ try @import("stwo_riscv_cpu_integration").rv64_execution.services.curves.roster.logSize(ST.curveOp(family).?, calls), 0 },
    };
    if (log > sourceMaxLog(family)) return error.OneTruthPerFamilySourceCapacity;
    return .{ log, 0 };
}
/// Source cap (roster MAX_LOG) of one V3 truth of `family`.
pub fn sourceMaxLog(family: @import("stwo_riscv_cpu_integration").rv64_services_types.Family) u32 {
    return switch (family) {
        .keccak => 22,
        .sha256 => @import("stwo_riscv_cpu_integration").rv64_execution.services.sha256.roster.MAX_LOG,
        .arith256_mod => @import("stwo_riscv_cpu_integration").rv64_execution.services.arith256.roster.MAX_LOG,
        .add, .double => SecpRow.MAX_LOG,
        else => @import("stwo_riscv_cpu_integration").rv64_execution.services.curves.roster.MAX_LOG,
    };
}
/// Top canonical rung log of `family` with wire aux `aux` (null: no entry).
pub fn topRungLog(table: anytype, family: @import("stwo_riscv_cpu_integration").rv64_services_types.Family, aux: u32) ?u32 {
    const canon = Canon.Family.truth(family);
    for (table.TRUTH) |e| {
        if (e.family == canon and e.aux == aux) return e.logs[e.logs.len - 1];
    }
    return null;
}
/// Return the single D2 declaration when capacity, shape and rung checks pass.
pub fn admittedSingle(family: @import("stwo_riscv_cpu_integration").rv64_services_types.Family, calls: u32, rung_bound: bool) ?W.TruthDeclaration {
    const logs = nonKeccakLogs(family, calls) catch return null;
    const declaration = W.TruthDeclaration{ .family = family, .first_id = 1, .calls = calls, .logs = logs };
    @import("stwo_riscv_cpu_integration").rv64_execution.services.scope.truthDeclaration(declaration) catch return null;
    if (rung_bound) {
        const top = topRungLog(@import("stwo_riscv_cpu_integration").rv64_native_rungs, family, logs[1]) orelse return null;
        if (logs[0] > top) return null;
    }
    return declaration;
}
/// Cover IDs 1..calls in order with admitted V3 spans. Reserve one padding
/// row per span and size the tail at its smallest log.
pub fn appendSplitFamily(a: std.mem.Allocator, out: *std.ArrayList(W.TruthDeclaration), family: @import("stwo_riscv_cpu_integration").rv64_services_types.Family, calls: u32, rung_bound: bool) !void {
    var cap = sourceMaxLog(family);
    if (rung_bound) {
        // Every non-Keccak V3 truth has wire aux 0.
        const top = topRungLog(@import("stwo_riscv_cpu_integration").rv64_native_rungs, family, 0) orelse return error.CanonFamilyMissing;
        cap = @min(cap, top);
    }
    const capacity: u32 = (@as(u32, 1) << @intCast(cap)) - 1;
    var next: u32 = 1;
    while (next <= calls) {
        const span = @min(capacity, calls - next + 1);
        const logs = try nonKeccakLogs(family, span);
        const declaration = W.TruthDeclaration{ .family = family, .first_id = next, .calls = span, .logs = logs };
        try @import("stwo_riscv_cpu_integration").rv64_execution.services.scope.truthDeclaration(declaration);
        try out.append(a, declaration);
        next = try std.math.add(u32, next, span);
    }
}
/// Preserve Keccak's admitted bounded shards; combine each other family into
/// one physical proof. This explicit partial plan does not claim one Keccak proof.
pub fn coalesceTruthFamilies(a: std.mem.Allocator, total: [@import("stwo_riscv_cpu_integration").rv64_services_types.FAMILIES]u32, options: KeccakTruthOptions, max_log: u32) ![]W.TruthDeclaration {
    if (!options.v3) return error.OneTruthPerFamilyRequiresV3;
    var out: std.ArrayList(W.TruthDeclaration) = .empty;
    errdefer out.deinit(a);
    try appendKeccakSecp(a, &out, .{ total[0], 0, 0 }, max_log, options);
    if (options.split_families) {
        // Keep receiver order and split only if a single proof is inadmissible.
        for (std.enums.values(ST.Family)[1..], total[1..]) |family, calls| {
            if (calls == 0) continue;
            if (admittedSingle(family, calls, options.rung_bound)) |declaration| {
                try out.append(a, declaration);
            } else try appendSplitFamily(a, &out, family, calls, options.rung_bound);
        }
        return out.toOwnedSlice(a);
    }
    var remainder = total;
    remainder[0] = 0;
    const rest = try oneTruthPerFamily(a, remainder, options);
    defer a.free(rest);
    try out.appendSlice(a, rest);
    return out.toOwnedSlice(a);
}

test "strict Keccak tails charge canonical padding before choosing recursive leaves" {
    const strict = KeccakTruthOptions{ .v3 = true, .uniform_throughput = true, .rung_bound = true };
    const p = strict.throughput();
    const large = keccakBestSplit(strict, 15906, 18, 3);
    try std.testing.expectEqual(1, large.len);
    try std.testing.expectEqual(keccakTruthCells(p, 18), large.cells);
    const small = keccakBestSplit(strict, 1261, 18, 3);
    try std.testing.expectEqual(2, small.len);
    try std.testing.expectEqual(2 * keccakTruthCells(p, 14), small.cells);
    try std.testing.expectEqual(keccakTruthCells(p, 16), keccakBestSplit(strict, 1261, 18, 1).cells);
    var tail: std.ArrayList(W.TruthDeclaration) = .empty;
    defer tail.deinit(std.testing.allocator);
    try appendKeccakV3(std.testing.allocator, &tail, .{ 3358, 0, 0 }, 18, strict);
    try std.testing.expectEqual(1, tail.items.len);
    try std.testing.expectEqual(3358, tail.items[0].calls);
}
test "resident Keccak pairs preserve coverage and combine equally padded tails only on the split route" {
    const a = std.testing.allocator;
    var o = KeccakTruthOptions{ .v3 = true, .uniform_throughput = true, .coalesce_families = true };
    const geometry = o.throughput().geometry();
    const cap = keccakCapacity(geometry, 18);
    const half = keccakCapacity(geometry, 17);
    try std.testing.expect(keccakTruthCells(o.throughput(), 19) < 2 * keccakTruthCells(o.throughput(), 18));
    for ([_]bool{ false, true }) |split| {
        o.split_families = split;
        for ([_]u32{ 0, 1, cap, cap + 1, cap + half - 1, cap + half, cap + half + 1, 2 * cap - 1, 2 * cap, 2 * cap + 1, 3 * cap + half + 1, 4 * cap + 5259, 11 * cap - 1 }) |n| {
            const calls = [_]u32{n} ++ [_]u32{0} ** (ST.FAMILIES - 1);
            const base = try truthsForServiceCounts(a, calls, o, 18);
            defer a.free(base);
            const merged = try truthsForServiceCounts(a, calls, o, 19);
            defer a.free(merged);
            var consumed: usize = 0;
            var next: u32 = 1;
            for (merged) |d| {
                const first = base[consumed];
                consumed += 1;
                try std.testing.expectEqual(next, d.first_id);
                try A.crypto.keccak.layout.validateGeometryFor(geometry, d.calls, next, d.logs[0]);
                _ = try A.crypto.keccak.layout.admitRoster(&.{d.calls}, &.{});
                if (consumed < base.len and (base[consumed].calls == cap or (split and base[consumed].logs[0] == 18))) {
                    try std.testing.expectEqualDeep([2]u32{ 19, first.logs[1] }, d.logs);
                    try std.testing.expectEqual(cap, first.calls);
                    try std.testing.expectEqual(cap + base[consumed].calls, d.calls);
                    consumed += 1;
                } else try std.testing.expectEqualDeep(first, d);
                next += d.calls;
            }
            try std.testing.expectEqual(n + 1, next);
            try std.testing.expectEqual(base.len, consumed);
            try std.testing.expectEqual(base.len - n / (2 * cap) - @intFromBool(split and n % (2 * cap) > cap + half), merged.len);
        }
    }
    const pair = [_]u32{2 * cap} ++ [_]u32{0} ** (ST.FAMILIES - 1);
    try std.testing.expectError(error.UnsupportedEthereumKeccakShardLog, truthsForServiceCounts(a, pair, .{}, 19));
    try std.testing.expectError(error.UnsupportedEthereumKeccakShardLog, truthsForServiceCounts(a, pair, o, 20));
    o.rung_bound = true;
    try std.testing.expectError(error.UnsupportedEthereumKeccakShardLog, truthsForServiceCounts(a, pair, o, 19));
}

test "keccak truth plan sizes prefixes below the log18 bound without u15 wrap" {
    const calls: u32 = 3934;
    try std.testing.expectEqual(@as(u32, 16), try A.crypto.keccak.layout.logSize(@as(u32, @min(((1 << 18) / 29) * 2, calls))));
}
test "v3 keccak truth takes the throughput tables exactly where they commit fewer cells" {
    try std.testing.expectEqual(KeccakPolicy.triple_v2, keccakTruthPolicy(false, 18));
    try std.testing.expectEqual(KeccakPolicy.triple_v2, keccakTruthPolicy(true, 12));
    try std.testing.expectEqual(KeccakPolicy.throughput_v1, keccakTruthPolicyFor(.{ .v3 = true, .quartet = false }, 13));
    try std.testing.expectEqual(KeccakPolicy.throughput_v1, keccakTruthPolicyFor(.{ .v3 = true, .quartet = false }, 18));
    // v3 default: the quartet batching of the same tables on the 27-row slot.
    try std.testing.expectEqual(KeccakPolicy.throughput_r27_v1, keccakTruthPolicy(true, 13));
    try std.testing.expectEqual(KeccakPolicy.throughput_r27_v1, keccakTruthPolicy(true, 18));
    try std.testing.expectEqual(KeccakPolicy.throughput_quartet_v1, keccakTruthPolicyFor(.{ .v3 = true, .r27 = false }, 18));
    // log18: 2^18 x (1923 + 2596) + 5 x (2^13 + 2^10) vs 2^18 x 2531 + 5 x (2^21 + 2^16).
    try std.testing.expectEqual(@as(u64, 1_184_674_816), keccakTruthCells(.triple_v2, 18));
    try std.testing.expectEqual(@as(u64, 674_299_904), keccakTruthCells(.throughput_v1, 18));
}
test "r27 keccak truth plan cuts shards in 27-row slots and keeps the compact truth for small spans" {
    const r27 = KeccakTruthOptions{ .v3 = true, .r27 = true };
    try std.testing.expectEqual(KeccakPolicy.throughput_r27_v1, keccakTruthPolicyFor(r27, 18));
    try std.testing.expectEqual(KeccakPolicy.triple_v2, keccakTruthPolicyFor(r27, 12));
    // r27 requires the quartet batching.
    try std.testing.expectEqual(KeccakPolicy.throughput_v1, keccakTruthPolicyFor(.{ .v3 = true, .quartet = false, .r27 = true }, 18));
    // log18: 2^18 x (1923 + 480) + 5 x (2^21 + 2^16).
    try std.testing.expectEqual(@as(u64, 640_745_472), keccakTruthCells(.throughput_r27_v1, 18));
    // The prefix of block 24,628,607: 22,385 IDs -> 19,418 (log18), then the
    // 2,967-call remainder split as 606 (full log13) + 2,361 (log15):
    // 760,799,232 cells instead of 809,041,920 for one log16 remainder.
    var out: std.ArrayList(W.TruthDeclaration) = .{};
    defer out.deinit(std.testing.allocator);
    try appendKeccakSecp(std.testing.allocator, &out, .{ 22_385, 0, 0 }, 18, r27);
    try std.testing.expectEqual(@as(usize, 3), out.items.len);
    try std.testing.expectEqual(@as(u32, 19_418), out.items[0].calls);
    try std.testing.expectEqualDeep([2]u32{ 18, W.KECCAK_THROUGHPUT_R27_WORD }, out.items[0].logs);
    try std.testing.expectEqual(@as(u32, 19_419), out.items[1].first_id);
    try std.testing.expectEqual(@as(u32, 606), out.items[1].calls);
    try std.testing.expectEqualDeep([2]u32{ 13, W.KECCAK_THROUGHPUT_R27_WORD }, out.items[1].logs);
    try std.testing.expectEqual(@as(u32, 20_025), out.items[2].first_id);
    try std.testing.expectEqual(@as(u32, 2_361), out.items[2].calls);
    try std.testing.expectEqualDeep([2]u32{ 15, W.KECCAK_THROUGHPUT_R27_WORD }, out.items[2].logs);
    var total_cells: u64 = 0;
    for (out.items) |d| {
        try A.crypto.keccak.layout.validateGeometryFor(.pair27, d.calls, d.first_id, d.logs[0]);
        total_cells += keccakTruthCells(.throughput_r27_v1, d.logs[0]);
    }
    try std.testing.expectEqual(@as(u64, 760_799_232), total_cells);
    try std.testing.expect(total_cells < keccakTruthCells(.throughput_r27_v1, 18) + keccakTruthCells(.throughput_r27_v1, 16));
    // A small span takes the compact truth sized in its own (29-row) slots.
    out.clearRetainingCapacity();
    try appendKeccakSecp(std.testing.allocator, &out, .{ 140, 0, 0 }, 18, r27);
    try std.testing.expectEqualDeep([2]u32{ 11, 0 }, out.items[0].logs);
    try A.crypto.keccak.layout.validateGeometry(140, 1, 11);
    // 292 calls: 146 x 27 = 3,942 rows fit log12, 146 x 29 = 4,234 do not;
    // r27 at log12 (20.6 M cells) beats compact at log13 (37.1 M).
    out.clearRetainingCapacity();
    try appendKeccakSecp(std.testing.allocator, &out, .{ 292, 0, 0 }, 18, r27);
    try std.testing.expectEqualDeep([2]u32{ 12, W.KECCAK_THROUGHPUT_R27_WORD }, out.items[0].logs);
    try std.testing.expectError(error.InvalidKeccakComponentGeometry, A.crypto.keccak.layout.validateGeometry(292, 1, 12));
    try A.crypto.keccak.layout.validateGeometryFor(.pair27, 292, 1, 12);
    // The pair29 quartet plan of this prefix is unchanged by the split search
    // (one log16 remainder is cheapest there: 801,177,600 cells).
    out.clearRetainingCapacity();
    try appendKeccakSecp(std.testing.allocator, &out, .{ 22_385, 0, 0 }, 18, .{ .v3 = true, .r27 = false });
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqual(@as(u32, 18_078), out.items[0].calls);
    try std.testing.expectEqualDeep([2]u32{ 18, W.KECCAK_THROUGHPUT_QUARTET_WORD }, out.items[0].logs);
    try std.testing.expectEqualDeep([2]u32{ 16, W.KECCAK_THROUGHPUT_QUARTET_WORD }, out.items[1].logs);
    // v2 keeps the historical compact plan (byte identity of v2 bundles).
    out.clearRetainingCapacity();
    try appendKeccakSecp(std.testing.allocator, &out, .{ 22_385, 0, 0 }, 18, .{});
    try std.testing.expectEqual(@as(usize, 2), out.items.len);
    try std.testing.expectEqualDeep([2]u32{ 18, 0 }, out.items[0].logs);
    try std.testing.expectEqualDeep([2]u32{ 16, 0 }, out.items[1].logs);
    // Exhaustive small rosters: spans are contiguous, admitted and cover all IDs.
    for ([_]KeccakTruthOptions{ .{ .v3 = true, .r27 = false }, r27, .{ .v3 = true, .quartet = false } }) |options| {
        var calls: u32 = 1;
        while (calls < 60_000) : (calls += 997) {
            out.clearRetainingCapacity();
            try appendKeccakSecp(std.testing.allocator, &out, .{ calls, 0, 0 }, 18, options);
            var next: u32 = 1;
            for (out.items) |d| {
                try std.testing.expectEqual(next, d.first_id);
                const policy = try W.keccakPolicy(d.logs[1]);
                try A.crypto.keccak.layout.validateGeometryFor(policy.geometry(), d.calls, d.first_id, d.logs[0]);
                try std.testing.expect(d.logs[0] <= 18);
                next += d.calls;
            }
            try std.testing.expectEqual(calls + 1, next);
        }
    }
}
test "quartet keccak truth option keeps the throughput tables and cuts 152 interaction columns per row" {
    try std.testing.expectEqual(KeccakPolicy.triple_v2, keccakTruthPolicyFor(.{ .quartet = true }, 18));
    try std.testing.expectEqual(KeccakPolicy.triple_v2, keccakTruthPolicy(false, 18));
    try std.testing.expectEqual(KeccakPolicy.triple_v2, keccakTruthPolicyFor(.{ .v3 = true, .quartet = true, .r27 = false }, 12));
    try std.testing.expectEqual(KeccakPolicy.throughput_quartet_v1, keccakTruthPolicyFor(.{ .v3 = true, .quartet = true, .r27 = false }, 13));
    try std.testing.expectEqual(KeccakPolicy.throughput_quartet_v1, keccakTruthPolicyFor(.{ .v3 = true, .quartet = true, .r27 = false }, 18));
    // log18: 2^18 x (1923 + 456) + 5 x (2^21 + 2^16).
    try std.testing.expectEqual(@as(u64, 634_454_016), keccakTruthCells(.throughput_quartet_v1, 18));
    try std.testing.expectEqual(@as(u64, 152) << 18, keccakTruthCells(.throughput_v1, 18) - keccakTruthCells(.throughput_quartet_v1, 18));
    try std.testing.expectEqual(KeccakPolicy.throughput_quartet_v1, try W.keccakPolicy(W.keccakProfileWord(.throughput_quartet_v1)));
    try std.testing.expectError(error.InvalidServicesTruthGeometry, W.keccakPolicy(22));
    try std.testing.expectError(error.InvalidServicesTruthGeometry, W.keccakPolicy(4 << 8));
}
test "v3 secp row spans split only where padding wastes at least 1/8 of the cells" {
    // 4-packet prefix of block 24,628,607: 1,080 ADD -> 1,023 (log 10) + 57 (log 8).
    try std.testing.expectEqual(@as(u32, 1023), try secpRowSpan(.add, 1080));
    try std.testing.expectEqual(@as(u32, 57), try secpRowSpan(.add, 57));
    // 1,001 DOUBLE fits log 10 unsplit.
    try std.testing.expectEqual(@as(u32, 1001), try secpRowSpan(.double, 1001));
    // Complete block scale: 11,496 -> 8,191 (log 13) + 3,305 (log 12, unsplit).
    try std.testing.expectEqual(@as(u32, 8191), try secpRowSpan(.add, 11496));
    try std.testing.expectEqual(@as(u32, 3305), try secpRowSpan(.add, 3305));
}
test "v3 secp truths take the row profile wherever it commits fewer cells" {
    // Real-prefix scale: fewer cells even with worst-case padding (1,200
    // calls in 2^11 rows), under half at a full power of two (1,023 calls).
    for ([_]A.crypto.secp256k1.program.Kind{ .add, .double }) |kind| {
        try std.testing.expect(SecpRow.cells(kind, try SecpRow.logSize(kind, 1200)) < try secpRcbCells(kind, 1200));
        try std.testing.expect(2 * SecpRow.cells(kind, try SecpRow.logSize(kind, 1023)) < try secpRcbCells(kind, 1023));
    }
}

test "uniform resident Keccak keeps the small tail on admitted r27 geometry" {
    const options = KeccakTruthOptions{ .v3 = true, .uniform_throughput = true };
    const tail = keccakSingle(options, 266, 18) orelse return error.ExpectedKeccakTail;
    try std.testing.expectEqual(KeccakPolicy.throughput_r27_v1, tail.policy);
    try std.testing.expectEqual(@as(u32, 12), tail.log);
    try std.testing.expectEqual(@as(u32, 266), tail.calls);
    try A.crypto.keccak.layout.validateGeometryFor(.pair27, tail.calls, 29_733, tail.log);
    const original = keccakSingle(.{ .v3 = true }, 266, 18) orelse return error.ExpectedKeccakTail;
    try std.testing.expectEqual(KeccakPolicy.triple_v2, original.policy);
    try std.testing.expectEqual(@as(u32, 12), original.log);
}

test "uniform resident Keccak covers the real block without changing the default mixed roster" {
    const a = std.testing.allocator;
    var original: std.ArrayList(W.TruthDeclaration) = .empty;
    defer original.deinit(a);
    try appendKeccakSecp(a, &original, .{ 29_998, 0, 0 }, 18, .{ .v3 = true });
    try std.testing.expectEqual(@as(usize, 4), original.items.len);
    const original_calls = [_]u32{ 19_418, 606, 9_708, 266 };
    const original_logs = [_]u32{ 18, 13, 17, 12 };
    for (original.items, original_calls, original_logs, 0..) |piece, calls, log, i| {
        try std.testing.expectEqual(calls, piece.calls);
        try std.testing.expectEqual(log, piece.logs[0]);
        try std.testing.expectEqual(if (i == 3) KeccakPolicy.triple_v2 else KeccakPolicy.throughput_r27_v1, try W.keccakPolicy(piece.logs[1]));
    }
    var resident: std.ArrayList(W.TruthDeclaration) = .empty;
    defer resident.deinit(a);
    try appendKeccakSecp(a, &resident, .{ 29_998, 0, 0 }, 18, .{ .v3 = true, .uniform_throughput = true });
    try std.testing.expectEqual(@as(usize, 3), resident.items.len);
    const uniform_calls = [_]u32{ 19_418, 1_212, 9_368 };
    const uniform_logs = [_]u32{ 18, 14, 17 };
    for (resident.items, uniform_calls, uniform_logs) |piece, calls, log| {
        try std.testing.expectEqual(calls, piece.calls);
        try std.testing.expectEqual(log, piece.logs[0]);
    }
    var next: u32 = 1;
    for (resident.items) |piece| {
        try std.testing.expectEqual(next, piece.first_id);
        try std.testing.expect(piece.calls != 0 and piece.logs[0] <= 18);
        try std.testing.expectEqual(KeccakPolicy.throughput_r27_v1, try W.keccakPolicy(piece.logs[1]));
        try A.crypto.keccak.layout.validateGeometryFor(.pair27, piece.calls, piece.first_id, piece.logs[0]);
        next += piece.calls;
    }
    try std.testing.expectEqual(@as(u32, 29_999), next);
}
