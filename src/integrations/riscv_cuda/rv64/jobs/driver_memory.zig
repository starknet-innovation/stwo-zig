//! One two-phase memory plan per GPU (rv64-m8-gpu-native.md §3.7).
//!
//! Regions in `gpu_native.RegionKind` order. Fixed at install; the only
//! request-path change is the phase boundary, which moves the arena's top
//! over the main_resident region once a GPU's last Stage 2 freed its MAIN
//! (stream-ordered on that GPU, see worker.installPlanArena / Batch phase_b):
//!
//!   phase A:  [ arena_A ............ | main_resident ]   Stage1/2, truths, early leaves
//!   phase B:  [ arena_B = arena_A + main_resident    ]   folds, root
//!
//! Device allocations at install: ONE block per GPU (arena_A + main_resident;
//! the worker owns it) and the request slab segments (2 parities). The class
//! cache is the worker's persistent pool plus whatever the factories' warm
//! built; graph_exec and reserve are accounting only. Nothing on the request
//! path allocates device memory (D1 asserts it on the host model).
const std = @import("std");
const Regions = @import("memory_plan.zig");

pub const granule: u64 = @import("resources.zig").granule_words;
const channel_words: u64 = @import("resources.zig").channel_words;

/// Defaults [default, carried from today's code; not tuned in this pass]:
/// reserve 1 GiB (worker CUDA/driver headroom), graph budget 256 MiB/worker
/// (outer_graph_cache default).
pub const default_reserve_words: u64 = (1 << 30) / 4;
pub const default_graph_exec_words: u64 = (256 << 20) / 4;

/// Known allocations already owned by this plan are counted once. A fixed
/// arena has no access to physical free memory outside its carve; a CUDA
/// pool can grow into those bytes. The plan reserve covers allocator overhead.
pub fn allocationCapacity(free_words: u64, unused_pool_words: u64, owned_words: u64, fixed_pool: bool) !u64 {
    return Regions.addWords(try Regions.addWords(if (fixed_pool) 0 else free_words, unused_pool_words), owned_words);
}

pub const Inputs = struct {
    device: u32,
    capacity_words: u64,
    class_cache_words: u64 = 0,
    graph_exec_words: u64 = default_graph_exec_words,
    /// MAIN of every segment placed on this GPU (class constants).
    main_resident_words: u64 = 0,
    /// Largest arena peak of a phase-A job on this GPU (class plans).
    phase_a_peak_words: u64 = 0,
    /// Largest arena peak of a phase-B job on this GPU.
    phase_b_peak_words: u64 = 0,
    /// One request slab segment (the plan holds two: pipelined parities).
    slab_words: u64,
    reserve_words: u64 = default_reserve_words,
    /// Cap the arena (0 = everything left). Tests and shared hosts.
    arena_cap_words: u64 = 0,
};

pub const Planned = struct {
    memory: Regions.MemoryPlan,
    phase_a_words: u64,
    phase_b_words: u64,
    slab_words: u64,
    pub fn mainResidentWords(self: Planned) u64 {
        return self.phase_b_words - self.phase_a_words;
    }
};

fn fixedWords(in: Inputs) !struct { main: u64, slab: u64, slabs: u64, total: u64 } {
    const main = try Regions.alignedWords(in.main_resident_words);
    const slab = try Regions.alignedWords(in.slab_words);
    const slabs = try Regions.addWords(slab, slab);
    var fixed: u64 = 0;
    for ([_]u64{ in.class_cache_words, in.graph_exec_words, main, slabs, in.reserve_words }) |w| fixed = try Regions.addWords(fixed, w);
    return .{ .main = main, .slab = slab, .slabs = slabs, .total = fixed };
}

pub fn minimumCapacity(in: Inputs) !u64 {
    const fixed = try fixedWords(in);
    const peak = @max(granule, in.phase_a_peak_words, in.phase_b_peak_words -| fixed.main);
    const arena = try Regions.alignedWords(peak);
    return Regions.addWords(fixed.total, arena);
}

pub fn plan(in: Inputs) !Planned {
    const fixed = try fixedWords(in);
    if (fixed.total >= in.capacity_words) return error.GpuNativeMemoryPlanExceedsDevice;
    var arena = std.mem.alignBackward(u64, in.capacity_words - fixed.total, granule);
    if (in.arena_cap_words != 0) arena = @min(arena, std.mem.alignBackward(u64, in.arena_cap_words, granule));
    if (arena == 0) return error.GpuNativeMemoryPlanNoArena;
    if (in.phase_a_peak_words > arena) return error.GpuNativeMemoryPlanPhaseA;
    const phase_b = try Regions.addWords(arena, fixed.main);
    if (in.phase_b_peak_words > phase_b) return error.GpuNativeMemoryPlanPhaseB;
    var m = Regions.MemoryPlan{ .device = in.device, .capacity_words = in.capacity_words };
    m.set(.class_cache, in.class_cache_words);
    m.set(.graph_exec, in.graph_exec_words);
    m.set(.main_resident, fixed.main);
    m.set(.arena, arena);
    m.set(.truth, 0); // truth jobs are arena classes with measured peaks
    m.set(.exchange_slab, fixed.slabs);
    m.set(.reserve, in.reserve_words);
    try m.validate();
    return .{ .memory = m, .phase_a_words = arena, .phase_b_words = phase_b, .slab_words = fixed.slab };
}

/// Words a worker adds to a job's device peak when it admits the job into
/// the arena: the channel state. (Driver jobs write the request slab, which
/// is its own region, so their footprint carries no private slab.) Class
/// peaks count device words only.
const admission_words: u64 = channel_words;

/// MAIN spill decision for one GPU (`spillMainWords`).
pub const Spill = union(enum) {
    /// Every MAIN fits beside the arena: the plain plan.
    none,
    /// Every MAIN fits once this many words of capture replay are reclaimed.
    reclaim: u64,
    /// The main_resident region to plan; segments beyond it spill.
    spill: u64,
};

/// MAIN spill: keep phase A at least `arena_floor_words` and room for the
/// phase-A peak job (its device words plus `admission_words`). If every MAIN
/// fits beside that arena, possibly after reclaiming up to
/// `reclaimable_words` of capture replay, nothing spills; otherwise the
/// main_resident region shrinks to what is left.
pub fn spillMainWords(in: Inputs, arena_floor_words: u64, reclaimable_words: u64) !Spill {
    var probe = in;
    probe.main_resident_words = 0;
    const fixed = try fixedWords(probe);
    const peak_job = try Regions.addWords(in.phase_a_peak_words, admission_words);
    const arena = try Regions.alignedWords(@max(arena_floor_words, peak_job, granule));
    const need = try Regions.addWords(try Regions.addWords(fixed.total, arena), try Regions.alignedWords(in.main_resident_words));
    if (need <= in.capacity_words) return .none;
    if (need - in.capacity_words <= reclaimable_words) return .{ .reclaim = need - in.capacity_words };
    const without = need - try Regions.alignedWords(in.main_resident_words);
    if (without >= in.capacity_words) return error.GpuNativeMemoryPlanPhaseA;
    return .{ .spill = std.mem.alignBackward(u64, in.capacity_words - without, granule) };
}

test "MAIN spill: the arena keeps the peak job's admission words; reclaim before spilling" {
    const base = Inputs{ .device = 0, .capacity_words = 100 * granule, .graph_exec_words = 0, .reserve_words = 0, .main_resident_words = 50 * granule, .phase_a_peak_words = 40 * granule, .slab_words = granule };
    // fixed: 2 slabs; arena: peak + channel words = 41 granules (aligned up).
    try testing.expectEqual(Spill.none, try spillMainWords(base, 0, 0));
    var tight = base;
    tight.main_resident_words = 60 * granule;
    // 2 + 41 + 60 = 103 granules: 3 over capacity.
    const r = try spillMainWords(tight, 0, 64 * granule);
    try testing.expectEqual(Spill{ .reclaim = 3 * granule }, r);
    const s = try spillMainWords(tight, 0, 0);
    try testing.expectEqual(Spill{ .spill = 57 * granule }, s);
    var in = tight;
    in.main_resident_words = s.spill;
    const p = try plan(in);
    // The peak job and its channel state fit the planned phase A.
    try testing.expect(p.phase_a_words >= base.phase_a_peak_words + channel_words);
    // The floor wins over a smaller peak.
    const f = try spillMainWords(tight, 80 * granule, 0);
    try testing.expectEqual(@as(u64, 18 * granule), f.spill);
    try testing.expectError(error.GpuNativeMemoryPlanPhaseA, spillMainWords(tight, 99 * granule, 0));
}

/// Sequential main_resident views per segment on one GPU (segment order).
pub fn mainViews(region_words: u64, segment_main_words: []const u64, out_offsets: []u64) !void {
    if (segment_main_words.len != out_offsets.len) return error.GpuNativeMainResidentShape;
    // Preflight the whole layout before publishing any offsets.
    var cursor = Regions.MainCursor{};
    for (segment_main_words) |w| _ = try cursor.take(region_words, w);
    cursor = .{};
    for (segment_main_words, out_offsets) |w, *o| {
        o.* = (try cursor.take(region_words, w)).offset;
    }
}

const testing = std.testing;
const GiB: u64 = (1 << 30) / 4;

/// Repartition the existing allocation only when both phases still fit.
/// This optional optimization never evicts capture or increases the allocation.
pub fn withMainNodes(in: Inputs, base: Planned, preferred: u64) !?Planned {
    if (preferred <= in.main_resident_words) return null;
    var proposed = in;
    proposed.capacity_words = base.memory.capacity_words;
    proposed.main_resident_words = preferred;
    const result = plan(proposed) catch |err| switch (err) {
        error.GpuNativeMemoryPlanExceedsDevice, error.GpuNativeMemoryPlanNoArena, error.GpuNativeMemoryPlanPhaseA, error.GpuNativeMemoryPlanPhaseB => return null,
        else => return err,
    };
    return if (result.phase_b_words <= base.phase_b_words) result else null;
}

test "plan: fixed carve excludes CUDA free bytes; growing pool includes them" {
    // Gate 10: a 27.28 GB carve plus 2.17 GB outside it was treated as one
    // allocatable pool, producing a 27.47 GB plan allocation [M].
    const unused = 25 * GiB;
    try testing.expectEqual(unused + 64, try allocationCapacity(2 * GiB, unused, 64, true));
    try testing.expectEqual(unused + 2 * GiB + 64, try allocationCapacity(2 * GiB, unused, 64, false));
    const p = try plan(.{ .device = 0, .capacity_words = try allocationCapacity(2 * GiB, unused, 64, true), .main_resident_words = 3 * GiB, .slab_words = (64 << 20) / 4 });
    try testing.expect(p.phase_b_words + 2 * p.slab_words + default_graph_exec_words + default_reserve_words <= unused + 64);
}

test "plan: 24628607-shaped dev0: a fold plus a staged leaf fits only in phase B" {
    // [M] sizes from the inventory: class cache ~3.1 GB, MAIN 4.15 GB on dev0,
    // fold/root peak 21.8 GB, leaf peak 18.2 GB; 32 GB card, 1 GiB reserve.
    const p = try plan(.{ .device = 0, .capacity_words = 32 * GiB, .class_cache_words = 31 * GiB / 10, .main_resident_words = 415 * GiB / 100, .phase_a_peak_words = 182 * GiB / 10, .phase_b_peak_words = 218 * GiB / 10, .slab_words = (24 << 20) / 4 });
    // fold peak 21.8 GB [M] + smallest staged leaf 3.1 GB [M] = 24.9 GB [D]:
    // above phase A (~23.4 GB [D]), inside phase B (~27.6 GB [D]).
    const pair = 218 * GiB / 10 + 31 * GiB / 10;
    try testing.expect(p.phase_a_words < pair);
    try testing.expect(p.phase_b_words >= pair);
    try testing.expectEqual(p.memory.get(.main_resident), p.mainResidentWords());
    try testing.expectEqual(try p.memory.offset(.arena), p.memory.get(.class_cache) + p.memory.get(.graph_exec) + p.memory.get(.main_resident));
    try testing.expect(try p.memory.total() <= p.memory.capacity_words);
}

test "memory planning refuses overflow before admitting capacity or writing offsets" {
    const max = std.math.maxInt(u64);
    try testing.expectError(error.ResourceSizeOverflow, allocationCapacity(max, 1, 0, false));
    try testing.expectError(error.ResourceSizeOverflow, allocationCapacity(0, max, 1, true));
    try testing.expectError(error.ResourceSizeOverflow, plan(.{ .device = 0, .capacity_words = max, .main_resident_words = max, .slab_words = 64 }));
    try testing.expectError(error.ResourceSizeOverflow, plan(.{ .device = 0, .capacity_words = max, .slab_words = max / 2 }));
    try testing.expectError(error.ResourceSizeOverflow, plan(.{ .device = 0, .capacity_words = max, .class_cache_words = max, .slab_words = 64 }));
    var offsets = [_]u64{ 77, 88 };
    try testing.expectError(error.GpuNativeMainResidentOverflow, mainViews(64, &.{ 64, 64 }, &offsets));
    try testing.expectEqual([_]u64{ 77, 88 }, offsets);
    try testing.expectError(error.ResourceSizeOverflow, mainViews(max, &.{ 64, max }, &offsets));
    try testing.expectEqual([_]u64{ 77, 88 }, offsets);
    try testing.expectError(error.GpuNativeMainResidentShape, mainViews(128, &.{64}, &offsets));
}

test "plan: fails closed on each region" {
    try testing.expectError(error.GpuNativeMemoryPlanExceedsDevice, plan(.{ .device = 0, .capacity_words = GiB, .slab_words = 64 }));
    try testing.expectError(error.GpuNativeMemoryPlanPhaseA, plan(.{ .device = 0, .capacity_words = 8 * GiB, .phase_a_peak_words = 8 * GiB, .slab_words = 64 }));
    try testing.expectError(error.GpuNativeMemoryPlanPhaseB, plan(.{ .device = 0, .capacity_words = 8 * GiB, .main_resident_words = GiB, .phase_b_peak_words = 8 * GiB, .slab_words = 64 }));
    var offsets: [3]u64 = undefined;
    try mainViews(192, &.{ 64, 64, 64 }, &offsets);
    try testing.expectEqual(@as(u64, 128), offsets[2]);
    try testing.expectError(error.GpuNativeMainResidentOverflow, mainViews(190, &.{ 64, 64, 64 }, &offsets));
}

test "minimum capacity is the exact admission boundary for both phases" {
    var in: Inputs = .{
        .device = 0,
        .capacity_words = 0,
        .class_cache_words = 31,
        .graph_exec_words = 17,
        .main_resident_words = 191,
        .slab_words = 65,
        .reserve_words = 81,
        .phase_a_peak_words = 249,
        .phase_b_peak_words = 0,
    };
    for ([_]u64{ 0, 448, 449 }) |peak_b| {
        in.phase_b_peak_words = peak_b;
        in.capacity_words = try minimumCapacity(in);
        const exact = try plan(in);
        try testing.expectEqual(in.capacity_words, try exact.memory.total());
        in.capacity_words -= 1;
        try testing.expectError(if (peak_b == 449) error.GpuNativeMemoryPlanPhaseB else error.GpuNativeMemoryPlanPhaseA, plan(in));
    }
}

test "optional MAIN nodes repartition the arena only if both phases fit" {
    var in: Inputs = .{
        .device = 0,
        .capacity_words = 1024,
        .graph_exec_words = 0,
        .main_resident_words = 128,
        .phase_a_peak_words = 448,
        .phase_b_peak_words = 768,
        .slab_words = 64,
        .reserve_words = 64,
    };
    const base = try plan(in);
    const retained = (try withMainNodes(in, base, 256)).?;
    try std.testing.expectEqual(@as(u64, 256), retained.mainResidentWords());
    try std.testing.expectEqual(base.phase_b_words, retained.phase_b_words);
    try std.testing.expectEqual(@as(?Planned, null), try withMainNodes(in, base, 448));
    in.arena_cap_words = 640;
    try std.testing.expectEqual(@as(?Planned, null), try withMainNodes(in, try plan(in), 256));
}

/// MAIN spill (STWO_RV64_M8_MAIN_SPILL, one GPU): the main_resident region is
/// smaller than the sum of the request's segment MAINs, so phase A keeps a
/// larger arena. Segments are placed in Stage1 order; a segment that no longer
/// fits overwrites earlier segments' views, which are copied to pinned host
/// right after their own Stage1 (exec stream) and copied back right before
/// their own Stage2. `stage2_key` orders Stage2s so that every segment placed
/// over an earlier one runs its Stage2 before that earlier one is restored:
/// key[e] > key[s] whenever s overlaps e and s was placed after e.
/// Pure layout; the proof (MAIN bytes each Stage2 reads) is unchanged.
pub const SpillLayout = struct {
    /// Word offset of each segment's view in the region (aligned words).
    offsets: []u64,
    /// Aligned view words per segment.
    words: []u64,
    /// Host word offset of each spilled segment (null: stays resident).
    host: []?u64,
    stage2_key: []u32,
    host_words: u64,
    spilled: u32,

    pub fn deinit(self: *SpillLayout, a: std.mem.Allocator) void {
        a.free(self.offsets);
        a.free(self.words);
        a.free(self.host);
        a.free(self.stage2_key);
    }
};

fn overlaps(x0: u64, xw: u64, y0: u64, yw: u64) bool {
    return x0 < y0 + yw and y0 < x0 + xw;
}

pub fn spillLayout(a: std.mem.Allocator, region_words: u64, mains: []const u64) !SpillLayout {
    const S = mains.len;
    var out = SpillLayout{
        .offsets = try a.alloc(u64, S),
        .words = try a.alloc(u64, S),
        .host = try a.alloc(?u64, S),
        .stage2_key = try a.alloc(u32, S),
        .host_words = 0,
        .spilled = 0,
    };
    errdefer out.deinit(a);
    @memset(out.host, null);
    @memset(out.stage2_key, 0);
    const current = try a.alloc(bool, S);
    defer a.free(current);
    @memset(current, false);
    var cursor: u64 = 0;
    for (mains, 0..) |m, s| {
        const w = try Regions.alignedWords(m);
        out.words[s] = w;
        if (w > region_words) return error.GpuNativeMainResidentExhausted;
        var at: u64 = undefined;
        if (try Regions.addWords(cursor, w) <= region_words) {
            at = cursor;
            cursor += w;
        } else {
            // Candidate starts: 0 and every current view's start/end. Cost:
            // words of current views it displaces (each is spilled once).
            var best: ?u64 = null;
            var best_cost: u64 = 0;
            var c: usize = 0;
            while (c <= 2 * s) : (c += 1) {
                const x: u64 = if (c == 2 * s) 0 else blk: {
                    const e = c / 2;
                    if (!current[e]) continue;
                    break :blk if (c % 2 == 0) out.offsets[e] else out.offsets[e] + out.words[e];
                };
                if (x + w > region_words) continue;
                var cost: u64 = 0;
                for (0..s) |e| if (current[e] and overlaps(x, w, out.offsets[e], out.words[e])) {
                    cost += out.words[e];
                };
                if (best == null or cost < best_cost or (cost == best_cost and x < best.?)) {
                    best = x;
                    best_cost = cost;
                }
            }
            at = best orelse return error.GpuNativeMainResidentExhausted;
        }
        for (0..s) |e| if (current[e] and overlaps(at, w, out.offsets[e], out.words[e])) {
            current[e] = false;
            out.host[e] = out.host_words;
            out.host_words = try Regions.addWords(out.host_words, out.words[e]);
            out.spilled += 1;
        };
        out.offsets[s] = at;
        current[s] = true;
    }
    // Keys from the last placement backwards: every later overlapping
    // segment's Stage2 runs first.
    var s = S;
    while (s > 0) {
        s -= 1;
        var key: u32 = 0;
        for (s + 1..S) |later| if (overlaps(out.offsets[s], out.words[s], out.offsets[later], out.words[later])) {
            key = @max(key, out.stage2_key[later] + 1);
        };
        out.stage2_key[s] = key;
        if (key != 0) std.debug.assert(out.host[s] != null);
    }
    return out;
}

test "spill layout: fits sequentially without spills" {
    var l = try spillLayout(testing.allocator, 4 * granule, &.{ granule, granule, 2 * granule });
    defer l.deinit(testing.allocator);
    try testing.expectEqual(@as(u32, 0), l.spilled);
    try testing.expectEqualSlices(u64, &.{ 0, granule, 2 * granule }, l.offsets);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 0 }, l.stage2_key);
}

test "spill layout: overflow reuses views, keys order Stage2 before restore" {
    const g = granule;
    // region of 3 views; 6 segments; segment 4 is larger than one view.
    var l = try spillLayout(testing.allocator, 3 * g, &.{ g, g, g, g, 2 * g, g });
    defer l.deinit(testing.allocator);
    for (0..6) |s| for (s + 1..6) |t| if (overlaps(l.offsets[s], l.words[s], l.offsets[t], l.words[t])) {
        // s is overwritten by t: s spilled and its Stage2 after t's.
        try testing.expect(l.host[s] != null);
        try testing.expect(l.stage2_key[s] > l.stage2_key[t]);
    };
    // the last placed segment is never spilled
    try testing.expectEqual(@as(?u64, null), l.host[5]);
    for (l.offsets, l.words) |o, w| try testing.expect(o + w <= 3 * g);
    // Spilled host ranges are disjoint and pack host_words exactly.
    var host: u64 = 0;
    for (l.host, l.words, 0..) |h, w, s| if (h) |off| {
        host += w;
        try testing.expect(off + w <= l.host_words);
        for (l.host[s + 1 ..], l.words[s + 1 ..]) |h2, w2| if (h2) |off2| try testing.expect(!overlaps(off, w, off2, w2));
    };
    try testing.expectEqual(host, l.host_words);
    try testing.expectError(error.GpuNativeMainResidentExhausted, spillLayout(testing.allocator, g, &.{ g, 2 * g }));
}
