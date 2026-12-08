//! Schedule ready recursion nodes within the host budget while preserving canonical ordinals.
const std = @import("std");
const builtin = @import("builtin");

const CUDA = @import("stwo_riscv_cuda_integration").rv64.execution.jobs;
const D = CUDA.driver.dag;
const RC = CUDA.recursion_classes;
const Seed = CUDA.outer_seed_device;
const Recipe = @import("stwo_riscv_cpu_integration").rv64_om31_execution_wrap.ClassSetup;
const Setup = @import("native_recursion_recipe.zig");

const gib: u64 = 1 << 30;
// Keep capacity for the immutable node registry, capture and publication.
const service_reserve = 32 * gib;
/// Host memory reserved per preparation slot. Measured per-slot RSS growth
/// over class construction on the largest blocks is 1.9-3.4 GiB.
pub const class_reserve = 4 * gib;
/// Ceiling on concurrently prepared recursion nodes.
pub const max_slots: usize = 12;
/// Pool workers leased by one node preparation.
pub const slot_workers: usize = 2;
/// engine work_pool MAX_WORKERS: a hard ceiling for one pool.
pub const pool_max_workers: usize = 32;

pub const Limit = struct {
    slots: usize,
    memory_headroom: ?u64,
    cpu_quota: ?usize,
    pool_workers: usize,
};

fn read(path: []const u8, buf: []u8) ?[]const u8 {
    const n = std.fs.cwd().readFile(path, buf) catch return null;
    return std.mem.trim(u8, n, " \n\t");
}

/// slots = min(CPU quota, memory headroom / class_reserve, max_slots,
/// pool workers / slot_workers).
pub fn choose(workers: usize, available_bytes: ?u64, cpu_milli: ?u64) Limit {
    const quota: ?usize = if (cpu_milli) |m| @intCast(@max(m / 1000, 1)) else null;
    const mem: usize = if (available_bytes) |available| @intCast(@min(max_slots, (available -| service_reserve) / class_reserve)) else 3;
    const by_pool = @max(workers / slot_workers, 1);
    return .{ .slots = @max(1, @min(max_slots, quota orelse workers, mem, by_pool)), .pool_workers = workers, .cpu_quota = quota, .memory_headroom = available_bytes };
}

pub fn current(workers: usize) Limit {
    return choose(workers, memoryHeadroom(), effectiveCpuMilli());
}

/// Host setup pool size: room for `max_slots` leases, at least one worker
/// per whole CPU of the quota. Idle pool workers hold no lease.
pub fn setupWorkers() usize {
    return @min(pool_max_workers, @max(max_slots * slot_workers, (effectiveCpuMilli() orelse 0) / 1000));
}

fn memoryHeadroom() ?u64 {
    if (builtin.os.tag != .linux) return null;
    var scratch: [128]u8 = undefined;
    const maximum = if (read("/sys/fs/cgroup/memory.max", &scratch)) |text| std.fmt.parseInt(u64, text, 10) catch null else null;
    const used = if (read("/sys/fs/cgroup/memory.current", &scratch)) |text| std.fmt.parseInt(u64, text, 10) catch null else null;
    return if (maximum != null and used != null) maximum.? -| used.? else null;
}

fn parseQuotaMilli(text: []const u8) ?u64 {
    var tokens = std.mem.tokenizeAny(u8, text, " \t\n");
    const share_text = tokens.next() orelse return null;
    if (std.mem.eql(u8, share_text, "max")) return null;
    const share = std.fmt.parseInt(u64, share_text, 10) catch return null;
    const period = std.fmt.parseInt(u64, tokens.next() orelse return null, 10) catch return null;
    if (period == 0) return null;
    return share * 1000 / period;
}

/// Minimum cpu.max over this process's cgroup v2 path (a child cgroup quota
/// is honoured), bounded by the scheduler affinity count.
pub fn effectiveCpuMilli() ?u64 {
    var best: ?u64 = null;
    if (builtin.os.tag == .linux) {
        var cg_buf: [512]u8 = undefined;
        const own = read("/proc/self/cgroup", &cg_buf) orelse "";
        // cgroup v2 line: "0::/path"
        const rel = if (std.mem.indexOf(u8, own, "0::")) |at| std.mem.trim(u8, own[at + 3 ..], " \n\t/") else "";
        var path_buf: [768]u8 = undefined;
        var scratch: [128]u8 = undefined;
        var depth: []const u8 = rel;
        while (true) {
            const path = (if (depth.len == 0)
                std.fmt.bufPrint(&path_buf, "/sys/fs/cgroup/cpu.max", .{})
            else
                std.fmt.bufPrint(&path_buf, "/sys/fs/cgroup/{s}/cpu.max", .{depth})) catch break;
            if (read(path, &scratch)) |text| if (parseQuotaMilli(text)) |q| {
                best = if (best) |b| @min(b, q) else q;
            };
            if (depth.len == 0) break;
            depth = if (std.mem.lastIndexOfScalar(u8, depth, '/')) |cut| depth[0..cut] else "";
        }
    }
    const affinity: ?u64 = if (std.Thread.getCpuCount()) |n| @as(u64, n) * 1000 else |_| null;
    if (best) |b| return if (affinity) |n| @min(b, n) else b;
    return affinity;
}

/// STWO_RV64_ADMISSION_TRACE=1: one concise admission timing line per phase.
pub fn trace() bool {
    const v = std.posix.getenv("STWO_RV64_ADMISSION_TRACE") orelse return false;
    return v.len != 0 and !std.mem.eql(u8, v, "0");
}

/// STWO_RV64_ADMISSION_SERIAL=1: the single kill-switch. Recursion classes
/// are built before the request's native/truth jobs start (no overlap).
pub fn serial() bool {
    const v = std.posix.getenv("STWO_RV64_ADMISSION_SERIAL") orelse return false;
    return v.len != 0 and !std.mem.eql(u8, v, "0");
}

test "class lookahead respects CPU quota, host headroom and the pool" {
    try std.testing.expectEqual(12, choose(24, 400 * gib, 13600).slots);
    try std.testing.expectEqual(12, choose(24, 133 * gib, 13600).slots);
    try std.testing.expectEqual(4, choose(24, 400 * gib, 4000).slots);
    try std.testing.expectEqual(7, choose(14, 400 * gib, 13600).slots); // pool bound
    try std.testing.expectEqual(6, choose(24, 56 * gib, 13600).slots); // memory: (56-32)/4
    try std.testing.expectEqual(1, choose(1, 10 * gib, 13600).slots);
    try std.testing.expectEqual(3, choose(32, null, null).slots);
    try std.testing.expectEqual(@as(?u64, 13600), parseQuotaMilli("1360000 100000\n"));
    try std.testing.expectEqual(@as(?u64, null), parseQuotaMilli("max 100000"));
}

/// Critical-path-first host construction order. Leaves still precede folds
/// (a fold needs adopted children), but leaves on the longest remaining
/// chain to the root come first, siblings stay together so their parent
/// becomes ready early, the most expensive sibling group (by child proof
/// bytes) leads, and inside a group the largest leaf leads. Stored ordinals
/// and topology are unchanged; this is only a permutation of host work.
pub fn criticalOrder(a: std.mem.Allocator, nodes: []const D.RecursionNode, root: usize, cost: []const u64) ![]usize {
    if (cost.len != nodes.len or root >= nodes.len) return error.GpuNativeRecursionInstallTopology;
    const order = try a.alloc(usize, nodes.len);
    errdefer a.free(order);
    const info = try a.alloc(struct { level: usize = 0, dist: usize = 0, parent: usize = 0, group: u64 = 0 }, nodes.len);
    defer a.free(info);
    @memset(info, .{});
    for (nodes, 0..) |node, ordinal| {
        order[ordinal] = ordinal;
        info[ordinal].parent = ordinal;
        for (node.children) |child| {
            if (child >= ordinal) return error.GpuNativeRecursionInstallTopology;
            info[ordinal].level = @max(info[ordinal].level, info[child].level + 1);
        }
    }
    var ordinal = nodes.len;
    while (ordinal > 0) {
        ordinal -= 1;
        var group: u64 = 0;
        for (nodes[ordinal].children) |child| {
            info[child].parent = ordinal;
            info[child].dist = info[ordinal].dist + 1;
            group +|= cost[child];
        }
        for (nodes[ordinal].children) |child| info[child].group = group;
    }
    const Ctx = struct {
        info: @TypeOf(info),
        cost: []const u64,
        fn before(c: @This(), x: usize, y: usize) bool {
            const p = c.info[x];
            const q = c.info[y];
            if (p.level != q.level) return p.level < q.level;
            if (p.dist != q.dist) return p.dist > q.dist;
            if (p.group != q.group) return p.group > q.group;
            if (p.parent != q.parent) return p.parent < q.parent;
            if (c.cost[x] != c.cost[y]) return c.cost[x] > c.cost[y];
            return x < y;
        }
    };
    std.mem.sort(usize, order, Ctx{ .info = info, .cost = cost }, Ctx.before);
    return order;
}

test "critical order keeps siblings together and leads with the costliest group" {
    const a = std.testing.allocator;
    const nodes = [_]D.RecursionNode{ .{}, .{}, .{ .children = &.{ 0, 1 } }, .{}, .{}, .{ .children = &.{ 3, 4 } }, .{}, .{ .children = &.{ 2, 5, 6 } } };
    const order = try criticalOrder(a, &nodes, 7, &.{ 1, 2, 0, 5, 1, 0, 9, 0 });
    defer a.free(order);
    // Leaves 3,4 (group 6) then 1,0 (group 3) at depth 2, then 6 at depth 1.
    try std.testing.expectEqualSlices(usize, &.{ 3, 4, 1, 0, 6, 2, 5, 7 }, order);
    try std.testing.expectError(error.GpuNativeRecursionInstallTopology, criticalOrder(a, &.{ .{ .children = &.{1} }, .{} }, 1, &.{ 0, 0 }));
}

/// A physical request may have a slow leaf at the front. Complete whichever
/// ready worker can free its host budget first. The generation check covers
/// a notification arriving after the scan and before entering the futex.
pub fn firstCompleted(queue: []Setup.NodePreparation, epoch: *std.atomic.Value(u32), wait_ns: *u64) ?*Setup.NodePreparation {
    var timer = std.time.Timer.start() catch unreachable;
    defer wait_ns.* += timer.read();
    while (true) {
        const observed = epoch.load(.acquire);
        var active = false;
        for (queue) |*worker| {
            if (worker.lease != null) {
                if (worker.done.load(.acquire)) return worker;
                active = true;
            }
        }
        if (!active) return null;
        std.Thread.Futex.wait(epoch, observed);
    }
}

/// Start future ordinals only after all their input authorities exist. Independent
/// leaves can always overlap. Folds share a wave only once their children have
/// been adopted; each topology child has exactly one consuming parent. A ready
/// fold takes a free slot before any further leaf, so lower fold levels finish
/// during the leaf phase.
pub fn startIndependent(queue: []Setup.NodePreparation, topo: *const D.Topology, next: []const usize, input: RC.RecipeInputs, native_count: usize, authorities: []?Setup.Installed, timing: *Setup.InstallTiming) !void {
    try startPass(queue, topo, next, input, native_count, authorities, true);
    try startPass(queue, topo, next, input, native_count, authorities, false);
    var used: usize = 0;
    for (queue) |*slot| used += @intFromBool(slot.lease != null);
    timing.max_ready = @max(timing.max_ready, used);
}

fn startPass(queue: []Setup.NodePreparation, topo: *const D.Topology, next: []const usize, input: RC.RecipeInputs, native_count: usize, authorities: []?Setup.Installed, folds_only: bool) !void {
    for (next) |i| {
        const node = topo.nodes[i];
        if (folds_only and node.children.len == 0) continue;
        var free: ?*Setup.NodePreparation = null;
        var exists = false;
        for (queue) |*slot| {
            if (slot.lease != null) {
                if (slot.ordinal == i) exists = true;
            } else if (free == null) free = slot;
        }
        if (exists) continue;
        const slot = free orelse break;
        if (node.children.len == 0) {
            try slot.start(i, try leafInput(topo, node, input, native_count));
        } else {
            var fold = Setup.FoldInput{};
            if (node.children.len > fold.keys.len) return error.GpuNativeRecursionInstallTopology;
            for (node.children) |child| {
                if (child >= i) return error.GpuNativeRecursionInstallTopology;
                if (authorities[child]) |*authority| {
                    fold.nodes[fold.count] = authority;
                    fold.keys[fold.count] = &authority.authority;
                    fold.count += 1;
                } else break;
            }
            if (fold.count != node.children.len) continue;
            try slot.startFold(i, fold);
        }
        if (slot.lease == null) break;
    }
}

pub fn leafInput(topo: *const D.Topology, node: D.RecursionNode, input: RC.RecipeInputs, native_count: usize) !Setup.LeafInput {
    const truth_keys = input.fixed.device_truths orelse return error.GpuNativeRecursionSetupMissing;
    const n = node.segments.len + node.truths.len;
    if (n == Seed.service_group_members and topo.grouped_recursion and node.segments.len == 0) {
        const span = try Recipe.ServiceGroupSpan.init(@intCast(native_count + node.truths[0]), input.inventory.workers.len);
        var group = Recipe.ServiceGroup{ .span = span, .members = undefined };
        for (node.truths, &group.members) |truth, *member| {
            if (truth >= input.truths.len) return error.GpuNativeRecursionInstallTopology;
            member.* = .{ .truth = input.truths[truth], .expected = input.inventory.workers[native_count + truth], .config = input.config, .producer_fixed = truth_keys[truth] };
        }
        return .{ .services = group };
    }
    if (n != 1) return error.GpuNativeRecursionInstallTopology;
    const index = leafOrdinal(node, native_count, 0);
    if (index >= input.inventory.workers.len) return error.GpuNativeRecursionInstallTopology;
    const expected = input.inventory.workers[index];
    if (index < native_count) return .{ .cpu = .{
        .setup = input.cpus[index],
        .request = input.requests[index],
        .expected = expected,
        .first = input.inventory.first_ids[index],
        .config = input.config,
        .producer_fixed = input.fixed.cpu_keys[index],
    } };
    if (node.segments.len != 0) return error.GpuNativeRecursionInstallTopology;
    return .{ .truth = .{ .truth = input.truths[index - native_count], .expected = expected, .config = input.config, .producer_fixed = truth_keys[index - native_count] } };
}

pub fn leafOrdinal(node: D.RecursionNode, native_count: usize, member: usize) usize {
    return if (member < node.segments.len) node.segments[member] else native_count + node.truths[member - node.segments.len];
}
