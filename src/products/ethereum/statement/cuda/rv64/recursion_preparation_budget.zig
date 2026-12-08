//! Limit host circuit builders independently from the single CUDA FIXED owner.
const std = @import("std");
const builtin = @import("builtin");

const gib: u64 = 1 << 30;
// Keep capacity for the immutable node registry, capture and publication.
// Each slot retains its graph, preprocessing, assignment and packed class.
const service_reserve = 32 * gib;
const class_reserve = 12 * gib;
pub const max_slots: usize = 8;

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

pub fn choose(workers: usize, available_bytes: ?u64, quota: ?usize) Limit {
    const hw = @min(workers, quota orelse 6);
    const mem: usize = if (available_bytes) |available| @intCast(@min(max_slots, (available -| service_reserve) / class_reserve)) else 3;
    return .{ .slots = @max(1, @min(max_slots, hw / 2, mem)), .pool_workers = workers, .cpu_quota = quota, .memory_headroom = available_bytes };
}

/// Opt-in CPU scaling (STWO_RV64_ADMISSION_CPU_SCALE=1) and explicit overrides.
/// Without any of these variables `current` keeps the control behaviour.
pub const Scale = struct {
    /// Effective CPU quota in milli-CPUs (cgroup v2 hierarchy, then affinity).
    cpu_milli: ?u64,
    enabled: bool,
    slots: ?usize,
    slot_workers: ?usize,
    setup_workers: ?usize,

    pub fn fromEnv() Scale {
        const enabled = envFlag("STWO_RV64_ADMISSION_CPU_SCALE");
        return .{
            .enabled = enabled,
            .cpu_milli = if (enabled) effectiveCpuMilli() else null,
            .slots = envCount("STWO_RV64_ADMISSION_SLOTS"),
            .slot_workers = envCount("STWO_RV64_ADMISSION_SLOT_WORKERS"),
            .setup_workers = envCount("STWO_RV64_ADMISSION_SETUP_WORKERS"),
        };
    }

    /// Host setup pool size for the guest/admission path; null keeps the
    /// request's `workers` (control: min(16, getCpuCount)).
    pub fn setupWorkers(self: Scale) ?usize {
        if (self.setup_workers) |n| return @min(@max(n, 1), pool_max_workers);
        // QW1: room for fast_max_slots leases of slotWorkers each. Pool
        // workers that hold no lease are idle, so this only oversubscribes
        // while every slot is busy (compiler threads are outside the pool).
        if (fast("SLOTS")) return @min(pool_max_workers, @max(fast_max_slots * self.slotWorkers(), (self.cpu_milli orelse effectiveCpuMilli() orelse 0) / 1000));
        if (!self.enabled) return null;
        const milli = self.cpu_milli orelse return null;
        // One pool worker per whole CPU, rounded up: helpers block on GPU
        // FIXED commits and on each other, so slight oversubscription pays.
        return @min(@max((milli + 999) / 1000, 2), pool_max_workers);
    }

    /// Workers leased per node preparation (control: 2).
    pub fn slotWorkers(self: Scale) usize {
        return @min(@max(self.slot_workers orelse 2, 1), pool_max_workers);
    }
};

/// Per-preparation lease size without reading cgroup files (hot path).
pub fn slotWorkersFromEnv() usize {
    return @min(@max(envCount("STWO_RV64_ADMISSION_SLOT_WORKERS") orelse 2, 1), pool_max_workers);
}

/// STWO_RV64_ADMISSION_FAST=1 enables every admission quick win; each item
/// can be turned off alone with STWO_RV64_ADMISSION_FAST_<ITEM>=0.
pub fn fast(comptime item: []const u8) bool {
    if (!envFlag("STWO_RV64_ADMISSION_FAST")) return false;
    const v = std.posix.getenv("STWO_RV64_ADMISSION_FAST_" ++ item) orelse return true;
    return !std.mem.eql(u8, v, "0");
}

/// STWO_RV64_ADMISSION_PREGPU=1 enables every pre-GPU admission item
/// (TRUTH_EARLY, NATIVE_CACHE, TRUTH_CACHE, LANES, DISCOVERY); each item can
/// be turned off alone with STWO_RV64_ADMISSION_PREGPU_<ITEM>=0.
pub fn pregpu(comptime item: []const u8) bool {
    if (!envFlag("STWO_RV64_ADMISSION_PREGPU")) return false;
    const v = std.posix.getenv("STWO_RV64_ADMISSION_PREGPU_" ++ item) orelse return true;
    return !std.mem.eql(u8, v, "0");
}

/// QW1 ceiling on preparation slots (control max_slots = 8).
pub const fast_max_slots: usize = 12;

/// QW1: slots = min(cpu quota, memory headroom, fast_max_slots, pool/lease),
/// not quota/2. STWO_RV64_ADMISSION_CLASS_RESERVE_GIB overrides the 12 GiB
/// per-slot memory reserve once a measured per-slot RSS is known.
pub fn chooseFast(workers: usize, slot_workers: usize, available_bytes: ?u64, cpu_milli: ?u64, reserve_bytes: u64) Limit {
    const quota: ?usize = if (cpu_milli) |m| @intCast(@max(m / 1000, 1)) else null;
    const mem: usize = if (available_bytes) |available| @intCast(@min(fast_max_slots, (available -| service_reserve) / @max(reserve_bytes, 1))) else 3;
    const by_pool = @max(workers / @max(slot_workers, 1), 1);
    const hw = quota orelse workers;
    return .{ .slots = @max(1, @min(fast_max_slots, hw, mem, by_pool)), .pool_workers = workers, .cpu_quota = quota, .memory_headroom = available_bytes };
}

/// Measured on admission-final-6 (24628590, 25229951, 25229955): process
/// RSS growth over buildClasses / peak busy slots = 1.9-3.4 GiB, an upper
/// bound because it includes the adopted classes. QW1 reserves 4 GiB.
pub const fast_class_reserve: u64 = 4 * gib;

pub fn classReserveBytes() u64 {
    if (envCount("STWO_RV64_ADMISSION_CLASS_RESERVE_GIB")) |n| return n * gib;
    return if (fast("SLOTS")) fast_class_reserve else class_reserve;
}

/// Resident set of this process in bytes (Linux /proc/self/statm), for the
/// QW1 per-slot RSS measurement.
pub fn residentBytes() ?u64 {
    if (builtin.os.tag != .linux) return null;
    var scratch: [128]u8 = undefined;
    const text = read("/proc/self/statm", &scratch) orelse return null;
    var tokens = std.mem.tokenizeScalar(u8, text, ' ');
    _ = tokens.next() orelse return null;
    const pages = std.fmt.parseInt(u64, tokens.next() orelse return null, 10) catch return null;
    return pages * std.heap.pageSize();
}

/// engine/prover/work_pool.zig MAX_WORKERS: a hard ceiling for one pool.
pub const pool_max_workers: usize = 32;
/// Upper bound when slots are chosen by CPU scaling or override.
pub const scaled_max_slots: usize = 32;

fn envFlag(name: []const u8) bool {
    const v = std.posix.getenv(name) orelse return false;
    return v.len != 0 and !std.mem.eql(u8, v, "0");
}

fn envCount(name: []const u8) ?usize {
    const v = std.posix.getenv(name) orelse return null;
    const n = std.fmt.parseUnsigned(usize, v, 10) catch return null;
    return if (n == 0) null else n;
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

/// Minimum cpu.max over this process's cgroup v2 path (so a child cgroup
/// quota is honoured), else the scheduler affinity count. Never nproc alone.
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

pub fn chooseScaled(workers: usize, slot_workers: usize, available_bytes: ?u64, cpu_milli: ?u64, slots_override: ?usize) Limit {
    const quota: ?usize = if (cpu_milli) |m| @intCast(@max(m / 1000, 1)) else null;
    const mem: usize = if (available_bytes) |available| @intCast(@min(scaled_max_slots, (available -| service_reserve) / class_reserve)) else 3;
    const by_pool = @max(workers / @max(slot_workers, 1), 1);
    const hw = @min(workers, quota orelse workers);
    const auto = @max(1, @min(scaled_max_slots, hw / @max(slot_workers, 1), mem));
    const slots = if (slots_override) |n| @min(n, scaled_max_slots) else auto;
    return .{ .slots = @max(1, @min(slots, by_pool)), .pool_workers = workers, .cpu_quota = quota, .memory_headroom = available_bytes };
}

fn memoryHeadroom() ?u64 {
    if (builtin.os.tag != .linux) return null;
    var scratch: [128]u8 = undefined;
    const maximum = if (read("/sys/fs/cgroup/memory.max", &scratch)) |text| std.fmt.parseInt(u64, text, 10) catch null else null;
    const used = if (read("/sys/fs/cgroup/memory.current", &scratch)) |text| std.fmt.parseInt(u64, text, 10) catch null else null;
    return if (maximum != null and used != null) maximum.? -| used.? else null;
}

pub fn current(workers: usize) Limit {
    const scale = Scale.fromEnv();
    if (fast("SLOTS") and scale.slots == null)
        return chooseFast(workers, scale.slotWorkers(), memoryHeadroom(), scale.cpu_milli orelse effectiveCpuMilli(), classReserveBytes());
    if (scale.enabled or scale.slots != null or scale.slot_workers != null)
        return chooseScaled(workers, scale.slotWorkers(), memoryHeadroom(), scale.cpu_milli orelse effectiveCpuMilli(), scale.slots);
    if (builtin.os.tag != .linux) return choose(workers, null, null);
    var scratch: [128]u8 = undefined;
    const maximum = if (read("/sys/fs/cgroup/memory.max", &scratch)) |text| std.fmt.parseInt(u64, text, 10) catch null else null;
    const used = if (read("/sys/fs/cgroup/memory.current", &scratch)) |text| std.fmt.parseInt(u64, text, 10) catch null else null;
    const cpu: ?usize = blk: {
        var tokens = std.mem.tokenizeAny(u8, read("/sys/fs/cgroup/cpu.max", &scratch) orelse break :blk null, " \t");
        const share = std.fmt.parseInt(u64, tokens.next() orelse break :blk null, 10) catch break :blk null;
        const period = std.fmt.parseInt(u64, tokens.next() orelse break :blk null, 10) catch break :blk null;
        if (period == 0) break :blk null;
        break :blk @intCast(share / period);
    };
    return choose(workers, if (maximum != null and used != null) maximum.? -| used.? else null, cpu);
}

test "class lookahead respects CPU and host headroom" {
    try std.testing.expectEqual(6, choose(16, 160 * gib, 13).slots);
    try std.testing.expectEqual(2, choose(16, 56 * gib, 13).slots);
    try std.testing.expectEqual(1, choose(1, 10 * gib, 13).slots);
    try std.testing.expectEqual(3, choose(32, null, null).slots);
    try std.testing.expectEqual(8, choose(64, 256 * gib, 64).slots);
}

test "fast lookahead uses the whole quota up to twelve slots" {
    try std.testing.expectEqual(12, chooseFast(24, 2, 400 * gib, 13600, 12 * gib).slots);
    try std.testing.expectEqual(8, chooseFast(24, 2, 133 * gib, 13600, 12 * gib).slots); // memory
    try std.testing.expectEqual(11, chooseFast(24, 2, 133 * gib, 13600, 9 * gib).slots);
    try std.testing.expectEqual(4, chooseFast(24, 2, 400 * gib, 4000, 12 * gib).slots);
    try std.testing.expectEqual(7, chooseFast(14, 2, 400 * gib, 13600, 12 * gib).slots); // pool bound
}

test "scaled lookahead follows the CPU quota and override" {
    try std.testing.expectEqual(6, chooseScaled(14, 2, 160 * gib, 13600, null).slots);
    try std.testing.expectEqual(2, chooseScaled(4, 2, 160 * gib, 4000, null).slots);
    try std.testing.expectEqual(10, chooseScaled(32, 2, 160 * gib, 48000, 10).slots);
    try std.testing.expectEqual(10, chooseScaled(32, 2, 160 * gib, 48000, null).slots); // memory: (160-32)/12
    try std.testing.expectEqual(16, chooseScaled(32, 2, 512 * gib, 48000, null).slots);
    try std.testing.expectEqual(4, chooseScaled(8, 2, 512 * gib, 13600, 9).slots); // pool bound
    try std.testing.expectEqual(@as(?u64, 13600), parseQuotaMilli("1360000 100000\n"));
    try std.testing.expectEqual(@as(?u64, null), parseQuotaMilli("max 100000"));
}
