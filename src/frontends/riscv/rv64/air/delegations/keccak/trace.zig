//! One final column-major witness; pure paired semantics reuse the old authority.
const std = @import("std");
const engine = @import("stwo_prover_engine");
pub const source_render = @import("source_render.zig");
const Storage = @import("../main_storage.zig");
const core = @import("stwo_core");
const M = core.fields.m31.M31;
const L = @import("layout.zig");
const authority = @import("stwo_riscv_precompiles").air.keccakf_authority;
const physical = @import("../../witness.zig").physical;
pub const State = authority.State;
pub const PackedRow = @import("packed_row.zig").PackedRow;
pub const BuildProfile = struct {
    fixed_ns: u64 = 0,
    metadata_ns: u64 = 0,
    zero_ns: u64 = 0,
    render_ns: u64 = 0,
    render_workers: usize = 1,
};
pub const Trace = struct {
    allocator: std.mem.Allocator,
    log_size: u32,
    calls: u32,
    first_call_id: u32,
    fixed: []M,
    main: []M,
    main_allocator: ?std.mem.Allocator = null,
    owns_main: bool = true,
    metadata: []PackedRow = &.{},
    interaction: []M = &.{},
    /// Slot geometry (pair29 unless built for throughput-r27-v1).
    geometry: L.Geometry = .pair29,
    pub fn init(a: std.mem.Allocator, inputs: []const State, first_call_id: u32) !Trace {
        return initWithLog(a, inputs, first_call_id, try L.logSize(inputs.len));
    }
    pub fn initWithLog(a: std.mem.Allocator, inputs: []const State, first_call_id: u32, log: u32) !Trace {
        return initWithLogAndMainAllocator(a, a, inputs, first_call_id, log);
    }
    pub fn initWithLogAndMainAllocator(a: std.mem.Allocator, main_allocator: std.mem.Allocator, inputs: []const State, first_call_id: u32, log: u32) !Trace {
        return build(a, .{ .owned = main_allocator }, inputs, first_call_id, log, .{ .pool = engine.work_pool.currentScopedPool() });
    }
    pub fn initWithMainBuffer(a: std.mem.Allocator, inputs: []const State, first_call_id: u32, log: u32, main: []M) !Trace {
        return build(a, .{ .borrowed = main }, inputs, first_call_id, log, .{ .pool = engine.work_pool.currentScopedPool() });
    }
    /// Native source-only attribution; the optional clock never enters AIR/FS.
    pub fn initWithLogProfiled(a: std.mem.Allocator, inputs: []const State, first_call_id: u32, log: u32, profile: *BuildProfile) !Trace {
        return build(a, .{ .owned = a }, inputs, first_call_id, log, .{ .pool = engine.work_pool.currentScopedPool(), .profile = profile });
    }
    pub const BuildOptions = struct { pool: ?*engine.work_pool.WorkPool = null, profile: ?*BuildProfile = null, geometry: L.Geometry = .pair29 };
    /// Explicit slot geometry (pair27 for throughput-r27-v1).
    pub fn initWithLogGeometry(a: std.mem.Allocator, inputs: []const State, first_call_id: u32, log: u32, geometry: L.Geometry) !Trace {
        return build(a, .{ .owned = a }, inputs, first_call_id, log, .{ .pool = engine.work_pool.currentScopedPool(), .geometry = geometry });
    }
    pub fn initWithOptions(a: std.mem.Allocator, inputs: []const State, first_call_id: u32, log: u32, options: BuildOptions) !Trace {
        return build(a, .{ .owned = a }, inputs, first_call_id, log, options);
    }
    fn build(a: std.mem.Allocator, storage: Storage.Buffer, inputs: []const State, first_call_id: u32, log: u32, options: BuildOptions) !Trace {
        const profile = options.profile;
        if (profile) |p| p.* = .{};
        const geometry = options.geometry;
        try L.validateGeometryFor(geometry, inputs.len, first_call_id, log);
        const rows_per_pair = geometry.rowsPerPair();
        const n = @as(usize, 1) << @intCast(log);
        try storage.validate(L.MAIN * n);
        if (storage == .borrowed) try Storage.exclude(&.{.{ .values = storage.borrowed, .cells = L.MAIN * n }}, std.mem.sliceAsBytes(inputs));
        var clock = if (profile != null) try std.time.Timer.start() else null;
        const fixed = try fixedColumnsForLogGeometry(a, log, geometry);
        if (profile) |p| p.fixed_ns += clock.?.lap();
        errdefer a.free(fixed);
        const metadata = try a.alloc(PackedRow, try std.math.mul(usize, try std.math.divCeil(usize, inputs.len, 2), rows_per_pair));
        errdefer a.free(metadata);
        if (clock) |*c| _ = c.lap();
        var i: usize = 0;
        while (i < inputs.len) : (i += 2) {
            const id: u32 = @intCast(@as(u64, first_call_id) + i);
            const rows = metadata[i / 2 * rows_per_pair ..][0..rows_per_pair];
            writePair(rows, geometry, id, inputs[i], if (i + 1 < inputs.len) inputs[i + 1] else null);
        }
        if (profile) |p| p.metadata_ns += clock.?.lap();
        const main = try storage.acquire(L.MAIN * n);
        errdefer storage.release(main);
        if (clock) |*c| _ = c.lap();
        try source_render.renderProfiled(metadata, main, log, options.pool, if (profile) |p| &p.render_workers else null);
        if (profile) |p| p.render_ns += clock.?.lap();
        return .{ .allocator = a, .log_size = log, .calls = @intCast(inputs.len), .first_call_id = first_call_id, .fixed = fixed, .main = main, .main_allocator = storage.allocator(), .owns_main = storage == .owned, .metadata = metadata, .geometry = geometry };
    }
    pub fn deinit(self: *Trace) void {
        self.allocator.free(self.fixed);
        if (self.owns_main and self.main.len != 0) (self.main_allocator orelse self.allocator).free(self.main);
        self.allocator.free(self.metadata);
        self.allocator.free(self.interaction);
        self.* = undefined;
    }
    pub fn size(self: *const Trace) usize {
        return @as(usize, 1) << @intCast(self.log_size);
    }
    pub fn validateMetadata(self: *const Trace) !void {
        try L.validateGeometryFor(self.geometry, self.calls, self.first_call_id, self.log_size);
        if (self.metadata.len != try std.math.mul(usize, try std.math.divCeil(usize, self.calls, 2), self.geometry.rowsPerPair())) return error.InvalidKeccakMetadata;
    }
    pub fn metadataRow(self: *const Trace, logical: usize) ![L.MAIN]M {
        const index = logical % self.size();
        return if (index < self.metadata.len) self.metadata[index].expand() else @splat(M.zero());
    }
    pub fn takeMain(self: *Trace) ![]M {
        if (!self.owns_main) return error.BorrowedCryptoMain;
        try self.validateMetadata();
        if (self.main.len != L.MAIN * self.size()) return error.InvalidKeccakMainPhase;
        const result = self.main;
        self.main = &.{};
        return result;
    }
    pub fn releaseMain(self: *Trace) !void {
        try self.validateMetadata();
        if (self.main.len != L.MAIN * self.size()) return error.InvalidCryptoMainPhase;
        if (self.owns_main) (self.main_allocator orelse self.allocator).free(self.main);
        self.main = &.{};
    }
    pub fn mainRow(self: *const Trace, logical: usize) [L.MAIN]M {
        var row: [L.MAIN]M = undefined;
        const r = physical(logical % self.size(), self.log_size);
        for (&row, 0..) |*v, c| v.* = self.main[c * self.size() + r];
        return row;
    }
};
pub fn fixedColumns(a: std.mem.Allocator, calls: u32, first_call_id: u32) ![]M {
    const log = try L.logSize(calls);
    try L.validateGeometry(calls, first_call_id, log);
    return fixedColumnsForLog(a, log);
}
/// One domain-only row. Incomplete tail slots retain phase0 so the header
/// transitions to inactive, but cannot recombine output across the domain wrap.
pub fn fixedAt(log: u32, logical: usize) ![L.FIXED]M {
    if (log < 5 or log > 26) return error.InvalidKeccakComponentGeometry;
    const n = @as(usize, 1) << @intCast(log);
    if (logical >= n) return error.InvalidKeccakComponentGeometry;
    const complete = logical < n / L.ROWS_PER_PAIR * L.ROWS_PER_PAIR;
    const phase = logical % L.ROWS_PER_PAIR;
    var row: [L.FIXED]M = @splat(M.zero());
    if (phaseEnabled(phase, complete)) row[phase] = M.one();
    row[L.FIRST] = M.fromCanonical(@intFromBool(logical == 0));
    row[L.SLOT_INDEX] = M.fromCanonical(@intCast(logical / L.ROWS_PER_PAIR));
    row[L.COMPLETE_SLOT] = M.fromCanonical(@intFromBool(complete));
    return row;
}
fn phaseEnabled(phase: usize, complete: bool) bool {
    // Phase26 reads +1/+2. A final partial slot may have no such output rows;
    // wrapping them to the first active input would impose a false equation.
    return phase != 26 or complete;
}
/// Materialize only the packed representation. An inactive B still runs the
/// zero-input permutation, since the paired round equations cover both planes.
fn writePair(rows: []PackedRow, geometry: L.Geometry, id: u32, a: State, b: ?State) void {
    const left = authority.buildTrace(a);
    const right = authority.buildTrace(b orelse @splat(0));
    const base = PackedRow{ .id = id, .flags = if (b != null) 3 else 1 };
    const first: usize = if (geometry == .pair29) 2 else 1;
    for ([_]usize{ 0, authority.round_count }, [_]usize{ 0, rows.len - first }) |round, plane| {
        rows[plane] = base;
        rows[plane].state_a = left[round];
        if (geometry == .pair27) {
            for (&rows[plane].state_a) |*word| word.* = ~word.*;
        } else {
            rows[plane + 1] = base;
            rows[plane + 1].state_a = right[round];
        }
    }
    for (rows[first..][0 .. authority.round_count + 1], 0..) |*row, round| {
        row.* = base;
        row.state_a = left[round];
        row.state_b = right[round];
        if (round == authority.round_count) break;
        inline for (0..5) |x| {
            inline for (0..5) |y| {
                row.parity_a[x] ^= row.state_a[authority.laneIndex(x, y)];
                row.parity_b[x] ^= row.state_b[authority.laneIndex(x, y)];
            }
        }
    }
}
/// Fixed columns of slot geometry `geometry` (pair29: `fixedColumnsForLog`).
/// pair27 enables every phase: each of its equations that reads a
/// neighbouring row is gated by the slot's active flag, and COMPLETE_SLOT
/// already forces an incomplete tail slot inactive.
pub fn fixedColumnsForLogGeometry(a: std.mem.Allocator, log: u32, geometry: L.Geometry) ![]M {
    if (log < 5 or log > 26) return error.InvalidKeccakComponentGeometry;
    const n = @as(usize, 1) << @intCast(log);
    const rows = geometry.rowsPerPair();
    const data = try a.alloc(M, L.FIXED * n);
    @memset(data, M.zero());
    data[L.FIRST * n + physical(0, log)] = M.one();
    const complete_rows = n / rows * rows;
    for (0..n) |r| {
        const logical = core.utils.circleDomainIndexToCosetIndex(core.utils.bitReverseIndex(r, log), log);
        const phase = geometry.phaseColumn(logical % rows);
        if (geometry == .pair27 or phaseEnabled(phase, logical < complete_rows)) data[phase * n + r] = M.one();
        data[L.SLOT_INDEX * n + r] = M.fromCanonical(@intCast(logical / rows));
        data[L.COMPLETE_SLOT * n + r] = M.fromCanonical(@intFromBool(logical < complete_rows));
    }
    return data;
}
/// Immutable for one geometry. Request counts and call IDs occur only in main.
pub fn fixedColumnsForLog(a: std.mem.Allocator, log: u32) ![]M {
    return fixedColumnsForLogGeometry(a, log, .pair29);
}
