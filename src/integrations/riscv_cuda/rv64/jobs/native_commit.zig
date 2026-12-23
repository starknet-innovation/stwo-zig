//! Enqueue-only MAIN/INTER commitments on the job stream. The stable height
//! order is shared by the B2N, N2B and mixed-height Blake2s tree. The raw
//! witness can be separate or at its last use. Coefficients stay in the job
//! arena for PCS, with views indexed by original column. Copy the root to
//! the slab and optionally mix it directly, without a join or host readback.
const std = @import("std");
const api = @import("api.zig");
const Circle = @import("circle_twiddles.zig");

pub const Encoding = enum { evaluations, coefficients };
/// Geometry only: fixed per class, known at stage time.
pub const Shape = struct { log_size: u32, encoding: Encoding };
/// One input column at enqueue: device words in the job's exec context
/// (`device`) or host words staged by `CommitPlan.stage` (`host`).
pub const Input = struct { device: ?[*]const u32 = null, host: []const u32 = &.{} };

/// An independently admitted immutable image of selected columns' LDEs
/// at this rate. Offsets use coefficient words in original column order.
pub const FixedEvaluations = struct {
    buffer: api.DeviceBuffer,
    offsets: []const ?usize,
    populate: bool,
};

pub const MixedSegment = extern struct {
    columns: [*]const u32,
    stride_words: u64,
    capacity_words: u64,
    source_size: u32,
    reserved: u32 = 0,
};
comptime {
    if (@sizeOf(MixedSegment) != 32) @compileError("trace commitment ABI mismatch");
}
// Exported by the frozen base image; signatures as rv64/trace_commit.zig binds them.
pub const B2n = *const fn ([*]const u32, usize, [*]u32, usize, u32, u32, [*]const u32, u32, u32, *anyopaque, *u32) callconv(.c) c_int;
pub const N2bColumns = *const fn ([*]const u32, usize, [*]const u32, [*]u32, usize, u32, u32, [*]const u32, u32, u32, *anyopaque, *u32) callconv(.c) c_int;
pub const N2bCompact = *const fn ([*]const u32, usize, [*]const u32, [*]u32, usize, u32, u32, [*]const u32, u32, u32, usize, ?*anyopaque, *u32) callconv(.c) c_int;
pub const Tree = *const fn (*anyopaque, u32, [*]const MixedSegment, u32, u32, [*]u32, u64) callconv(.c) c_int;
pub const TreeSeparatePrefix = *const fn (*anyopaque, u32, [*]const MixedSegment, u32, u32, [*]u32, u64, ?[*]u32, u64) callconv(.c) c_int;
pub const PrefixWorkspace = *const fn ([*]const MixedSegment, u32, *u64) callconv(.c) c_int;
const Copies = @import("column_copy_runs.zig");
pub const CopyD2d = Copies.Copy;
/// Descriptor-addressed LDE (rv64/trace_commit.zig `n2b`, the beta >= 2 path).
pub const N2bAddressed = *const fn ([*]u32, usize, ?*const anyopaque, u32, usize, u32, [*]const u32, u32, u32, *anyopaque, u32, *u32) callconv(.c) c_int;
pub const Symbols = struct {
    b2n: B2n,
    n2b_columns: N2bColumns,
    n2b_addressed: ?N2bAddressed = null,
    n2b_compact: ?N2bCompact = null,
    tree: Tree,
    tree_separate_prefix: ?TreeSeparatePrefix = null,
    prefix_workspace: ?PrefixWorkspace,
    copy_d2d: CopyD2d,
    validate_allocation: ?Copies.Validate = null,
    pub fn load(base: *std.DynLib) !Symbols {
        return .{
            .b2n = base.lookup(B2n, "stwo_ntt_b2n_columns_compact_on") orelse return error.MissingTraceCommitSymbol,
            .n2b_columns = base.lookup(N2bColumns, "stwo_lde_n2b_columns_on") orelse return error.MissingTraceCommitSymbol,
            .tree = base.lookup(Tree, "stwo_rv64_trace_tree_on") orelse return error.MissingTraceCommitSymbol,
            .tree_separate_prefix = base.lookup(TreeSeparatePrefix, "stwo_rv64_trace_tree_separate_prefix_on"),
            .prefix_workspace = base.lookup(PrefixWorkspace, "stwo_rv64_trace_prefix_workspace_words"),
            .copy_d2d = base.lookup(CopyD2d, "stwo_exec_context_memcpy_d2d_async") orelse return error.MissingTraceCommitSymbol,
            .validate_allocation = base.lookup(Copies.Validate, "stwo_exec_context_validate_allocation"),
            .n2b_compact = base.lookup(N2bCompact, "stwo_lde_n2b_columns_compact_on"),
            .n2b_addressed = base.lookup(N2bAddressed, "stwo_lde_n2b_addressed_on"),
        };
    }
};

/// Result of `enqueue`: the compact coefficient image (job arena; free it
/// after the PCS) and per-column views in ORIGINAL column order.
pub const Committed = struct {
    coefficients: api.DeviceBuffer,
    root: [*]const u32,
    node_storage: ?api.DeviceBuffer = null,
    /// Exact sorted evaluations followed by the complete Merkle tree.
    opening_image: ?api.DeviceBuffer = null,
    pub fn column(self: Committed, plan: *const CommitPlan, original: usize) api.DeviceBuffer {
        return .{ .ptr = self.coefficients.ptr + plan.offsets[original], .words = @as(usize, 1) << @intCast(plan.shapes[original].log_size) };
    }
};

pub const CommitPlan = struct {
    a: std.mem.Allocator,
    shapes: []Shape,
    order: []usize,
    offsets: []usize,
    /// Sorted-order coefficient logs (the N2B per-column log vector).
    logs: []u32,
    beta: u32,
    coefficient_cells: usize,
    eval_cells: usize,
    eval_log: u32,
    tree_words: usize,
    // Staged in phase 1.
    twiddles: ?api.DeviceBuffer = null,
    logs_device: ?api.DeviceBuffer = null,
    host_staged: ?api.DeviceBuffer = null,
    host_offsets: []usize,
    /// beta >= 2: per-placement LDE descriptors (6 words per sorted column,
    /// then the sorted logs), addressed from the lower of the coefficient and
    /// evaluation buffers, which enqueue allocates back to back.
    descriptors_device: ?api.DeviceBuffer = null,
    placement: api.Placement = .bottom,
    /// Request jobs adopt install-time resources; a class-cache miss fails
    /// before uploading a new twiddle region.
    require_warm: bool = false,

    pub fn init(a: std.mem.Allocator, shapes: []const Shape, beta: u32) !CommitPlan {
        if (shapes.len == 0 or beta < 1 or beta > 4) return error.UnsupportedTraceCommitGeometry;
        const own = try a.dupe(Shape, shapes);
        errdefer a.free(own);
        const order = try a.alloc(usize, shapes.len);
        errdefer a.free(order);
        const offsets = try a.alloc(usize, shapes.len);
        errdefer a.free(offsets);
        const logs = try a.alloc(u32, shapes.len);
        errdefer a.free(logs);
        const host_offsets = try a.alloc(usize, shapes.len);
        errdefer a.free(host_offsets);
        if (!@import("../trace_stream_plan.zig").orderByHeight(own, order, 3, 28 - beta)) return error.UnsupportedTraceCommitGeometry;
        var cells: usize = 0;
        var max_log: u32 = 0;
        for (order, logs) |original, *log| {
            const s = own[original];
            offsets[original] = cells;
            cells = try std.math.add(usize, cells, @as(usize, 1) << @intCast(s.log_size));
            max_log = @max(max_log, s.log_size);
            log.* = s.log_size;
        }
        const eval_log = max_log + beta;
        return .{ .a = a, .shapes = own, .order = order, .offsets = offsets, .logs = logs, .beta = beta, .coefficient_cells = cells, .eval_cells = try std.math.mul(usize, cells, @as(usize, 1) << @intCast(beta)), .eval_log = eval_log, .tree_words = ((@as(usize, 2) << @intCast(eval_log)) - 1) * 8, .host_offsets = host_offsets };
    }
    pub fn deinit(self: *CommitPlan) void {
        inline for (.{ "shapes", "order", "offsets", "logs", "host_offsets" }) |f| self.a.free(@field(self, f));
        self.* = undefined;
    }
    pub fn twiddleWords(self: *const CommitPlan) usize {
        return @as(usize, 1) << @intCast(self.eval_log);
    }
    /// Upper bound of enqueue-time arena words (coefficients + LDE + tree + prefix banks).
    pub fn deviceWords(self: *const CommitPlan) usize {
        // Prefix banks: at most 48 words per row of the largest non-final height (trace_commit.zig).
        // beta >= 2 with caller storage also holds a temporary coefficient region.
        const extra = if (self.beta == 1) 0 else self.auxWords() + 3 * 64;
        return self.coefficient_cells + self.eval_cells + self.tree_words + 48 * (@as(usize, 1) << @intCast(self.eval_log - 1)) + 3 * 64 + extra;
    }
    /// Phase-1 arena words (logs + staged host columns); twiddles are persistent.
    pub fn stagedWords(self: *const CommitPlan, host_words: usize) usize {
        return host_words + if (self.beta == 1) self.logs.len else 7 * self.logs.len + 64;
    }
    /// All-device commits need no placeholder host inputs or offsets.
    pub fn stageDevice(self: *CommitPlan, s: *api.Stager, columns: usize) !void {
        if (columns != self.shapes.len) return error.TraceCommitInputCount;
        const tw = try s.persistent(Circle.pairKey(self.eval_log), self.twiddleWords());
        if (tw.fresh and self.require_warm) return error.GpuNativeTwiddlesNotWarmed;
        if (tw.fresh) try Circle.fill(self.a, s, tw.buffer, self.eval_log, .both);
        self.twiddles = tw.buffer;
        self.host_staged = null;
        try self.stageLayout(s);
    }
    fn stageLayout(self: *CommitPlan, s: anytype) !void {
        self.placement = s.placement;
        if (self.beta == 1) {
            const logs = try s.alloc(self.logs.len);
            try s.upload(logs, self.logs);
            self.logs_device = logs;
        } else {
            const words = try s.pinned(7 * self.logs.len);
            self.addressedDescriptors(s.placement, words);
            const d = try s.alloc(words.len);
            try s.upload(d, words);
            self.descriptors_device = d;
            // Compact LDE reads the same sorted logs as the addressed tail.
            self.logs_device = try d.slice(6 * self.logs.len, self.logs.len);
        }
    }
    pub fn stage(self: *CommitPlan, s: *api.Stager, inputs: []const Input) !void {
        try self.stageDevice(s, inputs.len);
        const host_words = try Copies.hostWords(inputs, self.shapes, self.host_offsets, error.InvalidTraceCommitInput);
        if (host_words != 0) {
            const staged = try s.alloc(host_words);
            try Copies.uploadHost(s, staged, inputs, self.host_offsets);
            self.host_staged = staged;
        }
    }
    const granule = @import("worker.zig").Arena.granule;
    /// The addressed LDE reads its descriptors and twiddles from inside its
    /// arena range (legacy co-locates them), so enqueue allocates an aux region
    /// {forward twiddles, descriptors} right after the evaluations.
    fn auxWords(self: *const CommitPlan) usize {
        return self.twiddleWords() / 2 + 7 * self.order.len;
    }
    /// Word offsets {coefficients, evaluations, aux} inside the one region the
    /// addressed path allocates. The {evaluations, aux} tail sits on the side
    /// the arena reclaims first (high end on bottom, low end on top), so it is
    /// freed after the tree while the coefficients stay for the PCS.
    fn addressedBases(self: *const CommitPlan, placement: api.Placement) [3]usize {
        const c = std.mem.alignForward(usize, self.coefficient_cells, granule);
        const v = std.mem.alignForward(usize, self.eval_cells, granule);
        const x = std.mem.alignForward(usize, self.auxWords(), granule);
        return if (placement == .bottom) .{ 0, c, c + v } else .{ x + v, x, 0 };
    }
    /// The legacy descriptor table (trace_commit.zig): per sorted column
    /// {coefficient offset u64, evaluation offset u64, log, 0}, then the logs.
    pub fn addressedDescriptors(self: *const CommitPlan, placement: api.Placement, out: []u32) void {
        const bases = self.addressedBases(placement);
        const n = self.order.len;
        std.debug.assert(out.len == 7 * n);
        var eval_offset: usize = bases[1];
        for (self.order, 0..) |original, i| {
            const log = self.shapes[original].log_size;
            const coefficient = bases[0] + self.offsets[original];
            out[6 * i ..][0..6].* = .{ @truncate(coefficient), @truncate(@as(u64, coefficient) >> 32), @truncate(eval_offset), @truncate(@as(u64, eval_offset) >> 32), log, 0 };
            out[6 * n + i] = log;
            eval_offset += @as(usize, 1) << @intCast(log + self.beta);
        }
    }
    fn regionWords(self: *const CommitPlan) usize {
        // Every part is granule-rounded: the top layout puts aux first.
        return std.mem.alignForward(usize, self.coefficient_cells, granule) + std.mem.alignForward(usize, self.eval_cells, granule) + std.mem.alignForward(usize, self.auxWords(), granule);
    }
    fn tail(self: *const CommitPlan, region: api.DeviceBuffer) api.DeviceBuffer {
        const bases = self.addressedBases(self.placement);
        return if (self.placement == .bottom) .{ .ptr = region.ptr + bases[1], .words = region.words - bases[1] } else .{ .ptr = region.ptr, .words = bases[0] };
    }
    /// Optional worker-owned LDE scratch and an INTER witness written at
    /// final coefficient offsets. Input alias checks still apply.
    pub fn enqueueUsingEvaluations(self: *const CommitPlan, sym: Symbols, e: anytype, inputs: []const Input, root_out: api.DeviceBuffer, retain: bool, shared: ?api.DeviceBuffer, written: ?api.DeviceBuffer) !Committed {
        if (shared == null and written == null) return self.enqueueWithNodes(sym, e, inputs, root_out, true, retain);
        if (!self.compact(sym)) return error.UnsupportedTraceCommitGeometry;
        const evaluations = if (shared) |workspace| try workspace.slice(0, self.eval_cells) else null;
        return self.enqueueIntoWithNodes(sym, e, inputs, written orelse try e.alloc(self.coefficient_cells), root_out, true, retain, null, null, evaluations);
    }

    /// Phase 2. `root_out`: 8-word slab field. `mix`: mix the root into e.channel.
    pub fn enqueue(self: *const CommitPlan, sym: Symbols, e: anytype, inputs: []const Input, root_out: api.DeviceBuffer, mix: bool) !Committed {
        return self.enqueueWithNodes(sym, e, inputs, root_out, mix, false);
    }

    /// Keep the Merkle nodes in their original allocation through openings.
    /// On older images `node_storage` also owns the packed prefix tail.
    pub fn enqueueWithNodes(self: *const CommitPlan, sym: Symbols, e: anytype, inputs: []const Input, root_out: api.DeviceBuffer, mix: bool, retain: bool) !Committed {
        if (!self.compact(sym)) {
            const region = try e.alloc(self.regionWords());
            return self.enqueueAddressed(sym, e, inputs, region, root_out, mix, retain);
        }
        return self.enqueueIntoWithNodes(sym, e, inputs, try e.alloc(self.coefficient_cells), root_out, mix, retain, null, null, null);
    }
    /// beta >= 2 (the D2 native profile, blowup 4): the legacy arena path, in
    /// one `regionWords` allocation {coefficients, evaluations, aux}. Returns
    /// the coefficient view; the evaluation/aux tail is freed after the tree.
    fn enqueueAddressed(self: *const CommitPlan, sym: Symbols, e: anytype, inputs: []const Input, region: api.DeviceBuffer, root_out: api.DeviceBuffer, mix: bool, retain: bool) !Committed {
        const n2b = sym.n2b_addressed orelse return error.MissingTraceCommitSymbol;
        const descriptors = self.descriptors_device orelse return error.TraceCommitNotStaged;
        const tw = self.twiddles orelse return error.TraceCommitNotStaged;
        if (inputs.len != self.shapes.len or root_out.words < 8 or region.words < self.regionWords()) return error.TraceCommitInputCount;
        const bases = self.addressedBases(self.placement);
        const coefficients = try region.slice(bases[0], self.coefficient_cells);
        const evaluations = try region.slice(bases[1], self.eval_cells);
        const aux = try region.slice(bases[2], self.auxWords());
        const stream = e.stream();
        try self.ingressAndInterpolate(sym, e.ctx(), stream, inputs, coefficients);
        const base = region.ptr;
        const span = region.words;
        const tw_words = self.twiddleWords() / 2;
        try check(sym.copy_d2d(e.ctx(), aux.ptr, tw.ptr, tw_words * 4));
        try check(sym.copy_d2d(e.ctx(), aux.ptr + tw_words, descriptors.ptr, 7 * self.order.len * 4));
        var launches: u32 = 0;
        var segments: [96]MixedSegment = undefined;
        var segment_count: usize = 0;
        var eval_offset: usize = 0;
        var first: usize = 0;
        while (first < self.order.len) {
            const log = self.shapes[self.order[first]].log_size + self.beta;
            var end = first + 1;
            while (end < self.order.len and self.shapes[self.order[end]].log_size + self.beta == log) : (end += 1) {}
            const rows = @as(usize, 1) << @intCast(log);
            try checkAt(@src().line, n2b(base, span, aux.ptr + tw_words + 6 * first, @intCast(end - first), bases[1] + eval_offset, log, aux.ptr + tw_words - rows / 2, @intCast(rows / 2), @intCast(rows / 2), stream, 1, &launches));
            if (segment_count == segments.len) return error.UnsupportedTraceCommitGeometry;
            segments[segment_count] = .{ .columns = evaluations.ptr + eval_offset, .stride_words = rows, .capacity_words = rows * (end - first), .source_size = @intCast(rows) };
            segment_count += 1;
            eval_offset += rows * (end - first);
            first = end;
        }
        const nodes = try self.treeAndRoot(sym, e, segments[0..segment_count], root_out, mix, retain, null);
        e.free(self.tail(region));
        return .{ .coefficients = coefficients, .root = root_out.ptr, .node_storage = nodes };
    }
    fn ingressAndInterpolate(self: *const CommitPlan, sym: Symbols, ctx: *anyopaque, stream: *anyopaque, inputs: []const Input, coefficients: api.DeviceBuffer) !void {
        const tw = self.twiddles orelse return error.TraceCommitNotStaged;
        var copies = Copies.Runs{ .ctx = ctx, .copy = sym.copy_d2d, .validate = sym.validate_allocation };
        // The compact B2N already takes distinct input/output slabs. In
        // particular, stage two still needs the raw evaluations after MAIN.
        const source_image = try self.evaluationImage(inputs, coefficients.ptr, &copies);
        if (source_image == null) {
            for (self.order) |original| {
                const count = @as(usize, 1) << @intCast(self.shapes[original].log_size);
                const source: [*]const u32 = if (inputs[original].device) |d| d else (self.host_staged orelse return error.TraceCommitNotStaged).ptr + self.host_offsets[original];
                const dst = coefficients.ptr + self.offsets[original];
                if (dst != source) try copies.push(dst, source, count);
            }
            try copies.finish();
        }
        var launches: u32 = 0;
        var first: usize = 0;
        while (first < self.order.len) {
            const shape = self.shapes[self.order[first]];
            if (shape.encoding != .evaluations) {
                first += 1;
                continue;
            }
            var end = first + 1;
            while (end < self.order.len and self.shapes[self.order[end]].log_size == shape.log_size and self.shapes[self.order[end]].encoding == .evaluations) : (end += 1) {}
            const rows = @as(usize, 1) << @intCast(shape.log_size);
            const offset = self.offsets[self.order[first]];
            try check(sym.b2n((source_image orelse coefficients.ptr) + offset, rows, coefficients.ptr + offset, rows, shape.log_size, @intCast(end - first), tw.ptr + self.twiddleWords() - rows / 2, @intCast(rows / 2), @intCast(rows / 2), stream, &launches));
            first = end;
        }
    }
    fn evaluationImage(self: *const CommitPlan, inputs: []const Input, dst: [*]u32, copies: *Copies.Runs) !?[*]const u32 {
        const src = inputs[self.order[0]].device orelse return null;
        if (src == dst or copies.validate == null) return null;
        for (inputs, self.shapes, self.offsets) |input, shape, offset| {
            const column = input.device orelse return null;
            if (shape.encoding != .evaluations) return null;
            const bytes = try std.math.mul(usize, offset, 4);
            if (@intFromPtr(column) != try std.math.add(usize, @intFromPtr(src), bytes)) return null;
        }
        return if (try copies.separate(src, dst, self.coefficient_cells)) src else null;
    }
    fn treeAndRoot(self: *const CommitPlan, sym: Symbols, e: anytype, segments: []const MixedSegment, root_out: api.DeviceBuffer, mix: bool, retain: bool, owned_nodes: ?api.DeviceBuffer) !?api.DeviceBuffer {
        var prefix_rows: usize = 0;
        for (segments[0 .. segments.len - 1]) |s| prefix_rows = @max(prefix_rows, s.source_size);
        var prefix_words = prefix_rows * 48;
        if (sym.prefix_workspace) |query| {
            var words: u64 = 0;
            try check(query(segments.ptr, @intCast(segments.len), &words));
            if (words > prefix_words) return error.InvalidTracePrefixWorkspace;
            prefix_words = @intCast(words);
        }
        const tree = owned_nodes orelse try e.alloc(self.tree_words + prefix_words);
        if (owned_nodes != null) {
            const prefix = if (prefix_words != 0) try e.alloc(prefix_words) else null;
            try checkAt(@src().line, sym.tree_separate_prefix.?(e.ctx(), 0, segments.ptr, @intCast(segments.len), self.eval_log, tree.ptr, tree.words, if (prefix) |b| b.ptr else null, prefix_words));
            if (prefix) |b| e.free(b);
        } else try checkAt(@src().line, sym.tree(e.ctx(), 0, segments.ptr, @intCast(segments.len), self.eval_log, tree.ptr, tree.words));
        try check(sym.copy_d2d(e.ctx(), root_out.ptr, tree.ptr + self.tree_words - 8, 32));
        if (mix) try e.channel.mixRootFromTree(.{ .ptr = root_out.ptr, .words = 8 });
        if (retain) return tree;
        e.free(tree);
        return null;
    }
    /// An input can share its own sorted column. Any other overlap with the
    /// destination needs a gather before interpolation can start overwriting it.
    fn needsStaging(self: *const CommitPlan, inputs: []const Input, output: api.DeviceBuffer) !bool {
        const begin = @intFromPtr(output.ptr);
        const end = try std.math.add(usize, begin, try std.math.mul(usize, self.coefficient_cells, 4));
        for (inputs, self.offsets, self.shapes) |input, offset, shape| if (input.device) |ptr| {
            const src = @intFromPtr(ptr);
            if (src >= end or src == begin + offset * 4) continue;
            const bytes = @as(usize, 4) << @intCast(shape.log_size);
            if (try std.math.add(usize, src, bytes) > begin) return true;
        };
        return false;
    }

    /// Commit in caller-owned storage, including a witness already written at
    /// the final sorted offsets. Older addressed images keep their original ABI.
    pub fn enqueueInto(self: *const CommitPlan, sym: Symbols, e: anytype, inputs: []const Input, coefficients: api.DeviceBuffer, root_out: api.DeviceBuffer, mix: bool) !Committed {
        return self.enqueueIntoWithNodes(sym, e, inputs, coefficients, root_out, mix, false, null, null, null);
    }

    /// Check the entire destination before a kernel writes a contiguous group.
    pub fn sortedSpan(self: *const CommitPlan, storage: api.DeviceBuffer, first: usize, width: usize, shape: Shape, comptime invalid: anyerror) !api.DeviceBuffer {
        if (width == 0 or first > self.shapes.len or width > self.shapes.len - first) return invalid;
        const rows = @as(usize, 1) << @intCast(shape.log_size);
        const offset = self.offsets[first];
        for (self.shapes[first..][0..width], self.offsets[first..][0..width], 0..) |s, at, i|
            if (s.log_size != shape.log_size or s.encoding != shape.encoding or at != offset + i * rows) return invalid;
        return storage.slice(offset, width * rows);
    }
    pub fn compact(self: *const CommitPlan, sym: Symbols) bool {
        return self.beta == 1 or sym.n2b_compact != null;
    }
    pub fn canRetainSeparateNodes(self: *const CommitPlan, sym: Symbols) bool {
        return sym.tree_separate_prefix != null and self.compact(sym);
    }

    /// The request owns the node span through its Stage-2 opening.
    pub fn enqueueIntoResident(self: *const CommitPlan, sym: Symbols, e: anytype, inputs: []const Input, coefficients: api.DeviceBuffer, root_out: api.DeviceBuffer, nodes: ?api.DeviceBuffer) !Committed {
        if (nodes) |b| if (!self.canRetainSeparateNodes(sym) or b.words != self.tree_words) return error.TraceCommitInputCount;
        return self.enqueueIntoWithNodes(sym, e, inputs, coefficients, root_out, true, nodes != null, nodes, null, null);
    }

    pub fn enqueueFixed(self: *const CommitPlan, sym: Symbols, e: anytype, inputs: []const Input, coefficients: api.DeviceBuffer, root_out: api.DeviceBuffer, cache: FixedEvaluations) !Committed {
        if (cache.offsets.len != self.shapes.len or (self.beta != 1 and sym.n2b_compact == null))
            return error.InvalidFixedEvaluationCache;
        const scale = @as(usize, 1) << @intCast(self.beta);
        for (self.shapes, cache.offsets) |shape, offset| if (offset) |at| {
            if (!cache.populate and shape.encoding != .coefficients) return error.InvalidFixedEvaluationCache;
            const start = try std.math.mul(usize, at, scale);
            const rows = @as(usize, 1) << @intCast(shape.log_size + self.beta);
            _ = cache.buffer.slice(start, rows) catch return error.InvalidFixedEvaluationCache;
        };
        return self.enqueueIntoWithNodes(sym, e, inputs, coefficients, root_out, false, false, null, cache, null);
    }

    fn enqueueIntoWithNodes(self: *const CommitPlan, sym: Symbols, e: anytype, inputs: []const Input, coefficients: api.DeviceBuffer, root_out: api.DeviceBuffer, mix: bool, retain: bool, resident_nodes: ?api.DeviceBuffer, fixed_evaluations: ?FixedEvaluations, shared_evaluations: ?api.DeviceBuffer) !Committed {
        if (inputs.len != self.shapes.len or root_out.words < 8 or coefficients.words < self.coefficient_cells) return error.TraceCommitInputCount;
        if (!self.compact(sym)) {
            const region = try e.alloc(self.regionWords());
            const scratch = try self.enqueueAddressed(sym, e, inputs, region, root_out, mix, retain);
            try check(sym.copy_d2d(e.ctx(), coefficients.ptr, scratch.coefficients.ptr, self.coefficient_cells * 4));
            e.free(.{ .ptr = scratch.coefficients.ptr, .words = std.mem.alignForward(usize, self.coefficient_cells, granule) });
            return .{ .coefficients = coefficients, .root = root_out.ptr, .node_storage = scratch.node_storage };
        }
        const overlap = try self.needsStaging(inputs, coefficients);
        const gathered = if (overlap) try e.alloc(self.coefficient_cells) else coefficients;
        try self.ingressAndInterpolate(sym, e.ctx(), e.stream(), inputs, gathered);
        const tw = self.twiddles orelse return error.TraceCommitNotStaged;
        const logs = self.logs_device orelse return error.TraceCommitNotStaged;
        var launches: u32 = 0;
        const owned_nodes: ?api.DeviceBuffer = resident_nodes orelse if (retain and sym.tree_separate_prefix != null) try e.alloc(self.tree_words) else null;
        const evaluations = shared_evaluations orelse try e.alloc(self.eval_cells);
        var segments: [96]MixedSegment = undefined;
        var segment_count: usize = 0;
        var copies = Copies.Runs{ .ctx = e.ctx(), .copy = sym.copy_d2d, .validate = sym.validate_allocation };
        const scale = @as(usize, 1) << @intCast(self.beta);
        const cached = if (fixed_evaluations) |cache| if (!cache.populate) cache else null else null;
        var first: usize = 0;
        while (first < self.order.len) {
            const log = self.shapes[self.order[first]].log_size + self.beta;
            var end = first + 1;
            while (end < self.order.len and self.shapes[self.order[end]].log_size + self.beta == log) : (end += 1) {}
            const rows = @as(usize, 1) << @intCast(log);
            const count = @as(usize, 1) << @intCast(self.shapes[self.order[first]].log_size);
            const dst = evaluations.ptr + self.offsets[self.order[first]] * scale;
            const fwd = tw.ptr + self.twiddleWords() / 2 - rows / 2;
            const half: u32 = @intCast(rows / 2);
            var i = first;
            while (i < end) {
                const column = self.order[i];
                const target = evaluations.ptr + self.offsets[column] * scale;
                if (cached) |cache| if (cache.offsets[column]) |offset| {
                    try copies.push(target, cache.buffer.ptr + offset * scale, rows);
                    i += 1;
                    continue;
                };
                const src = gathered.ptr + self.offsets[column];
                var next = i + 1;
                while (next < end and (cached == null or cached.?.offsets[self.order[next]] == null)) : (next += 1) {}
                const columns: u32 = @intCast(next - i);
                if (self.beta != 1) {
                    try check(sym.n2b_compact.?(src, count, logs.ptr + i, target, rows, log, columns, fwd, half, half, count, e.stream(), &launches));
                } else try check(sym.n2b_columns(src, count, logs.ptr + i, target, rows, log, columns, fwd, half, half, e.stream(), &launches));
                i = next;
            }
            if (segment_count == segments.len) return error.UnsupportedTraceCommitGeometry;
            segments[segment_count] = .{ .columns = dst, .stride_words = rows, .capacity_words = rows * (end - first), .source_size = @intCast(rows) };
            segment_count += 1;
            first = end;
        }
        if (fixed_evaluations) |cache| if (cache.populate) for (self.order) |column| {
            const at = cache.offsets[column] orelse continue;
            const rows = @as(usize, 1) << @intCast(self.shapes[column].log_size + self.beta);
            try copies.push(cache.buffer.ptr + at * scale, evaluations.ptr + self.offsets[column] * scale, rows);
        };
        try copies.finish();
        const nodes = try self.treeAndRoot(sym, e, segments[0..segment_count], root_out, mix, retain, owned_nodes);
        if (shared_evaluations == null) e.free(evaluations);
        if (overlap) {
            try check(sym.copy_d2d(e.ctx(), coefficients.ptr, gathered.ptr, self.coefficient_cells * 4));
            e.free(gathered);
        }
        return .{ .coefficients = coefficients, .root = root_out.ptr, .node_storage = nodes };
    }
};

/// Request-local staging headers over immutable class geometry. stage()
/// writes host_offsets, so concurrent jobs must never borrow that array.
pub fn jobCopy(a: std.mem.Allocator, plan: *const CommitPlan) !CommitPlan {
    var copy = plan.*;
    copy.host_offsets = try a.dupe(usize, plan.host_offsets);
    copy.twiddles = null;
    copy.logs_device = null;
    copy.host_staged = null;
    copy.descriptors_device = null;
    return copy;
}
pub fn freeJobCopy(a: std.mem.Allocator, plan: *CommitPlan) void {
    a.free(plan.host_offsets);
    plan.* = undefined;
}

test "commit job copies keep staging offsets private while borrowing immutable geometry" {
    const a = std.testing.allocator;
    var plan = try CommitPlan.init(a, &.{.{ .log_size = 3, .encoding = .evaluations }}, 2);
    defer plan.deinit();
    plan.host_offsets[0] = 17;
    var one = try jobCopy(a, &plan);
    defer freeJobCopy(a, &one);
    var two = try jobCopy(a, &plan);
    defer freeJobCopy(a, &two);
    one.host_offsets[0] = 31;
    two.host_offsets[0] = 53;
    try std.testing.expectEqual(@as(usize, 17), plan.host_offsets[0]);
    try std.testing.expectEqual(@as(usize, 31), one.host_offsets[0]);
    try std.testing.expectEqual(@as(usize, 53), two.host_offsets[0]);
    try std.testing.expect(one.shapes.ptr == plan.shapes.ptr and two.logs.ptr == plan.logs.ptr);
    try std.testing.expect(one.twiddles == null and one.logs_device == null and one.host_staged == null and one.descriptors_device == null);
}

fn check(code: c_int) !void {
    if (code != 0) return error.CudaEnqueueFailed;
}
/// Failure-only diagnostic (names the call site and native status).
fn checkAt(line: u32, code: c_int) !void {
    if (code != 0) {
        std.debug.print("M8_NATIVE_COMMIT_ENQUEUE_FAILED line={} status={}\n", .{ line, code });
        return error.CudaEnqueueFailed;
    }
}

test "commit plan sorts by height stably and lays out the compact coefficient image" {
    var plan = try CommitPlan.init(std.testing.allocator, &.{ .{ .log_size = 5, .encoding = .evaluations }, .{ .log_size = 3, .encoding = .coefficients }, .{ .log_size = 5, .encoding = .coefficients }, .{ .log_size = 3, .encoding = .evaluations } }, 1);
    defer plan.deinit();
    try std.testing.expectEqualSlices(usize, &.{ 1, 3, 0, 2 }, plan.order);
    try std.testing.expectEqualSlices(usize, &.{ 16, 0, 48, 8 }, plan.offsets);
    try std.testing.expectEqualSlices(u32, &.{ 3, 3, 5, 5 }, plan.logs);
    try std.testing.expectEqual(@as(usize, 80), plan.coefficient_cells);
    try std.testing.expectEqual(@as(u32, 6), plan.eval_log);
    try std.testing.expectEqual(@as(usize, (2 * 64 - 1) * 8), plan.tree_words);
    try std.testing.expectError(error.UnsupportedTraceCommitGeometry, CommitPlan.init(std.testing.allocator, &.{.{ .log_size = 5, .encoding = .coefficients }}, 5));
}

test "compact and addressed LDE share a single staged log vector" {
    const Stage = struct {
        placement: api.Placement,
        host: [14]u32 = undefined,
        device: [14]u32 = undefined,
        uploads: usize = 0,
        pub fn alloc(self: *@This(), n: usize) !api.DeviceBuffer {
            return .{ .ptr = &self.device, .words = n };
        }
        pub fn pinned(self: *@This(), n: usize) ![]u32 {
            if (n > self.host.len) return error.JobFootprintExceedsPinned;
            return self.host[0..n];
        }
        pub fn upload(self: *@This(), dst: api.DeviceBuffer, src: []const u32) !void {
            @memcpy(dst.ptr[0..dst.words], src);
            self.uploads += 1;
        }
    };
    for (1..5) |beta| for ([_]api.Placement{ .top, .bottom }) |placement| {
        var plan = try CommitPlan.init(std.testing.allocator, &.{ .{ .log_size = 5, .encoding = .evaluations }, .{ .log_size = 3, .encoding = .coefficients } }, @intCast(beta));
        defer plan.deinit();
        var s = Stage{ .placement = placement };
        try plan.stageLayout(&s);
        try std.testing.expectEqual(1, s.uploads);
        const logs = plan.logs_device.?;
        try std.testing.expectEqualSlices(u32, &.{ 3, 5 }, logs.ptr[0..logs.words]);
        if (beta > 1) try std.testing.expect(logs.ptr == plan.descriptors_device.?.ptr + 12);
    };
    var s = Stage{ .placement = .top };
    const mixed = [_]Input{ .{ .host = &.{ 4, 1 } }, .{ .device = &s.device }, .{ .host = &.{ 5, 9 } } };
    var offsets: [3]usize = undefined;
    const n = try Copies.hostWords(&mixed, &[_]u32{ 1, 2, 1 }, &offsets, error.InvalidTraceCommitInput);
    try Copies.uploadHost(&s, try s.alloc(n), &mixed, &offsets);
    try std.testing.expectEqualSlices(u32, &.{ 4, 1, 5, 9 }, s.device[0..n]);
    try std.testing.expectEqual(1, s.uploads);
    try std.testing.expectError(error.InvalidTraceCommitInput, Copies.hostWords(&mixed, &[_]u32{ 1, 2, 2 }, &offsets, error.InvalidTraceCommitInput));
}

test "beta 2 descriptors address coefficients and evaluations from the lower buffer per placement" {
    var plan = try CommitPlan.init(std.testing.allocator, &.{ .{ .log_size = 5, .encoding = .evaluations }, .{ .log_size = 3, .encoding = .coefficients } }, 2);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 40), plan.coefficient_cells);
    try std.testing.expectEqual(@as(usize, 160), plan.eval_cells);
    var bottom: [14]u32 = undefined;
    plan.addressedDescriptors(.bottom, &bottom);
    // sorted: [1] (log 3) then [0] (log 5); evaluations start at align64(40) = 64.
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 64, 0, 3, 0, 8, 0, 96, 0, 5, 0, 3, 5 }, &bottom);
    var top: [14]u32 = undefined;
    plan.addressedDescriptors(.top, &top);
    // top: aux (64 tw + 14 descriptor words -> 128) lowest, then 192 evaluation
    // words, then the coefficients at 128 + 192 = 320.
    try std.testing.expectEqual(@as(usize, 64 + 14), plan.auxWords());
    try std.testing.expectEqualSlices(u32, &.{ 320, 0, 128, 0, 3, 0, 328, 0, 160, 0, 5, 0, 3, 5 }, &top);
}

test "beta 2 region: the evaluation/aux tail is the side the arena reclaims first" {
    var plan = try CommitPlan.init(std.testing.allocator, &.{ .{ .log_size = 5, .encoding = .evaluations }, .{ .log_size = 3, .encoding = .coefficients } }, 2);
    defer plan.deinit();
    // align64(40) + align64(160) + align64(64 tw + 14 descriptor words)
    try std.testing.expectEqual(@as(usize, 64 + 192 + 128), plan.regionWords());
    // Both layouts fit the region exactly.
    for ([_]api.Placement{ .bottom, .top }) |side| {
        const bases = plan.addressedBases(side);
        try std.testing.expect(bases[0] + plan.coefficient_cells <= plan.regionWords() and bases[1] + plan.eval_cells <= plan.regionWords() and bases[2] + plan.auxWords() <= plan.regionWords());
    }
    const region = api.DeviceBuffer{ .ptr = @ptrFromInt(4096), .words = plan.regionWords() };
    plan.placement = .bottom;
    const b = plan.tail(region);
    try std.testing.expectEqual(@as(usize, 4096 + 4 * 64), @intFromPtr(b.ptr));
    try std.testing.expectEqual(@as(usize, 192 + 128), b.words);
    plan.placement = .top;
    const t = plan.tail(region);
    try std.testing.expectEqual(@as(usize, 4096), @intFromPtr(t.ptr));
    try std.testing.expectEqual(@as(usize, 128 + 192), t.words);
}

test "commit plan paths are analyzed" {
    _ = &CommitPlan.enqueue;
    _ = &CommitPlan.enqueueInto;
    _ = &CommitPlan.stage;
}

test "direct commitment stages permuted and partial overlaps and accepts exact column aliases" {
    var plan = try CommitPlan.init(std.testing.allocator, &.{ .{ .log_size = 4, .encoding = .evaluations }, .{ .log_size = 3, .encoding = .coefficients }, .{ .log_size = 4, .encoding = .evaluations } }, 2);
    defer plan.deinit();
    var storage: [80]u32 = undefined;
    const base: [*]u32 = &storage;
    const dst = api.DeviceBuffer{ .ptr = base, .words = plan.coefficient_cells };
    var inputs = [_]Input{ .{ .device = base + 8 }, .{ .device = base }, .{ .device = base + 24 } };
    try std.testing.expect(!try plan.needsStaging(&inputs, dst));
    inputs[1] = .{ .host = storage[48..56] };
    inputs[2].device = base + 40;
    try std.testing.expect(!try plan.needsStaging(&inputs, dst));
    inputs[1].device = base + 5;
    try std.testing.expect(try plan.needsStaging(&inputs, dst));
    inputs[1].device = base + 38;
    try std.testing.expect(try plan.needsStaging(&inputs, dst));
}

test "shared commitment LDE rejects unsupported and short workspaces before enqueue" {
    const a = std.testing.allocator;
    var plan = try CommitPlan.init(a, &.{.{ .log_size = 5, .encoding = .evaluations }}, 2);
    defer plan.deinit();
    var symbols: Symbols = undefined;
    symbols.n2b_compact = null;
    var e: api.Enqueue = undefined;
    const root = api.DeviceBuffer{ .ptr = @ptrFromInt(256), .words = 8 };
    try std.testing.expectError(error.UnsupportedTraceCommitGeometry, plan.enqueueUsingEvaluations(symbols, &e, &.{}, root, true, root, null));
    plan.beta = 1;
    try std.testing.expectError(error.DeviceBufferOutOfRange, plan.enqueueUsingEvaluations(symbols, &e, &.{}, root, true, root, null));
}
