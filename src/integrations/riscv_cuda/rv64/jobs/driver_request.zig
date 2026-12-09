//! M8 GPU-native request driver (stream: driver; rv64-m8-gpu-native.md §1, §3.4-§3.8).
//!
//! Installation ownership lives in driver_install.zig; this owner borrows its
//! resources for request execution, drains every job, then retires installation.
//! Install (once per service, never per request):
//!   factories warm every class into the ClassCache, which is then sealed (a
//!   miss on a request fails closed); one two-phase MemoryPlan per GPU
//!   (driver_memory.zig) becomes ONE arena+main_resident block per GPU
//!   (worker.installPlanArena) plus two request-slab segments (pipelined
//!   parities) and their pinned mirrors; batch slots/events and peer events
//!   are created; peer access is enabled.
//!
//! Request (`begin` + `finish`):
//!   host plan (µs): classes -> DAG + placement (driver_dag.zig) -> slab layout
//!   (gpu_native.RequestLayout) -> per-GPU batches of factory jobs;
//!   preamble per GPU: header and directory h2d from the pinned mirror (two
//!   copies around the exchange), status words := unset, encoded lengths :=
//!   0 (device fills), start event. The exchange replica is NOT zeroed per
//!   request: a consumer GPU's fill is not ordered against a producer GPU's
//!   peer copy (with two requests in flight the fill runs after the
//!   consumer's previous request and would erase slots that already landed).
//!   Flags carry the request's Exchange.flagTag instead, and the exchange
//!   sits at a fixed offset with install-capacity offsets, so a flag word
//!   only ever holds a flag; install zeroes every slab once;
//!   every job enqueued back to back with device-side dependencies
//!   (cross-GPU done events; peer slots through driver_peer.zig); Stage1(seg)
//!   released by the capture stream as each segment seals;
//!   tail per GPU: the completion word := flagTag on the device, then one
//!   D2H of the whole slab segment into its pinned mirror;
//!   non-final GPUs record their done event; the final (seal) GPU waits for
//!   them on the device, runs Check.exchange_complete over its replica's
//!   flags, D2Hs its segment, records the final event;
//!   ONE host wait (the final event), phase 3 of every job without a wait,
//!   `gpu_native.publish` over the mirrors (status words + slicing).
//!
//! The host never reads a device value before the single wait, and never
//! calls cudaMalloc on the request path (D1, driver_test.zig).
const std = @import("std");
const api = @import("api.zig");
const G = @import("gpu_native.zig");
const W = @import("worker.zig");
const O = @import("ops.zig");
const D = @import("driver_dag.zig");
const Memory = @import("memory_plan.zig");
const Install = @import("driver_install.zig");
const MemPlan = @import("driver_memory.zig");
const C = @import("../capture_stream.zig");

pub const Config = Install.Config;

/// One request as the service hands it over (host shape; class keys come
/// from the factories).
pub const Request = struct {
    slab_classes: []const Install.SlabClass = &.{},
    id: u64,
    /// Rows per native segment (geometry known at plan time; the capture
    /// stream must be `prepare`d with exactly these and checks every sealed
    /// segment against them, see m8_capture_stream).
    segment_rows: []const u64,
    truths: u32 = 0,
    truth_after_seal: bool = false,
    /// Recursion topology, children before parents, root last (ready_dag order).
    recursion: []const D.RecursionNode = &.{},
    root: u32 = 0,
    capture: ?*C.Stream = null,
    /// Service block number (handed to the publish hooks).
    block: u64 = 0,
    /// Output directory: when set, after the single wait the factories'
    /// `publish` hooks write their artifacts there (native, then recursion).
    out: ?std.fs.Dir = null,
    /// Admission overlap (STWO_RV64_ADMISSION_OVERLAP2, one GPU): the
    /// recursion classes are still being built when `begin` runs. Native and
    /// truth jobs are enqueued at once; recursion nodes are planned, made and
    /// enqueued by `finish` after RecursionFactory.late.
    deferred_recursion: bool = false,
};

pub const Published = struct { id: G.ProofId, bytes: []u8 };

pub const Receipt = struct {
    request: u64 = 0,
    generation: u64 = 0,
    host_waits: u32 = 0,
    d2h: u32 = 0,
    d2h_bytes: u64 = 0,
    /// Driver counters, not a CUDA census. Peer transport may stage via host.
    transfer_scope: []const u8 = "d2h counts final request slabs; job_slab_d2h counts private job readbacks; excludes peer transport",
    job_slab_d2h: u32 = 0,
    job_slab_d2h_bytes: u64 = 0,
    host_callbacks: u32 = 0,
    capture_release_callbacks: u32 = 0,
    job_receipts_complete: bool = false,
    h2d: u32 = 0,
    jobs: u32 = 0,
    plan_ns: u64 = 0,
    make_ns: u64 = 0,
    /// Host time to enqueue every batch (both GPUs in parallel; includes the
    /// capture gates, so it overlaps capture).
    enqueue_ns: u64 = 0,
    /// Per device: worker-thread enqueue time and time on host latches.
    device_enqueue_ns: [G.max_devices]u64 = @splat(0),
    device_gate_ns: [G.max_devices]u64 = @splat(0),
    device_memory_serializations: [G.max_devices]u64 = @splat(0),
    /// CUDA-event GPU span per device: preamble start -> slab D2H end [M].
    device_gpu_us: [G.max_devices]u64 = @splat(0),
    wait_ns: u64 = 0,
    finish_ns: u64 = 0,
    publish_ns: u64 = 0,
    /// Host time of the factories' publish hooks (artifact files) [M].
    publish_files_ns: u64 = 0,
    /// Stage-one bytes the seal job encoded (request pseudo-proof region).
    stage_one_bytes: u64 = 0,
    /// Truth jobs gated on the capture's end (needs_capture_end).
    capture_end_gated: u32 = 0,
    /// Host time spent after the device wait confirming the capture ended
    /// cleanly (Stream.awaitCaptured; normally ~0: capture ends first) [M].
    capture_wait_ns: u64 = 0,
    peer_publishes: u64 = 0,
    peer_copies: u64 = 0,
    /// Admission overlap: host time in `finish` waiting for and warming the
    /// deferred recursion classes, then planning/making/enqueueing them.
    deferred_late_ns: u64 = 0,
    deferred_plan_ns: u64 = 0,
    deferred_make_ns: u64 = 0,
    deferred_enqueue_ns: u64 = 0,
    slab_words: [G.max_devices]u64 = @splat(0),
    root_device: u32 = 0,
    final_device: u32 = 0,
    peer_direct: bool = false,
};

pub const Outcome = struct {
    a: std.mem.Allocator,
    proofs: []Published,
    receipt: Receipt,
    pub fn deinit(self: *Outcome) void {
        for (self.proofs) |p| self.a.free(p.bytes);
        self.a.free(self.proofs);
    }
};

pub const Driver = struct {
    a: std.mem.Allocator,
    resources: Install.Owner = undefined,
    generation: u64 = 0,
    in_flight: [2]?*InFlight = .{ null, null },
    /// Next parity tried first (alternates; a failed begin never wastes one).
    next_parity: u1 = 0,
    /// A device fault or teardown prevents further request borrows.
    poisoned: bool = false,

    pub fn install(a: std.mem.Allocator, ops: *const O.Ops, peer_ops: *const O.Peer, workers: []const *W.Worker, native: G.NativeFactory, recursion: G.RecursionFactory, config: Config) !*Driver {
        if (workers.len == 0 or workers.len > G.max_devices) return error.GpuNativeNoDevices;
        if (config.capacity_words.len != workers.len) return error.GpuNativeCapacityShape;
        if (config.seal_device >= workers.len) return error.GpuNativeSealDeviceOutOfRange;
        const self = try a.create(Driver);
        errdefer a.destroy(self);
        self.* = .{ .a = a };
        try self.resources.init(a, ops, peer_ops, workers, native, recursion, config);
        return self;
    }

    /// Close an idle, published plan before changing the worker's class epoch.
    pub fn retire(self: *Driver) !void {
        for (self.in_flight) |slot| if (slot != null) return error.GpuNativePipelineFull;
        if (self.poisoned) return error.GpuNativeDriverPoisoned;
        self.poisoned = true;
        try self.resources.retire();
    }

    /// Teardown. A request still in flight (begun, never finished) is
    /// quiesced and aborted first: no slab, mirror or event is freed while a
    /// GPU still D2Hs into it or peer-copies into its replica.
    pub fn deinit(self: *Driver) void {
        self.poisoned = true;
        for (&self.in_flight) |*slot| if (slot.*) |f| {
            f.quiesce();
            f.abortAll();
            f.release();
            self.a.destroy(f);
            slot.* = null;
        };
        self.resources.deinit();
        self.a.destroy(self);
    }

    // ---------------------------------------------------------------------
    // Request
    // ---------------------------------------------------------------------

    pub fn serve(self: *Driver, req: *const Request) !Outcome {
        const f = try self.begin(req);
        return self.finish(f);
    }

    /// Plan, make every job and enqueue both GPUs' batches. Returns once
    /// everything is enqueued (it overlaps capture through the Stage1 gates);
    /// at most two requests are in flight (slab/mirror parities).
    pub fn begin(self: *Driver, req: *const Request) !*InFlight {
        if (!self.resources.installed) return error.GpuNativeDriverNotInstalled;
        // A capture stream belongs to one in-flight request: its gates, ctx
        // attachment and ring buffers are per request (the service rotates
        // one stream per parity). Never touch a stream the other holds.
        if (req.capture) |cap| for (self.in_flight) |o| if (o) |other| if (other.req.capture == cap) return error.GpuNativeCaptureStreamInFlight;
        // Refused before planning: the request's capture (prepared by the
        // service, maybe already running) is cancelled and detached.
        errdefer if (req.capture) |cap| cap.detach();
        if (self.poisoned) return error.GpuNativeDriverPoisoned;
        // The parity is a free slot, independent of the generation: a begin
        // that fails never costs the pipeline its overlap.
        const parity: u1 = if (self.in_flight[self.next_parity] == null) self.next_parity else if (self.in_flight[self.next_parity ^ 1] == null) self.next_parity ^ 1 else return error.GpuNativePipelineFull;
        self.generation += 1;
        const f = try self.a.create(InFlight);
        errdefer self.a.destroy(f);
        f.* = .{ .driver = self, .parity = parity, .generation = self.generation, .req = req.* };
        f.receipt.request = req.id;
        f.receipt.generation = self.generation;
        // From here the capture belongs to `f`: release detaches it.
        f.owns_capture = true;
        errdefer f.release();
        if (self.resources.native.vtable.begin_request) |h| try h(self.resources.native.ctx, req.block, req.id, self.generation);
        try f.plan();
        if (self.resources.native.vtable.planned) |h| try h(self.resources.native.ctx, &f.ctx);
        try f.make();
        f.run() catch |err| {
            // Error path only: whatever this request enqueued (job kernels,
            // peer copies into other GPUs' slabs, mirror D2Hs, capture host
            // fns) completes BEFORE the jobs abort (an abort may free memory
            // that enqueued work still reads) and before this parity is reused.
            f.quiesce();
            f.abortAll();
            return err;
        };
        self.in_flight[parity] = f;
        self.next_parity = parity ^ 1;
        return f;
    }

    /// The request's ONE host wait, phase 3 of every job, publication.
    pub fn finish(self: *Driver, f: *InFlight) !Outcome {
        defer {
            self.in_flight[f.parity] = null;
            f.release();
            self.a.destroy(f);
        }
        if (f.deferred) f.resumeDeferred() catch |err| {
            // Batch A was enqueued without a tail: drain it before any job
            // aborts or this parity's arena/slab can be reused.
            std.debug.print("GPU_OVERLAP2_RESUME_FAILED request={d} error={s}\n", .{ f.req.id, @errorName(err) });
            f.quiesce();
            f.abortAll();
            return err;
        };
        return f.complete();
    }
};

// Class geometry is available at install for every producer. Use bounded
// Miword units while classes lack timings instead of pricing every proof at
// the default weight of one. This affects placement only, never admission.
fn placementWeight(class: *const G.ClassEntry, words: usize) u64 {
    return if (class.cost_us > 1) class.cost_us else @max(1, words >> 20);
}

fn isRecursion(kind: G.ProofKind) bool {
    return kind == .leaf or kind == .fold or kind == .root;
}

/// Deferred-recursion slab order: every other proof first (original order),
/// then the recursion proofs, whose capacities are known only later.
fn deferredOrder(a: std.mem.Allocator, placed: []D.ProofPlacement) ![]D.ProofPlacement {
    const out = try a.alloc(D.ProofPlacement, placed.len);
    var i: usize = 0;
    for (placed) |p| if (!isRecursion(p.id.kind)) {
        out[i] = p;
        i += 1;
    };
    for (placed) |p| if (isRecursion(p.id.kind)) {
        out[i] = p;
        i += 1;
    };
    return out;
}

pub const InFlight = struct {
    driver: *Driver,
    parity: u1,
    generation: u64,
    req: Request,
    arena: std.heap.ArenaAllocator = undefined,
    arena_live: bool = false,
    dag: ?D.Dag = null,
    layout: ?G.RequestLayout = null,
    exchange: G.Exchange = undefined,
    ctx: G.RequestContext = undefined,
    segment_buffers: []api.DeviceBuffer = &.{},
    main_views: []api.DeviceBuffer = &.{},
    segment_device: []u32 = &.{},
    /// MAIN spill (one GPU): pinned host view per spilled segment (empty: none).
    spill_host: []?[]u32 = &.{},
    spill_wrappers: []SpillJob = &.{},
    /// STWO_RV64_M8_MAIN_SPILL_ASYNC (lane events present): view layout and
    /// per-segment ordering state of the spill stream.
    spill_async: bool = false,
    spill_off: []u64 = &.{},
    spill_len: []u64 = &.{},
    /// Later overlapping segments whose Stage2 is not enqueued yet.
    spill_pending: []u32 = &.{},
    spill_saved_ok: []bool = &.{},
    spill_restore_ok: []bool = &.{},
    spill_prefetched: u32 = 0,
    /// Per node index: (device, position in that device's batch).
    where: []Where = &.{},
    batches: []W.Batch = &.{},
    hooks: []Hook = &.{},
    truth_classes: []*const G.ClassEntry = &.{},
    /// Admission overlap state (see Request.deferred_recursion).
    deferred: bool = false,
    batches_b: []W.Batch = &.{},
    hooks_b: []Hook = &.{},
    native_keys: []G.ClassKey = &.{},
    truth_keys: []G.ClassKey = &.{},
    rec: []D.RecursionNode = &.{},
    node_cls: []*const G.ClassEntry = &.{},
    spec_order: []D.ProofPlacement = &.{},
    specs: []G.ProofSpec = &.{},
    stage_one: usize = 0,
    receipt: Receipt = .{},
    ran: bool = false,
    /// `release` detaches the capture (set once begin owns it).
    owns_capture: bool = false,
    /// Host latch per non-final GPU: its tail recorded its done event.
    tail_done: [G.max_devices]std.Thread.ResetEvent = @splat(.{}),
    /// Completion of each non-final GPU's posted batch (no per-request thread).
    posted: [G.max_devices]W.CallDone = @splat(.{}),

    const Hook = struct { f: *InFlight, device: u32 };
    /// `part` 1: the deferred recursion batch (`batches_b`).
    const Where = struct { device: u32, pos: u32, part: u1 = 0 };

    fn alloc(self: *InFlight) std.mem.Allocator {
        return self.arena.allocator();
    }

    fn release(self: *InFlight) void {
        if (self.owns_capture) if (self.req.capture) |cap| cap.detach();
        self.owns_capture = false;
        if (!self.arena_live) return;
        if (self.layout) |*l| l.deinit();
        self.layout = null;
        if (self.dag) |*d| d.deinit();
        self.dag = null;
        self.arena.deinit();
        self.arena_live = false;
    }

    fn plan(self: *InFlight) !void {
        var timer = std.time.Timer.start() catch unreachable;
        defer self.receipt.plan_ns = timer.read();
        const drv = &self.driver.resources;
        self.arena = std.heap.ArenaAllocator.init(drv.a);
        self.arena_live = true;
        const a = self.alloc();
        const req = &self.req;
        const S = req.segment_rows.len;
        if (S == 0 or S > drv.config.max_segments) return error.GpuNativeSegmentsExceedPlan;
        const devices: u32 = @intCast(drv.lanes.len);
        if (req.deferred_recursion and !drv.config.deferred_recursion) return error.GpuNativeDeferredRecursionNotInstalled;
        if (req.deferred_recursion and devices != 1) return error.GpuNativeDeferredRecursionMultiGpu;
        self.deferred = req.deferred_recursion;
        // classes (fail closed on a miss: never built on the request path)
        const native_cls = try a.alloc(*const G.ClassEntry, S);
        const native_keys = try a.alloc(G.ClassKey, S);
        var claims: u32 = 1;
        const segs = try a.alloc(D.Segment, S);
        const ring_words: ?u64 = if (req.capture) |cap| if (cap.ring) |r| r.capacityWords() else null else null;
        const retain_main_nodes = devices == 1 and drv.lanes[0].retain_main_nodes;
        for (req.segment_rows, 0..) |rows, s| {
            native_keys[s] = if (drv.native.vtable.class_of_block) |cob| try cob(drv.native.ctx, self.req.block, @intCast(s), rows) else try drv.native.vtable.class_of(drv.native.ctx, @intCast(s), rows);
            native_cls[s] = try drv.classes.get(native_keys[s]);
            claims = @max(claims, native_cls[s].claims_per_segment);
            // A segment the ring cannot hold would deadlock its own capture
            // (its buffers return only after its Stage1, gated on its seal).
            if (ring_words) |rw| if (native_cls[s].capture_words > rw) return error.GpuNativeCaptureRingTooSmall;
            segs[s] = .{
                .main_words = try Memory.addWords(native_cls[s].main_resident_words, if (retain_main_nodes) native_cls[s].main_node_words else 0),
                .stage1_cost = placementWeight(native_cls[s], native_cls[s].main_resident_words),
                .stage2_cost = placementWeight(native_cls[s], native_cls[s].arena_peak_words),
            };
        }
        const truths = try a.alloc(D.Truth, req.truths);
        const truth_cls = try a.alloc(*const G.ClassEntry, req.truths);
        const truth_keys = try a.alloc(G.ClassKey, req.truths);
        for (truths, 0..) |*t, i| {
            truth_keys[i] = try drv.recursion.vtable.class_of(drv.recursion.ctx, .{ .kind = .truth, .ordinal = @intCast(i) }, &.{});
            truth_cls[i] = try drv.classes.get(truth_keys[i]);
            t.* = .{
                .cost = placementWeight(truth_cls[i], truth_cls[i].arena_peak_words),
                .first_cost = placementWeight(truth_cls[i], truth_cls[i].phase_a_peak_words),
            };
        }
        const rec = try a.dupe(D.RecursionNode, req.recursion);
        const shape_probe = D.Shape{ .devices = devices, .segments = segs, .recursion = rec, .root = req.root };
        const node_cls = try a.alloc(*const G.ClassEntry, rec.len);
        const node_keys = try a.alloc(G.ClassKey, rec.len);
        for (rec, 0..) |*rn, id| {
            if (self.deferred) {
                // Classes do not exist yet: placement weight only (one GPU).
                rn.cost = 1;
                continue;
            }
            const kind = D.recursionKind(shape_probe, @intCast(id));
            // The node's authority: the classes of what it verifies (children
            // before parents, so every child key is known here).
            const children = try a.alloc(G.ClassKey, rn.segments.len + rn.truths.len + rn.children.len);
            for (rn.segments, 0..) |sg, k| {
                if (sg >= S) return error.GpuNativeTopologySegment;
                children[k] = native_keys[sg];
            }
            for (rn.truths, rn.segments.len..) |t, k| {
                if (t >= req.truths) return error.GpuNativeTopologyTruth;
                children[k] = truth_keys[t];
            }
            for (rn.children, rn.segments.len + rn.truths.len..) |c, k| {
                if (c >= id) return error.GpuNativeTopologyOrder;
                children[k] = node_keys[c];
            }
            node_keys[id] = try drv.recursion.vtable.class_of(drv.recursion.ctx, .{ .kind = kind, .ordinal = @intCast(id) }, children);
            node_cls[id] = try drv.classes.get(node_keys[id]);
            rn.cost = placementWeight(node_cls[id], node_cls[id].arena_peak_words);
        }
        // MAIN spill: the region holds fewer than all MAINs (install
        // planned it, one GPU). Views overlap; overwritten ones spill.
        var spill: ?MemPlan.SpillLayout = null;
        if (devices == 1 and drv.lanes[0].spill_host.len != 0) {
            var total: u64 = 0;
            for (segs) |sg| total = try Memory.addWords(total, try Memory.alignedWords(sg.main_words));
            if (total > drv.lanes[0].main.words) {
                const mains = try a.alloc(u64, S);
                for (segs, mains) |sg, *m| m.* = sg.main_words;
                spill = try MemPlan.spillLayout(a, drv.lanes[0].main.words, mains);
                if (spill.?.host_words > drv.lanes[0].spill_host.len) return error.GpuNativeMainSpillHostExhausted;
                for (segs, spill.?.stage2_key) |*sg, k| sg.stage2_key = k;
                std.debug.print("GPU_M8_MAIN_SPILL request={d} block={d} segments={d} spilled={d} host_words={d} region_words={d} required_words={d}\n", .{ self.req.id, self.req.block, S, spill.?.spilled, spill.?.host_words, drv.lanes[0].main.words, total });
            }
        }
        const main_cap = try a.alloc(u64, devices);
        for (drv.lanes, main_cap) |l, *m| m.* = if (spill != null) std.math.maxInt(u64) else l.main.words;
        const two_stage = drv.recursion.vtable.truth_stage2 != null;
        if (two_stage and req.truths > drv.exchange_cap.capacity_truths) return error.GpuNativeTruthsExceedPlan;
        self.dag = try D.build(drv.a, .{ .devices = devices, .seal_device = drv.config.seal_device, .segments = segs, .truths = truths, .truth_after_seal = req.truth_after_seal, .truth_two_stage = two_stage, .recursion = rec, .root = req.root, .main_capacity = main_cap });
        const dag = &self.dag.?;
        if (!self.deferred) for (dag.recursion, node_cls) |id, class| {
            if (class.phase_b and !dag.nodes[id].phase_b) return error.GpuNativeClassRequiresPhaseB;
        };
        // slab layout from class constants
        const placed = if (self.deferred) try deferredOrder(a, try dag.proofIds(a)) else try dag.proofIds(a);
        const specs = try a.alloc(G.ProofSpec, placed.len);
        // The request pseudo-proof carries the stage-one bytes (native seal
        // job): fixed base + each segment class's share, when any is declared.
        const stage_one = try Install.stageOneBytes(native_cls, drv.exchange_cap.child_wire_words, drv.config.stage_one_base_bytes);
        if (req.slab_classes.len != 0 and req.slab_classes.len != specs.len) return error.GpuNativeCaptureShapeChanged;
        for (placed, specs) |p, *spec| {
            const entry: ?*const G.ClassEntry = switch (p.id.kind) {
                .native_segment => native_cls[p.id.ordinal],
                .truth => truth_cls[p.id.ordinal],
                .leaf, .fold, .root => if (self.deferred) null else node_cls[p.id.ordinal],
                .request => null,
            };
            if (req.slab_classes.len != 0) {
                var matched = false;
                for (req.slab_classes) |r| if (r.id.eql(p.id) and ((r.key == null and r.id.kind != .native_segment) or std.meta.eql(r.key, if (entry) |e| @as(?G.ClassKey, e.key) else null))) {
                    matched = true;
                    break;
                };
                if (!matched) return error.GpuNativeCaptureShapeChanged;
            }
            spec.* = Install.proofSpec(entry, p.id, p.device, stage_one);
            // Deferred recursion: a zero-capacity placeholder with the checks
            // its class will carry. Placeholders sit after every other entry,
            // so their final capacities move no other proof's region.
            if (self.deferred and isRecursion(p.id.kind)) spec.* = .{ .id = p.id, .device = p.device, .max_encoded_bytes = 0, .extra_checks = drv.config.deferred_node_checks };
        }
        if (self.deferred) {
            self.native_keys = native_keys;
            self.truth_keys = truth_keys;
            self.rec = rec;
            self.node_cls = node_cls;
            self.spec_order = placed;
            self.specs = specs;
            self.stage_one = stage_one;
        }
        // Install capacities fix every exchange offset; only GPUs that host a
        // segment own a partial slot (a GPU without one could never publish it).
        var partial_mask: u8 = 0;
        for (0..S) |s| partial_mask |= @as(u8, 1) << @intCast(dag.nodes[dag.stage1[s]].device);
        self.exchange = .{ .segments = @intCast(S), .claims_per_segment = claims, .devices = devices, .capacity_segments = drv.exchange_cap.capacity_segments, .capacity_claims = drv.exchange_cap.capacity_claims, .partial_mask = partial_mask, .partials_enabled = drv.exchange_cap.partials_enabled, .truths = if (two_stage) req.truths else 0, .capacity_truths = drv.exchange_cap.capacity_truths, .receipts = drv.exchange_cap.receipts, .child_wire_words = drv.exchange_cap.child_wire_words, .chain_scratch = drv.exchange_cap.chain_scratch };
        self.exchange.validate() catch |err| return if (err == error.GpuNativeExchangeExceedsCapacity) error.GpuNativeClaimsExceedPlan else err;
        self.layout = try G.RequestLayout.build(drv.a, devices, specs, self.exchange);
        const layout = &self.layout.?;
        self.segment_buffers = try a.alloc(api.DeviceBuffer, devices);
        const replicas = try a.alloc([*]u32, devices);
        for (layout.segments, drv.lanes, 0..) |sl, l, d| {
            if (sl.words > l.slab[self.parity].words) return error.GpuNativeSlabExceedsPlan;
            self.segment_buffers[d] = try l.slab[self.parity].slice(0, sl.words);
            replicas[d] = l.slab[self.parity].ptr + sl.exchange_offset;
            self.receipt.slab_words[d] = sl.words;
        }
        // MAIN views per segment, sequential per GPU
        self.main_views = try a.alloc(api.DeviceBuffer, S);
        self.segment_device = try a.alloc(u32, S);
        const cursors = try a.alloc(Memory.MainCursor, devices);
        @memset(cursors, .{});
        if (spill) |sp| {
            self.spill_host = try a.alloc(?[]u32, S);
            for (0..S) |s| {
                self.segment_device[s] = 0;
                self.main_views[s] = try drv.lanes[0].main.slice(@intCast(sp.offsets[s]), @intCast(sp.words[s]));
                self.spill_host[s] = if (sp.host[s]) |h| drv.lanes[0].spill_host[@intCast(h)..][0..@intCast(sp.words[s])] else null;
            }
            const lane0 = &drv.lanes[0];
            if (lane0.spill_stream != null and lane0.spill_saved.len >= S and lane0.spill_restored.len >= S) {
                self.spill_async = true;
                self.spill_off = try a.dupe(u64, sp.offsets);
                self.spill_len = try a.dupe(u64, sp.words);
                self.spill_pending = try a.alloc(u32, S);
                self.spill_saved_ok = try a.alloc(bool, S);
                self.spill_restore_ok = try a.alloc(bool, S);
                @memset(self.spill_saved_ok, false);
                @memset(self.spill_restore_ok, false);
                for (0..S) |e| {
                    var n: u32 = 0;
                    if (sp.host[e] != null) for (e + 1..S) |t| {
                        if (spillOverlaps(sp.offsets[e], sp.words[e], sp.offsets[t], sp.words[t])) n += 1;
                    };
                    self.spill_pending[e] = n;
                }
            }
        } else for (0..S) |s| {
            const d = dag.nodes[dag.stage1[s]].device;
            self.segment_device[s] = d;
            const view = try cursors[d].take(drv.lanes[d].main.words, segs[s].main_words);
            self.main_views[s] = try drv.lanes[d].main.slice(@intCast(view.offset), @intCast(view.words));
        }
        try drv.peer.begin(self.generation, self.exchange, replicas);
        const truth_devices = try a.alloc(u32, req.truths);
        for (truth_devices, 0..) |*d, t| d.* = dag.nodes[dag.truth[t]].device;
        self.ctx = .{ .request = self.req.id, .parity = self.parity, .block = self.req.block, .native_classes = native_keys, .truth_devices = truth_devices, .layout = layout, .exchange = self.exchange, .peer = drv.peer.exchangeOf(), .classes = &drv.classes, .segments = self.segment_buffers, .main_resident = self.main_views, .segment_device = self.segment_device, .generation = self.generation };
        self.truth_classes = truth_cls;
        self.receipt.root_device = if (rec.len != 0) dag.nodes[dag.recursion[req.root]].device else dag.final_device;
        self.receipt.final_device = dag.final_device;
        self.receipt.peer_direct = drv.peer_direct;
    }

    fn make(self: *InFlight) !void {
        var timer = std.time.Timer.start() catch unreachable;
        defer self.receipt.make_ns = timer.read();
        const drv = &self.driver.resources;
        const a = self.alloc();
        const dag = &self.dag.?;
        const devices = drv.lanes.len;
        self.where = try a.alloc(Where, dag.nodes.len);
        self.batches = try a.alloc(W.Batch, devices);
        self.hooks = try a.alloc(Hook, devices);
        if (self.deferred) {
            self.batches_b = try a.alloc(W.Batch, devices);
            self.hooks_b = try a.alloc(Hook, devices);
            for (self.batches_b, self.hooks_b, 0..) |*b, *h, d| {
                b.* = .{ .jobs = &.{}, .parity = self.parity, .require_warm_persistent = true };
                h.* = .{ .f = self, .device = @intCast(d) };
            }
        }
        for (dag.device_order, 0..) |order, d| {
            if (order.len > drv.config.max_jobs_per_device) return error.GpuNativeJobsExceedPlan;
            var first: usize = 0;
            var second: usize = 0;
            for (order) |n| {
                // Deferred: every recursion node goes to the second batch;
                // nothing the first batch runs depends on one (checked below).
                if (self.deferred and dag.nodes[n].kind == .node) {
                    self.where[n] = .{ .device = @intCast(d), .pos = @intCast(second), .part = 1 };
                    second += 1;
                } else {
                    self.where[n] = .{ .device = @intCast(d), .pos = @intCast(first) };
                    first += 1;
                }
            }
            self.batches[d] = .{ .jobs = try a.alloc(W.BatchJob, first), .parity = self.parity, .require_warm_persistent = true };
            self.hooks[d] = .{ .f = self, .device = @intCast(d) };
            self.batches[d].preamble = .{ .ctx = &self.hooks[d], .run = preamble };
            // The deferred request's tail (slab D2H, final event) closes the
            // second batch.
            if (!self.deferred) self.batches[d].tail = .{ .ctx = &self.hooks[d], .run = tail };
        }
        // The service prepared the stream (before starting its capture
        // thread) with this request's geometry; bind it to the context.
        if (self.req.capture) |cap| try cap.bind(self.req.segment_rows, &self.ctx);
        var made: usize = 0;
        var jobs_made: u32 = 0;
        errdefer for (dag.order[0..made]) |n| {
            const w = self.where[n];
            if (w.part == 1) continue;
            const bj = &self.batches[w.device].jobs[w.pos];
            bj.job.vtable.abort(bj.job.ctx);
        };
        for (dag.order) |n| {
            const nd = dag.nodes[n];
            const w = self.where[n];
            if (w.part == 1) {
                made += 1;
                continue;
            }
            for (nd.deps) |dep| if (self.where[dep].part == 1) return error.GpuNativeDeferredDependency;
            const job: api.Job = switch (nd.kind) {
                .stage1 => try drv.native.vtable.stage1(drv.native.ctx, &self.ctx, nd.ordinal, nd.device),
                .seal => try drv.native.vtable.seal(drv.native.ctx, &self.ctx, nd.device),
                .stage2 => try drv.native.vtable.stage2(drv.native.ctx, &self.ctx, nd.ordinal, nd.device),
                .truth => try drv.recursion.vtable.truth(drv.recursion.ctx, &self.ctx, nd.ordinal, nd.device),
                .truth2 => try drv.recursion.vtable.truth_stage2.?(drv.recursion.ctx, &self.ctx, nd.ordinal, nd.device),
                .node => try drv.recursion.vtable.node(drv.recursion.ctx, &self.ctx, nd.proof.?, nd.children, nd.device),
            };
            const deps = try a.alloc(*W.BatchDep, nd.deps.len);
            for (nd.deps, 0..) |dep, k| {
                const dw = self.where[dep];
                deps[k] = &self.batches[dw.device].jobs[dw.pos].done;
            }
            var bj = W.BatchJob{ .job = wrapSpill(self, job, nd), .deps = deps, .phase_b = nd.phase_b };
            if (nd.kind == .stage1) if (self.req.capture) |cap| {
                // Staged only once its segment sealed; returns its ring
                // buffers after it; a failed Stage1 cancels the capture.
                const gates = try a.alloc(*W.BatchDep, 1);
                gates[0] = cap.gate(nd.ordinal);
                bj.gates = gates;
                bj.after = cap.releaseFn(nd.ordinal);
                bj.on_fail = cap.failFn();
            };
            // A truth whose inputs are final only at the capture's end is
            // staged after it (Stage1s are ordered first on every GPU, so this
            // gate never holds a segment's release back).
            if (nd.kind == .truth and self.truth_classes[nd.ordinal].needs_capture_end) if (self.req.capture) |cap| {
                const gates = try a.alloc(*W.BatchDep, 1);
                gates[0] = cap.endGate();
                bj.gates = gates;
                bj.on_fail = cap.failFn();
                self.receipt.capture_end_gated += 1;
            };
            self.batches[w.device].jobs[w.pos] = bj;
            made += 1;
            jobs_made += 1;
        }
        self.receipt.jobs = jobs_made;
    }

    /// MAIN spill: a spilled segment's Stage1 copies its view to pinned host
    /// after its own work, its Stage2 copies it back first (exec stream order;
    /// see driver_memory.spillLayout for why no other job touches the view
    /// in between).
    fn wrapSpill(self: *InFlight, job: api.Job, nd: D.Node) api.Job {
        if (self.spill_host.len == 0) return job;
        if (nd.kind != .stage1 and nd.kind != .stage2) return job;
        // Async: every Stage1/Stage2 orders the spill stream (a resident
        // segment may still displace or free another's view).
        const host = self.spill_host[nd.ordinal] orelse if (self.spill_async) @as([]u32, &.{}) else return job;
        if (self.spill_wrappers.len == 0) {
            self.spill_wrappers = self.alloc().alloc(SpillJob, 2 * self.spill_host.len) catch return job;
        }
        const w = &self.spill_wrappers[2 * @as(usize, nd.ordinal) + @intFromBool(nd.kind == .stage2)];
        w.* = .{ .inner = job, .exec = &self.driver.resources.ops.exec, .view = self.main_views[nd.ordinal], .host = host, .restore = nd.kind == .stage2, .f = if (self.spill_async) self else null, .ordinal = nd.ordinal };
        return api.Job.from(SpillJob, w);
    }

    /// Admission overlap, between the request's two batches (called by
    /// `Driver.finish` before the single wait): the recursion classes join
    /// the cache, the placeholder slab entries get their class capacities,
    /// and the recursion nodes are made and enqueued with the request tail.
    fn resumeDeferred(self: *InFlight) !void {
        const drv = &self.driver.resources;
        var timer = std.time.Timer.start() catch unreachable;
        try drv.lateRecursion();
        self.receipt.deferred_late_ns = timer.lap();
        try self.planDeferred();
        self.receipt.deferred_plan_ns = timer.lap();
        try self.makeDeferred();
        self.receipt.deferred_make_ns = timer.lap();
        try self.runDeferred();
        self.receipt.deferred_enqueue_ns = timer.lap();
        var nodes: usize = 0;
        for (self.batches_b) |b| nodes += b.jobs.len;
        std.debug.print("GPU_OVERLAP2_RESUME request={d} block={d} nodes={d} late_ns={d} plan_ns={d} make_ns={d} enqueue_ns={d} slab_words={d}\n", .{ self.req.id, self.req.block, nodes, self.receipt.deferred_late_ns, self.receipt.deferred_plan_ns, self.receipt.deferred_make_ns, self.receipt.deferred_enqueue_ns, self.receipt.slab_words[0] });
    }

    fn planDeferred(self: *InFlight) !void {
        const drv = &self.driver.resources;
        const a = self.alloc();
        const dag = &self.dag.?;
        const rec = self.rec;
        const node_keys = try a.alloc(G.ClassKey, rec.len);
        for (rec, 0..) |rn, id| {
            const kind: G.ProofKind = if (rn.children.len == 0) .leaf else if (id == self.req.root) .root else .fold;
            const children = try a.alloc(G.ClassKey, rn.segments.len + rn.truths.len + rn.children.len);
            for (rn.segments, 0..) |sg, k| children[k] = self.native_keys[sg];
            for (rn.truths, rn.segments.len..) |t, k| children[k] = self.truth_keys[t];
            for (rn.children, rn.segments.len + rn.truths.len..) |c, k| {
                if (c >= id) return error.GpuNativeTopologyOrder;
                children[k] = node_keys[c];
            }
            node_keys[id] = try drv.recursion.vtable.class_of(drv.recursion.ctx, .{ .kind = kind, .ordinal = @intCast(id) }, children);
            self.node_cls[id] = try drv.classes.get(node_keys[id]);
        }
        for (dag.recursion, self.node_cls) |id, class| {
            if (class.phase_b and !dag.nodes[id].phase_b) return error.GpuNativeClassRequiresPhaseB;
        }
        // Final layout: the same specs with each placeholder replaced by its
        // class. Only recursion entries (all after the others) may move.
        const specs = try a.dupe(G.ProofSpec, self.specs);
        for (self.spec_order, specs) |p, *spec| if (isRecursion(p.id.kind)) {
            spec.* = Install.proofSpec(self.node_cls[p.id.ordinal], p.id, p.device, self.stage_one);
        };
        var final = try G.RequestLayout.build(drv.a, @intCast(drv.lanes.len), specs, self.exchange);
        defer final.deinit();
        const old = &self.layout.?;
        for (old.segments, final.segments, drv.lanes, 0..) |*o, n, l, d| {
            if (o.entries.len != n.entries.len or o.status_words != n.status_words or o.directory_offset != n.directory_offset or o.status_offset != n.status_offset or
                o.exchange_offset != n.exchange_offset or o.exchange_words != n.exchange_words or o.encoded_offset != n.encoded_offset or !std.mem.eql(G.Check, o.checks, n.checks))
                return error.GpuNativeDeferredLayoutChanged;
            for (o.entries, n.entries, o.ids, n.ids) |*oe, ne, oid, nid| {
                if (!oid.eql(nid)) return error.GpuNativeDeferredLayoutChanged;
                if (isRecursion(oid.kind)) {
                    oe.* = ne;
                    continue;
                }
                if (!std.meta.eql(oe.*, ne)) return error.GpuNativeDeferredLayoutChanged;
            }
            if (n.words > l.slab[self.parity].words) return error.GpuNativeSlabExceedsPlan;
            o.encoded_words = n.encoded_words;
            o.words = n.words;
            self.segment_buffers[d] = try l.slab[self.parity].slice(0, n.words);
            self.receipt.slab_words[d] = n.words;
        }
    }

    fn makeDeferred(self: *InFlight) !void {
        const drv = &self.driver.resources;
        const a = self.alloc();
        const dag = &self.dag.?;
        const jobs = try a.alloc([]W.BatchJob, self.batches_b.len);
        for (dag.device_order, jobs) |order, *j| {
            var n: usize = 0;
            for (order) |i| {
                if (self.where[i].part == 1) n += 1;
            }
            j.* = try a.alloc(W.BatchJob, n);
        }
        var made: usize = 0;
        errdefer for (dag.order[0..made]) |n| {
            const w = self.where[n];
            if (w.part == 0) continue;
            const bj = &jobs[w.device][w.pos];
            bj.job.vtable.abort(bj.job.ctx);
        };
        for (dag.order) |n| {
            const w = self.where[n];
            if (w.part == 0) {
                made += 1;
                continue;
            }
            const nd = dag.nodes[n];
            const deps = try a.alloc(*W.BatchDep, nd.deps.len);
            for (nd.deps, 0..) |dep, k| {
                const dw = self.where[dep];
                deps[k] = if (dw.part == 0) &self.batches[dw.device].jobs[dw.pos].done else &jobs[dw.device][dw.pos].done;
            }
            const job = try drv.recursion.vtable.node(drv.recursion.ctx, &self.ctx, nd.proof.?, nd.children, nd.device);
            jobs[w.device][w.pos] = .{ .job = job, .deps = deps, .phase_b = nd.phase_b };
            made += 1;
        }
        for (self.batches_b, self.hooks_b, jobs, self.batches) |*b, *h, j, first| {
            b.* = .{ .jobs = j, .parity = self.parity, .require_warm_persistent = true, .slot_base = first.jobs.len, .pinned_base = first.pinned_used };
            b.preamble = .{ .ctx = h, .run = preambleDeferred };
            b.tail = .{ .ctx = h, .run = tail };
            self.receipt.jobs += @intCast(j.len);
        }
    }

    fn runDeferred(self: *InFlight) !void {
        const drv = &self.driver.resources;
        const Runner = struct {
            fn runBatch(raw: *anyopaque, w: *W.Worker) anyerror!void {
                const h: *Hook = @ptrCast(@alignCast(raw));
                w.runBatch(&h.f.batches_b[h.device]);
            }
        };
        // One GPU (plan refuses a deferred multi-GPU request).
        drv.lanes[0].worker.call(.{ .ctx = &self.hooks_b[0], .run = Runner.runBatch }) catch |err| {
            W.Worker.failBatch(&self.batches_b[0], err, 0);
        };
        for (self.batches_b, 0..) |b, d| {
            self.receipt.device_enqueue_ns[d] += b.enqueue_ns;
            self.receipt.device_gate_ns[d] += b.gate_wait_ns;
            self.receipt.device_memory_serializations[d] += b.memory_serializations;
        }
        for (self.batches_b) |b| try b.result;
    }

    /// Second-batch preamble: the final header and directory (placeholder
    /// recursion entries now carry their capacities) and zeroed encoded
    /// lengths of the recursion entries. Status words were set unset by the
    /// first preamble at the same offsets; the first batch's verdicts stand.
    fn preambleDeferred(raw: *anyopaque, w: *W.Worker) anyerror!void {
        const h: *Hook = @ptrCast(@alignCast(raw));
        const f = h.f;
        const drv = &f.driver.resources;
        const l = &drv.lanes[h.device];
        const sl = &f.layout.?.segments[h.device];
        const stream = w.execStream();
        const slab = l.slab[f.parity];
        const mirror = l.mirror[f.parity];
        try sl.prefix(mirror, f.req.id);
        try O.check(drv.ops.exec.copy_async(slab.ptr, mirror.ptr, G.header_words * 4, @intFromEnum(O.CopyKind.h2d), stream));
        try O.check(drv.ops.exec.copy_async(slab.ptr + sl.directory_offset, mirror.ptr + sl.directory_offset, (sl.status_offset - sl.directory_offset) * 4, @intFromEnum(O.CopyKind.h2d), stream));
        for (sl.entries, sl.ids) |e, id| if (isRecursion(id.kind)) try O.check(drv.peer_ops.fill_u32(slab.ptr + e.encoded_offset, 0, 1, stream));
    }

    fn run(self: *InFlight) !void {
        var timer = std.time.Timer.start() catch unreachable;
        defer self.receipt.enqueue_ns = timer.read();
        const drv = &self.driver.resources;
        const final = self.dag.?.final_device;
        const Runner = struct {
            /// Worker thread of GPU `h.device`: its whole batch, then release
            /// the final GPU's device-side join whatever happened.
            fn runBatch(raw: *anyopaque, w: *W.Worker) anyerror!void {
                const h: *Hook = @ptrCast(@alignCast(raw));
                w.runBatch(&h.f.batches[h.device]);
                h.f.tail_done[h.device].set();
            }
        };
        // Non-final GPUs: posted to their own worker threads (no thread is
        // created on the request path); the final GPU's batch runs on its
        // worker while they enqueue.
        var was_posted: [G.max_devices]bool = @splat(false);
        for (0..drv.lanes.len) |d| {
            if (d == final) continue;
            drv.lanes[d].worker.post(.{ .ctx = &self.hooks[d], .run = Runner.runBatch }, &self.posted[d]) catch |err| {
                // Never ran: poison its jobs so no consumer latch blocks.
                W.Worker.failBatch(&self.batches[d], err, 0);
                self.tail_done[d].set();
                continue;
            };
            was_posted[d] = true;
        }
        drv.lanes[final].worker.call(.{ .ctx = &self.hooks[final], .run = Runner.runBatch }) catch |err| {
            W.Worker.failBatch(&self.batches[final], err, 0);
        };
        for (0..drv.lanes.len) |d| if (was_posted[d]) drv.lanes[d].worker.awaitCall(&self.posted[d]) catch {};
        self.ran = true;
        for (self.batches, 0..) |b, d| {
            self.receipt.device_enqueue_ns[d] = b.enqueue_ns;
            self.receipt.device_gate_ns[d] = b.gate_wait_ns;
            self.receipt.device_memory_serializations[d] = b.memory_serializations;
        }
        // Snapshot now: the next request's begin resets the peer counters
        // before this request's finish runs.
        self.receipt.peer_publishes = drv.peer.publishes.load(.monotonic);
        self.receipt.peer_copies = drv.peer.peer_copies.load(.monotonic);
        // A batch whose preamble/tail failed cannot be trusted to have
        // recorded its completion: the final event may never fire. Fail
        // closed before the wait (jobs already enqueued complete on the
        // device; the next request's stream order follows them).
        for (self.batches) |b| try b.result;
    }

    fn preamble(raw: *anyopaque, w: *W.Worker) anyerror!void {
        const h: *Hook = @ptrCast(@alignCast(raw));
        const f = h.f;
        const drv = &f.driver.resources;
        const l = &drv.lanes[h.device];
        const sl = &f.layout.?.segments[h.device];
        const stream = w.execStream();
        const slab = l.slab[f.parity];
        try O.check(drv.ops.exec.event_record(l.start_event[f.parity].?, stream));
        // Header + directory: host-written prefix (class geometry), two h2d
        // around the exchange (other GPUs peer-copy into it, unordered with
        // this stream: the host never writes it).
        const mirror = l.mirror[f.parity];
        try sl.prefix(mirror, f.req.id);
        // The mirror's status words read `unset` until this request's D2H
        // lands (a missing D2H can never publish an earlier request's words).
        @memset(mirror[sl.status_offset..][0..sl.status_words], G.Verdict.unset);
        try O.check(drv.ops.exec.copy_async(slab.ptr, mirror.ptr, G.header_words * 4, @intFromEnum(O.CopyKind.h2d), stream));
        try O.check(drv.ops.exec.copy_async(slab.ptr + sl.directory_offset, mirror.ptr + sl.directory_offset, (sl.status_offset - sl.directory_offset) * 4, @intFromEnum(O.CopyKind.h2d), stream));
        // Status words unset (a check that never runs rejects). The exchange
        // is left alone: other GPUs peer-copy into it with no order against
        // this stream; flag tags make stale words harmless (gpu_native.Exchange).
        try O.check(drv.peer_ops.fill_u32(slab.ptr + sl.status_offset, G.Verdict.unset, sl.status_words, stream));
        // Every encoded length word := 0 (an encoder that never runs publishes nothing).
        for (sl.entries) |e| try O.check(drv.peer_ops.fill_u32(slab.ptr + e.encoded_offset, 0, 1, stream));
    }

    fn tail(raw: *anyopaque, w: *W.Worker) anyerror!void {
        const h: *Hook = @ptrCast(@alignCast(raw));
        const f = h.f;
        const drv = &f.driver.resources;
        const l = &drv.lanes[h.device];
        const sl = &f.layout.?.segments[h.device];
        const stream = w.execStream();
        const slab = l.slab[f.parity];
        const final = f.dag.?.final_device;
        if (h.device == final) {
            // Device-side join of every other GPU (their tails RECORDED
            // first: host latch on the batch completion of each).
            for (drv.lanes, 0..) |*other, d| {
                if (d == final) continue;
                f.tail_done[d].wait();
                try O.check(drv.ops.exec.stream_wait(stream, other.done_event[f.parity].?));
            }
            // Check.exchange_complete over this replica's flag words (the
            // request's flags are the contiguous prefix of the flag region).
            const flags = slab.ptr + sl.exchange_offset + G.Exchange.flag_offset;
            const word = try sl.statusWord(.{ .kind = .request, .ordinal = 0 }, .exchange_complete);
            try O.check(drv.peer_ops.flags_verdict(flags, @intCast(f.exchange.flagWords()), G.Exchange.flagTag(f.generation), slab.ptr + word, G.Verdict.reject(.exchange_complete, 1), stream));
        }
        // Device-written completion word (publish requires it): only a D2H
        // that ran after every job of this batch carries this request's tag.
        try O.check(drv.peer_ops.fill_u32(slab.ptr + G.header_completion_word, G.Exchange.flagTag(f.generation), 1, stream));
        try O.check(drv.ops.exec.copy_async(l.mirror[f.parity].ptr, slab.ptr, sl.words * 4, @intFromEnum(O.CopyKind.d2h), stream));
        try O.check(drv.ops.exec.event_record(l.end_event[f.parity].?, stream));
        try O.check(drv.ops.exec.event_record(l.done_event[f.parity].?, stream));
        if (h.device != final) f.tail_done[h.device].set();
    }

    /// A request that failed before its single wait: abort every job. The
    /// caller quiesced the devices first.
    fn abortAll(self: *InFlight) void {
        const Fin = struct {
            batch: *W.Batch,
            fn run(raw: *anyopaque, w: *W.Worker) anyerror!void {
                const s: *@This() = @ptrCast(@alignCast(raw));
                w.finishBatch(s.batch, false);
            }
        };
        for (self.driver.resources.lanes, self.batches) |l, *b| {
            var fin = Fin{ .batch = b };
            l.worker.call(.{ .ctx = &fin, .run = Fin.run }) catch {};
        }
        for (self.driver.resources.lanes[0..self.batches_b.len], self.batches_b) |l, *b| {
            var fin = Fin{ .batch = b };
            l.worker.call(.{ .ctx = &fin, .run = Fin.run }) catch {};
        }
    }

    /// Error paths only (a failed `begin`, a faulted request wait, teardown;
    /// never a successful request): one device wait per GPU on a fresh
    /// record of its exec stream. A faulted GPU's wait fails and is logged;
    /// every other GPU is still drained.
    fn quiesce(self: *InFlight) void {
        const Q = struct {
            f: *InFlight,
            device: usize,
            fn run(raw: *anyopaque, w: *W.Worker) anyerror!void {
                const q: *@This() = @ptrCast(@alignCast(raw));
                const ev = q.f.driver.resources.lanes[q.device].done_event[q.f.parity].?;
                try O.check(q.f.driver.resources.ops.exec.event_record(ev, w.execStream()));
                _ = try w.requestWait(ev);
            }
        };
        for (self.driver.resources.lanes, 0..) |l, d| {
            var q = Q{ .f = self, .device = d };
            l.worker.call(.{ .ctx = &q, .run = Q.run }) catch |err| std.log.err("M8 GPU-native quiesce of device {d} failed: {s}", .{ d, @errorName(err) });
        }
    }

    /// Failed runs only. Copies already-landed mirrors without a device read
    /// or a publication hook; the filename and metadata retain rejection.
    fn complete(self: *InFlight) !Outcome {
        const drv = &self.driver.resources;
        const final = self.dag.?.final_device;
        // ---- the ONE host wait of the request ----
        var device_ok = true;
        self.receipt.wait_ns = drv.lanes[final].worker.requestWait(drv.lanes[final].done_event[self.parity].?) catch blk: {
            device_ok = false;
            break :blk 0;
        };
        self.receipt.host_waits = 1;
        if (!device_ok) {
            // The final GPU faulted (its wait may return at once): the other
            // GPUs may still run this request's kernels, peer copies, capture
            // host fns and mirror D2H. Drain them before any job aborts or
            // the arena is freed, and never reuse this driver (sticky fault).
            self.quiesce();
            self.driver.poisoned = true;
        }
        var timer = std.time.Timer.start() catch unreachable;
        const Fin = struct {
            batch: *W.Batch,
            ok: bool,
            fn run(raw: *anyopaque, w: *W.Worker) anyerror!void {
                const s: *@This() = @ptrCast(@alignCast(raw));
                w.finishBatch(s.batch, s.ok);
            }
        };
        // Every lane's phase 3 runs even if one lane's call fails, so no job
        // is left neither finished nor aborted.
        var call_err: ?anyerror = null;
        for (drv.lanes, self.batches) |l, *b| {
            var fin = Fin{ .batch = b, .ok = device_ok };
            l.worker.call(.{ .ctx = &fin, .run = Fin.run }) catch |err| {
                call_err = call_err orelse err;
            };
        }
        for (drv.lanes[0..self.batches_b.len], self.batches_b) |l, *b| {
            var fin = Fin{ .batch = b, .ok = device_ok };
            l.worker.call(.{ .ctx = &fin, .run = Fin.run }) catch |err| {
                call_err = call_err orelse err;
            };
        }
        self.receipt.finish_ns = timer.read();
        if (call_err) |err| return err;
        if (!device_ok) return error.CudaDeviceFault;
        var job_err: ?anyerror = null;
        for ([_][]W.Batch{ self.batches, self.batches_b }) |set| for (set) |b| for (b.jobs) |bj| {
            self.receipt.job_slab_d2h += bj.receipt.d2h_copies;
            self.receipt.job_slab_d2h_bytes += bj.receipt.d2h_bytes;
            self.receipt.host_callbacks += bj.receipt.host_callbacks;
            self.receipt.capture_release_callbacks += bj.receipt.capture_release_callbacks;
            bj.result catch |err| {
                job_err = job_err orelse err;
            };
        };
        self.receipt.job_receipts_complete = true;
        if (job_err) |err| return err;
        // A capture that failed after its last seal (GE terminal/collector
        // checks, a `captured` hook) fails no device job: refuse it here,
        // before anything is published.
        if (self.req.capture) |cap| {
            timer.reset();
            try cap.awaitCaptured();
            self.receipt.capture_wait_ns = timer.read();
        }
        for (drv.lanes, 0..) |l, d| {
            var us: u64 = 0;
            if (drv.peer_ops.event_elapsed_us(l.start_event[self.parity].?, l.end_event[self.parity].?, &us) == 0) self.receipt.device_gpu_us[d] = us;
            self.receipt.d2h += 1;
            self.receipt.h2d += 2;
            self.receipt.d2h_bytes += self.receipt.slab_words[d] * 4;
        }
        // ---- publication: status words + slicing (host's only per-request computation) ----
        timer.reset();
        const mirrors = try self.alloc().alloc([]const u32, drv.lanes.len);
        for (drv.lanes, mirrors) |l, *m| m.* = l.mirror[self.parity];
        if (std.posix.getenv("STWO_RV64_SEAL_DEBUG") != null) {
            // Diagnostic: the seal slot (manifest digest) and the root slots
            // as the device left them in replica 0.
            const seg = self.layout.?.segments[0];
            const x = mirrors[0][seg.exchange_offset..][0..seg.exchange_words];
            const ex = self.exchange;
            std.debug.print("RV64_SEAL_DEBUG seal={x}\n", .{std.mem.sliceAsBytes(x[ex.seal().offset..][0..8])});
            for (0..ex.segments) |sg| std.debug.print("RV64_SEAL_DEBUG root{d}={x}\n", .{ sg, std.mem.sliceAsBytes(x[(ex.root(@intCast(sg)) catch continue).offset..][0..8]) });
            if (ex.chainScratch()) |base| std.debug.print("RV64_SEAL_DEBUG scratch_rho={x} m0={x} m1={x} verdict={x}\n", .{ std.mem.sliceAsBytes(x[base..][0..8]), std.mem.sliceAsBytes(x[base + 16 ..][0..8]), std.mem.sliceAsBytes(x[base + 32 ..][0..8]), x[base + 48] }) else |_| {}
        }
        var rejection: G.Rejection = undefined;
        const views = G.publish(self.alloc(), &self.layout.?, self.req.id, G.Exchange.flagTag(self.generation), mirrors, &rejection) catch |err| {
            if (err == error.GpuNativeProofRejected) std.log.warn("M8 GPU-native request {d} rejected: {s} {d} check {s} word 0x{x:0>8}", .{ self.req.id, @tagName(rejection.id.kind), rejection.id.ordinal, @tagName(rejection.check), rejection.word });
            for (self.layout.?.segments, mirrors) |segment, mirror| {
                if (mirror.len < segment.words) continue;
                for (segment.entries, segment.ids) |entry, id| for (0..entry.status_count) |k| {
                    const word = mirror[entry.status_first + k];
                    if (word != G.Verdict.accepted) std.log.warn("M8 GPU-native verdict request={d} device={d} kind={s} ordinal={d} check={s} word=0x{x:0>8}", .{ self.req.id, segment.device, @tagName(id.kind), id.ordinal, @tagName(segment.checks[entry.first_check + k]), word });
                };
            }
            return err;
        };
        var n: usize = 0;
        for (views) |v| if (v.id.kind != .request) {
            n += 1;
        } else {
            self.receipt.stage_one_bytes = v.bytes.len;
        };
        const out = try drv.a.alloc(Published, n);
        var i: usize = 0;
        errdefer {
            for (out[0..i]) |p| drv.a.free(p.bytes);
            drv.a.free(out);
        }
        for (views) |v| if (v.id.kind != .request) {
            out[i] = .{ .id = v.id, .bytes = try drv.a.dupe(u8, v.bytes) };
            i += 1;
        };
        self.receipt.publish_ns = timer.read();
        // Artifact files: each stream writes its own legacy formats from the
        // views (the mirrors stay valid until this request's parity is reused,
        // which is after `finish` returns).
        if (self.req.out) |dir| {
            timer.reset();
            const sl = &self.layout.?.segments[final];
            const pub_view = G.Publication{ .block = self.req.block, .proofs = views, .exchange = drv.lanes[final].mirror[self.parity][sl.exchange_offset..][0..sl.exchange_words], .dir = dir };
            if (drv.native.vtable.publish) |hook| try hook(drv.native.ctx, &self.ctx, pub_view);
            if (drv.recursion.vtable.publish) |hook| try hook(drv.recursion.ctx, &self.ctx, pub_view);
            self.receipt.publish_files_ns = timer.read();
        }
        return .{ .a = drv.a, .proofs = out, .receipt = self.receipt };
    }
};

test {
    _ = @import("driver_test.zig");
}

/// Delegating job: one D2H (after a Stage1) or H2D (before a Stage2) of a
/// spilled segment's MAIN view on the exec stream.
const SpillJob = struct {
    inner: api.Job,
    exec: *const O.Exec,
    view: api.DeviceBuffer,
    host: []u32,
    restore: bool,
    /// Async spill state (null: synchronous copies on the exec stream).
    f: ?*InFlight = null,
    ordinal: u32 = 0,
    pub fn classKey(self: *SpillJob) [32]u8 {
        return self.inner.classKey();
    }
    pub fn footprint(self: *SpillJob) api.Footprint {
        return self.inner.footprint();
    }
    pub fn stage(self: *SpillJob, s: *api.Stager) !void {
        return self.inner.vtable.stage(self.inner.ctx, s);
    }
    pub fn enqueue(self: *SpillJob, e: *api.Enqueue) !void {
        if (self.f) |f| return self.enqueueAsync(f, e);
        const bytes = self.view.words * 4;
        if (self.host.len != self.view.words) return error.GpuNativeMainSpillShape;
        if (self.restore) try O.check(self.exec.copy_async(self.view.ptr, self.host.ptr, bytes, @intFromEnum(O.CopyKind.h2d), e.stream()));
        try self.inner.vtable.enqueue(self.inner.ctx, e);
        if (!self.restore) try O.check(self.exec.copy_async(self.host.ptr, self.view.ptr, bytes, @intFromEnum(O.CopyKind.d2h), e.stream()));
    }
    /// Stage1(t): the exec stream waits until every earlier view t
    /// overwrites reached host; after t's own work its view (if spilled)
    /// copies to host on the spill stream. Stage2(t): waits for its own
    /// restore (prefetched) and, once t's Stage2 is enqueued, prefetches
    /// every earlier spilled view whose last overlapping occupant was t.
    fn enqueueAsync(self: *SpillJob, f: *InFlight, e: *api.Enqueue) !void {
        const lane = &f.driver.resources.lanes[0];
        const exec = e.stream();
        const spill = lane.spill_stream orelse return error.GpuNativeMainSpillShape;
        const mark = lane.spill_mark orelse return error.GpuNativeMainSpillShape;
        const t: usize = self.ordinal;
        if (self.host.len != 0 and self.host.len != self.view.words) return error.GpuNativeMainSpillShape;
        if (!self.restore) {
            for (0..t) |x| if (spillOverlaps(f.spill_off[x], f.spill_len[x], f.spill_off[t], f.spill_len[t])) {
                if (!f.spill_saved_ok[x]) return error.GpuNativeMainSpillOrder;
                try O.check(self.exec.stream_wait(exec, lane.spill_saved[x].?));
            };
            try self.inner.vtable.enqueue(self.inner.ctx, e);
            if (self.host.len != 0) {
                try O.check(self.exec.event_record(mark, exec));
                try O.check(self.exec.stream_wait(spill, mark));
                try O.check(self.exec.copy_async(self.host.ptr, self.view.ptr, self.view.words * 4, @intFromEnum(O.CopyKind.d2h), spill));
                try O.check(self.exec.event_record(lane.spill_saved[t].?, spill));
                f.spill_saved_ok[t] = true;
            }
            return;
        }
        if (self.host.len != 0) {
            if (f.spill_restore_ok[t]) {
                try O.check(self.exec.stream_wait(exec, lane.spill_restored[t].?));
            } else {
                // Not prefetched (an occupant's Stage2 is still ahead):
                // the synchronous restore keeps exec-stream order.
                try O.check(self.exec.copy_async(self.view.ptr, self.host.ptr, self.view.words * 4, @intFromEnum(O.CopyKind.h2d), exec));
                f.spill_restore_ok[t] = true;
            }
        }
        try self.inner.vtable.enqueue(self.inner.ctx, e);
        var marked = false;
        for (0..t) |x| if (f.spill_pending[x] != 0 and spillOverlaps(f.spill_off[x], f.spill_len[x], f.spill_off[t], f.spill_len[t])) {
            f.spill_pending[x] -= 1;
            if (f.spill_pending[x] != 0 or f.spill_restore_ok[x]) continue;
            const host = f.spill_host[x] orelse continue;
            if (!marked) {
                try O.check(self.exec.event_record(mark, exec));
                try O.check(self.exec.stream_wait(spill, mark));
                marked = true;
            }
            try O.check(self.exec.copy_async(f.main_views[x].ptr, host.ptr, f.main_views[x].words * 4, @intFromEnum(O.CopyKind.h2d), spill));
            try O.check(self.exec.event_record(lane.spill_restored[x].?, spill));
            f.spill_restore_ok[x] = true;
            f.spill_prefetched += 1;
        };
    }
    pub fn finish(self: *SpillJob, v: api.SlabView) !void {
        return self.inner.vtable.finish(self.inner.ctx, v);
    }
    pub fn abort(self: *SpillJob) void {
        self.inner.vtable.abort(self.inner.ctx);
    }
};

fn spillOverlaps(x0: u64, xw: u64, y0: u64, yw: u64) bool {
    return x0 < y0 + yw and y0 < x0 + xw;
}
