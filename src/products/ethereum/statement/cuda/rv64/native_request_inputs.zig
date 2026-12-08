//! Install-time request authority and truth classes for the GPU-native path.
//! Native class setup is shared with native_class_build.Inventory; truth
//! declarations, FIXED bindings and execution admission reuse the receiver's
//! existing builders. No proof or expected root is borrowed from a golden run.
const std = @import("std");
const ProductCPU = @import("ethereum_cpu_component");
const CPU = @import("stwo_riscv_cpu_integration");
const core = @import("stwo_core");
const G = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.gpu_native;
const Guest = @import("stwo_riscv_cuda_integration").rv64.execution.runtime.guest_execution;
const NCB = @import("jobs/native_class_build.zig");
const Capture = @import("native_capture_bind.zig");
const B = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.driver_bind;
const RC = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.recursion_classes;
const LF = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.native_leaf_wire;
const LB = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.native_leaf_build;
const LW = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.native_leaf_warm;
const Publication = @import("native_publication.zig");
const S2 = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.native_device_stage2;
const Channel = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.channel;
const TF = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.truth_factory;
const TJ = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.truth_job;
const K = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.truth_class;
const Seed = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.native_stage1;
const OSD = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.outer_seed_device;
const Plan = ProductCPU.rv64_ethereum_plan;
const Keys = ProductCPU.rv64_ethereum_keys.Owner;
const SetupBudget = @import("stwo_prover_engine").host_budget_allocator.SharedHostBudget;
const FixedSet = CPU.rv64_gkr_fixed_authority_set.Set;
const ProducerFixed = CPU.rv64_gkr_fixed_authority_set.Producer;
const FixedAuthority = CPU.rv64_gkr_fixed_authority;
const FixedSeal = @import("stwo_riscv_cuda_integration").rv64.execution.jobs.native_fixed_seed.Sealed;
const Execution = CPU.rv64_gkr_execution;
const Budget = @import("recursion_preparation_budget.zig");
const Front = @import("ethereum_frontend_component").rv64_air;
const M = core.fields.m31.M31;

/// The live installer owns one cache across quiescent block transitions.
/// Entries contain suite-scoped immutable tables. Request call spans remain
/// on the per-block owner. Uncached builds use the original allocator.
pub const TruthSetups = struct {
    budget: *SetupBudget,
    keys: Keys,
    const suite = CPU.rv64_pcs_suite.Suite.experimentalFold4();

    pub fn init(a: std.mem.Allocator, bytes: usize) !TruthSetups {
        const budget = try SetupBudget.create(a, bytes);
        return .{ .budget = budget, .keys = .{ .allocator = budget.allocator(), .cpus = &.{}, .truths = &.{} } };
    }

    pub fn deinit(self: *TruthSetups) void {
        self.keys.deinit();
        self.budget.destroy();
    }

    fn acquire(self: *TruthSetups, a: std.mem.Allocator, image: *const ProductCPU.rv64_expected_image.Owner, decls: []const CPU.rv64_gkr_bundle_wire.TruthDeclaration) !Keys {
        return Keys.initProducerTruths(self.budget.allocator(), image, decls, suite, &self.keys) catch |err| {
            if (err != error.OutOfMemory) return err;
            // No active proof retains a borrow: installation occurs after
            // the previous block's epoch has drained and been destroyed.
            self.keys.deinit();
            self.keys = .{ .allocator = self.budget.allocator(), .cpus = &.{}, .truths = &.{} };
            return Keys.initProducerTruths(a, image, decls, suite, null);
        };
    }
};

/// STWO_RV64_ADMISSION_PREGPU (TRUTH_CACHE): truth classes survive their
/// block epoch, keyed by the complete truth class key (K.classKey: truth kind,
/// witness geometry, PCS config and the device FIXED root). A later block
/// whose truth has the same key adopts the class (its truth authority is
/// rebound to the current block's) instead of rebuilding it.
const TruthStore = struct {
    mutex: std.Thread.Mutex = .{},
    classes: std.AutoHashMapUnmanaged(G.ClassKey, *K.Class) = .empty,
    const capacity = 64;
};
var truth_store: TruthStore = .{};

fn takeStoredTruth(key: G.ClassKey) ?*K.Class {
    truth_store.mutex.lock();
    defer truth_store.mutex.unlock();
    const entry = truth_store.classes.fetchRemove(key) orelse return null;
    return entry.value;
}

/// Service teardown: free every stored truth class.
pub fn releaseTruthStore(a: std.mem.Allocator) void {
    truth_store.mutex.lock();
    defer truth_store.mutex.unlock();
    var it = truth_store.classes.valueIterator();
    while (it.next()) |c| {
        c.*.deinit();
        a.destroy(c.*);
    }
    truth_store.classes.deinit(a);
    truth_store.classes = .empty;
}

pub const Options = struct {
    uniform: bool = false,
    one_per_family: bool = false,
    coalesce: bool = false,
    grouped_recursion: bool = false,
    max_log: u32 = 18,
    pub fn fromResources(v: std.json.Value) !Options {
        if (v != .object) return error.GpuNativeManifestResources;
        var out = Options{};
        inline for (.{ .{ "keccak_uniform_throughput", "uniform" }, .{ "one_truth_per_family", "one_per_family" }, .{ "coalesce_truth_families", "coalesce" }, .{ "grouped_service_recursion", "grouped_recursion" } }) |pair| {
            if (v.object.get(pair[0])) |value| {
                if (value != .bool) return error.GpuNativeManifestResources;
                @field(out, pair[1]) = value.bool;
            }
        }
        if (v.object.get("keccak_max_log")) |value| {
            if (value != .integer) return error.GpuNativeManifestResources;
            out.max_log = std.math.cast(u32, value.integer) orelse return error.GpuNativeManifestResources;
        }
        return out;
    }
};

/// Use the grouped circuit only for the tail it can authenticate. An ordinary
/// fold proves every worker individually when another service follows the trio.
fn groupedTail(truths: @FieldType(Keys, "truths"), cpus: usize) !bool {
    if (truths.len < 3) return false;
    const end = try std.math.add(usize, cpus, truths.len);
    const span = try CPU.rv64_om31_execution_wrap.ClassSetup.ServiceGroupSpan.init(@intCast(end - 3), end);
    for (truths[truths.len - 3 ..], 0..) |truth, i| {
        span.checkRole(i, truth, @intCast(end - 3 + i)) catch |err| switch (err) {
            error.ServiceGroupMembership => return false,
        };
    }
    return true;
}

pub const Block = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    keys: ?Keys = null,
    grouped: bool = false,
    fixed: ?FixedSet = null,
    producer_fixed: ?ProducerFixed = null,
    inventory: ?Execution.Inventory = null,
    native_inputs: []S2.RequestInputs = &.{},
    truths: []TF.Request = &.{},
    /// Admission overlap: the early leaf geometry the leaf programs were
    /// built from (native segments, then truths); the built classes must
    /// reproduce it exactly (Binding.late).
    early_leaves: []RC.Leaf = &.{},
    fn deinit(self: *Block) void {
        if (self.inventory) |*i| i.deinit();
        if (self.fixed) |*f| f.deinit();
        if (self.producer_fixed) |*f| f.deinit();
        if (self.keys) |*k| k.deinit();
        self.arena.deinit();
        self.a.destroy(self);
    }
};

pub const Binding = struct {
    a: std.mem.Allocator,
    native: *NCB.Builder,
    binding: *B.Binding,
    base: *std.DynLib,
    options: Options,
    recursion_classes: RC.Classes,
    truth_setups: ?*TruthSetups = null,
    profile: CPU.rv64_om31_security_candidate.Profile,
    blocks: std.AutoHashMapUnmanaged(u64, *Block) = .empty,
    mutex: std.Thread.Mutex = .{},
    requests: std.AutoHashMapUnmanaged(u64, *Live) = .empty,
    /// STWO_RV64_ADMISSION_OVERLAP2: register (buildClasses) runs on its own
    /// thread from `prepare` while the driver installs and runs the native
    /// and truth jobs; FIXED commits use `setup_worker`.
    overlap2: bool = false,
    setup_worker: ?std.meta.Child(@FieldType(RC.RecipeInputs, "fixed_worker")) = null,
    setup_capacity: ?@FieldType(RC.RecipeInputs, "capacity") = null,
    setup_pool: ?*@import("stwo_prover_engine").work_pool.WorkPool = null,
    deferred: ?*Deferred = null,
    /// STWO_RV64_ADMISSION_PREGPU (truth sub-flag): the truth keys, device
    /// FIXED seals and truth classes of a block start as soon as its native
    /// inventory exists, beside the native class builds (`inventoryReady`).
    /// `prepare` joins it; everything that reads the native FIXED keys
    /// (producer authority, execution inventory, worker roots) stays there.
    early_truth: ?*EarlyTruth = null,
    const EarlyTruth = struct {
        thread: std.Thread = undefined,
        block: u64,
        b: *Block,
        result: anyerror!void = {},
        decls: []const CPU.rv64_gkr_bundle_wire.TruthDeclaration = &.{},
        seals: []FixedSeal = &.{},
        truth_keys: []FixedAuthority.ProducerTruthKey = &.{},
        added: std.ArrayListUnmanaged(G.ClassKey) = .empty,
        keys_ns: u64 = 0,
        seal_ns: u64 = 0,
        class_ns: u64 = 0,
        started: std.time.Instant,
        wall_ns: u64 = 0,
    };
    const Deferred = struct {
        thread: std.Thread = undefined,
        joined: bool = false,
        result: anyerror!void = {},
        block: u64,
        b: *Block,
        native_keys: []const G.ClassKey,
        factory: *TF.Factory,
        recipes: ?RC.RecipeInputs,
        early: []EarlyLeaf,
        started: std.time.Instant,
        build_ns: u64 = 0,
    };
    const Live = struct {
        arena: std.heap.ArenaAllocator,
        block: *Block,
        stage2: S2.Factory.Request = undefined,
        captured: bool = false,
        output: ?[43]u8 = null,
    };
    pub fn hooks(self: *Binding) B.InputsHooks {
        return .{ .ctx = self, .begin = begin, .planned = planned, .captured = captured, .ended = ended, .pinned = pinned, .installed = installed, .warm = warm, .publish = publish, .await_classes = awaitClasses, .late = late };
    }
    fn of(raw: *anyopaque) *Binding {
        return @ptrCast(@alignCast(raw));
    }
    fn publish(raw: *anyopaque, ctx: *const G.RequestContext, p: G.Publication) anyerror!void {
        const self = of(raw);
        const live = self.requests.get(ctx.request) orelse return error.GpuNativeRequestNotBegun;
        if (!live.captured) return error.GpuNativeCaptureNotFinished;
        const b = live.block;
        const inv = self.native.inventories.get(p.block) orelse return error.GpuNativeInventoryMissing;
        try Publication.write(self.a, .{ .native = inv, .truths = b.keys.?.truths, .inventory = &b.inventory.?, .native_inputs = b.native_inputs, .truth_inputs = b.truths, .recursion = self.recursion_classes, .profile = self.profile, .keccak_uniform_throughput = self.options.uniform, .grouped_recursion = b.grouped }, ctx, p, live.output orelse return error.GpuNativeCaptureNotFinished);
    }
    pub fn resourcePeak(raw: *anyopaque) anyerror!?usize {
        const self = of(raw);
        // Deferred: the classes are still being built (their Warm jobs run
        // later on the installed plan arena).
        const recursion = if (self.deferred != null) 0 else (try self.recursion_classes.resourcePeak()) orelse return null;
        const truth = if (self.binding.truth) |*factory| (try factory.resourcePeak()) orelse return null else 0;
        return @max(recursion, truth, try self.binding.registry.resourcePeak(), try self.binding.stage2.resourcePeak());
    }

    fn installed(raw: *anyopaque) anyerror!void {
        const self = of(raw);
        var leaf_timer = try std.time.Timer.start();
        var it = self.blocks.valueIterator();
        if (@import("recursion_preparation_budget.zig").fast("WARM_BATCH")) {
            // QW4: leaf-program uploads queued back to back, one drain.
            var pipe = @import("native_recursion_install.zig").Pipe(LW.Job){ .a = self.a };
            defer pipe.drain();
            while (it.next()) |b| {
                for (b.*.native_inputs) |input| if (input.leaf_program) |p| for (self.binding.registry.workers) |worker| try pipe.submit(worker, .{ .program = p });
                for (b.*.truths) |truth| if (truth.leaf_program) |p| for (self.binding.registry.workers) |worker| try pipe.submit(worker, .{ .program = p });
            }
            try pipe.finish();
        } else while (it.next()) |b| {
            for (b.*.native_inputs) |input| if (input.leaf_program) |p| for (self.binding.registry.workers) |worker| try LW.warm(p, worker);
            for (b.*.truths) |truth| if (truth.leaf_program) |p| for (self.binding.registry.workers) |worker| try LW.warm(p, worker);
        }
        std.debug.print("GPU_ADMISSION_LEAF_WARM wall_ns={d}\n", .{leaf_timer.read()});
        if (self.deferred != null) return;
        try self.recursion_classes.warm(self.binding.registry.workers);
    }

    /// Admission overlap: join the deferred class build. Its result carries
    /// the early-vs-built framing equality check (fail closed).
    fn awaitClasses(raw: *anyopaque) anyerror!void {
        const self = of(raw);
        const d = self.deferred orelse return error.GpuNativeDeferredRecursionMissing;
        var timer = try std.time.Timer.start();
        if (!d.joined) {
            d.thread.join();
            d.joined = true;
        }
        const now = std.time.Instant.now() catch d.started;
        const setup_arena: u64 = if (self.setup_worker) |w| w.arenaWords() else 0;
        const setup_persistent: u64 = if (self.setup_worker) |w| w.persistentWords() else 0;
        std.debug.print("GPU_OVERLAP2_CLASSES block={d} build_ns={d} since_start_ns={d} join_wait_ns={d} ok={} setup_arena_words={d} setup_persistent_words={d}\n", .{ d.block, d.build_ns, now.since(d.started), timer.read(), if (d.result) |_| true else |_| false, setup_arena, setup_persistent });
        return d.result;
    }

    /// Admission overlap, after the recursion classes entered the cache:
    /// the relayout the phase-A warm skipped, the leaf geometry the leaf
    /// programs were built from must equal the built classes', then the
    /// classes' persistent resources (FIXED, images, programs) on worker 0.
    fn late(raw: *anyopaque, cache: *G.ClassCache) anyerror!void {
        const self = of(raw);
        const d = self.deferred orelse return error.GpuNativeDeferredRecursionMissing;
        if (!d.joined) return error.GpuNativeDeferredRecursionMissing;
        try d.result;
        try self.recursion_classes.relayout(cache);
        var it = self.blocks.iterator();
        while (it.next()) |kv| for (kv.value_ptr.*.early_leaves, 0..) |early, i| {
            const built = try self.recursion_classes.leaf(kv.key_ptr.*, i);
            if (!std.meta.eql(early, built)) {
                std.debug.print("GPU_OVERLAP2_LEAF_MISMATCH block={d} leaf={d} early={any} built={any}\n", .{ kv.key_ptr.*, i, early, built });
                return error.AdmissionOverlapFramingMismatch;
            }
        };
        var timer = try std.time.Timer.start();
        try self.recursion_classes.warm(self.binding.registry.workers);
        std.debug.print("GPU_OVERLAP2_WARM block={d} warm_ns={d}\n", .{ d.block, timer.read() });
    }
    fn warm(raw: *anyopaque, cache: *G.ClassCache) anyerror!void {
        const self = of(raw);
        if (self.deferred == null) try self.recursion_classes.relayout(cache);
        var it = self.blocks.iterator();
        while (it.next()) |kv| {
            const number = kv.key_ptr.*;
            const b = kv.value_ptr.*;
            const a = b.arena.allocator();
            const inv = self.native.inventories.get(number) orelse return error.GpuNativeInventoryMissing;
            const rec = for (self.native.blocks.items) |record| {
                if (record.block == number) break record;
            } else return error.GpuNativeInventoryMissing;
            for (b.native_inputs, rec.keys, 0..) |*input, key, i| {
                const c = try self.binding.registry.class(key);
                var fr = self.native.class(key).?.framing.?;
                // Stage 2 is a phase-A job while other segments' MAIN is
                // resident. Its actual request footprint must participate
                // in admission, alongside Stage 1's declared peak.
                var probe = S2.Stage2Job{ .a = self.a, .sym = self.binding.stage2.sym, .ctx = undefined, .class = &fr, .segment = @intCast(i), .device = 0, .seal_device = 0, .constants = undefined, .inputs = input.* };
                const peak = probe.footprint().device_words + Channel.state_words;
                // This is the quiescent warm hook, before the cache seals;
                // request-side get() intentionally exposes a const entry.
                const entry = cache.map.get(key) orelse return error.GpuNativeClassNotWarmed;
                entry.arena_peak_words = @max(entry.arena_peak_words, peak);
                const framing_entry = cache.map.get(S2.framingKey(key)) orelse return error.GpuNativeClassNotWarmed;
                framing_entry.arena_peak_words = @max(framing_entry.arena_peak_words, peak);
                std.debug.print("GPU_M8_GN_STAGE2_BUDGET block={d} segment={d} arena_peak_words={d}\n", .{ number, i, peak });
                const zero_claims = try a.alloc(core.fields.om31.OM31, fr.claim_count);
                @memset(zero_claims, core.fields.om31.OM31.zero());
                const words = try CPU.rv64_om31_cpu_leaf.expectedWords(a, inv.setup(i), inv.requests[i], b.inventory.?.first_ids[i], b.inventory.?.workers[i], @splat(0), @splat(0), @splat(0), zero_claims);
                const leaf = if (self.deferred != null) try earlyGeometry(cache, b, key, i) else try self.recursion_classes.leaf(number, i);
                const program = try a.create(LF.Program);
                const spec = LB.Cpu{
                    .geometry = .{ .wire_words = leaf.wire_words, .image_words = leaf.image_words, .tail_seeds = leaf.tail_seeds },
                    .plan = c.spec.gkr,
                    .section = &c.section,
                    .physical = &fr.program,
                    .public_words = words,
                    .claims = fr.claim_count,
                };
                program.* = spec.build(a, null) catch |err| switch (err) {
                    error.NativeLeafExactCountsRequired => if (self.deferred != null) return err else try spec.build(a, try self.recursion_classes.coefficients(number, i, &b.inventory.?)),
                    else => return err,
                };
                input.leaf_program = program;
                try cacheLeaf(cache, program);
            }
            for (b.truths, 0..) |*truth, i| {
                const leaf = if (self.deferred != null) try earlyGeometry(cache, b, truth.class, rec.keys.len + i) else try self.recursion_classes.leaf(number, rec.keys.len + i);
                const c = self.binding.truth.?.classes.get(truth.class).?.class;
                const expected = b.inventory.?.workers[rec.keys.len + i];
                const program = try a.create(LF.Program);
                program.* = try LB.truth(a, .{ .wire_words = leaf.wire_words, .image_words = leaf.image_words, .tail_seeds = leaf.tail_seeds }, &c.encode, expected.ordinal, truth.first_id, truth.calls, expected.statement, c.claim_count);
                truth.leaf_program = program;
                try cacheLeaf(cache, program);
            }
        }
    }
    /// The leaf geometry `relayout` will assign once the classes exist: the
    /// region of the child class's (final) encoded bound, minus the early
    /// suffix. Recorded on the block for Binding.late's equality check.
    fn earlyGeometry(cache: *G.ClassCache, b: *Block, key: G.ClassKey, index: usize) !RC.Leaf {
        if (index >= b.early_leaves.len) return error.GpuNativeRecursionInstallTopology;
        const entry = try cache.get(key);
        const region = try @import("native_recursion_recipe.zig").regionWordsForBytes(entry.max_encoded_bytes);
        const leaf = &b.early_leaves[index];
        if (region <= leaf.suffixWords()) return error.GnNodeChildRegion;
        leaf.wire_words = @intCast(region - leaf.suffixWords());
        return leaf.*;
    }
    fn cacheLeaf(cache: *G.ClassCache, program: *LF.Program) !void {
        const Builder = struct {
            fn build(raw: *anyopaque, _: std.mem.Allocator, key: G.ClassKey) anyerror!G.ClassEntry {
                const p: *LF.Program = @ptrCast(@alignCast(raw));
                return .{ .key = key, .plan = p, .destroy = noDestroy, .held_words = @splat(std.mem.alignForward(usize, p.words.len, 64)) };
            }
            fn noDestroy(_: *anyopaque) void {}
        };
        _ = try cache.warm(program.key(), .{ .ctx = program, .build = Builder.build });
    }
    fn pinned(raw: *anyopaque) anyerror!usize {
        const self = of(raw);
        var max: usize = 0;
        for (self.native.blocks.items) |record| {
            const b = self.blocks.get(record.block) orelse return error.GpuNativeInventoryMissing;
            var words: usize = 1 << 18; // seal framing and batch metadata bound
            for (record.keys, b.native_inputs) |key, inputs| {
                const cl = try self.binding.registry.class(key);
                words = std.math.add(usize, words, cl.requestPinnedWords()) catch return error.ResourceSizeOverflow;
                const framing = self.native.class(key).?.framing.?;
                words = std.math.add(usize, words, S2.requestPinnedWords(&framing, inputs)) catch return error.ResourceSizeOverflow;
            }
            const factory = if (self.binding.truth) |*f| f else return error.GpuNativeTruthFactoryMissing;
            for (b.truths) |t| {
                const c = factory.classes.get(t.class).?.class;
                words = std.math.add(usize, words, TJ.stage1Footprint(c, t.calls, 0).pinned_words) catch return error.ResourceSizeOverflow;
                words = std.math.add(usize, words, TJ.stage2RequestFootprint(c, t.calls, @intCast(c.pcs.outputWords()), @intCast(c.pcs.ingressWords())).pinned_words) catch return error.ResourceSizeOverflow;
            }
            // Deferred: the driver adds its pinned reserve for the recursion
            // nodes (their classes do not exist yet).
            if (self.deferred == null) words = std.math.add(usize, words, try self.recursion_classes.requestPinnedWords(record.block)) catch return error.ResourceSizeOverflow;
            max = @max(max, words);
        }
        return max;
    }
    fn begin(raw: *anyopaque, block: u64, request: u64, _: u64) anyerror!void {
        const self = of(raw);
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.requests.contains(request)) return error.GpuNativeRequestAlreadyBegun;
        const b = self.blocks.get(block) orelse return error.GpuNativeBlockNotWarmed;
        self.binding.recursion.selectScope(block);
        const live = try self.a.create(Live);
        errdefer self.a.destroy(live);
        live.* = .{ .arena = std.heap.ArenaAllocator.init(self.a), .block = b };
        errdefer live.arena.deinit();
        const truth = if (self.binding.truth) |*f| f else return error.GpuNativeTruthFactoryMissing;
        try truth.begin(request, b.truths);
        errdefer truth.end(request) catch {};
        try self.requests.put(self.a, request, live);
    }
    fn planned(raw: *anyopaque, ctx: *const G.RequestContext) anyerror!void {
        const self = of(raw);
        self.mutex.lock();
        defer self.mutex.unlock();
        const live = self.requests.get(ctx.request) orelse return error.GpuNativeRequestNotBegun;
        const b = live.block;
        const a = live.arena.allocator();
        const inv = &b.inventory.?;
        const count = b.native_inputs.len;
        if (ctx.truth_devices.len != b.truths.len) return error.GpuNativeTruthShape;
        const roster = try a.alloc(S2.RosterEntry, inv.workers.len);
        const flat = try a.alloc(S2.FlatEntry, inv.workers.len);
        for (inv.workers, roster, flat, 0..) |w, *r, *f, i| {
            const segment: ?u32 = if (i < count) @intCast(i) else null;
            const truth: ?u32 = if (i >= count) @intCast(i - count) else null;
            const device = if (truth) |t| ctx.truth_devices[t] else 0;
            r.* = .{ .family = if (w.chain) |c| c.family else 0, .rung = if (w.chain) |c| c.rung else 0, .vkhash = if (w.chain) |c| c.vkhash else w.fixed, .stmt = if (w.chain) |c| c.stmt else w.statement, .s_in = if (w.chain) |c| c.s_in else @splat(0), .s_out = if (w.chain) |c| c.s_out else @splat(0), .segment = segment, .truth = truth, .truth_device = device };
            f.* = .{ .kind = @intFromEnum(w.kind), .relations = @as(u32, @intFromBool(w.global_relations.ram)) | (@as(u32, @intFromBool(w.global_relations.kio)) << 1) | (@as(u32, @intFromBool(w.global_relations.wire)) << 2), .mass = .{ w.mass.ram, w.mass.kio, w.mass.wire }, .ordinal = w.ordinal, .statement = w.statement, .fixed = w.fixed, .segment = segment, .truth = truth, .truth_device = device, .local_instances = if (w.local_instances) |instances| @intCast(instances.len) else null };
        }
        live.stage2 = .{ .roster = roster, .execution = inv.execution_identity, .inputs = b.native_inputs, .flat = flat };
        try self.binding.stage2.beginRequest(ctx.request, &live.stage2);
    }
    fn captured(raw: *anyopaque, ctx: *const G.RequestContext, ce: G.CaptureEnd) anyerror!void {
        const self = of(raw);
        self.mutex.lock();
        defer self.mutex.unlock();
        const live = self.requests.get(ctx.request) orelse return error.GpuNativeRequestNotBegun;
        if (live.captured) return error.GpuNativeCaptureEndTwice;
        const block_inv = self.native.inventories.get(ctx.block) orelse return error.GpuNativeInventoryMissing;
        const a = live.arena.allocator();
        const values = try a.dupe(TF.Request, live.block.truths);
        const admitted = live.block.keys.?.truths;
        const output = if (ce.guest_terminal != null) blk: {
            const resident = ce.guest_truth orelse return error.InvalidDeviceTruthSpan;
            const expected_output = try Capture.requireDeviceTerminal(block_inv, ce);
            if (ctx.truth_devices.len != values.len) return error.GpuNativeTruthShape;
            const workers = self.binding.registry.workers;
            var counts: [Guest.Service.wire_count]u32 = @splat(0);
            for (values, admitted, ctx.truth_devices) |*value, truth, device| {
                if (device >= workers.len or workers[device].device_ordinal != resident.device)
                    return error.TruthCompactDevice;
                const family = @intFromEnum(truth.family());
                if (truth.first() != try std.math.add(u32, counts[family], 1)) return error.InvalidDeviceTruthSpan;
                counts[family] = try std.math.add(u32, counts[family], truth.count());
                value.compact_device = (try resident.span(family, truth.first(), truth.count())) orelse
                    return error.InvalidDeviceTruthSpan;
            }
            try resident.requireCounts(counts);
            break :blk expected_output;
        } else blk: {
            if (ce.guest_truth != null) return error.InvalidDeviceTruthSpan;
            const raw_owner = ce.owner orelse return error.GpuNativeCaptureInventoryMismatch;
            const current: *const ProductCPU.rv64_ethereum_capture.Owner = @ptrCast(@alignCast(raw_owner));
            const final = block_inv.requests[block_inv.requests.len - 1].base.cpu;
            for (values, admitted) |*value, truth| value.compact = try K.packCompact(a, truth, &current.advice);
            break :blk try ProductCPU.rv64_ethereum_terminal.require(block_inv.image, final, current.advice.terminal);
        };
        const truth = if (self.binding.truth) |*f| f else return error.GpuNativeTruthFactoryMissing;
        try truth.setCaptured(ctx.request, values);
        live.output = output;
        live.captured = true;
    }
    fn ended(raw: *anyopaque, request: u64) void {
        const self = of(raw);
        self.mutex.lock();
        defer self.mutex.unlock();
        if (self.requests.fetchRemove(request)) |entry| {
            entry.value.arena.deinit();
            self.a.destroy(entry.value);
        }
    }
    pub fn deinit(self: *Binding) void {
        if (self.early_truth) |e| self.discardEarlyTruth(e);
        if (Budget.pregpu("TRUTH_CACHE")) if (self.binding.truth) |*factory| {
            // Every request of this epoch has drained: hand the classes to
            // the store instead of the factory teardown.
            truth_store.mutex.lock();
            defer truth_store.mutex.unlock();
            var keys: std.ArrayListUnmanaged(G.ClassKey) = .empty;
            defer keys.deinit(self.a);
            var it = factory.classes.keyIterator();
            while (it.next()) |k| keys.append(self.a, k.*) catch break;
            for (keys.items) |k| {
                if (truth_store.classes.count() >= TruthStore.capacity or truth_store.classes.contains(k)) continue;
                truth_store.classes.ensureUnusedCapacity(self.a, 1) catch break;
                const entry = factory.classes.fetchRemove(k) orelse continue;
                truth_store.classes.putAssumeCapacity(k, entry.value.class);
            }
        };
        if (self.deferred) |d| {
            if (!d.joined) d.thread.join();
            self.a.destroy(d);
            self.deferred = null;
        }
        var requests = self.requests.valueIterator();
        while (requests.next()) |r| {
            r.*.arena.deinit();
            self.a.destroy(r.*);
        }
        self.requests.deinit(self.a);
        var it = self.blocks.valueIterator();
        while (it.next()) |b| b.*.deinit();
        self.blocks.deinit(self.a);
    }
    pub fn shape(raw: ?*anyopaque, wb: G.WarmBlock, native_keys: []const G.ClassKey) anyerror!G.RecursionShape {
        const self: *Binding = @ptrCast(@alignCast(raw.?));
        const b = try self.prepare(wb, native_keys);
        return .{ .truths = @intCast(b.truths.len), .fold_arity = 4, .grouped_recursion = b.grouped };
    }
    /// Stage-2 framing of one recursion leaf derived from class data only
    /// (no leaf trace, no FIXED commit): the leaf image from the PCS shape,
    /// the receiver tail from the native GKR plan (saturated) or the truth
    /// claim count, and the fixed leaf output width.
    const EarlyLeaf = struct {
        image_words: u32,
        tail_seeds: u32,
        output_words: u32,
        fn suffixWords(self: EarlyLeaf) usize {
            return @as(usize, self.image_words) + 4 * @as(usize, self.tail_seeds) + self.output_words;
        }
        fn matches(self: EarlyLeaf, built: RC.Leaf, diagnostic_words: usize) bool {
            return self.image_words == built.image_words and self.tail_seeds == built.tail_seeds and
                self.output_words == built.output_words and self.suffixWords() == built.suffixWords() + diagnostic_words;
        }
    };
    fn earlyLeaves(self: *Binding, a: std.mem.Allocator, b: *Block, inv: anytype, native_keys: []const G.ClassKey, factory: *TF.Factory) ![]EarlyLeaf {
        const output_words: u32 = (LF.Geometry{ .wire_words = 0, .image_words = 0, .tail_seeds = 0 }).output_words;
        const out = try a.alloc(EarlyLeaf, native_keys.len + b.truths.len);
        for (native_keys, out[0..native_keys.len], 0..) |key, *leaf, i| {
            const pool = self.binding.stage2.classes.get(S2.framingKey(key)) orelse return error.GpuNativeClassNotWarmed;
            const f0 = pool.instances.items[0];
            var storage: OSD.Shape.TreeStorage = undefined;
            const leaf_shape = try OSD.Shape.fromPcs(f0.pcs.prepared.metadata.shape, &storage);
            const image_words = (try OSD.Layout.of(leaf_shape)).words;
            if (image_words != f0.program.pcs_words) return error.GpuNativeLeafImageShape;
            const spec = try self.binding.registry.specOf(key);
            const fr = self.native.class(key).?.framing.?;
            const zero_claims = try a.alloc(core.fields.om31.OM31, fr.claim_count);
            @memset(zero_claims, core.fields.om31.OM31.zero());
            const words = try CPU.rv64_om31_cpu_leaf.expectedWords(a, inv.setup(i), inv.requests[i], b.inventory.?.first_ids[i], b.inventory.?.workers[i], @splat(0), @splat(0), @splat(0), zero_claims);
            const tail = try LB.saturatedCpuTailSeeds(a, spec.gkr, words, fr.claim_count);
            leaf.* = .{ .image_words = std.math.cast(u32, image_words) orelse return error.GnNodeChildRegion, .tail_seeds = tail, .output_words = output_words };
        }
        for (b.truths, out[native_keys.len..]) |truth, *leaf| {
            const class = factory.classes.get(truth.class).?.class;
            leaf.* = .{ .image_words = std.math.cast(u32, class.encode.pcs_words) orelse return error.GnNodeChildRegion, .tail_seeds = try LB.truthTailSeeds(class.claim_count), .output_words = output_words };
        }
        return out;
    }
    fn prepare(self: *Binding, wb: G.WarmBlock, native_keys: []const G.ClassKey) !*Block {
        if (self.blocks.get(wb.block)) |known| return known;
        var phase_timer = std.time.Timer.start() catch unreachable;
        var pre_register_ns: u64 = 0;
        var register_ns: u64 = 0;
        var keys_ns: u64 = 0;
        var seal_ns: u64 = 0;
        var truth_class_ns: u64 = 0;
        defer std.debug.print("GPU_ADMISSION_INPUTS block={d} pre_register_ns={d} register_ns={d} post_register_ns={d} truth_keys_ns={d} truth_seal_ns={d} truth_class_ns={d}\n", .{ wb.block, pre_register_ns, register_ns, phase_timer.read() -| pre_register_ns -| register_ns, keys_ns, seal_ns, truth_class_ns });
        var early_ns: u64 = 0;
        var late_marks: [4]u64 = @splat(0);
        defer std.debug.print("GPU_PREGPU_LATE block={d} join_ns={d} expected_ns={d} bound_ns={d} inputs_ns={d} early_leaves_ns={d}\n", .{ wb.block, late_marks[0], late_marks[1] -| late_marks[0], late_marks[2] -| late_marks[1], late_marks[3] -| late_marks[2], early_ns });
        const inv = self.native.inventories.get(wb.block) orelse return error.GpuNativeInventoryMissing;
        if (self.options.grouped_recursion and inv.fixed_device == null) return error.ServiceGroupRequiresProoflessInstall;
        if (native_keys.len != inv.count()) return error.GpuNativeCaptureSegmentCountChanged;
        const config: *const ProductCPU.rv64_ethereum_request.Config = @ptrCast(@alignCast(wb.capture.config));
        const program: *const CPU.rv64_program.Program = @ptrCast(@alignCast(wb.capture.program));
        // Early truth (STWO_RV64_ADMISSION_PREGPU): join the block's truth
        // keys, seals and classes started at inventory time.
        const early_truth: ?*EarlyTruth = if (self.early_truth) |e| (if (e.block == wb.block) e else null) else null;
        var early_state: EarlyTruth = undefined;
        if (early_truth) |e| {
            self.early_truth = null;
            e.thread.join();
            e.result catch |err| {
                self.discardEarlyTruthJoined(e);
                return err;
            };
            early_state = e.*;
            self.a.destroy(e);
        }
        errdefer if (early_truth != null) early_state.added.deinit(self.a);
        const b = if (early_truth != null) early_state.b else blk: {
            const fresh = try self.a.create(Block);
            fresh.* = .{ .a = self.a, .arena = std.heap.ArenaAllocator.init(self.a) };
            break :blk fresh;
        };
        errdefer b.deinit();
        const a = b.arena.allocator();
        const factory = if (self.binding.truth) |*f| f else return error.GpuNativeTruthFactoryMissing;
        var added: std.ArrayListUnmanaged(G.ClassKey) = .empty;
        errdefer for (added.items) |key| if (factory.classes.fetchRemove(key)) |entry| {
            entry.value.class.deinit();
            self.a.destroy(entry.value.class);
        };
        if (early_truth != null) {
            // The early classes now roll back with this block.
            try added.appendSlice(a, early_state.added.items);
            early_state.added.clearAndFree(self.a);
        }
        const decls = if (early_truth != null) early_state.decls else try truthDecls(a, inv, config.*, self.options);
        const keys_start = phase_timer.read();
        if (early_truth == null) b.keys = try self.truthKeys(inv, decls);
        keys_ns = if (early_truth != null) early_state.keys_ns else phase_timer.read() -| keys_start;
        late_marks[0] = phase_timer.read();
        const cpus = try a.alloc(*const NCB.Setup, inv.count());
        for (cpus, 0..) |*setup, i| setup.* = inv.setup(i);
        const expected = try ProductCPU.rv64_ethereum_receiver.expectedFromRequests(inv.image, program.identity, inv.requests, config.max_steps, config.batch_steps, true);
        late_marks[1] = phase_timer.read();
        b.grouped = self.options.grouped_recursion and try groupedTail(b.keys.?.truths, cpus.len);
        const truth_seals: []FixedSeal = if (early_truth != null) early_state.seals else if (inv.fixed_device != null) try a.alloc(FixedSeal, decls.len) else &.{};
        const seal_start = phase_timer.read();
        if (inv.fixed_device) |device| {
            const keys = try a.alloc(FixedAuthority.ProducerKey, cpus.len);
            for (keys, inv.segs) |*key, seg| key.* = seg.device_key orelse return error.GpuNativeFixedNotWarmed;
            const truth_keys = if (early_truth != null) early_state.truth_keys else try a.alloc(FixedAuthority.ProducerTruthKey, decls.len);
            if (early_truth == null) try sealTruths(self.a, device, inv.config, b.keys.?.truths, truth_seals, truth_keys);
            b.producer_fixed = try ProducerFixed.initWithDeviceTruths(self.a, keys, truth_keys, inv.config);
            b.inventory = try Execution.Inventory.initBound(inv.envelope, self.a, cpus, b.keys.?.truths, inv.requests, expected, inv.config, .{ .producer = &b.producer_fixed.? });
        } else {
            const fixed_cpus = try a.alloc(*const CPU.rv64_gkr_fixed_authority.Binding, cpus.len);
            for (fixed_cpus, 0..) |*fixed, i| fixed.* = inv.binding(i);
            b.fixed = try FixedSet.initWithPreparedCpus(self.a, &inv.fixed_cache, cpus, fixed_cpus, b.keys.?.truths, inv.config);
            b.inventory = try Execution.Inventory.initBound(inv.envelope, self.a, cpus, b.keys.?.truths, inv.requests, expected, inv.config, .{ .receiver = &b.fixed.? });
        }
        seal_ns = if (early_truth != null) early_state.seal_ns else phase_timer.read() -| seal_start;
        late_marks[2] = phase_timer.read();
        b.native_inputs = try a.alloc(S2.RequestInputs, inv.count());
        const rec = for (self.native.blocks.items) |r| {
            if (r.block == wb.block) break r;
        } else return error.GpuNativeInventoryMissing;
        for (b.native_inputs, inv.requests, 0..) |*out, request, i| out.* = .{
            .oods_diagnostic = false,
            .initial_tuples = try boundaryTuples(a, request.base.memory.initial, true),
            .terminal_tuples = try boundaryTuples(a, request.base.memory.terminal, false),
            .public = rec.public_inputs[i],
        };
        try added.ensureTotalCapacity(a, added.items.len + b.keys.?.truths.len);
        b.truths = try a.alloc(TF.Request, b.keys.?.truths.len);
        const truth_class_start = phase_timer.read();
        for (b.keys.?.truths, b.truths, 0..) |truth, *out, i| {
            const ordinal = inv.count() + i;
            const authority = if (b.fixed) |*set| set.at(ordinal) else null;
            const header = if (b.producer_fixed) |*set| set.device_truths.?[i].candidate.header else authority.?.header();
            const sealed = if (b.producer_fixed != null) truth_seals[i] else null;
            const worker = b.inventory.?.workers[ordinal];
            if (!std.mem.eql(u8, &worker.fixed, &header.fixed_root)) return error.GpuNativeFixedNotWarmed;
            if (early_truth != null) if (!std.mem.eql(u8, &early_state.truth_keys[i].candidate.header.fixed_root, &header.fixed_root)) return error.GpuNativeFixedNotWarmed;
            const key = try self.truthClass(inv, truth, header.fixed_root, sealed, authority, factory, &added);
            out.* = .{ .class = key, .calls = truth.count(), .first_id = truth.first(), .compact = &.{}, .seed = Seed.seedOf(header.begin(inv.config, worker)) };
            const class = factory.classes.get(key).?.class;
            std.debug.print("GPU_M8_GN_TRUTH class={s} family={s} log={} calls={} first={} main_words={} inter_words={} comp_words={} compact_per_call={}\n", .{ std.fmt.bytesToHex(key[0..6], .lower), @tagName(truth), class.log, truth.count(), truth.first(), class.mainEvalWords(), class.inter_plan.coefficient_cells, class.composition.coefficientWords(), class.compact_words_per_call });
        }
        truth_class_ns = phase_timer.read() -| truth_class_start;
        late_marks[3] = phase_timer.read();
        if (early_truth != null) {
            std.debug.print("GPU_PREGPU_TRUTH_EARLY block={d} keys_ns={d} seal_ns={d} class_ns={d} early_wall_ns={d} late_class_ns={d}\n", .{ wb.block, early_state.keys_ns, early_state.seal_ns, early_state.class_ns, early_state.wall_ns, truth_class_ns });
            truth_class_ns += early_state.class_ns;
        }
        const recipes: ?RC.RecipeInputs = if (inv.fixed_device) |device| .{
            .inventory = &b.inventory.?,
            .cpus = cpus,
            .requests = inv.requests,
            .truths = b.keys.?.truths,
            .config = inv.config,
            .fixed = &b.producer_fixed.?,
            .worker = device.worker,
            .capacity = device.capacity,
            .grouped_recursion = b.grouped,
        } else null;
        // STWO_RV64_ADMISSION_OVERLAP=1: stage-2 framing (leaf_suffix_words
        // and the truth encode bound) is derived from class data before the
        // recursion classes are built, and is consumed at that point. After
        // register, every built leaf must reproduce the early value exactly
        // (fail closed otherwise). This is the framing input an overlapped
        // native Stage2 would read before buildClasses finishes.
        const early_start = phase_timer.read();
        const early: ?[]EarlyLeaf = if (admissionOverlap() or self.overlap2) try self.earlyLeaves(a, b, inv, native_keys, factory) else null;
        early_ns = phase_timer.read() -| early_start;
        if (early) |leaves| {
            for (native_keys, leaves[0..native_keys.len]) |key, leaf| {
                const pool = self.binding.stage2.classes.get(S2.framingKey(key)) orelse return error.GpuNativeClassNotWarmed;
                for (pool.instances.items) |framing| framing.leaf_suffix_words = @max(framing.leaf_suffix_words, leaf.suffixWords());
            }
            for (b.truths, leaves[native_keys.len..]) |truth, leaf| {
                const entry = factory.classes.getPtr(truth.class).?;
                entry.max_encoded_bytes = @max(entry.max_encoded_bytes, entry.class.encode.max_encoded_bytes + 4 * leaf.suffixWords());
            }
        }
        pre_register_ns = phase_timer.read();
        if (self.overlap2) {
            // Phase B runs beside the GPU: buildClasses on its own thread.
            const leaves = early orelse return error.GpuNativeDeferredRecursionMissing;
            if (self.deferred != null) return error.GpuNativeDeferredRecursionBusy;
            b.early_leaves = try a.alloc(RC.Leaf, leaves.len);
            for (b.early_leaves, leaves) |*out, e| out.* = .{ .wire_words = 0, .image_words = e.image_words, .tail_seeds = e.tail_seeds, .output_words = e.output_words };
            var deferred_recipes = recipes;
            if (deferred_recipes) |*r| {
                r.fixed_worker = self.setup_worker orelse return error.GpuNativeDeferredRecursionMissing;
                r.fixed_capacity = self.setup_capacity orelse return error.GpuNativeDeferredRecursionMissing;
            }
            const d = try self.a.create(Deferred);
            errdefer self.a.destroy(d);
            d.* = .{ .block = wb.block, .b = b, .native_keys = try a.dupe(G.ClassKey, native_keys), .factory = factory, .recipes = deferred_recipes, .early = leaves, .started = try std.time.Instant.now() };
            try self.blocks.put(self.a, wb.block, b);
            errdefer _ = self.blocks.remove(wb.block);
            d.thread = try std.Thread.spawn(.{ .stack_size = 64 << 20 }, deferredRegister, .{ self, d });
            self.deferred = d;
            std.debug.print("GPU_M8_GN_INPUTS installed block={d} native={d} truths={d} deferred_recursion=1\n", .{ wb.block, inv.count(), b.truths.len });
            return b;
        }
        try self.finishRegister(wb.block, b, native_keys, factory, recipes, early, early_ns);
        register_ns = phase_timer.read() -| pre_register_ns;
        try self.blocks.put(self.a, wb.block, b);
        std.debug.print("GPU_M8_GN_INPUTS installed block={d} native={d} truths={d}\n", .{ wb.block, inv.count(), b.truths.len });
        return b;
    }

    fn truthDecls(a: std.mem.Allocator, inv: *const NCB.Inventory, config: ProductCPU.rv64_ethereum_request.Config, options: Options) ![]CPU.rv64_gkr_bundle_wire.TruthDeclaration {
        const strict = (try CPU.rv64_native_policy.current()).strictRoster();
        const canonical = false;
        var calls: [CPU.rv64_services_types.FAMILIES]u32 = @splat(0);
        for (inv.requests) |request| {
            for (&calls, request.calls) |*total, count| total.* = try std.math.add(u32, total.*, count);
            calls[0] = try std.math.add(u32, calls[0], request.sponge.perms);
        }
        const decls = try Plan.truthsForServiceCounts(a, calls, .{ .v3 = config.execution_profile == .ethereum_services_v3, .uniform_throughput = options.uniform, .one_per_family = options.one_per_family, .coalesce_families = options.coalesce, .split_families = Plan.truthSplitEnabled(), .rung_bound = strict or canonical }, options.max_log);
        if (strict or canonical) {
            const classes = try a.alloc(Plan.CanonClass, decls.len);
            try Plan.canonicalTruths(decls, CPU.rv64_native_rungs, classes);
        }
        return decls;
    }

    fn truthKeys(self: *Binding, inv: *const NCB.Inventory, decls: []const CPU.rv64_gkr_bundle_wire.TruthDeclaration) !Keys {
        const suite = CPU.rv64_pcs_suite.Suite.experimentalFold4();
        if (inv.fixed_device != null) {
            if (self.truth_setups) |cache| return cache.acquire(self.a, inv.image, decls);
            return Keys.initProducerTruths(self.a, inv.image, decls, suite, null);
        }
        return Keys.initWithSuiteAndCaches(self.a, inv.image, &.{}, decls, true, suite, .{});
    }

    fn sealTruths(a: std.mem.Allocator, device: anytype, config: anytype, truths: anytype, seals: []FixedSeal, truth_keys: []FixedAuthority.ProducerTruthKey) !void {
        const descriptor: FixedAuthority.Fixed.CommitmentDescriptor = .{ .log_blowup = config.fri_config.log_blowup_factor };
        for (truths, seals, truth_keys) |truth, *seal, *truth_key| {
            const source_beta = truth.key().suite.config().fri_config.log_blowup_factor;
            const columns = try truth.fixedColumns(a);
            defer a.free(columns);
            seal.* = try device.sealEvaluations(a, columns, descriptor, truth.key().root, source_beta);
            truth_key.* = .{
                .candidate = try FixedAuthority.ProducerKey.fromDeviceRoot(truth.key(), config, seal.root),
                .source_root = seal.source_root orelse return error.GpuNativeFixedNotWarmed,
            };
        }
    }

    /// sealTruths with each truth's FIXED columns and commit plan built on
    /// its own thread; the device commits stay serialized by the device lock.
    fn sealTruthsParallel(a: std.mem.Allocator, device: anytype, config: anytype, truths: anytype, seals: []FixedSeal, truth_keys: []FixedAuthority.ProducerTruthKey) !void {
        const n = truths.len;
        if (n <= 1) return sealTruths(a, device, config, truths, seals, truth_keys);
        const errs = try a.alloc(?anyerror, n);
        defer a.free(errs);
        @memset(errs, null);
        const threads = try a.alloc(?std.Thread, n);
        defer a.free(threads);
        @memset(threads, null);
        const Run = struct {
            fn one(al: std.mem.Allocator, dev: @TypeOf(device), cfg: @TypeOf(config), t: *const std.meta.Elem(@TypeOf(truths)), seal: *FixedSeal, key: *FixedAuthority.ProducerTruthKey, err: *?anyerror) void {
                sealTruths(al, dev, cfg, t[0..1], seal[0..1], key[0..1]) catch |x| {
                    err.* = x;
                };
            }
        };
        for (threads, 0..) |*t, i| t.* = std.Thread.spawn(.{ .stack_size = 16 << 20 }, Run.one, .{ a, device, config, &truths[i], &seals[i], &truth_keys[i], &errs[i] }) catch blk: {
            Run.one(a, device, config, &truths[i], &seals[i], &truth_keys[i], &errs[i]);
            break :blk null;
        };
        for (threads) |t| if (t) |th| th.join();
        for (errs) |e| if (e) |err| return err;
    }

    /// The truth class of `truth` under `fixed_root` (built and added to the
    /// factory unless already there). `added` must have spare capacity.
    fn truthClass(self: *Binding, inv: *const NCB.Inventory, truth: anytype, fixed_root: [32]u8, sealed: ?FixedSeal, authority: ?*const FixedAuthority.Binding, factory: *TF.Factory, added: *std.ArrayListUnmanaged(G.ClassKey)) !G.ClassKey {
        const key = try K.classKey(truth, inv.config, fixed_root);
        if (factory.classes.contains(key)) return key;
        if (Budget.pregpu("TRUTH_CACHE")) if (takeStoredTruth(key)) |stored| {
            errdefer {
                stored.deinit();
                self.a.destroy(stored);
            }
            if (!std.mem.eql(u8, &stored.key, &key) or !std.mem.eql(u8, &stored.fixed_root, &fixed_root)) return error.GpuNativeTruthClassStoreMismatch;
            if (sealed) |seal| if (stored.source_fixed_root == null or !std.mem.eql(u8, &stored.source_fixed_root.?, &(seal.source_root orelse return error.GpuNativeFixedNotWarmed))) return error.GpuNativeTruthClassStoreMismatch;
            stored.truth = truth;
            try factory.addClass(stored, 0);
            added.appendAssumeCapacity(key);
            std.debug.print("GPU_PREGPU_TRUTH_CACHE hit class={s}\n", .{std.fmt.bytesToHex(key[0..6], .lower)});
            return key;
        };
        const columns = if (authority) |binding| binding.lease.key.tree.coefficients orelse return error.DeviceGkrCoefficientsRequired else &.{};
        const fixed = try self.a.alloc(K.FixedColumn, columns.len);
        defer self.a.free(fixed);
        for (fixed, columns) |*d, c| {
            const words = c.coefficients();
            d.* = .{ .log_size = c.logSize(), .words = @as([*]const u32, @ptrCast(words.ptr))[0..words.len] };
        }
        const class = try K.build(self.a, .{ .truth = truth, .config = inv.config, .fixed = fixed, .fixed_root = fixed_root, .device_fixed = sealed, .psym = self.native.env.psym, .wide_framing = self.native.env.wide });
        errdefer {
            class.deinit();
            self.a.destroy(class);
        }
        try K.bindLaunches(class, self.a, self.base);
        try factory.addClass(class, 0);
        added.appendAssumeCapacity(key);
        return key;
    }

    /// NCB.Builder.inventory_hook: start the block's early truth phase
    /// (device FIXED inventories only; at most one block at a time).
    pub fn inventoryReady(raw: *anyopaque, block: u64, inv: *NCB.Inventory, config: *const ProductCPU.rv64_ethereum_request.Config) void {
        const self: *Binding = @ptrCast(@alignCast(raw));
        if (inv.fixed_device == null or self.early_truth != null or self.blocks.contains(block)) return;
        const b = self.a.create(Block) catch return;
        b.* = .{ .a = self.a, .arena = std.heap.ArenaAllocator.init(self.a) };
        const e = self.a.create(EarlyTruth) catch {
            b.deinit();
            return;
        };
        e.* = .{ .block = block, .b = b, .started = std.time.Instant.now() catch {
            self.a.destroy(e);
            b.deinit();
            return;
        } };
        e.thread = std.Thread.spawn(.{ .stack_size = 64 << 20 }, runEarlyTruth, .{ self, e, inv, config.* }) catch {
            self.a.destroy(e);
            b.deinit();
            return;
        };
        self.early_truth = e;
    }

    /// NCB.Builder.inventory_hook cancel: a failed native build joins the
    /// early truth phase before its inventory is freed.
    pub fn inventoryCancel(raw: *anyopaque, block: u64) void {
        const self: *Binding = @ptrCast(@alignCast(raw));
        const e = self.early_truth orelse return;
        if (e.block == block) self.discardEarlyTruth(e);
    }

    pub fn inventoryHook(self: *Binding) NCB.Builder.InventoryHook {
        return .{ .ctx = self, .ready = inventoryReady, .cancel = inventoryCancel };
    }

    fn runEarlyTruth(self: *Binding, e: *EarlyTruth, inv: *NCB.Inventory, config: ProductCPU.rv64_ethereum_request.Config) void {
        var timer = std.time.Timer.start() catch unreachable;
        defer e.wall_ns = timer.read();
        e.result = self.earlyTruth(e, inv, config);
        if (e.result) |_| {} else |err| std.debug.print("GPU_PREGPU_TRUTH_EARLY_FAILED block={d} error={s}\n", .{ e.block, @errorName(err) });
    }

    fn earlyTruth(self: *Binding, e: *EarlyTruth, inv: *NCB.Inventory, config: ProductCPU.rv64_ethereum_request.Config) !void {
        const b = e.b;
        const a = b.arena.allocator();
        var timer = try std.time.Timer.start();
        const decls = try truthDecls(a, inv, config, self.options);
        e.decls = decls;
        b.keys = try self.truthKeys(inv, decls);
        e.keys_ns = timer.read();
        const device = inv.fixed_device.?;
        e.seals = try a.alloc(FixedSeal, decls.len);
        e.truth_keys = try a.alloc(FixedAuthority.ProducerTruthKey, decls.len);
        try sealTruthsParallel(self.a, device, inv.config, b.keys.?.truths, e.seals, e.truth_keys);
        e.seal_ns = timer.read() -| e.keys_ns;
        const factory = if (self.binding.truth) |*f| f else return error.GpuNativeTruthFactoryMissing;
        try e.added.ensureTotalCapacity(self.a, decls.len);
        for (b.keys.?.truths, e.seals, e.truth_keys) |truth, seal, truth_key|
            _ = try self.truthClass(inv, truth, truth_key.candidate.header.fixed_root, seal, null, factory, &e.added);
        e.class_ns = timer.read() -| e.keys_ns -| e.seal_ns;
    }

    fn discardEarlyTruthJoined(self: *Binding, e: *EarlyTruth) void {
        if (self.binding.truth) |*factory| for (e.added.items) |key| if (factory.classes.fetchRemove(key)) |entry| {
            entry.value.class.deinit();
            self.a.destroy(entry.value.class);
        };
        e.added.deinit(self.a);
        e.b.deinit();
        self.a.destroy(e);
    }

    fn discardEarlyTruth(self: *Binding, e: *EarlyTruth) void {
        e.thread.join();
        self.early_truth = null;
        self.discardEarlyTruthJoined(e);
    }

    fn deferredRegister(self: *Binding, d: *Deferred) void {
        var timer = std.time.Timer.start() catch unreachable;
        defer d.build_ns = timer.read();
        var scope = if (self.setup_pool) |pool| @import("stwo_prover_engine").work_pool.ScopedPoolBinding.init(pool) catch |err| {
            d.result = err;
            return;
        } else null;
        defer if (scope) |*binding| binding.deinit();
        d.result = self.finishRegister(d.block, d.b, d.native_keys, d.factory, d.recipes, d.early, 0);
        if (d.result) |_| {} else |err| std.debug.print("GPU_OVERLAP2_BUILD_FAILED block={d} error={s}\n", .{ d.block, @errorName(err) });
    }

    /// register (buildClasses) and the leaf framing it implies. Under early
    /// framing every built leaf must reproduce the early value exactly.
    fn finishRegister(self: *Binding, block: u64, b: *Block, native_keys: []const G.ClassKey, factory: *TF.Factory, recipes: ?RC.RecipeInputs, early: ?[]EarlyLeaf, early_ns: u64) !void {
        try self.recursion_classes.register(block, &self.binding.recursion, native_keys, &self.binding.stage2, b.truths, factory, recipes);
        var early_mismatches: usize = 0;
        for (native_keys, 0..) |key, i| {
            const suffix = try self.recursion_classes.leaf(block, i);
            const pool = self.binding.stage2.classes.get(S2.framingKey(key)) orelse return error.GpuNativeClassNotWarmed;
            for (pool.instances.items) |framing| {
                if (framing.program.pcs_words != suffix.image_words) return error.GpuNativeLeafImageShape;
                const diagnostic_words = if (b.native_inputs[i].oods_diagnostic) S2.oodsDiagnosticWords(framing) else 0;
                if (early) |leaves| {
                    if (!leaves[i].matches(suffix, diagnostic_words)) {
                        early_mismatches += 1;
                        std.debug.print("GPU_ADMISSION_OVERLAP_FRAMING_MISMATCH block={d} leaf={d} kind=cpu early_image={d} early_tail={d} early_outputs={d} built_image={d} built_tail={d} built_outputs={d} diagnostic={d}\n", .{ block, i, leaves[i].image_words, leaves[i].tail_seeds, leaves[i].output_words, suffix.image_words, suffix.tail_seeds, suffix.output_words, diagnostic_words });
                        break;
                    }
                    // The early value was already applied; the built leaf
                    // must not move the framing.
                    if (framing.leaf_suffix_words < suffix.suffixWords() + diagnostic_words) return error.AdmissionOverlapFramingMismatch;
                    continue;
                }
                framing.leaf_suffix_words = @max(framing.leaf_suffix_words, suffix.suffixWords() + diagnostic_words);
            }
        }
        for (b.truths, 0..) |truth, i| {
            const suffix = try self.recursion_classes.leaf(block, native_keys.len + i);
            const entry = factory.classes.getPtr(truth.class).?;
            if (entry.class.pcs.outputWords() != suffix.image_words) return error.GpuNativeLeafImageShape;
            if (early) |leaves| {
                const leaf = leaves[native_keys.len + i];
                if (!leaf.matches(suffix, 0)) {
                    early_mismatches += 1;
                    std.debug.print("GPU_ADMISSION_OVERLAP_FRAMING_MISMATCH block={d} leaf={d} kind=truth early_image={d} early_tail={d} early_outputs={d} built_image={d} built_tail={d} built_outputs={d} diagnostic=0\n", .{ block, native_keys.len + i, leaf.image_words, leaf.tail_seeds, leaf.output_words, suffix.image_words, suffix.tail_seeds, suffix.output_words });
                    continue;
                }
                if (entry.max_encoded_bytes < entry.class.encode.max_encoded_bytes + 4 * suffix.suffixWords()) return error.AdmissionOverlapFramingMismatch;
                continue;
            }
            entry.max_encoded_bytes = @max(entry.max_encoded_bytes, entry.class.encode.max_encoded_bytes + 4 * suffix.suffixWords());
        }
        if (early) |leaves| {
            std.debug.print("GPU_ADMISSION_OVERLAP_FRAMING block={d} leaves={d} matched={d} mismatched={d} early_ns={d}\n", .{ block, leaves.len, leaves.len - early_mismatches, early_mismatches, early_ns });
            if (early_mismatches != 0) return error.AdmissionOverlapFramingMismatch;
        }
    }
};

/// STWO_RV64_ADMISSION_OVERLAP=1 (opt-in): admission/GPU overlap mode.
fn admissionOverlap() bool {
    const value = std.posix.getenv("STWO_RV64_ADMISSION_OVERLAP") orelse return false;
    return std.mem.eql(u8, value, "1");
}

fn boundaryTuples(a: std.mem.Allocator, cells: []const Front.memory.closed_ram.types.Cell, initial: bool) ![]u32 {
    const out = try a.alloc(u32, try std.math.mul(usize, cells.len, 14));
    for (cells, 0..) |_, i| {
        const row = Front.memory.load_store_v2.native.boundaryRow(cells, i);
        const tuple = Front.memory.closed_ram.equations.ramTuple(M, if (initial) .initial else .terminal, &row, false);
        for (tuple, out[14 * i ..][0..14]) |m, *word| word.* = m.v;
    }
    return out;
}
