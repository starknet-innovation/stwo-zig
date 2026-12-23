//! Concrete native2n adapter; mixed polynomial authority lives in equations.
const std = @import("std");
const core = @import("stwo_core");
const engine = @import("stwo_prover_engine");
const Q = core.fields.qm31.QM31;
const Point = core.circle.CirclePointQM31;
const air = core.air.components;
const cp = engine.air.component_prover;
const accumulation = engine.air.accumulation;
const V = @import("../../../evaluation.zig");
const lane = @import("../../../lane.zig");
const geometry = @import("../../../geometry.zig");
const K = @import("../layout.zig");
const Base = @import("../component.zig");
const E = @import("../equations.zig");
const L = @import("layout.zig");
const Pair = @import("equations.zig");
pub const Component = struct {
    kind: Base.Kind,
    log_size: u32,
    calls: u32 = 0,
    first_call_id: u32 = 1,
    offsets: Base.Offsets = .{},
    challenges: E.Challenges,
    claim: Q,
    stage_recorder: ?*engine.stage_profile.Recorder = null,
    const Adapter = core.air.derive.ComponentAdapter(Component, cp.ComponentProver, cp.Trace, accumulation.DomainEvaluationAccumulator);
    pub fn validate(self: *const Component) !void {
        switch (self.kind) {
            .permutation => try K.validateGeometry(self.calls, self.first_call_id, self.log_size),
            .chi => if (self.log_size != 13 or self.calls != 0) return error.InvalidKeccakComponentGeometry,
            .xor5 => if (self.log_size != 10 or self.calls != 0) return error.InvalidKeccakComponentGeometry,
        }
    }
    pub const fixedCount = Base.Geometry(Component, L).fixedCount;
    pub const mainCount = Base.Geometry(Component, L).mainCount;
    pub fn interactionCount(self: *const Component) usize {
        return if (self.kind == .permutation) L.INTERACTION else 4;
    }
    pub fn nConstraints(self: *const Component) usize {
        return if (self.kind == .permutation) L.CONSTRAINTS else 1;
    }
    pub const maxConstraintLogDegreeBound = Base.Geometry(Component, L).maxConstraintLogDegreeBound;
    pub const compositionLogSplit = Base.Geometry(Component, L).compositionLogSplit;
    pub fn constraintDegreeBound(self: *const Component, index: usize) !u8 {
        if (index >= self.nConstraints()) return error.InvalidConstraintIndex;
        return if (self.kind == .permutation) 3 else 2;
    }
    pub fn asProverComponent(self: *const Component) cp.ComponentProver {
        var out = Adapter.asProverComponent(self);
        out.domain_parallel_evaluator = evaluateParallel;
        out.pool_exclusive_domain = self.kind == .permutation;
        return out;
    }
    pub fn asVerifierComponent(self: *const Component) air.Component {
        return Adapter.asVerifierComponent(self);
    }
    fn evaluateParallel(ctx: *const anyopaque, trace: *const cp.Trace, acc: *accumulation.DomainEvaluationAccumulator, pool: *engine.work_pool.WorkPool) anyerror!void {
        const self: *const Component = @ptrCast(@alignCast(ctx));
        return self.domain(trace, acc, pool);
    }
    pub const traceLogDegreeBounds = Base.Geometry(Component, L).traceLogDegreeBounds;
    pub const preprocessedColumnIndices = Base.Geometry(Component, L).preprocessedColumnIndices;
    pub const maskPoints = Base.Geometry(Component, L).maskPoints;
    const domain = Base.Geometry(Component, L).evaluateDomain;
    pub fn evaluateConstraintQuotientsAtPoint(self: *const Component, point: Point, masks: *const air.MaskValues, acc: *core.air.accumulation.PointEvaluationAccumulator, global_log: u32) !void {
        var sink = V.Sink{ .values = null, .accumulator = acc };
        try self.evaluatePointFor(Q, point, global_log, lane.NativeMasks{ .values = masks }, self.challenges, .{ .calls = self.calls, .first_id = self.first_call_id }, self.claim, &sink);
    }
    /// Circuit callers supply challenge/public wires explicitly; no native Q
    /// constants are captured by the lane-generic polynomial authority.
    pub fn evaluatePointFor(self: *const Component, comptime F: type, point: geometry.PointFor(F), global_log: u32, masks: anytype, ch: E.ChallengesFor(V.ConstFor(F)), public: V.CallSpanFor(V.ConstFor(F)), claim: V.ConstFor(F), sink: *V.SinkFor(F)) !void {
        if (comptime !V.isExternalLane(F)) try self.validate();
        sink.scale = try geometry.denominatorInverseFor(F, point, global_log, self.log_size);
        const f = self.offsets.fixed;
        const m = self.offsets.main;
        const i = self.offsets.interaction;
        const previous = try lane.secureSample(F, masks, 2, i + self.interactionCount() - 4, 1, 2);
        if (self.kind != .permutation) {
            var tuple: [6]F = undefined;
            for (&tuple, 0..) |*v, c| v.* = try lane.sample(F, masks, 0, f + c, 0, 1);
            sink.emit(Base.tableResidualFor(F, .{ .kind = self.kind, .challenges = ch, .claim = claim }, &tuple, try lane.sample(F, masks, 0, f + 6, 0, 1), try lane.sample(F, masks, 1, m, 0, 1), try lane.secureSample(F, masks, 2, i, 0, 2), previous));
            return;
        }
        var scratch: ScratchFor(F) = undefined;
        for (&scratch.fixed, 0..) |*v, c| v.* = try lane.sample(F, masks, 0, f + c, 0, 1);
        for (&scratch.main, 0..) |*v, c| v.* = try lane.sample(F, masks, 1, m + c, 0, if (c < K.STATE) 5 else if (c >= K.ACTIVE_A and c < K.MAIN) 2 else 1);
        for (&scratch.shifted, 1..) |*state, sample| for (state, 0..) |*v, c| {
            v.* = try lane.sample(F, masks, 1, m + c, sample, 5);
        };
        for (&scratch.previous_header, 0..) |*v, c| v.* = try lane.sample(F, masks, 1, m + K.ACTIVE_A + c, 1, 2);
        for (&scratch.interaction, 0..) |*v, c| v.* = try lane.secureSample(F, masks, 2, i + 4 * c, 0, if (c == L.PAIRS) 2 else 1);
        Pair.emitFor(F, scratch.row(), &scratch.interaction, previous, claim, ch, public, sink);
    }
    pub fn evaluateConstraintQuotientsOnDomain(self: *const Component, trace: *const cp.Trace, acc: *accumulation.DomainEvaluationAccumulator) !void {
        return self.domain(trace, acc, null);
    }
};
pub fn ScratchFor(comptime F: type) type {
    return struct {
        fixed: [L.FIXED]F,
        main: [L.MAIN]F,
        shifted: [4][K.STATE]F,
        previous_header: [3]F,
        interaction: [L.PAIRS + 1]V.SecureFor(F),
        pub fn row(self: *const @This()) Pair.RowFor(F) {
            return .{ .base = .{ .fixed = &self.fixed, .main = self.main[0..K.MAIN], .previous_header = &self.previous_header, .state_minus_two = &self.shifted[0], .state_minus_one = &self.shifted[1], .state_plus_one = &self.shifted[2], .state_plus_two = &self.shifted[3] }, .round_enable = self.main[L.ROUND_ENABLE], .io_enable = self.main[L.IO_ENABLE] };
        }
    };
}
