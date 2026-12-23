//! Two joined waves: row-relative prefixes, then physical-column offsets.
//! All writes remain private until interaction.generate publishes the result.
const std = @import("std");
const core = @import("stwo_core");
const engine = @import("stwo_prover_engine");
const I = @import("interaction.zig");
const M = core.fields.m31.M31;
const Q = core.fields.qm31.QM31;
const work = engine.work_pool;
pub const MIN_STACK = if (@import("builtin").mode == .Debug) 1024 * 1024 else 256 * 1024;
pub const MIN_ROWS_PER_WORKER = 64;
const CORRECTION_ROWS = 256;
/// Non-default failure hooks are reachable only from the test-only wrapper.
pub const Faults = struct {
    prefix_spawn_after: ?usize = null,
    correction_spawn_after: ?usize = null,
    correction_fail_job: ?usize = null,
};
pub fn workerCount(n: usize, pool: ?*work.WorkPool) !usize {
    const active = pool orelse return 1;
    const workers = @min(active.workerCount(), @max(1, n / MIN_ROWS_PER_WORKER));
    if (workers > 1 and active.stackSize() < MIN_STACK) return error.InvalidKeccakInteractionWorkerStack;
    return workers;
}
pub fn generate(prepared: *const I.Prepared, pool: *work.WorkPool, workers: usize, recorder: ?*engine.stage_profile.Recorder, faults: Faults) !Q {
    std.debug.assert(workers > 1 and workers <= work.MAX_WORKERS);
    var lease = try pool.acquire(try work.WorkerBudget.init(workers));
    defer lease.deinit();
    const n = prepared.trace.size();
    const offsets = try prepared.trace.allocator.alloc(Q, n);
    defer prepared.trace.allocator.free(offsets);
    var storage: [work.MAX_WORKERS]Job = undefined;
    const jobs = storage[0..workers];
    var claim = Q.zero();
    inline for (.{ false, true }) |correct| {
        const count = if (correct) prepared.batch_policy.batches() else n;
        const after = if (correct) faults.correction_spawn_after else faults.prefix_spawn_after;
        for (jobs, 0..) |*job, i| job.* = .{ .prepared = prepared, .offsets = offsets, .start = count * i / workers, .end = count * (i + 1) / workers, .fail = faults.correction_fail_job == i };
        {
            var stage = try engine.stage_profile.StageScope.begin(recorder, if (correct) "keccak_interaction_correction" else "keccak_interaction_prefix", if (correct) "Keccak physical prefix-offset pass" else "Keccak row-relative lookup prefixes");
            defer stage.end();
            var group: std.Thread.WaitGroup = .{};
            defer {
                group.wait();
                lease.completeWave();
            }
            const run = if (correct) Job.correctColumns else Job.fillRows;
            for (jobs[1..], 0..) |*job, submitted| {
                if (after == submitted) return if (correct) error.InjectedKeccakCorrectionSubmissionFailure else error.InjectedKeccakPrefixSubmissionFailure;
                try lease.spawnWg(&group, run, .{job});
            }
            run(&jobs[0]);
        }
        for (jobs) |job| if (job.err) |err| return err;
        // Scan row totals in logical order between the two physical waves.
        if (!correct) for (offsets) |*offset| {
            const total = offset.*;
            offset.* = claim;
            claim = claim.add(total);
        };
    }
    return claim;
}
const Job = struct {
    prepared: *const I.Prepared,
    offsets: []Q,
    start: usize,
    end: usize,
    fail: bool,
    err: ?anyerror = null,
    fn fillRows(self: *Job) void {
        self.prepared.fillPhysical(self.start, self.end, self.offsets) catch |err| {
            self.err = err;
        };
    }
    fn correctColumns(self: *Job) void {
        const trace = self.prepared.trace;
        const n = trace.size();
        // Each worker owns disjoint secure-column groups. The bounded physical
        // tile computes inverse placement once, rather than once per column.
        var delta: [4][CORRECTION_ROWS]M = undefined;
        var begin: usize = 0;
        while (begin < n) : (begin += CORRECTION_ROWS) {
            const count = @min(CORRECTION_ROWS, n - begin);
            for (0..count) |r| {
                const logical = core.utils.circleDomainIndexToCosetIndex(core.utils.bitReverseIndex(begin + r, trace.log_size), trace.log_size);
                const limbs = self.offsets[logical].toM31Array();
                for (0..4) |c| delta[c][r] = limbs[c];
            }
            for (self.start..self.end) |batch| for (0..4) |c| {
                const column = self.prepared.data[(4 * batch + c) * n + begin ..][0..count];
                for (column, delta[c][0..count]) |*value, offset| value.* = value.add(offset);
            };
            if (self.fail) {
                self.err = error.InjectedKeccakCorrectionFailure;
                return;
            }
        }
    }
};
