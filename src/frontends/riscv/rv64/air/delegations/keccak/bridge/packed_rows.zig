//! Sixteen M31 input rows with secure challenged prefix equations.
const std = @import("std");
const core = @import("stwo_core");
const V = @import("../../../evaluation.zig");
const C = @import("component.zig");
const E = @import("equations.zig");
const L = @import("layout.zig");
const Eval = @import("../../../full/coset_evaluation.zig").Evaluation;
const Column = @import("stwo_prover_engine").air.accumulation.ColumnAccumulator;
const M = core.fields.m31.M31;
const F = V.PackedBase;
const rows = @import("../packed_rows.zig");
const LANES = V.LANES;
pub fn evaluate(component: *const C.Component, evaluation: *const Eval, part: usize, start: usize, end: usize, output: *Column, inverse: M, scratch: *C.ScratchFor(F)) void {
    const values = evaluation.current_values;
    const fm = L.FIXED + L.MAIN;
    var begin = start;
    while (begin < end) : (begin += LANES) {
        const count = @min(LANES, end - begin);
        var previous: [LANES]usize = undefined;
        for (0..count) |i| previous[i] = evaluation.previousRow(part, begin + i);
        for (&scratch.fixed, values[0..L.FIXED]) |*v, column| v.* = rows.load(column, begin, count);
        for (&scratch.main, values[L.FIXED..fm]) |*v, column| v.* = rows.load(column, begin, count);
        for (&scratch.previous, evaluation.previous_values[L.FIXED..][0..L.PREVIOUS_MAIN]) |*v, column| v.* = rows.gather(column, previous[0..count]);
        for (&scratch.previous_header, evaluation.previous_values[L.FIXED + L.ACTIVE ..][0..2]) |*v, column| v.* = rows.gather(column, previous[0..count]);
        for (&scratch.interaction, 0..) |*v, batch| v.* = rows.loadSecure(values[fm + 4 * batch ..][0..4], begin, count);
        const prior = rows.gatherSecure(evaluation.previous_values[fm + L.INTERACTION - 4 ..][0..4], previous[0..count]);
        var weighted = V.PackedWeightedAccumulator{ .powers = output.random_coeff_powers };
        var sink = V.PackedSink{ .weighted_accumulator = &weighted };
        E.emitFor(F, scratch.row(), &scratch.interaction, prior, component.claim, component.challenges, .{ .calls = component.calls, .first_id = component.first_call_id }, &sink);
        std.debug.assert(sink.count == L.CONSTRAINTS);
        rows.accumulate(output, evaluation.globalRow(part, begin), count, weighted.accumulation.mulBase(F.splat(inverse)));
    }
}
