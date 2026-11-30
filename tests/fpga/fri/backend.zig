//! Experimental host-Merkle / RTL-fold backend for the normal FriProver.
const std = @import("std");
const core = @import("stwo_core");
const engine = @import("stwo_prover_engine");
const M = core.fields.m31.M31;
const Alloc = std.mem.Allocator;
extern fn stwo_sim_fold4([*]const u32, [*]const u32, [*]const u32, [*]u32, usize) c_int;
extern fn stwo_sim_fold8([*]const u32, [*]const u32, [*]const u32, [*]u32, usize) c_int;

pub fn Backend(comptime S: type) type {
    const F = core.fri.ForField(S);
    const W = @typeInfo(@TypeOf(S.zero().toM31Array())).array.len;
    const Words = [W]u32;
    return struct {
        pub const capabilities: @import("stwo_backend_contracts").Capabilities = .{ .fri_folding = true, .fri_multi_fold = true };
        pub fn ColumnType(comptime T: type) type {
            return []T;
        }
        // The generic accumulation hook preserves pre-existing destination values.
        // The prover selects the fresh-output RTL hook below for new layers.
        pub const foldCircleIntoLine = F.foldCircleColumnsIntoLineWithWorkspace;
        pub fn foldLine(a: Alloc, values: []S, domain: core.poly.line.LineDomain, alpha: S, ws: *F.FoldLineWorkspace) !F.FoldLineResult {
            return foldLineN(a, values, domain, alpha, ws, core.fri.FOLD_STEP);
        }
        pub const MerkleTree = engine.pcs.HostMerkleBackend.MerkleTree;
        pub const commitMerkle = engine.pcs.HostMerkleBackend.commitMerkle;
        pub const reuses_constant_merkle_parents = true;
        pub threadlocal var pairs_processed: usize = 0;

        fn pack(value: S) Words {
            var words: Words = undefined;
            for (&words, value.toM31Array()) |*out, coord| out.* = coord.v;
            return words;
        }

        // Bounded staging. Out may alias the consumed prefix of src.
        fn transfer(out: []S, src: anytype, inverses: []const M, alpha: S) !void {
            const challenge = pack(alpha);
            const submit = if (W == 4) stwo_sim_fold4 else if (W == 8) stwo_sim_fold8 else @compileError("unsupported field");
            var start: usize = 0;
            while (start < out.len) {
                var rows: [256]Words = undefined;
                var twiddles: [128]u32 = undefined;
                var result: [128]Words = undefined;
                const count: usize = @min(twiddles.len, out.len - start);
                for (0..2 * count) |i| {
                    const index = 2 * start + i;
                    if (comptime @TypeOf(src) == []S) {
                        rows[i] = pack(src[index]);
                    } else {
                        for (src, 0..) |column, k| rows[i][k] = column[index].v;
                    }
                }
                for (inverses[start..][0..count], 0..) |t, i| twiddles[i] = t.v;
                if (submit(&rows[0], &twiddles, &challenge, &result[0], count) != 0)
                    return error.FpgaStreamFailure;
                for (result[0..count], out[start..][0..count]) |words, *value| {
                    var coords: [W]M = undefined;
                    for (words, &coords) |word, *c| {
                        if (word >= core.fields.m31.Modulus) return error.NoncanonicalDeviceWord;
                        c.* = M.fromCanonical(word);
                    }
                    value.* = S.fromM31Array(coords);
                }
                pairs_processed += count;
                start += count;
            }
        }

        pub fn foldCircleFreshIntoLine(a: Alloc, dst: []S, columns: [W][]const M, domain: core.poly.circle.domain.CircleDomain, alpha: S, ws: *F.FoldCircleWorkspace) !void {
            if (dst.len == 0 or domain.size() / 2 != dst.len or domain.size() < 2) return error.ShapeMismatch;
            for (columns) |col| if (col.len != domain.size()) return error.ShapeMismatch;
            try ws.ensureCapacity(a, dst.len);
            const ys = ws.py_values[0..dst.len];
            const inverses = ws.inv_py_values[0..dst.len];
            F.fillBitReversedCosetCoordinate(ys, domain.half_coset, .y);
            try core.fields.batchInverseInPlace(M, ys, inverses);
            try transfer(dst, columns, inverses, alpha);
        }

        pub fn foldLineN(a: Alloc, values: []S, domain: core.poly.line.LineDomain, alpha: S, ws: *F.FoldLineWorkspace, levels: u32) !F.FoldLineResult {
            if (levels == 0) return .{ .domain = domain, .values = values };
            if (!std.math.isPowerOfTwo(values.len) or domain.size() != values.len or levels > std.math.log2_int(usize, values.len)) return error.ShapeMismatch;
            try ws.ensureCapacity(a, values.len / 2);
            var d = domain;
            var challenge = alpha;
            var active = values;
            for (0..levels) |_| {
                const half = active.len / 2;
                const xs = ws.x_values[0..half];
                const inverses = ws.inv_x_values[0..half];
                F.fillBitReversedCosetCoordinate(xs, d.coset(), .x);
                try core.fields.batchInverseInPlace(M, xs, inverses);
                try transfer(active[0..half], active, inverses, challenge);
                active = active[0..half];
                d = d.double();
                challenge = challenge.square();
            }
            return .{ .domain = d, .values = try a.realloc(values, active.len) };
        }
    };
}
