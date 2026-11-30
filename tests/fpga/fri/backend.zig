//! Experimental RTL fold and Merkle backend for the normal FriProver.
const std = @import("std");
const core = @import("stwo_core");
const engine = @import("stwo_prover_engine");
const M = core.fields.m31.M31;
const Alloc = std.mem.Allocator;
const Counters = extern struct { cycles: u64 = 0, in_beats: u64 = 0, out_beats: u64 = 0, pairs: u64 = 0 };
extern fn stwo_sim_fold4([*]const u32, [*]const u32, [*]const u32, [*]u32, usize, c_uint, *Counters) c_int;
extern fn stwo_sim_fold8([*]const u32, [*]const u32, [*]const u32, [*]u32, usize, c_uint, *Counters) c_int;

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
        pub const commitMerkle = @import("merkle.zig").commit;
        pub const reuses_constant_merkle_parents = false;
        pub threadlocal var counters: Counters = .{};

        fn pack(value: S) Words {
            var words: Words = undefined;
            for (&words, value.toM31Array()) |*out, coord| out.* = coord.v;
            return words;
        }

        // Bounded staging. Out may alias the consumed prefix of src.
        fn transfer(out: []S, src: anytype, inverses: []const []const M, challenges: []const Words) !void {
            const levels: u3 = @intCast(challenges.len);
            const submit = if (W == 4) stwo_sim_fold4 else if (W == 8) stwo_sim_fold8 else @compileError("unsupported field");
            var start: usize = 0;
            while (start < inverses[0].len) {
                var rows: [256]Words = undefined;
                var twiddles: [255]u32 = undefined;
                var result: [128]Words = undefined;
                const pairs: usize = @min(128, inverses[0].len - start);
                for (0..2 * pairs) |i| {
                    const index = 2 * start + i;
                    if (comptime @TypeOf(src) == []S) {
                        rows[i] = pack(src[index]);
                    } else {
                        for (src, 0..) |column, k| rows[i][k] = column[index].v;
                    }
                }
                var offset: usize = 0;
                for (inverses, 0..) |layer, level| {
                    const shift: u3 = @intCast(level);
                    const count = pairs >> shift;
                    for (twiddles[offset..][0..count], layer[start >> shift ..][0..count]) |*dst, t| dst.* = t.v;
                    offset += count;
                }
                var receipt: Counters = .{};
                if (submit(&rows[0], &twiddles, &challenges[0], &result[0], pairs, levels, &receipt) != 0)
                    return error.FpgaStreamFailure;
                const outputs = (2 * pairs) >> levels;
                for (result[0..outputs], out[(2 * start) >> levels ..][0..outputs]) |words, *value| {
                    var coords: [W]M = undefined;
                    for (words, &coords) |word, *c| {
                        if (word >= core.fields.m31.Modulus) return error.NoncanonicalDeviceWord;
                        c.* = M.fromCanonical(word);
                    }
                    value.* = S.fromM31Array(coords);
                }
                inline for (@typeInfo(Counters).@"struct".fields) |field| {
                    @field(counters, field.name) += @field(receipt, field.name);
                }
                start += pairs;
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
            try transfer(dst, columns, &.{inverses}, &.{pack(alpha)});
        }

        pub fn foldLineN(a: Alloc, values: []S, domain: core.poly.line.LineDomain, alpha: S, ws: *F.FoldLineWorkspace, levels: u32) !F.FoldLineResult {
            if (levels == 0) return .{ .domain = domain, .values = values };
            if (!std.math.isPowerOfTwo(values.len) or domain.size() != values.len or levels > std.math.log2_int(usize, values.len)) return error.ShapeMismatch;
            try ws.ensureCapacity(a, values.len / 2);
            var d = domain;
            var challenge = alpha;
            var active = values;
            // The workspace owns level zero. Retain only the narrower inverse
            // tables until the last tile has consumed them.
            const max_group = @min(levels, 4);
            const tail = try a.alloc(M, values.len / 2 - (values.len >> @intCast(max_group)));
            defer a.free(tail);
            var remaining = levels;
            while (remaining != 0) {
                const group: u3 = @intCast(@min(remaining, 4));
                var inverses: [4][]const M = undefined;
                var challenges: [4]Words = undefined;
                var count = active.len / 2;
                var used: usize = 0;
                for (0..group) |k| {
                    const xs = ws.x_values[0..count];
                    const table = if (k == 0) ws.inv_x_values[0..count] else tail[used..][0..count];
                    if (k != 0) used += count;
                    F.fillBitReversedCosetCoordinate(xs, d.coset(), .x);
                    try core.fields.batchInverseInPlace(M, xs, table);
                    inverses[k] = table;
                    challenges[k] = pack(challenge);
                    d = d.double();
                    challenge = challenge.square();
                    count /= 2;
                }
                const dst = active[0 .. active.len >> group];
                try transfer(dst, active, inverses[0..group], challenges[0..group]);
                active = dst;
                remaining -= group;
            }
            return .{ .domain = d, .values = try a.realloc(values, active.len) };
        }
    };
}
