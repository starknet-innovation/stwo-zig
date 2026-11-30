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
        pub const MerkleTree = @import("merkle.zig").MerkleTree;
        pub fn adoptHostMerkle(comptime H: type, tree: engine.pcs.HostMerkleBackend.MerkleTree(H)) MerkleTree(H) {
            return .{ .host = tree };
        }
        pub const commitMerkle = @import("merkle.zig").commit;
        pub const reuses_constant_merkle_parents = true;
        pub const lazyFriFoldInverseWorkspace = true;
        pub threadlocal var fused_first_groups: u64 = 0;
        pub threadlocal var counters: Counters = .{};

        fn pack(value: S) Words {
            var words: Words = undefined;
            for (&words, value.toM31Array()) |*out, coord| out.* = coord.v;
            return words;
        }

        const Step = struct {
            coset: core.circle.Coset,
            stride: core.circle.CirclePointM31,
            tile_log: u32,
            block_log: u32,
            use_y: bool,
            challenge: Words,

            fn init(coset: core.circle.Coset, pairs: usize, tile_pairs: usize, use_y: bool, alpha: S) Step {
                const tile_log = std.math.log2_int(usize, tile_pairs);
                const block_log = std.math.log2_int(usize, pairs) - tile_log;
                return .{ .coset = coset, .stride = coset.step.repeatedDouble(block_log), .tile_log = tile_log, .block_log = block_log, .use_y = use_y, .challenge = pack(alpha) };
            }

            // Reverse the tile and in-tile index separately. Walking this strided
            // coset produces exactly the slice of the full bit-reversed table.
            fn coordinates(self: Step, tile_index: usize, dst: []M) void {
                var point = self.coset.at(core.utils.bitReverseIndex(tile_index, self.block_log));
                for (0..dst.len) |j| {
                    dst[core.utils.bitReverseIndex(j, self.tile_log)] = if (self.use_y) point.y else point.x;
                    point = point.add(self.stride);
                }
            }
        };

        // Bounded staging. Out may alias the consumed prefix of src.
        fn transfer(out: []S, src: anytype, total_pairs: usize, steps: []const Step) !void {
            const levels: u3 = @intCast(steps.len);
            var challenges: [4]Words = undefined;
            for (steps, 0..) |step, i| challenges[i] = step.challenge;
            const submit = if (W == 4) stwo_sim_fold4 else if (W == 8) stwo_sim_fold8 else @compileError("unsupported field");
            var start: usize = 0;
            while (start < total_pairs) {
                var rows: [256]Words = undefined;
                var twiddles: [255]u32 = undefined;
                var result: [128]Words = undefined;
                const pairs: usize = @min(128, total_pairs - start);
                for (0..2 * pairs) |i| {
                    const index = 2 * start + i;
                    if (comptime @TypeOf(src) == []S) {
                        rows[i] = pack(src[index]);
                    } else {
                        for (src, 0..) |column, k| rows[i][k] = column[index].v;
                    }
                }
                var coordinates: [255]M = undefined;
                var inverse: [255]M = undefined;
                var offset: usize = 0;
                for (steps, 0..) |step, level| {
                    const count = pairs >> @intCast(level);
                    step.coordinates(start / pairs, coordinates[offset..][0..count]);
                    offset += count;
                }
                try core.fields.batchInverseInPlace(M, coordinates[0..offset], inverse[0..offset]);
                for (twiddles[0..offset], inverse[0..offset]) |*dst, t| dst.* = t.v;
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

        fn foldGroup(out: []S, src: anytype, pairs: usize, circle: ?core.circle.Coset, line: core.poly.line.LineDomain, alpha: S, levels: u3) !core.poly.line.LineDomain {
            var steps: [4]Step = undefined;
            var domain = line;
            var challenge = alpha;
            for (steps[0..levels], 0..) |*step, k| {
                const use_y = k == 0 and circle != null;
                step.* = Step.init(if (use_y) circle.? else domain.coset(), pairs >> @intCast(k), @min(@as(usize, 128), pairs) >> @intCast(k), use_y, challenge);
                if (!use_y) domain = domain.double();
                if (k + 1 < levels) challenge = challenge.square();
            }
            try transfer(out, src, pairs, steps[0..levels]);
            return domain;
        }

        // Work-audited calls retain the engine's existing per-stage dispatch.
        pub fn commitFriCircleLayersWithReceipt(comptime _: type, comptime _: type, comptime R: type, _: Alloc, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype) !?R {
            return null;
        }

        pub fn commitFriCircleLayers(comptime _: type, comptime _: type, comptime R: type, a: Alloc, column: anytype, circle: core.poly.circle.domain.CircleDomain, line: core.poly.line.LineDomain, channel: anytype, config: F.FriConfig) !?R {
            if (config.fold_step < 2 or config.fold_step > 4) return null;
            const levels: u3 = @intCast(config.fold_step);
            var evaluation = blk: {
                const values = try a.alloc(S, circle.size() >> levels);
                errdefer a.free(values);
                const domain = try foldGroup(values, column.columns, circle.size() / 2, circle.half_coset, line, channel.drawSecureFelt(), levels);
                break :blk try engine.line.LineEvaluationFor(S).initOwned(domain, values);
            };
            errdefer evaluation.deinit(a);
            fused_first_groups += 1;
            return try R.finishFromFirstFold(a, channel, config, &evaluation, null);
        }

        pub fn foldCircleFreshIntoLine(_: Alloc, dst: []S, columns: [W][]const M, domain: core.poly.circle.domain.CircleDomain, alpha: S, _: *F.FoldCircleWorkspace) !void {
            if (dst.len == 0 or domain.size() / 2 != dst.len or domain.size() < 2) return error.ShapeMismatch;
            for (columns) |col| if (col.len != domain.size()) return error.ShapeMismatch;
            _ = try foldGroup(dst, columns, dst.len, domain.half_coset, core.poly.line.LineDomain.fromCircleDomain(domain), alpha, 1);
        }

        pub fn foldLineN(a: Alloc, values: []S, domain: core.poly.line.LineDomain, alpha: S, _: *F.FoldLineWorkspace, levels: u32) !F.FoldLineResult {
            if (levels == 0) return .{ .domain = domain, .values = values };
            if (!std.math.isPowerOfTwo(values.len) or domain.size() != values.len or levels > std.math.log2_int(usize, values.len)) return error.ShapeMismatch;
            var d = domain;
            var challenge = alpha;
            var active = values;
            var remaining = levels;
            while (remaining != 0) {
                const group: u3 = @intCast(@min(remaining, 4));
                const dst = active[0 .. active.len >> group];
                d = try foldGroup(dst, active, active.len / 2, null, d, challenge, group);
                active = dst;
                remaining -= group;
                if (remaining != 0) for (0..group) |_| {
                    challenge = challenge.square();
                };
            }
            return .{ .domain = d, .values = try a.realloc(values, active.len) };
        }
    };
}
