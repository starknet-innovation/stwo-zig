//! Serial canonical M31 transform kernels. Internal to the prover.
const K = @import("fft_kernels.zig");
const F = @import("stwo_core").fields.m31.M31;
pub const V = @Vector(8, u32);
pub const W = @Vector(8, u64);
const p: V = @splat(0x7fffffff);

pub inline fn load(a: []const F) V {
    return @bitCast(a[0..8].*);
}
pub inline fn store(a: []F, x: V) void {
    a[0..8].* = @bitCast(x);
}
inline fn reduce(x: V) V {
    return @min(x, x -% p);
}
inline fn mul(a: V, b: V) V {
    const t = @as(W, a) * @as(W, b);
    return reduce((@as(V, @truncate(t)) & p) + @as(V, @intCast(t >> @splat(31))));
}
inline fn pair(comptime inv: bool, a: V, b: V, w: V) [2]V {
    const t = if (inv) b else mul(b, w);
    const diff = reduce((a + p) - t);
    return .{ reduce(a + t), if (inv) mul(diff, w) else diff };
}

// Gather the lower/upper member of each of eight pairs, then undo that shuffle.
fn mask(comptime stage: usize, comptime upper: bool, comptime back: bool) @Vector(8, i32) {
    var out: @Vector(8, i32) = undefined;
    const d = 1 << stage;
    for (0..8) |i| {
        const j = i + 8 * @as(usize, @intFromBool(upper));
        const k = if (back) (j / (2 * d)) * d + j % d + 8 * ((j / d) % 2) else (i / d) * (2 * d) + i % d + (j / 8) * d;
        out[i] = if (k < 8) @intCast(k) else ~@as(i32, @intCast(k - 8));
    }
    return out;
}

fn tile16(comptime inv: bool, values: []F, t: []const F, first: usize) void {
    for (0..values.len / 16) |local| {
        const i = local + first / 16;
        const ptr = values[16 * local ..];
        var a = load(ptr);
        var b = load(ptr[8..]);
        const xy = t[4 * i ..];
        const x = xy[0];
        const y = xy[1];
        const u = xy[2];
        const v = xy[3];
        const r = t[t.len / 2 + 2 * i ..];
        const weights = [4]V{
            .{ y.v, y.neg().v, x.neg().v, x.v, v.v, v.neg().v, u.neg().v, u.v },
            .{ x.v, x.v, y.v, y.v, u.v, u.v, v.v, v.v },
            .{ r[0].v, r[0].v, r[0].v, r[0].v, r[1].v, r[1].v, r[1].v, r[1].v },
            @splat(t[t.len * 3 / 4 + i].v),
        };
        inline for (0..4) |step| {
            const s = if (inv) step else 3 - step;
            const q = pair(inv, @shuffle(u32, a, b, mask(s, false, false)), @shuffle(u32, a, b, mask(s, true, false)), weights[s]);
            a = @shuffle(u32, q[0], q[1], mask(s, false, true));
            b = @shuffle(u32, q[0], q[1], mask(s, true, true));
        }
        store(ptr, a);
        store(ptr[8..], b);
    }
}

pub fn tail(comptime inv: bool, comptime wide: bool, v: []F, t: []const F, layers: u32, first: usize) void {
    const xy = t[first / 4 ..];
    const a = t[t.len / 2 + first / 8 ..];
    const b = t[3 * t.len / 4 + first / 16 ..];
    const c = t[7 * t.len / 8 + first / 32 ..];
    switch (layers) {
        3 => if (inv) K.fftBottomThreeLayersInverseM31(v, a, xy) else K.fftBottomThreeLayersForwardM31(v, a, xy),
        4 => if (wide) tile16(inv, v, t, first) else if (inv) K.fftBottomFourLayersInverseM31(v, b, a, xy) else K.fftBottomFourLayersForwardM31(v, b, a, xy),
        5 => if (inv) K.fftBottomFiveLayersInverseM31(v, c, b, a, xy) else K.fftBottomFiveLayersForwardM31(v, c, b, a, xy),
        else => unreachable,
    }
}

// Eight u32 products widen into one 512-bit register. Keep the same
// radix-8 groups, stage order and tower suffix as the four-lane reference.
pub fn radix(comptime inv: bool, v: []F, t: []const F, d: usize, scale: F) void {
    pass(inv, false, false, v, t, d, scale, 0, v.len);
}

// Keep the unnormalised difference up to the multiply. It is below 2p,
// so its product with a canonical twiddle is below 2p². A first fold
// fits in 33 bits. A second fold fits in [0,p+1] before canonicalisation.
inline fn deferred(a: V, b: V, w: V) [2]V {
    const prod = @as(W, (a + p) - b) * @as(W, w);
    const mask31: W = @splat(0x7fffffff);
    const f = (prod & mask31) + (prod >> @splat(31));
    return .{ reduce(a + b), reduce(@intCast((f & mask31) + (f >> @splat(31)))) };
}

fn pass(comptime inv: bool, comptime lazy: bool, comptime duplicate: bool, v: []F, t: []const F, d: usize, scale: F, first: usize, len: usize) void {
    const groups = v.len / (8 * d);
    for (0..len / (8 * d)) |i| {
        const g = if (duplicate) 1 - i else first / (8 * d) + i;
        var offset: usize = 0;
        while (offset < d) : (offset += 8) {
            const base = v[g * 8 * d + offset ..];
            const src = if (duplicate) v[offset..] else base;
            var x: [8]V = undefined;
            inline for (0..8) |k| x[k] = load(src[k * d ..]);
            inline for (0..3) |step| {
                const span = if (inv) 1 << step else 4 >> step;
                const count = 4 / span;
                const start = t.len - 2 * groups * count + g * count;
                inline for (0..4) |j| {
                    const lo = (j / span) * 2 * span + j % span;
                    const hi = lo + span;
                    const w: V = @splat(t[start + j / span].v);
                    const y = if (inv and lazy) deferred(x[lo], x[hi], w) else pair(inv, x[lo], x[hi], w);
                    x[lo] = y[0];
                    x[hi] = y[1];
                }
            }
            inline for (0..8) |k| store(base[k * d ..], if (inv and groups == 1) mul(x[k], @splat(scale.v)) else x[k]);
        }
    }
}

// Large groups span a column. For smaller groups complete each cache
// tile before moving on. Twiddle offsets always refer to the full tower.
pub fn transform(comptime inv: bool, comptime lazy: bool, v: []F, tower: []const F, log: u32, scale: F) void {
    const n = @as(usize, 1) << @intCast(log);
    const t = tower[tower.len - v.len / 2 ..];
    const layers = 3 + log % 3;
    const base = @as(usize, 1) << @intCast(layers);
    var tile = base;
    while (tile * 8 <= 32768 and tile * 8 < n) tile *= 8;
    if (!inv) {
        // Write the upper group first. The lower group is still the source.
        pass(false, false, true, v, t, n / 8, scale, 0, v.len);
        var size = n / 8;
        while (size > tile) : (size /= 8) pass(false, false, false, v, t, size / 8, scale, 0, v.len);
    }
    var start: usize = 0;
    while (start < v.len) : (start += tile) {
        const chunk = v[start..][0..tile];
        if (inv) tail(true, true, chunk, t, layers, start);
        var size = if (inv) base else tile;
        while (size != (if (inv) tile else base)) {
            const d = if (inv) size else size / 8;
            pass(inv, lazy, false, v, t, d, scale, start, tile);
            size = if (inv) size * 8 else d;
        }
        if (!inv) tail(false, true, chunk, t, layers, start);
    }
    if (inv) {
        var d = tile;
        while (d < n) : (d *= 8) pass(true, lazy, false, v, t, d, scale, 0, v.len);
    }
}
