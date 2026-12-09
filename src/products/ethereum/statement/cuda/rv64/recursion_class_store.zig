//! Optional persisted recursion class store (STWO_RV64_CLASS_STORE=<dir>).
//!
//! A fresh resident service (proofless device-geometry setup) loads every
//! stored installed recursion class into the InstalledCache at service start,
//! before the first ticket; STWO_RV64_CLASS_STORE_WRITE=1 persists every
//! class this process built (after each block's registration) plus the FIXED
//! RootCache. Writes stop at STWO_RV64_CLASS_STORE_MAX_GB (default 64) of
//! records in the binary's directory, or below
//! STWO_RV64_CLASS_STORE_MIN_FREE_GB (default 50) free disk.
//!
//! Key-agnostic: a record is filed under the InstalledCache key it was
//! published with, whatever that key hashes. Records live under
//! <dir>/<sha256(driver binary)[0..8] hex>/, so struct layouts written as raw
//! bytes are only ever read back by the identical binary. Each record ends in
//! a SHA-256 of its body.
//!
//! Trust: the store is prover-internal state, like the in-process cache. The
//! verifier authority is rebuilt with Authority.initVerifier, which recomputes
//! the identity from (FIXED root, layout, outputs) and must equal the stored
//! one; the class statics are rebuilt from that authority and checked against
//! the stored image ranges. A worker re-derives the FIXED root from the packed
//! image at warm time and refuses a mismatch (recursion_fixed_roots Warm).
//! Nothing here touches what the receiver checks: a wrong class can only make
//! the independent receiver reject.
const std = @import("std");
const CPU = @import("stwo_riscv_cpu_integration");
const CUDA = @import("stwo_riscv_cuda_integration").rv64.execution;
const Outer = CUDA.runtime.outer_job_factory;
const St = CUDA.jobs.outer_staged;
const Recipe = CPU.rv64_om31_execution_wrap.ClassSetup;
const Setup = @import("native_recursion_recipe.zig");
const RootCache = @import("jobs/recursion_fixed_roots.zig").RootCache;

const Authority = @typeInfo(@FieldType(Outer.PrestageInput, "key")).pointer.child;
const PP = @typeInfo(@typeInfo(@FieldType(Recipe.Parameters, "pp")).optional.child).pointer.child;
const Column = @typeInfo(@FieldType(PP, "columns")).array.child;
const M31 = @typeInfo(@FieldType(Column, "values")).pointer.child;
const Layout = @FieldType(Authority, "layout");
const n_columns = @typeInfo(@FieldType(PP, "columns")).array.len;
const Entry = Outer.NodeClasses.Entry;
const Statement = @FieldType(Entry, "statement");
const Lookup = @typeInfo(@FieldType(Outer.TemplateParts, "lookup")).optional.child;
const Hash8 = [8]u32;

const magic = "RV64CLS1";
const roots_magic = "RV64FXR1";

pub fn dir() ?[]const u8 {
    const v = std.posix.getenv("STWO_RV64_CLASS_STORE") orelse return null;
    return if (v.len == 0) null else v;
}

pub fn writing() bool {
    const v = std.posix.getenv("STWO_RV64_CLASS_STORE_WRITE") orelse return false;
    return std.mem.eql(u8, v, "1");
}

var binary_once = std.once(computeBinary);
var binary_hex: [16]u8 = undefined;
var binary_err: ?anyerror = null;

fn computeBinary() void {
    const a = std.heap.c_allocator;
    const bytes = std.fs.cwd().readFileAlloc(a, "/proc/self/exe", 4 << 30) catch |err| {
        binary_err = err;
        return;
    };
    defer a.free(bytes);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    binary_hex = std.fmt.bytesToHex(digest[0..8].*, .lower);
}

/// <store>/<binary>; created on demand.
fn binaryDir(a: std.mem.Allocator, root: []const u8) ![]u8 {
    binary_once.call();
    if (binary_err) |err| return err;
    const path = try std.fs.path.join(a, &.{ root, &binary_hex });
    errdefer a.free(path);
    try std.fs.cwd().makePath(path);
    return path;
}

const Writer = struct {
    a: std.mem.Allocator,
    list: std.ArrayListUnmanaged(u8) = .empty,
    fn raw(self: *Writer, bytes: []const u8) !void {
        try self.list.appendSlice(self.a, bytes);
    }
    fn int(self: *Writer, comptime T: type, v: T) !void {
        var b: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &b, v, .little);
        try self.raw(&b);
    }
    fn flag(self: *Writer, v: bool) !void {
        try self.int(u8, @intFromBool(v));
    }
    fn slice(self: *Writer, comptime T: type, s: []const T) !void {
        try self.int(u64, s.len);
        try self.raw(std.mem.sliceAsBytes(s));
    }
    fn value(self: *Writer, comptime T: type, v: T) !void {
        try self.raw(std.mem.asBytes(&v));
    }
};

const Reader = struct {
    a: std.mem.Allocator,
    bytes: []const u8,
    at: usize = 0,
    fn raw(self: *Reader, n: usize) ![]const u8 {
        if (n > self.bytes.len - self.at) return error.ClassStoreTruncated;
        defer self.at += n;
        return self.bytes[self.at..][0..n];
    }
    fn int(self: *Reader, comptime T: type) !T {
        return std.mem.readInt(T, (try self.raw(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }
    fn flag(self: *Reader) !bool {
        return switch (try self.int(u8)) {
            0 => false,
            1 => true,
            else => error.ClassStoreCorrupt,
        };
    }
    fn slice(self: *Reader, comptime T: type) ![]T {
        const n = std.math.cast(usize, try self.int(u64)) orelse return error.ClassStoreCorrupt;
        const len = std.math.mul(usize, n, @sizeOf(T)) catch return error.ClassStoreCorrupt;
        const src = try self.raw(len);
        const out = try self.a.alloc(T, n);
        @memcpy(std.mem.sliceAsBytes(out), src);
        return out;
    }
    fn value(self: *Reader, comptime T: type) !T {
        var v: T = undefined;
        @memcpy(std.mem.asBytes(&v), try self.raw(@sizeOf(T)));
        return v;
    }
    fn array(self: *Reader, comptime n: usize) ![n]u8 {
        return (try self.raw(n))[0..n].*;
    }
};

/// Serialize one published cache value. Fails (and the class is skipped) for
/// anything but a packed, owned, retained template.
pub fn encode(a: std.mem.Allocator, key: [32]u8, installed: Setup.Installed, starts: []const u32) ![]u8 {
    const entry = installed.entry;
    const auth = &installed.authority;
    const staged = entry.staged;
    const parts = try Outer.TemplateParts.of(staged);
    const stored = try Outer.NodeClasses.Stored.of(entry);
    const compressed = entry.compressed orelse return error.ClassStoreEntryNotPacked;
    var w = Writer{ .a = a };
    errdefer w.list.deinit(a);
    try w.raw(magic);
    try w.raw(&key);
    try w.slice(u32, starts);
    // Verifier authority (initVerifier inputs) and the stub PP parameters.
    try w.raw(&auth.identity);
    try w.raw(&auth.fixed_root);
    try w.int(u64, auth.pp.n_outputs);
    try w.int(u64, auth.pp.first_permutation_row);
    try w.flag(auth.pp.mixed_arithmetic);
    for (auth.layout.entries) |e| {
        try w.slice(u8, e.id);
        try w.int(u32, e.log_size);
    }
    // Template.
    try w.int(u64, parts.count);
    try w.int(u32, parts.zero_variables);
    try w.int(u32, parts.two_variables);
    try w.slice(u32, parts.seeds);
    try w.slice(St.Run, parts.runs);
    try w.slice(usize, parts.level_ends);
    try w.slice(u32, parts.ends);
    try w.flag(parts.needs_device_ends);
    try w.flag(parts.wide);
    try w.flag(parts.narrow);
    try w.flag(parts.chain);
    try w.int(u32, parts.sample_first_gg);
    try w.flag(parts.reusable);
    try w.int(u64, parts.expected_words);
    try w.raw(&parts.class_key);
    try w.raw(&parts.graph_key);
    try w.int(u32, parts.ordinal);
    try w.value(St.Image, parts.image);
    try w.flag(parts.shared_twiddle_log != null);
    try w.int(u32, parts.shared_twiddle_log orelse 0);
    try w.raw(&parts.fixed_root);
    try w.flag(parts.lookup != null);
    if (parts.lookup) |l| try w.value(Lookup, l);
    try w.flag(parts.device_twiddles);
    // Entry.
    try w.raw(&stored.class_key);
    try w.slice(u32, stored.desc);
    try w.slice(u32, stored.oods_program);
    try w.slice(u32, stored.vars);
    try w.slice([4]u32, stored.constants);
    try w.int(u32, @intCast(stored.shapes.len));
    for (stored.shapes) |shape| try w.slice(u32, shape);
    try w.slice(Hash8, stored.identities);
    try w.slice(Hash8, stored.fixed_roots);
    try w.slice(u32, stored.n_outputs);
    try w.flag(stored.leaf);
    try w.int(u32, stored.tail);
    try w.value(Statement, stored.statement);
    try w.slice(u32, stored.program);
    try w.int(u64, stored.max_encoded_bytes);
    try w.slice(u32, stored.own_shape);
    try w.value(Hash8, stored.authority);
    try w.flag(stored.node_compressed);
    try w.int(u64, stored.pack_ns);
    // Packed class image.
    try w.slice(u32, compressed.words);
    try w.raw(&compressed.key);
    try w.int(u64, compressed.class_words);
    try w.int(u64, compressed.fixed_words);
    try w.int(u32, compressed.channel_count);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(w.list.items, &digest, .{});
    try w.raw(&digest);
    return w.list.toOwnedSlice(a);
}

/// Process-lifetime storage for restored authorities' stub PP and ids.
var store_arena: std.heap.ArenaAllocator = .init(std.heap.c_allocator);
var store_lock: std.Thread.Mutex = .{};
/// Read-only, lazily backed zero pages: stub PP columns get their correct
/// length (logSize) without memory. No restore path reads PP values (the
/// gathered FIXED evaluations live in the packed class image only).
var zero_pages: ?[]align(std.heap.page_size_min) const u8 = null;
const zero_bytes: usize = 1 << 34;

fn zeros(rows: usize) ![]M31 {
    const bytes = std.math.mul(usize, rows, @sizeOf(M31)) catch return error.ClassStoreCorrupt;
    if (bytes > zero_bytes) return error.ClassStoreCorrupt;
    const pages = zero_pages orelse return error.ClassStoreZeroPages;
    const ptr: [*]M31 = @ptrCast(@alignCast(@constCast(pages.ptr)));
    return ptr[0..rows];
}

pub const Restored = struct {
    key: [32]u8,
    installed: Setup.Installed,
    starts: [@import("stwo_riscv_cuda_integration").rv64.execution.jobs.outer_seed_device.max_children]u32 = undefined,
    n_starts: usize,
};

/// Decode and rebuild one record. `scratch` holds transient decode buffers.
pub fn restore(scratch: std.mem.Allocator, bytes: []const u8, shared: *const Outer.Shared, library: *std.DynLib) !Restored {
    if (bytes.len < magic.len + 32) return error.ClassStoreTruncated;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes[0 .. bytes.len - 32], &digest, .{});
    if (!std.mem.eql(u8, &digest, bytes[bytes.len - 32 ..])) return error.ClassStoreDigest;
    var r = Reader{ .a = scratch, .bytes = bytes[0 .. bytes.len - 32] };
    if (!std.mem.eql(u8, &(try r.array(magic.len)), magic)) return error.ClassStoreMagic;
    var out = Restored{ .key = try r.array(32), .installed = undefined, .n_starts = 0 };
    const starts = try r.slice(u32);
    if (starts.len > out.starts.len) return error.ClassStoreCorrupt;
    @memcpy(out.starts[0..starts.len], starts);
    out.n_starts = starts.len;
    const identity = try r.array(32);
    const fixed_root = try r.array(32);
    const n_outputs = try r.int(u64);
    const first_permutation_row = try r.int(u64);
    const mixed = try r.flag();
    // Stub PP: process lifetime (the authority and its parent folds borrow it).
    const pp = blk: {
        store_lock.lock();
        defer store_lock.unlock();
        const ar = store_arena.allocator();
        const pp = try ar.create(PP);
        pp.* = .{ .mixed_arithmetic = mixed, .columns = undefined, .first_permutation_row = @intCast(first_permutation_row), .n_outputs = @intCast(n_outputs) };
        break :blk pp;
    };
    var layout: Layout = undefined;
    var logs: [n_columns]u32 = undefined;
    for (&layout.entries, &logs) |*e, *log| {
        const id = try r.slice(u8);
        log.* = try r.int(u32);
        if (log.* > 30) return error.ClassStoreCorrupt;
        const owned = blk: {
            store_lock.lock();
            defer store_lock.unlock();
            break :blk try store_arena.allocator().dupe(u8, id);
        };
        e.* = .{ .id = owned, .log_size = log.* };
    }
    for (&pp.columns, layout.entries, logs) |*column, e, log| column.* = .{ .id = e.id, .values = try zeros(@as(usize, 1) << @intCast(log)) };
    var authority = try Authority.initVerifier(std.heap.c_allocator, pp, layout, fixed_root);
    errdefer authority.deinit();
    if (!std.mem.eql(u8, &authority.identity, &identity)) return error.ClassStoreIdentityMismatch;
    var parts: Outer.TemplateParts = undefined;
    parts.count = std.math.cast(usize, try r.int(u64)) orelse return error.ClassStoreCorrupt;
    parts.zero_variables = try r.int(u32);
    parts.two_variables = try r.int(u32);
    parts.seeds = try r.slice(u32);
    parts.runs = try r.slice(St.Run);
    parts.level_ends = try r.slice(usize);
    parts.ends = try r.slice(u32);
    parts.needs_device_ends = try r.flag();
    parts.wide = try r.flag();
    parts.narrow = try r.flag();
    parts.chain = try r.flag();
    parts.sample_first_gg = try r.int(u32);
    parts.reusable = try r.flag();
    parts.expected_words = std.math.cast(usize, try r.int(u64)) orelse return error.ClassStoreCorrupt;
    parts.class_key = try r.array(32);
    parts.graph_key = try r.array(32);
    parts.ordinal = try r.int(u32);
    parts.image = try r.value(St.Image);
    const has_shared = try r.flag();
    const shared_log = try r.int(u32);
    parts.shared_twiddle_log = if (has_shared) shared_log else null;
    parts.fixed_root = try r.array(32);
    parts.lookup = if (try r.flag()) try r.value(Lookup) else null;
    parts.device_twiddles = try r.flag();
    var stored: Outer.NodeClasses.Stored = undefined;
    stored.class_key = try r.array(32);
    stored.desc = try r.slice(u32);
    stored.oods_program = try r.slice(u32);
    stored.vars = try r.slice(u32);
    stored.constants = try r.slice([4]u32);
    const n_shapes = try r.int(u32);
    if (n_shapes > out.starts.len) return error.ClassStoreCorrupt;
    const shapes = try scratch.alloc([]const u32, n_shapes);
    for (shapes) |*shape| shape.* = try r.slice(u32);
    stored.shapes = shapes;
    stored.identities = try r.slice(Hash8);
    stored.fixed_roots = try r.slice(Hash8);
    stored.n_outputs = try r.slice(u32);
    stored.leaf = try r.flag();
    stored.tail = try r.int(u32);
    stored.statement = try r.value(Statement);
    stored.program = try r.slice(u32);
    stored.max_encoded_bytes = std.math.cast(usize, try r.int(u64)) orelse return error.ClassStoreCorrupt;
    stored.own_shape = try r.slice(u32);
    stored.authority = try r.value(Hash8);
    stored.node_compressed = try r.flag();
    stored.pack_ns = try r.int(u64);
    const words = try r.slice(u32);
    var compressed = Outer.PackedClass{
        .words = try std.heap.c_allocator.dupe(u32, words),
        .key = try r.array(32),
        .class_words = std.math.cast(usize, try r.int(u64)) orelse return error.ClassStoreCorrupt,
        .fixed_words = std.math.cast(usize, try r.int(u64)) orelse return error.ClassStoreCorrupt,
        .channel_count = try r.int(u32),
    };
    var compressed_owned = true;
    defer if (compressed_owned) compressed.deinit(std.heap.c_allocator);
    if (r.at != r.bytes.len) return error.ClassStoreCorrupt;
    var packed_key: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(compressed.words), &packed_key, .{});
    if (!std.mem.eql(u8, &packed_key, &compressed.key)) return error.ClassStorePackedKey;
    if (!std.mem.eql(u32, &stored.statement.identity, &Outer.Recorder.words8(identity)) or
        !std.mem.eql(u32, &stored.statement.fixed_root, &Outer.Recorder.words8(fixed_root)))
        return error.ClassStoreStatementMismatch;
    const staged = try Outer.restoreTemplate(std.heap.c_allocator, &authority, library, parts);
    var staged_owned = true;
    defer if (staged_owned) staged.deinit();
    const entry = try Outer.NodeClasses.restore(shared, stored, staged, compressed);
    if (entry.staged == staged) {
        staged_owned = false;
        compressed_owned = false;
    }
    out.installed = .{ .entry = entry, .authority = authority, .setup = .{ .pp = pp, .pp_borrowed = true } };
    return out;
}

/// Service start: restore every record of this binary into `cache`.
pub fn load(a: std.mem.Allocator, cache: *Setup.InstalledCache, roots: *RootCache, shared: *const Outer.Shared, library: *std.DynLib) !void {
    const root = dir() orelse return;
    var timer = try std.time.Timer.start();
    const path = try binaryDir(a, root);
    defer a.free(path);
    if (zero_pages == null) zero_pages = try std.posix.mmap(null, zero_bytes, std.posix.PROT.READ, .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true }, -1, 0);
    loadRoots(a, path, roots) catch |err| std.debug.print("GPU_CLASS_STORE roots_error={s}\n", .{@errorName(err)});
    var names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (names.items) |n| a.free(n);
        names.deinit(a);
    }
    {
        var d = try std.fs.cwd().openDir(path, .{ .iterate = true });
        defer d.close();
        var it = d.iterate();
        while (try it.next()) |item| {
            if (item.kind != .file or !std.mem.endsWith(u8, item.name, ".rec")) continue;
            try names.append(a, try std.fs.path.join(a, &.{ path, item.name }));
        }
    }
    const Job = struct {
        names: []const []u8,
        next: std.atomic.Value(usize) = .init(0),
        cache: *Setup.InstalledCache,
        shared: *const Outer.Shared,
        library: *std.DynLib,
        restored: std.atomic.Value(usize) = .init(0),
        failed: std.atomic.Value(usize) = .init(0),
        duplicate: std.atomic.Value(usize) = .init(0),
        bytes: std.atomic.Value(u64) = .init(0),
        fn run(self: *@This()) void {
            while (true) {
                const i = self.next.fetchAdd(1, .monotonic);
                if (i >= self.names.len) return;
                self.one(self.names[i]) catch |err| {
                    _ = self.failed.fetchAdd(1, .monotonic);
                    std.debug.print("GPU_CLASS_STORE skip file={s} error={s}\n", .{ std.fs.path.basename(self.names[i]), @errorName(err) });
                };
            }
        }
        fn one(self: *@This(), name: []const u8) !void {
            var arena = std.heap.ArenaAllocator.init(std.heap.c_allocator);
            defer arena.deinit();
            const bytes = try std.fs.cwd().readFileAlloc(arena.allocator(), name, 1 << 34);
            _ = self.bytes.fetchAdd(bytes.len, .monotonic);
            const got = try restore(arena.allocator(), bytes, self.shared, self.library);
            if (try self.cache.insertLoaded(got.key, got.installed, got.starts[0..got.n_starts]))
                _ = self.restored.fetchAdd(1, .monotonic)
            else
                _ = self.duplicate.fetchAdd(1, .monotonic);
        }
    };
    var job = Job{ .names = names.items, .cache = cache, .shared = shared, .library = library };
    const threads = @min(names.items.len, @max(1, @min(16, std.Thread.getCpuCount() catch 1)));
    var pool: [16]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (pool[0..spawned]) |t| t.join();
    for (0..threads) |_| {
        pool[spawned] = std.Thread.spawn(.{ .stack_size = 16 << 20 }, Job.run, .{&job}) catch break;
        spawned += 1;
    }
    if (spawned == 0) job.run();
    for (pool[0..spawned]) |t| t.join();
    spawned = 0;
    std.debug.print("GPU_CLASS_STORE load dir={s} files={d} restored={d} duplicate={d} failed={d} bytes={d} threads={d} roots={d} load_ns={d}\n", .{ path, names.items.len, job.restored.load(.monotonic), job.duplicate.load(.monotonic), job.failed.load(.monotonic), job.bytes.load(.monotonic), threads, rootCount(roots), timer.read() });
}

/// After a block's registration: persist every class this process built and
/// has not stored yet, then the RootCache.
pub fn save(a: std.mem.Allocator, cache: *Setup.InstalledCache, roots: *const RootCache) !void {
    const root = dir() orelse return;
    if (!writing()) return;
    var timer = try std.time.Timer.start();
    const path = try binaryDir(a, root);
    defer a.free(path);
    const pending = try cache.unsaved(a);
    defer a.free(pending);
    var written: usize = 0;
    var bytes: u64 = 0;
    var skipped: usize = 0;
    const floor = minFreeBytes();
    const cap = maxStoreBytes();
    var stored = try storedBytes(path);
    for (pending) |item| {
        if (freeBytes(path)) |free| if (free < floor) {
            std.debug.print("GPU_CLASS_STORE save_stopped free_bytes={d} floor_bytes={d}\n", .{ free, floor });
            break;
        };
        const record = encode(a, item.key, item.value, item.starts[0..item.n_starts]) catch |err| {
            skipped += 1;
            std.debug.print("GPU_CLASS_STORE save_skip key={s} error={s}\n", .{ std.fmt.bytesToHex(item.key[0..8], .lower), @errorName(err) });
            continue;
        };
        defer a.free(record);
        if (stored + record.len > cap) {
            std.debug.print("GPU_CLASS_STORE save_stopped stored_bytes={d} cap_bytes={d}\n", .{ stored, cap });
            break;
        }
        var name_buf: [80]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "{s}.rec", .{std.fmt.bytesToHex(item.key, .lower)});
        try writeAtomic(a, path, name, record);
        cache.markPersisted(item.key);
        written += 1;
        bytes += record.len;
        stored += record.len;
    }
    try saveRoots(a, path, roots);
    if (written != 0) std.debug.print("GPU_CLASS_STORE save written={d} skipped={d} bytes={d} roots={d} save_ns={d}\n", .{ written, skipped, bytes, rootCount(roots), timer.read() });
}

/// Bound on the records of one binary (STWO_RV64_CLASS_STORE_MAX_GB, default 64).
fn maxStoreBytes() u64 {
    const v = std.posix.getenv("STWO_RV64_CLASS_STORE_MAX_GB") orelse return 64 << 30;
    return (std.fmt.parseInt(u64, v, 10) catch 64) << 30;
}

/// Bytes of the `.rec` records already in `path`.
fn storedBytes(path: []const u8) !u64 {
    var d = try std.fs.cwd().openDir(path, .{ .iterate = true });
    defer d.close();
    var total: u64 = 0;
    var it = d.iterate();
    while (try it.next()) |item| {
        if (item.kind != .file or !std.mem.endsWith(u8, item.name, ".rec")) continue;
        const stat = d.statFile(item.name) catch continue;
        total += stat.size;
    }
    return total;
}

/// Never fill a shared disk: stop saving below this many free bytes
/// (STWO_RV64_CLASS_STORE_MIN_FREE_GB, default 50).
fn minFreeBytes() u64 {
    const v = std.posix.getenv("STWO_RV64_CLASS_STORE_MIN_FREE_GB") orelse return 50 << 30;
    return (std.fmt.parseInt(u64, v, 10) catch 50) << 30;
}

const Statvfs = extern struct { bsize: c_ulong, frsize: c_ulong, blocks: c_ulong, bfree: c_ulong, bavail: c_ulong, files: c_ulong, ffree: c_ulong, favail: c_ulong, fsid: c_ulong, flag: c_ulong, namemax: c_ulong, spare: [6]c_int };
extern "c" fn statvfs(path: [*:0]const u8, buf: *Statvfs) c_int;

fn freeBytes(path: []const u8) ?u64 {
    var buf: [std.fs.max_path_bytes:0]u8 = undefined;
    if (path.len >= buf.len) return null;
    @memcpy(buf[0..path.len], path);
    buf[path.len] = 0;
    var st: Statvfs = undefined;
    if (statvfs(&buf, &st) != 0) return null;
    return @as(u64, st.bavail) * @as(u64, st.frsize);
}

fn writeAtomic(a: std.mem.Allocator, path: []const u8, name: []const u8, data: []const u8) !void {
    var d = try std.fs.cwd().openDir(path, .{});
    defer d.close();
    const tmp = try std.fmt.allocPrint(a, ".{s}.{d}.tmp", .{ name, std.os.linux.getpid() });
    defer a.free(tmp);
    errdefer d.deleteFile(tmp) catch {};
    try d.writeFile(.{ .sub_path = tmp, .data = data });
    try d.rename(tmp, name);
}

fn rootCount(roots: *const RootCache) usize {
    var n: usize = 0;
    for (roots.slots) |slot| n += @intFromBool(slot != null);
    return n;
}

// RootCache file: magic, then for each of the direct-mapped slots
// (present, key, root) and each class-history slot (present, class).
fn saveRoots(a: std.mem.Allocator, path: []const u8, roots: *const RootCache) !void {
    var w = Writer{ .a = a };
    defer w.list.deinit(a);
    try w.raw(roots_magic);
    try w.int(u32, roots.slots.len);
    for (roots.slots) |slot| {
        try w.flag(slot != null);
        if (slot) |s| {
            try w.raw(&s.key);
            try w.raw(&s.root);
        }
    }
    for (roots.seen_classes) |class| {
        try w.flag(class != null);
        if (class) |c| try w.raw(&c);
    }
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(w.list.items, &digest, .{});
    try w.raw(&digest);
    try writeAtomic(a, path, "fixed-roots.bin", w.list.items);
}

fn loadRoots(a: std.mem.Allocator, path: []const u8, roots: *RootCache) !void {
    const name = try std.fs.path.join(a, &.{ path, "fixed-roots.bin" });
    defer a.free(name);
    const bytes = std.fs.cwd().readFileAlloc(a, name, 1 << 24) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer a.free(bytes);
    if (bytes.len < 32) return error.ClassStoreTruncated;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes[0 .. bytes.len - 32], &digest, .{});
    if (!std.mem.eql(u8, &digest, bytes[bytes.len - 32 ..])) return error.ClassStoreDigest;
    var r = Reader{ .a = a, .bytes = bytes[0 .. bytes.len - 32] };
    if (!std.mem.eql(u8, &(try r.array(roots_magic.len)), roots_magic)) return error.ClassStoreMagic;
    if (try r.int(u32) != roots.slots.len) return error.ClassStoreCorrupt;
    var next: RootCache = .{};
    for (&next.slots) |*slot| slot.* = if (try r.flag()) .{ .key = try r.array(32), .root = try r.array(32) } else null;
    for (&next.seen_classes) |*class| class.* = if (try r.flag()) try r.array(32) else null;
    if (r.at != r.bytes.len) return error.ClassStoreCorrupt;
    roots.slots = next.slots;
    roots.seen_classes = next.seen_classes;
}
