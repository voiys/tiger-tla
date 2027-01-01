//! ID-bearing 20-byte `(FP128, u32 ID)` partitioned binary-carry LSM store (`DiskFpIdStore`).
//!
//! Proven in `proofs/tla/ExternalIdStore.tla`:
//! - Preserves exact monotonic state IDs across hot-table spills and binary-carry merges.
//! - Orders entries strictly by `(fp.hi, fp.lo, id)` and NEVER deduplicates distinct IDs
//!   sharing an equal fingerprint (collision-safe for `--exact-keys` and `--force-zero-fp`).
//! - Uses `chunk_maxs` lower-bound binary search + forward scan across chunk boundaries so
//!   equal-FP runs spanning multiple 4 KiB chunks return every candidate ID.

const std = @import("std");
const assert = std.debug.assert;
const disk_store_format = @import("disk_store_format.zig");
const disk_store_fp_run = @import("disk_store_fp_run.zig");
const disk_store_fp_util = @import("disk_store_fp_util.zig");
const disk_store_io = @import("disk_store_io.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const FileKind = disk_store_format.FileKind;
const StoreError = disk_store_format.StoreError;
const FpBudget = disk_store_fp_util.FpBudget;
const ObsoleteRun = disk_store_fp_run.ObsoleteRun;
const fp_chunk_payload_max = disk_store_format.fp_chunk_payload_max;
const fp_chunk_size = disk_store_format.fp_chunk_size;
const fp_num_partitions = disk_store_format.fp_num_partitions;
const fp_lt = disk_store_fp_util.fp_lt;
const fp_partition = disk_store_fp_util.fp_partition;
const is_wasm = disk_store_format.is_wasm;
const join_path = disk_store_io.join_path;

pub const fp_id_rec_bytes: usize = 20;
pub const fp_id_per_chunk: usize = fp_chunk_payload_max / fp_id_rec_bytes;

comptime {
    assert(fp_id_per_chunk == 204);
    assert(fp_id_per_chunk * fp_id_rec_bytes == fp_chunk_payload_max);
}

pub const FpIdPair = struct {
    fp: value.Fp128,
    id: u32,
};

fn fp_id_run_filename(buf: *[36]u8, part: u8, gen: u64) []const u8 {
    assert(part < fp_num_partitions);
    assert(gen > 0);
    const name = std.fmt.bufPrint(buf, "fpid_p{d:0>2}_g{d:0>8}.tgrd", .{ part, gen }) catch
        unreachable;
    assert(name.len >= 23);
    return name;
}

const FpIdSpec = struct {
    pub const Entry = FpIdPair;
    pub const rec_bytes: usize = fp_id_rec_bytes;
    pub const per_chunk: usize = fp_id_per_chunk;
    pub const file_kind: FileKind = .fp_id_partition;
    pub const track_chunk_maxs: bool = true;
    pub const zero_entry: Entry = .{ .fp = .zero, .id = 0 };

    pub inline fn entry_fp(e: Entry) value.Fp128 {
        return e.fp;
    }

    pub inline fn entry_lt(a: Entry, b: Entry) bool {
        if (!a.fp.eql(b.fp)) return fp_lt(a.fp, b.fp);
        return a.id < b.id;
    }

    pub inline fn entry_eql(a: Entry, b: Entry) bool {
        return a.fp.eql(b.fp) and a.id == b.id;
    }

    pub fn less_ctx(_: void, a: Entry, b: Entry) bool {
        assert(@sizeOf(value.Fp128) == 16);
        assert(rec_bytes == 20);
        return entry_lt(a, b);
    }

    pub fn encode_at(raw: []u8, slot: usize, pair: Entry) void {
        assert(slot < per_chunk);
        assert((slot + 1) * rec_bytes <= raw.len);
        const off = slot * rec_bytes;
        std.mem.writeInt(u64, raw[off..][0..8], pair.fp.lo, .little);
        std.mem.writeInt(u64, raw[off + 8 ..][0..8], pair.fp.hi, .little);
        std.mem.writeInt(u32, raw[off + 16 ..][0..4], pair.id, .little);
    }

    pub fn decode_payload(raw: []const u8, out: []Entry) void {
        assert(raw.len == out.len * rec_bytes);
        assert(out.len <= per_chunk);
        for (out, 0..) |*dst, i| {
            const off = i * rec_bytes;
            dst.* = .{
                .fp = .{
                    .lo = std.mem.readInt(u64, raw[off..][0..8], .little),
                    .hi = std.mem.readInt(u64, raw[off + 8 ..][0..8], .little),
                },
                .id = std.mem.readInt(u32, raw[off + 16 ..][0..4], .little),
            };
        }
    }

    pub const run_filename = fp_id_run_filename;
};

const Engine = disk_store_fp_run.RunEngine(FpIdSpec);

/// First chunk `c` with `chunk_maxs[c] >= fp` (lower bound for collision-safe scanning).
fn bsearch_first_chunk_ge(chunk_maxs: []const value.Fp128, fp: value.Fp128) usize {
    assert(chunk_maxs.len > 0);
    var lo: usize = 0;
    var hi: usize = chunk_maxs.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (fp_lt(chunk_maxs[mid], fp)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    assert(lo <= chunk_maxs.len);
    return lo;
}

/// First pair index `i` in `slice` with `slice[i].fp >= fp`.
fn bsearch_first_pair_ge(slice: []const FpIdPair, fp: value.Fp128) usize {
    assert(slice.len > 0);
    var lo: usize = 0;
    var hi: usize = slice.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (fp_lt(slice[mid].fp, fp)) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    assert(lo <= slice.len);
    return lo;
}

pub const DiskFpIdStore = struct {
    io: std.Io,
    dir_path: []u8,
    budget: FpBudget,
    parts: [fp_num_partitions]Engine.Partition = @splat(.{}),
    next_gen: u64 = 1,
    on_disk_count: u64 = 0,
    spill_count: u64 = 0,
    bloom_bit_mask: u64 = 0,
    cache: []Engine.CacheSlot = &.{},
    cache_mask: usize = 0,
    fd_pool: Engine.FdPool = .{},
    raw_buf: *[fp_chunk_size]u8,

    pub fn init(
        gpa: Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        budget: FpBudget,
    ) StoreError!DiskFpIdStore {
        var st = try Engine.init_storage(gpa, io_opt, dir_path, budget);
        errdefer st.free_on_err(gpa);
        return .{
            .io = st.io,
            .dir_path = st.dir_path,
            .budget = budget,
            .parts = st.parts,
            .bloom_bit_mask = st.bloom_bit_mask,
            .cache = st.cache,
            .cache_mask = st.cache_mask,
            .fd_pool = st.fd_pool,
            .raw_buf = try gpa.create([fp_chunk_size]u8),
        };
    }

    pub fn deinit(self: *DiskFpIdStore, gpa: Allocator) void {
        assert(self.dir_path.len > 0);
        assert(self.cache.len == self.cache_mask + 1);
        Engine.deinit_parts(self.io, gpa, self.dir_path, &self.parts, &self.fd_pool, null);
        gpa.destroy(self.raw_buf);
        gpa.free(self.cache);
        gpa.free(self.dir_path);
        self.* = undefined;
    }

    pub fn set_open_fd_cap(self: *DiskFpIdStore, new_cap: u32) void {
        assert(self.dir_path.len > 0);
        assert(new_cap <= fp_num_partitions * disk_store_format.fp_max_levels);
        self.fd_pool.set_cap(self.io, &self.parts, new_cap);
    }

    fn load_chunk(
        self: *DiskFpIdStore,
        gpa: Allocator,
        part: u8,
        run: *Engine.RunMeta,
        cidx: u32,
    ) StoreError!*const Engine.CacheSlot {
        assert(part < fp_num_partitions);
        assert(run.count > 0);
        const key = (@as(u64, part) << 56) ^ (run.gen *% 0x9E37_79B9_7F4A_7C15) ^ cidx;
        const sl = &self.cache[@intCast(key & self.cache_mask)];
        return Engine.load_chunk_cached(
            self.io,
            gpa,
            self.dir_path,
            &self.parts,
            &self.fd_pool,
            self.raw_buf,
            sl,
            part,
            run,
            cidx,
        );
    }

    fn next_candidate_run(
        self: *DiskFpIdStore,
        p: u8,
        mask: *u16,
        fp: value.Fp128,
    ) ?*Engine.RunMeta {
        assert(p < fp_num_partitions);
        assert(self.dir_path.len > 0);
        const part = &self.parts[p];
        while (mask.* != 0) {
            const lvl: usize = @intCast(15 - @clz(mask.*));
            mask.* &= ~(@as(u16, 1) << @intCast(lvl));
            const run = &part.runs[lvl];
            if (fp_lt(fp, run.min_fp) or fp_lt(run.max_fp, fp)) continue;
            return run;
        }
        return null;
    }

    /// Returns the first stored ID matching `fp` (for FP-only ID-bearing liveness mode).
    pub fn lookup_first_id(
        self: *DiskFpIdStore,
        gpa: Allocator,
        fp: value.Fp128,
    ) StoreError!?u32 {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        if (!Engine.bloom_may_contain(&self.parts, self.on_disk_count, self.bloom_bit_mask, fp)) {
            return null;
        }
        const p = fp_partition(fp);
        var mask = self.parts[p].active_mask;
        while (self.next_candidate_run(p, &mask, fp)) |run| {
            const start_c = bsearch_first_chunk_ge(run.chunk_maxs.items, fp);
            if (start_c >= run.chunk_mins.items.len) continue;
            if (fp_lt(fp, run.chunk_mins.items[start_c])) continue;
            const sl = try self.load_chunk(gpa, p, run, @intCast(start_c));
            const pos = bsearch_first_pair_ge(sl.items[0..sl.count], fp);
            if (pos < sl.count and sl.items[pos].fp.eql(fp)) return sl.items[pos].id;
        }
        return null;
    }

    /// Collects EVERY stored ID matching `fp` across all runs & chunk boundaries (`--exact-keys`).
    pub fn collect_matching_ids(
        self: *DiskFpIdStore,
        gpa: Allocator,
        fp: value.Fp128,
        out: *std.ArrayList(u32),
    ) StoreError!void {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        if (!Engine.bloom_may_contain(&self.parts, self.on_disk_count, self.bloom_bit_mask, fp)) {
            return;
        }
        const p = fp_partition(fp);
        var mask = self.parts[p].active_mask;
        while (self.next_candidate_run(p, &mask, fp)) |run| {
            var ci = bsearch_first_chunk_ge(run.chunk_maxs.items, fp);
            while (ci < run.chunk_mins.items.len) : (ci += 1) {
                if (fp_lt(fp, run.chunk_mins.items[ci])) break;
                const sl = try self.load_chunk(gpa, p, run, @intCast(ci));
                var pos = bsearch_first_pair_ge(sl.items[0..sl.count], fp);
                while (pos < sl.count and sl.items[pos].fp.eql(fp)) : (pos += 1) {
                    try out.append(gpa, sl.items[pos].id);
                }
            }
        }
    }

    pub fn spill_unsorted(
        self: *DiskFpIdStore,
        gpa: Allocator,
        incoming: []const FpIdPair,
    ) StoreError!void {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        if (incoming.len == 0) return;
        var obsolete: std.ArrayList(ObsoleteRun) = .empty;
        defer obsolete.deinit(gpa);
        try Engine.spill_buckets(.{
            .io = self.io,
            .dir_path = self.dir_path,
            .parts = &self.parts,
            .bloom_bit_mask = self.bloom_bit_mask,
            .next_gen = &self.next_gen,
            .on_disk_count = &self.on_disk_count,
            .fd_pool = &self.fd_pool,
            .durable = false,
        }, gpa, incoming, &obsolete);
        Engine.cleanup_obsolete(
            self.io,
            gpa,
            self.dir_path,
            self.cache,
            obsolete.items,
            null,
        );
        self.spill_count += 1;
    }
};

test "disk_store_fp_id: spills, binary-carry merges, >204 multi-chunk collisions, and corruption" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(dir_path);

    const budget = disk_store_fp_util.compute_fp_budget(0, 32);
    var store = try DiskFpIdStore.init(gpa, testing.io, dir_path, budget);
    defer store.deinit(gpa);

    var wave: u32 = 0;
    while (wave < 3) : (wave += 1) {
        var batch: [64]FpIdPair = undefined;
        for (0..batch.len) |k| {
            const id: u32 = wave * 64 + @as(u32, @intCast(k));
            batch[k] = .{
                .fp = .{ .lo = @as(u64, id) *% 0x9E37_79B9_7F4A_7C15 +% 1, .hi = id + 1 },
                .id = id,
            };
        }
        try store.spill_unsorted(gpa, &batch);
    }
    var check_id: u32 = 0;
    while (check_id < 192) : (check_id += 1) {
        const fp: value.Fp128 = .{
            .lo = @as(u64, check_id) *% 0x9E37_79B9_7F4A_7C15 +% 1,
            .hi = check_id + 1,
        };
        try testing.expectEqual(@as(?u32, check_id), try store.lookup_first_id(gpa, fp));
    }

    var col_batch: [260]FpIdPair = undefined;
    for (0..col_batch.len) |k| {
        col_batch[k] = .{ .fp = value.Fp128.zero, .id = 1000 + @as(u32, @intCast(k)) };
    }
    try store.spill_unsorted(gpa, col_batch[0..130]);
    try store.spill_unsorted(gpa, col_batch[130..260]);
    var matched: std.ArrayList(u32) = .empty;
    defer matched.deinit(gpa);
    try store.collect_matching_ids(gpa, value.Fp128.zero, &matched);
    try testing.expectEqual(@as(usize, 260), matched.items.len);
    std.mem.sort(u32, matched.items, {}, std.sort.asc(u32));
    for (0..260) |k| {
        try testing.expectEqual(@as(u32, 1000 + @as(u32, @intCast(k))), matched.items[k]);
    }

    // Exercise bounded open-FD LRU eviction (cap=2) and cap=0 fallback path on DiskFpIdStore.
    store.set_open_fd_cap(2);
    try testing.expect(store.fd_pool.open_count <= 2);
    for (store.cache) |*sl| sl.valid = false;
    var check_lru: u32 = 0;
    while (check_lru < 192) : (check_lru += 1) {
        const fp: value.Fp128 = .{
            .lo = @as(u64, check_lru) *% 0x9E37_79B9_7F4A_7C15 +% 1,
            .hi = check_lru + 1,
        };
        try testing.expectEqual(@as(?u32, check_lru), try store.lookup_first_id(gpa, fp));
        try testing.expect(store.fd_pool.open_count <= 2);
    }
    store.set_open_fd_cap(0);
    try testing.expectEqual(@as(u32, 0), store.fd_pool.open_count);
    for (store.cache) |*sl| sl.valid = false;
    matched.clearRetainingCapacity();
    try store.collect_matching_ids(gpa, value.Fp128.zero, &matched);
    try testing.expectEqual(@as(usize, 260), matched.items.len);
    store.set_open_fd_cap(4);

    const p0 = &store.parts[0];
    const lvl: usize = @intCast(@ctz(p0.active_mask));
    var nb: [36]u8 = undefined;
    const fpath = try join_path(gpa, dir_path, fp_id_run_filename(&nb, 0, p0.runs[lvl].gen));
    defer gpa.free(fpath);
    const orig = try std.Io.Dir.cwd().readFileAlloc(testing.io, fpath, gpa, .limited(4 << 20));
    defer gpa.free(orig);
    orig[disk_store_format.file_header_len + disk_store_format.chunk_header_len + 4] ^= 0x01;
    var f = try std.Io.Dir.cwd().createFile(testing.io, fpath, .{ .truncate = true });
    try f.writePositionalAll(testing.io, orig, 0);
    f.close(testing.io);
    for (store.cache) |*sl| sl.valid = false;
    matched.clearRetainingCapacity();
    try testing.expectError(
        error.CorruptChunk,
        store.collect_matching_ids(gpa, value.Fp128.zero, &matched),
    );
}
