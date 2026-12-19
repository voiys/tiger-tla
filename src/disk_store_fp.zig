const std = @import("std");
const assert = std.debug.assert;
const disk_store_format = @import("disk_store_format.zig");
const disk_store_fp_run = @import("disk_store_fp_run.zig");
const disk_store_fp_util = @import("disk_store_fp_util.zig");
const disk_store_io = @import("disk_store_io.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const Cursor = disk_store_format.Cursor;
const StoreError = disk_store_format.StoreError;
const fp_manifest_version = disk_store_format.fp_manifest_version;
const fp_max_levels = disk_store_format.fp_max_levels;
const fp_num_partitions = disk_store_format.fp_num_partitions;
const fp_per_chunk = disk_store_format.fp_per_chunk;
const invalid_chunk_idx = disk_store_format.invalid_chunk_idx;
const is_wasm = disk_store_format.is_wasm;
const put_u32 = disk_store_format.put_u32;
const put_u64 = disk_store_format.put_u64;
const put_u8 = disk_store_format.put_u8;
const BatchQuery = disk_store_fp_run.BatchQuery;
const FpCacheSlot = disk_store_fp_run.FpCacheSlot;
const FpPartition = disk_store_fp_run.FpPartition;
const FpRunMeta = disk_store_fp_run.FpRunMeta;
const FpRunReader = disk_store_fp_run.FpRunReader;
const FpRunWriter = disk_store_fp_run.FpRunWriter;
const LookupScratch = disk_store_fp_run.LookupScratch;
const ObsoleteRun = disk_store_fp_run.ObsoleteRun;
const batch_query_lt = disk_store_fp_run.batch_query_lt;
const kway_merge_runs = disk_store_fp_run.kway_merge_runs;
const FpBudget = disk_store_fp_util.FpBudget;
const bloom_set = disk_store_fp_util.bloom_set;
const bloom_test = disk_store_fp_util.bloom_test;
const bsearch_chunk_min = disk_store_fp_util.bsearch_chunk_min;
const bsearch_fp_slice = disk_store_fp_util.bsearch_fp_slice;
const fp_less_ctx = disk_store_fp_util.fp_less_ctx;
const fp_lt = disk_store_fp_util.fp_lt;
const fp_partition = disk_store_fp_util.fp_partition;
const fp_run_filename = disk_store_fp_util.fp_run_filename;
const open_verified_file = disk_store_fp_util.open_verified_file;
const read_verified_fp_chunk = disk_store_fp_util.read_verified_fp_chunk;
const run_chunk_count = disk_store_fp_util.run_chunk_count;
const stream_copy_atomic = disk_store_fp_util.stream_copy_atomic;
const join_path = disk_store_io.join_path;
const read_verified_file = disk_store_io.read_verified_file;
const write_atomic_file = disk_store_io.write_atomic_file;

/// Partitioned (64-bucket) binary-carry LSM disk fingerprint store using checksummed 64 KiB
/// `TGRD0001` chunks, fixed-RAM per-partition Bloom filters, and bounded verified chunk cache.
pub const DiskFpStore = struct {
    io: std.Io,
    dir_path: []u8,
    budget: FpBudget,
    parts: [fp_num_partitions]FpPartition = @splat(.{}),
    next_gen: u64 = 1,
    on_disk_count: u64 = 0,
    spill_count: u64 = 0,
    bloom_bit_mask: u64 = 0,
    cache: []FpCacheSlot = &.{},
    cache_mask: usize = 0,
    pinned_gens: std.AutoHashMapUnmanaged(u64, u8) = .empty,
    scratch: LookupScratch,

    pub fn init(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        budget: FpBudget,
    ) StoreError!DiskFpStore {
        assert(dir_path.len > 0);
        assert(std.math.isPowerOfTwo(budget.bloom_words_per_part));
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        mem_util.ensure_dir_path(io, dir_path) catch return error.IoError;
        const owned_dir = try gpa.dupe(u8, dir_path);
        errdefer gpa.free(owned_dir);
        const cache = try gpa.alloc(FpCacheSlot, budget.cache_slots);
        errdefer gpa.free(cache);
        for (cache) |*sl| sl.valid = false;
        var scratch = try LookupScratch.init(gpa);
        errdefer scratch.deinit(gpa);
        var store: DiskFpStore = .{
            .io = io,
            .dir_path = owned_dir,
            .budget = budget,
            .bloom_bit_mask = @as(u64, budget.bloom_words_per_part) * 64 - 1,
            .cache = cache,
            .cache_mask = budget.cache_slots - 1,
            .scratch = scratch,
        };
        var alloc_i: usize = 0;
        errdefer for (store.parts[0..alloc_i]) |*p| gpa.free(p.bloom);
        while (alloc_i < fp_num_partitions) : (alloc_i += 1) {
            const b = try gpa.alloc(u64, budget.bloom_words_per_part);
            @memset(b, 0);
            store.parts[alloc_i].bloom = b;
        }
        return store;
    }

    pub fn deinit(self: *DiskFpStore, gpa: std.mem.Allocator) void {
        assert(self.dir_path.len > 0);
        assert(self.cache.len == self.cache_mask + 1);
        if (comptime !is_wasm) {
            self.delete_file_name(gpa, "fp_manifest.tgrd");
            for (&self.parts, 0..) |*p, pi| {
                for (&p.runs) |*r| {
                    if (r.count > 0 and !self.pinned_gens.contains(r.gen)) {
                        var nb: [32]u8 = undefined;
                        self.delete_file_name(gpa, fp_run_filename(&nb, @intCast(pi), r.gen));
                    }
                    r.deinit(gpa);
                }
                if (p.bloom.len > 0) gpa.free(p.bloom);
            }
        }
        self.pinned_gens.deinit(gpa);
        self.scratch.deinit(gpa);
        gpa.free(self.cache);
        gpa.free(self.dir_path);
        self.* = undefined;
    }

    fn delete_file_name(self: *const DiskFpStore, gpa: std.mem.Allocator, name: []const u8) void {
        assert(name.len > 0);
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return;
        const full = join_path(gpa, self.dir_path, name) catch return;
        defer gpa.free(full);
        std.Io.Dir.cwd().deleteFile(self.io, full) catch {};
    }

    pub fn clear_cache(self: *DiskFpStore) void {
        assert(self.cache.len == self.cache_mask + 1);
        assert(self.cache.len > 0);
        for (self.cache) |*sl| sl.valid = false;
    }

    pub fn bloom_may_contain(self: *const DiskFpStore, fp: value.Fp128) bool {
        assert(self.bloom_bit_mask > 0);
        if (self.on_disk_count == 0) return false;
        const p = fp_partition(fp);
        if (self.parts[p].active_mask == 0) return false;
        return bloom_test(self.parts[p].bloom, fp, self.bloom_bit_mask);
    }

    fn cache_index(self: *const DiskFpStore, part: u8, gen: u64, cidx: u32) usize {
        assert(self.cache.len == self.cache_mask + 1);
        assert(part < fp_num_partitions);
        const key = (@as(u64, part) << 56) ^ (gen *% 0x9E37_79B9_7F4A_7C15) ^ cidx;
        return @intCast(key & self.cache_mask);
    }

    fn load_chunk_cached(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        part: u8,
        run: *const FpRunMeta,
        cidx: u32,
    ) StoreError!*const FpCacheSlot {
        assert(part < fp_num_partitions);
        assert(run.count > 0);
        const si = self.cache_index(part, run.gen, cidx);
        const sl = &self.cache[si];
        if (sl.valid and sl.part == part and sl.gen == run.gen and sl.chunk_idx == cidx) {
            return sl;
        }
        var nb: [32]u8 = undefined;
        const full = try join_path(gpa, self.dir_path, fp_run_filename(&nb, part, run.gen));
        defer gpa.free(full);
        var file = try open_verified_file(self.io, full, .fp_partition);
        defer file.close(self.io);
        const n_chunks = run.num_chunks();
        const expect_n = run_chunk_count(run.count, cidx, n_chunks);
        sl.valid = false;
        try read_verified_fp_chunk(
            self.io,
            file,
            cidx,
            n_chunks,
            expect_n,
            self.scratch.raw,
            &sl.fps,
        );
        sl.part = part;
        sl.gen = run.gen;
        sl.chunk_idx = cidx;
        sl.count = expect_n;
        sl.valid = true;
        return sl;
    }

    /// Single-key lookup with Bloom + range + chunk-index pruning and verified chunk cache.
    pub fn contains(self: *DiskFpStore, gpa: std.mem.Allocator, fp: value.Fp128) StoreError!bool {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        if (!self.bloom_may_contain(fp)) return false;
        const p = fp_partition(fp);
        const part = &self.parts[p];
        var mask = part.active_mask;
        assert(mask != 0);
        while (mask != 0) {
            const lvl: usize = @intCast(@ctz(mask));
            mask &= mask - 1;
            const run = &part.runs[lvl];
            if (fp_lt(fp, run.min_fp) or fp_lt(run.max_fp, fp)) continue;
            const cidx = bsearch_chunk_min(run.chunk_mins.items, fp);
            const sl = try self.load_chunk_cached(gpa, p, run, cidx);
            if (bsearch_fp_slice(sl.fps[0..sl.count], fp)) return true;
        }
        return false;
    }

    /// Read-only thread-safe batch probe for one partition (`sorted_queries` sorted by `fp_lt`).
    pub fn lookup_partition_queries(
        self: *const DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        sorted_queries: []const BatchQuery,
        hits: []bool,
        scratch: *LookupScratch,
    ) StoreError!void {
        assert(part_id < fp_num_partitions);
        if (comptime is_wasm) return error.Unsupported;
        if (sorted_queries.len == 0) return;
        const part = &self.parts[part_id];
        var mask = part.active_mask;
        if (mask == 0) return;
        const q_min = sorted_queries[0].fp;
        const q_max = sorted_queries[sorted_queries.len - 1].fp;
        assert(!fp_lt(q_max, q_min));
        while (mask != 0) {
            const lvl: usize = @intCast(@ctz(mask));
            mask &= mask - 1;
            const run = &part.runs[lvl];
            if (fp_lt(q_max, run.min_fp) or fp_lt(run.max_fp, q_min)) continue;
            try self.probe_run_sorted(gpa, part_id, run, sorted_queries, hits, scratch);
        }
    }

    fn probe_run_sorted(
        self: *const DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        run: *const FpRunMeta,
        sorted_queries: []const BatchQuery,
        hits: []bool,
        scratch: *LookupScratch,
    ) StoreError!void {
        assert(run.count > 0);
        assert(sorted_queries.len > 0);
        var nb: [32]u8 = undefined;
        const full = try join_path(gpa, self.dir_path, fp_run_filename(&nb, part_id, run.gen));
        defer gpa.free(full);
        var file = try open_verified_file(self.io, full, .fp_partition);
        defer file.close(self.io);
        const n_chunks = run.num_chunks();
        var loaded_chunk: u32 = invalid_chunk_idx;
        var loaded_cnt: u16 = 0;
        for (sorted_queries) |q| {
            assert(q.out_idx < hits.len);
            if (hits[q.out_idx]) continue;
            if (fp_lt(q.fp, run.min_fp)) continue;
            if (fp_lt(run.max_fp, q.fp)) break;
            const cidx = bsearch_chunk_min(run.chunk_mins.items, q.fp);
            if (cidx != loaded_chunk) {
                loaded_cnt = run_chunk_count(run.count, cidx, n_chunks);
                try read_verified_fp_chunk(
                    self.io,
                    file,
                    cidx,
                    n_chunks,
                    loaded_cnt,
                    scratch.raw,
                    scratch.fps,
                );
                loaded_chunk = cidx;
            }
            if (bsearch_fp_slice(scratch.fps[0..loaded_cnt], q.fp)) hits[q.out_idx] = true;
        }
    }

    /// Single-threaded batched lookup across all partitions (sorts queries iteratively).
    pub fn lookup_batch(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        queries: []BatchQuery,
        hits: []bool,
    ) StoreError!void {
        assert(hits.len >= queries.len);
        if (comptime is_wasm) return error.Unsupported;
        if (queries.len == 0 or self.on_disk_count == 0) return;
        std.sort.heap(BatchQuery, queries, {}, batch_query_lt);
        var i: usize = 0;
        while (i < queries.len) {
            const p = fp_partition(queries[i].fp);
            var end = i + 1;
            while (end < queries.len and fp_partition(queries[end].fp) == p) : (end += 1) {}
            try self.lookup_partition_queries(gpa, p, queries[i..end], hits, &self.scratch);
            i = end;
        }
        assert(i == queries.len);
    }

    /// Radix-partitions, sorts, and streaming-merge-compacts `incoming` into checksummed runs.
    pub fn spill_unsorted(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        incoming: []const value.Fp128,
    ) StoreError!void {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        if (incoming.len == 0) return;
        var counts: [fp_num_partitions]u32 = @splat(0);
        for (incoming) |fp| counts[fp_partition(fp)] += 1;
        var starts: [fp_num_partitions + 1]usize = undefined;
        starts[0] = 0;
        for (0..fp_num_partitions) |p| starts[p + 1] = starts[p] + counts[p];
        assert(starts[fp_num_partitions] == incoming.len);
        const bucketed = try gpa.alloc(value.Fp128, incoming.len);
        defer gpa.free(bucketed);
        var cursors: [fp_num_partitions]usize = starts[0..fp_num_partitions].*;
        for (incoming) |fp| {
            const p = fp_partition(fp);
            bucketed[cursors[p]] = fp;
            cursors[p] += 1;
        }
        var obsolete: std.ArrayList(ObsoleteRun) = .empty;
        defer obsolete.deinit(gpa);
        for (0..fp_num_partitions) |p| {
            const slice = bucketed[starts[p]..starts[p + 1]];
            if (slice.len == 0) continue;
            std.sort.heap(value.Fp128, slice, {}, fp_less_ctx);
            try self.merge_partition(gpa, @intCast(p), slice, &obsolete);
        }
        try self.write_manifest_file(gpa, self.dir_path, "fp_manifest.tgrd");
        self.cleanup_obsolete(gpa, obsolete.items);
        self.spill_count += 1;
    }

    fn merge_partition(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        sorted_in: []const value.Fp128,
        obsolete: *std.ArrayList(ObsoleteRun),
    ) StoreError!void {
        assert(part_id < fp_num_partitions);
        assert(sorted_in.len > 0);
        const part = &self.parts[part_id];
        for (sorted_in) |fp| bloom_set(part.bloom, fp, self.bloom_bit_mask);
        var target: usize = 0;
        while (target + 1 < fp_max_levels and
            (part.active_mask & (@as(u16, 1) << @intCast(target))) != 0) : (target += 1)
        {}
        const merge_limit: usize = if ((part.active_mask & (@as(u16, 1) << @intCast(target))) != 0)
            target + 1
        else
            target;
        var readers: [fp_max_levels]FpRunReader = undefined;
        var reader_count: usize = 0;
        defer for (readers[0..reader_count]) |*rd| rd.deinit(gpa);
        var merged_levels: [fp_max_levels]u8 = undefined;
        for (0..merge_limit) |lvl| {
            if ((part.active_mask & (@as(u16, 1) << @intCast(lvl))) == 0) continue;
            readers[reader_count] = try FpRunReader.init(
                gpa,
                self.io,
                self.dir_path,
                part_id,
                part.runs[lvl].gen,
            );
            merged_levels[reader_count] = @intCast(lvl);
            reader_count += 1;
        }
        const new_gen = self.next_gen;
        self.next_gen += 1;
        var writer = try FpRunWriter.init(gpa, self.io, self.dir_path, part_id, new_gen);
        defer writer.deinit(gpa);
        try kway_merge_runs(gpa, sorted_in, readers[0..reader_count], &writer);
        const new_meta = try writer.finish(new_gen);
        for (merged_levels[0..reader_count]) |lvl| {
            const old = &part.runs[lvl];
            try obsolete.append(gpa, .{ .part = part_id, .gen = old.gen });
            part.count -= old.count;
            self.on_disk_count -= old.count;
            part.active_mask &= ~(@as(u16, 1) << @intCast(lvl));
            old.deinit(gpa);
        }
        assert(part.runs[target].count == 0);
        part.runs[target] = new_meta;
        part.active_mask |= @as(u16, 1) << @intCast(target);
        part.count += new_meta.count;
        self.on_disk_count += new_meta.count;
    }

    fn cleanup_obsolete(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        obsolete: []const ObsoleteRun,
    ) void {
        assert(self.cache.len == self.cache_mask + 1);
        assert(self.dir_path.len > 0);
        for (obsolete) |ob| {
            for (self.cache) |*sl| {
                if (sl.valid and sl.part == ob.part and sl.gen == ob.gen) sl.valid = false;
            }
            if (!self.pinned_gens.contains(ob.gen)) {
                var nb: [32]u8 = undefined;
                self.delete_file_name(gpa, fp_run_filename(&nb, ob.part, ob.gen));
            }
        }
    }

    fn write_manifest_file(
        self: *const DiskFpStore,
        gpa: std.mem.Allocator,
        dir_path: []const u8,
        file_name: []const u8,
    ) StoreError!void {
        assert(dir_path.len > 0);
        assert(file_name.len > 0);
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        var run_count: u32 = 0;
        for (self.parts) |p| run_count += @popCount(p.active_mask);
        try put_u32(gpa, &out, fp_manifest_version);
        try put_u32(gpa, &out, fp_num_partitions);
        try put_u32(gpa, &out, fp_max_levels);
        try put_u64(gpa, &out, self.next_gen);
        try put_u64(gpa, &out, self.on_disk_count);
        try put_u32(gpa, &out, run_count);
        for (self.parts, 0..) |p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const r = p.runs[lvl];
                try put_u8(gpa, &out, @intCast(pi));
                try put_u8(gpa, &out, @intCast(lvl));
                try put_u64(gpa, &out, r.gen);
                try put_u64(gpa, &out, r.count);
                try put_u64(gpa, &out, r.min_fp.lo);
                try put_u64(gpa, &out, r.min_fp.hi);
                try put_u64(gpa, &out, r.max_fp.lo);
                try put_u64(gpa, &out, r.max_fp.hi);
            }
        }
        try write_atomic_file(gpa, self.io, dir_path, file_name, .fp_manifest, out.items);
    }

    /// Saves atomic `ckpt_fp_manifest.tgrd` and pins or copies active run files into `ckpt_dir`.
    pub fn save_checkpoint(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        ckpt_dir: []const u8,
    ) StoreError!void {
        assert(ckpt_dir.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const same_dir = std.mem.eql(u8, ckpt_dir, self.dir_path);
        if (same_dir) {
            try self.repin_active_runs(gpa);
        } else {
            for (self.parts, 0..) |p, pi| {
                var mask = p.active_mask;
                while (mask != 0) {
                    const lvl: usize = @intCast(@ctz(mask));
                    mask &= mask - 1;
                    var nb: [32]u8 = undefined;
                    const fname = fp_run_filename(&nb, @intCast(pi), p.runs[lvl].gen);
                    try stream_copy_atomic(
                        gpa,
                        self.io,
                        self.dir_path,
                        ckpt_dir,
                        fname,
                        self.scratch.raw,
                    );
                }
            }
        }
        try self.write_manifest_file(gpa, ckpt_dir, "ckpt_fp_manifest.tgrd");
    }

    fn repin_active_runs(self: *DiskFpStore, gpa: std.mem.Allocator) StoreError!void {
        assert(self.dir_path.len > 0);
        var next_pins: std.AutoHashMapUnmanaged(u64, u8) = .empty;
        errdefer next_pins.deinit(gpa);
        for (self.parts, 0..) |p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                try next_pins.put(gpa, p.runs[lvl].gen, @intCast(pi));
            }
        }
        var old_it = self.pinned_gens.iterator();
        while (old_it.next()) |ent| {
            const old_gen = ent.key_ptr.*;
            if (next_pins.contains(old_gen)) continue;
            var nb: [32]u8 = undefined;
            self.delete_file_name(gpa, fp_run_filename(&nb, ent.value_ptr.*, old_gen));
        }
        self.pinned_gens.deinit(gpa);
        self.pinned_gens = next_pins;
        assert(self.pinned_gens.count() <= fp_num_partitions * fp_max_levels);
    }

    /// Loads & checksum-verifies manifest + every chunk of every referenced partition run file.
    pub fn open_from_manifest(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        manifest_dir: []const u8,
        manifest_name: []const u8,
        work_dir: []const u8,
        budget: FpBudget,
        pin_loaded: bool,
    ) StoreError!DiskFpStore {
        assert(manifest_dir.len > 0);
        assert(manifest_name.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        const payload = try read_verified_file(gpa, io, manifest_dir, manifest_name, .fp_manifest);
        defer gpa.free(payload);
        var cur: Cursor = .{ .data = payload };
        const ver = try cur.read_u32();
        const n_parts = try cur.read_u32();
        const n_lvls = try cur.read_u32();
        if (ver != fp_manifest_version or n_parts != fp_num_partitions or n_lvls != fp_max_levels) {
            return error.CorruptData;
        }
        const next_gen = try cur.read_u64();
        const want_total = try cur.read_u64();
        const run_count = try cur.read_u32();
        if (run_count > fp_num_partitions * fp_max_levels) return error.CorruptData;
        var store = try DiskFpStore.init(gpa, io, work_dir, budget);
        errdefer store.deinit(gpa);
        store.next_gen = @max(next_gen, 1);
        const same_dir = std.mem.eql(u8, manifest_dir, work_dir);
        try store.load_manifest_runs(gpa, &cur, run_count, manifest_dir, same_dir, pin_loaded);
        if (cur.pos != payload.len or store.on_disk_count != want_total) return error.CorruptData;
        return store;
    }

    fn load_manifest_runs(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        cur: *Cursor,
        run_count: u32,
        manifest_dir: []const u8,
        same_dir: bool,
        pin_loaded: bool,
    ) StoreError!void {
        assert(run_count <= fp_num_partitions * fp_max_levels);
        var i: u32 = 0;
        while (i < run_count) : (i += 1) {
            const p = try cur.read_u8();
            const lvl = try cur.read_u8();
            const gen = try cur.read_u64();
            const cnt = try cur.read_u64();
            const min_fp: value.Fp128 = .{ .lo = try cur.read_u64(), .hi = try cur.read_u64() };
            const max_fp: value.Fp128 = .{ .lo = try cur.read_u64(), .hi = try cur.read_u64() };
            if (p >= fp_num_partitions or lvl >= fp_max_levels or gen == 0 or cnt == 0) {
                return error.CorruptData;
            }
            if ((self.parts[p].active_mask & (@as(u16, 1) << @intCast(lvl))) != 0) {
                return error.CorruptData;
            }
            if (!same_dir) {
                var nb: [32]u8 = undefined;
                const fname = fp_run_filename(&nb, p, gen);
                try stream_copy_atomic(
                    gpa,
                    self.io,
                    manifest_dir,
                    self.dir_path,
                    fname,
                    self.scratch.raw,
                );
            }
            const meta = try self.verify_and_index_run(gpa, p, gen, cnt, min_fp, max_fp);
            self.parts[p].runs[lvl] = meta;
            self.parts[p].active_mask |= @as(u16, 1) << @intCast(lvl);
            self.parts[p].count += cnt;
            self.on_disk_count += cnt;
            if (gen >= self.next_gen) self.next_gen = gen + 1;
            if (pin_loaded) try self.pinned_gens.put(gpa, gen, p);
        }
        assert(i == run_count);
    }

    fn verify_and_index_run(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        gen: u64,
        want_count: u64,
        want_min: value.Fp128,
        want_max: value.Fp128,
    ) StoreError!FpRunMeta {
        assert(part_id < fp_num_partitions);
        assert(want_count > 0);
        var rd = try FpRunReader.init(gpa, self.io, self.dir_path, part_id, gen);
        defer rd.deinit(gpa);
        var mins: std.ArrayList(value.Fp128) = .empty;
        errdefer mins.deinit(gpa);
        var seen: u64 = 0;
        var prev: value.Fp128 = .zero;
        var first: value.Fp128 = .zero;
        var prev_chunk_len: u16 = @intCast(fp_per_chunk);
        const part = &self.parts[part_id];
        while (rd.peek()) |fp| {
            if (fp_partition(fp) != part_id) return error.CorruptData;
            if (seen == 0) {
                first = fp;
            } else if (!fp_lt(prev, fp)) {
                return error.CorruptData;
            }
            if (rd.pos == 0) {
                if (seen > 0 and prev_chunk_len != fp_per_chunk) return error.CorruptChunk;
                prev_chunk_len = rd.len;
                try mins.append(gpa, fp);
            }
            bloom_set(part.bloom, fp, self.bloom_bit_mask);
            prev = fp;
            seen += 1;
            try rd.advance();
        }
        if (seen != want_count or !first.eql(want_min) or !prev.eql(want_max)) {
            return error.CorruptData;
        }
        return .{
            .gen = gen,
            .count = seen,
            .min_fp = first,
            .max_fp = prev,
            .chunk_mins = mins,
        };
    }

    /// Streams & checksum-verifies every active partition file; returns total verified count.
    pub fn verify_all(self: *const DiskFpStore, gpa: std.mem.Allocator) StoreError!u64 {
        assert(self.dir_path.len > 0);
        if (comptime is_wasm) return error.Unsupported;
        var total: u64 = 0;
        for (self.parts, 0..) |p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const r = p.runs[lvl];
                var rd = try FpRunReader.init(gpa, self.io, self.dir_path, @intCast(pi), r.gen);
                defer rd.deinit(gpa);
                var n: u64 = 0;
                while (rd.peek() != null) : (n += 1) try rd.advance();
                if (n != r.count) return error.CorruptData;
                total += n;
            }
        }
        assert(total == self.on_disk_count);
        return total;
    }
};
