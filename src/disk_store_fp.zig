const std = @import("std");
const assert = std.debug.assert;
const fmt = @import("disk_store_format.zig");
const run_mod = @import("disk_store_fp_run.zig");
const util = @import("disk_store_fp_util.zig");
const io_mod = @import("disk_store_io.zig");
const value = @import("value.zig");

const StoreError = fmt.StoreError;
const fp_max_levels = fmt.fp_max_levels;
const fp_num_partitions = fmt.fp_num_partitions;
const fp_per_chunk = fmt.fp_per_chunk;
const FpRuns = run_mod.FpRuns;
const BatchQuery = run_mod.BatchQuery;
const LookupScratch = run_mod.LookupScratch;

/// Partitioned (64-bucket) binary-carry LSM disk fingerprint store using checksummed 64 KiB
/// `TGRD0001` chunks, fixed-RAM per-partition Bloom filters, and bounded verified chunk cache.
pub const DiskFpStore = struct {
    io: std.Io,
    dir_path: []u8,
    budget: util.FpBudget,
    parts: [fp_num_partitions]FpRuns.Partition = @splat(.{}),
    next_gen: u64 = 1,
    on_disk_count: u64 = 0,
    spill_count: u64 = 0,
    bloom_bit_mask: u64 = 0,
    cache: []FpRuns.CacheSlot = &.{},
    cache_mask: usize = 0,
    fd_pool: FpRuns.FdPool = .{},
    durable_runs: bool = false,
    pinned_gens: std.AutoHashMapUnmanaged(u64, u8) = .empty,
    scratch: LookupScratch,

    pub fn init(
        gpa: std.mem.Allocator,
        io_opt: ?std.Io,
        dir_path: []const u8,
        budget: util.FpBudget,
    ) StoreError!DiskFpStore {
        var st = try FpRuns.init_storage(gpa, io_opt, dir_path, budget);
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
            .scratch = try LookupScratch.init(gpa),
        };
    }

    pub fn deinit(self: *DiskFpStore, gpa: std.mem.Allocator) void {
        assert(self.dir_path.len > 0);
        assert(self.cache.len == self.cache_mask + 1);
        if (comptime !fmt.is_wasm) {
            FpRuns.deinit_parts(
                self.io,
                gpa,
                self.dir_path,
                &self.parts,
                &self.fd_pool,
                &self.pinned_gens,
            );
        }
        self.pinned_gens.deinit(gpa);
        self.scratch.deinit(gpa);
        gpa.free(self.cache);
        gpa.free(self.dir_path);
        self.* = undefined;
    }

    pub fn set_open_fd_cap(self: *DiskFpStore, new_cap: u32) void {
        assert(self.dir_path.len > 0);
        assert(new_cap <= fp_num_partitions * fp_max_levels);
        self.fd_pool.set_cap(self.io, &self.parts, new_cap);
    }

    pub fn clear_cache(self: *DiskFpStore) void {
        assert(self.cache.len == self.cache_mask + 1);
        assert(self.cache.len > 0);
        for (self.cache) |*sl| sl.valid = false;
    }

    pub fn bloom_may_contain(self: *const DiskFpStore, fp: value.Fp128) bool {
        return FpRuns.bloom_may_contain(&self.parts, self.on_disk_count, self.bloom_bit_mask, fp);
    }

    fn cache_index(self: *const DiskFpStore, part: u8, lvl: usize, cidx: u32) usize {
        assert(self.cache.len == self.cache_mask + 1);
        assert(part < fp_num_partitions);
        assert(self.cache.len >= fp_num_partitions);
        const bank_len = self.cache.len / fp_num_partitions;
        const bank_mask = bank_len - 1;
        const h: usize = (lvl *% 3) ^ @as(usize, cidx);
        return @as(usize, part) * bank_len + (h & bank_mask);
    }

    fn load_chunk_cached(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        part: u8,
        lvl: usize,
        run: *FpRuns.RunMeta,
        cidx: u32,
    ) StoreError!*const FpRuns.CacheSlot {
        assert(part < fp_num_partitions);
        assert(run.count > 0);
        const si = self.cache_index(part, lvl, cidx);
        return FpRuns.load_chunk_cached(
            self.io,
            gpa,
            self.dir_path,
            &self.parts,
            &self.fd_pool,
            self.scratch.raw,
            &self.cache[si],
            part,
            run,
            cidx,
        );
    }

    /// Single-key lookup with Bloom + range + chunk-index pruning and verified chunk cache.
    pub fn contains(self: *DiskFpStore, gpa: std.mem.Allocator, fp: value.Fp128) StoreError!bool {
        assert(self.dir_path.len > 0);
        if (comptime fmt.is_wasm) return error.Unsupported;
        if (!self.bloom_may_contain(fp)) return false;
        const p = util.fp_partition(fp);
        const part = &self.parts[p];
        var mask = part.active_mask;
        assert(mask != 0);
        // Probe largest runs first so duplicate hits short-circuit on the first run probe.
        while (mask != 0) {
            const lvl: usize = @intCast(15 - @clz(mask));
            mask &= ~(@as(u16, 1) << @intCast(lvl));
            const run = &part.runs[lvl];
            if (util.fp_lt(fp, run.min_fp) or util.fp_lt(run.max_fp, fp)) continue;
            const cidx = util.bsearch_chunk_min(run.chunk_mins.items, fp);
            const sl = try self.load_chunk_cached(gpa, p, lvl, run, cidx);
            if (util.bsearch_fp_slice(sl.items[0..sl.count], fp)) return true;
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
        if (comptime fmt.is_wasm) return error.Unsupported;
        if (sorted_queries.len == 0) return;
        const part = &self.parts[part_id];
        var mask = part.active_mask;
        if (mask == 0) return;
        const q_min = sorted_queries[0].fp;
        const q_max = sorted_queries[sorted_queries.len - 1].fp;
        assert(!util.fp_lt(q_max, q_min));
        while (mask != 0) {
            const lvl: usize = @intCast(15 - @clz(mask));
            mask &= ~(@as(u16, 1) << @intCast(lvl));
            const run = &part.runs[lvl];
            if (util.fp_lt(q_max, run.min_fp) or util.fp_lt(run.max_fp, q_min)) continue;
            try self.probe_run_sorted(gpa, part_id, lvl, run, sorted_queries, hits, scratch);
        }
    }

    fn probe_run_sorted(
        self: *const DiskFpStore,
        gpa: std.mem.Allocator,
        part_id: u8,
        lvl: usize,
        run: *const FpRuns.RunMeta,
        sorted_queries: []const BatchQuery,
        hits: []bool,
        scratch: *LookupScratch,
    ) StoreError!void {
        assert(run.count > 0);
        assert(sorted_queries.len > 0);
        var owned_file: ?std.Io.File = null;
        defer if (owned_file) |f| f.close(self.io);
        const file = run.file orelse blk: {
            var nb: [32]u8 = undefined;
            const full = try io_mod.join_path(
                gpa,
                self.dir_path,
                util.fp_run_filename(&nb, part_id, run.gen),
            );
            defer gpa.free(full);
            const f = try util.open_verified_file(self.io, full, .fp_partition);
            owned_file = f;
            break :blk f;
        };
        const n_chunks = run.num_chunks();
        const mins = run.chunk_mins.items;
        var loaded_chunk: u32 = fmt.invalid_chunk_idx;
        var loaded_sl: ?*const FpRuns.CacheSlot = null;
        for (sorted_queries) |q| {
            assert(q.out_idx < hits.len);
            if (hits[q.out_idx]) continue;
            if (util.fp_lt(q.fp, run.min_fp)) continue;
            if (util.fp_lt(run.max_fp, q.fp)) break;
            const cidx = if (loaded_chunk != fmt.invalid_chunk_idx and
                (loaded_chunk + 1 == n_chunks or util.fp_lt(q.fp, mins[loaded_chunk + 1])))
                loaded_chunk
            else
                util.bsearch_chunk_min(mins, q.fp);
            if (cidx != loaded_chunk) {
                const si = self.cache_index(part_id, lvl, cidx);
                loaded_sl = try FpRuns.load_chunk_into(
                    self.io,
                    file,
                    scratch.raw,
                    &self.cache[si],
                    part_id,
                    run,
                    cidx,
                    !run.eof_verified,
                );
                loaded_chunk = cidx;
            }
            const sl = loaded_sl.?;
            if (util.bsearch_fp_slice(sl.items[0..sl.count], q.fp)) hits[q.out_idx] = true;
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
        if (comptime fmt.is_wasm) return error.Unsupported;
        if (queries.len == 0 or self.on_disk_count == 0) return;
        std.sort.heap(BatchQuery, queries, {}, run_mod.batch_query_lt);
        var i: usize = 0;
        while (i < queries.len) {
            const p = util.fp_partition(queries[i].fp);
            var end = i + 1;
            while (end < queries.len and util.fp_partition(queries[end].fp) == p) : (end += 1) {}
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
        if (comptime fmt.is_wasm) return error.Unsupported;
        if (incoming.len == 0) return;
        var obsolete: std.ArrayList(run_mod.ObsoleteRun) = .empty;
        defer obsolete.deinit(gpa);
        try FpRuns.spill_buckets(.{
            .io = self.io,
            .dir_path = self.dir_path,
            .parts = &self.parts,
            .bloom_bit_mask = self.bloom_bit_mask,
            .next_gen = &self.next_gen,
            .on_disk_count = &self.on_disk_count,
            .fd_pool = &self.fd_pool,
            .durable = self.durable_runs,
        }, gpa, incoming, &obsolete);
        FpRuns.cleanup_obsolete(
            self.io,
            gpa,
            self.dir_path,
            self.cache,
            obsolete.items,
            &self.pinned_gens,
        );
        self.spill_count += 1;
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
        try fmt.put_u32(gpa, &out, fmt.fp_manifest_version);
        try fmt.put_u32(gpa, &out, fp_num_partitions);
        try fmt.put_u32(gpa, &out, fp_max_levels);
        try fmt.put_u64(gpa, &out, self.next_gen);
        try fmt.put_u64(gpa, &out, self.on_disk_count);
        try fmt.put_u32(gpa, &out, run_count);
        for (self.parts, 0..) |p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const r = p.runs[lvl];
                try fmt.put_u8(gpa, &out, @intCast(pi));
                try fmt.put_u8(gpa, &out, @intCast(lvl));
                try fmt.put_u64(gpa, &out, r.gen);
                try fmt.put_u64(gpa, &out, r.count);
                try fmt.put_u64(gpa, &out, r.min_fp.lo);
                try fmt.put_u64(gpa, &out, r.min_fp.hi);
                try fmt.put_u64(gpa, &out, r.max_fp.lo);
                try fmt.put_u64(gpa, &out, r.max_fp.hi);
            }
        }
        try io_mod.write_atomic_file(gpa, self.io, dir_path, file_name, .fp_manifest, out.items);
    }

    fn sync_active_runs(self: *DiskFpStore, gpa: std.mem.Allocator) StoreError!void {
        assert(self.dir_path.len > 0);
        assert(self.cache.len >= fp_num_partitions);
        for (&self.parts, 0..) |*p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const r = &p.runs[lvl];
                if (r.synced) continue;
                if (r.file) |f| {
                    f.sync(self.io) catch return error.IoError;
                } else {
                    var nb: [32]u8 = undefined;
                    const fname = util.fp_run_filename(&nb, @intCast(pi), r.gen);
                    try util.sync_file_at(gpa, self.io, self.dir_path, fname);
                }
                r.synced = true;
            }
        }
    }

    /// Saves atomic `ckpt_fp_manifest.tgrd` and pins or copies active run files into `ckpt_dir`.
    pub fn save_checkpoint(
        self: *DiskFpStore,
        gpa: std.mem.Allocator,
        ckpt_dir: []const u8,
    ) StoreError!void {
        assert(ckpt_dir.len > 0);
        if (comptime fmt.is_wasm) return error.Unsupported;
        const same_dir = std.mem.eql(u8, ckpt_dir, self.dir_path);
        if (same_dir) {
            try self.sync_active_runs(gpa);
            try self.repin_active_runs(gpa);
        } else {
            for (self.parts, 0..) |p, pi| {
                var mask = p.active_mask;
                while (mask != 0) {
                    const lvl: usize = @intCast(@ctz(mask));
                    mask &= mask - 1;
                    var nb: [32]u8 = undefined;
                    const fname = util.fp_run_filename(&nb, @intCast(pi), p.runs[lvl].gen);
                    try util.stream_copy_atomic(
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
            const name = util.fp_run_filename(&nb, ent.value_ptr.*, old_gen);
            run_mod.delete_dir_file(self.io, gpa, self.dir_path, name);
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
        budget: util.FpBudget,
        pin_loaded: bool,
    ) StoreError!DiskFpStore {
        assert(manifest_dir.len > 0);
        assert(manifest_name.len > 0);
        if (comptime fmt.is_wasm) return error.Unsupported;
        const io = io_opt orelse return error.Unsupported;
        const payload = try io_mod.read_verified_file(
            gpa,
            io,
            manifest_dir,
            manifest_name,
            .fp_manifest,
        );
        defer gpa.free(payload);
        var cur: fmt.Cursor = .{ .data = payload };
        const ver = try cur.read_u32();
        const n_parts = try cur.read_u32();
        const n_lvls = try cur.read_u32();
        if (ver != fmt.fp_manifest_version or n_parts != fp_num_partitions or
            n_lvls != fp_max_levels)
        {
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
        cur: *fmt.Cursor,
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
                const fname = util.fp_run_filename(&nb, p, gen);
                try util.stream_copy_atomic(
                    gpa,
                    self.io,
                    manifest_dir,
                    self.dir_path,
                    fname,
                    self.scratch.raw,
                );
            }
            var meta = try self.verify_and_index_run(gpa, p, gen, cnt, min_fp, max_fp);
            const open_file = meta.file;
            meta.file = null;
            self.parts[p].runs[lvl] = meta;
            self.parts[p].active_mask |= @as(u16, 1) << @intCast(lvl);
            self.parts[p].count += cnt;
            self.on_disk_count += cnt;
            if (open_file) |f| {
                self.fd_pool.install_fd(self.io, &self.parts, &self.parts[p].runs[lvl], f);
            }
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
    ) StoreError!FpRuns.RunMeta {
        assert(part_id < fp_num_partitions);
        assert(want_count > 0);
        var rd = try FpRuns.RunReader.init(gpa, self.io, self.dir_path, part_id, gen);
        defer rd.deinit(gpa);
        var mins: std.ArrayList(value.Fp128) = .empty;
        errdefer mins.deinit(gpa);
        var seen: u64 = 0;
        var prev: value.Fp128 = .zero;
        var first: value.Fp128 = .zero;
        var prev_chunk_len: u16 = @intCast(fp_per_chunk);
        const part = &self.parts[part_id];
        while (rd.peek()) |fp| {
            if (util.fp_partition(fp) != part_id) return error.CorruptData;
            if (seen == 0) {
                first = fp;
            } else if (!util.fp_lt(prev, fp)) {
                return error.CorruptData;
            }
            if (rd.pos == 0) {
                if (seen > 0 and prev_chunk_len != fp_per_chunk) return error.CorruptChunk;
                prev_chunk_len = rd.len;
                try mins.append(gpa, fp);
            }
            util.bloom_set(part.bloom, fp, self.bloom_bit_mask);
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
            .file = if (self.fd_pool.cap > 0) rd.take_file() else null,
            .eof_verified = true,
            .synced = true,
        };
    }

    /// Streams & checksum-verifies every active partition file; returns total verified count.
    pub fn verify_all(self: *const DiskFpStore, gpa: std.mem.Allocator) StoreError!u64 {
        assert(self.dir_path.len > 0);
        if (comptime fmt.is_wasm) return error.Unsupported;
        var total: u64 = 0;
        for (self.parts, 0..) |p, pi| {
            var mask = p.active_mask;
            while (mask != 0) {
                const lvl: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const r = p.runs[lvl];
                const pid: u8 = @intCast(pi);
                var rd = try FpRuns.RunReader.init(gpa, self.io, self.dir_path, pid, r.gen);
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
