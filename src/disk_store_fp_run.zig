const std = @import("std");
const assert = std.debug.assert;
const fmt = @import("disk_store_format.zig");
const util = @import("disk_store_fp_util.zig");
const io_mod = @import("disk_store_io.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const FileKind = fmt.FileKind;
const StoreError = fmt.StoreError;
const fp_chunk_payload_max = fmt.fp_chunk_payload_max;
const fp_chunk_size = fmt.fp_chunk_size;
const fp_max_levels = fmt.fp_max_levels;
const fp_num_partitions = fmt.fp_num_partitions;
const fp_per_chunk = fmt.fp_per_chunk;

pub const ObsoleteRun = struct { part: u8, gen: u64 };

pub fn delete_dir_file(io: std.Io, gpa: Allocator, dir_path: []const u8, name: []const u8) void {
    assert(dir_path.len > 0);
    assert(name.len > 0);
    if (comptime fmt.is_wasm) return;
    const full = io_mod.join_path(gpa, dir_path, name) catch return;
    defer gpa.free(full);
    std.Io.Dir.cwd().deleteFile(io, full) catch {};
}

pub fn alloc_part_blooms(
    gpa: Allocator,
    parts: anytype,
    words: usize,
) error{OutOfMemory}!void {
    assert(words > 0);
    assert(std.math.isPowerOfTwo(words));
    var alloc_i: usize = 0;
    errdefer for (parts[0..alloc_i]) |*p| gpa.free(p.bloom);
    while (alloc_i < fp_num_partitions) : (alloc_i += 1) {
        const b = try gpa.alloc(u64, words);
        @memset(b, 0);
        parts[alloc_i].bloom = b;
    }
}

/// Generic checksummed sorted-run LSM engine shared by 16B `DiskFpStore` and 20B `DiskFpIdStore`.
pub fn RunEngine(Spec: type) type {
    const Entry = Spec.Entry;
    const rec_bytes = Spec.rec_bytes;
    const per_chunk = Spec.per_chunk;
    const file_kind: FileKind = Spec.file_kind;
    const track_maxs: bool = Spec.track_chunk_maxs;

    return struct {
        pub const RunMeta = struct {
            gen: u64 = 0,
            count: u64 = 0,
            min_fp: value.Fp128 = .zero,
            max_fp: value.Fp128 = .zero,
            chunk_mins: std.ArrayList(value.Fp128) = .empty,
            chunk_maxs: std.ArrayList(value.Fp128) = .empty,
            file: ?std.Io.File = null,
            eof_verified: bool = false,
            synced: bool = false,
            lru_tick: u64 = 0,

            pub fn deinit(self: *RunMeta, gpa: Allocator) void {
                assert(self.file == null);
                assert(self.count == 0 or self.chunk_mins.items.len > 0);
                assert(self.gen > 0 or self.count == 0);
                self.chunk_mins.deinit(gpa);
                self.chunk_maxs.deinit(gpa);
                self.* = .{};
            }

            pub fn num_chunks(self: *const RunMeta) u32 {
                assert(self.count > 0);
                assert(self.chunk_mins.items.len > 0);
                return @intCast(self.chunk_mins.items.len);
            }
        };

        pub const CacheSlot = struct {
            valid: bool = false,
            part: u8 = 0,
            gen: u64 = 0,
            chunk_idx: u32 = 0,
            count: u16 = 0,
            items: [per_chunk]Entry = undefined,
        };

        pub const Partition = struct {
            runs: [fp_max_levels]RunMeta = @splat(.{}),
            active_mask: u16 = 0,
            count: u64 = 0,
            bloom: []u64 = &.{},
        };

        /// Bounded LRU pool tracking open run-file fds across all 64 × 12 partition slots.
        pub const FdPool = struct {
            open_count: u32 = 0,
            cap: u32 = 0,
            clock: u64 = 0,

            pub fn init() FdPool {
                const c = util.compute_open_fd_cap();
                assert(c <= fp_num_partitions * fp_max_levels);
                assert(fp_num_partitions == 64);
                return .{ .cap = c };
            }

            pub fn next_tick(self: *FdPool) u64 {
                assert(self.open_count <= self.cap);
                self.clock +%= 1;
                if (self.clock == 0) self.clock = 1;
                assert(self.clock > 0);
                return self.clock;
            }

            pub fn evict_lru(
                self: *FdPool,
                io: std.Io,
                parts: *[fp_num_partitions]Partition,
            ) void {
                assert(self.open_count > 0);
                assert(self.open_count <= fp_num_partitions * fp_max_levels);
                var best: ?*RunMeta = null;
                var best_tick: u64 = std.math.maxInt(u64);
                for (parts) |*p| {
                    var mask = p.active_mask;
                    while (mask != 0) {
                        const lvl: usize = @intCast(@ctz(mask));
                        mask &= mask - 1;
                        const r = &p.runs[lvl];
                        if (r.file != null and r.lru_tick <= best_tick) {
                            best_tick = r.lru_tick;
                            best = r;
                        }
                    }
                }
                if (best) |victim| {
                    victim.file.?.close(io);
                    victim.file = null;
                    self.open_count -= 1;
                }
            }

            pub fn install_fd(
                self: *FdPool,
                io: std.Io,
                parts: *[fp_num_partitions]Partition,
                run: *RunMeta,
                file: std.Io.File,
            ) void {
                assert(run.file == null);
                assert(run.count > 0);
                if (self.cap == 0) {
                    file.close(io);
                    return;
                }
                if (self.open_count >= self.cap) self.evict_lru(io, parts);
                run.file = file;
                run.lru_tick = self.next_tick();
                self.open_count += 1;
                assert(self.open_count <= self.cap);
            }

            pub fn release_fd(self: *FdPool, io: std.Io, run: *RunMeta) void {
                assert(self.open_count <= fp_num_partitions * fp_max_levels);
                if (run.file) |f| {
                    assert(self.open_count > 0);
                    f.close(io);
                    run.file = null;
                    self.open_count -= 1;
                }
                assert(run.file == null);
            }

            pub fn set_cap(
                self: *FdPool,
                io: std.Io,
                parts: *[fp_num_partitions]Partition,
                new_cap: u32,
            ) void {
                assert(new_cap <= fp_num_partitions * fp_max_levels);
                while (self.open_count > new_cap) self.evict_lru(io, parts);
                self.cap = new_cap;
                assert(self.open_count <= self.cap);
            }

            pub fn acquire_fd(
                self: *FdPool,
                io: std.Io,
                gpa: Allocator,
                dir_path: []const u8,
                parts: *[fp_num_partitions]Partition,
                part_id: u8,
                run: *RunMeta,
            ) StoreError!std.Io.File {
                assert(part_id < fp_num_partitions);
                assert(run.count > 0);
                if (run.file) |f| {
                    run.lru_tick = self.next_tick();
                    return f;
                }
                assert(self.cap > 0);
                if (self.open_count >= self.cap) self.evict_lru(io, parts);
                var nb: [36]u8 = undefined;
                const full = try io_mod.join_path(
                    gpa,
                    dir_path,
                    Spec.run_filename(&nb, part_id, run.gen),
                );
                defer gpa.free(full);
                const file = try util.open_verified_run_file(
                    io,
                    full,
                    file_kind,
                    per_chunk,
                    rec_bytes,
                    run.count,
                    run.num_chunks(),
                    run.eof_verified,
                );
                run.eof_verified = true;
                run.file = file;
                run.lru_tick = self.next_tick();
                self.open_count += 1;
                return file;
            }
        };

        pub const SpillCtx = struct {
            io: std.Io,
            dir_path: []const u8,
            parts: *[fp_num_partitions]Partition,
            bloom_bit_mask: u64,
            next_gen: *u64,
            on_disk_count: *u64,
            fd_pool: *FdPool,
            durable: bool,
        };

        pub const RunWriter = struct {
            bw: util.BufferedFileWriter,
            tmp_path: ?[]u8,
            final_path: []u8,
            raw_buf: *[fp_chunk_size]u8,
            chunk_idx: u32 = 0,
            buf_count: u16 = 0,
            count: u64 = 0,
            min_fp: value.Fp128 = .zero,
            last_item: Entry = Spec.zero_entry,
            chunk_mins: std.ArrayList(value.Fp128) = .empty,
            chunk_maxs: std.ArrayList(value.Fp128) = .empty,
            durable: bool,
            finished: bool = false,

            pub fn init(
                gpa: Allocator,
                io: std.Io,
                dir_path: []const u8,
                part: u8,
                gen: u64,
                durable: bool,
            ) StoreError!RunWriter {
                assert(dir_path.len > 0);
                assert(part < fp_num_partitions);
                assert(gen > 0);
                var nb: [36]u8 = undefined;
                const final_path = try io_mod.join_path(
                    gpa,
                    dir_path,
                    Spec.run_filename(&nb, part, gen),
                );
                errdefer gpa.free(final_path);
                const tmp_path: ?[]u8 = if (durable)
                    try std.fmt.allocPrint(gpa, "{s}.tmp", .{final_path})
                else
                    null;
                errdefer if (tmp_path) |tp| gpa.free(tp);
                const raw_buf = try gpa.create([fp_chunk_size]u8);
                errdefer gpa.destroy(raw_buf);
                const target_path = tmp_path orelse final_path;
                const bw = try util.BufferedFileWriter.init(
                    gpa,
                    io,
                    target_path,
                    file_kind,
                    !durable,
                );
                return .{
                    .bw = bw,
                    .tmp_path = tmp_path,
                    .final_path = final_path,
                    .raw_buf = raw_buf,
                    .durable = durable,
                };
            }

            pub fn deinit(self: *RunWriter, gpa: Allocator) void {
                assert(self.final_path.len > 0);
                if (!self.finished) {
                    self.bw.close();
                    const clean = self.tmp_path orelse self.final_path;
                    std.Io.Dir.cwd().deleteFile(self.bw.io, clean) catch {};
                }
                self.bw.deinit(gpa);
                self.chunk_mins.deinit(gpa);
                self.chunk_maxs.deinit(gpa);
                gpa.destroy(self.raw_buf);
                if (self.tmp_path) |tp| gpa.free(tp);
                gpa.free(self.final_path);
                assert(!self.bw.open);
            }

            pub fn push(self: *RunWriter, gpa: Allocator, item: Entry) StoreError!void {
                assert(!self.finished);
                if (self.count > 0) {
                    if (Spec.entry_eql(self.last_item, item)) return;
                    assert(Spec.entry_lt(self.last_item, item));
                } else {
                    self.min_fp = Spec.entry_fp(item);
                }
                if (self.buf_count == 0) try self.chunk_mins.append(gpa, Spec.entry_fp(item));
                Spec.encode_at(self.raw_buf[fmt.chunk_header_len..], self.buf_count, item);
                self.buf_count += 1;
                self.last_item = item;
                self.count += 1;
                if (self.buf_count == per_chunk) try self.flush_chunk(gpa);
            }

            pub fn flush_chunk(self: *RunWriter, gpa: Allocator) StoreError!void {
                assert(!self.finished);
                assert(self.buf_count > 0);
                assert(self.buf_count <= per_chunk);
                if (comptime track_maxs) {
                    try self.chunk_maxs.append(gpa, Spec.entry_fp(self.last_item));
                }
                const n_bytes: u32 = @intCast(@as(usize, self.buf_count) * rec_bytes);
                const payload = self.raw_buf[fmt.chunk_header_len..][0..n_bytes];
                const ch = fmt.format_chunk_header(
                    n_bytes,
                    self.chunk_idx,
                    fmt.chunk_checksum(self.chunk_idx, payload),
                );
                @memcpy(self.raw_buf[0..fmt.chunk_header_len], &ch);
                const total = fmt.chunk_header_len + n_bytes;
                try self.bw.write_bytes(self.raw_buf[0..total]);
                self.chunk_idx += 1;
                self.buf_count = 0;
            }

            pub fn finish(
                self: *RunWriter,
                gpa: Allocator,
                gen: u64,
                keep_open_fd: bool,
            ) StoreError!RunMeta {
                assert(!self.finished);
                assert(self.count > 0);
                assert(gen > 0);
                if (self.buf_count > 0) try self.flush_chunk(gpa);
                const eof = fmt.format_chunk_header(
                    0,
                    self.chunk_idx,
                    fmt.eof_checksum(self.chunk_idx),
                );
                try self.bw.write_bytes(&eof);
                try self.bw.flush();
                var kept: ?std.Io.File = null;
                if (self.durable) {
                    self.bw.file.sync(self.bw.io) catch return error.IoError;
                    self.bw.close();
                    const cwd = std.Io.Dir.cwd();
                    std.Io.Dir.rename(cwd, self.tmp_path.?, cwd, self.final_path, self.bw.io) catch
                        return error.IoError;
                    self.finished = true;
                    if (keep_open_fd) {
                        if (cwd.openFile(self.bw.io, self.final_path, .{})) |f| {
                            kept = f;
                        } else |_| {}
                    }
                } else {
                    self.finished = true;
                    if (keep_open_fd) {
                        kept = self.bw.take_file();
                    } else {
                        self.bw.close();
                    }
                }
                const mins = self.chunk_mins;
                const maxs = self.chunk_maxs;
                self.chunk_mins = .empty;
                self.chunk_maxs = .empty;
                return .{
                    .gen = gen,
                    .count = self.count,
                    .min_fp = self.min_fp,
                    .max_fp = Spec.entry_fp(self.last_item),
                    .chunk_mins = mins,
                    .chunk_maxs = maxs,
                    .file = kept,
                    .eof_verified = true,
                    .synced = self.durable,
                };
            }
        };

        pub const RunReader = struct {
            br: util.BufferedFileReader,
            raw_buf: *[fp_chunk_payload_max]u8,
            items_buf: *[per_chunk]Entry,
            chunk_idx: u32 = 0,
            pos: u16 = 0,
            len: u16 = 0,
            eof: bool = false,

            fn finish_init(gpa: Allocator, br_in: util.BufferedFileReader) StoreError!RunReader {
                var br = br_in;
                errdefer br.deinit(gpa);
                assert(br.open);
                assert(per_chunk > 0);
                const raw_buf = try gpa.create([fp_chunk_payload_max]u8);
                errdefer gpa.destroy(raw_buf);
                const items_buf = try gpa.create([per_chunk]Entry);
                errdefer gpa.destroy(items_buf);
                var r: RunReader = .{
                    .br = br,
                    .raw_buf = raw_buf,
                    .items_buf = items_buf,
                };
                _ = try r.pull_chunk();
                return r;
            }

            pub fn init(
                gpa: Allocator,
                io: std.Io,
                dir_path: []const u8,
                part: u8,
                gen: u64,
            ) StoreError!RunReader {
                assert(dir_path.len > 0);
                assert(part < fp_num_partitions);
                assert(gen > 0);
                var nb: [36]u8 = undefined;
                const full = try io_mod.join_path(gpa, dir_path, Spec.run_filename(&nb, part, gen));
                defer gpa.free(full);
                const br = try util.BufferedFileReader.init_open(gpa, io, full, file_kind);
                return finish_init(gpa, br);
            }

            pub fn init_borrowed(
                gpa: Allocator,
                io: std.Io,
                file: std.Io.File,
            ) StoreError!RunReader {
                assert(per_chunk > 0);
                assert(rec_bytes >= 16);
                const br = try util.BufferedFileReader.init_borrowed(gpa, io, file);
                return finish_init(gpa, br);
            }

            pub fn take_file(self: *RunReader) ?std.Io.File {
                assert(self.pos <= self.len);
                assert(self.len <= per_chunk);
                return self.br.take_file();
            }

            pub fn deinit(self: *RunReader, gpa: Allocator) void {
                assert(self.pos <= self.len);
                self.br.deinit(gpa);
                gpa.destroy(self.raw_buf);
                gpa.destroy(self.items_buf);
                assert(!self.br.open);
            }

            pub fn pull_chunk(self: *RunReader) StoreError!bool {
                assert(self.br.open);
                if (self.eof) return false;
                var ch: [fmt.chunk_header_len]u8 = undefined;
                const got = try self.br.read_exact(&ch);
                if (got < fmt.chunk_header_len) return error.TruncatedStream;
                const blen = std.mem.readInt(u32, ch[0..4], .little);
                const idx = std.mem.readInt(u32, ch[4..8], .little);
                const want = std.mem.readInt(u64, ch[8..16], .little);
                if (idx != self.chunk_idx or blen > fp_chunk_payload_max or
                    (blen % rec_bytes) != 0)
                {
                    return error.CorruptChunk;
                }
                if (blen == 0) {
                    if (want != fmt.eof_checksum(self.chunk_idx)) return error.CorruptChunk;
                    if (!try self.br.at_eof()) return error.CorruptChunk;
                    self.eof = true;
                    self.pos = 0;
                    self.len = 0;
                    return false;
                }
                const payload = self.raw_buf[0..blen];
                const rlen = try self.br.read_exact(payload);
                if (rlen < blen) return error.TruncatedStream;
                if (fmt.chunk_checksum(idx, payload) != want) return error.CorruptChunk;
                const cnt: u16 = @intCast(blen / rec_bytes);
                Spec.decode_payload(payload, self.items_buf[0..cnt]);
                self.chunk_idx += 1;
                self.pos = 0;
                self.len = cnt;
                assert(self.len > 0);
                return true;
            }

            pub fn peek(self: *const RunReader) ?Entry {
                assert(self.pos <= self.len);
                assert(self.len <= per_chunk);
                if (self.pos >= self.len) return null;
                return self.items_buf[self.pos];
            }

            pub fn advance(self: *RunReader) StoreError!void {
                assert(self.pos < self.len);
                self.pos += 1;
                if (self.pos == self.len) _ = try self.pull_chunk();
                assert(self.pos <= self.len);
            }
        };

        pub fn kway_merge(
            gpa: Allocator,
            sorted_in: []const Entry,
            readers: []RunReader,
            writer: *RunWriter,
        ) StoreError!void {
            assert(sorted_in.len > 0);
            assert(readers.len <= fp_max_levels);
            if (readers.len == 0) {
                for (sorted_in) |item| try writer.push(gpa, item);
                return;
            }
            var in_pos: usize = 0;
            while (true) {
                var have = false;
                var best: Entry = Spec.zero_entry;
                if (in_pos < sorted_in.len) {
                    best = sorted_in[in_pos];
                    have = true;
                }
                for (readers) |*rd| {
                    if (rd.peek()) |v| {
                        if (!have or Spec.entry_lt(v, best)) {
                            best = v;
                            have = true;
                        }
                    }
                }
                if (!have) break;
                try writer.push(gpa, best);
                while (in_pos < sorted_in.len and
                    Spec.entry_eql(sorted_in[in_pos], best)) : (in_pos += 1)
                {}
                for (readers) |*rd| {
                    if (rd.peek()) |v| {
                        if (Spec.entry_eql(v, best)) try rd.advance();
                    }
                }
            }
        }

        pub fn load_chunk_cached(
            io: std.Io,
            gpa: Allocator,
            dir_path: []const u8,
            parts: *[fp_num_partitions]Partition,
            fd_pool: *FdPool,
            raw_buf: *[fp_chunk_size]u8,
            sl: *CacheSlot,
            part: u8,
            run: *RunMeta,
            cidx: u32,
        ) StoreError!*const CacheSlot {
            assert(part < fp_num_partitions);
            assert(run.count > 0);
            if (sl.valid and sl.part == part and sl.gen == run.gen and sl.chunk_idx == cidx) {
                return sl;
            }
            var temp_file: ?std.Io.File = null;
            defer if (temp_file) |f| f.close(io);
            const file = if (fd_pool.cap > 0)
                try fd_pool.acquire_fd(io, gpa, dir_path, parts, part, run)
            else blk: {
                var nb: [36]u8 = undefined;
                const full = try io_mod.join_path(
                    gpa,
                    dir_path,
                    Spec.run_filename(&nb, part, run.gen),
                );
                defer gpa.free(full);
                const f = try util.open_verified_run_file(
                    io,
                    full,
                    file_kind,
                    per_chunk,
                    rec_bytes,
                    run.count,
                    run.num_chunks(),
                    run.eof_verified,
                );
                run.eof_verified = true;
                temp_file = f;
                break :blk f;
            };
            return load_chunk_into(io, file, raw_buf, sl, part, run, cidx, !run.eof_verified);
        }

        pub fn load_chunk_into(
            io: std.Io,
            file: std.Io.File,
            raw_buf: *[fp_chunk_size]u8,
            sl: *CacheSlot,
            part: u8,
            run: *const RunMeta,
            cidx: u32,
            verify_eof: bool,
        ) StoreError!*const CacheSlot {
            assert(part < fp_num_partitions);
            assert(run.count > 0);
            if (sl.valid and sl.part == part and sl.gen == run.gen and sl.chunk_idx == cidx) {
                return sl;
            }
            const n_chunks = run.num_chunks();
            const expect_n = util.chunk_item_count(per_chunk, run.count, cidx, n_chunks);
            sl.valid = false;
            const payload = try util.read_verified_chunk_payload_mode(
                io,
                file,
                cidx,
                n_chunks,
                @as(usize, expect_n) * rec_bytes,
                raw_buf,
                verify_eof,
            );
            Spec.decode_payload(payload, sl.items[0..expect_n]);
            sl.part = part;
            sl.gen = run.gen;
            sl.chunk_idx = cidx;
            sl.count = expect_n;
            sl.valid = true;
            return sl;
        }

        pub fn merge_partition(
            ctx: SpillCtx,
            gpa: Allocator,
            part_id: u8,
            sorted_in: []const Entry,
            obsolete: *std.ArrayList(ObsoleteRun),
        ) StoreError!void {
            assert(part_id < fp_num_partitions);
            assert(sorted_in.len > 0);
            const part = &ctx.parts[part_id];
            for (sorted_in) |item| {
                util.bloom_set(part.bloom, Spec.entry_fp(item), ctx.bloom_bit_mask);
            }
            var target: usize = 0;
            while (target + 1 < fp_max_levels and
                (part.active_mask & (@as(u16, 1) << @intCast(target))) != 0) : (target += 1)
            {}
            const full_lvl = (part.active_mask & (@as(u16, 1) << @intCast(target))) != 0;
            const merge_limit: usize = if (full_lvl) target + 1 else target;
            var readers: [fp_max_levels]RunReader = undefined;
            var reader_count: usize = 0;
            defer for (readers[0..reader_count]) |*rd| rd.deinit(gpa);
            for (0..merge_limit) |lvl| {
                if ((part.active_mask & (@as(u16, 1) << @intCast(lvl))) == 0) continue;
                const r = &part.runs[lvl];
                readers[reader_count] = if (r.file) |f|
                    try RunReader.init_borrowed(gpa, ctx.io, f)
                else
                    try RunReader.init(gpa, ctx.io, ctx.dir_path, part_id, r.gen);
                reader_count += 1;
            }
            try obsolete.ensureUnusedCapacity(gpa, reader_count);
            const new_gen = ctx.next_gen.*;
            ctx.next_gen.* += 1;
            var writer = try RunWriter.init(
                gpa,
                ctx.io,
                ctx.dir_path,
                part_id,
                new_gen,
                ctx.durable,
            );
            defer writer.deinit(gpa);
            try kway_merge(gpa, sorted_in, readers[0..reader_count], &writer);
            var new_meta = try writer.finish(gpa, new_gen, ctx.fd_pool.cap > 0);
            const new_file = new_meta.file;
            new_meta.file = null;
            for (readers[0..reader_count]) |*rd| rd.deinit(gpa);
            reader_count = 0;
            var mi: usize = 0;
            while (mi < merge_limit) : (mi += 1) {
                if ((part.active_mask & (@as(u16, 1) << @intCast(mi))) == 0) continue;
                const old = &part.runs[mi];
                ctx.fd_pool.release_fd(ctx.io, old);
                obsolete.appendAssumeCapacity(.{ .part = part_id, .gen = old.gen });
                part.count -= old.count;
                ctx.on_disk_count.* -= old.count;
                part.active_mask &= ~(@as(u16, 1) << @intCast(mi));
                old.deinit(gpa);
            }
            assert(part.runs[target].count == 0);
            part.runs[target] = new_meta;
            part.active_mask |= @as(u16, 1) << @intCast(target);
            part.count += new_meta.count;
            ctx.on_disk_count.* += new_meta.count;
            if (new_file) |f| ctx.fd_pool.install_fd(ctx.io, ctx.parts, &part.runs[target], f);
        }

        pub fn spill_buckets(
            ctx: SpillCtx,
            gpa: Allocator,
            incoming: []const Entry,
            obsolete: *std.ArrayList(ObsoleteRun),
        ) StoreError!void {
            assert(ctx.dir_path.len > 0);
            assert(incoming.len > 0);
            var counts: [fp_num_partitions]u32 = @splat(0);
            for (incoming) |item| counts[util.fp_partition(Spec.entry_fp(item))] += 1;
            var starts: [fp_num_partitions + 1]usize = undefined;
            starts[0] = 0;
            for (0..fp_num_partitions) |p| starts[p + 1] = starts[p] + counts[p];
            assert(starts[fp_num_partitions] == incoming.len);
            const bucketed = try gpa.alloc(Entry, incoming.len);
            defer gpa.free(bucketed);
            var cursors: [fp_num_partitions]usize = starts[0..fp_num_partitions].*;
            for (incoming) |item| {
                const p = util.fp_partition(Spec.entry_fp(item));
                bucketed[cursors[p]] = item;
                cursors[p] += 1;
            }
            for (0..fp_num_partitions) |p| {
                const slice = bucketed[starts[p]..starts[p + 1]];
                if (slice.len == 0) continue;
                std.sort.heap(Entry, slice, {}, Spec.less_ctx);
                try merge_partition(ctx, gpa, @intCast(p), slice, obsolete);
            }
        }

        pub fn bloom_may_contain(
            parts: *const [fp_num_partitions]Partition,
            on_disk_count: u64,
            bloom_bit_mask: u64,
            fp: value.Fp128,
        ) bool {
            assert(bloom_bit_mask > 0);
            if (on_disk_count == 0) return false;
            const p = util.fp_partition(fp);
            if (parts[p].active_mask == 0) return false;
            return util.bloom_test(parts[p].bloom, fp, bloom_bit_mask);
        }

        pub const Storage = struct {
            io: std.Io,
            dir_path: []u8,
            cache: []CacheSlot,
            cache_mask: usize,
            bloom_bit_mask: u64,
            fd_pool: FdPool,
            parts: [fp_num_partitions]Partition = @splat(.{}),

            pub fn free_on_err(self: *Storage, gpa: Allocator) void {
                assert(self.dir_path.len > 0);
                for (&self.parts) |*p| if (p.bloom.len > 0) gpa.free(p.bloom);
                gpa.free(self.cache);
                gpa.free(self.dir_path);
            }
        };

        pub fn init_storage(
            gpa: Allocator,
            io_opt: ?std.Io,
            dir_path: []const u8,
            budget: util.FpBudget,
        ) StoreError!Storage {
            assert(dir_path.len > 0);
            assert(std.math.isPowerOfTwo(budget.bloom_words_per_part));
            if (comptime fmt.is_wasm) return error.Unsupported;
            const io = io_opt orelse return error.Unsupported;
            mem_util.ensure_dir_path(io, dir_path) catch return error.IoError;
            const owned_dir = try gpa.dupe(u8, dir_path);
            errdefer gpa.free(owned_dir);
            const cache_len = @max(budget.cache_slots, fp_num_partitions * 4);
            assert(std.math.isPowerOfTwo(cache_len));
            const cache = try gpa.alloc(CacheSlot, cache_len);
            errdefer gpa.free(cache);
            for (cache) |*sl| sl.valid = false;
            var st: Storage = .{
                .io = io,
                .dir_path = owned_dir,
                .cache = cache,
                .cache_mask = cache_len - 1,
                .bloom_bit_mask = @as(u64, budget.bloom_words_per_part) * 64 - 1,
                .fd_pool = FdPool.init(),
            };
            try alloc_part_blooms(gpa, &st.parts, budget.bloom_words_per_part);
            return st;
        }

        pub fn deinit_parts(
            io: std.Io,
            gpa: Allocator,
            dir_path: []const u8,
            parts: *[fp_num_partitions]Partition,
            fd_pool: *FdPool,
            pinned_gens: ?*const std.AutoHashMapUnmanaged(u64, u8),
        ) void {
            assert(dir_path.len > 0);
            if (comptime fmt.is_wasm) return;
            for (parts, 0..) |*p, pi| {
                for (&p.runs) |*r| {
                    fd_pool.release_fd(io, r);
                    const pinned = if (pinned_gens) |pg| pg.contains(r.gen) else false;
                    if (r.count > 0 and !pinned) {
                        var nb: [36]u8 = undefined;
                        const name = Spec.run_filename(&nb, @intCast(pi), r.gen);
                        delete_dir_file(io, gpa, dir_path, name);
                    }
                    r.deinit(gpa);
                }
                if (p.bloom.len > 0) gpa.free(p.bloom);
            }
            assert(fd_pool.open_count == 0);
        }

        pub fn cleanup_obsolete(
            io: std.Io,
            gpa: Allocator,
            dir_path: []const u8,
            cache: []CacheSlot,
            obsolete: []const ObsoleteRun,
            pinned_gens: ?*const std.AutoHashMapUnmanaged(u64, u8),
        ) void {
            assert(dir_path.len > 0);
            assert(cache.len > 0);
            for (obsolete) |ob| {
                for (cache) |*sl| {
                    if (sl.valid and sl.part == ob.part and sl.gen == ob.gen) sl.valid = false;
                }
                const pinned = if (pinned_gens) |pg| pg.contains(ob.gen) else false;
                if (!pinned) {
                    var nb: [36]u8 = undefined;
                    delete_dir_file(io, gpa, dir_path, Spec.run_filename(&nb, ob.part, ob.gen));
                }
            }
        }
    };
}

const Fp128Spec = struct {
    pub const Entry = value.Fp128;
    pub const rec_bytes: usize = 16;
    pub const per_chunk: usize = fp_per_chunk;
    pub const file_kind: FileKind = .fp_partition;
    pub const track_chunk_maxs: bool = false;
    pub const zero_entry: Entry = .zero;

    pub inline fn entry_fp(e: Entry) value.Fp128 {
        return e;
    }

    pub inline fn entry_lt(a: Entry, b: Entry) bool {
        return util.fp_lt(a, b);
    }

    pub inline fn entry_eql(a: Entry, b: Entry) bool {
        return a.eql(b);
    }

    pub fn less_ctx(_: void, a: Entry, b: Entry) bool {
        assert(@sizeOf(Entry) == 16);
        assert(rec_bytes == 16);
        return util.fp_lt(a, b);
    }

    pub fn encode_at(raw: []u8, slot: usize, e: Entry) void {
        util.encode_fp_at(raw, slot, e);
    }

    pub fn decode_payload(raw: []const u8, out: []Entry) void {
        util.decode_fp_payload(raw, out);
    }

    pub fn run_filename(buf: *[36]u8, part: u8, gen: u64) []const u8 {
        var b32: [32]u8 = undefined;
        const name = util.fp_run_filename(&b32, part, gen);
        @memcpy(buf[0..name.len], name);
        return buf[0..name.len];
    }
};

pub const FpRuns = RunEngine(Fp128Spec);
pub const FpRunMeta = FpRuns.RunMeta;
pub const FpRunWriter = FpRuns.RunWriter;
pub const FpRunReader = FpRuns.RunReader;
pub const FpCacheSlot = FpRuns.CacheSlot;
pub const FpPartition = FpRuns.Partition;
pub const kway_merge_runs = FpRuns.kway_merge;

pub const BatchQuery = struct {
    fp: value.Fp128,
    out_idx: u32,
};

pub fn batch_query_lt(_: void, a: BatchQuery, b: BatchQuery) bool {
    assert(@sizeOf(BatchQuery) >= 20);
    assert(fp_num_partitions == 64);
    return util.fp_lt(a.fp, b.fp);
}

pub const LookupScratch = struct {
    raw: *[fp_chunk_size]u8,
    fps: *[fp_per_chunk]value.Fp128,

    pub fn init(gpa: Allocator) error{OutOfMemory}!LookupScratch {
        const raw = try gpa.create([fp_chunk_size]u8);
        errdefer gpa.destroy(raw);
        const fps = try gpa.create([fp_per_chunk]value.Fp128);
        assert(raw.len == fp_chunk_size);
        assert(fps.len == fp_per_chunk);
        return .{ .raw = raw, .fps = fps };
    }

    pub fn deinit(self: *LookupScratch, gpa: Allocator) void {
        assert(self.raw.len == fp_chunk_size);
        assert(self.fps.len == fp_per_chunk);
        gpa.destroy(self.raw);
        gpa.destroy(self.fps);
    }
};

/// Sorts `queries` by canonical `(hi, lo)` order and computes per-partition slice boundaries.
pub fn sort_and_bucket_queries(
    queries: []BatchQuery,
    starts: *[fp_num_partitions + 1]usize,
) void {
    assert(fp_num_partitions == 64);
    assert(starts.len == fp_num_partitions + 1);
    std.sort.heap(BatchQuery, queries, {}, batch_query_lt);
    var p: usize = 0;
    var i: usize = 0;
    while (p < fp_num_partitions) : (p += 1) {
        starts[p] = i;
        while (i < queries.len and util.fp_partition(queries[i].fp) == p) : (i += 1) {}
    }
    starts[fp_num_partitions] = i;
    assert(i == queries.len);
}
