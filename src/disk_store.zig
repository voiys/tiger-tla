//! Pure-TigerStyle checksummed 64 KiB disk store, iterative TLA+ value codec,
//! disk-backed BFS frontier streaming (`-store`), and atomic checkpoint/recovery
//! (`-checkpoint` / `-recover`).
//!
//! Zero external dependencies. Zero recursion (bounded explicit stacks only).
//! Filesystem I/O is cleanly gated out on `wasm32-freestanding` (0 host imports),
//! while the chunk framing and value codec remain usable and testable everywhere.
const disk_store_codec = @import("disk_store_codec.zig");
const disk_store_format = @import("disk_store_format.zig");
const disk_store_io = @import("disk_store_io.zig");
const disk_store_fp_util = @import("disk_store_fp_util.zig");
const intern = @import("intern.zig");
const std = @import("std");
const test_support = @import("test_support.zig");
const value = @import("value.zig");
const disk_store_fp_run = @import("disk_store_fp_run.zig");
const disk_store_fp = @import("disk_store_fp.zig");
const disk_store_trace = @import("disk_store_trace.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const join_path = disk_store_io.join_path;

pub const is_wasm = disk_store_format.is_wasm;
pub const file_magic = disk_store_format.file_magic;
pub const file_header_len = disk_store_format.file_header_len;
pub const chunk_size = disk_store_format.chunk_size;
pub const chunk_header_len = disk_store_format.chunk_header_len;
pub const chunk_payload_max = disk_store_format.chunk_payload_max;
pub const FileKind = disk_store_format.FileKind;
pub const fp_num_partitions = disk_store_format.fp_num_partitions;
pub const fp_max_levels = disk_store_format.fp_max_levels;
pub const fp_chunk_size = disk_store_format.fp_chunk_size;
pub const fp_chunk_payload_max = disk_store_format.fp_chunk_payload_max;
pub const fp_per_chunk = disk_store_format.fp_per_chunk;
pub const trace_rec_bytes = disk_store_format.trace_rec_bytes;
pub const trace_per_chunk = disk_store_format.trace_per_chunk;
pub const StoreError = disk_store_format.StoreError;
pub const put_u8 = disk_store_format.put_u8;
pub const put_u32 = disk_store_format.put_u32;
pub const put_i32 = disk_store_format.put_i32;
pub const put_u64 = disk_store_format.put_u64;
pub const put_i64 = disk_store_format.put_i64;
pub const put_bytes = disk_store_format.put_bytes;
pub const Cursor = disk_store_format.Cursor;
pub const encode_chunks = disk_store_format.encode_chunks;
pub const decode_chunks = disk_store_format.decode_chunks;
pub const encode_value = disk_store_codec.encode_value;
pub const decode_value = disk_store_codec.decode_value;
pub const encode_row = disk_store_codec.encode_row;
pub const decode_row = disk_store_codec.decode_row;
pub const write_atomic_file = disk_store_io.write_atomic_file;
pub const read_verified_file = disk_store_io.read_verified_file;
pub const level_filename = disk_store_io.level_filename;
pub const delete_level_file = disk_store_io.delete_level_file;
pub const small_level_cached = disk_store_io.small_level_cached;
pub const DiskLevelWriter = disk_store_io.DiskLevelWriter;
pub const DiskLevelReader = disk_store_io.DiskLevelReader;
pub const FpBudget = disk_store_fp_util.FpBudget;
pub const compute_fp_budget = disk_store_fp_util.compute_fp_budget;
pub const fp_partition = disk_store_fp_util.fp_partition;
pub const fp_lt = disk_store_fp_util.fp_lt;
pub const fp_run_filename = disk_store_fp_util.fp_run_filename;
pub const FpRunMeta = disk_store_fp_run.FpRunMeta;
pub const BatchQuery = disk_store_fp_run.BatchQuery;
pub const LookupScratch = disk_store_fp_run.LookupScratch;
pub const sort_and_bucket_queries = disk_store_fp_run.sort_and_bucket_queries;
pub const DiskFpStore = disk_store_fp.DiskFpStore;
pub const TraceRec = disk_store_trace.TraceRec;
pub const DiskTraceLog = disk_store_trace.DiskTraceLog;
pub const FpIdPair = @import("disk_store_fp_id.zig").FpIdPair;
pub const DiskFpIdStore = @import("disk_store_fp_id.zig").DiskFpIdStore;
pub const DiskRowStore = @import("disk_store_rows.zig").DiskRowStore;

// ==================================================================== Unit tests

test "disk_store: 64 KiB chunk framing round-trips and detects bit flips & truncation" {
    const testing = std.testing;
    const gpa = testing.allocator;
    // Span > 2 full 64 KiB chunks (~150 KiB).
    const payload = try gpa.alloc(u8, 150_000);
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i *% 131 +% 7);

    var framed: std.ArrayList(u8) = .empty;
    defer framed.deinit(gpa);
    try encode_chunks(gpa, .checkpoint, payload, &framed);

    var decoded: std.ArrayList(u8) = .empty;
    defer decoded.deinit(gpa);
    try decode_chunks(gpa, .checkpoint, framed.items, &decoded);
    try testing.expectEqualSlices(u8, payload, decoded.items);

    // Wrong kind rejected.
    decoded.clearRetainingCapacity();
    try testing.expectError(
        error.BadMagic,
        decode_chunks(gpa, .frontier_level, framed.items, &decoded),
    );

    // Single-bit flip in chunk 1 payload rejected.
    framed.items[chunk_size + 50] ^= 0x04;
    decoded.clearRetainingCapacity();
    try testing.expectError(
        error.CorruptChunk,
        decode_chunks(gpa, .checkpoint, framed.items, &decoded),
    );
    framed.items[chunk_size + 50] ^= 0x04;

    // Truncated stream rejected.
    decoded.clearRetainingCapacity();
    try testing.expectError(
        error.TruncatedStream,
        decode_chunks(gpa, .checkpoint, framed.items[0 .. framed.items.len - 4], &decoded),
    );
}

test "disk_store: iterative value codec round-trips nested TLA+ values without leaks" {
    const testing = std.testing;
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    const s_a = try strings.intern(gpa, "alpha");
    const s_b = try strings.intern(gpa, "beta");
    const m1 = try pool.mk_model(try strings.intern(gpa, "p1"));
    const tm1 = try pool.mk_model(try strings.intern(gpa, "T_1"));
    const iv = try pool.mk_interval(-5, 10);
    const sub = try pool.mk_subset(iv);
    const tup = try pool.mk_tuple(&.{
        try pool.mk_int(-42),
        pool.mk_bool(true),
        try pool.mk_str_text("hello-世界"),
        m1,
        tm1,
    });
    const rec = try pool.mk_record(&.{ s_a, s_b }, &.{ tup, sub });
    const fcn = try pool.mk_fcn_pairs(
        &.{ try pool.mk_int(1), try pool.mk_int(2) },
        &.{ rec, try pool.mk_set(&.{ try pool.mk_int(7), try pool.mk_int(3) }) },
    );

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try encode_value(gpa, &pool, fcn, &buf);
    var cur: Cursor = .{ .data = buf.items };
    const dec = try decode_value(gpa, &pool, &cur);
    try testing.expectEqual(buf.items.len, cur.pos);
    try testing.expect(try pool.value_eq(fcn, dec));
}

test "disk_store: streaming DiskLevelWriter and DiskLevelReader cross 64 KiB boundary" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    const io = tmp.io();

    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    const dir = try tmp.dir_path(gpa);
    defer gpa.free(dir);
    var writer = try DiskLevelWriter.init(gpa, io, dir, 3);
    errdefer writer.deinit(gpa);
    const total_rows: u32 = 2500;
    var i: u32 = 0;
    while (i < total_rows) : (i += 1) {
        const s = try std.fmt.allocPrint(gpa, "state-payload-{d:0>6}-abcdefghijklmno", .{i});
        defer gpa.free(s);
        const row = [_]ValueId{
            try pool.mk_int(@intCast(i)),
            try pool.mk_str_text(s),
        };
        try writer.append_row(gpa, &pool, &row);
    }
    try writer.finish();
    try testing.expect(writer.chunk_idx >= 2);
    writer.deinit(gpa);

    var reader = try DiskLevelReader.init(gpa, io, dir, 3);
    defer reader.deinit(gpa);
    var read_n: u32 = 0;
    var out_row: [2]ValueId = undefined;
    while (try reader.next_row(gpa, &pool, 2, &out_row)) : (read_n += 1) {
        try testing.expectEqual(@as(i64, @intCast(read_n)), pool.int_of(out_row[0]));
    }
    try testing.expectEqual(total_rows, read_n);
    delete_level_file(gpa, io, dir, 3);
}

const TestDirStore = struct {
    tmp: test_support.TmpIo,
    dir: []u8,
    store: DiskFpStore,

    fn init(gpa: std.mem.Allocator, threshold: u32) !TestDirStore {
        std.debug.assert(threshold > 0);
        var tmp = test_support.TmpIo.init(gpa);
        errdefer tmp.deinit();
        const dir = try tmp.dir_path(gpa);
        errdefer gpa.free(dir);
        const store = try DiskFpStore.init(gpa, tmp.io(), dir, compute_fp_budget(0, threshold));
        return .{ .tmp = tmp, .dir = dir, .store = store };
    }

    fn deinit_all(self: *TestDirStore, gpa: std.mem.Allocator, with_store: bool) void {
        std.debug.assert(self.dir.len > 0);
        if (with_store) self.store.deinit(gpa);
        gpa.free(self.dir);
        self.tmp.deinit();
    }
};

test "disk_store: DiskFpStore spill, LSM merge-compaction, fp == 0, and batch lookup" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var ctx = try TestDirStore.init(gpa, 64);
    defer ctx.deinit_all(gpa, true);
    const store = &ctx.store;

    // Spill 7 rounds (triggers L0, L1, L2 binary-carry merges) including Fp128.zero & duplicates,
    // plus > 4095 entries in partition 0 to span multiple 64 KiB chunks.
    var all: std.ArrayList(value.Fp128) = .empty;
    defer all.deinit(gpa);
    var prng = std.Random.DefaultPrng.init(0x5eed_cafe);
    const rng = prng.random();

    var round: usize = 0;
    while (round < 7) : (round += 1) {
        var batch: std.ArrayList(value.Fp128) = .empty;
        defer batch.deinit(gpa);
        if (round == 0 or round == 3) try batch.append(gpa, .zero);
        var j: usize = 0;
        while (j < 800) : (j += 1) {
            const fp: value.Fp128 = .{
                .lo = rng.int(u64),
                // Half into partition 0 (> 4095 total to cross 64 KiB chunk boundary), half random.
                .hi = if (j < 650) rng.int(u64) & ((@as(u64, 1) << 58) - 1) else rng.int(u64),
            };
            try batch.append(gpa, fp);
            try all.append(gpa, fp);
        }
        // Inject intentional duplicate from earlier round.
        if (all.items.len > 10) try batch.append(gpa, all.items[5]);
        try store.spill_unsorted(gpa, batch.items);
    }

    try testing.expect(store.parts[0].count > fp_per_chunk);
    try testing.expect(try store.contains(gpa, .zero));
    try testing.expectEqual(store.on_disk_count, try store.verify_all(gpa));

    // Verify every spilled fingerprint hits via both point contains and lookup_batch.
    const queries = try gpa.alloc(BatchQuery, all.items.len + 201);
    defer gpa.free(queries);
    const hits = try gpa.alloc(bool, queries.len);
    defer gpa.free(hits);
    @memset(hits, false);
    for (all.items, 0..) |fp, idx| {
        queries[idx] = .{ .fp = fp, .out_idx = @intCast(idx) };
    }
    queries[all.items.len] = .{ .fp = .zero, .out_idx = @intCast(all.items.len) };
    for (0..200) |k| {
        const miss_fp: value.Fp128 = .{ .lo = 0xdead_beef_0000 +% k, .hi = 0xfeed_face_0000 +% k };
        queries[all.items.len + 1 + k] = .{
            .fp = miss_fp,
            .out_idx = @intCast(all.items.len + 1 + k),
        };
    }
    try store.lookup_batch(gpa, queries, hits);
    for (0..all.items.len + 1) |idx| try testing.expect(hits[idx]);
    for (0..200) |k| {
        try testing.expect(!hits[all.items.len + 1 + k]);
        const miss_fp: value.Fp128 = .{ .lo = 0xdead_beef_0000 +% k, .hi = 0xfeed_face_0000 +% k };
        try testing.expect(!try store.contains(gpa, miss_fp));
    }
    store.clear_cache();
    try testing.expect(try store.contains(gpa, all.items[0]));
    try testing.expect(try store.contains(gpa, .zero));
}

test "disk_store: DiskFpStore detects single-bit flip & truncation on partition and manifest" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var ctx = try TestDirStore.init(gpa, 32);
    defer ctx.deinit_all(gpa, false);
    const io = ctx.tmp.io();
    const dir = ctx.dir;
    const budget = ctx.store.budget;
    const store = &ctx.store;
    var batch: [128]value.Fp128 = undefined;
    batch[0] = .zero;
    for (1..batch.len) |i| {
        batch[i] = .{ .lo = @as(u64, i) *% 11400714819323198485, .hi = @as(u64, i) };
    }
    try store.spill_unsorted(gpa, &batch);
    try store.save_checkpoint(gpa, dir);
    const part0_gen = store.parts[0].runs[0].gen;
    store.deinit(gpa);

    // Clean recovery from checkpoint manifest succeeds.
    var rec = try DiskFpStore.open_from_manifest(
        gpa,
        io,
        dir,
        "ckpt_fp_manifest.tgrd",
        dir,
        budget,
        true,
    );
    try testing.expect(try rec.contains(gpa, .zero));
    try testing.expect(try rec.contains(gpa, batch[42]));
    rec.deinit(gpa);

    // Single-bit flip in partition 0 run file -> error.CorruptChunk on open_from_manifest.
    var nb: [32]u8 = undefined;
    const p0_path = try join_path(gpa, dir, fp_run_filename(&nb, 0, part0_gen));
    defer gpa.free(p0_path);
    const p0_orig = try std.Io.Dir.cwd().readFileAlloc(io, p0_path, gpa, .limited(4 << 20));
    defer gpa.free(p0_orig);
    const p0_corrupt = try gpa.dupe(u8, p0_orig);
    defer gpa.free(p0_corrupt);
    p0_corrupt[file_header_len + chunk_header_len + 8] ^= 0x01;
    {
        var f = try std.Io.Dir.cwd().createFile(io, p0_path, .{ .truncate = true });
        try f.writePositionalAll(io, p0_corrupt, 0);
        f.close(io);
    }
    try testing.expectError(
        error.CorruptChunk,
        DiskFpStore.open_from_manifest(gpa, io, dir, "ckpt_fp_manifest.tgrd", dir, budget, true),
    );

    // Truncation in partition 0 run file -> error.TruncatedStream.
    {
        var f = try std.Io.Dir.cwd().createFile(io, p0_path, .{ .truncate = true });
        try f.writePositionalAll(io, p0_orig[0 .. p0_orig.len - 6], 0);
        f.close(io);
    }
    try testing.expectError(
        error.TruncatedStream,
        DiskFpStore.open_from_manifest(gpa, io, dir, "ckpt_fp_manifest.tgrd", dir, budget, true),
    );
    // Restore p0, then flip bit and truncate manifest itself.
    {
        var f = try std.Io.Dir.cwd().createFile(io, p0_path, .{ .truncate = true });
        try f.writePositionalAll(io, p0_orig, 0);
        f.close(io);
    }
    const mf_path = try join_path(gpa, dir, "ckpt_fp_manifest.tgrd");
    defer gpa.free(mf_path);
    const mf_orig = try std.Io.Dir.cwd().readFileAlloc(io, mf_path, gpa, .limited(4 << 20));
    defer gpa.free(mf_orig);
    const mf_corrupt = try gpa.dupe(u8, mf_orig);
    defer gpa.free(mf_corrupt);
    mf_corrupt[mf_corrupt.len / 2] ^= 0x10;
    {
        var f = try std.Io.Dir.cwd().createFile(io, mf_path, .{ .truncate = true });
        try f.writePositionalAll(io, mf_corrupt, 0);
        f.close(io);
    }
    try testing.expectError(
        error.CorruptChunk,
        DiskFpStore.open_from_manifest(gpa, io, dir, "ckpt_fp_manifest.tgrd", dir, budget, true),
    );
    {
        var f = try std.Io.Dir.cwd().createFile(io, mf_path, .{ .truncate = true });
        try f.writePositionalAll(io, mf_orig[0 .. mf_orig.len - 5], 0);
        f.close(io);
    }
    try testing.expectError(
        error.TruncatedStream,
        DiskFpStore.open_from_manifest(gpa, io, dir, "ckpt_fp_manifest.tgrd", dir, budget, true),
    );
}

test "disk_store: 4 KiB FP chunk geometry and streaming write_atomic_file across >64 KiB" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    try testing.expectEqual(@as(usize, 4096), fp_chunk_size);
    try testing.expectEqual(@as(usize, 255), fp_per_chunk);
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    const io = tmp.io();

    const dir = try tmp.dir_path(gpa);
    defer gpa.free(dir);

    const payload = try gpa.alloc(u8, chunk_payload_max * 2 + 12345);
    defer gpa.free(payload);
    for (payload, 0..) |*b, i| b.* = @truncate(i *% 31 +% 7);
    try write_atomic_file(gpa, io, dir, "stream_big.tgrd", .checkpoint, payload);
    const got = try read_verified_file(gpa, io, dir, "stream_big.tgrd", .checkpoint);
    defer gpa.free(got);
    try testing.expectEqualSlices(u8, payload, got);
}

test "disk_store: DiskTraceLog spans 64 KiB chunks, round-trips checkpoints, detects corruption" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    const io = tmp.io();

    const dir = try tmp.dir_path(gpa);
    defer gpa.free(dir);

    var log = try DiskTraceLog.init(gpa, io, dir, "trace.tgrd");
    const total: u32 = trace_per_chunk + 250;
    var i: u32 = 0;
    while (i < total) : (i += 1) {
        try log.append(gpa, .{ .parent = i *% 3, .ordinal = i % 17, .step_act = @intCast(i % 7) });
    }
    try testing.expectEqual(@as(u32, 1), log.flushed_chunks);
    const r0 = try log.get(0);
    try testing.expectEqual(@as(u32, 0), r0.parent);
    const r_mid = try log.get(3000);
    try testing.expectEqual(@as(u32, 9000), r_mid.parent);
    try testing.expectEqual(@as(u32, 3000 % 17), r_mid.ordinal);
    const r_tail = try log.get(total - 1);
    try testing.expectEqual((total - 1) *% 3, r_tail.parent);

    try log.write_checkpoint_snapshot(gpa, dir, "ckpt_trace.tgrd");
    log.deinit(gpa);

    var reloaded = try DiskTraceLog.load_from_checkpoint(
        gpa,
        io,
        dir,
        "ckpt_trace.tgrd",
        dir,
        "trace.tgrd",
        total,
    );
    try testing.expectEqual(@as(u32, 9000), (try reloaded.get(3000)).parent);
    try testing.expectEqual((total - 1) *% 3, (try reloaded.get(total - 1)).parent);
    reloaded.deinit(gpa);

    // Bit-flip on checkpoint trace file detected.
    const tpath = try join_path(gpa, dir, "ckpt_trace.tgrd");
    defer gpa.free(tpath);
    const orig = try std.Io.Dir.cwd().readFileAlloc(io, tpath, gpa, .limited(4 << 20));
    defer gpa.free(orig);
    orig[file_header_len + chunk_header_len + 100] ^= 0x02;
    {
        var f = try std.Io.Dir.cwd().createFile(io, tpath, .{ .truncate = true });
        try f.writePositionalAll(io, orig, 0);
        f.close(io);
    }
    try testing.expectError(
        error.CorruptChunk,
        DiskTraceLog.load_from_checkpoint(
            gpa,
            io,
            dir,
            "ckpt_trace.tgrd",
            dir,
            "trace.tgrd",
            total,
        ),
    );
}

test "disk_store: small frontier levels stay in RAM without creating level files" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var tmp = test_support.TmpIo.init(gpa);
    defer tmp.deinit();
    const io = tmp.io();
    const dir = try tmp.dir_path(gpa);
    defer gpa.free(dir);

    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    const lvl: u32 = 7;
    var writer = try DiskLevelWriter.init(gpa, io, dir, lvl);
    errdefer writer.deinit(gpa);
    var i: u32 = 0;
    while (i < 12) : (i += 1) {
        const row = [_]ValueId{ try pool.mk_int(@intCast(i)), pool.mk_bool((i & 1) != 0) };
        try writer.append_row(gpa, &pool, &row);
    }
    try writer.finish();
    try testing.expectEqual(@as(u32, 0), writer.chunk_idx);
    writer.deinit(gpa);

    try testing.expect(small_level_cached(dir, lvl));
    var nb: [32]u8 = undefined;
    const fpath = try join_path(gpa, dir, level_filename(&nb, lvl));
    defer gpa.free(fpath);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().openFile(io, fpath, .{}));

    // Dual concurrent readers (BFS reader + checkpoint snapshot reader) both read identically.
    var r1 = try DiskLevelReader.init(gpa, io, dir, lvl);
    defer r1.deinit(gpa);
    var r2 = try DiskLevelReader.init(gpa, io, dir, lvl);
    defer r2.deinit(gpa);
    try testing.expect(r1.in_memory);
    try testing.expect(r2.in_memory);
    var cnt1: u32 = 0;
    var out1: [2]ValueId = undefined;
    while (try r1.next_row(gpa, &pool, 2, &out1)) : (cnt1 += 1) {
        try testing.expectEqual(@as(i64, @intCast(cnt1)), pool.int_of(out1[0]));
    }
    var cnt2: u32 = 0;
    var out2: [2]ValueId = undefined;
    while (try r2.next_row(gpa, &pool, 2, &out2)) : (cnt2 += 1) {
        try testing.expectEqual(@as(i64, @intCast(cnt2)), pool.int_of(out2[0]));
    }
    try testing.expectEqual(@as(u32, 12), cnt1);
    try testing.expectEqual(@as(u32, 12), cnt2);

    delete_level_file(gpa, io, dir, lvl);
    try testing.expect(!small_level_cached(dir, lvl));
}

test "disk_store: DiskFpStore bounded open-FD LRU cap, no dead fp_manifest, checkpoint sync" {
    if (comptime is_wasm) return;
    const testing = std.testing;
    const gpa = testing.allocator;
    var ctx = try TestDirStore.init(gpa, 32);
    defer ctx.deinit_all(gpa, false);
    const io = ctx.tmp.io();
    const dir = ctx.dir;
    const budget = ctx.store.budget;
    const store = &ctx.store;

    var all: std.ArrayList(value.Fp128) = .empty;
    defer all.deinit(gpa);
    var prng = std.Random.DefaultPrng.init(0x1702_cafe);
    const rng = prng.random();

    // Populate all 64 partitions across 3 spills (triggers merges + >64 active runs).
    for (0..3) |_| {
        var batch: [256]value.Fp128 = undefined;
        for (&batch, 0..) |*slot, k| {
            const p: u64 = @intCast(k % fp_num_partitions);
            const fp: value.Fp128 = .{
                .lo = rng.int(u64),
                .hi = (p << 58) | (rng.int(u64) & ((@as(u64, 1) << 58) - 1)),
            };
            slot.* = fp;
            try all.append(gpa, fp);
        }
        try store.spill_unsorted(gpa, &batch);
    }

    // Dead per-spill fp_manifest.tgrd is no longer written.
    const dead_mf = try join_path(gpa, dir, "fp_manifest.tgrd");
    defer gpa.free(dead_mf);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().openFile(io, dead_mf, .{}));

    // Bound open run fds to 4 and exercise serial contains + batch lookup + another spill.
    try testing.expect(store.fd_pool.open_count > 4);
    store.set_open_fd_cap(4);
    try testing.expectEqual(@as(u32, 4), store.fd_pool.open_count);
    store.clear_cache();
    for (all.items) |fp| {
        try testing.expect(try store.contains(gpa, fp));
        try testing.expect(store.fd_pool.open_count <= 4);
    }
    const queries = try gpa.alloc(BatchQuery, all.items.len);
    defer gpa.free(queries);
    const hits = try gpa.alloc(bool, all.items.len);
    defer gpa.free(hits);
    @memset(hits, false);
    for (all.items, 0..) |fp, idx| queries[idx] = .{ .fp = fp, .out_idx = @intCast(idx) };
    store.clear_cache();
    try store.lookup_batch(gpa, queries, hits);
    for (hits) |h| try testing.expect(h);
    try testing.expect(store.fd_pool.open_count <= 4);

    // Also test cap == 0 fallback open/close path and durable_runs == true.
    store.set_open_fd_cap(0);
    try testing.expectEqual(@as(u32, 0), store.fd_pool.open_count);
    store.durable_runs = true;
    var extra: [64]value.Fp128 = undefined;
    for (&extra, 0..) |*slot, k| {
        const p: u64 = @intCast(k % fp_num_partitions);
        const mask58: u64 = (@as(u64, 1) << 58) - 1;
        slot.* = .{ .lo = rng.int(u64), .hi = (p << 58) | (rng.int(u64) & mask58) };
        try all.append(gpa, slot.*);
    }
    try store.spill_unsorted(gpa, &extra);
    try testing.expectEqual(@as(u32, 0), store.fd_pool.open_count);
    try testing.expect(try store.contains(gpa, extra[0]));

    // save_checkpoint syncs every active run before writing ckpt_fp_manifest.tgrd.
    try store.save_checkpoint(gpa, dir);
    for (store.parts) |p| {
        var mask = p.active_mask;
        while (mask != 0) {
            const lvl: usize = @intCast(@ctz(mask));
            mask &= mask - 1;
            try testing.expect(p.runs[lvl].synced);
        }
    }
    store.deinit(gpa);

    var rec = try DiskFpStore.open_from_manifest(
        gpa,
        io,
        dir,
        "ckpt_fp_manifest.tgrd",
        dir,
        budget,
        true,
    );
    defer rec.deinit(gpa);
    for (all.items) |fp| try testing.expect(try rec.contains(gpa, fp));
}
