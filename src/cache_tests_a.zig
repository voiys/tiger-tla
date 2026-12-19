//! Unit tests and shared fixtures for `cache.zig` (part A: keying, Stage 1/2 IO, pruning).
const std = @import("std");
const assert = std.debug.assert;
const cache = @import("cache.zig");
const general_bfs = @import("general_bfs.zig");
const test_support = @import("test_support.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const testing = std.testing;
const Blake3 = std.crypto.hash.Blake3;
const ValueId = value.ValueId;
const is_wasm = cache.is_wasm;
const Digest = cache.Digest;
const ModuleSlice = cache.ModuleSlice;
const MissReason = cache.MissReason;
const WriteStatus = cache.WriteStatus;
const Stage1Entry = cache.Stage1Entry;
const Stage2Entry = cache.Stage2Entry;
const envelope_header_len = cache.envelope_header_len;
const max_cache_file_bytes = cache.max_cache_file_bytes;
const compute_keys = cache.compute_keys;
const compute_invariant_digests = cache.compute_invariant_digests;
const free_invariant_digests = cache.free_invariant_digests;
const digest_eql = cache.digest_eql;
const entry_filename = cache.entry_filename;
const join_path = cache.join_path;
const encode_envelope = cache.encode_envelope;
const decode_envelope = cache.decode_envelope;
const put_stage1 = cache.put_stage1;
const get_stage1 = cache.get_stage1;
const put_stage2 = cache.put_stage2;
const get_stage2 = cache.get_stage2;
const prune_cache = cache.prune_cache;
const recheck_invariants_from_stage2 = cache.recheck_invariants_from_stage2;

pub const spec_base =
    \\---- MODULE CacheCounter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Next == (x < 3 /\ x' = x + 1 /\ y' = y) \/ (y < 2 /\ y' = y + 1 /\ x' = x)
    \\Safe == x <= 3 /\ y <= 2
    \\SafeAlt == x + y <= 5
    \\Tight == x <= 1
    \\====
;

pub const spec_edited_inv =
    \\---- MODULE CacheCounter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Next == (x < 3 /\ x' = x + 1 /\ y' = y) \/ (y < 2 /\ y' = y + 1 /\ x' = x)
    \\Safe == x <= 1
    \\SafeAlt == x + y <= 5
    \\Tight == x <= 1
    \\====
;

pub const spec_edited_next =
    \\---- MODULE CacheCounter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y = 0
    \\Next == (x < 4 /\ x' = x + 1 /\ y' = y) \/ (y < 2 /\ y' = y + 1 /\ x' = x)
    \\Safe == x <= 3 /\ y <= 2
    \\====
;

pub const cfg_safe =
    \\INIT Init
    \\NEXT Next
    \\INVARIANT Safe
;

pub const cfg_tight =
    \\INIT Init
    \\NEXT Next
    \\INVARIANT Tight
;

pub const cfg_safe_alt =
    \\INIT Init
    \\NEXT Next
    \\INVARIANT SafeAlt
;

pub const TestCacheDir = struct {
    gpa: std.mem.Allocator,
    tio: test_support.TmpIo,
    dir: []u8,

    pub fn init_in_place(self: *TestCacheDir, gpa: std.mem.Allocator) !void {
        self.gpa = gpa;
        self.tio = test_support.TmpIo.init(gpa);
        errdefer self.tio.deinit();
        self.dir = try self.tio.dir_path(gpa);
        assert(self.dir.len > 0);
        assert(self.dir.len <= std.math.maxInt(u32));
    }

    pub fn io(self: *TestCacheDir) std.Io {
        assert(self.dir.len > 0);
        assert(self.dir.len <= std.math.maxInt(u32));
        return self.tio.io();
    }

    pub fn deinit(self: *TestCacheDir) void {
        assert(self.dir.len > 0);
        assert(self.dir.len <= std.math.maxInt(u32));
        self.gpa.free(self.dir);
        self.tio.deinit();
    }
};

test "cache: BLAKE3 key canonicalization, Stage 1 invalidation, and Stage 2 invariance" {
    const gpa = testing.allocator;
    const mods_ab = [_]ModuleSlice{
        .{ .name = "B", .bytes = spec_base },
        .{ .name = "A", .bytes = "---- MODULE A ----\n====" },
    };
    const mods_ba = [_]ModuleSlice{
        .{ .name = "A", .bytes = "---- MODULE A ----\n====" },
        .{ .name = "B", .bytes = spec_base },
    };
    const k_ab = try compute_keys(gpa, &.{ .modules = &mods_ab, .cfg_bytes = cfg_safe });
    const k_ba = try compute_keys(gpa, &.{ .modules = &mods_ba, .cfg_bytes = cfg_safe });
    try testing.expect(digest_eql(k_ab.stage1, k_ba.stage1));
    try testing.expect(digest_eql(k_ab.stage2, k_ba.stage2));
    try testing.expect(digest_eql(k_ab.invariants, k_ba.invariants));

    const mod_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const k_safe = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_safe });
    const k_tight = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_tight });
    // Editing INVARIANT in .cfg invalidates Stage 1 and invariants hash, but HITS Stage 2!
    try testing.expect(!digest_eql(k_safe.stage1, k_tight.stage1));
    try testing.expect(!digest_eql(k_safe.invariants, k_tight.invariants));
    try testing.expect(digest_eql(k_safe.stage2, k_tight.stage2));

    // Editing only an invariant body in .tla also invalidates Stage 1 but HITS Stage 2!
    const mod_inv = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_edited_inv }};
    const k_inv_edit = try compute_keys(gpa, &.{ .modules = &mod_inv, .cfg_bytes = cfg_safe });
    try testing.expect(!digest_eql(k_safe.stage1, k_inv_edit.stage1));
    try testing.expect(!digest_eql(k_safe.invariants, k_inv_edit.invariants));
    try testing.expect(digest_eql(k_safe.stage2, k_inv_edit.stage2));

    // Editing Next invalidates BOTH Stage 1 and Stage 2!
    const mod_next = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_edited_next }};
    const k_next_edit = try compute_keys(gpa, &.{ .modules = &mod_next, .cfg_bytes = cfg_safe });
    try testing.expect(!digest_eql(k_safe.stage1, k_next_edit.stage1));
    try testing.expect(!digest_eql(k_safe.stage2, k_next_edit.stage2));

    // Changing semantics options invalidates Stage 1.
    const k_por = try compute_keys(gpa, &.{
        .modules = &mod_base,
        .cfg_bytes = cfg_safe,
        .options = .{ .por = true },
    });
    try testing.expect(!digest_eql(k_safe.stage1, k_por.stage1));
    try testing.expect(!digest_eql(k_safe.stage2, k_por.stage2));

    const k_w4 = try compute_keys(gpa, &.{
        .modules = &mod_base,
        .cfg_bytes = cfg_safe,
        .options = .{ .workers = 4 },
    });
    try testing.expect(!digest_eql(k_safe.stage1, k_w4.stage1));
    try testing.expect(!digest_eql(k_safe.stage2, k_w4.stage2));
}

test "cache: per-invariant closure digests and Stage 2 deadlock keying" {
    const gpa = testing.allocator;
    const src_a =
        \\---- MODULE D ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Lim == 2
        \\A == x <= Lim
        \\B == x >= 0
        \\====
    ;
    const src_b = "---- MODULE D ----\nEXTENDS Naturals\nVARIABLE x\nInit == x = 0\n" ++
        "Next == x' = (x + 1) % 3\nLim == 3\nA == x <= Lim\nB == x >= 0\n====";
    const cfg = "INIT Init\nNEXT Next\nINVARIANT A\nINVARIANT B\n";
    const ma = [_]ModuleSlice{.{ .name = "D", .bytes = src_a }};
    const mb = [_]ModuleSlice{.{ .name = "D", .bytes = src_b }};
    const da = try compute_invariant_digests(gpa, &.{ .modules = &ma, .cfg_bytes = cfg });
    defer free_invariant_digests(gpa, da);
    const db = try compute_invariant_digests(gpa, &.{ .modules = &mb, .cfg_bytes = cfg });
    defer free_invariant_digests(gpa, db);
    try testing.expectEqual(@as(usize, 2), da.len);
    try testing.expectEqualStrings("A", da[0].name);
    // Editing Lim (reachable from A only) changes A's digest and leaves B's alone.
    try testing.expect(!digest_eql(da[0].digest, db[0].digest));
    try testing.expect(digest_eql(da[1].digest, db[1].digest));
    // Effective deadlock checking is part of the Stage 2 (state space) key.
    const k_dl = try compute_keys(gpa, &.{ .modules = &ma, .cfg_bytes = cfg });
    const k_nodl = try compute_keys(gpa, &.{
        .modules = &ma,
        .cfg_bytes = cfg,
        .options = .{ .check_deadlock = false },
    });
    try testing.expect(!digest_eql(k_dl.stage2, k_nodl.stage2));
}

test "cache: Stage 1 put/get hit/miss and .tla/.cfg invalidation" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var tc: TestCacheDir = undefined;
    try tc.init_in_place(gpa);
    defer tc.deinit();
    const io = tc.io();

    const mod_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const keys = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_safe });
    const miss0 = try get_stage1(gpa, io, tc.dir, keys.stage1);
    try testing.expectEqual(MissReason.not_found, miss0.miss);

    var entry: Stage1Entry = .{
        .status = .invariant,
        .generated = 24,
        .distinct = 12,
        .depth = 5,
        .init_generated = 1,
        .init_distinct = 1,
        .violated_name = try gpa.dupe(u8, "Tight"),
        .message = try gpa.dupe(u8, "Invariant Tight violated."),
        .trace_summary = try gpa.dupe(u8, "State 1: x = 0"),
        .invariants_hash = keys.invariants,
    };
    defer entry.deinit(gpa);

    const ws = try put_stage1(gpa, io, tc.dir, keys.stage1, &entry);
    try testing.expectEqual(WriteStatus.written, ws);

    const hit_res = try get_stage1(gpa, io, tc.dir, keys.stage1);
    var got = switch (hit_res) {
        .hit => |e| e,
        .miss => return error.UnexpectedMiss,
    };
    defer got.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, got.status);
    try testing.expectEqual(@as(u64, 24), got.generated);
    try testing.expectEqual(@as(u64, 12), got.distinct);
    try testing.expectEqual(@as(u32, 5), got.depth);
    try testing.expectEqualStrings("Tight", got.violated_name.?);
    try testing.expectEqualStrings("State 1: x = 0", got.trace_summary.?);
    try testing.expect(digest_eql(keys.invariants, got.invariants_hash));

    // Edited .cfg produces a clean Stage 1 miss.
    const keys_edit = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_tight });
    const miss_edit = try get_stage1(gpa, io, tc.dir, keys_edit.stage1);
    try testing.expectEqual(MissReason.not_found, miss_edit.miss);
}

test "cache: Stage 2 invariant-only edit re-checks cached states without re-running BFS" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var tc: TestCacheDir = undefined;
    try tc.init_in_place(gpa);
    defer tc.deinit();
    const io = tc.io();

    // 1. First run: BFS explores Counter with Safe invariant and populates Stage 2 cache.
    var m1: test_support.TestModel = undefined;
    try m1.init_loaded_in_place(gpa, spec_base, cfg_safe);
    defer m1.deinit(gpa);
    var bfs_rows: std.ArrayList(ValueId) = .empty;
    defer bfs_rows.deinit(gpa);
    var bfs_res = try general_bfs.run_general_bfs_with_rows(
        gpa,
        &m1.env,
        .{ .check_deadlock = false },
        null,
        &bfs_rows,
    );
    defer bfs_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, bfs_res.status);
    try testing.expectEqual(@as(u64, 12), bfs_res.distinct);

    const mod_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const keys_safe = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_safe });
    var st2 = (try Stage2Entry.from_rows(gpa, &m1.env, .{
        .generated = bfs_res.generated,
        .distinct = bfs_res.distinct,
        .depth = bfs_res.depth,
        .init_generated = bfs_res.init_generated,
        .init_distinct = bfs_res.init_distinct,
    }, bfs_rows.items, &.{})).?;
    defer st2.deinit(gpa);
    try testing.expectEqual(
        WriteStatus.written,
        try put_stage2(gpa, io, tc.dir, keys_safe.stage2, &st2),
    );

    // 2. Edit cfg to INVARIANT Tight -> Stage 1 misses, Stage 2 HITS, finds violation!
    const keys_tight = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_tight });
    try testing.expect(!digest_eql(keys_safe.stage1, keys_tight.stage1));
    try testing.expect(digest_eql(keys_safe.stage2, keys_tight.stage2));

    var m2: test_support.TestModel = undefined;
    try m2.init_loaded_in_place(gpa, spec_base, cfg_tight);
    defer m2.deinit(gpa);
    var hit2 = switch (try get_stage2(gpa, io, tc.dir, keys_tight.stage2)) {
        .hit => |e| e,
        .miss => return error.UnexpectedMiss,
    };
    defer hit2.deinit(gpa);

    var recheck_bad = (try recheck_invariants_from_stage2(gpa, &m2.env, &hit2)) orelse
        return error.UnexpectedNull;
    defer recheck_bad.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, recheck_bad.status);
    try testing.expectEqualStrings("Tight", recheck_bad.violated_name.?);
    try testing.expectEqual(@as(u64, 12), recheck_bad.distinct);

    // 3. Edit cfg to INVARIANT SafeAlt -> Stage 2 HITS and passes directly!
    var m3: test_support.TestModel = undefined;
    try m3.init_loaded_in_place(gpa, spec_base, cfg_safe_alt);
    defer m3.deinit(gpa);
    var recheck_ok = (try recheck_invariants_from_stage2(gpa, &m3.env, &hit2)) orelse
        return error.UnexpectedNull;
    defer recheck_ok.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, recheck_ok.status);
    try testing.expectEqual(@as(u64, 12), recheck_ok.distinct);
}

test "cache: corrupt checksum, truncated, and tampered files recover as clean miss" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var tc: TestCacheDir = undefined;
    try tc.init_in_place(gpa);
    defer tc.deinit();
    const io = tc.io();

    const mod_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const keys = try compute_keys(gpa, &.{ .modules = &mod_base, .cfg_bytes = cfg_safe });
    var entry: Stage1Entry = .{ .status = .ok, .generated = 10, .distinct = 5, .depth = 3 };
    defer entry.deinit(gpa);
    try testing.expectEqual(
        WriteStatus.written,
        try put_stage1(gpa, io, tc.dir, keys.stage1, &entry),
    );

    var nb: [80]u8 = undefined;
    const fname = entry_filename(&nb, .stage1, keys.stage1);
    const full = try join_path(gpa, tc.dir, fname);
    defer gpa.free(full);

    // 1. Flip a byte inside the payload -> BLAKE3 footer detects corruption -> clean miss.
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, full, gpa, .limited(max_cache_file_bytes));
    defer gpa.free(raw);
    raw[envelope_header_len] ^= 0xff;
    {
        var f = try std.Io.Dir.cwd().createFile(io, full, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, raw, 0);
    }
    const bad_mac = try get_stage1(gpa, io, tc.dir, keys.stage1);
    try testing.expectEqual(MissReason.corrupt_checksum, bad_mac.miss);

    // 2. Truncate file -> clean miss.
    {
        var f = try std.Io.Dir.cwd().createFile(io, full, .{ .truncate = true });
        defer f.close(io);
        try f.writePositionalAll(io, raw[0..20], 0);
    }
    const trunc = try get_stage1(gpa, io, tc.dir, keys.stage1);
    try testing.expectEqual(MissReason.corrupt_truncated, trunc.miss);

    // 3. In-memory envelope mismatch checks (WASM-safe too).
    const other_key: [32]u8 = @splat(0xab);
    const good_env = try encode_envelope(gpa, .stage1, keys.stage1, 1, "abc");
    defer gpa.free(good_env);
    try testing.expectEqual(
        MissReason.corrupt_key_mismatch,
        decode_envelope(good_env, .stage1, other_key).miss,
    );
    try testing.expectEqual(
        MissReason.corrupt_kind,
        decode_envelope(good_env, .stage2, keys.stage1).miss,
    );
}

test "cache: bounded pruning evicts oldest entries by entry count and byte budget" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var tc: TestCacheDir = undefined;
    try tc.init_in_place(gpa);
    defer tc.deinit();
    const io = tc.io();

    var keys: [5]Digest = undefined;
    var i: u8 = 0;
    while (i < 5) : (i += 1) {
        Blake3.hash(&[_]u8{ 'k', i }, &keys[i], .{});
        var e: Stage1Entry = .{
            .status = .ok,
            .generated = 100 + i,
            .distinct = 50 + i,
            .depth = i,
            .message = try std.fmt.allocPrint(gpa, "entry-{d}-padding-payload-data", .{i}),
        };
        defer e.deinit(gpa);
        try testing.expectEqual(WriteStatus.written, try put_stage1(gpa, io, tc.dir, keys[i], &e));
    }

    // Prune down to max 3 entries -> oldest 2 (keys[0], keys[1]) evicted.
    const st1 = try prune_cache(gpa, io, tc.dir, 3, 1024 * 1024);
    try testing.expectEqual(@as(u32, 2), st1.entries_removed);
    try testing.expectEqual(@as(u32, 3), st1.entries_remaining);
    try testing.expectEqual(MissReason.not_found, (try get_stage1(gpa, io, tc.dir, keys[0])).miss);
    try testing.expectEqual(MissReason.not_found, (try get_stage1(gpa, io, tc.dir, keys[1])).miss);
    var kept2 = (try get_stage1(gpa, io, tc.dir, keys[4])).hit;
    defer kept2.deinit(gpa);
    try testing.expectEqual(@as(u64, 104), kept2.generated);

    // Prune further by byte budget down to one entry size -> 2 more evicted, 1 newest kept.
    const one_entry_budget = st1.bytes_remaining / 3;
    const st2 = try prune_cache(gpa, io, tc.dir, 100, one_entry_budget);
    try testing.expectEqual(@as(u32, 2), st2.entries_removed);
    try testing.expectEqual(@as(u32, 1), st2.entries_remaining);
    try testing.expect(st2.bytes_remaining <= one_entry_budget);
    var newest = (try get_stage1(gpa, io, tc.dir, keys[4])).hit;
    defer newest.deinit(gpa);
    try testing.expectEqual(@as(u64, 104), newest.generated);
}
