//! Unit tests for `cache.zig` (part B: payload codecs, AST hashing, metadata, multi-module).
const a_tests = @import("cache_tests_a.zig");
const cache = @import("cache.zig");
const general_bfs = @import("general_bfs.zig");
const std = @import("std");
const test_support = @import("test_support.zig");
const types = @import("types.zig");
const value = @import("value.zig");

const testing = std.testing;
const ValueId = value.ValueId;
const is_wasm = cache.is_wasm;
const ModuleSlice = cache.ModuleSlice;
const KeyInput = cache.KeyInput;
const WriteStatus = cache.WriteStatus;
const SemanticsOptions = cache.SemanticsOptions;
const Stage1Entry = cache.Stage1Entry;
const Stage2Entry = cache.Stage2Entry;
const compute_keys = cache.compute_keys;
const compute_stage1_key = cache.compute_stage1_key;
const compute_miss_keys = cache.compute_miss_keys;
const compute_invariant_digests = cache.compute_invariant_digests;
const free_invariant_digests = cache.free_invariant_digests;
const digest_eql = cache.digest_eql;
const encode_stage1_payload = cache.encode_stage1_payload;
const decode_stage1_payload = cache.decode_stage1_payload;
const decode_stage2_payload = cache.decode_stage2_payload;
const put_stage2 = cache.put_stage2;
const get_stage2 = cache.get_stage2;
const recheck_invariants_from_stage2 = cache.recheck_invariants_from_stage2;
const spec_base = a_tests.spec_base;
const spec_edited_inv = a_tests.spec_edited_inv;
const cfg_safe = a_tests.cfg_safe;
const TestCacheDir = a_tests.TestCacheDir;

fn multi_mod_spec(comptime step_val: []const u8) []const u8 {
    return "---- MODULE Main ----\n" ++
        "EXTENDS Sub\n" ++
        "VARIABLE x\n" ++
        "Init == x = StepVal\n" ++
        "Next == x' = x\n" ++
        "Inv == x >= 0\n" ++
        "====\n" ++
        "---- MODULE Sub ----\n" ++
        "StepVal == " ++ step_val ++ "\n" ++
        "====";
}

test "cache: Stage 2 hits when invariant body is edited inside .tla and catches violation" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var tc: TestCacheDir = undefined;
    try tc.init_in_place(gpa);
    defer tc.deinit();
    const io = tc.io();

    var m1: test_support.TestModel = undefined;
    try m1.init_loaded_in_place(gpa, spec_base, cfg_safe);
    defer m1.deinit(gpa);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var bfs_res = try general_bfs.run_general_bfs_with_rows(
        gpa,
        &m1.env,
        .{ .check_deadlock = false },
        null,
        &rows,
    );
    defer bfs_res.deinit(gpa);
    const m_base = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const k_base = try compute_keys(gpa, &.{ .modules = &m_base, .cfg_bytes = cfg_safe });
    var st2 = (try Stage2Entry.from_rows(gpa, &m1.env, .{
        .generated = bfs_res.generated,
        .distinct = bfs_res.distinct,
        .depth = bfs_res.depth,
        .init_generated = bfs_res.init_generated,
        .init_distinct = bfs_res.init_distinct,
    }, rows.items, &.{})).?;
    defer st2.deinit(gpa);
    try testing.expectEqual(
        WriteStatus.written,
        try put_stage2(gpa, io, tc.dir, k_base.stage2, &st2),
    );

    // Edit Safe body in .tla from x <= 3 /\ y <= 2 to x <= 1 -> Stage 2 key still matches!
    const m_edit = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_edited_inv }};
    const k_edit = try compute_keys(gpa, &.{ .modules = &m_edit, .cfg_bytes = cfg_safe });
    try testing.expect(!digest_eql(k_base.stage1, k_edit.stage1));
    try testing.expect(digest_eql(k_base.stage2, k_edit.stage2));

    var hit = (try get_stage2(gpa, io, tc.dir, k_edit.stage2)).hit;
    defer hit.deinit(gpa);

    var m2: test_support.TestModel = undefined;
    try m2.init_loaded_in_place(gpa, spec_edited_inv, cfg_safe);
    defer m2.deinit(gpa);
    var recheck = (try recheck_invariants_from_stage2(gpa, &m2.env, &hit)) orelse
        return error.UnexpectedNull;
    defer recheck.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, recheck.status);
    try testing.expectEqualStrings("Safe", recheck.violated_name.?);
}

test "cache: Stage1 CheckResult conversion, Stage2 row decode, and corrupt payload safety" {
    const gpa = testing.allocator;
    const sem = SemanticsOptions.from_check_options(.{
        .workers = 2,
        .check_deadlock = false,
        .por = true,
        .symbolic = true,
    }, true, false);
    try testing.expectEqual(@as(u32, 2), sem.workers);
    try testing.expect(!sem.check_deadlock);
    try testing.expect(sem.symmetry and sem.por and sem.symbolic);

    var orig: types.CheckResult = .{
        .status = .deadlock,
        .generated = 50,
        .distinct = 25,
        .depth = 6,
        .init_generated = 2,
        .init_distinct = 1,
        .message = try gpa.dupe(u8, "Deadlock reached."),
    };
    defer orig.deinit(gpa);
    const inv_h: [32]u8 = @splat(0x42);
    var st1 = try Stage1Entry.from_check_result(gpa, &orig, inv_h);
    defer st1.deinit(gpa);
    const enc = try encode_stage1_payload(gpa, &st1);
    defer gpa.free(enc);
    var dec = (try decode_stage1_payload(gpa, enc)) orelse return error.UnexpectedNull;
    defer dec.deinit(gpa);
    var round = try dec.to_check_result(gpa);
    defer round.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.deadlock, round.status);
    try testing.expectEqual(@as(u64, 50), round.generated);
    try testing.expectEqualStrings("Deadlock reached.", round.message.?);

    // Corrupt stage1/stage2 payloads return null cleanly without leaks.
    try testing.expect((try decode_stage1_payload(gpa, enc[0..5])) == null);
    try testing.expect((try decode_stage2_payload(gpa, "bad")) == null);
}

test "cache: AST hash distinguishes EXCEPT record field edits and quantifier bound variable swaps" {
    const gpa = testing.allocator;
    const cfg_rec = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const rec_b =
        \\---- MODULE RecEdit ----
        \\EXTENDS Naturals
        \\VARIABLE r
        \\Init == r = [a |-> 0, b |-> 0]
        \\Next == r' = [r EXCEPT !.b = 1]
        \\Inv == r.a = 0
        \\====
    ;
    const rec_a =
        \\---- MODULE RecEdit ----
        \\EXTENDS Naturals
        \\VARIABLE r
        \\Init == r = [a |-> 0, b |-> 0]
        \\Next == r' = [r EXCEPT !.a = 1]
        \\Inv == r.a = 0
        \\====
    ;
    const mb = [_]ModuleSlice{.{ .name = "RecEdit", .bytes = rec_b }};
    const ma = [_]ModuleSlice{.{ .name = "RecEdit", .bytes = rec_a }};
    const kb = try compute_keys(gpa, &.{ .modules = &mb, .cfg_bytes = cfg_rec });
    const ka = try compute_keys(gpa, &.{ .modules = &ma, .cfg_bytes = cfg_rec });
    try testing.expect(!digest_eql(kb.stage2, ka.stage2));

    const cfg_q = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const q1 =
        \\---- MODULE QuantSwap ----
        \\EXTENDS Naturals
        \\VARIABLE y
        \\Init == y = 0
        \\Next == y' = 1
        \\Inv == \A a \in {1, 2} : \A b \in {0, 1} : a > y - 1 \/ a > 0
        \\====
    ;
    const q2 =
        \\---- MODULE QuantSwap ----
        \\EXTENDS Naturals
        \\VARIABLE y
        \\Init == y = 0
        \\Next == y' = 1
        \\Inv == \A b \in {1, 2} : \A a \in {0, 1} : a > y - 1 \/ a > 0
        \\====
    ;
    const mq1 = [_]ModuleSlice{.{ .name = "QuantSwap", .bytes = q1 }};
    const mq2 = [_]ModuleSlice{.{ .name = "QuantSwap", .bytes = q2 }};
    const d1 = try compute_invariant_digests(gpa, &.{ .modules = &mq1, .cfg_bytes = cfg_q });
    defer free_invariant_digests(gpa, d1);
    const d2 = try compute_invariant_digests(gpa, &.{ .modules = &mq2, .cfg_bytes = cfg_q });
    defer free_invariant_digests(gpa, d2);
    try testing.expectEqual(@as(usize, 1), d1.len);
    try testing.expectEqual(@as(usize, 1), d2.len);
    try testing.expect(!digest_eql(d1[0].digest, d2[0].digest));
}

test "cache: fp_index, sim_seed_set, sim_seed, sim_aril, and workers change Stage 1 & Stage 2" {
    const gpa = testing.allocator;
    const mod = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const base = try compute_keys(gpa, &.{ .modules = &mod, .cfg_bytes = cfg_safe });

    const variants = [_]SemanticsOptions{
        .{ .workers = 2 },
        .{ .fp_index = 1 },
        .{ .sim_seed_set = true },
        .{ .sim_seed = 42 },
        .{ .sim_aril = 7 },
    };
    for (variants) |opt| {
        const k = try compute_keys(gpa, &.{
            .modules = &mod,
            .cfg_bytes = cfg_safe,
            .options = opt,
        });
        try testing.expect(!digest_eql(base.stage1, k.stage1));
        try testing.expect(!digest_eql(base.stage2, k.stage2));
    }
    const seed_a = try compute_keys(gpa, &.{
        .modules = &mod,
        .cfg_bytes = cfg_safe,
        .options = .{ .sim_seed_set = true, .sim_seed = 11, .sim_aril = 3 },
    });
    const seed_b = try compute_keys(gpa, &.{
        .modules = &mod,
        .cfg_bytes = cfg_safe,
        .options = .{ .sim_seed_set = true, .sim_seed = 12, .sim_aril = 3 },
    });
    const aril_b = try compute_keys(gpa, &.{
        .modules = &mod,
        .cfg_bytes = cfg_safe,
        .options = .{ .sim_seed_set = true, .sim_seed = 11, .sim_aril = 4 },
    });
    try testing.expect(!digest_eql(seed_a.stage1, seed_b.stage1));
    try testing.expect(!digest_eql(seed_a.stage2, seed_b.stage2));
    try testing.expect(!digest_eql(seed_a.stage1, aril_b.stage1));
    try testing.expect(!digest_eql(seed_a.stage2, aril_b.stage2));
}

test "cache: compute_miss_keys matches compute_keys and compute_invariant_digests" {
    const gpa = testing.allocator;
    const mod = [_]ModuleSlice{.{ .name = "CacheCounter", .bytes = spec_base }};
    const in: KeyInput = .{ .modules = &mod, .cfg_bytes = cfg_safe };
    const all = try compute_keys(gpa, &in);
    const s1 = try compute_stage1_key(gpa, &in);
    try testing.expect(digest_eql(all.stage1, s1));

    var miss_s2 = try compute_miss_keys(gpa, &in, true);
    defer miss_s2.deinit(gpa);
    try testing.expect(digest_eql(all.stage2, miss_s2.stage2));
    try testing.expect(digest_eql(all.invariants, miss_s2.invariants));
    const direct_digs = try compute_invariant_digests(gpa, &in);
    defer free_invariant_digests(gpa, direct_digs);
    try testing.expectEqual(direct_digs.len, miss_s2.inv_digests.len);
    for (direct_digs, miss_s2.inv_digests) |a, b| {
        try testing.expectEqualStrings(a.name, b.name);
        try testing.expect(digest_eql(a.digest, b.digest));
    }

    var miss_no_s2 = try compute_miss_keys(gpa, &in, false);
    defer miss_no_s2.deinit(gpa);
    try testing.expect(digest_eql(all.invariants, miss_no_s2.invariants));
    try testing.expectEqual(@as(usize, 0), miss_no_s2.inv_digests.len);

    // Unparseable module still produces matching raw fallback keys without crashing.
    const raw_mod = [_]ModuleSlice{.{ .name = "Bad", .bytes = "---- MODULE Bad ----\nInit == (" }};
    const bad_in: KeyInput = .{ .modules = &raw_mod, .cfg_bytes = cfg_safe };
    const bad_all = try compute_keys(gpa, &bad_in);
    var bad_miss = try compute_miss_keys(gpa, &bad_in, true);
    defer bad_miss.deinit(gpa);
    try testing.expect(digest_eql(bad_all.stage2, bad_miss.stage2));
    try testing.expect(digest_eql(bad_all.invariants, bad_miss.invariants));
    try testing.expectEqual(@as(usize, 0), bad_miss.inv_digests.len);
}

test "cache: Stage 1 structured liveness and result metadata round-trip and validation" {
    const gpa = testing.allocator;
    const inv_h: [32]u8 = @splat(0x7a);
    const loops = [_]?i64{ 1, -1, null };
    for (loops) |lt| {
        var orig: types.CheckResult = .{
            .status = .property,
            .generated = 15,
            .distinct = 6,
            .queue = 2,
            .depth = 4,
            .init_generated = 1,
            .init_distinct = 1,
            .loop_to = lt,
            .outdegree = .{ .min = 1, .avg = 2, .p95 = 3, .max = 3 },
            .used_bitpack = true,
            .por_active = true,
            .por_components = 2,
            .por_invisible = 1,
            .por_ample_commits = 9,
            .symbolic_active = true,
            .symbolic_proved = false,
            .symbolic_k = 7,
            .auto_sym_active = true,
            .auto_sym_blocks = 1,
            .auto_sym_elems = 4,
            .violated_name = try gpa.dupe(u8, "EventuallyDone"),
            .message = try gpa.dupe(u8, "Temporal property EventuallyDone was violated."),
            .trace_text = try gpa.dupe(u8, "State 1: x = 0\nBack to state 2:"),
        };
        defer orig.deinit(gpa);
        var s1 = try Stage1Entry.from_check_result(gpa, &orig, inv_h);
        defer s1.deinit(gpa);
        const enc = try encode_stage1_payload(gpa, &s1);
        defer gpa.free(enc);
        var dec = (try decode_stage1_payload(gpa, enc)) orelse return error.UnexpectedNull;
        defer dec.deinit(gpa);
        var round = try dec.to_check_result(gpa);
        defer round.deinit(gpa);

        try testing.expectEqual(lt, round.loop_to);
        try testing.expectEqual(@as(u64, 2), round.queue);
        try testing.expectEqual(orig.outdegree, round.outdegree);
        try testing.expect(round.used_bitpack);
        try testing.expect(round.por_active);
        try testing.expectEqual(@as(u16, 2), round.por_components);
        try testing.expectEqual(@as(u16, 1), round.por_invisible);
        try testing.expectEqual(@as(u64, 9), round.por_ample_commits);
        try testing.expect(round.symbolic_active);
        try testing.expect(!round.symbolic_proved);
        try testing.expectEqual(@as(u32, 7), round.symbolic_k);
        try testing.expect(round.auto_sym_active);
        try testing.expectEqual(@as(u16, 1), round.auto_sym_blocks);
        try testing.expectEqual(@as(u16, 4), round.auto_sym_elems);
        try testing.expectEqualStrings("EventuallyDone", round.violated_name.?);
        try testing.expectEqualStrings("State 1: x = 0\nBack to state 2:", round.trace_text.?);
    }

    // Invalid loop_to tag or loop_to < -1 or outdegree.min > max rejects cleanly.
    var sample: types.CheckResult = .{ .status = .property, .loop_to = 0 };
    var s1_bad = try Stage1Entry.from_check_result(gpa, &sample, inv_h);
    defer s1_bad.deinit(gpa);
    const enc_bad = try encode_stage1_payload(gpa, &s1_bad);
    defer gpa.free(enc_bad);
    // has_loop_to sits right after status(1)+flags(1)+eval_code(4)+3*u64(24)+depth(4)+2*u64(16)=50.
    enc_bad[50] = 2;
    try testing.expect((try decode_stage1_payload(gpa, enc_bad)) == null);
    enc_bad[50] = 1;
    std.mem.writeInt(i64, enc_bad[51..59], -2, .little);
    try testing.expect((try decode_stage1_payload(gpa, enc_bad)) == null);
}

test "cache: Stage 2 handles CONSTANT without EXTENDS and multi-module sibling edits" {
    const gpa = testing.allocator;
    const c_spec_a =
        \\---- MODULE ConstOnly ----
        \\CONSTANT N
        \\VARIABLE x
        \\Init == x = N
        \\Next == x' = x
        \\Inv == x = 1
        \\====
    ;
    const c_cfg = "CONSTANT N = 1\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const mc = [_]ModuleSlice{.{ .name = "ConstOnly", .bytes = c_spec_a }};
    const kc = try compute_keys(gpa, &.{ .modules = &mc, .cfg_bytes = c_cfg });
    try testing.expect(!digest_eql(kc.stage1, kc.stage2));

    const multi_a = multi_mod_spec("0");
    const multi_b = multi_mod_spec("1");
    const cfg_m = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    const mma = [_]ModuleSlice{.{ .name = "Main", .bytes = multi_a }};
    const mmb = [_]ModuleSlice{.{ .name = "Main", .bytes = multi_b }};
    const kma = try compute_keys(gpa, &.{ .modules = &mma, .cfg_bytes = cfg_m });
    const kmb = try compute_keys(gpa, &.{ .modules = &mmb, .cfg_bytes = cfg_m });
    try testing.expect(!digest_eql(kma.stage1, kmb.stage1));
    try testing.expect(!digest_eql(kma.stage2, kmb.stage2));
}

test "cache: prune_cache stat-only fast path under cap and generation tie-break on eviction" {
    if (comptime is_wasm) return;
    const gpa = testing.allocator;
    var tc: TestCacheDir = undefined;
    try tc.init_in_place(gpa);
    defer tc.deinit();
    const io = tc.io();

    var keys: [4]cache.Digest = undefined;
    for (&keys, 0..) |*k, idx| {
        std.crypto.hash.Blake3.hash(&[_]u8{ 'p', @intCast(idx) }, k, .{});
        var e: Stage1Entry = .{
            .status = .ok,
            .generated = 10 + idx,
            .distinct = 5 + idx,
            .depth = @intCast(idx),
        };
        defer e.deinit(gpa);
        try testing.expectEqual(
            WriteStatus.written,
            try cache.put_stage1(gpa, io, tc.dir, k.*, &e),
        );
    }

    // Under both entry and byte caps: fast path removes 0 and reports exact totals.
    const under = try cache.prune_cache(gpa, io, tc.dir, 16, 1 << 20);
    try testing.expectEqual(@as(u32, 0), under.entries_removed);
    try testing.expectEqual(@as(u64, 0), under.bytes_removed);
    try testing.expectEqual(@as(u32, 4), under.entries_remaining);
    try testing.expect(under.bytes_remaining > 0);

    // Over cap: evicts oldest 3 (breaking same-mtime ties by monotonic write generation).
    const over = try cache.prune_cache(gpa, io, tc.dir, 1, 1 << 20);
    try testing.expectEqual(@as(u32, 3), over.entries_removed);
    try testing.expectEqual(@as(u32, 1), over.entries_remaining);
    try testing.expectEqual(
        cache.MissReason.not_found,
        (try cache.get_stage1(gpa, io, tc.dir, keys[0])).miss,
    );
    var last = (try cache.get_stage1(gpa, io, tc.dir, keys[3])).hit;
    defer last.deinit(gpa);
    try testing.expectEqual(@as(u64, 13), last.generated);
}

test "cache: recheck_invariants_from_stage2_masked uses IR, skip mask, and short-circuit" {
    const gpa = testing.allocator;
    const cfg_both =
        "INIT Init\nNEXT Next\nINVARIANT Safe\nINVARIANT Tight\nCHECK_DEADLOCK FALSE\n";

    var m_src: test_support.TestModel = undefined;
    try m_src.init_loaded_in_place(gpa, spec_base, cfg_safe);
    defer m_src.deinit(gpa);
    var rows: std.ArrayList(ValueId) = .empty;
    defer rows.deinit(gpa);
    var bfs_res = try general_bfs.run_general_bfs_with_rows(
        gpa,
        &m_src.env,
        .{ .check_deadlock = false },
        null,
        &rows,
    );
    defer bfs_res.deinit(gpa);
    var st2 = (try Stage2Entry.from_rows(gpa, &m_src.env, .{
        .generated = bfs_res.generated,
        .distinct = bfs_res.distinct,
        .depth = bfs_res.depth,
        .init_generated = bfs_res.init_generated,
        .init_distinct = bfs_res.init_distinct,
    }, rows.items, &.{})).?;
    defer st2.deinit(gpa);

    var m_chk: test_support.TestModel = undefined;
    try m_chk.init_loaded_in_place(gpa, spec_base, cfg_both);
    defer m_chk.deinit(gpa);

    // Unmasked and [true, false] (Safe skipped, Tight checked) both catch Tight violation.
    var r_all = (try cache.recheck_invariants_from_stage2_masked(
        gpa,
        &m_chk.env,
        &st2,
        &.{ false, false },
    )) orelse return error.UnexpectedNull;
    defer r_all.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r_all.status);
    try testing.expectEqualStrings("Tight", r_all.violated_name.?);

    var r_skip_safe = (try cache.recheck_invariants_from_stage2_masked(
        gpa,
        &m_chk.env,
        &st2,
        &.{ true, false },
    )) orelse return error.UnexpectedNull;
    defer r_skip_safe.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, r_skip_safe.status);
    try testing.expectEqualStrings("Tight", r_skip_safe.violated_name.?);

    // [false, true] skips Tight and checks Safe -> passes.
    var r_skip_tight = (try cache.recheck_invariants_from_stage2_masked(
        gpa,
        &m_chk.env,
        &st2,
        &.{ false, true },
    )) orelse return error.UnexpectedNull;
    defer r_skip_tight.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_skip_tight.status);

    // [true, true] skips all invariants -> zero-decode short-circuit returns ok.
    var r_zero = (try cache.recheck_invariants_from_stage2_masked(
        gpa,
        &m_chk.env,
        &st2,
        &.{ true, true },
    )) orelse return error.UnexpectedNull;
    defer r_zero.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, r_zero.status);
    try testing.expectEqual(bfs_res.distinct, r_zero.distinct);
}
