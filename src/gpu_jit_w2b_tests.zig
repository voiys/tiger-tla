//! Unit, concurrency, rehash, and negative-mutant soundness tests for Wave 2B Lane 1:
//! - T1645: compact visited tables (`dense_bitmap`, `exact_u32`, `quotient_u32`, `fp128`,
//!   `fp_quot64`), `quotient_unmix` bijection, `u32` frontier bag, and 1w/4w rehash transitions.
//! - T1647: `\A` invariant CFG splitting, inline guards, domain-aware `may_error`, `BitRule`
//!   `skip_cons`, filtered-state L1 pass cache, and negative-mutant violation detection.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const bag = @import("aot_frontier_bag.zig");
const compact = @import("aot_compact.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_jit_a64 = @import("gpu_jit_a64.zig");
const gpu_jit_x64 = @import("gpu_jit_x64.zig");
const gpu_sim = @import("gpu_sim.zig");
const inv_plan_mod = @import("gpu_jit_inv_plan.zig");
const rt_compact = @import("gpu_jit_rt_compact.zig");
const rt_tab = @import("gpu_jit_rt_tab.zig");
const table = @import("aot_table.zig");

const Allocator = std.mem.Allocator;
const TabMode = compact.TabMode;
const NativeJit = if (gpu_jit_a64.supported) gpu_jit_a64 else gpu_jit_x64;

fn make_test_shared(
    tab: []u64,
    ovf: []u64,
    ovf_used: *u64,
    mode: TabMode,
    n_slots: u64,
    lanes: usize,
    total_bits: u32,
    single: bool,
) aot.Shared {
    assert(tab.len > 0);
    assert(std.math.isPowerOfTwo(n_slots));
    var sh: aot.Shared = .{
        .tab = tab.ptr,
        .tab_mask = n_slots - 1,
        .grow_at = n_slots,
        .reserved = undefined,
        .stop = undefined,
        .front = undefined,
        .front_len = 0,
        .cursor = undefined,
        .chunk = 1,
        .single_worker = @intFromBool(single),
        .total_bits = total_bits,
        .ovf_used = ovf_used,
    };
    compact.apply_shared_table(&sh, mode, n_slots, mode, n_slots, lanes, tab.ptr, ovf);
    return sh;
}

test "w2b_t1645: quotient_mix / quotient_unmix and quotient_mix_pre bijection across B=2..63" {
    const t = std.testing;
    var b: u32 = 2;
    while (b <= 63) : (b += 1) {
        const mask: u64 = (@as(u64, 1) << @intCast(b)) - 1;
        const sh_u6 = gpu_ir.quotient_shifts(b);
        const qsh: [3]u8 = .{ sh_u6[0], sh_u6[1], sh_u6[2] };
        const edges = [_]u64{
            0,
            1,
            mask,
            mask >> 1,
            (mask >> 1) ^ 1,
            0x5555_5555_5555_5555 & mask,
            0xaaaa_aaaa_aaaa_aaaa & mask,
        };
        for (edges) |x| {
            const y = gpu_ir.quotient_mix(b, x);
            try t.expectEqual(y, rt_compact.quotient_mix_pre(x, mask, qsh));
            try t.expectEqual(x, gpu_ir.quotient_unmix(b, y));
        }
        var rng: u64 = 0x1234_5678_9abc_def0 ^ (@as(u64, b) *% 0x9e37_79b9_7f4a_7c15);
        for (0..64) |_| {
            rng = rt_compact.wymix(rng, 0x9e37_79b9_7f4a_7c15);
            const x = rng & mask;
            const y = gpu_ir.quotient_mix(b, x);
            try t.expectEqual(y, rt_compact.quotient_mix_pre(x, mask, qsh));
            try t.expectEqual(x, gpu_ir.quotient_unmix(b, y));
        }
    }
}

fn dense_worker(sh: *aot.Shared, n_keys: u64, out_fresh: *u64) void {
    assert(n_keys > 0);
    assert(sh.tab_mask > 0);
    var fresh: u64 = 0;
    for (0..n_keys) |i| {
        const k: [1]u64 = .{@intCast((i * 7) & 0xfff)};
        const r = rt_tab.tab_insert_lanes(1, sh, &k, 0, false);
        assert(r == 0 or r == 1);
        if (r == 1) fresh += 1;
    }
    out_fresh.* = fresh;
}

test "w2b_t1645: dense_bitmap and exact_u32 -> dense_bitmap 4-worker concurrency and rehash" {
    const t = std.testing;
    const gpa = t.allocator;
    const bits: u32 = 12;
    const dense_words = compact.tab_words(.dense_bitmap, 1 << bits, 1, bits);
    const dense_tab = try gpa.alloc(u64, dense_words);
    defer gpa.free(dense_tab);
    @memset(dense_tab, 0);
    var ovf_used: u64 = 0;
    var sh = make_test_shared(dense_tab, &.{}, &ovf_used, .dense_bitmap, 1 << bits, 1, bits, false);

    var counts: [4]u64 = @splat(0);
    var threads: [4]std.Thread = undefined;
    for (0..4) |ti| {
        threads[ti] = try std.Thread.spawn(.{}, dense_worker, .{ &sh, 4096, &counts[ti] });
    }
    for (threads) |th| th.join();
    var total: u64 = 0;
    for (counts) |c| total += c;
    try t.expectEqual(@as(u64, 4096), total);
    // Out-of-range key (>= 2^12) must fail cleanly.
    const oob: [1]u64 = .{1 << bits};
    try t.expectEqual(@as(c_int, -1), rt_tab.tab_insert_lanes(1, &sh, &oob, 0, true));

    // exact_u32 -> dense_bitmap rehash preserves all keys.
    const ex_slots: u64 = 4096;
    const ex_tab = try gpa.alloc(u64, compact.tab_words(.exact_u32, ex_slots, 1, bits));
    defer gpa.free(ex_tab);
    @memset(ex_tab, 0);
    var sh_ex = make_test_shared(ex_tab, &.{}, &ovf_used, .exact_u32, ex_slots, 1, bits, true);
    for (0..1500) |i| {
        const k: [1]u64 = .{@intCast((i * 3) & 0xfff)};
        try t.expectEqual(@as(c_int, 1), rt_tab.tab_insert_lanes(1, &sh_ex, &k, 0, true));
    }
    @memset(dense_tab, 0);
    compact.apply_shared_table(
        &sh_ex,
        .exact_u32,
        ex_slots,
        .dense_bitmap,
        1 << bits,
        1,
        dense_tab.ptr,
        &.{},
    );
    try t.expectEqual(@as(c_int, 0), rt_compact.rehash_compact(1, &sh_ex, ex_tab.ptr, 0, ex_slots));
    for (0..1500) |i| {
        const k: [1]u64 = .{@intCast((i * 3) & 0xfff)};
        try t.expectEqual(@as(c_int, 0), rt_tab.tab_insert_lanes(1, &sh_ex, &k, 0, true));
    }
}

fn quot32_worker(sh: *aot.Shared, keys: []const u64, out_fresh: *u64) void {
    assert(keys.len > 0);
    assert(sh.tab_mask > 0);
    var fresh: u64 = 0;
    for (keys) |kv| {
        const k: [1]u64 = .{kv};
        const r = rt_tab.tab_insert_lanes(1, sh, &k, 0, false);
        assert(r == 0 or r == 1);
        if (r == 1) fresh += 1;
    }
    out_fresh.* = fresh;
}

test "w2b_t1645: quotient_u32 4-worker insert, overflow stash, and exact unmix rehash" {
    const t = std.testing;
    const gpa = t.allocator;
    // 37-bit keys in 2^16 slots (16 + 27 = 43 >= 37), plus high-load overflow check on 2^10.
    const bits: u32 = 37;
    const slots: u64 = 1 << 11;
    const q_tab = try gpa.alloc(u64, compact.tab_words(.quotient_u32, slots, 1, bits));
    defer gpa.free(q_tab);
    @memset(q_tab, 0);
    const ovf = try gpa.alloc(u64, compact.ovf_tab_words);
    defer gpa.free(ovf);
    @memset(ovf, 0);
    var ovf_used: u64 = 0;
    var sh = make_test_shared(q_tab, ovf, &ovf_used, .quotient_u32, slots, 1, bits, false);

    // Insert 1700 distinct 37-bit keys (83% load on 2048 slots -> exercises overflow stash!).
    const n_keys: usize = 1700;
    const keys = try gpa.alloc(u64, n_keys);
    defer gpa.free(keys);
    const key_mask: u64 = (@as(u64, 1) << bits) - 1;
    for (keys, 0..) |*dst, i| {
        dst.* = rt_compact.wymix(@intCast(i + 1), 0x9e37_79b9_7f4a_7c15) & key_mask;
    }

    var counts: [4]u64 = @splat(0);
    var threads: [4]std.Thread = undefined;
    for (0..4) |ti| {
        threads[ti] = try std.Thread.spawn(.{}, quot32_worker, .{ &sh, keys, &counts[ti] });
    }
    for (threads) |th| th.join();
    var total: u64 = 0;
    for (counts) |c| total += c;
    try t.expectEqual(@as(u64, n_keys), total);

    // Rehash quotient_u32 + overflow stash into 2x larger u64_lanes table -> ZERO lost keys!
    const dst_slots: u64 = slots * 2;
    const dst_tab = try gpa.alloc(u64, compact.tab_words(.u64_lanes, dst_slots, 1, bits));
    defer gpa.free(dst_tab);
    @memset(dst_tab, 0);
    sh.single_worker = 1;
    compact.apply_shared_table(
        &sh,
        .quotient_u32,
        slots,
        .u64_lanes,
        dst_slots,
        1,
        dst_tab.ptr,
        &.{},
    );
    try t.expectEqual(@as(c_int, 0), rt_compact.rehash_compact(1, &sh, q_tab.ptr, 0, slots));
    if (ovf_used > 0) {
        try t.expectEqual(@as(c_int, 0), rt_compact.rehash_overflow(&sh, .quotient_u32, ovf));
    }
    for (keys) |kv| {
        const k: [1]u64 = .{kv};
        const h = rt_tab.hash_lanes(1, &k);
        try t.expectEqual(@as(c_int, 0), rt_tab.tab_insert_lanes(1, &sh, &k, h, true));
    }
}

fn fp128_worker(sh: *aot.Shared, n_keys: usize, out_fresh: *u64) void {
    assert(n_keys > 0);
    assert(sh.tab_mask >= 3);
    var fresh: u64 = 0;
    for (0..n_keys) |i| {
        const k: [2]u64 = .{ @intCast(i * 11 + 3), @intCast(i * 19 + 5) };
        const r = rt_tab.tab_insert_lanes(2, sh, &k, 0, false);
        assert(r == 0 or r == 1);
        if (r == 1) fresh += 1;
    }
    out_fresh.* = fresh;
}

test "w2b_t1645: fp128 4-worker 75%-load insert and fp128 -> fp_quot64 -> fp_quot64 rehash" {
    const t = std.testing;
    const gpa = t.allocator;
    const slots: u64 = 1024;
    const n_keys: usize = 760; // 74.2% load on 4-way fp128!
    const fp_tab = try gpa.alloc(u64, compact.tab_words(.fp128, slots, 2, 96));
    defer gpa.free(fp_tab);
    @memset(fp_tab, 0);
    var ovf_used: u64 = 0;
    var sh = make_test_shared(fp_tab, &.{}, &ovf_used, .fp128, slots, 2, 96, false);

    var counts: [4]u64 = @splat(0);
    var threads: [4]std.Thread = undefined;
    for (0..4) |ti| {
        threads[ti] = try std.Thread.spawn(.{}, fp128_worker, .{ &sh, n_keys, &counts[ti] });
    }
    for (threads) |th| th.join();
    var total: u64 = 0;
    for (counts) |c| total += c;
    try t.expectEqual(@as(u64, n_keys), total);

    // Rehash fp128 -> fp_quot64 (2^23 demand-paged mmap -> only ~3 MiB RSS touched).
    const q_slots: u64 = 1 << 23;
    const q_tab = try table.alloc(gpa, q_slots);
    defer table.free(gpa, q_tab);
    const ovf = try table.alloc(gpa, compact.ovf_tab_words);
    defer table.free(gpa, ovf);
    sh.single_worker = 1;
    compact.apply_shared_table(&sh, .fp128, slots, .fp_quot64, q_slots, 2, q_tab.ptr, ovf);
    try t.expectEqual(@as(c_int, 0), rt_compact.rehash_compact(2, &sh, fp_tab.ptr, 0, slots));
    for (0..n_keys) |i| {
        const k: [2]u64 = .{ @intCast(i * 11 + 3), @intCast(i * 19 + 5) };
        try t.expectEqual(@as(c_int, 0), rt_tab.tab_insert_lanes(2, &sh, &k, 0, true));
    }
}

test "w2b_t1645: u32 frontier bag handles 1-state segment, load_flat, and multi-state roll" {
    const t = std.testing;
    const gpa = t.allocator;
    var bp = try bag.BagPool.init_mode(gpa, 1, 1, true);
    defer bp.deinit();

    // 1-state segment must produce non-empty first_front_slice!
    const one = [_]u64{0x1234_5678};
    try bp.load_flat(&one);
    const f1 = bp.first_front_slice();
    try t.expectEqual(@as(usize, 1), f1.len);
    const p32: [*]const u32 = @ptrCast(f1.ptr);
    try t.expectEqual(@as(u32, 0x1234_5678), p32[0]);

    // Multi-state load_flat packs exact u32 values in half the segment bytes.
    var many: [17]u64 = undefined;
    for (&many, 0..) |*dst, i| dst.* = @intCast(0x7000_0000 + i * 97);
    bp.recycle_curr_capped(0);
    try bp.load_flat(&many);
    const f2 = bp.first_front_slice();
    try t.expectEqual(@as(usize, 9), f2.len);
    const p32_2: [*]const u32 = @ptrCast(f2.ptr);
    for (many, 0..) |want, i| try t.expectEqual(@as(u32, @truncate(want)), p32_2[i]);
}

// ========================================================================= T1647 Negative Mutants

fn run_spec_jit(gpa: Allocator, tla: []const u8, cfg: []const u8) !aot.Outcome {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, std.testing.io, tla, cfg);
    defer loaded.deinit(gpa);
    return try aot.try_run_jit(gpa, &loaded.env, .{ .workers = 1, .check_deadlock = false });
}

fn boulanger_like_spec(
    gpa: Allocator,
    extra_inv_conj: []const u8,
    extra_action: []const u8,
) ![]u8 {
    assert(extra_inv_conj.len > 0);
    assert(extra_action.len < 4096);
    return std.fmt.allocPrint(gpa,
        \\---- MODULE MiniBoulanger ----
        \\EXTENDS Integers
        \\VARIABLES pc, flag, num, maxv, nxt, unchk
        \\Procs == 1..3
        \\TypeOK ==
        \\  /\ pc \in [Procs -> {{"ncs", "e1", "e2", "cs"}}]
        \\  /\ flag \in [Procs -> BOOLEAN]
        \\  /\ num \in [Procs -> 0..3]
        \\  /\ maxv \in [Procs -> 0..3]
        \\  /\ nxt \in [Procs -> Procs]
        \\  /\ unchk \in [Procs -> SUBSET Procs]
        \\Init ==
        \\  /\ pc = [i \in Procs |-> "ncs"]
        \\  /\ flag = [i \in Procs |-> FALSE]
        \\  /\ num = [i \in Procs |-> 0]
        \\  /\ maxv = [i \in Procs |-> 0]
        \\  /\ nxt = [i \in Procs |-> 1]
        \\  /\ unchk = [i \in Procs |-> {{}}]
        \\Step(i) ==
        \\  \/ /\ pc[i] = "ncs"
        \\     /\ pc' = [pc EXCEPT ![i] = "e1"]
        \\     /\ flag' = [flag EXCEPT ![i] = TRUE]
        \\     /\ unchk' = [unchk EXCEPT ![i] = Procs \ {{i}}]
        \\     /\ UNCHANGED <<num, maxv, nxt>>
        \\  \/ /\ pc[i] = "e1"
        \\     /\ pc' = [pc EXCEPT ![i] = "e2"]
        \\     /\ num' = [num EXCEPT ![i] = maxv[i] + 1]
        \\     /\ UNCHANGED <<flag, maxv, nxt, unchk>>
        \\  \/ /\ pc[i] = "e2"
        \\     /\ pc' = [pc EXCEPT ![i] = "cs"]
        \\     /\ flag' = [flag EXCEPT ![i] = FALSE]
        \\     /\ \A j \in Procs : (j # i) => pc[j] # "cs"
        \\     /\ UNCHANGED <<num, maxv, nxt, unchk>>
        \\  \/ /\ pc[i] = "cs"
        \\     /\ pc' = [pc EXCEPT ![i] = "ncs"]
        \\     /\ num' = [num EXCEPT ![i] = 0]
        \\     /\ UNCHANGED <<flag, maxv, nxt, unchk>>
        \\  \/ /\ pc[i] = "e1"
        \\     /\ \E k \in 0..3 : num' = [num EXCEPT ![i] = k]
        \\     /\ UNCHANGED <<pc, flag, maxv, nxt, unchk>>
        \\{s}
        \\Next == \E i \in Procs : Step(i)
        \\Cons == \A i \in Procs : num[i] < 3
        \\MutEx == \A i, j \in Procs : (i # j) => ~(pc[i] = "cs" /\ pc[j] = "cs")
        \\IInv == \A i \in Procs :
        \\  /\ (pc[i] = "ncs" => num[i] = 0)
        \\  /\ (pc[i] \in {{"e1", "e2"}} => flag[i])
        \\  /\ (pc[i] = "cs" => ~flag[i])
        \\  /\ (pc[i] = "e2" => num[i] <= maxv[nxt[i]] + 1)
        \\  /\ (pc[i] = "e1" => (unchk[i] \cap {{i}}) = {{}})
        \\  /\ ({s})
        \\====
    , .{ extra_action, extra_inv_conj });
}

test "w2b_t1647: intact Boulanger-like spec splits invariants and matches gpu_sim exactly" {
    if (comptime !NativeJit.supported) return error.SkipZigTest;
    const t = std.testing;
    const gpa = t.allocator;
    const tla = try boulanger_like_spec(gpa, "TRUE", "");
    defer gpa.free(tla);
    const cfg = "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANTS TypeOK MutEx IInv\n";

    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, t.io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try gpu_ir.lower_env(
        gpa,
        &loaded.env,
        .{ .check_deadlock = false },
        &diag,
    );
    defer prog.deinit(gpa);

    // Verify domain-aware may_error + InvPlan v2 split IInv + MutEx with GuardFields & InlineBody!
    var jp = try NativeJit.compile_with_sym(gpa, &prog, null);
    defer if (comptime gpu_jit_a64.supported) gpu_jit_a64.deinit_prog(&jp, gpa) else jp.deinit(gpa);
    var plan = (try inv_plan_mod.InvPlan.build(NativeJit, gpa, &jp)) orelse
        return error.TestUnexpectedResult;
    defer plan.deinit(NativeJit, gpa);
    try t.expect(plan.conj_count >= 12);
    try t.expect(plan.n_gf >= 3);
    try t.expect(plan.inline_body_mask != 0);

    // Verify exact parity between Pure-JIT (with compact tables + InvPlan + filt_cache) & gpu_sim!
    const sim_r = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    const out = try aot.try_run_jit(gpa, &loaded.env, .{ .workers = 1, .check_deadlock = false });
    switch (out) {
        .checked => |r_in| {
            var r = r_in;
            defer r.deinit(gpa);
            try t.expectEqual(sim_r.distinct, r.distinct);
            try t.expectEqual(sim_r.generated, r.generated);
            try t.expectEqual(sim_r.depth, r.depth);
        },
        .declined => return error.TestUnexpectedResult,
    }
}

test "w2b_t1647: negative mutants catch every reachable, filtered, and error-throwing violation" {
    if (comptime !NativeJit.supported) return error.SkipZigTest;
    const t = std.testing;
    const gpa = t.allocator;
    const cfg = "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANTS TypeOK MutEx IInv\n";

    // Mutant 1: break a guarded IInv conjunct (`pc[i] = "e2" => ~flag[i]`) -> MUST catch violation!
    {
        const tla = try boulanger_like_spec(gpa, "pc[i] = \"e2\" => ~flag[i]", "");
        defer gpa.free(tla);
        const out = try run_spec_jit(gpa, tla, cfg);
        try t.expect(out == .declined);
        try t.expect(std.mem.indexOf(u8, out.declined, "invariant violation") != null);
    }
    // Mutant 2: violation ONLY on a CONSTRAINT-filtered state (`num[i] = 3`)!
    // Unfiltered states (`num[i] < 3`) satisfy `num[i] # 3`; filtered states violate it!
    {
        const tla = try boulanger_like_spec(gpa, "num[i] # 3", "");
        defer gpa.free(tla);
        const out = try run_spec_jit(gpa, tla, cfg);
        try t.expect(out == .declined);
        try t.expect(std.mem.indexOf(u8, out.declined, "invariant violation") != null);
    }
    // Mutant 3: break MutualExclusion (two procs enter "cs") -> split RPN guard MUST catch it!
    {
        const bad_act =
            \\  \/ /\ pc[i] = "e1" /\ pc' = [pc EXCEPT ![i] = "cs"]
            \\     /\ flag' = [flag EXCEPT ![i] = FALSE] /\ UNCHANGED <<num, maxv, nxt, unchk>>
        ;
        const tla = try boulanger_like_spec(gpa, "TRUE", bad_act);
        defer gpa.free(tla);
        const out = try run_spec_jit(gpa, tla, cfg);
        try t.expect(out == .declined);
        try t.expect(std.mem.indexOf(u8, out.declined, "invariant violation") != null);
    }
    // Mutant 4: error-throwing conjunct (`pc[i] = "e1" => (1 \div num[i]) = 0`) MUST bail cleanly!
    {
        const tla = try boulanger_like_spec(gpa, "pc[i] = \"e1\" => (1 \\div num[i]) = 0", "");
        defer gpa.free(tla);
        const out = try run_spec_jit(gpa, tla, cfg);
        try t.expect(out == .declined);
        try t.expect(std.mem.indexOf(u8, out.declined, "bailed") != null);
    }
    // Mutant 5: break an inner-split `guard => (A /\ B)` conjunct (violates second branch B)!
    {
        const inner_mut =
            \\pc[i] = "e2" => (\A j \in Procs \ {i} : (j = 1 => TRUE) /\ (j # 1 => num[i] = 99))
        ;
        const tla = try boulanger_like_spec(gpa, inner_mut, "");
        defer gpa.free(tla);
        const out = try run_spec_jit(gpa, tla, cfg);
        try t.expect(out == .declined);
        try t.expect(std.mem.indexOf(u8, out.declined, "invariant violation") != null);
    }
}
