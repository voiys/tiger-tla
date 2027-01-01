//! Runtime execution context, BFS worker kernels, and C-ABI helpers for the native GPU-IR JIT.
//!
//! Shares the exact `aot.Shared` / `aot.Worker` ABI with `aot.Engine` so default-mode JIT runs
//! reuse the same parallel BFS engine, ping-pong frontiers, and `HostRuntime` in-process.
//! Hot loops (`tab_insert`, `cand`, `flush`, `work`, `seed`, `rehash`) are
//! comptime-specialized by lane count (`1, 2, 4, 8`) with a lock-free single-worker fast path.
//!
//! The implementation lives in `gpu_jit_rt_*.zig` siblings; this file re-exports the public
//! surface and keeps the runtime unit tests.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const rt_compact = @import("gpu_jit_rt_compact.zig");
const rt_mask = @import("gpu_jit_rt_mask.zig");
const rt_ops = @import("gpu_jit_rt_ops.zig");
const rt_sym = @import("gpu_jit_rt_sym.zig");
const rt_tab = @import("gpu_jit_rt_tab.zig");
const rt_types = @import("gpu_jit_rt_types.zig");
const rt_work = @import("gpu_jit_rt_work.zig");

pub const page_size = rt_types.page_size;
pub const supported = rt_types.supported;
pub const max_sym_perms = rt_types.max_sym_perms;
pub const SymPermRange = rt_types.SymPermRange;
pub const SymInstr = rt_types.SymInstr;
pub const JitSym = rt_types.JitSym;
pub const ExpandFn = rt_types.ExpandFn;
pub const SymCanonFn = rt_types.SymCanonFn;
pub const PredFn = rt_types.PredFn;
pub const ExecCtx = rt_types.ExecCtx;
pub const JitProg = rt_types.JitProg;
pub const work_entry = rt_work.work_entry;
pub const seed_entry = rt_work.seed_entry;
pub const rehash_entry = rt_work.rehash_entry;
pub const rehash_overflow = rt_compact.rehash_overflow;
pub const action_can_skip_cons = rt_mask.action_can_skip_cons;
pub const canonicalize_lanes = rt_sym.canonicalize_lanes;
pub const cons_read_mask = rt_mask.cons_read_mask;
pub const jit_emit_cand_1 = rt_ops.jit_emit_cand_1;
pub const jit_emit_cand_2 = rt_ops.jit_emit_cand_2;
pub const jit_emit_cand_4 = rt_ops.jit_emit_cand_4;
pub const jit_emit_cand_8 = rt_ops.jit_emit_cand_8;
pub const jit_emit_cand_fast_1 = rt_ops.jit_emit_cand_fast_1;
pub const jit_emit_cand_fast_2 = rt_ops.jit_emit_cand_fast_2;
pub const jit_emit_cand_fast_4 = rt_ops.jit_emit_cand_fast_4;
pub const jit_emit_cand_fast_8 = rt_ops.jit_emit_cand_fast_8;
pub const jit_except_update = rt_ops.jit_except_update;
pub const jit_fcn_index = rt_ops.jit_fcn_index;
pub const jit_int_div_floor = rt_ops.jit_int_div_floor;
pub const jit_int_in_slice = rt_ops.jit_int_in_slice;
pub const jit_int_mod = rt_ops.jit_int_mod;
pub const jit_lut_lookup = rt_ops.jit_lut_lookup;
pub const jit_patch_bit_set_dyn = rt_ops.jit_patch_bit_set_dyn;
pub const jit_seq_append = rt_ops.jit_seq_append;
pub const jit_seq_copy = rt_ops.jit_seq_copy;
pub const jit_seq_index = rt_ops.jit_seq_index;
pub const jit_seq_tail = rt_ops.jit_seq_tail;

const call_pred_safe = rt_tab.call_pred_safe;
const hash_lanes = rt_tab.hash_lanes;
const seed_lanes = rt_work.seed_lanes;
const tab_insert_lanes = rt_tab.tab_insert_lanes;
const work_chunk = rt_work.work_chunk;

test "gpu_jit_rt: tab_insert_atomic deduplicates repeated and concurrent insertions" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const Helper = struct {
        fn worker_l2(sh: *aot.Shared, n_keys: u64, out_fresh: *u64) void {
            assert(n_keys > 0);
            assert(sh.tab_mask > 0);
            var fresh: u64 = 0;
            for (0..n_keys) |i| {
                const k: [2]u64 = .{ @intCast(i * 3 + 1), @intCast(i * 7 + 2) };
                const r = tab_insert_lanes(2, sh, &k, hash_lanes(2, &k), false);
                assert(r == 0 or r == 1);
                if (r == 1) fresh += 1;
            }
            out_fresh.* = fresh;
        }
    };

    const slots: usize = 256;
    const tab1 = try gpa.alloc(u64, slots);
    defer gpa.free(tab1);
    @memset(tab1, 0);
    var reserved: u64 = 0;
    var stop: u32 = 0;
    var cursor: u64 = 0;
    var front: [1]u64 = .{0};
    var sh1: aot.Shared = .{
        .tab = tab1.ptr,
        .tab_mask = slots - 1,
        .grow_at = slots,
        .reserved = &reserved,
        .stop = &stop,
        .front = &front,
        .front_len = 0,
        .cursor = &cursor,
        .chunk = 1,
    };
    for (0..64) |i| {
        const k: [1]u64 = .{@intCast(i + 1)};
        try testing.expectEqual(@as(c_int, 1), tab_insert_lanes(1, &sh1, &k, 0, false));
        try testing.expectEqual(@as(c_int, 0), tab_insert_lanes(1, &sh1, &k, 0, false));
    }

    const tab2 = try gpa.alloc(u64, slots * 2);
    defer gpa.free(tab2);
    @memset(tab2, 0);
    var sh2 = sh1;
    sh2.tab = tab2.ptr;
    const n_threads = 4;
    const n_keys: u64 = 96;
    var counts: [n_threads]u64 = @splat(0);
    var threads: [n_threads]std.Thread = undefined;
    for (0..n_threads) |ti| {
        threads[ti] = try std.Thread.spawn(.{}, Helper.worker_l2, .{ &sh2, n_keys, &counts[ti] });
    }
    for (threads) |th| th.join();
    var total_fresh: u64 = 0;
    for (counts) |c| total_fresh += c;
    try testing.expectEqual(n_keys, total_fresh);
    for (0..n_keys) |i| {
        const k: [2]u64 = .{ @intCast(i * 3 + 1), @intCast(i * 7 + 2) };
        const got = tab_insert_lanes(2, &sh2, &k, hash_lanes(2, &k), false);
        try testing.expectEqual(@as(c_int, 0), got);
    }
}

test "gpu_jit_rt: TLC ordering for invariants, implied actions, visited, and filtered states" {
    const testing = std.testing;
    const Mock = struct {
        var log: [16]u8 = @splat(0);
        var log_len: usize = 0;
        var inv_ok: u32 = 1;
        var impl_ok: u32 = 1;
        var cons_ok: u32 = 1;
        var last_impl_cur: u64 = 0;
        var last_impl_nx: u64 = 0;

        fn reset(inv_v: u32, impl_v: u32, cons_v: u32) void {
            assert(inv_v <= 1 and impl_v <= 1);
            assert(cons_v <= 1);
            log_len = 0;
            inv_ok = inv_v;
            impl_ok = impl_v;
            cons_ok = cons_v;
            last_impl_cur = 0;
            last_impl_nx = 0;
        }
        fn push_tag(tag: u8) void {
            assert(tag == 'I' or tag == 'A' or tag == 'C');
            assert(log_len < log.len);
            log[log_len] = tag;
            log_len += 1;
        }
        fn inv_fn(
            _: *ExecCtx,
            st: [*]const u64,
            nx: ?[*]const u64,
            out_ok: *u32,
        ) callconv(.c) c_int {
            assert(nx == null);
            assert(st[0] != 0);
            push_tag('I');
            out_ok.* = inv_ok;
            return 0;
        }
        fn impl_fn(
            _: *ExecCtx,
            cur: [*]const u64,
            nx: ?[*]const u64,
            out_ok: *u32,
        ) callconv(.c) c_int {
            assert(cur[0] != 0);
            assert(nx == null or nx.?[0] != 0);
            push_tag('A');
            last_impl_cur = cur[0];
            last_impl_nx = if (nx) |p| p[0] else 0;
            out_ok.* = impl_ok;
            return 0;
        }
        fn cons_fn(
            _: *ExecCtx,
            st: [*]const u64,
            nx: ?[*]const u64,
            out_ok: *u32,
        ) callconv(.c) c_int {
            assert(nx == null);
            assert(st[0] != 0);
            push_tag('C');
            out_ok.* = cons_ok;
            return 0;
        }
        fn expand_fresh_both(ctx: *ExecCtx) callconv(.c) c_int {
            assert(ctx.jp.lanes == 1);
            assert(ctx.cur[0] != 0);
            ctx.os[0] = ctx.cur[0] + 1;
            return jit_emit_cand_1(ctx, 0, gpu_ir.all_invariants, 1);
        }
        fn expand_ring_then_filtered(ctx: *ExecCtx) callconv(.c) c_int {
            assert(ctx.jp.lanes == 1);
            assert(ctx.cur[0] != 0);
            // Candidate 1: allowed, fresh, fails invariant (queued in ring).
            cons_ok = 1;
            ctx.os[0] = 50;
            const r1 = jit_emit_cand_1(ctx, 0, gpu_ir.all_invariants, 1);
            if (r1 != 0) return r1;
            // Candidate 2: filtered out by constraint, fails implied action.
            cons_ok = 0;
            ctx.os[0] = 51;
            return jit_emit_cand_1(ctx, 0, gpu_ir.all_invariants, 1);
        }
    };

    const cap: usize = aot.max_fresh + 64;
    var dummy_code: [page_size]u8 align(page_size) = @splat(0);
    var tab: [64]u64 = @splat(0);
    const out_buf = try testing.allocator.alloc(u64, cap);
    defer testing.allocator.free(out_buf);
    var front: [1]u64 = .{10};
    var reserved: u64 = 0;
    var stop: u32 = 0;
    var cursor: u64 = 0;
    const invs = [_]PredFn{Mock.inv_fn};
    const impls = [_]PredFn{Mock.impl_fn};
    var jp: JitProg = .{
        .code_ptr = &dummy_code,
        .code_len = page_size,
        .prog = undefined,
        .lanes = 1,
        .expand_fn = Mock.expand_fresh_both,
        .inv_fns = &invs,
        .cons_fn = Mock.cons_fn,
        .impl_fns = &impls,
        .impl_init_fns = &impls,
    };
    var sh: aot.Shared = .{
        .tab = &tab,
        .tab_mask = 63,
        .grow_at = cap * 4,
        .reserved = &reserved,
        .stop = &stop,
        .front = &front,
        .front_len = 1,
        .cursor = &cursor,
        .chunk = 1,
        .jit_ctx = &jp,
        .single_worker = 1,
    };
    var w: aot.Worker = std.mem.zeroes(aot.Worker);
    w.sh = &sh;
    w.out = out_buf.ptr;
    w.out_cap = cap;
    w.budget = cap;

    // 1. Fresh successor violating BOTH invariant and implied action -> invariant wins first.
    Mock.reset(0, 0, 1);
    var ctx: ExecCtx = .{
        .sh = &sh,
        .w = &w,
        .jp = &jp,
        .cur = &front,
        .single_worker = 1,
    };
    try testing.expectEqual(aot.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(aot.viol_invariant, w.viol_kind);
    try testing.expectEqualStrings("CI", Mock.log[0..Mock.log_len]);

    // 2. Fresh successor passing inv but failing implied action -> [C, I, A] -> viol_implied.
    @memset(&tab, 0);
    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    Mock.reset(1, 0, 1);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(aot.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(aot.viol_implied, w.viol_kind);
    try testing.expectEqualStrings("CIA", Mock.log[0..Mock.log_len]);
    try testing.expectEqual(@as(u64, 10), Mock.last_impl_cur);
    try testing.expectEqual(@as(u64, 11), Mock.last_impl_nx);

    // 3. Already-visited successor (11 in tab) failing implied action -> skips inv, catches impl.
    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    Mock.reset(0, 0, 1);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(aot.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(aot.viol_implied, w.viol_kind);
    try testing.expectEqualStrings("CA", Mock.log[0..Mock.log_len]);
    try testing.expectEqual(@as(u64, 10), Mock.last_impl_cur);
    try testing.expectEqual(@as(u64, 11), Mock.last_impl_nx);

    // 4. Constraint-filtered successor: invariant first, then implied action.
    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    Mock.reset(0, 0, 0);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(aot.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(aot.viol_invariant, w.viol_kind);
    try testing.expectEqualStrings("CI", Mock.log[0..Mock.log_len]);

    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    Mock.reset(1, 0, 0);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(aot.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(aot.viol_implied, w.viol_kind);
    try testing.expectEqualStrings("CIA", Mock.log[0..Mock.log_len]);

    // 5. Ring ordering: earlier fresh inv violation beats later filtered implied violation.
    @memset(&tab, 0);
    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    jp.expand_fn = Mock.expand_ring_then_filtered;
    Mock.reset(0, 0, 1);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(aot.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(aot.viol_invariant, w.viol_kind);
    try testing.expectEqual(@as(u64, 50), w.viol_state[0]);

    // 6. Init: fresh checks inv before impl_init; filtered still checks impl_init; dup skips both.
    @memset(&tab, 0);
    w.out_len = 0;
    stop = 0;
    Mock.reset(0, 0, 1);
    const s_init = [_]u64{77};
    try testing.expectEqual(aot.status_violation, seed_lanes(1, &sh, &w, &jp, &s_init, 1, 1));
    try testing.expectEqual(aot.viol_invariant, w.viol_kind);
    try testing.expectEqualStrings("CI", Mock.log[0..Mock.log_len]);

    // Duplicate init state (77 already inserted) skips both inv and impl_init.
    Mock.reset(0, 0, 1);
    try testing.expectEqual(@as(c_int, 0), seed_lanes(1, &sh, &w, &jp, &s_init, 1, 1));
    try testing.expectEqualStrings("C", Mock.log[0..Mock.log_len]);

    // Filtered init state (allowed == 0) passing inv must still catch impl_init violation.
    Mock.reset(1, 0, 0);
    const s_filt = [_]u64{88};
    try testing.expectEqual(aot.status_violation, seed_lanes(1, &sh, &w, &jp, &s_filt, 1, 1));
    try testing.expectEqual(aot.viol_implied, w.viol_kind);
    try testing.expectEqualStrings("CIA", Mock.log[0..Mock.log_len]);

    // 7. Re-entrant predicate calls must preserve action locals/lm/atv/ath.
    const Clobber = struct {
        fn pred(c: *ExecCtx, _: [*]const u64, _: ?[*]const u64, out_ok: *u32) callconv(.c) c_int {
            c.locals[0] = 0xDEAD;
            c.locals[3] = 0xBEEF;
            c.lm = 0x9;
            c.atv = 0xCAFE;
            c.ath = 1;
            out_ok.* = 1;
            return 0;
        }
    };
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    ctx.locals[0] = 111;
    ctx.locals[3] = 222;
    ctx.lm = 0b1001;
    ctx.atv = 333;
    ctx.ath = 1;
    var ok_re: u32 = 0;
    const rc_re1 = call_pred_safe(&ctx, Clobber.pred, &front, null, &ok_re);
    try testing.expectEqual(@as(c_int, 0), rc_re1);
    try testing.expectEqual(@as(u32, 1), ok_re);
    try testing.expectEqual(@as(u64, 111), ctx.locals[0]);
    try testing.expectEqual(@as(u64, 222), ctx.locals[3]);
    try testing.expectEqual(@as(u64, 0b1001), ctx.lm);
    try testing.expectEqual(@as(u64, 333), ctx.atv);
    try testing.expectEqual(@as(u32, 1), ctx.ath);
    ctx.lm = 0;
    ctx.ath = 0;
    const rc_re2 = call_pred_safe(&ctx, Clobber.pred, &front, null, &ok_re);
    try testing.expectEqual(@as(c_int, 0), rc_re2);
    try testing.expectEqual(@as(u64, 0), ctx.lm);
    try testing.expectEqual(@as(u32, 0), ctx.ath);
}

test "gpu_jit_rt: canonicalize_lanes exact lex-min on composite enum/subset/wide/seq and bail" {
    const testing = std.testing;
    // Two-lane state (128 bits):
    //   [0..1]: 2-bit enum (domain 0..2, perm swaps 1 <-> 2)
    //   [2..3]: 2-bit subset (perm swaps bit 2 <-> bit 3)
    //   [4..6]: 3-bit invariant counter
    //   [8..15]: sequence (2-bit len cap 2, stride 2, 2-bit enum elem swapping 1 <-> 2)
    //   [16..81]: 66-bit wide subset (crosses lane 0->1, perm swaps bit 16 <-> bit 80)
    var wide_map: [66]u16 = undefined;
    for (0..66) |i| wide_map[i] = @intCast(16 + i);
    wide_map[0] = 80;
    wide_map[64] = 16;
    const maps_arr = [_]u16{ 0, 2, 1, 3, 2 } ++ wide_map;
    const seq_body = [_]SymInstr{.{ .map_enum = .{
        .src_off = 10,
        .dst_off = 10,
        .width = 2,
        .table_start = 0,
        .domain_len = 3,
    } }};
    const instrs = [_]SymInstr{
        .{ .map_enum = .{
            .src_off = 0,
            .dst_off = 0,
            .width = 2,
            .table_start = 0,
            .domain_len = 3,
        } },
        .{ .map_subset = .{ .src_off = 2, .len = 2, .map_start = 3 } },
        .{ .map_seq = .{
            .src_len_off = 8,
            .dst_len_off = 8,
            .len_width = 2,
            .capacity = 2,
            .stride = 2,
            .body_start = 0,
            .body_len = 1,
        } },
        .{ .map_wide_subset = .{ .src_off = 16, .len = 66, .map_start = 5 } },
    };
    var sym: JitSym = .{
        .perm_count = 1,
        .perm_inv = @splat(@splat(0)),
        .perm_ranges = @splat(.{}),
        .instrs = &instrs,
        .seq_body = &seq_body,
        .maps = &maps_arr,
    };
    sym.perm_inv[0][0] = 0b111 << 4;
    sym.perm_ranges[0] = .{ .start = 0, .len = instrs.len };

    // s1 has enum=2, subset=bit1(8), inv=5, seq=<<2, 1>> (len=2, e0=2, e1=1), wide bit 80 set.
    const s1 = [2]u64{
        2 | (@as(u64, 1) << 3) | (@as(u64, 5) << 4) |
            (@as(u64, 2) << 8) | (@as(u64, 2) << 10) | (@as(u64, 1) << 12),
        @as(u64, 1) << (80 - 64),
    };
    // g(s1) swaps to enum=1, subset=bit0(4), inv=5, seq=<<1, 2>>, wide bit 16 set (lane 1 = 0!).
    const s2 = [2]u64{
        1 | (@as(u64, 1) << 2) | (@as(u64, 5) << 4) |
            (@as(u64, 2) << 8) | (@as(u64, 1) << 10) | (@as(u64, 2) << 12) | (@as(u64, 1) << 16),
        0,
    };
    var c1: [2]u64 = undefined;
    var c2: [2]u64 = undefined;
    try testing.expect(canonicalize_lanes(2, &sym, &s1, &c1));
    try testing.expect(canonicalize_lanes(2, &sym, &s2, &c2));
    try testing.expectEqual(s2, c1);
    try testing.expectEqual(s2, c2);

    // Out-of-domain enum (raw=3 >= domain_len=3) and len=3 > cap=2 must return false (bail).
    const bad_enum = [2]u64{ 3, 0 };
    try testing.expect(!canonicalize_lanes(2, &sym, &bad_enum, &c1));
    const bad_len = [2]u64{ @as(u64, 3) << 8, 0 };
    try testing.expect(!canonicalize_lanes(2, &sym, &bad_len, &c1));
}

fn verify_and_rehash(comptime L: usize, sh: *aot.Shared, old: []const u64) !void {
    assert(old.len % L == 0);
    assert(old.len > 0);
    const slots = old.len / L;
    for (0..slots) |i| {
        const words = old[i * L ..][0..L];
        const control = words[L - 1];
        if (control == rt_types.emptyk) continue;
        var key = words.*;
        key[L - 1] &= sh.tab_last_mask;
        const hash_bits = hash_lanes(L, &key) & ~sh.tab_last_mask;
        try std.testing.expectEqual(rt_types.topk | key[L - 1] | hash_bits, control);
    }
    const Half = struct {
        fn run(shared: *aot.Shared, tab: []const u64, rc: *c_int) void {
            assert(shared.single_worker == 0);
            assert(tab.len % (2 * L) == 0);
            rc.* = rt_work.rehash_lanes(L, shared, tab.ptr, 0, tab.len / (2 * L));
        }
    };
    var rc: c_int = 0;
    const parallel = sh.single_worker == 0;
    if (parallel) {
        const t = try std.Thread.spawn(.{}, Half.run, .{ sh, old, &rc });
        const other = rt_work.rehash_lanes(L, sh, old.ptr, slots / 2, slots);
        t.join();
        try std.testing.expectEqual(0, other);
        try std.testing.expectEqual(0, rc);
    } else {
        try std.testing.expectEqual(0, rt_work.rehash_lanes(L, sh, old.ptr, 0, slots));
    }
}

fn wide_table_test(comptime L: usize, mask: u64, single: bool) !void {
    const slots = 512;
    const count = 320;
    const Inserter = struct {
        fn insert(sh: *aot.Shared, fresh: *usize) void {
            assert(sh.tab_mask >= count);
            assert(sh.tab_last_mask & rt_types.topk == 0);
            fresh.* = 0;
            for (0..count) |i| {
                var key: [L]u64 = @splat(i);
                key[L - 1] = (i * 17) & sh.tab_last_mask;
                const h = hash_lanes(L, &key);
                const res = tab_insert_lanes(L, sh, &key, h, sh.single_worker != 0);
                assert(res == 0 or res == 1);
                fresh.* += @intCast(res);
            }
        }
    };
    assert(L > 1);
    assert(mask & rt_types.topk == 0);
    var old: [slots * L]u64 = @splat(0);
    var new: [slots * 2 * L]u64 = @splat(0);
    var sh: aot.Shared = .{
        .tab = &old,
        .tab_mask = slots - 1,
        .tab_last_mask = mask,
        .single_worker = @intFromBool(single),
        .grow_at = slots,
        .reserved = undefined,
        .stop = undefined,
        .front = undefined,
        .front_len = 0,
        .cursor = undefined,
        .chunk = 1,
    };
    var counts: [4]usize = @splat(0);
    if (single) {
        Inserter.insert(&sh, &counts[0]);
    } else {
        var threads: [4]std.Thread = undefined;
        var started: usize = 0;
        defer for (threads[0..started]) |t| t.join();
        for (&threads, &counts) |*t, *n| {
            t.* = try std.Thread.spawn(.{}, Inserter.insert, .{ &sh, n });
            started += 1;
        }
    }
    var total: usize = 0;
    for (counts) |n| total += n;
    try std.testing.expectEqual(count, total);
    sh.tab = &new;
    sh.tab_mask = slots * 2 - 1;
    try verify_and_rehash(L, &sh, &old);
    Inserter.insert(&sh, &total);
    try std.testing.expectEqual(0, total);
}

test "wide visited table preserves padded, partial and full keys through growth" {
    inline for (.{ 2, 4, 8 }) |L| {
        const lo = (L - 1) * 64;
        for ([_]u32{ 0, 7, 63 }) |used| {
            const mask = rt_types.last_lane_mask(L, lo + used);
            try std.testing.expectEqual((@as(u64, 1) << @intCast(used)) - 1, mask);
            try wide_table_test(L, mask, true);
            try wide_table_test(L, mask, false);
        }
    }
}

test {
    _ = @import("gpu_jit_w2b_tests.zig");
}
