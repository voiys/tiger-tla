//! BFS worker entry points (`work`, `seed`, `rehash`) specialized by lane count `1, 2, 4, 8`.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const rt_tab = @import("gpu_jit_rt_tab.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const ExecCtx = rt_types.ExecCtx;
const JitProg = rt_types.JitProg;
const canon_key_lanes = rt_tab.canon_key_lanes;
const check_invs_mask = rt_tab.check_invs_mask;
const check_preds = rt_tab.check_preds;
const drain_all_lanes = rt_tab.drain_all_lanes;
const emptyk = rt_types.emptyk;
const hash_lanes = rt_tab.hash_lanes;
const record_viol = rt_tab.record_viol;
const retire_states = rt_tab.retire_states;
const ring_cap = rt_types.ring_cap;
const ring_mask = rt_types.ring_mask;
const tab_insert_lanes = rt_tab.tab_insert_lanes;
const topk = rt_types.topk;

fn jp_of(sh: *aot.Shared) *const JitProg {
    const raw = sh.jit_ctx orelse unreachable;
    const jp: *const JitProg = @ptrCast(@alignCast(raw));
    assert(jp.lanes >= 1);
    assert(jp.lanes <= 8);
    assert(jp.code_ptr != null or jp.is_wasm_jit);
    return jp;
}

pub fn work_entry(sh: *aot.Shared, w: *aot.Worker) callconv(.c) c_int {
    const jp = jp_of(sh);
    assert(w.worker_id < 256);
    return switch (jp.lanes) {
        1 => work_lanes(1, sh, w, jp),
        2 => work_lanes(2, sh, w, jp),
        4 => work_lanes(4, sh, w, jp),
        8 => work_lanes(8, sh, w, jp),
        else => unreachable,
    };
}

pub fn seed_entry(
    sh: *aot.Shared,
    w: *aot.Worker,
    states: [*]const u64,
    n: u64,
) callconv(.c) c_int {
    const jp = jp_of(sh);
    assert(w.worker_id < 256);
    return switch (jp.lanes) {
        1 => seed_lanes(1, sh, w, jp, states, n),
        2 => seed_lanes(2, sh, w, jp, states, n),
        4 => seed_lanes(4, sh, w, jp, states, n),
        8 => seed_lanes(8, sh, w, jp, states, n),
        else => unreachable,
    };
}

pub fn rehash_entry(sh: *aot.Shared, old: [*]const u64, lo: u64, hi: u64) callconv(.c) c_int {
    const jp = jp_of(sh);
    assert(lo <= hi);
    return switch (jp.lanes) {
        1 => rehash_lanes(1, sh, old, lo, hi),
        2 => rehash_lanes(2, sh, old, lo, hi),
        4 => rehash_lanes(4, sh, old, lo, hi),
        8 => rehash_lanes(8, sh, old, lo, hi),
        else => unreachable,
    };
}

fn prep_worker(sh: *aot.Shared, w: *aot.Worker) c_int {
    assert(w.out_cap >= w.out_len);
    const single = sh.single_worker != 0;
    const stopped = if (single) sh.stop.* else @atomicLoad(u32, sh.stop, .monotonic);
    if (stopped != 0) return aot.status_stopped;
    if (w.out_cap - w.out_len < aot.max_fresh) return aot.status_out_full;
    const want: u64 = aot.max_fresh + ring_cap;
    while (w.budget < want) {
        const blk: u64 = aot.reserve_block;
        const old = if (is_wasm_or_freestanding or single) blk_s: {
            assert(single);
            const v = sh.reserved.*;
            sh.reserved.* = v + blk;
            break :blk_s v;
        } else @atomicRmw(u64, sh.reserved, .Add, blk, .monotonic);
        if (old + blk > sh.grow_at) {
            if (w.budget >= aot.max_fresh) break;
            if (single) {
                if (sh.stop.* == 0) sh.stop.* = 1;
            } else {
                _ = @cmpxchgStrong(u32, sh.stop, 0, 1, .monotonic, .monotonic);
            }
            return aot.status_grow;
        }
        w.budget += blk;
    }
    assert(w.budget >= aot.max_fresh);
    return 0;
}

fn finish_work_err(comptime L: usize, ctx: *ExecCtx, r: c_int) c_int {
    assert(r != 0);
    assert(ctx.bail_slot < ring_cap);
    const sh = ctx.sh;
    const w = ctx.w;
    if (ctx.single_worker != 0) sh.stop.* = 2 else @atomicStore(u32, sh.stop, 2, .monotonic);
    if (r == aot.status_bail) {
        const bcur = ctx.st_cur[ctx.bail_slot];
        inline for (0..L) |j| w.viol_state[j] = bcur[j];
    }
    w.status = @intCast(r);
    return r;
}

fn finish_state(comptime L: usize, ctx: *ExecCtx, r_in: c_int) c_int {
    var r = r_in;
    if (r == 0 and ctx.w.check_deadlock != 0 and ctx.emitted == 0) {
        r = drain_all_lanes(L, ctx);
        if (r == 0) r = record_viol(L, ctx, 2, -1, ctx.cur);
    }
    if (r != 0) return finish_work_err(L, ctx, r);
    retire_states(ctx);
    return 0;
}

pub fn work_chunk(comptime L: usize, ctx: *ExecCtx, lo: u64, hi: u64) c_int {
    assert(lo < hi);
    assert(hi <= ctx.sh.front_len);
    const sh = ctx.sh;
    const w = ctx.w;
    const jp = ctx.jp;
    var i = lo;
    while (i < hi) {
        if (jp.batch_fn) |bf| {
            if (ctx.single_worker != 0 and ctx.pend_head == ctx.pend_tail and
                ctx.st_head == ctx.st_tail and sh.stop.* == 0 and
                w.out_cap - w.out_len >= aot.max_fresh and w.budget >= aot.max_fresh)
            {
                var batch_st: c_int = -1;
                const next_i = bf(ctx, i, hi, &batch_st);
                assert(batch_st >= -1);
                assert(next_i >= i);
                assert(next_i <= hi);
                if (batch_st == -1) {
                    i = next_i;
                    if (i == hi) break;
                } else {
                    const fr = finish_state(L, ctx, batch_st);
                    if (fr != 0) return fr;
                    i = next_i;
                    continue;
                }
            }
        }
        if (ctx.st_tail -% ctx.st_head == ring_cap) {
            const dr = drain_all_lanes(L, ctx);
            if (dr != 0) return finish_work_err(L, ctx, dr);
        }
        const need: u64 = aot.max_fresh + (ctx.pend_tail -% ctx.pend_head);
        const stopped = if (ctx.single_worker != 0)
            sh.stop.*
        else
            @atomicLoad(u32, sh.stop, .monotonic);
        if (stopped != 0 or w.out_cap - w.out_len < need or w.budget < need) {
            const dr = drain_all_lanes(L, ctx);
            if (dr != 0) return finish_work_err(L, ctx, dr);
            const p = prep_worker(sh, w);
            if (p != 0) {
                w.left_lo = i;
                w.left_hi = hi;
                w.status = @intCast(p);
                return p;
            }
        }
        const slot: u32 = @intCast(ctx.st_tail & ring_mask);
        ctx.st_tail +%= 1;
        ctx.cur_st_slot = slot;
        ctx.bail_slot = slot;
        ctx.cur = sh.front + @as(usize, @intCast(i)) * L;
        ctx.st_cur[slot] = ctx.cur;
        ctx.st_fresh[slot] = 0;
        ctx.st_rem[slot] = 0;
        ctx.st_done[slot] = 0;
        ctx.emitted = 0;
        const r = jp.expand_fn(ctx);
        ctx.st_done[slot] = 1;
        const fr = finish_state(L, ctx, r);
        if (fr != 0) return fr;
        i += 1;
    }
    const dr = drain_all_lanes(L, ctx);
    if (dr != 0) return finish_work_err(L, ctx, dr);
    assert(ctx.st_head == ctx.st_tail);
    return 0;
}

fn work_lanes(comptime L: usize, sh: *aot.Shared, w: *aot.Worker, jp: *const JitProg) c_int {
    const single = sh.single_worker != 0;
    assert(sh.chunk >= 1);
    assert(jp.lanes == L);
    var ctx: ExecCtx = .{
        .sh = sh,
        .w = w,
        .jp = jp,
        .cur = sh.front,
        .wid = w.worker_id,
        .single_worker = @intFromBool(single),
    };
    while (true) {
        const lo = if (is_wasm_or_freestanding or single) blk_c: {
            assert(single);
            const v = sh.cursor.*;
            sh.cursor.* = v + sh.chunk;
            break :blk_c v;
        } else @atomicRmw(u64, sh.cursor, .Add, sh.chunk, .monotonic);
        if (lo >= sh.front_len) {
            w.status = aot.status_done;
            return aot.status_done;
        }
        const hi = @min(lo + sh.chunk, sh.front_len);
        const r = work_chunk(L, &ctx, lo, hi);
        if (r != 0) return r;
    }
}

pub fn seed_lanes(
    comptime L: usize,
    sh: *aot.Shared,
    w: *aot.Worker,
    jp: *const JitProg,
    states: [*]const u64,
    n: u64,
) c_int {
    assert(n <= gpu_ir.max_init_states);
    var ctx: ExecCtx = .{
        .sh = sh,
        .w = w,
        .jp = jp,
        .cur = states,
        .wid = w.worker_id,
        .single_worker = 1,
    };
    for (0..@as(usize, @intCast(n))) |i| {
        const st = states + i * L;
        ctx.cur = st;
        const r = cand_init_lanes(L, &ctx, st);
        if (r != 0) {
            w.status = @intCast(r);
            return r;
        }
    }
    w.status = aot.status_done;
    assert(w.distinct <= w.generated);
    return 0;
}

fn cand_init_lanes(comptime L: usize, ctx: *ExecCtx, st: [*]const u64) c_int {
    const w = ctx.w;
    const jp = ctx.jp;
    assert(jp.lanes == L);
    assert(w.out_len <= w.out_cap);
    w.generated += 1;
    if ((st[L - 1] & topk) != 0) return aot.status_bail;
    if (jp.dom_fn) |df| {
        var ok: u32 = 0;
        if (df(ctx, st, null, &ok) != 0 or ok == 0) return aot.status_bail;
    }
    var allowed: u32 = 1;
    if (jp.cons_fn) |cf| {
        if (cf(ctx, st, null, &allowed) != 0) return aot.status_bail;
    }
    if (allowed != 0) {
        var raw: [L]u64 = undefined;
        inline for (0..L) |i| raw[i] = st[i];
        var k: [L]u64 = raw;
        if (jp.sym != null) {
            if (!canon_key_lanes(L, jp, &raw, &k)) return aot.status_bail;
        }
        const r = tab_insert_lanes(L, ctx.sh, &k, hash_lanes(L, &k), true);
        if (r < 0) return aot.status_bail;
        if (r == 0) return 0;
        w.distinct += 1;
        if (w.out_len >= w.out_cap) return aot.status_bail;
    }
    var vi: i32 = -1;
    if (check_invs_mask(ctx, st, gpu_ir.all_invariants, &vi) != 0) return aot.status_bail;
    if (vi >= 0) return record_viol(L, ctx, aot.viol_invariant, vi, st);
    if (jp.impl_init_fns.len > 0) {
        var bad: i32 = -1;
        if (check_preds(ctx, jp.impl_init_fns, st, null, &bad) != 0) return aot.status_bail;
        if (bad >= 0) return record_viol(L, ctx, aot.viol_implied, -1, st);
    }
    if (allowed != 0) {
        const dst = w.out + @as(usize, @intCast(w.out_len)) * L;
        inline for (0..L) |i| dst[i] = st[i];
        w.out_len += 1;
    }
    assert(w.out_len <= w.out_cap);
    return 0;
}

fn rehash_lanes(comptime L: usize, sh: *aot.Shared, old: [*]const u64, lo: u64, hi: u64) c_int {
    const single = sh.single_worker != 0;
    assert(lo <= hi);
    var i: usize = @intCast(lo);
    const hi_u: usize = @intCast(hi);
    while (i < hi_u) : (i += 1) {
        const e = old + i * L;
        if (e[L - 1] == emptyk) continue;
        var k: [L]u64 = undefined;
        inline for (0..L) |j| k[j] = e[j];
        k[L - 1] &= ~topk;
        const h = hash_lanes(L, &k);
        if (tab_insert_lanes(L, sh, &k, h, single) != 1) return aot.status_bail;
    }
    assert(i == hi_u);
    return 0;
}
