//! BFS worker entry points (`work`, `seed`, `rehash`) specialized by lane count `1, 2, 4, 8`.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const rt_compact = @import("gpu_jit_rt_compact.zig");
const rt_tab = @import("gpu_jit_rt_tab.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const is_wasm_or_freestanding = rt_types.is_wasm_or_freestanding;

const ExecCtx = rt_types.ExecCtx;
const JitProg = rt_types.JitProg;
const canon_key_lanes = rt_tab.canon_key_lanes;
const check_invs_init = rt_tab.check_invs_init;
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
    stride_u64: u64,
) callconv(.c) c_int {
    const jp = jp_of(sh);
    assert(w.worker_id < 256);
    assert(stride_u64 >= jp.lanes);
    return switch (jp.lanes) {
        1 => seed_lanes(1, sh, w, jp, states, n, stride_u64),
        2 => seed_lanes(2, sh, w, jp, states, n, stride_u64),
        4 => seed_lanes(4, sh, w, jp, states, n, stride_u64),
        8 => seed_lanes(8, sh, w, jp, states, n, stride_u64),
        else => unreachable,
    };
}

pub fn rehash_entry(sh: *aot.Shared, old: [*]const u64, lo: u64, hi: u64) callconv(.c) c_int {
    const jp = jp_of(sh);
    assert(lo <= hi);
    if (sh.old_tab_mode != 0 or sh.tab_mode != 0) {
        return switch (jp.lanes) {
            1 => rt_compact.rehash_compact(1, sh, old, lo, hi),
            2 => rt_compact.rehash_compact(2, sh, old, lo, hi),
            4 => rt_compact.rehash_compact(4, sh, old, lo, hi),
            8 => rt_compact.rehash_compact(8, sh, old, lo, hi),
            else => unreachable,
        };
    }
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
    if (w.out_cap - w.out_len < aot.max_fresh) {
        if (sh.roll_out) |rf| {
            const rr = rf(sh, w);
            if (rr != 0) return rr;
            assert(w.out_cap - w.out_len >= aot.max_fresh);
        } else return aot.status_out_full;
    }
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
            // Keep probing duplicates even at the exact cap. A fresh insertion with
            // zero budget is the first state exceeding it, just as in general BFS.
            if (single and sh.max_states == sh.grow_at and sh.max_states != 0) {
                assert(old <= sh.max_states);
                w.budget += sh.max_states - old;
                sh.reserved.* = sh.max_states;
                return 0;
            }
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

fn maybe_run_batch(
    comptime L: usize,
    ctx: *ExecCtx,
    i: u64,
    hi: u64,
    out_next: *u64,
) ?c_int {
    const bf = ctx.jp.batch_fn orelse return null;
    const sh = ctx.sh;
    const w = ctx.w;
    assert(i < hi);
    if (ctx.single_worker == 0 or ctx.pend_head != ctx.pend_tail or
        ctx.st_head != ctx.st_tail or sh.stop.* != 0 or
        w.out_cap - w.out_len < aot.max_fresh or w.budget < aot.max_fresh)
    {
        return null;
    }
    var batch_st: c_int = -1;
    const next_i = bf(ctx, i, hi, &batch_st);
    assert(batch_st >= -1);
    assert(next_i >= i);
    assert(next_i <= hi);
    out_next.* = next_i;
    if (batch_st == -1) return 0;
    return finish_state(L, ctx, batch_st);
}

pub fn work_chunk(comptime L: usize, ctx: *ExecCtx, lo: u64, hi: u64) c_int {
    assert(lo < hi);
    return work_chunk_seg(L, ctx, ctx.sh.front, lo, hi);
}

inline fn load_cur_state(
    comptime L: usize,
    ctx: *ExecCtx,
    seg_ptr: [*]const u64,
    slot: u32,
    i: u64,
) void {
    assert(slot < ring_cap);
    assert(ctx.jp.lanes == L);
    if (comptime L == 1) {
        if (ctx.sh.compact_front_u32 != 0) {
            const seg32: [*]const u32 = @ptrCast(seg_ptr);
            ctx.st_u32_buf[slot] = seg32[@intCast(i)];
            ctx.cur = @ptrCast(&ctx.st_u32_buf[slot]);
        } else {
            ctx.cur = seg_ptr + @as(usize, @intCast(i));
        }
    } else {
        ctx.cur = seg_ptr + @as(usize, @intCast(i)) * L;
    }
}

pub fn work_chunk_seg(
    comptime L: usize,
    ctx: *ExecCtx,
    seg_ptr: [*]const u64,
    lo: u64,
    hi: u64,
) c_int {
    assert(lo < hi);
    assert(if (ctx.sh.morsels != null) hi <= aot.seg_cap else hi <= ctx.sh.front_len);
    const sh = ctx.sh;
    const w = ctx.w;
    const jp = ctx.jp;
    var i = lo;
    while (i < hi) {
        var next_i: u64 = i;
        if (maybe_run_batch(L, ctx, i, hi, &next_i)) |br| {
            if (br != 0) return br;
            i = next_i;
            continue;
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
                w.left_seg = ctx.cur_seg_id;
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
        load_cur_state(L, ctx, seg_ptr, slot, i);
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
    const use_morsels = sh.morsels != null;
    const step: u64 = if (use_morsels) 1 else sh.chunk;
    const limit: u64 = if (use_morsels) sh.morsel_count else sh.front_len;
    assert(step >= 1);
    assert(jp.lanes == L);
    var ctx: ExecCtx = .{
        .sh = sh,
        .w = w,
        .jp = jp,
        .cur = sh.front,
        .wid = w.worker_id,
        .single_worker = @intFromBool(single),
    };
    if (comptime !is_wasm_or_freestanding and L <= 2) {
        if (sh.filt_caches) |base| {
            const stride: usize = @intCast(sh.filt_cache_stride);
            ctx.filt_cache_ptr = base + @as(usize, w.worker_id) * stride;
            ctx.filt_cache_mask = @intCast((stride / L) - 1);
        }
    }
    while (true) {
        const idx = if (is_wasm_or_freestanding or single) blk_c: {
            assert(single);
            const v = sh.cursor.*;
            sh.cursor.* = v + step;
            break :blk_c v;
        } else @atomicRmw(u64, sh.cursor, .Add, step, .monotonic);
        if (idx >= limit) {
            w.status = aot.status_done;
            return aot.status_done;
        }
        const r = if (use_morsels) blk_m: {
            const m = sh.morsels.?[@intCast(idx)];
            const seg_ptr = sh.segs.?[m.seg_id];
            ctx.cur_seg_id = m.seg_id;
            if (single) {
                sh.front = seg_ptr;
                sh.front_len = m.hi;
            }
            break :blk_m work_chunk_seg(L, &ctx, seg_ptr, m.lo, m.hi);
        } else work_chunk_seg(L, &ctx, sh.front, idx, @min(idx + step, limit));
        if (r != 0) return r;
    }
}

fn seed_single(
    comptime L: usize,
    ctx: *ExecCtx,
    states: [*]const u64,
    n: u64,
    stride_u64: u64,
) c_int {
    const w = ctx.w;
    assert(stride_u64 >= L);
    for (0..@as(usize, @intCast(n))) |i| {
        const st = states + i * @as(usize, @intCast(stride_u64));
        ctx.cur = st;
        const r = cand_init_lanes(L, ctx, st);
        if (r != 0) {
            w.seed_fail_idx = i;
            w.status = @intCast(r);
            return r;
        }
    }
    w.status = aot.status_done;
    assert(w.distinct <= w.generated);
    return 0;
}

fn seed_parallel(
    comptime L: usize,
    ctx: *ExecCtx,
    states: [*]const u64,
    n: u64,
    stride_u64: u64,
) c_int {
    const sh = ctx.sh;
    const w = ctx.w;
    const morsel = sh.chunk;
    assert(morsel >= 1);
    assert(stride_u64 >= L);
    assert(ctx.jp.sym == null);
    const min_fail_ptr = sh.seed_min_fail;
    var lo: u64 = @as(u64, w.worker_id) * morsel;
    while (lo < n) {
        if (min_fail_ptr) |mp| {
            if (lo >= @atomicLoad(u64, mp, .acquire)) break;
        }
        const hi = @min(lo + morsel, n);
        var i: u64 = lo;
        while (i < hi) : (i += 1) {
            if (((i - lo) & 63) == 0) {
                if (min_fail_ptr) |mp| {
                    if (i >= @atomicLoad(u64, mp, .acquire)) {
                        w.status = aot.status_done;
                        return 0;
                    }
                }
            }
            const st = states + @as(usize, @intCast(i * stride_u64));
            ctx.cur = st;
            const r = cand_init_lanes(L, ctx, st);
            if (r != 0) {
                w.seed_fail_idx = i;
                if (min_fail_ptr) |mp| {
                    _ = @atomicRmw(u64, mp, .Min, i, .acq_rel);
                }
                w.status = @intCast(r);
                return r;
            }
        }
        lo = @atomicRmw(u64, sh.cursor, .Add, morsel, .acq_rel);
    }
    w.status = aot.status_done;
    assert(w.distinct <= w.generated);
    return 0;
}

pub fn seed_lanes(
    comptime L: usize,
    sh: *aot.Shared,
    w: *aot.Worker,
    jp: *const JitProg,
    states: [*]const u64,
    n: u64,
    stride_u64: u64,
) c_int {
    assert(n <= gpu_ir.max_init_states);
    assert(stride_u64 >= L);
    const single = is_wasm_or_freestanding or sh.single_worker != 0;
    var ctx: ExecCtx = .{
        .sh = sh,
        .w = w,
        .jp = jp,
        .cur = states,
        .wid = w.worker_id,
        .single_worker = @intFromBool(single),
    };
    if (single) return seed_single(L, &ctx, states, n, stride_u64);
    return seed_parallel(L, &ctx, states, n, stride_u64);
}

inline fn check_init_preds(comptime L: usize, ctx: *ExecCtx, st: [*]const u64) c_int {
    const jp = ctx.jp;
    var vi: i32 = -1;
    if (check_invs_init(L, ctx, st, &vi) != 0) return aot.status_bail;
    if (vi >= 0) return record_viol(L, ctx, aot.viol_invariant, vi, st);
    if (jp.impl_init_fns.len > 0) {
        var bad: i32 = -1;
        if (check_preds(ctx, jp.impl_init_fns, st, null, &bad) != 0) return aot.status_bail;
        if (bad >= 0) return record_viol(L, ctx, aot.viol_implied, -1, st);
    }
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
    // Parallel seed has no symmetry; check predicates before dedup so earlier duplicates still
    // report their own violation/bail index ahead of any later failure.
    if (ctx.single_worker == 0) {
        assert(jp.sym == null);
        const pr = check_init_preds(L, ctx, st);
        if (pr != 0) return pr;
    }
    if (allowed != 0) {
        var raw: [L]u64 = undefined;
        inline for (0..L) |i| raw[i] = st[i];
        var k: [L]u64 = raw;
        if (jp.sym != null) {
            if (!canon_key_lanes(L, jp, &raw, &k)) return aot.status_bail;
        }
        const r = tab_insert_lanes(L, ctx.sh, &k, hash_lanes(L, &k), ctx.single_worker != 0);
        if (r < 0) return aot.status_bail;
        if (r == 0) return 0;
        w.distinct += 1;
        if (w.out_len >= w.out_cap) {
            if (ctx.sh.roll_out) |rf| {
                const rr = rf(ctx.sh, w);
                if (rr != 0) return rr;
                assert(w.out_len < w.out_cap);
            } else return aot.status_out_full;
        }
    }
    if (ctx.single_worker != 0) {
        const pr = check_init_preds(L, ctx, st);
        if (pr != 0) return pr;
    }
    if (allowed != 0) rt_tab.write_out_state(L, ctx.sh, w, st);
    assert(w.out_len <= w.out_cap);
    return 0;
}

pub fn rehash_lanes(comptime L: usize, sh: *aot.Shared, old: [*]const u64, lo: u64, hi: u64) c_int {
    const single = sh.single_worker != 0;
    assert(lo <= hi);
    var i: usize = @intCast(lo);
    const hi_u: usize = @intCast(hi);
    while (i < hi_u) : (i += 1) {
        const e = old + i * L;
        if (e[L - 1] == emptyk) continue;
        var k: [L]u64 = undefined;
        inline for (0..L) |j| k[j] = e[j];
        k[L - 1] &= if (L == 1) ~topk else sh.tab_last_mask;
        const h = hash_lanes(L, &k);
        if (tab_insert_lanes(L, sh, &k, h, single) != 1) return aot.status_bail;
    }
    assert(i == hi_u);
    return 0;
}
