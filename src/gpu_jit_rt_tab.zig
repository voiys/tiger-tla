//! Lock-free visited table insertion, prefetch ring draining, and candidate emission kernels.

const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const is_wasm_or_freestanding = builtin.target.cpu.arch == .wasm32 or
    builtin.target.os.tag == .freestanding;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const rt_sym = @import("gpu_jit_rt_sym.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const ExecCtx = rt_types.ExecCtx;
const JitProg = rt_types.JitProg;
const PredFn = rt_types.PredFn;
const busyk = rt_types.busyk;
const canonicalize_lanes = rt_sym.canonicalize_lanes;
const drain_step = rt_types.drain_step;
const emptyk = rt_types.emptyk;
const ring_cap = rt_types.ring_cap;
const ring_mask = rt_types.ring_mask;
const topk = rt_types.topk;

pub inline fn hash_lanes(comptime L: usize, k: *const [L]u64) u64 {
    var h: u64 = ir.mix64(k[0] ^ 0x9e3779b97f4a7c15);
    inline for (1..L) |i| h = ir.mix64(h ^ k[i]);
    return h;
}

pub fn tab_insert_lanes(
    comptime L: usize,
    sh: *aot.Shared,
    k: *const [L]u64,
    h: u64,
    single_worker: bool,
) c_int {
    assert(std.math.isPowerOfTwo(sh.tab_mask + 1));
    assert((k[L - 1] & topk) == 0);
    if (comptime is_wasm_or_freestanding) {
        assert(single_worker);
        return tab_insert(L, false, false, sh, {}, k, {}, h);
    }
    if (single_worker) return tab_insert(L, false, false, sh, {}, k, {}, h);
    return tab_insert(L, true, false, sh, {}, k, {}, h);
}

pub inline fn call_pred_safe(
    ctx: *ExecCtx,
    f: PredFn,
    cur: [*]const u64,
    nx: ?[*]const u64,
    out_ok: *u32,
) c_int {
    assert(ctx.jp.lanes >= 1);
    assert(ctx.jp.lanes <= 8);
    assert(ctx.ath <= 1);
    const save_lm = ctx.lm;
    const save_ath = ctx.ath;
    if (save_lm == 0 and save_ath == 0) {
        const rc = f(ctx, cur, nx, out_ok);
        ctx.lm = 0;
        ctx.ath = 0;
        return rc;
    }
    const save_locals = ctx.locals;
    const save_atv = ctx.atv;
    const rc = f(ctx, cur, nx, out_ok);
    ctx.locals = save_locals;
    ctx.lm = save_lm;
    ctx.atv = save_atv;
    ctx.ath = save_ath;
    return rc;
}

/// Checks `dom_fn` on a table miss: 1=ok, -2=bail.
fn check_miss_dom(comptime L: usize, ctx: *ExecCtx, k: *const [L]u64) c_int {
    assert((k[L - 1] & topk) == 0);
    assert(ctx.jp.lanes == L);
    assert(ctx.jp.dom_fn != null);
    var ok: u32 = 0;
    if (call_pred_safe(ctx, ctx.jp.dom_fn.?, k, null, &ok) != 0 or ok == 0) return -2;
    return 1;
}

/// Control word that beat us when claiming empty slot `e` for `k`, or null when this thread
/// published `k`: one-lane keys claim with the tag itself, wider keys park `busyk` first.
inline fn tab_claim(comptime L: usize, e: [*]u64, k: *const [L]u64, tag: u64) ?u64 {
    assert((k[L - 1] & topk) == 0);
    assert(tag == (k[L - 1] | topk));
    const want = if (L == 1) tag else busyk;
    if (@cmpxchgStrong(u64, &e[L - 1], emptyk, want, .acq_rel, .acquire)) |prev| {
        assert(prev != emptyk);
        return prev;
    }
    if (L > 1) {
        inline for (0..L - 1) |i| @atomicStore(u64, &e[i], k[i], .monotonic);
        @atomicStore(u64, &e[L - 1], tag, .release);
    }
    return null;
}

/// Whether slot `e`, whose settled control word `ctl` already matched, holds key `k`.
inline fn tab_key_eq(
    comptime L: usize,
    comptime atomic: bool,
    e: [*]u64,
    k: *const [L]u64,
    ctl: u64,
) bool {
    assert((k[L - 1] & topk) == 0);
    assert(ctl == (k[L - 1] | topk));
    var eq = true;
    inline for (0..L - 1) |i| {
        const word = if (atomic) @atomicLoad(u64, &e[i], .monotonic) else e[i];
        if (word != k[i]) eq = false;
    }
    return eq;
}

/// Inserts `k` into `sh.tab`: 1 = fresh, 0 = already present, -1 = table full.
/// `atomic` selects the concurrent claim protocol; `checked` runs `dom_fn` on actual state
/// `st` ONLY on a miss (sound whenever every entry already in `sh.tab` passed `dom_fn` and
/// symmetry preserves domains; non-1 results of the domain check are returned as-is).
/// Both flags are `comptime`, so the probe loop of each variant carries no extra branches.
fn tab_insert(
    comptime L: usize,
    comptime atomic: bool,
    comptime checked: bool,
    sh: *aot.Shared,
    ctx: if (checked) *ExecCtx else void,
    k: *const [L]u64,
    st: if (checked) *const [L]u64 else void,
    h: u64,
) c_int {
    const mask = sh.tab_mask;
    const tag = k[L - 1] | topk;
    var slot = h & mask;
    var dom_ok = false;
    assert(mask > 0);
    assert((k[L - 1] & topk) == 0);
    assert(std.math.isPowerOfTwo(mask + 1));
    var p: u64 = 0;
    while (p <= mask) : (p += 1) {
        const e = sh.tab + @as(usize, @intCast(slot)) * L;
        var ctl = if (atomic) @atomicLoad(u64, &e[L - 1], .acquire) else e[L - 1];
        if (ctl == emptyk) {
            if (checked and !dom_ok) {
                const chk = check_miss_dom(L, ctx, st);
                if (chk != 1) return chk;
                dom_ok = true;
            }
            if (!atomic) {
                inline for (0..L - 1) |i| e[i] = k[i];
                e[L - 1] = tag;
                return 1;
            }
            ctl = tab_claim(L, e, k, tag) orelse return 1;
        }
        if (atomic) {
            while (ctl == busyk) {
                std.atomic.spinLoopHint();
                ctl = @atomicLoad(u64, &e[L - 1], .acquire);
            }
        }
        if (ctl == tag and tab_key_eq(L, atomic, e, k, ctl)) return 0;
        slot = (slot + 1) & mask;
    }
    assert(p > mask);
    return -1;
}

pub fn record_viol(comptime L: usize, ctx: *ExecCtx, kind: u32, inv: i32, st: [*]const u64) c_int {
    const w = ctx.w;
    assert(kind == aot.viol_invariant or kind == aot.viol_deadlock or kind == aot.viol_implied);
    w.viol_kind = kind;
    w.viol_inv = inv;
    inline for (0..L) |i| w.viol_state[i] = st[i];
    inline for (L..8) |i| w.viol_state[i] = 0;
    assert(w.viol_kind == kind);
    return aot.status_violation;
}

pub fn check_preds(
    ctx: *ExecCtx,
    fns: []const PredFn,
    cur: [*]const u64,
    nx: ?[*]const u64,
    out_bad: *i32,
) c_int {
    assert(fns.len <= 65536);
    out_bad.* = -1;
    for (fns, 0..) |f, i| {
        var ok: u32 = 0;
        if (call_pred_safe(ctx, f, cur, nx, &ok) != 0) return aot.status_bail;
        if (ok == 0) {
            out_bad.* = @intCast(i);
            return 0;
        }
    }
    assert(out_bad.* == -1);
    return 0;
}

pub fn check_invs_mask(ctx: *ExecCtx, st: [*]const u64, im: u64, out_bad: *i32) c_int {
    const invs = ctx.jp.inv_fns;
    assert(invs.len <= 65536);
    out_bad.* = -1;
    if (invs.len == 0 or im == 0) return 0;
    if (im == gpu_ir.all_invariants or invs.len > 64) {
        return check_preds(ctx, invs, st, null, out_bad);
    }
    var m = im;
    while (m != 0) {
        const ix: usize = @intCast(@ctz(m));
        m &= m - 1;
        if (ix >= invs.len) continue;
        var ok: u32 = 0;
        if (call_pred_safe(ctx, invs[ix], st, null, &ok) != 0) return aot.status_bail;
        if (ok == 0) {
            out_bad.* = @intCast(ix);
            return 0;
        }
    }
    assert(out_bad.* == -1);
    return 0;
}

pub fn retire_states(ctx: *ExecCtx) void {
    const w = ctx.w;
    assert(ctx.st_tail -% ctx.st_head <= ring_cap);
    assert(ctx.pend_tail -% ctx.pend_head <= ring_cap);
    while (ctx.st_head != ctx.st_tail) {
        const s = ctx.st_head & ring_mask;
        if (ctx.st_done[s] == 0 or ctx.st_rem[s] != 0) break;
        const fr = ctx.st_fresh[s];
        w.expanded += 1;
        w.deg_sum += fr;
        if (fr > w.deg_max) w.deg_max = fr;
        assert(fr < aot.deg_cap);
        w.deg_hist[fr] += 1;
        ctx.st_head +%= 1;
    }
}

inline fn ensure_out_slot(ctx: *ExecCtx, sid: usize) c_int {
    const w = ctx.w;
    assert(w.out_len <= w.out_cap);
    if (w.out_len < w.out_cap) return 0;
    if (ctx.sh.roll_out) |rf| {
        const rr = rf(ctx.sh, w);
        if (rr != 0) {
            ctx.bail_slot = @intCast(sid);
            return rr;
        }
        assert(w.out_len < w.out_cap);
        return 0;
    }
    ctx.bail_slot = @intCast(sid);
    return aot.status_out_full;
}

inline fn drain_fresh_hit(comptime L: usize, ctx: *ExecCtx, sid: usize, idx: usize) c_int {
    const w = ctx.w;
    const st: *const [L]u64 = ctx.pend_st[idx * L ..][0..L];
    w.distinct += 1;
    ctx.st_fresh[sid] += 1;
    if (ctx.st_fresh[sid] > aot.max_fresh or w.budget == 0) {
        ctx.bail_slot = @intCast(sid);
        return aot.status_bail;
    }
    const er = ensure_out_slot(ctx, sid);
    if (er != 0) return er;
    w.budget -= 1;
    if (ctx.jp.inv_fns.len > 0) {
        var vi: i32 = -1;
        if (check_invs_mask(ctx, st, ctx.pend_im[idx], &vi) != 0) {
            ctx.bail_slot = @intCast(sid);
            return aot.status_bail;
        }
        if (vi >= 0) return record_viol(L, ctx, aot.viol_invariant, vi, st);
    }
    const dst = w.out + @as(usize, @intCast(w.out_len)) * L;
    inline for (0..L) |i| dst[i] = st[i];
    w.out_len += 1;
    return 0;
}

fn drain_lanes(comptime L: usize, ctx: *ExecCtx, count: u32) c_int {
    const sh = ctx.sh;
    const jp = ctx.jp;
    const single = ctx.single_worker != 0;
    const defer_dom = jp.dom_fn != null and jp.cons_fn == null and jp.impl_fns.len == 0;
    const has_impl = jp.impl_fns.len > 0;
    const has_sym = jp.sym != null;
    const pend_n = ctx.pend_tail -% ctx.pend_head;
    assert(count <= pend_n);
    assert(pend_n <= ring_cap);
    var done: u32 = 0;
    while (done < count) : (done += 1) {
        const idx = ctx.pend_head & ring_mask;
        ctx.pend_head +%= 1;
        const sid: usize = ctx.pend_sid[idx];
        assert(ctx.st_rem[sid] > 0);
        ctx.st_rem[sid] -= 1;
        const st: *const [L]u64 = ctx.pend_st[idx * L ..][0..L];
        const k: *const [L]u64 = if (has_sym) ctx.pend_key[idx * L ..][0..L] else st;
        const h = ctx.pend_h[idx];
        const r = if (defer_dom)
            (if (is_wasm_or_freestanding or single)
                tab_insert(L, false, true, sh, ctx, k, st, h)
            else
                tab_insert(L, true, true, sh, ctx, k, st, h))
        else
            tab_insert_lanes(L, sh, k, h, single);
        if (r < 0) {
            ctx.bail_slot = @intCast(sid);
            return aot.status_bail;
        }
        if (r == 0 and !has_impl) continue;
        if (r != 0) {
            const fr = drain_fresh_hit(L, ctx, sid, idx);
            if (fr != 0) return fr;
        }
        if (has_impl) {
            var bad: i32 = -1;
            if (check_preds(ctx, jp.impl_fns, ctx.st_cur[sid], st, &bad) != 0) {
                ctx.bail_slot = @intCast(sid);
                return aot.status_bail;
            }
            if (bad >= 0) return record_viol(L, ctx, aot.viol_implied, -1, st);
        }
    }
    retire_states(ctx);
    return 0;
}

pub fn drain_all_lanes(comptime L: usize, ctx: *ExecCtx) c_int {
    const n = ctx.pend_tail -% ctx.pend_head;
    assert(n <= ring_cap);
    if (n > 0) {
        const r = drain_lanes(L, ctx, n);
        if (r != 0) return r;
    }
    retire_states(ctx);
    assert(ctx.pend_head == ctx.pend_tail);
    return 0;
}

/// Checks a constraint-filtered successor in exact TLC order: invariants first, then implied
/// actions. Evaluates pure read-only predicates on `nx` before draining the prefetch ring, and
/// drains earlier pending ring entries only on a bail or violation so constraint-heavy specs keep
/// their full 64-entry prefetch pipeline intact.
fn check_filtered_cand(comptime L: usize, ctx: *ExecCtx, nx: [*]const u64, im: u64) c_int {
    const jp = ctx.jp;
    assert(jp.lanes == L);
    assert((nx[L - 1] & topk) == 0);
    var vi: i32 = -1;
    if (check_invs_mask(ctx, nx, im, &vi) != 0) {
        const dr = drain_all_lanes(L, ctx);
        if (dr != 0) return dr;
        ctx.bail_slot = ctx.cur_st_slot;
        return aot.status_bail;
    }
    if (vi >= 0) {
        const dr = drain_all_lanes(L, ctx);
        if (dr != 0) return dr;
        return record_viol(L, ctx, aot.viol_invariant, vi, nx);
    }
    if (jp.impl_fns.len > 0) {
        var bad: i32 = -1;
        if (check_preds(ctx, jp.impl_fns, ctx.cur, nx, &bad) != 0) {
            const dr = drain_all_lanes(L, ctx);
            if (dr != 0) return dr;
            ctx.bail_slot = ctx.cur_st_slot;
            return aot.status_bail;
        }
        if (bad >= 0) {
            const dr = drain_all_lanes(L, ctx);
            if (dr != 0) return dr;
            return record_viol(L, ctx, aot.viol_implied, -1, nx);
        }
    }
    return 0;
}

inline fn lanes_eql(comptime L: usize, a: [*]const u64, b: [*]const u64) bool {
    comptime assert(L >= 1);
    comptime assert(L <= 8);
    assert(@intFromPtr(a) % @alignOf(u64) == 0);
    assert(@intFromPtr(b) % @alignOf(u64) == 0);
    inline for (0..L) |i| {
        if (a[i] != b[i]) return false;
    }
    return true;
}

pub inline fn canon_key_lanes(
    comptime L: usize,
    jp: *const JitProg,
    st: *const [L]u64,
    dst: *[L]u64,
) bool {
    const sym = &(jp.sym orelse unreachable);
    assert(jp.lanes == L);
    assert((st[L - 1] & topk) == 0);
    if (jp.sym_fn) |sf| return sf(st, dst, sym.maps.ptr) != 0;
    return canonicalize_lanes(L, sym, st, dst);
}

pub fn cand_lanes(
    comptime L: usize,
    comptime fast: bool,
    ctx: *ExecCtx,
    aid: u32,
    im: u64,
    mult: u64,
) c_int {
    const w = ctx.w;
    const jp = ctx.jp;
    assert(aid < 1 << 24);
    if (mult == 0) return 0;
    w.generated += mult;
    ctx.emitted +|= @intCast(@min(mult, std.math.maxInt(u32)));
    const nx: [*]const u64 = &ctx.os;
    if ((nx[L - 1] & topk) != 0) {
        ctx.bail_slot = ctx.cur_st_slot;
        return aot.status_bail;
    }
    if (jp.impl_fns.len == 0 and lanes_eql(L, nx, ctx.cur)) return 0;
    if (comptime !fast) {
        if (jp.dom_fn) |df| {
            var ok: u32 = 0;
            if (call_pred_safe(ctx, df, nx, null, &ok) != 0 or ok == 0) {
                ctx.bail_slot = ctx.cur_st_slot;
                return aot.status_bail;
            }
        }
        var allowed: u32 = 1;
        if (jp.cons_fn) |cf| {
            if (call_pred_safe(ctx, cf, nx, null, &allowed) != 0) {
                ctx.bail_slot = ctx.cur_st_slot;
                return aot.status_bail;
            }
        }
        if (allowed == 0) return check_filtered_cand(L, ctx, nx, im);
    }
    const idx = ctx.pend_tail & ring_mask;
    const st = ctx.pend_st[idx * L ..][0..L];
    inline for (0..L) |i| st[i] = nx[i];
    const key: *const [L]u64 = if (jp.sym != null) blk: {
        const dst_key = ctx.pend_key[idx * L ..][0..L];
        if (!canon_key_lanes(L, jp, st, dst_key)) {
            ctx.bail_slot = ctx.cur_st_slot;
            return aot.status_bail;
        }
        break :blk dst_key;
    } else st;
    ctx.pend_tail +%= 1;
    const h = hash_lanes(L, key);
    ctx.pend_h[idx] = h;
    ctx.pend_im[idx] = im;
    const sid = ctx.cur_st_slot;
    ctx.pend_sid[idx] = @intCast(sid);
    ctx.st_rem[sid] += 1;
    const slot_ptr = ctx.sh.tab + @as(usize, @intCast(h & ctx.sh.tab_mask)) * L;
    // Use non-temporal prefetch for >L3 tables (>= 8 MiB) so random probes don't evict hot lines.
    if (ctx.sh.tab_mask >= (1 << 20)) {
        @prefetch(slot_ptr, .{ .rw = .read, .locality = 0, .cache = .data });
    } else {
        @prefetch(slot_ptr, .{ .rw = .read, .locality = 1, .cache = .data });
    }
    const pend_n = ctx.pend_tail -% ctx.pend_head;
    assert(pend_n <= ring_cap);
    if (pend_n == ring_cap) return drain_lanes(L, ctx, drain_step);
    return 0;
}
