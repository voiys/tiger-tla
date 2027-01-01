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

const wy_s0: u64 = 0xa076_1d64_78bd_642f;
const wy_s1: u64 = 0xe703_7ed1_a0b4_28db;

inline fn wymix(a: u64, b: u64) u64 {
    comptime assert((wy_s0 & 1) == 1);
    comptime assert((wy_s1 & 1) == 1);
    const p: u128 = @as(u128, a) * @as(u128, b);
    return @as(u64, @truncate(p)) ^ @as(u64, @truncate(p >> 64));
}

pub inline fn hash_lanes(comptime L: usize, k: *const [L]u64) u64 {
    comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
    comptime assert((wy_s0 & 1) == 1);
    if (comptime is_wasm_or_freestanding) {
        var h: u64 = ir.mix64(k[0] ^ 0x9e3779b97f4a7c15);
        inline for (1..L) |i| h = ir.mix64(h ^ k[i]);
        return h;
    }
    return switch (L) {
        1 => wymix(k[0] ^ wy_s0, wy_s1),
        2 => wymix(k[0] ^ wy_s0, wy_s1) ^ wymix(k[1] ^ wy_s1, wy_s0),
        4 => blk: {
            const a = wymix(k[0] ^ wy_s0, k[1] ^ wy_s1);
            const b = wymix(k[2] ^ ~wy_s0, k[3] ^ ~wy_s1);
            break :blk wymix(a ^ b, wy_s0);
        },
        8 => blk: {
            const a = wymix(k[0] ^ wy_s0, k[1] ^ wy_s1);
            const b = wymix(k[2] ^ ~wy_s0, k[3] ^ ~wy_s1);
            const c = wymix(k[4] ^ (wy_s0 +% 2), k[5] ^ (wy_s1 +% 2));
            const d = wymix(k[6] ^ ~(wy_s0 +% 2), k[7] ^ ~(wy_s1 +% 2));
            break :blk wymix((a ^ b) ^ (c ^ d), wy_s0);
        },
        else => comptime unreachable,
    };
}

/// Loop-invariant snapshot of the visited table hoisted once per drain batch / insert.
const TabView = struct {
    tab: [*]u64,
    mask: usize,
    last_mask: u64,
    tag_mask: u64,

    inline fn init(comptime L: usize, sh: *const aot.Shared) TabView {
        comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
        assert(sh.tab_mask > 0);
        assert(std.math.isPowerOfTwo(sh.tab_mask + 1));
        assert(sh.tab_mask < std.math.maxInt(usize) / L);
        const last_mask = if (L == 1) ~topk else sh.tab_last_mask;
        assert((last_mask & topk) == 0);
        return .{
            .tab = sh.tab,
            .mask = @intCast(sh.tab_mask),
            .last_mask = last_mask,
            .tag_mask = ~topk & ~last_mask,
        };
    }
};

pub fn tab_insert_lanes(
    comptime L: usize,
    sh: *aot.Shared,
    k: *const [L]u64,
    h: u64,
    single_worker: bool,
) c_int {
    const tv = TabView.init(L, sh);
    assert((k[L - 1] & ~tv.last_mask) == 0);
    if (comptime is_wasm_or_freestanding) {
        assert(single_worker);
        return tab_insert_view(L, false, false, tv, {}, k, {}, h);
    }
    if (single_worker) return tab_insert_view(L, false, false, tv, {}, k, {}, h);
    return tab_insert_view(L, true, false, tv, {}, k, {}, h);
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
inline fn tab_claim(
    comptime L: usize,
    e: [*]u64,
    k: *const [L]u64,
    tag: u64,
    last_mask: u64,
) ?u64 {
    assert((k[L - 1] & topk) == 0);
    assert((tag & (last_mask | topk)) == (k[L - 1] | topk));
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

/// Whether slot `e`, whose settled control word already matched `tag`, holds key `k`.
inline fn tab_key_eq_fast(
    comptime L: usize,
    comptime atomic: bool,
    e: [*]const u64,
    k: *const [L]u64,
) bool {
    comptime assert(L >= 1);
    comptime assert(L <= 8);
    if (comptime L == 1) return true;
    var diff: u64 = 0;
    inline for (0..L - 1) |i| {
        const word = if (atomic) @atomicLoad(u64, &e[i], .monotonic) else e[i];
        diff |= word ^ k[i];
    }
    return diff == 0;
}

/// Inserts `k` into `tv`: 1 = fresh, 0 = already present, -1 = table full.
/// `atomic` selects the concurrent claim protocol; `checked` runs `dom_fn` on actual state
/// `st` ONLY on a miss (sound whenever every entry already in `tv.tab` passed `dom_fn` and
/// symmetry preserves domains; non-1 results of the domain check are returned as-is).
/// `TabView.init` proves `mask < maxInt(usize) / L`, so wrapping probe arithmetic is bounded.
inline fn tab_insert_view(
    comptime L: usize,
    comptime atomic: bool,
    comptime checked: bool,
    tv: TabView,
    ctx: if (checked) *ExecCtx else void,
    k: *const [L]u64,
    st: if (checked) *const [L]u64 else void,
    h: u64,
) c_int {
    const mask = tv.mask;
    const tab = tv.tab;
    const last_mask = tv.last_mask;
    const tag = k[L - 1] | (h & tv.tag_mask) | topk;
    var slot: usize = @as(usize, @truncate(h)) & mask;
    var dom_ok = false;
    var p: usize = 0;
    while (true) {
        const e = tab + (slot *% L);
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
            ctl = tab_claim(L, e, k, tag, last_mask) orelse return 1;
        }
        if (atomic) {
            while (ctl == busyk) {
                std.atomic.spinLoopHint();
                ctl = @atomicLoad(u64, &e[L - 1], .acquire);
            }
        }
        if (ctl == tag and tab_key_eq_fast(L, atomic, e, k)) return 0;
        if (p == mask) return -1;
        p +%= 1;
        slot = (slot +% 1) & mask;
    }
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

noinline fn drain_fresh_hit(comptime L: usize, ctx: *ExecCtx, sid: usize, idx: usize) c_int {
    const w = ctx.w;
    assert(sid < ring_cap);
    assert(idx < ring_cap);
    const st: *const [L]u64 = ctx.pend_st[idx * L ..][0..L];
    w.distinct += 1;
    ctx.st_fresh[sid] += 1;
    if (ctx.st_fresh[sid] > aot.max_fresh or w.budget == 0) {
        ctx.bail_slot = @intCast(sid);
        if (w.budget == 0 and ctx.sh.max_states != 0) {
            // General BFS completes a source before stopping. Replay if we interrupted
            // that expansion or another candidate is still waiting for its probe.
            if (ctx.st_done[sid] == 0 or ctx.pend_head != ctx.pend_tail) return aot.status_bail;
            return aot.status_limit;
        }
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

fn drain_loop(
    comptime L: usize,
    comptime atomic: bool,
    comptime checked: bool,
    ctx: *ExecCtx,
    tv: TabView,
    count: u32,
) c_int {
    const jp = ctx.jp;
    const has_impl = jp.impl_fns.len > 0;
    const key_base: [*]const u64 = if (jp.sym != null) &ctx.pend_key else &ctx.pend_st;
    const pend_n = ctx.pend_tail -% ctx.pend_head;
    assert(count <= pend_n);
    assert(pend_n <= ring_cap);
    var head = ctx.pend_head;
    var done: u32 = 0;
    while (done < count) : (done +%= 1) {
        const idx: usize = head & ring_mask;
        head +%= 1;
        const sid: usize = ctx.pend_sid[idx] & ring_mask;
        ctx.st_rem[sid] -%= 1;
        const k: *const [L]u64 = @ptrCast(key_base + idx * L);
        const h = ctx.pend_h[idx];
        const r = if (checked)
            tab_insert_view(L, atomic, true, tv, ctx, k, ctx.pend_st[idx * L ..][0..L], h)
        else
            tab_insert_view(L, atomic, false, tv, {}, k, {}, h);
        if (r == 0 and !has_impl) continue;
        ctx.pend_head = head;
        if (r < 0) {
            ctx.bail_slot = @intCast(sid);
            return aot.status_bail;
        }
        if (r != 0) {
            const fr = drain_fresh_hit(L, ctx, sid, idx);
            if (fr != 0) return fr;
        }
        if (has_impl) {
            const st: *const [L]u64 = ctx.pend_st[idx * L ..][0..L];
            var bad: i32 = -1;
            if (check_preds(ctx, jp.impl_fns, ctx.st_cur[sid], st, &bad) != 0) {
                ctx.bail_slot = @intCast(sid);
                return aot.status_bail;
            }
            if (bad >= 0) return record_viol(L, ctx, aot.viol_implied, -1, st);
        }
    }
    ctx.pend_head = head;
    retire_states(ctx);
    return 0;
}

noinline fn drain_lanes(comptime L: usize, ctx: *ExecCtx, count: u32) c_int {
    const jp = ctx.jp;
    const tv = TabView.init(L, ctx.sh);
    const single = ctx.single_worker != 0;
    const defer_dom = jp.dom_fn != null and jp.cons_fn == null and jp.impl_fns.len == 0;
    assert(count <= ring_cap);
    if (comptime is_wasm_or_freestanding) {
        return if (defer_dom)
            drain_loop(L, false, true, ctx, tv, count)
        else
            drain_loop(L, false, false, ctx, tv, count);
    }
    if (single) {
        return if (defer_dom)
            drain_loop(L, false, true, ctx, tv, count)
        else
            drain_loop(L, false, false, ctx, tv, count);
    }
    return if (defer_dom)
        drain_loop(L, true, true, ctx, tv, count)
    else
        drain_loop(L, true, false, ctx, tv, count);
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
    if (comptime L == 1) return a[0] == b[0];
    var diff: u64 = 0;
    inline for (0..L) |i| diff |= a[i] ^ b[i];
    return diff == 0;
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

/// Evaluates eager `dom_fn` and `cons_fn` on the `!fast` candidate path.
/// Returns `null` when the candidate is allowed into the prefetch ring, or a `c_int` status
/// (`0` if constraint-filtered cleanly, non-zero on bail/violation).
inline fn cand_check_slow(
    comptime L: usize,
    ctx: *ExecCtx,
    nx: [*]const u64,
    im: u64,
) ?c_int {
    const jp = ctx.jp;
    assert(jp.lanes == L);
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
    return null;
}

inline fn ring_enqueue_hash(comptime L: usize, ctx: *ExecCtx, idx: usize, h: u64, im: u64) c_int {
    comptime assert(L == 1 or L == 2 or L == 4 or L == 8);
    assert(idx < ring_cap);
    const next_tail = ctx.pend_tail +% 1;
    ctx.pend_tail = next_tail;
    ctx.pend_h[idx] = h;
    ctx.pend_im[idx] = im;
    const sid: usize = ctx.cur_st_slot & ring_mask;
    ctx.pend_sid[idx] = @truncate(sid);
    ctx.st_rem[sid] +%= 1;
    const sh = ctx.sh;
    const mask: usize = @truncate(sh.tab_mask);
    const slot_ptr = sh.tab + ((@as(usize, @truncate(h)) & mask) *% L);
    @prefetch(&slot_ptr[L - 1], .{ .rw = .read, .locality = 3, .cache = .data });
    const pend_n = next_tail -% ctx.pend_head;
    if (pend_n == ring_cap) return drain_lanes(L, ctx, drain_step);
    return 0;
}

/// Out-of-line symmetry canonicalization tail so the common non-sym `cand_lanes` fast path
/// stays a zero-frame, zero-stack-canary leaf function with tail-call `drain_lanes`.
noinline fn cand_sym_finish(comptime L: usize, ctx: *ExecCtx, im: u64) c_int {
    const jp = ctx.jp;
    assert(jp.sym != null);
    assert(jp.lanes == L);
    const idx: usize = ctx.pend_tail & ring_mask;
    const st = ctx.pend_st[idx * L ..][0..L];
    const dst_key = ctx.pend_key[idx * L ..][0..L];
    if (!canon_key_lanes(L, jp, st, dst_key)) {
        ctx.bail_slot = ctx.cur_st_slot;
        return aot.status_bail;
    }
    const h = hash_lanes(L, dst_key);
    return ring_enqueue_hash(L, ctx, idx, h, im);
}

pub inline fn cand_lanes(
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
    w.generated +%= mult;
    ctx.emitted +|= @intCast(@min(mult, std.math.maxInt(u32)));
    const nx: [*]const u64 = &ctx.os;
    var raw: [L]u64 = undefined;
    inline for (0..L) |i| raw[i] = nx[i];
    if ((raw[L - 1] & topk) != 0) {
        ctx.bail_slot = ctx.cur_st_slot;
        return aot.status_bail;
    }
    if (jp.impl_fns.len == 0 and lanes_eql(L, &raw, ctx.cur)) return 0;
    if (comptime !fast) {
        if (cand_check_slow(L, ctx, nx, im)) |rc| return rc;
    }
    const idx: usize = ctx.pend_tail & ring_mask;
    const st = ctx.pend_st[idx * L ..][0..L];
    inline for (0..L) |i| st[i] = raw[i];
    if (jp.sym != null) return cand_sym_finish(L, ctx, im);
    const h = hash_lanes(L, &raw);
    return ring_enqueue_hash(L, ctx, idx, h, im);
}
