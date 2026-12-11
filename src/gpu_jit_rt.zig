//! Runtime execution context, BFS worker kernels, and C-ABI helpers for the native GPU-IR JIT.
//!
//! Shares the exact `aot.Shared` / `aot.Worker` ABI with `aot.Engine` so default-mode JIT runs
//! reuse the same parallel BFS engine, ping-pong frontiers, and `HostRuntime` without spawning
//! a C compiler. Hot loops (`tab_insert`, `cand`, `flush`, `work`, `seed`, `rehash`) are
//! comptime-specialized by lane count (`1, 2, 4, 8`) with a lock-free single-worker fast path.

const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const aot = @import("aot.zig");
const emit = @import("aot_c_emit.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const WordVal = gpu_ir.WordVal;

pub const page_size: usize = std.heap.page_size_min;
pub const supported: bool = builtin.cpu.arch == .x86_64 and builtin.os.tag == .linux;

const batch_cap: usize = 32;
const topk: u64 = @as(u64, 1) << 63;
const emptyk: u64 = 0;
const busyk: u64 = 1;

pub const ExpandFn = *const fn (ctx: *ExecCtx) callconv(.c) c_int;
pub const PredFn = *const fn (
    ctx: *ExecCtx,
    cur: [*]const u64,
    nx: ?[*]const u64,
    out_ok: *u32,
) callconv(.c) c_int;

pub const Pend = extern struct {
    st: [8]u64 = .{0} ** 8,
    h: u64 = 0,
    im: u64 = 0,
    aid: u32 = 0,
    _pad: u32 = 0,
};

pub const ExecCtx = extern struct {
    sh: *aot.Shared,
    w: *aot.Worker,
    jp: *const JitProg,
    cur: [*]const u64,
    emitted: u32 = 0,
    fresh: u32 = 0,
    wid: u32 = 0,
    single_worker: u32 = 0,
    os: [8]u64 = .{0} ** 8,
    oa: [8]u64 = .{0} ** 8,
    locals: [16]u64 = .{0} ** 16,
    lm: u64 = 0,
    lg: u64 = 0,
    atv: u64 = 0,
    ath: u32 = 0,
    emit_count: u32 = 0,
    np: u32 = 0,
    _pad0: u32 = 0,
    pend: [batch_cap]Pend = undefined,
};

pub const JitProg = struct {
    code_ptr: ?[*]align(page_size) u8 = null,
    code_len: usize = 0,
    prog: *const GpuProgram,
    lanes: u8,
    expand_fn: ExpandFn,
    inv_fns: []const PredFn = &.{},
    cons_fn: ?PredFn = null,
    dom_fn: ?PredFn = null,
    impl_fns: []const PredFn = &.{},
    impl_init_fns: []const PredFn = &.{},

    pub fn deinit(self: *JitProg, gpa: Allocator) void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        assert(self.code_len % page_size == 0);
        if (comptime supported) {
            if (self.code_ptr) |ptr| {
                _ = std.os.linux.munmap(ptr, self.code_len);
            }
        }
        if (self.inv_fns.len > 0) gpa.free(self.inv_fns);
        if (self.impl_fns.len > 0) gpa.free(self.impl_fns);
        if (self.impl_init_fns.len > 0) gpa.free(self.impl_init_fns);
        self.* = undefined;
    }

    pub fn make_library(self: *const JitProg) aot.Library {
        assert(self.lanes >= 1 and self.lanes <= 8);
        assert(self.code_ptr != null);
        return .{
            .dl = null,
            .abi = null,
            .work = work_entry,
            .seed = seed_entry,
            .rehash = rehash_entry,
            .lanes = self.lanes,
        };
    }
};

fn jp_of(sh: *aot.Shared) *const JitProg {
    const raw = sh.jit_ctx orelse unreachable;
    const jp: *const JitProg = @ptrCast(@alignCast(raw));
    assert(jp.lanes >= 1 and jp.lanes <= 8);
    assert(jp.code_ptr != null);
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

inline fn hash_lanes(comptime L: usize, k: *const [L]u64) u64 {
    var h: u64 = ir.mix64(k[0] ^ 0x9e3779b97f4a7c15);
    inline for (1..L) |i| h = ir.mix64(h ^ k[i]);
    return h;
}

fn tab_insert_lanes(
    comptime L: usize,
    sh: *aot.Shared,
    k: *const [L]u64,
    h: u64,
    single_worker: bool,
) c_int {
    assert(std.math.isPowerOfTwo(sh.tab_mask + 1));
    assert((k[L - 1] & topk) == 0);
    if (single_worker) return tab_insert_single(L, sh, k, h);
    return tab_insert_atomic(L, sh, k, h);
}

fn tab_insert_single(
    comptime L: usize,
    sh: *aot.Shared,
    k: *const [L]u64,
    h: u64,
) c_int {
    const mask = sh.tab_mask;
    const tag = k[L - 1] | topk;
    var slot = h & mask;
    assert(mask > 0);
    var p: u64 = 0;
    while (p <= mask) : (p += 1) {
        const e = sh.tab + slot * L;
        const ctl = e[L - 1];
        if (ctl == emptyk) {
            inline for (0..L - 1) |i| e[i] = k[i];
            e[L - 1] = tag;
            return 1;
        }
        if (ctl == tag) {
            var eq = true;
            inline for (0..L - 1) |i| {
                if (e[i] != k[i]) eq = false;
            }
            if (eq) return 0;
        }
        slot = (slot + 1) & mask;
    }
    assert(p > mask);
    return -1;
}

fn tab_insert_atomic(
    comptime L: usize,
    sh: *aot.Shared,
    k: *const [L]u64,
    h: u64,
) c_int {
    const mask = sh.tab_mask;
    const tag = k[L - 1] | topk;
    var slot = h & mask;
    assert(mask > 0);
    assert(std.math.isPowerOfTwo(mask + 1));
    var p: u64 = 0;
    while (p <= mask) : (p += 1) {
        const e = sh.tab + slot * L;
        var ctl = @atomicLoad(u64, &e[L - 1], .acquire);
        if (ctl == emptyk) {
            const want = if (L == 1) tag else busyk;
            if (@cmpxchgStrong(u64, &e[L - 1], emptyk, want, .acq_rel, .acquire)) |prev| {
                assert(prev != emptyk);
                ctl = prev;
            } else {
                if (L > 1) {
                    inline for (0..L - 1) |i| @atomicStore(u64, &e[i], k[i], .monotonic);
                    @atomicStore(u64, &e[L - 1], tag, .release);
                }
                return 1;
            }
        }
        while (ctl == busyk) {
            std.atomic.spinLoopHint();
            ctl = @atomicLoad(u64, &e[L - 1], .acquire);
        }
        if (ctl == tag) {
            var eq = true;
            inline for (0..L - 1) |i| {
                if (@atomicLoad(u64, &e[i], .monotonic) != k[i]) eq = false;
            }
            if (eq) return 0;
        }
        slot = (slot + 1) & mask;
    }
    assert(p > mask);
    return -1;
}

fn record_viol(comptime L: usize, ctx: *ExecCtx, kind: u32, inv: i32, st: [*]const u64) c_int {
    const w = ctx.w;
    assert(kind == emit.viol_invariant or kind == emit.viol_deadlock or kind == emit.viol_implied);
    w.viol_kind = kind;
    w.viol_inv = inv;
    inline for (0..L) |i| w.viol_state[i] = st[i];
    inline for (L..8) |i| w.viol_state[i] = 0;
    assert(w.viol_kind == kind);
    return emit.status_violation;
}

fn check_preds(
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
        if (f(ctx, cur, nx, &ok) != 0) return emit.status_bail;
        if (ok == 0) {
            out_bad.* = @intCast(i);
            return 0;
        }
    }
    assert(out_bad.* == -1);
    return 0;
}

fn check_invs_mask(ctx: *ExecCtx, st: [*]const u64, im: u64, out_bad: *i32) c_int {
    const invs = ctx.jp.inv_fns;
    assert(invs.len <= 65536);
    out_bad.* = -1;
    if (im == gpu_ir.all_invariants or invs.len > 64) {
        return check_preds(ctx, invs, st, null, out_bad);
    }
    var m = im;
    while (m != 0) {
        const ix: usize = @intCast(@ctz(m));
        m &= m - 1;
        if (ix >= invs.len) continue;
        var ok: u32 = 0;
        if (invs[ix](ctx, st, null, &ok) != 0) return emit.status_bail;
        if (ok == 0) {
            out_bad.* = @intCast(ix);
            return 0;
        }
    }
    assert(out_bad.* == -1);
    return 0;
}

fn flush_lanes(comptime L: usize, ctx: *ExecCtx) c_int {
    const w = ctx.w;
    const sh = ctx.sh;
    const single = ctx.single_worker != 0;
    assert(ctx.np <= batch_cap);
    for (ctx.pend[0..ctx.np]) |*p| {
        const k: *const [L]u64 = p.st[0..L];
        const r = tab_insert_lanes(L, sh, k, p.h, single);
        if (r < 0) return emit.status_bail;
        if (r == 0) continue;
        w.distinct += 1;
        ctx.fresh += 1;
        if (ctx.fresh > emit.max_fresh or w.out_len >= w.out_cap or w.budget == 0) {
            return emit.status_bail;
        }
        w.budget -= 1;
        var vi: i32 = -1;
        if (check_invs_mask(ctx, &p.st, p.im, &vi) != 0) return emit.status_bail;
        if (vi >= 0) return record_viol(L, ctx, emit.viol_invariant, vi, &p.st);
        const dst = w.out + w.out_len * L;
        inline for (0..L) |i| dst[i] = k[i];
        w.out_len += 1;
    }
    ctx.np = 0;
    assert(ctx.np == 0);
    return 0;
}

fn cand_lanes(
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
    if ((nx[L - 1] & topk) != 0) return emit.status_bail;
    if (comptime !fast) {
        if (jp.dom_fn) |df| {
            var ok: u32 = 0;
            if (df(ctx, nx, null, &ok) != 0 or ok == 0) return emit.status_bail;
        }
        var allowed: u32 = 1;
        if (jp.cons_fn) |cf| {
            if (cf(ctx, nx, null, &allowed) != 0) return emit.status_bail;
        }
        if (jp.impl_fns.len > 0) {
            var bad: i32 = -1;
            if (check_preds(ctx, jp.impl_fns, ctx.cur, nx, &bad) != 0) return emit.status_bail;
            if (bad >= 0) return record_viol(L, ctx, emit.viol_implied, -1, nx);
        }
        if (allowed == 0) {
            var vi: i32 = -1;
            if (check_invs_mask(ctx, nx, im, &vi) != 0) return emit.status_bail;
            if (vi >= 0) return record_viol(L, ctx, emit.viol_invariant, vi, nx);
            return 0;
        }
    }
    const p = &ctx.pend[ctx.np];
    ctx.np += 1;
    inline for (0..L) |i| p.st[i] = nx[i];
    p.h = hash_lanes(L, p.st[0..L]);
    p.im = im;
    p.aid = aid;
    const slot_ptr = ctx.sh.tab + (p.h & ctx.sh.tab_mask) * L;
    @prefetch(slot_ptr, .{ .rw = .write, .locality = 1, .cache = .data });
    assert(ctx.np <= batch_cap);
    if (ctx.np == batch_cap) return flush_lanes(L, ctx);
    return 0;
}

fn prep_worker(sh: *aot.Shared, w: *aot.Worker) c_int {
    assert(w.out_cap >= w.out_len);
    const single = sh.single_worker != 0;
    const stopped = if (single) sh.stop.* else @atomicLoad(u32, sh.stop, .monotonic);
    if (stopped != 0) return emit.status_stopped;
    if (w.out_cap - w.out_len < emit.max_fresh) return emit.status_out_full;
    if (w.budget < emit.max_fresh) {
        const blk: u64 = emit.reserve_block;
        const old = if (single) blk_s: {
            const v = sh.reserved.*;
            sh.reserved.* = v + blk;
            break :blk_s v;
        } else @atomicRmw(u64, sh.reserved, .Add, blk, .monotonic);
        if (old + blk > sh.grow_at) {
            if (single) {
                if (sh.stop.* == 0) sh.stop.* = 1;
            } else {
                _ = @cmpxchgStrong(u32, sh.stop, 0, 1, .monotonic, .monotonic);
            }
            return emit.status_grow;
        }
        w.budget += blk;
    }
    assert(w.budget >= emit.max_fresh);
    return 0;
}

fn work_lanes(comptime L: usize, sh: *aot.Shared, w: *aot.Worker, jp: *const JitProg) c_int {
    const single = sh.single_worker != 0;
    assert(sh.chunk >= 1);
    var ctx: ExecCtx = .{
        .sh = sh,
        .w = w,
        .jp = jp,
        .cur = sh.front,
        .wid = w.worker_id,
        .single_worker = @intFromBool(single),
    };
    while (true) {
        const lo = if (single) blk_c: {
            const v = sh.cursor.*;
            sh.cursor.* = v + sh.chunk;
            break :blk_c v;
        } else @atomicRmw(u64, sh.cursor, .Add, sh.chunk, .monotonic);
        if (lo >= sh.front_len) {
            w.status = emit.status_done;
            return emit.status_done;
        }
        const hi = @min(lo + sh.chunk, sh.front_len);
        var i = lo;
        while (i < hi) : (i += 1) {
            const p = prep_worker(sh, w);
            if (p != 0) {
                w.left_lo = i;
                w.left_hi = hi;
                w.status = @intCast(p);
                return p;
            }
            ctx.cur = sh.front + i * L;
            ctx.emitted = 0;
            ctx.fresh = 0;
            ctx.np = 0;
            var r = jp.expand_fn(&ctx);
            if (r == 0 and ctx.np > 0) r = flush_lanes(L, &ctx);
            if (r == 0 and w.check_deadlock != 0 and ctx.emitted == 0) {
                r = record_viol(L, &ctx, 2, -1, ctx.cur);
            }
            if (r != 0) {
                if (single) sh.stop.* = 2 else @atomicStore(u32, sh.stop, 2, .monotonic);
                if (r == emit.status_bail) {
                    inline for (0..L) |j| w.viol_state[j] = ctx.cur[j];
                }
                w.status = @intCast(r);
                return r;
            }
            w.expanded += 1;
            w.deg_sum += ctx.fresh;
            if (ctx.fresh > w.deg_max) w.deg_max = ctx.fresh;
            assert(ctx.fresh < emit.deg_cap);
            w.deg_hist[ctx.fresh] += 1;
        }
    }
}

fn seed_lanes(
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
    for (0..n) |i| {
        const st = states + i * L;
        ctx.cur = st;
        const r = cand_init_lanes(L, &ctx, st);
        if (r != 0) {
            w.status = @intCast(r);
            return r;
        }
    }
    w.status = emit.status_done;
    assert(w.distinct <= w.generated);
    return 0;
}

fn cand_init_lanes(comptime L: usize, ctx: *ExecCtx, st: [*]const u64) c_int {
    const w = ctx.w;
    const jp = ctx.jp;
    assert(w.out_len <= w.out_cap);
    w.generated += 1;
    if ((st[L - 1] & topk) != 0) return emit.status_bail;
    if (jp.dom_fn) |df| {
        var ok: u32 = 0;
        if (df(ctx, st, null, &ok) != 0 or ok == 0) return emit.status_bail;
    }
    var allowed: u32 = 1;
    if (jp.cons_fn) |cf| {
        if (cf(ctx, st, null, &allowed) != 0) return emit.status_bail;
    }
    if (allowed == 0) {
        var vi: i32 = -1;
        if (check_invs_mask(ctx, st, gpu_ir.all_invariants, &vi) != 0) return emit.status_bail;
        if (vi >= 0) return record_viol(L, ctx, emit.viol_invariant, vi, st);
        return 0;
    }
    if (jp.impl_init_fns.len > 0) {
        var bad: i32 = -1;
        if (check_preds(ctx, jp.impl_init_fns, st, null, &bad) != 0) return emit.status_bail;
        if (bad >= 0) return record_viol(L, ctx, emit.viol_implied, -1, st);
    }
    var k: [L]u64 = undefined;
    inline for (0..L) |i| k[i] = st[i];
    const h = hash_lanes(L, &k);
    const r = tab_insert_lanes(L, ctx.sh, &k, h, true);
    if (r < 0) return emit.status_bail;
    if (r == 0) return 0;
    w.distinct += 1;
    if (w.out_len >= w.out_cap) return emit.status_bail;
    var vi: i32 = -1;
    if (check_invs_mask(ctx, st, gpu_ir.all_invariants, &vi) != 0) return emit.status_bail;
    if (vi >= 0) return record_viol(L, ctx, emit.viol_invariant, vi, st);
    const dst = w.out + w.out_len * L;
    inline for (0..L) |i| dst[i] = st[i];
    w.out_len += 1;
    assert(w.out_len <= w.out_cap);
    return 0;
}

fn rehash_lanes(comptime L: usize, sh: *aot.Shared, old: [*]const u64, lo: u64, hi: u64) c_int {
    const single = sh.single_worker != 0;
    assert(lo <= hi);
    var i = lo;
    while (i < hi) : (i += 1) {
        const e = old + i * L;
        if (e[L - 1] == emptyk) continue;
        var k: [L]u64 = undefined;
        inline for (0..L) |j| k[j] = e[j];
        k[L - 1] &= ~topk;
        const h = hash_lanes(L, &k);
        if (tab_insert_lanes(L, sh, &k, h, single) != 1) return emit.status_bail;
    }
    assert(i == hi);
    return 0;
}

// =========================================================================
// C-ABI Helpers Invoked Directly by x86_64 JIT Tapes
// =========================================================================

pub fn jit_emit_cand_1(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 1 and aid < 1 << 24);
    return cand_lanes(1, false, ctx, aid, im, mult);
}

pub fn jit_emit_cand_2(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 2 and aid < 1 << 24);
    return cand_lanes(2, false, ctx, aid, im, mult);
}

pub fn jit_emit_cand_4(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 4 and aid < 1 << 24);
    return cand_lanes(4, false, ctx, aid, im, mult);
}

pub fn jit_emit_cand_8(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 8 and aid < 1 << 24);
    return cand_lanes(8, false, ctx, aid, im, mult);
}

pub fn jit_emit_cand_fast_1(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 1 and aid < 1 << 24);
    return cand_lanes(1, true, ctx, aid, im, mult);
}

pub fn jit_emit_cand_fast_2(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 2 and aid < 1 << 24);
    return cand_lanes(2, true, ctx, aid, im, mult);
}

pub fn jit_emit_cand_fast_4(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 4 and aid < 1 << 24);
    return cand_lanes(4, true, ctx, aid, im, mult);
}

pub fn jit_emit_cand_fast_8(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 8 and aid < 1 << 24);
    return cand_lanes(8, true, ctx, aid, im, mult);
}

pub fn jit_int_in_slice(
    ctx: *ExecCtx,
    start: u32,
    len: u32,
    v: u64,
    out: *u64,
) callconv(.c) c_int {
    const vals = ctx.jp.prog.values;
    assert(start <= vals.len and len <= vals.len - start);
    const iv = as_int(v) orelse return 1;
    const enc = ir.int_value(iv);
    for (vals[start..][0..len]) |x| {
        if (x == enc) {
            out.* = 1;
            return 0;
        }
    }
    out.* = 0;
    assert(out.* <= 1);
    return 0;
}

pub fn jit_int_div_floor(a: u64, b: u64, out: *u64) callconv(.c) c_int {
    const ai = as_int(a) orelse return 1;
    const bi = as_int(b) orelse return 1;
    if (bi <= 0) return 1;
    const q = @divFloor(@as(i64, ai), @as(i64, bi));
    const q32 = std.math.cast(i32, q) orelse return 1;
    out.* = ir.int_value(q32);
    assert(bi > 0);
    assert(q32 == q);
    return 0;
}

pub fn jit_int_mod(a: u64, b: u64, out: *u64) callconv(.c) c_int {
    const ai = as_int(a) orelse return 1;
    const bi = as_int(b) orelse return 1;
    if (bi <= 0) return 1;
    const r = @mod(@as(i64, ai), @as(i64, bi));
    const r32 = std.math.cast(i32, r) orelse return 1;
    out.* = ir.int_value(r32);
    assert(bi > 0);
    assert(r32 >= 0 and r32 < bi);
    return 0;
}

pub fn jit_popcnt64(v: u64) callconv(.c) u64 {
    const c: u64 = @popCount(v);
    assert(c <= 64);
    assert((v == 0) == (c == 0));
    return c;
}

pub fn jit_lut_lookup(
    ctx: *ExecCtx,
    start: u32,
    len: u32,
    idx_v: u64,
    out: *u64,
) callconv(.c) c_int {
    const vals = ctx.jp.prog.values;
    assert(start <= vals.len and len <= vals.len - start);
    if (idx_v >= len) return 1;
    out.* = vals[start + @as(usize, @intCast(idx_v))];
    assert(idx_v < len);
    return 0;
}

pub fn jit_patch_bit_set_dyn(ctx: *ExecCtx, bit_v: u64) callconv(.c) c_int {
    const prog = ctx.jp.prog;
    const lanes: usize = ctx.jp.lanes;
    assert(lanes >= 1 and lanes <= 8);
    if (bit_v >= prog.total_bits) return 1;
    const ln: usize = @intCast(bit_v >> 6);
    const bit: u64 = @as(u64, 1) << @as(u6, @truncate(bit_v));
    if ((prog.state_mask[ln] & bit) == 0) return 1;
    if ((ctx.oa[ln] & bit) == 0) return 1;
    ctx.os[ln] |= bit;
    assert(ln < lanes);
    return 0;
}

pub fn jit_seq_len(
    ctx: *ExecCtx,
    src_ptr: [*]const u64,
    layout: u32,
    check_oa: u32,
    out: *u64,
) callconv(.c) c_int {
    const seqs = ctx.jp.prog.sequences;
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    if (layout >= seqs.len) return 1;
    const seq = seqs[layout];
    const oa_opt: ?[*]const u64 = if (check_oa != 0) &ctx.oa else null;
    const len = read_field_rt(ctx.jp.prog, src_ptr, oa_opt, seq.len) orelse return 1;
    if (len > seq.capacity) return 1;
    out.* = len;
    assert(len <= seq.capacity);
    return 0;
}

pub fn jit_seq_head(
    ctx: *ExecCtx,
    src_ptr: [*]const u64,
    layout: u32,
    check_oa: u32,
    out: *u64,
) callconv(.c) c_int {
    const seqs = ctx.jp.prog.sequences;
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    if (layout >= seqs.len) return 1;
    const seq = seqs[layout];
    const oa_opt: ?[*]const u64 = if (check_oa != 0) &ctx.oa else null;
    const len = read_field_rt(ctx.jp.prog, src_ptr, oa_opt, seq.len) orelse return 1;
    if (len == 0 or len > seq.capacity) return 1;
    const v = read_field_rt(ctx.jp.prog, src_ptr, oa_opt, seq.first) orelse return 1;
    out.* = v;
    assert(len >= 1);
    return 0;
}

pub fn jit_seq_index(
    ctx: *ExecCtx,
    src_ptr: [*]const u64,
    layout: u32,
    check_oa: u32,
    idx_v: u64,
    out: *u64,
) callconv(.c) c_int {
    const seqs = ctx.jp.prog.sequences;
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    if (layout >= seqs.len) return 1;
    const seq = seqs[layout];
    const oa_opt: ?[*]const u64 = if (check_oa != 0) &ctx.oa else null;
    const len = read_field_rt(ctx.jp.prog, src_ptr, oa_opt, seq.len) orelse return 1;
    if (len > seq.capacity) return 1;
    const idx = as_int(idx_v) orelse return 1;
    if (idx < 1 or @as(u64, @intCast(idx)) > len) return 1;
    const ef = seq_elem_field(seq, @intCast(idx - 1)) orelse return 1;
    const v = read_field_rt(ctx.jp.prog, src_ptr, oa_opt, ef) orelse return 1;
    out.* = v;
    assert(idx >= 1);
    return 0;
}

pub fn jit_seq_tail(
    ctx: *ExecCtx,
    from_ptr: [*]const u64,
    from_layout: u32,
    to_layout: u32,
    check_oa: u32,
    patch: u32,
) callconv(.c) c_int {
    const seqs = ctx.jp.prog.sequences;
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    if (from_layout >= seqs.len or to_layout >= seqs.len) return 1;
    const src = seqs[from_layout];
    const dst = seqs[to_layout];
    const oa_opt: ?[*]const u64 = if (check_oa != 0) &ctx.oa else null;
    const len = read_field_rt(ctx.jp.prog, from_ptr, oa_opt, src.len) orelse return 1;
    if (len == 0 or len > src.capacity) return 1;
    const nl = len - 1;
    if (nl > dst.capacity) return 1;
    var tmp_os = ctx.os;
    var tmp_oa = ctx.oa;
    const p = patch != 0;
    if (!write_raw_field(ctx.jp.prog, &tmp_os, &tmp_oa, dst.len, nl, p)) return 1;
    for (0..dst.capacity) |i| {
        const df = seq_elem_field(dst, @intCast(i)) orelse return 1;
        if (i < nl) {
            const sf = seq_elem_field(src, @intCast(i + 1)) orelse return 1;
            const raw = get_raw_checked(ctx.jp.prog, from_ptr, oa_opt, sf) orelse return 1;
            if (!write_raw_field(ctx.jp.prog, &tmp_os, &tmp_oa, df, raw, p)) return 1;
        } else {
            if (!write_raw_field(ctx.jp.prog, &tmp_os, &tmp_oa, df, 0, p)) return 1;
        }
    }
    ctx.os = tmp_os;
    ctx.oa = tmp_oa;
    assert(nl < len);
    return 0;
}

pub fn jit_seq_append(
    ctx: *ExecCtx,
    from_ptr: [*]const u64,
    from_layout: u32,
    to_layout: u32,
    elem_v: u64,
    flags: u32,
) callconv(.c) c_int {
    const seqs = ctx.jp.prog.sequences;
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    if (from_layout >= seqs.len or to_layout >= seqs.len) return 1;
    const src = seqs[from_layout];
    const dst = seqs[to_layout];
    const oa_opt: ?[*]const u64 = if ((flags & 1) != 0) &ctx.oa else null;
    const len = read_field_rt(ctx.jp.prog, from_ptr, oa_opt, src.len) orelse return 1;
    if (len > src.capacity or len >= dst.capacity) return 1;
    const nl = len + 1;
    const er = encode_field(dst.first, elem_v) orelse return 1;
    var tmp_os = ctx.os;
    var tmp_oa = ctx.oa;
    const p = (flags & 2) != 0;
    if (!write_raw_field(ctx.jp.prog, &tmp_os, &tmp_oa, dst.len, nl, p)) return 1;
    for (0..dst.capacity) |i| {
        const df = seq_elem_field(dst, @intCast(i)) orelse return 1;
        const raw: u64 = if (i < len) blk: {
            const sf = seq_elem_field(src, @intCast(i)) orelse return 1;
            break :blk get_raw_checked(ctx.jp.prog, from_ptr, oa_opt, sf) orelse return 1;
        } else if (i == len) er else 0;
        if (!write_raw_field(ctx.jp.prog, &tmp_os, &tmp_oa, df, raw, p)) return 1;
    }
    ctx.os = tmp_os;
    ctx.oa = tmp_oa;
    assert(nl <= dst.capacity);
    return 0;
}

pub fn jit_seq_copy(
    ctx: *ExecCtx,
    from_ptr: [*]const u64,
    from_layout: u32,
    to_layout: u32,
    check_oa: u32,
    patch: u32,
) callconv(.c) c_int {
    const seqs = ctx.jp.prog.sequences;
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    if (from_layout >= seqs.len or to_layout >= seqs.len) return 1;
    const src = seqs[from_layout];
    const dst = seqs[to_layout];
    const oa_opt: ?[*]const u64 = if (check_oa != 0) &ctx.oa else null;
    const len = read_field_rt(ctx.jp.prog, from_ptr, oa_opt, src.len) orelse return 1;
    if (len > src.capacity or len > dst.capacity) return 1;
    var tmp_os = ctx.os;
    var tmp_oa = ctx.oa;
    const p = patch != 0;
    if (!write_raw_field(ctx.jp.prog, &tmp_os, &tmp_oa, dst.len, len, p)) return 1;
    for (0..dst.capacity) |i| {
        const df = seq_elem_field(dst, @intCast(i)) orelse return 1;
        const raw: u64 = if (i < len) blk: {
            const sf = seq_elem_field(src, @intCast(i)) orelse return 1;
            break :blk get_raw_checked(ctx.jp.prog, from_ptr, oa_opt, sf) orelse return 1;
        } else 0;
        if (!write_raw_field(ctx.jp.prog, &tmp_os, &tmp_oa, df, raw, p)) return 1;
    }
    ctx.os = tmp_os;
    ctx.oa = tmp_oa;
    assert(len <= dst.capacity);
    return 0;
}

pub fn jit_fcn_index(
    ctx: *ExecCtx,
    src_ptr: [*]const u64,
    layout: u32,
    check_oa: u32,
    key_v: u64,
    out: *u64,
) callconv(.c) c_int {
    const prog = ctx.jp.prog;
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    const f = fcn_field_rt(prog, layout, key_v) orelse return 1;
    const oa_opt: ?[*]const u64 = if (check_oa != 0) &ctx.oa else null;
    const v = read_field_rt(prog, src_ptr, oa_opt, f) orelse return 1;
    out.* = v;
    assert(layout < prog.functions.len);
    return 0;
}

pub fn jit_except_update(
    ctx: *ExecCtx,
    layout: u32,
    key_v: u64,
    val_v: u64,
) callconv(.c) c_int {
    const prog = ctx.jp.prog;
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    const f = fcn_field_rt(prog, layout, key_v) orelse return 1;
    const raw = encode_field(f, val_v) orelse return 1;
    if (!write_raw_field(prog, &ctx.os, &ctx.oa, f, raw, true)) return 1;
    if (f.assignment) |a| ctx.lg |= @as(u64, 1) << a;
    assert(layout < prog.functions.len);
    return 0;
}

// =========================================================================
// Internal Field Helpers (Exact Parity with aot_c_emit.zig / gpu_sim.zig)
// =========================================================================

fn as_int(v: u64) ?i32 {
    const s: i64 = @bitCast(v);
    if (s < std.math.minInt(i32) or s > std.math.maxInt(i32)) return null;
    return @intCast(s);
}

fn field_ok(prog: *const GpuProgram, f: ir.Field) bool {
    assert(prog.total_bits <= 511);
    assert(f.width <= 64);
    return @as(u32, f.offset) + f.width <= prog.total_bits;
}

fn get_bits(src: [*]const u64, off: u16, wd: u8) u64 {
    if (wd == 0) return 0;
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    var r = src[ln] >> sh;
    if (@as(u32, sh) + wd > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        r |= src[ln + 1] << rem;
    }
    return r & ir.mask64(wd);
}

fn check_assigned(oa: [*]const u64, off: u16, wd: u8) bool {
    if (wd == 0) return true;
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const m = ir.mask64(wd);
    const lo = m << sh;
    if ((oa[ln] & lo) != lo) return false;
    if (@as(u32, sh) + wd > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        const hi = m >> rem;
        if ((oa[ln + 1] & hi) != hi) return false;
    }
    return true;
}

fn get_raw_checked(
    prog: *const GpuProgram,
    src: [*]const u64,
    oa: ?[*]const u64,
    f: ir.Field,
) ?u64 {
    if (!field_ok(prog, f)) return null;
    if (oa) |a| if (!check_assigned(a, f.offset, f.width)) return null;
    const raw = get_bits(src, f.offset, f.width);
    if (raw > f.max_code) return null;
    return raw;
}

fn read_field_rt(prog: *const GpuProgram, src: [*]const u64, oa: ?[*]const u64, f: ir.Field) ?u64 {
    const raw = get_raw_checked(prog, src, oa, f) orelse return null;
    const base = f.int_base orelse return raw;
    if (raw > std.math.maxInt(u32)) return null;
    const x = @as(i64, base) + @as(i64, @intCast(raw));
    const x32 = std.math.cast(i32, x) orelse return null;
    return ir.int_value(x32);
}

fn encode_field(f: ir.Field, v: u64) ?u64 {
    assert(f.width <= 64);
    const raw: u64 = if (f.int_base) |base| blk: {
        const iv = as_int(v) orelse return null;
        const d = @as(i64, iv) - @as(i64, base);
        if (d < 0) return null;
        break :blk @intCast(d);
    } else v;
    if (raw > f.max_code or raw > ir.mask64(f.width)) return null;
    assert(raw <= ir.mask64(f.width));
    return raw;
}

fn write_raw_field(
    prog: *const GpuProgram,
    os: *[8]u64,
    oa: *[8]u64,
    f: ir.Field,
    raw: u64,
    patch: bool,
) bool {
    if (!field_ok(prog, f)) return false;
    if (f.width == 0) return true;
    const ln: usize = f.offset >> 6;
    const sh: u6 = @truncate(f.offset);
    const m = ir.mask64(f.width);
    const lo_m = m << sh;
    const lo_v = raw << sh;
    if ((lo_m & ~prog.state_mask[ln]) != 0) return false;
    const ov0 = oa[ln] & lo_m;
    if (patch) {
        if (ov0 != lo_m) return false;
    } else if ((ov0 & lo_v) != (ov0 & os[ln])) {
        return false;
    }
    const cross = @as(u32, sh) + f.width > 64;
    var hi_m: u64 = 0;
    var hi_v: u64 = 0;
    if (cross) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        hi_m = m >> rem;
        hi_v = raw >> rem;
        if ((hi_m & ~prog.state_mask[ln + 1]) != 0) return false;
        const ov1 = oa[ln + 1] & hi_m;
        if (patch) {
            if (ov1 != hi_m) return false;
        } else if ((ov1 & hi_v) != (ov1 & os[ln + 1])) {
            return false;
        }
    }
    os[ln] = (os[ln] & ~lo_m) | (lo_v & lo_m);
    oa[ln] |= lo_m;
    if (cross) {
        os[ln + 1] = (os[ln + 1] & ~hi_m) | (hi_v & hi_m);
        oa[ln + 1] |= hi_m;
    }
    assert(ln < 8);
    return true;
}

fn seq_elem_field(seq: ir.Sequence, idx: u32) ?ir.Field {
    assert(seq.first.width <= 64);
    if (idx >= seq.capacity) return null;
    const stride: u32 = if (seq.stride == 0) seq.first.width else seq.stride;
    const off = @as(u64, seq.first.offset) + @as(u64, idx) * stride;
    var f = seq.first;
    f.offset = std.math.cast(u16, off) orelse return null;
    assert(idx < seq.capacity);
    return f;
}

fn fcn_field_rt(prog: *const GpuProgram, layout: u32, key_v: u64) ?ir.Field {
    assert(prog.total_bits <= 511);
    if (layout >= prog.functions.len) return null;
    const fcn = prog.functions[layout];
    var idx: u32 = 0;
    if (fcn.keys) |kr| {
        var found = false;
        for (prog.values[kr.start..][0..kr.len], 0..) |kv, i| {
            if (kv == key_v) {
                idx = @intCast(i);
                found = true;
                break;
            }
        }
        if (!found) return null;
    } else {
        const ki = as_int(key_v) orelse return null;
        const d = @as(i64, ki) - @as(i64, fcn.key_base);
        if (d < 0 or d >= fcn.count) return null;
        idx = @intCast(d);
    }
    const stride: u32 = if (fcn.stride == 0) fcn.first.width else fcn.stride;
    const off = @as(u64, fcn.first.offset) + @as(u64, idx) * stride;
    var f = fcn.first;
    f.offset = std.math.cast(u16, off) orelse return null;
    assert(idx < fcn.count);
    return f;
}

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
    var counts: [n_threads]u64 = .{0} ** n_threads;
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
