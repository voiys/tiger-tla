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
pub const supported: bool = (builtin.target.cpu.arch == .x86_64 and
    builtin.target.os.tag == .linux) or
    (builtin.target.cpu.arch == .aarch64 and
        (builtin.target.os.tag == .macos or builtin.target.os.tag == .linux));

const ring_cap: usize = 64;
const ring_mask: usize = ring_cap - 1;
const drain_step: usize = 16;
const topk: u64 = @as(u64, 1) << 63;
const emptyk: u64 = 0;
const busyk: u64 = 1;

/// Maximum non-identity permutations in small-group packed symmetry (`|G| = 1 + 23 = 24`).
pub const max_sym_perms: u32 = 23;

pub const SymPermRange = struct {
    start: u32 = 0,
    len: u32 = 0,
};

pub const SymInstr = union(enum) {
    copy_field: struct { src_off: u16, dst_off: u16, width: u8 },
    map_enum: struct {
        src_off: u16,
        dst_off: u16,
        width: u8,
        table_start: u32,
        domain_len: u16,
    },
    map_subset: struct {
        src_off: u16,
        len: u8,
        map_start: u32,
    },
    map_wide_subset: struct {
        src_off: u16,
        len: u16,
        map_start: u32,
    },
    map_seq: struct {
        src_len_off: u16,
        dst_len_off: u16,
        len_width: u8,
        capacity: u16,
        stride: u16,
        body_start: u32,
        body_len: u16,
    },
};

/// Precomputed packed-word symmetry action plan for small groups (`|G| <= 24`).
/// Exact lexicographic minimum across all `g \in G` — never a lossy hash.
pub const JitSym = struct {
    perm_count: u8,
    perm_inv: [max_sym_perms][8]u64,
    perm_ranges: [max_sym_perms]SymPermRange,
    instrs: []const SymInstr,
    seq_body: []const SymInstr,
    maps: []const u16,

    pub fn deinit(self: *JitSym, gpa: Allocator) void {
        assert(self.perm_count >= 1 and self.perm_count <= max_sym_perms);
        assert(self.instrs.len > 0);
        gpa.free(self.instrs);
        if (self.seq_body.len > 0) gpa.free(self.seq_body);
        if (self.maps.len > 0) gpa.free(self.maps);
        self.* = undefined;
    }

    pub fn gpu_sym_supported(sym: gpu_ir.GpuSymmetrySpec) bool {
        assert(sym.maps.len <= std.math.maxInt(u32));
        assert(sym.ops.len <= std.math.maxInt(u32));
        if (sym.perm_count == 0 or sym.perm_count > max_sym_perms) return false;
        if (sym.ops.len == 0) return false;
        return true;
    }

    pub fn from_gpu_sym(
        gpa: Allocator,
        total_bits: u32,
        sym: gpu_ir.GpuSymmetrySpec,
    ) error{ OutOfMemory, Unsupported }!JitSym {
        assert(total_bits < 512);
        if (total_bits == 0 or !gpu_sym_supported(sym)) return error.Unsupported;
        var instrs: std.ArrayList(SymInstr) = .empty;
        errdefer instrs.deinit(gpa);
        var seq_body: std.ArrayList(SymInstr) = .empty;
        errdefer seq_body.deinit(gpa);
        var maps: std.ArrayList(u16) = .empty;
        errdefer maps.deinit(gpa);
        var perm_inv: [max_sym_perms][8]u64 = @splat(@splat(0));
        var perm_ranges: [max_sym_perms]SymPermRange = @splat(.{});
        for (0..sym.perm_count) |p| {
            perm_inv[p] = sym.invariant_mask;
            const start: u32 = @intCast(instrs.items.len);
            try lower_gpu_sym_perm(gpa, sym, @intCast(p), &perm_inv[p], &instrs, &seq_body, &maps);
            perm_ranges[p] = .{
                .start = start,
                .len = @as(u32, @intCast(instrs.items.len)) - start,
            };
        }
        if (instrs.items.len == 0) return error.Unsupported;
        const owned_instrs = try instrs.toOwnedSlice(gpa);
        errdefer gpa.free(owned_instrs);
        const owned_seq = try seq_body.toOwnedSlice(gpa);
        errdefer gpa.free(owned_seq);
        const owned_maps = try maps.toOwnedSlice(gpa);
        return .{
            .perm_count = @intCast(sym.perm_count),
            .perm_inv = perm_inv,
            .perm_ranges = perm_ranges,
            .instrs = owned_instrs,
            .seq_body = owned_seq,
            .maps = owned_maps,
        };
    }
};

pub const ExpandFn = *const fn (ctx: *ExecCtx) callconv(.c) c_int;
pub const SymCanonFn = *const fn (
    state: [*]const u64,
    out: [*]u64,
    maps: [*]const u16,
) callconv(.c) u32;
pub const PredFn = *const fn (
    ctx: *ExecCtx,
    cur: [*]const u64,
    nx: ?[*]const u64,
    out_ok: *u32,
) callconv(.c) c_int;

pub const ExecCtx = extern struct {
    sh: *aot.Shared,
    w: *aot.Worker,
    jp: *const JitProg,
    cur: [*]const u64,
    emitted: u32 = 0,
    fresh: u32 = 0,
    wid: u32 = 0,
    single_worker: u32 = 0,
    os: [8]u64 = @splat(0),
    oa: [8]u64 = @splat(0),
    locals: [16]u64 = @splat(0),
    lm: u64 = 0,
    lg: u64 = 0,
    atv: u64 = 0,
    ath: u32 = 0,
    emit_count: u32 = 0,
    pend_head: u32 = 0,
    pend_tail: u32 = 0,
    st_head: u32 = 0,
    st_tail: u32 = 0,
    cur_st_slot: u32 = 0,
    bail_slot: u32 = 0,
    pend_st: [ring_cap * 8]u64 = undefined,
    pend_h: [ring_cap]u64 = undefined,
    pend_im: [ring_cap]u64 = undefined,
    pend_sid: [ring_cap]u8 = undefined,
    st_cur: [ring_cap][*]const u64 = undefined,
    st_fresh: [ring_cap]u32 = undefined,
    st_rem: [ring_cap]u32 = undefined,
    st_done: [ring_cap]u8 = undefined,
    pend_key: [ring_cap * 8]u64 = undefined,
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
    sym: ?JitSym = null,
    sym_fn: ?SymCanonFn = null,

    pub fn deinit(self: *JitProg, gpa: Allocator) void {
        assert(self.lanes >= 1 and self.lanes <= 8);
        assert(self.code_len % page_size == 0);
        if (comptime supported) {
            if (self.code_ptr) |ptr| {
                if (comptime builtin.target.os.tag == .macos) {
                    _ = std.c.munmap(ptr, self.code_len);
                } else {
                    _ = std.os.linux.munmap(ptr, self.code_len);
                }
            }
        }
        if (self.inv_fns.len > 0) gpa.free(self.inv_fns);
        if (self.impl_fns.len > 0) gpa.free(self.impl_fns);
        if (self.impl_init_fns.len > 0) gpa.free(self.impl_init_fns);
        if (self.sym) |*s| s.deinit(gpa);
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

inline fn call_pred_safe(
    ctx: *ExecCtx,
    f: PredFn,
    cur: [*]const u64,
    nx: ?[*]const u64,
    out_ok: *u32,
) c_int {
    assert(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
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
    assert((k[L - 1] & topk) == 0 and ctx.jp.lanes == L);
    assert(ctx.jp.dom_fn != null);
    var ok: u32 = 0;
    if (call_pred_safe(ctx, ctx.jp.dom_fn.?, k, null, &ok) != 0 or ok == 0) return -2;
    return 1;
}

/// Inserts `k` into `sh.tab`, invoking `dom_fn` on actual state `st` ONLY on a miss.
/// Sound whenever every entry already in `sh.tab` passed `dom_fn` and symmetry preserves domains.
fn tab_insert_checked_single(
    comptime L: usize,
    ctx: *ExecCtx,
    k: *const [L]u64,
    st: *const [L]u64,
    h: u64,
) c_int {
    const sh = ctx.sh;
    const mask = sh.tab_mask;
    const tag = k[L - 1] | topk;
    var slot = h & mask;
    assert(mask > 0 and (k[L - 1] & topk) == 0);
    var p: u64 = 0;
    while (p <= mask) : (p += 1) {
        const e = sh.tab + slot * L;
        const ctl = e[L - 1];
        if (ctl == emptyk) {
            const chk = check_miss_dom(L, ctx, st);
            if (chk != 1) return chk;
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

fn tab_insert_checked_atomic(
    comptime L: usize,
    ctx: *ExecCtx,
    k: *const [L]u64,
    st: *const [L]u64,
    h: u64,
) c_int {
    const sh = ctx.sh;
    const mask = sh.tab_mask;
    const tag = k[L - 1] | topk;
    var slot = h & mask;
    var checked = false;
    assert(mask > 0 and (k[L - 1] & topk) == 0);
    var p: u64 = 0;
    while (p <= mask) : (p += 1) {
        const e = sh.tab + slot * L;
        var ctl = @atomicLoad(u64, &e[L - 1], .acquire);
        if (ctl == emptyk) {
            if (!checked) {
                const chk = check_miss_dom(L, ctx, st);
                if (chk != 1) return chk;
                checked = true;
            }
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
        if (call_pred_safe(ctx, f, cur, nx, &ok) != 0) return emit.status_bail;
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
        if (call_pred_safe(ctx, invs[ix], st, null, &ok) != 0) return emit.status_bail;
        if (ok == 0) {
            out_bad.* = @intCast(ix);
            return 0;
        }
    }
    assert(out_bad.* == -1);
    return 0;
}

fn retire_states(ctx: *ExecCtx) void {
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
        assert(fr < emit.deg_cap);
        w.deg_hist[fr] += 1;
        ctx.st_head +%= 1;
    }
}

fn drain_lanes(comptime L: usize, ctx: *ExecCtx, count: u32) c_int {
    const w = ctx.w;
    const sh = ctx.sh;
    const jp = ctx.jp;
    const single = ctx.single_worker != 0;
    const defer_dom = jp.dom_fn != null and jp.cons_fn == null and jp.impl_fns.len == 0;
    const has_invs = jp.inv_fns.len > 0;
    const has_impl = jp.impl_fns.len > 0;
    const has_sym = jp.sym != null;
    const pend_n = ctx.pend_tail -% ctx.pend_head;
    assert(count <= pend_n and pend_n <= ring_cap);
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
            (if (single)
                tab_insert_checked_single(L, ctx, k, st, h)
            else
                tab_insert_checked_atomic(L, ctx, k, st, h))
        else
            tab_insert_lanes(L, sh, k, h, single);
        if (r < 0) {
            ctx.bail_slot = @intCast(sid);
            return emit.status_bail;
        }
        if (r == 0 and !has_impl) continue;
        if (r != 0) {
            w.distinct += 1;
            ctx.st_fresh[sid] += 1;
            if (ctx.st_fresh[sid] > emit.max_fresh or w.out_len >= w.out_cap or w.budget == 0) {
                ctx.bail_slot = @intCast(sid);
                return emit.status_bail;
            }
            w.budget -= 1;
            if (has_invs) {
                var vi: i32 = -1;
                if (check_invs_mask(ctx, st, ctx.pend_im[idx], &vi) != 0) {
                    ctx.bail_slot = @intCast(sid);
                    return emit.status_bail;
                }
                if (vi >= 0) return record_viol(L, ctx, emit.viol_invariant, vi, st);
            }
            const dst = w.out + w.out_len * L;
            inline for (0..L) |i| dst[i] = st[i];
            w.out_len += 1;
        }
        if (has_impl) {
            var bad: i32 = -1;
            if (check_preds(ctx, jp.impl_fns, ctx.st_cur[sid], st, &bad) != 0) {
                ctx.bail_slot = @intCast(sid);
                return emit.status_bail;
            }
            if (bad >= 0) return record_viol(L, ctx, emit.viol_implied, -1, st);
        }
    }
    retire_states(ctx);
    return 0;
}

fn drain_all_lanes(comptime L: usize, ctx: *ExecCtx) c_int {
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
        return emit.status_bail;
    }
    if (vi >= 0) {
        const dr = drain_all_lanes(L, ctx);
        if (dr != 0) return dr;
        return record_viol(L, ctx, emit.viol_invariant, vi, nx);
    }
    if (jp.impl_fns.len > 0) {
        var bad: i32 = -1;
        if (check_preds(ctx, jp.impl_fns, ctx.cur, nx, &bad) != 0) {
            const dr = drain_all_lanes(L, ctx);
            if (dr != 0) return dr;
            ctx.bail_slot = ctx.cur_st_slot;
            return emit.status_bail;
        }
        if (bad >= 0) {
            const dr = drain_all_lanes(L, ctx);
            if (dr != 0) return dr;
            return record_viol(L, ctx, emit.viol_implied, -1, nx);
        }
    }
    return 0;
}

inline fn lanes_eql(comptime L: usize, a: [*]const u64, b: [*]const u64) bool {
    comptime assert(L >= 1 and L <= 8);
    assert(@intFromPtr(a) % @alignOf(u64) == 0);
    assert(@intFromPtr(b) % @alignOf(u64) == 0);
    inline for (0..L) |i| {
        if (a[i] != b[i]) return false;
    }
    return true;
}

inline fn canon_key_lanes(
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
    if ((nx[L - 1] & topk) != 0) {
        ctx.bail_slot = ctx.cur_st_slot;
        return emit.status_bail;
    }
    if (jp.impl_fns.len == 0 and lanes_eql(L, nx, ctx.cur)) return 0;
    if (comptime !fast) {
        if (jp.dom_fn) |df| {
            var ok: u32 = 0;
            if (call_pred_safe(ctx, df, nx, null, &ok) != 0 or ok == 0) {
                ctx.bail_slot = ctx.cur_st_slot;
                return emit.status_bail;
            }
        }
        var allowed: u32 = 1;
        if (jp.cons_fn) |cf| {
            if (call_pred_safe(ctx, cf, nx, null, &allowed) != 0) {
                ctx.bail_slot = ctx.cur_st_slot;
                return emit.status_bail;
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
            return emit.status_bail;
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
    const slot_ptr = ctx.sh.tab + (h & ctx.sh.tab_mask) * L;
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

fn prep_worker(sh: *aot.Shared, w: *aot.Worker) c_int {
    assert(w.out_cap >= w.out_len);
    const single = sh.single_worker != 0;
    const stopped = if (single) sh.stop.* else @atomicLoad(u32, sh.stop, .monotonic);
    if (stopped != 0) return emit.status_stopped;
    if (w.out_cap - w.out_len < emit.max_fresh) return emit.status_out_full;
    const want: u64 = emit.max_fresh + ring_cap;
    while (w.budget < want) {
        const blk: u64 = emit.reserve_block;
        const old = if (single) blk_s: {
            const v = sh.reserved.*;
            sh.reserved.* = v + blk;
            break :blk_s v;
        } else @atomicRmw(u64, sh.reserved, .Add, blk, .monotonic);
        if (old + blk > sh.grow_at) {
            if (w.budget >= emit.max_fresh) break;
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

fn finish_work_err(comptime L: usize, ctx: *ExecCtx, r: c_int) c_int {
    assert(r != 0);
    assert(ctx.bail_slot < ring_cap);
    const sh = ctx.sh;
    const w = ctx.w;
    if (ctx.single_worker != 0) sh.stop.* = 2 else @atomicStore(u32, sh.stop, 2, .monotonic);
    if (r == emit.status_bail) {
        const bcur = ctx.st_cur[ctx.bail_slot];
        inline for (0..L) |j| w.viol_state[j] = bcur[j];
    }
    w.status = @intCast(r);
    return r;
}

fn work_chunk(comptime L: usize, ctx: *ExecCtx, lo: u64, hi: u64) c_int {
    assert(lo < hi and hi <= ctx.sh.front_len);
    const sh = ctx.sh;
    const w = ctx.w;
    const jp = ctx.jp;
    var i = lo;
    while (i < hi) : (i += 1) {
        if (ctx.st_tail -% ctx.st_head == ring_cap) {
            const dr = drain_all_lanes(L, ctx);
            if (dr != 0) return finish_work_err(L, ctx, dr);
        }
        const need: u64 = emit.max_fresh + (ctx.pend_tail -% ctx.pend_head);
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
        ctx.cur = sh.front + i * L;
        ctx.st_cur[slot] = ctx.cur;
        ctx.st_fresh[slot] = 0;
        ctx.st_rem[slot] = 0;
        ctx.st_done[slot] = 0;
        ctx.emitted = 0;
        var r = jp.expand_fn(ctx);
        ctx.st_done[slot] = 1;
        if (r == 0 and w.check_deadlock != 0 and ctx.emitted == 0) {
            r = drain_all_lanes(L, ctx);
            if (r == 0) r = record_viol(L, ctx, 2, -1, ctx.cur);
        }
        if (r != 0) return finish_work_err(L, ctx, r);
        retire_states(ctx);
    }
    const dr = drain_all_lanes(L, ctx);
    if (dr != 0) return finish_work_err(L, ctx, dr);
    assert(ctx.st_head == ctx.st_tail);
    return 0;
}

fn work_lanes(comptime L: usize, sh: *aot.Shared, w: *aot.Worker, jp: *const JitProg) c_int {
    const single = sh.single_worker != 0;
    assert(sh.chunk >= 1 and jp.lanes == L);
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
        const r = work_chunk(L, &ctx, lo, hi);
        if (r != 0) return r;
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
    assert(jp.lanes == L);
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
    if (allowed != 0) {
        var raw: [L]u64 = undefined;
        inline for (0..L) |i| raw[i] = st[i];
        var k: [L]u64 = raw;
        if (jp.sym != null) {
            if (!canon_key_lanes(L, jp, &raw, &k)) return emit.status_bail;
        }
        const r = tab_insert_lanes(L, ctx.sh, &k, hash_lanes(L, &k), true);
        if (r < 0) return emit.status_bail;
        if (r == 0) return 0;
        w.distinct += 1;
        if (w.out_len >= w.out_cap) return emit.status_bail;
    }
    var vi: i32 = -1;
    if (check_invs_mask(ctx, st, gpu_ir.all_invariants, &vi) != 0) return emit.status_bail;
    if (vi >= 0) return record_viol(L, ctx, emit.viol_invariant, vi, st);
    if (jp.impl_init_fns.len > 0) {
        var bad: i32 = -1;
        if (check_preds(ctx, jp.impl_init_fns, st, null, &bad) != 0) return emit.status_bail;
        if (bad >= 0) return record_viol(L, ctx, emit.viol_implied, -1, st);
    }
    if (allowed != 0) {
        const dst = w.out + w.out_len * L;
        inline for (0..L) |i| dst[i] = st[i];
        w.out_len += 1;
    }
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

// =========================================================================
// Small-Group (|G| <= 24) Exact Packed Symmetry Canonicalization
// =========================================================================

inline fn lanes_less_than(comptime L: usize, a: *const [L]u64, b: *const [L]u64) bool {
    var i: usize = L;
    while (i > 0) {
        i -= 1;
        if (a[i] != b[i]) return a[i] < b[i];
    }
    return false;
}

inline fn or_bits_lanes(comptime L: usize, dst: *[L]u64, off: u16, wd: u8, val: u64) void {
    assert(wd > 0 and wd <= 64);
    assert(@as(u32, off) + wd <= L * 64);
    assert((val & ~ir.mask64(wd)) == 0);
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    dst[ln] |= val << sh;
    if (@as(u32, sh) + wd > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        dst[ln + 1] |= val >> rem;
    }
}

inline fn exec_sym_leaf(
    comptime L: usize,
    sym: *const JitSym,
    state: *const [L]u64,
    cand: *[L]u64,
    instr: SymInstr,
    shift: u16,
) bool {
    assert(L >= 1 and L <= 8);
    assert(shift < L * 64);
    switch (instr) {
        .copy_field => |cf| {
            const raw = get_bits(state, cf.src_off + shift, cf.width);
            or_bits_lanes(L, cand, cf.dst_off + shift, cf.width, raw);
            return true;
        },
        .map_enum => |me| {
            const raw = get_bits(state, me.src_off + shift, me.width);
            if (raw >= me.domain_len) return false;
            const mapped: u64 = sym.maps[me.table_start + @as(usize, @intCast(raw))];
            or_bits_lanes(L, cand, me.dst_off + shift, me.width, mapped);
            return true;
        },
        .map_subset => |ms| {
            var bits = get_bits(state, ms.src_off + shift, ms.len);
            while (bits != 0) {
                const b: usize = @intCast(@ctz(bits));
                bits &= bits - 1;
                const db: u16 = sym.maps[ms.map_start + b] + shift;
                assert(db < L * 64);
                cand[db >> 6] |= @as(u64, 1) << @truncate(db);
            }
            return true;
        },
        .map_wide_subset => |mw| {
            var pos: u16 = 0;
            while (pos < mw.len) : (pos += 64) {
                const chunk: u8 = @intCast(@min(@as(u16, 64), mw.len - pos));
                var bits = get_bits(state, mw.src_off + shift + pos, chunk);
                while (bits != 0) {
                    const b: u16 = @intCast(@ctz(bits));
                    bits &= bits - 1;
                    const db: u16 = sym.maps[mw.map_start + pos + b] + shift;
                    assert(db < L * 64);
                    cand[db >> 6] |= @as(u64, 1) << @truncate(db);
                }
            }
            return true;
        },
        .map_seq => unreachable,
    }
}

/// Computes exact lexicographic minimum across all `g \in G` (`id` + `sym.perm_count` perms).
/// Returns `false` if any packed field or sequence length is out of its closed domain.
pub fn canonicalize_lanes(
    comptime L: usize,
    sym: *const JitSym,
    state: *const [L]u64,
    out: *[L]u64,
) bool {
    assert(sym.perm_count >= 1 and sym.perm_count <= max_sym_perms);
    assert((state[L - 1] & topk) == 0);
    var best: [L]u64 = state.*;
    for (0..sym.perm_count) |p| {
        var cand: [L]u64 = undefined;
        inline for (0..L) |i| cand[i] = state[i] & sym.perm_inv[p][i];
        const r = sym.perm_ranges[p];
        for (sym.instrs[r.start..][0..r.len]) |instr| {
            if (instr == .map_seq) {
                const sq = instr.map_seq;
                const len = get_bits(state, sq.src_len_off, sq.len_width);
                if (len > sq.capacity) return false;
                if (sq.len_width > 0) or_bits_lanes(L, &cand, sq.dst_len_off, sq.len_width, len);
                const body = sym.seq_body[sq.body_start..][0..sq.body_len];
                var idx: u16 = 0;
                while (idx < len) : (idx += 1) {
                    const sh: u16 = idx * sq.stride;
                    for (body) |bi| {
                        if (!exec_sym_leaf(L, sym, state, &cand, bi, sh)) return false;
                    }
                }
            } else if (!exec_sym_leaf(L, sym, state, &cand, instr, 0)) {
                return false;
            }
        }
        assert((cand[L - 1] & topk) == 0);
        if (lanes_less_than(L, &cand, &best)) best = cand;
    }
    out.* = best;
    return true;
}

fn set_mask_bits(mask: *[8]u64, off: u16, width: u8) void {
    assert(width > 0 and width <= 64);
    assert(@as(u32, off) + width <= 512);
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    const m = ir.mask64(width);
    mask[ln] |= m << sh;
    if (@as(u32, sh) + width > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        mask[ln + 1] |= m >> rem;
    }
}

fn is_identity_map(map: []const u16) bool {
    assert(map.len <= 65536);
    for (map, 0..) |v, i| {
        if (v != i) return false;
    }
    assert(map.len == 0 or map[0] == 0);
    return true;
}

fn is_full_width_enum(width: u8, domain_len: u16) bool {
    assert(width > 0 and width <= 64);
    assert(domain_len > 0);
    return width < 16 and @as(u32, domain_len) == (@as(u32, 1) << @intCast(width));
}

fn lower_gpu_sym_perm(
    gpa: Allocator,
    sym: gpu_ir.GpuSymmetrySpec,
    p: u32,
    perm_inv: *[8]u64,
    instrs: *std.ArrayList(SymInstr),
    seq_body: *std.ArrayList(SymInstr),
    maps: *std.ArrayList(u16),
) error{ OutOfMemory, Unsupported }!void {
    assert(p < sym.perm_count);
    assert(sym.ops.len > 0);
    for (sym.ops) |op| switch (op) {
        .enum_field => |ef| {
            if (ef.field.width == 0 or ef.field.width > 64) return error.Unsupported;
            const base = ef.table_start + p * ef.domain_len;
            const tbl = sym.maps[base..][0..ef.domain_len];
            if (is_full_width_enum(ef.field.width, ef.domain_len) and is_identity_map(tbl)) {
                set_mask_bits(perm_inv, ef.field.offset, ef.field.width);
                continue;
            }
            const mstart: u32 = @intCast(maps.items.len);
            try maps.appendSlice(gpa, tbl);
            try instrs.append(gpa, .{ .map_enum = .{
                .src_off = ef.field.offset,
                .dst_off = ef.field.offset,
                .width = ef.field.width,
                .table_start = mstart,
                .domain_len = ef.domain_len,
            } });
        },
        .subset_field => |sf| {
            if (sf.len == 0 or sf.len > 64) return error.Unsupported;
            const base = sf.map_start + p * sf.len;
            const tbl = sym.maps[base..][0..sf.len];
            if (is_identity_map(tbl)) {
                set_mask_bits(perm_inv, sf.field.offset, sf.len);
                continue;
            }
            const mstart: u32 = @intCast(maps.items.len);
            for (tbl) |db| try maps.append(gpa, sf.field.offset + db);
            try instrs.append(gpa, .{ .map_subset = .{
                .src_off = sf.field.offset,
                .len = sf.len,
                .map_start = mstart,
            } });
        },
        .fcn_permute => |fp| try lower_gpu_sym_fcn(gpa, sym, fp, p, perm_inv, instrs, maps),
        .seq_remap => |sr| try lower_gpu_sym_seq(gpa, sym, sr, p, instrs, seq_body, maps),
    };
}

fn lower_gpu_sym_fcn(
    gpa: Allocator,
    sym: gpu_ir.GpuSymmetrySpec,
    fp: @FieldType(ir.SymOp, "fcn_permute"),
    p: u32,
    perm_inv: *[8]u64,
    instrs: *std.ArrayList(SymInstr),
    maps: *std.ArrayList(u16),
) error{ OutOfMemory, Unsupported }!void {
    assert(p < sym.perm_count);
    if (fp.first.width == 0 or fp.first.width > 64 or fp.count == 0) return error.Unsupported;
    const stride: u32 = fp.first.width;
    const kbase = fp.key_map_start + p * fp.count;
    const ebase = fp.elem_map_start + p * fp.elem_len;
    const etbl = if (fp.elem_len > 0) sym.maps[ebase..][0..fp.elem_len] else &[_]u16{};
    const elem_id = fp.elem_kind == .identity or
        (fp.elem_kind == .subset_val and is_identity_map(etbl)) or
        (fp.elem_kind == .enum_val and
            is_full_width_enum(fp.first.width, fp.elem_len) and is_identity_map(etbl));
    const enum_start: u32 = if (fp.elem_kind == .enum_val) blk: {
        const s: u32 = @intCast(maps.items.len);
        try maps.appendSlice(gpa, etbl);
        break :blk s;
    } else 0;
    for (0..fp.count) |k| {
        const dk = sym.maps[kbase + k];
        if (dk >= fp.count) return error.Unsupported;
        const soff: u16 = @intCast(@as(u32, fp.first.offset) + @as(u32, @intCast(k)) * stride);
        const doff: u16 = @intCast(@as(u32, fp.first.offset) + @as(u32, dk) * stride);
        if (soff == doff and elem_id) {
            set_mask_bits(perm_inv, soff, fp.first.width);
            continue;
        }
        switch (fp.elem_kind) {
            .identity => try instrs.append(gpa, .{ .copy_field = .{
                .src_off = soff,
                .dst_off = doff,
                .width = fp.first.width,
            } }),
            .enum_val => try instrs.append(gpa, .{ .map_enum = .{
                .src_off = soff,
                .dst_off = doff,
                .width = fp.first.width,
                .table_start = enum_start,
                .domain_len = fp.elem_len,
            } }),
            .subset_val => {
                if (fp.elem_len == 0 or fp.elem_len > 64) return error.Unsupported;
                const mstart: u32 = @intCast(maps.items.len);
                for (etbl) |db| try maps.append(gpa, doff + db);
                try instrs.append(gpa, .{ .map_subset = .{
                    .src_off = soff,
                    .len = @intCast(fp.elem_len),
                    .map_start = mstart,
                } });
            },
        }
    }
    assert(fp.count > 0);
}

fn lower_gpu_sym_seq(
    gpa: Allocator,
    sym: gpu_ir.GpuSymmetrySpec,
    sr: @FieldType(ir.SymOp, "seq_remap"),
    p: u32,
    instrs: *std.ArrayList(SymInstr),
    seq_body: *std.ArrayList(SymInstr),
    maps: *std.ArrayList(u16),
) error{ OutOfMemory, Unsupported }!void {
    assert(p < sym.perm_count);
    const seq = sr.seq;
    if (seq.first.width == 0 or seq.first.width > 64) return error.Unsupported;
    const stride: u16 = if (seq.stride == 0) seq.first.width else @intCast(seq.stride);
    const ebase = sr.elem_map_start + p * sr.elem_len;
    const bstart: u32 = @intCast(seq_body.items.len);
    switch (sr.elem_kind) {
        .identity => try seq_body.append(gpa, .{ .copy_field = .{
            .src_off = seq.first.offset,
            .dst_off = seq.first.offset,
            .width = seq.first.width,
        } }),
        .enum_val => {
            const mstart: u32 = @intCast(maps.items.len);
            try maps.appendSlice(gpa, sym.maps[ebase..][0..sr.elem_len]);
            try seq_body.append(gpa, .{ .map_enum = .{
                .src_off = seq.first.offset,
                .dst_off = seq.first.offset,
                .width = seq.first.width,
                .table_start = mstart,
                .domain_len = sr.elem_len,
            } });
        },
        .subset_val => {
            if (sr.elem_len == 0 or sr.elem_len > 64) return error.Unsupported;
            const mstart: u32 = @intCast(maps.items.len);
            for (sym.maps[ebase..][0..sr.elem_len]) |db| {
                try maps.append(gpa, seq.first.offset + db);
            }
            try seq_body.append(gpa, .{ .map_subset = .{
                .src_off = seq.first.offset,
                .len = @intCast(sr.elem_len),
                .map_start = mstart,
            } });
        },
    }
    try instrs.append(gpa, .{ .map_seq = .{
        .src_len_off = seq.len.offset,
        .dst_len_off = seq.len.offset,
        .len_width = seq.len.width,
        .capacity = seq.capacity,
        .stride = stride,
        .body_start = bstart,
        .body_len = 1,
    } });
    assert(seq_body.items.len == bstart + 1);
}

fn add_field_mask(mask: *WordVal, f: ir.Field) bool {
    assert(mask.len == 8);
    if (f.width == 0) return true;
    if (f.width > 64 or @as(u32, f.offset) + f.width > 512) return false;
    set_mask_bits(mask, f.offset, f.width);
    assert(f.width <= 64);
    return true;
}

fn add_pred_test_mask(mask: *WordVal, pt: gpu_ir.GpuPredTest) bool {
    assert(mask.len == 8);
    const ok = switch (pt) {
        .mask => |m| blk: {
            for (0..8) |i| mask[i] |= m.mask[i];
            break :blk true;
        },
        .limit => |lim| add_field_mask(mask, lim.field),
        .relation => |rel| add_field_mask(mask, rel.lhs) and add_field_mask(mask, rel.rhs),
        .membership => |mem| add_field_mask(mask, mem.field),
    };
    assert(ok or pt != .mask);
    return ok;
}

fn fast_pred_read_mask(prog: *const GpuProgram, fp: gpu_ir.GpuFastPred) ?WordVal {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    var mask: WordVal = gpu_ir.word_zero;
    switch (fp) {
        .constant => {},
        .test_ => |pt| if (!add_pred_test_mask(&mask, pt)) return null,
        .program => |r| {
            if (r.start > prog.pred_ops.len or r.len > prog.pred_ops.len - r.start) return null;
            for (prog.pred_ops[r.start..][0..r.len]) |po| {
                if (po == .test_ and !add_pred_test_mask(&mask, po.test_)) return null;
            }
        },
        .reject_patterns => |r| {
            if (r.start > prog.pattern_masks.len or r.len > prog.pattern_masks.len - r.start) {
                return null;
            }
            for (prog.pattern_masks[r.start..][0..r.len]) |pm| {
                for (0..8) |i| mask[i] |= pm[i];
            }
        },
        .reject_table => |rt| {
            if (rt.width > 64 or @as(u32, rt.offset) + rt.width > 512) return null;
            if (rt.width > 0) set_mask_bits(&mask, rt.offset, rt.width);
        },
    }
    return mask;
}

fn tape_cons_read_mask(prog: *const GpuProgram, r: ir.Range) ?WordVal {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (r.start > prog.ops.len or r.len > prog.ops.len - r.start) return null;
    assert(r.start + r.len <= prog.ops.len);
    var mask: WordVal = gpu_ir.word_zero;
    for (prog.ops[r.start..][0..r.len]) |op| switch (op) {
        .read_bit => |b| {
            if (b >= 512) return null;
            set_mask_bits(&mask, b, 1);
        },
        .read_field => |fr| if (!add_field_mask(&mask, fr.field)) return null,
        .seq_len, .seq_head, .seq_index => |sr| {
            if (sr.layout >= prog.sequences.len) return null;
            const sq = prog.sequences[sr.layout];
            if (!add_field_mask(&mask, sq.len)) return null;
            const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
            for (0..sq.capacity) |i| {
                const off = @as(u64, sq.first.offset) + @as(u64, @intCast(i)) * stride;
                const off16 = std.math.cast(u16, off) orelse return null;
                var ef = sq.first;
                ef.offset = off16;
                if (!add_field_mask(&mask, ef)) return null;
            }
        },
        .fcn_index => |fr| {
            if (fr.layout >= prog.functions.len) return null;
            const fc = prog.functions[fr.layout];
            const stride: u32 = if (fc.stride == 0) fc.first.width else fc.stride;
            for (0..fc.count) |i| {
                const off = @as(u64, fc.first.offset) + @as(u64, @intCast(i)) * stride;
                const off16 = std.math.cast(u16, off) orelse return null;
                var ef = fc.first;
                ef.offset = off16;
                if (!add_field_mask(&mask, ef)) return null;
            }
        },
        .pop_count, .test_mask_any, .test_mask_all, .test_mask_none => |m| {
            for (0..8) |i| mask[i] |= m[i];
        },
        .pop_rule,
        .bool_pop_grid,
        .read_next_bit,
        .except_update,
        .host_eval_scalar,
        .host_write_place,
        => return null,
        else => {},
    };
    return mask;
}

/// Computes the exact state bitmask read by `CONSTRAINT` (`constraints_fast` or `constraints`),
/// or `null` if no constraint is active or its reads cannot be statically bounded.
pub fn cons_read_mask(prog: *const GpuProgram) ?WordVal {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.vars.len > 0);
    if (prog.constraints_fast) |fp| return fast_pred_read_mask(prog, fp);
    if (prog.constraints) |r| return tape_cons_read_mask(prog, r);
    return null;
}

/// Returns `true` when `act` can soundly use `jit_emit_cand_fast_L` even though `cons_fn != null`:
/// `dom_fn == null`, `impl_fns.len == 0`, and `act` never writes any bit read by `cons_fn`.
pub fn action_can_skip_cons(
    prog: *const GpuProgram,
    act: gpu_ir.GpuAction,
    cons_mask: ?WordVal,
) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    const cm = cons_mask orelse return false;
    if (prog.implied_actions.len > 0) return false;
    if (!prog.trusted_domains and prog.state_domain != null) return false;
    if (!act.has_write_mask) return false;
    const lanes = gpu_ir.kind_lanes(prog.word_kind);
    assert(lanes >= 1 and lanes <= 8);
    for (0..lanes) |i| {
        if ((act.write_mask[i] & cm[i]) != 0) return false;
    }
    return true;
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

    const cap: usize = emit.max_fresh + 64;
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
    try testing.expectEqual(emit.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(emit.viol_invariant, w.viol_kind);
    try testing.expectEqualStrings("CI", Mock.log[0..Mock.log_len]);

    // 2. Fresh successor passing inv but failing implied action -> [C, I, A] -> viol_implied.
    @memset(&tab, 0);
    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    Mock.reset(1, 0, 1);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(emit.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(emit.viol_implied, w.viol_kind);
    try testing.expectEqualStrings("CIA", Mock.log[0..Mock.log_len]);
    try testing.expectEqual(@as(u64, 10), Mock.last_impl_cur);
    try testing.expectEqual(@as(u64, 11), Mock.last_impl_nx);

    // 3. Already-visited successor (11 in tab) failing implied action -> skips inv, catches impl.
    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    Mock.reset(0, 0, 1);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(emit.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(emit.viol_implied, w.viol_kind);
    try testing.expectEqualStrings("CA", Mock.log[0..Mock.log_len]);
    try testing.expectEqual(@as(u64, 10), Mock.last_impl_cur);
    try testing.expectEqual(@as(u64, 11), Mock.last_impl_nx);

    // 4. Constraint-filtered successor: invariant first, then implied action.
    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    Mock.reset(0, 0, 0);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(emit.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(emit.viol_invariant, w.viol_kind);
    try testing.expectEqualStrings("CI", Mock.log[0..Mock.log_len]);

    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    Mock.reset(1, 0, 0);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(emit.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(emit.viol_implied, w.viol_kind);
    try testing.expectEqualStrings("CIA", Mock.log[0..Mock.log_len]);

    // 5. Ring ordering: earlier fresh inv violation beats later filtered implied violation.
    @memset(&tab, 0);
    w.out_len = 0;
    w.budget = cap;
    stop = 0;
    jp.expand_fn = Mock.expand_ring_then_filtered;
    Mock.reset(0, 0, 1);
    ctx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = &front, .single_worker = 1 };
    try testing.expectEqual(emit.status_violation, work_chunk(1, &ctx, 0, 1));
    try testing.expectEqual(emit.viol_invariant, w.viol_kind);
    try testing.expectEqual(@as(u64, 50), w.viol_state[0]);

    // 6. Init: fresh checks inv before impl_init; filtered still checks impl_init; dup skips both.
    @memset(&tab, 0);
    w.out_len = 0;
    stop = 0;
    Mock.reset(0, 0, 1);
    const s_init = [_]u64{77};
    try testing.expectEqual(emit.status_violation, seed_lanes(1, &sh, &w, &jp, &s_init, 1));
    try testing.expectEqual(emit.viol_invariant, w.viol_kind);
    try testing.expectEqualStrings("CI", Mock.log[0..Mock.log_len]);

    // Duplicate init state (77 already inserted) skips both inv and impl_init.
    Mock.reset(0, 0, 1);
    try testing.expectEqual(@as(c_int, 0), seed_lanes(1, &sh, &w, &jp, &s_init, 1));
    try testing.expectEqualStrings("C", Mock.log[0..Mock.log_len]);

    // Filtered init state (allowed == 0) passing inv must still catch impl_init violation.
    Mock.reset(1, 0, 0);
    const s_filt = [_]u64{88};
    try testing.expectEqual(emit.status_violation, seed_lanes(1, &sh, &w, &jp, &s_filt, 1));
    try testing.expectEqual(emit.viol_implied, w.viol_kind);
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
