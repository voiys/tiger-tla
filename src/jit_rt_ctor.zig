//! Constructor metadata (`JitRecDesc`), per-worker monomorphic inline cache (`CtorCacheSlot`),
//! and direct Tier-A constructor helpers (`jit_op_mk_record`, `jit_op_mk_tuple`, `jit_op_mk_set`).
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const VmExec = general_ir.VmExec;
const RunCtx = VmExec.RunCtx;
const JitCtx = rt.JitCtx;
const CodeBuf = rt.CodeBuf;

pub const max_ctor_cache_sites: usize = 128;
var next_ctor_buf_tag = std.atomic.Value(u32).init(1);

/// Allocates a non-zero 24-bit generation tag so distinct `CodeBuf`s share `vm.ctor_cache`
/// without clearing the table on every action <-> invariant JIT switch.
pub fn alloc_ctor_buf_tag() u32 {
    if (comptime !rt.supported) return 0;
    const raw = next_ctor_buf_tag.fetchAdd(1, .monotonic);
    const tag = (raw % 0x00FF_FFFE) + 1;
    assert(tag >= 1);
    assert(tag <= 0x00FF_FFFF);
    return tag;
}

pub const JitRecDesc = extern struct {
    fnames: [8]value.StrId = @splat(0),
    perm: [8]u8 = @splat(0),
    n: u8 = 0,
    pad: [7]u8 = @splat(0),
};

pub const CtorCacheSlot = extern struct {
    args: [4]ValueId = @splat(value.none),
    result: ValueId = value.none,
    site_id: u32 = std.math.maxInt(u32),
    epoch: u64 = 0,
};

comptime {
    if (rt.supported) {
        assert(@sizeOf(JitRecDesc) == 48);
        assert(@sizeOf(CtorCacheSlot) == 32);
    }
}

/// Ensures `vm.ctor_cache` belongs to `(pool, perm)`, clearing slots only on pool/perm change.
pub inline fn sync_ctor_cache(
    vm: *VmExec,
    ctx: *JitCtx,
    pool: *const ValuePool,
    jit: *const CodeBuf,
) void {
    assert(ctx.vm_ptr == @intFromPtr(vm));
    assert(pool.empty_set != value.none);
    if (comptime !rt.supported) return;
    if (jit.ctor_buf_tag == 0) {
        ctx.ctor_armed = 0;
        return;
    }
    const perm_ptr: *const value.Arena = pool.shared_perm orelse &pool.arenas[0];
    if (vm.ctor_cache_pool != pool or vm.ctor_cache_perm != perm_ptr) {
        for (&vm.ctor_cache) |*sl| sl.site_id = std.math.maxInt(u32);
        vm.ctor_cache_pool = pool;
        vm.ctor_cache_perm = perm_ptr;
    }
    ctx.scratch_epoch = pool.scratch_epoch;
    ctx.ctor_armed = 1;
}

pub inline fn sync_run_caches(
    vm: *VmExec,
    ctx: *JitCtx,
    rc: *const RunCtx,
    jit: *const CodeBuf,
) void {
    assert(ctx.vm_ptr == @intFromPtr(vm));
    assert(rc.pool.empty_set != value.none);
    if (rc.packed_ctx) |pctx| {
        vm.sync_mat_cur(pctx, rc.pool);
        ctx.mat_cur_mask = vm.mat_cur_mask;
        ctx.mat_cur_armed = 1;
    }
    const perm_ptr: *const value.Arena = rc.pool.shared_perm orelse &rc.pool.arenas[0];
    if (vm.rec_memo_model == rc.model and vm.rec_memo_perm == perm_ptr) {
        var live: u64 = 0;
        var m = vm.rec_memo_disabled_mask;
        while (m != 0) {
            const di: usize = @intCast(@ctz(m));
            m &= m - 1;
            const pr = vm.rec_memo_probes[di];
            if (pr >= 64 and @as(u32, vm.rec_memo_hits[di]) * 6 < pr) {
                live |= @as(u64, 1) << @intCast(di);
            }
        }
        vm.rec_memo_disabled_mask = live;
        ctx.rec_memo_disabled_mask = live;
    } else {
        ctx.rec_memo_disabled_mask = 0;
    }
    sync_ctor_cache(vm, ctx, rc.pool, jit);
}

inline fn store_ctor_cache(
    vm: *VmExec,
    ctx: *JitCtx,
    pool: *const ValuePool,
    jit: *const CodeBuf,
    slot_tag: u32,
    raw: []const ValueId,
    or_bits: u32,
    res: ValueId,
) void {
    assert(res != value.none);
    assert(ctx.vm_ptr == @intFromPtr(vm));
    if (comptime !rt.supported) return;
    if (slot_tag == std.math.maxInt(u32) or raw.len == 0 or raw.len > 4) return;
    if (ctx.ctor_armed == 0) sync_ctor_cache(vm, ctx, pool, jit);
    const is_perm = (or_bits & value.scratch_bit) == 0 and !ValuePool.is_scratch(res);
    if (!is_perm and pool.scratch_epoch == 0) return;
    const slot_idx: usize = slot_tag & 0x7F;
    assert(slot_idx < max_ctor_cache_sites);
    const slot = &vm.ctor_cache[slot_idx];
    for (raw, 0..) |v, k| slot.args[k] = v;
    slot.result = res;
    slot.site_id = slot_tag;
    slot.epoch = if (is_perm) 0 else pool.scratch_epoch;
}

inline fn all_perm_deep(p: *const ValuePool, vals: []const ValueId) bool {
    assert(p.empty_set != value.none);
    assert(vals.len > 0);
    for (vals) |v| {
        assert(!ValuePool.is_scratch(v));
        if (!p.get(v).deep) return false;
    }
    return true;
}

/// Direct Tier-A record constructor using compile-time sorted `JitRecDesc` (zero runtime sort).
pub fn jit_op_mk_record(ctx: *JitCtx, desc_idx: u32, site_id: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const jit: *const CodeBuf = @ptrFromInt(ctx.jit_ptr);
    const pool = rc.pool;
    assert(desc_idx < jit.rec_descs.len);
    const desc = &jit.rec_descs[desc_idx];
    const n: usize = desc.n;
    const sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(n >= 1);
    assert(n <= 8);
    assert(sp >= n);
    const base = sp - n;
    const raw = vm.stack[base..sp];
    var kids: [16]u32 = undefined;
    var or_bits: u32 = 0;
    for (0..n) |k| {
        kids[k] = desc.fnames[k];
        const v = raw[desc.perm[k]];
        kids[n + k] = v;
        or_bits |= v;
    }
    var res: ValueId = value.none;
    if ((or_bits & value.scratch_bit) == 0) {
        const p = pool.shared_perm_pool orelse pool;
        if (p.buckets.items.len > 0 and all_perm_deep(p, kids[n .. 2 * n])) {
            const e: value.Entry = .{
                .tag = .record,
                .n = @intCast(n),
                .deep = true,
                .prep = true,
            };
            if (p.intern_find(p.struct_hash(e, kids[0 .. 2 * n]), e, kids[0 .. 2 * n])) |hit| {
                res = hit;
            }
        }
    }
    if (res == value.none) {
        res = pool.mk_record_sorted(.scratch, kids[0..n], kids[n .. 2 * n]) catch |err| {
            _ = rt.fail_u64(ctx, err);
            return 1;
        };
        rt.refresh_perm(ctx, pool);
    }
    store_ctor_cache(vm, ctx, pool, jit, site_id, raw, or_bits, res);
    vm.stack[base] = res;
    ctx.sp_ptr = ctx.stack_base + (base + 1) * @sizeOf(ValueId);
    return 0;
}

inline fn exec_ctor_seq(comptime is_set: bool, ctx: *JitCtx, n_u32: u32, site_id: u32) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const jit: *const CodeBuf = @ptrFromInt(ctx.jit_ptr);
    const pool = rc.pool;
    const n: usize = n_u32;
    const sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(n >= 1);
    assert(n <= 8);
    assert(sp >= n);
    const base = sp - n;
    const raw = vm.stack[base..sp];
    var or_bits: u32 = 0;
    for (raw) |v| or_bits |= v;
    var res: ValueId = value.none;
    if ((or_bits & value.scratch_bit) == 0 and (!is_set or n == 1)) {
        const p = pool.shared_perm_pool orelse pool;
        const ok = p.buckets.items.len > 0 and (!is_set or p.perm_lazy_end == 0) and
            all_perm_deep(p, raw);
        if (ok) {
            const tag: value.Tag = if (is_set) .set_enum else .tuple;
            const e: value.Entry = .{ .tag = tag, .n = @intCast(n), .deep = true, .prep = true };
            if (p.intern_find(p.struct_hash(e, raw), e, raw)) |hit| res = hit;
        }
    }
    if (res == value.none) {
        const built = if (is_set)
            pool.mk_set_raw(raw)
        else if (n == 2)
            pool.mk_tuple2_scratch(raw[0], raw[1])
        else
            pool.mk_tuple(raw);
        res = built catch |err| {
            _ = rt.fail_u64(ctx, err);
            return 1;
        };
        rt.refresh_perm(ctx, pool);
    }
    store_ctor_cache(vm, ctx, pool, jit, site_id, raw, or_bits, res);
    vm.stack[base] = res;
    ctx.sp_ptr = ctx.stack_base + (base + 1) * @sizeOf(ValueId);
    return 0;
}

/// Direct Tier-A tuple constructor with lock-free permanent intern hit and monomorphic cache fill.
pub fn jit_op_mk_tuple(ctx: *JitCtx, n_u32: u32, site_id: u32) callconv(.c) u32 {
    assert(ctx.vm_ptr != 0);
    assert(n_u32 >= 1);
    return exec_ctor_seq(false, ctx, n_u32, site_id);
}

/// Direct Tier-A set literal constructor with lock-free perm singleton lookup & monomorphic cache.
pub fn jit_op_mk_set(ctx: *JitCtx, n_u32: u32, site_id: u32) callconv(.c) u32 {
    assert(ctx.vm_ptr != 0);
    assert(n_u32 >= 1);
    return exec_ctor_seq(true, ctx, n_u32, site_id);
}
