//! Runtime execution context and direct specialized C-ABI helpers for the native x86_64 JIT.
//! Uses a persistent `JitCtx` on `VmExec`, passes `*const RunCtx` by pointer, lazily initializes
//! `VmState` / `nxt_packed`, and separates zero-sync Tier A helpers from Tier B control helpers.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const rt_ops = @import("jit_rt_ops.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const VmExec = general_ir.VmExec;
const RunCtx = VmExec.RunCtx;
const VmState = VmExec.VmState;
const RunOutcome = general_ir.RunOutcome;

const os_tag = builtin.target.os.tag;
const cpu_arch = builtin.target.cpu.arch;
pub const supported: bool = (cpu_arch == .x86_64 and os_tag == .linux) or
    (cpu_arch == .aarch64 and (os_tag == .macos or os_tag == .linux));
pub const page_size: usize = std.heap.page_size_min;
pub const invalid_pc: u32 = general_ir.invalid_pc;
pub const small_int_base: u32 = 9;

pub const out_none: u32 = 0;
pub const out_val: u32 = 1;
pub const out_bool: u32 = 2;
pub const out_action_done: u32 = 3;
pub const out_fallback: u32 = 4;
pub const out_eval_failed: u32 = 5;
pub const out_oom: u32 = 6;
pub const out_batch_step: u32 = 7;
pub const out_batch_uncompiled: u32 = 8;
pub const out_batch_all_done: u32 = 9;
pub const err_hi: u64 = @as(u64, 1) << 32;

pub const JitRecDesc = @import("jit_rt_ctor.zig").JitRecDesc;
pub const CtorCacheSlot = @import("jit_rt_ctor.zig").CtorCacheSlot;
pub const max_ctor_cache_sites = @import("jit_rt_ctor.zig").max_ctor_cache_sites;
const sync_run_caches = @import("jit_rt_ctor.zig").sync_run_caches;

pub const JitBitsetDesc = extern struct {
    elems_ptr: usize = 0,
    mask_ptr: usize = 0,
    slot_start: u32 = 0,
    slot_count: u32 = 0,
    is_nxt: u32 = 0,
    pad: u32 = 0,
};

comptime {
    if (supported) assert(@sizeOf(JitBitsetDesc) == 32);
}

pub const JitCtx = extern struct {
    cur_ptr: usize = 0,
    sp_ptr: usize = 0,
    locals_ptr: usize = 0,
    global_leaf_vals: usize = 0,
    perm_entries: usize = 0,
    perm_ids: usize = 0,
    curr_entries: usize = 0,
    curr_ids: usize = 0,
    scratch_entries: usize = 0,
    scratch_ids: usize = 0,
    curr_len: u32 = 0,
    curr_pad: u32 = 0,
    nxt_packed: usize = 0,
    nxt_buf: usize = 0,
    nxt_slots_ptr: usize = 0,
    // Contiguous 72-byte zero-reset block (9 x u64) cleared in one SIMD memset per exec_run.
    nxt_packed_mask: u64 = 0,
    call0_mask: u64 = 0,
    n_assigned: u32 = 0,
    cp: u32 = 0,
    lp: u32 = 0,
    bp: u32 = 0,
    ep: u32 = 0,
    tp: u32 = 0,
    outcome_tag: u32 = out_none,
    outcome_val: u32 = 0,
    local_base: u32 = 0,
    primed_depth: u32 = 0,
    except_is_leaf: u32 = 0,
    except_touched: u32 = 0,
    tier_b_used: u32 = 0,
    st_inited: u8 = 0,
    mat_cur_armed: u8 = 0,
    mat_nxt_armed: u8 = 0,
    ctor_armed: u8 = 0,
    steps_rem: i64 = @intCast(general_ir.max_vm_steps),
    nxt_copied: u32 = 1,
    stride: u32 = 0,
    n_vars: u32 = 0,
    action_id: u32 = 0,
    p2l_len: u32 = 0,
    entry_pc: u32 = 0,
    enabled_mode: u32 = 0,
    enabled_pad: u32 = 0,
    p2l_ptr: usize = 0,
    out_rows_ptr: usize = 0,
    acts_ptr: usize = 0,
    var_starts_ptr: usize = 0,
    var_counts_ptr: usize = 0,
    type_cache_ptr: usize = 0,
    stack_base: usize = 0,
    stack_end: usize = 0,
    trail_ptr: usize = 0,
    loops_ptr: usize = 0,
    all_locals_ptr: usize = 0,
    vm_ptr: usize = 0,
    rc_orig_ptr: usize = 0,
    rc_ptr: usize = 0,
    st_ptr: usize = 0,
    jit_ptr: usize = 0,
    code_base: usize = 0,
    pc_to_off_ptr: usize = 0,
    bs_descs_ptr: usize = 0,
    except_dst: usize = 0,
    // Appended x86_64 fast-path fields (strictly after `except_dst` for ARM64 ABI stability).
    nxt_dirty: u32 = 0,
    ev_dirty: u32 = 0,
    stutter_ok: u32 = 0,
    stutter_count: u32 = 0,
    batch_active: u32 = 0,
    batch_entries_len: u32 = 0,
    batch_stutter_base: u32 = 0,
    batch_pad: u32 = 0,
    batch_mask: u64 = 0,
    batch_entries_ptr: usize = 0,
    batch_rows_base: usize = 0,
    batch_acts_base: usize = 0,
    dense_bits_ptr: usize = 0,
    dense_table_ptr: usize = 0,
    op_cache_ptr: usize = 0,
    mat_cur_mask: u64 = 0,
    mat_cur_ptr: usize = 0,
    mat_nxt_mask: u64 = 0,
    mat_nxt_ptr: usize = 0,
    rec_memo_disabled_mask: u64 = 0,
    scratch_epoch: u64 = 0,
    ctor_cache_ptr: usize = 0,
    pool_ptr: usize = 0,
    rec0_mru_lim: u32 = 0,
    rec0_mru_pad: u32 = 0,
};

pub const CodeBuf = struct {
    code_ptr: ?[*]align(page_size) u8 = null,
    code_len: usize = 0,
    pc_to_off: []u32 = &.{},
    bs_descs: []JitBitsetDesc = &.{},
    rec_descs: []JitRecDesc = &.{},
    code_src_ptr: usize = 0,
    ctor_buf_tag: u32 = 0,
    batch_tramp_off: u32 = invalid_pc,

    pub inline fn entry_addr(self: *const CodeBuf, pc: u32) ?usize {
        if (comptime !supported) return null;
        const ptr = self.code_ptr orelse return null;
        if (pc >= self.pc_to_off.len) return null;
        const off = self.pc_to_off[pc];
        if (off == invalid_pc) return null;
        return @intFromPtr(ptr) + off;
    }
};

const TrampolineFn = *const fn (ctx: *JitCtx, target_addr: usize) callconv(.c) void;
const BatchTrampFn = *const fn (ctx: *JitCtx) callconv(.c) void;

noinline fn init_static_ctx(vm: *VmExec, ctx: *JitCtx) void {
    const sbase = @intFromPtr(&vm.stack[0]);
    assert(sbase != 0);
    ctx.stack_base = sbase;
    ctx.stack_end = sbase + general_ir.max_vm_stack * @sizeOf(ValueId);
    ctx.nxt_packed = @intFromPtr(&vm.nxt_packed[0]);
    ctx.nxt_buf = @intFromPtr(&vm.nxt_buf[0]);
    ctx.trail_ptr = @intFromPtr(&vm.trail[0]);
    ctx.loops_ptr = @intFromPtr(&vm.loops[0]);
    ctx.all_locals_ptr = @intFromPtr(&vm.locals[0]);
    ctx.vm_ptr = @intFromPtr(vm);
    ctx.st_ptr = @intFromPtr(&vm.jit_st);
    ctx.mat_cur_ptr = @intFromPtr(&vm.mat_cur[0]);
    ctx.mat_nxt_ptr = @intFromPtr(&vm.mat_nxt[0]);
    if (comptime supported) ctx.ctor_cache_ptr = @intFromPtr(&vm.ctor_cache[0]);
}

inline fn zero_ctx_run_block(ctx: *JitCtx) void {
    assert(ctx.vm_ptr != 0);
    assert(ctx.stack_base != 0);
    comptime assert(@offsetOf(JitCtx, "steps_rem") - @offsetOf(JitCtx, "nxt_packed_mask") == 72);
    const words: *[9]u64 = @ptrCast(&ctx.nxt_packed_mask);
    inline for (0..9) |i| words[i] = 0;
}

inline fn setup_packed_ctx(ctx: *JitCtx, rc: *const RunCtx, pctx: *general_ir.PackedExecCtx) void {
    ctx.cur_ptr = @intFromPtr(pctx.cur_slots.ptr);
    ctx.op_cache_ptr = if (pctx.op_cache) |oc| @intFromPtr(&oc.entries[0]) else 0;
    ctx.nxt_slots_ptr = if (pctx.nxt_slots) |ns| @intFromPtr(ns.ptr) else 0;
    ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
    ctx.type_cache_ptr = if (pctx.type_cache) |tc| @intFromPtr(tc) else 0;
    if (rc.acts != null or rc.enabled_plain or rc.enabled_vars != null) {
        ctx.nxt_copied = 0;
        ctx.stride = pctx.schema.total_slots;
        ctx.n_vars = rc.n_vars;
        ctx.action_id = rc.action_id;
        ctx.var_starts_ptr = @intFromPtr(&pctx.schema.var_slot_start[0]);
        ctx.var_counts_ptr = @intFromPtr(&pctx.schema.var_slot_count[0]);
        if (pctx.interner != null) {
            ctx.p2l_ptr = @intFromPtr(pctx.leaves.perm_to_leaf.items.ptr);
            ctx.p2l_len = @intCast(pctx.leaves.perm_to_leaf.items.len);
        } else {
            ctx.p2l_len = 0;
        }
        const can_emit = pctx.out_packed_rows != null and rc.acts != null and
            rc.enabled_vars == null and !rc.enabled_plain;
        ctx.out_rows_ptr = if (can_emit) @intFromPtr(pctx.out_packed_rows.?) else 0;
        ctx.acts_ptr = if (can_emit) @intFromPtr(rc.acts.?) else 0;
        ctx.enabled_mode = compute_enabled_mode(rc);
    } else {
        ctx.nxt_copied = 1;
        ctx.stride = 0;
        ctx.out_rows_ptr = 0;
        ctx.acts_ptr = 0;
        ctx.p2l_len = 0;
        ctx.enabled_mode = 0;
    }
}

inline fn compute_enabled_mode(rc: *const RunCtx) u32 {
    assert(rc.n_vars <= general_ir.max_mask_vars);
    assert(rc.code.len == rc.spans.len);
    if (rc.enabled_plain) return 2;
    const evars = rc.enabled_vars orelse return 0;
    if (rc.n_vars == 0 or rc.n_vars > 64 or evars.len < rc.n_vars) return 0;
    var mask: u64 = 0;
    for (evars) |vi| {
        if (vi < 64) mask |= @as(u64, 1) << @intCast(vi);
    }
    const full: u64 = if (rc.n_vars == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(rc.n_vars)) - 1;
    return if (mask == full) 1 else 0;
}

inline fn init_run_arenas(ctx: *JitCtx, pool: *const ValuePool) void {
    assert(ctx.vm_ptr != 0);
    assert(pool.arenas[1].entries.items.len <= pool.arenas[1].entries.capacity);
    const perm_ar = pool.shared_perm orelse &pool.arenas[0];
    ctx.perm_entries = @intFromPtr(perm_ar.entries.items.ptr);
    ctx.perm_ids = @intFromPtr(perm_ar.ids.items.ptr);
    ctx.scratch_entries = @intFromPtr(pool.arenas[1].entries.items.ptr);
    ctx.scratch_ids = @intFromPtr(pool.arenas[1].ids.items.ptr);
    if (pool.shared_curr) |ca| {
        ctx.curr_entries = @intFromPtr(ca.entries.items.ptr);
        ctx.curr_ids = @intFromPtr(ca.ids.items.ptr);
        ctx.curr_len = pool.curr_entries;
    } else {
        ctx.curr_len = 0;
    }
    ctx.scratch_epoch = pool.scratch_epoch;
}

inline fn sync_jit_ptr(ctx: *JitCtx, jit: *const CodeBuf) void {
    assert(jit.code_ptr != null);
    assert(ctx.vm_ptr != 0);
    const jit_addr = @intFromPtr(jit);
    if (ctx.jit_ptr != jit_addr) {
        ctx.jit_ptr = jit_addr;
        ctx.code_base = @intFromPtr(jit.code_ptr.?);
        ctx.pc_to_off_ptr = @intFromPtr(jit.pc_to_off.ptr);
        ctx.bs_descs_ptr = if (jit.bs_descs.len > 0) @intFromPtr(jit.bs_descs.ptr) else 0;
    }
}

inline fn reset_prepared_action_ctx(
    batch: *PackedActionBatch,
    ctx: *JitCtx,
    resync_caches: bool,
) void {
    const pool = batch.rc.pool;
    assert(ctx.vm_ptr == @intFromPtr(batch.vm));
    assert(ctx.stack_base != 0);
    if (pool.shared_perm == null) {
        ctx.perm_entries = @intFromPtr(pool.arenas[0].entries.items.ptr);
        ctx.perm_ids = @intFromPtr(pool.arenas[0].ids.items.ptr);
        const pctx = batch.rc.packed_ctx.?;
        ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
        ctx.p2l_ptr = @intFromPtr(pctx.leaves.perm_to_leaf.items.ptr);
        ctx.p2l_len = @intCast(pctx.leaves.perm_to_leaf.items.len);
    }
    ctx.scratch_entries = @intFromPtr(pool.arenas[1].entries.items.ptr);
    ctx.scratch_ids = @intFromPtr(pool.arenas[1].ids.items.ptr);
    ctx.sp_ptr = ctx.stack_base;
    ctx.locals_ptr = ctx.all_locals_ptr;
    zero_ctx_run_block(ctx);
    batch.vm.jit_call0_primed_mask = 0;
    ctx.nxt_copied = 0;
    ctx.nxt_dirty = 0;
    ctx.ev_dirty = 0;
    const rc_addr = @intFromPtr(&batch.rc);
    ctx.rc_orig_ptr = rc_addr;
    ctx.rc_ptr = rc_addr;
    if (resync_caches) {
        sync_run_caches(batch.vm, ctx, &batch.rc, batch.jit);
        if (batch.rc.model.rec_defs.len > 0) rt_ops.sync_rec0_mru(batch.vm, ctx, &batch.rc);
    } else {
        ctx.mat_cur_mask = batch.vm.mat_cur_mask;
        ctx.mat_cur_armed = 1;
        ctx.scratch_epoch = pool.scratch_epoch;
        ctx.ctor_armed = @intFromBool(batch.jit.ctor_buf_tag != 0);
    }
}

const batch_ctx_fields = .{
    "cur_ptr",        "op_cache_ptr",   "nxt_slots_ptr",  "global_leaf_vals",
    "type_cache_ptr", "curr_entries",   "curr_ids",       "curr_len",
    "nxt_copied",     "stride",         "n_vars",         "action_id",
    "p2l_len",        "enabled_mode",   "p2l_ptr",        "out_rows_ptr",
    "acts_ptr",       "var_starts_ptr", "var_counts_ptr", "jit_ptr",
    "code_base",      "pc_to_off_ptr",  "bs_descs_ptr",   "stutter_ok",
    "stutter_count",  "batch_active",   "dense_bits_ptr",
};

const SavedBatchCtx = [batch_ctx_fields.len]u64;

inline fn save_batch_ctx(ctx: *const JitCtx) SavedBatchCtx {
    assert(ctx.vm_ptr != 0);
    assert(ctx.stack_base != 0);
    var saved: SavedBatchCtx = undefined;
    inline for (batch_ctx_fields, 0..) |name, i| saved[i] = @as(u64, @field(ctx, name));
    return saved;
}

inline fn restore_batch_ctx(ctx: *JitCtx, saved: SavedBatchCtx) void {
    assert(ctx.vm_ptr != 0);
    assert(ctx.stack_base != 0);
    inline for (batch_ctx_fields, 0..) |name, i| @field(ctx, name) = @intCast(saved[i]);
}

pub inline fn exec_run(
    vm: *VmExec,
    rc: *const RunCtx,
    entry: u32,
    jit: *const CodeBuf,
    target_addr: usize,
) error{OutOfMemory}!RunOutcome {
    assert(entry < rc.code.len);
    assert(target_addr != 0);
    const ctx = &vm.jit_ctx;
    if (ctx.vm_ptr == 0) init_static_ctx(vm, ctx);
    const saved = save_batch_ctx(ctx);
    defer restore_batch_ctx(ctx, saved);
    vm.err_node = intern.invalid_id;
    init_run_arenas(ctx, rc.pool);
    ctx.sp_ptr = ctx.stack_base;
    ctx.locals_ptr = ctx.all_locals_ptr;
    zero_ctx_run_block(ctx);
    vm.jit_call0_primed_mask = 0;
    ctx.nxt_dirty = 0;
    ctx.ev_dirty = 0;
    ctx.stutter_ok = 0;
    ctx.stutter_count = 0;
    ctx.dense_bits_ptr = 0;
    ctx.op_cache_ptr = 0;
    ctx.batch_active = 0;
    ctx.entry_pc = entry;
    ctx.steps_rem = @intCast(general_ir.max_vm_steps);
    ctx.rc_orig_ptr = @intFromPtr(rc);
    ctx.rc_ptr = @intFromPtr(rc);
    sync_jit_ptr(ctx, jit);
    const orig_cur_slots: []const packed_row.LeafId = if (rc.packed_ctx) |pctx| blk: {
        setup_packed_ctx(ctx, rc, pctx);
        break :blk pctx.cur_slots;
    } else blk: {
        ctx.cur_ptr = @intFromPtr(rc.cur.ptr);
        ctx.nxt_slots_ptr = if (rc.nxt) |nr| @intFromPtr(nr.ptr) else 0;
        ctx.nxt_copied = 1;
        ctx.stride = 0;
        ctx.out_rows_ptr = 0;
        ctx.acts_ptr = 0;
        ctx.type_cache_ptr = 0;
        ctx.enabled_mode = 0;
        break :blk &.{};
    };
    sync_run_caches(vm, ctx, rc, jit);
    if (rc.model.rec_defs.len > 0) rt_ops.sync_rec0_mru(vm, ctx, rc);
    const tramp: TrampolineFn = @ptrCast(jit.code_ptr.?);
    tramp(ctx, target_addr);
    if (ctx.tier_b_used != 0 or ctx.except_touched != 0 or
        (rc.packed_ctx == null and ctx.n_assigned != 0))
    {
        vm.cleanup_run(rc, orig_cur_slots, ctx.n_assigned);
    }
    const rc_final: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    return decode_outcome(vm, rc_final, ctx);
}

pub inline fn exec_bool_packed(
    vm: *VmExec,
    rc: *const RunCtx,
    entry: u32,
    jit: *const CodeBuf,
    target_addr: usize,
) error{OutOfMemory}!RunOutcome {
    assert(entry < rc.code.len);
    assert(rc.packed_ctx != null);
    assert(target_addr != 0);
    assert(rc.acts == null);
    const ctx = &vm.jit_ctx;
    if (ctx.vm_ptr == 0) init_static_ctx(vm, ctx);
    const saved = save_batch_ctx(ctx);
    defer restore_batch_ctx(ctx, saved);
    vm.err_node = intern.invalid_id;
    init_run_arenas(ctx, rc.pool);
    const pctx = rc.packed_ctx.?;
    ctx.cur_ptr = @intFromPtr(pctx.cur_slots.ptr);
    ctx.op_cache_ptr = if (pctx.op_cache) |oc| @intFromPtr(&oc.entries[0]) else 0;
    ctx.nxt_slots_ptr = if (pctx.nxt_slots) |ns| @intFromPtr(ns.ptr) else 0;
    ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
    ctx.type_cache_ptr = if (pctx.type_cache) |tc| @intFromPtr(tc) else 0;
    ctx.sp_ptr = ctx.stack_base;
    ctx.locals_ptr = ctx.all_locals_ptr;
    zero_ctx_run_block(ctx);
    vm.jit_call0_primed_mask = 0;
    ctx.nxt_copied = 1;
    ctx.stride = 0;
    ctx.out_rows_ptr = 0;
    ctx.acts_ptr = 0;
    ctx.p2l_len = 0;
    ctx.enabled_mode = 0;
    ctx.batch_active = 0;
    ctx.entry_pc = entry;
    ctx.steps_rem = @intCast(general_ir.max_vm_steps);
    const rc_addr = @intFromPtr(rc);
    ctx.rc_orig_ptr = rc_addr;
    ctx.rc_ptr = rc_addr;
    sync_jit_ptr(ctx, jit);
    sync_run_caches(vm, ctx, rc, jit);
    if (rc.model.rec_defs.len > 0) rt_ops.sync_rec0_mru(vm, ctx, rc);
    const tramp: TrampolineFn = @ptrCast(jit.code_ptr.?);
    tramp(ctx, target_addr);
    if (ctx.tier_b_used != 0) {
        vm.cleanup_run(rc, pctx.cur_slots, ctx.n_assigned);
    }
    const rc_final: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    return decode_outcome(vm, rc_final, ctx);
}

pub const PackedActionBatch = struct {
    vm: *VmExec,
    rc: RunCtx,
    jit: *const CodeBuf,
    tramp: TrampolineFn,
    orig_cur_slots: []const packed_row.LeafId,
    stutter_ok: u32,
};

pub inline fn prepare_packed_actions(
    vm: *VmExec,
    model: *const general_ir.CompiledModel,
    pool: *ValuePool,
    eval_ctx: *stdlib.Ctx,
    def_cache: *const std.AutoHashMapUnmanaged(u64, ValueId),
    pctx: *general_ir.PackedExecCtx,
    n_vars: u32,
    acts: *std.ArrayList(u32),
    jit: *const CodeBuf,
    stutter_ok: bool,
) PackedActionBatch {
    assert(pctx.schema.active);
    assert(jit.code_ptr != null);
    assert(n_vars <= general_ir.max_mask_vars);
    const ctx = &vm.jit_ctx;
    if (ctx.vm_ptr == 0) init_static_ctx(vm, ctx);
    const use_code = pctx.code orelse model.code;
    const use_spans = pctx.spans orelse model.spans;
    init_run_arenas(ctx, pool);
    sync_jit_ptr(ctx, jit);
    const batch: PackedActionBatch = .{
        .vm = vm,
        .rc = .{
            .model = model,
            .code = use_code,
            .spans = use_spans,
            .pool = pool,
            .ctx = eval_ctx,
            .def_cache = def_cache,
            .cur = &.{},
            .n_vars = n_vars,
            .acts = acts,
            .action_id = 0,
            .packed_ctx = pctx,
        },
        .jit = jit,
        .tramp = @ptrCast(jit.code_ptr.?),
        .orig_cur_slots = pctx.cur_slots,
        .stutter_ok = @intFromBool(stutter_ok),
    };
    setup_packed_ctx(ctx, &batch.rc, pctx);
    ctx.stutter_ok = batch.stutter_ok;
    ctx.dense_bits_ptr = if (stutter_ok) pctx.dense_bits_ptr else 0;
    ctx.dense_table_ptr = if (stutter_ok) pctx.dense_table_ptr else 0;
    return batch;
}

pub inline fn exec_prepared_action(
    batch: *PackedActionBatch,
    entry: u32,
    target_addr: usize,
    action_id: u32,
) error{OutOfMemory}!RunOutcome {
    const vm = batch.vm;
    const ctx = &vm.jit_ctx;
    assert(entry < batch.rc.code.len);
    assert(target_addr != 0);
    assert(ctx.vm_ptr == @intFromPtr(vm));
    vm.err_node = intern.invalid_id;
    batch.rc.action_id = action_id;
    reset_prepared_action_ctx(batch, ctx, true);
    ctx.stutter_count = 0;
    ctx.batch_active = 0;
    ctx.action_id = action_id;
    ctx.entry_pc = entry;
    ctx.steps_rem = @intCast(general_ir.max_vm_steps);
    batch.tramp(ctx, target_addr);
    if (ctx.tier_b_used != 0 or ctx.except_touched != 0) {
        vm.cleanup_run(&batch.rc, batch.orig_cur_slots, ctx.n_assigned);
    }
    const rc_final: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    return decode_outcome(vm, rc_final, ctx);
}

pub const BatchStepResult = union(enum) {
    done,
    fallback_ai: u32,
    uncompiled_ai: u32,
    eval_failed,
};

pub fn exec_prepared_batch_step(
    batch: *PackedActionBatch,
    entries: []const u32,
    mask: *u64,
    stutter_out: *u32,
) error{OutOfMemory}!BatchStepResult {
    const vm = batch.vm;
    const ctx = &vm.jit_ctx;
    assert(batch.jit.batch_tramp_off != invalid_pc);
    assert(batch.jit.code_ptr != null);
    assert(ctx.vm_ptr == @intFromPtr(vm));
    const btramp: BatchTrampFn = @ptrFromInt(
        @intFromPtr(batch.jit.code_ptr.?) + batch.jit.batch_tramp_off,
    );
    vm.err_node = intern.invalid_id;
    ctx.batch_active = 1;
    ctx.batch_entries_ptr = @intFromPtr(entries.ptr);
    ctx.batch_entries_len = @intCast(entries.len);
    ctx.batch_mask = mask.*;
    ctx.stutter_count = 0;
    var need_sync = true;
    while (ctx.batch_mask != 0) {
        reset_prepared_action_ctx(batch, ctx, need_sync);
        need_sync = false;
        btramp(ctx);
        const tag = ctx.outcome_tag;
        if (tag == out_batch_all_done) break;
        if (tag == out_batch_step or tag == out_action_done) {
            const pctx = batch.rc.packed_ctx.?;
            const swapped = pctx.cur_slots.ptr != batch.orig_cur_slots.ptr;
            vm.cleanup_run(&batch.rc, batch.orig_cur_slots, ctx.n_assigned);
            if (swapped or ctx.scratch_epoch != batch.rc.pool.scratch_epoch) need_sync = true;
            continue;
        }
        mask.* = ctx.batch_mask;
        ctx.batch_active = 0;
        if (tag == out_batch_uncompiled) {
            stutter_out.* += ctx.stutter_count;
            return .{ .uncompiled_ai = ctx.action_id };
        }
        const pctx = batch.rc.packed_ctx.?;
        value.truncate_list(pctx.out_packed_rows.?, ctx.batch_rows_base);
        value.truncate_list(batch.rc.acts.?, ctx.batch_acts_base);
        stutter_out.* += ctx.batch_stutter_base;
        if (ctx.tier_b_used != 0 or ctx.except_touched != 0) {
            vm.cleanup_run(&batch.rc, batch.orig_cur_slots, ctx.n_assigned);
        }
        if (tag == out_oom) return error.OutOfMemory;
        if (tag == out_eval_failed) {
            const rc_final: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
            if (vm.err_node == intern.invalid_id and ctx.outcome_val < rc_final.spans.len) {
                vm.err_node = rc_final.spans[ctx.outcome_val];
            }
            return .eval_failed;
        }
        return .{ .fallback_ai = ctx.action_id };
    }
    mask.* = 0;
    ctx.batch_active = 0;
    stutter_out.* += ctx.stutter_count;
    return .done;
}

inline fn decode_outcome(
    vm: *VmExec,
    rc_active: *const RunCtx,
    ctx: *const JitCtx,
) error{OutOfMemory}!RunOutcome {
    assert(ctx.outcome_tag >= out_val);
    assert(ctx.outcome_tag <= out_oom);
    return switch (ctx.outcome_tag) {
        out_val => .{ .val = ctx.outcome_val },
        out_bool => .{ .bool_v = ctx.outcome_val != 0 },
        out_action_done => if (rc_active.enabled_vars != null or rc_active.enabled_plain)
            .{ .bool_v = false }
        else
            .action_done,
        out_fallback => .fallback,
        out_eval_failed => blk: {
            if (vm.err_node == intern.invalid_id and ctx.outcome_val < rc_active.spans.len) {
                vm.err_node = rc_active.spans[ctx.outcome_val];
            }
            break :blk .eval_failed;
        },
        out_oom => error.OutOfMemory,
        else => unreachable,
    };
}

pub inline fn refresh_perm(ctx: *JitCtx, pool: *const ValuePool) void {
    if (pool.shared_perm == null) {
        ctx.perm_entries = @intFromPtr(pool.arenas[0].entries.items.ptr);
        ctx.perm_ids = @intFromPtr(pool.arenas[0].ids.items.ptr);
    }
    ctx.scratch_entries = @intFromPtr(pool.arenas[1].entries.items.ptr);
    ctx.scratch_ids = @intFromPtr(pool.arenas[1].ids.items.ptr);
    ctx.scratch_epoch = pool.scratch_epoch;
}

pub inline fn ensure_nxt_copied(ctx: *JitCtx) void {
    if (ctx.nxt_copied == 0) {
        assert(ctx.stride > 0);
        assert(ctx.vm_ptr != 0);
        const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
        const cur: [*]const packed_row.LeafId = @ptrFromInt(ctx.cur_ptr);
        @memcpy(vm.nxt_packed[0..ctx.stride], cur[0..ctx.stride]);
        ctx.nxt_copied = 1;
    }
}

pub inline fn ensure_st(ctx: *JitCtx) *VmState {
    assert(ctx.st_ptr != 0);
    const st: *VmState = @ptrFromInt(ctx.st_ptr);
    if (ctx.st_inited == 0) {
        st.* = .{ .base = ctx.entry_pc, .pc = ctx.entry_pc };
        ctx.st_inited = 1;
    } else {
        assert(st.base == ctx.entry_pc or st.call_depth > 0);
    }
    return st;
}

inline fn ensure_mut_rc(ctx: *JitCtx) *RunCtx {
    if (ctx.rc_ptr == ctx.rc_orig_ptr) {
        assert(ctx.vm_ptr != 0);
        assert(ctx.rc_orig_ptr != 0);
        const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
        const orig: *const RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
        vm.jit_rc = orig.*;
        ctx.rc_ptr = @intFromPtr(&vm.jit_rc);
    }
    return @ptrFromInt(ctx.rc_ptr);
}

pub const fail_u64 = rt_ops.fail_u64;
pub const fail_pack_u64 = rt_ops.fail_pack_u64;
pub const jit_status_to_u32 = rt_ops.jit_status_to_u32;
pub const status_to_u32 = rt_ops.status_to_u32;

// ---------------------------------------------------------------- Tier A (re-exported)

pub const jit_val_of_leaf = rt_ops.jit_val_of_leaf;
pub const jit_intern_leaf = rt_ops.jit_intern_leaf;
pub const jit_op_eq_slow = rt_ops.jit_op_eq_slow;
pub const jit_op_arith_slow = rt_ops.jit_op_arith_slow;
pub const jit_op_neg_slow = rt_ops.jit_op_neg_slow;
pub const jit_op_field_access = rt_ops.jit_op_field_access;
pub const jit_op_fcn_apply1 = rt_ops.jit_op_fcn_apply1;
pub const jit_op_fcn_apply2 = rt_ops.jit_op_fcn_apply2;
pub const jit_op_membership = rt_ops.jit_op_membership;
pub const jit_op_pair_in_set = rt_ops.jit_op_pair_in_set;
pub const jit_op_in_domain = rt_ops.jit_op_in_domain;
pub const jit_op_binary_stdlib = rt_ops.jit_op_binary_stdlib;
pub const jit_op_build = rt_ops.jit_op_build;
pub const jit_op_unary_val = rt_ops.jit_op_unary_val;
pub const jit_op_stack_misc = rt_ops.jit_op_stack_misc;
pub const jit_try_call_memo = rt_ops.jit_try_call_memo;
pub const jit_try_call_memo_primed = rt_ops.jit_try_call_memo_primed;
pub const jit_op_eval_enabled = rt_ops.jit_op_eval_enabled;
pub const jit_op_load_var = rt_ops.jit_op_load_var;
pub const jit_op_pair_loop = rt_ops.jit_op_pair_loop;
pub const jit_op_mk_tuple2 = rt_ops.jit_op_mk_tuple2;
pub const jit_op_except_step = rt_ops.jit_op_except_step;
pub const jit_op_except_unwind = rt_ops.jit_op_except_unwind;
pub const jit_op_ev_mat_at = rt_ops.jit_op_ev_mat_at;
pub const jit_op_ev_write_nonleaf = rt_ops.jit_op_ev_write_nonleaf;

// ---------------------------------------------------------------- Tier B: control-flow helpers

inline fn sync_to_vm(ctx: *JitCtx, st: *VmState) void {
    assert(ctx.sp_ptr >= ctx.stack_base);
    assert(ctx.sp_ptr <= ctx.stack_end);
    ctx.tier_b_used = 1;
    if (ctx.nxt_copied != 0) ctx.nxt_dirty = 1;
    ctx.ev_dirty = 1;
    if (ctx.batch_active != 0) {
        const rc_mut: *RunCtx = @ptrFromInt(ctx.rc_ptr);
        rc_mut.action_id = ctx.action_id;
        if (ctx.rc_orig_ptr != ctx.rc_ptr) {
            const orig_mut: *RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
            orig_mut.action_id = ctx.action_id;
        }
    }
    st.sp = (ctx.sp_ptr - ctx.stack_base) >> 2;
    st.nxt_packed_mask = ctx.nxt_packed_mask;
    st.n_assigned = ctx.n_assigned;
    st.cp = ctx.cp;
    st.lp = ctx.lp;
    st.bp = ctx.bp;
    st.ep = ctx.ep;
    st.tp = ctx.tp;
    st.call0_mask |= ctx.call0_mask;
    const vm_s: *VmExec = @ptrFromInt(ctx.vm_ptr);
    st.call0_primed_mask |= vm_s.jit_call0_primed_mask;
    if (ctx.mat_nxt_armed == 0) st.mat_nxt_mask = 0;
}

fn sync_from_vm(ctx: *JitCtx, vm: *VmExec, rc: *const RunCtx, st: *const VmState) void {
    assert(st.sp <= general_ir.max_vm_stack);
    ctx.sp_ptr = ctx.stack_base + st.sp * @sizeOf(ValueId);
    ctx.locals_ptr = @intFromPtr(&vm.locals[0]) + @as(usize, st.local_base) * @sizeOf(ValueId);
    ctx.local_base = st.local_base;
    ctx.nxt_packed_mask = st.nxt_packed_mask;
    ctx.n_assigned = st.n_assigned;
    ctx.cp = @intCast(st.cp);
    ctx.lp = @intCast(st.lp);
    ctx.bp = @intCast(st.bp);
    ctx.ep = @intCast(st.ep);
    ctx.tp = @intCast(st.tp);
    ctx.call0_mask = st.call0_mask;
    vm.jit_call0_primed_mask = st.call0_primed_mask;
    ctx.primed_depth = st.primed_swap_depth;
    if (rc.model.rec_defs.len > 0) rt_ops.sync_rec0_mru(vm, ctx, rc);
    refresh_perm(ctx, rc.pool);
    if (rc.packed_ctx) |pctx| {
        ctx.cur_ptr = @intFromPtr(pctx.cur_slots.ptr);
        ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
        if (st.primed_swap_depth != 0) {
            ctx.mat_cur_armed = 0;
            ctx.mat_nxt_armed = 0;
        } else {
            vm.sync_mat_cur(pctx, rc.pool);
            ctx.mat_cur_mask = vm.mat_cur_mask;
            ctx.mat_cur_armed = 1;
            ctx.mat_nxt_mask = st.mat_nxt_mask;
            ctx.mat_nxt_armed = @intFromBool(st.mat_nxt_mask != 0);
        }
        if (vm.except_packed) {
            const dst_ptr = if (vm.except_direct)
                @intFromPtr(&vm.nxt_packed[pctx.schema.var_slot_start[vm.except_var]])
            else
                @intFromPtr(&vm.except_buf[0]);
            ctx.except_dst = dst_ptr;
        }
        if (pctx.interner != null) {
            ctx.p2l_ptr = @intFromPtr(pctx.leaves.perm_to_leaf.items.ptr);
            ctx.p2l_len = @intCast(pctx.leaves.perm_to_leaf.items.len);
        }
    } else {
        ctx.cur_ptr = @intFromPtr(rc.cur.ptr);
        ctx.mat_cur_armed = 0;
        ctx.mat_nxt_armed = 0;
    }
}

fn record_outcome(ctx: *JitCtx, out: RunOutcome) usize {
    assert(ctx.outcome_tag == out_none);
    switch (out) {
        .val => |v| {
            ctx.outcome_tag = out_val;
            ctx.outcome_val = v;
        },
        .bool_v => |b| {
            ctx.outcome_tag = out_bool;
            ctx.outcome_val = @intFromBool(b);
        },
        .action_done => ctx.outcome_tag = out_action_done,
        .fallback => ctx.outcome_tag = out_fallback,
        .eval_failed => ctx.outcome_tag = out_eval_failed,
    }
    assert(ctx.outcome_tag != out_none);
    return 0;
}

fn finish_tier_b(
    ctx: *JitCtx,
    vm: *VmExec,
    rc_orig: *const RunCtx,
    rc_in: *const RunCtx,
    st: *VmState,
    jit: *const CodeBuf,
) usize {
    assert(jit.code_ptr != null);
    if (@intFromPtr(rc_in.code.ptr) == jit.code_src_ptr) {
        if (jit.entry_addr(@intCast(st.pc))) |target| {
            sync_from_vm(ctx, vm, rc_in, st);
            return target;
        }
    }
    const rc = ensure_mut_rc(ctx);
    while (@intFromPtr(rc.code.ptr) != jit.code_src_ptr or
        jit.entry_addr(@intCast(st.pc)) == null)
    {
        ctx.steps_rem -= 1;
        if (ctx.steps_rem <= 0) return record_outcome(ctx, .fallback);
        const cur_pc = st.pc;
        const inst = rc.code[cur_pc];
        st.pc = cur_pc + 1;
        const maybe = vm.step_one_interp(rc_orig, rc, inst, cur_pc, st) catch {
            ctx.outcome_tag = out_oom;
            return 0;
        };
        if (maybe) |out| {
            sync_from_vm(ctx, vm, rc, st);
            return record_outcome(ctx, out);
        }
    }
    sync_from_vm(ctx, vm, rc, st);
    return jit.entry_addr(@intCast(st.pc)).?;
}

inline fn finish_tier_b_maybe(
    ctx: *JitCtx,
    vm: *VmExec,
    rc_orig: *const RunCtx,
    rc: *const RunCtx,
    st: *VmState,
    jit: *const CodeBuf,
    maybe: ?RunOutcome,
) usize {
    assert(jit.code_ptr != null);
    assert(ctx.vm_ptr == @intFromPtr(vm));
    if (maybe) |out| {
        sync_from_vm(ctx, vm, rc, st);
        return record_outcome(ctx, out);
    }
    return finish_tier_b(ctx, vm, rc_orig, rc, st, jit);
}

pub fn jit_op_except(ctx: *JitCtx, pc: u32) callconv(.c) usize {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc_orig: *const RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const st = ensure_st(ctx);
    const jit: *const CodeBuf = @ptrFromInt(ctx.jit_ptr);
    assert(pc < rc.code.len);
    ensure_nxt_copied(ctx);
    ctx.except_is_leaf = 0;
    ctx.except_touched = 1;
    sync_to_vm(ctx, st);
    st.pc = pc + 1;
    const inst = rc.code[pc];
    const maybe = vm.exec_except_jit(rc, inst, pc, st) catch {
        ctx.outcome_tag = out_oom;
        return 0;
    };
    const target = finish_tier_b_maybe(ctx, vm, rc_orig, rc, st, jit, maybe);
    if (target != 0 and vm.except_packed and vm.except_leaf_depth == 0) {
        if (rc.packed_ctx) |pctx| {
            if ((inst.op == .except_var_step or inst.op == .except_var_slot) and
                st.pc == pc + 1)
            {
                const nd = vm.except_nodes[inst.c];
                if (nd == general_ir.invalid_u16 or pctx.schema.nodes[nd].kind == .leaf) {
                    ctx.except_is_leaf = 1;
                }
            }
        }
    }
    return target;
}

const TierBKind = enum { action, loop, call_ret };

/// Shared body of the tier-B trampolines: sync JIT state into the VM, run the one instruction in
/// the interpreter, then resume native code (or record the outcome).
inline fn run_tier_b_op(comptime kind: TierBKind, ctx: *JitCtx, pc: u32) usize {
    assert(ctx.vm_ptr != 0);
    assert(ctx.rc_orig_ptr != 0);
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc_orig: *const RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
    const rc = if (kind == .call_ret)
        ensure_mut_rc(ctx)
    else
        @as(*const RunCtx, @ptrFromInt(ctx.rc_ptr));
    const st = ensure_st(ctx);
    const jit: *const CodeBuf = @ptrFromInt(ctx.jit_ptr);
    assert(pc < rc.code.len);
    if (kind != .loop) ensure_nxt_copied(ctx);
    ctx.except_is_leaf = 0;
    sync_to_vm(ctx, st);
    st.pc = pc + 1;
    ctx.steps_rem -= 1;
    if (ctx.steps_rem <= 0) return record_outcome(ctx, .fallback);
    const maybe = (switch (kind) {
        .action => vm.exec_action_jit(rc, rc.code[pc], pc, st),
        .loop => vm.exec_loop_jit(rc, rc.code[pc], pc, st),
        .call_ret => vm.exec_call_ret_jit(rc_orig, rc, rc.code[pc], pc, st),
    }) catch {
        ctx.outcome_tag = out_oom;
        return 0;
    };
    return finish_tier_b_maybe(ctx, vm, rc_orig, rc, st, jit, maybe);
}

pub fn jit_op_action(ctx: *JitCtx, pc: u32) callconv(.c) usize {
    assert(ctx.vm_ptr != 0);
    assert(ctx.jit_ptr != 0);
    return run_tier_b_op(.action, ctx, pc);
}

pub fn jit_op_loop(ctx: *JitCtx, pc: u32) callconv(.c) usize {
    assert(ctx.vm_ptr != 0);
    assert(ctx.jit_ptr != 0);
    return run_tier_b_op(.loop, ctx, pc);
}

pub fn jit_op_call_ret(ctx: *JitCtx, pc: u32) callconv(.c) usize {
    assert(ctx.vm_ptr != 0);
    assert(ctx.jit_ptr != 0);
    return run_tier_b_op(.call_ret, ctx, pc);
}

pub fn jit_backtrack(ctx: *JitCtx, pc: u32) callconv(.c) usize {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc_orig: *const RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const st = ensure_st(ctx);
    const jit: *const CodeBuf = @ptrFromInt(ctx.jit_ptr);
    assert(pc < rc.spans.len);
    ensure_nxt_copied(ctx);
    if (vm.except_packed and vm.except_direct) {
        if (rc.packed_ctx) |pctx| {
            if (ctx.ev_dirty != 0) {
                const vi = vm.except_var;
                const st_idx = pctx.schema.var_slot_start[vi];
                const cnt = pctx.schema.var_slot_count[vi];
                @memcpy(vm.nxt_packed[st_idx..][0..cnt], pctx.cur_slots[st_idx..][0..cnt]);
            }
        }
        vm.except_packed = false;
        vm.except_direct = false;
        ctx.except_touched = 0;
        ctx.ev_dirty = 0;
    }
    sync_to_vm(ctx, st);
    ctx.steps_rem -= 1;
    if (ctx.steps_rem <= 0) return record_outcome(ctx, .fallback);
    const maybe = vm.backtrack_pub(rc, rc.spans[pc], st) catch {
        ctx.outcome_tag = out_oom;
        return 0;
    };
    return finish_tier_b_maybe(ctx, vm, rc_orig, rc, st, jit, maybe);
}
