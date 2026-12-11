//! Runtime execution context and direct specialized C-ABI helpers for the native x86_64 JIT.
//! Uses a persistent `JitCtx` on `VmExec`, passes `*const RunCtx` by pointer, lazily initializes
//! `VmState` / `nxt_packed`, and separates zero-sync Tier A helpers from Tier B control helpers.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const packed_row = @import("packed_row.zig");
const general_ir = @import("general_ir.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const Inst = general_ir.Inst;
const Op = general_ir.Op;
const VmExec = general_ir.VmExec;
const RunCtx = VmExec.RunCtx;
const VmState = VmExec.VmState;
const RunOutcome = general_ir.RunOutcome;
const StepStatus = VmExec.StepStatus;

pub const supported: bool = (builtin.cpu.arch == .x86_64 and builtin.os.tag == .linux) or
    (builtin.cpu.arch == .aarch64 and (builtin.os.tag == .macos or builtin.os.tag == .linux));
pub const page_size: usize = std.heap.page_size_min;
pub const invalid_pc: u32 = general_ir.invalid_pc;
pub const small_int_base: u32 = 9;
const none: ValueId = value.none;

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
const err_hi: u64 = @as(u64, 1) << 32;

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
    st_inited: u32 = 0,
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
};

pub const CodeBuf = struct {
    code_ptr: ?[*]align(page_size) u8 = null,
    code_len: usize = 0,
    pc_to_off: []u32 = &.{},
    bs_descs: []JitBitsetDesc = &.{},
    code_src_ptr: usize = 0,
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
    assert(@intFromPtr(vm) != 0);
    ctx.stack_base = sbase;
    ctx.stack_end = sbase + general_ir.max_vm_stack * @sizeOf(ValueId);
    ctx.nxt_packed = @intFromPtr(&vm.nxt_packed[0]);
    ctx.nxt_buf = @intFromPtr(&vm.nxt_buf[0]);
    ctx.trail_ptr = @intFromPtr(&vm.trail[0]);
    ctx.loops_ptr = @intFromPtr(&vm.loops[0]);
    ctx.all_locals_ptr = @intFromPtr(&vm.locals[0]);
    ctx.vm_ptr = @intFromPtr(vm);
    ctx.st_ptr = @intFromPtr(&vm.jit_st);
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

pub inline fn exec_run(
    vm: *VmExec,
    rc: *const RunCtx,
    entry: u32,
    jit: *const CodeBuf,
    target_addr: usize,
) error{OutOfMemory}!RunOutcome {
    assert(entry < rc.code.len);
    const ctx = &vm.jit_ctx;
    if (ctx.vm_ptr == 0) init_static_ctx(vm, ctx);
    vm.err_node = intern.invalid_id;
    const perm_ar = rc.pool.shared_perm orelse &rc.pool.arenas[0];
    ctx.perm_entries = @intFromPtr(perm_ar.entries.items.ptr);
    ctx.perm_ids = @intFromPtr(perm_ar.ids.items.ptr);
    ctx.scratch_entries = @intFromPtr(rc.pool.arenas[1].entries.items.ptr);
    ctx.scratch_ids = @intFromPtr(rc.pool.arenas[1].ids.items.ptr);
    if (rc.pool.shared_curr) |ca| {
        ctx.curr_entries = @intFromPtr(ca.entries.items.ptr);
        ctx.curr_ids = @intFromPtr(ca.ids.items.ptr);
        ctx.curr_len = rc.pool.curr_entries;
    } else {
        ctx.curr_len = 0;
    }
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
    const jit_addr = @intFromPtr(jit);
    if (ctx.jit_ptr != jit_addr) {
        ctx.jit_ptr = jit_addr;
        ctx.code_base = @intFromPtr(jit.code_ptr.?);
        ctx.pc_to_off_ptr = @intFromPtr(jit.pc_to_off.ptr);
        ctx.bs_descs_ptr = if (jit.bs_descs.len > 0) @intFromPtr(jit.bs_descs.ptr) else 0;
    }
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
    const tramp: TrampolineFn = @ptrCast(jit.code_ptr.?);
    tramp(ctx, target_addr);
    if (ctx.tier_b_used != 0 or ctx.except_touched != 0 or
        (rc.packed_ctx == null and ctx.n_assigned != 0))
    {
        vm.cleanup_run(rc.*, orig_cur_slots, ctx.n_assigned);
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
    assert(entry < rc.code.len and rc.packed_ctx != null);
    assert(target_addr != 0 and rc.acts == null);
    const ctx = &vm.jit_ctx;
    if (ctx.vm_ptr == 0) init_static_ctx(vm, ctx);
    vm.err_node = intern.invalid_id;
    const pool = rc.pool;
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
    const jit_addr = @intFromPtr(jit);
    if (ctx.jit_ptr != jit_addr) {
        ctx.jit_ptr = jit_addr;
        ctx.code_base = @intFromPtr(jit.code_ptr.?);
        ctx.pc_to_off_ptr = @intFromPtr(jit.pc_to_off.ptr);
        ctx.bs_descs_ptr = if (jit.bs_descs.len > 0) @intFromPtr(jit.bs_descs.ptr) else 0;
    }
    const tramp: TrampolineFn = @ptrCast(jit.code_ptr.?);
    tramp(ctx, target_addr);
    if (ctx.tier_b_used != 0) {
        vm.cleanup_run(rc.*, pctx.cur_slots, ctx.n_assigned);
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
    assert(pctx.schema.active and jit.code_ptr != null);
    assert(n_vars <= general_ir.max_mask_vars);
    const ctx = &vm.jit_ctx;
    if (ctx.vm_ptr == 0) init_static_ctx(vm, ctx);
    const use_code = pctx.code orelse model.code;
    const use_spans = pctx.spans orelse model.spans;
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
    const jit_addr = @intFromPtr(jit);
    if (ctx.jit_ptr != jit_addr) {
        ctx.jit_ptr = jit_addr;
        ctx.code_base = @intFromPtr(jit.code_ptr.?);
        ctx.pc_to_off_ptr = @intFromPtr(jit.pc_to_off.ptr);
        ctx.bs_descs_ptr = if (jit.bs_descs.len > 0) @intFromPtr(jit.bs_descs.ptr) else 0;
    }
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
    assert(entry < batch.rc.code.len and target_addr != 0);
    assert(ctx.vm_ptr == @intFromPtr(vm));
    vm.err_node = intern.invalid_id;
    batch.rc.action_id = action_id;
    const pool = batch.rc.pool;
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
    vm.jit_call0_primed_mask = 0;
    ctx.nxt_copied = 0;
    ctx.nxt_dirty = 0;
    ctx.ev_dirty = 0;
    ctx.stutter_count = 0;
    ctx.batch_active = 0;
    ctx.action_id = action_id;
    ctx.entry_pc = entry;
    ctx.steps_rem = @intCast(general_ir.max_vm_steps);
    const rc_addr = @intFromPtr(&batch.rc);
    ctx.rc_orig_ptr = rc_addr;
    ctx.rc_ptr = rc_addr;
    batch.tramp(ctx, target_addr);
    if (ctx.tier_b_used != 0 or ctx.except_touched != 0) {
        vm.cleanup_run(batch.rc, batch.orig_cur_slots, ctx.n_assigned);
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

inline fn reset_batch_action_ctx(batch: *PackedActionBatch, ctx: *JitCtx) void {
    const pool = batch.rc.pool;
    assert(ctx.vm_ptr == @intFromPtr(batch.vm));
    assert(ctx.batch_active != 0);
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
}

pub fn exec_prepared_batch_step(
    batch: *PackedActionBatch,
    entries: []const u32,
    mask: *u64,
    stutter_out: *u32,
) error{OutOfMemory}!BatchStepResult {
    const vm = batch.vm;
    const ctx = &vm.jit_ctx;
    assert(batch.jit.batch_tramp_off != invalid_pc and batch.jit.code_ptr != null);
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
    while (ctx.batch_mask != 0) {
        reset_batch_action_ctx(batch, ctx);
        btramp(ctx);
        const tag = ctx.outcome_tag;
        if (tag == out_batch_all_done) break;
        if (tag == out_batch_step or tag == out_action_done) {
            vm.cleanup_run(batch.rc, batch.orig_cur_slots, ctx.n_assigned);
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
            vm.cleanup_run(batch.rc, batch.orig_cur_slots, ctx.n_assigned);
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
    assert(ctx.outcome_tag >= out_val and ctx.outcome_tag <= out_oom);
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

inline fn refresh_perm(ctx: *JitCtx, pool: *const ValuePool) void {
    if (pool.shared_perm == null) {
        ctx.perm_entries = @intFromPtr(pool.arenas[0].entries.items.ptr);
        ctx.perm_ids = @intFromPtr(pool.arenas[0].ids.items.ptr);
    }
    ctx.scratch_entries = @intFromPtr(pool.arenas[1].entries.items.ptr);
    ctx.scratch_ids = @intFromPtr(pool.arenas[1].ids.items.ptr);
}

inline fn ensure_nxt_copied(ctx: *JitCtx) void {
    if (ctx.nxt_copied == 0) {
        assert(ctx.stride > 0 and ctx.vm_ptr != 0);
        const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
        const cur: [*]const packed_row.LeafId = @ptrFromInt(ctx.cur_ptr);
        @memcpy(vm.nxt_packed[0..ctx.stride], cur[0..ctx.stride]);
        ctx.nxt_copied = 1;
    }
}

inline fn ensure_st(ctx: *JitCtx) *VmState {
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
        assert(ctx.vm_ptr != 0 and ctx.rc_orig_ptr != 0);
        const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
        const orig: *const RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
        vm.jit_rc = orig.*;
        ctx.rc_ptr = @intFromPtr(&vm.jit_rc);
    }
    return @ptrFromInt(ctx.rc_ptr);
}

inline fn fail_u64(ctx: *JitCtx, err: value.Error) u64 {
    assert(err == error.OutOfMemory or err == error.EvalFailed);
    ctx.outcome_tag = if (err == error.OutOfMemory) out_oom else out_eval_failed;
    return err_hi;
}

inline fn fail_pack_u64(
    ctx: *JitCtx,
    pctx: *general_ir.PackedExecCtx,
    vi: u16,
    err: packed_row.PackError,
) u64 {
    assert(pctx.schema.active);
    assert(vi < pctx.schema.n_vars);
    switch (err) {
        error.OutOfMemory => ctx.outcome_tag = out_oom,
        error.EvalFailed => ctx.outcome_tag = out_eval_failed,
        error.ShapeMismatch => {
            pctx.shape_mismatch = true;
            pctx.mismatch_var_mask |= (@as(u64, 1) << @intCast(vi));
            ctx.outcome_tag = out_fallback;
        },
        error.LeafTableFull => {
            pctx.shape_mismatch = true;
            ctx.outcome_tag = out_fallback;
        },
    }
    return err_hi;
}

inline fn status_to_u32(ctx: *JitCtx, st: StepStatus) u32 {
    if (st == .ok) return 0;
    assert(st == .eval_failed or st == .fallback);
    ctx.outcome_tag = if (st == .eval_failed) out_eval_failed else out_fallback;
    return 1;
}

// ---------------------------------------------------------------- Tier A: direct value helpers

pub fn jit_val_of_leaf(ctx: *JitCtx, lid: u32) callconv(.c) u32 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const pctx = rc.packed_ctx.?;
    assert(lid != packed_row.leaf_none);
    return packed_row.WorkerLeafBuf.val_of(pctx.leaves, pctx.wbuf, lid);
}

pub fn jit_intern_leaf(ctx: *JitCtx, val: u32, vi: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const pctx = rc.packed_ctx.?;
    assert(val != none);
    const lid = pctx.interner.?.intern_leaf(rc.pool, val) catch |err| {
        return fail_pack_u64(ctx, pctx, @intCast(vi), err);
    };
    refresh_perm(ctx, rc.pool);
    ctx.p2l_ptr = @intFromPtr(pctx.leaves.perm_to_leaf.items.ptr);
    ctx.p2l_len = @intCast(pctx.leaves.perm_to_leaf.items.len);
    ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
    return lid;
}

pub fn jit_op_eq_slow(ctx: *JitCtx, a: u32, b: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(a != none and b != none);
    const pool = rc.pool;
    const eq = pool.value_eq(a, b) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, pool);
    return @intFromBool(eq);
}

pub fn jit_op_arith_slow(ctx: *JitCtx, op_u32: u32, a: u32, b: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(a != none and b != none);
    const op: Op = @enumFromInt(op_u32);
    const fn_id: stdlib.Fn = switch (op) {
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
        .add => .plus,
        .sub => .minus,
        .mul => .times,
        .div_floor => .div_floor,
        .mod_op => .mod_op,
        .pow_op => .pow_op,
        .dot_dot => .dot_dot,
        else => unreachable,
    };
    const r = stdlib.arith(rc.pool, fn_id, a, b) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, rc.pool);
    return r;
}

pub fn jit_op_neg_slow(ctx: *JitCtx, v: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(v != none);
    const r = stdlib.negate(rc.pool, v) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, rc.pool);
    return r;
}

pub fn jit_op_field_access(ctx: *JitCtx, rec: u32, fi: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(rec != none);
    const pool = rc.pool;
    const fname = rc.model.field_names[fi];
    if (pool.record_field_fast(rec, fname)) |v| return v;
    if (pool.tag(rec) == .lazy_fcn) {
        ctx.outcome_tag = out_fallback;
        return err_hi;
    }
    const key = pool.mk_str(fname) catch |err| return fail_u64(ctx, err);
    const r = pool.fcn_apply(rec, key) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, pool);
    return r;
}

pub fn jit_op_fcn_apply1(ctx: *JitCtx, f: u32, arg: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(f != none and arg != none);
    const pool = rc.pool;
    if (pool.fcn_apply_fast(f, arg)) |v| return v;
    if (pool.tag(f) == .lazy_fcn) {
        ctx.outcome_tag = out_fallback;
        return err_hi;
    }
    const r = pool.fcn_apply(f, arg) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, pool);
    return r;
}

pub fn jit_op_fcn_apply2(ctx: *JitCtx, f: u32, k1: u32, k2: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(f != none and k1 != none);
    const pool = rc.pool;
    if (pool.fcn_apply_pair_fast(f, k1, k2)) |v| return v;
    if (pool.tag(f) == .lazy_fcn) {
        ctx.outcome_tag = out_fallback;
        return err_hi;
    }
    const tup = pool.mk_tuple(&.{ k1, k2 }) catch |err| return fail_u64(ctx, err);
    const r = pool.fcn_apply(f, tup) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, pool);
    return r;
}

pub fn jit_op_membership(ctx: *JitCtx, want_in_u32: u32, x: u32, s: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(x != none and s != none);
    const pool = rc.pool;
    const want_in = want_in_u32 != 0;
    const es = pool.get(s);
    switch (es.tag) {
        .set_enum => if (es.b == 0 and es.deep) {
            if (pool.get(x).deep) {
                const has = pool.bsearch_set_enum_deep(s, es.n, x) catch |err|
                    return fail_u64(ctx, err);
                return @intFromBool(has == want_in);
            }
        },
        .interval => {
            const ev = pool.get(x);
            if (ev.tag == .int_v) {
                const yes = ev.i >= es.i and ev.i <= pool.interval_hi(s);
                return @intFromBool(yes == want_in);
            }
        },
        .inf_nat => {
            const ev = pool.get(x);
            if (ev.tag == .int_v) return @intFromBool((ev.i >= 0) == want_in);
        },
        .inf_int, .inf_real => {
            if (pool.get(x).tag == .int_v) return @intFromBool(want_in);
        },
        .inf_string => {
            if (pool.get(x).tag == .str_v) return @intFromBool(want_in);
        },
        .lazy_fcn => {
            ctx.outcome_tag = out_fallback;
            return err_hi;
        },
        else => {},
    }
    if (VmExec.try_inline_contains(pool, s, x)) |yes| return @intFromBool(yes == want_in);
    const fast = pool.try_fast_contains(s, x) catch |err| return fail_u64(ctx, err);
    if (fast) |yes| {
        refresh_perm(ctx, pool);
        return @intFromBool(yes == want_in);
    }
    const base = pool.mem_begin(s, x) catch |err| return fail_u64(ctx, err);
    const step = pool.mem_step(base, null) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, pool);
    return switch (step) {
        .done => |yes| @intFromBool(yes == want_in),
        .filter => blk: {
            value.truncate_list(&pool.mem_stack, base);
            ctx.outcome_tag = out_fallback;
            break :blk err_hi;
        },
    };
}

pub fn jit_op_pair_in_set(
    ctx: *JitCtx,
    want_in_u32: u32,
    a: u32,
    b: u32,
    s: u32,
) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(a != none and b != none and s != none);
    const pool = rc.pool;
    const want_in = want_in_u32 != 0;
    const fast = pool.pair_contains_fast(s, a, b) catch |err| return fail_u64(ctx, err);
    if (fast) |yes| {
        refresh_perm(ctx, pool);
        return @intFromBool(yes == want_in);
    }
    const tup = pool.mk_tuple(&.{ a, b }) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, pool);
    return jit_op_membership(ctx, want_in_u32, tup, s);
}

pub fn jit_op_in_domain(ctx: *JitCtx, want_in_u32: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp >= 2);
    const res = vm.exec_in_domain_jit(want_in_u32 != 0, rc.pool, &sp) catch {
        ctx.outcome_tag = out_oom;
        return 1;
    };
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    refresh_perm(ctx, rc.pool);
    return status_to_u32(ctx, res);
}

pub fn jit_op_binary_stdlib(ctx: *JitCtx, op_u32: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp >= 2 and rc.pool.empty_set != none);
    const op: general_ir.Op = @enumFromInt(op_u32 & 0xFF);
    const flags: u8 = @truncate(op_u32 >> 8);
    if ((op == .set_cup or op == .set_diff) and flags <= 1) {
        const a = vm.stack[sp - 2];
        const b = vm.stack[sp - 1];
        if (!ValuePool.is_scratch(a) and !ValuePool.is_scratch(b)) {
            if (rc.packed_ctx) |pctx| {
                if (pctx.op_cache) |oc| {
                    const cop: u8 = if (flags == 1)
                        (if (op == .set_cup)
                            packed_row.WorkerOpCache.op_cup_elem
                        else
                            packed_row.WorkerOpCache.op_diff_elem)
                    else
                        (if (op == .set_cup)
                            packed_row.WorkerOpCache.op_cup
                        else
                            packed_row.WorkerOpCache.op_diff);
                    if (oc.get(cop, a, b)) |hit| {
                        vm.stack[sp - 2] = hit;
                        ctx.sp_ptr = ctx.stack_base + (sp - 1) * @sizeOf(ValueId);
                        return 0;
                    }
                }
            }
        }
    }
    const st = vm.exec_binary_stdlib_jit(op, flags, rc, rc.pool, &sp) catch {
        ctx.outcome_tag = out_oom;
        return 1;
    };
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    refresh_perm(ctx, rc.pool);
    return status_to_u32(ctx, st);
}

pub fn jit_op_advance_bitset(ctx: *JitCtx) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(ctx.lp > 0);
    const lf = &vm.loops[ctx.lp - 1];
    return switch (vm.advance_loop_bitset_pub(rc.pool, rc.packed_ctx.?, lf)) {
        .more => 1,
        .done => 0,
        .eval_failed => blk: {
            ctx.outcome_tag = out_eval_failed;
            break :blk 2;
        },
    };
}

pub fn jit_op_build(ctx: *JitCtx, inst_bits: u64) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const pool = rc.pool;
    const inst: Inst = @bitCast(inst_bits);
    const sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(ctx.bp <= general_ir.max_vm_loops and sp <= general_ir.max_vm_stack);
    return switch (inst.op) {
        .build_begin => blk: {
            if (ctx.bp >= general_ir.max_vm_loops) {
                ctx.outcome_tag = out_fallback;
                break :blk 1;
            }
            ctx.tier_b_used = 1;
            vm.builds[ctx.bp] = .{
                .kind = inst.flags,
                .buf_base = vm.build_buf.items.len,
                .keys_base = vm.build_keys.items.len,
            };
            ctx.bp += 1;
            break :blk 0;
        },
        .build_push_filter, .build_push_val, .build_push_kv => jit_op_build_push(
            ctx,
            vm,
            pool,
            inst,
            sp,
        ),
        .build_end => jit_op_build_end(ctx, vm, pool, sp),
        else => blk: {
            ctx.outcome_tag = out_fallback;
            break :blk 1;
        },
    };
}

fn jit_op_build_push(
    ctx: *JitCtx,
    vm: *VmExec,
    pool: *ValuePool,
    inst: Inst,
    sp_in: usize,
) u32 {
    assert(sp_in >= 1 and ctx.bp > 0);
    const bgpa = vm.build_gpa orelse pool.gpa;
    vm.build_gpa = bgpa;
    switch (inst.op) {
        .build_push_filter => {
            const sp = sp_in - 1;
            ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
            const bv = vm.stack[sp];
            if (bv > 1) {
                if (pool.tag(bv) != .bool_v) {
                    ctx.outcome_tag = out_eval_failed;
                    return 1;
                }
                if (!pool.bool_of(bv)) return 0;
            } else if (bv == 0) return 0;
            vm.build_buf.append(bgpa, vm.locals[ctx.local_base + inst.a]) catch {
                ctx.outcome_tag = out_oom;
                return 1;
            };
        },
        .build_push_val => {
            const sp = sp_in - 1;
            ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
            vm.build_buf.append(bgpa, vm.stack[sp]) catch {
                ctx.outcome_tag = out_oom;
                return 1;
            };
        },
        .build_push_kv => {
            assert(sp_in >= 2);
            const sp = sp_in - 2;
            ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
            vm.build_keys.append(bgpa, vm.stack[sp]) catch {
                ctx.outcome_tag = out_oom;
                return 1;
            };
            vm.build_buf.append(bgpa, vm.stack[sp + 1]) catch {
                ctx.outcome_tag = out_oom;
                return 1;
            };
        },
        else => unreachable,
    }
    return 0;
}

fn jit_op_build_end(ctx: *JitCtx, vm: *VmExec, pool: *ValuePool, sp: usize) u32 {
    assert(ctx.bp > 0 and sp <= general_ir.max_vm_stack);
    ctx.bp -= 1;
    const bf = vm.builds[ctx.bp];
    const vals = vm.build_buf.items[bf.buf_base..];
    const keys = vm.build_keys.items[bf.keys_base..];
    const res = switch (bf.kind) {
        0 => if (vals.len == 0) pool.empty_set else pool.mk_set_sorted(.scratch, vals),
        1 => if (vals.len == 0) pool.empty_set else pool.mk_set(vals),
        2 => pool.mk_fcn_sorted(.scratch, keys, vals),
        3 => pool.mk_tuple(vals),
        else => unreachable,
    } catch |err| {
        ctx.outcome_tag = if (err == error.OutOfMemory) out_oom else out_eval_failed;
        return 1;
    };
    value.truncate_list(&vm.build_buf, bf.buf_base);
    value.truncate_list(&vm.build_keys, bf.keys_base);
    if (sp >= general_ir.max_vm_stack) {
        ctx.outcome_tag = out_fallback;
        return 1;
    }
    vm.stack[sp] = res;
    ctx.sp_ptr = ctx.stack_base + (sp + 1) * @sizeOf(ValueId);
    refresh_perm(ctx, pool);
    return 0;
}

pub fn jit_op_unary_val(ctx: *JitCtx, op_u32: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp >= 1);
    const st = vm.exec_unary_val_jit(@enumFromInt(op_u32), rc.pool, &sp) catch {
        ctx.outcome_tag = out_oom;
        return 1;
    };
    refresh_perm(ctx, rc.pool);
    return status_to_u32(ctx, st);
}

pub fn jit_op_stack_misc(ctx: *JitCtx, inst_bits: u64) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const inst: Inst = @bitCast(inst_bits);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp <= general_ir.max_vm_stack);
    const st = vm.exec_stack_misc_jit(rc, inst, &sp) catch {
        ctx.outcome_tag = out_oom;
        return 1;
    };
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    refresh_perm(ctx, rc.pool);
    return status_to_u32(ctx, st);
}

pub fn jit_try_call_memo(ctx: *JitCtx, def_id: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp <= general_ir.max_vm_stack and def_id < rc.model.rec_defs.len);
    if (vm.skip_top_rec_memo) {
        if (ctx.st_inited == 0) return 1;
        const st: *const general_ir.VmExec.VmState = @ptrFromInt(ctx.st_ptr);
        if (st.call_depth == 0) return 1;
    }
    const hit = (vm.try_rec_memo_hit_jit(rc, @intCast(def_id), &sp) catch {
        ctx.outcome_tag = out_oom;
        return 2;
    }) orelse return 1;
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    if (rc.model.rec_defs[def_id].arity == 0 and def_id < 64 and ctx.primed_depth == 0) {
        vm.call0_vals[def_id] = hit;
        ctx.call0_mask |= (@as(u64, 1) << @intCast(def_id));
    }
    refresh_perm(ctx, rc.pool);
    return 0;
}

pub fn jit_try_call_memo_primed(ctx: *JitCtx, def_id: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp <= general_ir.max_vm_stack and def_id < rc.model.rec_defs.len);
    if (ctx.primed_depth != 0) return 1;
    const hit = (vm.try_rec_memo_hit_jit_primed(rc, @intCast(def_id), &sp) catch {
        ctx.outcome_tag = out_oom;
        return 2;
    }) orelse return 1;
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    if (rc.model.rec_defs[def_id].arity == 0 and def_id < 64 and
        rc.acts == null and !rc.enabled_plain and rc.enabled_vars == null)
    {
        vm.call0_primed_vals[def_id] = hit;
        vm.jit_call0_primed_mask |= (@as(u64, 1) << @intCast(def_id));
    }
    refresh_perm(ctx, rc.pool);
    return 0;
}

pub fn jit_op_eval_enabled(ctx: *JitCtx, inst_bits: u64, abs_pc: u32) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const inst: Inst = @bitCast(inst_bits);
    var sp: usize = (ctx.sp_ptr - ctx.stack_base) >> 2;
    assert(sp <= general_ir.max_vm_stack and abs_pc < rc.spans.len);
    const st = vm.exec_eval_enabled_jit(rc, inst, abs_pc, &sp) catch {
        ctx.outcome_tag = out_oom;
        return 1;
    };
    ctx.sp_ptr = ctx.stack_base + sp * @sizeOf(ValueId);
    refresh_perm(ctx, rc.pool);
    if (rc.packed_ctx) |pctx| {
        ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
        if (pctx.interner != null) {
            ctx.p2l_ptr = @intFromPtr(pctx.leaves.perm_to_leaf.items.ptr);
            ctx.p2l_len = @intCast(pctx.leaves.perm_to_leaf.items.len);
        }
    }
    return status_to_u32(ctx, st);
}

pub fn jit_op_load_var(ctx: *JitCtx, inst_bits: u64) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const inst: Inst = @bitCast(inst_bits);
    if (ctx.nxt_copied == 0 and
        (inst.op == .load_nxt_var or inst.op == .eq_cur_nxt_var or
            inst.op == .eq_nxt_var_except1 or inst.flags != 0))
    {
        ensure_nxt_copied(ctx);
    }
    const st = ensure_st(ctx);
    st.sp = (ctx.sp_ptr - ctx.stack_base) >> 2;
    st.nxt_packed_mask = ctx.nxt_packed_mask;
    assert(st.sp <= general_ir.max_vm_stack);
    const res = vm.exec_var_load_jit(rc, inst, st) catch {
        ctx.outcome_tag = out_oom;
        return 1;
    };
    ctx.sp_ptr = ctx.stack_base + st.sp * @sizeOf(ValueId);
    refresh_perm(ctx, rc.pool);
    return status_to_u32(ctx, res);
}

// ---------------------------------------------------------------- Tier B: control-flow helpers

fn sync_to_vm(ctx: *JitCtx, st: *VmState) void {
    assert(ctx.sp_ptr >= ctx.stack_base and ctx.sp_ptr <= ctx.stack_end);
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
    refresh_perm(ctx, rc.pool);
    if (rc.packed_ctx) |pctx| {
        ctx.cur_ptr = @intFromPtr(pctx.cur_slots.ptr);
        ctx.global_leaf_vals = @intFromPtr(pctx.leaves.val_ids.items.ptr);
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
    if (maybe) |out| {
        sync_from_vm(ctx, vm, rc, st);
        return record_outcome(ctx, out);
    }
    const target = finish_tier_b(ctx, vm, rc_orig, rc, st, jit);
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

pub fn jit_op_action(ctx: *JitCtx, pc: u32) callconv(.c) usize {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc_orig: *const RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const st = ensure_st(ctx);
    const jit: *const CodeBuf = @ptrFromInt(ctx.jit_ptr);
    assert(pc < rc.code.len);
    ensure_nxt_copied(ctx);
    ctx.except_is_leaf = 0;
    sync_to_vm(ctx, st);
    st.pc = pc + 1;
    ctx.steps_rem -= 1;
    if (ctx.steps_rem <= 0) return record_outcome(ctx, .fallback);
    const maybe = vm.exec_action_jit(rc, rc.code[pc], pc, st) catch {
        ctx.outcome_tag = out_oom;
        return 0;
    };
    if (maybe) |out| {
        sync_from_vm(ctx, vm, rc, st);
        return record_outcome(ctx, out);
    }
    return finish_tier_b(ctx, vm, rc_orig, rc, st, jit);
}

pub fn jit_op_loop(ctx: *JitCtx, pc: u32) callconv(.c) usize {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc_orig: *const RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const st = ensure_st(ctx);
    const jit: *const CodeBuf = @ptrFromInt(ctx.jit_ptr);
    assert(pc < rc.code.len);
    ctx.except_is_leaf = 0;
    sync_to_vm(ctx, st);
    st.pc = pc + 1;
    ctx.steps_rem -= 1;
    if (ctx.steps_rem <= 0) return record_outcome(ctx, .fallback);
    const maybe = vm.exec_loop_jit(rc, rc.code[pc], pc, st) catch {
        ctx.outcome_tag = out_oom;
        return 0;
    };
    if (maybe) |out| {
        sync_from_vm(ctx, vm, rc, st);
        return record_outcome(ctx, out);
    }
    return finish_tier_b(ctx, vm, rc_orig, rc, st, jit);
}

pub fn jit_op_call_ret(ctx: *JitCtx, pc: u32) callconv(.c) usize {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc_orig: *const RunCtx = @ptrFromInt(ctx.rc_orig_ptr);
    const rc = ensure_mut_rc(ctx);
    const st = ensure_st(ctx);
    const jit: *const CodeBuf = @ptrFromInt(ctx.jit_ptr);
    assert(pc < rc.code.len);
    ensure_nxt_copied(ctx);
    ctx.except_is_leaf = 0;
    sync_to_vm(ctx, st);
    st.pc = pc + 1;
    ctx.steps_rem -= 1;
    if (ctx.steps_rem <= 0) return record_outcome(ctx, .fallback);
    const maybe = vm.exec_call_ret_jit(rc_orig, rc, rc.code[pc], pc, st) catch {
        ctx.outcome_tag = out_oom;
        return 0;
    };
    if (maybe) |out| {
        sync_from_vm(ctx, vm, rc, st);
        return record_outcome(ctx, out);
    }
    return finish_tier_b(ctx, vm, rc_orig, rc, st, jit);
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
    const maybe = vm.backtrack_pub(rc.*, rc.spans[pc], st) catch {
        ctx.outcome_tag = out_oom;
        return 0;
    };
    if (maybe) |out| {
        sync_from_vm(ctx, vm, rc, st);
        return record_outcome(ctx, out);
    }
    return finish_tier_b(ctx, vm, rc_orig, rc, st, jit);
}

/// Zero-sync Tier A helper for `.pair_quant_init` and `.pair_iter_push`.
/// Returns 0 = started, 1 = empty, 2 = error/fallback (`ctx.outcome_tag` populated).
pub fn jit_op_pair_loop(
    ctx: *JitCtx,
    edges: u32,
    key: u32,
    slot_flags: u32,
) callconv(.c) u32 {
    const vm: *VmExec = @ptrFromInt(ctx.vm_ptr);
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    const pool = rc.pool;
    assert(edges != none and key != none);
    assert(ctx.lp <= general_ir.max_vm_loops);
    var lp: usize = ctx.lp;
    const slot_a: u16 = @intCast(slot_flags & 0xFFFF);
    const is_forall = (slot_flags >> 16) != 0;
    const slot: u16 = @intCast(ctx.local_base + slot_a);
    const res = vm.start_pair_loop_pub(pool, edges, key, slot, is_forall, &lp) catch {
        ctx.outcome_tag = out_oom;
        return 2;
    };
    ctx.lp = @intCast(lp);
    refresh_perm(ctx, pool);
    return switch (res) {
        .started => 0,
        .empty => 1,
        .fallback => blk: {
            ctx.outcome_tag = out_fallback;
            break :blk 2;
        },
        .eval_failed => blk: {
            ctx.outcome_tag = out_eval_failed;
            break :blk 2;
        },
    };
}

/// Fast Tier A helper for `.mk_tuple` of arity 2 (`<<a, b>>`).
pub fn jit_op_mk_tuple2(ctx: *JitCtx, a: u32, b: u32) callconv(.c) u64 {
    const rc: *const RunCtx = @ptrFromInt(ctx.rc_ptr);
    assert(a != none);
    assert(b != none);
    const id = rc.pool.mk_tuple2_scratch(a, b) catch |err| return fail_u64(ctx, err);
    refresh_perm(ctx, rc.pool);
    return id;
}
