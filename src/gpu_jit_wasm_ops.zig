//! Tape analysis, structured control-flow lowering (forward DAG blocks & loops), and core
//! stack/logic/arith/set/mask/ctrl ops for `gpu_jit_wasm.zig`.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const rt_mask = @import("gpu_jit_rt_mask.zig");
const wasm = @import("wasm_asm.zig");
const wjit = @import("gpu_jit_wasm.zig");
const wrules = @import("gpu_jit_wasm_rules.zig");
const wwrites = @import("gpu_jit_wasm_writes.zig");

const CompileErr = wjit.CompileErr;
const FuncBuilder = wasm.FuncBuilder;
const GpuOp = gpu_ir.GpuOp;
const TapeState = wjit.TapeState;
const WasmCtx = wjit.WasmCtx;
const LoopFL = wjit.LoopFrameLocals;
const max_stack = common.max_stack;
const max_nest_depth: u32 = 500;

fn bail_code(t: *const TapeState) i32 {
    return if (t.is_action) aot.status_bail else 1;
}
pub fn emit_bail_ret(fb: *FuncBuilder, t: *const TapeState) !void {
    try fb.i32_const(bail_code(t));
    try fb.ret();
}
pub fn emit_as_int_bail(fb: *FuncBuilder, t: *const TapeState, v: u32) !void {
    try fb.get_op(v, wasm.op_i64_extend32_s);
    try fb.get_op(v, wasm.op_i64_ne);
    try fb.if_ret(bail_code(t));
}
pub fn emit_as_bool_bail(fb: *FuncBuilder, t: *const TapeState, v: u32) !void {
    try fb.get_const_op(v, 1, wasm.op_i64_gt_u);
    try fb.if_ret(bail_code(t));
}

pub fn compile_pred(wc: *WasmCtx, range: ir.Range) CompileErr!u32 {
    assert(range.len > 0);
    const ops = common.slice_ops(wc.prog, range) orelse return error.Unsupported;
    var t = try init_tape(wc, ops, false, 0, 0, gpu_ir.all_invariants);
    defer deinit_tape(wc, &t);
    try analyze_tape(wc, &t);
    if (t.in_h[ops.len] >= 0 and t.in_h[ops.len] != 1) return error.Unsupported;
    var fb = FuncBuilder.init(wc.gpa, 4);
    defer fb.deinit();
    try alloc_tape_locals(wc, &fb, &t);
    try wwrites.emit_load_cur_lanes(&fb, t.cur_ptr, wc.lanes, wc.is_w32, &t.cur_locals);
    try emit_region(wc, &fb, &t, 0, @intCast(ops.len), -1, 0);
    if (t.in_h[ops.len] == 1) {
        try fb.copy_local(t.tmp[0], t.slot_locals[0]);
        try emit_as_bool_bail(&fb, &t, t.tmp[0]);
        try fb.local_get(wjit.param_out_ok);
        try fb.get_op(t.tmp[0], wasm.op_i32_wrap_i64);
        try fb.i32_store(2, 0);
        try fb.i32_const(0);
    } else try fb.i32_const(1);
    return wc.mb.add_func(wc.ty_pred, &fb);
}

pub fn compile_action(
    wc: *WasmCtx,
    act: gpu_ir.GpuAction,
    lg: common.LeadingGuard,
) CompileErr!u32 {
    if (act.ops.len == 0) return error.Unsupported;
    const ops = common.slice_ops(wc.prog, act.ops) orelse return error.Unsupported;
    const skip: u32 = switch (lg) {
        .field_eq => 4,
        .bit_test => |bt| bt.skip_ops,
        else => 0,
    };
    const entry = act.entry + skip;
    if (entry > ops.len) return error.Unsupported;
    var t = try init_tape(wc, ops, true, entry, act.action_id, act.inv_mask);
    defer deinit_tape(wc, &t);
    t.skip_cons = rt_mask.action_can_skip_cons(wc.prog, act, wc.cons_mask) or
        rt_mask.prog_no_cons(wc.prog);
    try analyze_tape(wc, &t);
    if (t.in_h[ops.len] > 0) return error.Unsupported;
    var fb = FuncBuilder.init(wc.gpa, 1);
    defer fb.deinit();
    try alloc_tape_locals(wc, &fb, &t);
    try fb.ld_set(t.cur_ptr, wjit.param_ctx, wjit.off_cur, false);
    try wwrites.emit_load_cur_lanes(&fb, t.cur_ptr, wc.lanes, wc.is_w32, &t.cur_locals);
    try wrules.emit_action_pre_guards(wc, &fb, &t, act, lg == .guard_mask);
    try emit_region(wc, &fb, &t, entry, @intCast(ops.len), -1, 0);
    if (t.in_h[ops.len] == 0) {
        if (t.first_write_pc == ops.len) try fb.i32_const(0) else {
            try wwrites.emit_action_tail_check(&fb, wc.lanes, &t);
        }
    } else try fb.i32_const(aot.status_bail);
    return wc.mb.add_func(wc.ty_expand, &fb);
}

fn alloc_tape_locals(wc: *WasmCtx, fb: *FuncBuilder, t: *TapeState) !void {
    t.cur_ptr = if (t.is_action) try fb.add_local(wasm.val_i32) else wjit.param_cur;
    for (0..wc.lanes) |ln| t.cur_locals[ln] = try fb.add_local(wasm.val_i64);
    if (t.is_action) {
        for (0..wc.lanes) |ln| {
            t.os_locals[ln] = try fb.add_local(wasm.val_i64);
            t.oa_locals[ln] = try fb.add_local(wasm.val_i64);
            if (t.has_inline_seq) {
                t.seq_tmp_os[ln] = try fb.add_local(wasm.val_i64);
                t.seq_tmp_oa[ln] = try fb.add_local(wasm.val_i64);
            }
        }
        t.lg_local = try fb.add_local(wasm.val_i64);
        t.emit_cnt_local = try fb.add_local(wasm.val_i32);
    }
    for (0..@as(usize, @intCast(t.max_h))) |s| t.slot_locals[s] = try fb.add_local(wasm.val_i64);
    if (t.is_action or t.pred_uses_locals) {
        for (0..16) |s| t.local_vars[s] = try fb.add_local(wasm.val_i64);
    }
    t.lm_local = try fb.add_local(wasm.val_i64);
    t.atv_local = try fb.add_local(wasm.val_i64);
    t.ath_local = try fb.add_local(wasm.val_i32);
    for (0..5) |i| t.tmp[i] = try fb.add_local(wasm.val_i64);
    t.tmp_i32 = try fb.add_local(wasm.val_i32);
}

fn init_tape(
    wc: *WasmCtx,
    ops: []const GpuOp,
    is_act: bool,
    entry: u32,
    aid: u32,
    im: u64,
) !TapeState {
    const in_h = try wc.gpa.alloc(i32, ops.len + 1);
    errdefer wc.gpa.free(in_h);
    const ctx = try wc.gpa.alloc(i32, ops.len + 1);
    errdefer wc.gpa.free(ctx);
    const bail_at = try wc.gpa.alloc(bool, ops.len + 1);
    const pf = if (is_act) common.PredFlags{} else common.scan_pred_flags(true, ops);
    return .{
        .ops = ops,
        .in_h = in_h,
        .ctx = ctx,
        .bail_at = bail_at,
        .is_action = is_act,
        .entry = entry,
        .first_write_pc = if (is_act) common.compute_first_write_pc(true, ops, entry) else 0,
        .aid = aid,
        .im = im,
        .pred_uses_locals = pf.uses_locals,
        .pred_uses_at = pf.uses_at,
    };
}

fn deinit_tape(wc: *WasmCtx, t: *TapeState) void {
    wc.gpa.free(t.in_h);
    wc.gpa.free(t.ctx);
    wc.gpa.free(t.bail_at);
    t.loops.deinit(wc.gpa);
}

fn analyze_tape(wc: *WasmCtx, t: *TapeState) CompileErr!void {
    @memset(t.in_h, -1);
    @memset(t.ctx, -1);
    @memset(t.bail_at, false);
    try common.scan_loops(wc.gpa, t);
    t.in_h[t.entry] = 0;
    var pc: u32 = t.entry;
    while (pc < t.ops.len) : (pc += 1) if (t.in_h[pc] >= 0) try analyze_op(wc, t, pc);
    if (t.max_h > max_stack) return error.Unsupported;
}

fn analyze_op(wc: *WasmCtx, t: *TapeState, pc: u32) CompileErr!void {
    const op = t.ops[pc];
    const h = t.in_h[pc];
    if (h > t.max_h) t.max_h = h;
    const e = common.stack_effect(op);
    const nh = h - @as(i32, e.pop) + @as(i32, e.push);
    if (t.bail_at[pc] or h - @as(i32, e.pop) < common.floor_at(t, pc) or nh > max_stack or
        op == .bail or ((op == .emit_state or op == .emit_state_mult) and !t.can_emit(pc)) or
        (common.op_writes(op) and !t.can_emit(pc)))
    {
        t.bail_at[pc] = true;
        return;
    }
    if (t.is_action and wjit.wseqops.can_inline_seq(wc.prog, op)) t.has_inline_seq = true;
    if (nh > t.max_h) t.max_h = nh;
    switch (op) {
        .jump => |tgt| try common.analyze_jump(t, pc, tgt, nh, false),
        .jump_if_false, .jump_if_true => |tgt| try common.analyze_jump(t, pc, tgt, nh, true),
        .loop_int, .loop_idx, .loop_set_bit => try analyze_loop_begin(wc, t, pc, h - e.pop),
        .loop_end => try common.analyze_loop_end(t, pc, h),
        .pop_rule, .bool_pop_grid => return error.Unsupported,
        else => try common.merge_h(t, pc + 1, nh),
    }
}

fn analyze_loop_begin(wc: *WasmCtx, t: *TapeState, pc: u32, h0: i32) CompileErr!void {
    const l = &t.loops.items[common.find_loop(t, pc) orelse unreachable];
    const bad = l.kind == .idx and (l.values.start > wc.prog.values.len or
        l.values.len > wc.prog.values.len - l.values.start);
    if ((l.mode == .emit and !t.can_emit(pc)) or bad) {
        t.bail_at[pc] = true;
        return;
    }
    l.h0 = h0;
    const after_h = h0 + @intFromBool(l.mode != .emit);
    if (after_h > max_stack) return error.Unsupported;
    if (after_h > t.max_h) t.max_h = after_h;
    try common.merge_h(t, pc + 1, h0);
    try common.merge_h(t, l.end, after_h);
}

fn depth_of_target(t: *const TapeState, tgt: u32) u32 {
    if (t.cont_pc) |cp| if (tgt == cp) return t.extra_depth + t.cont_depth - t.closed_targets;
    const lo = std.sort.binarySearch(u32, t.cur_targets, tgt, struct {
        fn cmp(k: u32, it: u32) std.math.Order {
            return std.math.order(k, it);
        }
    }.cmp) orelse unreachable;
    return t.extra_depth + (@as(u32, @intCast(lo)) - t.closed_targets);
}

const RegFrame = struct {
    pc: u32,
    end_pc: u32,
    rk: i32,
    depth: usize,
    tgts: std.ArrayList(u32) = .empty,
    closed: u32 = 0,
    prev_targets: []const u32 = &.{},
    prev_closed: u32 = 0,
    prev_extra: u32 = 0,
    prev_cont_pc: ?u32 = null,
    prev_cont_depth: u32 = 0,
    loop_fl: ?*const LoopFL = null,
    loop_info: common.LoopInfo = undefined,
    loop_h0: u32 = 0,
};

fn enter_region(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *TapeState,
    start_pc: u32,
    end_pc: u32,
    rk: i32,
    depth: usize,
    extra_nest: u32,
) CompileErr!RegFrame {
    var fr: RegFrame = .{ .pc = start_pc, .end_pc = end_pc, .rk = rk, .depth = depth };
    errdefer fr.tgts.deinit(wc.gpa);
    try wjit.collect_targets(wc.gpa, t, start_pc, end_pc, rk, &fr.tgts);
    const n: u32 = @intCast(fr.tgts.items.len);
    if (t.total_depth + extra_nest + n > max_nest_depth) return error.Unsupported;
    fr.prev_targets = t.cur_targets;
    fr.prev_closed = t.closed_targets;
    fr.prev_extra = t.extra_depth;
    fr.prev_cont_pc = t.cont_pc;
    fr.prev_cont_depth = t.cont_depth;
    t.cur_targets = fr.tgts.items;
    t.closed_targets = 0;
    t.extra_depth = 0;
    if (rk >= 0) t.cont_depth = n;
    t.total_depth += n;
    for (fr.tgts.items) |_| try fb.block();
    return fr;
}

fn leave_region(wc: *WasmCtx, fb: *FuncBuilder, t: *TapeState, fr: *RegFrame) CompileErr!void {
    const n: u32 = @intCast(fr.tgts.items.len);
    while (t.closed_targets < n) {
        try fb.end();
        t.closed_targets += 1;
    }
    t.total_depth -= n;
    if (fr.loop_fl) |fl| {
        t.total_depth -= 4;
        try fb.end(); // $cont
        try emit_loop_end_step(wc, fb, t, fl, fr.loop_info, fr.loop_h0);
        try fb.br(0);
        try fb.end();
        try fb.end(); // $iter, $exit
        try fb.copy_local(t.local_vars[fr.loop_info.slot], fl.saved_slot);
        try fb.end(); // $done
    }
    t.cur_targets = fr.prev_targets;
    t.closed_targets = fr.prev_closed;
    t.extra_depth = fr.prev_extra;
    t.cont_pc = fr.prev_cont_pc;
    t.cont_depth = fr.prev_cont_depth;
    fr.tgts.deinit(wc.gpa);
}

fn push_loop_region(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *TapeState,
    fr: *RegFrame,
    pc: u32,
) CompileErr!?RegFrame {
    const li = common.find_loop(t, pc) orelse unreachable;
    const l = t.loops.items[li];
    fr.pc = l.end;
    const fl = (try emit_loop_open(wc, fb, t, li, @intCast(t.in_h[pc]), fr.depth)) orelse {
        return null;
    };
    const sv_pc = t.cont_pc;
    const sv_d = t.cont_depth;
    t.cont_pc = l.end - 1;
    t.cont_depth = 0;
    t.total_depth += 4;
    var child = try enter_region(wc, fb, t, l.pc + 1, l.end - 1, @intCast(li), fr.depth + 1, 0);
    child.prev_cont_pc = sv_pc;
    child.prev_cont_depth = sv_d;
    child.loop_fl = fl;
    child.loop_info = l;
    child.loop_h0 = @intCast(l.h0);
    return child;
}

fn try_emit_fused_seq_index(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    fr: *const RegFrame,
    pc: u32,
    op: GpuOp,
) CompileErr!bool {
    assert(pc < fr.end_pc);
    assert(t.in_h[pc] >= 0);
    if (op != .push or pc + 1 >= fr.end_pc) return false;
    if (t.ops[pc + 1] != .seq_index or t.in_h[pc + 1] < 0 or t.bail_at[pc + 1]) return false;
    if (t.ctx[pc + 1] != fr.rk) return false;
    if (t.is_action and pc + 1 == t.first_write_pc) return false;
    if (t.closed_targets < fr.tgts.items.len and fr.tgts.items[t.closed_targets] == pc + 1) {
        return false;
    }
    return wjit.wseqops.try_emit_const_seq_index(
        wc,
        fb,
        t,
        t.ops[pc + 1].seq_index,
        op.push,
        @intCast(t.in_h[pc]),
    );
}

fn emit_region(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *TapeState,
    start_pc: u32,
    end_pc: u32,
    rk: i32,
    depth: usize,
) CompileErr!void {
    var stack: [common.max_loops + 1]RegFrame = undefined;
    var sp: usize = 0;
    defer while (sp > 0) {
        sp -= 1;
        stack[sp].tgts.deinit(wc.gpa);
    };
    stack[0] = try enter_region(wc, fb, t, start_pc, end_pc, rk, depth, 0);
    sp = 1;
    while (sp > 0) {
        const fr = &stack[sp - 1];
        if (fr.pc >= fr.end_pc) {
            sp -= 1;
            var done = stack[sp];
            try leave_region(wc, fb, t, &done);
            continue;
        }
        const pc = fr.pc;
        while (t.closed_targets < fr.tgts.items.len and fr.tgts.items[t.closed_targets] == pc) {
            try fb.end();
            t.closed_targets += 1;
        }
        if (t.is_action and pc == t.first_write_pc) {
            try wwrites.emit_zero_action_ctx(fb, wc.lanes, t);
        }
        if (t.in_h[pc] < 0) {
            fr.pc += 1;
            continue;
        }
        if (t.bail_at[pc]) {
            try emit_bail_ret(fb, t);
            fr.pc += 1;
            continue;
        }
        const op = t.ops[pc];
        if (op == .loop_int or op == .loop_idx or op == .loop_set_bit) {
            if (try push_loop_region(wc, fb, t, fr, pc)) |child| {
                stack[sp] = child;
                sp += 1;
            }
            continue;
        }
        if (try try_emit_fused_seq_index(wc, fb, t, fr, pc, op)) {
            fr.pc += 2;
            continue;
        }
        try emit_op(wc, fb, t, pc, op, @intCast(t.in_h[pc]));
        fr.pc += 1;
    }
}

fn ensure_loop_frame(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *TapeState,
    l: common.LoopInfo,
    depth: usize,
) !*const LoopFL {
    if (depth >= common.max_loops) return error.Unsupported;
    const fl = &t.loop_frames[depth];
    if (!t.loop_frame_inited[depth]) {
        t.loop_frame_inited[depth] = true;
        fl.cur = try fb.add_local(wasm.val_i64);
        fl.last = try fb.add_local(wasm.val_i64);
        fl.saved_slot = try fb.add_local(wasm.val_i64);
        fl.saved_lm = try fb.add_local(wasm.val_i64);
        fl.saved_atv = try fb.add_local(wasm.val_i64);
        fl.saved_ath = try fb.add_local(wasm.val_i32);
    }
    if (l.mode == .emit and !fl.has_emit) {
        fl.has_emit = true;
        fl.saved_lg = try fb.add_local(wasm.val_i64);
        for (0..wc.lanes) |ln| {
            fl.saved_os[ln] = try fb.add_local(wasm.val_i64);
            fl.saved_oa[ln] = try fb.add_local(wasm.val_i64);
        }
    }
    if (l.stored != 0 and !fl.has_stored) {
        fl.has_stored = true;
        for (0..16) |s| fl.saved_locs[s] = try fb.add_local(wasm.val_i64);
    }
    return fl;
}

fn emit_loop_xfer(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    fl: *const LoopFL,
    l: common.LoopInfo,
    comptime save: bool,
) !void {
    if (save) {
        try fb.copy_local(fl.saved_lm, t.lm_local);
        try fb.copy_local(fl.saved_slot, t.local_vars[l.slot]);
        try fb.copy_local(fl.saved_atv, t.atv_local);
        try fb.copy_local(fl.saved_ath, t.ath_local);
    } else {
        try fb.copy_local(t.lm_local, fl.saved_lm);
        try fb.copy_local(t.atv_local, fl.saved_atv);
        try fb.copy_local(t.ath_local, fl.saved_ath);
    }
    var st = l.stored;
    while (st != 0) : (st &= st - 1) {
        const s: u4 = @intCast(@ctz(st));
        if (save)
            try fb.copy_local(fl.saved_locs[s], t.local_vars[s])
        else
            try fb.copy_local(t.local_vars[s], fl.saved_locs[s]);
    }
    if (l.mode != .emit) return;
    if (save)
        try fb.copy_local(fl.saved_lg, t.lg_local)
    else
        try fb.copy_local(t.lg_local, fl.saved_lg);
    for (0..wc.lanes) |ln| {
        if (save) {
            try fb.copy_local(fl.saved_os[ln], t.os_locals[ln]);
            try fb.copy_local(fl.saved_oa[ln], t.oa_locals[ln]);
        } else {
            try fb.copy_local(t.os_locals[ln], fl.saved_os[ln]);
            try fb.copy_local(t.oa_locals[ln], fl.saved_oa[ln]);
        }
    }
}

fn emit_loop_open(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *TapeState,
    li: usize,
    h: u32,
    d: usize,
) !?*const LoopFL {
    const l = t.loops.items[li];
    const h0: u32 = @intCast(l.h0);
    if (d >= common.max_loops or t.total_depth + 4 > max_nest_depth) return error.Unsupported;
    if (l.kind == .idx and l.values.len == 0) {
        if (l.mode != .emit) try fb.set_const(t.slot_locals[h0], @intFromBool(l.mode == .all));
        return null;
    }
    const fl = try ensure_loop_frame(wc, fb, t, l, d);
    try fb.copy_local(fl.saved_slot, t.local_vars[l.slot]);
    try fb.block(); // $done
    try emit_loop_entry(fb, t, fl, l, h, h0);
    try emit_loop_xfer(wc, fb, t, fl, l, true);
    try emit_loop_load_val(wc, fb, t, fl, l, true);
    try fb.block();
    try fb.loop();
    try fb.block(); // $exit, $iter, $cont
    return fl;
}

fn emit_loop_entry(
    fb: *FuncBuilder,
    t: *const TapeState,
    fl: *const LoopFL,
    l: common.LoopInfo,
    h: u32,
    h0: u32,
) !void {
    switch (l.kind) {
        .ints => {
            try fb.copy_local(fl.last, t.slot_locals[h - 1]);
            try emit_as_int_bail(fb, t, fl.last);
            try fb.copy_local(fl.cur, t.slot_locals[h - 2]);
            try emit_as_int_bail(fb, t, fl.cur);
            try fb.bin_ll(fl.cur, fl.last, wasm.op_i64_gt_s);
        },
        .idx => return fb.set_const(fl.cur, 0),
        .set => {
            try fb.local_get(t.slot_locals[h - 1]);
            try fb.local_tee(fl.cur);
            try fb.emit_op(wasm.op_i64_eqz);
        },
    }
    try fb.if_void();
    if (l.mode != .emit) try fb.set_const(t.slot_locals[h0], @intFromBool(l.mode == .all));
    try fb.br(1); // $done
    try fb.end();
}

fn emit_loop_load_val(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    fl: *const LoopFL,
    l: common.LoopInfo,
    first: bool,
) !void {
    switch (l.kind) {
        .ints => try fb.copy_local(t.local_vars[l.slot], fl.cur),
        .idx => {
            const base = wjit.mem_addr(wc.prog.values[l.values.start..].ptr);
            if (!first) {
                try fb.get_op(fl.cur, wasm.op_i32_wrap_i64);
                try fb.i32_const(3);
                try fb.emit_op(wasm.op_i32_shl);
                try fb.i32_const_u(base);
                try fb.emit_op(wasm.op_i32_add);
            } else try fb.i32_const_u(base);
            try fb.i64_load(3, 0);
            try fb.local_set(t.local_vars[l.slot]);
        },
        .set => {
            try fb.get_op(fl.cur, wasm.op_i64_ctz);
            if (l.base != 0) {
                try fb.i64_const(l.base);
                try fb.emit_op(wasm.op_i64_add);
            }
            try fb.local_set(t.local_vars[l.slot]);
            if (@as(i64, l.base) + 63 > std.math.maxInt(i32)) {
                try emit_as_int_bail(fb, t, t.local_vars[l.slot]);
            }
            try fb.local_get(fl.cur);
            try fb.get_const_op(fl.cur, 1, wasm.op_i64_sub);
            try fb.emit_op(wasm.op_i64_and);
            try fb.local_set(fl.cur);
        },
    }
    try fb.or_local_bit(t.lm_local, @as(u64, 1) << l.slot);
}

fn emit_loop_end_step(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    fl: *const LoopFL,
    l: common.LoopInfo,
    h0: u32,
) !void {
    if (l.mode != .emit) {
        try fb.copy_local(t.tmp[0], t.slot_locals[h0]);
        try emit_as_bool_bail(fb, t, t.tmp[0]);
    }
    try emit_loop_xfer(wc, fb, t, fl, l, false);
    if (l.mode != .emit) {
        try fb.local_get(t.tmp[0]);
        if (l.mode == .all) try fb.emit_op(wasm.op_i64_eqz) else try fb.const_op(0, wasm.op_i64_ne);
        try fb.if_void();
        try fb.set_const(t.slot_locals[h0], @intFromBool(l.mode == .any));
        try fb.br(2);
        try fb.end();
    }
    switch (l.kind) {
        .ints => {
            try fb.get_const_op(fl.cur, 1, wasm.op_i64_add);
            try fb.local_tee(fl.cur);
            try fb.get_op(fl.last, wasm.op_i64_gt_s);
        },
        .idx => {
            try fb.get_const_op(fl.cur, 1, wasm.op_i64_add);
            try fb.local_tee(fl.cur);
            try fb.const_op(l.values.len, wasm.op_i64_ge_u);
        },
        .set => try fb.get_op(fl.cur, wasm.op_i64_eqz),
    }
    try fb.if_void();
    if (l.mode != .emit) try fb.set_const(t.slot_locals[h0], @intFromBool(l.mode == .all));
    try fb.br(2);
    try fb.end();
    try emit_loop_load_val(wc, fb, t, fl, l, false);
}

fn emit_stack_op(fb: *FuncBuilder, t: *const TapeState, op: GpuOp, h: u32) !void {
    switch (op) {
        .push => |v| try fb.set_const(t.slot_locals[h], v),
        .drop => {},
        .dup => try fb.copy_local(t.slot_locals[h], t.slot_locals[h - 1]),
        .load_local => |s| {
            try fb.get_const_op(t.lm_local, @as(u64, 1) << s, wasm.op_i64_and);
            try fb.op_if_ret(wasm.op_i64_eqz, bail_code(t));
            try fb.copy_local(t.slot_locals[h], t.local_vars[s]);
        },
        .store_local => |s| {
            try fb.copy_local(t.local_vars[s], t.slot_locals[h - 1]);
            try fb.or_local_bit(t.lm_local, @as(u64, 1) << s);
        },
        .at => {
            try fb.get_op(t.ath_local, wasm.op_i32_eqz);
            try fb.if_ret(bail_code(t));
            try fb.copy_local(t.slot_locals[h], t.atv_local);
        },
        .save_at => {
            try fb.copy_local(t.atv_local, t.slot_locals[h - 1]);
            try fb.i32_const(1);
            try fb.local_set(t.ath_local);
        },
        else => unreachable,
    }
}

fn emit_op(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    pc: u32,
    op: GpuOp,
    h: u32,
) CompileErr!void {
    switch (op) {
        .push, .drop, .dup, .load_local, .store_local, .at, .save_at => {
            try emit_stack_op(fb, t, op, h);
        },
        .eq,
        .bool_not,
        .int_cmp,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        => try wrules.emit_logic_op(wc, fb, t, op, h),
        .int_add,
        .int_sub,
        .int_mul,
        .int_neg,
        .int_div_floor,
        .int_mod,
        => try wrules.emit_arith_op(fb, t, op, h),
        .set_union, .set_inter, .set_diff, .set_subseteq, .set_card => {
            try wrules.emit_set_op(fb, t, op, h);
        },
        .set_bit_test, .set_add_int, .set_rem_int => |dom| {
            try wwrites.emit_set_elem(fb, t, op, dom, h);
        },
        .read_bit => |b| {
            if (b >= wc.prog.total_bits) return emit_bail_ret(fb, t);
            try wwrites.emit_extract_cur_field(fb, &t.cur_locals, b, 1);
            try fb.local_set(t.slot_locals[h]);
        },
        .read_next_bit => |b| {
            if (b >= wc.prog.total_bits) return emit_bail_ret(fb, t);
            const r: ir.FieldRead = .{ .field = .{ .offset = b, .width = 1 }, .source = .next };
            try wwrites.emit_read_field_core(wc, fb, t, r, h);
        },
        .read_field => |r| try wwrites.emit_read_field_core(wc, fb, t, r, h),
        .pop_count => |m| try wjit.emit_pop_count(wc, fb, t, m, h),
        .test_mask_any, .test_mask_all, .test_mask_none => {
            try wjit.emit_mask_test(wc, fb, t, op, h);
        },
        .jump, .jump_if_false, .jump_if_true, .guard_bail_if_false, .bail => {
            try emit_ctrl_op(fb, t, pc, op, h);
        },
        else => try wwrites.emit_op_tail(wc, fb, t, op, h),
    }
}

fn emit_ctrl_op(fb: *FuncBuilder, t: *const TapeState, pc: u32, op: GpuOp, h: u32) !void {
    switch (op) {
        .jump => |tgt| try fb.br(depth_of_target(t, tgt)),
        .jump_if_false, .jump_if_true => |tgt| {
            const v = t.tmp[0];
            try fb.copy_local(v, t.slot_locals[h - 1]);
            try emit_as_bool_bail(fb, t, v);
            try fb.local_get(v);
            if (op == .jump_if_false)
                try fb.emit_op(wasm.op_i64_eqz)
            else
                try fb.const_op(0, wasm.op_i64_ne);
            try fb.br_if(depth_of_target(t, tgt));
        },
        .guard_bail_if_false => {
            const v = t.tmp[0];
            try fb.copy_local(v, t.slot_locals[h - 1]);
            try emit_as_bool_bail(fb, t, v);
            try fb.get_op(v, wasm.op_i64_eqz);
            if (!t.can_emit(pc)) try fb.if_ret(bail_code(t)) else if (t.cont_pc != null) {
                try fb.br_if(t.extra_depth + t.cont_depth - t.closed_targets);
            } else try fb.if_ret(0);
        },
        .bail => try emit_bail_ret(fb, t),
        else => unreachable,
    }
}
