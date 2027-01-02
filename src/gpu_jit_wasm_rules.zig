//! Fast-predicate, compact-guard, bit-rule, and delta-rule lowering for `gpu_jit_wasm.zig`.
//! Exact parity with `gpu_jit_lower_rules.zig`.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const rt_mask = @import("gpu_jit_rt_mask.zig");
const wasm = @import("wasm_asm.zig");
const wjit = @import("gpu_jit_wasm.zig");
const wops = @import("gpu_jit_wasm_ops.zig");
const wseq = @import("gpu_jit_wasm_seq.zig");
const wwrites = @import("gpu_jit_wasm_writes.zig");

const CompileErr = wjit.CompileErr;
const FuncBuilder = wasm.FuncBuilder;
const GpuOp = gpu_ir.GpuOp;
const TapeState = wjit.TapeState;
const WasmCtx = wjit.WasmCtx;
const WordVal = gpu_ir.WordVal;
const PredScratch = struct { val: u32, rhs: u32, pacc: u32, out: u32 };
const op_i64_div_s: u8 = 0x7F;
const op_i64_rem_s: u8 = 0x81;

fn check_field(wc: *const WasmCtx, off: u16, wd: u8) CompileErr!void {
    const kb = gpu_ir.kind_bits(wc.prog.word_kind);
    if (wd > 64 or off > kb or wd > kb - off) return error.Unsupported;
}

fn mask_w32(is_w32: bool, ln: usize, v: u64) u64 {
    return if (is_w32 and ln == 0) v & std.math.maxInt(u32) else v;
}

pub fn cmp_i64_op(cmp: ir.IntCmp, signed: bool) u8 {
    return if (signed) switch (cmp) {
        .eq => wasm.op_i64_eq,
        .ne => wasm.op_i64_ne,
        .lt => wasm.op_i64_lt_s,
        .le => wasm.op_i64_le_s,
        .gt => wasm.op_i64_gt_s,
        .ge => wasm.op_i64_ge_s,
    } else switch (cmp) {
        .eq => wasm.op_i64_eq,
        .ne => wasm.op_i64_ne,
        .lt => wasm.op_i64_lt_u,
        .le => wasm.op_i64_le_u,
        .gt => wasm.op_i64_gt_u,
        .ge => wasm.op_i64_ge_u,
    };
}

/// Leaves `i32` (`1` if `(cur[ln] & mask[ln]) == val[ln]` for all active lanes, else `0`).
pub fn emit_mask_match(
    fb: *FuncBuilder,
    lanes: u8,
    cur: *const [8]u32,
    mask: WordVal,
    val: WordVal,
) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    var active: u32 = 0;
    for (0..lanes) |ln| {
        if (mask[ln] == 0) {
            if (val[ln] != 0) return fb.i32_const(0);
            continue;
        }
        active += 1;
    }
    if (active == 0) return fb.i32_const(1);
    var emitted: u32 = 0;
    for (0..lanes) |ln| {
        if (mask[ln] == 0) continue;
        try fb.local_get(cur[ln]);
        try fb.i64_and_m(mask[ln]);
        try fb.const_op(val[ln], wasm.op_i64_eq);
        if (emitted > 0) try fb.emit_op(wasm.op_i32_and);
        emitted += 1;
    }
}

fn emit_pred_test(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    pt: gpu_ir.GpuPredTest,
    sc: PredScratch,
    bail_code: i32,
) CompileErr!void {
    switch (pt) {
        .mask => |m| {
            try emit_mask_match(fb, wc.lanes, cur, m.mask, m.value);
            if (m.negate) try fb.emit_op(wasm.op_i32_eqz);
        },
        .limit => |lim| {
            try check_field(wc, lim.field.offset, lim.field.width);
            try wwrites.emit_extract_cur_field(fb, cur, lim.field.offset, lim.field.width);
            try fb.const_op(lim.cutoff, if (lim.lower) wasm.op_i64_lt_u else wasm.op_i64_ge_u);
        },
        .relation => |rel| try emit_pred_relation(wc, fb, cur, rel, sc),
        .membership => |mem| {
            try check_field(wc, mem.field.offset, mem.field.width);
            try wwrites.emit_extract_cur_field(fb, cur, mem.field.offset, mem.field.width);
            try fb.local_tee(sc.val);
            try fb.const_op(64, wasm.op_i64_ge_u);
            try fb.if_ret(bail_code);
            try fb.i64_const_u(mem.codes);
            try fb.get_op(sc.val, wasm.op_i64_shr_u);
            try fb.emit_op(wasm.op_i32_wrap_i64);
            try fb.i32_const(1);
            try fb.emit_op(wasm.op_i32_and);
            if (mem.negate) {
                try fb.i32_const(1);
                try fb.emit_op(wasm.op_i32_xor);
            }
        },
    }
}

fn emit_pred_relation(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    rel: ir.FieldRelation,
    sc: PredScratch,
) CompileErr!void {
    try check_field(wc, rel.lhs.offset, rel.lhs.width);
    try check_field(wc, rel.rhs.offset, rel.rhs.width);
    const signed = rel.lhs.int_base != null;
    if (signed != (rel.rhs.int_base != null)) return error.Unsupported;
    inline for (.{ .{ rel.lhs, sc.val }, .{ rel.rhs, sc.rhs } }) |pair| {
        const f = pair[0];
        try wwrites.emit_extract_cur_field(fb, cur, f.offset, f.width);
        if (f.int_base) |b| if (b != 0) {
            try fb.i64_const(b);
            try fb.emit_op(wasm.op_i64_add);
        };
        try fb.local_set(pair[1]);
    }
    try fb.bin_ll(sc.val, sc.rhs, cmp_i64_op(rel.cmp, signed));
}

fn emit_fast_pred_inline(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    fp: gpu_ir.GpuFastPred,
    sc: PredScratch,
    bail_code: i32,
) CompileErr!void {
    switch (fp) {
        .constant => |c| try fb.i32_const(@intFromBool(c)),
        .test_ => |pt| try emit_pred_test(wc, fb, cur, pt, sc, bail_code),
        .program => |r| try emit_fast_pred_prog(wc, fb, cur, r, sc, bail_code),
        .reject_patterns => |r| try emit_fast_reject_pats(wc, fb, cur, r, sc.out),
        .reject_table => |tbl| try emit_fast_reject_tbl(wc, fb, cur, tbl, sc.val, bail_code),
    }
}

fn emit_fast_pred_prog(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    r: ir.Range,
    sc: PredScratch,
    bail_code: i32,
) CompileErr!void {
    const pops = wc.prog.pred_ops;
    if (r.start > pops.len or r.len > pops.len - r.start) return error.Unsupported;
    try fb.set_const(sc.pacc, 0);
    for (pops[r.start..][0..r.len]) |op| {
        switch (op) {
            .test_ => |pt| {
                try fb.get_const_op(sc.pacc, 1, wasm.op_i64_shl);
                try emit_pred_test(wc, fb, cur, pt, sc, bail_code);
                try fb.emit_op(wasm.op_i64_extend_i32_u);
                try fb.emit_op(wasm.op_i64_or);
            },
            .constant => |c| {
                try fb.get_const_op(sc.pacc, 1, wasm.op_i64_shl);
                if (c) try fb.const_op(1, wasm.op_i64_or);
            },
            .not => try fb.get_const_op(sc.pacc, 1, wasm.op_i64_xor),
            .and_ => {
                try fb.get_const_op(sc.pacc, 1, wasm.op_i64_shr_u);
                try fb.get_const_op(sc.pacc, @bitCast(@as(i64, -2)), wasm.op_i64_or);
                try fb.emit_op(wasm.op_i64_and);
            },
            .or_, .implies => {
                try fb.get_const_op(sc.pacc, 1, wasm.op_i64_shr_u);
                if (op == .implies) try fb.const_op(1, wasm.op_i64_xor);
                try fb.get_const_op(sc.pacc, 1, wasm.op_i64_and);
                try fb.emit_op(wasm.op_i64_or);
            },
        }
        try fb.local_set(sc.pacc);
    }
    try fb.get_const_op(sc.pacc, 0, wasm.op_i64_ne);
}

fn emit_skip_if(fb: *FuncBuilder, out_l: u32) !void {
    try fb.if_void();
    try fb.i32_const(0);
    try fb.local_set(out_l);
    try fb.br(1);
    try fb.end();
}

fn emit_fast_reject_pats(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    r: ir.Range,
    out_l: u32,
) CompileErr!void {
    const pm = wc.prog.pattern_masks;
    const pv = wc.prog.pattern_values;
    if (r.start > pm.len or r.len > pm.len - r.start or
        r.start > pv.len or r.len > pv.len - r.start) return error.Unsupported;
    try fb.i32_const(1);
    try fb.local_set(out_l);
    if (r.len > 0) {
        try fb.block();
        for (pm[r.start..][0..r.len], pv[r.start..][0..r.len]) |m, v| {
            try emit_mask_match(fb, wc.lanes, cur, m, v);
            try emit_skip_if(fb, out_l);
        }
        try fb.end();
    }
    try fb.local_get(out_l);
}

fn emit_fast_reject_tbl(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    tbl: gpu_ir.GpuRejectTable,
    val_l: u32,
    bail_code: i32,
) CompileErr!void {
    const rb = wc.prog.reject_bits;
    if (tbl.rejects.start > rb.len or tbl.rejects.len > rb.len - tbl.rejects.start) {
        return error.Unsupported;
    }
    try check_field(wc, tbl.offset, tbl.width);
    if (tbl.rejects.len == 0) {
        try fb.i32_const(bail_code);
        try fb.ret();
        return fb.i32_const(0);
    }
    try wwrites.emit_extract_cur_field(fb, cur, tbl.offset, tbl.width);
    try fb.local_tee(val_l);
    try fb.const_op(6, wasm.op_i64_shr_u);
    try fb.const_op(tbl.rejects.len, wasm.op_i64_ge_u);
    try fb.if_ret(bail_code);
    try fb.get_const_op(val_l, 6, wasm.op_i64_shr_u);
    try fb.emit_op(wasm.op_i32_wrap_i64);
    try fb.i32_const(3);
    try fb.emit_op(wasm.op_i32_shl);
    try fb.i32_const_u(wjit.mem_addr(rb[tbl.rejects.start..].ptr));
    try fb.emit_op(wasm.op_i32_add);
    try fb.i64_load(3, 0);
    try fb.get_op(val_l, wasm.op_i64_shr_u);
    try fb.emit_op(wasm.op_i32_wrap_i64);
    try fb.i32_const(1);
    try fb.emit_op(wasm.op_i32_and);
    try fb.i32_const(1);
    try fb.emit_op(wasm.op_i32_xor);
}

fn alloc_scratch(fb: *FuncBuilder) !PredScratch {
    return .{
        .val = try fb.add_local(wasm.val_i64),
        .rhs = try fb.add_local(wasm.val_i64),
        .pacc = try fb.add_local(wasm.val_i64),
        .out = try fb.add_local(wasm.val_i32),
    };
}

fn init_cur_fn(wc: *WasmCtx, fb: *FuncBuilder, cur: *[8]u32) !void {
    const cur_ptr = try fb.add_local(wasm.val_i32);
    for (0..wc.lanes) |ln| cur[ln] = try fb.add_local(wasm.val_i64);
    try fb.ld_set(cur_ptr, wjit.param_ctx, wjit.off_cur, false);
    try wwrites.emit_load_cur_lanes(fb, cur_ptr, wc.lanes, wc.is_w32, cur);
}

/// Compiles a `GpuFastPred` export matching `PredFn(ctx, cur, nx, out_ok) -> i32`.
pub fn compile_fast_pred(wc: *WasmCtx, fp: gpu_ir.GpuFastPred) CompileErr!u32 {
    var fb = FuncBuilder.init(wc.gpa, 4);
    defer fb.deinit();
    var cur: [8]u32 = @splat(0);
    for (0..wc.lanes) |ln| cur[ln] = try fb.add_local(wasm.val_i64);
    const sc = try alloc_scratch(&fb);
    try wwrites.emit_load_cur_lanes(&fb, wjit.param_cur, wc.lanes, wc.is_w32, &cur);
    try fb.local_get(wjit.param_out_ok);
    try emit_fast_pred_inline(wc, &fb, &cur, fp, sc, 1);
    try fb.i32_store(2, 0);
    try fb.i32_const(0);
    return wc.mb.add_func(wc.ty_pred, &fb);
}

fn emit_compact_guards_check(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    sc: PredScratch,
    start: u32,
    len: u16,
) CompileErr!void {
    const all = wc.prog.compact_guards;
    if (@as(usize, start) + len > all.len) return error.Unsupported;
    try fb.i32_const(1);
    try fb.local_set(sc.out);
    if (len == 0) return fb.local_get(sc.out);
    try fb.block();
    for (all[start..][0..len]) |cg| {
        try wwrites.emit_extract_cur_field(fb, cur, cg.off_a, cg.width_a);
        switch (cg.kind) {
            .membership => {
                try fb.local_tee(sc.val);
                try fb.const_op(64, wasm.op_i64_ge_u);
                try emit_skip_if(fb, sc.out);
                try fb.i64_const_u(cg.imm);
                try fb.get_op(sc.val, wasm.op_i64_shr_u);
                try fb.const_op(1, wasm.op_i64_and);
                try fb.emit_op(wasm.op_i64_eqz);
            },
            .limit_lt => try fb.const_op(cg.imm, wasm.op_i64_ge_u),
            .limit_ge => try fb.const_op(cg.imm, wasm.op_i64_lt_u),
            .rel_eq, .rel_ne, .rel_lt, .rel_le => {
                try fb.local_set(sc.val);
                try wwrites.emit_extract_cur_field(fb, cur, cg.off_b, cg.width_b);
                try fb.local_set(sc.rhs);
                try fb.bin_ll(sc.val, sc.rhs, switch (cg.kind) {
                    .rel_eq => wasm.op_i64_ne,
                    .rel_ne => wasm.op_i64_eq,
                    .rel_lt => wasm.op_i64_ge_u,
                    .rel_le => wasm.op_i64_gt_u,
                    else => unreachable,
                });
            },
        }
        try emit_skip_if(fb, sc.out);
    }
    try fb.end();
    try fb.local_get(sc.out);
}

pub fn emit_action_pre_guards(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    act: gpu_ir.GpuAction,
    hoisted: bool,
) CompileErr!void {
    const need_m = act.has_guard_mask and !hoisted;
    if (!need_m and act.compact_len == 0 and act.slow_guard == null) return;
    const sc: PredScratch = .{
        .val = t.tmp[0],
        .rhs = t.tmp[1],
        .pacc = t.tmp[2],
        .out = t.tmp_i32,
    };
    if (need_m) {
        try emit_mask_match(fb, wc.lanes, &t.cur_locals, act.guard_mask, act.guard_val);
        try fb.op_if_ret(wasm.op_i32_eqz, 0);
    }
    if (act.compact_len > 0) {
        try emit_compact_guards_check(
            wc,
            fb,
            &t.cur_locals,
            sc,
            act.compact_start,
            act.compact_len,
        );
        try fb.op_if_ret(wasm.op_i32_eqz, 0);
    }
    if (act.slow_guard) |sg| {
        if (sg >= wc.prog.rule_guards.len) return error.Unsupported;
        try emit_fast_pred_inline(
            wc,
            fb,
            &t.cur_locals,
            wc.prog.rule_guards[sg],
            sc,
            aot.status_bail,
        );
        try fb.op_if_ret(wasm.op_i32_eqz, 0);
    }
}

fn emit_write_base_os(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    keep: WordVal,
    set: WordVal,
) !void {
    for (0..wc.lanes) |ln| {
        try fb.local_get(wjit.param_ctx);
        const kp = mask_w32(wc.is_w32, ln, keep[ln]);
        const st = mask_w32(wc.is_w32, ln, set[ln]);
        if (kp == 0) try fb.i64_const_u(st) else {
            try fb.local_get(cur[ln]);
            try fb.i64_and_m(kp);
            if (st != 0) try fb.const_op(st, wasm.op_i64_or);
        }
        try fb.i64_store(3, wjit.off_os + @as(u32, @intCast(ln * 8)));
    }
}

pub fn compile_bit_rules(wc: *WasmCtx) CompileErr!?u32 {
    if (wc.prog.bit_rules.len == 0) return null;
    var fb = FuncBuilder.init(wc.gpa, 1);
    defer fb.deinit();
    var cur: [8]u32 = @splat(0);
    try init_cur_fn(wc, &fb, &cur);
    const rc_l = try fb.add_local(wasm.val_i32);
    const fast = rt_mask.prog_no_cons(wc.prog);
    for (wc.prog.bit_rules) |br| {
        try emit_mask_match(&fb, wc.lanes, &cur, br.guard_mask, br.guard_val);
        try fb.if_void();
        try emit_write_base_os(wc, &fb, &cur, br.write_keep, br.write_set);
        try fb.local_get(wjit.param_ctx);
        try fb.i32_const_u(br.action_id);
        try fb.i64_const_u(br.check_inv_mask);
        try fb.i64_const(1);
        if (wc.emit_cand_is_inline(fast)) try wjit.wemit.emit_push_mem_os(&fb, wc.lanes);
        try fb.call_check_ret(wc.emit_cand_fn(fast), rc_l);
        try fb.end();
    }
    try fb.i32_const(0);
    return try wc.mb.add_func(wc.ty_expand, &fb);
}

pub fn compile_delta_rule(wc: *WasmCtx, dr: gpu_ir.GpuDeltaRule) CompileErr!u32 {
    const p = wc.prog;
    if (dr.slow_start > p.rule_guards.len or dr.slow_len > p.rule_guards.len - dr.slow_start) {
        return error.Unsupported;
    }
    if (dr.update_start > p.rule_updates.len or
        dr.update_len > p.rule_updates.len - dr.update_start) return error.Unsupported;
    var fb = FuncBuilder.init(wc.gpa, 1);
    defer fb.deinit();
    var cur: [8]u32 = @splat(0);
    try init_cur_fn(wc, &fb, &cur);
    const sc = try alloc_scratch(&fb);
    var src_snap: [8]u32 = @splat(0);
    for (p.rule_updates[dr.update_start..][0..dr.update_len]) |u| {
        if (u == .sequence and u.sequence.write.from.source == .next) {
            for (0..wc.lanes) |ln| src_snap[ln] = try fb.add_local(wasm.val_i64);
            break;
        }
    }
    if (dr.compact_len > 0) {
        try emit_compact_guards_check(wc, &fb, &cur, sc, dr.compact_start, dr.compact_len);
        try fb.op_if_ret(wasm.op_i32_eqz, 0);
    }
    for (p.rule_guards[dr.slow_start..][0..dr.slow_len]) |fp| {
        try emit_fast_pred_inline(wc, &fb, &cur, fp, sc, aot.status_bail);
        try fb.op_if_ret(wasm.op_i32_eqz, 0);
    }
    try emit_write_base_os(wc, &fb, &cur, dr.rule.write_keep, dr.rule.write_set);
    for (p.rule_updates[dr.update_start..][0..dr.update_len]) |u| {
        try emit_rule_update(wc, &fb, &cur, &src_snap, sc, u);
    }
    const fast = rt_mask.prog_no_cons(p);
    try fb.local_get(wjit.param_ctx);
    try fb.i32_const_u(dr.rule.action_id);
    try fb.i64_const_u(dr.rule.check_inv_mask);
    try fb.i64_const(1);
    if (wc.emit_cand_is_inline(fast)) try wjit.wemit.emit_push_mem_os(&fb, wc.lanes);
    try fb.call(wc.emit_cand_fn(fast));
    return wc.mb.add_func(wc.ty_expand, &fb);
}

fn emit_rule_update(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    src_snap: *const [8]u32,
    sc: PredScratch,
    u: gpu_ir.GpuRuleUpdate,
) !void {
    switch (u) {
        .field => |fu| if (fu.condition) |cond| {
            try emit_fast_pred_inline(wc, fb, cur, cond, sc, aot.status_bail);
            try fb.if_void();
            try wwrites.emit_update_val(wc, fb, cur, sc.val, fu.field, fu.yes);
            try fb.else_op();
            try wwrites.emit_update_val(wc, fb, cur, sc.val, fu.field, fu.no);
            try fb.end();
        } else try wwrites.emit_update_val(wc, fb, cur, sc.val, fu.field, fu.yes),
        .conditional => |cw| {
            try emit_fast_pred_inline(wc, fb, cur, cw.condition, sc, aot.status_bail);
            try fb.if_void();
            try emit_masked_os(wc, fb, cur, cw.mask, cw.yes_keep, cw.yes_set);
            try fb.else_op();
            try emit_masked_os(wc, fb, cur, cw.mask, cw.no_keep, cw.no_set);
            try fb.end();
        },
        .sequence => |su| try wseq.emit_seq_delta_update(
            wc,
            fb,
            cur,
            src_snap,
            sc.val,
            sc.rhs,
            sc.pacc,
            su,
        ),
    }
}

fn emit_masked_os(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    mask: WordVal,
    keep: WordVal,
    set: WordVal,
) !void {
    for (0..wc.lanes) |ln| {
        const m = mask_w32(wc.is_w32, ln, mask[ln]);
        if (m == 0) continue;
        const d: u32 = wjit.off_os + @as(u32, @intCast(ln * 8));
        try fb.local_get(wjit.param_ctx);
        try fb.ld_off(wjit.param_ctx, d, true);
        try fb.const_op(~m, wasm.op_i64_and);
        try fb.local_get(cur[ln]);
        try fb.i64_and_m(mask_w32(wc.is_w32, ln, keep[ln]));
        const st = mask_w32(wc.is_w32, ln, set[ln]);
        if (st != 0) try fb.const_op(st, wasm.op_i64_or);
        try fb.emit_op(wasm.op_i64_or);
        try fb.i64_store(3, d);
    }
}

pub fn emit_logic_op(wc: *WasmCtx, fb: *FuncBuilder, t: *const TapeState, op: GpuOp, h: u32) !void {
    const v = t.tmp[0];
    switch (op) {
        .eq => {
            try fb.bin_ll(t.slot_locals[h - 2], t.slot_locals[h - 1], wasm.op_i64_eq);
            try fb.emit_op(wasm.op_i64_extend_i32_u);
            try fb.local_set(t.slot_locals[h - 2]);
        },
        .bool_not => {
            try fb.copy_local(v, t.slot_locals[h - 1]);
            try wops.emit_as_bool_bail(fb, t, v);
            try fb.get_const_op(v, 1, wasm.op_i64_xor);
            try fb.local_set(t.slot_locals[h - 1]);
        },
        .int_cmp => |cmp| {
            try wops.emit_as_int_bail(fb, t, t.slot_locals[h - 2]);
            try wops.emit_as_int_bail(fb, t, t.slot_locals[h - 1]);
            try fb.bin_ll(t.slot_locals[h - 2], t.slot_locals[h - 1], cmp_i64_op(cmp, true));
            try fb.emit_op(wasm.op_i64_extend_i32_u);
            try fb.local_set(t.slot_locals[h - 2]);
        },
        .int_in_range => |r| {
            try fb.copy_local(v, t.slot_locals[h - 1]);
            try wops.emit_as_int_bail(fb, t, v);
            if (r.lo > r.hi) try fb.i64_const(0) else {
                try fb.local_get(v);
                try fb.i64_const(r.lo);
                try fb.emit_op(wasm.op_i64_sub);
                try fb.const_op(@intCast(@as(i64, r.hi) - @as(i64, r.lo)), wasm.op_i64_le_u);
                try fb.emit_op(wasm.op_i64_extend_i32_u);
            }
            try fb.local_set(t.slot_locals[h - 1]);
        },
        .int_in_bit_mask => |m| {
            try fb.copy_local(v, t.slot_locals[h - 1]);
            try wops.emit_as_int_bail(fb, t, v);
            try fb.set_const(t.tmp[1], 0);
            try fb.local_get(v);
            try fb.i64_const(m.base);
            try fb.emit_op(wasm.op_i64_sub);
            try fb.local_tee(v);
            try fb.const_op(64, wasm.op_i64_lt_u);
            try fb.if_void();
            try fb.i64_const_u(m.mask);
            try fb.get_op(v, wasm.op_i64_shr_u);
            try fb.const_op(1, wasm.op_i64_and);
            try fb.local_set(t.tmp[1]);
            try fb.end();
            try fb.copy_local(t.slot_locals[h - 1], t.tmp[1]);
        },
        .int_in_slice => |r| try emit_int_in_slice(wc, fb, t, r, h),
        else => unreachable,
    }
}

fn emit_int_in_slice(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    r: ir.Range,
    h: u32,
) !void {
    const vals = wc.prog.values;
    if (r.start > vals.len or r.len > vals.len - r.start) return wops.emit_bail_ret(fb, t);
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    if (r.len <= 8) {
        const v = t.tmp[0];
        try fb.copy_local(v, t.slot_locals[h - 1]);
        try wops.emit_as_int_bail(fb, t, v);
        try fb.set_const(t.tmp[1], 0);
        try fb.block();
        for (vals[r.start..][0..r.len]) |code| {
            const iv = std.math.cast(i32, @as(i64, @bitCast(code))) orelse {
                try wops.emit_bail_ret(fb, t);
                break;
            };
            try fb.local_get(v);
            try fb.i64_const(iv);
            try fb.emit_op(wasm.op_i64_eq);
            try fb.if_void();
            try fb.set_const(t.tmp[1], 1);
            try fb.br(1);
            try fb.end();
        }
        try fb.end();
        return fb.copy_local(t.slot_locals[h - 1], t.tmp[1]);
    }
    try fb.local_get(wjit.param_ctx);
    try fb.i32_const_u(r.start);
    try fb.i32_const_u(r.len);
    try fb.local_get(t.slot_locals[h - 1]);
    try fb.ptr_add(wjit.param_ctx, wjit.off_scratch_out);
    const imp: u32 = @backingInt(wjit.Imp.int_in_slice);
    try wwrites.call_out_slot(fb, imp, t.slot_locals[h - 1], bc);
}

fn emit_div_mod_inline(fb: *FuncBuilder, t: *const TapeState, is_div: bool, h: u32) !void {
    assert(h >= 2);
    assert(t.ops.len > 0);
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    const a = t.slot_locals[h - 2];
    const b = t.slot_locals[h - 1];
    const q = t.tmp[0];
    const r = t.tmp[1];
    try wops.emit_as_int_bail(fb, t, a);
    try wops.emit_as_int_bail(fb, t, b);
    try fb.get_const_op(b, 0, wasm.op_i64_le_s);
    try fb.if_ret(bc);
    if (is_div) {
        // Branchless Euclidean floor division for b > 0:
        // q = trunc(a / b), r = a - q * b, res = q + (r >> 63).
        try fb.bin_ll(a, b, op_i64_div_s);
        try fb.local_set(q);
        try fb.local_get(a);
        try fb.bin_ll(q, b, wasm.op_i64_mul);
        try fb.emit_op(wasm.op_i64_sub);
        try fb.local_set(r);
        try fb.local_get(q);
        try fb.get_const_op(r, 63, wasm.op_i64_shr_s);
        try fb.emit_op(wasm.op_i64_add);
        try fb.local_set(a);
    } else {
        // Branchless Euclidean modulo for b > 0: r = rem_s(a, b), res = r + ((r >> 63) & b).
        try fb.bin_ll(a, b, op_i64_rem_s);
        try fb.local_set(r);
        try fb.local_get(r);
        try fb.get_const_op(r, 63, wasm.op_i64_shr_s);
        try fb.local_get(b);
        try fb.emit_op(wasm.op_i64_and);
        try fb.emit_op(wasm.op_i64_add);
        try fb.local_set(a);
    }
}

pub fn emit_arith_op(fb: *FuncBuilder, t: *const TapeState, op: GpuOp, h: u32) !void {
    switch (op) {
        .int_add, .int_sub, .int_mul => {
            try wops.emit_as_int_bail(fb, t, t.slot_locals[h - 2]);
            try wops.emit_as_int_bail(fb, t, t.slot_locals[h - 1]);
            try fb.bin_ll(t.slot_locals[h - 2], t.slot_locals[h - 1], switch (op) {
                .int_add => wasm.op_i64_add,
                .int_sub => wasm.op_i64_sub,
                .int_mul => wasm.op_i64_mul,
                else => unreachable,
            });
            try fb.local_set(t.tmp[0]);
            try wops.emit_as_int_bail(fb, t, t.tmp[0]);
            try fb.copy_local(t.slot_locals[h - 2], t.tmp[0]);
        },
        .int_neg => {
            try wops.emit_as_int_bail(fb, t, t.slot_locals[h - 1]);
            try fb.i64_const(0);
            try fb.get_op(t.slot_locals[h - 1], wasm.op_i64_sub);
            try fb.local_set(t.tmp[0]);
            try wops.emit_as_int_bail(fb, t, t.tmp[0]);
            try fb.copy_local(t.slot_locals[h - 1], t.tmp[0]);
        },
        .int_div_floor, .int_mod => try emit_div_mod_inline(fb, t, op == .int_div_floor, h),
        else => unreachable,
    }
}

pub fn emit_set_op(fb: *FuncBuilder, t: *const TapeState, op: GpuOp, h: u32) !void {
    switch (op) {
        .set_union, .set_inter => {
            const opc = if (op == .set_union) wasm.op_i64_or else wasm.op_i64_and;
            try fb.bin_ll(t.slot_locals[h - 2], t.slot_locals[h - 1], opc);
        },
        .set_diff, .set_subseteq => {
            try fb.local_get(t.slot_locals[h - 2]);
            try fb.get_const_op(t.slot_locals[h - 1], @bitCast(@as(i64, -1)), wasm.op_i64_xor);
            try fb.emit_op(wasm.op_i64_and);
            if (op == .set_subseteq) {
                try fb.emit_op(wasm.op_i64_eqz);
                try fb.emit_op(wasm.op_i64_extend_i32_u);
            }
        },
        .set_card => try fb.get_op(t.slot_locals[h - 1], wasm.op_i64_popcnt),
        else => unreachable,
    }
    try fb.local_set(t.slot_locals[if (op == .set_card) h - 1 else h - 2]);
}
