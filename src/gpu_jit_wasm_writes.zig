//! Field reads/writes, out-state updates, candidate emit, host calls, and runtime helpers
//! for `gpu_jit_wasm.zig`. Exact parity with `gpu_jit_lower_{read,write,seq}.zig`.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const wasm = @import("wasm_asm.zig");
const wjit = @import("gpu_jit_wasm.zig");
const wops = @import("gpu_jit_wasm_ops.zig");

const CompileErr = wjit.CompileErr;
const FuncBuilder = wasm.FuncBuilder;
const GpuOp = gpu_ir.GpuOp;
const TapeState = wjit.TapeState;
const WasmCtx = wjit.WasmCtx;
const WordVal = gpu_ir.WordVal;
const ctx_p = wjit.param_ctx;

pub fn emit_load_cur_lanes(
    fb: *FuncBuilder,
    ptr_l: u32,
    lanes: u8,
    is_w32: bool,
    cur: *[8]u32,
) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        try fb.ld_off(ptr_l, @intCast(ln * 8), true);
        if (is_w32 and ln == 0) try fb.i64_and_m(std.math.maxInt(u32));
        try fb.local_set(cur[ln]);
    }
}

pub fn emit_extract_cur_field(fb: *FuncBuilder, cur: *const [8]u32, off: u16, wd: u8) !void {
    assert(wd <= 64);
    if (wd == 0) return fb.i64_const(0);
    const ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    try fb.local_get(cur[ln]);
    try fb.i64_sh_op(sh, wasm.op_i64_shr_u);
    if (@as(u32, sh) + wd > 64) {
        try fb.local_get(cur[ln + 1]);
        try fb.i64_sh_op(@intCast(64 - @as(u32, sh)), wasm.op_i64_shl);
        try fb.emit_op(wasm.op_i64_or);
    }
    if (wd < 64) try fb.i64_and_m(ir.mask64(wd));
}

pub fn emit_extract_ptr_field(fb: *FuncBuilder, ptr_l: u32, off: u16, wd: u8) !void {
    assert(wd <= 64);
    if (wd == 0) return fb.i64_const(0);
    const d: u32 = @as(u32, off >> 6) * 8;
    const sh: u6 = @truncate(off);
    try fb.ld_off(ptr_l, d, true);
    try fb.i64_sh_op(sh, wasm.op_i64_shr_u);
    if (@as(u32, sh) + wd > 64) {
        try fb.ld_off(ptr_l, d + 8, true);
        try fb.i64_sh_op(@intCast(64 - @as(u32, sh)), wasm.op_i64_shl);
        try fb.emit_op(wasm.op_i64_or);
    }
    if (wd < 64) try fb.i64_and_m(ir.mask64(wd));
}

pub fn call_out_slot(fb: *FuncBuilder, imp: u32, slot: u32, bc: i32) !void {
    try fb.call(imp);
    try fb.if_ret(bc);
    try fb.ld_set(slot, ctx_p, wjit.off_scratch_out, true);
}

fn emit_check_oa_field(fb: *FuncBuilder, t: *const TapeState, off: u16, wd: u8) !void {
    const d: u32 = @as(u32, off >> 6) * 8;
    const sh: u6 = @truncate(off);
    const m = ir.mask64(wd);
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    try fb.ld_off(ctx_p, wjit.off_oa + d, true);
    try fb.const_op(m << sh, wasm.op_i64_and);
    try fb.const_op(m << sh, wasm.op_i64_ne);
    try fb.if_ret(bc);
    if (@as(u32, sh) + wd > 64) {
        const hi_m = m >> @intCast(64 - @as(u32, sh));
        try fb.ld_off(ctx_p, wjit.off_oa + d + 8, true);
        try fb.const_op(hi_m, wasm.op_i64_and);
        try fb.const_op(hi_m, wasm.op_i64_ne);
        try fb.if_ret(bc);
    }
}

pub fn emit_read_field_core(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    r: ir.FieldRead,
    h: u32,
) !void {
    const f = r.field;
    if (@as(u32, f.offset) + f.width > wc.prog.total_bits or f.width > 64) {
        return wops.emit_bail_ret(fb, t);
    }
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    const dst = t.tmp[0];
    if (f.width == 0) {
        if (r.source == .next) {
            if (t.is_action) {
                if (f.assignment) |s| {
                    try fb.ld_off(ctx_p, wjit.off_lg, true);
                    try fb.const_op(@as(u64, 1) << s, wasm.op_i64_and);
                    try fb.op_if_ret(wasm.op_i64_eqz, bc);
                }
            } else {
                try fb.get_op(wjit.param_nx, wasm.op_i32_eqz);
                try fb.if_ret(1);
            }
        }
        try fb.i64_const(0);
    } else if (r.source == .current) {
        try emit_extract_cur_field(fb, &t.cur_locals, f.offset, f.width);
    } else if (t.is_action) {
        try emit_check_oa_field(fb, t, f.offset, f.width);
        try fb.ptr_add(ctx_p, wjit.off_os);
        try fb.local_set(t.tmp_i32);
        try emit_extract_ptr_field(fb, t.tmp_i32, f.offset, f.width);
    } else {
        try fb.get_op(wjit.param_nx, wasm.op_i32_eqz);
        try fb.if_ret(1);
        try emit_extract_ptr_field(fb, wjit.param_nx, f.offset, f.width);
    }
    try fb.local_set(dst);
    const mw = ir.mask64(f.width);
    if (f.max_code < mw) {
        try fb.get_const_op(dst, f.max_code, wasm.op_i64_gt_u);
        try fb.if_ret(bc);
    }
    if (f.int_base) |base| {
        const mr = @min(f.max_code, mw);
        if (mr > std.math.maxInt(u32)) {
            try fb.get_const_op(dst, std.math.maxInt(u32), wasm.op_i64_gt_u);
            try fb.if_ret(bc);
        }
        if (base != 0) {
            try fb.local_get(dst);
            try fb.i64_const(base);
            try fb.emit_op(wasm.op_i64_add);
            try fb.local_set(dst);
        }
        if (@as(i64, base) + @as(i64, @intCast(@min(mr, std.math.maxInt(u32)))) >
            std.math.maxInt(i32)) try wops.emit_as_int_bail(fb, t, dst);
    }
    try fb.copy_local(t.slot_locals[h], dst);
}

pub fn emit_zero_action_ctx(fb: *FuncBuilder, lanes: u8, t: *const TapeState) CompileErr!void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        const d: u32 = @intCast(ln * 8);
        try fb.st_zero(ctx_p, wjit.off_os + d, true);
        try fb.st_zero(ctx_p, wjit.off_oa + d, true);
    }
    try fb.st_zero(ctx_p, wjit.off_lg, true);
    try fb.st_zero(ctx_p, wjit.off_lm, true);
    try fb.st_zero(ctx_p, wjit.off_ath, false);
    try fb.st_zero(ctx_p, wjit.off_emit_cnt, false);
    try fb.set_const(t.lm_local, 0);
    try fb.i32_const(0);
    try fb.local_set(t.ath_local);
}

pub fn emit_action_tail_check(fb: *FuncBuilder, lanes: u8, t: *const TapeState) CompileErr!void {
    assert(t.is_action);
    assert(lanes >= 1);
    assert(lanes <= 8);
    try fb.ld_off(ctx_p, wjit.off_emit_cnt, false);
    try fb.emit_op(wasm.op_i32_eqz);
    try fb.if_void();
    try fb.ld_off(ctx_p, wjit.off_lg, true);
    for (0..lanes) |ln| {
        try fb.ld_off(ctx_p, wjit.off_oa + @as(u32, @intCast(ln * 8)), true);
        try fb.emit_op(wasm.op_i64_or);
    }
    try fb.const_op(0, wasm.op_i64_ne);
    try fb.if_ret(aot.status_bail);
    try fb.end();
    try fb.i32_const(0);
    try fb.ret();
}

/// Writes `val_l & mask` into `ctx.os[ln]` with `ctx.oa[ln]` conflict/patch validation.
pub fn emit_write_lane(
    fb: *FuncBuilder,
    t: *const TapeState,
    ln: usize,
    mask: u64,
    val_l: u32,
    patch: bool,
) !void {
    assert(ln < 8);
    assert(mask != 0);
    const oa_t = t.tmp[2];
    const os_t = t.tmp[3];
    const ov_t = t.tmp[4];
    const d: u32 = @intCast(ln * 8);
    try fb.ld_set(oa_t, ctx_p, wjit.off_oa + d, true);
    try fb.ld_set(os_t, ctx_p, wjit.off_os + d, true);
    try fb.get_const_op(oa_t, mask, wasm.op_i64_and);
    if (patch) try fb.const_op(mask, wasm.op_i64_ne) else {
        try fb.local_tee(ov_t);
        try fb.get_op(val_l, wasm.op_i64_and);
        try fb.bin_ll(ov_t, os_t, wasm.op_i64_and);
        try fb.emit_op(wasm.op_i64_ne);
    }
    try fb.if_ret(aot.status_bail);
    try fb.local_get(ctx_p);
    if (mask != std.math.maxInt(u64)) {
        try fb.get_const_op(os_t, ~mask, wasm.op_i64_and);
        try fb.get_const_op(val_l, mask, wasm.op_i64_and);
        try fb.emit_op(wasm.op_i64_or);
    } else try fb.local_get(val_l);
    try fb.i64_store(3, wjit.off_os + d);
    try fb.local_get(ctx_p);
    try fb.get_const_op(oa_t, mask, wasm.op_i64_or);
    try fb.i64_store(3, wjit.off_oa + d);
}

fn emit_os_merge(fb: *FuncBuilder, d: u32, m: u64, val_l: u32, sh: u6, right: bool) !void {
    try fb.local_get(ctx_p);
    try fb.ld_off(ctx_p, d, true);
    try fb.const_op(~m, wasm.op_i64_and);
    try fb.local_get(val_l);
    try fb.i64_sh_op(sh, if (right) wasm.op_i64_shr_u else wasm.op_i64_shl);
    try fb.const_op(m, wasm.op_i64_and);
    try fb.emit_op(wasm.op_i64_or);
    try fb.i64_store(3, d);
}

/// Unchecked field write into `ctx.os` for `delta_rules`. Leaves `val_l` untouched.
pub fn emit_setf_os(fb: *FuncBuilder, off: u16, width: u8, val_l: u32) !void {
    assert(width <= 64);
    if (width == 0) return;
    const d0: u32 = wjit.off_os + @as(u32, off >> 6) * 8;
    const sh: u6 = @truncate(off);
    const m = ir.mask64(width);
    if (@as(u32, sh) + width <= 64) {
        if (sh == 0 and width == 64) return fb.st_local(ctx_p, d0, val_l, true);
        return emit_os_merge(fb, d0, m << sh, val_l, sh, false);
    }
    const rem: u6 = @intCast(64 - @as(u32, sh));
    try emit_os_merge(fb, d0, m << sh, val_l, sh, false);
    try emit_os_merge(fb, d0 + 8, m >> rem, val_l, rem, true);
}

fn ret_bail(fb: *FuncBuilder) !void {
    try fb.i32_const(aot.status_bail);
    try fb.ret();
}

pub fn emit_update_val(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    val_l: u32,
    f: ir.Field,
    uv: ir.UpdateValue,
) !void {
    const kb = gpu_ir.kind_bits(wc.prog.word_kind);
    if (uv == .keep) return;
    if (f.width > 64 or f.offset > kb or f.width > kb - f.offset) return ret_bail(fb);
    switch (uv) {
        .keep => {},
        .constant => |cv| {
            if (cv > ir.mask64(f.width)) return ret_bail(fb);
            try fb.set_const(val_l, cv);
            try emit_setf_os(fb, f.offset, f.width, val_l);
        },
        .copy => |src| try emit_update_cd(wc, fb, cur, val_l, f, src, 0, true),
        .delta => |d| try emit_update_cd(wc, fb, cur, val_l, f, d.source, d.step, false),
    }
}

fn emit_update_cd(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    val_l: u32,
    f: ir.Field,
    src: ir.Field,
    step: i8,
    is_copy: bool,
) !void {
    const kb = gpu_ir.kind_bits(wc.prog.word_kind);
    if (src.width > 64 or src.offset > kb or src.width > kb - src.offset) return ret_bail(fb);
    const lim = @min(f.max_code, ir.mask64(f.width));
    const same = if (src.int_base) |a|
        (if (f.int_base) |b| a == b else false)
    else
        f.int_base == null;
    if (is_copy and same) {
        try emit_extract_cur_field(fb, cur, src.offset, src.width);
        try fb.local_set(val_l);
        if (lim < std.math.maxInt(u64)) {
            try fb.get_const_op(val_l, lim, wasm.op_i64_gt_u);
            try fb.if_ret(aot.status_bail);
        }
        return emit_setf_os(fb, f.offset, f.width, val_l);
    }
    const sb = src.int_base orelse return ret_bail(fb);
    const fb_base = f.int_base orelse return ret_bail(fb);
    if (f.max_code > std.math.maxInt(i64) or src.width >= 63) return ret_bail(fb);
    try emit_extract_cur_field(fb, cur, src.offset, src.width);
    try fb.local_set(val_l);
    if (is_copy and src.max_code < ir.mask64(src.width)) {
        try fb.get_const_op(val_l, src.max_code, wasm.op_i64_gt_u);
        try fb.if_ret(aot.status_bail);
    }
    const bias: i64 = @as(i64, sb) + @as(i64, step) - @as(i64, fb_base);
    if (bias != 0) {
        try fb.local_get(val_l);
        try fb.i64_const(bias);
        try fb.emit_op(wasm.op_i64_add);
        try fb.local_set(val_l);
    }
    try fb.get_const_op(val_l, lim, wasm.op_i64_gt_u);
    try fb.if_ret(aot.status_bail);
    try emit_setf_os(fb, f.offset, f.width, val_l);
}

pub fn emit_write_op(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    op: GpuOp,
    h: u32,
) CompileErr!void {
    assert(h <= common.max_stack);
    switch (op) {
        .assign_field => |f| try emit_write_field(wc, fb, t, f, h, false),
        .patch_field => |f| try emit_write_field(wc, fb, t, f, h, true),
        .or_bit => |b| try emit_const_bit(wc, fb, t, b, 1, false),
        .clear_bit => |b| try emit_const_bit(wc, fb, t, b, 0, false),
        .patch_bit_set => |b| try emit_const_bit(wc, fb, t, b, 1, true),
        .patch_bit_clear => |b| try emit_const_bit(wc, fb, t, b, 0, true),
        .unchanged => |m| try emit_mask_lanes(wc, fb, t, m, true),
        .copy_unchanged => |cu| {
            try emit_mask_lanes(wc, fb, t, cu.mask, true);
            try emit_or_lg(fb, cu.logical);
        },
        .mark_assigned => |a| try emit_or_lg(fb, @as(u64, 1) << a),
        .write_zero_mask => |m| try emit_mask_lanes(wc, fb, t, m, false),
        .emit_state => try emit_emit_state(wc, fb, t, null),
        .emit_state_mult => try emit_emit_state(wc, fb, t, h - 1),
        .host_eval_scalar => |rid| try emit_host_call(wc, fb, t, rid, h),
        .host_write_place => |rid| try emit_host_call(wc, fb, t, rid, null),
        else => unreachable,
    }
}

fn emit_or_lg(fb: *FuncBuilder, m: u64) !void {
    if (m == 0) return;
    try fb.local_get(ctx_p);
    try fb.ld_off(ctx_p, wjit.off_lg, true);
    try fb.const_op(m, wasm.op_i64_or);
    try fb.i64_store(3, wjit.off_lg);
}

fn emit_write_field(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    f: ir.Field,
    h: u32,
    patch: bool,
) !void {
    if (@as(u32, f.offset) + f.width > wc.prog.total_bits or f.width > 64) {
        return wops.emit_bail_ret(fb, t);
    }
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    const raw_l = t.tmp[0];
    const sh_l = t.tmp[1];
    try fb.copy_local(raw_l, t.slot_locals[h - 1]);
    const lim = @min(f.max_code, ir.mask64(f.width));
    if (f.int_base) |base| {
        try wops.emit_as_int_bail(fb, t, raw_l);
        if (base != 0) {
            try fb.local_get(raw_l);
            try fb.i64_const(base);
            try fb.emit_op(wasm.op_i64_sub);
            try fb.local_set(raw_l);
        }
        if (lim >= 0x8000_0000_0000_0000) {
            try fb.get_const_op(raw_l, 0, wasm.op_i64_lt_s);
            try fb.if_ret(bc);
        }
    }
    if (lim < std.math.maxInt(u64)) {
        try fb.get_const_op(raw_l, lim, wasm.op_i64_gt_u);
        try fb.if_ret(bc);
    }
    if (f.width > 0) try emit_wf_lanes(wc, fb, t, f, raw_l, sh_l, patch);
    if (f.assignment) |a| try emit_or_lg(fb, @as(u64, 1) << a);
}

fn emit_wf_lanes(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    f: ir.Field,
    raw_l: u32,
    sh_l: u32,
    patch: bool,
) !void {
    const ln: usize = f.offset >> 6;
    const sh: u6 = @truncate(f.offset);
    const m = ir.mask64(f.width);
    if (((m << sh) & ~wc.prog.state_mask[ln]) != 0) return wops.emit_bail_ret(fb, t);
    try fb.local_get(raw_l);
    try fb.i64_sh_op(sh, wasm.op_i64_shl);
    try fb.local_set(sh_l);
    try emit_write_lane(fb, t, ln, m << sh, sh_l, patch);
    if (@as(u32, sh) + f.width > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        if (((m >> rem) & ~wc.prog.state_mask[ln + 1]) != 0) return wops.emit_bail_ret(fb, t);
        try fb.local_get(raw_l);
        try fb.i64_sh_op(rem, wasm.op_i64_shr_u);
        try fb.local_set(sh_l);
        try emit_write_lane(fb, t, ln + 1, m >> rem, sh_l, patch);
    }
}

fn emit_const_bit(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    bit: u16,
    v: u1,
    p: bool,
) !void {
    if (bit >= wc.prog.total_bits) return wops.emit_bail_ret(fb, t);
    const ln: usize = bit >> 6;
    const m: u64 = @as(u64, 1) << @as(u6, @truncate(bit));
    if ((m & ~wc.prog.state_mask[ln]) != 0) return wops.emit_bail_ret(fb, t);
    try fb.set_const(t.tmp[1], if (v == 1) m else 0);
    try emit_write_lane(fb, t, ln, m, t.tmp[1], p);
}

fn emit_mask_lanes(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    mask: WordVal,
    comptime cur: bool,
) !void {
    for (0..wc.lanes) |ln| {
        if (mask[ln] == 0) continue;
        if ((mask[ln] & ~wc.prog.state_mask[ln]) != 0) return wops.emit_bail_ret(fb, t);
        if (cur) try fb.local_get(t.cur_locals[ln]) else try fb.i64_const(0);
        try fb.local_set(t.tmp[1]);
        try emit_write_lane(fb, t, ln, mask[ln], t.tmp[1], false);
    }
}

fn emit_emit_state(wc: *WasmCtx, fb: *FuncBuilder, t: *const TapeState, mult_slot: ?u32) !void {
    assert(t.is_action);
    const mult_l = t.tmp[0];
    if (mult_slot) |ms| {
        try fb.local_get(t.slot_locals[ms]);
        try fb.local_tee(mult_l);
        try fb.const_op(0, wasm.op_i64_ne);
        try fb.if_void();
    }
    for (0..wc.lanes) |ln| {
        try fb.ld_off(ctx_p, wjit.off_oa + @as(u32, @intCast(ln * 8)), true);
        try fb.const_op(wc.prog.state_mask[ln], wasm.op_i64_ne);
        try fb.if_ret(aot.status_bail);
    }
    if (wc.prog.required_assignments != 0) {
        try fb.ld_off(ctx_p, wjit.off_lg, true);
        try fb.const_op(wc.prog.required_assignments, wasm.op_i64_and);
        try fb.const_op(wc.prog.required_assignments, wasm.op_i64_ne);
        try fb.if_ret(aot.status_bail);
    }
    try fb.local_get(ctx_p);
    try fb.i32_const_u(t.aid);
    try fb.i64_const_u(t.im);
    if (mult_slot != null) try fb.local_get(mult_l) else try fb.i64_const(1);
    try fb.call_check_ret(wjit.cand_imp(wc.lanes, t.skip_cons), t.tmp_i32);
    try fb.local_get(ctx_p);
    try fb.ld_off(ctx_p, wjit.off_emit_cnt, false);
    try fb.i32_const(1);
    try fb.emit_op(wasm.op_i32_add);
    try fb.i32_store(2, wjit.off_emit_cnt);
    if (mult_slot != null) try fb.end();
}

fn emit_host_call(wc: *WasmCtx, fb: *FuncBuilder, t: *const TapeState, rid: u16, out: ?u32) !void {
    if (rid >= wc.prog.host_regions.len) return wops.emit_bail_ret(fb, t);
    try fb.local_get(ctx_p);
    try fb.local_get(t.cur_ptr);
    try fb.i32_const_u(rid);
    try fb.i32_const(if (out != null) 0 else 1);
    if (out != null) try fb.ptr_add(ctx_p, wjit.off_scratch_out) else try fb.i32_const(0);
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    if (out) |s| try call_out_slot(fb, @backingInt(wjit.Imp.host_eval), t.slot_locals[s], bc) else {
        try fb.call(@backingInt(wjit.Imp.host_eval));
        try fb.if_ret(bc);
    }
}

fn emit_src_ptr(fb: *FuncBuilder, t: *const TapeState, src: ir.StateSource) !u32 {
    if (src == .current) {
        try fb.copy_local(t.tmp_i32, t.cur_ptr);
        return 0;
    }
    if (t.is_action) {
        try fb.ptr_add(ctx_p, wjit.off_os);
        try fb.local_set(t.tmp_i32);
        return 1;
    }
    try fb.get_op(wjit.param_nx, wasm.op_i32_eqz);
    try fb.if_ret(1);
    try fb.copy_local(t.tmp_i32, wjit.param_nx);
    return 0;
}

fn emit_seq_lh(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    r: ir.SequenceRead,
    h: u32,
    head: bool,
) !void {
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    if (r.layout >= wc.prog.sequences.len) return wops.emit_bail_ret(fb, t);
    const seq = wc.prog.sequences[r.layout];
    try emit_read_field_core(wc, fb, t, .{ .field = seq.len, .source = r.source }, h);
    if (head) {
        try fb.get_op(t.slot_locals[h], wasm.op_i64_eqz);
        try fb.if_ret(bc);
    }
    try fb.get_const_op(t.slot_locals[h], seq.capacity, wasm.op_i64_gt_u);
    try fb.if_ret(bc);
    if (head) try emit_read_field_core(wc, fb, t, .{ .field = seq.first, .source = r.source }, h);
}

fn emit_idx_op(fb: *FuncBuilder, t: *const TapeState, op: GpuOp, h: u32, bc: i32) !void {
    const src = if (op == .seq_index) op.seq_index.source else op.fcn_index.source;
    const lay = if (op == .seq_index) op.seq_index.layout else op.fcn_index.layout;
    const coa = try emit_src_ptr(fb, t, src);
    try fb.local_get(ctx_p);
    try fb.local_get(t.tmp_i32);
    try fb.i32_const_u(lay);
    try fb.i32_const_u(coa);
    try fb.local_get(t.slot_locals[h - 1]);
    try fb.ptr_add(ctx_p, wjit.off_scratch_out);
    const imp = if (op == .seq_index) wjit.Imp.seq_index else wjit.Imp.fcn_index;
    try call_out_slot(fb, @backingInt(imp), t.slot_locals[h - 1], bc);
}

pub fn emit_helper_op(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    op: GpuOp,
    h: u32,
) !void {
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    switch (op) {
        .seq_len => |r| try emit_seq_lh(wc, fb, t, r, h, false),
        .seq_head => |r| try emit_seq_lh(wc, fb, t, r, h, true),
        .seq_index, .fcn_index => try emit_idx_op(fb, t, op, h, bc),
        .seq_tail, .seq_copy => |sw| {
            const coa = try emit_src_ptr(fb, t, sw.from.source);
            try fb.local_get(ctx_p);
            try fb.local_get(t.tmp_i32);
            try fb.i32_const_u(sw.from.layout);
            try fb.i32_const_u(sw.to);
            try fb.i32_const_u(coa);
            try fb.i32_const_u(@intFromBool(sw.patch));
            try fb.call(@backingInt(if (op == .seq_tail) wjit.Imp.seq_tail else wjit.Imp.seq_copy));
            try fb.if_ret(bc);
        },
        .seq_append => |sw| {
            const coa = try emit_src_ptr(fb, t, sw.from.source);
            try fb.local_get(ctx_p);
            try fb.local_get(t.tmp_i32);
            try fb.i32_const_u(sw.from.layout);
            try fb.i32_const_u(sw.to);
            try fb.local_get(t.slot_locals[h - 1]);
            try fb.i32_const_u(coa | (@as(u32, @intFromBool(sw.patch)) << 1));
            try fb.call(@backingInt(wjit.Imp.seq_append));
            try fb.if_ret(bc);
        },
        .except_update => |lay| {
            try fb.local_get(ctx_p);
            try fb.i32_const_u(lay);
            try fb.local_get(t.slot_locals[h - 2]);
            try fb.local_get(t.slot_locals[h - 1]);
            try fb.call(@backingInt(wjit.Imp.except_update));
            try fb.if_ret(bc);
        },
        .lut_lookup => |r| {
            if (r.start > wc.prog.values.len or r.len > wc.prog.values.len - r.start) {
                return wops.emit_bail_ret(fb, t);
            }
            try fb.local_get(ctx_p);
            try fb.i32_const_u(r.start);
            try fb.i32_const_u(r.len);
            try fb.local_get(t.slot_locals[h - 1]);
            try fb.ptr_add(ctx_p, wjit.off_scratch_out);
            try call_out_slot(fb, @backingInt(wjit.Imp.lut_lookup), t.slot_locals[h - 1], bc);
        },
        .patch_bit_set_dyn => {
            try fb.local_get(ctx_p);
            try fb.local_get(t.slot_locals[h - 1]);
            try fb.call(@backingInt(wjit.Imp.patch_bit_set_dyn));
            try fb.if_ret(bc);
        },
        else => unreachable,
    }
}

pub fn emit_op_tail(wc: *WasmCtx, fb: *FuncBuilder, t: *const TapeState, op: GpuOp, h: u32) !void {
    switch (op) {
        .seq_len, .seq_head, .seq_index, .seq_tail, .seq_append, .seq_copy => {
            try emit_helper_op(wc, fb, t, op, h);
        },
        .fcn_index, .except_update, .lut_lookup, .patch_bit_set_dyn => {
            try emit_helper_op(wc, fb, t, op, h);
        },
        .assign_field, .patch_field, .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => {
            try emit_write_op(wc, fb, t, op, h);
        },
        .unchanged, .copy_unchanged, .mark_assigned, .write_zero_mask => {
            try emit_write_op(wc, fb, t, op, h);
        },
        .emit_state, .emit_state_mult, .host_eval_scalar, .host_write_place => {
            try emit_write_op(wc, fb, t, op, h);
        },
        else => return error.Unsupported,
    }
}

pub fn emit_set_elem(
    fb: *FuncBuilder,
    t: *const TapeState,
    op: GpuOp,
    dom: ir.IntRange,
    h: u32,
) !void {
    if (dom.lo > dom.hi or @as(i64, dom.hi) - @as(i64, dom.lo) >= 64) {
        return wops.emit_bail_ret(fb, t);
    }
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    const v = t.tmp[0];
    try fb.copy_local(v, t.slot_locals[h - 1]);
    try wops.emit_as_int_bail(fb, t, v);
    try fb.local_get(v);
    try fb.i64_const(dom.lo);
    try fb.emit_op(wasm.op_i64_sub);
    try fb.local_tee(v);
    try fb.const_op(
        @intCast(@as(i64, dom.hi) - @as(i64, dom.lo)),
        if (op == .set_add_int) wasm.op_i64_gt_u else wasm.op_i64_le_u,
    );
    if (op == .set_add_int) {
        try fb.if_ret(bc);
        try fb.local_get(t.slot_locals[h - 2]);
        try fb.i64_const(1);
        try fb.get_op(v, wasm.op_i64_shl);
        try fb.emit_op(wasm.op_i64_or);
        return fb.local_set(t.slot_locals[h - 2]);
    }
    if (op == .set_bit_test) {
        try fb.set_const(t.tmp[1], 0);
        try fb.if_void();
        try fb.bin_ll(t.slot_locals[h - 2], v, wasm.op_i64_shr_u);
        try fb.const_op(1, wasm.op_i64_and);
        try fb.local_set(t.tmp[1]);
        try fb.end();
        return fb.copy_local(t.slot_locals[h - 2], t.tmp[1]);
    }
    try fb.if_void();
    try fb.local_get(t.slot_locals[h - 2]);
    try fb.i64_const(1);
    try fb.get_op(v, wasm.op_i64_shl);
    try fb.const_op(@bitCast(@as(i64, -1)), wasm.op_i64_xor);
    try fb.emit_op(wasm.op_i64_and);
    try fb.local_set(t.slot_locals[h - 2]);
    try fb.end();
}
