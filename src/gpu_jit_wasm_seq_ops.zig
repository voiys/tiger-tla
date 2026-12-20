//! Inline `seq_tail`, `seq_append`, and `seq_copy` lowering for `cap <= 8` in actions.
//! Exact parity with `gpu_jit_rt_ops.jit_seq_{tail,append,copy}` and `gpu_jit_rt_fields.zig`.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const rt_fields = @import("gpu_jit_rt_fields.zig");
const wasm = @import("wasm_asm.zig");
const wjit = @import("gpu_jit_wasm.zig");
const wops = @import("gpu_jit_wasm_ops.zig");
const wwrites = @import("gpu_jit_wasm_writes.zig");

const max_inline_cap: u16 = 8;
const FuncBuilder = wasm.FuncBuilder;
const GpuOp = gpu_ir.GpuOp;
const GpuProgram = gpu_ir.GpuProgram;
const TapeState = wjit.TapeState;
const WasmCtx = wjit.WasmCtx;

fn field_ok(prog: *const GpuProgram, f: ir.Field) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    return f.width <= 64 and @as(u32, f.offset) + f.width <= prog.total_bits;
}

fn field_in_mask(prog: *const GpuProgram, f: ir.Field) bool {
    if (!field_ok(prog, f)) return false;
    if (f.width == 0) return true;
    const ln: usize = f.offset >> 6;
    const sh: u6 = @truncate(f.offset);
    const m = ir.mask64(f.width);
    if (((m << sh) & ~prog.state_mask[ln]) != 0) return false;
    if (@as(u32, sh) + f.width > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        if (((m >> rem) & ~prog.state_mask[ln + 1]) != 0) return false;
    }
    return true;
}

fn seqs_inline_ok(prog: *const GpuProgram, from_l: u32, to_l: u32, is_append: bool) bool {
    if (from_l >= prog.sequences.len or to_l >= prog.sequences.len) return false;
    const src = prog.sequences[from_l];
    const dst = prog.sequences[to_l];
    if (src.capacity > max_inline_cap or dst.capacity > max_inline_cap) return false;
    if (!field_ok(prog, src.len) or !field_in_mask(prog, dst.len)) return false;
    if (is_append and !field_ok(prog, dst.first)) return false;
    for (0..src.capacity) |i| {
        const sf = rt_fields.seq_elem_field(src, @intCast(i)) orelse return false;
        if (!field_ok(prog, sf)) return false;
    }
    for (0..dst.capacity) |i| {
        const df = rt_fields.seq_elem_field(dst, @intCast(i)) orelse return false;
        if (!field_in_mask(prog, df)) return false;
    }
    return true;
}

pub fn can_inline_seq(prog: *const GpuProgram, op: GpuOp) bool {
    assert(prog.vars.len > 0);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    return switch (op) {
        .seq_tail, .seq_copy => |sw| seqs_inline_ok(prog, sw.from.layout, sw.to, false),
        .seq_append => |sw| seqs_inline_ok(prog, sw.from.layout, sw.to, true),
        else => false,
    };
}

fn copy_lanes(fb: *FuncBuilder, lanes: u8, dst: *const [8]u32, src: *const [8]u32) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| try fb.copy_local(dst[ln], src[ln]);
}

fn emit_read_src_len(
    fb: *FuncBuilder,
    t: *const TapeState,
    src_words: *const [8]u32,
    f: ir.Field,
    check_oa: bool,
    len_l: u32,
) !void {
    assert(f.width <= 64);
    if (f.width == 0) {
        try fb.set_const(len_l, 0);
    } else {
        if (check_oa) try wwrites.emit_check_oa_field(fb, t, f.offset, f.width);
        try wwrites.emit_extract_cur_field(fb, src_words, f.offset, f.width);
        try fb.local_set(len_l);
    }
    try wwrites.emit_decode_field_val(fb, t, f, len_l, aot.status_bail);
}

fn emit_write_field_lanes(
    fb: *FuncBuilder,
    t: *const TapeState,
    f: ir.Field,
    raw_l: u32,
    zero: bool,
    patch: bool,
) !void {
    assert(f.width <= 64);
    if (f.width == 0) return;
    const sh_l = t.tmp[3];
    const ln: usize = f.offset >> 6;
    const sh: u6 = @truncate(f.offset);
    const m = ir.mask64(f.width);
    if (zero) {
        try fb.set_const(sh_l, 0);
    } else {
        try fb.local_get(raw_l);
        try fb.i64_sh_op(sh, wasm.op_i64_shl);
        try fb.local_set(sh_l);
    }
    try wwrites.emit_write_lane_locs(
        fb,
        t,
        &t.seq_tmp_os,
        &t.seq_tmp_oa,
        ln,
        m << sh,
        sh_l,
        patch,
    );
    if (@as(u32, sh) + f.width > 64) {
        const rem: u6 = @intCast(64 - @as(u32, sh));
        if (!zero) {
            try fb.local_get(raw_l);
            try fb.i64_sh_op(rem, wasm.op_i64_shr_u);
            try fb.local_set(sh_l);
        }
        try wwrites.emit_write_lane_locs(
            fb,
            t,
            &t.seq_tmp_os,
            &t.seq_tmp_oa,
            ln + 1,
            m >> rem,
            sh_l,
            patch,
        );
    }
}

fn emit_copy_elem(
    fb: *FuncBuilder,
    t: *const TapeState,
    src_words: *const [8]u32,
    sf: ir.Field,
    df: ir.Field,
    check_oa: bool,
    patch: bool,
) !void {
    assert(sf.width <= 64);
    assert(df.width <= 64);
    const raw_l = t.tmp[2];
    if (sf.width == 0) {
        try fb.set_const(raw_l, 0);
    } else {
        if (check_oa) try wwrites.emit_check_oa_field(fb, t, sf.offset, sf.width);
        try wwrites.emit_extract_cur_field(fb, src_words, sf.offset, sf.width);
        try fb.local_set(raw_l);
    }
    if (sf.max_code < ir.mask64(sf.width)) {
        try fb.get_const_op(raw_l, sf.max_code, wasm.op_i64_gt_u);
        try fb.if_ret(aot.status_bail);
    }
    try emit_write_field_lanes(fb, t, df, raw_l, false, patch);
}

fn emit_seq_elems(
    fb: *FuncBuilder,
    t: *const TapeState,
    src: ir.Sequence,
    dst: ir.Sequence,
    src_words: *const [8]u32,
    src_off: usize,
    is_append: bool,
    check_oa: bool,
    patch: bool,
) !void {
    assert(dst.capacity <= max_inline_cap);
    assert(src.capacity <= max_inline_cap);
    const len_l = t.tmp[0];
    const elem_l = t.tmp[1];
    for (0..dst.capacity) |i| {
        const df = dst.element(@intCast(i)) catch unreachable;
        if (i + src_off < src.capacity) {
            const sf = src.element(@intCast(i + src_off)) catch unreachable;
            try fb.get_const_op(len_l, i, wasm.op_i64_gt_u);
            try fb.if_void();
            try emit_copy_elem(fb, t, src_words, sf, df, check_oa, patch);
            try fb.else_op();
            try emit_tail_or_append_slot(fb, t, df, len_l, elem_l, i, is_append, patch);
            try fb.end();
        } else {
            try emit_tail_or_append_slot(fb, t, df, len_l, elem_l, i, is_append, patch);
        }
    }
}

fn emit_tail_or_append_slot(
    fb: *FuncBuilder,
    t: *const TapeState,
    df: ir.Field,
    len_l: u32,
    elem_l: u32,
    i: usize,
    is_append: bool,
    patch: bool,
) !void {
    assert(i < max_inline_cap);
    assert(df.width <= 64);
    if (!is_append) return emit_write_field_lanes(fb, t, df, 0, true, patch);
    try fb.get_const_op(len_l, i, wasm.op_i64_eq);
    try fb.if_void();
    try emit_write_field_lanes(fb, t, df, elem_l, false, patch);
    try fb.else_op();
    try emit_write_field_lanes(fb, t, df, 0, true, patch);
    try fb.end();
}

/// Attempts to inline `seq_tail`, `seq_append`, or `seq_copy` directly over action WASM locals.
/// Returns `false` when ineligible so caller uses the imported fallback helper.
pub fn try_emit_seq_op(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    op: GpuOp,
    h: u32,
) wjit.CompileErr!bool {
    if (!t.is_action or !can_inline_seq(wc.prog, op)) return false;
    assert(t.has_inline_seq);
    const sw = switch (op) {
        .seq_tail, .seq_copy, .seq_append => |x| x,
        else => unreachable,
    };
    const is_tail = op == .seq_tail;
    const is_append = op == .seq_append;
    const src = wc.prog.sequences[sw.from.layout];
    const dst = wc.prog.sequences[sw.to];
    const check_oa = sw.from.source == .next;
    const src_words: *const [8]u32 = if (check_oa) &t.os_locals else &t.cur_locals;
    const len_l = t.tmp[0];
    try emit_read_src_len(fb, t, src_words, src.len, check_oa, len_l);
    if (is_tail) {
        try fb.get_op(len_l, wasm.op_i64_eqz);
        try fb.if_ret(aot.status_bail);
    }
    try fb.get_const_op(len_l, src.capacity, wasm.op_i64_gt_u);
    try fb.if_ret(aot.status_bail);
    if (is_append) {
        try fb.get_const_op(len_l, dst.capacity, wasm.op_i64_ge_u);
        try fb.if_ret(aot.status_bail);
        try fb.copy_local(t.tmp[1], t.slot_locals[h - 1]);
        try wwrites.emit_encode_field_val(fb, t, dst.first, t.tmp[1]);
    } else if (is_tail) {
        try fb.get_const_op(len_l, 1, wasm.op_i64_sub);
        try fb.local_tee(len_l);
        try fb.const_op(dst.capacity, wasm.op_i64_gt_u);
        try fb.if_ret(aot.status_bail);
    } else {
        try fb.get_const_op(len_l, dst.capacity, wasm.op_i64_gt_u);
        try fb.if_ret(aot.status_bail);
    }
    try copy_lanes(fb, wc.lanes, &t.seq_tmp_os, &t.os_locals);
    try copy_lanes(fb, wc.lanes, &t.seq_tmp_oa, &t.oa_locals);
    if (is_append) {
        try fb.get_const_op(len_l, 1, wasm.op_i64_add);
        try fb.local_set(t.tmp[2]);
        try emit_write_field_lanes(fb, t, dst.len, t.tmp[2], false, sw.patch);
    } else {
        try emit_write_field_lanes(fb, t, dst.len, len_l, false, sw.patch);
    }
    try emit_seq_elems(
        fb,
        t,
        src,
        dst,
        src_words,
        if (is_tail) 1 else 0,
        is_append,
        check_oa,
        sw.patch,
    );
    try copy_lanes(fb, wc.lanes, &t.os_locals, &t.seq_tmp_os);
    try copy_lanes(fb, wc.lanes, &t.oa_locals, &t.seq_tmp_oa);
    return true;
}

pub fn emit_seq_lh(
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
    try wwrites.emit_read_field_core(wc, fb, t, .{ .field = seq.len, .source = r.source }, h);
    if (head) {
        try fb.get_op(t.slot_locals[h], wasm.op_i64_eqz);
        try fb.if_ret(bc);
    }
    try fb.get_const_op(t.slot_locals[h], seq.capacity, wasm.op_i64_gt_u);
    try fb.if_ret(bc);
    if (head) {
        try wwrites.emit_read_field_core(wc, fb, t, .{ .field = seq.first, .source = r.source }, h);
    }
}

pub fn emit_idx_op(wc: *WasmCtx, fb: *FuncBuilder, t: *const TapeState, op: GpuOp, h: u32) !void {
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    const src = if (op == .seq_index) op.seq_index.source else op.fcn_index.source;
    const lay = if (op == .seq_index) op.seq_index.layout else op.fcn_index.layout;
    const coa = try wwrites.emit_src_ptr(fb, t, src);
    if (coa != 0) try wwrites.emit_sync_act(fb, wc.lanes, t, true, .os_oa);
    try fb.local_get(wjit.param_ctx);
    try fb.local_get(t.tmp_i32);
    try fb.i32_const_u(lay);
    try fb.i32_const_u(coa);
    try fb.local_get(t.slot_locals[h - 1]);
    try fb.ptr_add(wjit.param_ctx, wjit.off_scratch_out);
    const imp = if (op == .seq_index) wjit.Imp.seq_index else wjit.Imp.fcn_index;
    try wwrites.call_out_slot(fb, @backingInt(imp), t.slot_locals[h - 1], bc);
}

pub fn emit_seq_op(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    op: GpuOp,
    h: u32,
    bc: i32,
) wjit.CompileErr!void {
    assert(bc == 1 or bc == aot.status_bail);
    assert(wc.lanes >= 1);
    if (try try_emit_seq_op(wc, fb, t, op, h)) return;
    try wwrites.emit_sync_act(fb, wc.lanes, t, true, .os_oa);
    const sw = switch (op) {
        .seq_tail, .seq_copy, .seq_append => |x| x,
        else => unreachable,
    };
    const coa = try wwrites.emit_src_ptr(fb, t, sw.from.source);
    try fb.local_get(wjit.param_ctx);
    try fb.local_get(t.tmp_i32);
    try fb.i32_const_u(sw.from.layout);
    try fb.i32_const_u(sw.to);
    if (op == .seq_append) {
        try fb.local_get(t.slot_locals[h - 1]);
        try fb.i32_const_u(coa | (@as(u32, @intFromBool(sw.patch)) << 1));
        try fb.call(@backingInt(wjit.Imp.seq_append));
    } else {
        try fb.i32_const_u(coa);
        try fb.i32_const_u(@intFromBool(sw.patch));
        try fb.call(@backingInt(if (op == .seq_tail) wjit.Imp.seq_tail else wjit.Imp.seq_copy));
    }
    try fb.if_ret(bc);
    try wwrites.emit_sync_act(fb, wc.lanes, t, false, .os_oa);
}
