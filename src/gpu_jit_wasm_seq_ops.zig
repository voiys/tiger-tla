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

fn fits_lane(f: ir.Field, count: u32, stride: u16, bits: u32) bool {
    assert(bits <= 512);
    if (count == 0 or f.width == 0 or f.width >= 64) return false;
    const end = @as(u64, f.offset) + @as(u64, count - 1) * stride + f.width;
    assert(end > f.offset);
    if (end > bits) return false;
    return (end - 1) >> 6 == f.offset >> 6;
}

/// Fused constant 1-based `seq[idx_v]`: bounds-checks `seq.len`, then reads element `idx_v`
/// directly without a cross-module `jit_seq_index` import call.
pub fn try_emit_const_seq_index(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    r: ir.SequenceRead,
    idx_v: u64,
    h: u32,
) !bool {
    assert(t.ops.len > 0);
    if (r.layout >= wc.prog.sequences.len) return false;
    const seq = wc.prog.sequences[r.layout];
    const iv = std.math.cast(i32, @as(i64, @bitCast(idx_v))) orelse return false;
    if (iv < 1) return false;
    const elem_idx: u32 = @intCast(iv - 1);
    if (elem_idx >= seq.capacity) return false;
    const ef = rt_fields.seq_elem_field(seq, elem_idx) orelse return false;
    assert(elem_idx < seq.capacity);
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    try wwrites.emit_read_field_core(wc, fb, t, .{ .field = seq.len, .source = r.source }, h);
    try fb.get_const_op(t.slot_locals[h], seq.capacity, wasm.op_i64_gt_u);
    try fb.if_ret(bc);
    try fb.get_const_op(t.slot_locals[h], @intCast(iv), wasm.op_i64_lt_u);
    try fb.if_ret(bc);
    try wwrites.emit_read_field_core(wc, fb, t, .{ .field = ef, .source = r.source }, h);
    return true;
}

const DenseSpec = struct {
    first: ir.Field,
    len_field: ?ir.Field,
    count: u32,
    key_base: i64,
    stride: u16,
};

fn resolve_dense_index(prog: *const GpuProgram, op: GpuOp) ?DenseSpec {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (op == .fcn_index) {
        const r = op.fcn_index;
        if (r.source != .current or r.layout >= prog.functions.len) return null;
        const fcn = prog.functions[r.layout];
        if (fcn.keys != null) return null;
        const stride: u16 = if (fcn.stride == 0) fcn.first.width else fcn.stride;
        if (!fits_lane(fcn.first, fcn.count, stride, prog.total_bits)) return null;
        assert(stride > 0);
        return .{
            .first = fcn.first,
            .len_field = null,
            .count = fcn.count,
            .key_base = fcn.key_base,
            .stride = stride,
        };
    }
    if (op != .seq_index) return null;
    const r = op.seq_index;
    if (r.source != .current or r.layout >= prog.sequences.len) return null;
    const seq = prog.sequences[r.layout];
    const stride: u16 = if (seq.stride == 0) seq.first.width else seq.stride;
    if (!fits_lane(seq.len, 1, 0, prog.total_bits)) return null;
    if (!fits_lane(seq.first, seq.capacity, stride, prog.total_bits)) return null;
    assert(stride > 0);
    return .{
        .first = seq.first,
        .len_field = seq.len,
        .count = seq.capacity,
        .key_base = 1,
        .stride = stride,
    };
}

fn emit_fcn_key_decode(
    fb: *FuncBuilder,
    t: *const TapeState,
    src_slot: u32,
    key_l: u32,
    has_keys: bool,
    key_base: i64,
) !void {
    assert(t.ops.len > 0);
    try fb.copy_local(key_l, src_slot);
    if (has_keys) return;
    try wops.emit_as_int_bail(fb, t, key_l);
    if (key_base != 0) {
        try fb.local_get(key_l);
        try fb.i64_const(key_base);
        try fb.emit_op(wasm.op_i64_sub);
        try fb.local_set(key_l);
    }
    assert(key_l != src_slot);
}

fn try_dense_index(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    op: GpuOp,
    h: u32,
) !bool {
    assert(h >= 1);
    const spec = resolve_dense_index(wc.prog, op) orelse return false;
    assert(spec.stride > 0);
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    const idx_l = t.tmp[1];
    const val_l = t.tmp[0];
    try emit_fcn_key_decode(fb, t, t.slot_locals[h - 1], idx_l, false, spec.key_base);
    if (spec.len_field) |len_f| {
        try wwrites.emit_extract_cur_field(fb, &t.cur_locals, len_f.offset, len_f.width);
        try fb.local_set(val_l);
        try wwrites.emit_decode_field_val(fb, t, len_f, val_l, bc);
        try fb.get_const_op(val_l, spec.count, wasm.op_i64_gt_u);
        try fb.if_ret(bc);
        try fb.bin_ll(idx_l, val_l, wasm.op_i64_ge_u);
        try fb.if_ret(bc);
    } else {
        try fb.get_const_op(idx_l, spec.count, wasm.op_i64_ge_u);
        try fb.if_ret(bc);
    }
    const f = spec.first;
    try fb.local_get(t.cur_locals[f.offset >> 6]);
    try fb.local_get(idx_l);
    if (spec.stride != 1) try fb.const_op(spec.stride, wasm.op_i64_mul);
    const sh0: u6 = @truncate(f.offset);
    if (sh0 != 0) try fb.const_op(sh0, wasm.op_i64_add);
    try fb.emit_op(wasm.op_i64_shr_u);
    try fb.i64_and_m(ir.mask64(f.width));
    try fb.local_set(val_l);
    try wwrites.emit_decode_field_val(fb, t, f, val_l, bc);
    try fb.copy_local(t.slot_locals[h - 1], val_l);
    return true;
}

fn fcn_small_ok(prog: *const GpuProgram, fcn: ir.Function) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (fcn.count == 0 or fcn.count > max_inline_cap) return false;
    const f = fcn.first;
    if (f.width > 64) return false;
    const stride: u32 = if (fcn.stride == 0) f.width else fcn.stride;
    const last_end: u64 = @as(u64, f.offset) + @as(u64, fcn.count - 1) * stride + f.width;
    if (last_end > prog.total_bits) return false;
    if (fcn.keys) |kr| {
        if (kr.start > prog.values.len or kr.len > prog.values.len - kr.start) return false;
        if (kr.len != fcn.count) return false;
    }
    assert(fcn.count <= max_inline_cap);
    return true;
}

fn try_small_fcn_index(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    r: ir.FunctionRead,
    h: u32,
) !bool {
    assert(h >= 1);
    const prog = wc.prog;
    if (r.layout >= prog.functions.len) return false;
    if (r.source != .current and !t.is_action) return false;
    const fcn = prog.functions[r.layout];
    if (!fcn_small_ok(prog, fcn)) return false;
    assert(fcn.count <= max_inline_cap);
    const stride: u32 = if (fcn.stride == 0) fcn.first.width else fcn.stride;
    const key_l = t.tmp[1];
    try emit_fcn_key_decode(
        fb,
        t,
        t.slot_locals[h - 1],
        key_l,
        fcn.keys != null,
        fcn.key_base,
    );
    try fb.block();
    for (0..fcn.count) |i| {
        const want: u64 = if (fcn.keys) |kr| prog.values[kr.start + i] else @intCast(i);
        try fb.get_const_op(key_l, want, wasm.op_i64_eq);
        try fb.if_void();
        var ef = fcn.first;
        ef.offset = @intCast(@as(u32, fcn.first.offset) + @as(u32, @intCast(i)) * stride);
        try wwrites.emit_read_field_core(wc, fb, t, .{ .field = ef, .source = r.source }, h - 1);
        try fb.br(1);
        try fb.end();
    }
    try wops.emit_bail_ret(fb, t);
    try fb.end();
    return true;
}

/// Attempts to inline `except_update` directly over WASM action locals without syncing
/// `os`/`oa`/`lg` to linear memory or calling imported `jit_except_update`.
pub fn try_emit_except_update(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    lay: u32,
    h: u32,
) !bool {
    assert(h >= 2);
    const prog = wc.prog;
    if (!t.is_action or lay >= prog.functions.len) return false;
    const fcn = prog.functions[lay];
    const f = fcn.first;
    const stride: u16 = if (fcn.stride == 0) f.width else fcn.stride;
    if (fcn.keys == null and fits_lane(f, fcn.count, stride, prog.total_bits)) {
        const ln: usize = f.offset >> 6;
        const sh0: u6 = @truncate(f.offset);
        const wm = ir.mask64(f.width);
        var all_ok = true;
        for (0..fcn.count) |i| {
            const bit_sh: u6 = @intCast(@as(u32, sh0) + @as(u32, @intCast(i)) * stride);
            if (((wm << bit_sh) & ~prog.state_mask[ln]) != 0) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            try emit_dense_except_lane(fb, t, fcn, ln, sh0, stride, h);
            return true;
        }
    }
    if (!fcn_small_ok(prog, fcn)) return false;
    try emit_small_except(wc, fb, t, fcn, h);
    return true;
}

fn emit_dense_except_lane(
    fb: *FuncBuilder,
    t: *const TapeState,
    fcn: ir.Function,
    ln: usize,
    sh0: u6,
    stride: u16,
    h: u32,
) !void {
    assert(ln < 8);
    assert(fcn.count > 0);
    const f = fcn.first;
    const raw_l = t.tmp[0];
    const key_l = t.tmp[1];
    const sh_l = t.tmp[2];
    const mask_l = t.tmp[3];
    try emit_fcn_key_decode(fb, t, t.slot_locals[h - 2], key_l, false, fcn.key_base);
    try fb.get_const_op(key_l, fcn.count, wasm.op_i64_ge_u);
    try fb.if_ret(aot.status_bail);
    try fb.copy_local(raw_l, t.slot_locals[h - 1]);
    try wwrites.emit_encode_field_val(fb, t, f, raw_l);
    try fb.local_get(key_l);
    if (stride != 1) try fb.const_op(stride, wasm.op_i64_mul);
    if (sh0 != 0) try fb.const_op(sh0, wasm.op_i64_add);
    try fb.local_set(sh_l);
    try fb.i64_const_u(ir.mask64(f.width));
    try fb.get_op(sh_l, wasm.op_i64_shl);
    try fb.local_set(mask_l);
    try fb.bin_ll(t.oa_locals[ln], mask_l, wasm.op_i64_and);
    try fb.get_op(mask_l, wasm.op_i64_ne);
    try fb.if_ret(aot.status_bail);
    try fb.local_get(t.os_locals[ln]);
    try fb.get_const_op(mask_l, @bitCast(@as(i64, -1)), wasm.op_i64_xor);
    try fb.emit_op(wasm.op_i64_and);
    try fb.bin_ll(raw_l, sh_l, wasm.op_i64_shl);
    try fb.emit_op(wasm.op_i64_or);
    try fb.local_set(t.os_locals[ln]);
    if (f.assignment) |a| try fb.or_local_bit(t.lg_local, @as(u64, 1) << a);
}

fn emit_small_except(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    fcn: ir.Function,
    h: u32,
) !void {
    assert(fcn.count > 0);
    assert(fcn.count <= max_inline_cap);
    const f = fcn.first;
    const stride: u32 = if (fcn.stride == 0) f.width else fcn.stride;
    const raw_l = t.tmp[0];
    const sh_l = t.tmp[1];
    const key_l = t.tmp[2];
    try emit_fcn_key_decode(
        fb,
        t,
        t.slot_locals[h - 2],
        key_l,
        fcn.keys != null,
        fcn.key_base,
    );
    try fb.copy_local(raw_l, t.slot_locals[h - 1]);
    try wwrites.emit_encode_field_val(fb, t, f, raw_l);
    try fb.block();
    for (0..fcn.count) |i| {
        const want: u64 = if (fcn.keys) |kr| wc.prog.values[kr.start + i] else @intCast(i);
        try fb.get_const_op(key_l, want, wasm.op_i64_eq);
        try fb.if_void();
        if (f.width > 0) {
            var ef = f;
            ef.offset = @intCast(@as(u32, f.offset) + @as(u32, @intCast(i)) * stride);
            try wwrites.emit_wf_lanes(wc, fb, t, ef, raw_l, sh_l, true);
        }
        try fb.br(1);
        try fb.end();
    }
    try wops.emit_bail_ret(fb, t);
    try fb.end();
    if (f.assignment) |a| try fb.or_local_bit(t.lg_local, @as(u64, 1) << a);
}

pub fn emit_idx_op(wc: *WasmCtx, fb: *FuncBuilder, t: *const TapeState, op: GpuOp, h: u32) !void {
    if (try try_dense_index(wc, fb, t, op, h)) return;
    if (op == .fcn_index) {
        if (try try_small_fcn_index(wc, fb, t, op.fcn_index, h)) return;
    }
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
