//! Inline LUT lookup and sequence delta-rule lowering for `gpu_jit_wasm.zig`.
//! Exact parity with `gpu_jit_rt_ops.jit_lut_lookup` and `gpu_sim_seq.apply_seq_update`.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const wasm = @import("wasm_asm.zig");
const wjit = @import("gpu_jit_wasm.zig");
const wops = @import("gpu_jit_wasm_ops.zig");
const wwrites = @import("gpu_jit_wasm_writes.zig");

const CompileErr = wjit.CompileErr;
const FuncBuilder = wasm.FuncBuilder;
const TapeState = wjit.TapeState;
const WasmCtx = wjit.WasmCtx;
const max_seq_delta_cap: u16 = 64;

pub fn emit_lut_lookup(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    t: *const TapeState,
    r: ir.Range,
    slot: u32,
) CompileErr!void {
    if (r.start > wc.prog.values.len or r.len > wc.prog.values.len - r.start) {
        return error.Unsupported;
    }
    if (r.len == 0) return wops.emit_bail_ret(fb, t);
    assert(r.start + r.len <= wc.prog.values.len);
    const bc: i32 = if (t.is_action) aot.status_bail else 1;
    const idx_l = t.slot_locals[slot];
    try wops.emit_as_int_bail(fb, t, idx_l);
    try fb.get_const_op(idx_l, r.len, wasm.op_i64_ge_u);
    try fb.if_ret(bc);
    try fb.get_op(idx_l, wasm.op_i32_wrap_i64);
    try fb.i32_const(3);
    try fb.emit_op(wasm.op_i32_shl);
    try fb.i32_const_u(wjit.mem_addr(wc.prog.values[r.start..].ptr));
    try fb.emit_op(wasm.op_i32_add);
    try fb.i64_load(3, 0);
    try fb.local_set(idx_l);
}

fn validate_field(kb: u32, f: ir.Field) CompileErr!void {
    if (f.width > 64 or f.offset > kb or f.width > kb - f.offset) return error.Unsupported;
}

fn validate_seq(kb: u32, seq: ir.Sequence, check_len_cap: bool) CompileErr!void {
    try validate_field(kb, seq.len);
    if (seq.capacity > max_seq_delta_cap) return error.Unsupported;
    if (check_len_cap and seq.capacity > ir.mask64(seq.len.width)) return error.Unsupported;
    for (0..seq.capacity) |i| {
        const ef = seq.element(@intCast(i)) catch return error.Unsupported;
        try validate_field(kb, ef);
    }
}

fn emit_bail_i32(fb: *FuncBuilder) !void {
    try fb.i32_const(aot.status_bail);
    try fb.ret();
}

fn emit_recode_field(fb: *FuncBuilder, hf: ir.Field, df: ir.Field, elem_l: u32) CompileErr!void {
    const h_lim = @min(hf.max_code, ir.mask64(hf.width));
    const d_lim = @min(df.max_code, ir.mask64(df.width));
    if (hf.max_code < ir.mask64(hf.width)) {
        try fb.get_const_op(elem_l, hf.max_code, wasm.op_i64_gt_u);
        try fb.if_ret(aot.status_bail);
    }
    if (hf.int_base) |hb| {
        if (h_lim > std.math.maxInt(u32)) {
            try fb.get_const_op(elem_l, std.math.maxInt(u32), wasm.op_i64_gt_u);
            try fb.if_ret(aot.status_bail);
        }
        const h_hi = @as(i64, hb) + @as(i64, @intCast(@min(h_lim, std.math.maxInt(u32))));
        if (df.int_base) |db| {
            if (h_hi > std.math.maxInt(i32)) {
                const max_raw: u64 = @intCast(@as(i64, std.math.maxInt(i32)) - @as(i64, hb));
                try fb.get_const_op(elem_l, max_raw, wasm.op_i64_gt_u);
                try fb.if_ret(aot.status_bail);
            }
            const bias: i64 = @as(i64, hb) - @as(i64, db);
            if (bias != 0) {
                try fb.local_get(elem_l);
                try fb.i64_const(bias);
                try fb.emit_op(wasm.op_i64_add);
                try fb.local_set(elem_l);
            }
        } else {
            if (hb != 0) {
                try fb.local_get(elem_l);
                try fb.i64_const(hb);
                try fb.emit_op(wasm.op_i64_add);
                try fb.local_set(elem_l);
            }
            if (h_hi > std.math.maxInt(i32)) {
                try fb.get_op(elem_l, wasm.op_i64_extend32_s);
                try fb.get_op(elem_l, wasm.op_i64_ne);
                try fb.if_ret(aot.status_bail);
            }
        }
    } else if (df.int_base) |db| {
        try fb.get_op(elem_l, wasm.op_i64_extend32_s);
        try fb.get_op(elem_l, wasm.op_i64_ne);
        try fb.if_ret(aot.status_bail);
        if (db != 0) {
            try fb.local_get(elem_l);
            try fb.i64_const(db);
            try fb.emit_op(wasm.op_i64_sub);
            try fb.local_set(elem_l);
        }
    }
    if (df.int_base != null and d_lim >= 0x8000_0000_0000_0000) {
        try fb.get_const_op(elem_l, 0, wasm.op_i64_lt_s);
        try fb.if_ret(aot.status_bail);
    }
    if (d_lim < std.math.maxInt(u64)) {
        try fb.get_const_op(elem_l, d_lim, wasm.op_i64_gt_u);
        try fb.if_ret(aot.status_bail);
    }
}

fn emit_append_elem(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    dst: ir.Sequence,
    op: @FieldType(ir.SequenceUpdate, "operation"),
    elem_l: u32,
) CompileErr!void {
    const kb = gpu_ir.kind_bits(wc.prog.word_kind);
    switch (op) {
        .tail => unreachable,
        .append_constant => |c| {
            const raw = dst.first.encode(c) catch return emit_bail_i32(fb);
            try fb.set_const(elem_l, raw);
        },
        .append_head => |hs_layout| {
            if (hs_layout >= wc.prog.sequences.len) return error.Unsupported;
            const hs = wc.prog.sequences[hs_layout];
            try validate_field(kb, hs.len);
            if (hs.capacity == 0) return emit_bail_i32(fb);
            const hf = hs.element(0) catch return error.Unsupported;
            try validate_field(kb, hf);
            // `append_head` always reads `hs` from `cur`, never from `src_word`/`next_in`.
            try wwrites.emit_extract_cur_field(fb, cur, hs.len.offset, hs.len.width);
            try fb.op_if_ret(wasm.op_i64_eqz, aot.status_bail);
            try wwrites.emit_extract_cur_field(fb, cur, hf.offset, hf.width);
            try fb.local_set(elem_l);
            try emit_recode_field(fb, hf, dst.first, elem_l);
        },
    }
}

fn emit_seq_delta_append(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    src_locals: *const [8]u32,
    src: ir.Sequence,
    dst: ir.Sequence,
    op: @FieldType(ir.SequenceUpdate, "operation"),
    len_l: u32,
    elem_l: u32,
    tmp_l: u32,
) CompileErr!void {
    try fb.get_const_op(len_l, dst.capacity, wasm.op_i64_ge_u);
    try fb.if_ret(aot.status_bail);
    try emit_append_elem(wc, fb, cur, dst, op, elem_l);
    try fb.get_const_op(len_l, 1, wasm.op_i64_add);
    try fb.local_set(tmp_l);
    try wwrites.emit_setf_os(fb, dst.len.offset, dst.len.width, tmp_l);
    for (0..dst.capacity) |i| {
        const df = dst.element(@intCast(i)) catch return error.Unsupported;
        if (i < src.capacity) {
            const sf = src.element(@intCast(i)) catch return error.Unsupported;
            try fb.get_const_op(len_l, i, wasm.op_i64_gt_u);
            try fb.if_void();
            try wwrites.emit_extract_cur_field(fb, src_locals, sf.offset, sf.width);
            try fb.local_set(tmp_l);
            try fb.else_op();
            try fb.get_const_op(len_l, i, wasm.op_i64_eq);
            try fb.if_void();
            try fb.copy_local(tmp_l, elem_l);
            try fb.else_op();
            try fb.set_const(tmp_l, 0);
            try fb.end();
            try fb.end();
        } else {
            try fb.get_const_op(len_l, i, wasm.op_i64_eq);
            try fb.if_void();
            try fb.copy_local(tmp_l, elem_l);
            try fb.else_op();
            try fb.set_const(tmp_l, 0);
            try fb.end();
        }
        try wwrites.emit_setf_os(fb, df.offset, df.width, tmp_l);
    }
}

fn emit_seq_delta_tail(
    fb: *FuncBuilder,
    src_locals: *const [8]u32,
    src: ir.Sequence,
    dst: ir.Sequence,
    len_l: u32,
    tmp_l: u32,
) CompileErr!void {
    try fb.get_op(len_l, wasm.op_i64_eqz);
    try fb.if_ret(aot.status_bail);
    try fb.get_const_op(len_l, 1, wasm.op_i64_sub);
    try fb.local_tee(len_l);
    try fb.const_op(dst.capacity, wasm.op_i64_gt_u);
    try fb.if_ret(aot.status_bail);
    try wwrites.emit_setf_os(fb, dst.len.offset, dst.len.width, len_l);
    for (0..dst.capacity) |i| {
        const df = dst.element(@intCast(i)) catch return error.Unsupported;
        if (i + 1 < src.capacity) {
            const sf = src.element(@intCast(i + 1)) catch return error.Unsupported;
            try fb.get_const_op(len_l, i, wasm.op_i64_gt_u);
            try fb.if_void();
            try wwrites.emit_extract_cur_field(fb, src_locals, sf.offset, sf.width);
            try fb.local_set(tmp_l);
            try fb.else_op();
            try fb.set_const(tmp_l, 0);
            try fb.end();
        } else {
            try fb.set_const(tmp_l, 0);
        }
        try wwrites.emit_setf_os(fb, df.offset, df.width, tmp_l);
    }
}

pub fn emit_seq_delta_update(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    cur: *const [8]u32,
    src_snap: *const [8]u32,
    len_l: u32,
    elem_l: u32,
    tmp_l: u32,
    su: ir.SequenceUpdate,
) CompileErr!void {
    const p = wc.prog;
    if (su.write.from.layout >= p.sequences.len or su.write.to >= p.sequences.len) {
        return error.Unsupported;
    }
    const kb = gpu_ir.kind_bits(p.word_kind);
    const src = p.sequences[su.write.from.layout];
    const dst = p.sequences[su.write.to];
    try validate_seq(kb, src, false);
    try validate_seq(kb, dst, true);
    // Snapshot `ctx.os` lanes before modifying `ctx.os` so overlapping `src`/`dst` stay atomic.
    const src_locals: *const [8]u32 = if (su.write.from.source == .next) blk: {
        for (0..wc.lanes) |ln| {
            const d = wjit.off_os + @as(u32, @intCast(ln * 8));
            try fb.ld_set(src_snap[ln], wjit.param_ctx, d, true);
        }
        break :blk src_snap;
    } else cur;
    try wwrites.emit_extract_cur_field(fb, src_locals, src.len.offset, src.len.width);
    try fb.local_tee(len_l);
    try fb.const_op(src.capacity, wasm.op_i64_gt_u);
    try fb.if_ret(aot.status_bail);
    if (su.operation != .tail) {
        try emit_seq_delta_append(
            wc,
            fb,
            cur,
            src_locals,
            src,
            dst,
            su.operation,
            len_l,
            elem_l,
            tmp_l,
        );
    } else {
        try emit_seq_delta_tail(fb, src_locals, src, dst, len_l, tmp_l);
    }
}
