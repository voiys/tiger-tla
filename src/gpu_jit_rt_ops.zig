//! C-ABI helpers invoked directly by JIT tapes (candidate emission, int ops, sequence ops).

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const rt_fields = @import("gpu_jit_rt_fields.zig");
const rt_tab = @import("gpu_jit_rt_tab.zig");
const rt_types = @import("gpu_jit_rt_types.zig");

const ExecCtx = rt_types.ExecCtx;
const as_int = rt_fields.as_int;
const cand_lanes = rt_tab.cand_lanes;
const encode_field = rt_fields.encode_field;
const fcn_field_rt = rt_fields.fcn_field_rt;
const get_raw_checked = rt_fields.get_raw_checked;
const read_field_rt = rt_fields.read_field_rt;
const seq_elem_field = rt_fields.seq_elem_field;
const write_raw_field = rt_fields.write_raw_field;

// =========================================================================
// C-ABI Helpers Invoked Directly by x86_64 JIT Tapes
// =========================================================================

pub fn jit_emit_cand_1(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 1);
    assert(aid < 1 << 24);
    return cand_lanes(1, false, ctx, aid, im, mult);
}

pub fn jit_emit_cand_2(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 2);
    assert(aid < 1 << 24);
    return cand_lanes(2, false, ctx, aid, im, mult);
}

pub fn jit_emit_cand_4(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 4);
    assert(aid < 1 << 24);
    return cand_lanes(4, false, ctx, aid, im, mult);
}

pub fn jit_emit_cand_8(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 8);
    assert(aid < 1 << 24);
    return cand_lanes(8, false, ctx, aid, im, mult);
}

pub fn jit_emit_cand_fast_1(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 1);
    assert(aid < 1 << 24);
    return cand_lanes(1, true, ctx, aid, im, mult);
}

pub fn jit_emit_cand_fast_2(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 2);
    assert(aid < 1 << 24);
    return cand_lanes(2, true, ctx, aid, im, mult);
}

pub fn jit_emit_cand_fast_4(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 4);
    assert(aid < 1 << 24);
    return cand_lanes(4, true, ctx, aid, im, mult);
}

pub fn jit_emit_cand_fast_8(ctx: *ExecCtx, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    assert(ctx.jp.lanes == 8);
    assert(aid < 1 << 24);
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
    assert(start <= vals.len);
    assert(len <= vals.len - start);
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
    assert(r32 >= 0);
    assert(r32 < bi);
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
    assert(start <= vals.len);
    assert(len <= vals.len - start);
    if (idx_v >= len) return 1;
    out.* = vals[start + @as(usize, @intCast(idx_v))];
    assert(idx_v < len);
    return 0;
}

pub fn jit_patch_bit_set_dyn(ctx: *ExecCtx, bit_v: u64) callconv(.c) c_int {
    const prog = ctx.jp.prog;
    const lanes: usize = ctx.jp.lanes;
    assert(lanes >= 1);
    assert(lanes <= 8);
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
    assert(ctx.jp.lanes >= 1);
    assert(ctx.jp.lanes <= 8);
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
    assert(ctx.jp.lanes >= 1);
    assert(ctx.jp.lanes <= 8);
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
    assert(ctx.jp.lanes >= 1);
    assert(ctx.jp.lanes <= 8);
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
    assert(ctx.jp.lanes >= 1);
    assert(ctx.jp.lanes <= 8);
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
    assert(ctx.jp.lanes >= 1);
    assert(ctx.jp.lanes <= 8);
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
    assert(ctx.jp.lanes >= 1);
    assert(ctx.jp.lanes <= 8);
    const f = fcn_field_rt(prog, layout, key_v) orelse return 1;
    const raw = encode_field(f, val_v) orelse return 1;
    if (!write_raw_field(prog, &ctx.os, &ctx.oa, f, raw, true)) return 1;
    if (f.assignment) |a| ctx.lg |= @as(u64, 1) << a;
    assert(layout < prog.functions.len);
    return 0;
}
