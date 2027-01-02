//! Small-group (`|G| <= 24`, `L <= 4`) packed symmetry canonicalizer for `gpu_jit_wasm.zig`.
//! Compiles an internal WASM function that computes the exact lexicographic minimum across
//! all `g \in G` (exact parity with `gpu_jit_rt_sym.canonicalize_lanes`), hoisting domain and
//! sequence-length bail checks once to the prologue and building lanes MSB-to-LSB with early
//! reject, immediate enum LUTs, and grouped bit-delta subset moves.

const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const ir = @import("bitpack_ir.zig");
const rt_types = @import("gpu_jit_rt_types.zig");
const sym_plan = @import("gpu_jit_lower_sym_plan.zig");
const wasm = @import("wasm_asm.zig");
const wjit = @import("gpu_jit_wasm.zig");
const wwrites = @import("gpu_jit_wasm_writes.zig");

const CompileErr = wjit.CompileErr;
const FuncBuilder = wasm.FuncBuilder;
const JitSym = rt_types.JitSym;
const SymInstr = rt_types.SymInstr;
const WasmCtx = wjit.WasmCtx;

pub const off_pend_key: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "pend_key"));

const SymLocals = struct {
    lanes: u8,
    ctx_p: u32,
    st: [4]u32,
    best: [4]u32,
    cand: [4]u32,
    val_l: u32,
    len_l: u32,
    won_l: u32,
};

pub fn can_compile_sym(lanes: u8, sym: *const JitSym) bool {
    assert(lanes == 1 or lanes == 2 or lanes == 4 or lanes == 8);
    assert(sym.perm_count <= rt_types.max_sym_perms);
    if (lanes > 4 or sym.perm_count == 0) return false;
    return common.sym_plan_jittable(sym, lanes);
}

fn emit_bail(fb: *FuncBuilder, lanes: u8) !void {
    assert(lanes == 1 or lanes == 2 or lanes == 4);
    assert(rt_types.topk == (@as(u64, 1) << 63));
    if (lanes == 1) {
        try fb.i64_const_u(rt_types.topk);
    } else {
        try fb.i32_const(0);
    }
    try fb.ret();
}

fn emit_if_bail(fb: *FuncBuilder, lanes: u8) !void {
    assert(lanes == 1 or lanes == 2 or lanes == 4);
    assert(rt_types.topk == (@as(u64, 1) << 63));
    try fb.if_void();
    try emit_bail(fb, lanes);
    try fb.end();
}

fn emit_extract_sym(fb: *FuncBuilder, st: *const [4]u32, off: u16, wd: u8) !void {
    assert(wd >= 1);
    assert(wd <= 64);
    var wide: [8]u32 = .{ st[0], st[1], st[2], st[3], 0, 0, 0, 0 };
    try wwrites.emit_extract_cur_field(fb, &wide, off, wd);
}

fn emit_insert_lane(
    fb: *FuncBuilder,
    cand_ln: u32,
    ln: usize,
    off: u16,
    wd: u8,
    val_l: u32,
) !void {
    assert(wd >= 1);
    assert(wd <= 64);
    const lo_ln: usize = off >> 6;
    const sh: u6 = @truncate(off);
    if (lo_ln == ln) {
        if (wd == 64 and sh == 0) return fb.copy_local(cand_ln, val_l);
        try fb.local_get(cand_ln);
        try fb.local_get(val_l);
        try fb.i64_sh_op(sh, wasm.op_i64_shl);
        try fb.emit_op(wasm.op_i64_or);
        return fb.local_set(cand_ln);
    }
    assert(lo_ln + 1 == ln);
    const lo_bits: u6 = @intCast(64 - @as(u32, sh));
    try fb.local_get(cand_ln);
    try fb.local_get(val_l);
    try fb.i64_sh_op(lo_bits, wasm.op_i64_shr_u);
    try fb.emit_op(wasm.op_i64_or);
    try fb.local_set(cand_ln);
}

fn emit_map_enum(
    fb: *FuncBuilder,
    sym: *const JitSym,
    me: sym_plan.EnumInstr,
    val_l: u32,
) !void {
    assert(me.width >= 1);
    assert(me.domain_len >= 1);
    if (me.width == 1) {
        const v0: u64 = sym.maps[me.table_start];
        const v1: u64 = if (me.domain_len > 1) sym.maps[me.table_start + 1] else v0;
        if (v0 == 0 and v1 == 1) return;
        if (v0 == 1 and v1 == 0) {
            try fb.get_const_op(val_l, 1, wasm.op_i64_xor);
            return fb.local_set(val_l);
        }
        return fb.set_const(val_l, v0);
    }
    if (me.width <= 4 and me.domain_len <= 16) {
        const stride_sh: u6 = if (me.width == 2) 1 else 2;
        const lut = sym_plan.pack_enum_lut(sym, me, if (me.width == 2) 2 else 4);
        try fb.i64_const_u(lut);
        try fb.get_const_op(val_l, stride_sh, wasm.op_i64_shl);
        try fb.emit_op(wasm.op_i64_shr_u);
        try fb.i64_and_m(ir.mask64(me.width));
        return fb.local_set(val_l);
    }
    const base_addr = wjit.mem_addr(sym.maps[me.table_start..].ptr);
    try fb.get_op(val_l, wasm.op_i32_wrap_i64);
    try fb.i32_const(1);
    try fb.emit_op(wasm.op_i32_shl);
    try fb.i32_const_u(base_addr);
    try fb.emit_op(wasm.op_i32_add);
    try fb.i32_load16_u(1, 0);
    try fb.emit_op(wasm.op_i64_extend_i32_u);
    try fb.local_set(val_l);
}

fn emit_map_subset_lane(
    fb: *FuncBuilder,
    ls: *const SymLocals,
    sym: *const JitSym,
    ms: sym_plan.SubsetInstr,
    shift: u16,
    ln: usize,
) !void {
    assert(ms.len <= 32);
    assert(ln < ls.lanes);
    const MoveGroup = struct { src_ln: u8, delta: i8, mask: u64 };
    var groups: [32]MoveGroup = undefined;
    var n_groups: usize = 0;
    for (0..ms.len) |b| {
        const dst_bit: u16 = sym.maps[ms.map_start + b] + shift;
        if ((dst_bit >> 6) != ln) continue;
        const src_bit: u16 = ms.src_off + shift + @as(u16, @intCast(b));
        const s_ln: u8 = @intCast(src_bit >> 6);
        const d: i8 = @as(i8, @as(u6, @truncate(dst_bit))) - @as(i8, @as(u6, @truncate(src_bit)));
        const bit_m: u64 = @as(u64, 1) << @truncate(src_bit);
        var found = false;
        for (groups[0..n_groups]) |*g| {
            if (g.src_ln == s_ln and g.delta == d) {
                g.mask |= bit_m;
                found = true;
                break;
            }
        }
        if (!found) {
            groups[n_groups] = .{ .src_ln = s_ln, .delta = d, .mask = bit_m };
            n_groups += 1;
        }
    }
    for (groups[0..n_groups]) |g| {
        try fb.local_get(ls.cand[ln]);
        try fb.local_get(ls.st[g.src_ln]);
        try fb.i64_and_m(g.mask);
        if (g.delta > 0) try fb.i64_sh_op(@intCast(g.delta), wasm.op_i64_shl);
        if (g.delta < 0) try fb.i64_sh_op(@intCast(-g.delta), wasm.op_i64_shr_u);
        try fb.emit_op(wasm.op_i64_or);
        try fb.local_set(ls.cand[ln]);
    }
}

fn emit_leaf_lane(
    fb: *FuncBuilder,
    ls: *const SymLocals,
    sym: *const JitSym,
    instr: SymInstr,
    shift: u16,
    ln: usize,
) !void {
    assert(ln < ls.lanes);
    const bit: u4 = @as(u4, 1) << @intCast(ln);
    assert(bit != 0);
    switch (instr) {
        .copy_field => |cf| {
            const dst_off = cf.dst_off + shift;
            if ((sym_plan.range_lane_mask(dst_off, cf.width) & bit) == 0) return;
            try emit_extract_sym(fb, &ls.st, cf.src_off + shift, cf.width);
            try fb.local_set(ls.val_l);
            try emit_insert_lane(fb, ls.cand[ln], ln, dst_off, cf.width, ls.val_l);
        },
        .map_enum => |me| {
            const dst_off = me.dst_off + shift;
            if ((sym_plan.range_lane_mask(dst_off, me.width) & bit) == 0) return;
            try emit_extract_sym(fb, &ls.st, me.src_off + shift, me.width);
            try fb.local_set(ls.val_l);
            try emit_map_enum(fb, sym, me, ls.val_l);
            try emit_insert_lane(fb, ls.cand[ln], ln, dst_off, me.width, ls.val_l);
        },
        .map_subset => |ms| try emit_map_subset_lane(fb, ls, sym, ms, shift, ln),
        .map_wide_subset, .map_seq => unreachable,
    }
}

fn emit_seq_lane(
    fb: *FuncBuilder,
    ls: *const SymLocals,
    sym: *const JitSym,
    sq: sym_plan.SeqInstr,
    ln: usize,
) !void {
    assert(sq.capacity <= 16);
    assert(ln < ls.lanes);
    const bit: u4 = @as(u4, 1) << @intCast(ln);
    if (sq.len_width == 0 or (sym_plan.seq_dst_lanes(sym, sq) & bit) == 0) return;
    try emit_extract_sym(fb, &ls.st, sq.src_len_off, sq.len_width);
    try fb.local_set(ls.len_l);
    if ((sym_plan.range_lane_mask(sq.dst_len_off, sq.len_width) & bit) != 0) {
        try emit_insert_lane(fb, ls.cand[ln], ln, sq.dst_len_off, sq.len_width, ls.len_l);
    }
    const body = sym.seq_body[sq.body_start..][0..sq.body_len];
    try fb.block();
    for (0..sq.capacity) |idx| {
        const sh: u16 = @intCast(idx * @as(usize, sq.stride));
        var hit = false;
        for (body) |bi| {
            if ((sym_plan.leaf_dst_lanes(sym, bi, sh) & bit) != 0) {
                hit = true;
                break;
            }
        }
        if (!hit) continue;
        try fb.get_const_op(ls.len_l, idx, wasm.op_i64_le_u);
        try fb.br_if(0);
        for (body) |bi| try emit_leaf_lane(fb, ls, sym, bi, sh, ln);
    }
    try fb.end();
}

fn emit_domain_checks(
    wc: *WasmCtx,
    fb: *FuncBuilder,
    ls: *const SymLocals,
    sym: *const JitSym,
) !void {
    assert(sym.perm_count >= 1);
    assert(ls.lanes <= 4);
    var enum_chks: std.ArrayList(sym_plan.EnumCheck) = .empty;
    defer enum_chks.deinit(wc.gpa);
    var len_chks: std.ArrayList(sym_plan.SeqLenCheck) = .empty;
    defer len_chks.deinit(wc.gpa);
    var body_chks: std.ArrayList(sym_plan.SeqBodyCheck) = .empty;
    defer body_chks.deinit(wc.gpa);
    for (0..sym.perm_count) |p| {
        const r = sym.perm_ranges[p];
        for (sym.instrs[r.start..][0..r.len]) |instr| switch (instr) {
            .map_enum => |me| try sym_plan.add_enum_check(wc.gpa, &enum_chks, me),
            .map_seq => |sq| try sym_plan.add_seq_checks(wc.gpa, sym, sq, &len_chks, &body_chks),
            else => {},
        };
    }
    for (enum_chks.items) |chk| {
        try emit_extract_sym(fb, &ls.st, chk.src_off, chk.width);
        try fb.const_op(chk.domain_len, wasm.op_i64_ge_u);
        try emit_if_bail(fb, ls.lanes);
    }
    for (len_chks.items) |chk| {
        try emit_extract_sym(fb, &ls.st, chk.src_len_off, chk.len_width);
        try fb.const_op(chk.capacity, wasm.op_i64_gt_u);
        try emit_if_bail(fb, ls.lanes);
    }
    for (body_chks.items) |chk| {
        try emit_extract_sym(fb, &ls.st, chk.src_len_off, chk.len_width);
        try fb.local_set(ls.len_l);
        try fb.block();
        for (0..chk.capacity) |idx| {
            try fb.get_const_op(ls.len_l, idx, wasm.op_i64_le_u);
            try fb.br_if(0);
            const off: u16 = chk.src_off + @as(u16, @intCast(idx * @as(usize, chk.stride)));
            try emit_extract_sym(fb, &ls.st, off, chk.width);
            try fb.const_op(chk.domain_len, wasm.op_i64_ge_u);
            try emit_if_bail(fb, ls.lanes);
        }
        try fb.end();
    }
}

fn emit_init_cand_lane(fb: *FuncBuilder, ls: *const SymLocals, ln: usize, mask: u64) !void {
    assert(ln < ls.lanes);
    assert(ls.lanes <= 4);
    if (mask == 0) return fb.set_const(ls.cand[ln], 0);
    if (mask == std.math.maxInt(u64)) return fb.copy_local(ls.cand[ln], ls.st[ln]);
    try fb.get_const_op(ls.st[ln], mask, wasm.op_i64_and);
    try fb.local_set(ls.cand[ln]);
}

fn emit_perm_lane_body(
    fb: *FuncBuilder,
    ls: *const SymLocals,
    sym: *const JitSym,
    p: usize,
    ln: usize,
) !void {
    assert(p < sym.perm_count);
    assert(ln < ls.lanes);
    try emit_init_cand_lane(fb, ls, ln, sym.perm_inv[p][ln]);
    const r = sym.perm_ranges[p];
    for (sym.instrs[r.start..][0..r.len]) |instr| {
        if (instr == .map_seq) {
            try emit_seq_lane(fb, ls, sym, instr.map_seq, ln);
        } else {
            try emit_leaf_lane(fb, ls, sym, instr, 0, ln);
        }
    }
}

fn emit_perm(fb: *FuncBuilder, ls: *const SymLocals, sym: *const JitSym, p: usize) !void {
    assert(p < sym.perm_count);
    assert(ls.lanes == 1 or ls.lanes == 2 or ls.lanes == 4);
    if (ls.lanes == 1) {
        try emit_perm_lane_body(fb, ls, sym, p, 0);
        try fb.local_get(ls.cand[0]);
        try fb.local_get(ls.best[0]);
        try fb.bin_ll(ls.cand[0], ls.best[0], wasm.op_i64_lt_u);
        try fb.select();
        return fb.local_set(ls.best[0]);
    }
    try fb.block(); // $next_perm
    var ln: usize = ls.lanes;
    while (ln > 0) {
        ln -= 1;
        try emit_perm_lane_body(fb, ls, sym, p, ln);
        if (ln == ls.lanes - 1) {
            try fb.bin_ll(ls.cand[ln], ls.best[ln], wasm.op_i64_gt_u);
            try fb.br_if(0);
            try fb.bin_ll(ls.cand[ln], ls.best[ln], wasm.op_i64_lt_u);
            try fb.local_set(ls.won_l);
        } else if (ln > 0) {
            try fb.get_op(ls.won_l, wasm.op_i32_eqz);
            try fb.if_void();
            try fb.bin_ll(ls.cand[ln], ls.best[ln], wasm.op_i64_gt_u);
            try fb.br_if(1);
            try fb.bin_ll(ls.cand[ln], ls.best[ln], wasm.op_i64_lt_u);
            try fb.local_set(ls.won_l);
            try fb.end();
        } else {
            try fb.local_get(ls.won_l);
            try fb.bin_ll(ls.cand[0], ls.best[0], wasm.op_i64_lt_u);
            try fb.emit_op(wasm.op_i32_or);
            try fb.if_void();
            for (0..ls.lanes) |k| try fb.copy_local(ls.best[k], ls.cand[k]);
            try fb.end();
        }
    }
    try fb.end(); // $next_perm
}

/// Compiles an internal WASM symmetry canonicalizer function for `sym`.
/// `L == 1`: `(i64) -> (i64)` returning `canon` or `topk` on bail.
/// `L in {2, 4}`: `(ctx: i32, st0..st{L-1}: i64) -> (i32)` storing `ctx.pend_key[0..L]`, `1`=ok.
pub fn compile_sym_canon(wc: *WasmCtx, sym: *const JitSym) CompileErr!?u32 {
    assert(wc.lanes >= 1);
    assert(wc.lanes <= 8);
    if (!can_compile_sym(wc.lanes, sym)) return null;
    const i32_t = wasm.val_i32;
    const i64_t = wasm.val_i64;
    const ty = if (wc.lanes == 1)
        try wc.mb.add_type(&.{i64_t}, &.{i64_t})
    else blk: {
        var params: [5]u8 = .{ i32_t, i64_t, i64_t, i64_t, i64_t };
        break :blk try wc.mb.add_type(params[0 .. 1 + wc.lanes], &.{i32_t});
    };
    const n_params: u32 = if (wc.lanes == 1) 1 else 1 + wc.lanes;
    var fb = FuncBuilder.init(wc.gpa, n_params);
    defer fb.deinit();
    var ls: SymLocals = .{
        .lanes = wc.lanes,
        .ctx_p = 0,
        .st = @splat(0),
        .best = @splat(0),
        .cand = @splat(0),
        .val_l = try fb.add_local(i64_t),
        .len_l = try fb.add_local(i64_t),
        .won_l = try fb.add_local(i32_t),
    };
    for (0..wc.lanes) |ln| {
        ls.st[ln] = (if (wc.lanes == 1) @as(u32, 0) else 1) + @as(u32, @intCast(ln));
        ls.best[ln] = try fb.add_local(i64_t);
        ls.cand[ln] = try fb.add_local(i64_t);
    }
    try emit_domain_checks(wc, &fb, &ls, sym);
    for (0..wc.lanes) |ln| try fb.copy_local(ls.best[ln], ls.st[ln]);
    for (0..sym.perm_count) |p| try emit_perm(&fb, &ls, sym, p);
    if (wc.lanes == 1) {
        try fb.local_get(ls.best[0]);
    } else {
        for (0..wc.lanes) |ln| {
            try fb.st_local(ls.ctx_p, off_pend_key + @as(u32, @intCast(ln * 8)), ls.best[ln], true);
        }
        try fb.i32_const(1);
    }
    return try wc.mb.add_func(ty, &fb);
}
