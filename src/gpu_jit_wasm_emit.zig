//! Inline single-worker candidate emission, visited-table probe/insert, intra-module
//! invariant checks, and direct-call BFS batch loop for `gpu_jit_wasm.zig`.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const gpu_ir = @import("gpu_ir.zig");
const rt_types = @import("gpu_jit_rt_types.zig");
const wasm = @import("wasm_asm.zig");
const wjit = @import("gpu_jit_wasm.zig");
const wops = @import("gpu_jit_wasm_ops.zig");
const wrules = @import("gpu_jit_wasm_rules.zig");
const wsym = @import("gpu_jit_wasm_sym.zig");

const off_sh: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "sh"));
const off_w: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "w"));
const off_emitted: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "emitted"));
const off_single_w: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "single_worker"));
const off_pend_head: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "pend_head"));
const off_pend_tail: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "pend_tail"));
const off_st_head: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "st_head"));
const off_st_tail: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "st_tail"));
const off_cur_st_slot: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "cur_st_slot"));
const off_bail_slot: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "bail_slot"));
const off_st_cur: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "st_cur"));
const off_st_fresh: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "st_fresh"));
const off_st_rem: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "st_rem"));
const off_st_done: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "st_done"));
const off_inv_ok: u32 = @intCast(@offsetOf(rt_types.ExecCtx, "inv_ok"));

const off_sh_tab: u32 = @intCast(@offsetOf(aot.Shared, "tab"));
const off_sh_mask: u32 = @intCast(@offsetOf(aot.Shared, "tab_mask"));
const off_sh_stop: u32 = @intCast(@offsetOf(aot.Shared, "stop"));
const off_sh_front: u32 = @intCast(@offsetOf(aot.Shared, "front"));

const off_w_out: u32 = @intCast(@offsetOf(aot.Worker, "out"));
const off_w_out_len: u32 = @intCast(@offsetOf(aot.Worker, "out_len"));
const off_w_out_cap: u32 = @intCast(@offsetOf(aot.Worker, "out_cap"));
const off_w_gen: u32 = @intCast(@offsetOf(aot.Worker, "generated"));
const off_w_dist: u32 = @intCast(@offsetOf(aot.Worker, "distinct"));
const off_w_exp: u32 = @intCast(@offsetOf(aot.Worker, "expanded"));
const off_w_deg_sum: u32 = @intCast(@offsetOf(aot.Worker, "deg_sum"));
const off_w_budget: u32 = @intCast(@offsetOf(aot.Worker, "budget"));
const off_w_chk_dl: u32 = @intCast(@offsetOf(aot.Worker, "check_deadlock"));
const off_w_deg_max: u32 = @intCast(@offsetOf(aot.Worker, "deg_max"));
const off_w_deg_hist: u32 = @intCast(@offsetOf(aot.Worker, "deg_hist"));

const p_ctx: u32 = 0;
const p_im: u32 = 2;
const p_mult: u32 = 3;

const topk: u64 = rt_types.topk;
const ring_mask_i32: i32 = @intCast(rt_types.ring_mask);
const max_fresh_i32: i32 = @intCast(aot.max_fresh);
const max_fresh_i64: i64 = @intCast(aot.max_fresh);

pub fn can_inline_emit(
    prog: *const gpu_ir.GpuProgram,
    sym: ?*const rt_types.JitSym,
    has_sym_fn: bool,
) bool {
    assert(prog.vars.len > 0);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (!prog.trusted_domains and prog.state_domain != null) return false;
    if (sym != null or prog.symmetry != null) return sym != null and has_sym_fn;
    return true;
}

pub fn compile_impl_fns(wc: *wjit.WasmCtx) wjit.CompileErr![]u32 {
    assert(wc.prog.vars.len > 0);
    assert(wc.lanes >= 1);
    const impls = wc.prog.implied_actions;
    const out = try wc.gpa.alloc(u32, impls.len);
    errdefer wc.gpa.free(out);
    for (impls, out) |r, *dst| dst.* = try wops.compile_pred(wc, r);
    return out;
}

pub fn compile_cons_fn(wc: *wjit.WasmCtx) wjit.CompileErr!?u32 {
    assert(wc.prog.vars.len > 0);
    assert(wc.lanes >= 1);
    if (wc.prog.constraints_fast) |fp| return try wrules.compile_fast_pred(wc, fp);
    if (wc.prog.constraints) |r| return try wops.compile_pred(wc, r);
    return null;
}

pub fn emit_xfer_lanes(
    fb: *wasm.FuncBuilder,
    off: u32,
    lanes: u8,
    regs: *const [8]u32,
    comptime store: bool,
) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        const d: u32 = off + @as(u32, @intCast(ln * 8));
        if (store) {
            try fb.st_local(p_ctx, d, regs[ln], true);
        } else {
            try fb.ld_set(regs[ln], p_ctx, d, true);
        }
    }
}

pub fn emit_push_mem_os(fb: *wasm.FuncBuilder, lanes: u8) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        try fb.ld_off(p_ctx, wjit.off_os + @as(u32, @intCast(ln * 8)), true);
    }
}

fn emit_cold_guards(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    os: *const [8]u32,
) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    try fb.ld_off(p_ctx, off_single_w, false);
    try fb.emit_op(wasm.op_i32_eqz);
    try fb.br_if(0);
    try fb.ld_off(p_ctx, off_pend_head, false);
    try fb.ld_off(p_ctx, off_pend_tail, false);
    try fb.emit_op(wasm.op_i32_ne);
    try fb.br_if(0);
    try fb.get_const_op(os[lanes - 1], 0, wasm.op_i64_lt_s);
    try fb.br_if(0);
}

pub fn compile_inv_fns(wc: *wjit.WasmCtx) wjit.CompileErr![]u32 {
    const invs = wc.prog.invariants;
    const out = try wc.gpa.alloc(u32, invs.len);
    errdefer wc.gpa.free(out);
    for (invs, out) |inv, *dst| {
        dst.* = if (inv.fast) |fp|
            try wrules.compile_fast_pred(wc, fp)
        else if (inv.ops.len > 0)
            try wops.compile_pred(wc, inv.ops)
        else
            return error.Unsupported;
    }
    return out;
}

fn entry_shift(lanes: u8) i32 {
    return switch (lanes) {
        1 => 3,
        2 => 4,
        4 => 5,
        8 => 6,
        else => unreachable,
    };
}

fn emit_mix64(fb: *wasm.FuncBuilder, v: u32) !void {
    try fb.local_get(v);
    try fb.get_const_op(v, 30, wasm.op_i64_shr_u);
    try fb.emit_op(wasm.op_i64_xor);
    try fb.const_op(0xbf58_476d_1ce4_e5b9, wasm.op_i64_mul);
    try fb.local_tee(v);
    try fb.get_const_op(v, 27, wasm.op_i64_shr_u);
    try fb.emit_op(wasm.op_i64_xor);
    try fb.const_op(0x94d0_49bb_1331_11eb, wasm.op_i64_mul);
    try fb.local_tee(v);
    try fb.get_const_op(v, 31, wasm.op_i64_shr_u);
    try fb.emit_op(wasm.op_i64_xor);
    try fb.local_set(v);
}

fn emit_hash_lanes(fb: *wasm.FuncBuilder, lanes: u8, os: *const [8]u32, h_l: u32) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    try fb.get_const_op(os[0], 0x9e37_79b9_7f4a_7c15, wasm.op_i64_xor);
    try fb.local_set(h_l);
    try emit_mix64(fb, h_l);
    for (1..lanes) |ln| {
        try fb.bin_ll(h_l, os[ln], wasm.op_i64_xor);
        try fb.local_set(h_l);
        try emit_mix64(fb, h_l);
    }
}

fn emit_bump_gen_emitted(fb: *wasm.FuncBuilder, w_l: u32, tmp_l: u32) !void {
    try fb.local_get(w_l);
    try fb.ld_off(w_l, off_w_gen, true);
    try fb.local_get(p_mult);
    try fb.emit_op(wasm.op_i64_add);
    try fb.i64_store(3, off_w_gen);
    try fb.local_get(p_ctx);
    try fb.ld_off(p_ctx, off_emitted, false);
    try fb.emit_op(wasm.op_i64_extend_i32_u);
    try fb.i64_const_u(std.math.maxInt(u32));
    try fb.local_get(p_mult);
    try fb.get_const_op(p_mult, std.math.maxInt(u32), wasm.op_i64_gt_u);
    try fb.select();
    try fb.emit_op(wasm.op_i64_add);
    try fb.local_set(tmp_l);
    try fb.i64_const_u(std.math.maxInt(u32));
    try fb.local_get(tmp_l);
    try fb.get_const_op(tmp_l, std.math.maxInt(u32), wasm.op_i64_gt_u);
    try fb.select();
    try fb.emit_op(wasm.op_i32_wrap_i64);
    try fb.i32_store(2, off_emitted);
}

fn emit_miss_invs(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    os: *const [8]u32,
    inv_fns: []const u32,
) !void {
    if (inv_fns.len == 0) return;
    try fb.get_const_op(p_im, 0, wasm.op_i64_ne);
    try fb.if_void();
    try emit_xfer_lanes(fb, wjit.off_os, lanes, os, true);
    const check_bits = inv_fns.len <= 64;
    const cold_d: u32 = if (check_bits) 4 else 3;
    for (inv_fns, 0..) |inv_fi, k| {
        if (check_bits) {
            try fb.get_const_op(p_im, @as(u64, 1) << @intCast(k), wasm.op_i64_and);
            try fb.const_op(0, wasm.op_i64_ne);
            try fb.if_void();
        }
        try fb.local_get(p_ctx);
        try fb.ptr_add(p_ctx, wjit.off_os);
        try fb.i32_const(0);
        try fb.ptr_add(p_ctx, off_inv_ok);
        try fb.call(inv_fi);
        try fb.br_if(cold_d);
        try fb.ld_off(p_ctx, off_inv_ok, false);
        try fb.emit_op(wasm.op_i32_eqz);
        try fb.br_if(cold_d);
        if (check_bits) try fb.end();
    }
    try fb.end();
}

fn emit_check_impls(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    os: *const [8]u32,
    impl_fns: []const u32,
    cold_depth: u32,
) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    if (impl_fns.len == 0) return;
    try emit_xfer_lanes(fb, wjit.off_os, lanes, os, true);
    for (impl_fns) |impl_fi| {
        try fb.local_get(p_ctx);
        try fb.ld_off(p_ctx, wjit.off_cur, false);
        try fb.ptr_add(p_ctx, wjit.off_os);
        try fb.ptr_add(p_ctx, off_inv_ok);
        try fb.call(impl_fi);
        try fb.br_if(cold_depth);
        try fb.ld_off(p_ctx, off_inv_ok, false);
        try fb.emit_op(wasm.op_i32_eqz);
        try fb.br_if(cold_depth);
    }
}

const EmitLocals = struct {
    os: [8]u32 = @splat(0),
    key: [8]u32 = @splat(0),
    sh_l: u32,
    w_l: u32,
    tab_l: u32,
    ptr_l: u32,
    fr_ptr_l: u32,
    fr_l: u32,
    h_l: u32,
    mask_l: u32,
    tag_l: u32,
    p_l: u32,
    ek_l: u32,
    tmp_l: u32,
};

fn emit_self_loop_check(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    ls: *const EmitLocals,
    impl_fns: []const u32,
) !void {
    assert(lanes >= 1);
    assert(lanes <= 8);
    try fb.ld_set(ls.ptr_l, p_ctx, wjit.off_cur, false);
    try fb.block();
    for (0..lanes) |ln| {
        try fb.local_get(ls.os[ln]);
        try fb.ld_off(ls.ptr_l, @intCast(ln * 8), true);
        try fb.emit_op(wasm.op_i64_ne);
        try fb.br_if(0);
    }
    try emit_check_impls(fb, lanes, &ls.os, impl_fns, 1);
    try emit_bump_gen_emitted(fb, ls.w_l, ls.tmp_l);
    try fb.i32_const(0);
    try fb.ret();
    try fb.end();
}

fn emit_commit_miss(fb: *wasm.FuncBuilder, lanes: u8, ls: *const EmitLocals) !void {
    for (0..lanes - 1) |ln| {
        try fb.st_local(ls.ptr_l, @intCast(ln * 8), ls.key[ln], true);
    }
    try fb.st_local(ls.ptr_l, @as(u32, lanes - 1) * 8, ls.tag_l, true);
    try emit_bump_gen_emitted(fb, ls.w_l, ls.tmp_l);
    try fb.local_get(ls.w_l);
    try fb.ld_off(ls.w_l, off_w_dist, true);
    try fb.i64_const(1);
    try fb.emit_op(wasm.op_i64_add);
    try fb.i64_store(3, off_w_dist);
    try fb.local_get(ls.w_l);
    try fb.ld_off(ls.w_l, off_w_budget, true);
    try fb.i64_const(1);
    try fb.emit_op(wasm.op_i64_sub);
    try fb.i64_store(3, off_w_budget);
    try fb.local_get(ls.fr_ptr_l);
    try fb.local_get(ls.fr_l);
    try fb.i32_const(1);
    try fb.emit_op(wasm.op_i32_add);
    try fb.i32_store(2, 0);
    try fb.ld_set(ls.tmp_l, ls.w_l, off_w_out_len, true);
    try fb.ld_off(ls.w_l, off_w_out, false);
    try fb.get_op(ls.tmp_l, wasm.op_i32_wrap_i64);
    try fb.i32_const(entry_shift(lanes));
    try fb.emit_op(wasm.op_i32_shl);
    try fb.emit_op(wasm.op_i32_add);
    try fb.local_set(ls.ptr_l);
    for (0..lanes) |ln| try fb.st_local(ls.ptr_l, @intCast(ln * 8), ls.os[ln], true);
    try fb.local_get(ls.w_l);
    try fb.get_const_op(ls.tmp_l, 1, wasm.op_i64_add);
    try fb.i64_store(3, off_w_out_len);
    try fb.i32_const(0);
    try fb.ret();
}

fn emit_miss_branch(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    ls: *const EmitLocals,
    inv_fns: []const u32,
    impl_fns: []const u32,
) !void {
    try fb.ld_off(ls.w_l, off_w_out_len, true);
    try fb.ld_off(ls.w_l, off_w_out_cap, true);
    try fb.emit_op(wasm.op_i64_ge_u);
    try fb.br_if(2);
    // Zero remaining state budget sends the first excess miss to drain_fresh_hit.
    // Hits still succeed, so an exactly full but exhausted search is conclusive.
    try fb.ld_off(ls.w_l, off_w_budget, true);
    try fb.emit_op(wasm.op_i64_eqz);
    try fb.br_if(2);
    try fb.local_get(p_ctx);
    try fb.ld_off(p_ctx, off_cur_st_slot, false);
    try fb.i32_const(2);
    try fb.emit_op(wasm.op_i32_shl);
    try fb.emit_op(wasm.op_i32_add);
    try fb.i32_const_u(off_st_fresh);
    try fb.emit_op(wasm.op_i32_add);
    try fb.local_tee(ls.fr_ptr_l);
    try fb.i32_load(2, 0);
    try fb.local_tee(ls.fr_l);
    try fb.i32_const(max_fresh_i32);
    try fb.emit_op(wasm.op_i32_ge_u);
    try fb.br_if(2);
    try emit_miss_invs(fb, lanes, &ls.os, inv_fns);
    try emit_check_impls(fb, lanes, &ls.os, impl_fns, 2);
    try emit_commit_miss(fb, lanes, ls);
}

fn emit_hit_branch(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    ls: *const EmitLocals,
    impl_fns: []const u32,
) !void {
    try fb.bin_ll(ls.ek_l, ls.tag_l, wasm.op_i64_eq);
    try fb.if_void();
    if (lanes == 1) {
        try emit_check_impls(fb, lanes, &ls.os, impl_fns, 2);
        try emit_bump_gen_emitted(fb, ls.w_l, ls.tmp_l);
        try fb.i32_const(0);
        try fb.ret();
    } else {
        try fb.block();
        for (0..lanes - 1) |ln| {
            try fb.local_get(ls.key[ln]);
            try fb.ld_off(ls.ptr_l, @intCast(ln * 8), true);
            try fb.emit_op(wasm.op_i64_ne);
            try fb.br_if(0);
        }
        try emit_check_impls(fb, lanes, &ls.os, impl_fns, 3);
        try emit_bump_gen_emitted(fb, ls.w_l, ls.tmp_l);
        try fb.i32_const(0);
        try fb.ret();
        try fb.end();
    }
    try fb.end();
}

fn emit_probe_loop(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    ls: *const EmitLocals,
    inv_fns: []const u32,
    impl_fns: []const u32,
) !void {
    assert(lanes == 1 or lanes == 2 or lanes == 4 or lanes == 8);
    assert(inv_fns.len <= 65536);
    try fb.loop(); // $probe
    try fb.local_get(ls.tab_l);
    try fb.get_op(ls.h_l, wasm.op_i32_wrap_i64);
    try fb.i32_const(entry_shift(lanes));
    try fb.emit_op(wasm.op_i32_shl);
    try fb.emit_op(wasm.op_i32_add);
    try fb.local_tee(ls.ptr_l);
    try fb.i64_load(3, @as(u32, lanes - 1) * 8);
    try fb.local_tee(ls.ek_l);
    try fb.emit_op(wasm.op_i64_eqz);
    try fb.if_void();
    try emit_miss_branch(fb, lanes, ls, inv_fns, impl_fns);
    try fb.end();
    try emit_hit_branch(fb, lanes, ls, impl_fns);
    try fb.get_const_op(ls.h_l, 1, wasm.op_i64_add);
    try fb.local_get(ls.mask_l);
    try fb.emit_op(wasm.op_i64_and);
    try fb.local_set(ls.h_l);
    try fb.get_const_op(ls.p_l, 1, wasm.op_i64_add);
    try fb.local_tee(ls.p_l);
    try fb.local_get(ls.mask_l);
    try fb.emit_op(wasm.op_i64_le_u);
    try fb.br_if(0);
    try fb.end(); // $probe
}

fn emit_inline_preamble(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    ls: *EmitLocals,
    load_sh: bool,
    check_self: bool,
    impl_fns: []const u32,
) !void {
    assert(lanes == 1 or lanes == 2 or lanes == 4 or lanes == 8);
    assert(ls.w_l >= 4 + lanes);
    for (0..lanes) |ln| ls.os[ln] = 4 + @as(u32, @intCast(ln));
    try fb.get_op(p_mult, wasm.op_i64_eqz);
    try fb.if_ret(0);
    try fb.block(); // $cold
    try emit_cold_guards(fb, lanes, &ls.os);
    if (load_sh) try fb.ld_set(ls.sh_l, p_ctx, off_sh, false);
    try fb.ld_set(ls.w_l, p_ctx, off_w, false);
    if (check_self) try emit_self_loop_check(fb, lanes, ls, impl_fns);
}

fn emit_sym_canon_call(
    fb: *wasm.FuncBuilder,
    lanes: u8,
    ls: *const EmitLocals,
    sym_fn: u32,
) !void {
    assert(lanes == 1 or lanes == 2 or lanes == 4);
    assert(sym_fn >= wjit.import_names.len);
    if (lanes == 1) {
        try fb.local_get(ls.os[0]);
        try fb.call(sym_fn);
        try fb.local_tee(ls.key[0]);
        try fb.const_op(0, wasm.op_i64_lt_s);
        try fb.br_if(0); // $cold on topk bail sentinel
        return;
    }
    try fb.local_get(p_ctx);
    for (0..lanes) |ln| try fb.local_get(ls.os[ln]);
    try fb.call(sym_fn);
    try fb.emit_op(wasm.op_i32_eqz);
    try fb.br_if(0); // $cold on bail
    try emit_xfer_lanes(fb, wsym.off_pend_key, lanes, &ls.key, false);
}

/// Emits internal `inline_emit_cand(ctx, aid, im, mult, os0..os{L-1}) -> i32`.
/// Falls back to imported `jit_emit_cand_fast_L` before mutating any memory on cold paths.
pub fn compile_inline_emit(
    wc: *wjit.WasmCtx,
    inv_fns: []const u32,
    impl_fns: []const u32,
    sym_fn: ?u32,
) wjit.CompileErr!u32 {
    assert(wc.lanes == 1 or wc.lanes == 2 or wc.lanes == 4 or wc.lanes == 8);
    assert(inv_fns.len <= 65536);
    var fb = wasm.FuncBuilder.init(wc.gpa, 4 + wc.lanes);
    defer fb.deinit();
    var ls: EmitLocals = .{
        .sh_l = try fb.add_local(wasm.val_i32),
        .w_l = try fb.add_local(wasm.val_i32),
        .tab_l = try fb.add_local(wasm.val_i32),
        .ptr_l = try fb.add_local(wasm.val_i32),
        .fr_ptr_l = try fb.add_local(wasm.val_i32),
        .fr_l = try fb.add_local(wasm.val_i32),
        .h_l = try fb.add_local(wasm.val_i64),
        .mask_l = try fb.add_local(wasm.val_i64),
        .tag_l = try fb.add_local(wasm.val_i64),
        .p_l = try fb.add_local(wasm.val_i64),
        .ek_l = try fb.add_local(wasm.val_i64),
        .tmp_l = try fb.add_local(wasm.val_i64),
    };
    try emit_inline_preamble(&fb, wc.lanes, &ls, true, true, impl_fns);
    if (sym_fn) |sf| {
        for (0..wc.lanes) |ln| ls.key[ln] = try fb.add_local(wasm.val_i64);
        try emit_sym_canon_call(&fb, wc.lanes, &ls, sf);
    } else {
        ls.key = ls.os;
    }
    try emit_hash_lanes(&fb, wc.lanes, &ls.key, ls.h_l);
    try fb.ld_set(ls.tab_l, ls.sh_l, off_sh_tab, false);
    try fb.ld_set(ls.mask_l, ls.sh_l, off_sh_mask, true);
    try fb.get_const_op(ls.key[wc.lanes - 1], topk, wasm.op_i64_or);
    try fb.local_set(ls.tag_l);
    try fb.bin_ll(ls.h_l, ls.mask_l, wasm.op_i64_and);
    try fb.local_set(ls.h_l);
    try fb.set_const(ls.p_l, 0);
    try emit_probe_loop(&fb, wc.lanes, &ls, inv_fns, impl_fns);
    try fb.end(); // $cold
    try emit_xfer_lanes(&fb, wjit.off_os, wc.lanes, &ls.os, true);
    for (0..4) |pi| try fb.local_get(@intCast(pi));
    try fb.call(wjit.cand_imp(wc.lanes, true));
    return wc.mb.add_func(wc.ty_emit_inline, &fb);
}

/// Emits internal `inline_emit_cand_cons(ctx, aid, im, mult, os0..os{L-1}) -> i32`.
/// Checks self-loop before `cons_fn` (when no implied actions), falls back to `jit_emit_cand_L`.
pub fn compile_inline_emit_cons(
    wc: *wjit.WasmCtx,
    cons_fn: u32,
    fast_fn: u32,
    has_impl: bool,
) wjit.CompileErr!u32 {
    assert(wc.lanes == 1 or wc.lanes == 2 or wc.lanes == 4 or wc.lanes == 8);
    assert(cons_fn >= wjit.import_names.len);
    var fb = wasm.FuncBuilder.init(wc.gpa, 4 + wc.lanes);
    defer fb.deinit();
    var ls: EmitLocals = .{
        .sh_l = 0,
        .w_l = try fb.add_local(wasm.val_i32),
        .tab_l = 0,
        .ptr_l = try fb.add_local(wasm.val_i32),
        .fr_ptr_l = 0,
        .fr_l = 0,
        .h_l = 0,
        .mask_l = 0,
        .tag_l = 0,
        .p_l = 0,
        .ek_l = 0,
        .tmp_l = try fb.add_local(wasm.val_i64),
    };
    try emit_inline_preamble(&fb, wc.lanes, &ls, false, !has_impl, &.{});
    try emit_xfer_lanes(&fb, wjit.off_os, wc.lanes, &ls.os, true);
    try fb.local_get(p_ctx);
    try fb.ptr_add(p_ctx, wjit.off_os);
    try fb.i32_const(0);
    try fb.ptr_add(p_ctx, off_inv_ok);
    try fb.call(cons_fn);
    try fb.br_if(0);
    try fb.ld_off(p_ctx, off_inv_ok, false);
    try fb.emit_op(wasm.op_i32_eqz);
    try fb.br_if(0);
    for (0..4 + wc.lanes) |pi| try fb.local_get(@intCast(pi));
    try fb.call(fast_fn);
    try fb.ret();
    try fb.end(); // $cold
    try emit_xfer_lanes(&fb, wjit.off_os, wc.lanes, &ls.os, true);
    for (0..4) |pi| try fb.local_get(@intCast(pi));
    try fb.call(wjit.cand_imp(wc.lanes, false));
    return wc.mb.add_func(wc.ty_emit_inline, &fb);
}

const BatchLocals = struct {
    sh_l: u32,
    w_l: u32,
    stop_l: u32,
    front_l: u32,
    chk_dl: u32,
    cap_l: u32,
    i_l: u32,
    cur_l: u32,
    st_tail_l: u32,
    slot_l: u32,
    ctx_s4_l: u32,
    r_l: u32,
    fr_l: u32,
};

fn emit_batch_precheck(
    fb: *wasm.FuncBuilder,
    bl: *const BatchLocals,
    p_lo: u32,
    p_out_st: u32,
) !void {
    try fb.block(); // $ok
    try fb.block(); // $bad
    try fb.ld_off(p_ctx, off_pend_head, false);
    try fb.ld_off(p_ctx, off_pend_tail, false);
    try fb.emit_op(wasm.op_i32_ne);
    try fb.br_if(0);
    try fb.ld_off(p_ctx, off_st_head, false);
    try fb.ld_off(p_ctx, off_st_tail, false);
    try fb.emit_op(wasm.op_i32_ne);
    try fb.br_if(0);
    try fb.br(1);
    try fb.end(); // $bad
    try fb.local_get(p_out_st);
    try fb.i32_const(-1);
    try fb.i32_store(2, 0);
    try fb.local_get(p_lo);
    try fb.ret();
    try fb.end(); // $ok
    try fb.ld_set(bl.stop_l, bl.sh_l, off_sh_stop, false);
    try fb.ld_set(bl.front_l, bl.sh_l, off_sh_front, false);
    try fb.ld_set(bl.chk_dl, bl.w_l, off_w_chk_dl, false);
    try fb.ld_set(bl.cap_l, bl.w_l, off_w_out_cap, true);
}

fn emit_batch_prep_state(fb: *wasm.FuncBuilder, lanes: u8, bl: *const BatchLocals) !void {
    try fb.local_get(bl.front_l);
    try fb.get_op(bl.i_l, wasm.op_i32_wrap_i64);
    try fb.i32_const(entry_shift(lanes));
    try fb.emit_op(wasm.op_i32_shl);
    try fb.emit_op(wasm.op_i32_add);
    try fb.local_set(bl.cur_l);
    try fb.ld_set(bl.st_tail_l, p_ctx, off_st_tail, false);
    try fb.local_get(bl.st_tail_l);
    try fb.i32_const(ring_mask_i32);
    try fb.emit_op(wasm.op_i32_and);
    try fb.local_set(bl.slot_l);
    try fb.local_get(bl.st_tail_l);
    try fb.i32_const(1);
    try fb.emit_op(wasm.op_i32_add);
    try fb.local_set(bl.st_tail_l);
    try fb.st_local(p_ctx, off_st_tail, bl.st_tail_l, false);
    try fb.st_local(p_ctx, off_cur_st_slot, bl.slot_l, false);
    try fb.st_local(p_ctx, off_bail_slot, bl.slot_l, false);
    try fb.st_local(p_ctx, wjit.off_cur, bl.cur_l, false);
    try fb.local_get(p_ctx);
    try fb.local_get(bl.slot_l);
    try fb.i32_const(2);
    try fb.emit_op(wasm.op_i32_shl);
    try fb.emit_op(wasm.op_i32_add);
    try fb.local_tee(bl.ctx_s4_l);
    try fb.local_get(bl.cur_l);
    try fb.i32_store(2, off_st_cur);
    try fb.st_zero(bl.ctx_s4_l, off_st_fresh, false);
    try fb.st_zero(bl.ctx_s4_l, off_st_rem, false);
    try fb.local_get(p_ctx);
    try fb.local_get(bl.slot_l);
    try fb.emit_op(wasm.op_i32_add);
    try fb.i32_const(0);
    try fb.i32_store8(0, off_st_done);
    try fb.st_zero(p_ctx, off_emitted, false);
}

fn emit_batch_retire(fb: *wasm.FuncBuilder, bl: *const BatchLocals, p_out_st: u32) !void {
    try fb.local_get(p_ctx);
    try fb.local_get(bl.slot_l);
    try fb.emit_op(wasm.op_i32_add);
    try fb.i32_const(1);
    try fb.i32_store8(0, off_st_done);
    try fb.block(); // $fast
    try fb.block(); // $slow
    try fb.local_get(bl.r_l);
    try fb.br_if(0);
    try fb.ld_off(p_ctx, off_pend_head, false);
    try fb.ld_off(p_ctx, off_pend_tail, false);
    try fb.emit_op(wasm.op_i32_ne);
    try fb.br_if(0);
    try fb.local_get(bl.chk_dl);
    try fb.if_void();
    try fb.ld_off(p_ctx, off_emitted, false);
    try fb.emit_op(wasm.op_i32_eqz);
    try fb.br_if(1);
    try fb.end();
    try fb.br(1);
    try fb.end(); // $slow
    try fb.local_get(p_out_st);
    try fb.local_get(bl.r_l);
    try fb.i32_store(2, 0);
    try fb.get_const_op(bl.i_l, 1, wasm.op_i64_add);
    try fb.ret();
    try fb.end(); // $fast
    try fb.st_local(p_ctx, off_st_head, bl.st_tail_l, false);
    try fb.local_get(bl.w_l);
    try fb.ld_off(bl.w_l, off_w_exp, true);
    try fb.i64_const(1);
    try fb.emit_op(wasm.op_i64_add);
    try fb.i64_store(3, off_w_exp);
    try fb.ld_set(bl.fr_l, bl.ctx_s4_l, off_st_fresh, false);
    try fb.local_get(bl.w_l);
    try fb.ld_off(bl.w_l, off_w_deg_sum, true);
    try fb.get_op(bl.fr_l, wasm.op_i64_extend_i32_u);
    try fb.emit_op(wasm.op_i64_add);
    try fb.i64_store(3, off_w_deg_sum);
    try fb.local_get(bl.fr_l);
    try fb.ld_off(bl.w_l, off_w_deg_max, false);
    try fb.emit_op(wasm.op_i32_gt_u);
    try fb.if_void();
    try fb.st_local(bl.w_l, off_w_deg_max, bl.fr_l, false);
    try fb.end();
    try fb.local_get(bl.w_l);
    try fb.local_get(bl.fr_l);
    try fb.i32_const(3);
    try fb.emit_op(wasm.op_i32_shl);
    try fb.emit_op(wasm.op_i32_add);
    try fb.local_tee(bl.ctx_s4_l);
    try fb.ld_off(bl.ctx_s4_l, off_w_deg_hist, true);
    try fb.i64_const(1);
    try fb.emit_op(wasm.op_i64_add);
    try fb.i64_store(3, off_w_deg_hist);
}

fn emit_batch_headroom(fb: *wasm.FuncBuilder, bl: *const BatchLocals, p_out_st: u32) !void {
    try fb.block(); // $ok_headroom
    try fb.block(); // $need_fallback
    try fb.ld_off(bl.stop_l, 0, false);
    try fb.br_if(0);
    try fb.local_get(bl.cap_l);
    try fb.ld_off(bl.w_l, off_w_out_len, true);
    try fb.emit_op(wasm.op_i64_sub);
    try fb.i64_const(max_fresh_i64);
    try fb.emit_op(wasm.op_i64_lt_u);
    try fb.br_if(0);
    try fb.ld_off(bl.w_l, off_w_budget, true);
    try fb.i64_const(max_fresh_i64);
    try fb.emit_op(wasm.op_i64_lt_u);
    try fb.br_if(0);
    try fb.br(1);
    try fb.end(); // $need_fallback
    try fb.local_get(p_out_st);
    try fb.i32_const(-1);
    try fb.i32_store(2, 0);
    try fb.local_get(bl.i_l);
    try fb.ret();
    try fb.end(); // $ok_headroom
}

/// Emits exported `expand_batch_fn(ctx, lo, hi, out_status) -> i64`.
/// Calls internal `expand_fn` directly to eliminate per-state `call_indirect` overhead.
pub fn compile_expand_batch(wc: *wjit.WasmCtx, expand_fn: u32) wjit.CompileErr!u32 {
    const p_lo: u32 = 1;
    const p_hi: u32 = 2;
    const p_out_st: u32 = 3;
    const i32_t = wasm.val_i32;
    const i64_t = wasm.val_i64;
    const ty_batch = try wc.mb.add_type(&.{ i32_t, i64_t, i64_t, i32_t }, &.{i64_t});
    var fb = wasm.FuncBuilder.init(wc.gpa, 4);
    defer fb.deinit();
    const bl: BatchLocals = .{
        .sh_l = try fb.add_local(i32_t),
        .w_l = try fb.add_local(i32_t),
        .stop_l = try fb.add_local(i32_t),
        .front_l = try fb.add_local(i32_t),
        .chk_dl = try fb.add_local(i32_t),
        .cap_l = try fb.add_local(i64_t),
        .i_l = try fb.add_local(i64_t),
        .cur_l = try fb.add_local(i32_t),
        .st_tail_l = try fb.add_local(i32_t),
        .slot_l = try fb.add_local(i32_t),
        .ctx_s4_l = try fb.add_local(i32_t),
        .r_l = try fb.add_local(i32_t),
        .fr_l = try fb.add_local(i32_t),
    };
    assert(wc.lanes == 1 or wc.lanes == 2 or wc.lanes == 4 or wc.lanes == 8);
    assert(expand_fn >= wjit.import_names.len);
    try fb.ld_set(bl.sh_l, p_ctx, off_sh, false);
    try fb.ld_set(bl.w_l, p_ctx, off_w, false);
    try fb.copy_local(bl.i_l, p_lo);
    try emit_batch_precheck(&fb, &bl, p_lo, p_out_st);
    try fb.block(); // $done
    try fb.loop(); // $batch
    try fb.bin_ll(bl.i_l, p_hi, wasm.op_i64_ge_u);
    try fb.br_if(1);
    try emit_batch_headroom(&fb, &bl, p_out_st);
    try emit_batch_prep_state(&fb, wc.lanes, &bl);
    try fb.local_get(p_ctx);
    try fb.call(expand_fn);
    try fb.local_set(bl.r_l);
    try emit_batch_retire(&fb, &bl, p_out_st);
    try fb.get_const_op(bl.i_l, 1, wasm.op_i64_add);
    try fb.local_set(bl.i_l);
    try fb.br(0);
    try fb.end(); // $batch
    try fb.end(); // $done
    try fb.local_get(p_out_st);
    try fb.i32_const(-1);
    try fb.i32_store(2, 0);
    try fb.local_get(p_hi);
    return wc.mb.add_func(ty_batch, &fb);
}
