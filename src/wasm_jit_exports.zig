//! C-ABI runtime exports linked into `tiger-tla-core.wasm` for dynamic WASM `gpu_ir` modules.
//! Re-exports the 20 `"env"` helper functions imported by `gpu_jit_wasm.zig`.
//! Boundary checks use `@trap()` so they remain active under `ReleaseFast`.

const internal = @import("tiger_tla_internal");
const ops = internal.gpu_jit_rt_ops;
const E = internal.gpu_jit_rt_types.ExecCtx;

inline fn require(ok: bool) void {
    if (!ok) @trap();
}

export fn jit_emit_cand_1(ctx: *E, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    require(ctx.jp.lanes == 1);
    return ops.jit_emit_cand_1(ctx, aid, im, mult);
}
export fn jit_emit_cand_2(ctx: *E, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    require(ctx.jp.lanes == 2);
    return ops.jit_emit_cand_2(ctx, aid, im, mult);
}
export fn jit_emit_cand_4(ctx: *E, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    require(ctx.jp.lanes == 4);
    return ops.jit_emit_cand_4(ctx, aid, im, mult);
}
export fn jit_emit_cand_8(ctx: *E, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    require(ctx.jp.lanes == 8);
    return ops.jit_emit_cand_8(ctx, aid, im, mult);
}
export fn jit_emit_cand_fast_1(ctx: *E, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    require(ctx.jp.lanes == 1);
    return ops.jit_emit_cand_fast_1(ctx, aid, im, mult);
}
export fn jit_emit_cand_fast_2(ctx: *E, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    require(ctx.jp.lanes == 2);
    return ops.jit_emit_cand_fast_2(ctx, aid, im, mult);
}
export fn jit_emit_cand_fast_4(ctx: *E, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    require(ctx.jp.lanes == 4);
    return ops.jit_emit_cand_fast_4(ctx, aid, im, mult);
}
export fn jit_emit_cand_fast_8(ctx: *E, aid: u32, im: u64, mult: u64) callconv(.c) c_int {
    require(ctx.jp.lanes == 8);
    return ops.jit_emit_cand_fast_8(ctx, aid, im, mult);
}
export fn jit_int_in_slice(ctx: *E, start: u32, len: u32, v: u64, out: *u64) callconv(.c) c_int {
    require(start <= ctx.jp.prog.values.len);
    require(len <= ctx.jp.prog.values.len - start);
    return ops.jit_int_in_slice(ctx, start, len, v, out);
}
export fn jit_int_div_floor(a: u64, b: u64, out: *u64) callconv(.c) c_int {
    require(@intFromPtr(out) % @alignOf(u64) == 0);
    return ops.jit_int_div_floor(a, b, out);
}
export fn jit_int_mod(a: u64, b: u64, out: *u64) callconv(.c) c_int {
    require(@intFromPtr(out) % @alignOf(u64) == 0);
    return ops.jit_int_mod(a, b, out);
}
export fn jit_lut_lookup(ctx: *E, start: u32, len: u32, idx: u64, out: *u64) callconv(.c) c_int {
    require(start <= ctx.jp.prog.values.len);
    require(len <= ctx.jp.prog.values.len - start);
    return ops.jit_lut_lookup(ctx, start, len, idx, out);
}
export fn jit_patch_bit_set_dyn(ctx: *E, bit_v: u64) callconv(.c) c_int {
    require(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    return ops.jit_patch_bit_set_dyn(ctx, bit_v);
}
export fn jit_seq_index(
    ctx: *E,
    src_ptr: [*]const u64,
    layout: u32,
    check_oa: u32,
    idx_v: u64,
    out: *u64,
) callconv(.c) c_int {
    require(check_oa <= 1);
    return ops.jit_seq_index(ctx, src_ptr, layout, check_oa, idx_v, out);
}
export fn jit_seq_tail(
    ctx: *E,
    from_ptr: [*]const u64,
    from_layout: u32,
    to_layout: u32,
    check_oa: u32,
    patch: u32,
) callconv(.c) c_int {
    require(check_oa <= 1 and patch <= 1);
    return ops.jit_seq_tail(ctx, from_ptr, from_layout, to_layout, check_oa, patch);
}
export fn jit_seq_append(
    ctx: *E,
    from_ptr: [*]const u64,
    from_layout: u32,
    to_layout: u32,
    elem_v: u64,
    flags: u32,
) callconv(.c) c_int {
    require(flags <= 3);
    return ops.jit_seq_append(ctx, from_ptr, from_layout, to_layout, elem_v, flags);
}
export fn jit_seq_copy(
    ctx: *E,
    from_ptr: [*]const u64,
    from_layout: u32,
    to_layout: u32,
    check_oa: u32,
    patch: u32,
) callconv(.c) c_int {
    require(check_oa <= 1 and patch <= 1);
    return ops.jit_seq_copy(ctx, from_ptr, from_layout, to_layout, check_oa, patch);
}
export fn jit_fcn_index(
    ctx: *E,
    src_ptr: [*]const u64,
    layout: u32,
    check_oa: u32,
    key_v: u64,
    out: *u64,
) callconv(.c) c_int {
    require(check_oa <= 1);
    return ops.jit_fcn_index(ctx, src_ptr, layout, check_oa, key_v, out);
}
export fn jit_except_update(ctx: *E, layout: u32, key_v: u64, val_v: u64) callconv(.c) c_int {
    require(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    return ops.jit_except_update(ctx, layout, key_v, val_v);
}
export fn jit_host_eval(
    ctx: *E,
    cur_ptr: [*]const u64,
    rid: u32,
    write_mode: u32,
    out_val: ?*u64,
) callconv(.c) c_int {
    require(write_mode <= 1);
    const eval_fn = ctx.sh.host_eval orelse return 1;
    require(region_id_ok(ctx, rid));
    const os_ptr: ?[*]u64 = if (write_mode != 0) &ctx.os else null;
    const oa_ptr: ?[*]u64 = if (write_mode != 0) &ctx.oa else null;
    return eval_fn(ctx.sh.host_ctx, ctx.wid, rid, cur_ptr, os_ptr, oa_ptr, out_val);
}
fn region_id_ok(ctx: *const E, rid: u32) bool {
    require(ctx.jp.lanes >= 1 and ctx.jp.lanes <= 8);
    return rid < ctx.jp.prog.host_regions.len;
}
