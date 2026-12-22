//! CoreIR powerset filter building and narrow bitset variable matching.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_types = @import("general_ir_types.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const PowersetFilter = ir_types.PowersetFilter;
const PowersetProj = ir_types.PowersetProj;
const invalid = core_ir.invalid_id;
const invalid_u16 = ir_types.invalid_u16;
const none = value.none;

pub fn unwrap_powerset_base(self: *const Compiler, expr0: ExprId) ?ExprId {
    const args = @import("general_ir_comp_varref.zig").op_args_exact(
        self,
        expr0,
        .powerset,
        1,
    ) orelse return null;
    return args[0];
}

pub fn find_or_add_univ(
    pf: *PowersetFilter,
    pool: *value.ValuePool,
    v: ValueId,
) error{OutOfMemory}!?u4 {
    assert(pf.univ_len <= 12);
    assert(v != none);
    for (pf.univ_elems[0..pf.univ_len], 0..) |cur, i| {
        const eq = pool.value_eq(cur, v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (eq) return @intCast(i);
    }
    if (pf.univ_len >= 12) return null;
    const idx: u4 = @intCast(pf.univ_len);
    pf.univ_elems[pf.univ_len] = v;
    pf.univ_len += 1;
    return idx;
}

fn match_set_map_proj(
    self: *const Compiler,
    expr0: ExprId,
    q_sym: SymId,
) ?struct { proj: PowersetProj, tuple_idx: u16, field_name: core_ir.StrId } {
    const ci = self.ir();
    const expr = self.unwrap_pure_expr(expr0);
    if (ci.tags[expr] != .set_map) return null;
    const msym = ci.a[expr];
    const mset = self.unwrap_pure_expr(ci.b[expr]);
    if (ci.tags[mset] != .local_ref or ci.a[mset] != q_sym) return null;
    var melem = self.unwrap_pure_expr(ci.c[expr]);
    var target_sym = msym;
    var hops: u8 = 0;
    while (hops < 4 and ci.tags[melem] == .op_call and ci.c[melem] == 1) : (hops += 1) {
        const sinfo = ci.syms[ci.a[melem]];
        if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) break;
        const def = self.def_of(sinfo.def_idx);
        const ps = self.def_params(sinfo.def_idx);
        if (def.is_recursive or ps.len != 1) break;
        const call_arg = self.unwrap_pure_expr(ci.ids_slice(ci.b[melem], ci.c[melem])[0]);
        if (ci.tags[call_arg] != .local_ref or ci.a[call_arg] != target_sym) break;
        target_sym = ps[0];
        melem = self.unwrap_pure_expr(def.body);
    }
    if (ci.tags[melem] == .tuple_proj and ci.tags[ci.a[melem]] == .local_ref and
        ci.a[ci.a[melem]] == target_sym)
    {
        return .{
            .proj = .tuple_idx,
            .tuple_idx = @intCast(ci.b[melem] + 1),
            .field_name = invalid,
        };
    }
    if (ci.tags[melem] == .fcn_apply and ci.c[melem] == 1 and
        ci.tags[ci.a[melem]] == .local_ref and ci.a[ci.a[melem]] == target_sym)
    {
        const idx_e = self.unwrap_pure_expr(ci.ids_slice(ci.b[melem], ci.c[melem])[0]);
        if (ci.tags[idx_e] == .int_lit) {
            const iv = ci.int_lit_val(idx_e);
            if (iv >= 1 and iv <= 64) {
                return .{ .proj = .tuple_idx, .tuple_idx = @intCast(iv), .field_name = invalid };
            }
        }
    }
    if (ci.tags[melem] == .field_get and ci.tags[ci.a[melem]] == .local_ref and
        ci.a[ci.a[melem]] == target_sym)
    {
        return .{ .proj = .rec_field, .tuple_idx = 0, .field_name = ci.b[melem] };
    }
    return null;
}

fn build_ps_filter_from_set(
    pool: *value.ValuePool,
    qset: ValueId,
    proj: PowersetProj,
    tuple_idx: u16,
    field_name: core_ir.StrId,
) error{OutOfMemory}!?PowersetFilter {
    assert(qset != none);
    assert(pool.consistent());
    if (!pool.is_set(qset) or !pool.enumerable(qset)) return null;
    const qen = pool.elems(qset) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    const qlen = pool.elem_count(qen);
    if (qlen == 0 or qlen > 64) return null;
    var pf: PowersetFilter = .{
        .proj = proj,
        .tuple_idx = tuple_idx,
        .field_name = field_name,
    };
    var qi: u32 = 0;
    while (qi < qlen) : (qi += 1) {
        const member = pool.elem_at(qen, qi);
        if (!pool.is_set(member) or !pool.enumerable(member)) return null;
        const men = pool.elems(member) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const mlen = pool.elem_count(men);
        var mask: u16 = 0;
        var mi: u32 = 0;
        while (mi < mlen) : (mi += 1) {
            const bit = (try find_or_add_univ(&pf, pool, pool.elem_at(men, mi))) orelse
                return null;
            mask |= @as(u16, 1) << bit;
        }
        const w: usize = mask >> 6;
        const b: u6 = @intCast(mask & 63);
        pf.accept_bits[w] |= @as(u64, 1) << b;
    }
    return if (pf.univ_len > 0) pf else null;
}

pub fn find_ps_filter_in_body(
    self: *Compiler,
    q_sym: SymId,
    body: ExprId,
) error{OutOfMemory}!?u16 {
    const ci = self.ir();
    assert(body < ci.tags.len);
    if (self.ps_filters.items.len >= ir_common.max_ps_filters) return null;
    var conjs: [32]ExprId = undefined;
    const cn = self.flatten_pred_conjs(body, &conjs) orelse return null;
    for (conjs[0..cn]) |c0| {
        var c = self.unwrap_pure_expr(c0);
        var arg_expr: ExprId = invalid;
        var param_sym: core_ir.SymId = invalid;
        if (ci.tags[c] == .op_call and ci.c[c] == 1) {
            const sinfo = ci.syms[ci.a[c]];
            if (sinfo.def_idx != invalid and sinfo.def_idx < self.model.defs.len) {
                const def = self.def_of(sinfo.def_idx);
                const ps = self.def_params(sinfo.def_idx);
                if (!def.is_recursive and ps.len == 1) {
                    param_sym = ps[0];
                    arg_expr = ci.ids_slice(ci.b[c], ci.c[c])[0];
                    c = self.unwrap_pure_expr(def.body);
                }
            }
        }
        if (ci.tags[c] != .op or ci.op_of(c) != .in_set) continue;
        const args = ci.ids_slice(ci.b[c], ci.c[c]);
        if (args.len != 2) continue;
        const lhs = if (param_sym != invalid and ci.tags[args[0]] == .local_ref and
            ci.a[args[0]] == param_sym) arg_expr else args[0];
        const pinfo = match_set_map_proj(self, lhs, q_sym) orelse continue;
        const qset = (try self.eval_promoted_const(args[1])) orelse continue;
        const pf = (try build_ps_filter_from_set(
            self.pool,
            qset,
            pinfo.proj,
            pinfo.tuple_idx,
            pinfo.field_name,
        )) orelse continue;
        const idx: u16 = @intCast(self.ps_filters.items.len);
        try self.ps_filters.append(self.gpa, pf);
        return idx;
    }
    return null;
}

pub fn finish_action_powerset(
    self: *Compiler,
    expr: ExprId,
    slot: u16,
    pf_idx: u16,
) error{OutOfMemory}!void {
    assert(expr < self.ir().tags.len);
    assert(slot < ir_common.max_unit_locals);
    _ = try self.emit(.{ .op = .choice_powerset_init, .a = slot, .b = pf_idx }, expr);
}

pub fn try_find_narrow_bitset_var(self: *const Compiler, expr: ExprId) ?u16 {
    const vi = self.as_cur_var_id(expr) orelse return null;
    if (vi >= general_ir.max_mask_vars) return null;
    if (self.var_subset_univ[vi] == none) return null;
    return @intCast(vi);
}

comptime {
    _ = invalid;
    _ = invalid_u16;
}
