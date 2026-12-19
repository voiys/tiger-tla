//! Compiler SUBSET powerset filters and action hoist item resolution.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const ir_match = @import("general_ir_match.zig");
const is_plain_ident = ir_match.is_plain_ident;
const ir_types = @import("general_ir_types.zig");
const invalid_u16 = ir_types.invalid_u16;
const PowersetProj = ir_types.PowersetProj;
const PowersetFilter = ir_types.PowersetFilter;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const max_ps_filters = ir_common.max_ps_filters;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const Task = ir_comp_ctx.Task;
const bounded_set_upper = Compiler.bounded_set_upper;
const str_in_slice = Compiler.str_in_slice;

const ProjMatch = struct {
    proj: PowersetProj,
    tuple_idx: u16 = 0,
    field_name: StrId = invalid,
};

pub fn match_elem_proj(
    self: *Compiler,
    expr: NodeId,
    elem_name: StrId,
    env_id: u32,
) ?ProjMatch {
    assert(expr != invalid);
    assert(elem_name != invalid);
    assert(env_id < self.env.cells.items.len);
    var cur = expr;
    var cur_env = env_id;
    var cur_name = elem_name;
    var hops: u8 = 0;
    while (hops < 4) : (hops += 1) {
        switch (self.env.node(cur)) {
            .ident => |id| {
                if (id.module_alias == invalid and id.name == cur_name) {
                    return .{ .proj = .none };
                }
                return null;
            },
            .field_access => |fa| {
                if (is_plain_ident(self.env, fa.rec, cur_name)) {
                    return .{ .proj = .rec_field, .field_name = fa.field };
                }
                return null;
            },
            .fcn_apply => |fa| {
                const args = self.env.node_ids(fa.args);
                if (args.len != 1 or !is_plain_ident(self.env, fa.fcn, cur_name)) return null;
                const idx_e = self.env.node(args[0]);
                if (idx_e != .int_lit or idx_e.int_lit < 1 or idx_e.int_lit > 64) return null;
                return .{ .proj = .tuple_idx, .tuple_idx = @intCast(idx_e.int_lit) };
            },
            .apply => {
                const u = self.unwrap_unary_pure_def(cur, cur_env) orelse return null;
                if (!is_plain_ident(self.env, u.arg, cur_name)) return null;
                cur = u.body;
                cur_env = u.body_env;
                cur_name = u.param;
            },
            else => return null,
        }
    }
    return null;
}

pub fn build_powerset_filter(
    self: *Compiler,
    proj: ProjMatch,
    family: ValueId,
) error{OutOfMemory}!?u16 {
    assert(family != none);
    assert(self.env.frozen);
    if (self.ps_filters.items.len >= max_ps_filters) return null;
    const pool = &self.env.pool;
    if (!pool.is_set(family) or !pool.enumerable(family)) return null;
    const fc = pool.elems(family) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return null;
    const fn_cnt = pool.elem_count(fc);
    var pf: PowersetFilter = .{
        .proj = proj.proj,
        .tuple_idx = proj.tuple_idx,
        .field_name = proj.field_name,
    };
    var i: u32 = 0;
    while (i < fn_cnt) : (i += 1) {
        const mem_set = pool.elem_at(fc, i);
        if (!pool.is_set(mem_set) or !pool.enumerable(mem_set)) return null;
        const mc = pool.elems(mem_set) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else return null;
        const mn = pool.elem_count(mc);
        var mask: u16 = 0;
        var j: u32 = 0;
        while (j < mn) : (j += 1) {
            const raw_e = pool.elem_at(mc, j);
            const ev = pool.promote(raw_e) catch |err|
                if (err == error.OutOfMemory) return error.OutOfMemory else return null;
            const ui = (try find_or_add_univ(pool, &pf, ev)) orelse return null;
            mask |= @as(u16, 1) << @intCast(ui);
        }
        pf.accept_bits[mask >> 6] |= @as(u64, 1) << @intCast(mask & 63);
    }
    const idx: u16 = @intCast(self.ps_filters.items.len);
    try self.ps_filters.append(self.gpa, pf);
    return idx;
}

pub fn find_or_add_univ(
    pool: *ValuePool,
    pf: *PowersetFilter,
    v: ValueId,
) error{OutOfMemory}!?u8 {
    assert(pf.univ_len <= 12);
    assert(v != none);
    for (pf.univ_elems[0..pf.univ_len], 0..) |u, idx| {
        if (u == v) return @intCast(idx);
        const eq = pool.value_eq(u, v) catch |err| return ir_common.null_unless_oom(u8, err);
        if (eq) return @intCast(idx);
    }
    if (pf.univ_len >= 12) return null;
    const idx = pf.univ_len;
    pf.univ_elems[idx] = v;
    pf.univ_len += 1;
    return idx;
}

pub fn match_powerset_guard_expr(
    self: *Compiler,
    bound_name: StrId,
    guard: NodeId,
    env_id: u32,
) error{OutOfMemory}!?u16 {
    assert(bound_name != invalid);
    assert(guard != invalid);
    assert(env_id < self.env.cells.items.len);
    var lhs: NodeId = guard;
    var lhs_env: u32 = env_id;
    var family_node: NodeId = invalid;
    var family_env: u32 = env_id;
    if (self.unwrap_unary_pure_def(guard, env_id)) |u| {
        const be = self.env.node(u.body);
        if (be != .op or be.op.kind != .in_set) return null;
        const ba = self.env.node_ids(be.op.args);
        if (ba.len != 2 or !is_plain_ident(self.env, ba[0], u.param)) return null;
        lhs = u.arg;
        lhs_env = env_id;
        family_node = ba[1];
        family_env = u.body_env;
    } else {
        const ge = self.env.node(guard);
        if (ge != .op or ge.op.kind != .in_set) return null;
        const ga = self.env.node_ids(ge.op.args);
        if (ga.len != 2) return null;
        lhs = ga[0];
        family_node = ga[1];
    }
    const proj: ProjMatch = if (is_plain_ident(self.env, lhs, bound_name))
        .{ .proj = .none }
    else blk: {
        const sm = switch (self.env.node(lhs)) {
            .set_map => |m| m,
            else => return null,
        };
        const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return null;
        if (!is_plain_ident(self.env, bs[0].set_node, bound_name)) return null;
        const elem_n = self.env.str_ids(bs[0].names)[0];
        break :blk self.match_elem_proj(sm.elem, elem_n, lhs_env) orelse return null;
    };
    const fam = (try self.eval_promoted_const(family_node, family_env)) orelse return null;
    return self.build_powerset_filter(proj, fam);
}

pub fn is_card_of_param(self: *const Compiler, n: NodeId, param: StrId) bool {
    assert(n != invalid);
    assert(param != invalid);
    const a = switch (self.env.node(n)) {
        .apply => |ap| ap,
        else => return false,
    };
    const args = self.env.node_ids(a.args);
    return a.module_alias == invalid and args.len == 1 and
        std.mem.eql(u8, self.env.name_text(a.op_name), "Cardinality") and
        is_plain_ident(self.env, args[0], param);
}

pub fn eval_card_linear(
    self: *Compiler,
    n: NodeId,
    env_id: u32,
    param: StrId,
) error{OutOfMemory}!?i64 {
    assert(n != invalid);
    assert(env_id < self.env.cells.items.len);
    if (self.is_card_of_param(n, param)) return 1;
    const o = switch (self.env.node(n)) {
        .op => |op| op,
        else => return null,
    };
    if (o.kind != .mul) return null;
    const args = self.env.node_ids(o.args);
    if (args.len != 2) return null;
    const k_node: NodeId = if (self.is_card_of_param(args[0], param))
        args[1]
    else if (self.is_card_of_param(args[1], param))
        args[0]
    else
        return null;
    const kv = (try self.eval_promoted_const(k_node, env_id)) orelse return null;
    const ke = self.env.pool.get(kv);
    return if (ke.tag == .int_v) ke.i else null;
}

pub fn build_card_ps_filter(
    self: *Compiler,
    base_set: ValueId,
    mul_k: i64,
    cmp_kind: ast.OpKind,
    rhs_val: i64,
) error{OutOfMemory}!?u16 {
    assert(base_set != none);
    assert(self.env.frozen);
    if (self.ps_filters.items.len >= max_ps_filters) return null;
    const pool = &self.env.pool;
    if (!pool.is_set(base_set) or !pool.enumerable(base_set)) return null;
    const ub = bounded_set_upper(pool, base_set, 12) orelse return null;
    if (ub == 0) return null;
    const bc = pool.elems(base_set) catch |err| return if (err == error.OutOfMemory)
        error.OutOfMemory
    else
        null;
    const bn = pool.elem_count(bc);
    if (bn == 0 or bn > 12) return null;
    var pf: PowersetFilter = .{ .proj = .none };
    var i: u32 = 0;
    while (i < bn) : (i += 1) {
        const ev = pool.promote(pool.elem_at(bc, i)) catch |err|
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        _ = (try find_or_add_univ(pool, &pf, ev)) orelse return null;
    }
    const total_m: u32 = @as(u32, 1) << @intCast(pf.univ_len);
    var mask: u32 = 0;
    while (mask < total_m) : (mask += 1) {
        const lhs: i64 = @as(i64, @popCount(mask)) * mul_k;
        const ok = switch (cmp_kind) {
            .gt => lhs > rhs_val,
            .ge => lhs >= rhs_val,
            .lt => lhs < rhs_val,
            .le => lhs <= rhs_val,
            .eq => lhs == rhs_val,
            .ne => lhs != rhs_val,
            else => false,
        };
        if (ok) pf.accept_bits[mask >> 6] |= @as(u64, 1) << @intCast(mask & 63);
    }
    const idx: u16 = @intCast(self.ps_filters.items.len);
    try self.ps_filters.append(self.gpa, pf);
    return idx;
}

pub fn match_card_powerset_guard(
    self: *Compiler,
    bound_name: StrId,
    guard: NodeId,
    env_id: u32,
    base_set: ValueId,
) error{OutOfMemory}!?u16 {
    assert(bound_name != invalid);
    assert(guard != invalid);
    assert(env_id < self.env.cells.items.len);
    var gn = guard;
    var ge_env = env_id;
    var pname = bound_name;
    if (self.unwrap_unary_pure_def(guard, env_id)) |u| {
        if (!is_plain_ident(self.env, u.arg, bound_name)) return null;
        gn = u.body;
        ge_env = u.body_env;
        pname = u.param;
    }
    const e = self.env.node(gn);
    if (e != .op) return null;
    const args = self.env.node_ids(e.op.args);
    if (args.len != 2) return null;
    if (e.op.kind == .ne and is_plain_ident(self.env, args[0], pname)) {
        const rv = (try self.eval_promoted_const(args[1], ge_env)) orelse return null;
        if (self.env.pool.is_set(rv) and self.env.pool.get(rv).n == 0) {
            return self.build_card_ps_filter(base_set, 1, .gt, 0);
        }
        return null;
    }
    switch (e.op.kind) {
        .gt, .ge, .lt, .le, .eq, .ne => {},
        else => return null,
    }
    if (try self.eval_card_linear(args[0], ge_env, pname)) |m0| {
        const rv = (try self.eval_promoted_const(args[1], ge_env)) orelse return null;
        const re = self.env.pool.get(rv);
        if (re.tag == .int_v) return self.build_card_ps_filter(base_set, m0, e.op.kind, re.i);
    }
    return null;
}

pub fn find_ps_filter_in_body(
    self: *Compiler,
    bname: StrId,
    body: NodeId,
    env_id: u32,
    base_node: NodeId,
) error{OutOfMemory}!?struct { fid: u16, skip_first: bool } {
    assert(bname != invalid);
    assert(body != invalid);
    assert(env_id < self.env.cells.items.len);
    var cur = body;
    var cur_env = env_id;
    var cur_name = bname;
    var direct_conj = true;
    var hops: u8 = 0;
    while (hops < 3) : (hops += 1) {
        switch (self.env.node(cur)) {
            .label => |lb| cur = lb.body,
            .quant => |q| if (!q.is_forall) {
                direct_conj = false;
                cur = q.body;
            } else break,
            .let_in => |l| if (l.insts.len == 0) {
                direct_conj = false;
                cur = l.body;
            } else break,
            .apply => |ap| {
                const mapped = self.peel_def_with_param(ap, cur_env, cur_name) orelse break;
                direct_conj = false;
                cur = mapped.body;
                cur_env = mapped.body_env;
                cur_name = mapped.param;
            },
            else => break,
        }
    }
    const be = self.env.node(cur);
    if (be != .op or (be.op.kind != .conj_list and be.op.kind != .and_op)) return null;
    const cargs = self.env.node_ids(be.op.args);
    if (direct_conj and cargs.len >= 2) {
        if (try self.match_powerset_guard_expr(cur_name, cargs[0], cur_env)) |f_idx| {
            return .{ .fid = f_idx, .skip_first = true };
        }
    }
    const base_val = (try self.eval_promoted_const(base_node, env_id)) orelse return null;
    for (cargs) |ca| {
        if (try self.match_card_powerset_guard(cur_name, ca, cur_env, base_val)) |f_idx| {
            return .{ .fid = f_idx, .skip_first = false };
        }
    }
    return null;
}

pub fn finish_action_powerset(
    self: *Compiler,
    ti: usize,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(bounds.len == 1);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    const fb = self.flat_bounds.items[t.aux1];
    const bname = self.env.str_ids(bounds[0].names)[0];
    const ps_base = self.unwrap_powerset_base(bounds[0].set_node) orelse bounds[0].set_node;
    var fid: u16 = invalid_u16;
    var skip_first = false;
    if (try self.find_ps_filter_in_body(bname, body, t.env, ps_base)) |hit| {
        fid = hit.fid;
        skip_first = hit.skip_first;
    }
    _ = try self.emit(.{
        .op = .choice_powerset_init,
        .flags = fb.arity,
        .a = fb.val_slot,
        .b = fid,
    }, t.node);
    const br = (try self.bind_flat_bounds(t.aux1, t.aux2, t.bind_limit)) orelse return;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_fbounds, .aux1 = t.aux1 });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = br.base });
    if (skip_first) {
        const cargs = self.env.node_ids(self.env.node(body).op.args);
        var k = cargs.len;
        while (k > 1) {
            k -= 1;
            try self.push_child(t, .{
                .kind = .action,
                .node = cargs[k],
                .primed = false,
                .bind_limit = br.head,
            });
        }
    } else {
        try self.push_child(t, .{
            .kind = .action,
            .node = body,
            .primed = false,
            .bind_limit = br.head,
        });
    }
}

pub fn push_bound_set_expr(self: *Compiler, set_node: NodeId, t: Task) error{OutOfMemory}!void {
    assert(set_node != invalid);
    assert(t.env < self.env.cells.items.len);
    const dom_arg = self.unwrap_domain_arg(set_node);
    try self.push_child(t, .{
        .kind = .expr,
        .node = dom_arg orelse set_node,
        .lazy = dom_arg != null,
        .enum_const_set = dom_arg == null,
    });
}

const PeeledDefParam = struct {
    body: NodeId,
    body_env: u32,
    param: StrId,
};

pub fn peel_def_with_param(
    self: *Compiler,
    ap: @FieldType(ast.Expr, "apply"),
    env_id: u32,
    arg_name: StrId,
) ?PeeledDefParam {
    assert(env_id < self.env.cells.items.len);
    assert(arg_name != invalid);
    const all_args = self.env.node_ids(ap.args);
    const res = self.resolve_ref_or_flag(ap.op_name, ap.module_alias, env_id, all_args) orelse
        return null;
    const args = all_args[res.skip..];
    if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) return null;
    const d = res.sym.id;
    const def = self.env.def_of(d);
    if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return null;
    const prms = self.env.def_params(d);
    if (prms.len != args.len) return null;
    var matched_p: StrId = invalid;
    for (args, 0..) |a, idx| {
        if (prms[idx].arity != 0) return null;
        if (is_plain_ident(self.env, a, arg_name)) {
            if (matched_p != invalid) return null;
            matched_p = prms[idx].name;
        }
    }
    if (matched_p == invalid) return null;
    return .{
        .body = def.body,
        .body_env = self.env.scopes.items[res.scope].root,
        .param = matched_p,
    };
}

pub fn try_find_narrow_bitset_var(
    self: *Compiler,
    set_node: NodeId,
    bname: StrId,
    body: NodeId,
    env_id: u32,
) error{OutOfMemory}!?struct { vi: u16, dom_cid: u16 } {
    assert(set_node != invalid);
    assert(bname != invalid);
    assert(body != invalid);
    assert(env_id < self.env.cells.items.len);
    if (!self.has_bitset_var()) return null;
    const dom_c = (try self.eval_promoted_const(set_node, env_id)) orelse return null;
    var cur = body;
    var cur_env = env_id;
    var cur_name = bname;
    var hops: u8 = 0;
    while (hops < 3) : (hops += 1) {
        switch (self.env.node(cur)) {
            .label => |lb| cur = lb.body,
            .let_in => |l| if (l.insts.len == 0) {
                cur = l.body;
            } else break,
            .apply => |ap| {
                const mapped = self.peel_def_with_param(ap, cur_env, cur_name) orelse break;
                cur = mapped.body;
                cur_env = mapped.body_env;
                cur_name = mapped.param;
            },
            else => break,
        }
    }
    const be = self.env.node(cur);
    if (be != .op or (be.op.kind != .conj_list and be.op.kind != .and_op)) return null;
    for (self.env.node_ids(be.op.args)) |ca| {
        const ce = self.env.node(ca);
        if (ce != .op or ce.op.kind != .in_set) continue;
        const ia = self.env.node_ids(ce.op.args);
        if (ia.len != 2 or !is_plain_ident(self.env, ia[0], cur_name)) continue;
        const id = switch (self.env.node(ia[1])) {
            .ident => |i| i,
            else => continue,
        };
        const res = (try ir_common.resolve_ref_soft(
            self.env,
            id.name,
            id.module_alias,
            cur_env,
            &.{},
        )) orelse continue;
        if (res.kind != .sym or res.sym.kind != .variable) continue;
        const vi = self.env.var_index.get(res.name) orelse continue;
        if (vi >= max_mask_vars or self.var_subset_univ[vi] == none) continue;
        const eq = self.env.pool.value_eq(
            self.var_subset_univ[vi],
            dom_c,
        ) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => false,
        };
        if (!eq) continue;
        const cid = (try self.intern_const(dom_c)) orelse return null;
        return .{ .vi = @intCast(vi), .dom_cid = cid };
    }
    return null;
}

pub const ActionHoistItem = struct {
    kind: enum(u8) { expr, cmp_ne, cmp_le },
    lhs: NodeId,
    rhs: NodeId = invalid,
    env: u32,
    bind_limit: u16,
};

pub fn resolve_hoist_body(
    self: *Compiler,
    root: NodeId,
    env_id: u32,
    bind_limit: u16,
    forbid: *[32]StrId,
    nf: *usize,
) ?struct { node: NodeId, env: u32, bl: u16 } {
    assert(root != invalid);
    assert(env_id < self.env.cells.items.len);
    var cur = root;
    var cur_env = env_id;
    var cur_bl = bind_limit;
    var hops: u8 = 0;
    while (hops < 3) : (hops += 1) {
        switch (self.env.node(cur)) {
            .label => |lb| cur = lb.body,
            .let_in => |l| {
                if (l.insts.len != 0) break;
                const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, l.defs);
                if (nf.* + dids.len > forbid.len) break;
                for (dids) |did| {
                    forbid[nf.*] = self.env.def_of(did).name;
                    nf.* += 1;
                }
                cur = l.body;
            },
            .apply => |ap| {
                const all_args = self.env.node_ids(ap.args);
                if (ap.module_alias != invalid or str_in_slice(forbid[0..nf.*], ap.op_name)) {
                    break;
                }
                const res = self.resolve_ref_or_flag(
                    ap.op_name,
                    ap.module_alias,
                    cur_env,
                    all_args,
                ) orelse break;
                if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) break;
                const def = self.env.def_of(res.sym.id);
                const prms = self.env.def_params(res.sym.id);
                const args = all_args[res.skip..];
                if (def.is_recursive or def.body == invalid or prms.len != args.len or
                    self.env.def_impure.items[res.sym.id]) break;
                if (nf.* + prms.len > forbid.len) break;
                var need_outer_bl = false;
                for (prms, 0..) |pr, idx| {
                    if (pr.arity != 0) return null;
                    if (self.is_bound_arg_in_forbid(args[idx], forbid[0..nf.*])) {
                        forbid[nf.*] = pr.name;
                        nf.* += 1;
                    } else if (cur_bl != 0 and
                        is_plain_ident(self.env, args[idx], pr.name) and
                        self.lookup_bind(pr.name, cur_bl) != null)
                    {
                        need_outer_bl = true;
                    } else {
                        return null;
                    }
                }
                cur = def.body;
                cur_env = self.env.scopes.items[res.scope].root;
                if (!need_outer_bl) cur_bl = 0;
            },
            else => break,
        }
    }
    return .{ .node = cur, .env = cur_env, .bl = cur_bl };
}
