//! Compiler EXCEPT flattening and quantifier filter lowering.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const ir_match = @import("general_ir_match.zig");
const push_expr_children_cap = ir_match.push_expr_children_cap;
const is_plain_ident = ir_match.is_plain_ident;
const ir_types = @import("general_ir_types.zig");
const Op = ir_types.Op;
const ir_common = @import("general_ir_common.zig");
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const FlatExceptUpdate = ir_comp_ctx.FlatExceptUpdate;
const Task = ir_comp_ctx.Task;
const TaskKind = ir_comp_ctx.TaskKind;
const is_single_simple_bound = Compiler.is_single_simple_bound;

pub fn flatten_except_updates(
    self: *Compiler,
    updates_r: ast.RangeSlice,
    bind_limit: u16,
    prefix_key: NodeId,
) error{OutOfMemory}!void {
    assert(updates_r.len > 0);
    assert(self.env.frozen);
    const Work = struct { elems: [16]ast.ExceptPathElem, len: u8, value: NodeId };
    var work: [32]Work = undefined;
    var sp: usize = 0;
    const ups = self.slice_exc_ups(updates_r);
    if (ups.len > work.len) return self.append_flat_except_raw(ups, prefix_key);
    var k: usize = ups.len;
    while (k > 0) {
        k -= 1;
        const p = self.slice_exc_paths(ups[k].path);
        const off: usize = @intFromBool(prefix_key != invalid);
        assert(p.len > 0);
        assert(p.len + off <= 16);
        var w: Work = .{
            .elems = undefined,
            .len = @intCast(p.len + off),
            .value = ups[k].value,
        };
        if (prefix_key != invalid) {
            w.elems[0] = .{ .is_field = false, .key_node = prefix_key, .field_name = invalid };
        }
        @memcpy(w.elems[off..][0..p.len], p);
        work[sp] = w;
        sp += 1;
    }
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        sp -= 1;
        const cur = work[sp];
        if (steps < 64 and self.try_expand_at_except(
            cur.elems[0..cur.len],
            cur.value,
            bind_limit,
            &work,
            &sp,
        )) {
            continue;
        }
        const pstart: u32 = @intCast(self.flat_except_paths.items.len);
        try self.flat_except_paths.appendSlice(self.gpa, cur.elems[0..cur.len]);
        try self.flat_except_ups.append(self.gpa, .{
            .path_start = pstart,
            .path_len = cur.len,
            .value = cur.value,
        });
    }
}

pub fn try_expand_at_except(
    self: *const Compiler,
    prefix: []const ast.ExceptPathElem,
    val_node: NodeId,
    bind_limit: u16,
    work: anytype,
    sp: *usize,
) bool {
    assert(prefix.len > 0);
    assert(val_node != invalid);
    const inner = switch (self.env.node(val_node)) {
        .except => |e| e,
        else => return false,
    };
    if (self.env.node(inner.base) != .at_val) return false;
    const in_ups = self.slice_exc_ups(inner.updates);
    if (in_ups.len == 0 or sp.* + in_ups.len > work.len) return false;
    if (in_ups.len > 1 and !self.except_prefix_cheap(prefix, bind_limit)) return false;
    for (in_ups) |iu| {
        if (iu.path.len == 0 or prefix.len + iu.path.len > 16) return false;
    }
    var k: usize = in_ups.len;
    while (k > 0) {
        k -= 1;
        const ip = self.slice_exc_paths(in_ups[k].path);
        var w = &work[sp.*];
        @memcpy(w.elems[0..prefix.len], prefix);
        @memcpy(w.elems[prefix.len..][0..ip.len], ip);
        w.len = @intCast(prefix.len + ip.len);
        w.value = in_ups[k].value;
        sp.* += 1;
    }
    return true;
}

pub fn step_compile_except_var(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ex = self.env.node(t.node).except;
    if (t.step == 0) {
        const at_slot = self.alloc_locals(1) orelse return;
        const ubase: u32 = @intCast(self.flat_except_ups.items.len);
        const pbase: u32 = @intCast(self.flat_except_paths.items.len);
        const pkey: NodeId = if (t.lazy) t.aux2 else invalid;
        try self.flatten_except_updates(ex.updates, t.bind_limit, pkey);
        const ci: u32 = @intCast(self.ev_ctxs.items.len);
        try self.ev_ctxs.append(self.gpa, .{
            .var_idx = @intCast(t.aux1),
            .ubase = ubase,
            .uend = @intCast(self.flat_except_ups.items.len),
            .pbase = pbase,
        });
        if (!t.lazy) {
            _ = try self.emit(.{ .op = .except_var_begin, .a = @intCast(t.aux1) }, t.node);
        }
        const tk = &self.tasks.items[ti];
        tk.slot = at_slot;
        tk.aux1 = ci;
        tk.aux2 = 0;
        tk.aux3 = 0;
        tk.aux4 = 0;
        tk.step = 1;
        return;
    }
    const ci: usize = t.aux1;
    assert(ci < self.ev_ctxs.items.len);
    const ctx = self.ev_ctxs.items[ci];
    const u_idx = t.aux3;
    if (u_idx >= ctx.uend - ctx.ubase) {
        if (!t.lazy) {
            _ = try self.emit(.{ .op = .except_var_end, .a = ctx.var_idx }, t.node);
        }
        self.flat_except_ups.shrinkRetainingCapacity(ctx.ubase);
        self.flat_except_paths.shrinkRetainingCapacity(ctx.pbase);
        assert(ci + 1 == self.ev_ctxs.items.len);
        _ = self.ev_ctxs.pop();
        self.release_locals(t.slot);
        _ = self.tasks.pop();
        return;
    }
    const fu = self.flat_except_ups.items[ctx.ubase + u_idx];
    try self.step_except_var_update(ti, fu);
}

pub fn expr_uses_at(self: *const Compiler, root: NodeId) bool {
    assert(root != invalid);
    assert(self.env.frozen);
    var stk: [128]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const nid = stk[sp];
        if (self.env.node(nid) == .at_val) return true;
        if (!push_expr_children_cap(self.env, &stk, &sp, nid)) return true;
    }
    return sp > 0;
}

pub fn step_except_var_update(
    self: *Compiler,
    ti: usize,
    up: FlatExceptUpdate,
) error{OutOfMemory}!void {
    const path = self.flat_except_paths.items[up.path_start..][0..up.path_len];
    return self.step_except_update_impl(true, ti, path, up.value);
}

pub fn push_bound_kids(
    self: *const Compiler,
    stk: *[32]NodeId,
    sp: *usize,
    bounds: []const ast.Bound,
    body: NodeId,
    name: StrId,
) bool {
    assert(body != invalid);
    assert(name != invalid);
    assert(sp.* <= stk.len);
    var shadowed = false;
    for (bounds) |b| {
        if (b.set_node != invalid) {
            if (sp.* >= stk.len) return false;
            stk[sp.*] = b.set_node;
            sp.* += 1;
        }
        for (self.env.str_ids(b.names)) |nm| {
            if (nm == name) shadowed = true;
        }
    }
    if (!shadowed) {
        if (sp.* >= stk.len) return false;
        stk[sp.*] = body;
        sp.* += 1;
    }
    return true;
}

pub fn node_mentions_name(self: *const Compiler, root: NodeId, name: StrId) bool {
    assert(root != invalid);
    assert(name != invalid);
    assert(self.env.store.nodes.items.len > 0);
    var stk: [32]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        switch (self.env.node(stk[sp])) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .ident => |id| if (id.module_alias == invalid and id.name == name) return true,
            .apply => |a| {
                if (a.module_alias == invalid and a.op_name == name) return true;
                const args = self.env.node_ids(a.args);
                if (sp + args.len > stk.len) return true;
                for (args) |arg| {
                    stk[sp] = arg;
                    sp += 1;
                }
            },
            .op => |o| {
                const args = self.env.node_ids(o.args);
                if (sp + args.len > stk.len) return true;
                for (args) |arg| {
                    stk[sp] = arg;
                    sp += 1;
                }
            },
            .fcn_apply => |fa| {
                const args = self.env.node_ids(fa.args);
                if (sp + 1 + args.len > stk.len) return true;
                stk[sp] = fa.fcn;
                sp += 1;
                for (args) |arg| {
                    stk[sp] = arg;
                    sp += 1;
                }
            },
            .field_access => |fa| {
                if (sp >= stk.len) return true;
                stk[sp] = fa.rec;
                sp += 1;
            },
            .label => |lb| {
                if (sp >= stk.len) return true;
                stk[sp] = lb.body;
                sp += 1;
            },
            .if_expr => |ie| {
                if (sp + 3 > stk.len) return true;
                stk[sp] = ie.cond;
                stk[sp + 1] = ie.then_br;
                stk[sp + 2] = ie.else_br;
                sp += 3;
            },
            .set_filter => |sf| {
                if (!self.push_bound_kids(&stk, &sp, &.{sf.bound}, sf.pred, name)) return true;
            },
            .set_map => |sm| {
                const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
                if (!self.push_bound_kids(&stk, &sp, bs, sm.elem, name)) return true;
            },
            else => return true,
        }
    }
    return sp > 0;
}

const PairPredMatch = struct { key_node: NodeId, edge_node: NodeId };

pub fn match_elem_first_in_set(self: *const Compiler, pred: NodeId, elem_name: StrId) ?NodeId {
    assert(pred != invalid);
    assert(elem_name != invalid);
    assert(self.env.store.nodes.items.len > 0);
    const pe = self.env.node(pred);
    if (pe != .op or pe.op.kind != .in_set) return null;
    const args = self.env.node_ids(pe.op.args);
    if (args.len != 2) return null;
    const fa = self.env.node(args[0]);
    if (fa != .fcn_apply) return null;
    if (!is_plain_ident(self.env, fa.fcn_apply.fcn, elem_name)) return null;
    const fargs = self.env.node_ids(fa.fcn_apply.args);
    if (fargs.len != 1) return null;
    const ix = self.env.node(fargs[0]);
    if (ix != .int_lit or ix.int_lit != 1) return null;
    if (self.node_mentions_name(args[1], elem_name)) return null;
    return args[1];
}

pub fn match_pair_in_edge_set(
    self: *const Compiler,
    pred: NodeId,
    elem_name: StrId,
) ?PairPredMatch {
    assert(pred != invalid);
    assert(elem_name != invalid);
    const pe = self.env.node(pred);
    if (pe != .op or pe.op.kind != .in_set) return null;
    const args = self.env.node_ids(pe.op.args);
    if (args.len != 2) return null;
    const te = self.env.node(args[0]);
    if (te != .op or te.op.kind != .tuple) return null;
    const items = self.env.node_ids(te.op.args);
    if (items.len != 2) return null;
    if (!is_plain_ident(self.env, items[1], elem_name)) return null;
    if (self.node_mentions_name(items[0], elem_name)) return null;
    if (self.node_mentions_name(args[1], elem_name)) return null;
    return .{ .key_node = items[0], .edge_node = args[1] };
}

pub fn match_exists_pair_in_edge_set(
    self: *const Compiler,
    pred: NodeId,
    elem_name: StrId,
) ?PairPredMatch {
    assert(pred != invalid);
    assert(elem_name != invalid);
    const qe = self.env.node(pred);
    if (qe != .quant or qe.quant.is_forall) return null;
    const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, qe.quant.bounds);
    if (bounds.len != 1 or bounds[0].is_tuple or bounds[0].names.len != 1 or
        bounds[0].set_node == invalid) return null;
    const v_name = self.env.str_ids(bounds[0].names)[0];
    if (v_name == elem_name) return null;
    const pm = self.match_pair_in_edge_set(qe.quant.body, elem_name) orelse return null;
    if (!is_plain_ident(self.env, pm.key_node, v_name)) return null;
    if (self.node_mentions_name(bounds[0].set_node, elem_name)) return null;
    if (self.node_mentions_name(pm.edge_node, v_name)) return null;
    return .{ .key_node = bounds[0].set_node, .edge_node = pm.edge_node };
}

pub const QuantFilterSrc = struct {
    bound: ast.Bound,
    pred: NodeId,
    env: u32,
    bind: u16,
    pushed_apply: bool = false,
    apply_bbase: u32 = 0,
};

pub fn resolve_quant_filter_src(
    self: *Compiler,
    set_node: NodeId,
    t: Task,
) error{OutOfMemory}!?QuantFilterSrc {
    assert(set_node != invalid);
    assert(t.env < self.env.cells.items.len);
    if (self.resolve_in_filter(set_node, t.env, t.bind_limit)) |fl| {
        return .{ .bound = fl.bound, .pred = fl.pred, .env = fl.set_env, .bind = fl.set_bind };
    }
    if (self.inline_depth >= max_inline_depth) return null;
    const tgt = self.resolve_apply_filter_target(set_node, t.env, t.bind_limit) orelse
        return null;
    const sf = self.env.node(tgt.body).set_filter;
    const br = (try self.push_thunk_binds(
        self.env.def_params(tgt.def_id),
        tgt.args,
        tgt.base_bind,
        tgt.arg_env,
        tgt.arg_bl,
    )) orelse return null;
    return .{
        .bound = sf.bound,
        .pred = sf.pred,
        .env = tgt.body_env,
        .bind = br.head,
        .pushed_apply = true,
        .apply_bbase = br.base,
    };
}

pub fn push_single_qf_task(
    self: *Compiler,
    t: Task,
    bounds: []const ast.Bound,
    src: anytype,
    is_forall: bool,
    is_pair: bool,
    sf_name: StrId,
    body: NodeId,
    key_node: NodeId,
    edge_node: NodeId,
    kind: TaskKind,
    allow_pair: bool,
) error{OutOfMemory}!void {
    assert(bounds.len == 1);
    assert(body != invalid);
    assert(sf_name != invalid);
    try self.push_qf_task(t, .{
        .is_forall = is_forall,
        .is_pair = is_pair,
        .outer_name = self.env.str_ids(bounds[0].names)[0],
        .outer_body = body,
        .outer_env = t.env,
        .outer_bind = t.bind_limit,
        .sf_name = sf_name,
        .sf_set = src.bound.set_node,
        .sf_pred = src.pred,
        .sf_env = src.env,
        .sf_bind = src.bind,
        .key_node = key_node,
        .edge_node = edge_node,
    }, kind, src.pushed_apply, src.apply_bbase, allow_pair);
}

pub fn try_compile_quant_filter(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    if (!is_single_simple_bound(bounds)) return false;
    const t = self.tasks.items[ti];
    const src = (try self.resolve_quant_filter_src(bounds[0].set_node, t)) orelse return false;
    const sf_name = self.env.str_ids(src.bound.names)[0];
    const pm = self.match_pair_in_edge_set(src.pred, sf_name);
    try self.push_single_qf_task(
        t,
        bounds,
        src,
        is_forall,
        pm != null,
        sf_name,
        body,
        if (pm) |m| m.key_node else invalid,
        if (pm) |m| m.edge_node else invalid,
        .quant_filter,
        true,
    );
    return true;
}

pub fn try_compile_quant_diff(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    if (!is_single_simple_bound(bounds)) return false;
    const t = self.tasks.items[ti];
    if (t.primed) return false;
    const u = self.unwrap_thunk_or_let(bounds[0].set_node, t.env, t.bind_limit) orelse
        return false;
    const o = switch (self.env.node(u.node)) {
        .op => |op| op,
        else => return false,
    };
    if (o.kind != .set_diff) return false;
    const dargs = self.env.node_ids(o.args);
    if (dargs.len != 2) return false;
    const cs = (try self.resolve_small_const_set(dargs[0], u.env, u.bl, 32)) orelse
        return false;
    if (self.env.pool.elem_count(cs) == 0) return false;
    const outer_name = self.env.str_ids(bounds[0].names)[0];
    try self.push_qf_task(t, .{
        .is_forall = is_forall,
        .is_diff = true,
        .outer_name = outer_name,
        .outer_body = body,
        .outer_env = t.env,
        .outer_bind = t.bind_limit,
        .sf_name = outer_name,
        .sf_set = dargs[0],
        .sf_pred = dargs[1],
        .sf_env = u.env,
        .sf_bind = u.bl,
    }, .quant_filter, false, 0, true);
    return true;
}

pub fn step_quant_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.qf_ctxs.items.len);
    if (t.step <= 1) return self.step_quant_filter_init(ti, ci);
    if (t.step == 2) return self.step_quant_filter_body(ti, ci);
    const ctx = self.qf_ctxs.items[ci];
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    _ = try self.emit_op(.to_bool, t.node);
    self.patch_a(ctx.skip_pc);
    const next_pc = try self.emit(.{
        .op = .quant_next,
        .flags = @intFromBool(ctx.is_forall),
        .b = ctx.body_rel,
    }, t.node);
    self.patch_b(ctx.init_pc);
    self.patch_a(next_pc);
    self.pop_ctx_task(&self.qf_ctxs, ci, ctx.saved_local);
}

pub fn step_quant_filter_init(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.qf_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.qf_ctxs.items[ci];
    if (t.step == 0) {
        const saved = self.next_local;
        const base = self.alloc_locals(if (ctx.is_pair) 2 else 1) orelse return;
        self.qf_ctxs.items[ci].saved_local = saved;
        self.qf_ctxs.items[ci].val_slot = base;
        self.qf_ctxs.items[ci].set_slot = if (ctx.is_pair) base + 1 else 0;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(ctx.sf_set, ctx.sf_env, t.primed, ctx.is_pair, ctx.sf_bind);
        return;
    }
    if (ctx.is_pair) {
        _ = try self.emit(.{ .op = .check_set }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.set_slot }, t.node);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(ctx.edge_node, ctx.sf_env, t.primed, true, ctx.sf_bind);
        try self.push_at(.expr, ctx.key_node, ctx.sf_env, t.primed, ctx.sf_bind);
        return;
    }
    const init_pc = try self.emit(.{
        .op = .quant_init,
        .flags = @intFromBool(ctx.is_forall),
        .a = ctx.val_slot,
    }, t.node);
    const body_rel = self.rel_pc();
    const bbase: u32 = @intCast(self.binds.items.len);
    const head: u16 = if (ctx.is_diff) blk: {
        _ = try self.emit(.{ .op = .load_local, .a = ctx.val_slot }, t.node);
        break :blk ctx.sf_bind;
    } else (try self.bind_slot(ctx.sf_name, ctx.sf_bind, ctx.val_slot)) orelse return;
    self.qf_ctxs.items[ci].init_pc = init_pc;
    self.qf_ctxs.items[ci].body_rel = body_rel;
    self.qf_ctxs.items[ci].bind_base = bbase;
    self.tasks.items[ti].step = 2;
    try self.push_at(.expr, ctx.sf_pred, ctx.sf_env, t.primed, head);
}

pub fn step_quant_filter_body(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.qf_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.qf_ctxs.items[ci];
    if (ctx.is_pair) {
        _ = try self.emit(.{ .op = .check_set }, t.node);
        const init_pc = try self.emit(.{
            .op = .pair_quant_init,
            .flags = @intFromBool(ctx.is_forall),
            .a = ctx.val_slot,
        }, t.node);
        self.qf_ctxs.items[ci].init_pc = init_pc;
        self.qf_ctxs.items[ci].body_rel = self.rel_pc();
        _ = try self.emit(.{ .op = .load_local, .a = ctx.val_slot }, t.node);
        _ = try self.emit(.{ .op = .load_local, .a = ctx.set_slot }, t.node);
        _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
    } else if (ctx.is_diff) {
        _ = try self.emit(.{ .op = .not_in_set, .a = 2 }, t.node);
    } else {
        self.binds.shrinkRetainingCapacity(ctx.bind_base);
    }
    const skip_op: Op = if (ctx.is_forall) .imp_check else .jmp_false_keep;
    const skip_pc = try self.emit(.{ .op = skip_op }, t.node);
    const bbase: u32 = @intCast(self.binds.items.len);
    const head = (try self.bind_slot(
        ctx.outer_name,
        ctx.outer_bind,
        ctx.val_slot,
    )) orelse return;
    self.qf_ctxs.items[ci].skip_pc = skip_pc;
    self.qf_ctxs.items[ci].bind_base = bbase;
    self.tasks.items[ti].step = 3;
    try self.push_at(.expr, ctx.outer_body, ctx.outer_env, t.primed, head);
}

pub fn str_in_slice(hay: []const StrId, needle: StrId) bool {
    assert(needle != invalid);
    for (hay) |s| if (s == needle) return true;
    return false;
}

pub fn is_error_free_ident(
    self: *const Compiler,
    id: @FieldType(ast.Expr, "ident"),
    env_id: u32,
    forbid: []const StrId,
    bind_limit: u16,
    next_node: *NodeId,
    next_env: *u32,
) error{OutOfMemory}!bool {
    assert(id.name != invalid);
    assert(env_id < self.env.cells.items.len);
    next_node.* = invalid;
    if (id.module_alias == invalid and str_in_slice(forbid, id.name)) return false;
    if (id.module_alias == invalid and bind_limit != 0) {
        if (self.lookup_bind(id.name, bind_limit)) |lb| {
            return lb.kind == .slot or lb.kind == .const_val;
        }
    }
    const res = self.env.resolve_ref(id.name, id.module_alias, env_id, &.{}) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return false,
    };
    if (res.kind == .value or
        (res.kind == .sym and (res.sym.kind == .variable or res.sym.kind == .constant)))
    {
        return true;
    }
    if (res.kind == .sym and res.sym.kind == .def and res.scope != invalid) {
        const d = self.env.def_of(res.sym.id);
        if (d.is_recursive or d.body == invalid or
            self.env.def_params(res.sym.id).len != 0) return false;
        next_node.* = d.body;
        next_env.* = self.env.scopes.items[res.scope].root;
        return true;
    }
    return false;
}
