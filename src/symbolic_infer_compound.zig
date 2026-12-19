//! Schema inference: records, function defs, set shapes and EXCEPT schemas.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const schema_mod = @import("symbolic_schema.zig");
const stdlib = @import("stdlib.zig");

const active_def_override = @import("symbolic_types.zig").active_def_override;
const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const NodeId = ast.NodeId;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const max_except_path = schema_mod.max_except_path;
const SymError = schema_mod.SymError;
const InferMergeMode = SchemaInfer.InferMergeMode;
const InferStepRes = SchemaInfer.InferStepRes;
const InferTask = SchemaInfer.InferTask;
const InferTaskKind = SchemaInfer.InferTaskKind;
const InferWalk = SchemaInfer.InferWalk;

pub fn open_infer_op_expr(
    self: *SchemaInfer,
    kind: ast.OpKind,
    args: []const NodeId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (try self.infer_scalar_op_schema(kind)) |s| {
        return w.emit(s);
    }
    if (kind == .tuple or kind == .fcn_single or kind == .fcn_combine) {
        return self.open_infer_op_compound(kind, args, top, w);
    }
    if (kind == .set_enum or kind == .domain) {
        const fsid = try self.infer_possible_values_set(top.node, top.env, top.bind);
        if (fsid == invalid) return .fail;
        return w.emit(fsid);
    }
    if (kind == .cup and args.len == 2) return self.push_pair_merge(args[0], args[1], top, w);
    if (kind == .set_diff and args.len == 2) {
        top.node = args[0];
        return .pushed;
    }
    if (kind == .cap and args.len == 2 and w.sp + 1 <= w.stack.len) {
        return w.open_cap(top, .expr, args[0]);
    }
    if (kind == .big_union and args.len == 1) {
        const cv = (try self.eval_const_if_level0_bound(top.node, top.env, top.bind)) orelse
            return .fail;
        const sid = (try self.schema_from_value(cv)) orelse return .fail;
        return w.emit(sid);
    }
    return .fail;
}

pub fn open_infer_record(
    self: *SchemaInfer,
    rs: ast.RangeSlice,
    is_set: bool,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    const fns = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
    if (fns.len == 0 or fns.len > max_fcn_dom or w.sp + fns.len > w.stack.len) return .fail;
    w.open_phase(top, .none);
    var k: usize = fns.len;
    while (k > 0) {
        k -= 1;
        w.push_child(top, if (is_set) .set_elem else .expr, fns[k].node);
    }
    return .pushed;
}

/// Appends the finite key domain of `set_node` to `w.dom_buf` and returns its set schema.
/// Null, with `w.dom_buf` rolled back, when the domain is unknown or empty.
pub fn append_infer_dom(
    self: *SchemaInfer,
    w: *InferWalk,
    top: *const InferTask,
    set_node: NodeId,
) SymError!?u32 {
    assert(set_node != invalid);
    assert(top.env < self.env.cells.items.len);
    const dstart = w.dom_buf.items.len;
    const fdom = try self.infer_possible_values_set(set_node, top.env, top.bind);
    const ok = fdom != invalid and try self.append_schema_fin_keys(fdom, &w.dom_buf);
    if (!ok or w.dom_buf.items.len == dstart) {
        w.dom_buf.items.len = dstart;
        return null;
    }
    return fdom;
}

pub fn open_infer_fcn_def(
    self: *SchemaInfer,
    fd: anytype,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (fd.rec_name != invalid or w.sp + 1 > w.stack.len) return .fail;
    const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds);
    if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or bs[0].set_node == invalid) {
        return .fail;
    }
    const dstart: u32 = @intCast(w.dom_buf.items.len);
    const fdom = (try self.append_infer_dom(w, top, bs[0].set_node)) orelse return .fail;
    const dlen: u32 = @intCast(w.dom_buf.items.len - dstart);
    const esid = (try self.elem_schema_of_fin_set(fdom)) orelse {
        w.dom_buf.items.len = dstart;
        return .fail;
    };
    const name = self.env.str_ids(bs[0].names)[0];
    const benv_b = try self.push_bind(.{
        .kind = .val,
        .name = name,
        .next = top.bind,
        .a = esid,
        .b = fdom,
    });
    w.open_phase(top, .none);
    top.dom_start = dstart;
    top.dom_len = dlen;
    w.push_bound(top, .expr, fd.body, benv_b);
    return .pushed;
}

pub fn elem_schema_of_fin_set(self: *SchemaInfer, fsid: u32) SymError!?u32 {
    assert(fsid < self.schemas.nodes.items.len);
    assert(self.env.frozen);
    const nd = self.schemas.nodes.items[fsid];
    if (nd.kind != .fin_set or nd.len == 0) return null;
    var acc: u32 = invalid;
    for (self.schemas.keys.items[nd.start..][0..nd.len]) |kv| {
        const ks = (try self.schema_from_value(kv)) orelse return null;
        if (acc == invalid) {
            acc = ks;
        } else {
            const ms = try self.schemas.merge_schemas(self.gpa, self.env, acc, ks);
            acc = ms orelse return null;
        }
    }
    return if (acc == invalid) null else acc;
}

pub fn is_empty_set_enum(self: *const SchemaInfer, n: NodeId) bool {
    assert(n != invalid);
    assert(self.env.frozen);
    return switch (self.env.node(n)) {
        .op => |o| o.kind == .set_enum and self.env.node_ids(o.args).len == 0,
        else => false,
    };
}

pub fn step_infer_set_open(
    self: *SchemaInfer,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (try self.eval_const_if_level0_bound(top.node, top.env, top.bind)) |sv| {
        const sid = (try self.schema_from_set_value(sv)) orelse return .fail;
        return w.emit(sid);
    }
    switch (self.env.node(top.node)) {
        .op => |o| return self.open_infer_set_op(
            o.kind,
            self.env.node_ids(o.args),
            top,
            w,
        ),
        .record_set => |rs| return self.open_infer_record(rs, true, top, w),
        .if_expr => |ie| {
            if (self.is_empty_set_enum(ie.then_br)) {
                top.node = ie.else_br;
                return .pushed;
            }
            if (self.is_empty_set_enum(ie.else_br)) {
                top.node = ie.then_br;
                return .pushed;
            }
            return self.push_pair_merge(ie.then_br, ie.else_br, top, w);
        },
        .case_expr => |ce| return self.open_infer_case(ce, .set_elem, top, w),
        .let_in => |li| {
            const lb = try self.push_infer_let_binds(li, top.env, top.bind);
            top.bind = lb orelse return .fail;
            top.node = li.body;
            return .pushed;
        },
        .set_filter => |sf| {
            if (sf.bound.set_node == invalid) return .fail;
            top.node = sf.bound.set_node;
            return .pushed;
        },
        .set_map => |sm| return self.open_infer_set_map(sm, top, w),
        .ident => |id| return self.open_infer_set_ident(id, top, w),
        .apply => |ap| return self.open_infer_set_apply(ap, top, w),
        else => return .fail,
    }
}

pub fn open_infer_set_ident(
    self: *SchemaInfer,
    id: anytype,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(id.name != invalid);
    assert(top.env < self.env.cells.items.len);
    if (id.module_alias == invalid and top.bind != invalid) {
        if (self.lookup_bind(top.bind, id.name)) |lb| {
            if (lb.kind == .val) {
                if (lb.a == invalid) return .fail;
                const es = (try self.elem_schema_of_fin_set(lb.a)) orelse return .fail;
                return w.emit(es);
            }
            if (top.depth >= max_call_depth) return .fail;
            top.depth += 1;
            if (lb.kind == .thunk) {
                top.node = lb.a;
                top.env = lb.b;
                top.bind = lb.c;
                return .pushed;
            }
            const d = self.env.def_of(lb.a);
            if (d.is_recursive or d.body == invalid or self.env.def_params(lb.a).len != 0) {
                return .fail;
            }
            top.node = d.body;
            top.env = lb.b;
            top.bind = lb.c;
            return .pushed;
        }
    }
    if (try self.state_var_of(top.node, top.env, top.bind)) |sr| {
        const existing = self.var_schemas[sr.vi];
        if (existing != invalid) {
            if (try self.elem_schema_of_fin_set(existing)) |es| {
                return w.emit(es);
            }
        }
    }
    const nxt_opt = try self.unwrap_zero_arg_def(id.name, id.module_alias, top.env);
    const next = nxt_opt orelse return .fail;
    if (top.depth >= max_call_depth) return .fail;
    top.depth += 1;
    top.node = next.node;
    top.env = next.env;
    top.bind = invalid;
    return .pushed;
}

pub fn open_infer_set_apply(
    self: *SchemaInfer,
    ap: anytype,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(top.env < self.env.cells.items.len);
    assert(self.env.frozen);
    if (top.depth >= max_call_depth) return .fail;
    const args = self.env.node_ids(ap.args);
    const r = self.env.resolve_ref(ap.op_name, ap.module_alias, top.env, args) catch
        return .fail;
    if (r.kind == .builtin) {
        const bid = stdlib.table[r.builtin].info.id;
        if (bid == .boolean_set) return w.emit(try self.schemas.add_prim(self.gpa, .bool_t));
        if (bid == .nat or bid == .int_set) {
            return w.emit(try self.schemas.add_prim(self.gpa, .int));
        }
        return .fail;
    }
    if (r.kind != .sym or r.sym.kind != .def or r.skip > 0) return .fail;
    var did = r.sym.id;
    var denv = self.env.scopes.items[r.scope].root;
    if (active_def_override(self.env, did, top.env, ap.module_alias != invalid)) |ov| {
        if (ov.val != none_val) {
            const sid = (try self.schema_from_set_value(ov.val)) orelse return .fail;
            return w.emit(sid);
        }
        if (ov.def == invalid) return .fail;
        did = ov.def;
        denv = self.env.scopes.items[self.env.over_scope(ov)].root;
    }
    const d = self.env.def_of(did);
    const params = self.env.def_params(did);
    if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != args.len) {
        return .fail;
    }
    const bh = (try self.push_thunk_binds(params, args, invalid, top.env, top.bind)) orelse
        return .fail;
    top.depth += 1;
    top.node = d.body;
    top.env = denv;
    top.bind = bh;
    return .pushed;
}

pub fn open_infer_set_map(
    self: *SchemaInfer,
    sm: anytype,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
    if (bs.len == 0 or bs.len > 4 or w.sp + bs.len > w.stack.len) return .fail;
    w.open_phase(top, .set_map_dom);
    var k: usize = bs.len;
    while (k > 0) {
        k -= 1;
        if (bs[k].set_node == invalid) return .fail;
        w.push_child(top, .set_elem, bs[k].set_node);
    }
    return .pushed;
}

pub fn open_infer_set_list(
    args: []const NodeId,
    elem_kind: InferTaskKind,
    merge_mode: InferMergeMode,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(args.len > 0);
    assert(args.len <= max_fcn_dom);
    if (w.sp + args.len > w.stack.len) return .fail;
    w.open_phase(top, merge_mode);
    var k: usize = args.len;
    while (k > 0) {
        k -= 1;
        w.push_child(top, elem_kind, args[k]);
    }
    return .pushed;
}

pub fn open_infer_set_compound(
    self: *SchemaInfer,
    kind: ast.OpKind,
    args: []const NodeId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (kind == .set_enum and args.len > 0 and args.len <= max_fcn_dom) {
        return open_infer_set_list(args, .expr, .merge_all, top, w);
    }
    if (kind == .cross and args.len > 0 and args.len <= max_fcn_dom) {
        return open_infer_set_list(args, .set_elem, .none, top, w);
    }
    if (kind == .fcn_set and args.len == 2 and w.sp + 1 <= w.stack.len) {
        const dstart: u32 = @intCast(w.dom_buf.items.len);
        _ = (try self.append_infer_dom(w, top, args[0])) orelse return .fail;
        const dlen: u32 = @intCast(w.dom_buf.items.len - dstart);
        w.open_phase(top, .none);
        top.dom_start = dstart;
        top.dom_len = dlen;
        w.push_child(top, .set_elem, args[1]);
        return .pushed;
    }
    return .fail;
}

pub fn open_infer_set_op(
    self: *SchemaInfer,
    kind: ast.OpKind,
    args: []const NodeId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (kind == .dot_dot) return w.emit(try self.schemas.add_prim(self.gpa, .int));
    if (kind == .powerset and args.len == 1) {
        const sid = try self.infer_possible_values_set(args[0], top.env, top.bind);
        if (sid == invalid) return .fail;
        return w.emit(sid);
    }
    if (kind == .domain and args.len == 1) {
        const fsid = try self.infer_possible_values_set(top.node, top.env, top.bind);
        if (fsid == invalid) return .fail;
        const es = (try self.elem_schema_of_fin_set(fsid)) orelse return .fail;
        return w.emit(es);
    }
    if (kind == .set_enum or kind == .fcn_set or kind == .cross) {
        return self.open_infer_set_compound(kind, args, top, w);
    }
    if (kind == .cup and args.len == 2) {
        if (self.is_empty_set_enum(args[0])) {
            top.node = args[1];
            return .pushed;
        }
        if (self.is_empty_set_enum(args[1])) {
            top.node = args[0];
            return .pushed;
        }
        return self.push_pair_merge(args[0], args[1], top, w);
    }
    if (kind == .set_diff and args.len == 2) {
        top.node = args[0];
        return .pushed;
    }
    if (kind == .cap and args.len == 2 and w.sp + 1 <= w.stack.len) {
        return w.open_cap(top, .set_elem, args[0]);
    }
    return .fail;
}

pub fn continue_infer_set_map(self: *SchemaInfer, top: *InferTask, w: *InferWalk) SymError!bool {
    assert(top.merge_mode == .set_map_dom);
    assert(top.base <= w.res.items.len);
    const sm = self.env.node(top.node).set_map;
    const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
    const kids = w.res.items[top.base..];
    if (kids.len != bs.len) return false;
    var bh = top.bind;
    for (bs, kids) |b, esid| {
        const fdom = try self.infer_possible_values_set(b.set_node, top.env, bh);
        const nms = self.env.str_ids(b.names);
        if (!b.is_tuple) {
            for (nms) |nm| {
                bh = try self.push_bind(.{
                    .kind = .val,
                    .name = nm,
                    .next = bh,
                    .a = esid,
                    .b = fdom,
                });
            }
        } else {
            const nd = self.schemas.nodes.items[esid];
            if (nd.kind != .tuple or nd.len != nms.len) return false;
            for (nms, 0..) |nm, i| {
                bh = try self.push_bind(.{
                    .kind = .val,
                    .name = nm,
                    .next = bh,
                    .a = self.schemas.elems.items[nd.start + i],
                });
            }
        }
    }
    w.res.items.len = top.base;
    top.* = .{
        .kind = .expr,
        .node = sm.elem,
        .env = top.env,
        .bind = bh,
        .depth = top.depth,
    };
    return true;
}

pub fn continue_infer_phase(self: *SchemaInfer, top: *InferTask, w: *InferWalk) SymError!bool {
    assert(top.stage == 1);
    assert(w.sp > 0);
    if (top.merge_mode == .set_map_dom) return self.continue_infer_set_map(top, w);
    const ex = self.env.node(top.node).except;
    const upds = ast.AstStore.get_slice(
        ast.ExceptUpdate,
        &self.env.store.except_updates,
        ex.updates,
    );
    if (w.res.items.len != top.base + 1 or w.sp + upds.len > w.stack.len) return false;
    const base_sid = w.res.items[top.base];
    top.merge_mode = .except_upd;
    var k: usize = upds.len;
    while (k > 0) {
        k -= 1;
        const l_opt = try self.except_leaf_schema(base_sid, upds[k].path, top.env, top.bind);
        const leaf = l_opt orelse return false;
        const ub = try self.push_bind(.{
            .kind = .val,
            .name = eval.at_name,
            .next = top.bind,
            .a = leaf,
        });
        w.push_bound(top, .expr, upds[k].value, ub);
    }
    return true;
}

pub fn step_except_schema(
    self: *SchemaInfer,
    cur: u32,
    pe: ast.ExceptPathElem,
    env_id: u32,
    bind_id: u32,
) SymError!?u32 {
    const nd = self.schemas.nodes.items[cur];
    if (pe.is_field) {
        if (nd.kind != .record) return null;
        for (self.schemas.fields.items[nd.start..][0..nd.len]) |f| {
            if (f.name == pe.field_name) return f.schema;
        }
        return null;
    }
    if (nd.kind == .fcn) return nd.elem;
    if (nd.kind != .tuple) return null;
    if (try self.eval_const_int_bound(pe.key_node, env_id, bind_id)) |iv| {
        if (iv < 1 or iv > nd.len) return null;
        return self.schemas.elems.items[nd.start + @as(usize, @intCast(iv - 1))];
    }
    var acc = self.schemas.elems.items[nd.start];
    for (1..nd.len) |i| {
        acc = (try self.schemas.merge_schemas(
            self.gpa,
            self.env,
            acc,
            self.schemas.elems.items[nd.start + i],
        )) orelse return null;
    }
    return acc;
}

pub fn except_leaf_schema(
    self: *SchemaInfer,
    base_sid: u32,
    path_rs: ast.RangeSlice,
    env_id: u32,
    bind_id: u32,
) SymError!?u32 {
    assert(base_sid < self.schemas.nodes.items.len);
    assert(env_id < self.env.cells.items.len);
    const path = ast.AstStore.get_slice(
        ast.ExceptPathElem,
        &self.env.store.except_paths,
        path_rs,
    );
    if (path.len == 0 or path.len > max_except_path) return null;
    var cur = base_sid;
    for (path) |pe| {
        cur = (try self.step_except_schema(cur, pe, env_id, bind_id)) orelse return null;
    }
    return cur;
}

pub fn fold_except_schema(
    self: *SchemaInfer,
    base_sid: u32,
    path_rs: ast.RangeSlice,
    upd_sid: u32,
    env_id: u32,
    bind_id: u32,
) SymError!?u32 {
    assert(base_sid < self.schemas.nodes.items.len);
    assert(upd_sid < self.schemas.nodes.items.len);
    const path = ast.AstStore.get_slice(
        ast.ExceptPathElem,
        &self.env.store.except_paths,
        path_rs,
    );
    if (path.len == 0 or path.len > max_except_path) return null;
    var chain: [max_except_path + 1]u32 = undefined;
    chain[0] = base_sid;
    for (path, 0..) |pe, i| {
        chain[i + 1] = (try self.step_except_schema(chain[i], pe, env_id, bind_id)) orelse
            return null;
    }
    const leaf_m = try self.schemas.merge_schemas(self.gpa, self.env, chain[path.len], upd_sid);
    var child = leaf_m orelse return null;
    var i: usize = path.len;
    while (i > 0) {
        i -= 1;
        const rb = try self.rebuild_except_node(chain[i], path[i], child, env_id, bind_id);
        child = rb orelse return null;
    }
    return child;
}
