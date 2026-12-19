//! Schema inference: AST scan pass, bound binding and operator/ident schema hints.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const const_scan = @import("symbolic_const_scan.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const value = @import("value.zig");

const active_def_override = @import("symbolic_types.zig").active_def_override;
const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const max_schema_steps = schema_mod.max_schema_steps;
const SymError = schema_mod.SymError;
const BoundedStack = schema_mod.BoundedStack;
const SchemaKind = schema_mod.SchemaKind;
const ApplyTarget = SchemaInfer.ApplyTarget;
const ScanAt = SchemaInfer.ScanAt;
const ScanItem = SchemaInfer.ScanItem;

/// Iterative AST walk to collect enum literals and infer variable schemas from `=`/`\in`.
pub fn scan_ast(self: *SchemaInfer, root: NodeId, env0: u32) SymError!void {
    assert(root != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(self.var_schemas.len == self.env.var_count());
    var stack: std.ArrayList(ScanItem) = .empty;
    defer stack.deinit(self.gpa);
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(self.gpa);
    try stack.append(self.gpa, .{ .node = root, .env = env0, .bind = invalid, .depth = 0 });
    var steps: u32 = 0;
    while (stack.pop()) |it| : (steps += 1) {
        if (steps >= max_schema_steps) return error.Unsupported;
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.asBytes(&it.node));
        h.update(std.mem.asBytes(&it.env));
        h.update(std.mem.asBytes(&it.bind));
        if ((try seen.getOrPut(self.gpa, h.final())).found_existing) continue;
        const at: ScanAt = .{
            .env = it.env,
            .bind = it.bind,
            .depth = it.depth,
            .stack = &stack,
        };
        try self.scan_one(it.node, at);
    }
}

pub fn push_here(self: *SchemaInfer, at: ScanAt, nid: NodeId) SymError!void {
    assert(nid != invalid);
    assert(at.env < self.env.cells.items.len);
    try self.scan_push(at.stack, nid, at.env, at.bind, at.depth);
}

pub fn push_bound(self: *SchemaInfer, at: ScanAt, nid: NodeId, bind: u32) SymError!void {
    assert(nid != invalid);
    assert(at.env < self.env.cells.items.len);
    try self.scan_push(at.stack, nid, at.env, bind, at.depth);
}

pub fn scan_push(
    self: *SchemaInfer,
    stack: *std.ArrayList(ScanItem),
    nid: NodeId,
    env_id: u32,
    bind_id: u32,
    d: u16,
) SymError!void {
    assert(nid != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(d <= max_call_depth);
    try stack.append(self.gpa, .{ .node = nid, .env = env_id, .bind = bind_id, .depth = d });
}

pub fn scan_one(self: *SchemaInfer, n: NodeId, at: ScanAt) SymError!void {
    assert(n != invalid);
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    switch (self.env.node(n)) {
        .str_lit => |sid| try self.intern_str_id(sid),
        .ident => |id| {
            try self.scan_ident(id.name, id.module_alias, &.{}, at);
        },
        .apply => |ap| {
            const args = self.env.node_ids(ap.args);
            for (args) |a| try self.push_here(at, a);
            try self.scan_ident(ap.op_name, ap.module_alias, args, at);
        },
        .op => |o| try self.scan_op(
            o.kind,
            self.env.node_ids(o.args),
            at,
        ),
        .if_expr => |ie| {
            if (try self.state_var_of(ie.cond, at.env, at.bind)) |sv_ref| {
                const bs = try self.schemas.add_prim(self.gpa, .bool_t);
                try self.record_var_schema(sv_ref.vi, bs, true);
            }
            try self.push_here(at, ie.cond);
            try self.push_here(at, ie.then_br);
            try self.push_here(at, ie.else_br);
        },
        .label => |lb| try self.push_here(at, lb.body),
        else => try self.scan_one_compound(n, at),
    }
}

pub fn scan_one_compound(self: *SchemaInfer, n: NodeId, at: ScanAt) SymError!void {
    assert(n != invalid);
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    switch (self.env.node(n)) {
        .case_expr => |ce| try self.scan_case(ce, at),
        .let_in => |li| try self.scan_let(li, at),
        .quant => |q| try self.scan_bound_body(q.bounds, q.body, at),
        .fcn_def => |fd| try self.scan_bound_body(fd.bounds, fd.body, at),
        .record, .record_set => |rs| {
            const fns = ast.AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, rs);
            for (fns) |f| {
                try self.intern_str_id(f.name);
                try self.push_here(at, f.node);
            }
        },
        .fcn_apply => |fa| {
            try self.push_here(at, fa.fcn);
            for (self.env.node_ids(fa.args)) |a| {
                try self.push_here(at, a);
            }
        },
        .field_access => |fa| {
            try self.intern_str_id(fa.field);
            try self.push_here(at, fa.rec);
        },
        .except => |ex| try self.scan_except(ex, at),
        .set_filter => |sf| try self.scan_single_bound(sf.bound, sf.pred, at),
        .set_map => |sm| try self.scan_bound_body(sm.bounds, sm.elem, at),
        .choose => |ch| try self.scan_single_bound(ch.bound, ch.body, at),
        else => {},
    }
}

pub fn scan_let(self: *SchemaInfer, li: anytype, at: ScanAt) SymError!void {
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    var bhead = at.bind;
    const ds = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
    for (ds) |d| {
        const def = self.env.def_of(d);
        bhead = try self.push_bind(.{
            .kind = .let_def,
            .name = def.name,
            .next = bhead,
            .a = d,
            .b = at.env,
            .c = bhead,
        });
        if (def.body != invalid) try self.push_bound(at, def.body, bhead);
    }
    try self.push_bound(at, li.body, bhead);
}

pub fn scan_case(self: *SchemaInfer, ce: anytype, at: ScanAt) SymError!void {
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
    for (arms) |a| {
        try self.push_here(at, a.guard);
        try self.push_here(at, a.body);
    }
    if (ce.other != invalid) try self.push_here(at, ce.other);
}

pub fn bind_ast_bound(self: *SchemaInfer, b: ast.Bound, env_id: u32, prev_bind: u32) SymError!u32 {
    assert(env_id < self.env.cells.items.len);
    assert(b.names.len < invalid);
    if (b.set_node == invalid) return prev_bind;
    const esid = (try self.infer_set_elem_schema_bound(b.set_node, env_id, prev_bind)) orelse
        invalid;
    const fdom = try self.infer_possible_values_set(b.set_node, env_id, prev_bind);
    const names = self.env.str_ids(b.names);
    var bh = prev_bind;
    if (!b.is_tuple) {
        for (names) |nm| {
            bh = try self.push_bind(.{
                .kind = .val,
                .name = nm,
                .next = bh,
                .a = esid,
                .b = fdom,
            });
        }
        return bh;
    }
    const is_tup = esid != invalid and self.schemas.nodes.items[esid].kind == .tuple and
        self.schemas.nodes.items[esid].len == names.len;
    for (names, 0..) |nm, i| {
        const nsid = if (is_tup)
            self.schemas.elems.items[self.schemas.nodes.items[esid].start + i]
        else
            invalid;
        bh = try self.push_bind(.{ .kind = .val, .name = nm, .next = bh, .a = nsid });
    }
    return bh;
}

pub fn scan_single_bound(self: *SchemaInfer, b: ast.Bound, body: NodeId, at: ScanAt) SymError!void {
    assert(body != invalid);
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    if (b.set_node != invalid) try self.push_here(at, b.set_node);
    const bh = try self.bind_ast_bound(b, at.env, at.bind);
    try self.push_bound(at, body, bh);
}

pub fn scan_bound_body(
    self: *SchemaInfer,
    bounds: ast.RangeSlice,
    body: NodeId,
    at: ScanAt,
) SymError!void {
    assert(body != invalid);
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    var bh = at.bind;
    for (ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds)) |b| {
        if (b.set_node != invalid) try self.push_bound(at, b.set_node, bh);
        bh = try self.bind_ast_bound(b, at.env, bh);
    }
    try self.push_bound(at, body, bh);
}

pub fn scan_except(self: *SchemaInfer, ex: anytype, at: ScanAt) SymError!void {
    assert(ex.base != invalid);
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    try self.push_here(at, ex.base);
    const upds = ast.AstStore.get_slice(
        ast.ExceptUpdate,
        &self.env.store.except_updates,
        ex.updates,
    );
    for (upds) |u| {
        try self.push_here(at, u.value);
        const ps = ast.AstStore.get_slice(
            ast.ExceptPathElem,
            &self.env.store.except_paths,
            u.path,
        );
        for (ps) |pe| {
            if (pe.is_field) {
                try self.intern_str_id(pe.field_name);
            } else if (pe.key_node != invalid) {
                try self.push_here(at, pe.key_node);
            }
        }
    }
}

pub fn scan_ident(
    self: *SchemaInfer,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    at: ScanAt,
) SymError!void {
    assert(name != invalid);
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    if (alias == invalid) {
        if (self.lookup_bind(at.bind, name)) |lb| {
            if (at.depth >= max_call_depth) return;
            if (lb.kind == .thunk) {
                try self.scan_push(at.stack, lb.a, lb.b, lb.c, at.depth + 1);
            } else if (lb.kind == .let_def) {
                try self.scan_inline_def(lb.a, lb.b, lb.c, args, at);
            }
            return;
        }
    }
    const res = self.env.resolve_ref(name, alias, at.env, args) catch return;
    const rest = args[res.skip..];
    switch (res.kind) {
        .local => {
            const c = self.env.cells.items[res.cell];
            if (c.kind == .val and c.a != none_val) try self.collect_value_enums(c.a);
        },
        .value => if (res.node != none_val) try self.collect_value_enums(res.node),
        .expr => if (at.depth < max_call_depth) {
            try self.scan_push(at.stack, res.node, res.env, invalid, at.depth + 1);
        },
        .sym => try self.scan_sym(res, rest, alias != invalid, at),
        else => {},
    }
}

pub fn scan_sym(
    self: *SchemaInfer,
    res: eval.ModelEnv.Res,
    rest: []const NodeId,
    qualified: bool,
    at: ScanAt,
) SymError!void {
    assert(res.kind == .sym);
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    if (res.sym.kind == .constant) {
        if (self.env.const_vals.get(res.name)) |ov| {
            if (ov.val != none_val) try self.collect_value_enums(ov.val);
            if (ov.def != invalid and at.depth < max_call_depth) {
                const denv = self.env.scopes.items[self.env.over_scope(ov)].root;
                try self.scan_inline_def(ov.def, denv, invalid, rest, at);
            }
        }
        return;
    }
    if (res.sym.kind != .def or at.depth >= max_call_depth) return;
    var did = res.sym.id;
    var denv = self.env.scopes.items[res.scope].root;
    if (active_def_override(self.env, did, at.env, qualified)) |ov| {
        if (ov.val != none_val) {
            try self.collect_value_enums(ov.val);
            return;
        }
        if (ov.def == invalid) return;
        did = ov.def;
        denv = self.env.scopes.items[self.env.over_scope(ov)].root;
    }
    try self.scan_inline_def(did, denv, invalid, rest, at);
}

pub fn scan_inline_def(
    self: *SchemaInfer,
    did: DefId,
    denv: u32,
    dbind: u32,
    args: []const NodeId,
    at: ScanAt,
) SymError!void {
    assert(did < self.env.store.defs.items.len);
    assert(at.depth <= max_call_depth);
    if (at.depth >= max_call_depth) return;
    const d = self.env.def_of(did);
    if (d.is_recursive or d.inst_id != invalid or d.body == invalid) return;
    const params = self.env.def_params(did);
    if (params.len != args.len) return;
    const bh = (try self.push_thunk_binds(params, args, dbind, at.env, at.bind)) orelse return;
    try self.scan_push(at.stack, d.body, denv, bh, at.depth + 1);
}

pub fn scan_op(
    self: *SchemaInfer,
    kind: ast.OpKind,
    args: []const NodeId,
    at: ScanAt,
) SymError!void {
    assert(args.len < invalid);
    assert(at.env < self.env.cells.items.len);
    assert(at.depth <= max_call_depth);
    for (args) |a| try self.push_here(at, a);
    if ((kind == .eq or kind == .ne) and args.len == 2) {
        const allow_conf = kind == .eq;
        if (try self.state_var_of(args[0], at.env, at.bind)) |sr| {
            if (try self.infer_expr_schema_bound(args[1], at.env, at.bind)) |sid| {
                try self.record_var_schema(sr.vi, sid, allow_conf);
            }
        }
        if (try self.state_var_of(args[1], at.env, at.bind)) |sr| {
            if (try self.infer_expr_schema_bound(args[0], at.env, at.bind)) |sid| {
                try self.record_var_schema(sr.vi, sid, allow_conf);
            }
        }
    } else if ((kind == .in_set or kind == .not_in_set) and args.len == 2) {
        if (try self.state_var_of(args[0], at.env, at.bind)) |sr| {
            if (try self.infer_set_elem_schema_bound(args[1], at.env, at.bind)) |sid| {
                try self.record_var_schema(sr.vi, sid, kind == .in_set);
            }
        }
    } else if (kind == .subseteq and args.len == 2) {
        if (try self.state_var_of(args[0], at.env, at.bind)) |sr| {
            if (try self.infer_expr_schema_bound(args[1], at.env, at.bind)) |sid| {
                if (self.schemas.nodes.items[sid].kind == .fin_set) {
                    try self.record_var_schema(sr.vi, sid, true);
                }
            }
        }
    } else if (kind == .lt or kind == .le or kind == .gt or kind == .ge or
        kind == .add or kind == .sub or kind == .mul or kind == .div_floor or
        kind == .mod_op or kind == .neg or kind == .dot_dot or
        kind == .not_op or kind == .and_op or kind == .or_op or
        kind == .imp or kind == .eqv or kind == .conj_list or kind == .disj_list)
    {
        const pkind: SchemaKind = if (kind == .not_op or kind == .and_op or kind == .or_op or
            kind == .imp or kind == .eqv or kind == .conj_list or kind == .disj_list)
            .bool_t
        else
            .int;
        for (args) |a| {
            if (try self.state_var_of(a, at.env, at.bind)) |sr| {
                const ps = try self.schemas.add_prim(self.gpa, pkind);
                try self.record_var_schema(sr.vi, ps, true);
            }
        }
    }
}

pub fn unwrap_zero_arg_def(
    self: *SchemaInfer,
    name: StrId,
    alias: StrId,
    env_id: u32,
) SymError!?struct { node: NodeId, env: u32 } {
    assert(name != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.env.frozen);
    const res = self.env.resolve_ref(name, alias, env_id, &.{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    if (res.kind == .expr) return .{ .node = res.node, .env = res.env };
    if (res.kind == .local) {
        const c = self.env.cells.items[res.cell];
        if (c.kind == .thunk) return .{ .node = c.a, .env = c.b };
        if (c.kind == .let_val or c.kind == .op_let or c.kind == .op_def) {
            const d = self.env.def_of(c.a);
            if (!d.is_recursive and d.inst_id == invalid and d.body != invalid and
                self.env.def_params(c.a).len == 0)
            {
                return .{ .node = d.body, .env = c.b };
            }
        }
        return null;
    }
    if (res.kind != .sym or res.sym.kind != .def) return null;
    const d = self.env.def_of(res.sym.id);
    if (d.is_recursive or d.inst_id != invalid or d.body == invalid) return null;
    if (self.env.def_params(res.sym.id).len != 0) return null;
    return .{ .node = d.body, .env = self.env.scopes.items[res.scope].root };
}

pub fn infer_scalar_op_schema(self: *SchemaInfer, kind: ast.OpKind) SymError!?u32 {
    assert(self.schemas.nodes.items.len < invalid);
    return switch (kind) {
        .neg, .add, .sub, .mul, .div_floor, .mod_op, .pow_op => try self.schemas.add_prim(
            self.gpa,
            .int,
        ),
        .not_op, .and_op, .or_op, .imp, .eqv, .conj_list, .disj_list => try self.schemas
            .add_prim(self.gpa, .bool_t),
        .eq, .ne, .lt, .le, .gt, .ge, .in_set, .not_in_set, .subseteq => try self.schemas
            .add_prim(self.gpa, .bool_t),
        else => null,
    };
}

pub fn eval_const_if_level0_bound(
    self: *SchemaInfer,
    root: NodeId,
    env_id: u32,
    bind_id: u32,
) SymError!?ValueId {
    assert(root != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.env.frozen);
    if (bind_id == invalid) return self.eval_const_if_level0(root, env_id);
    var st: BoundedStack(NodeId, 64) = .{};
    _ = st.push(root);
    var steps: u32 = 0;
    while (st.len > 0) : (steps += 1) {
        if (steps >= 256) return null;
        switch (self.env.node(st.pop())) {
            .int_lit, .bool_lit, .str_lit => {},
            .ident => |id| if (id.module_alias == invalid and
                self.lookup_bind(bind_id, id.name) != null) return null,
            .apply => |ap| {
                if (ap.module_alias == invalid and
                    self.lookup_bind(bind_id, ap.op_name) != null) return null;
                for (self.env.node_ids(ap.args)) |a| {
                    if (!st.push(a)) return null;
                }
            },
            .op => |o| for (self.env.node_ids(o.args)) |a| {
                if (!st.push(a)) return null;
            },
            .if_expr => |ie| for ([_]NodeId{ ie.cond, ie.then_br, ie.else_br }) |a| {
                if (!st.push(a)) return null;
            },
            .label => |lb| if (!st.push(lb.body)) return null,
            .field_access => |fa| if (!st.push(fa.rec)) return null,
            .record, .record_set => |rs| {
                const fns = ast.AstStore.get_slice(
                    ast.FieldNode,
                    &self.env.store.field_nodes,
                    rs,
                );
                for (fns) |f| {
                    if (!st.push(f.node)) return null;
                }
            },
            else => return null,
        }
    }
    return self.eval_const_if_level0(root, env_id);
}

pub fn eval_const_int_bound(
    self: *SchemaInfer,
    node: NodeId,
    env_id: u32,
    bind_id: u32,
) SymError!?i64 {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.env.frozen);
    const v = (try self.eval_const_if_level0_bound(node, env_id, bind_id)) orelse return null;
    const e = self.env.pool.get(v);
    if (e.tag != .int_v) return null;
    return e.i;
}

pub fn append_schema_fin_keys(
    self: *SchemaInfer,
    sid: u32,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(sid < self.schemas.nodes.items.len);
    assert(self.env.frozen);
    const nd = self.schemas.nodes.items[sid];
    if (nd.kind != .fin_set) return false;
    if (out.items.len + nd.len > max_fcn_dom) return false;
    try out.appendSlice(self.gpa, self.schemas.keys.items[nd.start..][0..nd.len]);
    return true;
}

pub fn infer_possible_values_set(
    self: *SchemaInfer,
    set_node: NodeId,
    env_id: u32,
    bind_id: u32,
) SymError!u32 {
    return const_scan.infer_possible_values_set(self, set_node, env_id, bind_id);
}

pub fn resolve_apply_target(
    self: *SchemaInfer,
    ap: anytype,
    env_id: u32,
    bind_id: u32,
    depth: u16,
) SymError!ApplyTarget {
    assert(env_id < self.env.cells.items.len);
    if (depth >= max_call_depth) return .unsupported;
    const args = self.env.node_ids(ap.args);
    var did: DefId = invalid;
    var denv: u32 = env_id;
    var dbind: u32 = invalid;
    if (ap.module_alias == invalid and bind_id != invalid) {
        if (self.lookup_bind(bind_id, ap.op_name)) |lb| {
            if (lb.kind != .let_def) return .skip;
            did = lb.a;
            denv = lb.b;
            dbind = lb.c;
        }
    }
    if (did == invalid) {
        const res = self.env.resolve_ref(
            ap.op_name,
            ap.module_alias,
            env_id,
            args,
        ) catch return .skip;
        if (res.kind != .sym or res.sym.kind != .def or res.skip > 0) return .skip;
        did = res.sym.id;
        denv = self.env.scopes.items[res.scope].root;
        if (active_def_override(self.env, did, env_id, ap.module_alias != invalid)) |ov| {
            const bad_ov = ov.val != none_val or ov.table_len > 0 or ov.def == invalid;
            if (bad_ov) return .skip;
            did = ov.def;
            denv = self.env.scopes.items[self.env.over_scope(ov)].root;
        }
    }
    const d = self.env.def_of(did);
    const params = self.env.def_params(did);
    if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != args.len) {
        return .unsupported;
    }
    const bh = (try self.push_thunk_binds(params, args, dbind, env_id, bind_id)) orelse
        return .unsupported;
    return .{ .ok = .{ .body = d.body, .env = denv, .bind = bh } };
}
