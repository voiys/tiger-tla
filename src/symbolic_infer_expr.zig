//! Schema inference: explicit-stack expression walk (opening of idents/defs/cases).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const stdlib = @import("stdlib.zig");

const active_def_override = @import("symbolic_types.zig").active_def_override;
const SchemaInfer = @import("symbolic_infer.zig").SchemaInfer;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const InferMergeMode = SchemaInfer.InferMergeMode;
const InferStepRes = SchemaInfer.InferStepRes;
const InferTask = SchemaInfer.InferTask;
const InferTaskKind = SchemaInfer.InferTaskKind;
const InferWalk = SchemaInfer.InferWalk;
const TaskWalk = SchemaInfer.TaskWalk;
const open_infer_set_list = SchemaInfer.open_infer_set_list;

pub fn infer_expr_schema_bound(
    self: *SchemaInfer,
    root: NodeId,
    env0: u32,
    bind0: u32,
) SymError!?u32 {
    assert(root != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(self.env.frozen);
    return self.run_infer_stack(.{ .kind = .expr, .node = root, .env = env0, .bind = bind0 });
}

pub fn infer_set_elem_schema_bound(
    self: *SchemaInfer,
    root: NodeId,
    env0: u32,
    bind0: u32,
) SymError!?u32 {
    assert(root != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(self.env.frozen);
    const first: InferTask = .{ .kind = .set_elem, .node = root, .env = env0, .bind = bind0 };
    return self.run_infer_stack(first);
}

pub fn unwind_cap_fail(self: *SchemaInfer, w: *InferWalk) bool {
    assert(w.sp <= w.stack.len);
    assert(self.env.frozen);
    while (w.sp > 0 and w.stack[w.sp - 1].merge_mode != .cap_either) {
        w.sp -= 1;
    }
    if (w.sp == 0) return false;
    const cap_t = &w.stack[w.sp - 1];
    w.res.items.len = cap_t.base;
    w.dom_buf.items.len = cap_t.dom_start;
    cap_t.merge_mode = .none;
    const args = self.env.node_ids(self.env.node(cap_t.node).op.args);
    cap_t.node = args[1];
    cap_t.stage = 0;
    return true;
}

pub fn finish_walk_step(
    self: *SchemaInfer,
    Task: type,
    w: *TaskWalk(Task),
    top: Task,
    built: u32,
) SymError!void {
    assert(w.sp > 0);
    assert(top.base <= w.res.items.len);
    w.res.items.len = top.base;
    try w.res.append(self.gpa, built);
    if (top.dom_len > 0) w.dom_buf.items.len = top.dom_start;
    w.sp -= 1;
}

pub fn run_infer_stack(self: *SchemaInfer, first: InferTask) SymError!?u32 {
    assert(first.node != invalid);
    assert(first.env < self.env.cells.items.len);
    var w: InferWalk = .{ .gpa = self.gpa };
    defer w.deinit();
    w.push(first);
    var steps: u32 = 0;
    while (w.sp > 0) : (steps += 1) {
        if (steps >= 1024) return null;
        const top = &w.stack[w.sp - 1];
        if (top.stage == 0) {
            const st = if (top.kind == .expr)
                try self.step_infer_expr_open(top, &w)
            else
                try self.step_infer_set_open(top, &w);
            if (st == .done) w.sp -= 1;
            if (st == .fail and !self.unwind_cap_fail(&w)) return null;
            continue;
        }
        if (top.merge_mode == .except_base or top.merge_mode == .set_map_dom) {
            const cont = try self.continue_infer_phase(top, &w);
            if (!cont and !self.unwind_cap_fail(&w)) return null;
            continue;
        }
        const kids = w.res.items[top.base..];
        const built = (try self.step_infer_close(top.*, kids, &w.dom_buf)) orelse {
            if (!self.unwind_cap_fail(&w)) return null;
            continue;
        };
        try self.finish_walk_step(InferTask, &w, top.*, built);
    }
    assert(w.res.items.len == 1);
    return w.res.items[0];
}

pub fn step_infer_expr_open(
    self: *SchemaInfer,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    var cur_n = top.node;
    var cur_e = top.env;
    var cur_b = top.bind;
    var cur_d = top.depth;
    var unwraps: u32 = 0;
    while (unwraps < 16) : (unwraps += 1) {
        switch (self.env.node(cur_n)) {
            .int_lit => {
                return w.emit(try self.schemas.add_prim(self.gpa, .int));
            },
            .bool_lit => {
                return w.emit(try self.schemas.add_prim(self.gpa, .bool_t));
            },
            .str_lit => |sid| {
                try self.intern_str_id(sid);
                return w.emit(try self.schemas.add_prim(self.gpa, .enum_t));
            },
            .label => |lb| cur_n = lb.body,
            .let_in => |li| {
                cur_b = (try self.push_infer_let_binds(li, cur_e, cur_b)) orelse return .fail;
                cur_n = li.body;
            },
            .ident => |id| {
                if (try self.resolve_infer_ident(
                    id.name,
                    id.module_alias,
                    &cur_n,
                    &cur_e,
                    &cur_b,
                    &cur_d,
                    w,
                )) |st| return st;
            },
            .apply => |ap| {
                if (try self.open_infer_apply(
                    ap,
                    &cur_n,
                    &cur_e,
                    &cur_b,
                    &cur_d,
                    top,
                    w,
                )) |st| return st;
            },
            else => {
                top.node = cur_n;
                top.env = cur_e;
                top.bind = cur_b;
                top.depth = cur_d;
                return self.open_infer_expr_compound(top, w);
            },
        }
    }
    return .fail;
}

pub fn open_infer_expr_compound(
    self: *SchemaInfer,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.node != invalid);
    switch (self.env.node(top.node)) {
        .if_expr => |ie| return self.push_pair_merge(ie.then_br, ie.else_br, top, w),
        .case_expr => |ce| return self.open_infer_case(ce, .expr, top, w),
        .field_access => |fa| return self.open_infer_field_get(fa, top, w),
        .fcn_apply => |fa| return self.open_infer_fcn_apply(fa, top, w),
        .except => |ex| return self.open_infer_except(ex, top, w),
        .set_filter => |sf| {
            const fdom = if (sf.bound.set_node != invalid)
                try self.infer_possible_values_set(sf.bound.set_node, top.env, top.bind)
            else
                invalid;
            if (fdom == invalid) return .fail;
            return w.emit(fdom);
        },
        .at_val => {
            const lb = self.lookup_bind(top.bind, eval.at_name) orelse return .fail;
            if (lb.kind != .val or lb.a == invalid) return .fail;
            return w.emit(lb.a);
        },
        .quant => {
            return w.emit(try self.schemas.add_prim(self.gpa, .bool_t));
        },
        .choose => |ch| {
            if (ch.bound.set_node == invalid) return .fail;
            top.kind = .set_elem;
            top.node = ch.bound.set_node;
            return .pushed;
        },
        .op => |o| {
            const args = self.env.node_ids(o.args);
            if (o.kind == .prime and args.len == 1) {
                top.node = args[0];
                return .pushed;
            }
            return self.open_infer_op_expr(o.kind, args, top, w);
        },
        .record => |rs| return self.open_infer_record(rs, false, top, w),
        .fcn_def => |fd| return self.open_infer_fcn_def(fd, top, w),
        else => return self.resolve_infer_const(top.node, top.env, top.bind, w),
    }
}

pub fn push_infer_let_binds(
    self: *SchemaInfer,
    li: anytype,
    env_id: u32,
    bind_id: u32,
) SymError!?u32 {
    assert(env_id < self.env.cells.items.len);
    assert(self.env.frozen);
    const ds = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
    if (ds.len > 16) return null;
    var bh = bind_id;
    for (ds) |d| {
        const def = self.env.def_of(d);
        if (def.is_recursive or def.body == invalid) return null;
        bh = try self.push_bind(.{
            .kind = .let_def,
            .name = def.name,
            .next = bh,
            .a = d,
            .b = env_id,
            .c = bh,
        });
    }
    return bh;
}

pub fn push_pair_merge(
    _: *SchemaInfer,
    a: NodeId,
    b: NodeId,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (w.sp + 2 > w.stack.len) return .fail;
    w.open_phase(top, .merge_all);
    w.push_child(top, top.kind, b);
    w.push_child(top, top.kind, a);
    return .pushed;
}

pub fn resolve_infer_ident(
    self: *SchemaInfer,
    name: StrId,
    alias: StrId,
    cur_n: *NodeId,
    cur_e: *u32,
    cur_b: *u32,
    cur_d: *u16,
    w: *InferWalk,
) SymError!?InferStepRes {
    assert(cur_n.* != invalid);
    assert(cur_e.* < self.env.cells.items.len);
    assert(name != invalid);
    if (alias == invalid and cur_b.* != invalid) {
        if (self.lookup_bind(cur_b.*, name)) |lb| {
            if (lb.kind == .val) {
                if (lb.a == invalid) return .fail;
                return try w.emit(lb.a);
            }
            if (cur_d.* >= max_call_depth) return .fail;
            cur_d.* += 1;
            if (lb.kind == .thunk) {
                cur_n.* = lb.a;
                cur_e.* = lb.b;
                cur_b.* = lb.c;
                return null;
            }
            const d = self.env.def_of(lb.a);
            if (d.is_recursive or d.body == invalid or self.env.def_params(lb.a).len != 0) {
                return .fail;
            }
            cur_n.* = d.body;
            cur_e.* = lb.b;
            cur_b.* = lb.c;
            return null;
        }
    }
    if (self.is_sym_int_const(name)) {
        return try w.emit(try self.schemas.add_prim(self.gpa, .int));
    }
    if (try self.state_var_of(cur_n.*, cur_e.*, cur_b.*)) |sr| {
        const existing = self.var_schemas[sr.vi];
        if (existing == invalid) return .fail;
        return try w.emit(existing);
    }
    if (try self.eval_const_if_level0_bound(cur_n.*, cur_e.*, cur_b.*)) |cv| {
        const sid = (try self.schema_from_value(cv)) orelse return .fail;
        return try w.emit(sid);
    }
    const next = (try self.unwrap_zero_arg_def(name, alias, cur_e.*)) orelse return .fail;
    if (cur_d.* >= max_call_depth) return .fail;
    cur_d.* += 1;
    cur_n.* = next.node;
    cur_e.* = next.env;
    cur_b.* = invalid;
    return null;
}

pub fn push_infer_def_call(
    self: *SchemaInfer,
    did: DefId,
    denv: u32,
    dbind: u32,
    args: []const NodeId,
    cur_n: *NodeId,
    cur_e: *u32,
    cur_b: *u32,
    cur_d: *u16,
) SymError!?InferStepRes {
    assert(did < self.env.store.defs.items.len);
    assert(denv < self.env.cells.items.len);
    const d = self.env.def_of(did);
    const params = self.env.def_params(did);
    if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != args.len) {
        return .fail;
    }
    if (cur_d.* >= max_call_depth) return .fail;
    const bh = (try self.push_thunk_binds(params, args, dbind, cur_e.*, cur_b.*)) orelse
        return .fail;
    cur_d.* += 1;
    cur_n.* = d.body;
    cur_e.* = denv;
    cur_b.* = bh;
    return null;
}

pub fn open_infer_apply(
    self: *SchemaInfer,
    ap: anytype,
    cur_n: *NodeId,
    cur_e: *u32,
    cur_b: *u32,
    cur_d: *u16,
    top: *InferTask,
    w: *InferWalk,
) SymError!?InferStepRes {
    assert(cur_e.* < self.env.cells.items.len);
    assert(w.sp <= w.stack.len);
    const args = self.env.node_ids(ap.args);
    var did: DefId = invalid;
    var denv: u32 = cur_e.*;
    var dbind: u32 = invalid;
    if (ap.module_alias == invalid and cur_b.* != invalid) {
        if (self.lookup_bind(cur_b.*, ap.op_name)) |lb| {
            if (lb.kind != .let_def) return .fail;
            did = lb.a;
            denv = lb.b;
            dbind = lb.c;
        }
    }
    if (did == invalid) {
        const r = self.env.resolve_ref(ap.op_name, ap.module_alias, cur_e.*, args) catch
            return .fail;
        if (r.kind == .builtin) {
            return try self.open_infer_builtin(
                r.builtin,
                args,
                cur_n.*,
                cur_e.*,
                cur_b.*,
                cur_d.*,
                top,
                w,
            );
        }
        if (r.kind != .sym or r.skip > 0) return .fail;
        if (r.sym.kind == .constant) {
            const ov = self.env.const_vals.get(r.name) orelse return .fail;
            if (try self.apply_infer_override(ov, &did, &denv, w)) |st| return st;
        } else if (r.sym.kind == .def) {
            did = r.sym.id;
            denv = self.env.scopes.items[r.scope].root;
            if (active_def_override(self.env, did, cur_e.*, ap.module_alias != invalid)) |ov| {
                if (try self.apply_infer_override(ov, &did, &denv, w)) |st| return st;
            }
        } else return .fail;
    }
    return self.push_infer_def_call(did, denv, dbind, args, cur_n, cur_e, cur_b, cur_d);
}

pub fn apply_infer_override(
    self: *SchemaInfer,
    ov: anytype,
    did: *DefId,
    denv: *u32,
    w: *InferWalk,
) SymError!?InferStepRes {
    assert(self.env.frozen);
    assert(w.res.items.len < invalid);
    if (ov.table_len > 0) {
        const sid = (try self.infer_const_op_table_schema(ov)) orelse return .fail;
        return try w.emit(sid);
    }
    if (ov.val != none_val) {
        const sid = (try self.schema_from_value(ov.val)) orelse return .fail;
        return try w.emit(sid);
    }
    if (ov.def == invalid) return .fail;
    did.* = ov.def;
    denv.* = self.env.scopes.items[self.env.over_scope(ov)].root;
    return null;
}

pub fn open_infer_builtin(
    self: *SchemaInfer,
    bi: u32,
    args: []const NodeId,
    cur_n: NodeId,
    cur_e: u32,
    cur_b: u32,
    cur_d: u16,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(bi < stdlib.table.len);
    assert(w.sp <= w.stack.len);
    const bid = stdlib.table[bi].info.id;
    return switch (bid) {
        .len, .cardinality => blk: {
            try w.res.append(self.gpa, try self.schemas.add_prim(self.gpa, .int));
            break :blk .done;
        },
        .head => blk: {
            if (args.len != 1 or w.sp + 1 > w.stack.len) break :blk .fail;
            top.node = cur_n;
            top.env = cur_e;
            top.bind = cur_b;
            top.depth = cur_d;
            w.open_phase(top, .head_elem);
            w.push(.{
                .kind = .expr,
                .node = args[0],
                .env = cur_e,
                .bind = cur_b,
                .depth = cur_d,
            });
            break :blk .pushed;
        },
        else => .fail,
    };
}

pub fn infer_const_op_table_schema(self: *SchemaInfer, ov: anytype) SymError!?u32 {
    assert(ov.table_len > 0);
    assert(@as(usize, ov.table_start) + ov.table_len <= self.env.const_op_entries.items.len);
    var acc: u32 = invalid;
    for (self.env.const_op_entries.items[ov.table_start..][0..ov.table_len]) |ent| {
        if (ent.val == none_val) continue;
        const sid = (try self.schema_from_value(ent.val)) orelse return null;
        if (acc == invalid) {
            acc = sid;
        } else {
            const ms = try self.schemas.merge_schemas(self.gpa, self.env, acc, sid);
            acc = ms orelse return null;
        }
    }
    return if (acc == invalid) null else acc;
}

pub fn resolve_infer_const(
    self: *SchemaInfer,
    node: NodeId,
    env_id: u32,
    bind_id: u32,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    const cv_opt = try self.eval_const_if_level0_bound(node, env_id, bind_id);
    const cv = cv_opt orelse return .fail;
    const sid = (try self.schema_from_value(cv)) orelse return .fail;
    return w.emit(sid);
}

pub fn open_infer_case(
    self: *SchemaInfer,
    ce: anytype,
    kind: InferTaskKind,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    const arms = ast.AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, ce.arms);
    const extra: usize = if (ce.other != invalid) 1 else 0;
    const need = arms.len + extra;
    if (arms.len == 0 or need > max_fcn_dom or w.sp + need > w.stack.len) return .fail;
    w.open_phase(top, .merge_all);
    if (ce.other != invalid) {
        w.push_child(top, kind, ce.other);
    }
    var k: usize = arms.len;
    while (k > 0) {
        k -= 1;
        w.push_child(top, kind, arms[k].body);
    }
    return .pushed;
}

pub fn open_infer_single(
    mode: InferMergeMode,
    child: NodeId,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (w.sp + 1 > w.stack.len) return .fail;
    w.open_phase(top, mode);
    w.push_child(top, .expr, child);
    return .pushed;
}

pub fn open_infer_field_get(
    _: *SchemaInfer,
    fa: anytype,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    top.field = fa.field;
    return open_infer_single(.field_get, fa.rec, top, w);
}

pub fn open_infer_fcn_apply(
    _: *SchemaInfer,
    fa: anytype,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    return open_infer_single(.fcn_idx, fa.fcn, top, w);
}

pub fn open_infer_except(
    self: *SchemaInfer,
    ex: anytype,
    top: *InferTask,
    w: *InferWalk,
) InferStepRes {
    const upds = ast.AstStore.get_slice(
        ast.ExceptUpdate,
        &self.env.store.except_updates,
        ex.updates,
    );
    if (upds.len == 0 or upds.len > max_fcn_dom) return .fail;
    return open_infer_single(.except_base, ex.base, top, w);
}

pub fn open_infer_op_compound(
    self: *SchemaInfer,
    kind: ast.OpKind,
    args: []const NodeId,
    top: *InferTask,
    w: *InferWalk,
) SymError!InferStepRes {
    assert(w.sp > 0);
    assert(w.sp <= w.stack.len);
    assert(top.stage == 0);
    if (kind == .tuple and args.len > 0 and args.len <= max_fcn_dom) {
        return open_infer_set_list(args, .expr, .none, top, w);
    }
    if (kind == .fcn_single and args.len == 2 and w.sp + 1 <= w.stack.len) {
        const kv = (try self.eval_const_if_level0_bound(args[0], top.env, top.bind)) orelse
            return .fail;
        try self.collect_value_enums(kv);
        top.dom_start = @intCast(w.dom_buf.items.len);
        top.dom_len = 1;
        try w.dom_buf.append(self.gpa, kv);
        w.open_phase(top, .none);
        w.push_child(top, .expr, args[1]);
        return .pushed;
    }
    if (kind == .fcn_combine and args.len == 2 and w.sp + 2 <= w.stack.len) {
        const r = self.push_pair_merge(args[0], args[1], top, w);
        if (r == .pushed) top.merge_mode = .fcn_comb;
        return r;
    }
    return .fail;
}
