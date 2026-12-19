//! Compiler CASE, variable references, self-update shapes and const folding.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const eval = @import("eval.zig");
const ir_match = @import("general_ir_match.zig");
const push_expr_children_cap = ir_match.push_expr_children_cap;
const fcn_is_self_recursive = ir_match.fcn_is_self_recursive;
const push_nodes_cap = ir_match.push_nodes_cap;
const ir_types = @import("general_ir_types.zig");
const invalid_u16 = ir_types.invalid_u16;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const LexBind = ir_comp_ctx.LexBind;
const Task = ir_comp_ctx.Task;
const TaskKind = ir_comp_ctx.TaskKind;

pub fn compile_case(
    self: *Compiler,
    ti: usize,
    arms_r: ast.RangeSlice,
    other: NodeId,
    is_action: bool,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == (if (is_action) TaskKind.action else TaskKind.expr));
    assert(t.env < self.env.cells.items.len);
    const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, arms_r);
    if (arms.len == 0) {
        self.aborted = true;
        return;
    }
    const kind: TaskKind = if (is_action) .action else .expr;
    if (t.step == 0) {
        self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
        try self.step_push(ti, 1, t, .{ .kind = .expr, .node = arms[0].guard });
        return;
    }
    const phase = t.step - 1;
    const arm_idx = phase / 2;
    if (arm_idx < arms.len) {
        if ((phase % 2) == 0) {
            const jnext = try self.emit(.{ .op = .jmp_false }, t.node);
            self.tasks.items[ti].aux2 = jnext;
            self.tasks.items[ti].step = t.step + 1;
            try self.push_child(t, .{
                .kind = kind,
                .node = arms[arm_idx].body,
                .lazy = !is_action and t.lazy,
            });
            return;
        }
        const jend = try self.emit(.{ .op = .jmp }, t.node);
        try self.patches.append(self.gpa, jend);
        self.code.items[t.aux2].a = self.rel_pc();
        self.tasks.items[ti].step = t.step + 1;
        const next_node = if (arm_idx + 1 < arms.len) arms[arm_idx + 1].guard else other;
        const next_kind: TaskKind = if (arm_idx + 1 < arms.len) .expr else kind;
        const next_lazy = (arm_idx + 1 >= arms.len) and !is_action and t.lazy;
        if (next_node != invalid) {
            try self.push_child(t, .{
                .kind = next_kind,
                .node = next_node,
                .lazy = next_lazy,
            });
            return;
        }
        _ = try self.emit(.{ .op = .case_fail }, t.node);
    }
    const end_rel = self.rel_pc();
    for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(t.aux1);
    _ = self.tasks.pop();
}

pub fn emit_unchanged(
    self: *Compiler,
    root: NodeId,
    root_env: u32,
    bind_limit: u16,
) error{OutOfMemory}!void {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    var stack: [64]struct { node: NodeId, env: u32 } = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = root, .env = root_env };
    var steps: u32 = 0;
    while (sp > 0 and steps < 128) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        const e = self.env.node(cur.node);
        if (e == .op and e.op.kind == .tuple) {
            const items = self.env.node_ids(e.op.args);
            if (sp + items.len > stack.len) {
                self.aborted = true;
                return;
            }
            var k = items.len;
            while (k > 0) {
                k -= 1;
                stack[sp] = .{ .node = items[k], .env = cur.env };
                sp += 1;
            }
            continue;
        }
        if (e == .ident) {
            if (self.lookup_bind(e.ident.name, bind_limit) == null) {
                if (try self.resolve_var_id(e.ident.name, e.ident.module_alias, cur.env)) |vi| {
                    _ = try self.emit(.{ .op = .unchanged_var, .a = @intCast(vi) }, cur.node);
                    continue;
                }
            }
        }
        if (e == .ident or e == .apply) {
            const exp = self.env.expand_goal(cur.node, cur.env) catch {
                self.aborted = true;
                return;
            };
            if (exp) |ex| {
                stack[sp] = .{ .node = ex.node, .env = ex.env };
                sp += 1;
                continue;
            }
        }
        self.aborted = true;
        return;
    }
    if (sp > 0) self.aborted = true;
}

const VarRef = struct { vi: u32, is_nxt: bool };

/// `resolve_var_id` for helpers that cannot widen: OOM is recorded in `oom`, which `emit` raises.
fn var_id_or_flag(self: *Compiler, name: StrId, alias: StrId, env: u32) ?u32 {
    assert(name != invalid);
    assert(env < self.env.cells.items.len);
    return self.resolve_var_id(name, alias, env) catch {
        self.oom = true;
        return null;
    };
}
const VarRefMode = enum { primed, any, cur };

pub fn resolve_var_ref_ex(
    self: *Compiler,
    n0: NodeId,
    env0: u32,
    bl0: u16,
    primed0: bool,
    mode: VarRefMode,
) ?VarRef {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    var n = n0;
    var env = env0;
    var bl = bl0;
    var primed = primed0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        const e = self.env.node(n);
        if (mode != .cur and e == .op and e.op.kind == .prime) {
            if (primed or (mode == .any and !self.allow_nxt_reads)) return null;
            const args = self.env.node_ids(e.op.args);
            if (args.len != 1) return null;
            primed = true;
            n = args[0];
            continue;
        }
        if (e != .ident) return null;
        if (e.ident.module_alias == invalid) {
            if (self.lookup_bind(e.ident.name, bl)) |lb| {
                if (lb.kind != .thunk) return null;
                n = lb.node;
                env = lb.env;
                bl = lb.bind_base;
                continue;
            }
            if (mode != .any) {
                switch (self.step_local_var_ref(e.ident.name, env, mode)) {
                    .step => |next| {
                        n = next.n;
                        env = next.env;
                        bl = 0;
                        continue;
                    },
                    .stop => return null,
                    .fallthrough => {},
                }
            }
        }
        if (mode == .primed and !primed) return null;
        const vi = var_id_or_flag(self, e.ident.name, e.ident.module_alias, env) orelse
            return null;
        return .{ .vi = vi, .is_nxt = primed };
    }
    return null;
}

const LocalVarStep = union(enum) {
    step: struct { n: NodeId, env: u32 },
    stop,
    fallthrough,
};

pub fn step_local_var_ref(
    self: *Compiler,
    name: StrId,
    env: u32,
    mode: VarRefMode,
) LocalVarStep {
    assert(name != invalid);
    assert(env < self.env.cells.items.len);
    const res = self.env.resolve_ref(name, invalid, env, &.{}) catch |err| {
        if (err == error.OutOfMemory) self.oom = true;
        return .stop;
    };
    if (res.kind != .local) return .fallthrough;
    const cell = self.env.cells.items[res.cell];
    if (cell.kind == .thunk and cell.a != invalid) {
        return .{ .step = .{ .n = cell.a, .env = cell.b } };
    }
    if (mode != .cur or cell.kind != .let_val) return .stop;
    const def = self.env.def_of(cell.a);
    if (def.body == invalid or def.is_recursive or self.env.def_impure.items[cell.a] or
        self.env.def_params(cell.a).len != 0)
    {
        return .stop;
    }
    return .{ .step = .{ .n = def.body, .env = cell.b } };
}

pub fn as_primed_var_id(self: *Compiler, n0: NodeId, env0: u32, bl0: u16) ?u32 {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    return if (self.resolve_var_ref_ex(n0, env0, bl0, false, .primed)) |r| r.vi else null;
}

pub fn as_var_ref(self: *Compiler, n0: NodeId, env0: u32, bl0: u16, primed0: bool) ?VarRef {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    return self.resolve_var_ref_ex(n0, env0, bl0, primed0, .any);
}

pub fn as_cur_var_id(self: *Compiler, n0: NodeId, env0: u32, bl0: u16) ?u32 {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    return if (self.resolve_var_ref_ex(n0, env0, bl0, false, .cur)) |r| r.vi else null;
}

/// The sole element node of a one-element set enumeration `{x}`, else null.
pub fn singleton_elem(self: *const Compiler, n: NodeId) ?NodeId {
    assert(n != invalid);
    assert(self.env.any_shadowed_ops == 0);
    const se = self.env.node(n);
    if (se != .op or se.op.kind != .set_enum) return null;
    const sargs = self.env.node_ids(se.op.args);
    return if (sargs.len == 1) sargs[0] else null;
}

pub fn as_self_bin_op(
    self: *const Compiler,
    rhs: NodeId,
    want_kind: ?ast.OpKind,
) ?struct { kind: ast.OpKind, args: []const NodeId } {
    assert(rhs != invalid);
    assert(self.env.frozen);
    if (self.env.any_shadowed_ops != 0) return null;
    const o = switch (self.env.node(rhs)) {
        .op => |op| op,
        else => return null,
    };
    if (want_kind) |wk| if (o.kind != wk) return null;
    const cargs = self.env.node_ids(o.args);
    return if (cargs.len == 2) .{ .kind = o.kind, .args = cargs } else null;
}

pub fn as_self_set_add(self: *Compiler, rhs: NodeId, vi: u32, env_id: u32, bl: u16) ?NodeId {
    assert(rhs != invalid);
    assert(env_id < self.env.cells.items.len);
    const op = self.as_self_bin_op(rhs, .cup) orelse return null;
    if (self.as_cur_var_id(op.args[0], env_id, bl) == vi) {
        return self.singleton_elem(op.args[1]);
    }
    if (self.as_cur_var_id(op.args[1], env_id, bl) == vi) {
        return self.singleton_elem(op.args[0]);
    }
    return null;
}

const SetDelAdd = struct { del_node: NodeId, add_node: NodeId };
const SetBulkOp = struct { set_node: NodeId, is_del: bool };

pub fn as_self_set_del_add(self: *Compiler, rhs: NodeId, vi: u32, env_id: u32, bl: u16) ?SetDelAdd {
    assert(rhs != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(vi < max_mask_vars);
    const op = self.as_self_bin_op(rhs, .cup) orelse return null;
    const del_n = self.as_self_set_del(op.args[0], vi, env_id, bl) orelse return null;
    const add_n = self.singleton_elem(op.args[1]) orelse return null;
    return .{ .del_node = del_n, .add_node = add_n };
}

pub fn as_self_set_bulk(self: *Compiler, rhs: NodeId, vi: u32, env_id: u32, bl: u16) ?SetBulkOp {
    assert(rhs != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(vi < max_mask_vars);
    if (self.var_subset_univ[vi] == none) return null;
    const op = self.as_self_bin_op(rhs, null) orelse return null;
    if (op.kind == .cup) {
        if (self.as_cur_var_id(op.args[0], env_id, bl) == vi) {
            return .{ .set_node = op.args[1], .is_del = false };
        }
        if (self.as_cur_var_id(op.args[1], env_id, bl) == vi) {
            return .{ .set_node = op.args[0], .is_del = false };
        }
    } else if (op.kind == .set_diff and self.as_cur_var_id(op.args[0], env_id, bl) == vi) {
        return .{ .set_node = op.args[1], .is_del = true };
    }
    return null;
}

pub fn as_self_set_del(self: *Compiler, rhs: NodeId, vi: u32, env_id: u32, bl: u16) ?NodeId {
    assert(rhs != invalid);
    assert(env_id < self.env.cells.items.len);
    const op = self.as_self_bin_op(rhs, .set_diff) orelse return null;
    if (self.as_cur_var_id(op.args[0], env_id, bl) != vi) return null;
    return self.singleton_elem(op.args[1]);
}

pub fn as_self_except(self: *Compiler, rhs: NodeId, vi: u32, env: u32, bind_limit: u16) bool {
    assert(rhs != invalid);
    assert(vi < max_mask_vars);
    const re = self.env.node(rhs);
    if (re != .except) return false;
    const bvi = self.as_cur_var_id(re.except.base, env, bind_limit) orelse return false;
    if (bvi != vi) return false;
    const ups = self.slice_exc_ups(re.except.updates);
    if (ups.len == 0) return false;
    for (ups) |up| {
        if (up.path.len == 0 or up.path.len > 16) return false;
    }
    return true;
}

pub fn lookup_bind(self: *const Compiler, name: StrId, head: u16) ?LexBind {
    assert(name != invalid);
    assert(head <= self.binds.items.len);
    var cur = head;
    var steps: u16 = 0;
    while (cur != 0 and steps < 512) : (steps += 1) {
        const b = self.binds.items[cur - 1];
        if (b.name == name) return b;
        cur = b.prev;
    }
    return null;
}

pub fn try_emit_choose_hoist(self: *Compiler, t: Task) error{OutOfMemory}!bool {
    assert(self.tasks.items.len > 0);
    assert(t.kind == .expr);
    if (t.step != 0 or t.node != self.choose_hoist_node or
        self.choose_hoist_slot == invalid_u16 or t.primed or t.lazy)
    {
        return false;
    }
    const pc = try self.emit(.{
        .op = .load_or_call_thunk,
        .a = self.choose_hoist_slot,
    }, t.node);
    self.choose_hoist_pc = pc;
    self.choose_hoist_node = invalid;
    _ = self.tasks.pop();
    return true;
}

pub fn step_compile_expr(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    if (try self.try_emit_choose_hoist(t)) return;
    if (self.allow_const_fold and t.step == 0 and !t.primed and
        (t.bind_limit == 0 or !self.expr_uses_non_const_binds(t.node, t.bind_limit)))
    {
        if (try self.try_const_fold(t)) return;
    }
    switch (self.env.node(t.node)) {
        .bool_lit => |b| try self.emit_const_and_pop(self.env.pool.mk_bool(b), t.node),
        .int_lit => |x| {
            if (x < value.tlc_int_min or x > value.tlc_int_max) {
                self.aborted = true;
                return;
            }
            const v = self.env.pool.mk_int(x) catch {
                self.aborted = true;
                return;
            };
            try self.emit_const_and_pop(v, t.node);
        },
        .str_lit => |s| {
            const v = self.env.pool.mk_str(s) catch {
                self.aborted = true;
                return;
            };
            try self.emit_const_and_pop(v, t.node);
        },
        .at_val => {
            const lb = self.lookup_bind(eval.at_name, t.bind_limit) orelse {
                self.aborted = true;
                return;
            };
            assert(lb.kind == .slot);
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .load_local, .a = lb.slot }, t.node);
        },
        .ident => |i| try self.compile_ref(ti, i.name, i.module_alias, &.{}),
        .apply => |a| try self.compile_ref(
            ti,
            a.op_name,
            a.module_alias,
            self.env.node_ids(a.args),
        ),
        .op => |o| try self.compile_expr_op(ti, o.kind, self.env.node_ids(o.args)),
        .fcn_apply => |fa| try self.compile_fcn_apply(ti, fa.fcn, fa.args),
        .field_access => |fa| try self.compile_field_access(ti, fa.rec, fa.field),
        .if_expr => |i| try self.compile_if(false, ti, i.cond, i.then_br, i.else_br),
        .case_expr => |c| try self.compile_case(ti, c.arms, c.other, false),
        .record => |r| try self.compile_record_like(ti, r, .mk_record),
        .record_set => |r| try self.compile_record_like(ti, r, .mk_rec_set),
        .except => |ex| try self.compile_except(ti, ex.base, ex.updates),
        .quant => |q| try self.compile_quant(ti, q.is_forall, q.bounds, q.body),
        .choose => |c| try self.compile_choose(ti, c.bound, c.body),
        .set_filter => |sf| try self.compile_set_filter(ti, sf.bound, sf.pred),
        .set_map => |sm| try self.compile_build_comp(ti, sm.bounds, sm.elem, false),
        .fcn_def => |fd| if ((t.lazy and t.primed) or fcn_is_self_recursive(self.env, fd)) {
            self.aborted = true;
        } else try self.compile_build_comp(ti, fd.bounds, fd.body, true),
        .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, false),
        .label => |lb| {
            self.tasks.items[ti].node = lb.body;
        },
        else => self.aborted = true,
    }
}

pub fn const_fold_candidate(e: ast.Expr) bool {
    return switch (e) {
        .record, .record_set, .apply, .fcn_apply, .fcn_def => true,
        .let_in, .set_filter, .set_map, .choose, .field_access => true,
        .op => |o| switch (o.kind) {
            .set_enum, .dot_dot, .fcn_set, .powerset, .cross => true,
            .cup, .cap, .set_diff, .tuple => true,
            else => false,
        },
        else => false,
    };
}

pub fn safe_to_promote_const(pool: *const ValuePool, root: ValueId, lazy: bool) bool {
    assert(root != none);
    assert(pool.consistent());
    if (pool.has_lazy_above(root, 0)) return false;
    var stk: [64]ValueId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 256) : (steps += 1) {
        sp -= 1;
        const id = stk[sp];
        const e = pool.get(id);
        switch (e.tag) {
            .lazy_fcn, .filter_set => return false,
            .cup, .cap, .diff, .union_set => {
                if (!lazy and e.fin) {
                    const sz = pool.known_size(id);
                    if (sz > 256) return false;
                    if (sz < 0) {
                        if (e.tag == .union_set) return false;
                        const sa = pool.known_size(e.a);
                        const sb = pool.known_size(e.b);
                        if (sa < 0 or sa > 256) return false;
                        if (e.tag == .cup and (sb < 0 or sb > 256)) return false;
                    }
                }
                if (e.tag == .union_set) {
                    if (sp + e.n > stk.len) return false;
                    for (0..e.n) |k| {
                        stk[sp] = pool.kid(id, @intCast(k));
                        sp += 1;
                    }
                } else {
                    if (sp + 2 > stk.len) return false;
                    stk[sp] = e.a;
                    stk[sp + 1] = e.b;
                    sp += 2;
                }
            },
            .set_enum => if (e.b != 0 and e.n > 256) return false,
            .fcn => if (e.n > 64) return false,
            .subset, .seq_set, .k_subset => {
                if (sp >= stk.len) return false;
                stk[sp] = e.a;
                sp += 1;
            },
            .fcn_set => {
                if (sp + 2 > stk.len) return false;
                stk[sp] = e.a;
                stk[sp + 1] = e.b;
                sp += 2;
            },
            .rec_set, .cross => {
                const start = if (e.tag == .rec_set) e.n else 0;
                const end = if (e.tag == .rec_set) e.n * 2 else e.n;
                if (sp + (end - start) > stk.len) return false;
                for (start..end) |k| {
                    stk[sp] = pool.kid(id, @intCast(k));
                    sp += 1;
                }
            },
            else => {},
        }
    }
    return sp == 0;
}

pub const ResolvedConstBind = struct {
    is_val: bool,
    val: ValueId = none,
    node: NodeId = invalid,
    env: u32 = invalid,
};

pub fn resolve_const_lex_bind(self: *const Compiler, lb0: LexBind) ?ResolvedConstBind {
    assert(lb0.name != invalid);
    assert(self.env.frozen);
    var lb = lb0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        if (lb.kind == .const_val) return .{ .is_val = true, .val = lb.val };
        if (lb.kind != .thunk) return null;
        if (lb.bind_base == 0) return .{ .is_val = false, .node = lb.node, .env = lb.env };
        switch (self.env.node(lb.node)) {
            .bool_lit, .int_lit, .str_lit => {
                return .{ .is_val = false, .node = lb.node, .env = lb.env };
            },
            .ident => |id| {
                if (id.module_alias != invalid) return null;
                if (self.lookup_bind(id.name, lb.bind_base)) |nxt| {
                    lb = nxt;
                    continue;
                }
                return .{ .is_val = false, .node = lb.node, .env = lb.env };
            },
            else => return null,
        }
    }
    return null;
}

pub fn expr_uses_non_const_binds(self: *const Compiler, root: NodeId, bind_limit: u16) bool {
    assert(root != invalid);
    assert(bind_limit > 0);
    assert(bind_limit <= self.binds.items.len);
    var stk: [128]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        switch (self.env.node(stk[sp])) {
            .bool_lit, .int_lit, .str_lit => {},
            .at_val => return true,
            .ident => |id| {
                if (id.module_alias == invalid) {
                    if (self.lookup_bind(id.name, bind_limit)) |lb| {
                        if (self.resolve_const_lex_bind(lb) == null) return true;
                    }
                }
            },
            .apply => |a| {
                if (a.module_alias == invalid and
                    self.lookup_bind(a.op_name, bind_limit) != null) return true;
                if (!push_nodes_cap(&stk, &sp, self.env.node_ids(a.args))) return true;
            },
            .op => |o| {
                if (!push_nodes_cap(&stk, &sp, self.env.node_ids(o.args))) return true;
            },
            .record, .record_set => |r| {
                const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                if (sp + fds.len > stk.len) return true;
                for (fds) |fd| {
                    stk[sp] = fd.node;
                    sp += 1;
                }
            },
            .fcn_apply => |fa| {
                if (sp + 1 > stk.len) return true;
                stk[sp] = fa.fcn;
                sp += 1;
                if (!push_nodes_cap(&stk, &sp, self.env.node_ids(fa.args))) return true;
            },
            .field_access => |fa| if (!push_nodes_cap(&stk, &sp, &.{fa.rec})) return true,
            .label => |lb| if (!push_nodes_cap(&stk, &sp, &.{lb.body})) return true,
            .if_expr, .quant, .fcn_def, .set_map, .set_filter, .choose, .let_in => {
                if (!push_expr_children_cap(self.env, &stk, &sp, stk[sp])) return true;
            },
            else => return true,
        }
    }
    return sp > 0;
}
