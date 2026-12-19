//! Subexpression selectors (`Op!1!:` paths): steps and CASE parts.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const m_resolve = @import("eval_resolve.zig");
const m_drivers = @import("eval_drivers.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const hops_max: u32 = et.hops_max;
const ModelEnv = ev_core.ModelEnv;
const RefQuery = m_resolve.RefQuery;
const RmStartDef = m_resolve.RmStartDef;
const RmBinds = m_resolve.RmBinds;
const RmVal = m_resolve.RmVal;
const RmAct = m_resolve.RmAct;
const rm_ref_frame = m_resolve.rm_ref_frame;
const arg_src = m_resolve.arg_src;
const rm_sub = m_resolve.rm_sub;
const SubReq = m_drivers.SubReq;

// ================================================================ subexpression selectors

const CaseArmRef = struct {
    guard: NodeId,
    body: NodeId,
};

pub const SubRes = struct {
    node: NodeId,
    env: u32,
    lit_str: StrId = invalid,
    is_statement: bool = false,
    case_arm: ?CaseArmRef = null,
};

const SubStep = union(enum) {
    part: ast.SubexprPart,
    apply_args: RangeSlice,
};

pub fn resolve_subexpr(self: *ModelEnv, n: NodeId, env: u32) Error!SubRes {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    return self.resolve_subexpr_apply(n, env, &.{}, &.{}, env);
}

const sx_frames_max: u32 = 32;

/// One selector chain of `resolve_subexpr_apply`: its steps are `steps[lo..]` of the shared
/// list, applied from `env` with unbound arguments from `nodes` / `vals` (`pos` on).
const SxFrame = struct {
    lo: usize,
    env: u32,
    nodes: []const NodeId,
    vals: []const ValueId,
    caller: u32,
    pos: usize = 0,
};

/// Iteratively resolves a chain of `.subexpr` / `.apply_expr` selectors starting from `n`,
/// consuming any unbound operator arguments from `extra_nodes` or `extra_vals` (K10). A chain
/// that starts at an operator argument bound to another selector resolves that one first, on
/// a stack of at most `sx_frames_max` chains.
pub fn resolve_subexpr_apply(
    self: *ModelEnv,
    n: NodeId,
    base_env: u32,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
) Error!SubRes {
    assert(n != invalid);
    assert(extra_nodes.len == 0 or extra_vals.len == 0);
    var steps: std.ArrayList(SubStep) = .empty;
    defer steps.deinit(self.gpa);
    var frames: [sx_frames_max]SxFrame = undefined;
    var req: SubReq = .{
        .node = n,
        .env = base_env,
        .args = extra_nodes,
        .caller = caller,
        .name = invalid,
    };
    var vals = extra_vals;
    var deep: u32 = 0;
    var cur: SubRes = while (deep < sx_frames_max) : (deep += 1) {
        frames[deep] = .{
            .lo = steps.items.len,
            .env = req.env,
            .nodes = req.args,
            .vals = vals,
            .caller = req.caller,
        };
        const fr = &frames[deep];
        const base = try self.subexpr_chain(req.node, &steps);
        switch (try self.subexpr_start(base, fr.env, fr.nodes, fr.vals, fr.caller, &fr.pos)) {
            .done => |sr| break sr,
            .sub => |q| req = q,
        }
        vals = &.{};
    } else return self.fail("Subexpression selectors nest deeper than {d}.", .{sx_frames_max});
    var k: u32 = deep + 1;
    while (k > 0) {
        k -= 1;
        cur = try self.subexpr_apply_chain(cur, steps.items[frames[k].lo..], &frames[k]);
        steps.shrinkRetainingCapacity(frames[k].lo);
        if (k > 0) cur = .{ .node = cur.node, .env = cur.env };
    }
    return cur;
}

/// Appends the selector steps from `n` down to the start of its chain (outermost first) to
/// `steps`, and returns that start.
pub fn subexpr_chain(self: *ModelEnv, n: NodeId, steps: *std.ArrayList(SubStep)) Error!NodeId {
    assert(n != invalid);
    assert(steps.items.len < 1 << 20);
    var base = n;
    var guard: u32 = 0;
    while (guard < hops_max) : (guard += 1) {
        switch (self.node(base)) {
            .subexpr => |se| {
                try steps.append(self.gpa, .{ .part = se.part });
                base = se.base;
            },
            .apply_expr => |ae| {
                if (self.node(ae.callee) != .subexpr) break;
                try steps.append(self.gpa, .{ .apply_args = ae.args });
                base = ae.callee;
            },
            else => break,
        }
    }
    return base;
}

/// Applies `steps` (innermost last) of chain `fr` to its start `start`.
pub fn subexpr_apply_chain(
    self: *ModelEnv,
    start: SubRes,
    steps: []const SubStep,
    fr: *SxFrame,
) Error!SubRes {
    assert(start.node != invalid);
    assert(fr.env < self.cells.items.len);
    var cur = start;
    var k: usize = steps.len;
    while (k > 0) {
        k -= 1;
        switch (steps[k]) {
            .part => |part| {
                var call_args: []const NodeId = &.{};
                if (part == .name and k > 0 and steps[k - 1] == .apply_args) {
                    k -= 1;
                    call_args = self.node_ids(steps[k].apply_args);
                }
                cur = try self.subexpr_step(
                    cur,
                    part,
                    call_args,
                    fr.env,
                    fr.nodes,
                    fr.vals,
                    fr.caller,
                    &fr.pos,
                );
            },
            .apply_args => |ar| {
                cur = try self.subexpr_bind_node(
                    cur,
                    self.node_ids(ar),
                    fr.env,
                    fr.nodes,
                    fr.vals,
                    fr.caller,
                    &fr.pos,
                    false,
                );
            },
        }
    }
    return cur;
}

const SubStart = union(enum) { done: SubRes, sub: SubReq };

/// Where the selector chain starting at `base` starts, or the selector an operator argument
/// there is bound to (resolved first by `resolve_subexpr_apply`).
pub fn subexpr_start(
    self: *ModelEnv,
    base: NodeId,
    env: u32,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
    pos: *usize,
) Error!SubStart {
    assert(base != invalid);
    assert(env < self.cells.items.len);
    const e = self.node(base);
    if (e == .ident) {
        if (e.ident.module_alias != invalid) {
            return .{ .done = try self.subexpr_start_alias(
                e.ident.module_alias,
                e.ident.name,
                env,
                &.{},
                extra_nodes,
                extra_vals,
                caller,
                pos,
            ) };
        }
        if (try self.subexpr_start_exp(base, env)) |st| return st;
        const nm = e.ident.name;
        const sr = try self.subexpr_start_def(nm, env, extra_nodes, extra_vals, caller, pos);
        return .{ .done = sr };
    }
    if (e == .apply) {
        if (try self.subexpr_start_exp(base, env)) |st| return st;
        return .{ .done = try self.subexpr_start_alias(
            e.apply.module_alias,
            e.apply.op_name,
            env,
            self.node_ids(e.apply.args),
            extra_nodes,
            extra_vals,
            caller,
            pos,
        ) };
    }
    return .{ .done = .{ .node = base, .env = env } };
}

/// The start of a selector chain at the use `base` of a definition or operator argument, or
/// null when `base` expands to nothing.
pub fn subexpr_start_exp(self: *ModelEnv, base: NodeId, env: u32) Error!?SubStart {
    assert(base != invalid);
    assert(env < self.cells.items.len);
    const exp = switch (try self.expand_step(base, env)) {
        .sub => |q| return .{ .sub = q },
        .done => |d| d orelse return null,
    };
    return .{ .done = .{
        .node = exp.node,
        .env = exp.env,
        .is_statement = exp.def != invalid and self.def_of(exp.def).is_statement,
    } };
}

pub fn subexpr_start_alias(
    self: *ModelEnv,
    alias: StrId,
    name: StrId,
    env: u32,
    call_args: []const NodeId,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
    pos: *usize,
) Error!SubRes {
    assert(name != invalid);
    assert(env < self.cells.items.len);
    if (alias == invalid) {
        return self.subexpr_start_def(name, env, extra_nodes, extra_vals, caller, pos);
    }
    var it = std.mem.splitScalar(u8, self.name_text(alias), '!');
    var cur_env = env;
    var first = true;
    var skip: usize = 0;
    while (it.next()) |part| : (first = false) {
        const pid = self.strings.lookup(part) orelse return self.undefined_ident(alias);
        const ni = try self.try_named_inst(pid, cur_env, first);
        if (ni == null) {
            return self.subexpr_start_label_chain(
                alias,
                pid,
                it.rest(),
                name,
                cur_env,
                extra_nodes,
                extra_vals,
                caller,
                pos,
            );
        }
        const in = self.store.insts.items[ni.?.inst];
        const params = AstStore.get_slice(ast.Param, &self.store.params, in.params);
        var penv = ni.?.env;
        for (params) |prm| {
            if (skip < call_args.len) {
                penv = try self.bind_arg(penv, prm, call_args[skip], env);
                skip += 1;
            } else {
                penv = try self.subexpr_bind_one(
                    penv,
                    prm,
                    extra_nodes,
                    extra_vals,
                    caller,
                    pos,
                );
            }
        }
        const sc = try self.inst_scope(ni.?.inst, penv);
        cur_env = self.scopes.items[sc].root;
    }
    return self.subexpr_start_def(name, cur_env, extra_nodes, extra_vals, caller, pos);
}

pub fn subexpr_start_label_chain(
    self: *ModelEnv,
    alias: StrId,
    pid: StrId,
    rest: []const u8,
    name: StrId,
    cur_env: u32,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
    pos: *usize,
) Error!SubRes {
    assert(pid != invalid);
    assert(name != invalid);
    var sr = try self.subexpr_start_def(pid, cur_env, extra_nodes, extra_vals, caller, pos);
    if (rest.len > 0) {
        var rit = std.mem.splitScalar(u8, rest, '!');
        while (rit.next()) |seg| {
            const sid = self.strings.lookup(seg) orelse return self.undefined_ident(alias);
            sr = try self.subexpr_find_name(
                sr,
                sid,
                &.{},
                extra_nodes,
                extra_vals,
                caller,
                pos,
            );
        }
    }
    return self.subexpr_find_name(sr, name, &.{}, extra_nodes, extra_vals, caller, pos);
}

pub fn subexpr_start_def(
    self: *ModelEnv,
    name: StrId,
    env: u32,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
    pos: *usize,
) Error!SubRes {
    assert(name != invalid);
    assert(env < self.cells.items.len);
    const src = arg_src(extra_nodes, extra_vals, caller, pos.*);
    const start: RmStartDef = .{ .name = name, .env = env, .src = src };
    const v = (try self.rm_run(.{ .start_def = start })).sub;
    pos.* = v.pos;
    return v.sr;
}

/// `subexpr_start_def` step: the body of the definition `name` denotes in `env` (by a `ref`
/// frame), its parameters bound from `src` by a `binds` frame.
pub fn rm_start_def(self: *ModelEnv, f: *RmStartDef, ret: ?RmVal) Error!RmAct {
    assert(f.name != invalid);
    assert(f.env < self.cells.items.len);
    const v = ret orelse {
        const q: RefQuery = .{ .name = f.name, .alias = invalid, .env = f.env };
        return .{ .call = rm_ref_frame(q, &.{}, invalid) };
    };
    if (v == .bound) return .{ .ret = .{ .sub = .{ .sr = .{
        .node = self.def_of(f.d).body,
        .env = v.bound.env,
        .is_statement = self.def_of(f.d).is_statement,
    }, .pos = v.bound.pos } } };
    const r = v.res;
    var denv: u32 = invalid;
    switch (r.kind) {
        .local => {
            const c = self.cells.items[r.cell];
            if (c.kind == .let_val or c.kind == .op_let or c.kind == .op_def) {
                f.d = c.a;
                denv = c.b;
            } else if (c.kind == .thunk) {
                return rm_sub(.{ .node = c.a, .env = c.b }, f.src.pos);
            }
        },
        .sym => if (self.res_override_in(r, self.scope_of(f.env), false)) |ov| {
            if (ov.def != invalid) {
                f.d = ov.def;
                denv = self.over_env(ov);
            }
        } else if (r.sym.kind == .def and self.def_of(r.sym.id).inst_id == invalid) {
            f.d = r.sym.id;
            denv = self.scopes.items[r.scope].root;
        },
        .expr => return rm_sub(.{ .node = r.node, .env = r.env }, f.src.pos),
        else => {},
    }
    if (f.d == invalid or self.def_of(f.d).body == invalid) return self.undefined_ident(f.name);
    const binds: RmBinds = .{ .params = self.def_params(f.d), .env = denv, .src = f.src };
    return .{ .call = .{ .binds = binds } };
}

pub fn subexpr_bind_one(
    self: *ModelEnv,
    env: u32,
    prm: ast.Param,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
    pos: *usize,
) Error!u32 {
    assert(env < self.cells.items.len);
    assert(prm.name != invalid);
    var src = arg_src(extra_nodes, extra_vals, caller, pos.*);
    const arg = try self.src_next(&src, prm.name, 0);
    pos.* = src.pos;
    return switch (arg) {
        .node => |a| self.bind_arg(env, prm, a, caller),
        .val => |x| self.bind_val(env, prm.name, x),
    };
}

pub fn subexpr_step(
    self: *ModelEnv,
    cur0: SubRes,
    part: ast.SubexprPart,
    call_args: []const NodeId,
    base_env: u32,
    extra_nodes: []const NodeId,
    extra_vals: []const ValueId,
    caller: u32,
    pos: *usize,
) Error!SubRes {
    assert(cur0.node != invalid);
    assert(cur0.env < self.cells.items.len);
    var cur = cur0;
    if (cur.case_arm) |arm| return self.subexpr_case_part(arm, cur.env, part);
    if (part != .name) {
        while (self.node(cur.node) == .label) cur.node = self.node(cur.node).label.body;
    }
    return switch (part) {
        .index, .left, .right, .body => self.subexpr_struct_part(cur, part),
        .at => self.subexpr_bind_node(
            cur,
            &.{},
            base_env,
            extra_nodes,
            extra_vals,
            caller,
            pos,
            true,
        ),
        .bind_args => |ar| self.subexpr_bind_node(
            cur,
            self.node_ids(ar),
            base_env,
            extra_nodes,
            extra_vals,
            caller,
            pos,
            false,
        ),
        .name => |nm| self.subexpr_find_name(
            cur,
            nm,
            call_args,
            extra_nodes,
            extra_vals,
            if (call_args.len > 0) base_env else caller,
            pos,
        ),
    };
}

pub fn subexpr_struct_part(self: *ModelEnv, cur: SubRes, part: ast.SubexprPart) Error!SubRes {
    assert(cur.node != invalid);
    assert(cur.env < self.cells.items.len);
    return switch (part) {
        .index => |k| {
            if (self.node(cur.node) == .case_expr) return self.subexpr_case_arm(cur, k);
            if (self.node(cur.node) == .let_in and k == 1) {
                const l = self.node(cur.node).let_in;
                return .{ .node = l.body, .env = try self.bind_let(l.defs, l.insts, cur.env) };
            }
            if (self.node(cur.node) == .field_access and k == 2) {
                return .{
                    .node = cur.node,
                    .env = cur.env,
                    .lit_str = self.node(cur.node).field_access.field,
                };
            }
            return .{ .node = try self.subexpr_child(cur.node, k), .env = cur.env };
        },
        .left => .{ .node = try self.subexpr_child(cur.node, 1), .env = cur.env },
        .right => if (self.node(cur.node) == .field_access)
            .{
                .node = cur.node,
                .env = cur.env,
                .lit_str = self.node(cur.node).field_access.field,
            }
        else
            .{ .node = try self.subexpr_right(cur.node), .env = cur.env },
        .body => if (cur.is_statement)
            .{ .node = cur.node, .env = cur.env }
        else switch (self.node(cur.node)) {
            .quant => |q| .{ .node = q.body, .env = cur.env },
            .choose => |c| .{ .node = c.body, .env = cur.env },
            .set_filter => |sf| .{ .node = sf.pred, .env = cur.env },
            .set_map => |sm| .{ .node = sm.elem, .env = cur.env },
            .fcn_def => |fd| .{ .node = fd.body, .env = cur.env },
            .lambda => |lm| .{ .node = lm.body, .env = cur.env },
            .temporal_quant => |tq| .{ .node = tq.body, .env = cur.env },
            else => cur,
        },
        else => unreachable,
    };
}

pub fn subexpr_case_arm(self: *ModelEnv, cur: SubRes, k1: u32) Error!SubRes {
    assert(cur.node != invalid);
    assert(k1 >= 1);
    const ce = self.node(cur.node).case_expr;
    const arms = AstStore.get_slice(ast.CaseArm, &self.store.case_arms, ce.arms);
    const idx: usize = k1 - 1;
    if (idx < arms.len) return .{
        .node = cur.node,
        .env = cur.env,
        .case_arm = .{ .guard = arms[idx].guard, .body = arms[idx].body },
    };
    if (idx == arms.len and ce.other != invalid) return .{
        .node = cur.node,
        .env = cur.env,
        .case_arm = .{ .guard = invalid, .body = ce.other },
    };
    return self.fail("Subexpression index !{d} is out of range.", .{k1});
}

pub fn subexpr_case_part(
    self: *ModelEnv,
    arm: CaseArmRef,
    env: u32,
    part: ast.SubexprPart,
) Error!SubRes {
    assert(arm.body != invalid);
    assert(env < self.cells.items.len);
    return switch (part) {
        .left => if (arm.guard != invalid)
            .{ .node = arm.guard, .env = env }
        else
            self.fail("Subexpression selector !<< invalid on OTHER arm.", .{}),
        .right => .{ .node = arm.body, .env = env },
        .index => |k| if (k == 1 and arm.guard != invalid)
            .{ .node = arm.guard, .env = env }
        else if (k == 2)
            .{ .node = arm.body, .env = env }
        else
            self.fail("Subexpression index !{d} is out of range.", .{k}),
        else => self.fail("Unsupported subexpression selector on CASE arm.", .{}),
    };
}
