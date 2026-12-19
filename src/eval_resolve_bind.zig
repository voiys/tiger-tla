//! Resolution of ENABLED cutoffs and overrides, plus binding helpers.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const m_resolve = @import("eval_resolve.zig");
const m_setup_spec = @import("eval_setup_spec.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const hops_max: u32 = et.hops_max;
const enabled_state_base: u32 = et.enabled_state_base;
const Override = et.Override;
const Scope = et.Scope;
const ModelEnv = ev_core.ModelEnv;
const ident_or_apply_ref = m_setup_spec.ident_or_apply_ref;
const Res = m_resolve.Res;
const RefQuery = m_resolve.RefQuery;
const RmAlias = m_resolve.RmAlias;
const RmLabel = m_resolve.RmLabel;
const ArgSrc = m_resolve.ArgSrc;
const RmFind = m_resolve.RmFind;
const RmFrame = m_resolve.RmFrame;
const RmVal = m_resolve.RmVal;
const RmAct = m_resolve.RmAct;

/// Whether instance scope `sc` was already active when `ENABLED` driver `en_di` started.
pub fn is_enabled_cutoff(self: *const ModelEnv, sc: u32, en_di: u32) bool {
    assert(sc < self.scopes.items.len);
    assert(en_di < self.drivers.items.len);
    const target = self.scopes.items[sc].base;
    var cur = self.drivers.items[en_di].en_scope;
    var hops: u32 = 0;
    while (cur != invalid and hops <= hops_max) : (hops += 1) {
        const b = self.scopes.items[cur].base;
        if (b == target) return true;
        const s = self.scopes.items[b];
        if (s.inst == invalid) return false;
        cur = self.scope_of(s.subst_env);
    }
    return false;
}

pub fn is_enabled_state(offset: u32) bool {
    return offset >= enabled_state_base and offset != invalid;
}

pub fn enabled_cutoff_driver(self: *const ModelEnv) u32 {
    assert(self.drivers.items.len < (1 << 20));
    if (!is_enabled_state(self.cur)) return invalid;
    const di = self.cur - enabled_state_base;
    assert(di < self.drivers.items.len);
    assert(self.drivers.items[di].mode == .enabled);
    return di;
}

pub fn lookup_enabled(self: *const ModelEnv, di: u32, name: StrId) ?ValueId {
    assert(di < self.drivers.items.len);
    assert(name != invalid);
    const d = self.drivers.items[di];
    assert(d.mode == .enabled);
    assert(d.trail_base <= self.enabled_binds.items.len);
    const slice = self.enabled_binds.items[d.trail_base..];
    var k = slice.len;
    while (k > 0) {
        k -= 1;
        if (slice[k].name == name) return slice[k].val;
    }
    return null;
}

const SubstStep = union(enum) { res: Res, q: RefQuery };

/// What the substitution of instance scope `r.scope` (= `sc`) for `r.name` denotes, or the
/// name it is there, still to resolve.
pub fn subst_res(self: *ModelEnv, r: Res, sc: Scope) SubstStep {
    assert(r.kind == .sym);
    assert(sc.inst != invalid);
    const env = sc.subst_env;
    const expr = self.subst_of(r.scope, r.name) orelse {
        return .{ .q = .{ .name = r.name, .alias = invalid, .env = env } };
    };
    switch (self.node(expr)) {
        .ident => |i| return .{ .q = .{ .name = i.name, .alias = i.module_alias, .env = env } },
        .apply => |a| if (a.args.len == 0) {
            return .{ .q = .{ .name = a.op_name, .alias = a.module_alias, .env = env } };
        },
        .lambda => return .{ .res = .{
            .kind = .lambda,
            .name = r.name,
            .node = expr,
            .env = env,
        } },
        else => {},
    }
    return .{ .res = .{ .kind = .expr, .name = r.name, .node = expr, .env = env } };
}

pub const AliasTarget = struct {
    scope: u32,
    skip: u32,
    std_mask: u32 = 0,
    label_node: NodeId = invalid,
    label_env: u32 = invalid,
};
pub const no_alias: AliasTarget = .{ .scope = invalid, .skip = 0 };

/// `alias_target` step: the scope that the instance chain `A!B!...` names from `env`, or (by
/// an `alias_label` tail frame) a labeled subexpression reached through a definition
/// (`Op(a)!lab(x)!label2`). Parameterized instances take their arguments from the front of
/// `args`, evaluated in `env`, by a `binds` frame.
pub fn alias_target(self: *ModelEnv, f: *RmAlias, ret: ?RmVal) Error!RmAct {
    assert(f.alias != invalid);
    assert(f.env < self.cells.items.len);
    if (ret) |v| {
        f.skip = @intCast(v.bound.pos);
        try self.alias_open(f, v.bound.env);
    }
    while (f.it.next()) |part| {
        if (!f.first and f.sc == invalid) return self.undefined_ident(f.alias);
        const pid = self.strings.lookup(part) orelse return self.undefined_ident(f.alias);
        const ni = try self.try_named_inst(pid, f.cur, f.first) orelse {
            return .{ .tail = self.label_frame(f, pid) };
        };
        f.first = false;
        f.inst = ni.inst;
        const in = self.store.insts.items[ni.inst];
        const params = AstStore.get_slice(ast.Param, &self.store.params, in.params);
        if (f.skip + params.len > f.args.len) return self.fail(
            "The instance {s} requires {d} arguments.",
            .{ part, params.len },
        );
        if (params.len > 0) return .{ .call = .{ .binds = .{
            .params = params,
            .env = ni.env,
            .src = .{ .nodes = f.args, .vals = &.{}, .caller = f.env, .pos = f.skip },
        } } };
        try self.alias_open(f, ni.env);
    }
    assert(!f.first);
    return .{ .ret = .{ .at = .{ .scope = f.sc, .skip = f.skip, .std_mask = f.std_mask } } };
}

pub fn alias_frame(self: *const ModelEnv, q: RefQuery, args: []const NodeId) RmFrame {
    assert(q.alias != invalid);
    assert(q.env < self.cells.items.len);
    return .{ .alias = .{
        .alias = q.alias,
        .final_name = q.name,
        .env = q.env,
        .args = args,
        .it = std.mem.splitScalar(u8, self.name_text(q.alias), '!'),
        .cur = q.env,
    } };
}

/// Enters instance `f.inst`, its parameters bound in `penv`: its scope, or the standard
/// module it names.
pub fn alias_open(self: *ModelEnv, f: *RmAlias, penv: u32) Error!void {
    assert(f.inst != invalid);
    assert(penv < self.cells.items.len);
    const in = self.store.insts.items[f.inst];
    f.sc = invalid;
    f.std_mask = 0;
    if (self.module_by_name(in.module_name) != null) {
        f.sc = try self.inst_scope(f.inst, penv);
        f.cur = self.scopes.items[f.sc].root;
        f.std_mask = self.env_std_mask(f.cur);
    } else if (stdlib.is_std_module(self.name_text(in.module_name))) {
        f.std_mask = stdlib.std_module_mask(self.name_text(in.module_name));
    } else {
        return self.fail(
            "Cannot find source file for module {s}.",
            .{self.name_text(in.module_name)},
        );
    }
}

/// The `alias_label` frame for the rest of `f`'s chain, from definition `def_name` on.
pub fn label_frame(self: *const ModelEnv, f: *const RmAlias, def_name: StrId) RmFrame {
    assert(def_name != invalid);
    assert(f.cur < self.cells.items.len);
    var it = std.mem.splitScalar(u8, f.it.rest(), '!');
    if (f.it.rest().len == 0) it.index = null;
    return .{ .label = .{
        .def_name = def_name,
        .it = it,
        .final_name = f.final_name,
        .cur_env = f.cur,
        .caller = f.env,
        .args = f.args,
        .pos = f.skip,
    } };
}

pub fn try_named_inst(self: *ModelEnv, part: StrId, env: u32, first: bool) Error!?NamedInst {
    assert(env < self.cells.items.len);
    assert(part != invalid);
    if (first) {
        if (self.lookup_local(env, part)) |c| {
            const cell = self.cells.items[c];
            if (cell.kind == .inst_def) return .{ .inst = cell.a, .env = cell.b };
            if (cell.kind != .inst_open) return null;
            return self.try_scope_inst(part, try self.inst_scope(cell.a, cell.b));
        }
    }
    return self.try_scope_inst(part, self.scope_of(env));
}

pub fn try_scope_inst(self: *ModelEnv, part: StrId, sc: u32) Error!?NamedInst {
    assert(sc < self.scopes.items.len);
    assert(part != invalid);
    const r = try self.scope_res(.{ .kind = .missing, .name = part }, sc);
    if (r.kind != .sym) return null;
    const inst = self.sym_inst(r.sym) orelse return null;
    return .{ .inst = inst, .env = self.scopes.items[r.scope].root };
}

/// `alias_label` step: resolves `Def(args)!lab1(args)!...final_name(args)` when the chain's
/// part names a definition instead of a named INSTANCE (K10 subexpression label selectors).
pub fn alias_label(self: *ModelEnv, f: *RmLabel, ret: ?RmVal) Error!RmAct {
    assert(f.def_name != invalid);
    assert(f.final_name != invalid);
    const src: ArgSrc = .{ .nodes = f.args, .vals = &.{}, .caller = f.caller, .pos = f.pos };
    const v = ret orelse return .{ .call = .{ .start_def = .{
        .name = f.def_name,
        .env = f.cur_env,
        .src = src,
    } } };
    f.pos = v.sub.pos;
    if (f.last) return .{ .ret = .{ .at = .{
        .scope = invalid,
        .skip = @intCast(f.pos),
        .label_node = v.sub.sr.node,
        .label_env = v.sub.sr.env,
    } } };
    var nm = f.final_name;
    if (f.it.next()) |seg| {
        nm = self.strings.lookup(seg) orelse return self.undefined_ident(f.def_name);
    } else f.last = true;
    var next = src;
    next.pos = f.pos;
    const find: RmFind = .{ .cur = v.sub.sr, .nm = nm, .call_args = &.{}, .src = next };
    return .{ .call = .{ .find = find } };
}

const NamedInst = struct { inst: InstId, env: u32 };

/// The substitution of instance scope `sc` for `name`, or null for an implicit one.
pub fn subst_of(self: *const ModelEnv, sc: u32, name: StrId) ?NodeId {
    assert(name != invalid);
    const scope = self.scopes.items[sc];
    assert(scope.inst != invalid);
    const inst = self.store.insts.items[scope.inst];
    for (AstStore.get_slice(ast.Subst, &self.store.substs, inst.substs)) |s| {
        if (s.target == name) return s.expr;
    }
    return null;
}

// ================================================================ binding helpers

/// Binds the parameters of definition `d` (in `denv`) to the argument expressions `args`
/// (evaluated lazily in `caller`).
pub fn bind_args(
    self: *ModelEnv,
    d: DefId,
    denv: u32,
    args: []const NodeId,
    caller: u32,
) Error!u32 {
    const params = self.def_params(d);
    assert(params.len == args.len);
    var env = denv;
    for (params, args) |prm, a| env = try self.bind_arg(env, prm, a, caller);
    assert(env < self.cells.items.len);
    return env;
}

pub fn bind_arg(self: *ModelEnv, env: u32, prm: ast.Param, a: NodeId, caller: u32) Error!u32 {
    assert(env < self.cells.items.len);
    assert(prm.name != invalid);
    if (prm.arity > 0) return self.bind_op_arg(env, prm.name, a, caller);
    return self.bind_value_arg(env, prm.name, a, caller);
}

/// A value parameter: literals and bound values directly, anything else as a thunk.
pub fn bind_value_arg(self: *ModelEnv, env: u32, name: StrId, a: NodeId, caller: u32) Error!u32 {
    assert(env < self.cells.items.len);
    assert(caller < self.cells.items.len);
    switch (self.node(a)) {
        .int_lit => |x| return self.bind_val(env, name, try self.mk_int_lit(x)),
        .bool_lit => |x| return self.bind_val(env, name, self.pool.mk_bool(x)),
        .str_lit => |x| return self.bind_val(env, name, try self.pool.mk_str(x)),
        .ident => |i| if (i.module_alias == invalid) {
            if (self.lookup_local(caller, i.name)) |c| {
                const cell = self.cells.items[c];
                if (cell.kind == .val) return self.bind_val(env, name, cell.a);
            }
        },
        else => {},
    }
    return self.bind(env, .thunk, name, a, caller);
}

/// An operator argument: a name of an operator (also through instances, substitutions and
/// configuration overrides), a LAMBDA, a subexpression selector, or a builtin.
pub fn bind_op_arg(self: *ModelEnv, env: u32, name: StrId, a: NodeId, caller: u32) Error!u32 {
    assert(env < self.cells.items.len);
    assert(name != invalid);
    const ref = switch (try self.bind_op_pre(env, name, a, caller)) {
        .env => |e| return e,
        .ref => |q| q,
    };
    const res = try self.resolve_ref(ref.q.name, ref.q.alias, caller, ref.args);
    return self.bind_op_res(env, name, a, caller, res);
}

const OpArgPre = union(enum) { env: u32, ref: struct { q: RefQuery, args: []const NodeId } };

/// An operator argument that binds without name resolution (a LAMBDA or a subexpression
/// selector), or else the reference to resolve in `caller`.
pub fn bind_op_pre(self: *ModelEnv, env: u32, name: StrId, a: NodeId, caller: u32) Error!OpArgPre {
    assert(env < self.cells.items.len);
    assert(name != invalid);
    const e = self.node(a);
    if (e == .lambda) return .{ .env = try self.bind(env, .op_lambda, name, a, caller) };
    if (e == .subexpr) return .{ .env = try self.bind(env, .op_subexpr, name, a, caller) };
    const ref = ident_or_apply_ref(e) orelse return self.fail(
        "An operator argument must be the name of an operator or a LAMBDA.",
        .{},
    );
    const args: []const NodeId = if (ref.alias != invalid) self.node_ids(ref.args) else &.{};
    const q: RefQuery = .{ .name = ref.name, .alias = ref.alias, .env = caller };
    return .{ .ref = .{ .q = q, .args = args } };
}

/// Binds operator argument `a`, a reference that `res` is in `caller`.
pub fn bind_op_res(
    self: *ModelEnv,
    env: u32,
    name: StrId,
    a: NodeId,
    caller: u32,
    res: Res,
) Error!u32 {
    assert(env < self.cells.items.len);
    assert(name != invalid);
    const ref = ident_or_apply_ref(self.node(a)).?;
    const qualified = ref.alias != invalid;
    if (res.skip != (if (qualified) ref.args.len else 0)) return self.fail(
        "An operator argument must be the name of an operator or a LAMBDA.",
        .{},
    );
    switch (res.kind) {
        .local => {
            const c = self.cells.items[res.cell];
            return self.bind(env, c.kind, name, c.a, c.b);
        },
        .sym => if (self.res_override_in(res, self.scope_of(caller), qualified)) |ov| {
            if (ov.def != invalid) {
                return self.bind(env, .op_def, name, ov.def, self.over_env(ov));
            }
            if (ov.builtin != invalid) return self.bind(env, .op_builtin, name, ov.builtin, 0);
        } else if (res.sym.kind == .def and self.def_of(res.sym.id).inst_id == invalid) {
            return self.bind(env, .op_def, name, res.sym.id, self.scopes.items[res.scope].root);
        },
        .builtin => return self.bind(env, .op_builtin, name, res.builtin, 0),
        .lambda => return self.bind(env, .op_lambda, name, res.node, res.env),
        .expr => if (self.node(res.node) == .subexpr) {
            return self.bind(env, .op_subexpr, name, res.node, res.env);
        },
        .value, .missing => {},
    }
    return self.undefined_ident(ref.name);
}

pub fn override_applies(
    self: *const ModelEnv,
    ov: Override,
    caller_scope: u32,
    qualified: bool,
) bool {
    assert(caller_scope < self.scopes.items.len);
    assert(ov.val != none or ov.def != invalid or ov.builtin != invalid or ov.table_len > 0);
    if (ov.root_only) return !qualified and !self.in_instance(caller_scope);
    if (ov.skip_qualified and qualified) return false;
    return true;
}

/// The configuration override of a resolved definition or constant in `caller_scope`, or null.
pub fn res_override_in(
    self: *const ModelEnv,
    res: Res,
    caller_scope: u32,
    qualified: bool,
) ?Override {
    assert(res.kind == .sym);
    assert(res.sym.id != invalid);
    return switch (res.sym.kind) {
        .def => blk: {
            const ov = self.def_over.get(res.sym.id) orelse break :blk null;
            if (!self.override_applies(ov, caller_scope, qualified)) break :blk null;
            break :blk ov;
        },
        .constant => self.const_vals.get(res.name),
        else => null,
    };
}
