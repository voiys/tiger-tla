//! Persistent bindings, resolved defs and source location text.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const RangeSlice = ast.RangeSlice;
const invalid = intern.invalid_id;
const none = value.none;
const ModelEnv = ev_core.ModelEnv;

// ---------------------------------------------------------------- persistent bindings
//
// Helpers for lowering temporal formulas outside the machine. Each takes persistent
// environments only (made during setup or by these helpers), drops whatever scratch state is
// left, and keeps the cells and scopes it makes across `reset_scratch`.

/// A definition, the environment its body is evaluated in (before its parameters are
/// bound), and its level there.
pub const ResolvedDef = struct { def: DefId, env: u32, level: u8 };

/// `parent` extended with `name` bound to the value `v` (promoted to the permanent arena).
pub fn bind_const(self: *ModelEnv, parent: u32, name: StrId, v: ValueId) Error!u32 {
    assert(name != invalid);
    assert(v != none);
    const kept = try self.pool.promote_keep_lazy(v);
    self.begin_persistent(parent);
    const env = try self.bind_val(parent, name, kept);
    try self.end_persistent();
    assert(env < self.cells_frozen);
    return env;
}

/// `parent` extended with the LET definitions `defs` and instances `insts`.
pub fn bind_let_defs(
    self: *ModelEnv,
    parent: u32,
    defs: RangeSlice,
    insts: RangeSlice,
) Error!u32 {
    assert(@as(u64, defs.start) + defs.len <= self.store.def_ids.items.len);
    assert(@as(u64, insts.start) + insts.len <= self.store.inst_ids.items.len);
    self.begin_persistent(parent);
    const env = try self.bind_let(defs, insts, parent);
    try self.end_persistent();
    assert(env < self.cells_frozen);
    return env;
}

/// The definition `alias!name` (chains `A!B!name`; `alias` invalid for a bare name) denotes
/// in `env`, through LET, EXTENDS, unnamed and named instances, instance substitutions and
/// configuration overrides; null when it is not a user definition (a variable, constant,
/// builtin or value), or names a parameterized instance.
pub fn resolve_def_in_env(
    self: *ModelEnv,
    env: u32,
    alias: StrId,
    name: StrId,
) Error!?ResolvedDef {
    assert(name != invalid);
    self.begin_persistent(env);
    const res = try self.resolve_ref(name, alias, env, &.{});
    var out: ?ResolvedDef = null;
    switch (res.kind) {
        .local => {
            const c = self.cells.items[res.cell];
            switch (c.kind) {
                .let_val, .op_let, .op_def => out = .{ .def = c.a, .env = c.b, .level = 0 },
                else => {},
            }
        },
        .sym => if (self.res_override_in(res, self.scope_of(env), alias != invalid)) |ov| {
            if (ov.def != invalid) {
                out = .{ .def = ov.def, .env = self.over_env(ov), .level = 0 };
            }
        } else if (res.sym.kind == .def and self.def_of(res.sym.id).inst_id == invalid) {
            out = .{ .def = res.sym.id, .env = self.scopes.items[res.scope].root, .level = 0 };
        },
        else => {},
    }
    if (out) |*o| o.level = try self.def_level_in(o.def, o.env);
    try self.end_persistent();
    assert(out == null or out.?.env < self.cells_frozen);
    return out;
}

/// Resolves `root` in `root_env` to a flat left-to-right list of state variable indices when
/// it is a variable or (nested) tuple of variables, or returns null for general expressions.
pub fn resolve_unchanged_vars(
    self: *ModelEnv,
    root: NodeId,
    env0: u32,
    out: []u8,
) Error!?u8 {
    assert(root != invalid);
    assert(env0 < self.cells.items.len);
    const Item = struct { node: NodeId, env: u32 };
    var stack: [128]Item = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = root, .env = env0 };
    var len: u8 = 0;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 256) return null;
        sp -= 1;
        const cur = stack[sp];
        const e = self.node(cur.node);
        if (e == .op and e.op.kind == .tuple) {
            const items = self.node_ids(e.op.args);
            if (sp + items.len > stack.len) return null;
            var k = items.len;
            while (k > 0) {
                k -= 1;
                stack[sp] = .{ .node = items[k], .env = cur.env };
                sp += 1;
            }
            continue;
        }
        if (e != .ident) return null;
        const res = self.resolve_ref_cutoff(
            e.ident.name,
            e.ident.module_alias,
            cur.env,
            &.{},
            invalid,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else null;
        if (res.skip != 0) return null;
        if (res.kind == .sym and res.sym.kind == .variable) {
            const vi = self.var_index.get(res.name) orelse return null;
            if (vi > std.math.maxInt(u8) or len >= out.len) return null;
            out[len] = @intCast(vi);
            len += 1;
            continue;
        }
        if (res.kind == .expr) {
            if (sp >= stack.len) return null;
            stack[sp] = .{ .node = res.node, .env = res.env };
            sp += 1;
            continue;
        }
        if (res.kind == .sym and res.sym.kind == .def) {
            const alias_set = e.ident.module_alias != invalid;
            if (self.res_override_in(res, self.scope_of(cur.env), alias_set) != null) {
                return null;
            }
            const d = self.def_of(res.sym.id);
            if (d.inst_id != invalid or d.body == invalid or d.params.len != 0) return null;
            if (sp >= stack.len) return null;
            stack[sp] = .{ .node = d.body, .env = self.scopes.items[res.scope].root };
            sp += 1;
            continue;
        }
        return null;
    }
    return len;
}

/// `callee_env` with the parameters of `def` bound to `args` (evaluated lazily in
/// `call_env`).
pub fn bind_call_args(
    self: *ModelEnv,
    callee_env: u32,
    def: DefId,
    call_env: u32,
    args: []const NodeId,
) Error!u32 {
    assert(def < self.store.defs.items.len);
    assert(call_env < self.cells_frozen);
    if (self.def_params(def).len != args.len) return self.fail(
        "The operator {s} requires {d} arguments, but is applied to {d}.",
        .{ self.name_text(self.def_of(def).name), self.def_params(def).len, args.len },
    );
    self.begin_persistent(callee_env);
    const env = try self.bind_args(def, callee_env, args, call_env);
    try self.end_persistent();
    assert(env < self.cells_frozen);
    return env;
}

/// Appends the elements of the constant-level set `set_node` (evaluated in `env`), promoted
/// to the permanent arena, to `out`; scratch state is reset afterwards.
pub fn eval_set_elements(
    self: *ModelEnv,
    set_node: NodeId,
    env: u32,
    out: *std.ArrayList(ValueId),
) Error!void {
    assert(set_node != invalid);
    self.begin_persistent(env);
    defer self.reset_scratch();
    self.begin_eval(null, null);
    errdefer self.abort();
    const s = try self.eval(set_node, env);
    if (!self.pool.is_set(s)) return self.pool.fail_value(
        "Attempted to enumerate the non-set value ",
        s,
        "",
    );
    const c = try self.pool.elems(s);
    const n = self.pool.elem_count(c);
    try out.ensureUnusedCapacity(self.gpa, n);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        out.appendAssumeCapacity(try self.pool.promote_keep_lazy(self.pool.elem_at(c, k)));
    }
    try self.end_persistent();
    assert(self.frames.items.len == 0);
}

pub const PersistMark = struct {
    cells_frozen: u32,
    scopes_frozen: u32,
    lazy_frozen: u32,
    lazy_vals_frozen: u32,
    scope_cache_count: u32,
};

/// Captures the frozen persistent binding watermarks so temporary lowerers (e.g. BTOR2 export)
/// can leave `ModelEnv` structurally unchanged after exit.
pub fn mark_persist(self: *const ModelEnv) PersistMark {
    assert(self.frozen);
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.scopes.items.len >= self.scopes_frozen);
    return .{
        .cells_frozen = self.cells_frozen,
        .scopes_frozen = self.scopes_frozen,
        .lazy_frozen = self.lazy_frozen,
        .lazy_vals_frozen = self.lazy_vals_frozen,
        .scope_cache_count = self.scope_cache.count(),
    };
}

/// Rolls persistent cells, scopes, lazy handles and scope-cache entries added after `mark` back.
pub fn restore_persist(self: *ModelEnv, mark: PersistMark) void {
    assert(self.frozen);
    assert(mark.cells_frozen <= self.cells_frozen);
    assert(mark.scopes_frozen <= self.scopes_frozen);
    assert(mark.lazy_frozen <= self.lazy_frozen);
    assert(mark.lazy_vals_frozen <= self.lazy_vals_frozen);
    self.reset_scratch();
    if (self.scope_cache.count() > mark.scope_cache_count) {
        var it = self.scope_cache.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            const is_ext = (key >> 63) != 0;
            const ref_id: u32 = @truncate(key);
            const bad_key = if (is_ext)
                ref_id >= mark.scopes_frozen
            else
                ref_id >= mark.cells_frozen;
            if (e.value_ptr.* >= mark.scopes_frozen or bad_key) {
                self.scope_cache.removeByPtr(e.key_ptr);
            }
        }
    }
    value.truncate_list(&self.cells, mark.cells_frozen);
    value.truncate_list(&self.scopes, mark.scopes_frozen);
    value.truncate_list(&self.lazy_fns, mark.lazy_frozen);
    value.truncate_list(&self.lazy_state_vals, mark.lazy_vals_frozen);
    self.cells_frozen = mark.cells_frozen;
    self.scopes_frozen = mark.scopes_frozen;
    self.lazy_frozen = mark.lazy_frozen;
    self.lazy_vals_frozen = mark.lazy_vals_frozen;
}

/// Starts making persistent bindings on top of the persistent environment `env`.
pub fn begin_persistent(self: *ModelEnv, env: u32) void {
    assert(self.frozen);
    assert(env < self.cells_frozen);
    if (self.cells.items.len > self.cells_frozen or
        self.scopes.items.len > self.scopes_frozen) self.reset_scratch();
    assert(self.frames.items.len == 0);
}

/// Keeps every cell, scope and lazy closure made since `begin_persistent`.
pub fn end_persistent(self: *ModelEnv) Error!void {
    assert(self.frozen);
    assert(self.frames.items.len == 0);
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.scopes.items.len >= self.scopes_frozen);
    for (self.cells.items[self.cells_frozen..]) |*c| {
        if (c.kind == .val) c.a = try self.pool.promote_keep_lazy(c.a);
        c.cache = none;
    }
    try self.scope_cache.ensureUnusedCapacity(self.gpa, self.scope_tmp.count());
    var it = self.scope_tmp.iterator();
    while (it.next()) |e| self.scope_cache.putAssumeCapacity(e.key, e.val);
    self.scope_tmp.clear();
    for (self.lazy_fns.items[self.lazy_frozen..]) |*lf| lf.cur = invalid;
    for (self.lazy_state_vals.items[self.lazy_vals_frozen..]) |*v| {
        if (v.* != none) v.* = try self.pool.promote_keep_lazy(v.*);
    }
    self.cells_frozen = @intCast(self.cells.items.len);
    self.scopes_frozen = @intCast(self.scopes.items.len);
    self.lazy_frozen = @intCast(self.lazy_fns.items.len);
    self.lazy_vals_frozen = @intCast(self.lazy_state_vals.items.len);
    assert(self.scope_tmp.count() == 0);
}

/// "line L, col C to line L2, col C2 of module M" for a node.
pub fn loc_text(self: *const ModelEnv, n: NodeId, out: *std.ArrayList(u8)) Error!void {
    assert(self.root_module < self.store.modules.items.len);
    if (n == invalid or n >= self.store.locs.items.len) return;
    const l = self.store.loc_of(n);
    const m = if (l.module_name != invalid)
        self.strings.get(l.module_name)
    else
        self.mod_name(self.root_module);
    try out.print(
        self.gpa,
        "line {d}, col {d} to line {d}, col {d} of module {s}",
        .{ l.line_start, l.col_start, l.line_end, l.col_end, m },
    );
    assert(out.items.len > 0);
}
