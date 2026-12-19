//! CONSTANT setup, configuration overrides and the start of spec resolution.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const ast = @import("ast.zig");
const value = @import("value.zig");
const et = @import("eval_types.zig");
const eval_levels = @import("eval_levels.zig");
const ev_core = @import("eval.zig");
const m_resolve = @import("eval_resolve.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const SetupError = ev_core.SetupError;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const RangeSlice = ast.RangeSlice;
const invalid = intern.invalid_id;
const none = value.none;
const hops_max: u32 = et.hops_max;
const Override = et.Override;
const ModelEnv = ev_core.ModelEnv;
const builtin_index = eval_levels.builtin_index;
const Res = m_resolve.Res;

// ---------------------------------------------------------------- constants

pub fn setup_constants(self: *ModelEnv) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    var aliases: std.ArrayList(ast.CfgConst) = .empty;
    defer aliases.deinit(self.gpa);
    var ops: std.ArrayList(ast.CfgConst) = .empty;
    defer ops.deinit(self.gpa);
    for (self.cfg.constants.items) |c| {
        if (c.kind == .override_op) {
            if (try self.names_constant(c)) {
                try aliases.append(self.gpa, c);
            } else try ops.append(self.gpa, c);
        } else if (c.kind != .op_table) {
            try self.apply_cfg_constant(c);
        }
    }
    try self.apply_cfg_op_tables();
    for (ops.items) |c| try self.apply_cfg_constant(c);
    try self.apply_constant_aliases(aliases.items);
    try self.check_missing_constants();
    self.consts_ready = true;
    try self.eval_const_overrides();
    assert(self.consts_ready);
}

pub fn check_missing_constants(self: *ModelEnv) SetupError!void {
    assert(self.root_module < self.mod_syms.items.len);
    const table = &self.mod_syms.items[self.root_module];
    var it = table.iterator();
    while (it.next()) |entry| {
        if (entry.value_ptr.kind != .constant or entry.value_ptr.hidden) continue;
        if (self.const_vals.contains(entry.key_ptr.*)) continue;
        return self.config_fail(
            "The constant parameter {s} is not assigned a value by the configuration file.",
            .{self.name_text(entry.key_ptr.*)},
        );
    }
    assert(self.const_vals.count() <= table.count());
}

/// Groups `CONSTANT F(0) = 1 F(1) = 2` entries by `(module, name)` into `const_op_entries`.
pub fn apply_cfg_op_tables(self: *ModelEnv) SetupError!void {
    assert(self.const_op_entries.items.len == 0);
    const cs = self.cfg.constants.items;
    var visited = try self.gpa.alloc(bool, cs.len);
    defer self.gpa.free(visited);
    @memset(visited, false);
    for (cs, 0..) |c, i| {
        if (c.kind != .op_table or visited[i]) continue;
        const start: u32 = @intCast(self.const_op_entries.items.len);
        for (cs[i..], i..) |c2, j| {
            if (c2.kind != .op_table or visited[j]) continue;
            if (c2.name != c.name or c2.module_name != c.module_name) continue;
            visited[j] = true;
            const astart: u32 = @intCast(self.const_op_vals.items.len);
            const slice = self.cfg.const_items.items[c2.items.start..][0..c2.items.len];
            assert(slice.len >= 2);
            for (slice[0 .. slice.len - 1]) |arg_item| {
                try self.const_op_vals.append(self.gpa, try self.cfg_item_val(arg_item));
            }
            const rhs = try self.cfg_item_val(slice[slice.len - 1]);
            try self.const_op_entries.append(self.gpa, .{
                .args_start = astart,
                .arity = @intCast(slice.len - 1),
                .val = rhs,
            });
        }
        const len: u32 = @as(u32, @intCast(self.const_op_entries.items.len)) - start;
        try self.apply_cfg_constant_as(c, .{ .table_start = start, .table_len = len });
    }
}

pub fn cfg_item_val(self: *ModelEnv, item: ast.CfgConstVal) SetupError!ValueId {
    assert(self.pool.consistent());
    const v = switch (item) {
        .int_val => |x| try self.pool.mk_int(x),
        .bool_val => |x| self.pool.mk_bool(x),
        .str_val => |x| try self.pool.mk_str(x),
        .model_val => |x| try self.pool.mk_model(x),
        .set_vals => |r| try self.cfg_set(r),
    };
    const kept = try self.pool.promote(v);
    assert(!ValuePool.is_scratch(kept));
    return kept;
}

/// Validates and eagerly caches 0-arity `CONSTANT C <- Def` overrides (K3).
pub fn eval_const_overrides(self: *ModelEnv) SetupError!void {
    assert(self.consts_ready);
    self.ctx.in_const_setup = true;
    defer self.ctx.in_const_setup = false;
    var it = self.const_vals.iterator();
    while (it.next()) |entry| {
        const ov = entry.value_ptr.*;
        if (ov.def == invalid or ov.val != none) continue;
        if (self.def_params(ov.def).len != 0) continue;
        const env = self.over_env(ov);
        const lvl = try self.def_level_in(ov.def, env);
        if (lvl > 0) return self.config_fail(
            "The configuration file substitutes constant {s} with non-constant {s}.",
            .{ self.name_text(entry.key_ptr.*), self.name_text(self.def_of(ov.def).name) },
        );
        const body = self.def_of(ov.def).body;
        if (body == invalid) continue;
        const sc = self.over_scope(ov);
        const key = (@as(u64, ov.def) << 32) | sc;
        if (self.def_cache.contains(key)) continue;
        const v = self.eval(body, env) catch |err| switch (err) {
            error.EvalFailed => {
                self.abort();
                return error.ConfigFailed;
            },
            else => |e| return e,
        };
        if (!self.def_impure.items[ov.def]) {
            const kept = self.pool.promote(v) catch |err| switch (err) {
                error.EvalFailed => continue,
                else => |e| return e,
            };
            try self.def_cache.put(self.gpa, key, kept);
        }
    }
    assert(self.frames.items.len == 0);
}

/// Whether `c` is `C <- D` with D a CONSTANT of the root module (not an operator).
pub fn names_constant(self: *ModelEnv, c: ast.CfgConst) SetupError!bool {
    assert(self.cells.items.len >= self.cells_frozen);
    if (c.kind != .override_op) return false;
    assert(c.override_name != invalid);
    const r0: Res = .{ .kind = .missing, .name = c.override_name };
    const r = try self.scope_res(r0, self.root_scope);
    return r.kind == .sym and r.sym.kind == .constant;
}

/// `C <- D` with D a CONSTANT: C takes the value the configuration gives D (TLC substitutes
/// the constant's value), resolved after every plain assignment, in rounds for chains.
pub fn apply_constant_aliases(self: *ModelEnv, aliases: []ast.CfgConst) SetupError!void {
    assert(aliases.len <= self.cfg.constants.items.len);
    var left = aliases.len;
    var done = try self.gpa.alloc(bool, aliases.len);
    defer self.gpa.free(done);
    @memset(done, false);
    var round: usize = 0;
    while (left > 0) : (round += 1) {
        assert(round <= aliases.len);
        var progress = false;
        for (aliases, 0..) |c, k| {
            if (done[k]) continue;
            const ov = self.const_vals.get(c.override_name) orelse continue;
            try self.apply_cfg_constant_as(c, ov);
            done[k] = true;
            left -= 1;
            progress = true;
        }
        if (!progress) {
            const stuck = for (aliases, 0..) |c, k| {
                if (!done[k]) break c;
            } else unreachable;
            return self.config_fail(
                "The configuration substitutes for {s} with the constant {s}, which it " ++
                    "gives no value.",
                .{ self.name_text(stuck.name), self.name_text(stuck.override_name) },
            );
        }
    }
    assert(left == 0);
}

pub fn apply_cfg_constant(self: *ModelEnv, c: ast.CfgConst) SetupError!void {
    assert(c.name != invalid);
    assert(c.kind != .override_op or c.override_name != invalid);
    return self.apply_cfg_constant_as(c, null);
}

/// Applies one configuration constant; `given` is the override to use instead of the one
/// the entry itself describes.
pub fn apply_cfg_constant_as(self: *ModelEnv, c: ast.CfgConst, given: ?Override) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(given == null or c.kind == .override_op or c.kind == .op_table);
    const sym = try self.resolve_cfg_target(c) orelse return;
    var ov: Override = if (given) |g|
        g
    else if (c.kind == .override_op)
        try self.cfg_override_target(c)
    else
        .{ .val = try self.cfg_value(c) };
    if (sym.kind == .def) {
        if (c.kind == .override_op and c.module_name == invalid) {
            if (sym.scope != invalid and self.store.insts.items[sym.scope].substs.len > 0) {
                ov.root_only = true;
            } else {
                ov.skip_qualified = true;
            }
        }
        if (c.kind != .override_op and c.kind != .op_table and ov.val != none) {
            ov.from_def = true;
        }
    }
    switch (sym.kind) {
        .constant => try self.const_vals.put(self.gpa, c.name, ov),
        .def => try self.def_over.put(self.gpa, sym.id, ov),
        .builtin => {
            try self.builtin_over.put(self.gpa, sym.id, ov);
            self.note_shadowed(self.root_module, c.name);
        },
        .variable => return self.config_fail(
            "The configuration assigns a value to the variable {s}.",
            .{self.name_text(c.name)},
        ),
        .inst => return self.config_fail(
            "The configuration assigns a value to the instance {s}.",
            .{self.name_text(c.name)},
        ),
    }
    assert(ov.val != none or ov.def != invalid or ov.builtin != invalid or ov.table_len > 0);
}

/// The definition (or overridden value/builtin) that `c.name <- c.override_name` substitutes.
pub fn cfg_override_target(self: *ModelEnv, c: ast.CfgConst) SetupError!Override {
    assert(c.kind == .override_op);
    assert(c.override_name != invalid);
    const r0: Res = .{ .kind = .missing, .name = c.override_name };
    const r = try self.scope_res(r0, self.root_scope);
    if (r.kind == .missing) {
        const bi = self.builtin_names.get(c.override_name) orelse
            builtin_index(self.name_text(c.override_name));
        if (bi) |b| return .{ .builtin = b };
        return self.config_fail(
            "The configuration file substitutes for {s} with the undefined identifier {s}.",
            .{ self.name_text(c.name), self.name_text(c.override_name) },
        );
    }
    if (r.kind == .builtin) return .{ .builtin = r.builtin };
    if (r.kind != .sym or r.sym.kind != .def or self.def_of(r.sym.id).inst_id != invalid) {
        return self.config_fail(
            "The substitution for {s} is not an operator.",
            .{self.name_text(c.name)},
        );
    }
    if (self.def_over.get(r.sym.id)) |ov| return ov;
    return .{ .def = r.sym.id, .scope = r.scope };
}

/// The permanent value of a configuration constant (nested sets built bottom-up).
pub fn cfg_value(self: *ModelEnv, c: ast.CfgConst) SetupError!ValueId {
    assert(self.cells.items.len >= self.cells_frozen);
    const p = &self.pool;
    const v = switch (c.kind) {
        .int_val => try p.mk_int(c.int_val),
        .bool_val => p.mk_bool(c.bool_val),
        .str_val => try p.mk_str(c.str_val),
        .model_val => try p.mk_model(c.str_val),
        .set_vals, .model_set_typed => try self.cfg_set(c.items),
        .override_op, .op_table => unreachable,
    };
    const kept = try p.promote(v);
    assert(!ValuePool.is_scratch(kept));
    return kept;
}

pub fn cfg_set(self: *ModelEnv, outer: RangeSlice) SetupError!ValueId {
    assert(@as(u64, outer.start) + outer.len <= std.math.maxInt(u32));
    const items = &self.cfg.const_items;
    var stack: std.ArrayList(u32) = .empty;
    defer stack.deinit(self.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(self.gpa);
    try stack.appendSlice(self.gpa, &.{ outer.start, outer.len, 0, @intCast(vals.items.len) });
    var guard: u32 = 0;
    while (stack.items.len > 0) : (guard += 1) {
        if (guard > 1 << 24) return self.config_fail(
            "The configuration value is too large.",
            .{},
        );
        const len = stack.items.len;
        const start = stack.items[len - 4];
        const count = stack.items[len - 3];
        const k = stack.items[len - 2];
        const vbase = stack.items[len - 1];
        if (k == count) {
            const set = try self.pool.mk_set(vals.items[vbase..]);
            vals.shrinkRetainingCapacity(vbase);
            try vals.append(self.gpa, set);
            stack.shrinkRetainingCapacity(len - 4);
            continue;
        }
        stack.items[len - 2] = k + 1;
        const item = items.items[start + k];
        switch (item) {
            .int_val => |x| try vals.append(self.gpa, try self.pool.mk_int(x)),
            .bool_val => |x| try vals.append(self.gpa, self.pool.mk_bool(x)),
            .str_val => |x| try vals.append(self.gpa, try self.pool.mk_str(x)),
            .model_val => |x| try vals.append(self.gpa, try self.pool.mk_model(x)),
            .set_vals => |r| try stack.appendSlice(
                self.gpa,
                &.{ r.start, r.len, 0, @intCast(vals.items.len) },
            ),
        }
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

// ---------------------------------------------------------------- spec

const RootDef = struct { def: DefId, env: u32 };

/// The definition the configuration names, honoring cfg `<-` overrides with cycle checks.
pub fn root_def(self: *ModelEnv, name: StrId, what: []const u8) SetupError!RootDef {
    assert(name != invalid);
    assert(self.root_scope != invalid);
    const r = try self.scope_res(.{ .kind = .missing, .name = name }, self.root_scope);
    if (r.kind == .missing) {
        return self.config_fail(
            "The {s} {s} specified in the configuration file\nis not defined in t" ++
                "he specification.",
            .{ what, self.name_text(name) },
        );
    }
    if (r.kind != .sym or r.sym.kind != .def or self.def_of(r.sym.id).inst_id != invalid) {
        return self.config_fail(
            "The {s} {s} specified in the configuration file\nis not a defined operator.",
            .{ what, self.name_text(name) },
        );
    }
    var d = r.sym.id;
    var sc = r.scope;
    var hops: u32 = 0;
    while (self.def_over.get(d)) |ov| : (hops += 1) {
        if (hops >= hops_max) return self.config_fail(
            "Circular configuration override for {s}.",
            .{self.name_text(name)},
        );
        if (ov.def == invalid) return self.config_fail(
            "The {s} {s} specified in the configuration file\nwas overridden by a value.",
            .{ what, self.name_text(name) },
        );
        d = ov.def;
        sc = self.over_scope(ov);
    }
    return .{ .def = d, .env = self.scopes.items[sc].root };
}

pub fn require_nullary_root_def(
    self: *ModelEnv,
    name: StrId,
    what: []const u8,
) SetupError!RootDef {
    assert(name != invalid);
    assert(what.len > 0);
    const d = try self.root_def(name, what);
    if (self.def_params(d.def).len > 0) return self.config_fail(
        "The {s} {s} cannot take arguments.",
        .{ what, self.name_text(name) },
    );
    return d;
}

pub fn setup_spec(self: *ModelEnv) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    const cfg = self.cfg;
    if (cfg.check_deadlock) |cd| self.check_deadlock = cd;
    if (cfg.spec_name != invalid) {
        const d = try self.require_nullary_root_def(cfg.spec_name, "specification");
        try self.process_spec(self.def_of(d.def).body, d.env, cfg.spec_name);
    } else {
        if (cfg.init_name != invalid) {
            const d = try self.require_nullary_root_def(cfg.init_name, "initial predicate");
            try self.init_preds.append(
                self.gpa,
                .{ .name = cfg.init_name, .node = self.def_of(d.def).body, .env = d.env },
            );
        }
        if (cfg.next_name != invalid) {
            const d = try self.require_nullary_root_def(cfg.next_name, "next-state relation");
            try self.split_next(self.def_of(d.def).body, d.env, cfg.next_name);
        }
    }
    const wants_init = cfg.init_name != invalid or
        (cfg.spec_name != invalid and !self.has_next);
    if (self.init_preds.items.len == 0 and wants_init) {
        return self.config_fail("The specification has no initial predicate.", .{});
    }
    assert(self.root_scope != invalid);
}

/// Splits a SPECIFICATION formula into initial predicates, the next-state relation and
/// fairness conditions (an explicit worklist: definitions are expanded in place).
pub fn process_spec(self: *ModelEnv, root: NodeId, env0: u32, name0: StrId) SetupError!void {
    assert(root != invalid);
    var work: std.ArrayList(u32) = .empty;
    defer work.deinit(self.gpa);
    try work.appendSlice(self.gpa, &.{ root, env0, name0 });
    var next_seen = false;
    var guard: u32 = 0;
    while (work.items.len > 0) : (guard += 1) {
        if (guard > 1 << 20) return self.config_fail(
            "The specification is too deeply nested.",
            .{},
        );
        const name = work.pop().?;
        const env = work.pop().?;
        const n = work.pop().?;
        const e = self.node(n);
        if (e == .let_in) {
            const l = e.let_in;
            try work.appendSlice(
                self.gpa,
                &.{ l.body, try self.bind_let(l.defs, l.insts, env), name },
            );
            continue;
        }
        if (e == .label) {
            try work.appendSlice(self.gpa, &.{ e.label.body, env, name });
            continue;
        }
        if (e == .subexpr) {
            const sub = try self.resolve_subexpr(n, env);
            try work.appendSlice(self.gpa, &.{ sub.node, sub.env, name });
            continue;
        }
        if (e == .ident or e == .apply) {
            if (try self.expand_goal(n, env)) |exp| {
                const lvl = try self.level_of(exp.node, exp.env);
                if (lvl <= 1) {
                    try self.spec_const_or_init(exp.node, exp.env, exp.name, lvl);
                } else try work.appendSlice(self.gpa, &.{ exp.node, exp.env, exp.name });
                continue;
            }
            try self.spec_conjunct(n, env, name, &next_seen);
            continue;
        }
        if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
            const args = self.node_ids(e.op.args);
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try work.appendSlice(self.gpa, &.{ args[k], env, name });
            }
            continue;
        }
        try self.spec_conjunct(n, env, name, &next_seen);
    }
    assert(work.items.len == 0);
}

pub fn spec_const_or_init(
    self: *ModelEnv,
    n: NodeId,
    env: u32,
    name: StrId,
    lvl: u8,
) SetupError!void {
    assert(n != invalid);
    assert(lvl <= 1);
    if (lvl == 0) {
        const v = self.eval(n, env) catch |err| switch (err) {
            error.EvalFailed => {
                self.abort();
                return error.ConfigFailed;
            },
            else => |e| return e,
        };
        if (self.pool.tag(v) != .bool_v) return self.config_fail(
            "A constant conjunct of the specification is not a boolean.",
            .{},
        );
        if (!self.pool.bool_of(v)) return self.config_fail(
            "The specification is trivially false.",
            .{},
        );
        return;
    }
    try self.init_preds.append(self.gpa, .{ .name = name, .node = n, .env = env });
}
