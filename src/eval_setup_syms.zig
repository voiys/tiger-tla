//! Symbol tables, redefinition checks and the static level pass of model setup.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ast_kids = @import("ast_kids.zig");
const community = @import("community.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const eval_levels = @import("eval_levels.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const Error = value.Error;
const SetupError = ev_core.SetupError;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const level_rounds_max: u32 = et.level_rounds_max;
const setup_scopes_max: u32 = et.setup_scopes_max;
const Sym = et.Sym;
const ModelEnv = ev_core.ModelEnv;
const LevelInfo = eval_levels.LevelInfo;
const LvlBind = eval_levels.LvlBind;
const builtin_index = eval_levels.builtin_index;

/// The symbol table of a module: its own declarations and definitions, the non-LOCAL ones of
/// every module it extends (transitively), and the definitions its unnamed instances import;
/// standard-module operators are left to the builtins.
pub fn build_syms(self: *ModelEnv, mid: ModuleId) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(!self.mod_ready.items[mid]);
    var work: std.ArrayList(ModuleId) = .empty;
    defer work.deinit(self.gpa);
    var stds: std.ArrayList(StrId) = .empty;
    defer stds.deinit(self.gpa);
    try self.ext_closure(mid, &work, &stds);
    var std_mask: u32 = 0;
    for (stds.items) |sm| std_mask |= stdlib.std_module_mask(self.strings.get(sm));
    const parent = self.store.modules.items[mid].parent_module;
    if (parent != invalid and self.mod_ready.items[parent]) {
        std_mask |= self.mod_std_mask.items[parent];
        self.mod_shadowed_ops.items[mid] |= self.mod_shadowed_ops.items[parent];
    }
    self.mod_std_mask.items[mid] = std_mask;
    for (work.items, 0..) |m, k| try self.add_own_syms(mid, m, k == 0);
    for (work.items, 0..) |m, k| try self.add_inst_imports(mid, m, k == 0);
    try self.check_redefinitions(mid, work.items[1..], stds.items);
    self.mod_ready.items[mid] = true;
    assert(work.items.len >= 1);
}

/// SANY's "Multiply-defined symbol": a module may not define an operator that a module it
/// EXTENDS (`extended`, user modules, or `stds`, standard modules) already exports.
pub fn check_redefinitions(
    self: *ModelEnv,
    mid: ModuleId,
    extended: []const ModuleId,
    stds: []const StrId,
) SetupError!void {
    assert(mid < self.store.modules.items.len);
    assert(std.mem.indexOfScalar(ModuleId, extended, mid) == null);
    if (stdlib.is_community_module(self.mod_name(mid))) return;
    const own_defs = self.store.modules.items[mid].defs;
    for (AstStore.get_slice(DefId, &self.store.def_ids, own_defs)) |d| {
        const name = self.def_of(d).name;
        const text = self.strings.get(name);
        for (stds) |sm| {
            const mtext = self.strings.get(sm);
            if (stdlib.std_module_exports(mtext, text)) return self.redefined(d, mtext);
        }
        for (extended) |m| {
            if (stdlib.is_community_module(self.mod_name(m))) continue;
            if (self.exports_def(m, name)) return self.redefined(d, self.mod_name(m));
        }
    }
}

/// Whether module `m` itself has a non-LOCAL definition named `name`.
pub fn exports_def(self: *const ModelEnv, m: ModuleId, name: StrId) bool {
    assert(m < self.store.modules.items.len);
    assert(name != invalid);
    const defs = self.store.modules.items[m].defs;
    for (AstStore.get_slice(DefId, &self.store.def_ids, defs)) |d| {
        const def = self.def_of(d);
        if (def.name == name and !def.is_local) return true;
    }
    return false;
}

pub fn redefined(self: *ModelEnv, d: DefId, other: []const u8) SetupError {
    assert(d < self.store.defs.items.len);
    assert(other.len > 0);
    const def = self.def_of(d);
    const l = def.loc;
    const m = if (l.module_name != invalid) self.strings.get(l.module_name) else "?";
    const e = self.pool.fail(
        "Semantic errors:\n\n*** Errors: 1\n\nline {d}, col {d} to line {d}, col {d} of " ++
            "module {s}\n\nMultiply-defined symbol '{s}': this definition or declaration " ++
            "conflicts \nwith the one in module {s}.\n",
        .{
            l.line_start, l.col_start,              l.line_end, l.col_end,
            m,            self.name_text(def.name), other,
        },
    );
    if (e == error.OutOfMemory) return error.OutOfMemory;
    return error.ParseFailed;
}

pub fn note_std(self: *ModelEnv, name: StrId) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(name != invalid);
    for (self.std_used.items) |x| {
        if (x == name) return;
    }
    try self.std_used.append(self.gpa, name);
}

pub fn put_new(self: *ModelEnv, into: ModuleId, name: StrId, sym: Sym) SetupError!void {
    assert(into < self.mod_syms.items.len);
    assert(name != invalid);
    const gop = try self.mod_syms.items[into].getOrPut(self.gpa, name);
    if (!gop.found_existing or (gop.value_ptr.hidden and !sym.hidden)) gop.value_ptr.* = sym;
}

pub fn add_own_syms(self: *ModelEnv, into: ModuleId, m: ModuleId, own: bool) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(own == (into == m));
    const mod = self.store.modules.items[m];
    const mname = self.mod_name(m);
    const community_mod = stdlib.is_community_module(mname);
    const std_mod = stdlib.is_std_module(mname);
    const check_dup = own and !std_mod and !community_mod;
    for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |d| {
        const def = self.def_of(d);
        const hidden = def.is_local and !own;
        var sym: Sym = .{ .kind = .def, .id = d, .local = def.is_local, .hidden = hidden };
        if (community_mod) {
            if (community.native(mname, self.strings.get(def.name))) |id| {
                const bi = stdlib.index_of(id);
                sym = .{ .kind = .builtin, .id = bi, .local = def.is_local, .hidden = hidden };
            }
        } else if (std_mod and stdlib.std_module_exports(mname, self.strings.get(def.name))) {
            if (builtin_index(self.strings.get(def.name))) |bi| {
                sym = .{ .kind = .builtin, .id = bi, .local = def.is_local, .hidden = hidden };
            }
        }
        if (check_dup and !def.is_statement) {
            try self.check_dup_sym(into, def.name, sym.kind, @intCast(self.def_params(d).len));
        }
        try self.put_new(into, def.name, sym);
        if (!hidden and sym.kind == .def) self.note_shadowed(into, def.name);
        if (own) {
            for (self.def_params(d)) |prm| self.note_shadowed(into, prm.name);
        }
    }
    const vpos = AstStore.get_slice(u64, &self.store.var_pos, mod.var_pos);
    for (self.str_ids(mod.variables), 0..) |v, vi| {
        if (check_dup) try self.check_dup_sym(into, v, .variable, 0);
        const decl_pos: u64 = if (own and vi < vpos.len) vpos[vi] else 0;
        try self.put_new(into, v, .{ .kind = .variable, .id = v, .decl_pos = decl_pos });
    }
    for (AstStore.get_slice(ast.Param, &self.store.params, mod.constants)) |c| {
        if (check_dup) try self.check_dup_sym(into, c.name, .constant, c.arity);
        try self.put_new(into, c.name, .{ .kind = .constant, .id = c.name, .arity = c.arity });
        self.note_shadowed(into, c.name);
    }
    for (AstStore.get_slice(InstId, &self.store.inst_ids, mod.insts)) |i| {
        const in = self.store.insts.items[i];
        if (in.alias == invalid) continue;
        try self.put_new(into, in.alias, .{
            .kind = .inst,
            .id = i,
            .local = in.is_local,
            .hidden = in.is_local and !own,
        });
    }
    assert(self.mod_syms.items[into].count() <= self.strings.count());
}

/// The definitions that the unnamed instances of module `m` bring into the table of `into`
/// (`own`: `m` is `into`; otherwise `into` extends `m`, and LOCAL instances are hidden).
pub fn add_inst_imports(self: *ModelEnv, into: ModuleId, m: ModuleId, own: bool) SetupError!void {
    assert(own == (into == m));
    assert(into < self.mod_syms.items.len);
    const insts = self.store.modules.items[m].insts;
    for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
        const in = self.store.insts.items[i];
        if (in.alias != invalid) continue;
        const hidden = in.is_local and !own;
        const t = try self.inst_target(i) orelse {
            if (!hidden) {
                const sm = self.strings.get(in.module_name);
                self.mod_std_mask.items[into] |= stdlib.std_module_mask(sm);
            }
            continue;
        };
        assert(self.mod_ready.items[t]);
        assert(t != into);
        if (!hidden) self.mod_std_mask.items[into] |= self.mod_std_mask.items[t];
        var it = self.mod_syms.items[t].iterator();
        while (it.next()) |e| {
            const s = e.value_ptr.*;
            if (s.local or s.kind == .variable or s.kind == .constant) continue;
            var imp: Sym = .{
                .kind = s.kind,
                .id = s.id,
                .scope = i,
                .local = in.is_local,
                .hidden = hidden,
            };
            if (s.kind == .builtin) imp.scope = invalid;
            try self.put_new(into, e.key_ptr.*, imp);
            if (!hidden and imp.kind == .def) self.note_shadowed(into, e.key_ptr.*);
        }
    }
}

/// Key of the scope cache: an instance scope (`inst`, substitution env) or an extension
/// scope (`ext`: module, base scope).
pub fn scope_key(ext: bool, a: u32, b: u32) u64 {
    assert(a < 1 << 31);
    assert(b != invalid);
    return (@as(u64, @intFromBool(ext)) << 63) | (@as(u64, a) << 32) | b;
}

pub fn scope_find(self: *const ModelEnv, key: u64) ?u32 {
    assert(self.scopes.items.len >= self.scopes_frozen);
    const s = self.scope_cache.get(key) orelse self.scope_tmp.get(key) orelse return null;
    assert(s < self.scopes.items.len);
    return s;
}

pub fn scope_keep(self: *ModelEnv, key: u64, sid: u32) Error!void {
    assert(sid < self.scopes.items.len);
    assert(self.scope_find(key) == null);
    if (self.frozen and sid >= self.scopes_frozen) {
        try self.scope_tmp.put(self.gpa, key, sid);
    } else try self.scope_cache.put(self.gpa, key, sid);
}

/// Builds (ahead of evaluation, so that they persist and cache) the scopes of the instances
/// and LOCAL-hiding extended modules reachable from the root scope.
pub fn setup_inst_scopes(self: *ModelEnv) SetupError!void {
    assert(self.root_scope != invalid);
    assert(self.scopes.items.len == self.root_scope + 1);
    var k: u32 = self.root_scope;
    while (k < self.scopes.items.len) : (k += 1) {
        if (self.scopes.items.len > setup_scopes_max) return self.config_fail(
            "The specification instances too many modules.",
            .{},
        );
        try self.open_scope(k);
    }
    assert(k == self.scopes.items.len);
}

pub fn open_scope(self: *ModelEnv, sc: u32) SetupError!void {
    assert(sc < self.scopes.items.len);
    const m = self.scopes.items[sc].module;
    assert(self.mod_ready.items[m]);
    var it = self.mod_syms.items[m].iterator();
    while (it.next()) |e| {
        const s = e.value_ptr.*;
        if (s.scope != invalid) {
            _ = try self.import_scope(s.scope, sc);
            continue;
        }
        const inst = self.sym_inst(s) orelse {
            if (s.kind == .def) _ = try self.home_scope(self.def_module.items[s.id], sc);
            continue;
        };
        if (self.store.insts.items[inst].params.len > 0) continue;
        if (try self.inst_target(inst) == null) continue;
        const owner = try self.home_scope(self.inst_module.items[inst], sc);
        _ = try self.inst_scope(inst, self.scopes.items[owner].root);
    }
}

/// The instance a symbol names (a named instance), or null.
pub fn sym_inst(self: *const ModelEnv, s: Sym) ?InstId {
    assert(s.id != invalid);
    assert(s.kind != .def or s.id < self.store.defs.items.len);
    return switch (s.kind) {
        .def => if (self.def_of(s.id).inst_id != invalid) self.def_of(s.id).inst_id else null,
        .inst => s.id,
        else => null,
    };
}

/// The scope to evaluate the definitions of module `m` in, reached from scope `sc`: the base
/// of `sc`, or (when `m` has LOCAL members that the base's module cannot see) a scope of `m`
/// that shares the base's instance and substitutions.
pub fn home_scope(self: *ModelEnv, m: ModuleId, sc: u32) Error!u32 {
    assert(m < self.store.modules.items.len);
    const base = self.scopes.items[sc].base;
    const b = self.scopes.items[base];
    assert(b.base == base);
    if (b.module == m or !self.mod_local.items[m]) return base;
    const key = scope_key(true, m, base);
    if (self.scope_find(key)) |s| return s;
    const sid = try self.new_scope(m, b.inst, b.subst_env);
    self.scopes.items[sid].base = base;
    try self.scope_keep(key, sid);
    return sid;
}

/// The scope of `INSTANCE M WITH ...` whose substitutions are evaluated in `env`.
pub fn inst_scope(self: *ModelEnv, inst: InstId, env: u32) Error!u32 {
    assert(inst < self.store.insts.items.len);
    assert(env < self.cells.items.len);
    const key = scope_key(false, inst, env);
    if (self.scope_find(key)) |s| return s;
    const in = self.store.insts.items[inst];
    const m = self.module_by_name(in.module_name) orelse {
        return self.fail(
            "Cannot find source file for module {s}.",
            .{self.name_text(in.module_name)},
        );
    };
    const sid = try self.new_scope(m, inst, env);
    try self.scope_keep(key, sid);
    assert(self.scopes.items[sid].inst == inst);
    return sid;
}

/// The scope of the top-level unnamed instance `inst`, seen from scope `sc` (whose module
/// or one it extends declares it).
pub fn import_scope(self: *ModelEnv, inst: InstId, sc: u32) Error!u32 {
    assert(inst < self.inst_module.items.len);
    const owner_mod = self.inst_module.items[inst];
    assert(owner_mod != invalid);
    const owner = try self.home_scope(owner_mod, sc);
    return self.inst_scope(inst, self.scopes.items[owner].root);
}

// ---------------------------------------------------------------- static levels

/// Every node directly inside `n` (for the static walks).
pub fn node_children(self: *const ModelEnv, n: NodeId, out: *std.ArrayList(NodeId)) Error!void {
    assert(n != invalid);
    const opts: ast_kids.VisitOpts = .{ .include_let_insts = false };
    try ast_kids.push_children_list(self.store, self.gpa, out, n, opts);
    assert(out.items.len <= self.store.nodes.items.len * 4 + 16);
}

pub fn lvl_push_bind(
    self: *ModelEnv,
    binds: *std.ArrayList(LvlBind),
    b: LvlBind,
) Error!u32 {
    assert(binds.items.len < invalid - 8);
    assert(b.name != invalid);
    return eval_levels.lvl_push_bind(self, binds, b);
}

pub fn eval_level(
    self: *ModelEnv,
    root: NodeId,
    env0: u32,
    mod0: ModuleId,
    init_params: []const ast.Param,
) Error!LevelInfo {
    assert(root != invalid);
    assert(mod0 < self.mod_syms.items.len);
    return eval_levels.eval_level(self, root, env0, mod0, init_params);
}

pub fn eval_level_opts(
    self: *ModelEnv,
    root: NodeId,
    env0: u32,
    mod0: ModuleId,
    init_params: []const ast.Param,
    tlc_bound: bool,
) Error!LevelInfo {
    assert(root != invalid);
    assert(mod0 < self.mod_syms.items.len);
    return eval_levels.eval_level_opts(self, root, env0, mod0, init_params, tlc_bound);
}

pub fn loc_pos(loc: ast.SrcLoc) u64 {
    assert(loc.line_end == 0 or loc.line_end >= loc.line_start);
    assert(loc.line_start <= std.math.maxInt(u32));
    return (@as(u64, loc.line_start) << 32) | loc.col_start;
}

/// The module that the (possibly chained, `A!B`) instance alias names from module `m`, or
/// null when it does not name a user module.
pub fn alias_module(self: *const ModelEnv, alias: StrId, m: ModuleId) ?ModuleId {
    assert(alias != invalid);
    assert(m < self.mod_syms.items.len);
    var mod = m;
    var it = std.mem.splitScalar(u8, self.name_text(alias), '!');
    while (it.next()) |part| {
        const pid = self.strings.lookup(part) orelse return null;
        const s = self.lookup_sym_with_parent(mod, pid) orelse return null;
        const inst = self.sym_inst(s) orelse return null;
        mod = self.mod_by_name.get(self.store.insts.items[inst].module_name) orelse return null;
    }
    return mod;
}

/// Levels of all definitions in reachable modules, iterated to a fixed point.
pub fn setup_levels(self: *ModelEnv) SetupError!void {
    assert(self.cells.items.len >= self.cells_frozen);
    const n = self.store.defs.items.len;
    try self.def_level.resize(self.gpa, n);
    @memset(self.def_level.items, 0);
    try self.def_impure.resize(self.gpa, n);
    @memset(self.def_impure.items, false);
    var round: u32 = 0;
    var changed = true;
    while (changed and round < level_rounds_max) : (round += 1) {
        changed = false;
        var d: u32 = 0;
        while (d < n) : (d += 1) {
            const m = self.def_module.items[d];
            const body = self.def_of(d).body;
            if (m == invalid or !self.mod_reachable.items[m] or body == invalid) continue;
            const li = try self.eval_level(body, invalid, m, self.def_params(d));
            if (li.level > self.def_level.items[d]) {
                self.def_level.items[d] = li.level;
                changed = true;
            }
            if (li.impure and !self.def_impure.items[d]) {
                self.def_impure.items[d] = true;
                changed = true;
            }
        }
    }
    assert(round <= level_rounds_max);
}

/// Level of `n` evaluated in `env` (used by setup and temporal lowering).
pub fn node_level_in_env(self: *ModelEnv, n: NodeId, env: u32) Error!u8 {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    return self.level_of(n, env);
}

pub fn level_of(self: *ModelEnv, n: NodeId, env: u32) Error!u8 {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    const mod = self.scopes.items[self.scope_of(env)].module;
    const info = try self.eval_level(n, env, mod, &.{});
    assert(info.level <= 3);
    return info.level;
}

/// The level of definition `d` whose body is evaluated in `env` (a definition inside an
/// instance can take the level of its substitutions).
pub fn def_level_in(self: *ModelEnv, d: DefId, env: u32) Error!u8 {
    assert(d < self.def_level.items.len);
    assert(env < self.cells.items.len);
    const body = self.def_of(d).body;
    if (body == invalid) return self.def_level.items[d];
    if (self.def_module.items[d] != invalid and !self.in_instance(self.scope_of(env))) {
        return self.def_level.items[d];
    }
    return @max(self.def_level.items[d], try self.level_of(body, env));
}
