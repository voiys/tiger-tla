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

// ---------------------------------------------------------------- host env canonicalization

const host_env_hops_max: u32 = 256;
const host_ast_walk_max: u32 = 8192;

pub const HostEnvBinding = struct {
    name: StrId,
    val: value.ValueId,
};

const FreeWorkItem = struct {
    node: NodeId,
    active: u256,
};

const FreeWalkCtx = struct {
    env: *const ModelEnv,
    gpa: std.mem.Allocator,
    cands: []const HostEnvBinding,
    used: u256 = 0,
    work: std.ArrayList(FreeWorkItem) = .empty,
    kids: std.ArrayList(NodeId) = .empty,

    fn bounds(cx: *const FreeWalkCtx, r: ast.RangeSlice) []const ast.Bound {
        assert(cx.cands.len <= host_env_hops_max);
        assert(@as(usize, r.start) + r.len <= cx.env.store.bounds.items.len);
        return AstStore.get_slice(ast.Bound, &cx.env.store.bounds, r);
    }
};

/// Walks frozen `.val` cells from `base_env` up to the scope root (or first non-`.val` cell),
/// appends to `out` (outer-to-inner) only cells whose `name` is free in `node` and not in
/// `shadowed`, and returns the canonical `base_env` (or `base_env` unchanged on walk bail).
pub fn canonicalize_host_env(
    self: *const ModelEnv,
    gpa: std.mem.Allocator,
    node: NodeId,
    base_env: u32,
    shadowed: []const StrId,
    out: *std.ArrayList(HostEnvBinding),
) std.mem.Allocator.Error!u32 {
    assert(self.frozen);
    assert(node < self.store.nodes.items.len);
    assert(base_env < self.cells_frozen);
    var cands: [host_env_hops_max]HostEnvBinding = undefined;
    var cand_len: u32 = 0;
    var cur: u32 = base_env;
    var hops: u32 = 0;
    while (hops < host_env_hops_max) : (hops += 1) {
        const cell = self.cells.items[cur];
        if (cell.kind != .val) break;
        if (std.mem.indexOfScalar(StrId, shadowed, cell.name) == null and
            mask_for_name(cands[0..cand_len], ~@as(u256, 0), cell.name) == 0)
        {
            assert(cell.a != value.none);
            cands[cand_len] = .{ .name = cell.name, .val = cell.a };
            cand_len += 1;
        }
        assert(cell.next < cur);
        cur = cell.next;
    }
    if (hops == host_env_hops_max and self.cells.items[cur].kind == .val) return base_env;
    if (cand_len == 0) return cur;
    const used = (try collect_free_host_mask(self, gpa, node, cands[0..cand_len])) orelse
        return base_env;
    var idx: u32 = cand_len;
    while (idx > 0) {
        idx -= 1;
        if ((used & (@as(u256, 1) << @intCast(idx))) != 0) try out.append(gpa, cands[idx]);
    }
    assert(cur <= base_env);
    return cur;
}

fn mask_for_name(cands: []const HostEnvBinding, active: u256, name: StrId) u256 {
    assert(cands.len <= host_env_hops_max);
    assert(name != invalid);
    for (cands, 0..) |b, i| {
        if (b.name == name) return active & (@as(u256, 1) << @intCast(i));
    }
    return 0;
}

fn mask_without_strs(
    cands: []const HostEnvBinding,
    active: u256,
    names: []const StrId,
) u256 {
    assert(cands.len <= host_env_hops_max);
    assert(active != 0);
    var res = active;
    for (names) |nm| res &= ~mask_for_name(cands, res, nm);
    return res;
}

fn mask_without_params(
    env: *const ModelEnv,
    cands: []const HostEnvBinding,
    active: u256,
    range: ast.RangeSlice,
) u256 {
    assert(cands.len <= host_env_hops_max);
    assert(active != 0);
    var res = active;
    for (AstStore.get_slice(ast.Param, &env.store.params, range)) |prm| {
        res &= ~mask_for_name(cands, res, prm.name);
    }
    return res;
}

fn mark_ref_name(cx: *FreeWalkCtx, active: u256, name: StrId, alias: StrId) void {
    assert(name != invalid);
    assert(active != 0);
    if (alias == invalid) {
        cx.used |= mask_for_name(cx.cands, active, name);
        return;
    }
    const text = cx.env.name_text(alias);
    const head = if (std.mem.indexOfScalar(u8, text, '!')) |i| text[0..i] else text;
    if (cx.env.strings.lookup(head)) |hid| {
        cx.used |= mask_for_name(cx.cands, active, hid);
    }
}

fn push_free_ast_kids(
    cx: *FreeWalkCtx,
    nid: NodeId,
    active: u256,
) std.mem.Allocator.Error!void {
    assert(nid < cx.env.store.nodes.items.len);
    assert(active != 0);
    cx.kids.clearRetainingCapacity();
    try ast_kids.push_children_list(cx.env.store, cx.gpa, &cx.kids, nid, .{});
    for (cx.kids.items) |k| try cx.work.append(cx.gpa, .{ .node = k, .active = active });
}

fn push_free_bounds(
    cx: *FreeWalkCtx,
    active: u256,
    bounds: []const ast.Bound,
    rec_name: StrId,
    body: NodeId,
) std.mem.Allocator.Error!void {
    assert(active != 0);
    assert(body != invalid);
    var inner = if (rec_name != invalid)
        active & ~mask_for_name(cx.cands, active, rec_name)
    else
        active;
    for (bounds) |b| {
        if (b.set_node != invalid) {
            try cx.work.append(cx.gpa, .{ .node = b.set_node, .active = active });
        }
        if (inner != 0) inner = mask_without_strs(cx.cands, inner, cx.env.str_ids(b.names));
    }
    if (inner != 0) try cx.work.append(cx.gpa, .{ .node = body, .active = inner });
}

fn push_free_inst_substs(
    cx: *FreeWalkCtx,
    active: u256,
    iid: InstId,
) std.mem.Allocator.Error!void {
    assert(iid < cx.env.store.insts.items.len);
    assert(active != 0);
    const in = cx.env.store.insts.items[iid];
    const i_act = mask_without_params(cx.env, cx.cands, active, in.params);
    if (i_act == 0) return;
    for (AstStore.get_slice(ast.Subst, &cx.env.store.substs, in.substs)) |sub| {
        if (sub.expr != invalid) try cx.work.append(cx.gpa, .{ .node = sub.expr, .active = i_act });
    }
}

fn push_free_let(
    cx: *FreeWalkCtx,
    active: u256,
    defs: ast.RangeSlice,
    insts: ast.RangeSlice,
    body: NodeId,
) std.mem.Allocator.Error!void {
    assert(active != 0);
    assert(body != invalid);
    const def_slice = AstStore.get_slice(DefId, &cx.env.store.def_ids, defs);
    const inst_slice = AstStore.get_slice(InstId, &cx.env.store.inst_ids, insts);
    var let_active = active;
    for (def_slice) |d| {
        let_active &= ~mask_for_name(cx.cands, let_active, cx.env.def_of(d).name);
    }
    for (inst_slice) |iid| {
        const in = cx.env.store.insts.items[iid];
        if (in.alias != invalid) let_active &= ~mask_for_name(cx.cands, let_active, in.alias);
    }
    if (let_active == 0) return;
    for (def_slice) |d| {
        const def = cx.env.def_of(d);
        const d_act = mask_without_params(cx.env, cx.cands, let_active, def.params);
        if (d_act == 0) continue;
        if (def.inst_id != invalid) {
            try push_free_inst_substs(cx, d_act, def.inst_id);
        } else if (def.body != invalid) {
            try cx.work.append(cx.gpa, .{ .node = def.body, .active = d_act });
        }
    }
    for (inst_slice) |iid| try push_free_inst_substs(cx, let_active, iid);
    try cx.work.append(cx.gpa, .{ .node = body, .active = let_active });
}

fn push_free_scoped(
    cx: *FreeWalkCtx,
    active: u256,
    names: ast.RangeSlice,
    body: NodeId,
) std.mem.Allocator.Error!void {
    assert(active != 0);
    assert(cx.cands.len <= host_env_hops_max);
    if (body == invalid) return;
    const inner = mask_without_strs(cx.cands, active, cx.env.str_ids(names));
    if (inner != 0) try cx.work.append(cx.gpa, .{ .node = body, .active = inner });
}

fn step_free_host_node(
    cx: *FreeWalkCtx,
    nid: NodeId,
    active: u256,
) std.mem.Allocator.Error!bool {
    assert(nid < cx.env.store.nodes.items.len);
    assert(active != 0);
    switch (cx.env.node(nid)) {
        .ident => |id| mark_ref_name(cx, active, id.name, id.module_alias),
        .apply => |ap| {
            mark_ref_name(cx, active, ap.op_name, ap.module_alias);
            try push_free_ast_kids(cx, nid, active);
        },
        .at_val => cx.used |= mask_for_name(cx.cands, active, et.at_name),
        .subexpr => return false,
        .quant => |q| try push_free_bounds(cx, active, cx.bounds(q.bounds), invalid, q.body),
        .set_map => |sm| try push_free_bounds(cx, active, cx.bounds(sm.bounds), invalid, sm.elem),
        .fcn_def => |fd| try push_free_bounds(
            cx,
            active,
            cx.bounds(fd.bounds),
            fd.rec_name,
            fd.body,
        ),
        .choose => |ch| try push_free_bounds(cx, active, &.{ch.bound}, invalid, ch.body),
        .set_filter => |sf| try push_free_bounds(cx, active, &.{sf.bound}, invalid, sf.pred),
        .lambda => |lam| {
            const inner = mask_without_params(cx.env, cx.cands, active, lam.params);
            if (inner != 0 and lam.body != invalid) {
                try cx.work.append(cx.gpa, .{ .node = lam.body, .active = inner });
            }
        },
        .temporal_quant => |tq| try push_free_scoped(cx, active, tq.names, tq.body),
        .label => |lb| try push_free_scoped(cx, active, lb.params, lb.body),
        .let_in => |lt| try push_free_let(cx, active, lt.defs, lt.insts, lt.body),
        else => try push_free_ast_kids(cx, nid, active),
    }
    return true;
}

fn collect_free_host_mask(
    self: *const ModelEnv,
    gpa: std.mem.Allocator,
    root: NodeId,
    cands: []const HostEnvBinding,
) std.mem.Allocator.Error!?u256 {
    assert(root < self.store.nodes.items.len);
    assert(cands.len > 0);
    assert(cands.len <= host_env_hops_max);
    const all_mask: u256 = if (cands.len == 256)
        ~@as(u256, 0)
    else
        (@as(u256, 1) << @intCast(cands.len)) - 1;
    var cx: FreeWalkCtx = .{ .env = self, .gpa = gpa, .cands = cands };
    defer cx.work.deinit(gpa);
    defer cx.kids.deinit(gpa);
    try cx.work.append(gpa, .{ .node = root, .active = all_mask });
    var steps: u32 = 0;
    while (cx.work.pop()) |item| {
        steps += 1;
        if (steps > host_ast_walk_max) return null;
        const rem = item.active & ~cx.used;
        if (rem == 0) continue;
        if (!try step_free_host_node(&cx, item.node, rem)) return null;
        if (cx.used == all_mask) break;
    }
    assert((cx.used & ~all_mask) == 0);
    return cx.used;
}
