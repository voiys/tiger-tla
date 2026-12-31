//! Read-only name, INSTANCE/WITH, .cfg override, and subexpression resolution for `core_desugar`.
//!
//! Takes `*const eval.ModelEnv` and NEVER writes to `env.cells`, `env.scopes`, `env.pool`,
//! `env.lazy_fns`, or `env.node_cache`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const eval_levels = @import("eval_levels.zig");
const eval_setup = @import("eval_setup.zig");
const eval_types = @import("eval_types.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

pub const StrId = intern.StrId;
pub const NodeId = ast.NodeId;
pub const DefId = ast.DefId;
pub const InstId = ast.InstId;
pub const ModuleId = ast.ModuleId;
pub const ValueId = value.ValueId;
pub const AstStore = ast.AstStore;
pub const invalid: u32 = intern.invalid_id;
pub const local_bit: u32 = 1 << 31;
const hops_max: u32 = eval_types.hops_max;
const at_name: StrId = eval_types.at_name;

pub const ResError = error{ OutOfMemory, Unsupported, Unresolved, Cycle };

pub const LexKind = enum(u8) {
    root,
    sym_val,
    thunk,
    op_def,
    lifted_rec,
    op_lambda,
    op_builtin,
    op_subexpr,
    inst_def,
    inst_open,
    at_val,
};

pub const LexCell = struct {
    kind: LexKind,
    name: StrId,
    next: u32,
    scope: u32,
    a: u32 = 0,
    b: u32 = 0,
};

pub const ScopeView = struct {
    module: ModuleId,
    inst: InstId,
    subst_env: u32,
    root: u32,
    base: u32,
};

pub const CellView = struct {
    kind: LexKind,
    name: StrId,
    next: u32,
    scope: u32,
    a: u32,
    b: u32,
    val: ValueId = value.none,
    is_frozen_let: bool = false,
};

pub const ResKind = enum(u8) {
    missing,
    sym_val,
    frozen_val,
    thunk,
    sym,
    lifted_rec,
    builtin,
    value,
    expr,
    lambda,
    subexpr,
    at_val,
};

pub const Res = struct {
    kind: ResKind,
    name: StrId,
    sym: eval.Sym = .{ .kind = .constant, .id = invalid },
    scope: u32 = invalid,
    builtin: u32 = invalid,
    val: ValueId = value.none,
    node: NodeId = invalid,
    env: u32 = invalid,
    sym_id: u32 = invalid,
    frozen_cell: u32 = invalid,
    arity: u8 = 0,
    skip: u32 = 0,
    followed: bool = false,
};

const AliasTarget = struct { scope: u32 = invalid, skip: u32 = 0, std_mask: u32 = 0 };
const NamedInst = struct { inst: InstId, env: u32 };

const SpellEntry = struct { kind: ast.OpKind, text: []const u8 };
const op_spellings = [_]SpellEntry{
    .{ .kind = .add, .text = "+" },         .{ .kind = .sub, .text = "-" },
    .{ .kind = .mul, .text = "*" },         .{ .kind = .div_floor, .text = "\\div" },
    .{ .kind = .div_real, .text = "/" },    .{ .kind = .mod_op, .text = "%" },
    .{ .kind = .pow_op, .text = "^" },      .{ .kind = .lt, .text = "<" },
    .{ .kind = .le, .text = "<=" },         .{ .kind = .le, .text = "=<" },
    .{ .kind = .le, .text = "\\leq" },      .{ .kind = .gt, .text = ">" },
    .{ .kind = .ge, .text = ">=" },         .{ .kind = .ge, .text = "\\geq" },
    .{ .kind = .dot_dot, .text = ".." },    .{ .kind = .neg, .text = "-." },
    .{ .kind = .cup, .text = "\\cup" },     .{ .kind = .cup, .text = "\\union" },
    .{ .kind = .cap, .text = "\\cap" },     .{ .kind = .cap, .text = "\\intersect" },
    .{ .kind = .set_diff, .text = "\\" },   .{ .kind = .subseteq, .text = "\\subseteq" },
    .{ .kind = .seq_cat, .text = "\\o" },   .{ .kind = .seq_cat, .text = "\\circ" },
    .{ .kind = .fcn_single, .text = ":>" }, .{ .kind = .fcn_combine, .text = "@@" },
    .{ .kind = .cdot, .text = "\\cdot" },
};

pub const ResCtx = struct {
    gpa: std.mem.Allocator,
    env: *const eval.ModelEnv,
    cells: std.ArrayList(LexCell) = .empty,
    scopes: std.ArrayList(ScopeView) = .empty,
    scope_cache: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    pub fn init(gpa: std.mem.Allocator, env: *const eval.ModelEnv) ResCtx {
        assert(env.frozen);
        assert(env.cells_frozen <= env.cells.items.len);
        return .{ .gpa = gpa, .env = env };
    }

    pub fn deinit(self: *ResCtx) void {
        assert(self.env.frozen);
        assert(self.cells.items.len < local_bit);
        self.cells.deinit(self.gpa);
        self.scopes.deinit(self.gpa);
        self.scope_cache.deinit(self.gpa);
    }
    pub fn scope_view(self: *const ResCtx, sc: u32) ScopeView {
        assert(sc != invalid);
        if ((sc & local_bit) != 0) return self.scopes.items[sc & ~local_bit];
        assert(sc < self.env.scopes_frozen);
        const s = self.env.scopes.items[sc];
        return .{
            .module = s.module,
            .inst = s.inst,
            .subst_env = s.subst_env,
            .root = s.root,
            .base = s.base,
        };
    }

    pub fn cell_view(self: *const ResCtx, c: u32) CellView {
        assert(c != invalid);
        if ((c & local_bit) != 0) {
            const idx = c & ~local_bit;
            assert(idx < self.cells.items.len);
            const lc = self.cells.items[idx];
            return .{
                .kind = lc.kind,
                .name = lc.name,
                .next = lc.next,
                .scope = lc.scope,
                .a = lc.a,
                .b = lc.b,
            };
        }
        assert(c < self.env.cells_frozen);
        const fc = self.env.cells.items[c];
        const kind: LexKind = switch (fc.kind) {
            .root => .root,
            .val => .sym_val,
            .thunk => .thunk,
            .let_val, .op_def, .op_let => .op_def,
            .op_lambda => .op_lambda,
            .op_builtin => .op_builtin,
            .op_subexpr => .op_subexpr,
            .inst_def => .inst_def,
            .inst_open => .inst_open,
        };
        return .{
            .kind = kind,
            .name = fc.name,
            .next = fc.next,
            .scope = fc.scope,
            .a = fc.a,
            .b = fc.b,
            .val = if (fc.kind == .val) fc.a else value.none,
            .is_frozen_let = fc.kind == .let_val,
        };
    }

    pub fn scope_of(self: *const ResCtx, env_ref: u32) u32 {
        assert(env_ref != invalid);
        const sc = self.cell_view(env_ref).scope;
        assert(sc != invalid);
        return sc;
    }

    pub fn bind(
        self: *ResCtx,
        parent: u32,
        kind: LexKind,
        name: StrId,
        a: u32,
        b: u32,
    ) ResError!u32 {
        assert(parent != invalid);
        assert(self.cells.items.len < local_bit - 1);
        const idx: u32 = @intCast(self.cells.items.len);
        try self.cells.append(self.gpa, .{
            .kind = kind,
            .name = name,
            .next = parent,
            .scope = self.scope_of(parent),
            .a = a,
            .b = b,
        });
        return idx | local_bit;
    }

    fn scope_key(is_home: bool, a: u32, b: u32) u64 {
        return (@as(u64, @intFromBool(is_home)) << 63) | (@as(u64, a) << 32) | @as(u64, b);
    }

    fn new_scope(
        self: *ResCtx,
        mod: ModuleId,
        inst: InstId,
        subst_env: u32,
        base_in: u32,
    ) ResError!u32 {
        assert(mod < self.env.store.modules.items.len);
        assert(self.scopes.items.len < local_bit - 1);
        const sid: u32 = @as(u32, @intCast(self.scopes.items.len)) | local_bit;
        const base = if (base_in == invalid) sid else base_in;
        try self.scopes.append(self.gpa, .{
            .module = mod,
            .inst = inst,
            .subst_env = subst_env,
            .root = invalid,
            .base = base,
        });
        const ridx: u32 = @intCast(self.cells.items.len);
        try self.cells.append(self.gpa, .{
            .kind = .root,
            .name = invalid,
            .next = invalid,
            .scope = sid,
        });
        self.scopes.items[sid & ~local_bit].root = ridx | local_bit;
        return sid;
    }

    pub fn inst_scope(self: *ResCtx, inst: InstId, subst_env: u32) ResError!u32 {
        assert(inst < self.env.store.insts.items.len);
        assert(subst_env != invalid);
        const key = scope_key(false, inst, subst_env);
        if (self.scope_cache.get(key)) |sid| return sid;
        if ((subst_env & local_bit) == 0) {
            const ekey = (@as(u64, inst) << 32) | @as(u64, subst_env);
            if (self.env.scope_cache.get(ekey)) |sid| {
                if (sid < self.env.scopes_frozen) return sid;
            }
        }
        const mname = self.env.store.insts.items[inst].module_name;
        const mod = self.env.mod_by_name.get(mname) orelse return error.Unresolved;
        const sid = try self.new_scope(mod, inst, subst_env, invalid);
        try self.scope_cache.put(self.gpa, key, sid);
        return sid;
    }

    pub fn home_scope(self: *ResCtx, m: ModuleId, sc: u32) ResError!u32 {
        assert(m < self.env.store.modules.items.len);
        assert(sc != invalid);
        const base = self.scope_view(sc).base;
        const bv = self.scope_view(base);
        if (bv.module == m or !self.env.mod_local.items[m]) return base;
        const key = scope_key(true, m, base);
        if (self.scope_cache.get(key)) |sid| return sid;
        const sid = try self.new_scope(m, bv.inst, bv.subst_env, base);
        try self.scope_cache.put(self.gpa, key, sid);
        return sid;
    }

    pub fn lookup_cell(self: *const ResCtx, env_ref: u32, name: StrId, want_at: bool) ?u32 {
        assert(env_ref != invalid);
        assert(want_at or name != invalid);
        var cur = env_ref;
        var steps: u32 = 0;
        while (cur != invalid and steps < 65536) : (steps += 1) {
            const cv = self.cell_view(cur);
            if (cv.kind == .root) return null;
            if (want_at) {
                if (cv.kind == .at_val or cv.name == at_name) return cur;
            } else if (cv.kind != .inst_open and cv.name == name) return cur;
            cur = cv.next;
        }
        return null;
    }

    pub fn env_std_mask(self: *const ResCtx, env_ref: u32) u32 {
        assert(env_ref != invalid);
        const mod = self.scope_view(self.scope_of(env_ref)).module;
        var mask = self.env.mod_std_mask.items[mod];
        var cur = env_ref;
        var steps: u32 = 0;
        while (cur != invalid and steps < 4096) : (steps += 1) {
            const cv = self.cell_view(cur);
            if (cv.kind == .root) break;
            if (cv.kind == .inst_open) {
                const mn = self.env.store.insts.items[cv.a].module_name;
                if (self.env.mod_by_name.get(mn) == null) {
                    mask |= stdlib.std_module_mask(self.env.strings.get(mn));
                }
            }
            cur = cv.next;
        }
        return mask;
    }

    pub fn scope_res(self: *ResCtx, name: StrId, sc0: u32) ResError!Res {
        assert(name != invalid);
        assert(sc0 != invalid);
        var sc = sc0;
        var m = self.scope_view(sc0).module;
        var s = self.env.lookup_sym_with_parent(m, name) orelse {
            return .{ .kind = .missing, .name = name };
        };
        if (m != self.scope_view(sc0).module) sc = try self.home_scope(m, sc0);
        var hops: u32 = 0;
        while (s.scope != invalid) : (hops += 1) {
            if (hops >= hops_max) return error.Cycle;
            const owner_mod = self.env.inst_module.items[s.scope];
            if (owner_mod == invalid) return error.Unresolved;
            const owner = try self.home_scope(owner_mod, sc);
            sc = try self.inst_scope(s.scope, self.scope_view(owner).root);
            m = self.scope_view(sc).module;
            s = self.env.lookup_sym_with_parent(m, name) orelse {
                return .{ .kind = .missing, .name = name };
            };
        }
        switch (s.kind) {
            .builtin => return .{ .kind = .builtin, .name = name, .builtin = s.id },
            .def => sc = try self.home_scope(self.env.def_module.items[s.id], sc),
            .inst => sc = try self.home_scope(self.env.inst_module.items[s.id], sc),
            .variable, .constant => {},
        }
        return .{ .kind = .sym, .name = name, .sym = s, .scope = sc };
    }

    pub fn res_override_in(
        self: *const ResCtx,
        res: Res,
        caller_sc: u32,
        qualified: bool,
    ) ?eval_types.Override {
        assert(res.kind == .sym);
        assert(res.sym.id != invalid);
        const in_inst = self.scope_view(self.scope_view(caller_sc).base).inst != invalid;
        return switch (res.sym.kind) {
            .def => blk: {
                const ov = self.env.def_over.get(res.sym.id) orelse break :blk null;
                if (ov.root_only and (qualified or in_inst)) break :blk null;
                if (ov.skip_qualified and qualified) break :blk null;
                break :blk ov;
            },
            .constant => self.env.const_vals.get(res.name),
            else => null,
        };
    }

    fn builtin_res(self: *const ResCtx, r0: Res) Res {
        assert(r0.kind == .builtin);
        assert(r0.builtin < stdlib.table.len);
        var r = r0;
        const ov = self.env.builtin_over.get(r.builtin) orelse return r;
        if (ov.val != value.none) return .{ .kind = .value, .name = r.name, .val = ov.val };
        if (ov.builtin != invalid) {
            r.builtin = ov.builtin;
            return r;
        }
        if (ov.table_len > 0) return r;
        return .{
            .kind = .sym,
            .name = r.name,
            .sym = .{ .kind = .def, .id = ov.def },
            .scope = if (ov.scope != invalid) ov.scope else self.env.root_scope,
        };
    }

    fn has_implicit_nonvar_sub(self: *const ResCtx, mid: ast.ModuleId, parent_sc: u32) bool {
        assert(mid < self.env.store.modules.items.len);
        assert(parent_sc < self.env.scopes.items.len);
        var mods: [64]ast.ModuleId = undefined;
        mods[0] = mid;
        var len: usize = 1;
        var k: usize = 0;
        while (k < len) : (k += 1) {
            const mod = self.env.store.modules.items[mods[k]];
            for (self.env.str_ids(mod.variables)) |name| {
                const sym = self.env.scope_sym(parent_sc, name) orelse return true;
                if (sym.kind != .variable) return true;
            }
            for (self.env.str_ids(mod.extends)) |ext| {
                const em = self.env.module_by_name(ext) orelse continue;
                if (std.mem.indexOfScalar(ast.ModuleId, mods[0..len], em) != null) continue;
                if (len >= mods.len) return true;
                mods[len] = em;
                len += 1;
            }
        }
        return false;
    }

    /// Follow the same enclosing instance scopes as the ENABLED driver. Constant
    /// and operator substitutions alone cannot identify two primed variables, but
    /// implicit variable substitutions (e.g. `x == z; y == z; INSTANCE Sub`) can.
    pub fn crosses_variable_substitution(self: *const ResCtx, env_ref: u32) bool {
        assert(env_ref != invalid);
        assert(self.env.frozen);
        var sc = self.scope_of(env_ref);
        for (0..hops_max) |_| {
            const scope = self.scope_view(self.scope_view(sc).base);
            if (scope.inst == invalid) return false;
            const inst = self.env.store.insts.items[scope.inst];
            const subs = AstStore.get_slice(ast.Subst, &self.env.store.substs, inst.substs);
            for (subs) |s| {
                const sym = self.env.lookup_sym_with_parent(scope.module, s.target) orelse
                    return true;
                if (sym.kind == .variable) return true;
            }
            const parent_sc = self.scope_of(scope.subst_env);
            if (scope.subst_env != self.scope_view(parent_sc).root) return true;
            if (self.has_implicit_nonvar_sub(scope.module, parent_sc)) return true;
            sc = parent_sc;
        }
        return true;
    }

    fn subst_of(self: *const ResCtx, sc: u32, name: StrId) ?NodeId {
        assert(name != invalid);
        const sv = self.scope_view(sc);
        assert(sv.inst != invalid);
        const inst = self.env.store.insts.items[sv.inst];
        for (AstStore.get_slice(ast.Subst, &self.env.store.substs, inst.substs)) |s| {
            if (s.target == name) return s.expr;
        }
        return null;
    }

    fn sym_named_inst(self: *const ResCtx, sr: Res) ?NamedInst {
        if (sr.kind != .sym) return null;
        const inst: InstId = switch (sr.sym.kind) {
            .def => blk: {
                const d = self.env.store.defs.items[sr.sym.id];
                break :blk if (d.inst_id != invalid) d.inst_id else return null;
            },
            .inst => sr.sym.id,
            else => return null,
        };
        assert(sr.scope != invalid);
        return .{ .inst = inst, .env = self.scope_view(sr.scope).root };
    }

    fn alias_target(
        self: *ResCtx,
        alias: StrId,
        env_ref: u32,
        args: []const NodeId,
    ) ResError!AliasTarget {
        assert(alias != invalid);
        assert(env_ref != invalid);
        var it = std.mem.splitScalar(u8, self.env.strings.get(alias), '!');
        var cur = env_ref;
        var sc: u32 = invalid;
        var skip: u32 = 0;
        var std_mask: u32 = 0;
        var first = true;
        while (it.next()) |part| {
            if (!first and sc == invalid) return error.Unresolved;
            const pid = self.env.strings.lookup(part) orelse return error.Unresolved;
            const ni = try self.find_inst(pid, cur, first) orelse return error.Unsupported;
            first = false;
            const in = self.env.store.insts.items[ni.inst];
            const params = AstStore.get_slice(ast.Param, &self.env.store.params, in.params);
            if (skip + params.len > args.len) return error.Unresolved;
            var penv = ni.env;
            for (params, 0..) |prm, k| {
                if (prm.arity > 0) return error.Unsupported;
                penv = try self.bind(penv, .thunk, prm.name, args[skip + k], env_ref);
            }
            skip += @intCast(params.len);
            sc = invalid;
            std_mask = 0;
            if (self.env.mod_by_name.get(in.module_name) != null) {
                sc = try self.inst_scope(ni.inst, penv);
                cur = self.scope_view(sc).root;
                std_mask = self.env_std_mask(cur);
            } else if (stdlib.is_std_module(self.env.strings.get(in.module_name))) {
                std_mask = stdlib.std_module_mask(self.env.strings.get(in.module_name));
            } else return error.Unresolved;
        }
        return .{ .scope = sc, .skip = skip, .std_mask = std_mask };
    }

    fn find_inst(self: *ResCtx, part: StrId, env_ref: u32, first: bool) ResError!?NamedInst {
        assert(part != invalid);
        assert(env_ref != invalid);
        var cur = if (first) env_ref else invalid;
        while (cur != invalid) : (cur = self.cell_view(cur).next) {
            const cv = self.cell_view(cur);
            if (cv.kind == .root) break;
            if (cv.kind == .inst_open) {
                const sc = try self.inst_scope(cv.a, cv.b);
                if (self.sym_named_inst(try self.scope_res(part, sc))) |ni| return ni;
            } else if (cv.name == part) {
                return if (cv.kind == .inst_def) .{ .inst = cv.a, .env = cv.b } else null;
            }
        }
        return self.sym_named_inst(try self.scope_res(part, self.scope_of(env_ref)));
    }

    pub fn resolve_once(
        self: *ResCtx,
        name: StrId,
        alias: StrId,
        env_ref: u32,
        args: []const NodeId,
    ) ResError!Res {
        assert(name != invalid);
        assert(env_ref != invalid);
        if (alias != invalid and alias == self.env.auto_sym_alias) {
            return .{ .kind = .builtin, .name = name, .builtin = stdlib.index_of(.permutations) };
        }
        var r: Res = .{ .kind = .missing, .name = name };
        var std_mask: u32 = self.env_std_mask(env_ref);
        if (alias != invalid) {
            const at = try self.alias_target(alias, env_ref, args);
            r.skip = at.skip;
            std_mask = at.std_mask;
            if (at.scope != invalid) {
                r = try self.scope_res(name, at.scope);
                r.skip = at.skip;
            }
        } else {
            var cur = env_ref;
            var steps: u32 = 0;
            var found = false;
            while (cur != invalid and steps < 65536) : (steps += 1) {
                const cv = self.cell_view(cur);
                if (cv.kind == .root) break;
                if (cv.kind == .inst_open) {
                    const ir = try self.scope_res(name, try self.inst_scope(cv.a, cv.b));
                    if (ir.kind != .missing) {
                        r = ir;
                        found = true;
                        break;
                    }
                } else if (cv.name == name) {
                    return self.cell_to_res(cur, cv, name);
                }
                cur = cv.next;
            }
            if (!found) r = try self.scope_res(name, self.scope_of(env_ref));
        }
        if (r.kind == .missing) {
            const b = self.env.builtin_names.get(name) orelse
                eval_levels.builtin_index(self.env.strings.get(name));
            if (b) |bi| {
                const req = stdlib.builtin_std_mask(bi);
                if (req == 0 or (std_mask & req) == req) {
                    r.kind = .builtin;
                    r.builtin = bi;
                }
            }
        }
        return if (r.kind == .builtin) self.builtin_res(r) else r;
    }

    fn cell_to_res(self: *const ResCtx, c: u32, cv: CellView, name: StrId) Res {
        assert(c != invalid);
        assert(name != invalid);
        _ = self;
        return switch (cv.kind) {
            .sym_val => if ((c & local_bit) != 0)
                .{ .kind = .sym_val, .name = name, .sym_id = cv.a, .arity = @intCast(cv.b) }
            else
                .{ .kind = .frozen_val, .name = name, .val = cv.val },
            .thunk => .{ .kind = .thunk, .name = name, .node = cv.a, .env = cv.b },
            .op_def => .{
                .kind = .sym,
                .name = name,
                .sym = .{ .kind = .def, .id = cv.a },
                .env = cv.b,
                .frozen_cell = if (cv.is_frozen_let) c else invalid,
            },
            .lifted_rec => .{ .kind = .lifted_rec, .name = name, .sym_id = cv.a },
            .op_lambda => .{ .kind = .lambda, .name = name, .node = cv.a, .env = cv.b },
            .op_builtin => .{ .kind = .builtin, .name = name, .builtin = cv.a },
            .op_subexpr => .{ .kind = .subexpr, .name = name, .node = cv.a, .env = cv.b },
            .at_val => .{ .kind = .at_val, .name = name, .sym_id = cv.a },
            else => .{ .kind = .missing, .name = name },
        };
    }

    pub fn resolve_ref(
        self: *ResCtx,
        name0: StrId,
        alias0: StrId,
        env0: u32,
        args0: []const NodeId,
    ) ResError!Res {
        assert(name0 != invalid);
        assert(env0 != invalid);
        var q: struct { name: StrId, alias: StrId, env: u32, args: []const NodeId } =
            .{ .name = name0, .alias = alias0, .env = env0, .args = args0 };
        var skip: u32 = 0;
        var hops: u32 = 0;
        while (hops <= hops_max) : (hops += 1) {
            var r = try self.resolve_once(q.name, q.alias, q.env, q.args);
            if (hops == 0) skip = r.skip else {
                r.skip = skip;
                r.followed = true;
            }
            if (r.kind != .sym or (r.sym.kind != .constant and r.sym.kind != .variable)) return r;
            const sv = self.scope_view(r.scope);
            if (sv.inst == invalid) return r;
            if (hops == hops_max) return error.Cycle;
            const s_node = self.subst_of(r.scope, r.name) orelse {
                q = .{ .name = r.name, .alias = invalid, .env = sv.subst_env, .args = &.{} };
                continue;
            };
            const step = self.subst_step(r, sv.subst_env, s_node, skip);
            if (step.done) |dr| return dr;
            q = .{ .name = step.name, .alias = step.alias, .env = sv.subst_env, .args = &.{} };
        }
        return error.Cycle;
    }

    fn subst_step(
        self: *const ResCtx,
        r: Res,
        senv: u32,
        s_node: NodeId,
        skip: u32,
    ) struct { done: ?Res = null, name: StrId = invalid, alias: StrId = invalid } {
        return switch (self.env.store.node(s_node)) {
            .ident => |i| .{ .name = i.name, .alias = i.module_alias },
            .apply => |a| if (a.args.len == 0)
                .{ .name = a.op_name, .alias = a.module_alias }
            else
                .{ .done = .{
                    .kind = .expr,
                    .name = r.name,
                    .node = s_node,
                    .env = senv,
                    .skip = skip,
                    .followed = true,
                } },
            .lambda => .{ .done = .{
                .kind = .lambda,
                .name = r.name,
                .node = s_node,
                .env = senv,
                .skip = skip,
                .followed = true,
            } },
            else => .{ .done = .{
                .kind = .expr,
                .name = r.name,
                .node = s_node,
                .env = senv,
                .skip = skip,
                .followed = true,
            } },
        };
    }

    pub fn find_shadowed_op(self: *ResCtx, kind: ast.OpKind, env_ref: u32) ResError!?StrId {
        assert(env_ref != invalid);
        if (self.env.any_shadowed_ops == 0) return null;
        const bit = eval_setup.shadowable_op_bit(kind) orelse return null;
        if ((self.env.any_shadowed_ops & (@as(u64, 1) << bit)) == 0) return null;
        const sc = self.scope_of(env_ref);
        for (op_spellings) |sp| {
            if (sp.kind != kind) continue;
            const sid = self.env.strings.lookup(sp.text) orelse continue;
            var cur = env_ref;
            while (cur != invalid) : (cur = self.cell_view(cur).next) {
                const cv = self.cell_view(cur);
                if (cv.kind == .root) break;
                if (cv.kind == .inst_open) {
                    const isc = try self.inst_scope(cv.a, cv.b);
                    if ((try self.scope_res(sid, isc)).kind == .sym) return sid;
                } else if (cv.name == sid) return sid;
            }
            if ((try self.scope_res(sid, sc)).kind == .sym) return sid;
            if (self.env.builtin_names.get(sid) orelse eval_levels.builtin_index(sp.text)) |bi| {
                if (self.env.builtin_over.contains(bi)) return sid;
            }
        }
        return null;
    }

    pub fn resolve_subexpr_simple(
        self: *ResCtx,
        n: NodeId,
        env_ref: u32,
    ) ResError!struct { node: NodeId, env: u32 } {
        assert(n != invalid);
        assert(env_ref != invalid);
        var steps: std.ArrayList(ast.SubexprPart) = .empty;
        defer steps.deinit(self.gpa);
        var base = n;
        var guard: u32 = 0;
        while (guard < hops_max and self.env.store.node(base) == .subexpr) : (guard += 1) {
            try steps.append(self.gpa, self.env.store.node(base).subexpr.part);
            base = self.env.store.node(base).subexpr.base;
        }
        var cur_node = base;
        var cur_env = env_ref;
        const be = self.env.store.node(base);
        if (be == .ident) {
            const r = try self.resolve_ref(be.ident.name, be.ident.module_alias, cur_env, &.{});
            if (r.kind == .sym and r.sym.kind == .def) {
                cur_node = self.env.store.defs.items[r.sym.id].body;
                cur_env = if (r.scope != invalid) self.scope_view(r.scope).root else r.env;
            } else if (r.kind == .thunk or r.kind == .expr) {
                cur_node = r.node;
                cur_env = r.env;
            } else return error.Unsupported;
        }
        var k = steps.items.len;
        while (k > 0) {
            k -= 1;
            const nxt = try self.subexpr_step(cur_node, cur_env, steps.items[k]);
            cur_node = nxt.node;
            cur_env = nxt.env;
        }
        return .{ .node = cur_node, .env = cur_env };
    }

    fn subexpr_step(
        self: *const ResCtx,
        node: NodeId,
        env_ref: u32,
        part: ast.SubexprPart,
    ) ResError!struct { node: NodeId, env: u32 } {
        assert(node != invalid);
        assert(env_ref != invalid);
        const e = self.env.store.node(node);
        return switch (part) {
            .index => |k1| .{ .node = try self.subexpr_child(node, k1), .env = env_ref },
            .left => .{ .node = try self.subexpr_child(node, 1), .env = env_ref },
            .right => .{ .node = try self.subexpr_child(node, 2), .env = env_ref },
            .body => switch (e) {
                .label => |lb| .{ .node = lb.body, .env = env_ref },
                .quant => |q| .{ .node = q.body, .env = env_ref },
                .set_map => |sm| .{ .node = sm.elem, .env = env_ref },
                .fcn_def => |fd| .{ .node = fd.body, .env = env_ref },
                .choose => |ch| .{ .node = ch.body, .env = env_ref },
                .set_filter => |sf| .{ .node = sf.pred, .env = env_ref },
                else => error.Unsupported,
            },
            .name => |nm| if (e == .label and e.label.name == nm)
                .{ .node = e.label.body, .env = env_ref }
            else
                error.Unsupported,
            else => error.Unsupported,
        };
    }

    fn subexpr_child(self: *const ResCtx, node: NodeId, k1: u32) ResError!NodeId {
        assert(node != invalid);
        assert(k1 >= 1);
        const idx: usize = k1 - 1;
        const e = if (self.env.store.node(node) == .label)
            self.env.store.node(self.env.store.node(node).label.body)
        else
            self.env.store.node(node);
        return switch (e) {
            .op => |o| blk: {
                const args = AstStore.get_slice(NodeId, &self.env.store.node_ids, o.args);
                break :blk if (idx < args.len) args[idx] else error.Unresolved;
            },
            .if_expr => |ie| switch (idx) {
                0 => ie.cond,
                1 => ie.then_br,
                2 => ie.else_br,
                else => error.Unresolved,
            },
            else => error.Unsupported,
        };
    }
};

pub const DepSpan = struct {
    start: u32 = 0,
    len: u32 = 0,
};

pub fn kahn_topo_order(
    gpa: std.mem.Allocator,
    spans: []const DepSpan,
    deps: []const u32,
    order: []u32,
) ResError!void {
    const m = spans.len;
    assert(m > 0);
    assert(order.len == m);
    const indeg = try gpa.alloc(u32, m);
    defer gpa.free(indeg);
    @memset(indeg, 0);
    const head = try gpa.alloc(u32, m + 1);
    defer gpa.free(head);
    @memset(head, 0);
    for (spans, 0..) |sp, i| {
        for (deps[sp.start..][0..sp.len]) |u| {
            if (u == i) return error.Cycle;
            indeg[i] += 1;
            head[u + 1] += 1;
        }
    }
    for (1..m + 1) |k| head[k] += head[k - 1];
    assert(head[m] == deps.len);
    const edges = try gpa.alloc(u32, deps.len);
    defer gpa.free(edges);
    const cur = try gpa.dupe(u32, head[0..m]);
    defer gpa.free(cur);
    for (spans, 0..) |sp, i| {
        for (deps[sp.start..][0..sp.len]) |u| {
            edges[cur[u]] = @intCast(i);
            cur[u] += 1;
        }
    }
    var tail: usize = 0;
    for (indeg, 0..) |dg, i| {
        if (dg == 0) {
            order[tail] = @intCast(i);
            tail += 1;
        }
    }
    var qi: usize = 0;
    while (qi < tail) : (qi += 1) {
        const u = order[qi];
        for (edges[head[u]..head[u + 1]]) |v| {
            indeg[v] -= 1;
            if (indeg[v] == 0) {
                order[tail] = v;
                tail += 1;
            }
        }
    }
    if (tail != m) return error.Cycle;
}
