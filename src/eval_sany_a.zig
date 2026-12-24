//! SANY-style static semantics: parse-level checks, binder walks and lambdas.
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ev_core = @import("eval.zig");
const eval_levels = @import("eval_levels.zig");
const intern = @import("intern.zig");
const m_setup_syms = @import("eval_setup_syms.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const Error = value.Error;
const SetupError = ev_core.SetupError;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const ModelEnv = ev_core.ModelEnv;
const LvlBind = eval_levels.LvlBind;
const builtin_index = eval_levels.builtin_index;
const loc_pos = m_setup_syms.loc_pos;

// ---------------------------------------------------------------- static semantics (SANY)

pub fn parse_fail(self: *ModelEnv, comptime fmt: []const u8, args: anytype) SetupError {
    assert(fmt.len > 0);
    assert(self.pool.consistent());
    const e = self.pool.fail(fmt, args);
    if (e == error.OutOfMemory) return error.OutOfMemory;
    return error.ParseFailed;
}

/// Post-level static checks mirroring SANY semantic errors (TLC exit 150):
/// arity mismatches, unresolved M!op aliases, non-Leibniz / temporal / level>=2 INSTANCE
/// substitutions, raw TLA temporal level rules, and unimported standard operators.
pub fn validate_static_semantics(self: *ModelEnv) SetupError!void {
    assert(self.mod_ready.items[self.root_module]);
    for (self.store.modules.items, 0..) |mod, mi| {
        const m: ModuleId = @intCast(mi);
        if (!self.mod_reachable.items[m]) continue;
        if (stdlib.is_community_module(self.mod_name(m))) continue;
        for (AstStore.get_slice(InstId, &self.store.inst_ids, mod.insts)) |inst| {
            try self.validate_inst(inst, m, &.{});
        }
        for (AstStore.get_slice(DefId, &self.store.def_ids, mod.defs)) |d| {
            const def = self.def_of(d);
            try self.validate_def_params(m, loc_pos(def.loc), self.def_params(d));
            if (def.inst_id != invalid) {
                try self.validate_inst(def.inst_id, m, self.def_params(d));
                continue;
            }
            if (def.body != invalid) try self.validate_expr(def.body, m, self.def_params(d));
        }
        for (AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, mod.assumes)) |a| {
            if (a.body == invalid) continue;
            try self.validate_expr(a.body, m, &.{});
            const aenv = if (m == self.root_module) self.root_env() else invalid;
            const li = try eval_levels.eval_level_sany(self, a.body, aenv, m);
            if (li.level != 0) {
                return self.parse_fail(
                    "Level error: assumptions must be level 0 (Constant), " ++
                        "but this one has level {d}.",
                    .{li.level},
                );
            }
        }
        for (self.str_ids(mod.use_defs)) |uname| {
            if (self.lookup_sym_with_parent(m, uname) == null and
                self.builtin_names.get(uname) == null and
                builtin_index(self.name_text(uname)) == null)
            {
                return self.parse_fail(
                    "Unknown operator {s} in USE DEF.",
                    .{self.name_text(uname)},
                );
            }
        }
    }
    assert(self.def_level.items.len == self.store.defs.items.len);
}

pub fn validate_def_params(
    self: *ModelEnv,
    m: ModuleId,
    def_pos: u64,
    params: []const ast.Param,
) SetupError!void {
    assert(m < self.mod_syms.items.len);
    assert(params.len <= self.store.params.items.len);
    for (params, 0..) |p0, i| {
        if (self.var_in_scope_at(m, p0.name, def_pos)) {
            return self.parse_fail(
                "Parameter {s} shadows declared variable.",
                .{self.name_text(p0.name)},
            );
        }
        for (params[i + 1 ..]) |p1| {
            if (p0.name == p1.name) {
                return self.parse_fail(
                    "Duplicate parameter {s} in operator definition.",
                    .{self.name_text(p0.name)},
                );
            }
        }
    }
}

pub fn const_arity(self: *const ModelEnv, mod: ast.ModuleAst, name: StrId) u8 {
    assert(name != invalid);
    for (AstStore.get_slice(ast.Param, &self.store.params, mod.constants)) |c| {
        if (c.name == name) return c.arity;
    }
    assert(mod.constants.len <= self.store.params.items.len);
    return 0;
}

/// True if `expr` denotes a user operator that primes, UNCHANGEDs, or applies ENABLED to
/// one of its own formal parameters (or through a parameterized instance).
pub fn is_non_leibniz_expr(self: *ModelEnv, expr: NodeId, m: ModuleId) Error!bool {
    assert(expr != invalid);
    assert(m < self.mod_syms.items.len);
    const target_def: ?DefId = switch (self.node(expr)) {
        .ident => |i| blk: {
            const mod = if (i.module_alias != invalid)
                (self.alias_module(i.module_alias, m) orelse break :blk null)
            else
                m;
            if (i.module_alias != invalid and try self.alias_non_leibniz(i.module_alias, m)) {
                return true;
            }
            const s = self.lookup_sym_with_parent(mod, i.name) orelse break :blk null;
            break :blk if (s.kind == .def) s.id else null;
        },
        .lambda => |l| return self.node_non_leibniz(
            l.body,
            AstStore.get_slice(ast.Param, &self.store.params, l.params),
            m,
        ),
        else => null,
    };
    const d = target_def orelse return false;
    const def = self.def_of(d);
    if (def.body == invalid) return false;
    return self.node_non_leibniz(def.body, self.def_params(d), self.def_module.items[d]);
}

pub fn alias_non_leibniz(self: *ModelEnv, alias: StrId, m: ModuleId) Error!bool {
    assert(alias != invalid);
    assert(m < self.mod_syms.items.len);
    var mod = m;
    var it = std.mem.splitScalar(u8, self.name_text(alias), '!');
    while (it.next()) |part| {
        const pid = self.strings.lookup(part) orelse return false;
        const s = self.lookup_sym_with_parent(mod, pid) orelse return false;
        const inst = self.sym_inst(s) orelse return false;
        const in = self.store.insts.items[inst];
        const iparams = AstStore.get_slice(ast.Param, &self.store.params, in.params);
        if (iparams.len > 0) {
            for (AstStore.get_slice(ast.Subst, &self.store.substs, in.substs)) |sub| {
                if (try self.node_non_leibniz(sub.expr, iparams, mod)) return true;
            }
        }
        mod = self.mod_by_name.get(in.module_name) orelse return false;
    }
    return false;
}

pub fn node_non_leibniz(
    self: *ModelEnv,
    root: NodeId,
    params: []const ast.Param,
    m: ModuleId,
) Error!bool {
    assert(root != invalid);
    if (params.len == 0) return false;
    var stack: std.ArrayList([2]u32) = .empty;
    defer stack.deinit(self.gpa);
    try stack.append(self.gpa, .{ root, 0 });
    var kids: std.ArrayList(NodeId) = .empty;
    defer kids.deinit(self.gpa);
    var visits: u32 = 0;
    while (stack.pop()) |item| : (visits += 1) {
        if (visits > 1 << 16) break;
        const n = item[0];
        const under_non_l = item[1] != 0;
        const e = self.node(n);
        if (e == .ident) {
            if (!under_non_l or e.ident.module_alias != invalid) continue;
            if (params_contain_name(params, e.ident.name)) return true;
            continue;
        }
        if (e == .op) {
            const o = e.op;
            const nl = under_non_l or o.kind == .prime or o.kind == .unchanged or
                o.kind == .enabled;
            const flag: u32 = @intFromBool(nl);
            for (self.node_ids(o.args)) |a| try stack.append(self.gpa, .{ a, flag });
            continue;
        }
        kids.clearRetainingCapacity();
        try self.node_children(n, &kids);
        for (kids.items) |k| try stack.append(self.gpa, .{ k, item[1] });
    }
    assert(m < self.mod_syms.items.len);
    return false;
}

inline fn params_contain_name(params: []const ast.Param, name: StrId) bool {
    assert(name != invalid);
    assert(params.len <= std.math.maxInt(u16));
    for (params) |prm| {
        if (prm.name == name) return true;
    }
    return false;
}

pub const SemItem = struct { node: NodeId, lbind: u32, std_mask: u32 };

pub fn validate_expr(
    self: *ModelEnv,
    root: NodeId,
    m: ModuleId,
    params: []const ast.Param,
) SetupError!void {
    assert(root != invalid);
    assert(m < self.mod_syms.items.len);
    var binds: std.ArrayList(LvlBind) = .empty;
    defer binds.deinit(self.gpa);
    var head: u32 = invalid;
    for (params) |prm| {
        head = try self.lvl_push_bind(
            &binds,
            .{ .kind = .bound, .name = prm.name, .next = head },
        );
    }
    var work: std.ArrayList(SemItem) = .empty;
    defer work.deinit(self.gpa);
    try work.append(self.gpa, .{
        .node = root,
        .lbind = head,
        .std_mask = self.mod_std_mask.items[m],
    });
    var visits: u64 = 0;
    while (work.pop()) |it| : (visits += 1) {
        if (visits > 1 << 20) break;
        try self.validate_expr_step(it, m, params, &binds, &work);
    }
}

pub fn validate_expr_step(
    self: *ModelEnv,
    it: SemItem,
    m: ModuleId,
    params: []const ast.Param,
    binds: *std.ArrayList(LvlBind),
    work: *std.ArrayList(SemItem),
) SetupError!void {
    assert(it.node != invalid);
    assert(m < self.mod_syms.items.len);
    switch (self.node(it.node)) {
        .ident => |i| try self.validate_ident_use(i.name, i.module_alias, &.{}, it, m, binds),
        .apply => |a| {
            const args = self.node_ids(a.args);
            try self.validate_ident_use(a.op_name, a.module_alias, args, it, m, binds);
            try self.validate_inst_call_levels(a.module_alias, args, m, params);
            for (args) |arg| try work.append(self.gpa, .{
                .node = arg,
                .lbind = it.lbind,
                .std_mask = it.std_mask,
            });
        },
        .op => |o| {
            try self.validate_op_node(o.kind, self.node_ids(o.args), it, m, params, binds);
            for (self.node_ids(o.args)) |arg| try work.append(self.gpa, .{
                .node = arg,
                .lbind = it.lbind,
                .std_mask = it.std_mask,
            });
        },
        .let_in => |l| try self.validate_let_node(l, it, m, params, binds, work),
        .quant => |q| try self.validate_quant_node(q, it, m, params, binds, work),
        .set_map => |sm| try self.sem_push_bounds(
            m,
            it,
            sm.bounds,
            sm.elem,
            invalid,
            binds,
            work,
        ),
        .fcn_def => |fd| try self.sem_push_bounds(
            m,
            it,
            fd.bounds,
            fd.body,
            fd.rec_name,
            binds,
            work,
        ),
        .choose => |c| try self.sem_push_bound1(m, it, c.bound, c.body, binds, work),
        .set_filter => |sf| try self.sem_push_bound1(m, it, sf.bound, sf.pred, binds, work),
        .lambda => |l| try self.sem_push_lambda(l, it, binds, work),
        .temporal_quant => |tq| try self.sem_push_tquant(tq, it, binds, work),
        .except => |ex| try self.validate_except_node(ex, it, work),
        else => {
            var kids: std.ArrayList(NodeId) = .empty;
            defer kids.deinit(self.gpa);
            try self.node_children(it.node, &kids);
            for (kids.items) |k| try work.append(self.gpa, .{
                .node = k,
                .lbind = it.lbind,
                .std_mask = it.std_mask,
            });
        },
    }
}

pub fn validate_except_node(
    self: *ModelEnv,
    ex: @FieldType(ast.Expr, "except"),
    it: SemItem,
    work: *std.ArrayList(SemItem),
) SetupError!void {
    assert(ex.base != invalid);
    assert(self.store.nodes.items.len <= std.math.maxInt(u32));
    try work.append(self.gpa, .{
        .node = ex.base,
        .lbind = it.lbind,
        .std_mask = it.std_mask,
    });
    for (AstStore.get_slice(ast.ExceptUpdate, &self.store.except_updates, ex.updates)) |u| {
        if (self.contains_label(u.value)) {
            return self.parse_fail(
                "Labels inside EXCEPT clauses are not yet implemented.",
                .{},
            );
        }
        try work.append(self.gpa, .{
            .node = u.value,
            .lbind = it.lbind,
            .std_mask = it.std_mask,
        });
        for (AstStore.get_slice(ast.ExceptPathElem, &self.store.except_paths, u.path)) |ps| {
            if (ps.key_node != invalid) try work.append(self.gpa, .{
                .node = ps.key_node,
                .lbind = it.lbind,
                .std_mask = it.std_mask,
            });
        }
    }
}

pub fn contains_label(self: *const ModelEnv, root: NodeId) bool {
    assert(root != invalid);
    assert(self.store.nodes.items.len <= std.math.maxInt(u32));
    var stack: [64]NodeId = undefined;
    var sp: usize = 0;
    stack[sp] = root;
    sp += 1;
    while (sp > 0) {
        sp -= 1;
        const n = stack[sp];
        if (self.node(n) == .label) return true;
        var kids: [8]NodeId = undefined;
        var kn: usize = 0;
        switch (self.node(n)) {
            .op => |o| for (self.node_ids(o.args)) |a| {
                if (kn < kids.len) {
                    kids[kn] = a;
                    kn += 1;
                }
            },
            .if_expr => |ie| {
                kids[0] = ie.cond;
                kids[1] = ie.then_br;
                kids[2] = ie.else_br;
                kn = 3;
            },
            .let_in => |l| {
                kids[0] = l.body;
                kn = 1;
            },
            .apply => |a| for (self.node_ids(a.args)) |arg| {
                if (kn < kids.len) {
                    kids[kn] = arg;
                    kn += 1;
                }
            },
            else => {},
        }
        for (kids[0..kn]) |k| {
            if (k != invalid and sp < stack.len) {
                stack[sp] = k;
                sp += 1;
            }
        }
    }
    return false;
}

pub fn validate_let_node(
    self: *ModelEnv,
    l: @FieldType(ast.Expr, "let_in"),
    it: SemItem,
    m: ModuleId,
    params: []const ast.Param,
    binds: *std.ArrayList(LvlBind),
    work: *std.ArrayList(SemItem),
) SetupError!void {
    assert(l.body != invalid);
    var lb = it.lbind;
    var mask = it.std_mask;
    for (AstStore.get_slice(InstId, &self.store.inst_ids, l.insts)) |inst| {
        const in = self.store.insts.items[inst];
        try self.validate_inst(inst, m, params);
        if (in.alias == invalid) {
            mask |= stdlib.std_module_mask(self.strings.get(in.module_name));
        } else {
            lb = try self.lvl_push_bind(binds, .{
                .kind = .inst_alias,
                .name = in.alias,
                .next = lb,
                .node = inst,
            });
        }
    }
    const defs = AstStore.get_slice(DefId, &self.store.def_ids, l.defs);
    for (defs) |d| {
        const def = self.def_of(d);
        if (!def.is_recursive) continue;
        lb = try self.lvl_push_bind(binds, .{
            .kind = .let_def,
            .name = def.name,
            .next = lb,
            .node = d,
        });
    }
    for (defs) |d| {
        const def = self.def_of(d);
        if (def.inst_id != invalid) {
            try self.validate_inst(def.inst_id, m, params);
        } else if (def.body != invalid) {
            var dlb = lb;
            for (self.def_params(d)) |prm| {
                dlb = try self.lvl_push_bind(
                    binds,
                    .{ .kind = .bound, .name = prm.name, .next = dlb },
                );
            }
            try work.append(self.gpa, .{ .node = def.body, .lbind = dlb, .std_mask = mask });
        }
        if (!def.is_recursive) {
            lb = try self.lvl_push_bind(binds, .{
                .kind = if (def.inst_id != invalid) .inst_alias else .let_def,
                .name = def.name,
                .next = lb,
                .node = d,
            });
        }
    }
    try work.append(self.gpa, .{ .node = l.body, .lbind = lb, .std_mask = mask });
    assert(work.items.len > 0);
}

pub fn validate_quant_node(
    self: *ModelEnv,
    q: @FieldType(ast.Expr, "quant"),
    it: SemItem,
    m: ModuleId,
    params: []const ast.Param,
    binds: *std.ArrayList(LvlBind),
    work: *std.ArrayList(SemItem),
) SetupError!void {
    assert(q.body != invalid);
    const body_lvl = (try self.eval_level(q.body, invalid, m, params)).level;
    if (body_lvl == 3) {
        for (AstStore.get_slice(ast.Bound, &self.store.bounds, q.bounds)) |b| {
            if (b.set_node == invalid) continue;
            const sl = (try self.eval_level(b.set_node, invalid, m, params)).level;
            if (sl >= 2) return self.parse_fail(
                "Level error: temporal quantifier bound has action or temporal level.",
                .{},
            );
        }
    }
    try self.sem_push_bounds(m, it, q.bounds, q.body, invalid, binds, work);
    assert(work.items.len > 0);
}

pub inline fn sem_push_binders(
    self: *ModelEnv,
    comptime is_params: bool,
    slice: RangeSlice,
    body: NodeId,
    it: SemItem,
    binds: *std.ArrayList(LvlBind),
    work: *std.ArrayList(SemItem),
) Error!void {
    assert(body != invalid);
    assert(self.store.nodes.items.len <= std.math.maxInt(u32));
    var lb = it.lbind;
    if (is_params) {
        for (AstStore.get_slice(ast.Param, &self.store.params, slice)) |prm| {
            lb = try self.lvl_push_bind(
                binds,
                .{ .kind = .bound, .name = prm.name, .next = lb },
            );
        }
    } else {
        for (self.str_ids(slice)) |nm| {
            lb = try self.lvl_push_bind(binds, .{ .kind = .bound, .name = nm, .next = lb });
        }
    }
    try work.append(self.gpa, .{ .node = body, .lbind = lb, .std_mask = it.std_mask });
}

pub fn sem_push_tquant(
    self: *ModelEnv,
    tq: @FieldType(ast.Expr, "temporal_quant"),
    it: SemItem,
    binds: *std.ArrayList(LvlBind),
    work: *std.ArrayList(SemItem),
) Error!void {
    assert(tq.body != invalid);
    assert(it.std_mask <= std.math.maxInt(u32));
    return self.sem_push_binders(false, tq.names, tq.body, it, binds, work);
}

pub fn sem_push_lambda(
    self: *ModelEnv,
    l: @FieldType(ast.Expr, "lambda"),
    it: SemItem,
    binds: *std.ArrayList(LvlBind),
    work: *std.ArrayList(SemItem),
) Error!void {
    assert(l.body != invalid);
    assert(it.std_mask <= std.math.maxInt(u32));
    return self.sem_push_binders(true, l.params, l.body, it, binds, work);
}
