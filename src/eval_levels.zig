//! Static TLA+ expression level analyzer (0 constant, 1 state, 2 action, 3 temporal)
//! and pure level/builtin helpers used by `eval.zig`. Free functions over `self: anytype`
//! (`*ModelEnv` / `*const ModelEnv`) so `eval_levels.zig` never imports `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval_cold = @import("eval_cold.zig");
const et = @import("eval_types.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const op_registry = @import("op_registry.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const InstId = ast.InstId;
const ModuleId = ast.ModuleId;
const RangeSlice = ast.RangeSlice;
const AstStore = ast.AstStore;
const ValuePool = value.ValuePool;
const Error = value.Error;
const invalid = intern.invalid_id;
const open_name = et.open_name;
const Res = et.Res;

pub const LevelInfo = struct { level: u8, impure: bool };

pub const LvlBindKind = enum(u8) { bound, let_def, param_arg, inst_alias, inst_open };

pub const LvlBind = struct {
    kind: LvlBindKind,
    name: StrId,
    next: u32,
    node: NodeId = invalid,
    env: u32 = invalid,
    mod: ModuleId = invalid,
    lbind: u32 = invalid,
};

const LevelItem = struct {
    node: NodeId,
    env: u32,
    mod: ModuleId,
    lbind: u32,
    under: bool,
};

/// Shared state of one `eval_level_opts` walk: binder chain, work list, dedup set, result.
const LevelCtx = struct {
    binds: std.ArrayList(LvlBind) = .empty,
    work: std.ArrayList(LevelItem) = .empty,
    seen: std.AutoHashMapUnmanaged(u64, void) = .empty,
    info: LevelInfo = .{ .level = 0, .impure = false },
    tlc_bound: bool = false,
    sany: bool = false,
};

/// `it` re-aimed at child `node` under binder chain `lbind`.
inline fn lvl_child(it: LevelItem, nid: NodeId, lbind: u32) LevelItem {
    assert(nid != invalid);
    assert(it.mod != invalid);
    return .{ .node = nid, .env = it.env, .mod = it.mod, .lbind = lbind, .under = it.under };
}

fn lvl_bind_bound(self: anytype, cx: *LevelCtx, name: StrId, next: u32) Error!u32 {
    assert(name != invalid);
    return lvl_push_bind(self, &cx.binds, .{ .kind = .bound, .name = name, .next = next });
}

pub fn lvl_push_bind(
    self: anytype,
    binds: *std.ArrayList(LvlBind),
    b: LvlBind,
) Error!u32 {
    assert(binds.items.len < invalid - 8);
    const id: u32 = @intCast(binds.items.len);
    try binds.append(self.gpa, b);
    assert(binds.items[id].kind == b.kind);
    return id;
}

pub fn lvl_lookup(binds: []const LvlBind, head: u32, name: StrId) ?u32 {
    assert(name != invalid);
    var cur = head;
    var hops: u32 = 0;
    while (cur != invalid) : (hops += 1) {
        assert(hops <= binds.len);
        const b = binds[cur];
        if (b.kind != .inst_open and b.name == name) return cur;
        cur = b.next;
    }
    return null;
}

/// Unified scoped TLA+ level analyzer (0 constant, 1 state, 2 action, 3 temporal).
/// Handles lexical binders, lazy LET, formal-parameter propagation through ENABLED,
/// instance substitutions, labels, and subexpression selectors.
pub fn eval_level(
    self: anytype,
    root: NodeId,
    env0: u32,
    mod0: ModuleId,
    init_params: []const ast.Param,
) Error!LevelInfo {
    assert(root != invalid);
    assert(mod0 < self.mod_syms.items.len);
    return eval_level_opts(self, root, env0, mod0, init_params, false);
}

/// SANY-level check (e.g. `ASSUME` validation): treats `TLCGet` as constant-level (0)
/// per `TLC.tla`, unlike evaluator level analysis which marks `TLCGet` state-dependent.
pub fn eval_level_sany(
    self: anytype,
    root: NodeId,
    env0: u32,
    mod0: ModuleId,
) Error!LevelInfo {
    assert(root != invalid);
    assert(mod0 < self.mod_syms.items.len);
    return eval_level_impl(self, root, env0, mod0, &.{}, false, true);
}

/// `tlc_bound`: TLC's conservative `Tool.getLevelBound` (SpecProcessor's constant-definition
/// check) instead of SANY's level: LET definitions and every operator argument count, also
/// arguments whose parameter the operator's body ignores.
pub fn eval_level_opts(
    self: anytype,
    root: NodeId,
    env0: u32,
    mod0: ModuleId,
    init_params: []const ast.Param,
    tlc_bound: bool,
) Error!LevelInfo {
    assert(root != invalid);
    assert(mod0 < self.mod_syms.items.len);
    return eval_level_impl(self, root, env0, mod0, init_params, tlc_bound, false);
}

fn eval_level_impl(
    self: anytype,
    root: NodeId,
    env0: u32,
    mod0: ModuleId,
    init_params: []const ast.Param,
    tlc_bound: bool,
    sany: bool,
) Error!LevelInfo {
    assert(root != invalid);
    assert(mod0 < self.mod_syms.items.len);
    var cx: LevelCtx = .{ .tlc_bound = tlc_bound, .sany = sany };
    defer mem_util.deinit_fields(&cx, self.gpa);
    var head: u32 = invalid;
    for (init_params) |prm| head = try lvl_bind_bound(self, &cx, prm.name, head);
    try cx.work.append(self.gpa, .{
        .node = root,
        .env = env0,
        .mod = mod0,
        .lbind = head,
        .under = false,
    });
    var visits: u64 = 0;
    while (cx.work.pop()) |it| : (visits += 1) {
        if (visits > 1 << 20) break;
        try eval_level_step(self, it, &cx);
    }
    assert(cx.info.level <= 3);
    return cx.info;
}

fn eval_level_step(self: anytype, it: LevelItem, cx: *LevelCtx) Error!void {
    assert(it.node != invalid);
    assert(it.mod < self.mod_syms.items.len);
    switch (self.node(it.node)) {
        .ident => |i| try lvl_note_name(self, it, i.name, i.module_alias, &.{}, cx),
        .apply => |a| {
            const args = self.node_ids(a.args);
            // TLC's `getLevelBound` counts every argument, used by the body or not.
            if (cx.tlc_bound) try lvl_push_args(self, it, args, cx);
            try lvl_note_name(self, it, a.op_name, a.module_alias, args, cx);
        },
        .let_in => |l| try lvl_let(self, it, l.defs, l.insts, l.body, cx),
        .quant => |q| try lvl_bounds(self, it, q.bounds, q.body, invalid, cx),
        .set_map => |sm| try lvl_bounds(self, it, sm.bounds, sm.elem, invalid, cx),
        .fcn_def => |fd| try lvl_bounds(self, it, fd.bounds, fd.body, fd.rec_name, cx),
        .choose => |c| try lvl_bound1(self, it, c.bound, c.body, cx),
        .set_filter => |sf| try lvl_bound1(self, it, sf.bound, sf.pred, cx),
        .lambda, .temporal_quant, .label, .subexpr => try eval_level_extra(self, it, cx),
        else => try lvl_push_plain_kids(self, it, cx),
    }
}

/// Resolves the level of a name use and folds it into the running result.
fn lvl_note_name(
    self: anytype,
    it: LevelItem,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    cx: *LevelCtx,
) Error!void {
    assert(name != invalid);
    const l = try lvl_name(self, it, name, alias, args, cx);
    assert(l <= 3);
    cx.info.level = @max(cx.info.level, if (it.under and l == 2) 1 else l);
}

fn eval_level_extra(self: anytype, it: LevelItem, cx: *LevelCtx) Error!void {
    assert(it.node != invalid);
    assert(it.mod < self.mod_syms.items.len);
    var lb = it.lbind;
    switch (self.node(it.node)) {
        .lambda => |l| {
            for (AstStore.get_slice(ast.Param, &self.store.params, l.params)) |prm| {
                lb = try lvl_bind_bound(self, cx, prm.name, lb);
            }
            try cx.work.append(self.gpa, lvl_child(it, l.body, lb));
        },
        .temporal_quant => |t| {
            cx.info.level = 3;
            for (self.str_ids(t.names)) |v| lb = try lvl_bind_bound(self, cx, v, lb);
            try cx.work.append(self.gpa, lvl_child(it, t.body, lb));
        },
        .label => |ln| {
            for (self.str_ids(ln.params)) |p| lb = try lvl_bind_bound(self, cx, p, lb);
            try cx.work.append(self.gpa, lvl_child(it, ln.body, lb));
        },
        .subexpr => try lvl_subexpr(self, it, cx),
        else => unreachable,
    }
}

fn lvl_push_plain_kids(self: anytype, it: LevelItem, cx: *LevelCtx) Error!void {
    assert(it.node != invalid);
    const here: u8 = switch (self.node(it.node)) {
        .op => |o| switch (o.kind) {
            .prime, .unchanged, .box_act, .angle_act, .cdot => 2,
            .always, .eventually, .leads_to, .wf, .sf, .guarantee => 3,
            .enabled => 1,
            else => 0,
        },
        else => 0,
    };
    const clamped: u8 = if (it.under and here == 2) 1 else here;
    cx.info.level = @max(cx.info.level, clamped);
    var kids: std.ArrayList(NodeId) = .empty;
    defer kids.deinit(self.gpa);
    try self.node_children(it.node, &kids);
    const marks = it.under or is_enabled_node(self, it.node);
    for (kids.items) |k| {
        var item = lvl_child(it, k, it.lbind);
        item.under = marks;
        try cx.work.append(self.gpa, item);
    }
    assert(cx.info.level <= 3);
}

fn lvl_let(
    self: anytype,
    it: LevelItem,
    defs: RangeSlice,
    insts: RangeSlice,
    body: NodeId,
    cx: *LevelCtx,
) Error!void {
    assert(body != invalid);
    var lb = it.lbind;
    const first = cx.binds.items.len;
    for (AstStore.get_slice(DefId, &self.store.def_ids, defs)) |d| {
        const def = self.def_of(d);
        const is_inst = def.inst_id != invalid;
        lb = try lvl_push_bind(self, &cx.binds, .{
            .kind = if (is_inst) .inst_alias else .let_def,
            .name = def.name,
            .next = lb,
            .node = if (is_inst) def.inst_id else d,
            .env = it.env,
            .mod = it.mod,
        });
    }
    for (AstStore.get_slice(InstId, &self.store.inst_ids, insts)) |i| {
        const in = self.store.insts.items[i];
        lb = try lvl_push_bind(self, &cx.binds, .{
            .kind = if (in.alias == invalid) .inst_open else .inst_alias,
            .name = if (in.alias == invalid) open_name else in.alias,
            .next = lb,
            .node = i,
            .env = it.env,
            .mod = it.mod,
        });
    }
    for (cx.binds.items[first..]) |*b| b.lbind = lb;
    assert(cx.binds.items.len >= first);
    if (cx.tlc_bound) try lvl_push_let_defs(self, it, defs, lb, cx);
    try cx.work.append(self.gpa, lvl_child(it, body, lb));
}

fn lvl_push_let_defs(
    self: anytype,
    it: LevelItem,
    defs: RangeSlice,
    lb: u32,
    cx: *LevelCtx,
) Error!void {
    assert(it.mod < self.mod_syms.items.len);
    assert(self.store.defs.items.len <= std.math.maxInt(u32));
    for (AstStore.get_slice(DefId, &self.store.def_ids, defs)) |d| {
        const def = self.def_of(d);
        if (def.inst_id != invalid or def.body == invalid) continue;
        var dlb = lb;
        for (self.def_params(d)) |prm| dlb = try lvl_bind_bound(self, cx, prm.name, dlb);
        try cx.work.append(self.gpa, lvl_child(it, def.body, dlb));
    }
}

fn lvl_bounds(
    self: anytype,
    it: LevelItem,
    bounds: RangeSlice,
    body: NodeId,
    rec_name: StrId,
    cx: *LevelCtx,
) Error!void {
    assert(body != invalid);
    var lb = it.lbind;
    if (rec_name != invalid) lb = try lvl_bind_bound(self, cx, rec_name, lb);
    for (AstStore.get_slice(ast.Bound, &self.store.bounds, bounds)) |b| {
        lb = try lvl_bind_names(self, it, b, lb, cx);
    }
    assert(cx.work.items.len <= 1 << 24);
    try cx.work.append(self.gpa, lvl_child(it, body, lb));
}

fn lvl_bound1(
    self: anytype,
    it: LevelItem,
    b: ast.Bound,
    body: NodeId,
    cx: *LevelCtx,
) Error!void {
    assert(body != invalid);
    assert(b.names.len > 0);
    const lb = try lvl_bind_names(self, it, b, it.lbind, cx);
    try cx.work.append(self.gpa, lvl_child(it, body, lb));
}

/// Queues bound `b`'s domain set (scoped outside the new binders) and pushes one binder
/// per bound name onto `lb_in`, returning the extended binder chain.
fn lvl_bind_names(
    self: anytype,
    it: LevelItem,
    b: ast.Bound,
    lb_in: u32,
    cx: *LevelCtx,
) Error!u32 {
    assert(lb_in == invalid or lb_in < cx.binds.items.len);
    assert(cx.work.items.len < 1 << 24);
    if (b.set_node != invalid) {
        try cx.work.append(self.gpa, lvl_child(it, b.set_node, it.lbind));
    }
    var lb = lb_in;
    for (self.str_ids(b.names)) |nm| lb = try lvl_bind_bound(self, cx, nm, lb);
    return lb;
}

fn lvl_push_args(
    self: anytype,
    it: LevelItem,
    args: []const NodeId,
    cx: *LevelCtx,
) Error!void {
    assert(it.node != invalid);
    assert(args.len <= std.math.maxInt(u32));
    for (args) |a| try cx.work.append(self.gpa, lvl_child(it, a, it.lbind));
}

fn lvl_push_dedup(self: anytype, cx: *LevelCtx, next: LevelItem, sig: u64) Error!void {
    assert(next.node != invalid);
    const h1 = (@as(u64, next.node) << 32) ^
        (@as(u64, next.env) << 1) ^ @intFromBool(next.under);
    const key = ValuePool.mix_add(h1, sig);
    if ((try cx.seen.getOrPut(self.gpa, key)).found_existing) return;
    try cx.work.append(self.gpa, next);
    assert(cx.work.items.len > 0);
}

fn lvl_args_sig(args: []const NodeId) u64 {
    assert(args.len <= std.math.maxInt(u32));
    var h: u64 = args.len;
    for (args) |a| h = ValuePool.mix_add(h, a);
    assert(args.len > 0 or h == 0);
    return h;
}

fn lvl_name(
    self: anytype,
    it: LevelItem,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    cx: *LevelCtx,
) Error!u8 {
    assert(name != invalid);
    assert(it.mod < self.mod_syms.items.len);
    // TLC's `getLevelBoundAppl` checks `opName.getVarLoc() >= 0` before lexical Context,
    // so any identifier sharing a spec variable name (even under LET/INSTANCE) gets level 1.
    if (cx.tlc_bound and alias == invalid and self.var_index.contains(name)) {
        try lvl_push_args(self, it, args, cx);
        return 1;
    }
    if (alias == invalid) {
        if (try lvl_local_bind(self, it, name, args, cx)) |lvl| return lvl;
    }
    if (it.env == invalid) return lvl_static_name(self, it, name, alias, args, cx);
    return lvl_scoped_name(self, it, name, alias, args, cx);
}

fn lvl_tlc_get_level(self: anytype, args: []const NodeId) u8 {
    assert(args.len <= std.math.maxInt(u32));
    assert(self.store.nodes.items.len <= std.math.maxInt(u32));
    if (args.len == 1) {
        const e = self.node(args[0]);
        if (e == .str_lit and std.mem.eql(u8, self.strings.get(e.str_lit), "config")) return 0;
    }
    return 1;
}

fn lvl_static_name(
    self: anytype,
    it: LevelItem,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    cx: *LevelCtx,
) Error!u8 {
    assert(it.env == invalid);
    assert(name != invalid);
    const mod = if (alias != invalid)
        (self.alias_module(alias, it.mod) orelse {
            try lvl_push_args(self, it, args, cx);
            return 0;
        })
    else
        it.mod;
    const s = self.lookup_sym_with_parent(mod, name) orelse {
        try lvl_push_args(self, it, args, cx);
        const bi = self.builtin_names.get(name) orelse builtin_index(self.name_text(name));
        if (bi) |b| {
            const bid = stdlib.table[b].info.id;
            if (is_impure(bid)) cx.info.impure = true;
            if (bid == .tlc_get) return if (cx.sany) 0 else lvl_tlc_get_level(self, args);
        }
        return 0;
    };
    if (s.kind == .def and self.def_of(s.id).inst_id == invalid) {
        const dmod = self.def_module.items[s.id];
        const m_eff = if (dmod != invalid) dmod else mod;
        return lvl_call_def(self, it, s.id, invalid, m_eff, invalid, args, cx);
    }
    try lvl_push_args(self, it, args, cx);
    return switch (s.kind) {
        .variable => 1,
        .builtin => blk: {
            const bid = stdlib.table[s.id].info.id;
            if (is_impure(bid)) cx.info.impure = true;
            break :blk if (bid == .tlc_get and !cx.sany) lvl_tlc_get_level(self, args) else 0;
        },
        else => 0,
    };
}

fn lvl_call_def(
    self: anytype,
    it: LevelItem,
    d: DefId,
    denv: u32,
    dmod: ModuleId,
    base_lb: u32,
    args: []const NodeId,
    cx: *LevelCtx,
) Error!u8 {
    assert(d < self.store.defs.items.len);
    const def = self.def_of(d);
    if (self.def_impure.items[d]) cx.info.impure = true;
    if (def.body == invalid) {
        try lvl_push_args(self, it, args, cx);
        return self.def_level.items[d];
    }
    const params = self.def_params(d);
    if (params.len == args.len and args.len > 0) {
        var lb = base_lb;
        for (params, args) |prm, a| {
            lb = try lvl_push_bind(self, &cx.binds, .{
                .kind = .param_arg,
                .name = prm.name,
                .next = lb,
                .node = a,
                .env = it.env,
                .mod = it.mod,
                .lbind = it.lbind,
            });
        }
        try lvl_push_dedup(self, cx, .{
            .node = def.body,
            .env = denv,
            .mod = dmod,
            .lbind = lb,
            .under = it.under,
        }, lvl_args_sig(args));
        return 0;
    }
    try lvl_push_args(self, it, args, cx);
    assert(d < self.def_level.items.len);
    const local_env = denv != invalid and self.cells.items[denv].kind != .root;
    const walk_body = base_lb != invalid or local_env or it.under or
        (denv != invalid and self.in_instance(self.scope_of(denv))) or
        (denv == invalid and self.def_level.items[d] == 0);
    if (walk_body) {
        try lvl_push_dedup(self, cx, .{
            .node = def.body,
            .env = denv,
            .mod = dmod,
            .lbind = base_lb,
            .under = it.under,
        }, 0);
        return 0;
    }
    return self.def_level.items[d];
}

fn lvl_scoped_name(
    self: anytype,
    it: LevelItem,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    cx: *LevelCtx,
) Error!u8 {
    assert(it.env != invalid);
    const res = self.resolve_ref(name, alias, it.env, args) catch |err| switch (err) {
        error.EvalFailed => {
            try lvl_push_args(self, it, args, cx);
            return 0;
        },
        else => |e| return e,
    };
    if (res.skip > 0) try lvl_push_args(self, it, args[0..res.skip], cx);
    const rest = args[res.skip..];
    switch (res.kind) {
        .sym => return lvl_scoped_sym(self, it, res, alias != invalid, rest, cx),
        .builtin => {
            const bid = stdlib.table[res.builtin].info.id;
            if (is_impure(bid)) cx.info.impure = true;
            try lvl_push_args(self, it, rest, cx);
            return if (bid == .tlc_get and !cx.sany) lvl_tlc_get_level(self, rest) else 0;
        },
        .expr, .lambda => {
            try lvl_push_args(self, it, rest, cx);
            const em = self.scopes.items[self.scope_of(res.env)].module;
            try lvl_push_dedup(self, cx, .{
                .node = res.node,
                .env = res.env,
                .mod = em,
                .lbind = invalid,
                .under = it.under,
            }, 0);
            return 0;
        },
        .local => return lvl_local_cell(self, it, res.cell, rest, cx),
        .value, .missing => {
            try lvl_push_args(self, it, rest, cx);
            return 0;
        },
    }
}

fn lvl_scoped_sym(
    self: anytype,
    it: LevelItem,
    res: Res,
    qualified: bool,
    rest: []const NodeId,
    cx: *LevelCtx,
) Error!u8 {
    assert(res.kind == .sym);
    assert(it.env != invalid);
    switch (res.sym.kind) {
        .variable => {
            try lvl_push_args(self, it, rest, cx);
            return 1;
        },
        .inst, .builtin => {
            try lvl_push_args(self, it, rest, cx);
            return 0;
        },
        .constant, .def => {
            var d: DefId = if (res.sym.kind == .def) res.sym.id else invalid;
            var sc = res.scope;
            if (self.res_override_in(res, self.scope_of(it.env), qualified)) |ov| {
                d = ov.def;
                if (d != invalid) sc = self.over_scope(ov);
            }
            if (d == invalid) {
                try lvl_push_args(self, it, rest, cx);
                return 0;
            }
            const dm = self.scopes.items[sc].module;
            const root = self.scopes.items[sc].root;
            return lvl_call_def(self, it, d, root, dm, invalid, rest, cx);
        },
    }
}

fn lvl_local_cell(
    self: anytype,
    it: LevelItem,
    cell: u32,
    rest: []const NodeId,
    cx: *LevelCtx,
) Error!u8 {
    assert(cell < self.cells.items.len);
    const c = self.cells.items[cell];
    assert(c.scope < self.scopes.items.len);
    switch (c.kind) {
        .thunk, .op_lambda, .op_subexpr => {
            try lvl_push_args(self, it, rest, cx);
            const cm = self.scopes.items[self.scope_of(c.b)].module;
            try lvl_push_dedup(self, cx, .{
                .node = c.a,
                .env = c.b,
                .mod = cm,
                .lbind = invalid,
                .under = it.under,
            }, 0);
        },
        .let_val, .op_let, .op_def => {
            const cm = self.scopes.items[self.scope_of(c.b)].module;
            return lvl_call_def(self, it, c.a, c.b, cm, invalid, rest, cx);
        },
        else => try lvl_push_args(self, it, rest, cx),
    }
    return 0;
}

fn is_enabled_node(self: anytype, n: NodeId) bool {
    assert(n != invalid);
    assert(n < self.store.nodes.items.len);
    const e = self.node(n);
    return e == .op and e.op.kind == .enabled;
}

fn lvl_subexpr(self: anytype, it: LevelItem, cx: *LevelCtx) Error!void {
    assert(it.node != invalid);
    assert(it.mod < self.mod_syms.items.len);
    if (it.env == invalid) return lvl_push_plain_kids(self, it, cx);
    const sub = try eval_cold.or_oom(self.resolve_subexpr(it.node, it.env));
    const s = sub orelse return lvl_push_plain_kids(self, it, cx);
    const sm = self.scopes.items[self.scope_of(s.env)].module;
    try cx.work.append(self.gpa, .{
        .node = s.node,
        .env = s.env,
        .mod = sm,
        .lbind = invalid,
        .under = it.under,
    });
}

fn lvl_local_bind(
    self: anytype,
    it: LevelItem,
    name: StrId,
    args: []const NodeId,
    cx: *LevelCtx,
) Error!?u8 {
    assert(name != invalid);
    assert(it.mod < self.mod_syms.items.len);
    const bi = lvl_lookup(cx.binds.items, it.lbind, name) orelse return null;
    const b = cx.binds.items[bi];
    switch (b.kind) {
        .bound => {
            try lvl_push_args(self, it, args, cx);
            return 0;
        },
        .param_arg => {
            try lvl_push_args(self, it, args, cx);
            try lvl_push_dedup(self, cx, .{
                .node = b.node,
                .env = b.env,
                .mod = b.mod,
                .lbind = b.lbind,
                .under = it.under,
            }, 0);
            return 0;
        },
        .let_def => return try lvl_call_def(self, it, b.node, b.env, b.mod, b.lbind, args, cx),
        else => return null,
    }
}

/// Builtins whose value depends on mutable checker state (TLC registers/level) or external
/// I/O, so 0-arity level-0 definitions calling them cannot be cached across states.
/// TLC caches 0-arity constant definitions calling RandomElement/JavaTime/Print/PrintT.
pub fn is_impure(id: stdlib.Fn) bool {
    const impure = op_registry.is_const_impure(id);
    const spec = op_registry.spec_of(id);
    assert(!impure or spec.kind == .impure or spec.flags.unsupported);
    assert(@backingInt(id) < std.enums.values(stdlib.Fn).len);
    return impure;
}

pub fn builtin_index(text: []const u8) ?u32 {
    comptime assert(stdlib.table.len > 0);
    assert(text.len <= std.math.maxInt(u32));
    for (stdlib.table, 0..) |entry, k| {
        if (std.mem.eql(u8, entry.name, text)) return @intCast(k);
    }
    return null;
}
