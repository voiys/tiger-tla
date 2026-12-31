//! Static TLA+ expression level analyzer (0 constant, 1 state, 2 action, 3 temporal)
//! and pure level/builtin helpers used by `eval.zig`. Free functions over `self: anytype`
//! (`*ModelEnv` / `*const ModelEnv`) so `eval_levels.zig` never imports `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const limits = @import("eval_level_limits.zig");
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
const Error = value.Error;
const invalid = intern.invalid_id;
const open_name = et.open_name;
const Res = et.Res;

pub const LevelInfo = struct { level: u8, impure: bool, violation: NodeId = invalid };

pub const LvlBindKind = enum(u8) { bound, let_def, param_arg, inst_alias, inst_open };

pub const LvlBind = struct {
    kind: LvlBindKind,
    name: StrId,
    next: u32,
    node: NodeId = invalid,
    env: u32 = invalid,
    mod: ModuleId = invalid,
    lbind: u32 = invalid,
    // A parameter remembers the defining call as well as the actual's lexical scope.
    callee: DefId = invalid,
    callee_env: u32 = invalid,
    under: bool = false,
};

const LevelItem = struct {
    node: NodeId,
    env: u32,
    mod: ModuleId,
    lbind: u32,
    under: bool,
    capped: bool = false,
};

/// Shared state of one `eval_level_opts` walk: binder chain, work list, dedup set, result.
const LevelCtx = struct {
    binds: std.ArrayList(LvlBind) = .empty,
    work: std.ArrayList(LevelItem) = .empty,
    seen: std.AutoHashMapUnmanaged(LevelItem, void) = .empty,
    frames: std.AutoHashMapUnmanaged(LvlBind, u32) = .empty,
    captures: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    watch: StrId = invalid,
    referenced: bool = false,
    info: LevelInfo = .{ .level = 0, .impure = false },
    tlc_bound: bool = false,
    sany: bool = false,
    check_caps: bool = false,
    cache_check: bool = false,
    allow_const_cacheable: bool = false,
};

/// `it` re-aimed at child `node` under binder chain `lbind`.
inline fn lvl_child(it: LevelItem, nid: NodeId, lbind: u32) LevelItem {
    assert(nid != invalid);
    assert(it.mod != invalid);
    var child = it;
    child.node = nid;
    child.lbind = lbind;
    return child;
}

fn lvl_bind_bound(self: anytype, cx: *LevelCtx, name: StrId, next: u32) Error!u32 {
    assert(name != invalid);
    assert(next == invalid or next < cx.binds.items.len);
    return intern_frame(self, cx, .{ .kind = .bound, .name = name, .next = next });
}

// Intern immutable frames by every field, including the tail and captured caller.
// LET groups are linked in two passes and retain their own unique chain IDs.
fn intern_frame(self: anytype, cx: *LevelCtx, frame: LvlBind) Error!u32 {
    assert(frame.kind == .bound or frame.kind == .param_arg);
    assert(frame.lbind == invalid or frame.lbind < cx.binds.items.len);
    if (cx.cache_check) return lvl_push_bind(self, &cx.binds, frame);
    const entry = try cx.frames.getOrPut(self.gpa, frame);
    if (!entry.found_existing) entry.value_ptr.* = try lvl_push_bind(self, &cx.binds, frame);
    return entry.value_ptr.*;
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

/// Build once before workers borrow the frozen tables. Absence means unproven.
/// Include root wrappers whose static level came from an unsubstituted instance.
pub fn setup_scope_constants(self: anytype) Error!void {
    assert(self.frozen);
    assert(self.consts_ready);
    if (self.store.insts.items.len == 0) return;
    for (0..self.scopes_frozen) |index| {
        const sc: u32 = @intCast(index);
        const scope = self.scopes.items[sc];
        var symbols = self.mod_syms.items[scope.module].valueIterator();
        while (symbols.next()) |sym| {
            if (sym.kind != .def or sym.scope != invalid) continue;
            const d = sym.id;
            const def = self.def_of(d);
            if (def.body == invalid or self.def_params(d).len != 0) continue;
            if (self.def_impure.items[d] or self.def_level.items[d] > 1) continue;
            if (!self.in_instance(sc) and self.def_level.items[d] == 0) continue;
            if (try cacheable_const_def(self, def.body, scope.root)) {
                try self.scope_constants.put(self.gpa, (@as(u64, d) << 32) | sc, {});
            }
        }
    }
}

pub fn is_scope_constant(self: anytype, d: DefId, scope: u32) bool {
    assert(d < self.def_level.items.len);
    assert(scope < self.scopes.items.len);
    if (!self.consts_ready or self.def_impure.items[d]) return false;
    if (self.def_level.items[d] == 0 and !self.in_instance(scope)) return true;
    if (scope >= self.scopes_frozen or self.scope_constants.count() == 0) return false;
    return self.scope_constants.contains((@as(u64, d) << 32) | scope);
}

/// A bounded proof, independent of SANY and TLC's more permissive constant folding.
/// Walk every argument and expand every call. Cycles and large expansions fail closed.
pub fn cacheable_body(
    self: anytype,
    body: NodeId,
    env: u32,
    slots: []const StrId,
) Error!bool {
    return cacheable_body_opts(self, body, env, slots, false);
}

pub fn cacheable_const_def(self: anytype, body: NodeId, env: u32) Error!bool {
    return cacheable_body_opts(self, body, env, &.{}, true);
}

fn cacheable_body_opts(
    self: anytype,
    body: NodeId,
    env: u32,
    slots: []const StrId,
    allow_const_cacheable: bool,
) Error!bool {
    assert(body != invalid);
    if (self.cells.items[env].kind != .root) return false;
    const module = self.scopes.items[self.scope_of(env)].module;
    assert(module < self.mod_syms.items.len);
    var cx: LevelCtx = .{
        .cache_check = true,
        .allow_const_cacheable = allow_const_cacheable,
    };
    defer mem_util.deinit_fields(&cx, self.gpa);
    var lb: u32 = invalid;
    for (slots) |name| lb = try lvl_bind_bound(self, &cx, name, lb);
    try cx.work.append(self.gpa, .{
        .node = body,
        .env = env,
        .mod = module,
        .lbind = lb,
        .under = false,
    });
    for (0..8192) |_| {
        const it = cx.work.pop() orelse return true;
        if (env < self.cells_frozen and it.env >= self.cells_frozen) return false;
        switch (self.node(it.node)) {
            .subexpr, .temporal_quant, .at_val => return false,
            .let_in => |l| if (l.insts.len != 0) return false,
            .op => if (self.any_shadowed_ops != 0) return false,
            else => {},
        }
        try eval_level_step(self, it, &cx);
        if (cx.info.level != 0 or cx.info.impure) return false;
    }
    return false;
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
    return eval_level_impl(self, root, env0, mod0, &.{}, .sany);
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
    const mode: LevelMode = if (tlc_bound) .bound else .normal;
    return eval_level_impl(self, root, env0, mod0, init_params, mode);
}

const LevelMode = enum { normal, bound, sany, check_caps };

/// Track the action-level ceiling through used formals in their caller's context.
pub fn eval_level_impl(
    self: anytype,
    root: NodeId,
    env0: u32,
    mod0: ModuleId,
    init_params: []const ast.Param,
    mode: LevelMode,
) Error!LevelInfo {
    assert(root != invalid);
    assert(mod0 < self.mod_syms.items.len);
    var cx: LevelCtx = .{
        .tlc_bound = mode == .bound,
        .sany = mode == .sany or mode == .check_caps,
        .check_caps = mode == .check_caps,
    };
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
    try walk_levels(self, &cx, 1 << 20);
    return cx.info;
}

fn walk_levels(self: anytype, cx: *LevelCtx, budget: u32) Error!void {
    assert(!cx.cache_check);
    assert(cx.work.items.len == 1);
    for (0..budget) |_| {
        const it = cx.work.pop() orelse return;
        try eval_level_step(self, it, cx);
        if (cx.referenced or cx.info.violation != invalid) return;
    }
    if (cx.work.items.len != 0) return self.pool.fail("Level analysis budget exceeded.", .{});
}

/// The selected export can depend on a substituted declaration through other definitions.
/// Follow actuals only where the corresponding formal occurs, respecting lexical shadowing.
pub fn uses_declaration(self: anytype, d: DefId, m: ModuleId, target: StrId) Error!bool {
    assert(d < self.store.defs.items.len);
    assert(target != invalid);
    var cx: LevelCtx = .{ .sany = true, .watch = target };
    defer mem_util.deinit_fields(&cx, self.gpa);
    var head: u32 = invalid;
    for (self.def_params(d)) |p| head = try lvl_bind_bound(self, &cx, p.name, head);
    const body = self.def_of(d).body;
    if (body == invalid) return false;
    try cx.work.append(self.gpa, .{
        .node = body,
        .env = invalid,
        .mod = m,
        .lbind = head,
        .under = false,
    });
    try walk_levels(self, &cx, 1 << 20);
    return cx.referenced;
}

fn eval_level_step(self: anytype, it: LevelItem, cx: *LevelCtx) Error!void {
    assert(it.node != invalid);
    assert(it.mod < self.mod_syms.items.len);
    switch (self.node(it.node)) {
        .ident => |i| try lvl_note_name(self, it, i.name, i.module_alias, &.{}, cx),
        .apply => |a| {
            const args = self.node_ids(a.args);
            // TLC's `getLevelBound` counts every argument, used by the body or not.
            if (cx.tlc_bound or cx.cache_check) try lvl_push_args(self, it, args, cx);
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
    if (it.capped and l == 3) cx.info.violation = it.node;
    cx.info.level = @max(cx.info.level, if (it.under and l == 2) 1 else l);
}

fn eval_level_extra(self: anytype, it: LevelItem, cx: *LevelCtx) Error!void {
    assert(it.node != invalid);
    assert(it.mod < self.mod_syms.items.len);
    var lb = it.lbind;
    switch (self.node(it.node)) {
        .lambda => |l| {
            // TLC's `getLevelBound` only recurses on OpAppl/LetIn/SubstIn/Label;
            // LAMBDA (`OpDefNode`) hits its default branch and returns level 0.
            if (cx.tlc_bound) return;
            for (AstStore.get_slice(ast.Param, &self.store.params, l.params)) |prm| {
                lb = try lvl_bind_bound(self, cx, prm.name, lb);
            }
            try cx.work.append(self.gpa, lvl_child(it, l.body, lb));
        },
        .temporal_quant => |t| {
            if (it.capped) cx.info.violation = it.node;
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
    if (it.capped and here == 3) cx.info.violation = it.node;
    const cap = if (cx.check_caps) limits.symbol(self, it, cx.binds.items) else .inherit;
    if (cap == .ignored) return;
    const clamped: u8 = if (it.under and here == 2) 1 else here;
    cx.info.level = @max(cx.info.level, clamped);
    var kids: std.ArrayList(NodeId) = .empty;
    defer kids.deinit(self.gpa);
    try self.node_children(it.node, &kids);
    const marks = it.under or is_enabled_node(self, it.node);
    for (kids.items) |k| {
        var item = lvl_child(it, k, it.lbind);
        item.under = marks;
        item.capped = it.capped or cap == .action;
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
        if (cx.cache_check and is_inst) cx.info.impure = true;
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
    if (cx.tlc_bound or cx.check_caps) {
        var local = it;
        local.capped = false;
        try lvl_push_let_defs(self, local, defs, lb, cx);
    }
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
    // Bound analysis visits actuals both at the application and at builtin resolution.
    // Queue each closed argument once so nested calls cost linear work.
    for (args) |a| {
        const child = lvl_child(it, a, it.lbind);
        if (cx.tlc_bound) {
            try lvl_push_dedup(self, cx, child);
        } else {
            try cx.work.append(self.gpa, child);
        }
    }
}

fn lvl_push_dedup(self: anytype, cx: *LevelCtx, next: LevelItem) Error!void {
    assert(next.node != invalid);
    assert(next.lbind == invalid or next.lbind < cx.binds.items.len);
    if (!cx.cache_check and (try cx.seen.getOrPut(self.gpa, next)).found_existing) return;
    try cx.work.append(self.gpa, next);
}

// A recursive call can keep growing the chain even though its static body is unchanged.
// Only cut back edges along the active lexical path. Forcing an actual restores the
// caller's chain, so nested applications such as Id(Id(x)) are independent calls.
fn active_call(cx: *const LevelCtx, it: LevelItem, d: DefId, denv: u32) bool {
    assert(d != invalid);
    var id = it.lbind;
    while (id != invalid) {
        const b = cx.binds.items[id];
        const parent = if (b.kind == .param_arg) b.lbind else b.next;
        assert(parent == invalid or parent < id);
        if (b.callee == d and b.callee_env == denv and b.under == it.under) return true;
        id = parent;
    }
    return false;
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

fn lvl_builtin(
    self: anytype,
    it: LevelItem,
    bid: stdlib.Fn,
    args: []const NodeId,
    cx: *LevelCtx,
) Error!u8 {
    assert(it.node != invalid);
    assert(!cx.sany or !cx.cache_check);
    if (cx.cache_check) {
        const flags = op_registry.spec_of(bid).flags;
        const ok_pure = if (cx.allow_const_cacheable)
            flags.const_cacheable
        else
            flags.pure and flags.parallel_safe;
        if (!ok_pure or bid == .tlc_defer or bid == .tlc_model_value) return 1;
    }
    if (is_impure(bid)) cx.info.impure = true;
    // In TLC.tla, Print(out, val) == val and PrintT(out) == TRUE. SANY assigns
    // zero weight to out. Evaluation and cache checks still depend on that argument.
    const skip = cx.sany and (bid == .print_t or bid == .print) and args.len != 0;
    var call = it;
    if (cx.check_caps and limits.builtin(bid)) call.capped = true;
    try lvl_push_args(self, call, args[@intFromBool(skip)..], cx);
    return if (bid == .tlc_get and !cx.sany) lvl_tlc_get_level(self, args) else 0;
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
        const bi = self.builtin_names.get(name) orelse builtin_index(self.name_text(name));
        if (bi) |b| return lvl_builtin(self, it, stdlib.table[b].info.id, args, cx);
        try lvl_push_args(self, it, args, cx);
        return 0;
    };
    if (name == cx.watch and (s.kind == .constant or s.kind == .variable)) {
        cx.referenced = true;
    }
    if (s.kind == .def and self.def_of(s.id).inst_id == invalid) {
        const dmod = self.def_module.items[s.id];
        const m_eff = if (dmod != invalid) dmod else mod;
        return lvl_call_def(self, it, s.id, invalid, m_eff, invalid, args, cx);
    }
    if (s.kind == .builtin) return lvl_builtin(self, it, stdlib.table[s.id].info.id, args, cx);
    try lvl_push_args(self, it, args, cx);
    return if (s.kind == .variable) 1 else 0;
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
    const params = self.def_params(d);
    // TLC `getLevelBound` treats bare higher-order args (`OpArgNode`) as level 0.
    if (cx.tlc_bound and params.len > 0 and args.len == 0) return 0;
    if (self.def_impure.items[d]) cx.info.impure = true;
    if (def.body == invalid) {
        if (cx.cache_check) return 1;
        try lvl_push_args(self, it, args, cx);
        return self.def_level.items[d];
    }
    if (!cx.cache_check and !cx.tlc_bound and args.len > 0 and active_call(cx, it, d, denv)) {
        // Recursive parameters have unit weight. Join their actuals with the definition
        // level being computed by setup_levels instead of unfolding indefinitely.
        try lvl_push_args(self, it, args, cx);
        return self.def_level.items[d];
    }
    var lb = base_lb;
    if (cx.cache_check or (params.len == args.len and args.len > 0)) {
        for (params, 0..) |prm, index| {
            // Args are queued; `cache_check` and TLC `getLevelBoundAppl` keep formals bound.
            if (cx.cache_check or cx.tlc_bound) {
                lb = try lvl_bind_bound(self, cx, prm.name, lb);
                continue;
            }
            lb = try intern_frame(self, cx, .{
                .kind = .param_arg,
                .callee = d,
                .callee_env = denv,
                .under = it.under,
                .name = prm.name,
                .next = lb,
                .node = args[index],
                .env = it.env,
                .mod = it.mod,
                .lbind = it.lbind,
            });
        }
    } else {
        try lvl_push_args(self, it, args, cx);
        assert(d < self.def_level.items.len);
        const local_env = denv != invalid and self.cells.items[denv].kind != .root;
        // The fixed point ignores INSTANCE substitutions. Revisit wrappers in the
        // assumption's lexical scope, including root definitions calling M!Op.
        const walk_body = cx.sany or cx.tlc_bound or base_lb != invalid or local_env or it.under or
            (denv != invalid and self.in_instance(self.scope_of(denv))) or
            (denv == invalid and self.def_level.items[d] == 0);
        if (!walk_body) return self.def_level.items[d];
    }
    try lvl_push_dedup(self, cx, .{
        .node = def.body,
        .env = denv,
        .mod = dmod,
        .lbind = lb,
        .under = it.under,
        .capped = it.capped,
    });
    return 0;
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
    assert(name != invalid);
    const first_cell = self.cells.items.len;
    const res = self.resolve_ref(name, alias, it.env, args) catch |err| switch (err) {
        error.EvalFailed => {
            if (cx.cache_check) return 1;
            try lvl_push_args(self, it, args, cx);
            return 0;
        },
        else => |e| return e,
    };
    // SubstIn starts at the body's SANY level. Replacing a variable with a
    // constant may change its value, but cannot lower that floor.
    if (cx.sany and alias == invalid) {
        if (self.lookup_sym_with_parent(it.mod, name)) |sym| {
            if (sym.kind == .variable) cx.info.level = @max(cx.info.level, 1);
        }
    }
    if (cx.cache_check and res.skip != 0) return 1;
    if (res.skip > 0 and !cx.sany) try lvl_push_args(self, it, args[0..res.skip], cx);
    if (res.skip > 0 and cx.sany and it.lbind != invalid) {
        // INSTANCE formals are lazy cells. Restore the lexical caller only when the
        // selected definition actually demands an argument through its substitution.
        for (first_cell..self.cells.items.len) |i| {
            const c = self.cells.items[i];
            if (c.kind == .thunk and c.b == it.env) {
                try cx.captures.put(self.gpa, @intCast(i), it.lbind);
            }
        }
    }
    const rest = args[res.skip..];
    switch (res.kind) {
        .sym => return lvl_scoped_sym(self, it, res, alias != invalid, rest, cx),
        .builtin => {
            if (cx.cache_check and self.builtin_over.contains(res.builtin)) return 1;
            return lvl_builtin(self, it, stdlib.table[res.builtin].info.id, rest, cx);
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
                .capped = it.capped,
            });
            return 0;
        },
        .local => return lvl_local_cell(self, it, res.cell, rest, cx),
        .value, .missing => {
            if (cx.cache_check and res.kind == .missing) return 1;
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
                if (cx.cache_check and ov.builtin != invalid) return 1;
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
    if (cx.cache_check) {
        if (c.kind != .val or self.pool.has_lazy(c.a)) return 1;
        return 0;
    }
    switch (c.kind) {
        .thunk, .op_lambda, .op_subexpr => {
            try lvl_push_args(self, it, rest, cx);
            const cm = self.scopes.items[self.scope_of(c.b)].module;
            try lvl_push_dedup(self, cx, .{
                .node = c.a,
                .env = c.b,
                .mod = cm,
                .lbind = cx.captures.get(cell) orelse invalid,
                .under = it.under,
                .capped = it.capped,
            });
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
        .capped = it.capped,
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
                .capped = it.capped,
            });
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

test "an exhausted level walk cannot certify a constant" {
    var model: @import("eval_tests_a.zig").TestModel = undefined;
    const b = try model.init();
    const root = b.op(.eq, &.{ b.id("x"), b.int(0) });
    const m = b.module_with("Budget", .{ .vars = &.{"x"} });
    try model.start(m);
    defer model.deinit(true);
    var cx: LevelCtx = .{};
    defer mem_util.deinit_fields(&cx, std.testing.allocator);
    try cx.work.append(std.testing.allocator, .{
        .node = root,
        .env = invalid,
        .mod = m,
        .lbind = invalid,
        .under = false,
    });
    try std.testing.expectError(error.EvalFailed, walk_levels(&model.env, &cx, 1));
    try std.testing.expect(cx.work.items.len != 0);
}
