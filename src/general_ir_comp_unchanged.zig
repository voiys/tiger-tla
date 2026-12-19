//! Compiler UNCHANGED, sub-actions, thunk unwrapping and EXCEPT match.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const invalid = intern.invalid_id;
const value = @import("value.zig");
const none = value.none;
const ir_types = @import("general_ir_types.zig");
const Op = ir_types.Op;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const max_inline_depth = ir_common.max_inline_depth;
const max_rec_defs = ir_common.max_rec_defs;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const LexBind = ir_comp_ctx.LexBind;
const TaskKind = ir_comp_ctx.TaskKind;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;

pub fn push_captured_eval_task(self: *Compiler, lb: LexBind, span: NodeId) error{OutOfMemory}!bool {
    assert(span != invalid);
    assert(lb.kind == .slot or lb.kind == .const_val or lb.kind == .thunk);
    switch (lb.kind) {
        .slot => try self.push_task(.{
            .kind = .emit_load_local,
            .node = span,
            .slot = lb.slot,
        }),
        .const_val => {
            const ci = (try self.intern_const(lb.val)) orelse return false;
            try self.push_task(.{ .kind = .emit_load_const, .node = span, .slot = ci });
        },
        .thunk => {
            if (self.inline_depth >= max_inline_depth) return false;
            self.inline_depth += 1;
            try self.push_task(.{ .kind = .pop_depth });
            try self.push_at(.expr, lb.node, lb.env, false, lb.bind_base);
        },
        else => unreachable,
    }
    return true;
}

pub fn compile_expr_enabled(
    self: *Compiler,
    ti: usize,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    assert(self.env.node(t.node) == .op);
    if (t.primed or args.len != 1 or self.env.var_count() > max_mask_vars or
        self.rec_defs.items.len >= max_rec_defs)
    {
        self.aborted = true;
        return;
    }
    const mi = self.note_mask(MaskAnalyzer.analyze(self.env, args[0], t.env, true));
    if (!mi.parallel_safe) {
        self.aborted = true;
        return;
    }
    if (mi.closed and mi.read_nxt == 0 and
        self.can_inline_enabled_guard(args[0], t.env, t.bind_limit))
    {
        self.tasks.items[ti] = t.child(.{
            .kind = .enabled_guard,
            .node = args[0],
            .primed = false,
        });
        return;
    }
    if (t.env >= self.env.cells_frozen) {
        self.aborted = true;
        return;
    }
    const caps = self.collect_captured_binds(args[0], t.bind_limit, 4, invalid) orelse {
        self.aborted = true;
        return;
    };
    const idx: u16 = @intCast(self.rec_defs.items.len);
    try self.rec_defs.append(self.gpa, .{
        .kind = .enabled_act,
        .node = args[0],
        .env = t.env,
        .arity = caps.count,
        .param_names = caps.names,
    });
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_eval_enabled,
        .node = t.node,
        .slot = idx,
        .aux1 = caps.count,
    });
    var k: usize = caps.count;
    while (k > 0) {
        k -= 1;
        if (!(try self.push_captured_eval_task(caps.binds[k], t.node))) {
            self.aborted = true;
            return;
        }
    }
}

pub fn try_compile_set_enum_subseteq(
    self: *Compiler,
    ti: usize,
    lhs: NodeId,
    rhs: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(lhs != invalid);
    assert(rhs != invalid);
    const t = self.tasks.items[ti];
    const le = self.env.node(lhs);
    if (le != .op or le.op.kind != .set_enum) return false;
    const elems = self.env.node_ids(le.op.args);
    if (elems.len == 0 or elems.len > 4) return false;
    if (t.step == 0) {
        try self.step_push(ti, 1, t, .{ .kind = .expr, .node = rhs, .lazy = true });
        var k = elems.len;
        while (k > 0) {
            k -= 1;
            try self.push_child(t, .{ .kind = .expr, .node = elems[k] });
        }
        return true;
    }
    _ = self.tasks.pop();
    _ = try self.emit(.{ .op = .set_enum_subseteq, .a = @intCast(elems.len) }, t.node);
    return true;
}

const UnchSub = struct { node: NodeId, env: u32, bl: u16 };

pub fn unwrap_unch_sub(self: *Compiler, n0: NodeId, env0: u32, bl0: u16) UnchSub {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    var cur: UnchSub = .{ .node = n0, .env = env0, .bl = bl0 };
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        switch (self.env.node(cur.node)) {
            .label => |lb| cur.node = lb.body,
            .ident => |id| {
                if (id.module_alias == invalid) {
                    if (self.lookup_bind(id.name, cur.bl)) |lb| {
                        if (lb.kind != .thunk) break;
                        cur = .{ .node = lb.node, .env = lb.env, .bl = lb.bind_base };
                        continue;
                    }
                }
                const res = self.resolve_ref_or_flag(id.name, id.module_alias, cur.env, &.{}) orelse
                    break;
                if (res.kind == .expr) {
                    cur = .{ .node = res.node, .env = res.env, .bl = 0 };
                } else if (res.kind == .sym and res.sym.kind == .def and
                    !self.env.def_over.contains(res.sym.id))
                {
                    const d = self.env.def_of(res.sym.id);
                    if (d.body == invalid or d.is_recursive or
                        self.env.def_impure.items[res.sym.id] or
                        self.env.def_params(res.sym.id).len != 0) break;
                    cur = .{
                        .node = d.body,
                        .env = self.env.scopes.items[res.scope].root,
                        .bl = 0,
                    };
                } else break;
            },
            else => break,
        }
    }
    return cur;
}

pub fn emit_unch_plain_vars(
    self: *Compiler,
    pvars: []const u16,
    has_prefix: bool,
    span: NodeId,
) error{OutOfMemory}!void {
    assert(pvars.len > 0);
    assert(pvars.len <= 16);
    assert(span != invalid);
    var jpcs: [16]u32 = undefined;
    var nj: usize = 0;
    for (pvars, 0..) |vi, k| {
        if (has_prefix or k > 0) {
            jpcs[nj] = try self.emit(.{ .op = .jmp_false_keep }, span);
            nj += 1;
        }
        _ = try self.emit(.{ .op = .eq_cur_nxt_var, .a = vi }, span);
    }
    const end_pc = self.rel_pc();
    for (jpcs[0..nj]) |jpc| self.code.items[jpc].a = end_pc;
}

pub fn try_compile_unch_split(self: *Compiler, ti: usize, sub: UnchSub) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(sub.node != invalid);
    if (self.is_action_unit) return false;
    const t = self.tasks.items[ti];
    if (self.as_cur_var_id(sub.node, sub.env, sub.bl)) |vi| {
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .eq_cur_nxt_var, .a = @intCast(vi) }, t.node);
        return true;
    }
    const op = switch (self.env.node(sub.node)) {
        .op => |o| if (o.kind == .tuple) o else return false,
        else => return false,
    };
    const args = self.env.node_ids(op.args);
    if (args.len == 0 or args.len > 16) return false;
    var pvars: [16]u16 = undefined;
    var p_len: usize = 0;
    var other: [16]NodeId = undefined;
    var o_len: usize = 0;
    for (args) |arg| {
        if (self.as_cur_var_id(arg, sub.env, sub.bl)) |vi| {
            pvars[p_len] = @intCast(vi);
            p_len += 1;
        } else {
            other[o_len] = arg;
            o_len += 1;
        }
    }
    if (p_len == 0 and o_len != 1) return false;
    if (o_len == 0) {
        _ = self.tasks.pop();
        try self.emit_unch_plain_vars(pvars[0..p_len], false, t.node);
        return true;
    }
    if (t.step == 0 or t.step == 1) {
        if (t.step == 1 and o_len >= 2) {
            _ = try self.emit(.{ .op = .mk_tuple, .a = @intCast(o_len) }, t.node);
        }
        self.tasks.items[ti].step = t.step + 1;
        var k = o_len;
        while (k > 0) {
            k -= 1;
            try self.push_at(.expr, other[k], sub.env, t.step == 1, sub.bl);
        }
        return true;
    }
    _ = self.tasks.pop();
    if (o_len >= 2) _ = try self.emit(.{ .op = .mk_tuple, .a = @intCast(o_len) }, t.node);
    _ = try self.emit(.{ .op = .eq }, t.node);
    if (p_len > 0) try self.emit_unch_plain_vars(pvars[0..p_len], true, t.node);
    return true;
}

pub fn compile_expr_unchanged(self: *Compiler, ti: usize, sub: NodeId) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(sub != invalid);
    const t = self.tasks.items[ti];
    if (!self.allow_nxt_reads or t.primed) {
        self.aborted = true;
        return;
    }
    const uw = self.unwrap_unch_sub(sub, t.env, t.bind_limit);
    if (try self.try_compile_unch_split(ti, uw)) return;
    switch (t.step) {
        0 => {
            try self.step_push(ti, 1, t, .{ .kind = .expr, .node = sub, .primed = false });
        },
        1 => {
            try self.step_push(ti, 2, t, .{ .kind = .expr, .node = sub, .primed = true });
        },
        else => {
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .eq }, t.node);
        },
    }
}

pub fn resolve_pure_def_override(
    self: *const Compiler,
    d0: DefId,
    scope0: u32,
) ?struct { d: DefId, scope: u32 } {
    assert(d0 < self.env.store.defs.items.len);
    assert(scope0 < self.env.scopes.items.len);
    var d = d0;
    var scope = scope0;
    var hops: u8 = 0;
    while (hops < 16) : (hops += 1) {
        if (self.env.def_impure.items[d]) return null;
        const ov = self.env.def_over.get(d) orelse break;
        if (ov.val != none or ov.def == invalid or ov.table_len > 0 or
            ov.builtin != invalid) return null;
        d = ov.def;
        scope = self.env.over_scope(ov);
    } else return null;
    return .{ .d = d, .scope = scope };
}

pub fn compile_sub_act_common(
    self: *Compiler,
    ti: usize,
    act_node: NodeId,
    var_node: NodeId,
    is_action: bool,
    is_box: bool,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(act_node != invalid);
    assert(var_node != invalid);
    const t = self.tasks.items[ti];
    switch (t.step) {
        0 => {
            // TLC defines [A]_v as A \/ v' = v and evaluates A first on every step.
            // Evaluating v' = v first would mask runtime errors in A on stuttering steps
            // (or unconditionally when v is constant, e.g. [][A]_FALSE).
            const ak: TaskKind = if (is_action) .action else .expr;
            try self.step_push(ti, 1, t, .{ .kind = ak, .node = act_node, .primed = false });
        },
        1 => {
            if (!is_action) {
                const jop: Op = if (is_box) .jmp_true_keep else .jmp_false_keep;
                self.tasks.items[ti].aux1 = try self.emit(.{ .op = jop }, t.node);
            }
            try self.step_push(ti, 2, t, .{ .kind = .expr, .node = var_node, .primed = false });
        },
        2 => {
            try self.step_push(ti, 3, t, .{ .kind = .expr, .node = var_node, .primed = true });
        },
        else => {
            _ = try self.emit(.{ .op = if (is_box) .eq else .ne }, t.node);
            if (is_action) {
                _ = try self.emit(.{ .op = .guard_check }, t.node);
            } else {
                self.code.items[t.aux1].a = self.rel_pc();
            }
            _ = self.tasks.pop();
        },
    }
}

pub fn compile_expr_sub_act(
    self: *Compiler,
    ti: usize,
    act_node: NodeId,
    var_node: NodeId,
    is_box: bool,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(act_node != invalid);
    assert(var_node != invalid);
    if (!self.allow_nxt_reads or self.tasks.items[ti].primed) {
        self.aborted = true;
        return;
    }
    return self.compile_sub_act_common(ti, act_node, var_node, false, is_box);
}

pub const InFilter = struct {
    bound: ast.Bound,
    pred: NodeId,
    set_env: u32,
    set_bind: u16,
};

pub const SetFilterRef = struct {
    node: NodeId,
    env: u32,
    bl: u16,
};

pub fn unwrap_thunk_impl(
    self: *const Compiler,
    comptime skip_labels: bool,
    n0: NodeId,
    env0: u32,
    bl0: u16,
) ?SetFilterRef {
    return self.unwrap_chain(skip_labels, true, 8, n0, env0, bl0);
}

pub fn unwrap_chain(
    self: *const Compiler,
    comptime skip_labels: bool,
    comptime strict: bool,
    comptime max_hops: u8,
    n0: NodeId,
    env0: u32,
    bl0: u16,
) ?SetFilterRef {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(bl0 <= self.binds.items.len);
    var n = n0;
    var env = env0;
    var bl = bl0;
    var hops: u8 = 0;
    while (hops < max_hops) : (hops += 1) {
        if (comptime skip_labels) {
            while (self.env.node(n) == .label) n = self.env.node(n).label.body;
        }
        const id = switch (self.env.node(n)) {
            .ident => |i| i,
            else => return .{ .node = n, .env = env, .bl = bl },
        };
        if (id.module_alias != invalid) return .{ .node = n, .env = env, .bl = bl };
        if ((strict or bl != 0)) {
            if (self.lookup_bind(id.name, bl)) |lb| {
                const bad_thunk = !strict and (lb.node == invalid or lb.env == invalid);
                if (lb.kind != .thunk or bad_thunk) {
                    return if (strict) null else .{ .node = n, .env = env, .bl = bl };
                }
                n = lb.node;
                env = lb.env;
                bl = lb.bind_base;
                continue;
            }
        }
        const res = self.env.resolve_ref(id.name, invalid, env, &.{}) catch {
            return .{ .node = n, .env = env, .bl = bl };
        };
        if (res.kind != .local) return .{ .node = n, .env = env, .bl = bl };
        const cell = self.env.cells.items[res.cell];
        if (cell.kind == .thunk and (strict or cell.a != invalid)) {
            n = cell.a;
            env = cell.b;
            bl = 0;
            continue;
        }
        if (cell.kind == .let_val) {
            const def = self.env.def_of(cell.a);
            if (def.body != invalid and !def.is_recursive and
                !self.env.def_impure.items[cell.a] and self.env.def_params(cell.a).len == 0)
            {
                n = def.body;
                env = cell.b;
                bl = 0;
                continue;
            }
        }
        return if (strict) null else .{ .node = n, .env = env, .bl = bl };
    }
    return if (strict) null else .{ .node = n, .env = env, .bl = bl };
}

pub fn unwrap_thunk(self: *const Compiler, n0: NodeId, env0: u32, bl0: u16) ?SetFilterRef {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(bl0 <= self.binds.items.len);
    return self.unwrap_thunk_impl(false, n0, env0, bl0);
}

pub fn unwrap_thunk_or_let(self: *const Compiler, n0: NodeId, env0: u32, bl0: u16) ?SetFilterRef {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(bl0 <= self.binds.items.len);
    return self.unwrap_thunk_impl(true, n0, env0, bl0);
}

pub fn is_empty_set_lit(self: *const Compiler, n0: NodeId, env0: u32, bl0: u16) bool {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(bl0 <= self.binds.items.len);
    const u = self.unwrap_thunk_or_let(n0, env0, bl0) orelse return false;
    return switch (self.env.node(u.node)) {
        .op => |o| o.kind == .set_enum and o.args.len == 0,
        else => false,
    };
}

const DefBody = struct { body: NodeId, scope: u32 };

/// Resolves identifier node `u` to the body of the pure, non-recursive, uncached nullary
/// definition it names (following operator overrides), else null.
pub fn resolve_nullary_def_body(self: *Compiler, u: SetFilterRef) ?DefBody {
    assert(u.node != invalid);
    assert(u.env < self.env.cells.items.len);
    assert(u.bl <= self.binds.items.len);
    const id = switch (self.env.node(u.node)) {
        .ident => |i| i,
        else => return null,
    };
    const res = self.resolve_ref_or_flag(id.name, id.module_alias, u.env, &.{}) orelse
        return null;
    if (res.kind != .sym or res.sym.kind != .def) return null;
    const ov_res = self.resolve_pure_def_override(res.sym.id, res.scope) orelse return null;
    const d = ov_res.d;
    const scope = ov_res.scope;
    const def = self.env.def_of(d);
    if (def.body == invalid or def.is_recursive or self.env.def_params(d).len != 0) return null;
    const key = (@as(u64, d) << 32) | scope;
    if (self.env.def_cache.get(key) != null) return null;
    return .{ .body = def.body, .scope = scope };
}

pub fn resolve_direct_set_filter(self: *Compiler, n0: NodeId, env0: u32, bl0: u16) ?SetFilterRef {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(bl0 <= self.binds.items.len);
    const u = self.unwrap_thunk_or_let(n0, env0, bl0) orelse return null;
    if (self.env.node(u.node) == .set_filter) {
        const sf = self.env.node(u.node).set_filter;
        if (!sf.bound.is_tuple and sf.bound.names.len == 1 and sf.bound.set_node != invalid) {
            return u;
        }
        return null;
    }
    const dn = self.resolve_nullary_def_body(u) orelse return null;
    var body = dn.body;
    while (self.env.node(body) == .label) body = self.env.node(body).label.body;
    if (self.env.node(body) != .set_filter) return null;
    const sf = self.env.node(body).set_filter;
    if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid) {
        return null;
    }
    return .{ .node = body, .env = self.env.scopes.items[dn.scope].root, .bl = 0 };
}

pub fn try_compile_set_empty_apply(
    self: *Compiler,
    ti: usize,
    set_arg: NodeId,
    env0: u32,
    bl0: u16,
    want_eq: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(set_arg != invalid);
    assert(env0 < self.env.cells.items.len);
    if (self.inline_depth >= max_inline_depth) return false;
    const tgt = self.resolve_apply_filter_target(set_arg, env0, bl0) orelse return false;
    const br = (try self.push_thunk_binds(
        self.env.def_params(tgt.def_id),
        tgt.args,
        tgt.base_bind,
        tgt.arg_env,
        tgt.arg_bl,
    )) orelse return false;
    _ = self.tasks.pop();
    try self.push_apply_cleanup(br.base);
    try self.push_task(.{
        .kind = .set_empty_cmp,
        .node = tgt.body,
        .env = tgt.body_env,
        .bind_limit = br.head,
        .aux1 = @intFromBool(want_eq),
    });
    return true;
}

const ExceptEqMatch = struct {
    vi: u16,
    key: NodeId,
    rhs: NodeId,
    mode: u8,
};

pub fn match_except1_rhs(
    self: *Compiler,
    val: NodeId,
    env: u32,
    bl: u16,
) ?struct { rhs: NodeId, mode: u8 } {
    assert(val != invalid);
    assert(env < self.env.cells.items.len);
    if (!self.expr_uses_at(val)) {
        if (!self.is_trivial_total_expr(val, env, bl)) return null;
        return .{ .rhs = val, .mode = 0 };
    }
    const op = switch (self.env.node(val)) {
        .op => |o| o,
        else => return null,
    };
    const oargs = self.env.node_ids(op.args);
    if (oargs.len != 2) return null;
    if (op.kind == .add) {
        if (self.env.node(oargs[0]) == .at_val and !self.expr_uses_at(oargs[1]) and
            self.is_trivial_total_expr(oargs[1], env, bl))
        {
            return .{ .rhs = oargs[1], .mode = 1 };
        }
        if (self.env.node(oargs[1]) == .at_val and !self.expr_uses_at(oargs[0]) and
            self.is_trivial_total_expr(oargs[0], env, bl))
        {
            return .{ .rhs = oargs[0], .mode = 1 };
        }
    } else if (op.kind == .sub) {
        if (self.env.node(oargs[0]) == .at_val and !self.expr_uses_at(oargs[1]) and
            self.is_trivial_total_expr(oargs[1], env, bl))
        {
            return .{ .rhs = oargs[1], .mode = 2 };
        }
    }
    return null;
}

pub fn match_single_except1(
    self: *Compiler,
    ex: anytype,
    env: u32,
    bl: u16,
) ?struct { key: NodeId, rhs: NodeId, mode: u8 } {
    assert(ex.base != invalid);
    assert(env < self.env.cells.items.len);
    const ups = self.slice_exc_ups(ex.updates);
    if (ups.len != 1) return null;
    const path = self.slice_exc_paths(ups[0].path);
    if (path.len != 1 or path[0].is_field or path[0].key_node == invalid) return null;
    const m = self.match_except1_rhs(ups[0].value, env, bl) orelse return null;
    return .{ .key = path[0].key_node, .rhs = m.rhs, .mode = m.mode };
}

pub fn match_eq_nxt_var_except1(
    self: *Compiler,
    var_side: NodeId,
    exc_side: NodeId,
    env: u32,
    bl: u16,
) ?ExceptEqMatch {
    assert(var_side != invalid);
    assert(exc_side != invalid);
    const vi = self.as_primed_var_id(var_side, env, bl) orelse return null;
    const ex = switch (self.env.node(exc_side)) {
        .except => |e| e,
        else => return null,
    };
    if ((self.as_cur_var_id(ex.base, env, bl) orelse return null) != vi) return null;
    const m = self.match_single_except1(ex, env, bl) orelse return null;
    return .{ .vi = @intCast(vi), .key = m.key, .rhs = m.rhs, .mode = m.mode };
}
