//! Compiler quantifier hoisted guards, one-point rule and quant loops.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const none = value.none;
const ir_match = @import("general_ir_match.zig");
const is_plain_ident = ir_match.is_plain_ident;
const ir_types = @import("general_ir_types.zig");
const Op = ir_types.Op;
const general_ir = @import("general_ir.zig");
const eval_const_node = general_ir.eval_const_node;
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const QuantHoistGuard = ir_comp_ctx.QuantHoistGuard;
const Task = ir_comp_ctx.Task;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const str_in_slice = Compiler.str_in_slice;

/// Node shapes `is_error_free_walk` accepts: hoistable guards, primed values or unprimed values.
pub const WalkMode = enum { guard, val, unprimed_val };

/// Walks `root` accepting only error-free nodes: the hoistable guard shapes for `.guard`, else the
/// value shapes (`tuple` / `{}` / `{x}` over error-free identifiers and literals, plus `prime`
/// for `.val`).
pub fn is_error_free_walk(
    self: *const Compiler,
    comptime mode: WalkMode,
    root: NodeId,
    root_env: u32,
    forbid: []const StrId,
    bind_limit: u16,
) error{OutOfMemory}!bool {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    const guard = mode == .guard;
    if (guard) switch (self.env.node(root)) {
        .op => |o| switch (o.kind) {
            .eq, .ne, .unchanged, .lt, .le, .gt, .ge, .not_op, .and_op, .conj_list => {},
            else => return false,
        },
        .ident => {},
        else => return false,
    };
    const Frame = struct { node: NodeId, env: u32 };
    var stk: [if (guard) 64 else 32]Frame = undefined;
    var sp: usize = 1;
    stk[0] = .{ .node = root, .env = root_env };
    var steps: u32 = 0;
    while (sp > 0 and steps < (if (guard) 96 else 48)) : (steps += 1) {
        sp -= 1;
        const fr = stk[sp];
        switch (self.env.node(fr.node)) {
            .bool_lit, .int_lit, .str_lit => {},
            .ident => |id| {
                var dn: NodeId = invalid;
                var de: u32 = 0;
                if (!try self.is_error_free_ident(id, fr.env, forbid, bind_limit, &dn, &de)) {
                    return false;
                }
                if (dn != invalid) {
                    if (sp >= stk.len) return false;
                    stk[sp] = .{ .node = dn, .env = de };
                    sp += 1;
                }
            },
            .op => |o| {
                const args = self.env.node_ids(o.args);
                const safe = switch (mode) {
                    .guard => is_safe_hoist_op(o.kind),
                    .val => o.kind == .prime or o.kind == .tuple or
                        (o.kind == .set_enum and args.len <= 1),
                    .unprimed_val => o.kind == .tuple or
                        (o.kind == .set_enum and args.len <= 1),
                };
                if (!safe) return false;
                if (sp + args.len > stk.len) return false;
                for (args) |a| {
                    stk[sp] = .{ .node = a, .env = fr.env };
                    sp += 1;
                }
            },
            else => return false,
        }
    }
    return sp == 0;
}

pub fn is_error_free_hoist_guard(
    self: *const Compiler,
    root: NodeId,
    root_env: u32,
    forbid: []const StrId,
    bind_limit: u16,
) error{OutOfMemory}!bool {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    assert(bind_limit <= self.binds.items.len);
    return self.is_error_free_walk(.guard, root, root_env, forbid, bind_limit);
}

pub fn collect_quant_hoist_guards(
    self: *const Compiler,
    guard_root: NodeId,
    root_env: u32,
    bind_limit: u16,
    forbid_init: []const StrId,
    out: *[4]QuantHoistGuard,
) error{OutOfMemory}!u8 {
    assert(guard_root != invalid);
    assert(root_env < self.env.cells.items.len);
    const Work = struct { node: NodeId, env: u32, bl: u16 };
    var work: [32]Work = undefined;
    var wp: usize = 1;
    work[0] = .{ .node = guard_root, .env = root_env, .bl = bind_limit };
    var forbid: [32]StrId = undefined;
    var nf: usize = @min(forbid_init.len, forbid.len);
    @memcpy(forbid[0..nf], forbid_init[0..nf]);
    var ng: u8 = 0;
    var steps: u32 = 0;
    while (wp > 0 and ng < out.len and steps < 64) : (steps += 1) {
        wp -= 1;
        const w = work[wp];
        switch (self.env.node(w.node)) {
            .op => |o| {
                if (o.kind == .and_op or o.kind == .conj_list) {
                    const args = self.env.node_ids(o.args);
                    var k: usize = args.len;
                    while (k > 0 and wp < work.len) {
                        k -= 1;
                        work[wp] = .{ .node = args[k], .env = w.env, .bl = w.bl };
                        wp += 1;
                    }
                    continue;
                }
            },
            .let_in => |l| {
                if (l.insts.len == 0 and wp < work.len) {
                    const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, l.defs);
                    if (nf + dids.len <= forbid.len) {
                        for (dids) |did| {
                            forbid[nf] = self.env.def_of(did).name;
                            nf += 1;
                        }
                        work[wp] = .{ .node = l.body, .env = w.env, .bl = w.bl };
                        wp += 1;
                        continue;
                    }
                }
            },
            .ident, .apply => {
                if (try self.push_hoist_def_body(w, &forbid, &nf, &work, &wp)) {
                    continue;
                }
            },
            else => {},
        }
        if (try self.is_error_free_hoist_guard(w.node, w.env, forbid[0..nf], w.bl)) {
            out[ng] = .{ .node = w.node, .env = w.env, .bind_limit = w.bl };
            ng += 1;
        } else break;
    }
    return ng;
}

pub fn push_hoist_def_body(
    self: *const Compiler,
    w: anytype,
    forbid: *[32]StrId,
    nf: *usize,
    work: anytype,
    wp: *usize,
) error{OutOfMemory}!bool {
    const nid: NodeId = w.node;
    const env_id: u32 = w.env;
    const bl: u16 = w.bl;
    assert(nid != invalid);
    assert(env_id < self.env.cells.items.len);
    if (wp.* >= work.len) return false;
    const nm, const alias, const args = switch (self.env.node(nid)) {
        .ident => |i| .{ i.name, i.module_alias, @as([]const NodeId, &.{}) },
        .apply => |a| .{ a.op_name, a.module_alias, self.env.node_ids(a.args) },
        else => return false,
    };
    if (alias != invalid or str_in_slice(forbid[0..nf.*], nm)) return false;
    if (bl != 0 and self.lookup_bind(nm, bl) != null) return false;
    const res = self.env.resolve_ref(nm, alias, env_id, args) catch |err|
        return false_unless_oom(err);
    if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) return false;
    const d = self.env.def_of(res.sym.id);
    const prms = self.env.def_params(res.sym.id);
    if (d.is_recursive or d.body == invalid or prms.len != args.len or
        self.env.def_impure.items[res.sym.id]) return false;
    if (nf.* + prms.len > forbid.len) return false;
    for (prms) |p| {
        if (p.arity != 0) return false;
        forbid[nf.*] = p.name;
        nf.* += 1;
    }
    work[wp.*] = .{ .node = d.body, .env = self.env.scopes.items[res.scope].root, .bl = 0 };
    wp.* += 1;
    return true;
}

pub fn is_safe_hoist_bound_set(
    self: *Compiler,
    set_node: NodeId,
    env_id: u32,
) error{OutOfMemory}!bool {
    assert(set_node != invalid);
    assert(env_id < self.env.cells.items.len);
    if (!self.allow_const_fold) return false;
    const smi = self.note_mask(MaskAnalyzer.analyze(self.env, set_node, env_id, false));
    if (!smi.parallel_safe or !smi.closed or !smi.pure_total or
        smi.read_cur != 0 or smi.read_nxt != 0) return false;
    const raw = (try eval_const_node(self.env, set_node, env_id)) orelse return false;
    const pool = &self.env.pool;
    if (!pool.is_set(raw) or !pool.enumerable(raw)) return false;
    const sz = (pool.finite_size(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            pool.err_msg.clearRetainingCapacity();
            return false;
        },
    }) orelse return false;
    return sz > 0 and sz <= value.tlc_int_max;
}

pub fn peel_quant_bounds(
    self: *Compiler,
    is_forall: bool,
    bounds: []const ast.Bound,
    body: NodeId,
    env_id: u32,
    forbid: *[16]StrId,
    nf: *usize,
) error{OutOfMemory}!?NodeId {
    assert(body != invalid);
    assert(env_id < self.env.cells.items.len);
    var cur_bounds = bounds;
    var cur_body = body;
    var depth: u8 = 0;
    while (depth < 3) : (depth += 1) {
        for (cur_bounds) |b| {
            if (b.set_node == invalid or
                !try self.is_safe_hoist_bound_set(b.set_node, env_id)) return null;
            const nms = self.env.str_ids(b.names);
            if (nf.* + nms.len > forbid.len) return null;
            for (nms) |nm| {
                forbid[nf.*] = nm;
                nf.* += 1;
            }
        }
        switch (self.env.node(cur_body)) {
            .quant => |q| if (q.is_forall == is_forall) {
                cur_bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds);
                cur_body = q.body;
                continue;
            },
            else => {},
        }
        break;
    }
    return cur_body;
}

pub fn try_compile_quant_hoisted_guard(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (t.primed or t.aux4 != 0) return false;
    var forbid: [16]StrId = undefined;
    var nf: usize = 0;
    const cur_body = (try self.peel_quant_bounds(
        is_forall,
        bounds,
        body,
        t.env,
        &forbid,
        &nf,
    )) orelse return false;
    const guard_root: NodeId = if (is_forall) blk: {
        const o = switch (self.env.node(cur_body)) {
            .op => |op| op,
            else => return false,
        };
        if (o.kind != .imp) return false;
        break :blk self.env.node_ids(o.args)[0];
    } else cur_body;
    var guards: [4]QuantHoistGuard = undefined;
    const ng = try self.collect_quant_hoist_guards(
        guard_root,
        t.env,
        t.bind_limit,
        forbid[0..nf],
        &guards,
    );
    if (ng == 0) return false;
    const ci: u32 = @intCast(self.qh_ctxs.items.len);
    try self.qh_ctxs.append(self.gpa, .{
        .guards = guards,
        .n_guards = ng,
        .is_forall = is_forall,
        .quant_node = t.node,
        .quant_env = t.env,
        .bind_limit = t.bind_limit,
    });
    self.tasks.items[ti] = t.child(.{
        .kind = .quant_hoist,
        .node = t.node,
        .primed = false,
        .aux1 = ci,
    });
    return true;
}

pub fn step_quant_hoist(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.qh_ctxs.items.len);
    const ctx = self.qh_ctxs.items[ci];
    if (t.step == 0) {
        self.tasks.items[ti].aux2 = @intCast(self.patches.items.len);
        self.tasks.items[ti].aux3 = 0;
        self.tasks.items[ti].step = 1;
        const g0 = ctx.guards[0];
        try self.push_at(.expr, g0.node, g0.env, false, g0.bind_limit);
        return;
    }
    if (t.step == 1) {
        const jpc = try self.emit(.{
            .op = if (ctx.is_forall) .imp_check else .jmp_false_keep,
        }, ctx.quant_node);
        try self.patches.append(self.gpa, jpc);
        const nxt = t.aux3 + 1;
        if (nxt < ctx.n_guards) {
            self.tasks.items[ti].aux3 = nxt;
            const g = ctx.guards[nxt];
            try self.push_at(.expr, g.node, g.env, false, g.bind_limit);
            return;
        }
        self.tasks.items[ti].step = 2;
        try self.push_task(.{
            .kind = .expr,
            .node = ctx.quant_node,
            .env = ctx.quant_env,
            .aux4 = 1,
            .bind_limit = ctx.bind_limit,
        });
        return;
    }
    const pbase = t.aux2;
    const done_rel = self.rel_pc();
    for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = done_rel;
    self.patches.shrinkRetainingCapacity(pbase);
    assert(ci + 1 == self.qh_ctxs.items.len);
    _ = self.qh_ctxs.pop();
    _ = self.tasks.pop();
}

pub fn is_safe_hoist_op(kind: ast.OpKind) bool {
    assert(@backingInt(kind) <= 255);
    assert(@sizeOf(ast.OpKind) == 1);
    return switch (kind) {
        .prime, .unchanged, .eq, .ne, .lt, .le, .gt, .ge, .add, .sub => true,
        .mul, .neg, .not_op, .and_op, .or_op, .conj_list, .disj_list, .tuple => true,
        else => false,
    };
}

pub fn is_error_free_val_expr(
    self: *const Compiler,
    comptime allow_prime: bool,
    root: NodeId,
    root_env: u32,
    forbid: []const StrId,
    bind_limit: u16,
) error{OutOfMemory}!bool {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    assert(bind_limit <= self.binds.items.len);
    const mode: WalkMode = if (allow_prime) .val else .unprimed_val;
    return self.is_error_free_walk(mode, root, root_env, forbid, bind_limit);
}

pub const OnePointEq = struct { node: NodeId, env: u32, bl: u16 };

pub fn find_one_point_eq(
    self: *Compiler,
    comptime allow_prime: bool,
    root: NodeId,
    root_env: u32,
    bname: StrId,
    bind_limit: u16,
) error{OutOfMemory}!?OnePointEq {
    assert(root != invalid);
    assert(bname != invalid);
    assert(root_env < self.env.cells.items.len);
    var cur = root;
    var cur_env = root_env;
    var cur_name = bname;
    var cur_bl = bind_limit;
    var hops: u8 = 0;
    while (hops < 3) : (hops += 1) {
        switch (self.env.node(cur)) {
            .label => |lb| cur = lb.body,
            .let_in => |l| if (l.insts.len == 0) {
                cur = l.body;
            } else break,
            .apply => |ap| {
                const mapped = self.peel_def_with_param(ap, cur_env, cur_name) orelse break;
                cur = mapped.body;
                cur_env = mapped.body_env;
                cur_name = mapped.param;
                cur_bl = 0;
            },
            else => break,
        }
    }
    const ce = self.env.node(cur);
    const cargs: []const NodeId = if (ce == .op and
        (ce.op.kind == .conj_list or ce.op.kind == .and_op))
        self.env.node_ids(ce.op.args)
    else
        &.{cur};
    const forbid = [_]StrId{cur_name};
    for (cargs) |ca| {
        const e = self.env.node(ca);
        if (e == .op and e.op.kind == .eq) {
            const ea = self.env.node_ids(e.op.args);
            if (ea.len == 2) {
                const rhs: ?NodeId = if (is_plain_ident(self.env, ea[0], cur_name))
                    ea[1]
                else if (is_plain_ident(self.env, ea[1], cur_name))
                    ea[0]
                else
                    null;
                if (rhs) |r| {
                    if (try self.is_error_free_val_expr(allow_prime, r, cur_env, &forbid, cur_bl)) {
                        return .{ .node = r, .env = cur_env, .bl = cur_bl };
                    }
                }
            }
        }
        if (!try self.is_error_free_hoist_guard(ca, cur_env, &forbid, cur_bl)) break;
    }
    return null;
}

pub fn try_compile_quant_one_point(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (t.primed or bounds.len != 1 or bounds[0].is_tuple or
        bounds[0].names.len != 1 or bounds[0].set_node == invalid) return false;
    const bname = self.env.str_ids(bounds[0].names)[0];
    const guard_root: NodeId = if (is_forall) blk: {
        const be = self.env.node(body);
        if (be != .op or be.op.kind != .imp) return false;
        break :blk self.env.node_ids(be.op.args)[0];
    } else body;
    const eq_hit = (try self.find_one_point_eq(true, guard_root, t.env, bname, t.bind_limit)) orelse
        return false;
    try push_one_point_task(self, ti, is_forall, false, bounds[0], eq_hit, body);
    return true;
}

/// Action-level `\E s \in SUBSET base : s = e /\ ...` where `e` is error-free and unprimed:
/// binds `s` to `e` (checked against `SUBSET base`) instead of enumerating the powerset.
pub fn try_compile_action_powerset_one_point(
    self: *Compiler,
    ti: usize,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    if (bounds.len != 1 or bounds[0].is_tuple or
        bounds[0].names.len != 1 or bounds[0].set_node == invalid) return false;
    if (self.unwrap_powerset_base(bounds[0].set_node) == null) return false;
    const t = self.tasks.items[ti];
    const bname = self.env.str_ids(bounds[0].names)[0];
    const eq_hit = (try self.find_one_point_eq(false, body, t.env, bname, t.bind_limit)) orelse
        return false;
    try push_one_point_task(self, ti, false, true, bounds[0], eq_hit, body);
    return true;
}

/// Records the one-point binding context and rewrites task `ti` into `.quant_one_point`.
fn push_one_point_task(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    is_action: bool,
    bound: ast.Bound,
    eq_hit: OnePointEq,
    body: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(!(is_forall and is_action));
    const t = self.tasks.items[ti];
    const ci: u32 = @intCast(self.op_ctxs.items.len);
    try self.op_ctxs.append(self.gpa, .{
        .is_forall = is_forall,
        .is_action = is_action,
        .bound_name = self.env.str_ids(bound.names)[0],
        .set_node = bound.set_node,
        .eq_node = eq_hit.node,
        .eq_env = eq_hit.env,
        .eq_bind = eq_hit.bl,
        .body_node = body,
        .body_env = t.env,
        .bind_limit = t.bind_limit,
    });
    self.tasks.items[ti] = t.child(.{
        .kind = .quant_one_point,
        .node = t.node,
        .primed = false,
        .aux1 = ci,
    });
}

pub fn step_quant_one_point(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.op_ctxs.items.len);
    const ctx = &self.op_ctxs.items[ci];
    switch (t.step) {
        0 => {
            ctx.saved_local = self.next_local;
            ctx.set_slot = self.alloc_locals(2) orelse return;
            ctx.val_slot = ctx.set_slot + 1;
            self.tasks.items[ti].step = 1;
            try self.push_at(.expr, ctx.set_node, ctx.body_env, false, ctx.bind_limit);
        },
        1 => {
            _ = try self.emit(.{ .op = .check_set, .flags = 3 }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.set_slot }, t.node);
            self.tasks.items[ti].step = 2;
            try self.push_at(.expr, ctx.eq_node, ctx.eq_env, false, ctx.eq_bind);
        },
        2 => {
            _ = try self.emit(.{ .op = .dup }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = ctx.val_slot }, t.node);
            _ = try self.emit(.{ .op = .load_local, .a = ctx.set_slot }, t.node);
            _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
            if (ctx.is_action) {
                _ = try self.emit(.{ .op = .guard_check }, t.node);
            } else {
                const skip_op: Op = if (ctx.is_forall) .imp_check else .jmp_false_keep;
                ctx.skip_pc = try self.emit(.{ .op = skip_op }, t.node);
            }
            ctx.bind_base = @intCast(self.binds.items.len);
            const head = (try self.bind_slot(
                ctx.bound_name,
                ctx.bind_limit,
                ctx.val_slot,
            )) orelse return;
            self.tasks.items[ti].step = 3;
            const body_kind: ir_comp_ctx.TaskKind = if (ctx.is_action) .action else .expr;
            try self.push_at(body_kind, ctx.body_node, ctx.body_env, false, head);
        },
        else => {
            self.binds.shrinkRetainingCapacity(ctx.bind_base);
            if (!ctx.is_action) {
                _ = try self.emit(.{ .op = .to_bool }, t.node);
                self.code.items[ctx.skip_pc].a = self.rel_pc();
            }
            self.release_locals(ctx.saved_local);
            assert(ci + 1 == self.op_ctxs.items.len);
            _ = self.op_ctxs.pop();
            _ = self.tasks.pop();
        },
    }
}

pub fn compile_quant(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    bounds_r: ast.RangeSlice,
    body: NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
    assert(t.kind == .expr or t.kind == .enabled_guard);
    assert(bounds.len > 0);
    assert(body != invalid);
    if (t.step == 0) {
        if (t.kind != .enabled_guard) {
            if (try self.try_compile_quant_hoisted_guard(ti, is_forall, bounds, body)) return;
            if (try self.try_compile_quant_one_point(ti, is_forall, bounds, body)) return;
            if (try self.try_compile_quant_filter(ti, is_forall, bounds, body)) return;
            if (try self.try_compile_quant_diff(ti, is_forall, bounds, body)) return;
            if (try self.try_unroll_bitset_quant(ti, is_forall, false, bounds, body)) return;
            if (try self.try_unroll_const_dep_quant(ti, is_forall, false, bounds, body)) return;
        }
        _ = (try self.prepare_and_bind_flat_bounds(ti, bounds)) orelse return;
        try self.push_task_set_arg(ti, 1, t, bounds[0].set_node, true);
        return;
    }
    if (t.step <= bounds.len) {
        const direct = bounds.len == 1 and t.aux2 == 1;
        if (!direct and try self.step_flat_bounds(ti, t, bounds, true)) return;
        return self.compile_quant_body(ti, is_forall, body, direct);
    }
    try self.finish_quant_loops(t, is_forall);
}

pub fn finish_quant_loops(self: *Compiler, t: Task, is_forall: bool) error{OutOfMemory}!void {
    assert(self.tasks.items.len > 0);
    assert(t.node != invalid);
    self.binds.shrinkRetainingCapacity(t.aux3);
    const pbase = t.aux4;
    var k: usize = t.aux2;
    while (k > 0) {
        k -= 1;
        const init_pc = self.patches.items[pbase + 2 * k];
        const body_rel: u16 = @intCast(self.patches.items[pbase + 2 * k + 1]);
        const next_pc = try self.emit(.{
            .op = .quant_next,
            .flags = @intFromBool(is_forall),
            .b = body_rel,
        }, t.node);
        const end_rel = self.rel_pc();
        self.code.items[init_pc].b = end_rel;
        self.code.items[next_pc].a = end_rel;
    }
    self.patches.shrinkRetainingCapacity(pbase);
    self.flat_bounds.shrinkRetainingCapacity(t.aux1);
    self.release_locals(t.slot);
    _ = self.tasks.pop();
}

pub fn has_bitset_var(self: *const Compiler) bool {
    assert(self.var_subset_univ.len == max_mask_vars);
    const nv = @min(self.env.var_count(), max_mask_vars);
    var i: usize = 0;
    while (i < nv) : (i += 1) {
        if (self.var_subset_univ[i] != none) return true;
    }
    return false;
}
