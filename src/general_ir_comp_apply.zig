//! Compiler short-circuit logic, IF and direct/beta function application.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_match = @import("general_ir_match.zig");
const fcn_is_self_recursive = ir_match.fcn_is_self_recursive;
const ir_types = @import("general_ir_types.zig");
const Op = ir_types.Op;
const ir_common = @import("general_ir_common.zig");
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const LexBind = ir_comp_ctx.LexBind;
const Task = ir_comp_ctx.Task;
const TaskKind = ir_comp_ctx.TaskKind;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const short_circuit_arg_cost = Compiler.short_circuit_arg_cost;
const sort_key_segments = Compiler.sort_key_segments;

pub fn collect_pure_bind_names(self: *Compiler, bind_limit: u16, out: *[16]StrId) ?usize {
    assert(bind_limit <= self.binds.items.len);
    var chain: [16]LexBind = undefined;
    var n: usize = 0;
    var cur = bind_limit;
    while (cur > 0) {
        if (n >= chain.len) return null;
        const lb = self.binds.items[cur - 1];
        chain[n] = lb;
        n += 1;
        cur = lb.prev;
    }
    var count: usize = 0;
    var k: usize = n;
    while (k > 0) {
        k -= 1;
        const lb = chain[k];
        switch (lb.kind) {
            .slot, .const_val => {},
            .thunk => {
                const mi = self.note_mask(MaskAnalyzer.analyze_with_bounds(
                    self.env,
                    lb.node,
                    lb.env,
                    false,
                    out[0..count],
                ));
                if (!mi.closed or !mi.pure_total or mi.has_partial or mi.has_arith) return null;
            },
            else => return null,
        }
        out[count] = lb.name;
        count += 1;
    }
    return count;
}

pub fn order_short_circuit_args(
    self: *Compiler,
    args: []const NodeId,
    t: Task,
    out: *[8]NodeId,
) bool {
    assert(args.len >= 2);
    assert(args.len <= 8);
    assert(t.node != invalid);
    if (t.primed) return false;
    var bnames: [16]StrId = undefined;
    const nb = if (t.bind_limit != 0)
        (self.collect_pure_bind_names(t.bind_limit, &bnames) orelse return false)
    else
        0;
    var costs: [8]u8 = undefined;
    for (args, 0..) |a, i| {
        const mi = self.note_mask(MaskAnalyzer.analyze_with_bounds(
            self.env,
            a,
            t.env,
            false,
            bnames[0..nb],
        ));
        if (!mi.closed or !mi.pure_total or mi.has_partial) return false;
        costs[i] = if (mi.has_arith) 255 else short_circuit_arg_cost(self.env, a, t.env);
        out[i] = a;
    }
    return sort_key_segments(8, out, &costs, args.len);
}

pub fn compile_short_circuit(
    self: *Compiler,
    ti: usize,
    args: []const NodeId,
    is_and: bool,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr or t.kind == .enabled_guard);
    assert(t.env < self.env.cells.items.len);
    if (args.len == 0) {
        try self.emit_const_and_pop(self.env.pool.mk_bool(is_and), t.node);
        return;
    }
    var ord_buf: [8]NodeId = undefined;
    const child_kind: TaskKind = if (t.kind == .enabled_guard) .enabled_guard else .expr;
    const eff: []const NodeId = if (t.kind != .enabled_guard and args.len >= 2 and
        args.len <= 8 and self.order_short_circuit_args(args, t, &ord_buf))
        ord_buf[0..args.len]
    else
        args;
    if (t.step == 0) {
        self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
        try self.step_push(ti, 1, t, .{ .kind = child_kind, .node = eff[0] });
        return;
    }
    if (t.step < eff.len) {
        const jop: Op = if (is_and) .jmp_false_keep else .jmp_true_keep;
        const jpc = try self.emit(.{ .op = jop }, t.node);
        try self.patches.append(self.gpa, jpc);
        const next_idx = t.step;
        self.tasks.items[ti].step = next_idx + 1;
        try self.push_child(t, .{ .kind = child_kind, .node = eff[next_idx] });
        return;
    }
    _ = try self.emit(.{ .op = .to_bool }, t.node);
    const end_rel = self.rel_pc();
    for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(t.aux1);
    _ = self.tasks.pop();
}

pub fn compile_implies(self: *Compiler, ti: usize, args: []const NodeId) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(args.len == 2);
    const t = self.tasks.items[ti];
    switch (t.step) {
        0 => {
            try self.step_push(ti, 1, t, .{ .kind = .expr, .node = args[0] });
        },
        1 => {
            const jpc = try self.emit(.{ .op = .imp_check }, t.node);
            self.tasks.items[ti].aux1 = jpc;
            try self.step_push(ti, 2, t, .{
                .kind = if (t.kind == .enabled_guard) .enabled_guard else .expr,
                .node = args[1],
            });
        },
        else => {
            _ = try self.emit(.{ .op = .to_bool }, t.node);
            self.code.items[t.aux1].a = self.rel_pc();
            _ = self.tasks.pop();
        },
    }
}

/// Task for one `IF` arm: plain `.action` in action context, else the parent's expr kind.
pub fn if_arm_task(t: Task, node: NodeId, comptime action: bool) Task {
    assert(node != invalid);
    assert(t.node != invalid);
    if (action) {
        return .{ .kind = .action, .node = node, .env = t.env, .bind_limit = t.bind_limit };
    }
    return .{
        .kind = if (t.kind == .enabled_guard)
            .enabled_guard
        else if (t.kind == .field_proj)
            .field_proj
        else
            .expr,
        .node = node,
        .env = t.env,
        .primed = t.primed,
        .lazy = t.lazy,
        .aux4 = if (t.kind == .field_proj) t.aux4 else 0,
        .bind_limit = t.bind_limit,
    };
}

pub fn compile_if(
    self: *Compiler,
    comptime action: bool,
    ti: usize,
    cond: NodeId,
    then_br: NodeId,
    else_br: NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(cond != invalid);
    assert((t.kind == .action) == action);
    assert(t.env < self.env.cells.items.len);
    switch (t.step) {
        0 => {
            try self.step_push(ti, 1, t, .{
                .kind = .expr,
                .node = cond,
                .primed = if (action) false else t.primed,
            });
        },
        1 => {
            const jpc = try self.emit(.{ .op = .jmp_false }, t.node);
            self.tasks.items[ti].aux1 = jpc;
            self.tasks.items[ti].step = 2;
            try self.push_task(if_arm_task(t, then_br, action));
        },
        2 => {
            const jend = try self.emit(.{ .op = .jmp }, t.node);
            self.code.items[t.aux1].a = self.rel_pc();
            self.tasks.items[ti].aux2 = jend;
            self.tasks.items[ti].step = 3;
            try self.push_task(if_arm_task(t, else_br, action));
        },
        else => {
            self.code.items[t.aux2].a = self.rel_pc();
            _ = self.tasks.pop();
        },
    }
}

pub fn try_compile_direct_apply(
    self: *Compiler,
    ti: usize,
    fcn: NodeId,
    arg0: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(fcn != invalid);
    assert(arg0 != invalid);
    const t = self.tasks.items[ti];
    if (self.as_var_ref(fcn, t.env, t.bind_limit, t.primed)) |vr| {
        self.tasks.items[ti].step = 2;
        self.tasks.items[ti].aux1 = vr.vi;
        self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
        try self.push_child(t, .{ .kind = .expr, .node = arg0 });
        return true;
    }
    const fe = self.env.node(fcn);
    if (fe != .fcn_apply) return false;
    const a2 = self.env.node_ids(fe.fcn_apply.args);
    if (a2.len != 1) return false;
    const vr = self.as_var_ref(fe.fcn_apply.fcn, t.env, t.bind_limit, t.primed) orelse
        return false;
    self.tasks.items[ti].step = 3;
    self.tasks.items[ti].aux1 = vr.vi;
    self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
    try self.push_child(t, .{ .kind = .expr, .node = arg0 });
    try self.push_child(t, .{ .kind = .expr, .node = a2[0] });
    return true;
}

pub fn is_trivial_total_expr(self: *Compiler, node: NodeId, env: u32, bl: u16) bool {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    return switch (self.env.node(node)) {
        .bool_lit, .int_lit, .str_lit => true,
        .ident => |id| blk: {
            if (id.module_alias == invalid) {
                if (self.lookup_bind(id.name, bl)) |lb| {
                    break :blk lb.kind == .slot or lb.kind == .const_val;
                }
            }
            const res = self.resolve_ref_or_flag(id.name, id.module_alias, env, &.{}) orelse
                break :blk false;
            if (res.kind == .local) break :blk self.env.cells.items[res.cell].kind == .val;
            if (res.kind == .value) break :blk true;
            if (res.kind == .sym) {
                break :blk res.sym.kind == .variable or res.sym.kind == .constant;
            }
            break :blk false;
        },
        else => false,
    };
}

pub fn resolve_direct_pure_def(
    self: *Compiler,
    node: NodeId,
    env: u32,
    bl: u16,
) ?struct { def_id: DefId, res: ModelEnv.Res, n_args: usize } {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    const name, const alias, const args_r = switch (self.env.node(node)) {
        .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
        .apply => |a| .{ a.op_name, a.module_alias, a.args },
        else => return null,
    };
    if (alias == invalid and self.lookup_bind(name, bl) != null) return null;
    const all_args = self.env.node_ids(args_r);
    const res = self.resolve_ref_or_flag(name, alias, env, all_args) orelse return null;
    var d: DefId = invalid;
    if (res.kind == .local) {
        const cell = self.env.cells.items[res.cell];
        if (cell.kind == .let_val or cell.kind == .op_let) d = cell.a;
    } else if (res.kind == .sym and res.sym.kind == .def and
        !self.env.def_over.contains(res.sym.id))
    {
        d = res.sym.id;
    }
    if (d == invalid) return null;
    const def = self.env.def_of(d);
    if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return null;
    return .{ .def_id = d, .res = res, .n_args = all_args.len };
}

pub fn step_ident_zero_arg_def(
    self: *Compiler,
    cur_n: NodeId,
    cur_env: u32,
    follow_over: bool,
) ?struct { node: NodeId, env: u32 } {
    assert(cur_n != invalid);
    assert(cur_env < self.env.cells.items.len);
    const e = self.env.node(cur_n);
    if (e != .ident) return null;
    const res = self.resolve_ref_or_flag(e.ident.name, e.ident.module_alias, cur_env, &.{}) orelse
        return null;
    if (res.kind == .expr) return .{ .node = res.node, .env = res.env };
    if (res.kind != .sym or res.sym.kind != .def) return null;
    var d = res.sym.id;
    var scope = res.scope;
    if (follow_over) {
        const ov_res = self.resolve_pure_def_override(d, scope) orelse return null;
        d = ov_res.d;
        scope = ov_res.scope;
    } else if (self.env.def_impure.items[d] or self.env.def_over.contains(d)) {
        return null;
    }
    const def = self.env.def_of(d);
    if (def.body == invalid or def.is_recursive or self.env.def_params(d).len != 0) return null;
    return .{ .node = def.body, .env = self.env.scopes.items[scope].root };
}

pub fn resolve_tuple_proj(
    self: *Compiler,
    fcn0: NodeId,
    arg0: NodeId,
    env0: u32,
    bl0: u16,
) ?struct { node: NodeId, env: u32, bl: u16 } {
    assert(fcn0 != invalid);
    assert(arg0 != invalid);
    assert(env0 < self.env.cells.items.len);
    const ae = self.env.node(arg0);
    if (ae != .int_lit or ae.int_lit < 1 or ae.int_lit > 16) return null;
    const idx: usize = @intCast(ae.int_lit - 1);
    var cur_n = fcn0;
    var cur_env = env0;
    var cur_bl = bl0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        const u = self.unwrap_thunk(cur_n, cur_env, cur_bl) orelse return null;
        cur_n = u.node;
        cur_env = u.env;
        cur_bl = u.bl;
        const e = self.env.node(cur_n);
        if (e == .op and e.op.kind == .tuple) {
            const items = self.env.node_ids(e.op.args);
            if (idx >= items.len) return null;
            for (items, 0..) |it, j| {
                if (j != idx and !self.is_trivial_total_expr(it, cur_env, cur_bl)) return null;
            }
            return .{ .node = items[idx], .env = cur_env, .bl = cur_bl };
        }
        const nxt = self.step_ident_zero_arg_def(cur_n, cur_env, true) orelse return null;
        cur_n = nxt.node;
        cur_env = nxt.env;
        cur_bl = 0;
    }
    return null;
}

const ResolvedFcnDef = struct {
    bounds: ast.RangeSlice,
    body: NodeId,
    env: u32,
    bl: u16,
};

pub fn resolve_nonrec_fcn_def(
    self: *Compiler,
    fcn0: NodeId,
    env0: u32,
    bl0: u16,
) ?ResolvedFcnDef {
    assert(fcn0 != invalid);
    assert(env0 < self.env.cells.items.len);
    var cur_n = fcn0;
    var cur_env = env0;
    var cur_bl = bl0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        const u = self.unwrap_thunk(cur_n, cur_env, cur_bl) orelse return null;
        cur_n = u.node;
        cur_env = u.env;
        cur_bl = u.bl;
        const e = self.env.node(cur_n);
        if (e == .fcn_def) {
            if (fcn_is_self_recursive(self.env, e.fcn_def)) return null;
            return .{
                .bounds = e.fcn_def.bounds,
                .body = e.fcn_def.body,
                .env = cur_env,
                .bl = cur_bl,
            };
        }
        const nxt = self.step_ident_zero_arg_def(cur_n, cur_env, false) orelse return null;
        cur_n = nxt.node;
        cur_env = nxt.env;
        cur_bl = 0;
    }
    return null;
}

pub fn try_compile_beta_fcn_apply_ex(
    self: *Compiler,
    ti: usize,
    fcn: NodeId,
    args_r: ast.RangeSlice,
    call_env: u32,
    call_bl: u16,
    empty_cmp: u8,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(empty_cmp <= 2);
    assert(call_env < self.env.cells.items.len);
    const t = self.tasks.items[ti];
    const args = self.env.node_ids(args_r);
    if (t.primed or args.len == 0 or args.len > 8 or self.inline_depth >= max_inline_depth) {
        return false;
    }
    const rf = self.resolve_nonrec_fcn_def(fcn, call_env, call_bl) orelse return false;
    const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, rf.bounds);
    if (bs.len == 0 or bs.len > 8) return false;
    var total_names: usize = 0;
    for (bs) |b| {
        if (b.is_tuple or b.set_node == invalid or b.names.len == 0) return false;
        total_names += b.names.len;
    }
    if (total_names != args.len) return false;
    const ci: u32 = @intCast(self.beta_ctxs.items.len);
    try self.beta_ctxs.append(self.gpa, .{
        .fd_bounds = rf.bounds,
        .fd_body = rf.body,
        .fd_env = rf.env,
        .fd_bl = rf.bl,
        .call_env = call_env,
        .call_bl = call_bl,
        .args_r = args_r,
        .n_args = @intCast(args.len),
        .n_bounds = @intCast(bs.len),
        .empty_cmp = empty_cmp,
    });
    self.tasks.items[ti] = .{
        .kind = .beta_fcn,
        .node = t.node,
        .env = call_env,
        .aux1 = ci,
        .bind_limit = call_bl,
    };
    return true;
}

pub fn try_compile_beta_fcn_apply(
    self: *Compiler,
    ti: usize,
    fcn: NodeId,
    args_r: ast.RangeSlice,
) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    assert(t.env < self.env.cells.items.len);
    assert(t.kind == .expr);
    return self.try_compile_beta_fcn_apply_ex(ti, fcn, args_r, t.env, t.bind_limit, 0);
}

pub fn step_beta_fcn(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(t.kind == .beta_fcn);
    assert(ci < self.beta_ctxs.items.len);
    const ctx = self.beta_ctxs.items[ci];
    assert(ctx.call_env < self.env.cells.items.len);
    const args = self.env.node_ids(ctx.args_r);
    const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, ctx.fd_bounds);
    if (t.step == 0) {
        const saved = self.next_local;
        const base = self.alloc_locals(@as(u16, ctx.n_args) + 1) orelse return;
        self.beta_ctxs.items[ci].saved_local = saved;
        self.beta_ctxs.items[ci].arg_base = base;
        self.beta_ctxs.items[ci].set_slot = base + ctx.n_args;
        self.tasks.items[ti].step = 1;
        try self.push_at(.expr, args[0], ctx.call_env, false, ctx.call_bl);
        return;
    }
    if (t.step <= ctx.n_args) {
        const dst: u16 = ctx.arg_base + @as(u16, @intCast(t.step - 1));
        _ = try self.emit(.{ .op = .store_local, .a = dst }, t.node);
        if (t.step < ctx.n_args) {
            self.tasks.items[ti].step = t.step + 1;
            try self.push_at(.expr, args[t.step], ctx.call_env, false, ctx.call_bl);
            return;
        }
        self.tasks.items[ti].step = ctx.n_args + 1;
        try self.push_at(.expr, bs[0].set_node, ctx.fd_env, false, ctx.fd_bl);
        return;
    }
    const bi: usize = t.step - ctx.n_args - 1;
    if (bi < ctx.n_bounds) {
        const nms = self.env.str_ids(bs[bi].names);
        _ = try self.emit(.{ .op = .store_local, .a = ctx.set_slot }, t.node);
        var cur_a = ctx.arg_cursor;
        for (nms) |_| {
            _ = try self.emit(.{ .op = .load_local, .a = ctx.arg_base + cur_a }, t.node);
            _ = try self.emit(.{ .op = .load_local, .a = ctx.set_slot }, t.node);
            _ = try self.emit(.{ .op = .check_in_set }, t.node);
            cur_a += 1;
        }
        self.beta_ctxs.items[ci].arg_cursor = cur_a;
        if (bi + 1 < ctx.n_bounds) {
            self.tasks.items[ti].step = t.step + 1;
            try self.push_at(.expr, bs[bi + 1].set_node, ctx.fd_env, false, ctx.fd_bl);
            return;
        }
    }
    return self.finish_beta_fcn(ci, t.node);
}

pub fn finish_beta_fcn(self: *Compiler, ci: usize, span: NodeId) error{OutOfMemory}!void {
    assert(ci + 1 == self.beta_ctxs.items.len);
    assert(span != invalid);
    const ctx = self.beta_ctxs.pop().?;
    const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, ctx.fd_bounds);
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = ctx.fd_bl;
    var slot_off: u16 = 0;
    for (bs) |b| {
        for (self.env.str_ids(b.names)) |nm| {
            head = (try self.bind_slot(nm, head, ctx.arg_base + slot_off)) orelse return;
            slot_off += 1;
        }
    }
    self.inline_depth += 1;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    try self.push_task(.{ .kind = .pop_local, .slot = ctx.saved_local });
    if (ctx.empty_cmp != 0) {
        var body = ctx.fd_body;
        while (self.env.node(body) == .label) body = self.env.node(body).label.body;
        assert(self.env.node(body) == .set_filter);
        try self.push_task(.{
            .kind = .set_empty_cmp,
            .node = body,
            .env = ctx.fd_env,
            .bind_limit = head,
            .aux1 = @intFromBool(ctx.empty_cmp == 1),
        });
        return;
    }
    try self.push_at(.expr, ctx.fd_body, ctx.fd_env, false, head);
}

pub fn try_compile_rec_fcn_apply(
    self: *Compiler,
    ti: usize,
    fcn: NodeId,
    args: []const NodeId,
) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    assert(fcn != invalid);
    if (args.len != 1) return false;
    const id = switch (self.env.node(fcn)) {
        .ident => |i| i,
        else => return false,
    };
    if (id.module_alias != invalid) return false;
    const lb = self.lookup_bind(id.name, t.bind_limit) orelse return false;
    if (lb.kind != .rec_fcn) return false;
    if (self.rec_defs.items[lb.def_id].primed != t.primed) return false;
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_call_def,
        .node = t.node,
        .slot = @intCast(lb.def_id),
    });
    try self.push_child(t, .{ .kind = .expr, .node = args[0] });
    var k: u8 = lb.aux;
    while (k > 0) {
        k -= 1;
        try self.push_task(.{ .kind = .emit_load_local, .node = t.node, .slot = lb.slot + k });
    }
    return true;
}

pub fn try_compile_direct_pair_apply(
    self: *Compiler,
    ti: usize,
    fcn: NodeId,
    args: []const NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(args.len == 2);
    const t = self.tasks.items[ti];
    const vr = self.as_var_ref(fcn, t.env, t.bind_limit, t.primed) orelse return false;
    self.tasks.items[ti].step = 3;
    self.tasks.items[ti].aux1 = vr.vi;
    self.tasks.items[ti].aux2 = 2 | @as(u32, @intFromBool(vr.is_nxt));
    try self.push_child(t, .{ .kind = .expr, .node = args[1] });
    try self.push_child(t, .{ .kind = .expr, .node = args[0] });
    return true;
}
