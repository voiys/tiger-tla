//! Compiler empty-set tests and small/binary set membership.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const invalid = intern.invalid_id;
const value = @import("value.zig");
const none = value.none;
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const max_vm_locals = ir_common.max_vm_locals;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_unchanged = @import("general_ir_comp_unchanged.zig");
const InFilter = ir_comp_unchanged.InFilter;
const SetFilterRef = ir_comp_unchanged.SetFilterRef;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;
const is_cheap_set_expr = Compiler.is_cheap_set_expr;
const safe_to_promote_const = Compiler.safe_to_promote_const;

pub fn try_compile_eq_nxt_var_except1(
    self: *Compiler,
    ti: usize,
    lhs: NodeId,
    rhs: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(lhs != invalid);
    assert(rhs != invalid);
    if (self.is_action_unit or !self.allow_nxt_reads) return false;
    const t = self.tasks.items[ti];
    const m = self.match_eq_nxt_var_except1(lhs, rhs, t.env, t.bind_limit) orelse
        self.match_eq_nxt_var_except1(rhs, lhs, t.env, t.bind_limit) orelse
        return false;
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_eq_nxt_var_except1,
        .node = t.node,
        .slot = m.vi,
        .aux1 = m.mode,
    });
    try self.push_child(t, .{ .kind = .expr, .node = m.rhs, .primed = false });
    try self.push_child(t, .{ .kind = .expr, .node = m.key, .primed = false });
    return true;
}

pub fn try_compile_eq_fcn_except1(
    self: *Compiler,
    ti: usize,
    lhs: NodeId,
    rhs: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(lhs != invalid);
    assert(rhs != invalid);
    if (self.is_action_unit) return false;
    const t = self.tasks.items[ti];
    const ex = switch (self.env.node(rhs)) {
        .except => |e| e,
        else => return false,
    };
    if (self.expr_uses_at(ex.base) or self.expr_uses_at(lhs)) return false;
    const m = self.match_single_except1(ex, t.env, t.bind_limit) orelse return false;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .emit_eq_fcn_except1, .node = t.node, .aux1 = m.mode });
    try self.push_child(t, .{ .kind = .expr, .node = m.rhs, .primed = false });
    try self.push_child(t, .{ .kind = .expr, .node = m.key, .primed = false });
    try self.push_child(t, .{ .kind = .expr, .node = ex.base, .primed = false });
    try self.push_child(t, .{ .kind = .expr, .node = lhs, .primed = false });
    return true;
}

pub fn try_compile_set_empty_op(
    self: *Compiler,
    ti: usize,
    kind: ast.OpKind,
    args_r: ast.RangeSlice,
    u: SetFilterRef,
    want_eq: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(u.node != invalid);
    assert(u.env < self.env.cells.items.len);
    const cargs = self.env.node_ids(args_r);
    if (cargs.len != 2) return false;
    if (kind == .cap or kind == .set_diff) {
        const base_aux: u32 = if (kind == .cap) 0 else 2;
        self.tasks.items[ti] = .{
            .kind = .set_empty_cap,
            .node = u.node,
            .env = u.env,
            .bind_limit = u.bl,
            .aux1 = base_aux + @intFromBool(want_eq),
        };
        return true;
    }
    if (kind != .cup) return false;
    if (self.resolve_direct_set_filter(cargs[0], u.env, u.bl) == null) return false;
    const r1 = self.resolve_direct_set_filter(cargs[1], u.env, u.bl) orelse return false;
    const sf1 = self.env.node(r1.node).set_filter;
    if (try self.resolve_small_const_set(sf1.bound.set_node, r1.env, r1.bl, 32) == null) {
        return false;
    }
    self.tasks.items[ti] = .{
        .kind = .set_empty_cup,
        .node = u.node,
        .env = u.env,
        .bind_limit = u.bl,
        .aux1 = @intFromBool(want_eq),
    };
    return true;
}

pub fn try_compile_set_empty_cmp(
    self: *Compiler,
    ti: usize,
    lhs: NodeId,
    rhs: NodeId,
    want_eq: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(lhs != invalid);
    assert(rhs != invalid);
    assert(self.env.frozen);
    const t = self.tasks.items[ti];
    const set_arg = if (self.is_empty_set_lit(rhs, t.env, t.bind_limit))
        lhs
    else if (self.is_empty_set_lit(lhs, t.env, t.bind_limit))
        rhs
    else
        return false;
    if (self.resolve_direct_set_filter(set_arg, t.env, t.bind_limit)) |sf_ref| {
        self.tasks.items[ti] = .{
            .kind = .set_empty_cmp,
            .node = sf_ref.node,
            .env = sf_ref.env,
            .bind_limit = sf_ref.bl,
            .aux1 = @intFromBool(want_eq),
        };
        return true;
    }
    if (try self.try_compile_set_empty_apply(ti, set_arg, t.env, t.bind_limit, want_eq)) {
        return true;
    }
    const u = self.unwrap_thunk_or_let(set_arg, t.env, t.bind_limit) orelse return false;
    switch (self.env.node(u.node)) {
        .fcn_apply => |fa| {
            const rf = self.resolve_nonrec_fcn_def(fa.fcn, u.env, u.bl) orelse return false;
            var body = rf.body;
            while (self.env.node(body) == .label) body = self.env.node(body).label.body;
            if (self.env.node(body) != .set_filter) return false;
            const sf = self.env.node(body).set_filter;
            if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid) {
                return false;
            }
            const ec: u8 = if (want_eq) 1 else 2;
            return self.try_compile_beta_fcn_apply_ex(ti, fa.fcn, fa.args, u.env, u.bl, ec);
        },
        .op => |o| return self.try_compile_set_empty_op(ti, o.kind, o.args, u, want_eq),
        else => return false,
    }
}

pub fn is_safe_small_set_elem(
    self: *Compiler,
    n0: NodeId,
    env0: u32,
    bl0: u16,
) error{OutOfMemory}!bool {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    assert(bl0 <= self.binds.items.len);
    var cur = n0;
    var env_id = env0;
    var bl = bl0;
    for (0..4) |_| {
        while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
        switch (self.env.node(cur)) {
            .bool_lit, .int_lit, .str_lit => return true,
            .ident => |id| {
                if (id.module_alias == invalid) {
                    if (self.lookup_bind(id.name, bl)) |lb| {
                        if (lb.kind == .slot or lb.kind == .const_val) return true;
                        if (lb.kind == .thunk) {
                            cur = lb.node;
                            env_id = lb.env;
                            bl = lb.bind_base;
                            continue;
                        }
                        return false;
                    }
                }
                if ((try self.resolve_var_id(id.name, id.module_alias, env_id)) != null) {
                    return true;
                }
                const r = self.env.resolve_ref(
                    id.name,
                    id.module_alias,
                    env_id,
                    &.{},
                ) catch |err| return false_unless_oom(err);
                if (r.kind == .local) return self.env.cells.items[r.cell].kind == .val;
                if (r.kind == .value) return true;
                if (r.kind == .sym and r.sym.kind == .constant) {
                    if (self.env.const_vals.get(r.name)) |ov| return ov.val != none;
                }
                if (r.kind == .sym and r.sym.kind == .def and
                    self.env.def_params(r.sym.id).len == 0)
                {
                    if (self.env.def_over.get(r.sym.id)) |ov| if (ov.val != none) return true;
                    const ckey = (@as(u64, r.sym.id) << 32) | r.scope;
                    return self.env.def_cache.contains(ckey);
                }
                return false;
            },
            else => return false,
        }
    }
    return false;
}

pub fn try_compile_in_small_set_lit(
    self: *Compiler,
    ti: usize,
    set_node: NodeId,
    is_not_in: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(set_node != invalid);
    const t = self.tasks.items[ti];
    assert(t.step == 0);
    assert(!t.primed);
    var cur = set_node;
    while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
    const o = switch (self.env.node(cur)) {
        .op => |op| op,
        else => return false,
    };
    if (o.kind != .set_enum) return false;
    const elems = self.env.node_ids(o.args);
    if (elems.len == 0 or elems.len > 4) return false;
    for (elems) |el| {
        if (!try self.is_safe_small_set_elem(el, t.env, t.bind_limit)) return false;
    }
    self.tasks.items[ti] = t.child(.{
        .kind = .in_small_set_lit,
        .node = t.node,
        .primed = false,
        .aux1 = @intFromBool(is_not_in),
        .aux2 = cur,
    });
    return true;
}

pub fn step_compile_in_small_set_lit(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .in_small_set_lit);
    assert(t.env < self.env.cells.items.len);
    const elems = self.env.node_ids(self.env.node(t.aux2).op.args);
    const is_not_in = t.aux1 != 0;
    if (t.step == 0) {
        const saved = self.next_local;
        const tmp = self.alloc_locals(1) orelse return;
        const args = self.env.node_ids(self.env.node(t.node).op.args);
        self.tasks.items[ti].slot = tmp;
        self.tasks.items[ti].aux3 = saved;
        self.tasks.items[ti].aux4 = invalid_pc;
        try self.step_push(ti, 1, t, .{ .kind = .expr, .node = args[0], .primed = false });
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .store_local, .a = t.slot }, t.node);
        _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.node);
        try self.step_push(ti, 2, t, .{ .kind = .expr, .node = elems[0], .primed = false });
        return;
    }
    const idx = t.step - 2;
    _ = try self.emit(.{ .op = if (is_not_in) .ne else .eq }, t.node);
    if (idx + 1 < elems.len) {
        const jop: Op = if (is_not_in) .jmp_false_keep else .jmp_true_keep;
        const prev_rel: u16 = if (t.aux4 == invalid_pc)
            invalid_u16
        else
            @intCast(t.aux4 - self.unit_code_start);
        const jpc = try self.emit(.{ .op = jop, .a = prev_rel }, t.node);
        self.tasks.items[ti].aux4 = jpc;
        _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.node);
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{ .kind = .expr, .node = elems[idx + 1], .primed = false });
        return;
    }
    const end_rel = self.rel_pc();
    var cur_j = t.aux4;
    while (cur_j != invalid_pc) {
        const prev_j: u32 = if (self.code.items[cur_j].a == invalid_u16)
            invalid_pc
        else
            @intCast(self.unit_code_start + self.code.items[cur_j].a);
        self.code.items[cur_j].a = end_rel;
        cur_j = prev_j;
    }
    self.release_locals(@intCast(t.aux3));
    _ = self.tasks.pop();
}

/// Syntactically safe to pass `lazy = true` without ever triggering `set_filter`/`fcn_def`
/// compiler aborts.
pub fn is_safe_lazy_set_node(env: *const ModelEnv, n0: NodeId) bool {
    assert(n0 != invalid);
    assert(env.frozen);
    var cur = n0;
    var hops: u8 = 0;
    while (hops < 4) : (hops += 1) {
        switch (env.node(cur)) {
            .label => |lb| cur = lb.body,
            .record_set => return true,
            .op => |o| return switch (o.kind) {
                .fcn_set, .powerset, .cross, .dot_dot => true,
                else => false,
            },
            else => return false,
        }
    }
    return false;
}

pub fn try_compile_in_bin_set(self: *Compiler, ti: usize, set_node: NodeId, is_not_in: bool) bool {
    assert(ti < self.tasks.items.len);
    assert(set_node != invalid);
    const t = self.tasks.items[ti];
    assert(t.step == 0);
    assert(!t.primed);
    if (self.next_local + 3 > max_vm_locals) return false;
    const u = self.unwrap_thunk_or_let(set_node, t.env, t.bind_limit) orelse return false;
    const o = switch (self.env.node(u.node)) {
        .op => |op| op,
        else => return false,
    };
    if (o.kind != .cap and o.kind != .cup and o.kind != .set_diff) return false;
    const cargs = self.env.node_ids(o.args);
    if (cargs.len != 2) return false;
    // Keep valid level-0 constant sets (e.g. `Procs \ {Leader}`) eligible for constant
    // folding into `load_const`, unless folding fails (e.g. non-set operand `{1} \cap 5`).
    if (self.allow_const_fold and u.bl == 0 and
        self.env.cells.items.len == self.env.cells_frozen and
        self.env.scopes.items.len == self.env.scopes_frozen)
    {
        const mi = self.note_mask(MaskAnalyzer.analyze(self.env, u.node, u.env, false));
        if (mi.parallel_safe and mi.closed and mi.read_cur == 0 and mi.read_nxt == 0) {
            const mark = self.env.mark_scratch();
            defer self.env.restore_scratch_env(mark);
            if (self.env.eval_const_bounded(u.node, u.env, true, 16_384)) |v| {
                if (v != none and safe_to_promote_const(&self.env.pool, v, true)) return false;
            } else |_| {
                self.env.pool.err_msg.clearRetainingCapacity();
            }
        }
    }
    self.tasks.items[ti] = t.child(.{
        .kind = .in_bin_set,
        .node = t.node,
        .primed = false,
        .lazy = is_not_in,
        .aux2 = u.env,
        .aux3 = u.bl,
        .aux4 = u.node,
    });
    return true;
}

/// Lowers `x \in (A \cap B)`, `x \in (A \cup B)`, `x \in (A \ B)` (and `\notin`) without
/// materializing the intermediate set: evaluates `x`, `A`, `B` in exact TLC order, checks
/// `.check_set` on BOTH `A` and `B`, then performs short-circuit pointwise membership.
pub fn step_compile_in_bin_set(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .in_bin_set);
    assert(self.env.node(t.aux4) == .op);
    assert(t.env < self.env.cells.items.len);
    const o = self.env.node(t.aux4).op;
    const cargs = self.env.node_ids(o.args);
    const u_env = t.aux2;
    const u_bl: u16 = @truncate(t.aux3);
    switch (t.step) {
        0 => {
            const saved = self.next_local;
            const base = self.alloc_locals(3) orelse return;
            const args = self.env.node_ids(self.env.node(t.node).op.args);
            self.tasks.items[ti].slot = base;
            self.tasks.items[ti].aux3 = (@as(u32, saved) << 16) | u_bl;
            try self.step_push(ti, 1, t, .{ .kind = .expr, .node = args[0], .primed = false });
        },
        1, 2 => {
            const idx = t.step - 1;
            _ = try self.emit_loc(.store_local, t.slot + idx, t.node);
            self.tasks.items[ti].step = t.step + 1;
            const lz = is_safe_lazy_set_node(self.env, cargs[idx]);
            try self.push_expr_lazy(cargs[idx], u_env, false, lz, u_bl);
        },
        else => {
            const x_slot = t.slot;
            const a_slot = t.slot + 1;
            const b_slot = t.slot + 2;
            try self.emit_seq(&.{
                .{ .op = .store_local, .a = b_slot },
                .{ .op = .load_local, .a = x_slot },
                .{ .op = .load_local, .a = a_slot },
                .{ .op = .check_set },
                .{ .op = .load_local, .a = b_slot },
                .{ .op = .check_set },
                .{ .op = .pop },
                .{ .op = .in_set, .a = 2 },
            }, t.node);
            const jop: Op = if (o.kind == .cup) .jmp_true_keep else .jmp_false_keep;
            const jpc = try self.emit_op(jop, t.node);
            const bop: Op = if (o.kind == .set_diff) .not_in_set else .in_set;
            try self.emit_seq(&.{
                .{ .op = .load_local, .a = x_slot },
                .{ .op = .load_local, .a = b_slot },
                .{ .op = bop, .a = 2 },
            }, t.node);
            self.patch_a(jpc);
            if (t.lazy) _ = try self.emit_fa(.not_op, 0, 1, t.node);
            self.release_locals(@intCast(t.aux3 >> 16));
            _ = self.tasks.pop();
        },
    }
}

pub fn step_compile_set_empty_cap(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .set_empty_cap);
    assert(self.env.node(t.node) == .op);
    assert(t.env < self.env.cells.items.len);
    const cargs = self.env.node_ids(self.env.node(t.node).op.args);
    switch (t.step) {
        0 => {
            try self.step_push(ti, 1, t, .{
                .kind = .expr,
                .node = cargs[0],
                .primed = false,
                .lazy = is_safe_lazy_set_node(self.env, cargs[0]),
            });
        },
        1 => {
            try self.step_push(ti, 2, t, .{
                .kind = .expr,
                .node = cargs[1],
                .primed = false,
                .lazy = is_safe_lazy_set_node(self.env, cargs[1]),
            });
        },
        else => {
            const want_eq = (t.aux1 & 1) != 0;
            if (t.aux1 < 2) {
                _ = try self.emit_fa(.set_cap, if (want_eq) 1 else 2, 2, t.node);
            } else {
                _ = try self.emit(.{ .op = .subseteq, .a = 2 }, t.node);
                if (!want_eq) _ = try self.emit(.{ .op = .not_op, .a = 1 }, t.node);
            }
            _ = self.tasks.pop();
        },
    }
}

pub fn step_compile_set_empty_cup(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .set_empty_cup);
    assert(self.env.node(t.node) == .op);
    assert(t.env < self.env.cells.items.len);
    const cargs = self.env.node_ids(self.env.node(t.node).op.args);
    switch (t.step) {
        0 => {
            const r0 = self.resolve_direct_set_filter(cargs[0], t.env, t.bind_limit).?;
            self.tasks.items[ti].step = 1;
            try self.push_task(.{
                .kind = .set_empty_cmp,
                .node = r0.node,
                .env = r0.env,
                .bind_limit = r0.bl,
                .aux1 = t.aux1,
            });
        },
        1 => {
            const jop: Op = if (t.aux1 != 0) .jmp_false_keep else .jmp_true_keep;
            const jpc = try self.emit(.{ .op = jop }, t.node);
            const r1 = self.resolve_direct_set_filter(cargs[1], t.env, t.bind_limit).?;
            self.tasks.items[ti].aux2 = jpc;
            self.tasks.items[ti].step = 2;
            try self.push_task(.{
                .kind = .set_empty_cmp,
                .node = r1.node,
                .env = r1.env,
                .bind_limit = r1.bl,
                .aux1 = t.aux1,
            });
        },
        else => {
            self.code.items[t.aux2].a = self.rel_pc();
            _ = self.tasks.pop();
        },
    }
}

pub fn step_compile_set_empty_cmp(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .set_empty_cmp);
    assert(self.env.node(t.node) == .set_filter);
    assert(t.env < self.env.cells.items.len);
    const sf = self.env.node(t.node).set_filter;
    switch (t.step) {
        0 => {
            const saved = self.next_local;
            const vslot = self.alloc_locals(1) orelse return;
            const dom0 = self.unwrap_domain_arg(sf.bound.set_node);
            const tk = &self.tasks.items[ti];
            tk.slot = saved;
            tk.aux2 = vslot;
            tk.aux3 = @intFromBool(dom0 != null);
            tk.step = 1;
            try self.push_child(t, .{
                .kind = .expr,
                .node = dom0 orelse sf.bound.set_node,
                .lazy = dom0 != null,
            });
        },
        1 => {
            const vslot: u16 = @intCast(t.aux2);
            const dflag: u8 = if (t.aux3 != 0) domain_loop_flag else 0;
            const init_pc = try self.emit(
                .{ .op = .quant_init, .flags = dflag, .a = vslot },
                t.node,
            );
            const body_rel = self.rel_pc();
            const bbase: u32 = @intCast(self.binds.items.len);
            const head = (try self.bind_slot(
                self.env.str_ids(sf.bound.names)[0],
                t.bind_limit,
                vslot,
            )) orelse return;
            const tk = &self.tasks.items[ti];
            tk.aux2 = init_pc;
            tk.aux3 = body_rel;
            tk.aux4 = bbase;
            tk.step = 2;
            try self.push_child(t, .{ .kind = .expr, .node = sf.pred, .bind_limit = head });
        },
        else => {
            self.binds.shrinkRetainingCapacity(t.aux4);
            const next_pc = try self.emit(
                .{ .op = .quant_next, .flags = 0, .b = @intCast(t.aux3) },
                t.node,
            );
            const end_rel = self.rel_pc();
            self.code.items[t.aux2].b = end_rel;
            self.code.items[next_pc].a = end_rel;
            if (t.aux1 != 0) {
                _ = try self.emit(.{ .op = .not_op }, t.node);
            }
            self.release_locals(t.slot);
            _ = self.tasks.pop();
        },
    }
}

pub fn resolve_in_filter(self: *Compiler, rhs0: NodeId, env0: u32, bl0: u16) ?InFilter {
    assert(rhs0 != invalid);
    assert(env0 < self.env.cells.items.len);
    const u = self.unwrap_thunk(rhs0, env0, bl0) orelse return null;
    const rhs = u.node;
    const env = u.env;
    if (self.env.node(rhs) == .set_filter) {
        const sf = self.env.node(rhs).set_filter;
        if (!sf.bound.is_tuple and sf.bound.names.len == 1 and sf.bound.set_node != invalid) {
            return .{ .bound = sf.bound, .pred = sf.pred, .set_env = env, .set_bind = u.bl };
        }
        return null;
    }
    const dn = self.resolve_nullary_def_body(u) orelse return null;
    if (self.env.node(dn.body) != .set_filter) return null;
    const sf = self.env.node(dn.body).set_filter;
    if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid or
        !is_cheap_set_expr(self.env, sf.bound.set_node))
    {
        return null;
    }
    return .{
        .bound = sf.bound,
        .pred = sf.pred,
        .set_env = self.env.scopes.items[dn.scope].root,
        .set_bind = 0,
    };
}

pub fn compile_in_filter(
    self: *Compiler,
    ti: usize,
    elem_node: NodeId,
    fl: InFilter,
    negate: bool,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(!fl.bound.is_tuple);
    assert(fl.bound.names.len == 1);
    assert(fl.bound.set_node != invalid);
    const t = self.tasks.items[ti];
    switch (t.step) {
        0 => {
            const saved = self.next_local;
            const vslot = self.alloc_locals(1) orelse return;
            self.tasks.items[ti].slot = saved;
            self.tasks.items[ti].aux1 = vslot;
            try self.step_push(ti, 1, t, .{ .kind = .expr, .node = elem_node });
        },
        1 => try self.in_filter_probe(ti, t, @intCast(t.aux1), fl, 2),
        2 => try self.in_filter_test(ti, t, fl, 3),
        else => try self.in_filter_finish(t, negate),
    }
}
