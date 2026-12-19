//! Compiler function application, field access and EXCEPT updates.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const eval = @import("eval.zig");
const ir_types = @import("general_ir_types.zig");
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const Task = ir_comp_ctx.Task;
const is_memo_worthy_op = Compiler.is_memo_worthy_op;

pub fn compile_fcn_apply(
    self: *Compiler,
    ti: usize,
    fcn: NodeId,
    args_r: ast.RangeSlice,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    assert(t.env < self.env.cells.items.len);
    const args = self.env.node_ids(args_r);
    if (t.step == 0) {
        if (args.len == 0 or args.len > 16) {
            self.aborted = true;
            return;
        }
        if (try self.try_compile_rec_fcn_apply(ti, fcn, args)) return;
        if (args.len == 1) {
            if (self.resolve_tuple_proj(fcn, args[0], t.env, t.bind_limit)) |proj| {
                self.tasks.items[ti].node = proj.node;
                self.tasks.items[ti].env = proj.env;
                self.tasks.items[ti].bind_limit = proj.bl;
                return;
            }
            if (try self.try_compile_direct_apply(ti, fcn, args[0])) return;
        } else if (args.len == 2) {
            if (try self.try_compile_direct_pair_apply(ti, fcn, args)) return;
        }
        if (try self.try_compile_beta_fcn_apply(ti, fcn, args_r)) return;
        self.tasks.items[ti].step = 1;
        var k = args.len;
        while (k > 0) {
            k -= 1;
            try self.push_child(t, .{ .kind = .expr, .node = args[k] });
        }
        try self.push_child(t, .{ .kind = .expr, .node = fcn, .lazy = true });
        return;
    }
    _ = self.tasks.pop();
    if (t.step == 2) {
        _ = try self.emit_fa(.load_cur_var_idx1, @intCast(t.aux2), @intCast(t.aux1), t.node);
    } else if (t.step == 3) {
        _ = try self.emit_fa(.load_cur_var_idx2, @intCast(t.aux2), @intCast(t.aux1), t.node);
    } else {
        _ = try self.emit(.{ .op = .fcn_apply, .a = @intCast(args.len) }, t.node);
    }
    assert(self.code.items.len == self.spans.items.len);
}

const FusedFieldRec = struct {
    node: NodeId,
    env: u32,
    bind_limit: u16,
    unwrapped: bool,
};

pub fn is_cheap_fused_key(self: *const Compiler, node: NodeId) bool {
    assert(node != invalid);
    assert(self.env.frozen);
    return switch (self.env.node(node)) {
        .ident, .int_lit, .str_lit, .bool_lit => true,
        .field_access => |fa| self.env.node(fa.rec) == .ident,
        else => false,
    };
}

pub fn unwrap_field_rec_base(
    self: *const Compiler,
    rec: NodeId,
    env_id: u32,
    bind_limit: u16,
) FusedFieldRec {
    assert(rec != invalid);
    assert(env_id < self.env.cells.items.len);
    const r = self.unwrap_chain(false, false, 6, rec, env_id, bind_limit).?;
    assert(r.bl <= bind_limit);
    return .{
        .node = r.node,
        .env = r.env,
        .bind_limit = r.bl,
        .unwrapped = r.node != rec or r.env != env_id or r.bl != bind_limit,
    };
}

pub fn try_compile_fused_field_access(
    self: *Compiler,
    ti: usize,
    rec: NodeId,
    field: StrId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(rec != invalid);
    const t = self.tasks.items[ti];
    const base = self.unwrap_field_rec_base(rec, t.env, t.bind_limit);
    if (self.as_var_ref(base.node, base.env, base.bind_limit, t.primed)) |vr| {
        _ = self.tasks.pop();
        const fi = (try self.intern_field(field)) orelse return true;
        _ = try self.emit(.{
            .op = .load_cur_var_field,
            .flags = @intFromBool(vr.is_nxt),
            .a = @intCast(vr.vi),
            .b = fi,
        }, t.node);
        return true;
    }
    const re = self.env.node(base.node);
    if (re != .fcn_apply) return false;
    const a2 = self.env.node_ids(re.fcn_apply.args);
    if (a2.len != 1) return false;
    if (base.unwrapped and !self.is_cheap_fused_key(a2[0])) return false;
    if (self.as_var_ref(re.fcn_apply.fcn, base.env, base.bind_limit, t.primed)) |vr| {
        self.tasks.items[ti].step = 2;
        self.tasks.items[ti].aux1 = vr.vi;
        self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
        try self.push_at(.expr, a2[0], base.env, t.primed, base.bind_limit);
        return true;
    }
    const inner = self.env.node(re.fcn_apply.fcn);
    if (inner != .fcn_apply) return false;
    const a1 = self.env.node_ids(inner.fcn_apply.args);
    if (a1.len != 1) return false;
    if (base.unwrapped and !self.is_cheap_fused_key(a1[0])) return false;
    const vr = self.as_var_ref(inner.fcn_apply.fcn, base.env, base.bind_limit, t.primed) orelse
        return false;
    self.tasks.items[ti].step = 3;
    self.tasks.items[ti].aux1 = vr.vi;
    self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
    try self.push_at(.expr, a2[0], base.env, t.primed, base.bind_limit);
    try self.push_at(.expr, a1[0], base.env, t.primed, base.bind_limit);
    return true;
}

pub fn body_may_produce_record(self: *const Compiler, n0: NodeId, field: StrId) bool {
    assert(n0 != invalid);
    assert(field != invalid);
    var stk: [16]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = n0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 24) : (steps += 1) {
        sp -= 1;
        var cur = stk[sp];
        while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
        switch (self.env.node(cur)) {
            .record => |r| {
                const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
                for (fds) |fd| if (fd.name == field) return true;
            },
            .let_in => |l| {
                if (l.insts.len == 0 and sp < stk.len) {
                    stk[sp] = l.body;
                    sp += 1;
                }
            },
            .if_expr => |ie| {
                if (sp + 2 <= stk.len) {
                    stk[sp] = ie.then_br;
                    stk[sp + 1] = ie.else_br;
                    sp += 2;
                }
            },
            else => {},
        }
    }
    return false;
}

pub fn call_returns_record(
    self: *const Compiler,
    node: NodeId,
    env: u32,
    bl: u16,
    field: StrId,
) bool {
    assert(node != invalid);
    assert(field != invalid);
    const rd = self.resolve_direct_pure_def(node, env, bl) orelse return false;
    const d = rd.def_id;
    if (rd.n_args == 0 and rd.res.kind == .sym and rd.res.scope < self.env.scopes_frozen and
        self.env.def_level.items[d] == 1 and is_memo_worthy_op(self.env, d))
    {
        return false;
    }
    return self.body_may_produce_record(self.env.def_of(d).body, field);
}

pub fn try_start_field_proj(self: *Compiler, ti: usize, rec: NodeId, field: StrId) bool {
    assert(ti < self.tasks.items.len);
    assert(rec != invalid);
    const t = self.tasks.items[ti];
    const base = self.unwrap_field_rec_base(rec, t.env, t.bind_limit);
    var cur = base.node;
    while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
    const ok = switch (self.env.node(cur)) {
        .record => true,
        .if_expr, .let_in => self.body_may_produce_record(cur, field),
        .except => |ex| self.except_proj_other_field(
            ex.updates,
            field,
            base.env,
            base.bind_limit,
        ),
        .ident, .apply => self.call_returns_record(cur, base.env, base.bind_limit, field),
        else => false,
    };
    if (!ok) return false;
    self.tasks.items[ti] = .{
        .kind = .field_proj,
        .node = cur,
        .env = base.env,
        .primed = t.primed,
        .lazy = t.lazy,
        .aux4 = field,
        .bind_limit = base.bind_limit,
    };
    return true;
}

pub fn except_proj_other_field(
    self: *const Compiler,
    updates_r: ast.RangeSlice,
    field: StrId,
    env: u32,
    bl: u16,
) bool {
    assert(field != invalid);
    assert(env < self.env.cells.items.len);
    const ups = self.slice_exc_ups(updates_r);
    if (ups.len != 1) return false;
    const path = self.slice_exc_paths(ups[0].path);
    if (path.len != 1 or !path[0].is_field or path[0].field_name == field) return false;
    return !self.expr_uses_at(ups[0].value) and
        self.is_trivial_total_expr(ups[0].value, env, bl);
}

pub fn fallback_field_proj(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(self.env.frozen);
    const t = self.tasks.items[ti];
    try self.step_push(ti, 9, t, .{ .kind = .expr, .node = t.node, .lazy = true });
}

pub fn step_compile_field_proj(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(self.env.frozen);
    const t = self.tasks.items[ti];
    const field: StrId = t.aux4;
    if (t.step == 9) {
        _ = self.tasks.pop();
        const fi = (try self.intern_field(field)) orelse return;
        _ = try self.emit(.{ .op = .field_access, .a = fi }, t.node);
        return;
    }
    switch (self.env.node(t.node)) {
        .label => |lb| self.tasks.items[ti].node = lb.body,
        .record => |fields_r| {
            const fds = AstStore.get_slice(
                ast.FieldNode,
                &self.env.store.field_nodes,
                fields_r,
            );
            var match_n: NodeId = invalid;
            var others_ok = true;
            for (fds) |fd| {
                if (fd.name == field) {
                    if (match_n != invalid) others_ok = false;
                    match_n = fd.node;
                } else if (!self.is_trivial_total_expr(fd.node, t.env, t.bind_limit)) {
                    others_ok = false;
                }
            }
            if (match_n != invalid and others_ok) {
                self.tasks.items[ti] = t.child(.{
                    .kind = .expr,
                    .node = match_n,
                    .lazy = t.lazy,
                });
                return;
            }
            try self.fallback_field_proj(ti);
        },
        .if_expr => |ie| try self.compile_if(false, ti, ie.cond, ie.then_br, ie.else_br),
        .let_in => |l| try self.compile_let(ti, l.defs, l.insts, l.body, false),
        .except => |ex| {
            if (self.except_proj_other_field(ex.updates, field, t.env, t.bind_limit)) {
                self.tasks.items[ti].node = ex.base;
                return;
            }
            try self.fallback_field_proj(ti);
        },
        .ident, .apply => {
            if (t.step == 0 and try self.try_compile_fused_field_access(ti, t.node, field)) {
                return;
            }
            if (t.step == 0 and
                self.call_returns_record(t.node, t.env, t.bind_limit, field) and
                try self.try_inline_call(ti, false)) return;
            try self.fallback_field_proj(ti);
        },
        else => try self.fallback_field_proj(ti),
    }
}

pub fn compile_field_access(
    self: *Compiler,
    ti: usize,
    rec: NodeId,
    field: StrId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    assert(t.env < self.env.cells.items.len);
    if (t.step == 0) {
        if (try self.try_compile_fused_field_access(ti, rec, field)) return;
        if (self.try_start_field_proj(ti, rec, field)) return;
        try self.step_push(ti, 1, t, .{ .kind = .expr, .node = rec, .lazy = true });
        return;
    }
    _ = self.tasks.pop();
    const fi = (try self.intern_field(field)) orelse return;
    if (t.step == 2) {
        _ = try self.emit(.{
            .op = .load_cur_var_idx1_field,
            .flags = @intCast(t.aux2),
            .a = @intCast(t.aux1),
            .b = fi,
        }, t.node);
    } else if (t.step == 3) {
        _ = try self.emit(.{
            .op = .load_cur_var_idx2_field,
            .flags = @intCast(t.aux2),
            .a = @intCast(t.aux1),
            .b = fi,
        }, t.node);
    } else {
        _ = try self.emit(.{ .op = .field_access, .a = fi }, t.node);
    }
    assert(self.code.items.len == self.spans.items.len);
}

pub fn compile_record_like(
    self: *Compiler,
    ti: usize,
    fields_r: ast.RangeSlice,
    op: Op,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(op == .mk_record or op == .mk_rec_set);
    const t = self.tasks.items[ti];
    const fields = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, fields_r);
    if (t.step == 0) {
        if (fields.len == 0 or fields.len > 32) {
            self.aborted = true;
            return;
        }
        const fbase: u16 = @intCast(self.field_names.items.len);
        if (self.field_names.items.len + fields.len >= std.math.maxInt(u16)) {
            self.aborted = true;
            return;
        }
        for (fields) |fd| try self.field_names.append(self.gpa, fd.name);
        self.tasks.items[ti].aux1 = fbase;
        self.tasks.items[ti].aux2 = @intCast(self.code.items.len);
        self.tasks.items[ti].step = 1;
        var k = fields.len;
        while (k > 0) {
            k -= 1;
            try self.push_child(t, .{
                .kind = .expr,
                .node = fields[k].node,
                .lazy = op == .mk_record and t.lazy,
            });
        }
        return;
    }
    _ = self.tasks.pop();
    if (op == .mk_record and try self.try_fold_const_record(t, fields.len)) return;
    _ = try self.emit(.{ .op = op, .a = @intCast(fields.len), .b = @intCast(t.aux1) }, t.node);
    assert(self.code.items.len == self.spans.items.len);
}

pub fn try_fold_const_record(self: *Compiler, t: Task, n_fields: usize) error{OutOfMemory}!bool {
    assert(n_fields > 0);
    assert(n_fields <= 32);
    assert(t.aux2 <= self.code.items.len);
    const start: usize = t.aux2;
    if (self.code.items.len != start + n_fields) return false;
    var vals: [32]ValueId = undefined;
    for (self.code.items[start..], 0..) |inst, k| {
        if (inst.op != .load_const) return false;
        vals[k] = self.consts.items[inst.a];
    }
    const names = self.field_names.items[t.aux1..][0..n_fields];
    const raw = self.env.pool.mk_record(names, vals[0..n_fields]) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.env.pool.err_msg.clearRetainingCapacity();
            return false;
        },
    };
    const pvid = self.env.pool.promote(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => {
            self.env.pool.err_msg.clearRetainingCapacity();
            return false;
        },
    };
    const ci = (try self.intern_const(pvid)) orelse return false;
    self.code.shrinkRetainingCapacity(start);
    self.spans.shrinkRetainingCapacity(start);
    if (self.field_names.items.len == t.aux1 + n_fields) {
        self.field_names.shrinkRetainingCapacity(t.aux1);
    }
    _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
    return true;
}

pub fn compile_except(
    self: *Compiler,
    ti: usize,
    base: NodeId,
    updates_r: ast.RangeSlice,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    assert(base != invalid);
    assert(t.env < self.env.cells.items.len);
    const ups = self.slice_exc_ups(updates_r);
    if (t.step == 0) return self.compile_except_start(ti, base, ups);
    const u_idx = t.aux3;
    if (u_idx >= ups.len) {
        self.release_locals(t.slot);
        _ = self.tasks.pop();
        return;
    }
    try self.compile_except_update(ti, ups[u_idx]);
}

pub fn compile_except_start(
    self: *Compiler,
    ti: usize,
    base: NodeId,
    ups: []const ast.ExceptUpdate,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(base != invalid);
    const t = self.tasks.items[ti];
    if (ups.len == 0) {
        self.aborted = true;
        return;
    }
    for (ups) |up| {
        if (up.path.len == 0 or up.path.len > 16) {
            self.aborted = true;
            return;
        }
    }
    const at_slot = self.alloc_locals(1) orelse return;
    self.tasks.items[ti].slot = at_slot;
    self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
    self.tasks.items[ti].aux2 = 0;
    self.tasks.items[ti].aux3 = 0;
    self.tasks.items[ti].aux4 = 0;
    try self.step_push(ti, 1, t, .{ .kind = .expr, .node = base, .lazy = true });
}

pub fn step_except_update_impl(
    self: *Compiler,
    comptime is_var: bool,
    ti: usize,
    path: []const ast.ExceptPathElem,
    val_node: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(path.len > 0);
    assert(path.len <= 16);
    const t = self.tasks.items[ti];
    const p_idx = t.aux4;
    if (t.aux2 == 0) {
        if (p_idx == 0) {
            if (is_var) {
                try self.patches.append(self.gpa, @intCast(self.patches.items.len));
                self.tasks.items[ti].step = @intCast(self.patches.items.len);
            } else {
                self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
            }
        }
        self.tasks.items[ti].aux2 = 1;
        return self.compile_except_key(path[p_idx], t);
    }
    if (t.aux2 == 1) {
        const is_last = p_idx + 1 == path.len;
        const fl: u8 = if (!is_var)
            @intFromBool(is_last)
        else if (!is_last)
            0
        else if (self.expr_uses_at(val_node))
            1
        else
            2;
        const spc = try self.emit(.{
            .op = if (is_var) .except_var_step else .except_step,
            .flags = fl,
            .a = t.slot,
            .c = @intCast(p_idx),
        }, t.node);
        try self.patches.append(self.gpa, spc);
        if (!is_last) {
            self.tasks.items[ti].aux4 = p_idx + 1;
            self.tasks.items[ti].aux2 = 0;
            return;
        }
        self.tasks.items[ti].aux2 = 2;
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(eval.at_name, t.bind_limit, t.slot)) orelse return;
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_child(t, .{
            .kind = .expr,
            .node = val_node,
            .primed = if (is_var) false else t.primed,
            .bind_limit = head,
        });
        return;
    }
    const tail_op: Op = if (is_var) .except_var_write else .except_unwind;
    _ = try self.emit_loc(tail_op, @intCast(path.len), t.node);
    const skip_rel = self.rel_pc();
    const pbase: usize = if (is_var) t.step else t.aux1;
    for (self.patches.items[pbase..]) |spc| self.code.items[spc].b = skip_rel;
    self.patches.shrinkRetainingCapacity(if (is_var) pbase - 1 else pbase);
    const tk = &self.tasks.items[ti];
    if (is_var) tk.step = 1;
    tk.aux2 = 0;
    tk.aux4 = 0;
    tk.aux3 = t.aux3 + 1;
}

pub fn compile_except_update(
    self: *Compiler,
    ti: usize,
    up: ast.ExceptUpdate,
) error{OutOfMemory}!void {
    const path = self.slice_exc_paths(up.path);
    return self.step_except_update_impl(false, ti, path, up.value);
}

pub fn compile_except_key(
    self: *Compiler,
    pe: ast.ExceptPathElem,
    t: Task,
) error{OutOfMemory}!void {
    assert(t.node != invalid);
    assert(t.env < self.env.cells.items.len);
    if (pe.is_field) {
        const sv = self.env.pool.mk_str(pe.field_name) catch {
            self.aborted = true;
            return;
        };
        const ci = (try self.intern_const(sv)) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = ci }, t.node);
        return;
    }
    try self.push_child(t, .{ .kind = .expr, .node = pe.key_node });
}

pub fn is_cheap_except_key(self: *const Compiler, node: NodeId, bind_limit: u16) bool {
    assert(node != invalid);
    assert(self.env.frozen);
    return switch (self.env.node(node)) {
        .int_lit, .str_lit, .bool_lit => true,
        .ident => |id| blk: {
            if (id.module_alias != invalid or bind_limit == 0) break :blk true;
            const lb = self.lookup_bind(id.name, bind_limit) orelse break :blk true;
            break :blk switch (lb.kind) {
                .slot, .const_val => true,
                .thunk => lb.cache_slot != invalid_u16 or
                    (lb.node != invalid and switch (self.env.node(lb.node)) {
                        .int_lit, .str_lit, .bool_lit, .ident => true,
                        else => false,
                    }),
                else => false,
            };
        },
        else => false,
    };
}

pub fn except_prefix_cheap(
    self: *const Compiler,
    prefix: []const ast.ExceptPathElem,
    bind_limit: u16,
) bool {
    assert(prefix.len > 0);
    assert(prefix.len <= 16);
    for (prefix) |pe| {
        if (!pe.is_field and !self.is_cheap_except_key(pe.key_node, bind_limit)) return false;
    }
    return true;
}

pub fn append_flat_except_raw(
    self: *Compiler,
    ups: []const ast.ExceptUpdate,
    prefix_key: NodeId,
) error{OutOfMemory}!void {
    assert(ups.len > 0);
    assert(self.env.frozen);
    assert(self.flat_except_ups.items.len <= std.math.maxInt(u32));
    for (ups) |u| {
        const p = self.slice_exc_paths(u.path);
        const pstart: u32 = @intCast(self.flat_except_paths.items.len);
        if (prefix_key != invalid) {
            try self.flat_except_paths.append(
                self.gpa,
                .{ .is_field = false, .key_node = prefix_key, .field_name = invalid },
            );
        }
        try self.flat_except_paths.appendSlice(self.gpa, p);
        const plen: u8 = @intCast(p.len + @intFromBool(prefix_key != invalid));
        try self.flat_except_ups.append(self.gpa, .{
            .path_start = pstart,
            .path_len = plen,
            .value = u.value,
        });
    }
}
