//! Compiler set-filter membership, record equality and cost ordering.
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
const ir_types = @import("general_ir_types.zig");
const Op = ir_types.Op;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const Task = ir_comp_ctx.Task;
const ir_comp_unchanged = @import("general_ir_comp_unchanged.zig");
const InFilter = ir_comp_unchanged.InFilter;
const ir_packed = @import("general_ir_packed.zig");
const PackedCode = ir_packed.PackedCode;
const is_safe_lazy_set_node = Compiler.is_safe_lazy_set_node;

/// Spills the element into `vslot`, reloads it, and queues the filter's domain set.
pub fn in_filter_probe(
    self: *Compiler,
    ti: usize,
    t: Task,
    vslot: u16,
    fl: InFilter,
    next_step: u16,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(next_step > t.step);
    _ = try self.emit(.{ .op = .store_local, .a = vslot }, t.node);
    _ = try self.emit(.{ .op = .load_local, .a = vslot }, t.node);
    self.tasks.items[ti].step = next_step;
    try self.push_expr_lazy(fl.bound.set_node, fl.set_env, t.primed, true, fl.set_bind);
}

/// Emits the membership test and a short-circuit jump, binds the filter variable, and
/// queues the predicate.
pub fn in_filter_test(
    self: *Compiler,
    ti: usize,
    t: Task,
    fl: InFilter,
    next_step: u16,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(next_step > t.step);
    _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
    const jskip = try self.emit(.{ .op = .jmp_false_keep }, t.node);
    const br = (try self.bind_single_bound(
        fl.bound,
        @intCast(t.aux1),
        0,
        fl.set_bind,
    )) orelse return;
    self.tasks.items[ti].aux2 = br.base;
    self.tasks.items[ti].aux3 = jskip;
    self.tasks.items[ti].step = next_step;
    try self.push_at(.expr, fl.pred, fl.set_env, t.primed, br.head);
}

pub fn in_filter_finish(self: *Compiler, t: Task, negate: bool) error{OutOfMemory}!void {
    assert(t.kind == .expr or t.kind == .in_filter);
    assert(t.aux3 < self.code.items.len);
    self.binds.shrinkRetainingCapacity(t.aux2);
    _ = try self.emit(.{ .op = .to_bool }, t.node);
    self.code.items[t.aux3].a = self.rel_pc();
    if (negate) _ = try self.emit(.{ .op = .not_op, .a = 1 }, t.node);
    self.release_locals(t.slot);
    _ = self.tasks.pop();
}

const ApplyFilterTarget = struct {
    def_id: DefId,
    body: NodeId,
    body_env: u32,
    args: []const NodeId,
    base_bind: u16,
    arg_env: u32,
    arg_bl: u16,
};

pub fn resolve_apply_filter_target(
    self: *Compiler,
    rhs0: NodeId,
    env0: u32,
    bl0: u16,
) ?ApplyFilterTarget {
    assert(rhs0 != invalid);
    assert(env0 < self.env.cells.items.len);
    const u = self.unwrap_thunk(rhs0, env0, bl0) orelse return null;
    const ap = switch (self.env.node(u.node)) {
        .apply => |a| a,
        else => return null,
    };
    const all_args = self.env.node_ids(ap.args);
    var d: DefId = invalid;
    var body_env: u32 = invalid;
    var eff_args = all_args;
    var base_bind: u16 = 0;
    if (ap.module_alias == invalid) {
        if (self.lookup_bind(ap.op_name, u.bl)) |lb| {
            if (lb.kind != .let_def) return null;
            d = lb.def_id;
            body_env = lb.env;
            base_bind = lb.bind_base;
        }
    }
    if (d == invalid) {
        const res = self.env.resolve_ref(ap.op_name, ap.module_alias, u.env, all_args) catch
            return null;
        if (res.kind != .sym or res.sym.kind != .def) return null;
        const ov_res = self.resolve_pure_def_override(res.sym.id, res.scope) orelse return null;
        d = ov_res.d;
        body_env = self.env.scopes.items[ov_res.scope].root;
        eff_args = all_args[res.skip..];
    }
    const def = self.env.def_of(d);
    if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) return null;
    const prms = self.env.def_params(d);
    if (prms.len != eff_args.len or prms.len == 0) return null;
    for (prms) |p| if (p.arity != 0) return null;
    if (self.env.node(def.body) != .set_filter) return null;
    const sf = self.env.node(def.body).set_filter;
    if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid) {
        return null;
    }
    assert(body_env < self.env.cells.items.len);
    return .{
        .def_id = d,
        .body = def.body,
        .body_env = body_env,
        .args = eff_args,
        .base_bind = base_bind,
        .arg_env = u.env,
        .arg_bl = u.bl,
    };
}

pub fn try_compile_in_apply_filter(
    self: *Compiler,
    ti: usize,
    elem_node: NodeId,
    rhs0: NodeId,
    negate: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(elem_node != invalid);
    assert(rhs0 != invalid);
    const t = self.tasks.items[ti];
    assert(t.step == 0);
    if (self.inline_depth >= max_inline_depth) return false;
    const tgt = self.resolve_apply_filter_target(rhs0, t.env, t.bind_limit) orelse
        return false;
    const prms = self.env.def_params(tgt.def_id);
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = tgt.base_bind;
    for (prms, tgt.args) |p, arg| {
        head = (try self.push_bind(.{
            .name = p.name,
            .kind = .thunk,
            .prev = head,
            .node = arg,
            .env = tgt.arg_env,
            .bind_base = tgt.arg_bl,
        })) orelse return false;
    }
    self.inline_depth += 1;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    try self.push_task(.{
        .kind = .in_filter,
        .node = t.node,
        .env = tgt.body_env,
        .primed = t.primed,
        .lazy = negate,
        .bind_limit = head,
        .aux4 = tgt.body,
    });
    try self.push_child(t, .{ .kind = .expr, .node = elem_node });
    return true;
}

pub fn step_compile_in_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .in_filter);
    assert(self.env.node(t.aux4) == .set_filter);
    assert(t.env < self.env.cells.items.len);
    const sf = self.env.node(t.aux4).set_filter;
    const fl: InFilter = .{
        .bound = sf.bound,
        .pred = sf.pred,
        .set_env = t.env,
        .set_bind = t.bind_limit,
    };
    switch (t.step) {
        0 => {
            const saved = self.next_local;
            const vslot = self.alloc_locals(1) orelse return;
            self.tasks.items[ti].slot = saved;
            self.tasks.items[ti].aux1 = vslot;
            try self.in_filter_probe(ti, t, vslot, fl, 1);
        },
        1 => try self.in_filter_test(ti, t, fl, 2),
        else => try self.in_filter_finish(t, t.lazy),
    }
}

pub fn is_lazy_subseteq_rhs(
    self: *const Compiler,
    root: NodeId,
    env_id: u32,
    bl: u16,
) error{OutOfMemory}!bool {
    assert(root != invalid);
    assert(env_id < self.env.cells.items.len);
    var cur = root;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        switch (self.env.node(cur)) {
            .label => |lb| cur = lb.body,
            .record_set => return true,
            .op => |o| return switch (o.kind) {
                .fcn_set, .powerset, .cross, .cup, .cap, .set_diff, .big_union => true,
                else => false,
            },
            .ident => |id| {
                if (id.module_alias == invalid and self.lookup_bind(id.name, bl) != null) {
                    return false;
                }
                const res = self.env.resolve_ref(
                    id.name,
                    id.module_alias,
                    env_id,
                    &.{},
                ) catch |err| return false_unless_oom(err);
                if (res.kind != .sym) return false;
                if (res.sym.kind == .constant) return true;
                return res.sym.kind == .def and
                    self.env.def_params(res.sym.id).len == 0 and
                    self.env.def_level.items[res.sym.id] == 0;
            },
            else => return false,
        }
    }
    return false;
}

pub fn single_field_rec_name(self: *const Compiler, n0: NodeId, env0: u32, bl0: u16) ?StrId {
    assert(n0 != invalid);
    assert(env0 < self.env.cells.items.len);
    const u = self.unwrap_field_rec_base(n0, env0, bl0);
    var cur = u.node;
    while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
    switch (self.env.node(cur)) {
        .record => |r| {
            const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
            return if (fds.len == 1) fds[0].name else null;
        },
        .ident, .apply => {
            const rd = self.resolve_direct_pure_def(cur, u.env, u.bind_limit) orelse
                return null;
            var b = self.env.def_of(rd.def_id).body;
            while (self.env.node(b) == .label) b = self.env.node(b).label.body;
            if (self.env.node(b) == .record) {
                const fds = AstStore.get_slice(
                    ast.FieldNode,
                    &self.env.store.field_nodes,
                    self.env.node(b).record,
                );
                return if (fds.len == 1) fds[0].name else null;
            }
            return null;
        },
        else => return null,
    }
}

pub fn fields_distinct_and_sorted(self: *const Compiler, names: []const StrId) ?bool {
    assert(names.len >= 1);
    assert(names.len <= 16);
    var sorted = true;
    for (names, 0..) |na, i| {
        for (names[0..i]) |prev| if (prev == na) return null;
        if (i > 0) {
            const sp = self.env.pool.strings;
            if (std.mem.order(u8, sp.get(names[i - 1]), sp.get(na)) != .lt) sorted = false;
        }
    }
    return sorted;
}

pub fn try_compile_eq_struct(
    self: *Compiler,
    ti: usize,
    neg: bool,
    lhs: NodeId,
    rhs: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(lhs != invalid);
    assert(rhs != invalid);
    const t = self.tasks.items[ti];
    if (self.single_field_rec_name(lhs, t.env, t.bind_limit)) |fl| {
        if (self.single_field_rec_name(rhs, t.env, t.bind_limit)) |fr| {
            if (fl == fr) {
                self.tasks.items[ti].aux2 = @intCast(self.code.items.len);
                try self.step_push(ti, 1, t, .{ .kind = .field_proj, .node = rhs, .aux4 = fr });
                try self.push_child(t, .{ .kind = .field_proj, .node = lhs, .aux4 = fl });
                return true;
            }
        }
    }
    // Check literal on LHS (RHS trailing ctor is fused by try_fuse_trailing_eq_ctor).
    var lc = lhs;
    while (self.env.node(lc) == .label) lc = self.env.node(lc).label.body;
    if (self.env.node(lc) == .record) {
        return self.try_compile_eq_lhs_rec(ti, neg, self.env.node(lc).record, rhs);
    }
    if (self.env.node(lc) == .op and self.env.node(lc).op.kind == .tuple) {
        const ta = self.env.node_ids(self.env.node(lc).op.args);
        if (ta.len >= 1 and ta.len <= 16) return self.try_compile_eq_lhs_tup(ti, neg, ta, rhs);
    }
    return false;
}

pub fn try_compile_eq_lhs_rec(
    self: *Compiler,
    ti: usize,
    neg: bool,
    fields_r: ast.RangeSlice,
    rhs: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(rhs != invalid);
    const t = self.tasks.items[ti];
    const fds = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, fields_r);
    if (fds.len == 0 or fds.len > 16) return false;
    if (self.field_names.items.len + fds.len >= std.math.maxInt(u16)) return false;
    var names: [16]StrId = undefined;
    var all_lit = true;
    for (fds, 0..) |fd, k| {
        names[k] = fd.name;
        const e = self.env.node(fd.node);
        if (e != .bool_lit and e != .int_lit and e != .str_lit) all_lit = false;
    }
    if (all_lit) return false;
    const sorted = self.fields_distinct_and_sorted(names[0..fds.len]) orelse return false;
    const fbase: u16 = @intCast(self.field_names.items.len);
    try self.field_names.appendSlice(self.gpa, names[0..fds.len]);
    const fl: u8 = 1 | 4 | (@as(u8, @intFromBool(sorted)) << 3);
    const tk = &self.tasks.items[ti];
    tk.aux1 = fbase;
    tk.aux2 = @intCast(fds.len);
    tk.aux3 = fl;
    tk.step = 3;
    _ = neg;
    try self.push_child(t, .{ .kind = .expr, .node = rhs });
    var k = fds.len;
    while (k > 0) {
        k -= 1;
        try self.push_child(t, .{ .kind = .expr, .node = fds[k].node });
    }
    return true;
}

pub fn try_compile_eq_lhs_tup(
    self: *Compiler,
    ti: usize,
    neg: bool,
    elems: []const NodeId,
    rhs: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(elems.len >= 1);
    assert(elems.len <= 16);
    const t = self.tasks.items[ti];
    var all_lit = true;
    for (elems) |el| {
        const e = self.env.node(el);
        if (e != .bool_lit and e != .int_lit and e != .str_lit) all_lit = false;
    }
    if (all_lit) return false;
    const tk = &self.tasks.items[ti];
    tk.aux2 = @intCast(elems.len);
    tk.aux3 = 2 | 4;
    tk.step = 4;
    _ = neg;
    try self.push_child(t, .{ .kind = .expr, .node = rhs });
    var k = elems.len;
    while (k > 0) {
        k -= 1;
        try self.push_child(t, .{ .kind = .expr, .node = elems[k] });
    }
    return true;
}

pub fn try_fuse_trailing_eq_ctor(self: *Compiler, start_pc: u32, neg: bool) bool {
    assert(start_pc <= self.code.items.len);
    assert(self.unit_code_start <= start_pc);
    if (self.code.items.len <= start_pc + 1) return false;
    const last_idx = self.code.items.len - 1;
    const last = self.code.items[last_idx];
    if (last.op != .mk_record and last.op != .mk_tuple) return false;
    if (last.a == 0 or last.a > 16) return false;
    const last_rel: u16 = @intCast(last_idx - self.unit_code_start);
    const end_rel: u16 = @intCast(self.code.items.len - self.unit_code_start);
    for (self.code.items[start_pc..last_idx]) |bi| {
        const jt = PackedCode.inst_jmp_target(bi);
        if (jt == last_rel or jt == end_rel) return false;
        if ((bi.op == .quant_next or bi.op == .choose_next) and
            (bi.a == last_rel or bi.a == end_rel or bi.b == last_rel or bi.b == end_rel))
        {
            return false;
        }
    }
    const eop: Op = if (neg) .ne else .eq;
    if (last.op == .mk_record) {
        const names = self.field_names.items[last.b..][0..last.a];
        const sorted = self.fields_distinct_and_sorted(names) orelse return false;
        const fl: u8 = 1 | (@as(u8, @intFromBool(sorted)) << 3);
        self.code.items[last_idx] = .{ .op = eop, .flags = fl, .a = last.a, .b = last.b };
        return true;
    }
    self.code.items[last_idx] = .{ .op = eop, .flags = 2, .a = last.a };
    return true;
}

pub fn emit_simple_op_done(
    self: *Compiler,
    t: Task,
    vm_op: Op,
    argc: usize,
) error{OutOfMemory}!void {
    assert(argc <= 64);
    assert(self.code.items.len == self.spans.items.len);
    assert(t.node != invalid);
    if (t.step == 2) {
        _ = try self.emit(.{
            .op = .in_domain,
            .flags = @intFromBool(vm_op == .not_in_set),
        }, t.node);
    } else if (t.step == 3) {
        _ = try self.emit(.{
            .op = vm_op,
            .flags = @intCast(t.aux3),
            .a = @intCast(t.aux2),
            .b = @intCast(t.aux1),
        }, t.node);
    } else if (t.step == 4) {
        _ = try self.emit_fa(vm_op, @intCast(t.aux3), @intCast(t.aux2), t.node);
    } else if ((vm_op == .eq or vm_op == .ne) and
        self.try_fuse_trailing_eq_ctor(t.aux2, vm_op == .ne))
    {} else {
        _ = try self.emit(.{ .op = vm_op, .a = @intCast(argc) }, t.node);
    }
    assert(self.code.items.len == self.spans.items.len);
}

pub fn compile_simple_op(
    self: *Compiler,
    ti: usize,
    vm_op: Op,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.node != invalid);
    assert(t.kind == .expr);
    assert(t.env < self.env.cells.items.len);
    if (t.step == 0) {
        if (args.len > 64) {
            self.aborted = true;
            return;
        }
        if ((vm_op == .eq or vm_op == .ne) and args.len == 2) {
            if (try self.try_compile_eq_struct(ti, vm_op == .ne, args[0], args[1])) return;
        }
        if ((vm_op == .in_set or vm_op == .not_in_set) and args.len == 2) {
            if (self.unwrap_domain_arg(args[1])) |dom_arg| {
                try self.step_push(ti, 2, t, .{ .kind = .expr, .node = dom_arg, .lazy = true });
                try self.push_child(t, .{ .kind = .expr, .node = args[0], .lazy = false });
                return;
            }
        }
        self.tasks.items[ti].aux2 = @intCast(self.code.items.len);
        self.tasks.items[ti].step = 1;
        var k = args.len;
        while (k > 0) {
            k -= 1;
            const arg_lazy = (vm_op == .domain and k == 0) or
                (vm_op == .mk_tuple and t.lazy) or
                ((vm_op == .in_set or vm_op == .not_in_set) and k == 1) or
                ((vm_op == .fcn_set or vm_op == .powerset or vm_op == .cross) and t.lazy and
                    is_safe_lazy_set_node(self.env, args[k])) or
                (vm_op == .subseteq and k == 1 and
                    try self.is_lazy_subseteq_rhs(args[k], t.env, t.bind_limit));
            try self.push_child(t, .{ .kind = .expr, .node = args[k], .lazy = arg_lazy });
        }
        return;
    }
    _ = self.tasks.pop();
    try self.emit_simple_op_done(t, vm_op, args.len);
}

const CostItem = struct { node: NodeId, env: u32, depth: u8 };

pub fn push_cost_ref(
    env: *ModelEnv,
    name: StrId,
    alias: StrId,
    argc: usize,
    cur: CostItem,
    stack: *[24]CostItem,
    sp: *usize,
    cost: *u8,
) void {
    assert(name != invalid);
    assert(cur.env < env.cells.items.len);
    assert(sp.* <= stack.len);
    if (cur.depth >= 2 or sp.* >= stack.len) return;
    const err_len = env.pool.err_msg.items.len;
    defer env.pool.restore_err_len(err_len);
    const res = env.resolve_ref(name, alias, cur.env, &.{}) catch return;
    if (res.kind == .local) {
        const cell = env.cells.items[res.cell];
        if (cell.kind == .thunk and cell.a != invalid and cell.b < env.cells.items.len) {
            stack[sp.*] = .{ .node = cell.a, .env = cell.b, .depth = cur.depth + 1 };
            sp.* += 1;
        }
        return;
    }
    if (res.kind == .sym and res.sym.kind == .def) {
        const d = env.def_of(res.sym.id);
        const next_env = if (res.env < env.cells.items.len) res.env else cur.env;
        if (d.body != invalid and !d.is_recursive and env.def_params(res.sym.id).len == argc) {
            if (argc == 0) cost.* = @min(cost.* +| 1, 15);
            stack[sp.*] = .{ .node = d.body, .env = next_env, .depth = cur.depth + 1 };
            sp.* += 1;
        }
    }
}

pub fn push_cost_node(stack: *[24]CostItem, sp: *usize, node: NodeId, env_id: u32, depth: u8) void {
    assert(sp.* <= stack.len);
    assert(depth <= 4);
    if (node != invalid and sp.* < stack.len) {
        stack[sp.*] = .{ .node = node, .env = env_id, .depth = depth };
        sp.* += 1;
    }
}

pub fn step_cost_node(
    env: *ModelEnv,
    cur: CostItem,
    stack: *[24]CostItem,
    sp: *usize,
    cost: *u8,
) void {
    assert(cur.node != invalid);
    assert(cur.env < env.cells.items.len);
    assert(sp.* <= stack.len);
    switch (env.node(cur.node)) {
        .label => |l| push_cost_node(stack, sp, l.body, cur.env, cur.depth),
        .ident => |id| push_cost_ref(env, id.name, id.module_alias, 0, cur, stack, sp, cost),
        .quant, .set_filter, .set_map, .choose, .fcn_def => cost.* = @min(cost.* +| 3, 15),
        .case_expr => cost.* = @min(cost.* +| 2, 15),
        .record, .except => cost.* = @min(cost.* +| 1, 15),
        .let_in => |l| {
            cost.* = @min(cost.* +| 1, 15);
            push_cost_node(stack, sp, l.body, cur.env, cur.depth);
            for (AstStore.get_slice(DefId, &env.store.def_ids, l.defs)) |did| {
                push_cost_node(stack, sp, env.def_of(did).body, cur.env, cur.depth);
            }
        },
        .apply => |a| {
            const txt = env.name_text(a.op_name);
            const add: u8 = if (std.mem.eql(u8, txt, "Sum") or
                std.mem.eql(u8, txt, "FoldFunctionOnSet") or
                std.mem.eql(u8, txt, "FoldFunction") or
                std.mem.eql(u8, txt, "FoldSet")) 3 else 1;
            cost.* = @min(cost.* +| add, 15);
            const a_ids = env.node_ids(a.args);
            for (a_ids) |c| push_cost_node(stack, sp, c, cur.env, cur.depth);
            push_cost_ref(env, a.op_name, a.module_alias, a_ids.len, cur, stack, sp, cost);
        },
        .op => |o| {
            if (o.kind == .enabled) cost.* = @min(cost.* +| 12, 15);
            for (env.node_ids(o.args)) |c| push_cost_node(stack, sp, c, cur.env, cur.depth);
        },
        .if_expr => |i| {
            cost.* = @min(cost.* +| 1, 15);
            for ([_]NodeId{ i.cond, i.then_br, i.else_br }) |c| push_cost_node(
                stack,
                sp,
                c,
                cur.env,
                cur.depth,
            );
        },
        else => {},
    }
}

pub fn short_circuit_arg_cost(env: *ModelEnv, root: NodeId, root_env: u32) u8 {
    assert(root != invalid);
    assert(env.frozen);
    assert(root_env < env.cells.items.len);
    var stack: [24]CostItem = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = root, .env = root_env, .depth = 0 };
    var cost: u8 = 0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 48) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        if (cur.node == invalid) continue;
        step_cost_node(env, cur, &stack, &sp, &cost);
    }
    return cost;
}
