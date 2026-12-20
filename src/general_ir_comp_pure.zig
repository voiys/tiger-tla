//! Compiler purity walks, flat bound preparation and bind slots.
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
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const ModelEnv = eval.ModelEnv;
const ir_match = @import("general_ir_match.zig");
const is_parallel_unsafe_builtin = ir_match.is_parallel_unsafe_builtin;
const fcn_is_self_recursive = ir_match.fcn_is_self_recursive;
const ir_types = @import("general_ir_types.zig");
const invalid_u16 = ir_types.invalid_u16;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const match_rec_set_extrema = ir_common.match_rec_set_extrema;
const max_inline_depth = ir_common.max_inline_depth;
const max_unit_locals = ir_common.max_unit_locals;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const LexBind = ir_comp_ctx.LexBind;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;

pub fn compile_action_quant(
    self: *Compiler,
    ti: usize,
    is_forall: bool,
    bounds_r: ast.RangeSlice,
    body: NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(body != invalid);
    assert(t.kind == .action);
    assert(t.env < self.env.cells.items.len);
    if (is_forall) {
        if (try self.expr_is_pure_guard(t.node, t.env, t.bind_limit)) {
            try self.compile_action_guard(ti);
            return;
        }
        self.aborted = true;
        return;
    }
    const bounds = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
    if (t.step == 0) return self.start_action_quant(ti, bounds, body);
    if (t.aux4 == 1) return self.finish_action_powerset(ti, bounds, body);
    const direct = bounds.len == 1 and t.aux2 == 1;
    if (!direct) {
        const is_dom = self.unwrap_domain_arg(bounds[t.step - 1].set_node) != null;
        _ = try self.emit(.{ .op = .check_set, .flags = @intFromBool(is_dom) }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = @intCast(t.aux3 + t.step - 1) }, t.node);
        if (t.step < bounds.len) {
            self.tasks.items[ti].step = t.step + 1;
            try self.push_bound_set_expr(bounds[t.step].set_node, t);
            return;
        }
        if (try self.try_emit_inter_bound_guard(ti, body)) return;
    }
    try self.emit_choice_iters(t.aux1, t.aux2, direct, t.node);
    const br = (try self.bind_flat_bounds(t.aux1, t.aux2, t.bind_limit)) orelse return;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_fbounds, .aux1 = t.aux1 });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = br.base });
    try self.push_child(t, .{
        .kind = .action,
        .node = body,
        .primed = false,
        .bind_limit = br.head,
    });
    if (t.aux4 >= 2) {
        const fb0 = self.flat_bounds.items[t.aux1];
        try self.push_task(.{
            .kind = .emit_narrow_check,
            .node = t.node,
            .slot = fb0.val_slot,
            .aux1 = t.aux4 - 2,
        });
    }
}

pub fn emit_choice_iters(
    self: *Compiler,
    fbase: u32,
    fcount: u32,
    direct: bool,
    span: NodeId,
) error{OutOfMemory}!void {
    assert(fbase + fcount <= self.flat_bounds.items.len);
    assert(span != invalid);
    const fbs = self.flat_bounds.items[fbase..][0..fcount];
    for (fbs) |fb| {
        if (!direct) _ = try self.emit(.{ .op = .load_local, .a = fb.set_slot }, span);
        const dflag: u8 = if (fb.is_domain) domain_loop_flag else 0;
        _ = try self.emit_fa(.choice_iter_init, fb.arity | dflag, fb.val_slot, span);
    }
}

const PureWork = struct {
    kind: enum(u8) { node, pop_bound } = .node,
    node: NodeId = invalid,
    env: u32 = 0,
    bind: u16 = 0,
    depth: u8 = 0,
    count: u16 = 0,
};

const PureState = struct {
    stack: [256]PureWork = undefined,
    sp: usize = 0,
    bound: [128]StrId = undefined,
    bsp: usize = 0,

    pub fn is_bound(self: *const PureState, name: StrId) bool {
        assert(name != invalid);
        assert(self.bsp <= self.bound.len);
        var k = self.bsp;
        while (k > 0) {
            k -= 1;
            if (self.bound[k] == name) return true;
        }
        return false;
    }

    pub fn push(self: *PureState, item: PureWork) bool {
        assert(self.sp <= self.stack.len);
        assert(self.bsp <= self.bound.len);
        if (self.sp >= self.stack.len) return false;
        self.stack[self.sp] = item;
        self.sp += 1;
        return true;
    }

    fn push_nodes(self: *PureState, ns: []const NodeId, w: PureWork) bool {
        assert(self.sp <= self.stack.len);
        assert(w.node != invalid);
        for (ns) |n| {
            if (!self.push(.{
                .node = n,
                .env = w.env,
                .bind = w.bind,
                .depth = w.depth,
            })) return false;
        }
        return true;
    }

    pub fn push_bound_names(self: *PureState, nms: []const StrId) bool {
        assert(self.bsp <= self.bound.len);
        assert(self.sp <= self.stack.len);
        if (nms.len == 0) return true;
        if (self.bsp + nms.len > self.bound.len) return false;
        if (!self.push(.{ .kind = .pop_bound, .count = @intCast(nms.len) })) return false;
        for (nms) |nm| {
            self.bound[self.bsp] = nm;
            self.bsp += 1;
        }
        return true;
    }

    pub fn push_bound_params(self: *PureState, prms: []const ast.Param) bool {
        assert(self.bsp <= self.bound.len);
        assert(self.sp <= self.stack.len);
        if (prms.len == 0) return true;
        if (self.bsp + prms.len > self.bound.len) return false;
        if (!self.push(.{ .kind = .pop_bound, .count = @intCast(prms.len) })) return false;
        for (prms) |p| {
            self.bound[self.bsp] = p.name;
            self.bsp += 1;
        }
        return true;
    }
};

pub fn expr_is_pure_guard(
    self: *Compiler,
    root: NodeId,
    root_env: u32,
    root_bind: u16,
) error{OutOfMemory}!bool {
    assert(root != invalid);
    assert(root_env < self.env.cells.items.len);
    var ps: PureState = .{};
    _ = ps.push(.{ .node = root, .env = root_env, .bind = root_bind, .depth = 0 });
    var steps: u32 = 0;
    while (ps.sp > 0 and steps < 2048) : (steps += 1) {
        ps.sp -= 1;
        const w = ps.stack[ps.sp];
        if (w.kind == .pop_bound) {
            ps.bsp -= w.count;
            continue;
        }
        switch (self.env.node(w.node)) {
            .bool_lit, .int_lit, .str_lit, .at_val => {},
            .ident => |i| if (!try self.pure_push_ref(
                &ps,
                i.name,
                i.module_alias,
                &.{},
                w,
            )) return false,
            .apply => |a| if (!try self.pure_push_ref(
                &ps,
                a.op_name,
                a.module_alias,
                self.env.node_ids(a.args),
                w,
            )) return false,
            .op => |o| {
                if (o.kind == .prime or o.kind == .unchanged or o.kind == .box_act or
                    o.kind == .angle_act or o.kind == .enabled)
                {
                    return false;
                }
                if (!ps.push_nodes(self.env.node_ids(o.args), w)) return false;
            },
            else => if (!self.pure_push_compound(&ps, w)) return false,
        }
    }
    return ps.sp == 0;
}

pub fn pure_push_bind(self: *Compiler, ps: *PureState, lb: LexBind, depth: u8) bool {
    assert(ps.sp <= ps.stack.len);
    assert(depth <= max_inline_depth);
    if (lb.kind == .slot or lb.kind == .const_val or lb.cache_slot != invalid_u16) return true;
    if (depth >= max_inline_depth) return false;
    const body: NodeId = switch (lb.kind) {
        .thunk => lb.node,
        .let_def, .op_def => blk: {
            const def = self.env.def_of(lb.def_id);
            if (def.body == invalid or def.is_recursive or
                self.env.def_impure.items[lb.def_id])
            {
                return false;
            }
            if (!self.pure_push_params(ps, lb.def_id)) return false;
            break :blk def.body;
        },
        .op_lambda => blk: {
            if (lb.node == invalid) return false;
            const lm = switch (self.env.node(lb.node)) {
                .lambda => |l| l,
                else => return false,
            };
            const prms = AstStore.get_slice(ast.Param, &self.env.store.params, lm.params);
            if (!ps.push_bound_params(prms)) return false;
            break :blk lm.body;
        },
        .rec_fcn, .op_bin, .slot, .const_val => return false,
    };
    if (body == invalid) return false;
    return ps.push(.{ .node = body, .env = lb.env, .bind = lb.bind_base, .depth = depth + 1 });
}

pub fn pure_push_ref(
    self: *Compiler,
    ps: *PureState,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    w: PureWork,
) error{OutOfMemory}!bool {
    assert(name != invalid);
    assert(ps.sp <= ps.stack.len);
    if (!ps.push_nodes(args, w)) return false;
    if (alias == invalid) {
        if (ps.is_bound(name)) return true;
        if (self.lookup_bind(name, w.bind)) |lb| {
            return self.pure_push_bind(ps, lb, w.depth);
        }
    }
    const res = self.env.resolve_ref(name, alias, w.env, args) catch |err|
        return false_unless_oom(err);
    return switch (res.kind) {
        .value, .builtin => true,
        .local => self.pure_push_local(ps, res.cell, w),
        .expr => w.depth < max_inline_depth and ps.push(.{
            .node = res.node,
            .env = res.env,
            .bind = 0,
            .depth = w.depth + 1,
        }),
        .sym => self.pure_push_sym(ps, res, w.depth),
        else => false,
    };
}

pub fn pure_push_params(self: *Compiler, ps: *PureState, d: DefId) bool {
    assert(d < self.env.store.defs.items.len);
    assert(ps.bsp <= ps.bound.len);
    return ps.push_bound_params(self.env.def_params(d));
}

pub fn pure_push_local(self: *Compiler, ps: *PureState, cell_id: u32, w: PureWork) bool {
    assert(cell_id < self.env.cells.items.len);
    assert(ps.sp <= ps.stack.len);
    const cell = self.env.cells.items[cell_id];
    if (cell.kind == .val) return true;
    if (w.depth >= max_inline_depth) return false;
    if (cell.kind == .thunk) return ps.push(.{
        .node = cell.a,
        .env = cell.b,
        .bind = w.bind,
        .depth = w.depth + 1,
    });
    if (cell.kind == .op_builtin) return stdlib.table[cell.a].info.kind != .impure;
    if (cell.kind == .let_val or cell.kind == .op_let or cell.kind == .op_def) {
        const def = self.env.def_of(cell.a);
        if (def.body == invalid) return false;
        if (def.is_recursive) {
            return !self.env.def_impure.items[cell.a] and
                self.env.def_level.items[cell.a] <= 1;
        }
        if (!self.pure_push_params(ps, cell.a)) return false;
        return ps.push(.{ .node = def.body, .env = cell.b, .bind = 0, .depth = w.depth + 1 });
    }
    return false;
}

pub fn pure_push_sym(self: *Compiler, ps: *PureState, res: ModelEnv.Res, depth: u8) bool {
    assert(res.kind == .sym);
    assert(ps.sp <= ps.stack.len);
    if (res.sym.kind == .variable or res.sym.kind == .constant) return true;
    if (res.sym.kind != .def or depth >= max_inline_depth) return false;
    var d = res.sym.id;
    var scope = res.scope;
    var hops: u8 = 0;
    while (hops < 16) : (hops += 1) {
        const ov = self.env.def_over.get(d) orelse break;
        if (ov.val != none) return true;
        if (ov.builtin != invalid) {
            return !is_parallel_unsafe_builtin(stdlib.table[ov.builtin].info);
        }
        if (ov.def == invalid or ov.table_len > 0) return false;
        d = ov.def;
        scope = self.env.over_scope(ov);
    } else return false;
    const def = self.env.def_of(d);
    if (def.body == invalid) return false;
    if (def.is_recursive) {
        return !self.env.def_impure.items[d] and self.env.def_level.items[d] <= 1;
    }
    if (!self.pure_push_params(ps, d)) return false;
    return ps.push(.{
        .node = def.body,
        .env = self.env.scopes.items[scope].root,
        .bind = 0,
        .depth = depth + 1,
    });
}

pub fn pure_push_compound(self: *Compiler, ps: *PureState, w: PureWork) bool {
    assert(w.node != invalid);
    assert(ps.sp <= ps.stack.len);
    const s = self.env.store;
    switch (self.env.node(w.node)) {
        .if_expr => |i| return ps.push_nodes(&.{ i.cond, i.then_br, i.else_br }, w),
        .case_expr => |c| {
            for (AstStore.get_slice(ast.CaseArm, &s.case_arms, c.arms)) |arm| {
                if (!ps.push_nodes(&.{ arm.guard, arm.body }, w)) return false;
            }
            return c.other == invalid or ps.push_nodes(&.{c.other}, w);
        },
        .fcn_apply => |fa| return ps.push_nodes(&.{fa.fcn}, w) and
            ps.push_nodes(self.env.node_ids(fa.args), w),
        .field_access => |fa| return ps.push_nodes(&.{fa.rec}, w),
        .record, .record_set => |r| {
            for (AstStore.get_slice(ast.FieldNode, &s.field_nodes, r)) |fd| {
                if (!ps.push_nodes(&.{fd.node}, w)) return false;
            }
            return true;
        },
        .except => |ex| {
            if (!ps.push_nodes(&.{ex.base}, w)) return false;
            for (AstStore.get_slice(ast.ExceptUpdate, &s.except_updates, ex.updates)) |up| {
                if (!ps.push_nodes(&.{up.value}, w)) return false;
                for (AstStore.get_slice(ast.ExceptPathElem, &s.except_paths, up.path)) |pe| {
                    if (!pe.is_field and !ps.push_nodes(&.{pe.key_node}, w)) return false;
                }
            }
            return true;
        },
        .quant => |q| return self.pure_push_bounds(ps, q.bounds, q.body, w),
        .set_map => |sm| return self.pure_push_bounds(ps, sm.bounds, sm.elem, w),
        .fcn_def => |fd| return !fcn_is_self_recursive(self.env, fd) and
            self.pure_push_bounds(ps, fd.bounds, fd.body, w),
        .choose => |c| return self.pure_push_single_bound(ps, c.bound, c.body, w),
        .set_filter => |sf| return self.pure_push_single_bound(ps, sf.bound, sf.pred, w),
        .let_in => |l| return self.pure_push_let(ps, l.defs, l.insts, l.body, w),
        .label => |lb| return ps.push_nodes(&.{lb.body}, w),
        else => return false,
    }
}

pub fn pure_push_let(
    self: *Compiler,
    ps: *PureState,
    defs_r: ast.RangeSlice,
    insts_r: ast.RangeSlice,
    body: NodeId,
    w: PureWork,
) bool {
    assert(body != invalid);
    assert(ps.sp <= ps.stack.len);
    if (insts_r.len > 0) return false;
    if (match_rec_set_extrema(self.env, defs_r, body)) |ex| {
        return ps.push_nodes(&.{ ex.set_node, ex.base_node }, w);
    }
    const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
    if (ps.bsp + dids.len > ps.bound.len) return false;
    if (dids.len > 0 and !ps.push(.{ .kind = .pop_bound, .count = @intCast(dids.len) })) {
        return false;
    }
    for (dids) |did| {
        const d = self.env.def_of(did);
        if (d.body == invalid or d.is_recursive) return false;
        ps.bound[ps.bsp] = d.name;
        ps.bsp += 1;
    }
    if (!ps.push_nodes(&.{body}, w)) return false;
    for (dids) |did| {
        if (!self.pure_push_params(ps, did)) return false;
        if (!ps.push_nodes(&.{self.env.def_of(did).body}, w)) return false;
    }
    return true;
}

pub fn pure_push_single_bound(
    self: *Compiler,
    ps: *PureState,
    b: ast.Bound,
    body: NodeId,
    w: PureWork,
) bool {
    assert(body != invalid);
    assert(ps.sp <= ps.stack.len);
    if (b.set_node == invalid) return false;
    if (!ps.push_nodes(&.{b.set_node}, w)) return false;
    if (!ps.push_bound_names(self.env.str_ids(b.names))) return false;
    return ps.push_nodes(&.{body}, w);
}

pub fn pure_push_bounds(
    self: *Compiler,
    ps: *PureState,
    bounds_r: ast.RangeSlice,
    body: NodeId,
    w: PureWork,
) bool {
    assert(body != invalid);
    assert(ps.sp <= ps.stack.len);
    const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
    for (bs) |b| {
        if (b.set_node == invalid) return false;
        if (!ps.push_nodes(&.{b.set_node}, w)) return false;
    }
    var total: u16 = 0;
    for (bs) |b| total += @intCast(b.names.len);
    if (ps.bsp + total > ps.bound.len) return false;
    if (total > 0 and !ps.push(.{ .kind = .pop_bound, .count = total })) return false;
    for (bs) |b| {
        for (self.env.str_ids(b.names)) |nm| {
            ps.bound[ps.bsp] = nm;
            ps.bsp += 1;
        }
    }
    return ps.push_nodes(&.{body}, w);
}

pub const FlatPrep = struct {
    saved_local: u16,
    fbase: u32,
    fcount: u16,
    set_slots_base: u16,
};

pub fn unwrap_domain_arg(self: *const Compiler, root: NodeId) ?NodeId {
    assert(root != invalid);
    assert(self.env.frozen);
    var cur = root;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        switch (self.env.node(cur)) {
            .label => |lb| cur = lb.body,
            .op => |o| {
                if (o.kind != .domain) return null;
                const args = self.env.node_ids(o.args);
                return if (args.len == 1) args[0] else null;
            },
            else => return null,
        }
    }
    return null;
}

pub fn unwrap_domain_arg_env(
    self: *const Compiler,
    root: NodeId,
    env0: u32,
    bl0: u16,
) ?struct { node: NodeId, env: u32, bl: u16 } {
    assert(root != invalid);
    assert(env0 < self.env.cells.items.len);
    const u = self.unwrap_thunk(root, env0, bl0) orelse return null;
    const dom_n = self.unwrap_domain_arg(u.node) orelse return null;
    return .{ .node = dom_n, .env = u.env, .bl = u.bl };
}

pub fn prepare_flat_bounds(
    self: *Compiler,
    bounds: []const ast.Bound,
) error{OutOfMemory}!?FlatPrep {
    assert(self.next_local <= max_unit_locals);
    if (bounds.len == 0 or bounds.len > 16) {
        self.aborted = true;
        return null;
    }
    const saved = self.next_local;
    const set_base = self.alloc_locals(@intCast(bounds.len)) orelse return null;
    const fbase: u32 = @intCast(self.flat_bounds.items.len);
    for (bounds, 0..) |b, bi| {
        if (b.set_node == invalid or b.names.len == 0) {
            self.aborted = true;
            return null;
        }
        const sslot: u16 = set_base + @as(u16, @intCast(bi));
        const is_dom = self.unwrap_domain_arg(b.set_node) != null;
        if (b.is_tuple) {
            if (b.names.len > 16) {
                self.aborted = true;
                return null;
            }
            const vslot = self.alloc_locals(@intCast(1 + b.names.len)) orelse return null;
            try self.flat_bounds.append(self.gpa, .{
                .set_slot = sslot,
                .val_slot = vslot,
                .arity = @intCast(b.names.len),
                .is_domain = is_dom,
                .names = b.names,
                .name_idx = 0,
            });
        } else {
            var k: u16 = 0;
            while (k < b.names.len) : (k += 1) {
                const vslot = self.alloc_locals(1) orelse return null;
                try self.flat_bounds.append(self.gpa, .{
                    .set_slot = sslot,
                    .val_slot = vslot,
                    .arity = 0,
                    .is_domain = is_dom,
                    .names = b.names,
                    .name_idx = k,
                });
            }
        }
    }
    const fcount: u16 = @intCast(self.flat_bounds.items.len - fbase);
    assert(fcount >= bounds.len);
    return .{
        .saved_local = saved,
        .fbase = fbase,
        .fcount = fcount,
        .set_slots_base = set_base,
    };
}

pub const BindRange = struct { base: u32, head: u16 };

pub fn push_bind(self: *Compiler, b: LexBind) error{OutOfMemory}!?u16 {
    assert(b.name != invalid);
    assert(b.prev <= self.binds.items.len);
    if (self.binds.items.len >= std.math.maxInt(u16)) {
        self.aborted = true;
        return null;
    }
    try self.binds.append(self.gpa, b);
    return @intCast(self.binds.items.len);
}

pub fn bind_slot(self: *Compiler, name: StrId, prev: u16, slot: u16) error{OutOfMemory}!?u16 {
    assert(name != invalid);
    assert(slot < max_unit_locals);
    assert(prev <= self.binds.items.len);
    return self.push_bind(.{ .name = name, .kind = .slot, .prev = prev, .slot = slot });
}

pub fn bind_flat_bounds(
    self: *Compiler,
    fbase: u32,
    fcount: u32,
    parent_head: u16,
) error{OutOfMemory}!?BindRange {
    assert(fbase + fcount <= self.flat_bounds.items.len);
    const bbase: u32 = @intCast(self.binds.items.len);
    var head = parent_head;
    for (self.flat_bounds.items[fbase..][0..fcount]) |fb| {
        const nms = self.env.str_ids(fb.names);
        if (fb.arity > 0) {
            var k: u16 = 0;
            while (k < fb.arity) : (k += 1) {
                head = (try self.bind_slot(
                    nms[k],
                    head,
                    fb.val_slot + 1 + k,
                )) orelse return null;
            }
        } else {
            head = (try self.bind_slot(nms[fb.name_idx], head, fb.val_slot)) orelse return null;
        }
    }
    assert(self.binds.items.len >= bbase);
    return .{ .base = bbase, .head = head };
}
