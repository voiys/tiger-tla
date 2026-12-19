//! Lowerer: quantifier expansion/Skolemization and ENABLED opening.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");

const Frame = @import("symbolic_types.zig").Frame;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const invalid = schema_mod.invalid;
const max_quant_expand = schema_mod.max_quant_expand;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const EnabledItem = Lowerer.EnabledItem;
const Expanded = Lowerer.Expanded;
const QuantSlot = Lowerer.QuantSlot;

pub fn quant_slot_info(self: *const Lowerer, bounds_r: ast.RangeSlice, slot: u32) ?QuantSlot {
    assert(slot < 32);
    assert(self.env.frozen);
    const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
    var total: u32 = 0;
    var found_b: ?ast.Bound = null;
    var found_ni: u32 = 0;
    for (bs) |b| {
        if (b.set_node == invalid or b.names.len == 0) return null;
        const slots: u32 = if (b.is_tuple) 1 else b.names.len;
        if (slot >= total and slot < total + slots) {
            found_b = b;
            found_ni = slot - total;
        }
        total += slots;
    }
    if (total == 0 or total > 16) return null;
    const fb = found_b orelse return null;
    return .{ .bound = fb, .name_idx = found_ni, .total_slots = total };
}

pub fn eval_quant(self: *Lowerer, q: anytype, f: Frame) SymError!void {
    assert(f.env < self.env.cells.items.len);
    assert(f.node != invalid);
    try self.push_quant_slot(q.is_forall, q.bounds, f, 0);
}

pub fn push_quant_slot(
    self: *Lowerer,
    is_forall: bool,
    bounds_r: ast.RangeSlice,
    f: Frame,
    slot: u32,
) SymError!void {
    assert(f.node != invalid);
    assert(f.env < self.env.cells.items.len);
    assert(self.quant_vals.items.len == self.quant_bits.items.len);
    const info = self.quant_slot_info(bounds_r, slot) orelse return error.Unsupported;
    const can_skolem = !info.bound.is_tuple and
        ((!is_forall and f.pol == .pos) or (is_forall and f.pol == .neg));
    try self.push_frame(.{
        .kind = if (can_skolem) .quant_skolem_step else .quant_finite_step,
        .node = f.node,
        .env = f.env,
        .bind = f.bind,
        .pol = f.pol,
        .primed = f.primed,
        .step = 0,
        .c = @intCast(self.vstack.items.len),
        .d = slot,
        .def_lit = f.def_lit,
    });
    try self.push_eval(info.bound.set_node, f.env, f.bind, .both, f.primed);
}

pub fn bind_quant_slot(
    self: *Lowerer,
    info: QuantSlot,
    val_id: SymValId,
    prev_bind: u32,
) SymError!u32 {
    assert(val_id < self.vals.items.len);
    assert(info.total_slots >= 1);
    const names = self.env.str_ids(info.bound.names);
    if (!info.bound.is_tuple) {
        return self.push_bind(.{
            .kind = .val,
            .name = names[info.name_idx],
            .next = prev_bind,
            .a = val_id,
        });
    }
    if (self.vals.items[val_id] != .tuple_v) return error.Unsupported;
    const tv = self.vals.items[val_id].tuple_v;
    if (tv.len != names.len) return error.Unsupported;
    var bhead = prev_bind;
    for (names, 0..) |nm, i| {
        bhead = try self.push_bind(.{
            .kind = .val,
            .name = nm,
            .next = bhead,
            .a = self.val_ids.items[tv.start + i],
        });
    }
    return bhead;
}

/// Schedules the next bound slot of quantifier `q` (or its body after the last slot) under
/// `bhead`, as a child of the already-advanced quantifier frame `f`.
pub fn push_quant_body(
    self: *Lowerer,
    q: anytype,
    f: Frame,
    info: QuantSlot,
    bhead: u32,
) SymError!void {
    assert(f.kind == .quant_finite_step or f.kind == .quant_skolem_step);
    assert(f.d < info.total_slots);
    assert(q.body != invalid);
    var next_f = f;
    next_f.bind = bhead;
    next_f.def_lit = smt.lit_true;
    if (f.d + 1 < info.total_slots) {
        try self.push_quant_slot(q.is_forall, q.bounds, next_f, f.d + 1);
    } else {
        try self.push_eval(q.body, next_f.env, bhead, next_f.pol, next_f.primed);
    }
}

pub fn enter_quant_domain(
    self: *Lowerer,
    f: *Frame,
) SymError!struct { set_id: SymValId, qstart: u32, ok: bool } {
    assert(f.step == 0);
    assert(self.quant_vals.items.len == self.quant_bits.items.len);
    const set_id = self.vstack.pop().?;
    const sdef = self.get_val_def(set_id);
    f.def_lit = if (f.def_lit == smt.lit_true)
        sdef
    else
        try self.solver.mk_and(&.{ f.def_lit, sdef });
    const qstart: u32 = @intCast(self.quant_vals.items.len);
    const ok = try self.extract_fin_domain(set_id, &self.quant_vals, &self.quant_bits);
    return .{ .set_id = set_id, .qstart = qstart, .ok = ok };
}

pub fn begin_quant_finite_iter(self: *Lowerer, f: *Frame, qstart: u32, qlen: u32) void {
    assert(qstart + qlen <= self.quant_vals.items.len);
    assert(self.quant_vals.items.len == self.quant_bits.items.len);
    f.a = qstart;
    f.b = qlen;
    f.step = 1;
    f.c = @intCast(self.vstack.items.len);
}

pub fn step_quant_finite(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .quant_finite_step);
    assert(f.env < self.env.cells.items.len);
    assert(self.env.node(f.node) == .quant);
    const q = self.env.node(f.node).quant;
    const info = self.quant_slot_info(q.bounds, f.d) orelse return error.Unsupported;
    if (f.step == 0) {
        const dom = try self.enter_quant_domain(f);
        if (!dom.ok) return error.Unsupported;
        const qlen: u32 = @intCast(self.quant_vals.items.len - dom.qstart);
        if (qlen > max_quant_expand) return error.Unsupported;
        self.begin_quant_finite_iter(f, dom.qstart, qlen);
    }
    const idx = f.step - 1;
    if (idx < f.b) {
        const bit = self.quant_bits.items[f.a + idx];
        f.step += 1;
        if (bit == smt.lit_false) {
            const triv = if (q.is_forall) smt.lit_true else smt.lit_false;
            try self.vstack.append(self.gpa, try self.mk_bool_val(triv));
            return;
        }
        const ksym = try self.sym_from_const_value(self.quant_vals.items[f.a + idx]);
        const bhead = try self.bind_quant_slot(info, ksym, f.bind);
        try self.push_quant_body(q, f.*, info, bhead);
        return;
    }
    try self.finish_quant_finite(q.is_forall);
}

pub fn finish_quant_finite(self: *Lowerer, is_forall: bool) SymError!void {
    const f = self.frames.pop().?;
    assert(f.c <= self.vstack.items.len);
    assert(f.a <= self.quant_vals.items.len);
    assert(self.quant_vals.items.len == self.quant_bits.items.len);
    self.lit_scratch.clearRetainingCapacity();
    var acc_def = f.def_lit;
    for (self.vstack.items[f.c..], 0..) |vid, i| {
        if (self.vals.items[vid] != .bool_v) return error.Unsupported;
        const body_lit = self.vals.items[vid].bool_v;
        const bit = self.quant_bits.items[f.a + i];
        const bdef = self.get_val_def(vid);
        if (bdef != smt.lit_true) {
            acc_def = try self.solver.mk_and(&.{ acc_def, try self.solver.mk_imp(bit, bdef) });
        }
        const eff = if (bit == smt.lit_true)
            body_lit
        else if (is_forall)
            try self.solver.mk_imp(bit, body_lit)
        else
            try self.solver.mk_and(&.{ bit, body_lit });
        try self.lit_scratch.append(self.gpa, eff);
    }
    self.pop_quant_domain(f.a);
    self.vstack.items.len = f.c;
    const out = if (is_forall)
        try self.solver.mk_and(self.lit_scratch.items)
    else
        try self.solver.mk_or(self.lit_scratch.items);
    try self.vstack.append(self.gpa, try self.mk_bool_val_def(out, acc_def));
}

pub fn step_quant_skolem(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .quant_skolem_step);
    assert(f.env < self.env.cells.items.len);
    assert(self.env.node(f.node) == .quant);
    const q = self.env.node(f.node).quant;
    const info = self.quant_slot_info(q.bounds, f.d) orelse return error.Unsupported;
    const vname = self.env.str_ids(info.bound.names)[info.name_idx];
    if (f.step == 0) {
        const dom = try self.enter_quant_domain(f);
        const set_id = dom.set_id;
        if (dom.ok) {
            const qlen: u32 = @intCast(self.quant_vals.items.len - dom.qstart);
            if (self.vals.items[set_id] == .fin_set_v or qlen <= 16) {
                f.kind = .quant_finite_step;
                self.begin_quant_finite_iter(f, dom.qstart, qlen);
                return;
            }
            self.pop_quant_domain(dom.qstart);
        }
        const sk = try self.alloc_skolem_for_set(set_id);
        const dom_lit = try self.encode_in_set(sk, set_id);
        const bhead = try self.bind_quant_slot(info, sk, f.bind);
        f.a = sk;
        f.lit = dom_lit;
        f.step = 1;
        try self.push_quant_body(q, f.*, info, bhead);
        return;
    }
    try self.finish_quant_skolem(q.is_forall, vname);
}

pub fn finish_quant_skolem(self: *Lowerer, is_forall: bool, vname: StrId) SymError!void {
    const f = self.frames.pop().?;
    assert(f.a < self.vals.items.len);
    assert(vname != invalid);
    assert(self.quant_vals.items.len == self.quant_bits.items.len);
    const body_v = self.vstack.pop().?;
    if (self.vals.items[body_v] != .bool_v) return error.Unsupported;
    const body_lit = self.vals.items[body_v].bool_v;
    const arm = try self.solver.new_bool();
    self.used_skolem = true;
    const guard = if (!is_forall) blk: {
        try self.solver.add_clause(&.{ smt.neg(arm), f.lit });
        try self.solver.add_clause(&.{ smt.neg(arm), body_lit });
        break :blk arm;
    } else blk: {
        try self.solver.add_clause(&.{ arm, f.lit });
        try self.solver.add_clause(&.{ arm, smt.neg(body_lit) });
        break :blk smt.neg(arm);
    };
    if (self.record_skolems) {
        try self.skolems.append(self.gpa, .{
            .step = self.cur_step,
            .quant_node = f.node,
            .var_name = vname,
            .sym_val = f.a,
            .guard_lit = guard,
        });
    }
    const bdef = self.get_val_def(body_v);
    const eff_def = if (bdef == smt.lit_true)
        f.def_lit
    else
        try self.solver.mk_and(&.{ f.def_lit, try self.solver.mk_imp(guard, bdef) });
    try self.vstack.append(self.gpa, try self.mk_bool_val_def(arm, eff_def));
}

pub fn alloc_skolem_for_set(self: *Lowerer, set_id: SymValId) SymError!SymValId {
    assert(set_id < self.vals.items.len);
    return switch (self.vals.items[set_id]) {
        .set_interval => self.mk_int_var(try self.solver.new_int()),
        .set_const => |sv| switch (self.env.pool.get(sv).tag) {
            .inf_nat, .inf_int, .interval => self.mk_int_var(try self.solver.new_int()),
            .set_enum => blk: {
                const e = self.env.pool.get(sv);
                if (e.n == 0) return error.Unsupported;
                const first = self.env.pool.kid(sv, 0);
                break :blk switch (self.env.pool.tag(first)) {
                    .int_v => self.mk_int_var(try self.solver.new_int()),
                    .bool_v => self.mk_bool_val(try self.solver.new_bool()),
                    .str_v, .model_v => self.mk_enum_sym(),
                    else => error.Unsupported,
                };
            },
            else => error.Unsupported,
        },
        else => error.Unsupported,
    };
}

// ---------------------------------------------------------------- Exact Deadlock Enabledness

/// Encodes exact `Enabled(cur) <=> \E s' : Next(cur, s')` or returns `error.Unsupported`.
pub fn encode_next_enabled(self: *Lowerer, cur: []const SymValId) SymError!smt.Lit {
    assert(cur.len == self.env.var_count());
    if (self.env.actions.items.len == 0) return smt.lit_false;
    var disj: std.ArrayList(smt.Lit) = .empty;
    defer disj.deinit(self.gpa);
    for (self.env.actions.items) |act| {
        const lit = try self.encode_action_enabled(act.node, act.env, invalid, cur, 0);
        try disj.append(self.gpa, lit);
    }
    return self.solver.mk_or(disj.items);
}

/// Iterative exact enabledness extractor for one action formula (zero recursion).
pub fn encode_action_enabled(
    self: *Lowerer,
    root: NodeId,
    env0: u32,
    bind0: u32,
    cur: []const SymValId,
    _: u32,
) SymError!smt.Lit {
    assert(root != invalid);
    assert(cur.len == self.env.var_count());
    var work: std.ArrayList(EnabledItem) = .empty;
    defer work.deinit(self.gpa);
    try work.append(self.gpa, .{
        .node = root,
        .env = env0,
        .bind = bind0,
        .guard = smt.lit_true,
        .depth = 0,
    });
    var arms: std.ArrayList(smt.Lit) = .empty;
    defer arms.deinit(self.gpa);
    var steps: u32 = 0;
    while (work.pop()) |it| : (steps += 1) {
        if (steps >= 4096 or it.depth >= max_call_depth) return error.Unsupported;
        if (it.guard == smt.lit_false) continue;
        try self.step_enabled_item(it, cur, &work, &arms);
    }
    return self.solver.mk_or(arms.items);
}

pub fn step_enabled_item(
    self: *Lowerer,
    it: EnabledItem,
    cur: []const SymValId,
    work: *std.ArrayList(EnabledItem),
    arms: *std.ArrayList(smt.Lit),
) SymError!void {
    assert(it.node != invalid);
    assert(cur.len == self.env.var_count());
    switch (self.env.node(it.node)) {
        .label => |lb| try work.append(self.gpa, .{
            .node = lb.body,
            .env = it.env,
            .bind = it.bind,
            .guard = it.guard,
            .depth = it.depth,
        }),
        .let_in => |li| try self.push_enabled_let(li, it, work),
        .ident, .apply => {
            if (try self.expand_enabled_def(it.node, it.env, it.bind)) |exp| {
                try work.append(self.gpa, .{
                    .node = exp.node,
                    .env = exp.env,
                    .bind = exp.bind,
                    .guard = it.guard,
                    .depth = it.depth + 1,
                });
            } else {
                const g = try self.encode_conj_enabled(it.node, it.env, it.bind, cur);
                try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
            }
        },
        .if_expr => |ie| {
            if (self.node_has_prime(ie.cond, it.env, it.bind)) return error.Unsupported;
            const cl = try self.lower_pred_with_bind(ie.cond, it.env, it.bind, cur, .both);
            if (self.last_def != smt.lit_true) return error.Unsupported;
            try work.append(self.gpa, .{
                .node = ie.then_br,
                .env = it.env,
                .bind = it.bind,
                .guard = try self.solver.mk_and(&.{ it.guard, cl }),
                .depth = it.depth + 1,
            });
            try work.append(self.gpa, .{
                .node = ie.else_br,
                .env = it.env,
                .bind = it.bind,
                .guard = try self.solver.mk_and(&.{ it.guard, smt.neg(cl) }),
                .depth = it.depth + 1,
            });
        },
        .op => |o| try self.step_enabled_op(o.kind, o.args, it, cur, work, arms),
        .quant => |q| try self.step_enabled_exists(q, it, cur, work, arms),
        else => {
            const g = try self.encode_conj_enabled(it.node, it.env, it.bind, cur);
            try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
        },
    }
}

pub fn push_enabled_let(
    self: *Lowerer,
    li: anytype,
    it: EnabledItem,
    work: *std.ArrayList(EnabledItem),
) SymError!void {
    assert(it.node != invalid);
    assert(it.env < self.env.cells.items.len);
    const bh = try self.push_let_binds(li, it.bind, it.env);
    try work.append(self.gpa, .{
        .node = li.body,
        .env = it.env,
        .bind = bh,
        .guard = it.guard,
        .depth = it.depth + 1,
    });
}

pub fn step_enabled_op(
    self: *Lowerer,
    kind: ast.OpKind,
    args_r: ast.RangeSlice,
    it: EnabledItem,
    cur: []const SymValId,
    work: *std.ArrayList(EnabledItem),
    arms: *std.ArrayList(smt.Lit),
) SymError!void {
    assert(it.node != invalid);
    assert(cur.len == self.env.var_count());
    const args = self.env.node_ids(args_r);
    if (kind == .or_op or kind == .disj_list) {
        for (args) |a| try work.append(self.gpa, .{
            .node = a,
            .env = it.env,
            .bind = it.bind,
            .guard = it.guard,
            .depth = it.depth + 1,
        });
        return;
    }
    if (kind == .box_act) {
        try arms.append(self.gpa, it.guard);
        return;
    }
    if (kind == .and_op or kind == .conj_list) {
        var prime_cnt: u32 = 0;
        var prime_node: NodeId = invalid;
        for (args) |a| {
            if (self.node_has_prime(a, it.env, it.bind)) {
                prime_cnt += 1;
                prime_node = a;
            }
        }
        if (prime_cnt <= 1) {
            var guard = it.guard;
            for (args) |a| {
                if (a == prime_node) continue;
                const gl = try self.lower_pred_with_bind(a, it.env, it.bind, cur, .both);
                if (self.last_def != smt.lit_true) return error.Unsupported;
                guard = try self.solver.mk_and(&.{ guard, gl });
            }
            if (prime_cnt == 0) {
                try arms.append(self.gpa, guard);
            } else {
                try work.append(self.gpa, .{
                    .node = prime_node,
                    .env = it.env,
                    .bind = it.bind,
                    .guard = guard,
                    .depth = it.depth + 1,
                });
            }
            return;
        }
    }
    const g = try self.encode_conj_enabled(it.node, it.env, it.bind, cur);
    try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
}

pub fn push_param_thunks(
    self: *Lowerer,
    params: []const ast.Param,
    args: []const NodeId,
    head: u32,
    env_id: u32,
    bind_id: u32,
) SymError!u32 {
    assert(params.len == args.len);
    assert(env_id < self.env.cells.items.len);
    var bh = head;
    for (params, args) |prm, a| {
        bh = try self.push_bind(.{
            .kind = .thunk,
            .name = prm.name,
            .next = bh,
            .a = a,
            .b = env_id,
            .c = bind_id,
        });
    }
    return bh;
}

pub fn expand_enabled_def(self: *Lowerer, n: NodeId, env_id: u32, bind_id: u32) SymError!?Expanded {
    assert(n != invalid);
    assert(env_id < self.env.cells.items.len);
    const name, const alias, const args_r = switch (self.env.node(n)) {
        .ident => |i| .{ i.name, i.module_alias, ast.RangeSlice{} },
        .apply => |a| .{ a.op_name, a.module_alias, a.args },
        else => return null,
    };
    const args = self.env.node_ids(args_r);
    if (alias == invalid) {
        if (self.lookup_bind(bind_id, name)) |lb| {
            if (lb.kind == .let_def) {
                const d = self.env.def_of(lb.a);
                const params = self.env.def_params(lb.a);
                if (d.is_recursive or d.body == invalid or params.len != args.len) return null;
                const bh = try self.push_param_thunks(params, args, lb.c, env_id, bind_id);
                return .{ .node = d.body, .env = lb.b, .bind = bh };
            }
            return null;
        }
    }
    const res = self.env.resolve_ref(name, alias, env_id, args) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return null,
    };
    if (res.kind != .sym or res.sym.kind != .def) return null;
    const d = self.env.def_of(res.sym.id);
    const rest = args[res.skip..];
    const params = self.env.def_params(res.sym.id);
    if (d.is_recursive or d.inst_id != invalid or d.body == invalid or params.len != rest.len) {
        return null;
    }
    const bh = try self.push_param_thunks(params, rest, invalid, env_id, bind_id);
    return .{ .node = d.body, .env = self.env.scopes.items[res.scope].root, .bind = bh };
}
