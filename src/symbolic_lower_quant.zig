//! Lowerer: quantifier expansion/Skolemization and ENABLED opening over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");

const push_param_thunk_binds = @import("symbolic_types.zig").push_param_thunk_binds;
const SymBind = @import("symbolic_types.zig").SymBind;
const Frame = @import("symbolic_types.zig").Frame;
const push_let_thunk = @import("symbolic_lower_frame.zig").push_let_thunk;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const SymValId = @import("symbolic_types.zig").SymValId;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const invalid = schema_mod.invalid;
const max_quant_expand = schema_mod.max_quant_expand;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const EnabledItem = Lowerer.EnabledItem;
const Expanded = Lowerer.Expanded;

pub fn eval_quant(self: *Lowerer, f: Frame) SymError!void {
    const ir = &self.model.ir;
    assert(f.node < ir.tags.len);
    assert(self.quant_vals.items.len == self.quant_bits.items.len);
    const is_forall = ir.tags[f.node] == .quant_all;
    const can_skolem = (!is_forall and f.pol == .pos) or (is_forall and f.pol == .neg);
    try self.push_frame(.{
        .kind = if (can_skolem) .quant_skolem_step else .quant_finite_step,
        .node = f.node,
        .bind = f.bind,
        .pol = f.pol,
        .step = 0,
        .c = @intCast(self.vstack.items.len),
        .def_lit = smt.lit_true,
    });
    try self.push_eval(ir.b[f.node], f.bind, .both);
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

fn quant_header(ir: *const core_ir.CoreIr, node: ExprId) struct {
    is_forall: bool,
    vsym: SymId,
    body: ExprId,
} {
    assert(node < ir.tags.len);
    const tag = ir.tags[node];
    assert(tag == .quant_all or tag == .quant_ex);
    return .{ .is_forall = tag == .quant_all, .vsym = ir.a[node], .body = ir.c[node] };
}

pub fn step_quant_finite(self: *Lowerer) SymError!void {
    const f = self.top_frame();
    assert(f.kind == .quant_finite_step);
    const qh = quant_header(&self.model.ir, f.node);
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
            const triv = if (qh.is_forall) smt.lit_true else smt.lit_false;
            try self.vstack.append(self.gpa, try self.mk_bool_val(triv));
            return;
        }
        const ksym = try self.sym_from_const_value(self.quant_vals.items[f.a + idx]);
        const bhead = try self.push_bind(.{
            .kind = .val,
            .sym = qh.vsym,
            .next = f.bind,
            .a = ksym,
        });
        try self.push_eval(qh.body, bhead, f.pol);
        return;
    }
    try self.finish_quant_finite(qh.is_forall);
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
    const qh = quant_header(&self.model.ir, f.node);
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
        const bhead = try self.push_bind(.{
            .kind = .val,
            .sym = qh.vsym,
            .next = f.bind,
            .a = sk,
        });
        f.a = sk;
        f.lit = dom_lit;
        f.step = 1;
        try self.push_eval(qh.body, bhead, f.pol);
        return;
    }
    try self.finish_quant_skolem(qh.is_forall, qh.vsym);
}

pub fn finish_quant_skolem(self: *Lowerer, is_forall: bool, vsym: SymId) SymError!void {
    const f = self.frames.pop().?;
    assert(f.a < self.vals.items.len);
    assert(vsym < self.model.ir.syms.len);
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
            .var_sym = vsym,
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
        .set_const => |sv| switch (self.pool.get(sv).tag) {
            .inf_nat, .inf_int, .interval => self.mk_int_var(try self.solver.new_int()),
            .set_enum => blk: {
                const e = self.pool.get(sv);
                if (e.n == 0) return error.Unsupported;
                const first = self.pool.kid(sv, 0);
                break :blk switch (self.pool.tag(first)) {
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

pub fn encode_next_enabled(self: *Lowerer, cur: []const SymValId) SymError!smt.Lit {
    assert(cur.len == self.model.var_count);
    if (self.groups.actions.len == 0) return smt.lit_false;
    var disj: std.ArrayList(smt.Lit) = .empty;
    defer disj.deinit(self.gpa);
    for (self.groups.actions) |act| {
        const lit = try self.encode_action_enabled(act.root, invalid, cur);
        try disj.append(self.gpa, lit);
    }
    return self.solver.mk_or(disj.items);
}

pub fn encode_action_enabled(
    self: *Lowerer,
    root: ExprId,
    bind0: u32,
    cur: []const SymValId,
) SymError!smt.Lit {
    assert(root < self.model.ir.tags.len);
    assert(cur.len == self.model.var_count);
    var work: std.ArrayList(EnabledItem) = .empty;
    defer work.deinit(self.gpa);
    try work.append(self.gpa, .{ .node = root, .bind = bind0, .guard = smt.lit_true, .depth = 0 });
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
    const ir = &self.model.ir;
    assert(it.node < ir.tags.len);
    assert(cur.len == self.model.var_count);
    switch (ir.tags[it.node]) {
        .let_bind => {
            const next = try push_let_thunk(self, it.node, it.bind);
            try work.append(self.gpa, .{
                .node = next.body,
                .bind = next.bind,
                .guard = it.guard,
                .depth = it.depth + 1,
            });
        },
        .op_call => {
            if (try self.expand_enabled_def(it.node, it.bind)) |exp| {
                try work.append(self.gpa, .{
                    .node = exp.node,
                    .bind = exp.bind,
                    .guard = it.guard,
                    .depth = it.depth + 1,
                });
            } else {
                const g = try self.encode_conj_enabled(it.node, it.bind, cur);
                try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
            }
        },
        .if_expr => try step_enabled_if(self, it, cur, work),
        .op => try self.step_enabled_op(
            ir.op_of(it.node),
            ir.ids_slice(ir.b[it.node], ir.c[it.node]),
            it,
            cur,
            work,
            arms,
        ),
        .quant_ex => try self.step_enabled_exists(it, cur, work, arms),
        .quant_all => return error.Unsupported,
        .trap => return error.Unsupported,
        else => {
            const g = try self.encode_conj_enabled(it.node, it.bind, cur);
            try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
        },
    }
}

fn step_enabled_if(
    self: *Lowerer,
    it: EnabledItem,
    cur: []const SymValId,
    work: *std.ArrayList(EnabledItem),
) SymError!void {
    const ir = &self.model.ir;
    const cond = ir.a[it.node];
    const tb = ir.b[it.node];
    const eb = ir.c[it.node];
    if (self.node_has_prime(cond, it.bind)) return error.Unsupported;
    if (ir.tags[tb] == .trap or ir.tags[eb] == .trap) return error.Unsupported;
    const cl = try self.lower_pred_with_bind(cond, it.bind, cur, .both);
    if (self.last_def != smt.lit_true) return error.Unsupported;
    try work.append(self.gpa, .{
        .node = tb,
        .bind = it.bind,
        .guard = try self.solver.mk_and(&.{ it.guard, cl }),
        .depth = it.depth + 1,
    });
    try work.append(self.gpa, .{
        .node = eb,
        .bind = it.bind,
        .guard = try self.solver.mk_and(&.{ it.guard, smt.neg(cl) }),
        .depth = it.depth + 1,
    });
}

pub fn step_enabled_op(
    self: *Lowerer,
    kind: core_ir.CoreOp,
    args: []const ExprId,
    it: EnabledItem,
    cur: []const SymValId,
    work: *std.ArrayList(EnabledItem),
    arms: *std.ArrayList(smt.Lit),
) SymError!void {
    assert(it.node < self.model.ir.tags.len);
    assert(cur.len == self.model.var_count);
    if (kind == .or_) {
        for (args) |a| try work.append(self.gpa, .{
            .node = a,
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
    if (kind == .and_) {
        var prime_cnt: u32 = 0;
        var prime_node: ExprId = invalid;
        for (args) |a| {
            if (self.node_has_prime(a, it.bind)) {
                prime_cnt += 1;
                prime_node = a;
            }
        }
        if (prime_cnt <= 1) {
            var guard = it.guard;
            for (args) |a| {
                if (a == prime_node) continue;
                const gl = try self.lower_pred_with_bind(a, it.bind, cur, .both);
                if (self.last_def != smt.lit_true) return error.Unsupported;
                guard = try self.solver.mk_and(&.{ guard, gl });
            }
            if (prime_cnt == 0) {
                try arms.append(self.gpa, guard);
            } else {
                try work.append(self.gpa, .{
                    .node = prime_node,
                    .bind = it.bind,
                    .guard = guard,
                    .depth = it.depth + 1,
                });
            }
            return;
        }
    }
    const g = try self.encode_conj_enabled(it.node, it.bind, cur);
    try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
}

pub fn push_param_thunks(
    self: *Lowerer,
    params: []const SymId,
    args: []const ExprId,
    head: u32,
    caller_bind: u32,
) SymError!?u32 {
    return push_param_thunk_binds(
        SymBind,
        self.gpa,
        &self.model.ir,
        &self.binds,
        params,
        args,
        head,
        caller_bind,
    );
}

pub fn expand_enabled_def(self: *Lowerer, n: ExprId, bind_id: u32) SymError!?Expanded {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    assert(self.pool.consistent());
    if (ir.tags[n] != .op_call) return null;
    const sym = ir.a[n];
    const si = ir.syms[sym];
    if (si.nxt_phase_lost) return error.Unsupported;
    if (si.def_idx == invalid or si.def_idx >= self.model.defs.len) return null;
    const def = self.model.defs[si.def_idx];
    const params = ir.syms_slice(def.params.start, def.params.len);
    const args = ir.ids_slice(ir.b[n], ir.c[n]);
    if (def.is_recursive or params.len != args.len) return null;
    const bh = (try self.push_param_thunks(params, args, invalid, bind_id)) orelse return null;
    return .{ .node = def.body, .bind = bh };
}
