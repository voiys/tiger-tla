//! Lowerer: frame stack driver, node evaluation and local/call resolution over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const Frame = @import("symbolic_types.zig").Frame;
const FrameKind = @import("symbolic_types.zig").FrameKind;
const lookup_bind_entry = @import("symbolic_types.zig").lookup_bind_entry;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const push_bind_entry = @import("symbolic_types.zig").push_bind_entry;
const SymBind = @import("symbolic_types.zig").SymBind;
const SymValId = @import("symbolic_types.zig").SymValId;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const none_val = schema_mod.none_val;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_lower_steps = schema_mod.max_lower_steps;
const max_lower_frames = schema_mod.max_lower_frames;
const const_eval_budget = schema_mod.const_eval_budget;
const SymError = schema_mod.SymError;
const Polarity = schema_mod.Polarity;
const collect_small_set = schema_mod.collect_small_set;

pub fn extract_const_domain(
    self: *Lowerer,
    dom_id: SymValId,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(dom_id < self.vals.items.len);
    assert(self.pool.consistent());
    if (self.vals.items[dom_id] != .set_bin) return self.extract_const_leaf(dom_id, out);
    var univ: std.ArrayList(ValueId) = .empty;
    defer univ.deinit(self.gpa);
    var bits: [max_fcn_dom]smt.Lit = undefined;
    if (!try self.materialize_set_bits(dom_id, &univ, &bits)) return false;
    for (univ.items, 0..) |uk, i| {
        if (bits[i] == smt.lit_true) {
            try out.append(self.gpa, uk);
        } else if (bits[i] != smt.lit_false) {
            return false;
        }
    }
    return true;
}

pub fn extract_const_leaf(
    self: *Lowerer,
    dom_id: SymValId,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(dom_id < self.vals.items.len);
    assert(self.vals.items[dom_id] != .set_bin);
    switch (self.vals.items[dom_id]) {
        .set_const => |sv| return collect_small_set(self.gpa, self.pool, sv, max_fcn_dom, out),
        .set_interval => |iv| {
            const lo = self.vals.items[iv.lo];
            const hi = self.vals.items[iv.hi];
            if (lo != .int_v or hi != .int_v or lo.int_v.len != 0 or hi.int_v.len != 0) {
                return false;
            }
            if (hi.int_v.offset < lo.int_v.offset) return true;
            const cnt = hi.int_v.offset - lo.int_v.offset + 1;
            if (cnt > max_fcn_dom) return false;
            var cur = lo.int_v.offset;
            while (cur <= hi.int_v.offset) : (cur += 1) {
                const iv_id = try self.pool.mk_int_in(.perm, @intCast(cur));
                try out.append(self.gpa, iv_id);
            }
            return true;
        },
        .set_enum => |r| {
            if (r.len > max_fcn_dom) return false;
            var raw: [max_fcn_dom]ValueId = undefined;
            for (0..r.len) |i| {
                const cv = try self.try_const_value_of(self.val_ids.items[r.start + i]);
                raw[i] = cv orelse return false;
            }
            const sv = try self.pool.mk_set(raw[0..r.len]);
            return collect_small_set(self.gpa, self.pool, sv, max_fcn_dom, out);
        },
        else => return false,
    }
}

pub fn try_const_value_of(self: *Lowerer, id: SymValId) error{OutOfMemory}!?ValueId {
    assert(id < self.vals.items.len);
    assert(self.pool.consistent());
    return switch (self.vals.items[id]) {
        .bool_v => |l| if (l == smt.lit_true)
            self.pool.mk_bool(true)
        else if (l == smt.lit_false)
            self.pool.mk_bool(false)
        else
            null,
        .int_v => |le| if (le.len == 0 and le.offset >= std.math.minInt(i64) and
            le.offset <= std.math.maxInt(i64))
            self.pool.mk_int_in(.perm, @intCast(le.offset)) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => null,
            }
        else
            null,
        .enum_v => |ev| switch (ev) {
            .constant => |c| self.enums.vals.items[c],
            .sym => null,
        },
        else => null,
    };
}

pub fn encode_in_const_scalar(self: *Lowerer, x: SymValId, sv: ValueId) SymError!smt.Lit {
    assert(x < self.vals.items.len);
    assert(sv != none_val);
    const e = self.pool.get(sv);
    return switch (e.tag) {
        .inf_nat => blk: {
            if (self.vals.items[x] != .int_v) break :blk smt.lit_false;
            const vx = self.vals.items[x].int_v;
            break :blk try self.solver.mk_ge(self.lin_slice(vx), vx.offset, &.{}, 0);
        },
        .inf_int => if (self.vals.items[x] == .int_v) smt.lit_true else smt.lit_false,
        .interval => blk: {
            if (self.vals.items[x] != .int_v) break :blk smt.lit_false;
            const lo = e.i;
            const hi = self.pool.interval_hi(sv);
            if (hi < lo) break :blk smt.lit_false;
            const vx = self.vals.items[x].int_v;
            const ge = try self.solver.mk_ge(self.lin_slice(vx), vx.offset, &.{}, lo);
            const le = try self.solver.mk_le(self.lin_slice(vx), vx.offset, &.{}, hi);
            break :blk try self.solver.mk_and(&.{ ge, le });
        },
        else => unreachable,
    };
}

pub fn push_bind(self: *Lowerer, b: SymBind) SymError!u32 {
    return push_bind_entry(SymBind, self.gpa, &self.binds, b);
}

pub fn lookup_bind(self: *const Lowerer, head: u32, sym: SymId) ?SymBind {
    return lookup_bind_entry(SymBind, self.binds.items, head, sym);
}

pub fn top_frame(self: *Lowerer) *Frame {
    assert(self.frames.items.len > 0);
    assert(self.frames.items.len <= max_lower_frames);
    return &self.frames.items[self.frames.items.len - 1];
}

pub fn push_frame(self: *Lowerer, f: Frame) SymError!void {
    if (self.frames.items.len >= max_lower_frames) return error.Unsupported;
    try self.frames.append(self.gpa, f);
    assert(self.frames.items.len <= max_lower_frames);
}

pub fn expect_bool_lit(self: *Lowerer, sv: SymValId) SymError!smt.Lit {
    if (self.vals.items[sv] != .bool_v) return error.Unsupported;
    self.last_def = self.get_val_def(sv);
    return self.vals.items[sv].bool_v;
}

pub fn lower_pred(
    self: *Lowerer,
    node: ExprId,
    cur: []const SymValId,
    nxt: ?[]const SymValId,
    pol: Polarity,
    step: u32,
    record_skolems: bool,
) SymError!smt.Lit {
    assert(node < self.model.ir.tags.len);
    assert(cur.len == 0 or cur.len == self.model.var_count);
    const sv = try self.lower_expr(node, cur, nxt, pol, step, record_skolems);
    return self.expect_bool_lit(sv);
}

pub fn lower_expr(
    self: *Lowerer,
    node: ExprId,
    cur: []const SymValId,
    nxt: ?[]const SymValId,
    pol: Polarity,
    step: u32,
    record_skolems: bool,
) SymError!SymValId {
    assert(node < self.model.ir.tags.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    self.cur_state = cur;
    self.nxt_state = nxt;
    self.cur_step = step;
    self.record_skolems = record_skolems;
    self.used_skolem = false;
    return self.run_lowering(node, invalid, pol);
}

pub fn run_lowering(
    self: *Lowerer,
    node: ExprId,
    bind_id: u32,
    pol: Polarity,
) SymError!SymValId {
    assert(node < self.model.ir.tags.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    self.frames.clearRetainingCapacity();
    self.vstack.clearRetainingCapacity();
    self.active_defs.clearRetainingCapacity();
    self.quant_vals.clearRetainingCapacity();
    self.quant_bits.clearRetainingCapacity();
    self.last_def = smt.lit_true;
    try self.push_eval(node, bind_id, pol);
    var steps: u32 = 0;
    while (self.frames.items.len > 0) : (steps += 1) {
        if (steps >= max_lower_steps) return error.Unsupported;
        try self.step_frame();
    }
    assert(self.vstack.items.len == 1);
    assert(self.quant_vals.items.len == self.quant_bits.items.len);
    const out = self.vstack.pop().?;
    self.last_def = self.get_val_def(out);
    return out;
}

pub fn step_frame(self: *Lowerer) SymError!void {
    assert(self.frames.items.len > 0);
    const f = self.frames.items[self.frames.items.len - 1];
    switch (f.kind) {
        .eval_node => {
            _ = self.frames.pop();
            try self.eval_node(f);
        },
        .not_op => try self.step_not(),
        .and_seq, .or_seq => try self.step_bool_seq(),
        .imp_step => try self.step_bool_bin(true),
        .eqv_step => try self.step_bool_bin(false),
        .cmp_step => try self.step_cmp(),
        .neg_op => try self.step_neg(),
        .arith_step => try self.step_arith(),
        .in_step => try self.step_bin_bool_rel(.in_set),
        .box_act_step, .angle_act_step => try self.step_box_angle(),
        .if_step => try self.step_if(),
        .tuple_step, .set_enum_step, .cross_step => try self.step_list_build(),
        .record_step, .rec_set_step => try self.step_record_build(),
        .set_bin_step => try self.step_set_bin(),
        .fcn_set_step => try self.step_fcn_set(),
        .fcn_def_step => try self.step_fcn_def(),
        .fcn_apply_step => try self.step_fcn_apply(),
        .field_access_step => try self.step_field_access(),
        .tuple_proj_step => try self.step_tuple_proj(),
        .except_step => try self.step_except(),
        .quant_finite_step => try self.step_quant_finite(),
        .quant_skolem_step => try self.step_quant_skolem(),
        .domain_step => try self.step_domain(),
        .builtin_step => try self.step_builtin(),
        .subseteq_step => try self.step_bin_bool_rel(.subseteq),
        .powerset_step => try self.step_powerset(),
        .big_union_step => try self.step_big_union(),
        .set_filter_step => try self.step_set_filter(),
        .set_map_step => try self.step_set_map(),
        .choose_step => try self.step_choose(),
        .fcn_single_step => try self.step_fcn_single(),
        .fcn_combine_step => try self.step_fcn_combine(),
        .restore_ctx => {
            _ = self.frames.pop();
            assert(self.active_defs.items.len == f.a);
            if (f.b != 0) _ = self.active_defs.pop();
        },
    }
}

pub fn eval_node(self: *Lowerer, f: Frame) SymError!void {
    const ir = &self.model.ir;
    assert(f.node < ir.tags.len);
    assert(f.kind == .eval_node);
    switch (ir.tags[f.node]) {
        .bool_lit => try self.vstack.append(
            self.gpa,
            try self.mk_bool_val(if (ir.a[f.node] != 0) smt.lit_true else smt.lit_false),
        ),
        .int_lit => try self.vstack.append(self.gpa, try self.mk_int_const(ir.int_lit_val(f.node))),
        .str_lit => {
            const sv = try self.pool.mk_str(ir.a[f.node]);
            const code = try self.enums.intern_val(self.gpa, self.pool, sv);
            const ev = try self.add_val(.{ .enum_v = .{ .constant = code } });
            try self.vstack.append(self.gpa, ev);
        },
        .const_val => {
            const cv = try self.resolve_const(ir.a[f.node]);
            try self.vstack.append(self.gpa, try self.sym_from_const_value(cv));
        },
        .state_var => {
            const vi = ir.a[f.node];
            const is_nxt = ir.b[f.node] == 1;
            const st = if (is_nxt)
                (self.nxt_state orelse return error.Unsupported)
            else
                self.cur_state;
            if (vi >= st.len) return error.Unsupported;
            try self.vstack.append(self.gpa, st[vi]);
        },
        .local_ref => try self.eval_local_ref(ir.a[f.node], f),
        .op_call => try self.eval_op_call(f),
        .builtin_call => try self.eval_builtin(
            ir.a[f.node],
            ir.ids_slice(ir.b[f.node], ir.c[f.node]),
            f,
        ),
        .op => try self.eval_op(ir.op_of(f.node), ir.b[f.node], ir.c[f.node], f),
        .quant_all, .quant_ex => try self.eval_quant(f),
        .let_bind,
        .fcn_def,
        .if_expr,
        .record,
        .record_set,
        .fcn_apply,
        .field_get,
        .tuple_proj,
        .except_one,
        .set_filter,
        .set_map,
        .choose,
        => try self.eval_node_compound(f),
        .trap => return error.EvalFailed,
        else => try self.eval_const_fallback(f),
    }
}

pub fn defer_eval(self: *Lowerer, cont: Frame, child: ExprId, pol: Polarity) SymError!void {
    assert(child < self.model.ir.tags.len);
    assert(self.pool.consistent());
    try self.push_frame(cont);
    try self.push_eval(child, cont.bind, pol);
}

pub fn push_eval(
    self: *Lowerer,
    nid: ExprId,
    bind_id: u32,
    pol: Polarity,
) SymError!void {
    assert(nid < self.model.ir.tags.len);
    assert(self.pool.consistent());
    try self.push_frame(.{
        .kind = .eval_node,
        .node = nid,
        .bind = bind_id,
        .pol = pol,
    });
}

pub fn push_let_thunk(self: *Lowerer, node: ExprId, bind_id: u32) SymError!struct {
    body: ExprId,
    bind: u32,
} {
    const ir = &self.model.ir;
    assert(node < ir.tags.len);
    assert(ir.tags[node] == .let_bind);
    const sym = ir.a[node];
    if (ir.syms[sym].nxt_phase_lost or ir.syms[sym].is_rec) return error.Unsupported;
    const bh = try self.push_bind(.{
        .kind = .thunk,
        .sym = sym,
        .next = bind_id,
        .a = ir.b[node],
        .b = bind_id,
    });
    return .{ .body = ir.c[node], .bind = bh };
}

pub fn eval_node_compound(self: *Lowerer, f: Frame) SymError!void {
    const ir = &self.model.ir;
    assert(f.node < ir.tags.len);
    assert(f.kind == .eval_node);
    const base: u32 = @intCast(self.vstack.items.len);
    switch (ir.tags[f.node]) {
        .let_bind => {
            const next = try push_let_thunk(self, f.node, f.bind);
            try self.push_eval(next.body, next.bind, f.pol);
        },
        .fcn_def => {
            const fd = ir.fcn_defs[ir.a[f.node]];
            if (fd.rec_sym != invalid) return error.Unsupported;
            try self.push_frame(.{
                .kind = .fcn_def_step,
                .node = f.node,
                .bind = f.bind,
                .pol = .both,
                .step = 0,
                .c = base,
            });
            try self.push_eval(fd.set_expr, f.bind, .both);
        },
        .if_expr => try self.defer_eval(f.cont(.if_step, f.pol), ir.a[f.node], .both),
        .record, .record_set => {
            const is_rec = ir.tags[f.node] == .record;
            const kind: FrameKind = if (is_rec) .record_step else .rec_set_step;
            try self.push_frame(f.cont(kind, .both).abc(ir.a[f.node], ir.b[f.node], base));
        },
        .fcn_apply => try self.defer_eval(
            f.cont(.fcn_apply_step, .both).abc(base, 0, 0),
            ir.a[f.node],
            .both,
        ),
        .field_get => {
            try self.push_frame(.{
                .kind = .field_access_step,
                .node = f.node,
                .a = ir.b[f.node],
            });
            try self.push_eval(ir.a[f.node], f.bind, .both);
        },
        .tuple_proj => {
            try self.push_frame(.{
                .kind = .tuple_proj_step,
                .node = f.node,
                .a = ir.b[f.node],
            });
            try self.push_eval(ir.a[f.node], f.bind, .both);
        },
        .except_one => {
            const es = ir.except_steps[ir.a[f.node]];
            try self.defer_eval(f.cont(.except_step, .both), es.base, .both);
        },
        .set_filter, .set_map, .choose => try self.defer_eval(
            f.cont(
                switch (ir.tags[f.node]) {
                    .set_filter => .set_filter_step,
                    .set_map => .set_map_step,
                    .choose => .choose_step,
                    else => unreachable,
                },
                .both,
            ).abc(0, 0, base),
            ir.b[f.node],
            .both,
        ),
        else => unreachable,
    }
}

pub fn eval_const_fallback(self: *Lowerer, f: Frame) SymError!void {
    const ir = &self.model.ir;
    assert(f.node < ir.tags.len);
    assert(f.kind == .eval_node);
    const fl = ir.meta[f.node].flags;
    if (fl.level != 0 or !fl.closed) return error.Unsupported;
    const cv_opt = core_eval.eval_const_bounded(
        self.gpa,
        self.model,
        self.pool,
        self.std_ctx,
        f.node,
        const_eval_budget,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => return error.Unsupported,
    };
    const cv = cv_opt orelse return error.Unsupported;
    const perm = self.pool.promote_keep_lazy(cv) catch return error.Unsupported;
    try self.vstack.append(self.gpa, try self.sym_from_const_value(perm));
}

pub fn eval_local_ref(self: *Lowerer, sym: SymId, f: Frame) SymError!void {
    const ir = &self.model.ir;
    assert(sym < ir.syms.len);
    assert(f.kind == .eval_node);
    const si = ir.syms[sym];
    if (si.nxt_phase_lost) return error.Unsupported;
    if (f.bind != invalid) {
        if (self.lookup_bind(f.bind, sym)) |lb| {
            switch (lb.kind) {
                .val => return try self.vstack.append(self.gpa, lb.a),
                .thunk => return self.push_eval(lb.a, lb.b, f.pol),
            }
        }
    }
    if (si.kind == .param_val) {
        if (self.sym_consts.get(si.name)) |sc_val| {
            return try self.vstack.append(self.gpa, sc_val);
        }
    }
    return error.Unsupported;
}

pub fn eval_op_call(self: *Lowerer, f: Frame) SymError!void {
    const ir = &self.model.ir;
    assert(f.node < ir.tags.len);
    assert(ir.tags[f.node] == .op_call);
    const sym = ir.a[f.node];
    const si = ir.syms[sym];
    if (si.nxt_phase_lost) return error.Unsupported;
    if (si.def_idx == invalid or si.def_idx >= self.model.defs.len) return error.Unsupported;
    const args = ir.ids_slice(ir.b[f.node], ir.c[f.node]);
    return self.inline_def(si.def_idx, args, f);
}
