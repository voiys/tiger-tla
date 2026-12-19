//! Lowerer: frame stack driver, node evaluation and identifier resolution.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const active_def_override = @import("symbolic_types.zig").active_def_override;
const Frame = @import("symbolic_types.zig").Frame;
const FrameKind = @import("symbolic_types.zig").FrameKind;
const lookup_bind_entry = @import("symbolic_types.zig").lookup_bind_entry;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const push_bind_entry = @import("symbolic_types.zig").push_bind_entry;
const SymBind = @import("symbolic_types.zig").SymBind;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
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

/// Constant elements of `dom_id`. A `set_bin` goes through the iterative worklists of
/// `collect_fin_universe` and `materialize_over_universe`; every other kind is a leaf.
pub fn extract_const_domain(
    self: *Lowerer,
    dom_id: SymValId,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(dom_id < self.vals.items.len);
    assert(self.env.frozen);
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

/// Constant elements of a non-`set_bin` domain; calls nothing that can reach back here.
pub fn extract_const_leaf(
    self: *Lowerer,
    dom_id: SymValId,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(dom_id < self.vals.items.len);
    assert(self.vals.items[dom_id] != .set_bin);
    switch (self.vals.items[dom_id]) {
        .set_const => |sv| return collect_small_set(self.gpa, self.env, sv, max_fcn_dom, out),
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
                const iv_id = try self.env.pool.mk_int_in(.perm, @intCast(cur));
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
            const sv = try self.env.pool.mk_set(raw[0..r.len]);
            return collect_small_set(self.gpa, self.env, sv, max_fcn_dom, out);
        },
        else => return false,
    }
}

pub fn try_const_value_of(self: *Lowerer, id: SymValId) error{OutOfMemory}!?ValueId {
    assert(id < self.vals.items.len);
    assert(self.env.frozen);
    return switch (self.vals.items[id]) {
        .bool_v => |l| if (l == smt.lit_true)
            self.env.pool.mk_bool(true)
        else if (l == smt.lit_false)
            self.env.pool.mk_bool(false)
        else
            null,
        .int_v => |le| if (le.len == 0 and le.offset >= std.math.minInt(i64) and
            le.offset <= std.math.maxInt(i64))
            self.env.pool.mk_int_in(.perm, @intCast(le.offset)) catch |err| switch (err) {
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
    const e = self.env.pool.get(sv);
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
            const hi = self.env.pool.interval_hi(sv);
            if (hi < lo) break :blk smt.lit_false;
            const vx = self.vals.items[x].int_v;
            const ge = try self.solver.mk_ge(self.lin_slice(vx), vx.offset, &.{}, lo);
            const le = try self.solver.mk_le(self.lin_slice(vx), vx.offset, &.{}, hi);
            break :blk try self.solver.mk_and(&.{ ge, le });
        },
        else => unreachable,
    };
}

// ---------------------------------------------------------------- Bindings & Frame Machine

pub fn push_bind(self: *Lowerer, b: SymBind) SymError!u32 {
    return push_bind_entry(SymBind, self.gpa, &self.binds, b);
}

pub fn lookup_bind(self: *const Lowerer, head: u32, name: StrId) ?SymBind {
    return lookup_bind_entry(SymBind, self.binds.items, head, name);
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
    node: NodeId,
    env_id: u32,
    cur: []const SymValId,
    nxt: ?[]const SymValId,
    pol: Polarity,
    step: u32,
    record_skolems: bool,
) SymError!smt.Lit {
    assert(node != invalid);
    assert((cur.len == 0 or cur.len == self.env.var_count()));
    const sv = try self.lower_expr(node, env_id, cur, nxt, pol, step, record_skolems);
    return self.expect_bool_lit(sv);
}

pub fn lower_expr(
    self: *Lowerer,
    node: NodeId,
    env_id: u32,
    cur: []const SymValId,
    nxt: ?[]const SymValId,
    pol: Polarity,
    step: u32,
    record_skolems: bool,
) SymError!SymValId {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    self.cur_state = cur;
    self.nxt_state = nxt;
    self.cur_step = step;
    self.record_skolems = record_skolems;
    self.used_skolem = false;
    return self.run_lowering(node, env_id, invalid, pol);
}

/// Drives the explicit frame stack for `node` from a clean slate and pops its value.
/// The caller has already set the state/skolem fields of the lowerer.
pub fn run_lowering(
    self: *Lowerer,
    node: NodeId,
    env_id: u32,
    bind_id: u32,
    pol: Polarity,
) SymError!SymValId {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    self.frames.clearRetainingCapacity();
    self.vstack.clearRetainingCapacity();
    self.active_defs.clearRetainingCapacity();
    self.quant_vals.clearRetainingCapacity();
    self.quant_bits.clearRetainingCapacity();
    self.last_def = smt.lit_true;
    try self.push_eval(node, env_id, bind_id, pol, false);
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
        .unchanged_step => try self.step_bin_bool_rel(.unchanged),
        .box_act_step, .angle_act_step => try self.step_box_angle(),
        .if_step => try self.step_if(),
        .case_step => try self.step_case(),
        .tuple_step, .set_enum_step, .cross_step => try self.step_list_build(),
        .record_step, .rec_set_step => try self.step_record_build(),
        .set_bin_step => try self.step_set_bin(),
        .fcn_set_step => try self.step_fcn_set(),
        .fcn_def_step => try self.step_fcn_def(),
        .fcn_apply_step => try self.step_fcn_apply(),
        .field_access_step => try self.step_field_access(),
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
        .const_op_table_step => try self.step_const_op_table(),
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
    assert(f.node != invalid);
    assert(f.env < self.env.cells.items.len);
    assert(f.kind == .eval_node);
    switch (self.env.node(f.node)) {
        .bool_lit => |b| try self.vstack.append(
            self.gpa,
            try self.mk_bool_val(if (b) smt.lit_true else smt.lit_false),
        ),
        .int_lit => |x| try self.vstack.append(self.gpa, try self.mk_int_const(x)),
        .str_lit => |sid| {
            const sv = try self.env.pool.mk_str(sid);
            const code = try self.enums.intern_val(self.gpa, self.env, sv);
            const ev = try self.add_val(.{ .enum_v = .{ .constant = code } });
            try self.vstack.append(self.gpa, ev);
        },
        .at_val => {
            const b = self.lookup_bind(f.bind, eval.at_name) orelse return error.Unsupported;
            if (b.kind != .val) return error.Unsupported;
            try self.vstack.append(self.gpa, b.a);
        },
        .ident => |id| try self.eval_call(id.name, id.module_alias, &.{}, f),
        .apply => |ap| try self.eval_call(
            ap.op_name,
            ap.module_alias,
            self.env.node_ids(ap.args),
            f,
        ),
        .op => |o| try self.eval_op(o.kind, o.args, f),
        .let_in => |li| try self.eval_let(li, f),
        .quant => |q| try self.eval_quant(q, f),
        .fcn_def => |fd| try self.eval_fcn_def(fd, f),
        .label => |lb| try self.push_eval(lb.body, f.env, f.bind, f.pol, f.primed),
        .if_expr,
        .case_expr,
        .record,
        .record_set,
        .fcn_apply,
        .field_access,
        .except,
        .set_filter,
        .set_map,
        .choose,
        => try self.eval_node_compound(f),
        else => try self.eval_const_fallback(f),
    }
}

/// Pushes `cont`, then the evaluation of `child` (above it) in `cont`'s env and bind.
pub fn defer_eval(self: *Lowerer, cont: Frame, child: NodeId, pol: Polarity) SymError!void {
    assert(child != invalid);
    assert(cont.env < self.env.cells.items.len);
    try self.push_frame(cont);
    try self.push_eval(child, cont.env, cont.bind, pol, cont.primed);
}

pub fn push_eval(
    self: *Lowerer,
    nid: NodeId,
    env_id: u32,
    bind_id: u32,
    pol: Polarity,
    primed: bool,
) SymError!void {
    assert(nid != invalid);
    assert(env_id < self.env.cells.items.len);
    try self.push_frame(.{
        .kind = .eval_node,
        .node = nid,
        .env = env_id,
        .bind = bind_id,
        .pol = pol,
        .primed = primed,
    });
}

pub fn eval_node_compound(self: *Lowerer, f: Frame) SymError!void {
    assert(f.node != invalid);
    assert(f.env < self.env.cells.items.len);
    assert(f.kind == .eval_node);
    const base: u32 = @intCast(self.vstack.items.len);
    switch (self.env.node(f.node)) {
        .if_expr => |ie| try self.defer_eval(f.cont(.if_step, f.pol), ie.cond, .both),
        .case_expr => try self.push_frame(f.cont(.case_step, .both).abc(base, 0, 0)),
        .record, .record_set => |rs| {
            const is_rec = self.env.node(f.node) == .record;
            const kind: FrameKind = if (is_rec) .record_step else .rec_set_step;
            try self.push_frame(f.cont(kind, .both).abc(rs.start, rs.len, base));
        },
        .fcn_apply => |fa| {
            const cont = f.cont(.fcn_apply_step, .both).abc(base, 0, 0);
            try self.defer_eval(cont, fa.fcn, .both);
        },
        .field_access => |fa| {
            try self.push_frame(.{ .kind = .field_access_step, .node = f.node, .a = fa.field });
            try self.push_eval(fa.rec, f.env, f.bind, .both, f.primed);
        },
        .except => |ex| {
            try self.defer_eval(f.cont(.except_step, .both), ex.base, .both);
        },
        .set_filter, .set_map, .choose => try self.eval_node_set_comp(f, base),
        else => unreachable,
    }
}

pub fn eval_node_set_comp(self: *Lowerer, f: Frame, base: u32) SymError!void {
    assert(f.node != invalid);
    assert(f.env < self.env.cells.items.len);
    assert(f.kind == .eval_node);
    switch (self.env.node(f.node)) {
        .set_filter => |sf| {
            if (sf.bound.is_tuple or sf.bound.names.len != 1 or sf.bound.set_node == invalid) {
                return error.Unsupported;
            }
            const cont = f.cont(.set_filter_step, .both).abc(0, 0, base);
            try self.defer_eval(cont, sf.bound.set_node, .both);
        },
        .set_map => |sm| {
            const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, sm.bounds);
            if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or
                bs[0].set_node == invalid)
            {
                return error.Unsupported;
            }
            const cont = f.cont(.set_map_step, .both).abc(0, 0, base);
            try self.defer_eval(cont, bs[0].set_node, .both);
        },
        .choose => |ch| {
            if (ch.bound.is_tuple or ch.bound.names.len != 1 or ch.bound.set_node == invalid) {
                return error.Unsupported;
            }
            const cont = f.cont(.choose_step, .both).abc(0, 0, base);
            try self.defer_eval(cont, ch.bound.set_node, .both);
        },
        else => unreachable,
    }
}

pub fn eval_const_fallback(self: *Lowerer, f: Frame) SymError!void {
    assert(f.node != invalid);
    assert(f.env < self.env.cells.items.len);
    assert(f.kind == .eval_node);
    if (f.bind != invalid or self.sym_consts.count() > 0) return error.Unsupported;
    const lvl = self.env.node_level_in_env(f.node, f.env) catch return error.Unsupported;
    if (lvl != 0) return error.Unsupported;
    defer self.env.reset_scratch();
    const cv = self.env.eval_const_bounded(
        f.node,
        f.env,
        true,
        const_eval_budget,
    ) catch return error.Unsupported;
    const perm = self.env.pool.promote_keep_lazy(cv) catch return error.Unsupported;
    try self.vstack.append(self.gpa, try self.sym_from_const_value(perm));
}

pub fn eval_let(self: *Lowerer, li: anytype, f: Frame) SymError!void {
    assert(f.env < self.env.cells.items.len);
    assert(f.kind == .eval_node);
    const bhead = try self.push_let_binds(li, f.bind, f.env);
    try self.push_eval(li.body, f.env, bhead, f.pol, f.primed);
}

/// Pushes one `let_def` binder per plain definition of the LET `li` onto the chain
/// `bind` scoped in `env_id`. Instances, recursive and bodiless defs are unsupported.
pub fn push_let_binds(self: *Lowerer, li: anytype, bind: u32, env_id: u32) SymError!u32 {
    assert(env_id < self.env.cells.items.len);
    assert(li.body != invalid);
    if (li.insts.len > 0) return error.Unsupported;
    var bhead = bind;
    const defs = ast.AstStore.get_slice(DefId, &self.env.store.def_ids, li.defs);
    for (defs) |did| {
        const d = self.env.def_of(did);
        if (d.is_recursive or d.inst_id != invalid or d.body == invalid) {
            return error.Unsupported;
        }
        bhead = try self.push_bind(.{
            .kind = .let_def,
            .name = d.name,
            .next = bhead,
            .a = did,
            .b = env_id,
            .c = bhead,
        });
    }
    return bhead;
}

pub fn eval_call(
    self: *Lowerer,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    f: Frame,
) SymError!void {
    assert(name != invalid);
    assert(f.env < self.env.cells.items.len);
    assert(f.kind == .eval_node);
    if (alias == invalid) {
        if (self.lookup_bind(f.bind, name)) |lb| {
            return self.eval_local_bind(lb, args, f);
        }
    }
    const res = self.env.resolve_ref(name, alias, f.env, args) catch return error.Unsupported;
    const rest = args[res.skip..];
    switch (res.kind) {
        .local => return self.eval_env_cell(res.cell, rest, f),
        .value => {
            if (rest.len != 0) return error.Unsupported;
            try self.vstack.append(self.gpa, try self.sym_from_const_value(res.node));
        },
        .expr => {
            if (rest.len != 0) return error.Unsupported;
            try self.push_eval(res.node, res.env, invalid, f.pol, f.primed);
        },
        .builtin => return self.eval_builtin(res.builtin, rest, f),
        .sym => return self.eval_sym(res, rest, alias != invalid, f),
        else => return error.Unsupported,
    }
}

pub fn eval_local_bind(self: *Lowerer, lb: SymBind, args: []const NodeId, f: Frame) SymError!void {
    assert(lb.name != invalid);
    assert(f.kind == .eval_node);
    switch (lb.kind) {
        .val => {
            if (args.len != 0) return error.Unsupported;
            try self.vstack.append(self.gpa, lb.a);
        },
        .thunk => {
            if (args.len != 0) return error.Unsupported;
            try self.push_eval(lb.a, lb.b, lb.c, f.pol, f.primed);
        },
        .let_def => return self.inline_def(lb.a, lb.b, lb.c, args, f),
    }
}

pub fn eval_env_cell(self: *Lowerer, cell_id: u32, args: []const NodeId, f: Frame) SymError!void {
    assert(cell_id < self.env.cells.items.len);
    assert(f.kind == .eval_node);
    const c = self.env.cells.items[cell_id];
    switch (c.kind) {
        .val => {
            if (args.len != 0) return error.Unsupported;
            try self.vstack.append(self.gpa, try self.sym_from_const_value(c.a));
        },
        .thunk => {
            if (args.len != 0) return error.Unsupported;
            try self.push_eval(c.a, c.b, invalid, f.pol, f.primed);
        },
        .let_val, .op_let, .op_def => return self.inline_def(c.a, c.b, invalid, args, f),
        else => return error.Unsupported,
    }
}

pub fn eval_sym(
    self: *Lowerer,
    res: eval.ModelEnv.Res,
    args: []const NodeId,
    qualified: bool,
    f: Frame,
) SymError!void {
    assert(res.kind == .sym);
    assert(f.kind == .eval_node);
    switch (res.sym.kind) {
        .variable => {
            if (args.len != 0) return error.Unsupported;
            const vi = self.env.var_index.get(res.name) orelse return error.Unsupported;
            const st = if (f.primed)
                (self.nxt_state orelse return error.Unsupported)
            else
                self.cur_state;
            try self.vstack.append(self.gpa, st[vi]);
        },
        .constant => {
            if (args.len == 0) {
                if (self.sym_consts.get(res.name)) |sc_val| {
                    try self.vstack.append(self.gpa, sc_val);
                    return;
                }
            }
            const ov = self.env.const_vals.get(res.name) orelse return error.Unsupported;
            if (ov.val != none_val and args.len == 0) {
                try self.vstack.append(self.gpa, try self.sym_from_const_value(ov.val));
                return;
            }
            if (ov.table_len > 0 and args.len > 0) {
                return self.push_const_op_table(ov.table_start, ov.table_len, args, f);
            }
            if (ov.def != invalid) {
                const denv = self.env.scopes.items[self.env.over_scope(ov)].root;
                return self.inline_def(ov.def, denv, invalid, args, f);
            }
            return error.Unsupported;
        },
        .def => {
            var did = res.sym.id;
            var denv = self.env.scopes.items[res.scope].root;
            if (active_def_override(self.env, did, f.env, qualified)) |ov| {
                if (ov.val != none_val) {
                    try self.vstack.append(self.gpa, try self.sym_from_const_value(ov.val));
                    return;
                }
                if (ov.def == invalid) return error.Unsupported;
                did = ov.def;
                denv = self.env.scopes.items[self.env.over_scope(ov)].root;
            }
            return self.inline_def(did, denv, invalid, args, f);
        },
        else => return error.Unsupported,
    }
}
