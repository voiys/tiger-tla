//! CoreIR expression dispatch, variable reference matchers and self-update shapes.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const LexBind = ir_comp_ctx.LexBind;
const invalid = core_ir.invalid_id;
const invalid_u16 = ir_types.invalid_u16;
const none = value.none;

pub fn lookup_bind(self: *const Compiler, sym: SymId, limit: u16) ?LexBind {
    assert(limit <= self.binds.items.len);
    assert(sym != invalid);
    var cur = limit;
    var steps: u16 = 0;
    while (cur != 0 and steps < 512) : (steps += 1) {
        const b = self.binds.items[cur - 1];
        if (b.sym == sym) return b;
        cur = b.prev;
    }
    return null;
}

pub const VarRef = struct { vi: u32, is_nxt: bool };

pub fn as_var_ref(self: *const Compiler, expr0: ExprId, allow_any: bool) ?VarRef {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(self.model.var_count <= std.math.maxInt(u16));
    const expr = self.unwrap_pure_expr(expr0);
    if (ci.tags[expr] != .state_var) return null;
    if (!allow_any and ci.c[expr] != 0) return null;
    const vi = ci.a[expr];
    if (vi >= self.model.var_count) return null;
    const is_nxt = ci.b[expr] == 1;
    if (is_nxt and allow_any and !self.allow_nxt_reads) return null;
    return .{ .vi = vi, .is_nxt = is_nxt };
}

pub fn as_cur_var_id(self: *const Compiler, expr: ExprId) ?u32 {
    const vr = self.as_var_ref(expr, false) orelse return null;
    return if (!vr.is_nxt) vr.vi else null;
}

pub fn as_cur_var_id_bound(self: *const Compiler, expr0: ExprId, bl0: u16) ?u32 {
    var cur = expr0;
    var bl = bl0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        cur = self.unwrap_pure_expr(cur);
        if (self.as_cur_var_id(cur)) |vi| return vi;
        if (self.tag_of(cur) != .local_ref) return null;
        const lb = self.lookup_bind(self.ir().a[cur], bl) orelse return null;
        if (lb.kind != .thunk) return null;
        cur = lb.expr;
        bl = lb.bind_base;
    }
    return null;
}

pub fn as_primed_var_id(self: *const Compiler, expr: ExprId) ?u32 {
    const vr = self.as_var_ref(expr, false) orelse return null;
    return if (vr.is_nxt) vr.vi else null;
}

pub fn op_args_exact(
    self: *const Compiler,
    expr0: ExprId,
    op: core_ir.CoreOp,
    comptime n: usize,
) ?[n]ExprId {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(n >= 1);
    const expr = self.unwrap_pure_expr(expr0);
    if (ci.tags[expr] != .op or ci.op_of(expr) != op) return null;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len != n) return null;
    var out: [n]ExprId = undefined;
    @memcpy(&out, args);
    return out;
}

pub fn singleton_elem(self: *const Compiler, expr0: ExprId) ?ExprId {
    const args = op_args_exact(self, expr0, .set_enum, 1) orelse return null;
    return args[0];
}

pub const SelfBinOp = struct { op: core_ir.CoreOp, rhs: ExprId };

pub fn as_self_bin_op(self: *const Compiler, vi: u32, rhs0: ExprId) ?SelfBinOp {
    const ci = self.ir();
    assert(vi < self.model.var_count);
    assert(rhs0 < ci.tags.len);
    const rhs = self.unwrap_pure_expr(rhs0);
    if (ci.tags[rhs] != .op) return null;
    const op = ci.op_of(rhs);
    if (op != .cup and op != .set_diff and op != .add and op != .sub) return null;
    const args = ci.ids_slice(ci.b[rhs], ci.c[rhs]);
    if (args.len != 2) return null;
    if ((self.as_cur_var_id(args[0]) orelse invalid) != vi) return null;
    return .{ .op = op, .rhs = args[1] };
}

pub const SelfSetAdd = struct { elem: ExprId, is_elem: bool };

fn unwrap_self_elem(self: *const Compiler, expr: ExprId) SelfSetAdd {
    if (self.singleton_elem(expr)) |el| return .{ .elem = el, .is_elem = true };
    return .{ .elem = expr, .is_elem = false };
}

pub fn as_self_set_add(self: *const Compiler, vi: u32, rhs0: ExprId) ?SelfSetAdd {
    assert(vi < self.model.var_count);
    const args = op_args_exact(self, rhs0, .cup, 2) orelse return null;
    if ((self.as_cur_var_id(args[0]) orelse invalid) == vi) {
        return unwrap_self_elem(self, args[1]);
    }
    if ((self.as_cur_var_id(args[1]) orelse invalid) == vi) {
        return unwrap_self_elem(self, args[0]);
    }
    return null;
}

pub fn as_self_set_del(self: *const Compiler, vi: u32, rhs0: ExprId) ?SelfSetAdd {
    const sb = self.as_self_bin_op(vi, rhs0) orelse return null;
    if (sb.op != .set_diff) return null;
    return unwrap_self_elem(self, sb.rhs);
}

pub const SelfSetDelAdd = struct {
    del_e: ExprId,
    add_e: ExprId,
    del_single: bool,
    add_single: bool,
};

fn match_del_add_pair(
    self: *const Compiler,
    vi: u32,
    d_side: ExprId,
    a_side: ExprId,
) ?SelfSetDelAdd {
    const d = self.as_self_set_del(vi, d_side) orelse return null;
    const ae = self.singleton_elem(a_side);
    return .{
        .del_e = d.elem,
        .add_e = ae orelse a_side,
        .del_single = d.is_elem,
        .add_single = ae != null,
    };
}

pub fn as_self_set_del_add(self: *const Compiler, vi: u32, rhs0: ExprId) ?SelfSetDelAdd {
    assert(vi < self.model.var_count);
    const args = op_args_exact(self, rhs0, .cup, 2) orelse return null;
    return match_del_add_pair(self, vi, args[0], args[1]) orelse
        match_del_add_pair(self, vi, args[1], args[0]);
}

pub const SelfSetBulk = struct { is_del: bool, set_expr: ExprId };

pub fn as_self_set_bulk(self: *const Compiler, vi: u32, rhs0: ExprId) ?SelfSetBulk {
    const sb = self.as_self_bin_op(vi, rhs0) orelse return null;
    if (sb.op == .cup) return .{ .is_del = false, .set_expr = sb.rhs };
    if (sb.op == .set_diff) return .{ .is_del = true, .set_expr = sb.rhs };
    return null;
}

pub fn as_self_except_bound(self: *const Compiler, vi: u32, rhs0: ExprId, bl: ?u16) ?ExprId {
    const ci = self.ir();
    assert(vi < self.model.var_count);
    assert(rhs0 < ci.tags.len);
    const rhs = self.unwrap_pure_expr(rhs0);
    if (ci.tags[rhs] != .except_one) return null;
    var cur = rhs;
    var hops: u8 = 0;
    while (ci.tags[cur] == .except_one and hops < 16) : (hops += 1) {
        cur = ci.except_steps[ci.a[cur]].base;
    }
    if (ci.tags[cur] == .except_one) return null;
    const got = if (bl) |b| self.as_cur_var_id_bound(cur, b) else self.as_cur_var_id(cur);
    if ((got orelse invalid) != vi) return null;
    return rhs;
}

pub fn as_self_except(self: *const Compiler, vi: u32, rhs0: ExprId) ?ExprId {
    return as_self_except_bound(self, vi, rhs0, null);
}

fn push_promote_slice(stk: *[64]ValueId, sp: *usize, kids: []const ValueId) bool {
    if (sp.* + kids.len > stk.len) return false;
    for (kids) |k| {
        stk[sp.*] = k;
        sp.* += 1;
    }
    return true;
}

pub fn safe_to_promote_const(self: *const Compiler, v: ValueId, allow_set_enum: bool) bool {
    const p = self.pool;
    assert(v != none);
    assert(p.consistent());
    var stk: [64]ValueId = undefined;
    var sp: usize = 1;
    stk[0] = v;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const cur = stk[sp];
        if (ValuePool.is_bool(cur) or ValuePool.is_small_int(cur)) continue;
        const e = p.get(cur);
        switch (e.tag) {
            .bool_v,
            .int_v,
            .str_v,
            .model_v,
            .interval,
            .inf_nat,
            .inf_int,
            .inf_real,
            .inf_string,
            .any_set,
            => {},
            .cup, .cap, .diff, .fcn_set => {
                if (!allow_set_enum and e.fin and p.known_size(cur) > 256) return false;
                if (!push_promote_slice(&stk, &sp, &.{ e.a, e.b })) return false;
            },
            .subset, .seq_set, .k_subset => {
                if (!allow_set_enum and e.fin and p.known_size(cur) > 256) return false;
                if (!push_promote_slice(&stk, &sp, &.{e.a})) return false;
            },
            .tuple, .cross, .union_set, .set_enum => {
                if (e.tag == .set_enum and !allow_set_enum and e.n > 64) return false;
                if ((e.tag == .cross or e.tag == .union_set) and !allow_set_enum and e.fin and
                    p.known_size(cur) > 256) return false;
                if (!push_promote_slice(&stk, &sp, p.kids_slice(cur))) return false;
            },
            .record, .rec_set, .fcn => {
                if (e.tag == .rec_set and !allow_set_enum and e.fin and p.known_size(cur) > 256) {
                    return false;
                }
                const r = ValuePool.value_kid_range(e);
                if (!push_promote_slice(&stk, &sp, p.kids_slice(cur)[r[0]..r[1]])) return false;
            },
            .filter_set, .lazy_fcn, .undef => return false,
        }
    }
    return sp == 0;
}

pub fn const_fold_candidate(self: *const Compiler, expr: ExprId) bool {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    if (!self.allow_const_fold) return false;
    const fl = ci.meta[expr].flags;
    if (fl.level != 0 or !fl.closed or fl.impure) return false;
    return switch (ci.tags[expr]) {
        .bool_lit, .int_lit, .str_lit, .const_val, .trap, .lambda => false,
        .op => switch (ci.op_of(expr)) {
            .dot_dot,
            .set_enum,
            .cross,
            .powerset,
            .big_union,
            .fcn_set,
            .cup,
            .cap,
            .set_diff,
            .add,
            .sub,
            .mul,
            .div_floor,
            .mod_op,
            .pow_op,
            .neg,
            .domain,
            .tuple,
            .seq_cat,
            .fcn_single,
            .fcn_combine,
            => true,
            else => false,
        },
        .set_filter,
        .set_map,
        .fcn_def,
        .record,
        .record_set,
        .fcn_apply,
        .field_get,
        .tuple_proj,
        .let_bind,
        .choose,
        .builtin_call,
        .op_call,
        => true,
        else => false,
    };
}

fn compile_lit_expr(self: *Compiler, expr: ExprId) error{OutOfMemory}!void {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    assert(self.tasks.items.len > 0);
    switch (ci.tags[expr]) {
        .bool_lit => try self.emit_const_and_pop(self.pool.mk_bool(ci.a[expr] != 0), expr),
        .int_lit => {
            const iv = ci.int_lit_val(expr);
            if (iv < value.tlc_int_min or iv > value.tlc_int_max) {
                self.aborted = true;
                return;
            }
            const v = self.pool.mk_int(iv) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                self.aborted = true;
                return;
            };
            try self.emit_const_and_pop(v, expr);
        },
        .str_lit => {
            const v = self.pool.mk_str(ci.a[expr]) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                self.aborted = true;
                return;
            };
            try self.emit_const_and_pop(v, expr);
        },
        .const_val => {
            const v = (try self.resolve_const_val(ci.a[expr])) orelse {
                self.aborted = true;
                return;
            };
            try self.emit_const_and_pop(v, expr);
        },
        else => unreachable,
    }
}

pub fn step_compile_expr(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.expr < ci.tags.len);
    assert(t.kind == .expr);
    if (t.step == 0 and t.expr == self.choose_hoist_expr and
        self.choose_hoist_slot != invalid_u16 and self.choose_hoist_pc == ir_types.invalid_pc)
    {
        _ = self.tasks.pop();
        self.choose_hoist_pc = try self.emit(
            .{ .op = .load_or_call_thunk, .a = self.choose_hoist_slot, .b = 0 },
            t.expr,
        );
        return;
    }
    if (t.step == 0 and self.const_fold_candidate(t.expr)) {
        if (try self.try_const_fold(t.expr, t.lazy, t.enum_const_set)) {
            _ = self.tasks.pop();
            return;
        }
    }
    switch (ci.tags[t.expr]) {
        .bool_lit, .int_lit, .str_lit, .const_val => try compile_lit_expr(self, t.expr),
        .trap => {
            _ = self.tasks.pop();
            _ = try self.emit(.{ .op = .case_fail }, t.expr);
        },
        .state_var => {
            const vi = ci.a[t.expr];
            const is_nxt = ci.b[t.expr] == 1;
            if (vi >= general_ir.max_mask_vars or (is_nxt and !self.allow_nxt_reads)) {
                self.aborted = true;
                return;
            }
            _ = self.tasks.pop();
            const op: ir_types.Op = if (is_nxt) .load_nxt_var else .load_cur_var;
            _ = try self.emit_loc(op, @intCast(vi), t.expr);
        },
        .local_ref => try self.compile_local_ref(ti),
        .op => try self.compile_expr_op(ti),
        .builtin_call => try self.compile_builtin(ti),
        .op_call => try self.try_compile_op_call(ti),
        .apply_expr => try self.try_compile_direct_apply(ti),
        .fcn_apply => try self.compile_fcn_apply(ti),
        .field_get => try self.compile_field_access(ti),
        .tuple_proj => try self.compile_tuple_proj(ti),
        .if_expr => try self.compile_if(false, ti, ci.a[t.expr], ci.b[t.expr], ci.c[t.expr]),
        .let_bind => try self.compile_let_bind(ti, false),
        .quant_all, .quant_ex => try self.compile_quant(ti),
        .choose => try self.compile_choose(ti),
        .set_filter => try self.compile_set_filter(ti),
        .set_map => try self.compile_build_comp(ti, true),
        .fcn_def => try self.compile_build_comp(ti, false),
        .record => try self.compile_record_like(ti, false),
        .record_set => try self.compile_record_like(ti, true),
        .except_one => try self.compile_except_one(ti),
        .lambda, .temporal_quant => self.aborted = true,
    }
}
