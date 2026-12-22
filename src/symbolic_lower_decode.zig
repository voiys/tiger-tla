//! Lowerer: primed-variable scans, bound lowering helpers and model decoding over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const value = @import("value.zig");

const LinExpr = @import("symbolic_types.zig").LinExpr;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const SymVal = @import("symbolic_types.zig").SymVal;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const ExprId = core_ir.ExprId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_fcn_dom = schema_mod.max_fcn_dom;
const max_call_depth = schema_mod.max_call_depth;
const SymError = schema_mod.SymError;
const Polarity = schema_mod.Polarity;
const DecodeItem = Lowerer.DecodeItem;
const PrimeScanItem = Lowerer.PrimeScanItem;
const composite_len = Lowerer.composite_len;
const smt = @import("smt.zig");

pub fn primed_var_index(self: *Lowerer, n: ExprId) ?u32 {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    if (ir.tags[n] == .state_var and ir.b[n] == 1) return ir.a[n];
    return null;
}

pub fn node_has_prime(self: *Lowerer, root: ExprId, bind0: u32) bool {
    const ir = &self.model.ir;
    assert(root < ir.tags.len);
    assert(self.pool.consistent());
    var stack: [128]PrimeScanItem = undefined;
    var sp: usize = 1;
    stack[0] = .{ .node = root, .bind = bind0, .depth = 0 };
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 1024) return true;
        sp -= 1;
        const it = stack[sp];
        if (it.depth >= max_call_depth) return true;
        if (self.step_prime_scan(it, &stack, &sp)) return true;
    }
    return false;
}

pub fn push_prime_item(
    stack: *[128]PrimeScanItem,
    sp: *usize,
    nid: ExprId,
    bind_id: u32,
    depth: u16,
) bool {
    assert(nid != invalid);
    assert(sp.* <= stack.len);
    if (sp.* >= stack.len) return false;
    stack[sp.*] = .{ .node = nid, .bind = bind_id, .depth = depth };
    sp.* += 1;
    return true;
}

pub fn step_prime_scan(
    self: *Lowerer,
    it: PrimeScanItem,
    stack: *[128]PrimeScanItem,
    sp: *usize,
) bool {
    const ir = &self.model.ir;
    assert(it.node < ir.tags.len);
    assert(self.pool.consistent());
    switch (ir.tags[it.node]) {
        .state_var => return ir.b[it.node] == 1,
        .op => {
            const k = ir.op_of(it.node);
            if (k == .box_act or k == .angle_act) return true;
            for (ir.ids_slice(ir.b[it.node], ir.c[it.node])) |a| {
                if (!push_prime_item(stack, sp, a, it.bind, it.depth)) return true;
            }
        },
        .local_ref => {
            const sym = ir.a[it.node];
            if (ir.syms[sym].nxt_phase_lost) return true;
            if (it.bind != invalid) {
                if (self.lookup_bind(it.bind, sym)) |lb| {
                    if (lb.kind == .thunk and
                        !push_prime_item(stack, sp, lb.a, lb.b, it.depth + 1)) return true;
                }
            }
        },
        .op_call => {
            for (ir.ids_slice(ir.b[it.node], ir.c[it.node])) |a| {
                if (!push_prime_item(stack, sp, a, it.bind, it.depth)) return true;
            }
            if (self.expand_enabled_def(it.node, it.bind) catch return true) |exp| {
                if (!push_prime_item(stack, sp, exp.node, exp.bind, it.depth + 1)) return true;
            }
        },
        .builtin_call, .fcn_apply => {
            if (ir.tags[it.node] == .fcn_apply and
                !push_prime_item(stack, sp, ir.a[it.node], it.bind, it.depth)) return true;
            for (ir.ids_slice(ir.b[it.node], ir.c[it.node])) |a| {
                if (!push_prime_item(stack, sp, a, it.bind, it.depth)) return true;
            }
        },
        .field_get, .tuple_proj => {
            if (!push_prime_item(stack, sp, ir.a[it.node], it.bind, it.depth)) return true;
        },
        .if_expr => {
            for ([_]ExprId{ ir.a[it.node], ir.b[it.node], ir.c[it.node] }) |a| {
                if (!push_prime_item(stack, sp, a, it.bind, it.depth)) return true;
            }
        },
        else => return step_prime_scan_compound(self, it, stack, sp),
    }
    return false;
}

fn step_prime_scan_compound(
    self: *Lowerer,
    it: PrimeScanItem,
    stack: *[128]PrimeScanItem,
    sp: *usize,
) bool {
    const ir = &self.model.ir;
    assert(it.node < ir.tags.len);
    assert(self.pool.consistent());
    switch (ir.tags[it.node]) {
        .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            if (!push_prime_item(stack, sp, ir.b[it.node], it.bind, it.depth)) return true;
            if (!push_prime_item(stack, sp, ir.c[it.node], it.bind, it.depth)) return true;
        },
        .let_bind => {
            const sym = ir.a[it.node];
            if (ir.syms[sym].nxt_phase_lost) return true;
            if (!push_prime_item(stack, sp, ir.b[it.node], it.bind, it.depth)) return true;
            if (!push_prime_item(stack, sp, ir.c[it.node], it.bind, it.depth + 1)) return true;
        },
        .record, .record_set => {
            for (ir.fields_slice(ir.a[it.node], ir.b[it.node])) |f| {
                if (!push_prime_item(stack, sp, f.expr, it.bind, it.depth)) return true;
            }
        },
        .fcn_def => {
            const fd = ir.fcn_defs[ir.a[it.node]];
            if (!push_prime_item(stack, sp, fd.set_expr, it.bind, it.depth)) return true;
            if (!push_prime_item(stack, sp, fd.body, it.bind, it.depth)) return true;
        },
        .except_one => {
            const es = ir.except_steps[ir.a[it.node]];
            if (!push_prime_item(stack, sp, es.base, it.bind, it.depth)) return true;
            if (!es.is_field and
                !push_prime_item(stack, sp, es.key_or_field, it.bind, it.depth)) return true;
            if (!push_prime_item(stack, sp, es.val_expr, it.bind, it.depth)) return true;
        },
        else => {},
    }
    return false;
}

pub fn lower_pred_with_bind(
    self: *Lowerer,
    node: ExprId,
    bind_id: u32,
    cur: []const SymValId,
    pol: Polarity,
) SymError!smt.Lit {
    assert(node < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const sv = try self.lower_expr_with_bind(node, bind_id, cur, pol);
    return self.expect_bool_lit(sv);
}

pub fn lower_expr_with_bind(
    self: *Lowerer,
    node: ExprId,
    bind_id: u32,
    cur: []const SymValId,
    pol: Polarity,
) SymError!SymValId {
    assert(node < self.model.ir.tags.len);
    assert(self.val_defs.items.len == self.vals.items.len);
    self.cur_state = cur;
    self.nxt_state = null;
    self.record_skolems = false;
    return self.run_lowering(node, bind_id, pol);
}

pub fn eval_lin_model(self: *const Lowerer, e: LinExpr) SymError!i128 {
    assert(self.solver.has_model);
    assert(@as(usize, e.start) + e.len <= self.lin_terms.items.len);
    var acc = e.offset;
    for (self.lin_slice(e)) |t| {
        const mv = self.solver.model_int(t.var_id);
        const prod = try smt.checked_mul(t.coeff, mv);
        acc = try smt.checked_add(acc, prod);
    }
    return acc;
}

pub fn decode_sym_val(self: *Lowerer, root: SymValId) SymError!ValueId {
    assert(self.solver.has_model);
    assert(root < self.vals.items.len);
    var stack: [128]DecodeItem = undefined;
    var sp: usize = 1;
    stack[0] = .{ .id = root, .stage = 0, .base = 0 };
    var res: std.ArrayList(ValueId) = .empty;
    defer res.deinit(self.gpa);
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        assert(steps < 4096);
        const top = &stack[sp - 1];
        const sv = self.vals.items[top.id];
        if (top.stage == 0) {
            if (try self.decode_sym_leaf(sv, &res)) {
                sp -= 1;
                continue;
            }
            top.stage = 1;
            top.base = @intCast(res.items.len);
            try self.push_decode_children(sv, &stack, &sp);
            continue;
        }
        const built = try self.finish_decode_composite(sv, res.items[top.base..]);
        res.items.len = top.base;
        try res.append(self.gpa, built);
        sp -= 1;
    }
    assert(res.items.len == 1);
    return res.items[0];
}

pub fn decode_sym_leaf(self: *Lowerer, sv: SymVal, res: *std.ArrayList(ValueId)) SymError!bool {
    assert(self.solver.has_model);
    switch (sv) {
        .bool_v => |l| {
            try res.append(self.gpa, self.pool.mk_bool(self.solver.model_bool(l)));
            return true;
        },
        .int_v => |le| {
            const iv = try self.eval_lin_model(le);
            if (iv < value.tlc_int_min or iv > value.tlc_int_max) return error.ArithmeticOverflow;
            const vid = self.pool.mk_int_in(.perm, @intCast(iv)) catch return error.EvalFailed;
            try res.append(self.gpa, vid);
            return true;
        },
        .enum_v => |ev| {
            const code: i128 = switch (ev) {
                .constant => |c| c,
                .sym => |av| self.solver.model_int(av),
            };
            const vid = self.enums.decode(code) orelse return error.EvalFailed;
            try res.append(self.gpa, vid);
            return true;
        },
        .fin_set_v => |r| {
            var elems: std.ArrayList(ValueId) = .empty;
            defer elems.deinit(self.gpa);
            for (0..r.len) |i| {
                const el = self.set_elems.items[r.start + i];
                if (self.solver.model_bool(el.lit)) try elems.append(self.gpa, el.key);
            }
            const raw = self.pool.mk_set(elems.items) catch return error.EvalFailed;
            const perm = self.pool.promote(raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return error.EvalFailed,
            };
            try res.append(self.gpa, perm);
            return true;
        },
        .set_const => |sc| {
            try res.append(self.gpa, sc);
            return true;
        },
        .tuple_v, .record_v, .fcn_v => return false,
        else => return error.Unsupported,
    }
}

pub fn push_decode_children(
    self: *Lowerer,
    sv: SymVal,
    stack: *[128]DecodeItem,
    sp: *usize,
) SymError!void {
    assert(sp.* > 0);
    assert(sp.* <= stack.len);
    const n = composite_len(sv);
    if (sp.* + n > stack.len) return error.Unsupported;
    var k: usize = n;
    while (k > 0) {
        k -= 1;
        stack[sp.*] = .{ .id = self.composite_child(sv, k), .stage = 0, .base = 0 };
        sp.* += 1;
    }
}

pub fn finish_decode_composite(
    self: *Lowerer,
    sv: SymVal,
    items: []const ValueId,
) SymError!ValueId {
    assert(items.len <= max_fcn_dom);
    const raw = switch (sv) {
        .tuple_v => self.pool.mk_tuple(items) catch return error.EvalFailed,
        .record_v => |r| blk: {
            var names: [max_fcn_dom]StrId = undefined;
            for (0..r.len) |i| names[i] = self.fields.items[r.start + i].name;
            break :blk self.pool.mk_record_sorted(
                .scratch,
                names[0..r.len],
                items,
            ) catch return error.EvalFailed;
        },
        .fcn_v => |f| blk: {
            var keys: [max_fcn_dom]ValueId = undefined;
            for (0..f.len) |i| keys[i] = self.fcn_entries.items[f.start + i].key;
            break :blk self.pool.mk_fcn_sorted(
                .scratch,
                keys[0..f.len],
                items,
            ) catch return error.EvalFailed;
        },
        else => unreachable,
    };
    return self.pool.promote(raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.EvalFailed,
    };
}
