//! Witness counting and weighted guards for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const WitnessWork = std.ArrayList(WitnessTask);
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const max_subset_elems = lower.max_subset_elems;
const lower_types = @import("gpu_lower_types.zig");
const BitItem = lower_types.BitItem;
const CoreBound = lower_types.CoreBound;
const Err = lower_types.Err;
const Term = lower_types.Term;
const WAndState = lower_types.WAndState;
const WIfState = lower_types.WIfState;
const WQuantFilter = lower_types.WQuantFilter;
const WQuantState = lower_types.WQuantState;
const WitnessTask = lower_types.WitnessTask;
const max_work = lower_types.max_work;
const static_mod = @import("gpu_lower_static.zig");
const PositiveExistsScan = static_mod.PositiveExistsScan;
const term_any = static_mod.term_any;
const value = @import("value.zig");
const ExprId = core_ir.ExprId;
const Id = value.ValueId;
const none = intern.invalid_id;

pub fn assigned_vars_mask(self: *ExtCompiler, tm: Term) Err!u64 {
    assert(tm.node < self.ctx.node_count());
    const n = self.ctx.expr(tm);
    if (n != .op or n.op.kind != .eq or n.op.args.len != 2) return 0;
    const l = try self.ctx.expand(tm.with(n.op.args[0]));
    const ln = self.ctx.expr(l);
    assert(self.vars.len <= 64);
    if (ln == .state_var and ln.state_var.primed) {
        return @as(u64, 1) << @intCast(ln.state_var.idx);
    }
    const r = try self.ctx.expand(tm.with(n.op.args[1]));
    const assign_mod = @import("gpu_lower_assign.zig");
    return (try assign_mod.unchanged_tuple_eq_mask(self, l, r)) orelse 0;
}

pub fn has_positive_exists(self: *ExtCompiler, root: Term) Err!bool {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    var scan: PositiveExistsScan = .{};
    return term_any(
        self.ctx,
        root,
        .{ .max_steps = 2048, .skip_unexpandable = true },
        PositiveExistsScan,
        &scan,
    );
}

pub fn compile_weighted_guard(self: *ExtCompiler, tm: Term, mult_slot: *?u4) Err!void {
    assert(tm.node < self.ctx.node_count());
    const saved_ops = self.ops.items.len;
    const saved_binds = self.binds.items.len;
    const saved_loc = self.next_local;
    const ok = self.compile_witness_count(tm) catch |err| switch (err) {
        error.Bail => false,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (!ok) {
        self.ops.shrinkRetainingCapacity(saved_ops);
        self.binds.shrinkRetainingCapacity(saved_binds);
        self.next_local = saved_loc;
        self.exact_generated = false;
        try self.compile_bool_expr(tm);
        try self.emit(.guard_bail_if_false);
        return;
    }
    try self.emit(.dup);
    try self.emit_push_cmp(0, .gt);
    try self.emit(.guard_bail_if_false);
    if (mult_slot.*) |ms| {
        try self.emit(.{ .load_local = ms });
        try self.emit(.int_mul);
        try self.emit(.{ .store_local = ms });
    } else {
        if (self.next_local >= 15) return error.Bail;
        const ms = self.next_local;
        self.next_local += 1;
        mult_slot.* = ms;
        try self.emit(.{ .store_local = ms });
    }
    assert(mult_slot.* != null);
}

pub fn compile_witness_count(self: *ExtCompiler, root: Term) Err!bool {
    assert(root.node < self.ctx.node_count());
    var work: WitnessWork = .empty;
    defer work.deinit(self.ctx.gpa);
    try work.append(self.ctx.gpa, .{ .eval = root });
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        switch (task) {
            .eval => |tm| try self.step_witness_eval(&work, tm),
            .and_step => |as| try self.step_witness_and(&work, as),
            .and_after => |as| try self.after_witness_and(&work, as),
            .add_op => try self.emit(.int_add),
            .quant_step => |qs| try self.step_witness_quant(&work, qs),
            .quant_after => |qs| try self.step_witness_after(&work, qs),
            .let_pop => |lp| {
                self.binds.shrinkRetainingCapacity(lp.bind_len);
                self.next_local = lp.next_loc;
            },
            .if_else => |ws| {
                ws.end_jump = try self.emit_jump(.{ .jump = 0 });
                self.patch_jump(ws.else_jump);
                try work.append(self.ctx.gpa, .{ .if_end = ws });
                try work.append(self.ctx.gpa, .{ .eval = ws.else_term });
            },
            .if_end => |ws| self.patch_jump(ws.end_jump),
            .imp_end => |j_false| {
                try self.emit_else_push(j_false, 1);
            },
        }
    }
    assert(steps > 0);
    return true;
}

pub fn step_witness_eval(
    self: *ExtCompiler,
    work: *WitnessWork,
    raw: Term,
) Err!void {
    assert(raw.node < self.ctx.node_count());
    const t = try self.ctx.expand(raw);
    if (!try self.has_positive_exists(t)) {
        try self.compile_bool_expr(t);
        return;
    }
    const n = self.ctx.expr(t);
    if (n == .let_bind) {
        return self.start_witness_let(work, t, n.let_bind.sym, n.let_bind.val, n.let_bind.body);
    }
    if (n == .if_expr) {
        return self.start_witness_if(
            work,
            t,
            n.if_expr.cond,
            n.if_expr.then_br,
            n.if_expr.else_br,
        );
    }
    if (n == .op and n.op.kind == .and_) {
        assert(n.op.args.len > 0);
        const as = try self.ctx.gpa.create(WAndState);
        as.* = .{ .term = t, .args = n.op.args };
        try work.append(self.ctx.gpa, .{ .and_step = as });
        return;
    }
    if (n == .op and n.op.kind == .or_) {
        assert(n.op.args.len > 0);
        var i = n.op.args.len;
        while (i > 0) {
            i -= 1;
            if (i > 0) try work.append(self.ctx.gpa, .add_op);
            try work.append(self.ctx.gpa, .{ .eval = t.with(n.op.args[i]) });
        }
        return;
    }
    if (n == .op and n.op.kind == .imp) {
        if (n.op.args.len != 2) return error.Bail;
        try self.compile_bool_expr(t.with(n.op.args[0]));
        const j_false = try self.emit_jump(.{ .jump_if_false = 0 });
        try work.append(self.ctx.gpa, .{ .imp_end = j_false });
        try work.append(self.ctx.gpa, .{ .eval = t.with(n.op.args[1]) });
        return;
    }
    if (n == .quant and !n.quant.is_forall) {
        return self.start_witness_quant(work, t, n.quant.is_forall, n.quant.bound, n.quant.body);
    }
    return error.Bail;
}

pub fn step_witness_and(
    self: *ExtCompiler,
    work: *WitnessWork,
    as: *WAndState,
) Err!void {
    assert(as.idx <= as.args.len);
    assert(as.args.len > 0);
    if (as.idx == as.args.len) {
        self.patch_all(as.zero_jumps.items);
        return;
    }
    const i = as.idx;
    as.idx += 1;
    try work.append(self.ctx.gpa, .{ .and_after = as });
    try work.append(self.ctx.gpa, .{ .eval = as.term.with(as.args[i]) });
}

pub fn after_witness_and(
    self: *ExtCompiler,
    work: *WitnessWork,
    as: *WAndState,
) Err!void {
    assert(as.idx > 0);
    assert(as.idx <= as.args.len);
    assert(self.tape_start <= self.ops.items.len);
    if (as.idx > 1) try self.emit(.int_mul);
    if (as.idx < as.args.len) {
        try self.emit(.dup);
        try self.emit(.{ .push = 0 });
        try self.emit(.eq);
        try as.zero_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
    }
    try work.append(self.ctx.gpa, .{ .and_step = as });
}

pub fn start_witness_if(
    self: *ExtCompiler,
    work: *WitnessWork,
    t: Term,
    cond: ExprId,
    then_br: ExprId,
    else_br: ExprId,
) Err!void {
    assert(cond < self.ctx.node_count());
    assert(then_br < self.ctx.node_count());
    try self.compile_bool_expr(t.with(cond));
    const j_else = try self.emit_jump(.{ .jump_if_false = 0 });
    const ws = try self.ctx.gpa.create(WIfState);
    ws.* = .{ .else_term = t.with(else_br), .else_jump = j_else };
    try work.append(self.ctx.gpa, .{ .if_else = ws });
    try work.append(self.ctx.gpa, .{ .eval = t.with(then_br) });
}

pub fn start_witness_let(
    self: *ExtCompiler,
    work: *WitnessWork,
    t: Term,
    sym: core_ir.SymId,
    val: ExprId,
    body: ExprId,
) Err!void {
    assert(body < self.ctx.node_count());
    const save_binds = self.binds.items.len;
    const save_loc = self.next_local;
    try work.append(self.ctx.gpa, .{ .let_pop = .{
        .bind_len = save_binds,
        .next_loc = save_loc,
    } });
    const let_env = try self.ctx.emit_cell(t.env, sym, .thunk, val, t.env);
    if (try self.bind_let_val(sym, val, t.env)) |dt| {
        if (self.next_local >= 15) return error.Bail;
        const slot = self.next_local;
        self.next_local += 1;
        const vk = try self.compile_expr(dt, null);
        try self.emit(.{ .store_local = slot });
        try self.binds.append(self.ctx.gpa, .{
            .sym = sym,
            .name = self.ctx.sym_name(sym),
            .kind = .{ .local_val = .{ .slot = slot, .vk = vk } },
        });
    }
    try work.append(self.ctx.gpa, .{ .eval = .{ .node = body, .env = let_env } });
    assert(self.next_local >= save_loc);
}

fn validate_eager_bound(self: *ExtCompiler, outer: Term, b: CoreBound) Err!void {
    assert(outer.env < self.ctx.cell_count());
    assert(b.sym < self.ctx.model.ir.syms.len);
    if (b.set_node == none) return error.Bail;
    const st = outer.with(b.set_node);
    if (try self.resolve_bit_set(st)) |bitems| {
        if (self.prime_depth > 0) return error.Bail;
        for (bitems) |bi| if (bi.source != .current) return error.Bail;
        return;
    }
    const sv = (try self.ctx.eval_const(st)) orelse return error.Bail;
    _ = try self.ctx.enumerate_set(sv, max_items);
}

pub fn start_witness_quant(
    self: *ExtCompiler,
    work: *WitnessWork,
    t: Term,
    is_forall: bool,
    b0: CoreBound,
    body_in: ExprId,
) Err!void {
    const fl = try self.flatten_bounds(t, is_forall, b0, body_in, 8);
    assert(fl.bounds.len > 0);
    for (fl.bounds[1..]) |b| try validate_eager_bound(self, t, b);
    try self.push_witness_quant_bounds(work, t, t, is_forall, fl.bounds, fl.body);
    assert(work.items.len > 0);
}

pub fn push_witness_quant_bounds(
    self: *ExtCompiler,
    work: *WitnessWork,
    t: Term,
    outer: Term,
    is_forall: bool,
    bounds: []const CoreBound,
    body_node: ExprId,
) Err!void {
    assert(bounds.len > 0);
    assert(body_node < self.ctx.node_count());
    const b0 = bounds[0];
    if (b0.set_node == none) return error.Bail;
    var items: []const Id = &.{};
    var bit_items: ?[]const BitItem = null;
    var dyn_filter: ?WQuantFilter = null;
    if (try self.resolve_bit_set(outer.with(b0.set_node))) |bitems| {
        if (self.prime_depth > 0) return error.Bail;
        for (bitems) |bi| if (bi.source != .current) return error.Bail;
        items = try self.bit_item_vals(bitems);
        bit_items = bitems;
    } else if (try self.ctx.eval_const(outer.with(b0.set_node))) |sv| {
        items = try self.ctx.enumerate_set(sv, max_items);
    } else {
        const set_t = try self.ctx.expand(outer.with(b0.set_node));
        const sn = self.ctx.expr(set_t);
        if (sn != .set_filter) return error.Bail;
        const sf = sn.set_filter;
        if (sf.bound.set_node == none) return error.Bail;
        if (try self.resolve_bit_set(set_t.with(sf.bound.set_node))) |bitems| {
            if (self.prime_depth > 0) return error.Bail;
            for (bitems) |bi| if (bi.source != .current) return error.Bail;
            items = try self.bit_item_vals(bitems);
            bit_items = bitems;
        } else if (try self.ctx.eval_const(set_t.with(sf.bound.set_node))) |sv| {
            items = try self.ctx.enumerate_set(sv, max_items);
        } else return error.Bail;
        dyn_filter = .{ .term = set_t, .bound = sf.bound, .pred = sf.pred };
    }
    try self.emit(.{ .push = @intFromBool(is_forall) });
    const qs = try self.ctx.gpa.create(WQuantState);
    qs.* = .{
        .is_forall = is_forall,
        .bounds = bounds,
        .body = t.with(body_node),
        .outer = outer,
        .items = items,
        .bit_items = bit_items,
        .dyn_filter = dyn_filter,
    };
    try work.append(self.ctx.gpa, .{ .quant_step = qs });
}

pub fn bit_item_vals(self: *ExtCompiler, bitems: []const BitItem) Err![]const Id {
    assert(bitems.len <= max_subset_elems);
    const iv = try self.ctx.gpa.alloc(Id, bitems.len);
    for (bitems, iv) |bi, *dv| dv.* = bi.val;
    assert(iv.len == bitems.len);
    return iv;
}

pub fn step_witness_quant(
    self: *ExtCompiler,
    work: *WitnessWork,
    qs: *WQuantState,
) Err!void {
    assert(qs.idx <= qs.items.len);
    while (qs.idx < qs.items.len) {
        const i = qs.idx;
        qs.idx += 1;
        if (qs.dyn_filter) |df| {
            const ft = try self.ctx.bind_bound(df.term, df.bound, qs.items[i]);
            if (try self.eval_static_filter(ft.with(df.pred))) |keep| {
                if (!keep) continue;
            }
        }
        const bt = try self.ctx.bind_bound(qs.body, qs.bounds[0], qs.items[i]);
        if (qs.bounds.len == 1 and qs.dyn_filter == null and
            !try self.has_positive_exists(bt))
        {
            if (try self.try_fast_witness_item(qs, i, bt)) continue;
        }
        if (qs.bit_items) |bis| {
            try self.emit(self.read_bit_item_op(bis[i]));
            qs.skip_jump1 = try self.emit_jump(.{ .jump_if_false = 0 });
        }
        if (qs.dyn_filter) |df| {
            const ft = try self.ctx.bind_bound(df.term, df.bound, qs.items[i]);
            try self.compile_bool_expr(ft.with(df.pred));
            qs.skip_jump2 = try self.emit_jump(.{ .jump_if_false = 0 });
        }
        try work.append(self.ctx.gpa, .{ .quant_after = qs });
        if (qs.bounds.len > 1) {
            try self.push_witness_quant_bounds(
                work,
                bt,
                qs.outer,
                qs.is_forall,
                qs.bounds[1..],
                qs.body.node,
            );
        } else {
            try work.append(self.ctx.gpa, .{ .eval = bt });
        }
        assert(qs.idx <= qs.items.len);
        return;
    }
    if (qs.is_forall and qs.zero_jumps.items.len > 0) {
        const end_j = try self.emit_jump(.{ .jump = 0 });
        self.patch_all(qs.zero_jumps.items);
        try self.emit(.drop);
        try self.emit(.{ .push = 0 });
        self.patch_jump(end_j);
    }
    assert(qs.idx == qs.items.len);
}

pub fn try_fast_witness_item(self: *ExtCompiler, qs: *WQuantState, i: usize, bt: Term) Err!bool {
    assert(i < qs.items.len);
    assert(qs.bounds.len == 1);
    const st = (try self.eval_static_filter(bt)) orelse return false;
    if (qs.is_forall) {
        if (st) return true;
        if (qs.bit_items) |bis| {
            try self.emit(self.read_bit_item_op(bis[i]));
            try qs.zero_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
            return true;
        }
        try qs.zero_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
        qs.idx = qs.items.len;
        return true;
    }
    if (!st) return true;
    if (qs.bit_items) |bis| {
        try self.emit(self.read_bit_item_op(bis[i]));
        try self.emit(.int_add);
        return true;
    }
    try self.emit(.{ .push = 1 });
    try self.emit(.int_add);
    return true;
}

pub fn step_witness_after(
    self: *ExtCompiler,
    work: *WitnessWork,
    qs: *WQuantState,
) Err!void {
    assert(qs.idx > 0);
    assert(qs.idx <= qs.items.len);
    assert(self.tape_start <= self.ops.items.len);
    if (qs.is_forall) {
        try self.emit(.int_mul);
    } else {
        try self.emit(.int_add);
    }
    if (qs.skip_jump2) |sj| {
        self.patch_jump(sj);
        qs.skip_jump2 = null;
    }
    if (qs.skip_jump1) |sj| {
        self.patch_jump(sj);
        qs.skip_jump1 = null;
    }
    if (qs.is_forall) {
        try self.emit(.dup);
        try self.emit(.{ .push = 0 });
        try self.emit(.eq);
        try qs.zero_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
    }
    try work.append(self.ctx.gpa, .{ .quant_step = qs });
}
