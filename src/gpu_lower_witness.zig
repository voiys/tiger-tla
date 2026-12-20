//! Witness counting and weighted guards for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const WitnessWork = std.ArrayList(WitnessTask);
const ast = @import("ast.zig");
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const max_subset_elems = lower.max_subset_elems;
const lower_types = @import("gpu_lower_types.zig");
const BitItem = lower_types.BitItem;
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
const Id = value.ValueId;

pub fn assigned_vars_mask(self: *ExtCompiler, tm: Term) Err!u64 {
    assert(tm.node < self.ctx.store.nodes.items.len);
    const n = self.ctx.expr(tm);
    if (n != .op) return 0;
    if (n.op.kind == .unchanged) {
        const xs = self.ctx.args(n.op.args);
        if (xs.len != 1) return 0;
        const u = try self.ctx.expand(tm.with(xs[0]));
        const un = self.ctx.expr(u);
        var mask: u64 = 0;
        if (un == .op and un.op.kind == .tuple) {
            for (self.ctx.args(un.op.args)) |a| {
                const el = try self.ctx.expand(u.with(a));
                if (self.ctx.variable_of(el)) |vi| mask |= @as(u64, 1) << @intCast(vi);
            }
            return mask;
        }
        if (self.ctx.variable_of(u)) |vi| return @as(u64, 1) << @intCast(vi);
        return 0;
    }
    if (n.op.kind == .eq) {
        const xs = self.ctx.args(n.op.args);
        if (xs.len == 2) {
            const l = try self.ctx.expand(tm.with(xs[0]));
            const ln = self.ctx.expr(l);
            if (ln == .op and ln.op.kind == .prime) {
                const px = self.ctx.args(ln.op.args);
                if (px.len == 1) {
                    const vn = try self.ctx.expand(l.with(px[0]));
                    if (self.ctx.variable_of(vn)) |vi| return @as(u64, 1) << @intCast(vi);
                }
            }
        }
    }
    assert(self.vars.len <= 64);
    return 0;
}

pub fn has_positive_exists(self: *ExtCompiler, root: Term) Err!bool {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(root.env < self.ctx.env.cells.items.len);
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
    assert(tm.node < self.ctx.store.nodes.items.len);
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
    assert(root.node < self.ctx.store.nodes.items.len);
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
    assert(raw.node < self.ctx.store.nodes.items.len);
    const t = try self.ctx.expand(raw);
    if (!try self.has_positive_exists(t)) {
        try self.compile_bool_expr(t);
        return;
    }
    const n = self.ctx.expr(t);
    if (n == .label) {
        try work.append(self.ctx.gpa, .{ .eval = t.with(n.label.body) });
        return;
    }
    if (n == .let_in) return self.start_witness_let(work, t, n.let_in);
    if (n == .if_expr) return self.start_witness_if(work, t, n.if_expr);
    if (n == .op and (n.op.kind == .and_op or n.op.kind == .conj_list)) {
        const xs = self.ctx.args(n.op.args);
        assert(xs.len > 0);
        const as = try self.ctx.gpa.create(WAndState);
        as.* = .{ .term = t, .args = xs };
        try work.append(self.ctx.gpa, .{ .and_step = as });
        return;
    }
    if (n == .op and (n.op.kind == .or_op or n.op.kind == .disj_list)) {
        const xs = self.ctx.args(n.op.args);
        assert(xs.len > 0);
        var i = xs.len;
        while (i > 0) {
            i -= 1;
            if (i > 0) try work.append(self.ctx.gpa, .add_op);
            try work.append(self.ctx.gpa, .{ .eval = t.with(xs[i]) });
        }
        return;
    }
    if (n == .op and n.op.kind == .imp) {
        const xs = self.ctx.args(n.op.args);
        if (xs.len != 2) return error.Bail;
        try self.compile_bool_expr(t.with(xs[0]));
        const j_false = try self.emit_jump(.{ .jump_if_false = 0 });
        try work.append(self.ctx.gpa, .{ .imp_end = j_false });
        try work.append(self.ctx.gpa, .{ .eval = t.with(xs[1]) });
        return;
    }
    if (n == .quant and !n.quant.is_forall) return self.start_witness_quant(work, t, n.quant);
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
    ie: @FieldType(ast.Expr, "if_expr"),
) Err!void {
    assert(ie.cond < self.ctx.store.nodes.items.len);
    assert(ie.then_br < self.ctx.store.nodes.items.len);
    try self.compile_bool_expr(t.with(ie.cond));
    const j_else = try self.emit_jump(.{ .jump_if_false = 0 });
    const ws = try self.ctx.gpa.create(WIfState);
    ws.* = .{ .else_term = t.with(ie.else_br), .else_jump = j_else };
    try work.append(self.ctx.gpa, .{ .if_else = ws });
    try work.append(self.ctx.gpa, .{ .eval = t.with(ie.then_br) });
}

pub fn start_witness_let(
    self: *ExtCompiler,
    work: *WitnessWork,
    t: Term,
    li: @FieldType(ast.Expr, "let_in"),
) Err!void {
    assert(li.body < self.ctx.store.nodes.items.len);
    const save_binds = self.binds.items.len;
    const save_loc = self.next_local;
    try work.append(self.ctx.gpa, .{ .let_pop = .{
        .bind_len = save_binds,
        .next_loc = save_loc,
    } });
    const let_env = try self.ctx.let_scope(t.env, li);
    const defs = self.ctx.defs(li.defs);
    for (defs) |did| {
        const dt = (try self.bind_let_def(did, let_env)) orelse continue;
        const d = self.ctx.store.defs.items[did];
        if (self.next_local >= 15) return error.Bail;
        const slot = self.next_local;
        self.next_local += 1;
        const vk = try self.compile_expr(dt, null);
        try self.emit(.{ .store_local = slot });
        try self.binds.append(self.ctx.gpa, .{
            .name = d.name,
            .kind = .{ .local_val = .{ .slot = slot, .vk = vk } },
        });
    }
    try work.append(self.ctx.gpa, .{ .eval = .{ .node = li.body, .env = let_env } });
    assert(self.next_local >= save_loc);
}

fn validate_eager_bound(self: *ExtCompiler, outer: Term, b: ast.Bound) Err!void {
    assert(outer.env < self.ctx.env.cells.items.len);
    assert(b.names.len > 0);
    if (b.set_node == ast.invalid_id) return error.Bail;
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
    q: @FieldType(ast.Expr, "quant"),
) Err!void {
    const raw_bounds = self.ctx.bounds(q.bounds);
    const bounds = try self.flatten_bounds(raw_bounds, 8);
    assert(bounds.len > 0);
    for (bounds[1..]) |b| try validate_eager_bound(self, t, b);
    try self.push_witness_quant_bounds(work, t, t, q.is_forall, bounds, q.body);
    assert(work.items.len > 0);
}

pub fn push_witness_quant_bounds(
    self: *ExtCompiler,
    work: *WitnessWork,
    t: Term,
    outer: Term,
    is_forall: bool,
    bounds: []const ast.Bound,
    body_node: ast.NodeId,
) Err!void {
    assert(bounds.len > 0);
    assert(body_node < self.ctx.store.nodes.items.len);
    const b0 = bounds[0];
    if (b0.set_node == ast.invalid_id) return error.Bail;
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
        if (sf.bound.set_node == ast.invalid_id) return error.Bail;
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
