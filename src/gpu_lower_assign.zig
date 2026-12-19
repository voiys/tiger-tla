//! Assignment lowering (places, functions, records, EXCEPT roots) for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const AssignWork = std.ArrayList(AssignTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const AssignCaseState = lower_types.AssignCaseState;
const AssignTask = lower_types.AssignTask;
const DomId = lower_types.DomId;
const DomKind = lower_types.DomKind;
const DomNode = lower_types.DomNode;
const Err = lower_types.Err;
const Place = lower_types.Place;
const Term = lower_types.Term;
const max_work = lower_types.max_work;
const value = @import("value.zig");
const Id = value.ValueId;

pub fn is_assignment_term(self: *ExtCompiler, tm: Term) Err!bool {
    assert(tm.node < self.ctx.store.nodes.items.len);
    const n = self.ctx.expr(tm);
    if (n != .op) return false;
    if (n.op.kind == .unchanged) return true;
    if (n.op.kind == .eq) {
        const xs = self.ctx.args(n.op.args);
        if (xs.len == 2) {
            const l = try self.ctx.expand(tm.with(xs[0]));
            const ln = self.ctx.expr(l);
            return ln == .op and ln.op.kind == .prime;
        }
    }
    assert(tm.env < self.ctx.env.cells.items.len);
    return false;
}

pub fn compile_assignment(self: *ExtCompiler, tm: Term) Err!void {
    const n = self.ctx.expr(tm);
    assert(n == .op);
    const xs = self.ctx.args(n.op.args);
    if (n.op.kind == .unchanged) {
        try self.compile_unchanged_assign(tm.with(xs[0]));
        return;
    }
    assert(n.op.kind == .eq);
    assert(xs.len == 2);
    const lhs = try self.ctx.expand(tm.with(xs[0]));
    const ln = self.ctx.expr(lhs);
    assert(ln == .op);
    assert(ln.op.kind == .prime);
    const pxs = self.ctx.args(ln.op.args);
    const v_term = try self.ctx.expand(lhs.with(pxs[0]));
    const vi = self.ctx.variable_of(v_term) orelse return error.Bail;
    const pl: Place = .{
        .dom = self.vars[vi].dom,
        .off = self.vars[vi].offset,
        .source = .next,
        .var_idx = @intCast(vi),
    };
    try self.assign_place(pl, tm.with(xs[1]), false);
}

pub fn compile_unchanged_assign(self: *ExtCompiler, root: Term) Err!void {
    assert(root.node < self.ctx.store.nodes.items.len);
    const t = try self.ctx.expand(root);
    const n = self.ctx.expr(t);
    if (n == .op and n.op.kind == .tuple) {
        for (self.ctx.args(n.op.args)) |a| {
            const elem = try self.ctx.expand(t.with(a));
            const vi = self.ctx.variable_of(elem) orelse return error.Bail;
            try self.emit(.{ .unchanged = self.var_mask(vi) });
        }
        return;
    }
    const vi = self.ctx.variable_of(t) orelse return error.Bail;
    try self.emit(.{ .unchanged = self.var_mask(vi) });
    assert(vi < self.vars.len);
}

/// Compiles `place := rhs` iteratively (EXCEPT, functions, records, sequences, bitsets).
pub fn assign_place(self: *ExtCompiler, root_pl: Place, root_rhs: Term, root_patch: bool) Err!void {
    assert(root_pl.dom < self.pool.nodes.items.len);
    var work: AssignWork = .empty;
    defer work.deinit(self.ctx.gpa);
    try self.push_assign(&work, root_pl, root_rhs, root_patch);
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        try self.step_assign_task(&work, task);
    }
    assert(steps > 0);
}

pub fn finish_assign_arm(
    self: *ExtCompiler,
    end_jumps: *std.ArrayList(u32),
    skip_jump: *?u32,
) Err!void {
    try end_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
    if (skip_jump.*) |sj| {
        self.patch_jump(sj);
        skip_jump.* = null;
    }
}

pub fn step_assign_task(
    self: *ExtCompiler,
    work: *AssignWork,
    task: AssignTask,
) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    assert(self.next_local <= 15);
    switch (task) {
        .assign => |a| {
            const prev_at = self.at_place;
            self.at_place = a.at_pl;
            defer self.at_place = prev_at;
            try self.assign_place_one(work, a.pl, a.rhs, a.patch);
        },
        .patch => |at| self.patch_jump(at),
        .if_after_then => |it| {
            const jend = try self.emit_jump(.{ .jump = 0 });
            self.patch_jump(it.j_false);
            try work.append(self.ctx.gpa, .{ .patch = jend });
            try self.push_assign_at(work, it.pl, it.no, it.patch, it.at_pl);
        },
        .case_step => |cs| try self.step_assign_case(work, cs),
        .case_after_body => |cs| {
            try self.finish_assign_arm(&cs.end_jumps, &cs.skip_jump);
            try work.append(self.ctx.gpa, .{ .case_step = cs });
        },
        .except_upd => |eu| try self.run_except_update(work, eu.pl, eu.rhs, eu.upd),
        .dyn_except_step => |de| try self.step_dyn_except(work, de),
        .dyn_except_after => |de| {
            try self.finish_assign_arm(&de.end_jumps, &de.skip_jump);
            try work.append(self.ctx.gpa, .{ .dyn_except_step = de });
        },
    }
}

pub fn assign_place_one(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs_raw: Term,
    patch: bool,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    const rhs = try self.ctx.expand(rhs_raw);
    const n = self.ctx.expr(rhs);
    const dnode = self.pool.nodes.items[pl.dom];

    if (try self.try_assign_place_alias(pl, rhs, dnode, patch)) return;
    if (n == .let_in) {
        const le = try self.ctx.let_scope(rhs.env, n.let_in);
        try self.push_assign(work, pl, .{ .node = n.let_in.body, .env = le }, patch);
        return;
    }
    if (n == .if_expr) return self.assign_if_one(work, pl, rhs, n.if_expr, patch);
    if (n == .case_expr) return self.assign_case_one(work, pl, rhs, n.case_expr, patch);
    if ((n == .except and dnode.kind != .sequence) or
        (n == .fcn_def and dnode.kind == .function) or
        (n == .record and dnode.kind == .record) or
        (n == .op and n.op.kind == .tuple and dnode.kind == .function))
    {
        return self.assign_composite_one(work, pl, rhs, n, dnode, patch);
    }
    if (dnode.kind == .sequence) {
        const saved = self.ops.items.len;
        self.assign_sequence(pl, rhs, patch) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => {
                self.ops.shrinkRetainingCapacity(saved);
                return self.emit_host_write_place(pl, rhs, patch);
            },
        };
        return;
    }
    if (dnode.kind == .subset and dnode.kind.subset.len > 64) {
        const saved = self.ops.items.len;
        self.assign_wide_subset(pl, dnode.kind.subset, rhs, patch) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => {
                self.ops.shrinkRetainingCapacity(saved);
                return self.emit_host_write_place(pl, rhs, patch);
            },
        };
        return;
    }
    const field = self.pool.scalar_field(pl.dom, pl.off, null) orelse
        return self.emit_host_write_place(pl, rhs, patch);
    const vk = try self.val_kind_of_dom(pl.dom);
    const got = try self.compile_expr(rhs, vk);
    try self.emit_coerce_kind(got, vk);
    try self.emit_write_field(field, patch);
    assert(field.width <= 64);
}

pub fn assign_if_one(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs: Term,
    ie: @FieldType(ast.Expr, "if_expr"),
    patch: bool,
) Err!void {
    assert(ie.cond < self.ctx.store.nodes.items.len);
    assert(pl.dom < self.pool.nodes.items.len);
    if (try self.eval_static_filter(rhs.with(ie.cond))) |cv| {
        const chosen = if (cv) ie.then_br else ie.else_br;
        try self.push_assign(work, pl, rhs.with(chosen), patch);
        return;
    }
    try self.compile_bool_expr(rhs.with(ie.cond));
    const jf = try self.emit_jump(.{ .jump_if_false = 0 });
    try work.append(self.ctx.gpa, .{ .if_after_then = .{
        .pl = pl,
        .no = rhs.with(ie.else_br),
        .patch = patch,
        .at_pl = self.at_place,
        .j_false = jf,
    } });
    try self.push_assign(work, pl, rhs.with(ie.then_br), patch);
}

pub fn assign_case_one(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs: Term,
    ce: @FieldType(ast.Expr, "case_expr"),
    patch: bool,
) Err!void {
    const arms = self.ctx.arms(ce.arms);
    assert(arms.len > 0);
    assert(pl.dom < self.pool.nodes.items.len);
    const cs = try self.ctx.gpa.create(AssignCaseState);
    cs.* = .{
        .pl = pl,
        .rhs = rhs,
        .arms = arms,
        .other = ce.other,
        .patch = patch,
        .at_pl = self.at_place,
    };
    try work.append(self.ctx.gpa, .{ .case_step = cs });
}

pub fn step_assign_case(
    self: *ExtCompiler,
    work: *AssignWork,
    cs: *AssignCaseState,
) Err!void {
    assert(cs.idx <= cs.arms.len);
    while (cs.idx < cs.arms.len) {
        const arm = cs.arms[cs.idx];
        cs.idx += 1;
        const prev_at = self.at_place;
        self.at_place = cs.at_pl;
        defer self.at_place = prev_at;
        if (try self.eval_static_filter(cs.rhs.with(arm.guard))) |cv| {
            if (!cv) continue;
            for (cs.end_jumps.items) |ej| try work.append(self.ctx.gpa, .{ .patch = ej });
            try self.push_assign_at(work, cs.pl, cs.rhs.with(arm.body), cs.patch, cs.at_pl);
            return;
        }
        try self.compile_bool_expr(cs.rhs.with(arm.guard));
        cs.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
        try work.append(self.ctx.gpa, .{ .case_after_body = cs });
        try self.push_assign_at(work, cs.pl, cs.rhs.with(arm.body), cs.patch, cs.at_pl);
        return;
    }
    if (cs.other != none) {
        for (cs.end_jumps.items) |ej| try work.append(self.ctx.gpa, .{ .patch = ej });
        try self.push_assign_at(work, cs.pl, cs.rhs.with(cs.other), cs.patch, cs.at_pl);
        return;
    }
    try self.emit(.bail);
    self.patch_all(cs.end_jumps.items);
    assert(cs.idx == cs.arms.len);
}

pub fn slices_val_equal(self: *ExtCompiler, a: []const Id, b: []const Id) Err!bool {
    assert(self.pool.nodes.items.len > 0);
    if (a.len != b.len) return false;
    for (a, b) |va, vb| {
        const eq = try self.ctx.same(va, vb);
        if (!eq) return false;
    }
    assert(a.len == b.len);
    return true;
}

/// True iff `a` and `b` have bit-for-bit identical domain encodings (iterative, bounded).
pub fn dom_exact_equal(self: *ExtCompiler, a: DomId, b: DomId) Err!bool {
    assert(a < self.pool.nodes.items.len);
    assert(b < self.pool.nodes.items.len);
    if (a == b) return true;
    const Pair = struct { a: DomId, b: DomId };
    var stack: [64]Pair = undefined;
    var sp: usize = 1;
    stack[0] = .{ .a = a, .b = b };
    var steps: u32 = 0;
    while (sp > 0) {
        steps += 1;
        if (steps > 256) return false;
        sp -= 1;
        const cur = stack[sp];
        if (cur.a == cur.b) continue;
        const na = self.pool.nodes.items[cur.a];
        const nb = self.pool.nodes.items[cur.b];
        if (na.bits != nb.bits or @as(std.meta.Tag(DomKind), na.kind) != nb.kind) return false;
        switch (na.kind) {
            .boolean => {},
            .integer => |ra| if (ra.lo != nb.kind.integer.lo or ra.hi != nb.kind.integer.hi) {
                return false;
            },
            .enumeration => |ea| if (!try self.slices_val_equal(ea, nb.kind.enumeration)) {
                return false;
            },
            .subset => |sa| if (!try self.slices_val_equal(sa, nb.kind.subset)) return false,
            .function => |fa| {
                const fb = nb.kind.function;
                if (fa.elem_bits != fb.elem_bits or
                    !try self.slices_val_equal(fa.keys, fb.keys))
                {
                    return false;
                }
                if (sp >= stack.len) return false;
                stack[sp] = .{ .a = fa.elem, .b = fb.elem };
                sp += 1;
            },
            .record => |fa| {
                const fb = nb.kind.record;
                if (fa.len != fb.len) return false;
                for (fa, fb) |xa, xb| {
                    if (xa.name != xb.name or xa.rel_off != xb.rel_off) return false;
                    if (sp >= stack.len) return false;
                    stack[sp] = .{ .a = xa.dom, .b = xb.dom };
                    sp += 1;
                }
            },
            .sequence => |sa| {
                const sb = nb.kind.sequence;
                if (sa.capacity != sb.capacity or sa.len_bits != sb.len_bits or
                    sa.elem_bits != sb.elem_bits) return false;
                if (sp >= stack.len) return false;
                stack[sp] = .{ .a = sa.elem, .b = sb.elem };
                sp += 1;
            },
        }
    }
    assert(steps > 0);
    return true;
}

pub fn try_assign_place_alias(
    self: *ExtCompiler,
    pl: Place,
    rhs: Term,
    dnode: DomNode,
    patch: bool,
) Err!bool {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(rhs.node < self.ctx.store.nodes.items.len);
    const rpl = (try self.resolve_place(rhs)) orelse return false;
    if (rpl.source == .current and rpl.dom == pl.dom and rpl.off == pl.off) {
        if (!patch) try self.emit(.{ .unchanged = self.dom_mask(pl.off, dnode.bits) });
        return true;
    }
    if ((dnode.kind == .function or dnode.kind == .record or dnode.kind == .subset) and
        try self.dom_exact_equal(rpl.dom, pl.dom))
    {
        try self.emit_copy_raw_place(rpl, pl, dnode.bits, patch);
        return true;
    }
    return false;
}

pub fn emit_copy_raw_place(
    self: *ExtCompiler,
    src: Place,
    dst: Place,
    total_bits: u16,
    patch: bool,
) Err!void {
    assert(src.dom < self.pool.nodes.items.len);
    assert(dst.dom < self.pool.nodes.items.len);
    var done: u16 = 0;
    while (done < total_bits) {
        const w: u8 = @intCast(@min(@as(u16, 64), total_bits - done));
        const max_c = ir.mask64(w);
        const rf: ir.Field = .{ .offset = src.off + done, .width = w, .max_code = max_c };
        const wf: ir.Field = .{ .offset = dst.off + done, .width = w, .max_code = max_c };
        try self.emit(.{ .read_field = .{ .field = rf, .source = src.source } });
        try self.emit_write_field(wf, patch);
        done += w;
    }
    assert(done == total_bits);
}

pub fn assign_tuple_to_fcn(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs: Term,
    xs: []const ast.NodeId,
    f: @FieldType(DomKind, "function"),
    patch: bool,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(rhs.node < self.ctx.store.nodes.items.len);
    if (xs.len != f.keys.len) return error.Bail;
    const p = &self.ctx.env.pool;
    for (f.keys, 0..) |k_id, ki| {
        if (p.tag(k_id) != .int_v or p.int_of(k_id) != @as(i64, @intCast(ki + 1))) {
            return error.Bail;
        }
    }
    var ki = xs.len;
    while (ki > 0) {
        ki -= 1;
        const sub: Place = .{
            .dom = f.elem,
            .off = pl.off + @as(u16, @intCast(ki)) * f.elem_bits,
            .source = .next,
        };
        try self.push_assign(work, sub, rhs.with(xs[ki]), patch);
    }
}

pub fn assign_composite_one(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs: Term,
    n: ast.Expr,
    dnode: DomNode,
    patch: bool,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(rhs.node < self.ctx.store.nodes.items.len);
    if (n == .except) {
        return self.assign_except_one(work, pl, rhs, n.except, dnode.bits, patch);
    }
    if (n == .op and n.op.kind == .tuple) {
        return self.assign_tuple_to_fcn(
            work,
            pl,
            rhs,
            self.ctx.args(n.op.args),
            dnode.kind.function,
            patch,
        );
    }
    if (n == .fcn_def) {
        return self.assign_fcn_def_one(work, pl, rhs, n.fcn_def, dnode.kind.function, patch);
    }
    const fns = self.ctx.field_nodes(n.record);
    if (fns.len != dnode.kind.record.len) return error.Bail;
    for (dnode.kind.record) |rf| {
        var found: ?ast.NodeId = null;
        for (fns) |fn_n| if (fn_n.name == rf.name) {
            found = fn_n.node;
            break;
        };
        const rhs_id = found orelse return error.Bail;
        try work.append(self.ctx.gpa, .{ .assign = .{
            .pl = .{ .dom = rf.dom, .off = pl.off + rf.rel_off, .source = .next },
            .rhs = rhs.with(rhs_id),
            .patch = patch,
            .at_pl = self.at_place,
        } });
    }
}

pub fn assign_fcn_def_one(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs: Term,
    fd: @FieldType(ast.Expr, "fcn_def"),
    f: @FieldType(DomKind, "function"),
    patch: bool,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(rhs.node < self.ctx.store.nodes.items.len);
    if (fd.rec_name != none) return error.Bail;
    const bs = self.ctx.bounds(fd.bounds);
    if (bs.len != 1 or bs[0].set_node == none) return error.Bail;
    if (!bs[0].is_tuple and bs[0].names.len != 1) return error.Bail;
    const dom_keys = (try self.resolve_const_set_elems(
        rhs.with(bs[0].set_node),
        max_items,
    )) orelse return error.Bail;
    if (dom_keys.len != f.keys.len) return error.Bail;
    for (f.keys) |k| if ((try self.ctx.find_val(dom_keys, k)) == null) return error.Bail;
    var ki = f.keys.len;
    while (ki > 0) {
        ki -= 1;
        const bt = try self.ctx.bind_bound(rhs, bs[0], f.keys[ki]);
        const sub: Place = .{
            .dom = f.elem,
            .off = pl.off + @as(u16, @intCast(ki)) * f.elem_bits,
            .source = .next,
        };
        try self.push_assign(work, sub, bt.with(fd.body), patch);
    }
}
