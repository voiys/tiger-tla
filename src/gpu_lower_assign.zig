//! Assignment lowering (places, functions, records, EXCEPT roots) for `ExtCompiler`.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const AssignWork = std.ArrayList(AssignTask);
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const AssignTask = lower_types.AssignTask;
const CoreExpr = lower_types.CoreExpr;
const DomId = lower_types.DomId;
const DomKind = lower_types.DomKind;
const DomNode = lower_types.DomNode;
const Err = lower_types.Err;
const Place = lower_types.Place;
const Term = lower_types.Term;
const max_work = lower_types.max_work;
const value = @import("value.zig");
const ExprId = core_ir.ExprId;
const Id = value.ValueId;

pub fn unchanged_tuple_eq_mask(self: *ExtCompiler, lhs: Term, rhs: Term) Err!?u64 {
    assert(self.vars.len <= 64);
    assert(lhs.node < self.ctx.node_count());
    const ln = self.ctx.expr(lhs);
    const rn = self.ctx.expr(rhs);
    if (ln != .op or ln.op.kind != .tuple or rn != .op or rn.op.kind != .tuple) return null;
    if (ln.op.args.len != rn.op.args.len) return null;
    var mask: u64 = 0;
    for (ln.op.args, rn.op.args) |la, ra| {
        const le = try self.ctx.expand_lhs(lhs.with(la));
        const re = try self.ctx.expand_lhs(rhs.with(ra));
        const lne = self.ctx.expr(le);
        const rne = self.ctx.expr(re);
        if (lne != .state_var or rne != .state_var) return null;
        if (!self.ctx.is_assignable_var(le) or !self.ctx.is_assignable_var(re)) return null;
        if (!lne.state_var.primed or rne.state_var.primed) return null;
        if (lne.state_var.idx != rne.state_var.idx) return null;
        mask |= @as(u64, 1) << @intCast(lne.state_var.idx);
    }
    return mask;
}

pub fn is_assignment_term(self: *ExtCompiler, tm: Term) Err!bool {
    assert(tm.node < self.ctx.node_count());
    const n = self.ctx.expr(tm);
    if (n != .op or n.op.kind != .eq or n.op.args.len != 2) return false;
    const l = try self.ctx.expand_lhs(tm.with(n.op.args[0]));
    const ln = self.ctx.expr(l);
    assert(tm.env < self.ctx.cell_count());
    if (ln == .state_var and ln.state_var.primed and self.ctx.is_assignable_var(l)) return true;
    const r = try self.ctx.expand_lhs(tm.with(n.op.args[1]));
    return (try unchanged_tuple_eq_mask(self, l, r)) != null;
}

pub fn compile_const_var_assign_masked(
    self: *ExtCompiler,
    vi: u32,
    val: Id,
    assigned_mask: *u64,
) Err!void {
    assert(vi < self.vars.len);
    assert(val != none);
    const pl: Place = .{
        .dom = self.vars[vi].dom,
        .off = self.vars[vi].offset,
        .source = .next,
        .var_idx = @intCast(vi),
    };
    const field = self.pool.scalar_field(pl.dom, pl.off, null) orelse return error.Bail;
    const vk = try self.val_kind_of_dom(pl.dom);
    const encoded = self.encode_const_for_kind(val, vk) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => {
            try self.emit(.bail);
            return;
        },
    };
    const bit = @as(u64, 1) << @intCast(vi);
    if ((assigned_mask.* & bit) != 0) {
        try self.emit(.{ .read_field = .{ .field = field, .source = .next } });
        try self.emit(.{ .push = encoded });
        try self.emit(.eq);
        try self.emit(.guard_bail_if_false);
        return;
    }
    try self.emit(.{ .push = encoded });
    try self.emit_write_field(field, false);
    assigned_mask.* |= bit;
}

pub fn compile_assignment(self: *ExtCompiler, tm: Term) Err!void {
    var assigned: u64 = 0;
    try compile_assignment_masked(self, tm, &assigned);
    assert(assigned != 0);
}

pub fn compile_assignment_masked(
    self: *ExtCompiler,
    tm: Term,
    assigned_mask: *u64,
) Err!void {
    const n = self.ctx.expr(tm);
    assert(n == .op);
    assert(n.op.kind == .eq);
    assert(n.op.args.len == 2);
    const lhs = try self.ctx.expand_lhs(tm.with(n.op.args[0]));
    const ln = self.ctx.expr(lhs);
    if (ln != .state_var or !self.ctx.is_assignable_var(lhs)) {
        const rhs = try self.ctx.expand_lhs(tm.with(n.op.args[1]));
        assert((try unchanged_tuple_eq_mask(self, lhs, rhs)) != null);
        return compile_unchanged_assign_masked(self, rhs, assigned_mask);
    }
    assert(ln.state_var.primed);
    const vi = ln.state_var.idx;
    assert(vi < self.vars.len);
    const bit = @as(u64, 1) << @intCast(vi);
    if ((assigned_mask.* & bit) != 0) {
        try self.compile_bool_expr(tm);
        try self.emit(.guard_bail_if_false);
        return;
    }
    const pl: Place = .{
        .dom = self.vars[vi].dom,
        .off = self.vars[vi].offset,
        .source = .next,
        .var_idx = @intCast(vi),
    };
    try self.assign_place(pl, tm.with(n.op.args[1]), false);
    assigned_mask.* |= bit;
}

pub fn compile_unchanged_assign(self: *ExtCompiler, root: Term) Err!void {
    var assigned: u64 = 0;
    try compile_unchanged_assign_masked(self, root, &assigned);
    assert(assigned != 0);
}

pub fn compile_unchanged_assign_masked(
    self: *ExtCompiler,
    root: Term,
    assigned_mask: *u64,
) Err!void {
    assert(root.node < self.ctx.node_count());
    assert(self.vars.len <= 64);
    const t = try self.ctx.expand_lhs(root);
    const n = self.ctx.expr(t);
    if (n == .op and n.op.kind == .tuple) {
        for (n.op.args) |a| {
            const elem = try self.ctx.expand_lhs(t.with(a));
            try compile_one_unchanged_elem(self, elem, assigned_mask);
        }
        return;
    }
    try compile_one_unchanged_elem(self, t, assigned_mask);
}

fn compile_one_unchanged_elem(
    self: *ExtCompiler,
    elem: Term,
    assigned_mask: *u64,
) Err!void {
    assert(elem.node < self.ctx.node_count());
    if (!self.ctx.is_assignable_var(elem)) return error.Bail;
    const vi = self.ctx.variable_of(elem) orelse return error.Bail;
    assert(vi < self.vars.len);
    const bit = @as(u64, 1) << @intCast(vi);
    if ((assigned_mask.* & bit) == 0) {
        try self.emit(.{ .unchanged = self.var_mask(vi) });
        assigned_mask.* |= bit;
        return;
    }
    const v = self.vars[vi];
    try self.emit_word_chunks_eq(v.offset, .next, v.offset, .current, v.width, false);
    try self.emit(.guard_bail_if_false);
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

pub fn step_assign_task(self: *ExtCompiler, work: *AssignWork, task: AssignTask) Err!void {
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
        .except_upd => |eu| try self.run_except_update(work, eu.pl, eu.rhs, eu.step),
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
    if (n == .let_bind) {
        const le = try self.ctx.emit_cell(rhs.env, n.let_bind.sym, .thunk, n.let_bind.val, rhs.env);
        try self.push_assign(work, pl, .{ .node = n.let_bind.body, .env = le }, patch);
        return;
    }
    if (n == .if_expr) {
        return self.assign_if_one(
            work,
            pl,
            rhs,
            n.if_expr.cond,
            n.if_expr.then_br,
            n.if_expr.else_br,
            patch,
        );
    }
    if (n == .trap) {
        try self.emit(.bail);
        return;
    }
    if ((n == .except_one and dnode.kind != .sequence) or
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
    cond: ExprId,
    then_br: ExprId,
    else_br: ExprId,
    patch: bool,
) Err!void {
    assert(cond < self.ctx.node_count());
    assert(pl.dom < self.pool.nodes.items.len);
    if (try self.eval_static_filter(rhs.with(cond))) |cv| {
        const chosen = if (cv) then_br else else_br;
        try self.push_assign(work, pl, rhs.with(chosen), patch);
        return;
    }
    try self.compile_bool_expr(rhs.with(cond));
    const jf = try self.emit_jump(.{ .jump_if_false = 0 });
    try work.append(self.ctx.gpa, .{ .if_after_then = .{
        .pl = pl,
        .no = rhs.with(else_br),
        .patch = patch,
        .at_pl = self.at_place,
        .j_false = jf,
    } });
    try self.push_assign(work, pl, rhs.with(then_br), patch);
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
    assert(rhs.node < self.ctx.node_count());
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
    xs: []const ExprId,
    f: @FieldType(DomKind, "function"),
    patch: bool,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(rhs.node < self.ctx.node_count());
    if (xs.len != f.keys.len) return error.Bail;
    const p = self.ctx.pool;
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
    n: CoreExpr,
    dnode: DomNode,
    patch: bool,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(rhs.node < self.ctx.node_count());
    if (n == .except_one) {
        return self.assign_except_one(work, pl, rhs, n.except_one, dnode.bits, patch);
    }
    if (n == .op and n.op.kind == .tuple) {
        return self.assign_tuple_to_fcn(work, pl, rhs, n.op.args, dnode.kind.function, patch);
    }
    if (n == .fcn_def) {
        return self.assign_fcn_def_one(work, pl, rhs, n.fcn_def, dnode.kind.function, patch);
    }
    if (n.record.len != dnode.kind.record.len) return error.Bail;
    for (dnode.kind.record) |rf| {
        var found: ?ExprId = null;
        for (n.record) |fn_n| if (fn_n.name == rf.name) {
            found = fn_n.expr;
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
    fd: core_ir.FcnDefInfo,
    f: @FieldType(DomKind, "function"),
    patch: bool,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(rhs.node < self.ctx.node_count());
    if (fd.rec_sym != none or fd.set_expr == none) return error.Bail;
    const dom_keys = (try self.resolve_const_set_elems(
        rhs.with(fd.set_expr),
        max_items,
    )) orelse return error.Bail;
    if (dom_keys.len != f.keys.len) return error.Bail;
    for (f.keys) |k| if ((try self.ctx.find_val(dom_keys, k)) == null) return error.Bail;
    var ki = f.keys.len;
    while (ki > 0) {
        ki -= 1;
        const bt = try self.ctx.bind_bound(
            rhs,
            .{ .sym = fd.sym, .set_node = fd.set_expr },
            f.keys[ki],
        );
        const sub: Place = .{
            .dom = f.elem,
            .off = pl.off + @as(u16, @intCast(ki)) * f.elem_bits,
            .source = .next,
        };
        try self.push_assign(work, sub, bt.with(fd.body), patch);
    }
}

test "gpu_lower_assign: repeated primed eq guards match, reject, and bail on missing var" {
    const testing = std.testing;
    const gpu_ir = @import("gpu_ir.zig");
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;
    // (1) Contradictory x'=e1 /\ x'=e2 with y unassigned rejects cleanly; matching x'=e1 /\ x'=e1
    // with y assigned emits exact successor; partial UNCHANGED <<x, y>> guards x and keeps y.
    const tla =
        \\---- MODULE RepeatedPrimeGuard ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x = 0 /\ x' = 1 /\ x' = 2)
        \\  \/ (x = 0 /\ x' = 1 /\ x' = 1 /\ y' = 1)
        \\  \/ (x = 1 /\ x' = 1 /\ UNCHANGED <<x, y>>)
        \\  \/ (x = 1 /\ x' = 0 /\ UNCHANGED <<x, y>>)
        \\TypeOK == x \in 0..2 /\ y \in 0..1
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded.deinit(gpa);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try lower.try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expectEqual(@as(u64, 2), res.distinct);
    try testing.expectEqual(@as(u64, 3), res.generated);

    // (2) Reachable arm where repeated x'=e1 /\ x'=e1 passes but y' is left unassigned must bail
    // so the general tier surfaces TLC's missing-variable error.
    const bad_tla =
        \\---- MODULE RepeatedPrimeMissingVar ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x' = 1 /\ x' = 1
        \\TypeOK == x \in 0..1 /\ y \in 0..1
        \\====
    ;
    var bad: gpu_ir.LoadedEnv = undefined;
    try bad.load_buffers(gpa, io, bad_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer bad.deinit(gpa);
    var bad_prog = try lower.try_lower_extended(gpa, &bad.env, .{}, &diag);
    defer bad_prog.deinit(gpa);
    const bad_res = try gpu_sim.run_sim(gpa, &bad_prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, bad_res.violation);
}
