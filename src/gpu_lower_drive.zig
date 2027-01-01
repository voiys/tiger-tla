//! Iterative expression driver and task runner for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(lower_types.ExprTask);
const ctx_mod = @import("gpu_lower_ctx.zig");
const max_expr_steps = ctx_mod.max_expr_steps;
const max_fold_univ = ctx_mod.max_fold_univ;
const gpu_ir = @import("gpu_ir.zig");
const GpuOp = gpu_ir.GpuOp;
const host_lower = @import("gpu_host_lower.zig");
const bitset_mod = @import("gpu_lower_bitset.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const branch_eval_hint = layout_mod.branch_eval_hint;
const union_int_range = layout_mod.union_int_range;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const lower_types = @import("gpu_lower_types.zig");
const max_work = lower_types.max_work;

pub fn compile_expr(
    self: *ExtCompiler,
    root: lower_types.Term,
    hint: ?lower_types.ValKind,
) lower_types.Err!lower_types.ValKind {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    assert(self.cur_eval == null);
    const got = try self.compile_expr_inner(root, hint);
    assert(self.ops.items.len >= self.tape_start);
    return got;
}

pub fn compile_bool_expr(self: *ExtCompiler, root: lower_types.Term) lower_types.Err!void {
    assert(root.node < self.ctx.node_count());
    const got = try self.compile_expr(root, .boolean);
    try self.emit_coerce_kind(got, .boolean);
    assert(self.ops.items.len >= self.tape_start);
}

pub fn compile_int_expr(self: *ExtCompiler, root: lower_types.Term) lower_types.Err!void {
    assert(root.node < self.ctx.node_count());
    const got = try self.compile_expr(root, any_int_kind);
    try self.emit_coerce_kind(got, any_int_kind);
    assert(self.ops.items.len >= self.tape_start);
}

/// Runs `root` on a fresh work stack under a root `ExprFrame`, so a `Bail` anywhere below
/// falls back to a host region for `root` exactly as the old synchronous catch did.
pub fn compile_expr_inner(
    self: *ExtCompiler,
    root: lower_types.Term,
    hint: ?lower_types.ValKind,
) lower_types.Err!lower_types.ValKind {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    const saved_ops = self.ops.items.len;
    const saved_binds = self.binds.items.len;
    const saved_local = self.next_local;
    const saved_prime = self.prime_depth;
    const saved_at = self.at_place;
    errdefer {
        self.ops.shrinkRetainingCapacity(saved_ops);
        self.binds.shrinkRetainingCapacity(saved_binds);
        self.next_local = saved_local;
        self.prime_depth = saved_prime;
        self.at_place = saved_at;
    }
    var work: ExprWork = .empty;
    defer work.deinit(self.ctx.gpa);
    try self.push_sub_expr(&work, root, hint);
    var last_kind: lower_types.ValKind = hint orelse .boolean;
    try self.drive_expr_work(&work, &last_kind);
    return last_kind;
}

/// The single expression driver. Bounds: `max_expr_steps` steps and `max_work` pending tasks,
/// past which it bails outright (no frame recovery); a task's `Bail` unwinds to the nearest
/// `ExprFrame`.
pub fn drive_expr_work(
    self: *ExtCompiler,
    work: *ExprWork,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(work.items.len > 0);
    assert(self.cur_eval == null);
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > max_expr_steps or work.items.len >= max_work) return error.Bail;
        self.run_expr_task(work, task, last_kind) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => try self.unwind_expr_bail(work, last_kind),
        };
    }
    assert(steps > 0);
}

pub fn unwind_expr_bail(
    self: *ExtCompiler,
    work: *ExprWork,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(self.cur_eval == null);
    assert(self.tape_start <= self.ops.items.len);
    while (work.pop()) |task| {
        if (task != .frame) continue;
        if (try self.recover_expr_frame(work, task.frame, last_kind)) return;
    }
    return error.Bail;
}

pub fn recover_expr_frame(
    self: *ExtCompiler,
    work: *ExprWork,
    fr: *const lower_types.ExprFrame,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(fr.work_len <= work.items.len);
    assert(fr.ops_len <= self.ops.items.len);
    work.shrinkRetainingCapacity(fr.work_len);
    self.ops.shrinkRetainingCapacity(fr.ops_len);
    self.binds.shrinkRetainingCapacity(fr.binds_len);
    self.next_local = fr.next_local;
    self.prime_depth = fr.prime_depth;
    self.at_place = fr.at_place;
    const hint = fr.hint orelse return false;
    if (fr.prime_depth != 0) return false;
    if (self.has_local_bind()) return false;
    var lk: lower_types.ValKind = hint;
    if (!try self.try_emit_host_scalar(fr.term, hint, &lk)) return false;
    last_kind.* = lk;
    return true;
}

pub fn snap_frame(
    self: *const ExtCompiler,
    work: *const ExprWork,
    term: lower_types.Term,
    hint: ?lower_types.ValKind,
) lower_types.ExprFrame {
    assert(term.node < self.ctx.node_count());
    assert(self.binds.items.len <= max_work);
    return .{
        .term = term,
        .hint = hint,
        .work_len = work.items.len,
        .ops_len = self.ops.items.len,
        .binds_len = self.binds.items.len,
        .next_local = self.next_local,
        .prime_depth = self.prime_depth,
        .at_place = self.at_place,
    };
}

/// Pushes `compile_expr(term, hint)` as tasks: an `ExprFrame` catch scope, then the eval.
pub fn push_sub_expr(
    self: *ExtCompiler,
    work: *ExprWork,
    term: lower_types.Term,
    hint: ?lower_types.ValKind,
) lower_types.Err!void {
    assert(term.node < self.ctx.node_count());
    assert(term.env < self.ctx.cell_count());
    const fr = try self.ctx.gpa.create(lower_types.ExprFrame);
    fr.* = self.snap_frame(work, term, hint);
    try work.append(self.ctx.gpa, .{ .frame = fr });
    try self.push_eval(work, term, hint);
}

pub fn new_prog(self: *ExtCompiler) lower_types.Err!lower_types.ExprProg {
    assert(self.tape_start <= self.ops.items.len);
    assert(self.prime_depth <= 8);
    const lbls = try self.ctx.gpa.create(lower_types.ExprLabels);
    lbls.* = .{};
    return .{ .gpa = self.ctx.gpa, .lbls = lbls };
}

/// Pushes `prog` so it runs in order. From inside `compile_node` this suspends the node: the
/// first push also lays down the node's own `ExprFrame` (its `eval_node_or_host` catch).
pub fn push_prog(
    self: *ExtCompiler,
    work: *ExprWork,
    prog: *const lower_types.ExprProg,
) lower_types.Err!void {
    assert(prog.tasks.items.len > 0);
    assert(self.tape_start <= self.ops.items.len);
    const frame_slot: usize = if (self.cur_eval) |ce| @intFromBool(!ce.pushed) else 0;
    if (work.items.len + prog.tasks.items.len + frame_slot >= max_work) return error.Bail;
    if (self.cur_eval) |*ce| {
        if (!ce.pushed) {
            const fr = try self.ctx.gpa.create(lower_types.ExprFrame);
            fr.* = ce.*;
            try work.append(self.ctx.gpa, .{ .frame = fr });
            ce.pushed = true;
        }
    }
    var i = prog.tasks.items.len;
    while (i > 0) {
        i -= 1;
        try work.append(self.ctx.gpa, prog.tasks.items[i]);
    }
}

pub fn val_kind_to_dom(
    self: *ExtCompiler,
    vk: lower_types.ValKind,
) lower_types.Err!lower_types.DomId {
    assert(self.pool.nodes.items.len < max_work);
    const did: lower_types.DomId = switch (vk) {
        .boolean => try self.pool.add(.boolean),
        .int => |r| try self.pool.add(.{ .integer = r }),
        .enum_vals => |xs| try self.pool.add(.{ .enumeration = xs }),
        .narrow_set => |xs| try self.pool.add(.{ .subset = xs }),
    };
    assert(did < self.pool.nodes.items.len);
    return did;
}

pub fn try_emit_host_scalar(
    self: *ExtCompiler,
    term: lower_types.Term,
    hint: lower_types.ValKind,
    last_kind: *lower_types.ValKind,
) lower_types.Err!bool {
    assert(term.node < self.ctx.node_count());
    if (self.has_local_bind() or self.prime_depth != 0) return false;
    if (try self.has_at_in_term(term)) return false;
    if (!self.host_region_budget_ok()) return false;
    const mark = self.pool.nodes.items.len;
    const tdom = self.val_kind_to_dom(hint) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    const rid = host_lower.register_region(
        self.ctx,
        self.vars,
        self.word_kind,
        &self.host_regions,
        .{ .term = term, .kind = .eval_scalar, .target_dom = tdom },
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => {
            self.pool.nodes.shrinkRetainingCapacity(mark);
            return false;
        },
    };
    try self.emit(.{ .host_eval_scalar = rid });
    last_kind.* = hint;
    assert(rid < self.host_regions.items.len);
    return true;
}

pub fn emit_host_write_place(
    self: *ExtCompiler,
    pl: lower_types.Place,
    rhs: lower_types.Term,
    patch: bool,
) lower_types.Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(rhs.node < self.ctx.node_count());
    if (self.has_local_bind() or self.prime_depth != 0) return error.Bail;
    if (try self.has_at_in_term(rhs)) return error.Bail;
    if (!self.host_region_budget_ok()) return error.Bail;
    const bits = self.pool.nodes.items[pl.dom].bits;
    const rid = try host_lower.register_region(
        self.ctx,
        self.vars,
        self.word_kind,
        &self.host_regions,
        .{
            .term = rhs,
            .kind = .write_place,
            .target_dom = pl.dom,
            .target_off = pl.off,
            .target_bits = bits,
            .target_patch = patch,
        },
    );
    try self.emit(.{ .host_write_place = rid });
}

pub fn eval_node_or_host(
    self: *ExtCompiler,
    work: *ExprWork,
    term: lower_types.Term,
    hint: ?lower_types.ValKind,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(term.node < self.ctx.node_count());
    assert(self.cur_eval == null);
    const saved_ops = self.ops.items.len;
    const saved_work = work.items.len;
    self.cur_eval = self.snap_frame(work, term, hint);
    defer self.cur_eval = null;
    self.compile_node(work, term, hint, last_kind) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => {
            const snap = self.cur_eval.?;
            self.ops.shrinkRetainingCapacity(saved_ops);
            work.shrinkRetainingCapacity(saved_work);
            self.binds.shrinkRetainingCapacity(snap.binds_len);
            self.next_local = snap.next_local;
            self.prime_depth = snap.prime_depth;
            self.at_place = snap.at_place;
            if (hint != null and !self.has_local_bind() and self.prime_depth == 0) {
                if (try self.try_emit_host_scalar(term, hint.?, last_kind)) return;
            }
            return error.Bail;
        },
    };
    assert(self.ops.items.len >= saved_ops);
}

pub fn run_expr_task(
    self: *ExtCompiler,
    work: *ExprWork,
    task: lower_types.ExprTask,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(self.tape_start <= self.ops.items.len);
    assert(self.prime_depth <= 8);
    switch (task) {
        .eval => |ev| try self.eval_node_or_host(work, ev.term, ev.hint, last_kind),
        .coerce => |want| {
            try self.emit_coerce_kind(last_kind.*, want);
            last_kind.* = want;
        },
        .emit_op => |op| try self.emit_expr_op(op, last_kind),
        .patch => |at| self.patch_jump(at),
        .prime_pop => {
            assert(self.prime_depth > 0);
            self.prime_depth -= 1;
        },
        .after_if => |a| try self.step_after_if(work, a.yes, a.no, a.hint, last_kind.*),
        .after_if_yes => |a| try self.step_after_if_yes(
            work,
            a.no,
            a.hint,
            a.j_false,
            last_kind.*,
        ),
        .after_if_no => |a| try self.step_after_if_no(a.yes_kind, a.j_end, last_kind),
        .imp_after_lhs => |rhs| {
            try self.emit_coerce_kind(last_kind.*, .boolean);
            const jf = try self.emit_jump(.{ .jump_if_false = 0 });
            try work.append(self.ctx.gpa, .{ .imp_after_rhs = jf });
            try work.append(self.ctx.gpa, .{ .coerce = .boolean });
            try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = .boolean } });
        },
        .imp_after_rhs => |jf| {
            try self.emit_else_push(jf, 1);
            last_kind.* = .boolean;
        },
        .junc => |j| try self.step_junc(work, j, last_kind),
        .junc_step => |j| {
            try self.emit_coerce_kind(last_kind.*, .boolean);
            const jop: GpuOp = if (j.is_all)
                .{ .jump_if_false = 0 }
            else
                .{ .jump_if_true = 0 };
            try j.exits.append(self.ctx.gpa, try self.emit_jump(jop));
            try work.append(self.ctx.gpa, .{ .junc = j });
        },
        else => try self.run_expr_task_ext(work, task, last_kind),
    }
}

pub fn step_after_if(
    self: *ExtCompiler,
    work: *ExprWork,
    yes: lower_types.Term,
    no: lower_types.Term,
    hint: ?lower_types.ValKind,
    cond_kind: lower_types.ValKind,
) lower_types.Err!void {
    assert(yes.node < self.ctx.node_count());
    assert(no.node < self.ctx.node_count());
    try self.emit_coerce_kind(cond_kind, .boolean);
    const jf = try self.emit_jump(.{ .jump_if_false = 0 });
    try work.append(self.ctx.gpa, .{ .after_if_yes = .{
        .no = no,
        .hint = hint,
        .j_false = jf,
    } });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = yes, .hint = hint } });
}

pub fn step_after_if_yes(
    self: *ExtCompiler,
    work: *ExprWork,
    no: lower_types.Term,
    hint: ?lower_types.ValKind,
    j_false: u32,
    yes_got: lower_types.ValKind,
) lower_types.Err!void {
    assert(no.node < self.ctx.node_count());
    assert(j_false < self.ops.items.len);
    var yes_kind = yes_got;
    if (hint) |h| {
        if (h != .int and try self.can_coerce_lossless(yes_got, h)) {
            try self.emit_coerce_lossless(yes_got, h);
            yes_kind = h;
        }
    }
    const jend = try self.emit_jump(.{ .jump = 0 });
    self.patch_jump(j_false);
    try work.append(self.ctx.gpa, .{ .after_if_no = .{ .yes_kind = yes_kind, .j_end = jend } });
    try self.push_eval(work, no, branch_eval_hint(yes_kind));
}

pub fn step_after_if_no(
    self: *ExtCompiler,
    yes_kind: lower_types.ValKind,
    j_end: u32,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(j_end < self.ops.items.len);
    const no_kind = last_kind.*;
    try self.emit_coerce_lossless(no_kind, yes_kind);
    self.patch_jump(j_end);
    last_kind.* = if (yes_kind == .int and no_kind == .int)
        .{ .int = union_int_range(yes_kind.int, no_kind.int) }
    else
        yes_kind;
    assert(self.ops.items.len > j_end);
}

pub fn run_expr_task_ext(
    self: *ExtCompiler,
    work: *ExprWork,
    task: lower_types.ExprTask,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(self.tape_start <= self.ops.items.len);
    assert(self.prime_depth <= 8);
    switch (task) {
        .eq_cmp, .ne_cmp => {
            const rhs = if (task == .eq_cmp) task.eq_cmp.rhs else task.ne_cmp.rhs;
            try self.step_eq_after_lhs(work, rhs, task == .ne_cmp, last_kind);
        },
        .eq_finish => |ef| try self.emit_eq_kinds(ef.lhs_kind, last_kind.*, ef.neg, last_kind),
        .bin_int => |b| {
            try self.emit_coerce_kind(last_kind.*, any_int_kind);
            try work.append(self.ctx.gpa, .{ .emit_op = b.op });
            try work.append(self.ctx.gpa, .{ .coerce = any_int_kind });
            const ev: lower_types.ExprTask = .{ .eval = .{ .term = b.rhs, .hint = any_int_kind } };
            try work.append(self.ctx.gpa, ev);
        },
        .set_bin => |sb| try self.step_set_bin(work, sb.rhs, sb.op, last_kind),
        .member_in_set => |m| try self.finish_member_in_set(work, m.set_term, last_kind),
        .member_in_narrow_after => |mn| try self.step_member_in_narrow(
            work,
            mn.elem_term,
            last_kind,
        ),
        .member_in_narrow_test => |univ| try self.emit_member_in_narrow_test(univ, last_kind),
        .member_in_narrow_local,
        .in_set_bin_after_elem,
        .in_set_bin_after_a,
        .in_set_bin_finish,
        => try bitset_mod.step_in_set_bin_task(self, work, task, last_kind),
        .ctx_restore => |cr| {
            self.prime_depth = cr.prime_depth;
            self.at_place = cr.at_place;
        },
        .field_proj => |fname| try self.emit_enum_field_proj(fname, last_kind),
        .unch_check => |vt| try self.push_unchanged_check(work, vt, last_kind),
        .box_after_a => |vterm| try self.begin_box_unchanged(work, vterm, last_kind),
        .box_after_unch => |hit| {
            try self.emit_else_push(hit, 1);
            last_kind.* = .boolean;
        },
        .point_eq => |st| try self.step_point_eq(work, st, last_kind),
        .point_eq_rhs => |pr| try self.step_point_eq_rhs(
            work,
            pr.rhs,
            pr.rhs_prime,
            pr.rhs_pl,
            pr.rhs_at,
            last_kind,
        ),
        .point_eq_check => |st| {
            try st.exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_false = 0 }));
            try work.append(self.ctx.gpa, .{ .point_eq = st });
            last_kind.* = .boolean;
        },
        else => try self.run_expr_task_quant(work, task, last_kind),
    }
}

pub fn run_expr_task_quant(
    self: *ExtCompiler,
    work: *ExprWork,
    task: lower_types.ExprTask,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(self.tape_start <= self.ops.items.len);
    assert(self.prime_depth <= 8);
    switch (task) {
        .narrow_quant_after => |nq| try self.step_narrow_quant_after(work, nq, last_kind),
        .narrow_quant_step => |nq| try self.step_narrow_quant_item(work, nq, last_kind),
        .narrow_quant_body_after => |nq| try self.step_narrow_quant_body_after(
            work,
            nq,
            last_kind,
        ),
        .choose_item => |cs| try self.step_choose_item(work, cs, last_kind),
        .choose_check => |cs| try self.step_choose_check(work, cs, last_kind),
        .set_mask_item => |sm| try self.step_set_mask(work, sm, last_kind),
        .set_mask_or => |sm| try self.step_set_mask_or(work, sm, last_kind),
        .quant_item => |qs| try self.step_quant_item(work, qs, last_kind),
        .quant_step => |qs| try self.step_quant_after(work, qs, last_kind),
        .mquant_item => |mq| try self.step_mquant_item(work, mq, last_kind),
        .mquant_step => |mq| try self.step_mquant_after(work, mq, last_kind),
        .fold_lut => |fl| {
            if (last_kind.* != .narrow_set or last_kind.narrow_set.len > max_fold_univ) {
                return error.Bail;
            }
            try self.emit_fold_lut(last_kind.narrow_set, fl.def_idx, fl.def_env, last_kind);
        },
        .dyn_rec_idx => |dr| try self.step_dyn_rec(work, dr, last_kind),
        .dyn_rec_after => |dr| try self.step_dyn_rec_after(work, dr, last_kind.*),
        .let_pop => |lp| {
            self.binds.shrinkRetainingCapacity(lp.bind_len);
            self.next_local = lp.next_loc;
        },
        .store_let => |sl| {
            try self.emit(.{ .store_local = sl.slot });
            try self.binds.append(self.ctx.gpa, .{
                .sym = sl.sym,
                .name = sl.name,
                .kind = .{ .local_val = .{ .slot = sl.slot, .vk = last_kind.* } },
            });
        },
        .fcn_idx_after => |fi| {
            try self.emit_coerce_kind(last_kind.*, fi.key_kind);
            try self.emit(.{ .fcn_index = .{ .layout = fi.layout, .source = fi.source } });
            last_kind.* = fi.out_kind;
        },
        else => try self.run_expr_task_prog(work, task, last_kind),
    }
}

pub fn run_expr_task_prog(
    self: *ExtCompiler,
    work: *ExprWork,
    task: lower_types.ExprTask,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(self.tape_start <= self.ops.items.len);
    assert(self.cur_eval == null);
    switch (task) {
        .frame => {},
        .sub_expr => |se| try self.push_sub_expr(work, se.term, se.hint),
        .set_kind => |vk| last_kind.* = vk,
        .save_kind => |dst| dst.* = last_kind.*,
        .lbl_jump => |lj| try self.emit_lbl_jump(lj),
        .lbl_patch => |at| {
            self.patch_all(at.list().items);
            at.list().clearRetainingCapacity();
        },
        .lbl_else_push => |ep| try self.emit_lbl_else_push(ep.at, ep.val),
        .quant_finish => |qf| {
            try self.emit_quant_finish(qf.is_forall, qf.at.list().items);
            qf.at.list().clearRetainingCapacity();
        },
        .choose_narrow_after => |cn| try self.step_choose_narrow_after(work, cn, last_kind),
        .set_map_narrow_after => |sm| try self.step_set_map_narrow_after(work, sm, last_kind),
        .enum_lut_after => |key_v| try self.step_enum_lut_after(key_v, last_kind),
        .dyn_def_arg => |dd| try self.step_dyn_def_arg(work, dd, last_kind),
        .dyn_def_item => |dd| try self.step_dyn_def_item(work, dd, last_kind),
        .dyn_def_body => |dd| try self.step_dyn_def_body(work, dd, last_kind),
        .dyn_tuple_after => |dt| try self.step_dyn_tuple_after(dt, last_kind),
        else => unreachable,
    }
}
