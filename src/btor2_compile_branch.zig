//! `ModelCompiler` action branch expansion over CoreIR primed assignments and guards.
const std = @import("std");
const assert = std.debug.assert;
const btor2_builder = @import("btor2_builder.zig");
const btor2_compiler = @import("btor2_compiler.zig");
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");

const BranchWork = btor2_compiler.BranchWork;
const BtorError = btor2_types.BtorError;
const CoreIr = core_ir.CoreIr;
const ExprId = core_ir.ExprId;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const GoalItem = btor2_compiler.GoalItem;
const LocalBind = btor2_types.LocalBind;
const ModelCompiler = btor2_compiler.ModelCompiler;
const RecFieldVal = btor2_types.RecFieldVal;
const ScalarDomain = btor2_types.ScalarDomain;
const SymVal = btor2_types.SymVal;
const VarMeta = btor2_types.VarMeta;
const bit_width_u64 = btor2_builder.bit_width_u64;
const find_rec_field = btor2_lowerer.find_rec_field;
const find_val_index = btor2_lowerer.find_val_index;
const invalid = intern.invalid_id;
const mask_bits64 = btor2_types.mask_bits64;
const max_call_depth = btor2_limits.max_call_depth;
const GuardedSym = ModelCompiler.GuardedSym;

pub fn compile_actions(self: *ModelCompiler) BtorError!void {
    assert(self.cur_vars.len == self.schema.vars.len);
    assert(self.model.var_count == self.schema.vars.len);
    const n = self.schema.vars.len;
    var work: std.ArrayList(BranchWork) = .empty;
    for (self.model.groups) |g| {
        if (g.kind != .action) continue;
        const goals = try self.arena.alloc(GoalItem, 1);
        goals[0] = g.root;
        const nxt = try self.arena.dupe(SymVal, self.cur_vars);
        try work.append(self.arena, .{
            .goals = goals,
            .guard = self.b.one1,
            .assigned = 0,
            .next_vals = nxt,
        });
    }
    var steps: u32 = 0;
    while (work.pop()) |bw| : (steps += 1) {
        if (steps >= 32_768) return error.Unsupported;
        if (self.branches.items.len >= self.opts.max_actions) return error.Unsupported;
        if (bw.guard == self.b.zero1) continue;
        if (bw.goals.len == 0) {
            try self.finish_branch(bw, n);
            continue;
        }
        try self.step_branch(&work, bw);
    }
    if (self.branches.items.len == 0) {
        const nxt = try self.arena.dupe(SymVal, self.cur_vars);
        try self.branches.append(self.arena, .{
            .guard = self.b.zero1,
            .assigned = 0,
            .next_vals = nxt,
            .ac_ok = self.b.one1,
        });
    }
}

pub fn finish_branch(self: *ModelCompiler, bw: BranchWork, n: usize) BtorError!void {
    assert(n == self.schema.vars.len);
    assert(bw.next_vals.len == n);
    var guard = bw.guard;
    var lowerer = self.new_lowerer(self.cur_vars, bw.next_vals);
    lowerer.nxt_assigned = bw.assigned;
    for (bw.deferred_primed) |dg| {
        lowerer.locals.clearRetainingCapacity();
        try lowerer.locals.appendSlice(self.arena, dg.locals);
        const c = try lowerer.lower_bool(dg.expr);
        guard = try self.b.bin_same(.and_op, guard, c);
    }
    lowerer.locals.clearRetainingCapacity();
    var ac_ok = self.b.one1;
    for (self.model.groups) |g| {
        if (g.kind != .action_constraint) continue;
        const ok = try lowerer.lower_bool(g.root);
        ac_ok = try self.b.bin_same(.and_op, ac_ok, ok);
    }
    if (guard == self.b.zero1) return;
    try self.branches.append(self.arena, .{
        .guard = guard,
        .assigned = bw.assigned,
        .next_vals = bw.next_vals,
        .ac_ok = ac_ok,
    });
}

pub fn step_branch(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
) BtorError!void {
    const ir = &self.model.ir;
    assert(bw.goals.len > 0);
    const head = bw.goals[0];
    const rest = bw.goals[1..];
    switch (ir.tags[head]) {
        .op => try self.step_branch_op(work, bw, head, rest),
        .op_call => try self.step_branch_op_call(work, bw, head, rest),
        .let_bind => try self.step_branch_let(work, bw, head, rest),
        .if_expr => try self.step_branch_if(work, bw, ir.a[head], ir.b[head], ir.c[head], rest),
        .quant_ex => try self.step_branch_quant(work, bw, ir, head, rest),
        .trap => return error.Unsupported,
        else => try self.step_branch_guard(work, bw, head, rest),
    }
}

pub fn step_branch_op(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
) BtorError!void {
    const ir = &self.model.ir;
    assert(head < ir.tags.len);
    assert(ir.tags[head] == .op);
    const kind = ir.op_of(head);
    const args = ir.ids_slice(ir.b[head], ir.c[head]);
    switch (kind) {
        .and_ => {
            if (args.len == 0) {
                var next_bw = bw;
                next_bw.goals = rest;
                try work.append(self.arena, next_bw);
                return;
            }
            try self.push_prepend(work, bw, rest, args);
        },
        .or_ => {
            var i = args.len;
            while (i > 0) {
                i -= 1;
                const copy = try clone_branch(self, bw);
                try self.push_prepend(work, copy, rest, &.{args[i]});
            }
        },
        .eq => if (args.len == 2) {
            if (try self.try_primed_assign(work, bw, args[0], args[1], rest)) return;
            if (try self.try_primed_assign(work, bw, args[1], args[0], rest)) return;
            try self.step_branch_guard(work, bw, head, rest);
        } else try self.step_branch_guard(work, bw, head, rest),
        .in_set => if (args.len == 2) {
            if (try self.try_primed_in_set(work, bw, args[0], args[1], rest)) return;
            try self.step_branch_guard(work, bw, head, rest);
        } else try self.step_branch_guard(work, bw, head, rest),
        else => try self.step_branch_guard(work, bw, head, rest),
    }
}

fn with_extra_local(
    arena: std.mem.Allocator,
    base: []const LocalBind,
    sym: core_ir.SymId,
    val: SymVal,
) BtorError![]const LocalBind {
    assert(sym != invalid);
    assert(base.len <= 4096);
    const out = try arena.alloc(LocalBind, base.len + 1);
    @memcpy(out[0..base.len], base);
    out[base.len] = .{ .sym = sym, .val = val };
    return out;
}

pub fn step_branch_op_call(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
) BtorError!void {
    const ir = &self.model.ir;
    assert(head < ir.tags.len);
    assert(ir.tags[head] == .op_call);
    const sinfo = ir.syms[ir.a[head]];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) {
        return self.step_branch_guard(work, bw, head, rest);
    }
    const def = self.model.defs[sinfo.def_idx];
    const params = ir.syms_slice(def.params.start, def.params.len);
    for (params) |psym| {
        if (ir.syms[psym].nxt_phase_lost) return error.Unsupported;
    }
    if (bw.call_depth >= max_call_depth or def.is_recursive) {
        return self.step_branch_guard(work, bw, head, rest);
    }
    const args = ir.ids_slice(ir.b[head], ir.c[head]);
    if (params.len != args.len) return self.step_branch_guard(work, bw, head, rest);
    var next_bw = bw;
    if (args.len > 0) {
        var lowerer = try self.branch_lowerer(bw);
        var new_locals: std.ArrayList(LocalBind) = .empty;
        try new_locals.appendSlice(self.arena, bw.locals);
        for (params, args) |psym, arg| {
            try new_locals.append(self.arena, .{ .sym = psym, .val = try lowerer.lower(arg) });
        }
        next_bw.locals = new_locals.items;
    }
    next_bw.call_depth += 1;
    try self.push_prepend(work, next_bw, rest, &.{def.body});
}

pub fn step_branch_let(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
) BtorError!void {
    const ir = &self.model.ir;
    assert(head < ir.tags.len);
    assert(ir.tags[head] == .let_bind);
    const sym = ir.a[head];
    if (ir.syms[sym].nxt_phase_lost) return error.Unsupported;
    var lowerer = try self.branch_lowerer(bw);
    var next_bw = bw;
    const val = try lowerer.lower(ir.b[head]);
    next_bw.locals = try with_extra_local(self.arena, bw.locals, sym, val);
    try self.push_prepend(work, next_bw, rest, &.{ir.c[head]});
}

fn clone_branch(self: *ModelCompiler, bw: BranchWork) BtorError!BranchWork {
    assert(bw.next_vals.len == self.schema.vars.len);
    assert(self.schema.vars.len > 0);
    var copy = bw;
    copy.next_vals = try self.arena.dupe(SymVal, bw.next_vals);
    return copy;
}

pub fn step_branch_if(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    cond_e: ExprId,
    then_e: ExprId,
    else_e: ExprId,
    rest: []const GoalItem,
) BtorError!void {
    assert(cond_e != invalid);
    assert(bw.next_vals.len == self.schema.vars.len);
    var lowerer = try self.branch_lowerer(bw);
    const cond = try lowerer.lower_bool(cond_e);
    const not_cond = try self.b.un_op(.not_op, cond);
    var b_else = try clone_branch(self, bw);
    b_else.guard = try self.b.bin_same(.and_op, bw.guard, not_cond);
    try self.push_prepend(work, b_else, rest, &.{else_e});
    var b_then = bw;
    b_then.guard = try self.b.bin_same(.and_op, bw.guard, cond);
    try self.push_prepend(work, b_then, rest, &.{then_e});
}

pub fn step_branch_quant(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    ir: *const CoreIr,
    head: GoalItem,
    rest: []const GoalItem,
) BtorError!void {
    assert(ir.tags[head] == .quant_ex);
    assert(bw.next_vals.len == self.schema.vars.len);
    var lowerer = try self.branch_lowerer(bw);
    const elems = lowerer.eval_bound_set(ir.b[head]) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return self.step_branch_guard(work, bw, head, rest),
    };
    if (elems.len == 0) return;
    if (elems.len > 64) return self.step_branch_guard(work, bw, head, rest);
    const sym = ir.a[head];
    var i = elems.len;
    while (i > 0) {
        i -= 1;
        const sv = try lowerer.sym_from_const(elems[i]);
        var copy = try clone_branch(self, bw);
        copy.locals = try with_extra_local(self.arena, bw.locals, sym, sv);
        try self.push_prepend(work, copy, rest, &.{ir.c[head]});
    }
}

pub fn try_primed_assign(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    lhs: ExprId,
    rhs: ExprId,
    rest: []const GoalItem,
) BtorError!bool {
    const ir = &self.model.ir;
    assert(lhs < ir.tags.len);
    assert(rhs < ir.tags.len);
    const vi = primed_var_of(ir, lhs) orelse return false;
    var lowerer = try self.branch_lowerer(bw);
    lowerer.nxt_vars = bw.next_vals;
    lowerer.nxt_assigned = bw.assigned;
    const rv = try lowerer.lower(rhs);
    const coerced = try self.coerce_to_var_domain(&lowerer, self.schema.vars[vi], rv);
    var next_bw = bw;
    next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, coerced.guard);
    try self.bind_primed(work, next_bw, &lowerer, vi, coerced.val, rest);
    return true;
}

/// Continues branch `bw` with next-state variable `vi` set to `val` (or constrained equal to
/// it when an earlier goal already assigned it), then schedules the remaining goals.
pub fn bind_primed(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    lowerer: *ExprLowerer,
    vi: u32,
    val: SymVal,
    rest: []const GoalItem,
) BtorError!void {
    assert(vi < self.schema.vars.len);
    assert(bw.next_vals.len == self.schema.vars.len);
    var next_bw = bw;
    const bit = @as(u64, 1) << @intCast(vi);
    if ((next_bw.assigned & bit) != 0) {
        const eq = try lowerer.sym_eq(next_bw.next_vals[vi], val);
        next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, eq);
    } else {
        next_bw.assigned |= bit;
        next_bw.next_vals[vi] = val;
    }
    next_bw.goals = rest;
    try work.append(self.arena, next_bw);
}

pub fn try_primed_in_set(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    lhs: ExprId,
    set_expr: ExprId,
    rest: []const GoalItem,
) BtorError!bool {
    const ir = &self.model.ir;
    assert(lhs < ir.tags.len);
    assert(set_expr < ir.tags.len);
    const vi = primed_var_of(ir, lhs) orelse return false;
    const vm = self.schema.vars[vi];
    const fresh = try self.alloc_nondet_var_val(vm);
    self.has_nondet_input = true;
    var lowerer = try self.branch_lowerer(bw);
    const set_sv = try lowerer.lower(set_expr);
    const mem_ok = try lowerer.eval_in_set(fresh.val, set_sv);
    var next_bw = bw;
    next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, fresh.guard);
    next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, mem_ok);
    try self.bind_primed(work, next_bw, &lowerer, vi, fresh.val, rest);
    return true;
}

pub fn alloc_nondet_var_val(self: *ModelCompiler, vm: VarMeta) BtorError!GuardedSym {
    assert(vm.name != invalid);
    assert(self.b.bv1 == 1);
    if (vm.kind != .scalar) return error.Unsupported;
    self.nondet_counter += 1;
    const sym = try std.fmt.allocPrint(
        self.arena,
        "__nd_{s}_{d}",
        .{ self.env.name_text(vm.name), self.nondet_counter },
    );
    const iidx = try self.b.add_input(vm.scalar.width, sym);
    const inid = self.b.inputs.items[iidx].nid;
    var g = self.b.one1;
    if (vm.scalar.width <= 64 and vm.scalar.max_code < mask_bits64(vm.scalar.width)) {
        const mc = try self.b.const_u64(vm.scalar.width, vm.scalar.max_code);
        g = try self.b.cmp_op(.ulte, inid, mc);
    }
    return .{ .val = try self.scalar_nid_to_sym(vm.scalar, inid), .guard = g };
}

pub fn coerce_to_var_domain(
    self: *ModelCompiler,
    lowerer: *ExprLowerer,
    vm: VarMeta,
    sv: SymVal,
) BtorError!GuardedSym {
    assert(vm.name != invalid);
    assert(lowerer.pool == self.pool);
    switch (vm.kind) {
        .scalar => return self.coerce_scalar(lowerer, vm.scalar, sv),
        .function => {
            if (sv != .fcn or sv.fcn.keys.len != vm.fcn_keys.len) return error.Unsupported;
            const vals = try self.arena.alloc(SymVal, vm.fcn_keys.len);
            var g = self.b.one1;
            for (vm.fcn_keys, 0..) |k, i| {
                const j = (try find_val_index(self.pool, sv.fcn.keys, k)) orelse
                    return error.Unsupported;
                const c = try self.coerce_scalar(lowerer, vm.scalar, sv.fcn.vals[j]);
                vals[i] = c.val;
                g = try self.b.bin_same(.and_op, g, c.guard);
            }
            return .{ .val = .{ .fcn = .{ .keys = vm.fcn_keys, .vals = vals } }, .guard = g };
        },
        .record => {
            if (sv != .record or sv.record.len != vm.rec_fields.len) return error.Unsupported;
            const out = try self.arena.alloc(RecFieldVal, vm.rec_fields.len);
            var g = self.b.one1;
            for (vm.rec_fields, 0..) |rf, i| {
                const fv = find_rec_field(sv.record, rf.name) orelse return error.Unsupported;
                const c = try self.coerce_scalar(lowerer, rf.dom, fv);
                out[i] = .{ .name = rf.name, .val = c.val };
                g = try self.b.bin_same(.and_op, g, c.guard);
            }
            return .{ .val = .{ .record = out }, .guard = g };
        },
        .sequence => {
            if (sv != .seq) return error.Unsupported;
            const lw = bit_width_u64(vm.seq_cap);
            const len_i = try self.b.resize_u(sv.seq.len_nid, self.schema.int_width);
            const cap_c = try self.b.const_i64(self.schema.int_width, vm.seq_cap);
            var g = try self.b.cmp_op(.slte, len_i, cap_c);
            const out = try self.arena.alloc(SymVal, vm.seq_cap);
            for (0..vm.seq_cap) |i| {
                if (i < sv.seq.vals.len) {
                    const c = try self.coerce_scalar(lowerer, vm.scalar, sv.seq.vals[i]);
                    out[i] = c.val;
                    g = try self.b.bin_same(.and_op, g, c.guard);
                } else {
                    const z = try self.b.zero(vm.scalar.width);
                    out[i] = try self.scalar_nid_to_sym(vm.scalar, z);
                }
            }
            return .{
                .val = .{ .seq = .{
                    .len_nid = try self.b.resize_u(sv.seq.len_nid, lw),
                    .vals = out,
                } },
                .guard = g,
            };
        },
    }
}

pub fn coerce_scalar(
    self: *ModelCompiler,
    lowerer: *ExprLowerer,
    dom: ScalarDomain,
    sv: SymVal,
) BtorError!GuardedSym {
    assert(dom.width >= 1);
    assert(lowerer.pool == self.pool);
    return switch (dom.kind) {
        .boolean => .{ .val = .{ .bv_bool = try lowerer.as_bool(sv) }, .guard = self.b.one1 },
        .integer => blk: {
            const iv = try lowerer.as_int(sv);
            const lo_c = try self.b.const_i64(self.schema.int_width, dom.lo);
            const hi_c = try self.b.const_i64(self.schema.int_width, dom.hi);
            const ge = try self.b.cmp_op(.sgte, iv, lo_c);
            const le = try self.b.cmp_op(.slte, iv, hi_c);
            const g = try self.b.bin_same(.and_op, ge, le);
            break :blk .{ .val = .{ .bv_int = iv }, .guard = g };
        },
        .enumeration => blk: {
            if (sv == .bv_enum and sv.bv_enum.vals.ptr == dom.vals.ptr and
                sv.bv_enum.vals.len == dom.vals.len)
            {
                break :blk .{ .val = sv, .guard = self.b.one1 };
            }
            if (try lowerer.const_of_sym(sv)) |cv| {
                const idx = (try find_val_index(self.pool, dom.vals, cv)) orelse
                    return .{ .val = .{ .bv_enum = .{
                        .nid = try self.b.zero(dom.width),
                        .vals = dom.vals,
                    } }, .guard = self.b.zero1 };
                break :blk .{
                    .val = .{ .bv_enum = .{
                        .nid = try self.b.const_u64(dom.width, idx),
                        .vals = dom.vals,
                    } },
                    .guard = self.b.one1,
                };
            }
            var out_nid = try self.b.zero(dom.width);
            var matched = self.b.zero1;
            for (dom.vals, 0..) |dv, idx| {
                const eq = try lowerer.sym_eq(sv, try lowerer.sym_from_const(dv));
                const cn = try self.b.const_u64(dom.width, idx);
                out_nid = try self.b.ite(eq, cn, out_nid);
                matched = try self.b.bin_same(.or_op, matched, eq);
            }
            break :blk .{
                .val = .{ .bv_enum = .{ .nid = out_nid, .vals = dom.vals } },
                .guard = matched,
            };
        },
        .subset => blk: {
            const ms = (try lowerer.const_set_as_mask_checked(sv, dom.vals)) orelse
                try lowerer.sym_set_to_mask_checked(sv, dom.vals);
            if (ms.all_in_univ != self.b.one1) return error.Unsupported;
            const sv_out: SymVal = .{ .bv_set = .{ .nid = ms.mask, .vals = dom.vals } };
            break :blk .{ .val = sv_out, .guard = self.b.one1 };
        },
    };
}

pub fn step_branch_guard(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
) BtorError!void {
    const ir = &self.model.ir;
    assert(head < ir.tags.len);
    assert(bw.next_vals.len == self.schema.vars.len);
    if (expr_has_prime(self.model, head)) {
        var next_bw = bw;
        const dlen = bw.deferred_primed.len;
        const darr = try self.arena.alloc(btor2_compiler.DeferredGoal, dlen + 1);
        @memcpy(darr[0..dlen], bw.deferred_primed);
        darr[dlen] = .{ .expr = head, .locals = bw.locals };
        next_bw.deferred_primed = darr;
        next_bw.goals = rest;
        try work.append(self.arena, next_bw);
        return;
    }
    var lowerer = try self.branch_lowerer(bw);
    const cond = try lowerer.lower_bool(head);
    var next_bw = bw;
    next_bw.guard = try self.b.bin_same(.and_op, bw.guard, cond);
    next_bw.goals = rest;
    try work.append(self.arena, next_bw);
}

pub fn branch_lowerer(self: *ModelCompiler, bw: BranchWork) BtorError!ExprLowerer {
    assert(self.cur_vars.len == self.schema.vars.len);
    assert(bw.next_vals.len == self.schema.vars.len);
    var low = self.new_lowerer(self.cur_vars, null);
    try low.locals.appendSlice(self.arena, bw.locals);
    return low;
}

pub fn push_prepend(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    rest: []const GoalItem,
    prefix: []const GoalItem,
) BtorError!void {
    assert(prefix.len > 0);
    assert(bw.next_vals.len == self.schema.vars.len);
    const total = prefix.len + rest.len;
    const arr = try self.arena.alloc(GoalItem, total);
    @memcpy(arr[0..prefix.len], prefix);
    @memcpy(arr[prefix.len..total], rest);
    var next_bw = bw;
    next_bw.goals = arr;
    try work.append(self.arena, next_bw);
}

fn primed_var_of(ir: *const CoreIr, id: ExprId) ?u32 {
    assert(id < ir.tags.len);
    assert(ir.tags.len == ir.b.len);
    if (ir.tags[id] != .state_var or ir.b[id] != 1) return null;
    return ir.a[id];
}

fn push_one(stack: *[128]ExprId, sp: *usize, id: ExprId) bool {
    assert(sp.* <= stack.len);
    assert(id != invalid);
    if (sp.* >= stack.len) return false;
    stack[sp.*] = id;
    sp.* += 1;
    return true;
}

fn push_prime_kids(model: *const core_ir.CoreModel, id: ExprId, s: *[128]ExprId, sp: *usize) bool {
    const ir = &model.ir;
    assert(id < ir.tags.len);
    assert(sp.* <= s.len);
    switch (ir.tags[id]) {
        .op, .builtin_call, .fcn_apply => {
            if (ir.tags[id] == .fcn_apply and !push_one(s, sp, ir.a[id])) return false;
            for (ir.ids_slice(ir.b[id], ir.c[id])) |a| if (!push_one(s, sp, a)) return false;
        },
        .op_call => {
            const si = ir.syms[ir.a[id]];
            if (si.def_idx != invalid and si.def_idx < model.defs.len) {
                if (!push_one(s, sp, model.defs[si.def_idx].body)) return false;
            }
            for (ir.ids_slice(ir.b[id], ir.c[id])) |a| if (!push_one(s, sp, a)) return false;
        },
        .field_get, .tuple_proj => return push_one(s, sp, ir.a[id]),
        .if_expr, .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            const kids = [_]ExprId{ ir.a[id], ir.b[id], ir.c[id] };
            const start: usize = if (ir.tags[id] == .if_expr) 0 else 1;
            for (kids[start..]) |c| if (!push_one(s, sp, c)) return false;
        },
        .record => for (ir.fields_slice(ir.a[id], ir.b[id])) |fd| {
            if (!push_one(s, sp, fd.expr)) return false;
        },
        .except_one => {
            const es = ir.except_steps[ir.a[id]];
            if (!push_one(s, sp, es.base) or !push_one(s, sp, es.val_expr)) return false;
            if (!es.is_field and !push_one(s, sp, es.key_or_field)) return false;
        },
        .fcn_def => {
            const fd = ir.fcn_defs[ir.a[id]];
            return push_one(s, sp, fd.set_expr) and push_one(s, sp, fd.body);
        },
        else => {},
    }
    return true;
}

fn expr_has_prime(model: *const core_ir.CoreModel, root: ExprId) bool {
    const ir = &model.ir;
    assert(root < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    var stack: [128]ExprId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const id = stack[sp];
        if (ir.tags[id] == .state_var and ir.b[id] == 1) return true;
        if (ir.tags[id] == .local_ref and ir.syms[ir.a[id]].nxt_phase_lost) return true;
        if (!push_prime_kids(model, id, &stack, &sp)) return true;
    }
    return sp > 0 or steps >= 512;
}
