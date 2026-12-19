//! `ModelCompiler` action branch expansion over primed assignments and guards.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const btor2_builder = @import("btor2_builder.zig");
const btor2_compiler = @import("btor2_compiler.zig");
const btor2_limits = @import("btor2_limits.zig");
const btor2_lowerer = @import("btor2_lowerer.zig");
const btor2_types = @import("btor2_types.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");

const BranchWork = btor2_compiler.BranchWork;
const BtorError = btor2_types.BtorError;
const ExprLowerer = btor2_lowerer.ExprLowerer;
const GoalItem = btor2_compiler.GoalItem;
const LocalBind = btor2_types.LocalBind;
const ModelCompiler = btor2_compiler.ModelCompiler;
const ModelEnv = eval.ModelEnv;
const NodeId = ast.NodeId;
const RecFieldVal = btor2_types.RecFieldVal;
const ScalarDomain = btor2_types.ScalarDomain;
const StrId = intern.StrId;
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
    assert(self.env.actions.items.len > 0);
    assert(self.cur_vars.len == self.schema.vars.len);
    const n = self.schema.vars.len;
    var work: std.ArrayList(BranchWork) = .empty;
    for (self.env.actions.items) |a| {
        const goals = try self.arena.alloc(GoalItem, 1);
        goals[0] = .{ .node = a.node, .env = a.env };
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
    try lowerer.locals.appendSlice(self.arena, bw.locals);
    for (bw.deferred_primed) |g| {
        const c = try lowerer.lower_bool(g.node, g.env);
        guard = try self.b.bin_same(.and_op, guard, c);
    }
    var ac_ok = self.b.one1;
    for (self.env.action_constraints.items) |ac| {
        const ok = try lowerer.lower_bool(ac.node, ac.env);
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
    assert(bw.goals.len > 0);
    const head = bw.goals[0];
    const rest = bw.goals[1..];
    const e = self.env.node(head.node);
    switch (e) {
        .op => |op| try self.step_branch_op(work, bw, head, rest, op.kind, op.args),
        .ident => |id| try self.step_branch_ident(work, bw, head, rest, id),
        .apply => |ap| try self.step_branch_apply(work, bw, head, rest, ap),
        .let_in => |lt| {
            const lenv = self.env.bind_let_defs(head.env, lt.defs, lt.insts) catch
                return error.EvalFailed;
            try self.push_prepend(work, bw, rest, &.{.{ .node = lt.body, .env = lenv }});
        },
        .label => |lb| try self.push_prepend(
            work,
            bw,
            rest,
            &.{.{ .node = lb.body, .env = head.env }},
        ),
        .if_expr => |ie| try self.step_branch_if(work, bw, head, rest, ie),
        .quant => |q| try self.step_branch_quant(work, bw, head, rest, q),
        else => try self.step_branch_guard(work, bw, head, rest),
    }
}

pub fn step_branch_op(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
    kind: ast.OpKind,
    args_range: ast.RangeSlice,
) BtorError!void {
    assert(head.node != invalid);
    const args = self.env.node_ids(args_range);
    assert(head.env < self.env.cells.items.len);
    switch (kind) {
        .and_op, .conj_list => {
            const items = try self.arena.alloc(GoalItem, args.len);
            for (args, 0..) |a, i| items[i] = .{ .node = a, .env = head.env };
            try self.push_prepend(work, bw, rest, items);
        },
        .or_op, .disj_list => {
            var i = args.len;
            while (i > 0) {
                i -= 1;
                var copy = bw;
                copy.next_vals = try self.arena.dupe(SymVal, bw.next_vals);
                const item: GoalItem = .{ .node = args[i], .env = head.env };
                try self.push_prepend(work, copy, rest, &.{item});
            }
        },
        .unchanged => try self.step_branch_unchanged(work, bw, args[0], head.env, rest),
        .eq => if (args.len == 2) {
            if (try self.try_primed_assign(work, bw, head.env, args[0], args[1], rest)) return;
            if (try self.try_primed_assign(work, bw, head.env, args[1], args[0], rest)) return;
            try self.step_branch_guard(work, bw, head, rest);
        } else try self.step_branch_guard(work, bw, head, rest),
        .in_set => if (args.len == 2) {
            if (try self.try_primed_in_set(work, bw, head.env, args[0], args[1], rest)) return;
            try self.step_branch_guard(work, bw, head, rest);
        } else try self.step_branch_guard(work, bw, head, rest),
        else => try self.step_branch_guard(work, bw, head, rest),
    }
}

pub fn step_branch_ident(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
    id: anytype,
) BtorError!void {
    assert(id.name != invalid);
    assert(head.env < self.env.cells.items.len);
    if (bw.call_depth < max_call_depth) {
        const found = self.env.resolve_def_in_env(head.env, id.module_alias, id.name) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => null,
            };
        if (found) |rd| {
            const def = self.env.def_of(rd.def);
            if (def.params.len == 0 and def.body != invalid) {
                var next_bw = bw;
                next_bw.call_depth += 1;
                const item: GoalItem = .{ .node = def.body, .env = rd.env };
                try self.push_prepend(work, next_bw, rest, &.{item});
                return;
            }
        }
    }
    try self.step_branch_guard(work, bw, head, rest);
}

pub fn step_branch_apply(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
    ap: anytype,
) BtorError!void {
    assert(ap.op_name != invalid);
    assert(head.env < self.env.cells.items.len);
    if (bw.call_depth >= max_call_depth) return self.step_branch_guard(work, bw, head, rest);
    const found = self.env.resolve_def_in_env(
        head.env,
        ap.module_alias,
        ap.op_name,
    ) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => null,
    };
    const rd = found orelse return self.step_branch_guard(work, bw, head, rest);
    const def = self.env.def_of(rd.def);
    const params = self.env.def_params(rd.def);
    const args = self.env.node_ids(ap.args);
    if (def.body == invalid or params.len != args.len) {
        return self.step_branch_guard(work, bw, head, rest);
    }
    var lowerer = try self.branch_lowerer(bw);
    var new_locals: std.ArrayList(LocalBind) = .empty;
    try new_locals.appendSlice(self.arena, bw.locals);
    for (params, args) |p, a| {
        const v = try lowerer.lower(a, head.env);
        try new_locals.append(self.arena, .{ .name = p.name, .val = v, .env = rd.env });
    }
    var next_bw = bw;
    next_bw.locals = new_locals.items;
    next_bw.call_depth += 1;
    try self.push_prepend(work, next_bw, rest, &.{.{ .node = def.body, .env = rd.env }});
}

pub fn step_branch_if(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
    ie: anytype,
) BtorError!void {
    assert(ie.cond != invalid);
    assert(ie.then_br != invalid);
    var lowerer = try self.branch_lowerer(bw);
    const cond = try lowerer.lower_bool(ie.cond, head.env);
    const not_cond = try self.b.un_op(.not_op, cond);
    var b_else = bw;
    b_else.next_vals = try self.arena.dupe(SymVal, bw.next_vals);
    b_else.guard = try self.b.bin_same(.and_op, bw.guard, not_cond);
    try self.push_prepend(work, b_else, rest, &.{.{ .node = ie.else_br, .env = head.env }});
    var b_then = bw;
    b_then.guard = try self.b.bin_same(.and_op, bw.guard, cond);
    try self.push_prepend(work, b_then, rest, &.{.{ .node = ie.then_br, .env = head.env }});
}

pub fn step_branch_quant(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    head: GoalItem,
    rest: []const GoalItem,
    q: anytype,
) BtorError!void {
    assert(q.bounds.len > 0);
    assert(q.body != invalid);
    if (q.is_forall) return self.step_branch_guard(work, bw, head, rest);
    var lowerer = try self.branch_lowerer(bw);
    var names: std.ArrayList(StrId) = .empty;
    const rows = lowerer.expand_quant_tuples(q.bounds, head.env, &names) catch {
        return self.step_branch_guard(work, bw, head, rest);
    };
    const arity = names.items.len;
    const count = rows.len / arity;
    if (count == 0) return;
    if (count > 64) return self.step_branch_guard(work, bw, head, rest);
    var i = count;
    while (i > 0) {
        i -= 1;
        var new_locals: std.ArrayList(LocalBind) = .empty;
        try new_locals.appendSlice(self.arena, bw.locals);
        for (names.items, 0..) |nm, col| {
            const sv = try lowerer.sym_from_const(rows[i * arity + col]);
            try new_locals.append(self.arena, .{ .name = nm, .val = sv, .env = head.env });
        }
        var copy = bw;
        copy.next_vals = try self.arena.dupe(SymVal, bw.next_vals);
        copy.locals = new_locals.items;
        try self.push_prepend(work, copy, rest, &.{.{ .node = q.body, .env = head.env }});
    }
}

pub fn step_branch_unchanged(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    target: NodeId,
    cur_env: u32,
    rest: []const GoalItem,
) BtorError!void {
    assert(target != invalid);
    assert(cur_env < self.env.cells.items.len);
    var buf: [64]u8 = undefined;
    const cnt = (self.env.resolve_unchanged_vars(target, cur_env, &buf) catch
        return error.EvalFailed) orelse return error.Unsupported;
    var next_bw = bw;
    var lowerer = try self.branch_lowerer(bw);
    for (buf[0..cnt]) |vi| {
        const bit = @as(u64, 1) << @intCast(vi);
        if ((next_bw.assigned & bit) != 0) {
            const eq = try lowerer.sym_eq(next_bw.next_vals[vi], self.cur_vars[vi]);
            next_bw.guard = try self.b.bin_same(.and_op, next_bw.guard, eq);
        } else {
            next_bw.assigned |= bit;
            next_bw.next_vals[vi] = self.cur_vars[vi];
        }
    }
    next_bw.goals = rest;
    try work.append(self.arena, next_bw);
}

pub fn try_primed_assign(
    self: *ModelCompiler,
    work: *std.ArrayList(BranchWork),
    bw: BranchWork,
    cur_env: u32,
    lhs: NodeId,
    rhs: NodeId,
    rest: []const GoalItem,
) BtorError!bool {
    assert(lhs != invalid);
    assert(rhs != invalid);
    const vi = primed_var_of(self.env, lhs) orelse return false;
    var lowerer = try self.branch_lowerer(bw);
    lowerer.nxt_vars = bw.next_vals;
    const rv = try lowerer.lower(rhs, cur_env);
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
    cur_env: u32,
    lhs: NodeId,
    set_node: NodeId,
    rest: []const GoalItem,
) BtorError!bool {
    assert(lhs != invalid);
    assert(set_node != invalid);
    const vi = primed_var_of(self.env, lhs) orelse return false;
    const vm = self.schema.vars[vi];
    const fresh = try self.alloc_nondet_var_val(vm);
    self.has_nondet_input = true;
    var lowerer = try self.branch_lowerer(bw);
    const set_sv = try lowerer.lower(set_node, cur_env);
    const mem_ok = try lowerer.eval_in_set(fresh.val, set_sv, cur_env);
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
    assert(lowerer.env == self.env);
    switch (vm.kind) {
        .scalar => return self.coerce_scalar(lowerer, vm.scalar, sv),
        .function => {
            if (sv != .fcn or sv.fcn.keys.len != vm.fcn_keys.len) return error.Unsupported;
            const vals = try self.arena.alloc(SymVal, vm.fcn_keys.len);
            var g = self.b.one1;
            for (vm.fcn_keys, 0..) |k, i| {
                const j = (try find_val_index(&self.env.pool, sv.fcn.keys, k)) orelse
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
    assert(lowerer.env == self.env);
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
                const idx = (try find_val_index(&self.env.pool, dom.vals, cv)) orelse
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
            const m = (try lowerer.const_set_as_mask(sv, dom.vals)) orelse
                try lowerer.sym_set_to_mask(sv, dom.vals);
            const sv_out: SymVal = .{ .bv_set = .{ .nid = m, .vals = dom.vals } };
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
    assert(head.node != invalid);
    assert(head.env < self.env.cells.items.len);
    if (expr_has_prime(self.env, head.node)) {
        var next_bw = bw;
        const dlen = bw.deferred_primed.len;
        const darr = try self.arena.alloc(GoalItem, dlen + 1);
        @memcpy(darr[0..dlen], bw.deferred_primed);
        darr[dlen] = head;
        next_bw.deferred_primed = darr;
        next_bw.goals = rest;
        try work.append(self.arena, next_bw);
        return;
    }
    var lowerer = try self.branch_lowerer(bw);
    const cond = try lowerer.lower_bool(head.node, head.env);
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

fn primed_var_of(env: *const ModelEnv, nid: NodeId) ?u32 {
    assert(nid != invalid);
    assert(env.frozen);
    const e = env.node(nid);
    if (e != .op or e.op.kind != .prime) return null;
    const args = env.node_ids(e.op.args);
    if (args.len != 1) return null;
    const inner = env.node(args[0]);
    if (inner != .ident or inner.ident.module_alias != invalid) return null;
    return env.var_index.get(inner.ident.name);
}

fn expr_has_prime(env: *const ModelEnv, root: NodeId) bool {
    assert(root != invalid);
    assert(env.frozen);
    var stack: [128]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const e = env.node(stack[sp]);
        switch (e) {
            .op => |op| {
                if (op.kind == .prime or op.kind == .unchanged) return true;
                for (env.node_ids(op.args)) |a| {
                    if (sp < stack.len) {
                        stack[sp] = a;
                        sp += 1;
                    }
                }
            },
            .if_expr => |ie| {
                inline for (.{ ie.cond, ie.then_br, ie.else_br }) |c| {
                    if (sp < stack.len) {
                        stack[sp] = c;
                        sp += 1;
                    }
                }
            },
            .quant => |q| if (sp < stack.len) {
                stack[sp] = q.body;
                sp += 1;
            },
            .label => |lb| if (sp < stack.len) {
                stack[sp] = lb.body;
                sp += 1;
            },
            else => {},
        }
    }
    return false;
}
