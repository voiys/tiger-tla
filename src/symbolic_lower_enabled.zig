//! Lowerer: exact `ENABLED` encodings (huge exists bounds, conjunction consumption) over CoreIR.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const LinExpr = @import("symbolic_types.zig").LinExpr;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const SymValId = @import("symbolic_types.zig").SymValId;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_quant_expand = schema_mod.max_quant_expand;
const SymError = schema_mod.SymError;
const EnabledItem = Lowerer.EnabledItem;

pub fn step_enabled_exists(
    self: *Lowerer,
    it: EnabledItem,
    cur: []const SymValId,
    work: *std.ArrayList(EnabledItem),
    arms: *std.ArrayList(smt.Lit),
) SymError!void {
    const ir = &self.model.ir;
    assert(it.node < ir.tags.len);
    assert(ir.tags[it.node] == .quant_ex);
    assert(cur.len == self.model.var_count);
    const vsym = ir.a[it.node];
    const set_node = ir.b[it.node];
    const body = ir.c[it.node];
    const set_v = try self.lower_expr_with_bind(set_node, it.bind, cur, .both);
    var dom: std.ArrayList(ValueId) = .empty;
    defer dom.deinit(self.gpa);
    if (try self.extract_const_domain(set_v, &dom) and dom.items.len <= max_quant_expand) {
        if (self.last_def != smt.lit_true) return error.Unsupported;
        for (dom.items) |kv| {
            const ksym = try self.sym_from_const_value(kv);
            const bh = try self.push_bind(.{
                .kind = .val,
                .sym = vsym,
                .next = it.bind,
                .a = ksym,
            });
            try work.append(self.gpa, .{
                .node = body,
                .bind = bh,
                .guard = it.guard,
                .depth = it.depth + 1,
            });
        }
        return;
    }
    const g = try self.encode_huge_exists_enabled(vsym, set_v, body, it.bind, cur);
    try arms.append(self.gpa, try self.solver.mk_and(&.{ it.guard, g }));
}

pub fn init_huge_exists_bounds(
    self: *Lowerer,
    set_v: SymValId,
    lbs: *std.ArrayList(SymValId),
    ubs: *std.ArrayList(SymValId),
) SymError!void {
    assert(set_v < self.vals.items.len);
    assert(lbs.items.len == 0);
    assert(ubs.items.len == 0);
    switch (self.vals.items[set_v]) {
        .set_interval => |iv| {
            try lbs.append(self.gpa, iv.lo);
            try ubs.append(self.gpa, iv.hi);
        },
        .set_const => |sv| switch (self.pool.get(sv).tag) {
            .inf_nat => try lbs.append(self.gpa, try self.mk_int_const(0)),
            .inf_int => {},
            .interval => {
                const e = self.pool.get(sv);
                try lbs.append(self.gpa, try self.mk_int_const(e.i));
                const hi = self.pool.interval_hi(sv);
                try ubs.append(self.gpa, try self.mk_int_const(hi));
            },
            else => return error.Unsupported,
        },
        else => return error.Unsupported,
    }
}

pub fn consume_huge_exists_conj(
    self: *Lowerer,
    ci_node: ExprId,
    ci_bind: u32,
    cur: []const SymValId,
    assigned: []bool,
    dvar: smt.ArithVar,
    lbs: *std.ArrayList(SymValId),
    ubs: *std.ArrayList(SymValId),
    guards: *std.ArrayList(smt.Lit),
) SymError!void {
    assert(ci_node < self.model.ir.tags.len);
    assert(assigned.len == cur.len);
    const did_asgn = try self.try_consume_primed_assign(
        ci_node,
        ci_bind,
        cur,
        assigned,
        guards,
        dvar,
        lbs,
        ubs,
    );
    if (did_asgn) return;
    if (self.node_has_prime(ci_node, ci_bind)) return error.Unsupported;
    const ok = try self.try_extract_unit_bound(ci_node, ci_bind, cur, dvar, lbs, ubs, guards);
    if (!ok) return error.Unsupported;
}

pub fn encode_huge_exists_enabled(
    self: *Lowerer,
    vsym: SymId,
    set_v: SymValId,
    body: ExprId,
    bind_id: u32,
    cur: []const SymValId,
) SymError!smt.Lit {
    const ir = &self.model.ir;
    assert(body < ir.tags.len);
    assert(cur.len == self.model.var_count);
    assert(set_v < self.vals.items.len);
    if (self.last_def != smt.lit_true) return error.Unsupported;
    var lbs: std.ArrayList(SymValId) = .empty;
    defer lbs.deinit(self.gpa);
    var ubs: std.ArrayList(SymValId) = .empty;
    defer ubs.deinit(self.gpa);
    try self.init_huge_exists_bounds(set_v, &lbs, &ubs);
    var guards: std.ArrayList(smt.Lit) = .empty;
    defer guards.deinit(self.gpa);
    const assigned = try self.gpa.alloc(bool, self.model.var_count);
    defer self.gpa.free(assigned);
    @memset(assigned, false);
    const dvar = try self.solver.new_int();
    const dsym = try self.mk_int_var(dvar);
    const bh = try self.push_bind(.{ .kind = .val, .sym = vsym, .next = bind_id, .a = dsym });
    const ConjItem = struct { node: ExprId, bind: u32 };
    var stack: std.ArrayList(ConjItem) = .empty;
    defer stack.deinit(self.gpa);
    try stack.append(self.gpa, .{ .node = body, .bind = bh });
    var steps: u32 = 0;
    while (try expand_conj_step(self, ConjItem, &stack, &steps, 1024)) |ci| {
        try self.consume_huge_exists_conj(
            ci.node,
            ci.bind,
            cur,
            assigned,
            dvar,
            &lbs,
            &ubs,
            &guards,
        );
    }
    return self.finish_fm_bounds(lbs.items, ubs.items, &guards);
}

fn expand_conj_step(
    self: *Lowerer,
    Item: type,
    stack: *std.ArrayList(Item),
    steps: *u32,
    max_steps: u32,
) SymError!?Item {
    const ir = &self.model.ir;
    assert(max_steps > 0);
    assert(self.pool.consistent());
    while (stack.pop()) |ci| : (steps.* += 1) {
        if (steps.* >= max_steps) return error.Unsupported;
        if (try self.expand_enabled_def(ci.node, ci.bind)) |exp| {
            try stack.append(self.gpa, .{ .node = exp.node, .bind = exp.bind });
            continue;
        }
        if (ir.tags[ci.node] == .op and ir.op_of(ci.node) == .and_) {
            for (ir.ids_slice(ir.b[ci.node], ir.c[ci.node])) |a| {
                try stack.append(self.gpa, .{ .node = a, .bind = ci.bind });
            }
            continue;
        }
        return ci;
    }
    return null;
}

pub fn finish_fm_bounds(
    self: *Lowerer,
    lbs: []const SymValId,
    ubs: []const SymValId,
    guards: *std.ArrayList(smt.Lit),
) SymError!smt.Lit {
    assert(lbs.len < invalid);
    assert(ubs.len < invalid);
    assert(self.vals.items.len < invalid);
    for (lbs) |l| {
        const vl = self.vals.items[l].int_v;
        for (ubs) |u| {
            const vu = self.vals.items[u].int_v;
            const le = try self.solver.mk_le(
                self.lin_slice(vl),
                vl.offset,
                self.lin_slice(vu),
                vu.offset,
            );
            try guards.append(self.gpa, le);
        }
    }
    return self.solver.mk_and(guards.items);
}

pub fn solver_vars_unchanged(self: *const Lowerer, na: usize, nb: usize, nc: usize) bool {
    assert(na <= self.solver.orig_vars.items.len);
    assert(nb <= self.solver.vals.items.len);
    return self.solver.orig_vars.items.len == na and
        self.solver.vals.items.len == nb and
        self.solver.clauses.items.len == nc;
}

pub fn try_extract_unit_bound(
    self: *Lowerer,
    n: ExprId,
    bind_id: u32,
    cur: []const SymValId,
    dvar: smt.ArithVar,
    lbs: *std.ArrayList(SymValId),
    ubs: *std.ArrayList(SymValId),
    guards: *std.ArrayList(smt.Lit),
) SymError!bool {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    assert(cur.len == self.model.var_count);
    const na = self.solver.orig_vars.items.len;
    const nb = self.solver.vals.items.len;
    const nc = self.solver.clauses.items.len;
    const uses_d = self.expr_uses_var(n, bind_id, dvar);
    if (ir.tags[n] != .op) {
        if (uses_d) return false;
        const glit = try self.lower_pred_with_bind(n, bind_id, cur, .both);
        if (self.last_def != smt.lit_true) return false;
        try guards.append(self.gpa, glit);
        return true;
    }
    const k = ir.op_of(n);
    const args = ir.ids_slice(ir.b[n], ir.c[n]);
    if (args.len == 2 and (k == .lt or k == .le or k == .gt or k == .ge or k == .eq)) {
        const lv = try self.lower_expr_with_bind(args[0], bind_id, cur, .both);
        const ldef = self.last_def;
        const rv = try self.lower_expr_with_bind(args[1], bind_id, cur, .both);
        if (ldef != smt.lit_true or self.last_def != smt.lit_true) return false;
        if (uses_d and !self.solver_vars_unchanged(na, nb, nc)) return false;
        if (self.vals.items[lv] != .int_v or self.vals.items[rv] != .int_v) {
            if (k != .eq or uses_d) return false;
            try guards.append(self.gpa, try self.encode_eq(lv, rv));
            return true;
        }
        const diff_id = try self.lin_add_sub(
            self.vals.items[lv].int_v,
            self.vals.items[rv].int_v,
            true,
        );
        const diff = self.vals.items[diff_id].int_v;
        const dc = find_lin_coeff(self.lin_slice(diff), dvar);
        if (dc == 0) {
            const s = self.lin_slice(diff);
            const lit = switch (k) {
                .lt => try self.solver.mk_lt(s, diff.offset, &.{}, 0),
                .le => try self.solver.mk_le(s, diff.offset, &.{}, 0),
                .gt => try self.solver.mk_gt(s, diff.offset, &.{}, 0),
                .ge => try self.solver.mk_ge(s, diff.offset, &.{}, 0),
                .eq => try self.solver.mk_eq(s, diff.offset, &.{}, 0),
                else => unreachable,
            };
            try guards.append(self.gpa, lit);
            return true;
        }
        return self.push_unit_bound(diff, dc, k, dvar, lbs, ubs);
    }
    if (uses_d) return false;
    const glit = try self.lower_pred_with_bind(n, bind_id, cur, .both);
    if (self.last_def != smt.lit_true) return false;
    try guards.append(self.gpa, glit);
    return true;
}

pub fn push_unit_bound(
    self: *Lowerer,
    diff: LinExpr,
    dc: i128,
    k: CoreOp,
    dvar: smt.ArithVar,
    lbs: *std.ArrayList(SymValId),
    ubs: *std.ArrayList(SymValId),
) SymError!bool {
    assert(dc != 0);
    assert(k == .lt or k == .le or k == .gt or k == .ge or k == .eq);
    if (dc != 1 and dc != -1) return false;
    const rest = try self.lin_without_var(diff, dvar);
    const neg_rest = try self.lin_scale(self.vals.items[rest].int_v, -1);
    const rhs_val = if (dc == 1) neg_rest else rest;
    const strict_up = (dc == 1 and k == .lt) or (dc == -1 and k == .gt);
    const strict_lo = (dc == 1 and k == .gt) or (dc == -1 and k == .lt);
    const is_up = (dc == 1 and (k == .le or k == .lt or k == .eq)) or
        (dc == -1 and (k == .ge or k == .gt or k == .eq));
    const is_lo = (dc == 1 and (k == .ge or k == .gt or k == .eq)) or
        (dc == -1 and (k == .le or k == .lt or k == .eq));
    if (is_up) {
        const bound = if (strict_up)
            try self.lin_add_sub(self.vals.items[rhs_val].int_v, .{ .offset = 1 }, true)
        else
            rhs_val;
        try ubs.append(self.gpa, bound);
    }
    if (is_lo) {
        const bound = if (strict_lo)
            try self.lin_add_sub(self.vals.items[rhs_val].int_v, .{ .offset = 1 }, false)
        else
            rhs_val;
        try lbs.append(self.gpa, bound);
    }
    return true;
}

pub fn find_lin_coeff(terms: []const smt.LinTerm, target: smt.ArithVar) i128 {
    assert(terms.len < invalid);
    for (terms) |t| {
        if (t.var_id == target) return t.coeff;
    }
    return 0;
}

pub fn lin_without_var(self: *Lowerer, e: LinExpr, target: smt.ArithVar) SymError!SymValId {
    assert(@as(usize, e.start) + e.len <= self.lin_terms.items.len);
    try self.lin_terms.ensureUnusedCapacity(self.gpa, e.len);
    const start: u32 = @intCast(self.lin_terms.items.len);
    for (self.lin_slice(e)) |t| {
        if (t.var_id != target) self.lin_terms.appendAssumeCapacity(t);
    }
    const len: u32 = @intCast(self.lin_terms.items.len - start);
    return self.add_val(.{ .int_v = .{ .offset = e.offset, .start = start, .len = len } });
}

pub fn expr_uses_var(self: *Lowerer, n: ExprId, bind_id: u32, dvar: smt.ArithVar) bool {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    assert(self.binds.items.len < invalid);
    var cur = bind_id;
    var vsym: SymId = invalid;
    while (cur != invalid) {
        const b = self.binds.items[cur];
        if (b.kind == .val and self.vals.items[b.a] == .int_v) {
            const le = self.vals.items[b.a].int_v;
            if (le.len == 1 and self.lin_terms.items[le.start].var_id == dvar) {
                vsym = b.sym;
                break;
            }
        }
        cur = b.next;
    }
    if (vsym == invalid) return false;
    var stack: [64]ExprId = undefined;
    var sp: usize = 1;
    stack[0] = n;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 512) return true;
        sp -= 1;
        const e = stack[sp];
        switch (ir.tags[e]) {
            .int_lit, .bool_lit, .str_lit, .const_val, .state_var => {},
            .local_ref => {
                const sym = ir.a[e];
                if (sym == vsym) return true;
                const lb = if (bind_id != invalid) self.lookup_bind(bind_id, sym) else null;
                if (lb != null and lb.?.kind != .val) return true;
            },
            .op => for (ir.ids_slice(ir.b[e], ir.c[e])) |a| {
                if (sp >= stack.len) return true;
                stack[sp] = a;
                sp += 1;
            },
            .builtin_call => for (ir.ids_slice(ir.b[e], ir.c[e])) |a| {
                if (sp >= stack.len) return true;
                stack[sp] = a;
                sp += 1;
            },
            else => return true,
        }
    }
    return false;
}

pub fn encode_conj_enabled(
    self: *Lowerer,
    root: ExprId,
    bind0: u32,
    cur: []const SymValId,
) SymError!smt.Lit {
    assert(root < self.model.ir.tags.len);
    assert(cur.len == self.model.var_count);
    var guards: std.ArrayList(smt.Lit) = .empty;
    defer guards.deinit(self.gpa);
    const assigned = try self.gpa.alloc(bool, self.model.var_count);
    defer self.gpa.free(assigned);
    @memset(assigned, false);
    const Item = struct { node: ExprId, bind: u32 };
    var stack: std.ArrayList(Item) = .empty;
    defer stack.deinit(self.gpa);
    try stack.append(self.gpa, .{ .node = root, .bind = bind0 });
    var steps: u32 = 0;
    while (try expand_conj_step(self, Item, &stack, &steps, 2048)) |it| {
        const did_asgn = try self.try_consume_primed_assign(
            it.node,
            it.bind,
            cur,
            assigned,
            &guards,
            null,
            null,
            null,
        );
        if (did_asgn) continue;
        if (self.node_has_prime(it.node, it.bind)) return error.Unsupported;
        const glit = try self.lower_pred_with_bind(it.node, it.bind, cur, .both);
        if (self.last_def != smt.lit_true) return error.Unsupported;
        try guards.append(self.gpa, glit);
    }
    return self.solver.mk_and(guards.items);
}

pub fn try_consume_primed_assign(
    self: *Lowerer,
    n: ExprId,
    bind_id: u32,
    cur: []const SymValId,
    assigned: []bool,
    guards: *std.ArrayList(smt.Lit),
    dvar_opt: ?smt.ArithVar,
    lbs_opt: ?*std.ArrayList(SymValId),
    ubs_opt: ?*std.ArrayList(SymValId),
) SymError!bool {
    const ir = &self.model.ir;
    assert(n < ir.tags.len);
    assert(assigned.len == self.model.var_count);
    assert((dvar_opt == null) == (lbs_opt == null));
    if (ir.tags[n] != .op) return false;
    const k = ir.op_of(n);
    const args = ir.ids_slice(ir.b[n], ir.c[n]);
    if (k == .eq and args.len == 2) {
        return self.try_consume_primed_eq(args, bind_id, cur, assigned, dvar_opt);
    }
    if (k == .in_set and args.len == 2) {
        if (self.primed_var_index(args[0])) |vi| {
            if (self.node_has_prime(args[1], bind_id)) return error.Unsupported;
            if (assigned[vi]) return error.Unsupported;
            assigned[vi] = true;
            return try self.consume_primed_in_set(
                args[1],
                bind_id,
                cur,
                guards,
                dvar_opt,
                lbs_opt,
                ubs_opt,
            );
        }
    }
    return false;
}

pub fn try_consume_primed_eq(
    self: *Lowerer,
    args: []const ExprId,
    bind_id: u32,
    cur: []const SymValId,
    assigned: []bool,
    dvar_opt: ?smt.ArithVar,
) SymError!bool {
    assert(args.len == 2);
    assert(assigned.len == self.model.var_count);
    const side: ?struct { vi: u32, rhs: ExprId } =
        if (self.primed_var_index(args[0])) |vi|
            .{ .vi = vi, .rhs = args[1] }
        else if (self.primed_var_index(args[1])) |vi|
            .{ .vi = vi, .rhs = args[0] }
        else
            null;
    const s = side orelse return false;
    if (self.node_has_prime(s.rhs, bind_id)) return error.Unsupported;
    if (assigned[s.vi]) return error.Unsupported;
    assigned[s.vi] = true;
    if (dvar_opt) |dvar| {
        if (self.expr_uses_var(s.rhs, bind_id, dvar)) {
            const na = self.solver.orig_vars.items.len;
            const nb = self.solver.vals.items.len;
            const nc = self.solver.clauses.items.len;
            _ = try self.lower_expr_with_bind(s.rhs, bind_id, cur, .both);
            if (self.last_def != smt.lit_true or !self.solver_vars_unchanged(na, nb, nc)) {
                return error.Unsupported;
            }
        }
    }
    return true;
}

pub fn consume_primed_in_set(
    self: *Lowerer,
    set_node: ExprId,
    bind_id: u32,
    cur: []const SymValId,
    guards: *std.ArrayList(smt.Lit),
    dvar_opt: ?smt.ArithVar,
    lbs_opt: ?*std.ArrayList(SymValId),
    ubs_opt: ?*std.ArrayList(SymValId),
) SymError!bool {
    assert(set_node < self.model.ir.tags.len);
    assert((dvar_opt == null) == (ubs_opt == null));
    const na = self.solver.orig_vars.items.len;
    const nb = self.solver.vals.items.len;
    const nc = self.solver.clauses.items.len;
    const set_v = try self.lower_expr_with_bind(set_node, bind_id, cur, .both);
    if (self.last_def != smt.lit_true) return error.Unsupported;
    const dvar = dvar_opt orelse {
        try guards.append(self.gpa, try self.encode_set_nonempty(set_v));
        return true;
    };
    if (!self.expr_uses_var(set_node, bind_id, dvar)) {
        if (!self.solver_vars_unchanged(na, nb, nc)) return error.Unsupported;
        try guards.append(self.gpa, try self.encode_set_nonempty(set_v));
        return true;
    }
    if (!self.solver_vars_unchanged(na, nb, nc)) return error.Unsupported;
    if (self.vals.items[set_v] != .set_interval) return error.Unsupported;
    const iv = self.vals.items[set_v].set_interval;
    if (self.vals.items[iv.lo] != .int_v or self.vals.items[iv.hi] != .int_v) {
        return error.Unsupported;
    }
    const diff_id = try self.lin_add_sub(
        self.vals.items[iv.lo].int_v,
        self.vals.items[iv.hi].int_v,
        true,
    );
    const diff = self.vals.items[diff_id].int_v;
    const dc = find_lin_coeff(self.lin_slice(diff), dvar);
    if (dc == 0) {
        const le = try self.solver.mk_le(self.lin_slice(diff), diff.offset, &.{}, 0);
        try guards.append(self.gpa, le);
        return true;
    }
    if (!try self.push_unit_bound(diff, dc, .le, dvar, lbs_opt.?, ubs_opt.?)) {
        return error.Unsupported;
    }
    return true;
}

pub fn encode_set_nonempty(self: *Lowerer, set_id: SymValId) SymError!smt.Lit {
    assert(set_id < self.vals.items.len);
    return switch (self.vals.items[set_id]) {
        .set_const => |sv| if (self.pool.is_definitely_nonempty(sv))
            smt.lit_true
        else if (self.pool.known_size(sv) == 0)
            smt.lit_false
        else
            return error.Unsupported,
        .set_interval => |iv| blk: {
            const lo = self.vals.items[iv.lo].int_v;
            const hi = self.vals.items[iv.hi].int_v;
            break :blk try self.solver.mk_le(
                self.lin_slice(lo),
                lo.offset,
                self.lin_slice(hi),
                hi.offset,
            );
        },
        .set_enum => |r| if (r.len > 0) smt.lit_true else smt.lit_false,
        else => error.Unsupported,
    };
}
