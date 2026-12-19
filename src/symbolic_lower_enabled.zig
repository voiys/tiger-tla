//! Lowerer: exact `ENABLED` encodings (huge exists bounds, conjunction consumption).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const schema_mod = @import("symbolic_schema.zig");
const smt = @import("smt.zig");
const value = @import("value.zig");

const LinExpr = @import("symbolic_types.zig").LinExpr;
const Lowerer = @import("symbolic_lower.zig").Lowerer;
const SymValId = @import("symbolic_types.zig").SymValId;
const StrId = intern.StrId;
const NodeId = ast.NodeId;
const ValueId = value.ValueId;
const invalid = schema_mod.invalid;
const max_quant_expand = schema_mod.max_quant_expand;
const SymError = schema_mod.SymError;
const EnabledItem = Lowerer.EnabledItem;

pub fn step_enabled_exists(
    self: *Lowerer,
    q: anytype,
    it: EnabledItem,
    cur: []const SymValId,
    work: *std.ArrayList(EnabledItem),
    arms: *std.ArrayList(smt.Lit),
) SymError!void {
    assert(it.node != invalid);
    assert(cur.len == self.env.var_count());
    if (q.is_forall) return error.Unsupported;
    const bs = ast.AstStore.get_slice(ast.Bound, &self.env.store.bounds, q.bounds);
    if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or bs[0].set_node == invalid) {
        return error.Unsupported;
    }
    const set_v = try self.lower_expr_with_bind(bs[0].set_node, it.env, it.bind, cur, .both);
    var dom: std.ArrayList(ValueId) = .empty;
    defer dom.deinit(self.gpa);
    if (try self.extract_const_domain(set_v, &dom) and dom.items.len <= max_quant_expand) {
        if (self.last_def != smt.lit_true) return error.Unsupported;
        const vname = self.env.str_ids(bs[0].names)[0];
        for (dom.items) |kv| {
            const ksym = try self.sym_from_const_value(kv);
            const bh = try self.push_bind(.{
                .kind = .val,
                .name = vname,
                .next = it.bind,
                .a = ksym,
            });
            try work.append(self.gpa, .{
                .node = q.body,
                .env = it.env,
                .bind = bh,
                .guard = it.guard,
                .depth = it.depth + 1,
            });
        }
        return;
    }
    const g = try self.encode_huge_exists_enabled(bs[0], set_v, q.body, it.env, it.bind, cur);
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
        .set_const => |sv| switch (self.env.pool.get(sv).tag) {
            .inf_nat => try lbs.append(self.gpa, try self.mk_int_const(0)),
            .inf_int => {},
            .interval => {
                const e = self.env.pool.get(sv);
                try lbs.append(self.gpa, try self.mk_int_const(e.i));
                const hi = self.env.pool.interval_hi(sv);
                try ubs.append(self.gpa, try self.mk_int_const(hi));
            },
            else => return error.Unsupported,
        },
        else => return error.Unsupported,
    }
}

pub fn consume_huge_exists_conj(
    self: *Lowerer,
    ci_node: NodeId,
    ci_env: u32,
    ci_bind: u32,
    cur: []const SymValId,
    assigned: []bool,
    dvar: smt.ArithVar,
    lbs: *std.ArrayList(SymValId),
    ubs: *std.ArrayList(SymValId),
    guards: *std.ArrayList(smt.Lit),
) SymError!void {
    assert(ci_node != invalid);
    assert(assigned.len == cur.len);
    const did_asgn = try self.try_consume_primed_assign(
        ci_node,
        ci_env,
        ci_bind,
        cur,
        assigned,
        guards,
        dvar,
        lbs,
        ubs,
    );
    if (did_asgn) return;
    if (self.node_has_prime(ci_node, ci_env, ci_bind)) return error.Unsupported;
    const ok = try self.try_extract_unit_bound(
        ci_node,
        ci_env,
        ci_bind,
        cur,
        dvar,
        lbs,
        ubs,
        guards,
    );
    if (!ok) return error.Unsupported;
}

pub fn encode_huge_exists_enabled(
    self: *Lowerer,
    b0: ast.Bound,
    set_v: SymValId,
    body: NodeId,
    env_id: u32,
    bind_id: u32,
    cur: []const SymValId,
) SymError!smt.Lit {
    assert(body != invalid);
    assert(cur.len == self.env.var_count());
    assert(set_v < self.vals.items.len);
    if (self.last_def != smt.lit_true) return error.Unsupported;
    const vname = self.env.str_ids(b0.names)[0];
    var lbs: std.ArrayList(SymValId) = .empty;
    defer lbs.deinit(self.gpa);
    var ubs: std.ArrayList(SymValId) = .empty;
    defer ubs.deinit(self.gpa);
    try self.init_huge_exists_bounds(set_v, &lbs, &ubs);
    var guards: std.ArrayList(smt.Lit) = .empty;
    defer guards.deinit(self.gpa);
    const assigned = try self.gpa.alloc(bool, self.env.var_count());
    defer self.gpa.free(assigned);
    @memset(assigned, false);
    const dvar = try self.solver.new_int();
    const dsym = try self.mk_int_var(dvar);
    const bh = try self.push_bind(.{ .kind = .val, .name = vname, .next = bind_id, .a = dsym });
    const ConjItem = struct { node: NodeId, env: u32, bind: u32 };
    var stack: std.ArrayList(ConjItem) = .empty;
    defer stack.deinit(self.gpa);
    try stack.append(self.gpa, .{ .node = body, .env = env_id, .bind = bh });
    var steps: u32 = 0;
    while (stack.pop()) |ci| : (steps += 1) {
        if (steps >= 1024) return error.Unsupported;
        if (try self.expand_enabled_def(ci.node, ci.env, ci.bind)) |exp| {
            try stack.append(self.gpa, .{ .node = exp.node, .env = exp.env, .bind = exp.bind });
            continue;
        }
        const e = self.env.node(ci.node);
        if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
            for (self.env.node_ids(e.op.args)) |a| {
                try stack.append(self.gpa, .{ .node = a, .env = ci.env, .bind = ci.bind });
            }
            continue;
        }
        try self.consume_huge_exists_conj(
            ci.node,
            ci.env,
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
    n: NodeId,
    env_id: u32,
    bind_id: u32,
    cur: []const SymValId,
    dvar: smt.ArithVar,
    lbs: *std.ArrayList(SymValId),
    ubs: *std.ArrayList(SymValId),
    guards: *std.ArrayList(smt.Lit),
) SymError!bool {
    assert(n != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(cur.len == self.env.var_count());
    const na = self.solver.orig_vars.items.len;
    const nb = self.solver.vals.items.len;
    const nc = self.solver.clauses.items.len;
    const uses_d = self.expr_uses_var(n, env_id, bind_id, dvar);
    const e = self.env.node(n);
    if (e != .op) {
        if (uses_d) return false;
        const glit = try self.lower_pred_with_bind(n, env_id, bind_id, cur, .both);
        if (self.last_def != smt.lit_true) return false;
        try guards.append(self.gpa, glit);
        return true;
    }
    const k = e.op.kind;
    const args = self.env.node_ids(e.op.args);
    if (args.len == 2 and (k == .lt or k == .le or k == .gt or k == .ge or k == .eq)) {
        const lv = try self.lower_expr_with_bind(args[0], env_id, bind_id, cur, .both);
        const ldef = self.last_def;
        const rv = try self.lower_expr_with_bind(args[1], env_id, bind_id, cur, .both);
        if (ldef != smt.lit_true or self.last_def != smt.lit_true) return false;
        if (uses_d and !self.solver_vars_unchanged(na, nb, nc)) return false;
        if (self.vals.items[lv] != .int_v or self.vals.items[rv] != .int_v) {
            if (k != .eq or uses_d) return false;
            try guards.append(self.gpa, try self.encode_eq(lv, rv));
            return true;
        }
        const lv_i = self.vals.items[lv].int_v;
        const rv_i = self.vals.items[rv].int_v;
        const diff_id = try self.lin_add_sub(lv_i, rv_i, true);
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
    const glit = try self.lower_pred_with_bind(n, env_id, bind_id, cur, .both);
    if (self.last_def != smt.lit_true) return false;
    try guards.append(self.gpa, glit);
    return true;
}

pub fn push_unit_bound(
    self: *Lowerer,
    diff: LinExpr,
    dc: i128,
    k: ast.OpKind,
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

pub fn expr_uses_var(
    self: *Lowerer,
    n: NodeId,
    env_id: u32,
    bind_id: u32,
    dvar: smt.ArithVar,
) bool {
    assert(n != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.binds.items.len < invalid);
    // Conservative check: check if `dvar` is referenced in `bind_id` and `n` mentions its name.
    var cur = bind_id;
    var vname: StrId = invalid;
    while (cur != invalid) {
        const b = self.binds.items[cur];
        if (b.kind == .val and self.vals.items[b.a] == .int_v) {
            const le = self.vals.items[b.a].int_v;
            if (le.len == 1 and self.lin_terms.items[le.start].var_id == dvar) {
                vname = b.name;
                break;
            }
        }
        cur = b.next;
    }
    if (vname == invalid) return false;
    var stack: [64]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = n;
    var steps: u32 = 0;
    while (sp > 0) : (steps += 1) {
        if (steps >= 512) return true;
        sp -= 1;
        switch (self.env.node(stack[sp])) {
            .int_lit, .bool_lit, .str_lit => {},
            .ident => |id| if (id.module_alias == invalid) {
                if (id.name == vname) return true;
                const lb = if (bind_id != invalid) self.lookup_bind(bind_id, id.name) else null;
                if (lb != null and lb.?.kind != .val) return true;
            },
            .op => |o| for (self.env.node_ids(o.args)) |a| {
                if (sp >= stack.len) return true;
                stack[sp] = a;
                sp += 1;
            },
            .apply => |ap| {
                if (ap.module_alias == invalid and bind_id != invalid and
                    self.lookup_bind(bind_id, ap.op_name) != null) return true;
                for (self.env.node_ids(ap.args)) |a| {
                    if (sp >= stack.len) return true;
                    stack[sp] = a;
                    sp += 1;
                }
            },
            else => return true,
        }
    }
    return false;
}

pub fn encode_conj_enabled(
    self: *Lowerer,
    root: NodeId,
    env0: u32,
    bind0: u32,
    cur: []const SymValId,
) SymError!smt.Lit {
    assert(root != invalid);
    assert(cur.len == self.env.var_count());
    var guards: std.ArrayList(smt.Lit) = .empty;
    defer guards.deinit(self.gpa);
    const assigned = try self.gpa.alloc(bool, self.env.var_count());
    defer self.gpa.free(assigned);
    @memset(assigned, false);
    const Item = struct { node: NodeId, env: u32, bind: u32 };
    var stack: std.ArrayList(Item) = .empty;
    defer stack.deinit(self.gpa);
    try stack.append(self.gpa, .{ .node = root, .env = env0, .bind = bind0 });
    var steps: u32 = 0;
    while (stack.pop()) |it| : (steps += 1) {
        if (steps >= 2048) return error.Unsupported;
        if (try self.expand_enabled_def(it.node, it.env, it.bind)) |exp| {
            try stack.append(self.gpa, .{ .node = exp.node, .env = exp.env, .bind = exp.bind });
            continue;
        }
        const e = self.env.node(it.node);
        if (e == .label) {
            try stack.append(
                self.gpa,
                .{ .node = e.label.body, .env = it.env, .bind = it.bind },
            );
            continue;
        }
        if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
            for (self.env.node_ids(e.op.args)) |a| {
                try stack.append(self.gpa, .{ .node = a, .env = it.env, .bind = it.bind });
            }
            continue;
        }
        const did_asgn = try self.try_consume_primed_assign(
            it.node,
            it.env,
            it.bind,
            cur,
            assigned,
            &guards,
            null,
            null,
            null,
        );
        if (did_asgn) continue;
        if (self.node_has_prime(it.node, it.env, it.bind)) return error.Unsupported;
        const glit = try self.lower_pred_with_bind(it.node, it.env, it.bind, cur, .both);
        if (self.last_def != smt.lit_true) return error.Unsupported;
        try guards.append(self.gpa, glit);
    }
    return self.solver.mk_and(guards.items);
}

pub fn try_consume_primed_assign(
    self: *Lowerer,
    n: NodeId,
    env_id: u32,
    bind_id: u32,
    cur: []const SymValId,
    assigned: []bool,
    guards: *std.ArrayList(smt.Lit),
    dvar_opt: ?smt.ArithVar,
    lbs_opt: ?*std.ArrayList(SymValId),
    ubs_opt: ?*std.ArrayList(SymValId),
) SymError!bool {
    assert(n != invalid);
    assert(assigned.len == self.env.var_count());
    assert((dvar_opt == null) == (lbs_opt == null));
    const e = self.env.node(n);
    if (e != .op) return false;
    const args = self.env.node_ids(e.op.args);
    if (e.op.kind == .unchanged and args.len == 1) {
        var vars_buf: [64]u8 = undefined;
        const len = (self.env.resolve_unchanged_vars(args[0], env_id, &vars_buf) catch
            return error.Unsupported) orelse return error.Unsupported;
        for (vars_buf[0..len]) |vi| {
            if (assigned[vi]) return error.Unsupported;
            assigned[vi] = true;
        }
        return true;
    }
    if (e.op.kind == .eq and args.len == 2) {
        return self.try_consume_primed_eq(args, env_id, bind_id, cur, assigned, dvar_opt);
    }
    if (e.op.kind == .in_set and args.len == 2) {
        if (try self.primed_var_index(args[0], env_id)) |vi| {
            if (self.node_has_prime(args[1], env_id, bind_id)) return error.Unsupported;
            if (assigned[vi]) return error.Unsupported;
            assigned[vi] = true;
            return try self.consume_primed_in_set(
                args[1],
                env_id,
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
    args: []const NodeId,
    env_id: u32,
    bind_id: u32,
    cur: []const SymValId,
    assigned: []bool,
    dvar_opt: ?smt.ArithVar,
) SymError!bool {
    assert(args.len == 2);
    assert(assigned.len == self.env.var_count());
    const side: ?struct { vi: u32, rhs: NodeId } =
        if (try self.primed_var_index(args[0], env_id)) |vi|
            .{ .vi = vi, .rhs = args[1] }
        else if (try self.primed_var_index(args[1], env_id)) |vi|
            .{ .vi = vi, .rhs = args[0] }
        else
            null;
    const s = side orelse return false;
    if (self.node_has_prime(s.rhs, env_id, bind_id)) return error.Unsupported;
    if (assigned[s.vi]) return error.Unsupported;
    assigned[s.vi] = true;
    if (dvar_opt) |dvar| {
        if (self.expr_uses_var(s.rhs, env_id, bind_id, dvar)) {
            const na = self.solver.orig_vars.items.len;
            const nb = self.solver.vals.items.len;
            const nc = self.solver.clauses.items.len;
            _ = try self.lower_expr_with_bind(s.rhs, env_id, bind_id, cur, .both);
            if (self.last_def != smt.lit_true or !self.solver_vars_unchanged(na, nb, nc)) {
                return error.Unsupported;
            }
        }
    }
    return true;
}

pub fn consume_primed_in_set(
    self: *Lowerer,
    set_node: NodeId,
    env_id: u32,
    bind_id: u32,
    cur: []const SymValId,
    guards: *std.ArrayList(smt.Lit),
    dvar_opt: ?smt.ArithVar,
    lbs_opt: ?*std.ArrayList(SymValId),
    ubs_opt: ?*std.ArrayList(SymValId),
) SymError!bool {
    assert(set_node != invalid);
    assert(env_id < self.env.cells.items.len);
    assert((dvar_opt == null) == (ubs_opt == null));
    const na = self.solver.orig_vars.items.len;
    const nb = self.solver.vals.items.len;
    const nc = self.solver.clauses.items.len;
    const set_v = try self.lower_expr_with_bind(set_node, env_id, bind_id, cur, .both);
    if (self.last_def != smt.lit_true) return error.Unsupported;
    const dvar = dvar_opt orelse {
        try guards.append(self.gpa, try self.encode_set_nonempty(set_v));
        return true;
    };
    if (!self.expr_uses_var(set_node, env_id, bind_id, dvar)) {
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
    const lo_i = self.vals.items[iv.lo].int_v;
    const hi_i = self.vals.items[iv.hi].int_v;
    const diff_id = try self.lin_add_sub(lo_i, hi_i, true);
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
        .set_const => |sv| if (self.env.pool.is_definitely_nonempty(sv))
            smt.lit_true
        else if (self.env.pool.known_size(sv) == 0)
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
