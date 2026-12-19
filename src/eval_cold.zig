//! Cold matchers of `eval.zig` behind prefix pruning of function-valued bounds: the per-cell
//! range filter and the monotone and sum conjuncts. Free functions over `self: anytype`
//! (`*ModelEnv`) so `eval_cold.zig` never imports `eval.zig`. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const AstStore = ast.AstStore;
const ValueId = value.ValueId;
const Error = value.Error;
const invalid = intern.invalid_id;
const none = value.none;

/// The payload of `r`, or null when it failed for a reason other than running out of memory
/// (returned as is): for probes that read a failed evaluation as "no".
pub fn or_oom(r: anytype) error{OutOfMemory}!?@typeInfo(@TypeOf(r)).error_union.payload {
    return r catch |err| switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => null,
    };
}

const CellAtomKind = enum(u8) { card_cmp, val_cmp, in_set, not_in_set, subseteq };
const CellAtom = struct {
    kind: CellAtomKind,
    op: ast.OpKind = .eq,
    rhs: ValueId = none,
};

pub fn match_per_cell_filter(
    self: anytype,
    dom: ValueId,
    rng: ValueId,
    f_name: StrId,
    conj: NodeId,
    env: u32,
) Error!ValueId {
    assert(dom != none);
    assert(rng != none);
    assert(conj != invalid);
    const q = switch (self.node(conj)) {
        .quant => |qu| qu,
        else => return none,
    };
    if (!q.is_forall or q.bounds.len != 1) return none;
    const b = self.bound_at(q.bounds.start);
    if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return none;
    const x_name = self.str_ids(b.names)[0];
    if (x_name == f_name) return none;
    const d_val = (try self.eval_const_simple(b.set_node, env)) orelse return none;
    if (!self.pool.is_set(d_val)) return none;
    const same = (try or_oom(self.pool.value_eq(d_val, dom))) orelse return none;
    if (!same) return none;
    const rng_sz = self.pool.known_size(rng);
    if (rng_sz <= 0 or rng_sz > 65536) return none;
    var atoms: [8]CellAtom = undefined;
    const n_atoms = (try extract_cell_atoms(self, q.body, f_name, x_name, env, &atoms)) orelse {
        return none;
    };
    if (n_atoms == 0) return none;
    const r_enum = try self.pool.elems(rng);
    const m = self.pool.get(r_enum).n;
    var kept: std.ArrayList(ValueId) = .empty;
    defer kept.deinit(self.gpa);
    var j: u32 = 0;
    while (j < m) : (j += 1) {
        const v = self.pool.kid(r_enum, j);
        const ok = (try eval_cell_atoms(self, atoms[0..n_atoms], v)) orelse return none;
        if (ok) try kept.append(self.gpa, v);
    }
    return try self.pool.mk_set_sorted(.scratch, kept.items);
}

fn extract_cell_atoms(
    self: anytype,
    body: NodeId,
    f_name: StrId,
    x_name: StrId,
    env: u32,
    out: *[8]CellAtom,
) error{OutOfMemory}!?usize {
    assert(body != invalid);
    assert(f_name != x_name);
    var conjs: [32]NodeId = undefined;
    const nc = self.flatten_conjs(body, &conjs);
    if (nc == 0 or nc > out.len) return null;
    for (conjs[0..nc], 0..) |cj, i| {
        out[i] = (try match_cell_atom(self, cj, f_name, x_name, env)) orelse return null;
    }
    return nc;
}

fn match_cell_atom(
    self: anytype,
    n: NodeId,
    f_name: StrId,
    x_name: StrId,
    env: u32,
) error{OutOfMemory}!?CellAtom {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    assert(f_name != x_name);
    const o = switch (self.node(n)) {
        .op => |op| op,
        else => return null,
    };
    const args = self.node_ids(o.args);
    if (args.len != 2) return null;
    switch (o.kind) {
        .in_set, .not_in_set, .subseteq => {
            if (!self.is_fcn_at(args[0], f_name, x_name)) return null;
            const s = (try self.eval_const_simple(args[1], env)) orelse return null;
            if (!self.pool.is_set(s) or self.pool.tag(s) == .filter_set) return null;
            const k: CellAtomKind = switch (o.kind) {
                .in_set => .in_set,
                .not_in_set => .not_in_set,
                else => .subseteq,
            };
            return .{ .kind = k, .rhs = s };
        },
        .eq, .ne, .lt, .le, .gt, .ge => {
            if (try is_card_of_fcn(self, args[0], f_name, x_name, env)) {
                const rv = (try self.eval_const_simple(args[1], env)) orelse return null;
                if (self.pool.tag(rv) != .int_v) return null;
                return .{ .kind = .card_cmp, .op = o.kind, .rhs = rv };
            }
            if (try is_card_of_fcn(self, args[1], f_name, x_name, env)) {
                const lv = (try self.eval_const_simple(args[0], env)) orelse return null;
                if (self.pool.tag(lv) != .int_v) return null;
                return .{ .kind = .card_cmp, .op = flip_cmp(o.kind), .rhs = lv };
            }
            if (self.is_fcn_at(args[0], f_name, x_name)) {
                const rv = (try self.eval_const_simple(args[1], env)) orelse return null;
                return .{ .kind = .val_cmp, .op = o.kind, .rhs = rv };
            }
            if (self.is_fcn_at(args[1], f_name, x_name)) {
                const lv = (try self.eval_const_simple(args[0], env)) orelse return null;
                return .{ .kind = .val_cmp, .op = flip_cmp(o.kind), .rhs = lv };
            }
            return null;
        },
        else => return null,
    }
}

fn is_card_of_fcn(
    self: anytype,
    n: NodeId,
    f_name: StrId,
    x_name: StrId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(n != invalid);
    assert(env < self.cells.items.len);
    assert(f_name != x_name);
    const ap = switch (self.node(n)) {
        .apply => |a| a,
        else => return false,
    };
    const args = self.node_ids(ap.args);
    if (args.len != 1 or !self.is_fcn_at(args[0], f_name, x_name)) return false;
    const ref = self.resolve_ref(ap.op_name, ap.module_alias, env, args);
    const res = (try or_oom(ref)) orelse return false;
    return res.kind == .builtin and stdlib.table[res.builtin].info.id == .cardinality;
}

fn flip_cmp(op: ast.OpKind) ast.OpKind {
    assert(op == .eq or op == .ne or op == .lt or op == .le or op == .gt or op == .ge);
    assert(op != .add);
    return switch (op) {
        .lt => .gt,
        .le => .ge,
        .gt => .lt,
        .ge => .le,
        else => op,
    };
}

fn eval_cell_atoms(
    self: anytype,
    atoms: []const CellAtom,
    v: ValueId,
) error{OutOfMemory}!?bool {
    assert(atoms.len > 0);
    assert(v != none);
    const err_len = self.pool.err_msg.items.len;
    defer self.pool.restore_err_len(err_len);
    for (atoms) |a| {
        const ok = switch (a.kind) {
            .card_cmp => blk: {
                if (!self.pool.is_set(v)) return null;
                const sz = self.pool.known_size(v);
                if (sz < 0) return null;
                const rhs = self.pool.int_of(a.rhs);
                break :blk cmp_order(std.math.order(sz, rhs), a.op);
            },
            .val_cmp => blk: {
                if (a.op == .eq or a.op == .ne) {
                    const eq_r = or_oom(self.pool.value_eq(v, a.rhs));
                    const eq = (try eq_r) orelse return null;
                    break :blk if (a.op == .eq) eq else !eq;
                }
                if (self.pool.tag(v) != .int_v or self.pool.tag(a.rhs) != .int_v) return null;
                const ord = std.math.order(self.pool.int_of(v), self.pool.int_of(a.rhs));
                break :blk cmp_order(ord, a.op);
            },
            .in_set => (try or_oom(self.pool.contains(a.rhs, v))) orelse return null,
            .not_in_set => !((try or_oom(self.pool.contains(a.rhs, v))) orelse return null),
            .subseteq => blk: {
                const sub_r = or_oom(stdlib.subseteq(&self.pool, v, a.rhs));
                const res = (try sub_r) orelse return null;
                break :blk self.pool.bool_of(res);
            },
        };
        if (!ok) return false;
    }
    return true;
}

fn cmp_order(ord: std.math.Order, op: ast.OpKind) bool {
    assert(op == .eq or op == .ne or op == .lt or op == .le or op == .gt or op == .ge);
    assert(ord == .lt or ord == .eq or ord == .gt);
    return switch (op) {
        .eq => ord == .eq,
        .ne => ord != .eq,
        .lt => ord == .lt,
        .le => ord != .gt,
        .gt => ord == .gt,
        .ge => ord != .lt,
        else => unreachable,
    };
}

fn is_interval_1_to(
    self: anytype,
    n: NodeId,
    target: i64,
    env: u32,
) error{OutOfMemory}!bool {
    assert(n != invalid);
    assert(target >= 1);
    const v = (try self.eval_const_simple(n, env)) orelse return false;
    if (self.pool.tag(v) == .interval) {
        return self.pool.get(v).i == 1 and self.pool.interval_hi(v) == target;
    }
    if (self.pool.is_sorted_set(v) and self.pool.get(v).n == @as(u32, @intCast(target))) {
        return self.pool.is_one_to_n(self.pool.set_kids_slice(v));
    }
    return false;
}

fn is_name_plus_one(
    self: anytype,
    n: NodeId,
    name: StrId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(n != invalid);
    assert(name != invalid);
    const o = switch (self.node(n)) {
        .op => |op| op,
        else => return false,
    };
    if (o.kind != .add) return false;
    const args = self.node_ids(o.args);
    if (args.len != 2) return false;
    if (self.is_ident(args[0], name)) {
        const r = (try self.eval_const_simple(args[1], env)) orelse return false;
        return self.pool.tag(r) == .int_v and self.pool.int_of(r) == 1;
    }
    if (self.is_ident(args[1], name)) {
        const l = (try self.eval_const_simple(args[0], env)) orelse return false;
        return self.pool.tag(l) == .int_v and self.pool.int_of(l) == 1;
    }
    return false;
}

pub fn match_mono_conjunct(
    self: anytype,
    p_len: u32,
    f_name: StrId,
    conj: NodeId,
    env: u32,
) error{OutOfMemory}!value.MonoKind {
    assert(p_len >= 2);
    assert(conj != invalid);
    const q1 = switch (self.node(conj)) {
        .quant => |q| q,
        else => return .none,
    };
    if (!q1.is_forall or q1.bounds.len != 1) return .none;
    const b1 = self.bound_at(q1.bounds.start);
    if (b1.is_tuple or b1.set_node == invalid) return .none;
    if (b1.names.len == 2) return match_mono_pair_quant(self, p_len, f_name, b1, q1.body, env);
    if (b1.names.len != 1) return .none;
    const i_name = self.str_ids(b1.names)[0];
    if (i_name == f_name) return .none;
    // Form 1: \A i \in 1..P : \A j \in (i+1)..P : f[i] op f[j]
    if (try is_interval_1_to(self, b1.set_node, p_len, env)) {
        const q2 = switch (self.node(q1.body)) {
            .quant => |q| q,
            else => return .none,
        };
        if (!q2.is_forall or q2.bounds.len != 1) return .none;
        const b2 = self.bound_at(q2.bounds.start);
        if (b2.is_tuple or b2.names.len != 1 or b2.set_node == invalid) return .none;
        const j_name = self.str_ids(b2.names)[0];
        if (j_name == f_name or j_name == i_name) return .none;
        const d2 = switch (self.node(b2.set_node)) {
            .op => |o| o,
            else => return .none,
        };
        if (d2.kind != .dot_dot) return .none;
        const d2a = self.node_ids(d2.args);
        if (d2a.len != 2 or !try is_name_plus_one(self, d2a[0], i_name, env)) return .none;
        const hi_v = (try self.eval_const_simple(d2a[1], env)) orelse return .none;
        if (self.pool.tag(hi_v) != .int_v or self.pool.int_of(hi_v) != p_len) return .none;
        return match_order_cmp(self, q2.body, f_name, i_name, j_name);
    }
    // Form 2: \A i \in 1..(P-1) : f[i] op f[i+1]
    if (try is_interval_1_to(self, b1.set_node, p_len - 1, env)) {
        const o = switch (self.node(q1.body)) {
            .op => |op| op,
            else => return .none,
        };
        const args = self.node_ids(o.args);
        if (args.len != 2) return .none;
        const lhs_i = self.is_fcn_at(args[0], f_name, i_name);
        const rhs_next = try is_fcn_at_plus_one(self, args[1], f_name, i_name, env);
        if (lhs_i and rhs_next) return op_to_mono(o.kind);
    }
    return .none;
}

fn is_interval_1_to_len_or(
    self: anytype,
    n: NodeId,
    target: i64,
    f_name: StrId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(n != invalid);
    assert(target >= 1);
    assert(f_name != invalid);
    if (try is_interval_1_to(self, n, target, env)) return true;
    const o = switch (self.node(n)) {
        .op => |op| op,
        else => return false,
    };
    if (o.kind != .dot_dot) return false;
    const args = self.node_ids(o.args);
    if (args.len != 2) return false;
    const lo_v = (try self.eval_const_simple(args[0], env)) orelse return false;
    if (self.pool.tag(lo_v) != .int_v or self.pool.int_of(lo_v) != 1) return false;
    const ap = switch (self.node(args[1])) {
        .apply => |a| a,
        else => return false,
    };
    const a_args = self.node_ids(ap.args);
    if (a_args.len != 1 or !self.is_ident(a_args[0], f_name)) return false;
    const ref = self.resolve_ref(ap.op_name, ap.module_alias, env, a_args);
    const res = (try or_oom(ref)) orelse return false;
    return res.kind == .builtin and stdlib.table[res.builtin].info.id == .len;
}

/// Form 3: \A i, j \in 1..Len(f) : (i < j) => (f[i] op f[j]).
fn match_mono_pair_quant(
    self: anytype,
    p_len: u32,
    f_name: StrId,
    b1: ast.Bound,
    body: NodeId,
    env: u32,
) error{OutOfMemory}!value.MonoKind {
    assert(p_len >= 2);
    assert(b1.names.len == 2);
    assert(body != invalid);
    const nms = self.str_ids(b1.names);
    const i_name = nms[0];
    const j_name = nms[1];
    if (i_name == f_name or j_name == f_name or i_name == j_name) return .none;
    if (!try is_interval_1_to_len_or(self, b1.set_node, p_len, f_name, env)) return .none;
    const imp = switch (self.node(body)) {
        .op => |op| op,
        else => return .none,
    };
    if (imp.kind != .imp) return .none;
    const iargs = self.node_ids(imp.args);
    if (iargs.len != 2) return .none;
    const ante = switch (self.node(iargs[0])) {
        .op => |op| op,
        else => return .none,
    };
    const aargs = self.node_ids(ante.args);
    if (aargs.len != 2) return .none;
    const fwd = (ante.kind == .lt and self.is_ident(aargs[0], i_name) and
        self.is_ident(aargs[1], j_name)) or
        (ante.kind == .gt and self.is_ident(aargs[0], j_name) and
            self.is_ident(aargs[1], i_name));
    if (fwd) return match_order_cmp(self, iargs[1], f_name, i_name, j_name);
    const rev = (ante.kind == .lt and self.is_ident(aargs[0], j_name) and
        self.is_ident(aargs[1], i_name)) or
        (ante.kind == .gt and self.is_ident(aargs[0], i_name) and
            self.is_ident(aargs[1], j_name));
    if (rev) return match_order_cmp(self, iargs[1], f_name, j_name, i_name);
    return .none;
}

fn is_fcn_at_plus_one(
    self: anytype,
    n: NodeId,
    f_name: StrId,
    i_name: StrId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(n != invalid);
    assert(f_name != i_name);
    const fa = switch (self.node(n)) {
        .fcn_apply => |a| a,
        else => return false,
    };
    const args = self.node_ids(fa.args);
    if (args.len != 1 or !self.is_ident(fa.fcn, f_name)) return false;
    return try is_name_plus_one(self, args[0], i_name, env);
}

fn match_order_cmp(
    self: anytype,
    n: NodeId,
    f_name: StrId,
    i_name: StrId,
    j_name: StrId,
) value.MonoKind {
    assert(n != invalid);
    assert(i_name != j_name);
    const o = switch (self.node(n)) {
        .op => |op| op,
        else => return .none,
    };
    const args = self.node_ids(o.args);
    if (args.len != 2) return .none;
    if (self.is_fcn_at(args[0], f_name, i_name) and self.is_fcn_at(args[1], f_name, j_name)) {
        return op_to_mono(o.kind);
    }
    if (self.is_fcn_at(args[0], f_name, j_name) and self.is_fcn_at(args[1], f_name, i_name)) {
        return op_to_mono(flip_cmp(o.kind));
    }
    return .none;
}

fn op_to_mono(kind: ast.OpKind) value.MonoKind {
    assert(kind != .add);
    assert(kind != .sub);
    return switch (kind) {
        .le => .le,
        .lt => .lt,
        .ge => .ge,
        .gt => .gt,
        else => .none,
    };
}

pub fn match_sum_conjunct(
    self: anytype,
    p_len: u32,
    f_name: StrId,
    conj: NodeId,
    env: u32,
) error{OutOfMemory}!?struct { lo: i64, hi: i64 } {
    assert(p_len >= 2);
    assert(p_len <= 64);
    assert(f_name != invalid);
    assert(conj != invalid);
    const o = switch (self.node(conj)) {
        .op => |op| op,
        else => return null,
    };
    switch (o.kind) {
        .eq, .le, .lt, .ge, .gt => {},
        else => return null,
    }
    const args = self.node_ids(o.args);
    if (args.len != 2) return null;
    var op = o.kind;
    var target_node = args[1];
    if (!try is_certified_sum_expr(self, args[0], p_len, f_name, env)) {
        if (!try is_certified_sum_expr(self, args[1], p_len, f_name, env)) return null;
        op = flip_cmp(o.kind);
        target_node = args[0];
    }
    const tv = (try self.eval_const_simple(target_node, env)) orelse return null;
    if (self.pool.tag(tv) != .int_v) return null;
    const target = self.pool.int_of(tv);
    return switch (op) {
        .eq => .{ .lo = target, .hi = target },
        .le => .{ .lo = std.math.minInt(i64), .hi = target },
        .lt => .{ .lo = std.math.minInt(i64), .hi = target - 1 },
        .ge => .{ .lo = target, .hi = std.math.maxInt(i64) },
        .gt => .{ .lo = target + 1, .hi = std.math.maxInt(i64) },
        else => unreachable,
    };
}

fn is_certified_sum_expr(
    self: anytype,
    n: NodeId,
    p_len: u32,
    f_name: StrId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(p_len >= 2);
    assert(p_len <= 64);
    assert(n != invalid);
    if (try is_explicit_sum(self, n, p_len, f_name, env)) return true;
    const ap = switch (self.node(n)) {
        .apply => |a| a,
        else => return false,
    };
    const args = self.node_ids(ap.args);
    if (args.len != 2 or !self.is_ident(args[0], f_name)) return false;
    if (!try is_interval_1_to(self, args[1], p_len, env)) return false;
    const ref = self.resolve_ref(ap.op_name, ap.module_alias, env, args);
    const res = (try or_oom(ref)) orelse return false;
    if (res.kind != .sym or res.sym.kind != .def) return false;
    if (self.def_over.contains(res.sym.id)) return false;
    return is_standard_sum_def(self, res.sym.id);
}

fn is_explicit_sum(
    self: anytype,
    root: NodeId,
    p_len: u32,
    f_name: StrId,
    env: u32,
) error{OutOfMemory}!bool {
    assert(p_len >= 2);
    assert(p_len <= 64);
    assert(root != invalid);
    var stack: [64]NodeId = undefined;
    var sp: usize = 1;
    stack[0] = root;
    var seen: u64 = 0;
    var count: u32 = 0;
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        const e = self.node(cur);
        if (e == .op and e.op.kind == .add) {
            const args = self.node_ids(e.op.args);
            if (args.len != 2 or sp + 2 > stack.len) return false;
            stack[sp] = args[0];
            stack[sp + 1] = args[1];
            sp += 2;
            continue;
        }
        const fa = switch (e) {
            .fcn_apply => |a| a,
            else => return false,
        };
        const args = self.node_ids(fa.args);
        if (args.len != 1 or !self.is_ident(fa.fcn, f_name)) return false;
        const kv = (try self.eval_const_simple(args[0], env)) orelse return false;
        if (self.pool.tag(kv) != .int_v) return false;
        const k = self.pool.int_of(kv);
        if (k < 1 or k > p_len) return false;
        const bit = @as(u64, 1) << @intCast(k - 1);
        if ((seen & bit) != 0) return false;
        seen |= bit;
        count += 1;
    }
    const full: u64 = if (p_len == 64)
        std.math.maxInt(u64)
    else
        (@as(u64, 1) << @intCast(p_len)) - 1;
    return count == p_len and seen == full;
}

/// Certifies standard set-sum recursion:
/// `Op(f, S) == IF S = {} THEN 0 ELSE LET x == CHOOSE y \in S : TRUE IN f[x] + Op(f, S \ {x})`.
fn is_standard_sum_def(self: anytype, did: DefId) bool {
    assert(did < self.store.defs.items.len);
    const def = self.def_of(did);
    const prms = self.def_params(did);
    assert(def.body != invalid);
    if (prms.len != 2 or prms[0].arity != 0 or prms[1].arity != 0) return false;
    const f_prm = prms[0].name;
    const s_prm = prms[1].name;
    const ie = switch (self.node(def.body)) {
        .if_expr => |i| i,
        else => return false,
    };
    if (!is_eq_empty_set(self, ie.cond, s_prm)) return false;
    if (self.node(ie.then_br) != .int_lit or self.node(ie.then_br).int_lit != 0) return false;
    const lt = switch (self.node(ie.else_br)) {
        .let_in => |l| l,
        else => return false,
    };
    if (lt.insts.len != 0 or lt.defs.len != 1) return false;
    const ld = self.def_of(AstStore.get_slice(DefId, &self.store.def_ids, lt.defs)[0]);
    if (ld.params.len != 0) return false;
    const ch = switch (self.node(ld.body)) {
        .choose => |c| c,
        else => return false,
    };
    if (ch.bound.is_tuple or ch.bound.set_node == invalid) return false;
    if (!self.is_ident(ch.bound.set_node, s_prm)) return false;
    if (self.node(ch.body) != .bool_lit or !self.node(ch.body).bool_lit) return false;
    const add = switch (self.node(lt.body)) {
        .op => |o| o,
        else => return false,
    };
    if (add.kind != .add) return false;
    const aargs = self.node_ids(add.args);
    if (aargs.len != 2) return false;
    const a0_fx = self.is_fcn_at(aargs[0], f_prm, ld.name);
    const a1_fx = self.is_fcn_at(aargs[1], f_prm, ld.name);
    const rec_arg = if (a0_fx) aargs[1] else if (a1_fx) aargs[0] else return false;
    return is_sum_rec_call(self, rec_arg, def.name, f_prm, s_prm, ld.name);
}

fn is_eq_empty_set(self: anytype, n: NodeId, s_name: StrId) bool {
    assert(n != invalid);
    assert(s_name != invalid);
    const o = switch (self.node(n)) {
        .op => |op| op,
        else => return false,
    };
    if (o.kind != .eq) return false;
    const args = self.node_ids(o.args);
    if (args.len != 2) return false;
    const is_empty_0 = self.node(args[0]) == .op and
        self.node(args[0]).op.kind == .set_enum and self.node(args[0]).op.args.len == 0;
    const is_empty_1 = self.node(args[1]) == .op and
        self.node(args[1]).op.kind == .set_enum and self.node(args[1]).op.args.len == 0;
    return (self.is_ident(args[0], s_name) and is_empty_1) or
        (self.is_ident(args[1], s_name) and is_empty_0);
}

fn is_sum_rec_call(
    self: anytype,
    n: NodeId,
    op_name: StrId,
    f_prm: StrId,
    s_prm: StrId,
    x_name: StrId,
) bool {
    assert(n != invalid);
    assert(op_name != invalid);
    const ap = switch (self.node(n)) {
        .apply => |a| a,
        else => return false,
    };
    if (ap.module_alias != invalid or ap.op_name != op_name) return false;
    const args = self.node_ids(ap.args);
    if (args.len != 2 or !self.is_ident(args[0], f_prm)) return false;
    const diff = switch (self.node(args[1])) {
        .op => |o| o,
        else => return false,
    };
    if (diff.kind != .set_diff) return false;
    const dargs = self.node_ids(diff.args);
    if (dargs.len != 2 or !self.is_ident(dargs[0], s_prm)) return false;
    const sing = switch (self.node(dargs[1])) {
        .op => |o| o,
        else => return false,
    };
    if (sing.kind != .set_enum or sing.args.len != 1) return false;
    return self.is_ident(self.node_ids(sing.args)[0], x_name);
}
