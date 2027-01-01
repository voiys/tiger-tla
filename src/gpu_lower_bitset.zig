//! Bitset membership, subset inclusion, and direct bit-item equality lowering for `ExtCompiler`.
//!
//! Extracted from `gpu_lower_pointeq.zig` to keep modules concise and under TigerStyle size limits.
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const coerce_mod = @import("gpu_lower_coerce.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const node_mod = @import("gpu_lower_node.zig");
const value = @import("value.zig");

const ExprWork = std.ArrayList(lower_types.ExprTask);
const ExtCompiler = lower.ExtCompiler;
const BitItem = lower_types.BitItem;
const Err = lower_types.Err;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const Id = value.ValueId;
const none = intern.invalid_id;

fn bitems_have_next(items: []const BitItem) bool {
    assert(items.len <= lower.max_subset_elems);
    for (items) |bi| if (bi.source != .current) return true;
    assert(items.len == 0 or items[0].source == .current);
    return false;
}

fn bit_op_primed(self: *const ExtCompiler, bi: BitItem, primed: bool) gpu_ir.GpuOp {
    assert(bi.bit_off < 512);
    assert(self.prime_depth <= 8);
    if (bi.source == .next or primed) return .{ .read_next_bit = bi.bit_off };
    return self.read_bit_op(bi.bit_off);
}

/// Lowers `const_ev \in {f(m) : m \in bitset}` even when `f` has colliding preimages,
/// emitting a single `test_mask_any` (or `read_bit` / OR chain for next-state bits).
pub fn try_compile_in_bit_set_map(
    self: *ExtCompiler,
    ev: Id,
    set_t: Term,
    last_kind: *ValKind,
) Err!bool {
    assert(ev != none);
    assert(set_t.node < self.ctx.node_count());
    const sn = self.ctx.expr(set_t);
    if (sn != .set_map or sn.set_map.bound.set_node == none) return false;
    const base_items = (try self.resolve_bit_set(set_t.with(sn.set_map.bound.set_node))) orelse
        return false;
    var any_next = self.prime_depth > 0;
    var hits: std.ArrayList(BitItem) = .empty;
    defer hits.deinit(self.ctx.gpa);
    for (base_items) |bi| {
        if (bi.source != .current) any_next = true;
        const bt = try self.ctx.bind_bound(set_t, sn.set_map.bound, bi.val);
        const mv = (try self.ctx.eval_const(bt.with(sn.set_map.elem))) orelse return false;
        if (try self.ctx.same(mv, ev)) try hits.append(self.ctx.gpa, bi);
    }
    if (hits.items.len == 0) {
        if (any_next) return error.Bail;
        try self.emit(.{ .push = 0 });
        last_kind.* = .boolean;
        return true;
    }
    if (!any_next) {
        if (hits.items.len == 1) {
            try self.emit(.{ .read_bit = hits.items[0].bit_off });
        } else {
            var mask = gpu_ir.word_zero;
            for (hits.items) |h| mask = gpu_ir.word_set_bit(self.word_kind, mask, h.bit_off);
            try self.emit(.{ .test_mask_any = mask });
        }
        last_kind.* = .boolean;
        return true;
    }
    for (hits.items, 0..) |h, i| {
        try self.emit(self.read_bit_item_op(h));
        if (i > 0) try self.emit(.set_union);
    }
    last_kind.* = .boolean;
    return true;
}

/// Lowers `S1 \subseteq S2` over wide or narrow bitset places (`msgs \subseteq msgs'`) and
/// derived bitsets (`votes[a] \subseteq votes'[a]`).
pub fn try_compile_bitset_subseteq(
    self: *ExtCompiler,
    lhs_raw: Term,
    rhs_raw: Term,
    last_kind: *ValKind,
) Err!bool {
    assert(lhs_raw.node < self.ctx.node_count());
    assert(rhs_raw.node < self.ctx.node_count());
    const lhs = try self.ctx.expand(lhs_raw);
    const rhs = try self.ctx.expand(rhs_raw);
    const lpl = try self.resolve_place(lhs);
    const rpl = try self.resolve_place(rhs);
    if (lpl != null and rpl != null) {
        const ld = self.pool.nodes.items[lpl.?.dom];
        if (ld.kind == .subset and try self.dom_exact_equal(lpl.?.dom, rpl.?.dom)) {
            try coerce_mod.emit_word_chunks_cmp(
                self,
                lpl.?.off,
                lpl.?.source,
                rpl.?.off,
                rpl.?.source,
                ld.bits,
                .set_subseteq,
                false,
            );
            last_kind.* = .boolean;
            return true;
        }
    }
    const litems = (try self.resolve_bit_set(lhs)) orelse return false;
    const ritems = (try self.resolve_bit_set(rhs)) orelse return false;
    return try emit_bit_items_subseteq(self, litems, ritems, last_kind);
}

fn emit_bit_items_subseteq(
    self: *ExtCompiler,
    litems: []const BitItem,
    ritems: []const BitItem,
    last_kind: *ValKind,
) Err!bool {
    assert(self.tape_start <= self.ops.items.len);
    assert(litems.len <= lower.max_subset_elems);
    if (litems.len == 0) {
        if (self.prime_depth > 0 or bitems_have_next(ritems)) return false;
        try self.emit(.{ .push = 1 });
        last_kind.* = .boolean;
        return true;
    }
    if (litems.len > 64) return false;
    var exits: std.ArrayList(u32) = .empty;
    defer exits.deinit(self.ctx.gpa);
    for (litems) |lbi| {
        if (try self.find_bit_item(ritems, lbi.val)) |rbi| {
            if (lbi.bit_off == rbi.bit_off and lbi.source == rbi.source) continue;
            try self.emit(self.read_bit_item_op(lbi));
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(self.read_bit_item_op(rbi));
            try exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_false = 0 }));
            self.patch_jump(skip);
        } else {
            try self.emit(self.read_bit_item_op(lbi));
            try exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
        }
    }
    try self.emit(.{ .push = 1 });
    if (exits.items.len > 0) {
        const end_j = try self.emit_jump(.{ .jump = 0 });
        self.patch_all(exits.items);
        try self.emit(.{ .push = 0 });
        self.patch_jump(end_j);
    }
    last_kind.* = .boolean;
    return true;
}

const BitSetUnionSpec = struct {
    items: []const BitItem,
    added: []const Id,
};

fn resolve_bit_set_at(self: *ExtCompiler, raw: Term, primed: bool) Err!?[]const BitItem {
    assert(raw.node < self.ctx.node_count());
    const saved = self.prime_depth;
    self.prime_depth = @intFromBool(primed);
    defer self.prime_depth = saved;
    const res = try self.resolve_bit_set(raw);
    assert(self.prime_depth == @intFromBool(primed));
    return res;
}

fn resolve_bit_set_or_cup_const(
    self: *ExtCompiler,
    raw: Term,
    primed: bool,
) Err!?BitSetUnionSpec {
    assert(raw.node < self.ctx.node_count());
    assert(raw.env < self.ctx.cell_count());
    if (try resolve_bit_set_at(self, raw, primed)) |items| {
        return .{ .items = items, .added = &.{} };
    }
    const t = try self.ctx.expand(raw);
    const n = self.ctx.expr(t);
    if (n != .op or n.op.kind != .cup or n.op.args.len != 2) return null;
    if (try self.ctx.eval_const(t.with(n.op.args[1]))) |cv| {
        if (try resolve_bit_set_at(self, t.with(n.op.args[0]), primed)) |items| {
            return .{ .items = items, .added = try self.ctx.enumerate_set(cv, lower.max_items) };
        }
    }
    if (try self.ctx.eval_const(t.with(n.op.args[0]))) |cv| {
        if (try resolve_bit_set_at(self, t.with(n.op.args[1]), primed)) |items| {
            return .{ .items = items, .added = try self.ctx.enumerate_set(cv, lower.max_items) };
        }
    }
    return null;
}

/// Lowers `lhs = rhs` directly bit-by-bit when `lhs` is a derived bitset (`votes'[a]`) and
/// `rhs` is a derived bitset or `bitset \cup CONST` (`votes[a] \cup {<<b, v>>}`), avoiding
/// narrow-set bitmask materialization and enabling immediate early-exit on bit mismatch.
pub fn try_compile_bit_items_eq(
    self: *ExtCompiler,
    lhs_raw: Term,
    lhs_prime: bool,
    rhs_raw: Term,
    rhs_prime: bool,
) Err!bool {
    assert(lhs_raw.node < self.ctx.node_count());
    assert(rhs_raw.node < self.ctx.node_count());
    const litems = (try resolve_bit_set_at(self, lhs_raw, lhs_prime)) orelse return false;
    const rspec = (try resolve_bit_set_or_cup_const(self, rhs_raw, rhs_prime)) orelse return false;
    if (litems.len > 64 or rspec.items.len > 64) return false;
    const any_next = lhs_prime or rhs_prime or self.prime_depth > 0 or
        bitems_have_next(litems) or bitems_have_next(rspec.items);
    for (rspec.added) |el| {
        if ((try self.find_bit_item(litems, el)) == null) {
            if (any_next) return false;
            try self.emit(.{ .push = 0 });
            return true;
        }
    }
    if (litems.len == 0 and rspec.items.len == 0) {
        if (any_next) return false;
        try self.emit(.{ .push = 1 });
        return true;
    }
    try emit_bit_items_eq_body(self, litems, lhs_prime, rspec.items, rhs_prime, rspec.added);
    return true;
}

fn emit_bit_items_eq_body(
    self: *ExtCompiler,
    litems: []const BitItem,
    lhs_prime: bool,
    ritems: []const BitItem,
    rhs_prime: bool,
    added: []const Id,
) Err!void {
    assert(litems.len <= 64);
    assert(ritems.len <= 64);
    var exits: std.ArrayList(u32) = .empty;
    defer exits.deinit(self.ctx.gpa);
    for (litems) |lbi| {
        if ((try self.ctx.find_val(added, lbi.val)) != null) {
            try self.emit(bit_op_primed(self, lbi, lhs_prime));
            try exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_false = 0 }));
            continue;
        }
        if (try self.find_bit_item(ritems, lbi.val)) |rbi| {
            const l_next = lbi.source == .next or lhs_prime;
            const r_next = rbi.source == .next or rhs_prime;
            if (lbi.bit_off == rbi.bit_off and l_next == r_next) continue;
            try self.emit(bit_op_primed(self, lbi, lhs_prime));
            try self.emit(bit_op_primed(self, rbi, rhs_prime));
            try self.emit(.eq);
            try exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_false = 0 }));
        } else {
            try self.emit(bit_op_primed(self, lbi, lhs_prime));
            try exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
        }
    }
    for (ritems) |rbi| {
        if ((try self.find_bit_item(litems, rbi.val)) != null) continue;
        try self.emit(bit_op_primed(self, rbi, rhs_prime));
        try exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
    }
    try self.emit(.{ .push = 1 });
    if (exits.items.len > 0) {
        const end_j = try self.emit_jump(.{ .jump = 0 });
        self.patch_all(exits.items);
        try self.emit(.{ .push = 0 });
        self.patch_jump(end_j);
    }
}

fn is_set_bin_op(k: core_ir.CoreOp) bool {
    const ok = k == .set_diff or k == .cup or k == .cap;
    assert(@backingInt(k) <= 255);
    return ok;
}

fn is_total_set_term(self: *ExtCompiler, raw: Term) Err!bool {
    assert(raw.node < self.ctx.node_count());
    assert(raw.env < self.ctx.cell_count());
    const t = try self.ctx.expand(raw);
    if (try self.ctx.eval_const(t)) |sv| return self.ctx.pool.is_set(sv);
    if (try self.resolve_bit_set(t)) |items| {
        return self.prime_depth == 0 and !bitems_have_next(items);
    }
    if (try self.resolve_place(t)) |pl| {
        const dn = self.pool.nodes.items[pl.dom];
        return dn.kind == .subset and pl.source == .current and self.prime_depth == 0;
    }
    if (!try node_mod.term_is_total_ext(self, t, 8)) return false;
    return switch (self.ctx.expr(t)) {
        .set_filter, .set_map => true,
        .op => |o| o.kind == .set_enum or o.kind == .cup or o.kind == .cap or
            o.kind == .set_diff or o.kind == .dot_dot or o.kind == .cross or
            o.kind == .powerset or o.kind == .domain,
        else => false,
    };
}

fn try_emit_const_in_set_leaf(self: *ExtCompiler, ev: Id, set_raw: Term) Err!bool {
    assert(ev != none);
    assert(set_raw.node < self.ctx.node_count());
    const set_t = try self.ctx.expand(set_raw);
    if (try self.ctx.eval_const(set_t)) |sv| {
        if (!self.ctx.pool.is_set(sv)) return false;
        const hit = self.ctx.pool.contains(sv, ev) catch |err|
            return dompool_mod.map_eval_err(err);
        try self.emit(.{ .push = @intFromBool(hit) });
        return true;
    }
    if (try self.resolve_bit_set(set_t)) |items| {
        if (try self.find_bit_item(items, ev)) |it| {
            try self.emit(self.read_bit_item_op(it));
            return true;
        }
        if (self.prime_depth > 0 or bitems_have_next(items)) return false;
        try self.emit(.{ .push = 0 });
        return true;
    }
    var dummy: ValKind = .boolean;
    return try_compile_in_bit_set_map(self, ev, set_t, &dummy);
}

/// Lowers `const_ev \in (A op B)` for `op \in {\, \cup, \cap}` when both `A` and `B` are
/// total sets and each leaf lowers directly (e.g. `p \in Pairs \ mergeSeen` -> `read_bit; not`).
pub fn try_compile_const_in_set_bin(
    self: *ExtCompiler,
    ev: Id,
    set_t: Term,
    last_kind: *ValKind,
) Err!bool {
    assert(ev != none);
    assert(set_t.node < self.ctx.node_count());
    const sn = self.ctx.expr(set_t);
    if (sn != .op or !is_set_bin_op(sn.op.kind) or sn.op.args.len != 2) return false;
    const op = sn.op.kind;
    const a_t = try self.ctx.expand(set_t.with(sn.op.args[0]));
    const b_t = try self.ctx.expand(set_t.with(sn.op.args[1]));
    if (!try is_total_set_term(self, a_t) or !try is_total_set_term(self, b_t)) return false;
    const saved = self.ops.items.len;
    if (try self.ctx.eval_const(a_t)) |av| {
        const in_a = self.ctx.pool.contains(av, ev) catch |err|
            return dompool_mod.map_eval_err(err);
        if ((op != .cup and !in_a) or (op == .cup and in_a)) {
            try self.emit(.{ .push = @intFromBool(op == .cup) });
            last_kind.* = .boolean;
            return true;
        }
        if (!try try_emit_const_in_set_leaf(self, ev, b_t)) {
            self.ops.shrinkRetainingCapacity(saved);
            return false;
        }
        if (op == .set_diff) try self.emit(.bool_not);
        last_kind.* = .boolean;
        return true;
    }
    if (!try try_emit_const_in_set_leaf(self, ev, a_t)) {
        self.ops.shrinkRetainingCapacity(saved);
        return false;
    }
    const j_short = try self.emit_jump(if (op == .cup)
        .{ .jump_if_true = 0 }
    else
        .{ .jump_if_false = 0 });
    if (!try try_emit_const_in_set_leaf(self, ev, b_t)) {
        self.ops.shrinkRetainingCapacity(saved);
        return false;
    }
    if (op == .set_diff) try self.emit(.bool_not);
    try self.emit_else_push(j_short, @intFromBool(op == .cup));
    last_kind.* = .boolean;
    return true;
}

/// Decomposes dynamic `x \in (A op B)` by evaluating `x` once into a local slot and testing
/// `slot \in A` / `slot \in B` with short-circuiting.
pub fn try_compile_dyn_in_set_bin(
    self: *ExtCompiler,
    work: *ExprWork,
    elem_t: Term,
    set_t: Term,
) Err!bool {
    assert(elem_t.node < self.ctx.node_count());
    assert(set_t.node < self.ctx.node_count());
    const sn = self.ctx.expr(set_t);
    if (sn != .op or !is_set_bin_op(sn.op.kind) or sn.op.args.len != 2) return false;
    if (self.next_local >= 15) return false;
    const a_t = try self.ctx.expand(set_t.with(sn.op.args[0]));
    const b_t = try self.ctx.expand(set_t.with(sn.op.args[1]));
    if (!try is_total_set_term(self, a_t) or !try is_total_set_term(self, b_t)) return false;
    try work.append(self.ctx.gpa, .{ .in_set_bin_after_elem = .{
        .op = sn.op.kind,
        .a = a_t,
        .b = b_t,
    } });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = elem_t, .hint = null } });
    return true;
}

fn push_local_in_set(
    self: *ExtCompiler,
    work: *ExprWork,
    slot: u4,
    ek: ValKind,
    set_t: Term,
    last_kind: *ValKind,
) Err!void {
    assert(slot < 15);
    assert(set_t.node < self.ctx.node_count());
    if (try self.ctx.eval_const(set_t) != null or
        try self.resolve_const_set_elems(set_t, lower.max_items) != null)
    {
        try self.emit(.{ .load_local = slot });
        last_kind.* = ek;
        try work.append(self.ctx.gpa, .{ .member_in_set = .{ .set_term = set_t } });
        return;
    }
    try work.append(self.ctx.gpa, .{ .member_in_narrow_local = .{ .slot = slot, .ek = ek } });
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = set_t, .hint = null } });
}

pub fn step_in_set_bin_after_elem(
    self: *ExtCompiler,
    work: *ExprWork,
    op: core_ir.CoreOp,
    a: Term,
    b: Term,
    last_kind: *ValKind,
) Err!void {
    assert(is_set_bin_op(op));
    if (self.next_local >= 15) return error.Bail;
    const slot = self.next_local;
    self.next_local += 1;
    const ek = last_kind.*;
    try self.emit(.{ .store_local = slot });
    try work.append(self.ctx.gpa, .{ .in_set_bin_after_a = .{
        .op = op,
        .b = b,
        .slot = slot,
        .ek = ek,
    } });
    try push_local_in_set(self, work, slot, ek, a, last_kind);
}

pub fn step_in_set_bin_after_a(
    self: *ExtCompiler,
    work: *ExprWork,
    op: core_ir.CoreOp,
    b: Term,
    slot: u4,
    ek: ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(is_set_bin_op(op));
    assert(slot < self.next_local);
    const j_short = try self.emit_jump(if (op == .cup)
        .{ .jump_if_true = 0 }
    else
        .{ .jump_if_false = 0 });
    try work.append(self.ctx.gpa, .{ .in_set_bin_finish = .{
        .op = op,
        .j_short = j_short,
        .short_val = @intFromBool(op == .cup),
        .slot = slot,
    } });
    try push_local_in_set(self, work, slot, ek, b, last_kind);
}

pub fn step_in_set_bin_finish(
    self: *ExtCompiler,
    op: core_ir.CoreOp,
    j_short: u32,
    short_val: u64,
    slot: u4,
    last_kind: *ValKind,
) Err!void {
    assert(is_set_bin_op(op));
    assert(self.next_local == slot + 1);
    if (op == .set_diff) try self.emit(.bool_not);
    try self.emit_else_push(j_short, short_val);
    self.next_local -= 1;
    last_kind.* = .boolean;
}

pub fn step_in_set_bin_task(
    self: *ExtCompiler,
    work: *ExprWork,
    task: lower_types.ExprTask,
    last_kind: *ValKind,
) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    assert(self.prime_depth <= 8);
    switch (task) {
        .member_in_narrow_local => |ml| {
            try step_member_in_narrow_local(self, ml.slot, ml.ek, last_kind);
        },
        .in_set_bin_after_elem => |ib| {
            try step_in_set_bin_after_elem(self, work, ib.op, ib.a, ib.b, last_kind);
        },
        .in_set_bin_after_a => |ib| {
            try step_in_set_bin_after_a(self, work, ib.op, ib.b, ib.slot, ib.ek, last_kind);
        },
        .in_set_bin_finish => |ib| {
            try step_in_set_bin_finish(self, ib.op, ib.j_short, ib.short_val, ib.slot, last_kind);
        },
        else => unreachable,
    }
}

pub fn step_member_in_narrow_local(
    self: *ExtCompiler,
    slot: u4,
    ek: ValKind,
    last_kind: *ValKind,
) Err!void {
    assert(slot < self.next_local);
    if (last_kind.* != .narrow_set) return error.Bail;
    const univ = last_kind.narrow_set;
    assert(univ.len <= 64);
    if (univ.len == 0) {
        try self.emit(.drop);
        try self.emit(.{ .push = 0 });
        last_kind.* = .boolean;
        return;
    }
    try self.emit(.{ .load_local = slot });
    last_kind.* = ek;
    try self.emit_member_in_narrow_test(univ, last_kind);
}
