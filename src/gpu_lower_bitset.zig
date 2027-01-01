//! Bitset membership, subset inclusion, and direct bit-item equality lowering for `ExtCompiler`.
//!
//! Extracted from `gpu_lower_pointeq.zig` to keep modules concise and under TigerStyle size limits.
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const coerce_mod = @import("gpu_lower_coerce.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const value = @import("value.zig");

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
