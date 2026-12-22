//! Shared `DomId` lattice utilities, safe `ValuePool` scalar readers, and PINS mask helpers
//! for `core_opt_dom.zig`, `core_opt_fold.zig`, `core_opt_passes.zig`, and `core_desugar_ana.zig`.
//!
//! Zero imports of `ast.zig`, `eval.zig`, or `eval_levels.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const DomId = core_ir.DomId;
const DomStore = core_ir.DomStore;
const ExprFlags = core_ir.ExprFlags;
const CoreIr = core_ir.CoreIr;
const CoreModel = core_ir.CoreModel;
const CoreOp = core_ir.CoreOp;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid = core_ir.invalid_id;

pub const NodeMask = struct {
    read_cur: u64 = 0,
    read_nxt: u64 = 0,
    write_nxt: u64 = 0,
    copy_mask: u64 = 0,
};

pub fn is_impure_builtin(id: stdlib.Fn) bool {
    const op_registry = @import("op_registry.zig");
    const raw = @backingInt(id);
    assert(raw < std.enums.values(stdlib.Fn).len);
    const impure = op_registry.is_const_impure(id);
    const spec = op_registry.spec_of(id);
    assert(!impure or spec.kind == .impure or spec.flags.unsupported);
    return impure;
}

pub fn var_bit(idx: u32) u64 {
    assert(idx <= std.math.maxInt(u16));
    assert(idx != invalid);
    return if (idx < 64) @as(u64, 1) << @intCast(idx) else 0;
}

pub fn safe_int_of(pool: *const ValuePool, v: ValueId) ?i64 {
    assert(pool.consistent());
    if (v == value.none) return null;
    if (ValuePool.is_small_int(v)) return ValuePool.small_int_of(v);
    if (ValuePool.is_bool(v)) return null;
    const is_sc = ValuePool.is_scratch(v);
    const ar = &pool.arenas[@intFromBool(is_sc)];
    const slot = v & ~value.scratch_bit;
    if (slot >= ar.entries.items.len) return null;
    if (ar.entries.items[slot].tag != .int_v) return null;
    return ar.entries.items[slot].i;
}

pub fn safe_bool_of(pool: *const ValuePool, v: ValueId) ?bool {
    assert(pool.consistent());
    if (v == value.none) return null;
    if (!ValuePool.is_bool(v)) return null;
    return pool.bool_of(v);
}

pub fn safe_is_empty_set(pool: *const ValuePool, v: ValueId) bool {
    assert(pool.consistent());
    assert(pool.empty_set != value.none);
    return v == pool.empty_set;
}

pub fn dom_is_int(doms: *const DomStore, id: DomId) bool {
    assert(id < doms.nodes.items.len);
    assert(doms.nodes.items.len >= 4);
    const k = doms.nodes.items[id].kind;
    return k == .int_any or k == .int_range;
}

pub fn is_set_dom(doms: *const DomStore, id: DomId) bool {
    assert(id < doms.nodes.items.len);
    assert(doms.nodes.items.len >= 4);
    const k = doms.nodes.items[id].kind;
    return k == .fin_set or k == .subset;
}

pub fn dom_card(doms: *const DomStore, id: DomId) ?u64 {
    assert(id < doms.nodes.items.len);
    assert(doms.nodes.items.len >= 4);
    const d = doms.nodes.items[id];
    if (d.kind == .fin_set and d.range.len == 0) {
        return if (d.hi >= 0) @intCast(d.hi) else null;
    }
    return doms.card_estimate(id);
}

pub fn dom_is_nonempty(doms: *const DomStore, id: DomId) bool {
    assert(id < doms.nodes.items.len);
    assert(doms.nodes.items.len >= 4);
    const c = dom_card(doms, id) orelse return false;
    return c >= 1;
}

pub fn dom_is_subtype(doms: *const DomStore, sub: DomId, sup: DomId) bool {
    assert(sub < doms.nodes.items.len);
    assert(sup < doms.nodes.items.len);
    if (doms.is_subtype(sub, sup)) return true;
    const a = doms.nodes.items[sub];
    const b = doms.nodes.items[sup];
    if (a.kind == .str_enum and b.kind == .str_enum) return dom_vals_subset(doms, a, b);
    if (a.kind == .fin_set and b.kind == .fin_set) return dom_vals_subset(doms, a, b);
    if (a.kind == .subset and b.kind == .subset) {
        if (a.a != invalid and b.a != invalid and doms.is_subtype(a.a, b.a)) return true;
        return false;
    }
    return false;
}

fn dom_vals_subset(doms: *const DomStore, a: core_ir.DomNode, b: core_ir.DomNode) bool {
    assert(a.range.start + a.range.len <= doms.vals.items.len);
    assert(b.range.start + b.range.len <= doms.vals.items.len);
    if (a.range.len == 0 or b.range.len == 0) return false;
    const av = doms.vals.items[a.range.start .. a.range.start + a.range.len];
    const bv = doms.vals.items[b.range.start .. b.range.start + b.range.len];
    for (av) |x| {
        if (std.mem.indexOfScalar(ValueId, bv, x) == null) return false;
    }
    return true;
}

pub fn add_int_range(gpa: std.mem.Allocator, doms: *DomStore, lo: i64, hi: i64) !DomId {
    assert(doms.nodes.items.len >= 4);
    assert(lo <= hi);
    return doms.add(gpa, .{ .kind = .int_range, .lo = lo, .hi = hi });
}

fn add_fin_set_dom(
    gpa: std.mem.Allocator,
    doms: *DomStore,
    elem: DomId,
    exact: bool,
    hi: i64,
) !DomId {
    assert(elem < doms.nodes.items.len);
    assert(doms.nodes.items.len >= 4);
    return doms.add(gpa, .{ .kind = .fin_set, .a = elem, .b = @intFromBool(exact), .hi = hi });
}

fn card_hi(card: u64) i64 {
    return if (card <= std.math.maxInt(i64)) @intCast(card) else -1;
}

pub fn add_elem_dom(gpa: std.mem.Allocator, doms: *DomStore, elem: DomId, card: u64) !DomId {
    return add_fin_set_dom(gpa, doms, elem, false, card_hi(card));
}

pub fn add_exact_range_dom(gpa: std.mem.Allocator, doms: *DomStore, elem: DomId, card: u64) !DomId {
    return add_fin_set_dom(gpa, doms, elem, true, card_hi(card));
}

pub fn add_unknown_set_dom(gpa: std.mem.Allocator, doms: *DomStore, elem: DomId) !DomId {
    return add_fin_set_dom(gpa, doms, elem, false, -1);
}

pub fn set_elem_dom(doms: *const DomStore, set_dom: DomId) DomId {
    assert(set_dom < doms.nodes.items.len);
    assert(doms.nodes.items.len >= 4);
    const d = doms.nodes.items[set_dom];
    if (d.kind == .fin_set and d.a != invalid and d.a < doms.nodes.items.len) return d.a;
    return DomStore.top_id;
}

pub fn lookup_rec_field(doms: *const DomStore, rec_dom: DomId, field: core_ir.StrId) ?DomId {
    assert(rec_dom < doms.nodes.items.len);
    assert(doms.nodes.items.len >= 4);
    const d = doms.nodes.items[rec_dom];
    if (d.kind != .record) return null;
    const end = @as(usize, d.range.start) + d.range.len;
    assert(end <= doms.fields.items.len);
    for (doms.fields.items[d.range.start..end]) |f| {
        if (f.name == field) return f.dom;
    }
    return null;
}

pub fn int_bin_dom(
    gpa: std.mem.Allocator,
    doms: *DomStore,
    op: CoreOp,
    d0: DomId,
    d1: DomId,
) !struct { dom: DomId, total: bool } {
    assert(d0 < doms.nodes.items.len);
    assert(d1 < doms.nodes.items.len);
    const a = doms.nodes.items[d0];
    const b = doms.nodes.items[d1];
    if (a.kind != .int_range or b.kind != .int_range) {
        return .{ .dom = DomStore.int_any_id, .total = false };
    }
    const tmin: i128 = value.tlc_int_min;
    const tmax: i128 = value.tlc_int_max;
    const lo: i128, const hi: i128 = switch (op) {
        .add => .{ @as(i128, a.lo) + b.lo, @as(i128, a.hi) + b.hi },
        .sub => .{ @as(i128, a.lo) - b.hi, @as(i128, a.hi) - b.lo },
        .mul => mul_bounds(a, b),
        .div_floor => {
            if (b.lo <= 0 and b.hi >= 0) return .{ .dom = DomStore.int_any_id, .total = false };
            const safe_a = a.lo >= value.tlc_int_min and a.hi <= value.tlc_int_max;
            const safe_b = b.lo >= value.tlc_int_min and b.hi <= value.tlc_int_max;
            const no_ovf = !(a.lo <= value.tlc_int_min and b.lo <= -1 and b.hi >= -1);
            return .{ .dom = DomStore.int_any_id, .total = safe_a and safe_b and no_ovf };
        },
        .mod_op => {
            if (b.lo <= 0 or b.hi > value.tlc_int_max) {
                return .{ .dom = DomStore.int_any_id, .total = false };
            }
            const safe_a = a.lo >= value.tlc_int_min and a.hi <= value.tlc_int_max;
            return .{ .dom = try add_int_range(gpa, doms, 0, b.hi - 1), .total = safe_a };
        },
        else => return .{ .dom = DomStore.int_any_id, .total = false },
    };
    if (lo >= tmin and hi <= tmax and lo <= hi) {
        return .{ .dom = try add_int_range(gpa, doms, @intCast(lo), @intCast(hi)), .total = true };
    }
    return .{ .dom = DomStore.int_any_id, .total = false };
}

fn mul_bounds(a: core_ir.DomNode, b: core_ir.DomNode) struct { i128, i128 } {
    assert(a.kind == .int_range);
    assert(b.kind == .int_range);
    const p0 = @as(i128, a.lo) * b.lo;
    const p1 = @as(i128, a.lo) * b.hi;
    const p2 = @as(i128, a.hi) * b.lo;
    const p3 = @as(i128, a.hi) * b.hi;
    return .{ @min(@min(p0, p1), @min(p2, p3)), @max(@max(p0, p1), @max(p2, p3)) };
}

pub fn update_defs(model: *CoreModel, def_masks: []NodeMask, masks: []const NodeMask) bool {
    assert(def_masks.len == model.defs.len);
    assert(masks.len == model.ir.tags.len);
    var changed = false;
    for (model.defs, 0..) |*def, di| {
        const fl = model.ir.meta[def.body].flags;
        const mk = masks[def.body];
        if (!std.meta.eql(def_masks[di], mk) or def.level != fl.level or
            def.may_error != fl.may_error or def.impure != fl.impure)
        {
            def_masks[di] = mk;
            def.level = fl.level;
            def.may_error = fl.may_error;
            def.impure = fl.impure;
            changed = true;
        }
    }
    return changed;
}

pub fn merge_child(
    ir: *const CoreIr,
    masks: []const NodeMask,
    cid: ExprId,
    fl: *ExprFlags,
    mk: *NodeMask,
) void {
    assert(cid < ir.meta.len);
    const cf = ir.meta[cid].flags;
    fl.may_error = fl.may_error or cf.may_error;
    fl.has_arith = fl.has_arith or cf.has_arith;
    fl.level = @max(fl.level, cf.level);
    fl.closed = fl.closed and cf.closed;
    fl.impure = fl.impure or cf.impure;
    mk.read_cur |= masks[cid].read_cur;
    mk.read_nxt |= masks[cid].read_nxt;
    mk.write_nxt |= masks[cid].write_nxt;
    mk.copy_mask |= masks[cid].copy_mask;
}

pub fn fill_pins(model: *CoreModel, masks: []const NodeMask) void {
    assert(masks.len == model.ir.tags.len);
    assert(model.var_names.len == model.var_count);
    for (model.groups) |*g| {
        const fl = model.ir.meta[g.root].flags;
        const mk = masks[g.root];
        g.level = fl.level;
        g.may_error = fl.may_error;
        g.closed = fl.closed;
        g.impure = fl.impure;
        g.read_cur = mk.read_cur;
        g.read_nxt = mk.read_nxt;
        g.write_nxt = mk.write_nxt;
        g.copy_mask = mk.copy_mask;
    }
    model.inv_read_union = @splat(0);
    model.inv_always_mask = 0;
    var inv_bit: u32 = 0;
    for (model.groups) |g| {
        if (g.kind != .invariant or inv_bit >= 64) continue;
        const bit = @as(u64, 1) << @intCast(inv_bit);
        if (g.read_cur == 0) model.inv_always_mask |= bit;
        var v: u6 = 0;
        while (v < 64) : (v += 1) {
            if ((g.read_cur & (@as(u64, 1) << v)) != 0) model.inv_read_union[v] |= bit;
            if (v == 63) break;
        }
        inv_bit += 1;
    }
    var ai: usize = 0;
    for (model.groups) |g| {
        if (g.kind != .action or ai >= model.action_dirty_inv.len) continue;
        var dirty: u64 = model.inv_always_mask;
        var v: u6 = 0;
        while (v < 64) : (v += 1) {
            if ((g.write_nxt & (@as(u64, 1) << v)) != 0) dirty |= model.inv_read_union[v];
            if (v == 63) break;
        }
        model.action_dirty_inv[ai] = dirty;
        ai += 1;
    }
}
