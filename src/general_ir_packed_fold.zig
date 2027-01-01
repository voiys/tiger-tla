//! PackedCode implication projections, jump remapping and constant-load folds.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const packed_dom = @import("general_ir_packed_dom.zig");
const packed_row = @import("packed_row.zig");
const FoldMatch = packed_dom.FoldMatch(Inst);
const ir_types = @import("general_ir_types.zig");
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const CompiledPred = ir_types.CompiledPred;
const general_ir = @import("general_ir.zig");
const CompiledModel = general_ir.CompiledModel;
const ImpProjItem = general_ir.ImpProjItem;
const ImpProjMask = general_ir.ImpProjMask;
const ir_common = @import("general_ir_common.zig");
const max_unit_locals = ir_common.max_unit_locals;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_imp_hoist = @import("general_ir_imp_hoist.zig");
const ir_packed = @import("general_ir_packed.zig");
const PackedCode = ir_packed.PackedCode;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;
const BuildOut = PackedCode.BuildOut;
const FieldEqGuard = PackedCode.FieldEqGuard;
const SlotFrame = PackedCode.SlotFrame;
const SlotWalkCtx = PackedCode.SlotWalkCtx;
const SpecCtx = PackedCode.SpecCtx;
const add_var_field_slots = PackedCode.add_var_field_slots;
const attach_bitset_masks = PackedCode.attach_bitset_masks;
const fuse_bitset_build_loops = PackedCode.fuse_bitset_build_loops;
const mark_bitset_desc_words = PackedCode.mark_bitset_desc_words;
const mark_slot_mask_full_words = PackedCode.mark_slot_mask_full_words;
const mark_var_full_words = PackedCode.mark_var_full_words;
const specialize_body = PackedCode.specialize_body;

pub fn mark_packed_type_words(
    schema: *const packed_row.PackedSchema,
    out: *const BuildOut,
    inst: Inst,
    wm: *[packed_row.max_flat_slots]packed_row.LeafId,
) bool {
    assert(schema.active);
    assert(inst.op == .check_packed_type or inst.op == .check_packed_type_idx1);
    if (inst.flags != 0 or inst.a >= out.type_checks.items.len) return false;
    const tc = out.type_checks.items[inst.a];
    if (inst.op == .check_packed_type_idx1) return mark_var_full_words(schema, tc.var_idx, wm);
    const base: usize = schema.var_slot_start[tc.var_idx];
    for (out.type_slots.items[tc.slot_start..][0..tc.slot_len]) |ts| {
        wm[base + ts.rel_slot] = std.math.maxInt(packed_row.LeafId);
    }
    return true;
}

pub fn push_imp_proj_call(
    sw: *const SlotWalkCtx,
    inst: Inst,
    stk: *[16]SlotFrame,
    sp: *usize,
    visited: *u64,
) bool {
    assert(sw.rec_entries.len == sw.rec_lens.len);
    assert(sp.* <= stk.len);
    if ((inst.flags & ~@as(u8, 1)) != 0 or inst.a >= sw.rec_entries.len) return false;
    const re = sw.rec_entries[inst.a];
    const rl = sw.rec_lens[inst.a];
    if (re == invalid_pc or rl == 0 or sp.* >= stk.len or inst.a >= 64) return false;
    const bit = @as(u64, 1) << @intCast(inst.a);
    if ((visited.* & bit) != 0) return true;
    visited.* |= bit;
    stk[sp.*] = .{ .s = re, .n = rl };
    sp.* += 1;
    return true;
}

const imp_proj_pure_op = std.enums.directEnumArray(Op, bool, 0, .{
    .load_cur_slot = false,
    .bit_test_slot = false,
    .eq_cur_bitset_const = false,
    .load_cur_var_field = false,
    .load_cur_var_idx1_field = false,
    .load_cur_var_idx2_field = false,
    .load_cur_var = false,
    .load_nxt_var = false,
    .eq_cur_nxt_var = false,
    .eq_nxt_var_except1 = false,
    .load_cur_var_idx1 = false,
    .load_cur_var_idx2 = false,
    .in_cur_bitset = false,
    .check_cur_fcn = false,
    .check_packed_type = false,
    .check_packed_type_idx1 = false,
    .choice_iter_bitset = false,
    .quant_init_bitset = false,
    .iter_push_bitset = false,
    .call_def = false,
    .eval_enabled = false,
    .fallback_ast = false,
    .assign_nxt = false,
    .assign_nxt_set_add = false,
    .bitset_nxt_upd = false,
    .assign_nxt_in = false,
    .unchanged_var = false,
    .unchanged_mask = false,
    .emit_action = false,
    .except_var_begin = false,
    .except_var_step = false,
    .except_var_slot = false,
    .except_var_write = false,
    .except_var_end = false,
    // Pure stack, literal, control-flow, and container ops read no state vars directly.
    .load_const = true,
    .load_def_cache = true,
    .eq_fcn_except1 = true,
    .load_packed_const = true,
    .load_schema_dom_idx1 = true,
    .load_local = true,
    .store_local = true,
    .clear_locals = true,
    .jmp_if_cached = true,
    .load_or_call_thunk = true,
    .ret_thunk = true,
    .pop = true,
    .dup = true,
    .eq = true,
    .ne = true,
    .eqv = true,
    .lt = true,
    .le = true,
    .gt = true,
    .ge = true,
    .add = true,
    .sub = true,
    .mul = true,
    .div_floor = true,
    .mod_op = true,
    .pow_op = true,
    .neg = true,
    .dot_dot = true,
    .not_op = true,
    .to_bool = true,
    .check_set = true,
    .jmp = true,
    .jmp_false = true,
    .jmp_true = true,
    .jmp_false_keep = true,
    .jmp_true_keep = true,
    .imp_check = true,
    .case_fail = true,
    .in_set = true,
    .not_in_set = true,
    .in_domain = true,
    .subseteq = true,
    .set_enum_subseteq = true,
    .set_cup = true,
    .set_cap = true,
    .set_diff = true,
    .powerset = true,
    .big_union = true,
    .domain = true,
    .seq_cat = true,
    .fcn_single = true,
    .fcn_combine = true,
    .cross = true,
    .fcn_set = true,
    .call_builtin = true,
    .fcn_apply = true,
    .field_access = true,
    .except_step = true,
    .except_unwind = true,
    .mk_tuple = true,
    .mk_record = true,
    .mk_rec_set = true,
    .mk_set = true,
    .quant_init = true,
    .pair_quant_init = true,
    .quant_next = true,
    .choose_init = true,
    .choose_next = true,
    .build_begin = true,
    .iter_push = true,
    .pair_iter_push = true,
    .iter_next = true,
    .build_push_filter = true,
    .build_push_val = true,
    .build_push_kv = true,
    .build_end = true,
    .rec_fold_rev_reduce = true,
    .choice_disj = true,
    .choice_iter_init = true,
    .choice_powerset_init = true,
    .guard_check = true,
    .assert_true = true,
    .check_in_set = true,
    .seq_iter_push = true,
    .select_idx_next = true,
    .sort_begin = true,
    .sort_step = true,
    .ret_def = true,
    .ret_val = true,
    .ret_bool = true,
});

pub const ImpProjWalk = struct {
    wm: [packed_row.max_flat_slots]packed_row.LeafId = @splat(0),
    unch_vars: u64 = 0,
    has_heavy: bool = false,
    stk: [16]SlotFrame = undefined,
    sp: usize = 0,
    visited: u64 = 0,
};

fn is_heavy_imp_pure_op(op: Op) bool {
    assert(@backingInt(op) < std.enums.values(Op).len);
    assert(@sizeOf(Op) == 1);
    return switch (op) {
        .quant_init,
        .pair_quant_init,
        .choose_init,
        .iter_push,
        .pair_iter_push,
        .build_begin,
        .seq_iter_push,
        .sort_begin,
        => true,
        else => false,
    };
}

pub fn step_imp_proj_inst(
    sw: *const SlotWalkCtx,
    inst: Inst,
    w: *ImpProjWalk,
) bool {
    const schema = sw.schema;
    assert(schema.active);
    assert(w.sp <= w.stk.len);
    assert(sw.rec_entries.len == sw.rec_lens.len);
    switch (inst.op) {
        .load_cur_slot => {
            if (inst.a >= schema.total_slots) return false;
            w.wm[inst.a] = std.math.maxInt(packed_row.LeafId);
        },
        .bit_test_slot => if (inst.b != invalid_u16) {
            if (inst.a >= schema.total_slots) return false;
            w.wm[inst.a] |= @as(packed_row.LeafId, 1) << @intCast(inst.b & 31);
        },
        .eq_cur_bitset_const => if (inst.b != invalid_u16) {
            if (!mark_var_full_words(schema, inst.a, &w.wm)) return false;
        },
        .load_cur_var_field, .load_cur_var_idx1_field, .load_cur_var_idx2_field => {
            if ((inst.flags & ~@as(u8, 1)) != 0) return false;
            const d: u8 = if (inst.op == .load_cur_var_field)
                0
            else if (inst.op == .load_cur_var_idx1_field) 1 else 2;
            var sm = packed_row.slot_mask_empty;
            add_var_field_slots(schema, sw.model, inst.a, inst.b, d, &sm);
            mark_slot_mask_full_words(sm, schema.total_slots, &w.wm);
        },
        .eq_cur_nxt_var => {
            if (inst.a >= schema.n_vars) return false;
            if (inst.a < 64) {
                w.unch_vars |= @as(u64, 1) << @intCast(inst.a);
            } else if (!mark_var_full_words(schema, inst.a, &w.wm)) {
                return false;
            }
        },
        .load_cur_var,
        .load_nxt_var,
        .eq_nxt_var_except1,
        .load_cur_var_idx1,
        .load_cur_var_idx2,
        .in_cur_bitset,
        .check_cur_fcn,
        => return mark_var_full_words(schema, inst.a, &w.wm),
        .check_packed_type, .check_packed_type_idx1 => {
            return mark_packed_type_words(schema, sw.out, inst, &w.wm);
        },
        .choice_iter_bitset => {
            w.has_heavy = true;
            return mark_bitset_desc_words(schema, sw.out, inst.b, &w.wm);
        },
        .quant_init_bitset, .iter_push_bitset => {
            w.has_heavy = true;
            return mark_bitset_desc_words(schema, sw.out, inst.c, &w.wm);
        },
        .call_def => {
            w.has_heavy = true;
            return push_imp_proj_call(sw, inst, &w.stk, &w.sp, &w.visited);
        },
        else => {
            if (is_heavy_imp_pure_op(inst.op)) w.has_heavy = true;
            return imp_proj_pure_op[@backingInt(inst.op)];
        },
    }
    return true;
}

fn resolve_unch_only_vars(
    schema: *const packed_row.PackedSchema,
    w: *ImpProjWalk,
) u64 {
    assert(schema.active);
    assert(schema.n_vars <= packed_row.max_vars);
    var unch_only: u64 = w.unch_vars;
    var um = w.unch_vars;
    while (um != 0) : (um &= um - 1) {
        const vi: u16 = @intCast(@ctz(um));
        const st: usize = schema.var_slot_start[vi];
        const cnt: usize = schema.var_slot_count[vi];
        if (cnt == 0) {
            unch_only &= ~(@as(u64, 1) << @intCast(vi));
            continue;
        }
        var read_by_val = false;
        for (st..st + cnt) |si| {
            if (w.wm[si] != 0) {
                read_by_val = true;
                break;
            }
        }
        if (read_by_val) {
            _ = mark_var_full_words(schema, vi, &w.wm);
            unch_only &= ~(@as(u64, 1) << @intCast(vi));
        }
    }
    return unch_only;
}

pub fn compute_one_imp_proj(
    gpa: std.mem.Allocator,
    sw: *const SlotWalkCtx,
    cp: CompiledPred,
    entry: u32,
    len: u32,
    items_out: *std.ArrayList(ImpProjItem),
) error{OutOfMemory}!ImpProjMask {
    const schema = sw.schema;
    assert(schema.active);
    assert(sw.rec_entries.len == sw.rec_lens.len);
    // compile_one_pred already rejects effects and shadowed operators. A pure
    // partial expression may trap, so only successful Boolean evaluations are stored.
    if (!cp.masks_closed or entry == invalid_pc or len == 0) return .{};
    var w: ImpProjWalk = .{ .sp = 1 };
    w.stk[0] = .{ .s = entry, .n = len };
    while (w.sp > 0) {
        w.sp -= 1;
        const fr = w.stk[w.sp];
        for (sw.out.code.items[fr.s..][0..fr.n]) |inst| {
            if (!step_imp_proj_inst(sw, inst, &w)) return .{};
        }
    }
    const unch_only = resolve_unch_only_vars(schema, &w);
    const start = items_out.items.len;
    if (start + schema.total_slots + schema.n_vars > std.math.maxInt(u16)) return .{};
    var any_dropped = false;
    var full_count: usize = 0;
    for (0..schema.total_slots) |si| {
        if (w.wm[si] == 0) {
            any_dropped = true;
            continue;
        }
        if (schema.slot_is_raw[si] and w.wm[si] != std.math.maxInt(packed_row.LeafId)) {
            any_dropped = true;
        }
        try items_out.append(gpa, .{
            .slot = @intCast(si),
            .is_raw = schema.slot_is_raw[si],
            .word_mask = w.wm[si],
        });
        full_count += 1;
    }
    var um = unch_only;
    while (um != 0) : (um &= um - 1) {
        const vi: u16 = @intCast(@ctz(um));
        try items_out.append(gpa, .{ .slot = vi, .is_raw = false, .word_mask = 0 });
    }
    const total_items = items_out.items.len - start;
    const max_full: usize = if (w.has_heavy) 24 else 8;
    const max_total: usize = if (w.has_heavy) 32 else 16;
    if (!any_dropped or total_items == 0 or full_count > max_full or total_items > max_total) {
        items_out.shrinkRetainingCapacity(start);
        return .{};
    }
    return .{
        .active = true,
        .item_start = @intCast(start),
        .item_len = @intCast(total_items),
    };
}

pub fn build_imp_proj_masks(
    gpa: std.mem.Allocator,
    sw: *const SlotWalkCtx,
    res: *PackedCode,
    imp_lens: []const u32,
) error{OutOfMemory}!void {
    const model = sw.model;
    assert(sw.schema.active);
    assert(model.implied_actions.len == res.imp_entries.len);
    if (model.implied_actions.len == 0) return;
    const masks = try gpa.alloc(ImpProjMask, model.implied_actions.len);
    errdefer gpa.free(masks);
    var items: std.ArrayList(ImpProjItem) = .empty;
    errdefer items.deinit(gpa);
    for (model.implied_actions, 0..) |cp, pi| {
        masks[pi] = try compute_one_imp_proj(
            gpa,
            sw,
            cp,
            res.imp_entries[pi],
            imp_lens[pi],
            &items,
        );
    }
    res.imp_proj_masks = masks;
    res.imp_proj_items = try items.toOwnedSlice(gpa);
}

pub fn specialize_unit(
    model: *const CompiledModel,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    entry: u32,
    body_len: u32,
    out: *BuildOut,
) error{OutOfMemory}!u32 {
    assert(entry + body_len <= model.code.len);
    assert(body_len > 0);
    assert(out.code.items.len == out.spans.items.len);
    const out_entry: u32 = @intCast(out.code.items.len);
    try specialize_body(model, schema, pool, entry, body_len, out);
    if (schema.has_raw_slots and body_len <= 4096) {
        fuse_bitset_build_loops(schema, out.code.items[out_entry..]);
        try attach_bitset_masks(
            out.gpa,
            model,
            schema,
            pool,
            out.code.items[out_entry..],
            &out.descs,
            &out.masks,
        );
    }
    if (out.allow_nxt_bitset) {
        for (model.implied_actions) |cp| {
            if (cp.entry == entry and cp.code_len == body_len) {
                try ir_imp_hoist.try_append_hoisted_in_place(
                    model,
                    schema,
                    pool,
                    cp,
                    out_entry,
                    out,
                );
                break;
            }
        }
    }
    return out_entry;
}

pub fn mark_jump_targets(body: []const Inst, is_target: []bool) void {
    packed_dom.mark_jump_targets(Op, Inst, body, is_target);
}

pub fn remap_jump_targets(out: []Inst, old_to_new: []const u16) void {
    packed_dom.remap_jump_targets(Op, Inst, out, old_to_new);
}

pub fn try_fold_bitset_eq_const(sc: *const SpecCtx, i: usize) error{OutOfMemory}!?FoldMatch {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    if (i + 2 >= body.len or sc.tgt[i + 1] or sc.tgt[i + 2]) return null;
    const cmp = body[i + 2];
    if ((cmp.op != .eq and cmp.op != .ne) or cmp.flags != 0) return null;
    var vi: u16 = 0;
    var ci: u16 = 0;
    if (body[i].op == .load_cur_var and body[i].flags == 0 and body[i + 1].op == .load_const) {
        vi = body[i].a;
        ci = body[i + 1].a;
    } else if (body[i].op == .load_const and body[i + 1].op == .load_cur_var and
        body[i + 1].flags == 0)
    {
        ci = body[i].a;
        vi = body[i + 1].a;
    } else {
        return null;
    }
    if (vi >= sc.schema.n_vars or ci >= sc.model.consts.len) return null;
    const univ = sc.schema.bitset_univ_of_var(vi) orelse return null;
    const neg: u8 = @intFromBool(cmp.op == .ne);
    const no_match: FoldMatch = .{
        .inst = .{ .op = .eq_cur_bitset_const, .flags = neg, .a = vi, .b = invalid_u16 },
        .consumed = 3,
    };
    const cval = sc.model.consts[ci];
    if (!sc.pool.is_set(cval)) return no_match;
    const saved_err = sc.pool.err_msg.items.len;
    defer sc.pool.restore_err_len(saved_err);
    if (Compiler.bounded_set_upper(sc.pool, cval, 256) == null) return null;
    const en = sc.pool.elems(cval) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return null;
    const cnt: usize = sc.schema.var_slot_count[vi];
    var want: [packed_row.max_bitset_words]packed_row.LeafId = @splat(0);
    for (sc.pool.kids_slice(en)) |el| {
        const looked = univ.lookup(sc.pool, el) catch |err| {
            return ir_common.null_unless_oom(FoldMatch, err);
        };
        const bit = looked orelse return no_match;
        want[bit >> 5] |= @as(packed_row.LeafId, 1) << @intCast(bit & 31);
    }
    if (sc.out.masks.items.len + cnt >= invalid_u16) return null;
    const off: u16 = @intCast(sc.out.masks.items.len);
    try sc.out.masks.appendSlice(sc.out.gpa, want[0..cnt]);
    return .{
        .inst = .{ .op = .eq_cur_bitset_const, .flags = neg, .a = vi, .b = off },
        .consumed = 3,
    };
}

pub fn try_fold_bitset(sc: *const SpecCtx, i: usize) error{OutOfMemory}!?FoldMatch {
    return packed_dom.try_fold_bitset(Op, Inst, domain_loop_flag, sc, i);
}

pub fn try_fold_ctor_write(sc: *const SpecCtx, i: usize) ?FoldMatch {
    return packed_dom.try_fold_ctor_write(Inst, sc, i);
}

pub fn try_fold_set_elem(body: []const Inst, is_target: []const bool, i: usize) ?FoldMatch {
    return packed_dom.try_fold_set_elem(Inst, body, is_target, i);
}

pub fn try_fold_load_or_except(
    sc: *const SpecCtx,
    i: usize,
    cur_ev: u16,
) error{OutOfMemory}!?FoldMatch {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    if (try_fold_ctor_write(sc, i)) |m| return m;
    if (sc.schema.has_raw_slots) if (try try_fold_bitset(sc, i)) |m| return m;
    if (try_fold_set_elem(body, sc.tgt, i)) |m| return m;
    const cur = body[i];
    const has1 = i + 1 < body.len and !sc.tgt[i + 1];
    if (cur.op == .load_cur_var_idx2 and cur.a < sc.schema.n_vars and
        has1 and body[i + 1].op == .field_access)
    {
        return .{
            .inst = .{
                .op = .load_cur_var_idx2_field,
                .flags = cur.flags,
                .a = cur.a,
                .b = body[i + 1].a,
            },
            .consumed = 2,
        };
    }
    if (cur.op == .load_cur_var and cur.a < sc.schema.n_vars) {
        if (sc.schema.resolve_leaf_slot(sc.pool, cur.a, none, none)) |slot| {
            return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 1 };
        }
    }
    if (cur.op == .load_cur_var_field and cur.flags == 0 and cur.a < sc.schema.n_vars) {
        const fld = sc.model.field_names[cur.b];
        if (sc.schema.resolve_field_leaf_slot(sc.pool, cur.a, none, fld)) |slot| {
            return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 1 };
        }
    }
    if (cur.op == .load_const) return try_fold_const_load(sc, i, cur_ev);
    return try_fold_unchanged(body, sc.tgt, i);
}

pub fn try_fold_const_load(sc: *const SpecCtx, i: usize, cur_ev: u16) ?FoldMatch {
    const body = sc.body;
    assert(i < body.len);
    assert(body[i].op == .load_const);
    assert(sc.tgt.len == body.len + 1);
    const k1 = sc.model.consts[body[i].a];
    const has1 = i + 1 < body.len and !sc.tgt[i + 1];
    if (has1 and i + 2 < body.len and !sc.tgt[i + 2] and
        body[i + 1].op == .load_const and
        body[i + 2].op == .load_cur_var_idx2 and body[i + 2].flags == 0)
    {
        const k2 = sc.model.consts[body[i + 1].a];
        if (sc.schema.resolve_leaf_slot(sc.pool, body[i + 2].a, k1, k2)) |slot| {
            return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 3 };
        }
    }
    if (has1 and body[i + 1].flags == 0) {
        const n1 = body[i + 1];
        const slot_opt: ?u16 = if (n1.op == .load_cur_var_idx1)
            sc.schema.resolve_leaf_slot(sc.pool, n1.a, k1, none)
        else if (n1.op == .load_cur_var_idx1_field)
            sc.schema.resolve_field_leaf_slot(sc.pool, n1.a, k1, sc.model.field_names[n1.b])
        else
            null;
        if (slot_opt) |slot| {
            return .{ .inst = .{ .op = .load_cur_slot, .a = slot }, .consumed = 2 };
        }
    }
    return if (cur_ev != invalid_u16) try_fold_except(sc, i, cur_ev, k1) else null;
}

pub fn try_fold_except(sc: *const SpecCtx, i: usize, cur_ev: u16, k1: ValueId) ?FoldMatch {
    const body = sc.body;
    assert(cur_ev < sc.schema.n_vars);
    assert(i < body.len);
    assert(body[i].op == .load_const);
    const two_lvl = i + 3 < body.len and !sc.tgt[i + 1] and
        !sc.tgt[i + 2] and !sc.tgt[i + 3] and
        body[i + 1].op == .except_var_step and body[i + 1].c == 0 and body[i + 1].flags == 0 and
        body[i + 2].op == .load_const and
        body[i + 3].op == .except_var_step and body[i + 3].c == 1 and body[i + 3].flags != 0;
    const one_lvl = !two_lvl and i + 1 < body.len and !sc.tgt[i + 1] and
        body[i + 1].op == .except_var_step and body[i + 1].c == 0 and body[i + 1].flags != 0;
    if (!two_lvl and !one_lvl) return null;
    const k2 = if (two_lvl) sc.model.consts[body[i + 2].a] else none;
    const step = if (two_lvl) body[i + 3] else body[i + 1];
    const flat = sc.schema.resolve_leaf_slot(sc.pool, cur_ev, k1, k2) orelse return null;
    return .{
        .inst = .{
            .op = .except_var_slot,
            .flags = step.flags,
            .a = step.a,
            .b = flat - sc.schema.var_slot_start[cur_ev],
            .c = @intFromBool(two_lvl),
        },
        .consumed = if (two_lvl) 4 else 2,
    };
}

pub fn try_fold_unchanged(body: []const Inst, is_target: []const bool, i: usize) ?FoldMatch {
    assert(i < body.len);
    assert(is_target.len == body.len + 1);
    if (body[i].op != .unchanged_var or body[i].a >= 32) return null;
    var mask: u32 = @as(u32, 1) << @intCast(body[i].a);
    var k: usize = i + 1;
    while (k < body.len and !is_target[k] and body[k].op == .unchanged_var and body[k].a < 32) {
        const bit: u32 = @as(u32, 1) << @intCast(body[k].a);
        if ((mask & bit) != 0) break;
        mask |= bit;
        k += 1;
    }
    const run_len = k - i;
    if (run_len < 2) return null;
    return .{
        .inst = .{
            .op = .unchanged_mask,
            .a = @truncate(mask),
            .b = @truncate(mask >> 16),
        },
        .consumed = run_len,
    };
}

pub fn try_emit_bitset_build(sc: *const SpecCtx, i: usize, new_rel: u16) error{OutOfMemory}!bool {
    const schema = sc.schema;
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    if (!schema.has_raw_slots or i + 3 >= body.len) return false;
    if (sc.tgt[i + 1] or sc.tgt[i + 2] or sc.tgt[i + 3]) return false;
    const is_nxt = sc.out.allow_nxt_bitset and body[i].op == .load_nxt_var;
    if ((body[i].op != .load_cur_var and !is_nxt) or body[i].a >= schema.n_vars) return false;
    if (schema.bitset_univ_of_var(body[i].a) == null) return false;
    if (body[i + 1].op != .check_set or body[i + 2].op != .build_begin or
        body[i + 3].op != .iter_push or (body[i + 3].flags & domain_loop_flag) != 0)
    {
        return false;
    }
    const vi = body[i].a;
    const enc_vi: u16 = if (is_nxt) (vi | 0x8000) else vi;
    const nx = body[i + 3];
    for (0..4) |d| sc.old_to_new[i + d] = new_rel;
    try sc.out.emit(body[i + 2], sc.spans[i + 2]);
    try sc.out.emit(.{
        .op = .iter_push_bitset,
        .flags = nx.flags,
        .a = nx.a,
        .b = nx.b,
        .c = enc_vi,
    }, sc.spans[i + 3]);
    return true;
}

pub fn next_except_var(schema: *const packed_row.PackedSchema, cur_ev: u16, inst: Inst) u16 {
    assert(schema.active);
    assert(cur_ev == invalid_u16 or cur_ev < schema.n_vars);
    if (inst.op == .except_var_begin) {
        return if (inst.a < schema.n_vars and
            schema.nodes[schema.var_roots[inst.a]].kind != .leaf)
            inst.a
        else
            invalid_u16;
    }
    return switch (inst.op) {
        .except_var_end,
        .emit_action,
        .choice_disj,
        .choice_iter_init,
        .choice_iter_bitset,
        .choice_powerset_init,
        .fallback_ast,
        .ret_val,
        .ret_bool,
        => invalid_u16,
        else => cur_ev,
    };
}

pub fn is_false_exit(out: []const Inst, idx: usize, term_op: Op) bool {
    assert(idx < out.len);
    assert(term_op == .guard_check or term_op == .quant_next or term_op == .build_push_filter);
    const op = out[idx].op;
    if (op == term_op or
        (term_op == .build_push_filter and op == .bitset_nxt_upd and out[idx].flags >= 4))
    {
        return true;
    }
    if (term_op == .build_push_filter and op == .jmp_false and
        out[idx].a < out.len and out[out[idx].a].op == .iter_next)
    {
        return true;
    }
    if (op != .jmp_false_keep) return false;
    var cur: usize = out[idx].a;
    var hops: u8 = 0;
    while (cur < out.len and hops < 16) : (hops += 1) {
        const cop = out[cur].op;
        if (cop == term_op or
            (term_op == .build_push_filter and cop == .bitset_nxt_upd and out[cur].flags >= 4))
        {
            return true;
        }
        if (term_op == .build_push_filter and cop == .jmp_false and
            out[cur].a < out.len and out[out[cur].a].op == .iter_next)
        {
            return true;
        }
        if (cop != .jmp_false_keep) return false;
        cur = out[cur].a;
    }
    return false;
}

pub fn match_field_eq_guard(out: []const Inst, p: usize, slot: u16, term_op: Op) ?FieldEqGuard {
    assert(p < out.len);
    assert(slot < max_unit_locals);
    if (p + 4 >= out.len or (out[p + 3].op != .eq and out[p + 3].op != .in_set)) return null;
    const is_in_set = out[p + 3].op == .in_set;
    var fi: u16 = 0;
    var ci: u16 = 0;
    if (out[p].op == .load_local and out[p].a == slot and
        out[p + 1].op == .field_access and out[p + 2].op == .load_const)
    {
        fi = out[p + 1].a;
        ci = out[p + 2].a;
    } else if (!is_in_set and out[p].op == .load_const and
        out[p + 1].op == .load_local and out[p + 1].a == slot and
        out[p + 2].op == .field_access)
    {
        ci = out[p].a;
        fi = out[p + 2].a;
    } else {
        return null;
    }
    if (!is_false_exit(out, p + 4, term_op)) return null;
    const stop = (out[p + 4].op != .guard_check and out[p + 4].op != .jmp_false_keep);
    return .{ .fi = fi, .ci = ci, .is_in_set = is_in_set, .stop = stop };
}

test {
    _ = @import("general_bfs_imp_opt_tests.zig");
}
