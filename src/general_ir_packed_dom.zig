//! Cold packed-schema domain builders, shape type-check compilation, jump-target remapping,
//! and bitset-build loop fusion helpers for `PackedCode` in `general_ir.zig`.
//!
//! Stateless compile-time helpers with zero runtime recursion and zero dependency on
//! `pipeline.zig` or `general_ir.zig`.
const std = @import("std");
const assert = std.debug.assert;
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const invalid_u16: u16 = std.math.maxInt(u16);

/// `null` for an evaluation failure; `error.OutOfMemory` is forwarded, never swallowed.
fn null_unless_oom(T: type, err: value.Error) error{OutOfMemory}!?T {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.EvalFailed => null,
    };
}

pub fn FoldMatch(Inst: type) type {
    return struct { inst: Inst, consumed: usize };
}

pub fn build_node_dom_val(
    pool: *ValuePool,
    schema: *const packed_row.PackedSchema,
    node_idx: u16,
) error{OutOfMemory}!?ValueId {
    assert(schema.active);
    assert(node_idx < schema.nodes.len);
    assert(pool.empty_set != none);
    const nd = schema.nodes[node_idx];
    const saved_err = pool.err_msg.items.len;
    defer pool.restore_err_len(saved_err);
    return switch (nd.kind) {
        .fixed_tuple => pool.mk_interval(1, nd.len) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => null,
        },
        .fixed_fcn => switch (nd.dom_kind) {
            .int_range => pool.mk_interval(
                nd.int_lo,
                nd.int_lo + @as(i64, nd.len) - 1,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => null,
            },
            .perm_keys => pool.mk_set(
                schema.dom_keys[nd.key_start..][0..nd.len],
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => null,
            },
            else => null,
        },
        .fixed_record => blk: {
            if (nd.len > 64) break :blk null;
            var ks: [64]ValueId = undefined;
            for (schema.field_names[nd.key_start..][0..nd.len], 0..) |fid, k| {
                ks[k] = pool.mk_str(fid) catch |err|
                    if (err == error.OutOfMemory) return error.OutOfMemory else break :blk null;
            }
            break :blk pool.mk_set(ks[0..nd.len]) catch |err|
                if (err == error.OutOfMemory) return error.OutOfMemory else null;
        },
        else => null,
    };
}

pub fn schema_dom_exact_eq(
    pool: *ValuePool,
    schema: *const packed_row.PackedSchema,
    node_idx: u16,
    dom: ValueId,
) error{OutOfMemory}!bool {
    assert(schema.active);
    assert(node_idx < schema.nodes.len);
    assert(dom != none);
    if (!pool.is_set(dom) or !pool.get(dom).fin) return false;
    const saved_err = pool.err_msg.items.len;
    defer pool.restore_err_len(saved_err);
    const nd_dom = (try build_node_dom_val(pool, schema, node_idx)) orelse return false;
    return pool.value_eq(nd_dom, dom) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else false;
}

pub fn bitset_in_subset_univ(
    pool: *ValuePool,
    univ: *const packed_row.BitsetUniv,
    target_univ: ValueId,
) error{OutOfMemory}!bool {
    assert(univ.elems.len > 0);
    assert(target_univ != none);
    assert(pool.empty_set != none);
    if (univ.univ_set == target_univ) return true;
    const saved_err = pool.err_msg.items.len;
    defer pool.restore_err_len(saved_err);
    for (univ.elems) |ev| {
        const m = packed_row.fast_set_mem(pool, ev, target_univ) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else return false;
        if (m != true) return false;
    }
    return true;
}

pub const TypeWork = struct { node_idx: u16, set_vid: ValueId, rel_slot: u16 };

fn push_shape_children(
    schema: *const packed_row.PackedSchema,
    fr: TypeWork,
    n: u16,
    sub_fn_val: ValueId,
    pool: *const ValuePool,
    kids_base: u32,
    stk: *[256]TypeWork,
    sp: *usize,
) void {
    assert(fr.node_idx < schema.nodes.len);
    assert(sp.* + n <= stk.len);
    var k: u16 = n;
    while (k > 0) {
        k -= 1;
        const ch = schema.child_at(fr.node_idx, k);
        const sv = if (sub_fn_val != none) sub_fn_val else pool.kid(fr.set_vid, kids_base + k);
        stk[sp.*] = .{
            .node_idx = ch.child_node,
            .set_vid = sv,
            .rel_slot = fr.rel_slot + ch.rel_slot,
        };
        sp.* += 1;
    }
}

fn match_shape_step(
    pool: *ValuePool,
    schema: *const packed_row.PackedSchema,
    fr: TypeWork,
    stk: *[256]TypeWork,
    sp: *usize,
    raw_rel: *[packed_row.max_flat_slots]u16,
    raw_set: *[packed_row.max_flat_slots]ValueId,
    n_slots: *u16,
) error{OutOfMemory}!bool {
    assert(fr.node_idx < schema.nodes.len);
    assert(fr.set_vid != none);
    assert(sp.* <= stk.len);
    if (ValuePool.is_scratch(fr.set_vid)) return false;
    const e = pool.get(fr.set_vid);
    if (!ValuePool.is_set_tag(e.tag) or e.tag == .filter_set) return false;
    const nd = schema.nodes[fr.node_idx];
    switch (nd.kind) {
        .leaf => {
            if (n_slots.* >= packed_row.max_flat_slots) return false;
            raw_rel[n_slots.*] = fr.rel_slot;
            raw_set[n_slots.*] = fr.set_vid;
            n_slots.* += 1;
            return true;
        },
        .bitset_set => {
            if (e.tag != .subset) return false;
            return bitset_in_subset_univ(pool, &schema.bitset_univs[nd.key_start], e.a);
        },
        .fixed_record => {
            if (e.tag != .rec_set or e.n != nd.len or sp.* + nd.len > stk.len) return false;
            for (schema.field_names[nd.key_start..][0..nd.len], 0..) |fid, k| {
                if (pool.kid(fr.set_vid, @intCast(k)) != fid) return false;
            }
            push_shape_children(schema, fr, nd.len, none, pool, e.n, stk, sp);
            return true;
        },
        .fixed_fcn => {
            if (e.tag != .fcn_set or sp.* + nd.len > stk.len) return false;
            if (!try schema_dom_exact_eq(pool, schema, fr.node_idx, e.a)) return false;
            push_shape_children(schema, fr, nd.len, e.b, pool, 0, stk, sp);
            return true;
        },
        .fixed_tuple => {
            if (sp.* + nd.len > stk.len) return false;
            if (e.tag == .cross and e.n == nd.len) {
                push_shape_children(schema, fr, nd.len, none, pool, 0, stk, sp);
                return true;
            }
            if (e.tag == .seq_set) {
                push_shape_children(schema, fr, nd.len, e.a, pool, 0, stk, sp);
                return true;
            }
            if (e.tag == .fcn_set and
                try schema_dom_exact_eq(pool, schema, fr.node_idx, e.a))
            {
                push_shape_children(schema, fr, nd.len, e.b, pool, 0, stk, sp);
                return true;
            }
            return false;
        },
    }
}

pub fn build_packed_type_check(
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    vi: u16,
    index_depth: u8,
    node_idx: u16,
    child_stride: u16,
    set_vid: ValueId,
    out: anytype,
) error{OutOfMemory}!?u16 {
    assert(vi < schema.n_vars);
    assert(node_idx < schema.nodes.len);
    assert(index_depth <= 1);
    if (out.type_checks.items.len >= std.math.maxInt(u16)) return null;
    var stk: [256]TypeWork = undefined;
    var sp: usize = 1;
    stk[0] = .{ .node_idx = node_idx, .set_vid = set_vid, .rel_slot = 0 };
    var raw_rel: [packed_row.max_flat_slots]u16 = undefined;
    var raw_set: [packed_row.max_flat_slots]ValueId = undefined;
    var n_slots: u16 = 0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const ok = try match_shape_step(
            pool,
            schema,
            stk[sp],
            &stk,
            &sp,
            &raw_rel,
            &raw_set,
            &n_slots,
        );
        if (!ok) return null;
    }
    if (sp > 0) return null;
    const saved_sets = out.type_sets.items.len;
    const saved_masks = out.type_var_masks;
    const slot_start: u32 = @intCast(out.type_slots.items.len);
    var j: usize = 0;
    while (j < n_slots) : (j += 1) {
        const sid = (try out.intern_type_set(raw_set[j], vi)) orelse {
            out.type_sets.shrinkRetainingCapacity(saved_sets);
            out.type_var_masks = saved_masks;
            out.type_slots.shrinkRetainingCapacity(slot_start);
            return null;
        };
        try out.type_slots.append(out.gpa, .{ .rel_slot = raw_rel[j], .set_idx = sid });
    }
    const check_id: u16 = @intCast(out.type_checks.items.len);
    try out.type_checks.append(out.gpa, .{
        .var_idx = vi,
        .index_depth = index_depth,
        .child_stride = child_stride,
        .slot_start = slot_start,
        .slot_len = n_slots,
    });
    return check_id;
}

pub fn try_fold_schema_dom(
    Inst: type,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    cur: Inst,
    out: anytype,
) error{OutOfMemory}!?FoldMatch(Inst) {
    assert(cur.op == .load_cur_var or cur.op == .load_cur_var_idx1);
    assert(cur.a < schema.n_vars);
    const vi = cur.a;
    const root_idx = schema.var_roots[vi];
    const root = schema.nodes[root_idx];
    const target_ni: u16 = if (cur.op == .load_cur_var) root_idx else blk: {
        if (root.kind == .leaf or root.kind == .bitset_set or !root.uniform) return null;
        break :blk root.child_node;
    };
    const raw_dom = (try build_node_dom_val(pool, schema, target_ni)) orelse return null;
    const saved_err = pool.err_msg.items.len;
    defer pool.restore_err_len(saved_err);
    const prom = pool.promote(raw_dom) catch |err|
        if (err == error.OutOfMemory) return error.OutOfMemory else return null;
    const ci = (try out.intern_extra_const(prom)) orelse return null;
    return if (cur.op == .load_cur_var)
        .{ .inst = .{ .op = .load_packed_const, .a = ci }, .consumed = 2 }
    else
        .{ .inst = .{ .op = .load_schema_dom_idx1, .a = vi, .b = ci }, .consumed = 2 };
}

pub fn resolve_packed_const(model: anytype, inst: anytype, out: anytype) ?ValueId {
    assert(model.code.len == model.spans.len);
    assert(out.code.items.len == out.spans.items.len);
    return switch (inst.op) {
        .load_const => model.consts[inst.a],
        .load_def_cache => out.def_cache.get(model.def_keys[inst.a]),
        else => null,
    };
}

pub fn try_lift_forall_type_check(
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    cl: anytype,
    single_slice: anytype,
    out: anytype,
) error{OutOfMemory}!?u16 {
    assert(schema.active);
    assert(cl.kind == .forall_fcn1);
    if (cl.other_read_mask != 0 or @popCount(cl.target_mask) != 1) return null;
    if (cl.target_var >= schema.n_vars or cl.dom1 == none) return null;
    if (single_slice.len != 3 or single_slice[0].op != .load_local or
        single_slice[0].a != 0 or single_slice[1].op != .check_packed_type_idx1 or
        single_slice[1].flags != 0 or single_slice[2].op != .ret_bool) return null;
    const root_idx = schema.var_roots[cl.target_var];
    const nd = schema.nodes[root_idx];
    if (nd.kind == .leaf or nd.kind == .bitset_set or !nd.uniform or nd.len == 0) return null;
    if (!try schema_dom_exact_eq(pool, schema, root_idx, cl.dom1)) return null;
    const tc = out.type_checks.items[single_slice[1].a];
    if (tc.var_idx != cl.target_var or tc.child_stride == 0) return null;
    const total = @as(usize, nd.len) * tc.slot_len;
    if (total == 0 or total > packed_row.max_flat_slots) return null;
    if (out.type_checks.items.len >= std.math.maxInt(u16)) return null;
    const sbase: u32 = @intCast(out.type_slots.items.len);
    try out.type_slots.ensureUnusedCapacity(out.gpa, total);
    const tmpl_start: usize = tc.slot_start;
    var k: u16 = 0;
    while (k < nd.len) : (k += 1) {
        const off: u16 = k * tc.child_stride;
        for (0..tc.slot_len) |j| {
            const ts = out.type_slots.items[tmpl_start + j];
            out.type_slots.appendAssumeCapacity(.{
                .rel_slot = off + ts.rel_slot,
                .set_idx = ts.set_idx,
            });
        }
    }
    const id: u16 = @intCast(out.type_checks.items.len);
    try out.type_checks.append(out.gpa, .{
        .var_idx = cl.target_var,
        .slot_start = sbase,
        .slot_len = @intCast(total),
    });
    return id;
}

pub fn is_cheap_jit_clause(Inst: type, slice: []const Inst) bool {
    assert(slice.len > 0);
    assert(slice.len <= std.math.maxInt(u32));
    if (slice.len > 128) return false;
    for (slice) |inst| {
        switch (inst.op) {
            .call_def,
            .build_begin,
            .set_cup,
            .set_diff,
            .set_cap,
            .call_builtin,
            .choose_init,
            .pair_quant_init,
            .pair_iter_push,
            .set_enum_subseteq,
            => return false,
            else => {},
        }
    }
    return true;
}

pub inline fn map_jump_target_op(
    Op: type,
    op: Op,
) enum { none, a, b, ab, choose, except_var } {
    comptime assert(@typeInfo(Op) == .@"enum");
    assert(@backingInt(op) < std.enums.values(Op).len);
    return switch (op) {
        .jmp, .jmp_false, .jmp_true, .jmp_false_keep, .jmp_true_keep => .a,
        .imp_check, .choice_disj, .iter_next, .sort_step => .a,
        .jmp_if_cached, .load_or_call_thunk, .except_step, .except_var_step => .b,
        .quant_init, .quant_init_bitset, .pair_quant_init, .iter_push => .b,
        .iter_push_bitset, .pair_iter_push, .seq_iter_push, .sort_begin => .b,
        .choose_init => .choose,
        .except_var_begin => .except_var,
        .quant_next, .choose_next, .select_idx_next => .ab,
        else => .none,
    };
}

pub fn mark_jump_targets(
    Op: type,
    Inst: type,
    body: []const Inst,
    is_target: []bool,
) void {
    assert(is_target.len == body.len + 1);
    assert(body.len > 0);
    for (body) |inst| {
        switch (map_jump_target_op(Op, inst.op)) {
            .a => if (inst.a <= body.len) {
                is_target[inst.a] = true;
            },
            .b => if (inst.b <= body.len) {
                is_target[inst.b] = true;
            },
            .choose => if ((inst.flags & 0x40) == 0 and inst.b <= body.len) {
                is_target[inst.b] = true;
            },
            .except_var => if (inst.flags == 1 and inst.b <= body.len) {
                is_target[inst.b] = true;
            },
            .ab => {
                if (inst.a <= body.len) is_target[inst.a] = true;
                if (inst.b <= body.len) is_target[inst.b] = true;
            },
            .none => {},
        }
    }
}

pub fn remap_jump_targets(
    Op: type,
    Inst: type,
    out: []Inst,
    old_to_new: []const u16,
) void {
    assert(out.len > 0);
    assert(old_to_new.len > 0);
    for (out) |*inst| {
        switch (map_jump_target_op(Op, inst.op)) {
            .a => inst.a = old_to_new[inst.a],
            .b => inst.b = old_to_new[inst.b],
            .choose => if ((inst.flags & 0x40) == 0) {
                inst.b = old_to_new[inst.b];
            },
            .except_var => if (inst.flags == 1) {
                inst.b = old_to_new[inst.b];
            },
            .ab => {
                inst.a = old_to_new[inst.a];
                inst.b = old_to_new[inst.b];
            },
            .none => {},
        }
    }
}

fn has_jump_to(Inst: type, out: []const Inst, target: usize) bool {
    assert(target < out.len);
    assert(out.len <= 4096);
    for (out) |inst| {
        const hit = switch (inst.op) {
            .jmp, .jmp_false, .jmp_true, .jmp_false_keep, .jmp_true_keep => inst.a == target,
            .jmp_if_cached, .choice_disj, .iter_next => inst.a == target,
            .iter_push, .iter_push_bitset, .pair_iter_push, .seq_iter_push => inst.b == target,
            .quant_init, .quant_init_bitset, .pair_quant_init => inst.b == target,
            .choose_init, .except_var_step => inst.b == target,
            .quant_next, .choose_next => inst.a == target or inst.b == target,
            else => false,
        };
        if (hit) return true;
    }
    return false;
}

fn body_safe_for_bitset_fuse(
    Inst: type,
    out: []const Inst,
    lo: usize,
    hi: usize,
) bool {
    assert(lo <= hi);
    assert(hi <= out.len);
    assert(out.len <= 4096);
    for (out[lo..hi]) |inst| {
        switch (inst.op) {
            .build_begin, .build_end, .build_push_val, .build_push_filter => return false,
            .build_push_kv, .choice_disj, .choice_iter_init => return false,
            .choice_iter_bitset, .choice_powerset_init, .assign_nxt => return false,
            .assign_nxt_set_add, .assign_nxt_in, .bitset_nxt_upd => return false,
            .except_var_begin, .except_var_end, .unchanged_var => return false,
            .unchanged_mask, .emit_action, .fallback_ast => return false,
            .ret_val, .ret_bool, .ret_def => return false,
            else => {},
        }
    }
    return true;
}

pub fn fuse_bitset_build_loops(
    Inst: type,
    schema: *const packed_row.PackedSchema,
    out: []Inst,
) void {
    assert(schema.active);
    assert(out.len <= 4096);
    if (out.len < 6) return;
    var i: usize = 0;
    while (i + 5 < out.len) : (i += 1) {
        if (out[i].op != .build_begin or out[i].flags > 1) continue;
        const ip_idx: usize = if (out[i + 1].op == .load_local) i + 2 else i + 1;
        if (ip_idx + 4 >= out.len) continue;
        const ip = out[ip_idx];
        if (ip.op != .iter_push and ip.op != .iter_push_bitset) continue;
        const body_lo = ip_idx + 1;
        const end_rel: usize = ip.b;
        if (end_rel < body_lo + 2 or end_rel + 1 >= out.len) continue;
        if (out[end_rel].op != .build_end) continue;
        const asg = out[end_rel + 1];
        if (asg.op != .assign_nxt_set_add or (asg.flags != 8 and asg.flags != 10)) continue;
        const vi = asg.a;
        if (vi >= schema.n_vars or vi >= 64) continue;
        if (schema.bitset_univ_of_var(vi) == null) continue;
        const push_pc = end_rel - 2;
        const nxt_pc = end_rel - 1;
        if (out[nxt_pc].op != .iter_next or out[nxt_pc].a != body_lo) continue;
        const pop_op = out[push_pc];
        if (pop_op.op != .build_push_val and pop_op.op != .build_push_filter) continue;
        if (has_jump_to(Inst, out, end_rel + 1)) continue;
        if (!body_safe_for_bitset_fuse(Inst, out, body_lo, push_pc)) continue;
        const is_del = asg.flags == 10;
        out[i] = .{ .op = .bitset_nxt_upd, .flags = 1, .a = vi };
        out[push_pc] = if (pop_op.op == .build_push_val)
            .{ .op = .bitset_nxt_upd, .flags = if (is_del) 2 else 0, .a = vi }
        else
            .{ .op = .bitset_nxt_upd, .flags = if (is_del) 6 else 4, .a = vi, .b = pop_op.a };
        out[end_rel] = .{ .op = .bitset_nxt_upd, .flags = 3, .a = vi };
        out[end_rel + 1] = .{ .op = .bitset_nxt_upd, .flags = 3, .a = vi };
        i = end_rel + 1;
    }
}

pub fn try_fold_bitset_const(
    Inst: type,
    sc: anytype,
    i: usize,
) error{OutOfMemory}!?FoldMatch(Inst) {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    const cur = body[i];
    if (cur.op != .load_const or i + 1 >= body.len or sc.tgt[i + 1]) return null;
    const n1 = body[i + 1];
    if (n1.op == .assign_nxt_set_add and (n1.flags & 1) == 0 and
        n1.flags < 4 and n1.a < sc.schema.n_vars)
    {
        const univ = sc.schema.bitset_univ_of_var(n1.a) orelse return null;
        const b_opt = univ.lookup(sc.pool, sc.model.consts[cur.a]) catch |err| {
            return null_unless_oom(FoldMatch(Inst), err);
        };
        if (b_opt) |bit| {
            return .{
                .inst = .{
                    .op = .assign_nxt_set_add,
                    .flags = n1.flags | 1,
                    .a = n1.a,
                    .b = bit,
                },
                .consumed = 2,
            };
        }
        if ((n1.flags & 2) != 0) {
            return .{ .inst = .{ .op = .unchanged_var, .a = n1.a }, .consumed = 2 };
        }
        return null;
    }
    if (i + 2 >= body.len or sc.tgt[i + 2] or n1.op != .load_cur_var or
        n1.a >= sc.schema.n_vars) return null;
    const n2 = body[i + 2];
    if (n2.op != .in_set and n2.op != .not_in_set) return null;
    const univ = sc.schema.bitset_univ_of_var(n1.a) orelse return null;
    const neg: u8 = @intFromBool(n2.op == .not_in_set);
    const bit_opt = univ.lookup(sc.pool, sc.model.consts[cur.a]) catch |err| {
        return null_unless_oom(FoldMatch(Inst), err);
    };
    const base = sc.schema.var_slot_start[n1.a];
    const slot_a = if (bit_opt) |bit| base + (bit >> 5) else base;
    const bit_b = if (bit_opt) |bit| bit & 31 else invalid_u16;
    return .{
        .inst = .{ .op = .bit_test_slot, .flags = neg, .a = slot_a, .b = bit_b },
        .consumed = 3,
    };
}

pub fn try_fold_bitset(
    Op: type,
    Inst: type,
    comptime domain_loop_flag: u8,
    sc: anytype,
    i: usize,
) error{OutOfMemory}!?FoldMatch(Inst) {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    if (try try_fold_bitset_const(Inst, sc, i)) |m| return m;
    const cur = body[i];
    const is_nxt = cur.op == .load_nxt_var;
    if ((cur.op != .load_cur_var and !is_nxt) or cur.a >= sc.schema.n_vars or
        i + 1 >= body.len or sc.tgt[i + 1]) return null;
    const vi = cur.a;
    if (sc.schema.bitset_univ_of_var(vi) == null) return null;
    const skip_chk = body[i + 1].op == .check_set and
        i + 2 < body.len and !sc.tgt[i + 2];
    const nx = body[if (skip_chk) i + 2 else i + 1];
    const cons: usize = if (skip_chk) 3 else 2;
    const enc_vi: u16 = if (is_nxt) (vi | 0x8000) else vi;
    return switch (nx.op) {
        .in_set, .not_in_set => if (skip_chk or (is_nxt and vi >= 64)) null else .{
            .inst = .{
                .op = .in_cur_bitset,
                .flags = @as(u8, @intFromBool(nx.op == .not_in_set)) |
                    (if (is_nxt) @as(u8, 2) else 0),
                .a = vi,
            },
            .consumed = 2,
        },
        .choice_iter_init => if (is_nxt or (nx.flags & domain_loop_flag) != 0) null else .{
            .inst = .{ .op = .choice_iter_bitset, .flags = nx.flags, .a = nx.a, .b = vi },
            .consumed = cons,
        },
        .quant_init, .iter_push => blk: {
            if ((nx.op == .quant_init and is_nxt and !sc.out.allow_nxt_bitset) or
                (nx.flags & domain_loop_flag) != 0) break :blk null;
            const op: Op = if (nx.op == .quant_init) .quant_init_bitset else .iter_push_bitset;
            break :blk .{
                .inst = .{ .op = op, .flags = nx.flags, .a = nx.a, .b = nx.b, .c = enc_vi },
                .consumed = cons,
            };
        },
        else => null,
    };
}

pub fn try_fold_ctor_write(
    Inst: type,
    sc: anytype,
    i: usize,
) ?FoldMatch(Inst) {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    if (i + 1 >= body.len or sc.tgt[i + 1]) return null;
    const cur = body[i];
    const nxt = body[i + 1];
    if (cur.op == .mk_record and cur.a >= 1 and cur.a <= 16) {
        if (nxt.op == .except_var_write and nxt.flags == 0 and nxt.a >= 1 and nxt.a <= 16) {
            return .{
                .inst = .{
                    .op = .except_var_write,
                    .flags = 1,
                    .a = nxt.a,
                    .b = cur.b,
                    .c = cur.a,
                },
                .consumed = 2,
            };
        }
        if (nxt.op == .assign_nxt and nxt.flags == 0 and nxt.a < sc.schema.n_vars) {
            const root = sc.schema.nodes[sc.schema.var_roots[nxt.a]];
            if (root.kind == .fixed_record and root.len == cur.a) {
                return .{
                    .inst = .{
                        .op = .assign_nxt,
                        .flags = @intCast(cur.a),
                        .a = nxt.a,
                        .b = cur.b,
                    },
                    .consumed = 2,
                };
            }
        }
    }
    if (cur.op == .mk_tuple and cur.a >= 1 and cur.a <= 16 and
        nxt.op == .except_var_write and nxt.flags == 0 and nxt.a >= 1 and nxt.a <= 16)
    {
        return .{
            .inst = .{ .op = .except_var_write, .flags = 2, .a = nxt.a, .c = cur.a },
            .consumed = 2,
        };
    }
    return null;
}

pub fn try_fold_set_elem(
    Inst: type,
    body: []const Inst,
    is_target: []const bool,
    i: usize,
) ?FoldMatch(Inst) {
    assert(i < body.len);
    assert(is_target.len == body.len + 1);
    const cur = body[i];
    if (cur.op != .mk_set or cur.a != 1 or i + 1 >= body.len or is_target[i + 1]) return null;
    const nx = body[i + 1];
    if ((nx.op != .set_cup and nx.op != .set_diff) or nx.flags != 0) return null;
    return .{ .inst = .{ .op = nx.op, .flags = 1, .a = nx.a }, .consumed = 2 };
}
