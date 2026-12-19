//! PackedCode bitset masks, schema-domain folds and dead-range classification.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const packed_dom = @import("general_ir_packed_dom.zig");
const packed_row = @import("packed_row.zig");
const FoldMatch = packed_dom.FoldMatch(Inst);
const build_node_dom_val = packed_dom.build_node_dom_val;
const build_packed_type_check = packed_dom.build_packed_type_check;
const resolve_packed_const = packed_dom.resolve_packed_const;
const ir_types = @import("general_ir_types.zig");
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const Inst = ir_types.Inst;
const general_ir = @import("general_ir.zig");
const BitsetLoopDesc = general_ir.BitsetLoopDesc;
const CompiledModel = general_ir.CompiledModel;
const ir_common = @import("general_ir_common.zig");
const false_unless_oom = ir_common.false_unless_oom;
const max_unit_locals = ir_common.max_unit_locals;
const ir_packed = @import("general_ir_packed.zig");
const PackedCode = ir_packed.PackedCode;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;
const AbsVal = PackedCode.AbsVal;
const BuildOut = PackedCode.BuildOut;
const DeadVerify = PackedCode.DeadVerify;
const SpecCtx = PackedCode.SpecCtx;
const match_field_eq_guard = PackedCode.match_field_eq_guard;
const try_emit_bitset_build = PackedCode.try_emit_bitset_build;

pub fn refine_mask_field_eq(
    pool: *ValuePool,
    univ: *const packed_row.BitsetUniv,
    fld: StrId,
    cval: ValueId,
    is_in_set: bool,
    mask: []packed_row.LeafId,
) error{OutOfMemory}!bool {
    assert(mask.len > 0);
    assert(mask.len <= packed_row.max_bitset_words);
    assert(fld != invalid);
    assert(cval != none);
    var next: [packed_row.max_bitset_words]packed_row.LeafId = @splat(0);
    var cur_bit: u16 = 0;
    while (packed_row.BitsetUniv.next_set_bit(mask, cur_bit)) |b| {
        const fv = pool.record_field_fast(univ.elems[b], fld) orelse return false;
        const eq = if (is_in_set)
            (packed_row.fast_set_mem(pool, fv, cval) catch |err|
                return false_unless_oom(err)) orelse return false
        else
            pool.value_eq(fv, cval) catch |err| return false_unless_oom(err);
        if (eq) next[b >> 5] |= @as(packed_row.LeafId, 1) << @intCast(b & 31);
        cur_bit = b + 1;
    }
    @memcpy(mask, next[0..mask.len]);
    return true;
}

pub fn build_bitset_mask(
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    out: []const Inst,
    pc: usize,
    vi: u16,
    slot: u16,
    term_op: Op,
    out_masks: *std.ArrayList(packed_row.LeafId),
) error{OutOfMemory}!u16 {
    assert(pc < out.len);
    assert(vi < schema.n_vars);
    assert(slot < max_unit_locals);
    const univ = schema.bitset_univ_of_var(vi).?;
    const cnt = schema.var_slot_count[vi];
    var mask: [packed_row.max_bitset_words]packed_row.LeafId = @splat(0);
    for (0..univ.elems.len) |b| {
        mask[b >> 5] |= @as(packed_row.LeafId, 1) << @intCast(b & 31);
    }
    var refined = false;
    var p: usize = pc + 1;
    while (p < out.len) {
        const g = match_field_eq_guard(out, p, slot, term_op) orelse break;
        if (g.fi >= model.field_names.len or g.ci >= model.consts.len) break;
        if (!try refine_mask_field_eq(
            pool,
            univ,
            model.field_names[g.fi],
            model.consts[g.ci],
            g.is_in_set,
            mask[0..cnt],
        )) break;
        refined = true;
        if (g.stop) break;
        p += 5;
    }
    if (!refined or out_masks.items.len + cnt >= invalid_u16) return invalid_u16;
    const off: u16 = @intCast(out_masks.items.len);
    try out_masks.appendSlice(gpa, mask[0..cnt]);
    return off;
}

pub fn fuse_bitset_build_loops(schema: *const packed_row.PackedSchema, out: []Inst) void {
    packed_dom.fuse_bitset_build_loops(Inst, schema, out);
}

pub fn attach_bitset_masks(
    gpa: std.mem.Allocator,
    model: *const CompiledModel,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    out: []Inst,
    out_descs: *std.ArrayList(BitsetLoopDesc),
    out_masks: *std.ArrayList(packed_row.LeafId),
) error{OutOfMemory}!void {
    assert(out.len > 0);
    assert(schema.active);
    for (out, 0..) |*inst, pc| {
        var vi: u16 = 0;
        var is_nxt = false;
        var slot: u16 = 0;
        var can_mask = false;
        var term_op: Op = .guard_check;
        switch (inst.op) {
            .choice_iter_bitset => {
                vi = inst.b;
                slot = inst.a;
                can_mask = (inst.flags == 0);
                term_op = .guard_check;
            },
            .quant_init_bitset => {
                is_nxt = (inst.c & 0x8000) != 0;
                vi = inst.c & 0x7FFF;
                slot = inst.a;
                can_mask = (inst.flags == 0);
                term_op = .quant_next;
            },
            .iter_push_bitset => {
                is_nxt = (inst.c & 0x8000) != 0;
                vi = inst.c & 0x7FFF;
                slot = inst.a;
                can_mask = (inst.flags == 0);
                term_op = .build_push_filter;
            },
            else => continue,
        }
        assert(out_descs.items.len < invalid_u16);
        const mask_off: u16 = if (can_mask)
            try build_bitset_mask(
                gpa,
                model,
                schema,
                pool,
                out,
                pc,
                vi,
                slot,
                term_op,
                out_masks,
            )
        else
            invalid_u16;
        const desc_idx: u16 = @intCast(out_descs.items.len);
        try out_descs.append(gpa, .{ .vi = vi, .mask_off = mask_off, .is_nxt = is_nxt });
        if (inst.op == .choice_iter_bitset) {
            inst.b = desc_idx;
        } else {
            inst.c = desc_idx;
        }
    }
}

pub fn try_fold_schema_dom(
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    cur: Inst,
    out: *BuildOut,
) error{OutOfMemory}!?FoldMatch {
    return packed_dom.try_fold_schema_dom(Inst, schema, pool, cur, out);
}

pub fn try_fold_packed_type_or_dom(sc: *const SpecCtx, i: usize) error{OutOfMemory}!?FoldMatch {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    assert(sc.schema.active);
    const cur = body[i];
    if (cur.op == .load_def_cache) {
        const cv = sc.out.def_cache.get(sc.model.def_keys[cur.a]) orelse return null;
        if (ValuePool.is_scratch(cv)) return null;
        const ci = (try sc.out.intern_extra_const(cv)) orelse return null;
        return .{ .inst = .{ .op = .load_packed_const, .a = ci }, .consumed = 1 };
    }
    if ((cur.op != .load_cur_var and !(cur.op == .load_cur_var_idx1 and cur.flags == 0)) or
        cur.a >= sc.schema.n_vars or i + 1 >= body.len or sc.tgt[i + 1]) return null;
    if (body[i + 1].op == .domain) return try_fold_schema_dom(sc.schema, sc.pool, cur, sc.out);
    if (i + 2 >= body.len or sc.tgt[i + 2]) return null;
    const set_vid = resolve_packed_const(sc.model, body[i + 1], sc.out) orelse return null;
    const op2 = body[i + 2].op;
    if (op2 != .in_set and op2 != .not_in_set) return null;
    const vi = cur.a;
    const root_idx = sc.schema.var_roots[vi];
    const root = sc.schema.nodes[root_idx];
    const is_idx = cur.op != .load_cur_var;
    if (is_idx and (root.kind == .leaf or root.kind == .bitset_set or !root.uniform)) {
        return null;
    }
    const node = if (is_idx) root.child_node else root_idx;
    const stride = if (is_idx) sc.schema.nodes[root.child_node].slot_count else 0;
    const cid = (try build_packed_type_check(
        sc.schema,
        sc.pool,
        vi,
        @intFromBool(is_idx),
        node,
        stride,
        set_vid,
        sc.out,
    )) orelse return null;
    return .{
        .inst = .{
            .op = if (is_idx) .check_packed_type_idx1 else .check_packed_type,
            .flags = @intFromBool(op2 == .not_in_set),
            .a = cid,
        },
        .consumed = 3,
    };
}

pub fn emit_fold_match(sc: *const SpecCtx, m: FoldMatch, i: usize, new_rel: u16) !usize {
    assert(m.consumed > 0);
    assert(i + m.consumed <= sc.spans.len);
    for (0..m.consumed) |d| sc.old_to_new[i + d] = new_rel;
    try sc.out.emit(m.inst, sc.spans[i + m.consumed - 1]);
    return i + m.consumed;
}

pub fn emit_dom_build_seq(
    sc: *const SpecCtx,
    i: usize,
    new_rel: u16,
    n_old: usize,
    m_inst: Inst,
    bb: Inst,
    ip_in: Inst,
) error{OutOfMemory}!usize {
    assert(n_old == 3 or n_old == 6);
    var ip = ip_in;
    ip.flags &= ~domain_loop_flag;
    if (n_old == 3) {
        sc.old_to_new[i] = new_rel;
        sc.old_to_new[i + 1] = new_rel + 1;
        sc.old_to_new[i + 2] = new_rel + 2;
    } else {
        @memset(sc.old_to_new[i .. i + 3], new_rel);
        sc.old_to_new[i + 3] = new_rel + 1;
        sc.old_to_new[i + 4] = new_rel + 1;
        sc.old_to_new[i + 5] = new_rel + 2;
    }
    try sc.out.code.appendSlice(sc.out.gpa, &.{ m_inst, bb, ip });
    const s1 = if (n_old == 3) sc.spans[i + 1] else sc.spans[i + 3];
    const s2 = if (n_old == 3) sc.spans[i + 2] else sc.spans[i + 5];
    try sc.out.spans.appendSlice(sc.out.gpa, &.{ sc.spans[i], s1, s2 });
    return n_old;
}

pub fn try_emit_folded_dom_build(sc: *const SpecCtx, i: usize, new_rel: u16) !usize {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    const cur = body[i];
    if (i + 2 < body.len and !sc.tgt[i + 2] and
        body[i + 1].op == .build_begin and body[i + 2].op == .iter_push and
        (body[i + 2].flags & domain_loop_flag) != 0)
    {
        const m = (try try_fold_schema_dom(sc.schema, sc.pool, cur, sc.out)) orelse return 0;
        return emit_dom_build_seq(sc, i, new_rel, 3, m.inst, body[i + 1], body[i + 2]);
    }
    if (i + 5 < body.len and !sc.tgt[i + 2] and !sc.tgt[i + 3] and
        !sc.tgt[i + 4] and !sc.tgt[i + 5] and
        body[i + 1].op == .check_set and body[i + 1].flags == 1 and
        body[i + 2].op == .store_local and body[i + 3].op == .build_begin and
        body[i + 4].op == .load_local and body[i + 4].a == body[i + 2].a and
        body[i + 5].op == .iter_push and (body[i + 5].flags & domain_loop_flag) != 0 and
        (i + 6 == body.len or body[i + 6].op != .load_local or
            body[i + 6].a != body[i + 2].a))
    {
        const m = (try try_fold_schema_dom(sc.schema, sc.pool, cur, sc.out)) orelse return 0;
        return emit_dom_build_seq(sc, i, new_rel, 6, m.inst, body[i + 3], body[i + 5]);
    }
    return 0;
}

pub fn try_emit_folded_dom_pair(sc: *const SpecCtx, i: usize, new_rel: u16) !usize {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    const cur = body[i];
    if ((cur.op != .load_cur_var and !(cur.op == .load_cur_var_idx1 and cur.flags == 0)) or
        cur.a >= sc.schema.n_vars or i + 1 >= body.len or sc.tgt[i + 1]) return 0;
    const bstep = try try_emit_folded_dom_build(sc, i, new_rel);
    if (bstep > 0) return bstep;
    var next = body[i + 1];
    switch (next.op) {
        .in_domain => next = .{ .op = if (next.flags == 0) .in_set else .not_in_set, .a = 2 },
        .quant_init, .choose_init, .iter_push, .choice_iter_init => {
            if ((next.flags & domain_loop_flag) == 0) return 0;
            next.flags &= ~domain_loop_flag;
        },
        else => return 0,
    }
    const m = (try try_fold_schema_dom(sc.schema, sc.pool, cur, sc.out)) orelse return 0;
    sc.old_to_new[i] = new_rel;
    sc.old_to_new[i + 1] = new_rel + 1;
    try sc.out.code.appendSlice(sc.out.gpa, &.{ m.inst, next });
    try sc.out.spans.appendSlice(sc.out.gpa, &.{ sc.spans[i], sc.spans[i + 1] });
    return 2;
}

pub fn try_emit_multi_fold(sc: *const SpecCtx, i: usize, new_rel: u16) error{OutOfMemory}!usize {
    assert(i < sc.body.len);
    assert(sc.tgt.len == sc.body.len + 1);
    if (try try_emit_bitset_build(sc, i, new_rel)) return 4;
    return try_emit_folded_dom_pair(sc, i, new_rel);
}

pub fn add_req_set_slot(dv: *DeadVerify, slot: u16) bool {
    assert(dv.n_req <= dv.req_slots.len);
    assert(slot < packed_row.max_flat_slots);
    for (dv.req_slots[0..dv.n_req]) |s| if (s == slot) return true;
    if (dv.n_req >= dv.req_slots.len) return false;
    dv.req_slots[dv.n_req] = slot;
    dv.n_req += 1;
    return true;
}

pub fn const_set_dom_var(
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    vid: ValueId,
) error{OutOfMemory}!?u16 {
    assert(schema.active);
    assert(vid != none);
    var vi: u16 = 0;
    while (vi < schema.n_vars) : (vi += 1) {
        const ni = schema.var_roots[vi];
        const nd = schema.nodes[ni];
        if (nd.kind != .fixed_fcn and nd.kind != .fixed_tuple) continue;
        const dom = (try build_node_dom_val(pool, schema, ni)) orelse continue;
        const eq = pool.value_eq(dom, vid) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => false,
        };
        if (eq) return vi;
    }
    return null;
}

pub fn dead_check_set(dv: *DeadVerify, v: AbsVal) bool {
    assert(dv.n_req <= dv.req_slots.len);
    assert(dv.sp <= dv.stk.len);
    if (v.tag == .set_t or v.tag == .set_of_dom) return true;
    if (v.tag == .leaf_slot) return add_req_set_slot(dv, v.aux);
    return false;
}

pub fn dead_step_load(
    dv: *DeadVerify,
    sc: *const SpecCtx,
    inst: Inst,
) error{OutOfMemory}!bool {
    const schema = sc.schema;
    assert(dv.sp <= dv.stk.len);
    assert(schema.active);
    switch (inst.op) {
        .load_const => {
            if (dv.sp >= dv.stk.len) return false;
            const cv = sc.model.consts[inst.a];
            var av: AbsVal = .{ .tag = .const_val, .vid = cv };
            if (sc.pool.is_set(cv)) {
                av = if (try const_set_dom_var(schema, sc.pool, cv)) |vi|
                    .{ .tag = .set_of_dom, .aux = vi, .vid = cv }
                else
                    .{ .tag = .set_t, .vid = cv };
            } else if (ValuePool.is_bool(cv)) {
                av = .{ .tag = .bool_t, .vid = cv };
            } else if (ValuePool.is_small_int(cv)) {
                av = .{ .tag = .int_t, .vid = cv };
            }
            dv.stk[dv.sp] = av;
            dv.sp += 1;
            return true;
        },
        .load_local => {
            if (dv.sp >= dv.stk.len or inst.a >= dv.locs.len) return false;
            dv.stk[dv.sp] = dv.locs[inst.a];
            dv.sp += 1;
            return true;
        },
        .store_local => {
            if (dv.sp == 0 or inst.a >= dv.locs.len) return false;
            dv.sp -= 1;
            dv.locs[inst.a] = dv.stk[dv.sp];
            return true;
        },
        .load_cur_var => {
            if (dv.sp >= dv.stk.len or inst.a >= schema.n_vars) return false;
            const ni = schema.var_roots[inst.a];
            const s0 = schema.var_slot_start[inst.a];
            dv.stk[dv.sp] = switch (schema.nodes[ni].kind) {
                .bitset_set => .{ .tag = .set_t },
                .leaf => .{ .tag = .leaf_slot, .aux = s0 },
                else => .{ .tag = .fixed_node, .aux = ni, .slot = s0 },
            };
            dv.sp += 1;
            return true;
        },
        .load_cur_var_idx1 => return dead_step_idx1(dv, sc, inst, invalid),
        .load_cur_var_idx1_field => {
            return dead_step_idx1(dv, sc, inst, sc.model.field_names[inst.b]);
        },
        .field_access => return dead_step_field(dv, schema, sc.model.field_names[inst.a]),
        else => return false,
    }
}

pub fn dead_classify_node(
    dv: *const DeadVerify,
    schema: *const packed_row.PackedSchema,
    cni: u16,
    slot: u16,
    check_mut: bool,
) AbsVal {
    assert(schema.active);
    assert(cni < schema.nodes.len);
    const cnd = schema.nodes[cni];
    if (cnd.kind == .leaf) {
        return if (slot != invalid_u16 and (!check_mut or !dv.is_mut(slot)))
            .{ .tag = .leaf_slot, .aux = slot }
        else
            .{ .tag = .unknown };
    }
    if (cnd.kind == .bitset_set) return .{ .tag = .set_t };
    return .{ .tag = .fixed_node, .aux = cni, .slot = slot };
}

pub fn dead_step_field(dv: *DeadVerify, schema: *const packed_row.PackedSchema, fld: StrId) bool {
    assert(schema.active);
    assert(dv.sp <= dv.stk.len);
    if (dv.sp == 0) return false;
    const base = dv.stk[dv.sp - 1];
    if (base.tag != .fixed_node or schema.nodes[base.aux].kind != .fixed_record) return false;
    const df = schema.lookup_field(base.aux, fld) orelse return false;
    const sf = schema.child_at(base.aux, df);
    const cslot: u16 = if (base.slot != invalid_u16) base.slot + sf.rel_slot else invalid_u16;
    dv.stk[dv.sp - 1] = dead_classify_node(dv, schema, sf.child_node, cslot, true);
    return true;
}

pub fn dead_step_idx1(dv: *DeadVerify, sc: *const SpecCtx, inst: Inst, fld: StrId) bool {
    const schema = sc.schema;
    assert(schema.active);
    assert(dv.sp <= dv.stk.len);
    if (dv.sp == 0 or inst.flags != 0 or inst.a >= schema.n_vars) return false;
    const key = dv.stk[dv.sp - 1];
    const root = schema.var_roots[inst.a];
    const rnd = schema.nodes[root];
    if (rnd.kind != .fixed_fcn and rnd.kind != .fixed_tuple) return false;
    var cni: u16 = 0;
    var exact_slot: u16 = invalid_u16;
    if (key.vid != none) {
        const d = schema.lookup_key(root, sc.pool, key.vid) orelse return false;
        const st = schema.child_at(root, d);
        cni = st.child_node;
        exact_slot = schema.var_slot_start[inst.a] + st.rel_slot;
    } else if (key.tag == .dom_elem and key.aux == inst.a and rnd.uniform) {
        cni = rnd.child_node;
    } else {
        return false;
    }
    if (fld != invalid) {
        if (schema.nodes[cni].kind != .fixed_record) return false;
        const df = schema.lookup_field(cni, fld) orelse return false;
        const sf = schema.child_at(cni, df);
        cni = sf.child_node;
        if (exact_slot != invalid_u16) exact_slot += sf.rel_slot;
    }
    dv.stk[dv.sp - 1] = dead_classify_node(dv, schema, cni, exact_slot, false);
    return true;
}

pub fn dead_resolve_except_child(
    dv: *const DeadVerify,
    sc: *const SpecCtx,
    base: AbsVal,
    key: AbsVal,
) ?struct { av: AbsVal, cslot: u16 } {
    const schema = sc.schema;
    assert(schema.active);
    assert(base.tag == .fixed_node);
    if (key.vid != none) {
        const d = schema.lookup_key(base.aux, sc.pool, key.vid) orelse return null;
        const st = schema.child_at(base.aux, d);
        const cslot: u16 = if (base.slot != invalid_u16)
            base.slot + st.rel_slot
        else
            invalid_u16;
        return .{
            .av = dead_classify_node(dv, schema, st.child_node, cslot, true),
            .cslot = cslot,
        };
    }
    if (key.tag == .dom_elem and schema.nodes[base.aux].uniform and
        schema.var_roots[key.aux] == base.aux)
    {
        const cni = schema.nodes[base.aux].child_node;
        return .{
            .av = dead_classify_node(dv, schema, cni, invalid_u16, true),
            .cslot = invalid_u16,
        };
    }
    return null;
}

pub fn dead_step_except(dv: *DeadVerify, sc: *const SpecCtx, inst: Inst) bool {
    assert(sc.schema.active);
    assert(dv.sp <= dv.stk.len);
    if (inst.op == .except_step) {
        if (dv.sp < 2 or dv.ep >= dv.exc_stack.len) return false;
        const base = dv.stk[dv.sp - 2];
        if (base.tag != .fixed_node) return false;
        const ch = dead_resolve_except_child(dv, sc, base, dv.stk[dv.sp - 1]) orelse
            return false;
        dv.exc_stack[dv.ep] = base;
        dv.exc_slot[dv.ep] = ch.cslot;
        dv.ep += 1;
        dv.sp -= 1;
        if (inst.flags != 0) {
            if (inst.a >= dv.locs.len) return false;
            dv.locs[inst.a] = ch.av;
        } else {
            if (dv.sp >= dv.stk.len) return false;
            dv.stk[dv.sp] = ch.av;
            dv.sp += 1;
        }
        return true;
    }
    const n: usize = inst.a;
    if (dv.sp < n + 1 or dv.ep < n) return false;
    dv.mark_mut(dv.exc_slot[dv.ep - 1]);
    dv.sp -= n;
    dv.ep -= n;
    dv.stk[dv.sp - 1] = dv.exc_stack[dv.ep];
    return true;
}
