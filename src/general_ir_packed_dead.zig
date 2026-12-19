//! PackedCode dead-range verification, stripping and body specialization.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValuePool = value.ValuePool;
const packed_dom = @import("general_ir_packed_dom.zig");
const packed_row = @import("packed_row.zig");
const FoldMatch = packed_dom.FoldMatch(Inst);
const build_node_dom_val = packed_dom.build_node_dom_val;
const resolve_packed_const = packed_dom.resolve_packed_const;
const ir_types = @import("general_ir_types.zig");
const invalid_u16 = ir_types.invalid_u16;
const Inst = ir_types.Inst;
const DeadRange = ir_types.DeadRange;
const general_ir = @import("general_ir.zig");
const CompiledModel = general_ir.CompiledModel;
const ir_packed = @import("general_ir_packed.zig");
const PackedCode = ir_packed.PackedCode;
const AbsVal = PackedCode.AbsVal;
const BuildOut = PackedCode.BuildOut;
const DeadVerify = PackedCode.DeadVerify;
const SpecCtx = PackedCode.SpecCtx;
const ThunkFrame = PackedCode.ThunkFrame;
const add_req_set_slot = PackedCode.add_req_set_slot;
const const_set_dom_var = PackedCode.const_set_dom_var;
const dead_check_set = PackedCode.dead_check_set;
const dead_step_except = PackedCode.dead_step_except;
const dead_step_load = PackedCode.dead_step_load;
const emit_fold_match = PackedCode.emit_fold_match;
const mark_jump_targets = PackedCode.mark_jump_targets;
const max_thunk_depth = PackedCode.max_thunk_depth;
const next_except_var = PackedCode.next_except_var;
const remap_jump_targets = PackedCode.remap_jump_targets;
const try_emit_multi_fold = PackedCode.try_emit_multi_fold;
const try_fold_bitset_eq_const = PackedCode.try_fold_bitset_eq_const;
const try_fold_load_or_except = PackedCode.try_fold_load_or_except;
const try_fold_packed_type_or_dom = PackedCode.try_fold_packed_type_or_dom;

pub fn dead_step_build(dv: *DeadVerify, inst: Inst) bool {
    assert(dv.sp <= dv.stk.len);
    assert(dv.bp <= dv.bstack.len);
    switch (inst.op) {
        .build_begin => {
            if (inst.flags == 1 or dv.bp >= dv.bstack.len) return false;
            dv.bstack[dv.bp] = inst.flags;
            dv.bp += 1;
            return true;
        },
        .iter_push => {
            if (dv.sp == 0 or inst.flags != 0 or dv.lp >= dv.loops.len) return false;
            if (inst.a >= dv.locs.len) return false;
            dv.sp -= 1;
            const sv = dv.stk[dv.sp];
            if (!dead_check_set(dv, sv)) return false;
            const elem: AbsVal = if (sv.tag == .set_of_dom)
                .{ .tag = .dom_elem, .aux = sv.aux }
            else
                .{ .tag = .unknown };
            dv.locs[inst.a] = elem;
            dv.loops[dv.lp] = elem;
            dv.lp += 1;
            return true;
        },
        .build_push_filter => {
            if (dv.sp == 0 or dv.stk[dv.sp - 1].tag != .bool_t) return false;
            dv.sp -= 1;
            return true;
        },
        .build_push_val => {
            if (dv.sp == 0) return false;
            dv.sp -= 1;
            return true;
        },
        .build_push_kv => {
            if (dv.sp < 2) return false;
            dv.sp -= 2;
            return true;
        },
        .iter_next => {
            if (dv.lp == 0) return false;
            dv.lp -= 1;
            return true;
        },
        .build_end => {
            if (dv.bp == 0 or dv.sp >= dv.stk.len) return false;
            dv.bp -= 1;
            dv.stk[dv.sp] = .{ .tag = if (dv.bstack[dv.bp] == 0) .set_t else .unknown };
            dv.sp += 1;
            return true;
        },
        else => return false,
    }
}

pub fn dead_step_logic_or_set(dv: *DeadVerify, inst: Inst) bool {
    assert(dv.sp <= dv.stk.len);
    assert(dv.n_req <= dv.req_slots.len);
    switch (inst.op) {
        .pop => {
            if (dv.sp == 0) return false;
            dv.sp -= 1;
            return true;
        },
        .dup => {
            if (dv.sp == 0 or dv.sp >= dv.stk.len) return false;
            dv.stk[dv.sp] = dv.stk[dv.sp - 1];
            dv.sp += 1;
            return true;
        },
        .in_set, .not_in_set => {
            if (dv.sp < 2 or !dead_check_set(dv, dv.stk[dv.sp - 1])) return false;
            dv.sp -= 1;
            dv.stk[dv.sp - 1] = .{ .tag = .bool_t };
            return true;
        },
        .set_cup, .set_diff, .set_cap => {
            if (dv.sp < 2) return false;
            if (!dead_check_set(dv, dv.stk[dv.sp - 2]) or
                !dead_check_set(dv, dv.stk[dv.sp - 1])) return false;
            dv.sp -= 1;
            dv.stk[dv.sp - 1] = .{
                .tag = if (inst.op == .set_cap and inst.flags != 0) .bool_t else .set_t,
            };
            return true;
        },
        .check_set => return dv.sp > 0 and inst.flags == 0 and
            dead_check_set(dv, dv.stk[dv.sp - 1]),
        .not_op, .to_bool => return dv.sp > 0 and dv.stk[dv.sp - 1].tag == .bool_t,
        .jmp => return true,
        .jmp_false, .jmp_true => {
            if (dv.sp == 0 or dv.stk[dv.sp - 1].tag != .bool_t) return false;
            dv.sp -= 1;
            return true;
        },
        else => return false,
    }
}

pub fn dead_step_inst(
    dv: *DeadVerify,
    sc: *const SpecCtx,
    inst: Inst,
    call_depth: u8,
) error{OutOfMemory}!bool {
    assert(sc.schema.active);
    assert(dv.sp <= dv.stk.len);
    if (inst.op != .load_or_call_thunk) return dead_step_plain(dv, sc, inst);
    if (call_depth >= max_thunk_depth or !dead_thunk_room(dv, inst)) return false;
    const prev = dv.locs[inst.a];
    const res = if (prev.tag != .unknown)
        prev
    else
        (try verify_thunk_slice(sc, inst.b, dv, call_depth + 1)) orelse return false;
    dead_push_thunk_res(dv, inst, res);
    return true;
}

pub fn dead_thunk_room(dv: *const DeadVerify, inst: Inst) bool {
    assert(inst.op == .load_or_call_thunk);
    assert(dv.sp <= dv.stk.len);
    return inst.a < dv.locs.len and dv.sp < dv.stk.len;
}

/// Caches a forced thunk value in its local and pushes it.
pub fn dead_push_thunk_res(dv: *DeadVerify, inst: Inst, res: AbsVal) void {
    assert(inst.a < dv.locs.len);
    assert(dv.sp < dv.stk.len);
    dv.locs[inst.a] = res;
    dv.stk[dv.sp] = res;
    dv.sp += 1;
}

/// One abstract step of any instruction but `load_or_call_thunk`.
pub fn dead_step_plain(dv: *DeadVerify, sc: *const SpecCtx, inst: Inst) error{OutOfMemory}!bool {
    assert(sc.schema.active);
    assert(inst.op != .load_or_call_thunk);
    switch (inst.op) {
        .load_const,
        .load_local,
        .store_local,
        .load_cur_var,
        .load_cur_var_idx1,
        .load_cur_var_idx1_field,
        .field_access,
        => return dead_step_load(dv, sc, inst),
        .except_step, .except_unwind => return dead_step_except(dv, sc, inst),
        .build_begin,
        .iter_push,
        .build_push_filter,
        .build_push_val,
        .build_push_kv,
        .iter_next,
        .build_end,
        => return dead_step_build(dv, inst),
        .mk_record, .mk_tuple, .mk_set => {
            const n: usize = inst.a;
            if (dv.sp < n or dv.sp - n >= dv.stk.len) return false;
            if (inst.op == .mk_set and n > 1) return false;
            dv.sp -= n;
            dv.stk[dv.sp] = .{ .tag = if (inst.op == .mk_set) .set_t else .unknown };
            dv.sp += 1;
            return true;
        },
        else => return dead_step_logic_or_set(dv, inst),
    }
}

/// The forced thunk's value once `ret_thunk` balances its frame, else null.
pub fn thunk_frame_result(f: *const ThunkFrame, parent: *DeadVerify) ?AbsVal {
    assert(f.dv.sp <= f.dv.stk.len);
    assert(f.dv.n_req <= f.dv.req_slots.len);
    const dv = &f.dv;
    if (dv.sp != 1 or dv.bp != 0 or dv.lp != 0 or dv.ep != 0) return null;
    for (dv.req_slots[0..dv.n_req]) |rs| {
        if (!add_req_set_slot(parent, rs)) return null;
    }
    return dv.stk[0];
}

/// Verifies the thunk at `start_rel` (depth `d`) and every thunk it forces, with one
/// explicit frame per nesting level (bounded by `max_thunk_depth`) instead of recursion.
pub fn verify_thunk_slice(
    sc: *const SpecCtx,
    start_rel: u16,
    parent: *DeadVerify,
    d: u8,
) error{OutOfMemory}!?AbsVal {
    assert(sc.schema.active);
    assert(d >= 1);
    assert(d <= max_thunk_depth);
    var frames: [max_thunk_depth]ThunkFrame = undefined;
    frames[0] = .{ .dv = .{ .locs = parent.locs }, .pc = start_rel };
    var n: usize = 1;
    const base_depth: usize = d;
    // A frame runs at most 64 instructions and only the first can force (depth <= 2):
    // 64 steps there plus 64 for each child it forces.
    var budget: u32 = 64 + 64 * 64;
    while (budget > 0) : (budget -= 1) {
        const f = &frames[n - 1];
        if (f.pc >= sc.body.len or f.steps >= 64) return null;
        f.steps += 1;
        const inst = sc.body[f.pc];
        if (inst.op == .ret_thunk) {
            const up = if (n == 1) parent else &frames[n - 2].dv;
            const res = thunk_frame_result(f, up) orelse return null;
            n -= 1;
            if (n == 0) return res;
            dead_push_thunk_res(up, sc.body[frames[n - 1].pc], res);
            frames[n - 1].pc += 1;
            continue;
        }
        if (inst.op == .jmp or inst.op == .jmp_false or inst.op == .jmp_true) return null;
        if (inst.op != .load_or_call_thunk) {
            if (!try dead_step_plain(&f.dv, sc, inst)) return null;
        } else {
            if (base_depth + n - 1 >= max_thunk_depth or !dead_thunk_room(&f.dv, inst)) {
                return null;
            }
            const prev = f.dv.locs[inst.a];
            if (prev.tag == .unknown) {
                assert(n < frames.len);
                frames[n] = .{ .dv = .{ .locs = f.dv.locs }, .pc = inst.b };
                n += 1;
                continue;
            }
            dead_push_thunk_res(&f.dv, inst, prev);
        }
        f.pc += 1;
    }
    return null;
}

pub fn inst_jmp_target(bi: Inst) usize {
    return switch (bi.op) {
        .jmp, .jmp_false, .jmp_true, .jmp_false_keep, .jmp_true_keep => bi.a,
        .imp_check, .choice_disj, .iter_next, .sort_step => bi.a,
        .jmp_if_cached, .except_step, .except_var_step, .quant_init => bi.b,
        .quant_init_bitset, .pair_quant_init, .iter_push, .iter_push_bitset => bi.b,
        .pair_iter_push, .seq_iter_push, .sort_begin => bi.b,
        .choose_init => if ((bi.flags & 0x40) == 0) bi.b else invalid,
        .except_var_begin => if (bi.flags == 1) bi.b else invalid,
        else => invalid,
    };
}

pub fn has_ext_jump_into(body: []const Inst, i: usize, i_end: usize, k: usize) bool {
    assert(i <= k);
    assert(k < i_end);
    assert(i_end <= body.len);
    for (body, 0..) |bi, bp| {
        if (bp >= i and bp < i_end) continue;
        if (bi.op == .load_or_call_thunk and bi.b == k) return true;
        if ((bi.op == .quant_next or bi.op == .choose_next or bi.op == .select_idx_next) and
            (bi.a == k or bi.b == k)) return true;
        if (inst_jmp_target(bi) == k) return true;
    }
    return false;
}

pub fn dead_verify_set_filter_loc(
    sc: *const SpecCtx,
    prefix_end: usize,
    dv: *DeadVerify,
) error{OutOfMemory}!void {
    const body = sc.body;
    assert(prefix_end <= body.len);
    assert(sc.schema.active);
    for (body[0..prefix_end], 0..) |inst, ki| {
        if (inst.op != .load_or_call_thunk or inst.a >= dv.locs.len) continue;
        var dominated = true;
        for (body[0..ki]) |prev| {
            const t = inst_jmp_target(prev);
            if (t != invalid and t > ki and t <= prefix_end) {
                dominated = false;
                break;
            }
        }
        if (!dominated) continue;
        const tr: usize = inst.b;
        var k: usize = tr;
        const lim = @min(tr + 64, body.len);
        var is_set_build = false;
        var dom_var: ?u16 = null;
        while (k < lim) : (k += 1) {
            if (body[k].op == .ret_thunk) {
                if (is_set_build and k > tr and body[k - 1].op == .build_end) {
                    dv.locs[inst.a] = if (dom_var) |vi|
                        .{ .tag = .set_of_dom, .aux = vi }
                    else
                        .{ .tag = .set_t };
                }
                break;
            }
            if (body[k].op == .build_begin and body[k].flags <= 1) {
                is_set_build = true;
                if (k >= 2 and body[k - 2].op == .load_const and
                    body[k - 1].op == .check_set)
                {
                    const cv = sc.model.consts[body[k - 2].a];
                    if (sc.pool.is_set(cv)) {
                        dom_var = try const_set_dom_var(sc.schema, sc.pool, cv);
                    }
                }
            }
        }
    }
}

pub fn dead_verify_if(
    dv: *DeadVerify,
    sc: *const SpecCtx,
    k: usize,
    i_end: usize,
) error{OutOfMemory}!?usize {
    const body = sc.body;
    assert(k < i_end);
    assert(i_end <= body.len);
    const inst = body[k];
    if (dv.sp == 0 or dv.stk[dv.sp - 1].tag != .bool_t) return null;
    dv.sp -= 1;
    const saved_sp = dv.sp;
    const else_k: usize = inst.a;
    var p1 = k + 1;
    var end_k: usize = else_k;
    while (p1 < else_k) : (p1 += 1) {
        if (body[p1].op == .jmp and p1 + 1 == else_k and body[p1].a <= i_end) {
            end_k = body[p1].a;
            break;
        }
        if (!try dead_step_inst(dv, sc, body[p1], 0)) return null;
    }
    const sp_after_then = dv.sp;
    dv.sp = saved_sp;
    var p2 = else_k;
    while (p2 < end_k) : (p2 += 1) {
        if (!try dead_step_inst(dv, sc, body[p2], 0)) return null;
    }
    if (dv.sp != sp_after_then) return null;
    return end_k;
}

pub fn try_strip_dead_range(
    sc: *const SpecCtx,
    i: usize,
    new_rel: u16,
) error{OutOfMemory}!?usize {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    const abs_pc: u32 = sc.entry + @as(u32, @intCast(i));
    var dr_opt: ?DeadRange = null;
    for (sc.model.dead_ranges) |dr| {
        if (dr.start == abs_pc) {
            dr_opt = dr;
            break;
        }
    }
    const dr = dr_opt orelse return null;
    if (dr.end <= dr.start or dr.end > sc.entry + body.len) return null;
    const i_end: usize = dr.end - sc.entry;
    if (body[i_end - 1].op != .pop) return null;
    var dv: DeadVerify = .{};
    try dead_verify_set_filter_loc(sc, i, &dv);
    var k: usize = i;
    while (k < i_end) : (k += 1) {
        if (k > i and sc.tgt[k] and has_ext_jump_into(body, i, i_end, k)) return null;
        const inst = body[k];
        if (inst.op == .jmp_false and inst.a > k and inst.a <= i_end) {
            k = ((try dead_verify_if(&dv, sc, k, i_end)) orelse return null) - 1;
            continue;
        }
        if (!try dead_step_inst(&dv, sc, inst, 0)) return null;
    }
    if (dv.sp != 0 or dv.lp != 0 or dv.ep != 0 or dv.bp != 0) return null;
    for (i..i_end) |d| sc.old_to_new[d] = new_rel;
    for (dv.req_slots[0..dv.n_req]) |rs| {
        try sc.out.emit(.{ .op = .load_cur_slot, .a = rs }, sc.spans[i]);
        try sc.out.emit(.{ .op = .check_set }, sc.spans[i]);
        try sc.out.emit(.{ .op = .pop }, sc.spans[i]);
    }
    return i_end;
}

pub fn try_fold_const_var_dom_eq(
    sc: *const SpecCtx,
    i: usize,
    new_rel: u16,
) error{OutOfMemory}!?usize {
    const body = sc.body;
    assert(i < body.len);
    assert(sc.tgt.len == body.len + 1);
    if (i + 2 >= body.len or sc.tgt[i + 1] or sc.tgt[i + 2]) return null;
    if (body[i + 1].op != .check_set or body[i + 1].flags != 0) return null;
    if (body[i + 2].op != .except_var_begin or body[i + 2].flags != 1) return null;
    const vi = body[i + 2].a;
    if (vi >= sc.schema.n_vars) return null;
    const cv = resolve_packed_const(sc.model, body[i], sc.out) orelse return null;
    const ni = sc.schema.var_roots[vi];
    const nd = sc.schema.nodes[ni];
    if (nd.kind != .fixed_fcn and nd.kind != .fixed_tuple) return null;
    const dom = (try build_node_dom_val(sc.pool, sc.schema, ni)) orelse return null;
    const eq = sc.pool.value_eq(dom, cv) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => false,
    };
    if (!eq) return null;
    sc.old_to_new[i] = new_rel;
    sc.old_to_new[i + 1] = new_rel;
    sc.old_to_new[i + 2] = new_rel + 1;
    try sc.out.emit(body[i], sc.spans[i]);
    try sc.out.emit(.{ .op = .except_var_begin, .a = vi }, sc.spans[i + 2]);
    return i + 3;
}

pub fn try_strip_or_multi_fold(
    sc: *const SpecCtx,
    i: usize,
    new_rel: u16,
) error{OutOfMemory}!?usize {
    assert(i < sc.body.len);
    assert(sc.tgt.len == sc.body.len + 1);
    if (try try_strip_dead_range(sc, i, new_rel)) |next_i| return next_i;
    if (try try_fold_const_var_dom_eq(sc, i, new_rel)) |next_i| return next_i;
    const ms = try try_emit_multi_fold(sc, i, new_rel);
    return if (ms > 0) i + ms else null;
}

pub fn try_fold_packed_any(
    sc: *const SpecCtx,
    i: usize,
    cur_ev: u16,
) error{OutOfMemory}!?FoldMatch {
    assert(i < sc.body.len);
    assert(sc.tgt.len == sc.body.len + 1);
    assert(sc.schema.active);
    if (try try_fold_packed_type_or_dom(sc, i)) |m| return m;
    if (sc.schema.has_raw_slots) {
        if (try try_fold_bitset_eq_const(sc, i)) |m| return m;
    }
    return try_fold_load_or_except(sc, i, cur_ev);
}

pub fn specialize_body(
    model: *const CompiledModel,
    schema: *const packed_row.PackedSchema,
    pool: *ValuePool,
    entry: u32,
    body_len: u32,
    out: *BuildOut,
) error{OutOfMemory}!void {
    assert(entry + body_len <= model.code.len);
    assert(body_len > 0);
    const body = model.code[entry..][0..body_len];
    const spans = model.spans[entry..][0..body_len];
    if (body_len > 4096) {
        try out.code.appendSlice(out.gpa, body);
        try out.spans.appendSlice(out.gpa, spans);
        return;
    }
    var is_target: [4097]bool = @splat(false);
    var old_to_new: [4097]u16 = undefined;
    const tgt = is_target[0 .. body_len + 1];
    mark_jump_targets(body, tgt);
    const sc: SpecCtx = .{
        .model = model,
        .schema = schema,
        .pool = pool,
        .entry = entry,
        .body = body,
        .spans = spans,
        .tgt = tgt,
        .old_to_new = &old_to_new,
        .out = out,
    };
    const out_base = out.code.items.len;
    var cur_ev: u16 = invalid_u16;
    var i: usize = 0;
    while (i < body.len) {
        const new_rel: u16 = @intCast(out.code.items.len - out_base);
        if (try try_strip_or_multi_fold(&sc, i, new_rel)) |next_i| {
            i = next_i;
            continue;
        }
        if (try try_fold_packed_any(&sc, i, cur_ev)) |m| {
            i = try emit_fold_match(&sc, m, i, new_rel);
            continue;
        }
        old_to_new[i] = new_rel;
        try out.emit(body[i], spans[i]);
        cur_ev = next_except_var(schema, cur_ev, body[i]);
        i += 1;
    }
    old_to_new[body_len] = @intCast(out.code.items.len - out_base);
    remap_jump_targets(out.code.items[out_base..], old_to_new[0 .. body_len + 1]);
}
