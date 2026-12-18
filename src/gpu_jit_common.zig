//! Shared GPU-IR static analysis and compile orchestration for the native JIT backends
//! (`gpu_jit_a64`, `gpu_jit_x64`) and the C emitter (`aot_c_emit`).
//!
//! Everything here is ISA-independent: leading-guard classification, value-dispatch case
//! collection, jump-target / first-write / stack-height analysis, symmetry-plan jittability,
//! and `compile_program`, the one `comptime`-parameterised driver that both backends run.
//! Backends supply only machine-code emission plus a few ISA hooks.

const std = @import("std");
const assert = std.debug.assert;
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const jrt = @import("gpu_jit_rt.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;

pub const Error = error{ OutOfMemory, Unsupported };

pub const max_stack: u32 = 64;
pub const max_loops: usize = 16;
pub const max_jtab_span: u64 = 256;

pub const FieldEqGuard = struct { off: u16, width: u8, max_code: u64, imm: u64 };
pub const ValCase = struct { val: u64, lo: usize, hi: usize };
pub const StackEff = struct { pop: u8, push: u8 };
pub const PredFlags = struct { uses_locals: bool = false, uses_at: bool = false };

pub const LeadingGuard = union(enum) {
    none,
    guard_mask: struct { mask: WordVal, val: WordVal },
    field_eq: FieldEqGuard,
    bit_test: struct { bit: u16, want: u1, skip_ops: u32, then_fe: ?FieldEqGuard = null },
};

/// Payload of `LeadingGuard.bit_test`.
pub const BitTest = @FieldType(LeadingGuard, "bit_test");

pub const LoopKind = enum(u8) { ints, idx, set };

/// Static loop record; `frame_off` / `body_pos` are only used by the AArch64 backend.
pub const LoopInfo = struct {
    pc: u32,
    end: u32,
    mode: ir.LoopMode,
    slot: u4,
    kind: LoopKind,
    base: i32 = 0,
    values: ir.Range = .{},
    h0: i32 = -1,
    stored: u16 = 0,
    frame_off: u32 = 0,
    body_pos: u32 = 0,
};

/// Compiled-tape code offsets handed to each backend's `finalize_code`.
pub const FinalOffs = struct {
    expand_off: u32,
    inv_offs: []const u32,
    cons_off: ?u32,
    dom_off: ?u32,
    impl_offs: []const u32,
    impl_init_offs: []const u32,
    sym_off: ?u32 = null,
};

// ------------------------------------------------------------ op classification

const gpu_op_tag_count: usize = @typeInfo(GpuOp).@"union".field_names.len;

pub fn is_branch_op(op: GpuOp) bool {
    assert(@backingInt(op) < gpu_op_tag_count);
    return op == .jump_if_false or op == .jump_if_true or op == .guard_bail_if_false;
}

pub fn is_pure_guard_op(op: GpuOp) bool {
    assert(@backingInt(op) < gpu_op_tag_count);
    return switch (op) {
        .push,
        .drop,
        .dup,
        .eq,
        .bool_not,
        .int_cmp,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        .int_add,
        .int_sub,
        .int_mul,
        .int_div_floor,
        .int_mod,
        .int_neg,
        .set_union,
        .set_inter,
        .set_diff,
        .set_subseteq,
        .set_card,
        .set_bit_test,
        .set_add_int,
        .set_rem_int,
        .read_bit,
        .test_mask_any,
        .test_mask_all,
        .test_mask_none,
        .lut_lookup,
        .jump,
        .jump_if_false,
        .jump_if_true,
        .guard_bail_if_false,
        .bail,
        => true,
        .read_field => |r| r.source == .current,
        .seq_len, .seq_head, .seq_index => |r| r.source == .current,
        .fcn_index => |r| r.source == .current,
        else => false,
    };
}

pub fn op_writes(op: GpuOp) bool {
    assert(@backingInt(op) < gpu_op_tag_count);
    return switch (op) {
        .assign_field, .patch_field, .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => true,
        .patch_bit_set_dyn, .unchanged, .copy_unchanged, .mark_assigned, .except_update => true,
        .seq_tail, .seq_append, .seq_copy, .bool_pop_grid, .write_zero_mask => true,
        .host_write_place => true,
        else => false,
    };
}

pub fn stack_effect(op: GpuOp) StackEff {
    assert(@backingInt(op) < 128);
    const e: StackEff = switch (op) {
        .push,
        .load_local,
        .read_bit,
        .read_next_bit,
        .read_field,
        .pop_count,
        .pop_rule,
        .seq_len,
        .seq_head,
        .at,
        .test_mask_any,
        .test_mask_all,
        .test_mask_none,
        .host_eval_scalar,
        => .{ .pop = 0, .push = 1 },
        .dup => .{ .pop = 1, .push = 2 },
        .drop,
        .store_local,
        .save_at,
        .jump_if_false,
        .jump_if_true,
        .guard_bail_if_false,
        .assign_field,
        .patch_field,
        .patch_bit_set_dyn,
        .seq_append,
        .emit_state_mult,
        .loop_set_bit,
        => .{ .pop = 1, .push = 0 },
        .eq,
        .int_cmp,
        .int_add,
        .int_sub,
        .int_mul,
        .int_div_floor,
        .int_mod,
        .set_union,
        .set_inter,
        .set_diff,
        .set_subseteq,
        .set_bit_test,
        .set_add_int,
        .set_rem_int,
        => .{ .pop = 2, .push = 1 },
        .bool_not,
        .int_neg,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        .set_card,
        .seq_index,
        .fcn_index,
        .lut_lookup,
        => .{ .pop = 1, .push = 1 },
        .except_update, .loop_int => .{ .pop = 2, .push = 0 },
        else => .{ .pop = 0, .push = 0 },
    };
    assert(e.pop <= 2 and e.push <= 2);
    return e;
}

/// Jump target of `op`; loop heads target their `loop_end` only when `loops` is enabled
/// (AArch64 lowers loops; x86_64 declines them).
pub fn jump_target_of(comptime loops: bool, op: GpuOp) ?u32 {
    assert(@backingInt(op) < gpu_op_tag_count);
    return switch (op) {
        .jump, .jump_if_false, .jump_if_true => |tgt| tgt,
        .loop_int => |l| if (loops) l.end else null,
        .loop_idx => |l| if (loops) l.loop.end else null,
        .loop_set_bit => |l| if (loops) l.loop.end else null,
        else => null,
    };
}

pub fn mark_jump_targets(comptime loops: bool, gpa: Allocator, ops: []const GpuOp) Error![]bool {
    assert(ops.len > 0);
    const flags = try gpa.alloc(bool, ops.len + 1);
    @memset(flags, false);
    for (ops) |op| {
        if (jump_target_of(loops, op)) |tgt| {
            if (tgt <= ops.len) flags[tgt] = true;
        }
    }
    assert(flags.len == ops.len + 1);
    return flags;
}

pub fn scan_pred_flags(comptime loops: bool, ops: []const GpuOp) PredFlags {
    assert(ops.len > 0);
    var out: PredFlags = .{};
    for (ops) |op| {
        switch (op) {
            .load_local, .store_local => out.uses_locals = true,
            .at, .save_at => out.uses_at = true,
            .loop_int, .loop_idx, .loop_set_bit => if (loops) {
                out.uses_locals = true;
                out.uses_at = true;
            },
            else => {},
        }
    }
    assert(ops.len <= std.math.maxInt(u32));
    return out;
}

pub fn compute_first_write_pc(comptime loops: bool, ops: []const GpuOp, entry: u32) u32 {
    assert(ops.len > 0 and entry <= ops.len);
    var k: u32 = entry;
    while (k < ops.len and is_pure_guard_op(ops[k])) : (k += 1) {}
    var changed = true;
    while (changed and k > entry) {
        changed = false;
        for (ops[entry..k], entry..) |op, i| {
            if (jump_target_of(loops, op)) |tgt| {
                if (tgt > k) {
                    k = @intCast(i);
                    changed = true;
                    break;
                }
            }
        }
        if (changed) continue;
        for (ops[k..]) |op| {
            if (jump_target_of(loops, op)) |tgt| {
                if (tgt >= entry and tgt < k) {
                    k = tgt;
                    changed = true;
                    break;
                }
            }
        }
    }
    assert(k >= entry and k <= ops.len);
    return k;
}

pub fn slice_ops(prog: *const GpuProgram, r: ir.Range) ?[]const GpuOp {
    assert(r.len > 0);
    if (r.start > prog.ops.len or r.len > prog.ops.len - r.start) return null;
    assert(r.start + r.len <= prog.ops.len);
    return prog.ops[r.start..][0..r.len];
}

// ------------------------------------------------------------ stack-height / loop analysis

/// Stack height at the innermost enclosing loop's entry (`0` at top level); ops may not pop below.
pub fn floor_at(t: anytype, pc: u32) i32 {
    assert(pc <= t.ops.len);
    const k = t.ctx[pc];
    if (k < 0) return 0;
    const h0 = t.loops.items[@intCast(k)].h0;
    assert(h0 >= 0);
    return h0;
}

/// Static loop nesting; invalid loop ops (the simulator bails on them) become bail ops.
/// Contexts with an `is_target` field also get their loop boundary pcs marked.
pub fn scan_loops(gpa: Allocator, t: anytype) Error!void {
    assert(t.ops.len < std.math.maxInt(u32));
    var stack: [max_loops]u32 = undefined;
    var depth: usize = 0;
    for (t.ops, 0..) |op, i| {
        const pc: u32 = @intCast(i);
        while (depth > 0 and pc >= t.loops.items[stack[depth - 1]].end) depth -= 1;
        t.ctx[pc] = if (depth > 0) @intCast(stack[depth - 1]) else -1;
        if (op == .store_local and depth > 0) {
            const li = &t.loops.items[stack[depth - 1]];
            if (op.store_local != li.slot) li.stored |= @as(u16, 1) << op.store_local;
        }
        const info = loop_info(op, pc) orelse continue;
        const parent_end: u32 = if (depth > 0)
            t.loops.items[stack[depth - 1]].end
        else
            @intCast(t.ops.len + 1);
        const valid = info.end > pc + 1 and info.end <= t.ops.len and
            t.ops[info.end - 1] == .loop_end and depth < max_loops and info.end < parent_end;
        if (!valid) {
            t.bail_at[pc] = true;
            continue;
        }
        if (comptime @hasField(@TypeOf(t.*), "is_target")) {
            t.is_target[pc + 1] = true;
            t.is_target[info.end - 1] = true;
            t.is_target[info.end] = true;
        }
        try t.loops.append(gpa, info);
        stack[depth] = @intCast(t.loops.items.len - 1);
        depth += 1;
    }
    assert(depth <= max_loops);
}

/// Joins the stack height flowing into `target`; disagreeing heights are unsupported.
/// Analysis contexts expose `reject(reason)`, which records `reason` and returns
/// `error.Unsupported`.
pub fn merge_h(t: anytype, target: u32, h: i32) !void {
    assert(target <= t.ops.len);
    assert(h >= 0 and h <= max_stack);
    if (t.in_h[target] < 0) {
        t.in_h[target] = h;
    } else if (t.in_h[target] != h) {
        return t.reject("tape stack heights disagree at a join point");
    }
}

pub fn loop_info(op: GpuOp, pc: u32) ?LoopInfo {
    assert(pc < std.math.maxInt(u32));
    const out: LoopInfo = switch (op) {
        .loop_int => |l| .{ .pc = pc, .end = l.end, .mode = l.mode, .slot = l.slot, .kind = .ints },
        .loop_idx => |li| .{
            .pc = pc,
            .end = li.loop.end,
            .mode = li.loop.mode,
            .slot = li.loop.slot,
            .kind = .idx,
            .values = li.values,
        },
        .loop_set_bit => |ls| .{
            .pc = pc,
            .end = ls.loop.end,
            .mode = ls.loop.mode,
            .slot = ls.loop.slot,
            .kind = .set,
            .base = ls.base,
        },
        else => return null,
    };
    assert(out.pc == pc);
    return out;
}

pub fn find_loop(t: anytype, pc: u32) ?usize {
    assert(pc < t.ops.len);
    assert(t.loops.items.len <= t.ops.len);
    for (t.loops.items, 0..) |l, i| {
        if (l.pc == pc) return i;
    }
    return null;
}

pub fn analyze_jump(t: anytype, pc: u32, target: u32, h: i32, falls: bool) !void {
    assert(pc < t.ops.len);
    assert(h >= 0 and h <= max_stack);
    if (falls) try merge_h(t, pc + 1, h);
    const k = t.ctx[pc];
    const bad = target <= pc or target > t.ops.len or
        (k >= 0 and target >= t.loops.items[@intCast(k)].end);
    if (bad) {
        if (falls) return t.reject("conditional jump with a bail target");
        t.bail_at[pc] = true;
        return;
    }
    if (t.ctx[target] != k) return t.reject("jump into a nested loop body");
    try merge_h(t, target, h);
}

pub fn analyze_loop_end(t: anytype, pc: u32, h: i32) !void {
    assert(pc < t.ops.len);
    assert(h >= 0 and h <= max_stack);
    const k = t.ctx[pc];
    if (k < 0 or t.loops.items[@intCast(k)].end != pc + 1) {
        t.bail_at[pc] = true;
        return;
    }
    const loop = t.loops.items[@intCast(k)];
    const want = loop.h0 + @intFromBool(loop.mode != .emit);
    if (h != want) return t.reject("loop body leaves an unbalanced stack");
    try merge_h(t, pc + 1, want);
}

pub fn discard_above(t: anytype, live_h: u32) void {
    assert(live_h <= max_stack);
    assert(t.cache_slot[0] == -1 or t.cache_slot[0] != t.cache_slot[1]);
    const lim: i32 = @intCast(live_h);
    if (t.cache_slot[0] >= lim) t.cache_slot[0] = -1;
    if (t.cache_slot[1] >= lim) t.cache_slot[1] = -1;
}

// ------------------------------------------------------------ value-dispatch helpers

pub fn cases_has_val(cases: []const ValCase, val: u64) bool {
    assert(cases.len <= 1 << 20);
    for (cases) |cs| {
        if (cs.val == val) return true;
    }
    assert(cases.len == 0 or cases[0].val != val);
    return false;
}

pub fn val_case_less(_: void, a: ValCase, b: ValCase) bool {
    assert(a.lo < a.hi and b.lo < b.hi);
    assert(a.val != b.val or a.lo == b.lo);
    return a.val < b.val;
}

pub fn single_active_lane(lanes: u8, mask: WordVal) ?usize {
    assert(lanes >= 1 and lanes <= 8);
    var found: ?usize = null;
    for (0..lanes) |ln| {
        if (mask[ln] == 0) continue;
        if (found != null) return null;
        found = ln;
    }
    assert(found == null or found.? < lanes);
    return found;
}

pub fn mask_words_eql(lanes: u8, a: WordVal, b: WordVal) bool {
    assert(lanes >= 1 and lanes <= 8);
    for (0..lanes) |ln| {
        if (a[ln] != b[ln]) return false;
    }
    assert(a[0] == b[0]);
    return true;
}

pub fn mask_val_valid(lanes: u8, val: WordVal, active_ln: usize, active_mask: u64) bool {
    assert(lanes >= 1 and lanes <= 8);
    assert(active_ln < lanes and active_mask != 0);
    for (0..lanes) |ln| {
        if (ln == active_ln) {
            if ((val[ln] & ~active_mask) != 0) return false;
        } else if (val[ln] != 0) {
            return false;
        }
    }
    return true;
}

// ------------------------------------------------------------ leading guards

pub fn classify_action_guard(prog: *const GpuProgram, act: gpu_ir.GpuAction) LeadingGuard {
    assert(prog.vars.len > 0);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (act.has_guard_mask) {
        return .{ .guard_mask = .{ .mask = act.guard_mask, .val = act.guard_val } };
    }
    if (act.compact_len > 0 or act.slow_guard != null or act.ops.len == 0) return .none;
    const ops = slice_ops(prog, act.ops) orelse return .none;
    if (act.entry >= ops.len) return .none;
    const tail = ops[act.entry..];
    if (match_field_eq(prog, tail)) |fe| return .{ .field_eq = fe };
    if (tail.len >= 2 and tail[0] == .read_bit and tail[0].read_bit < prog.total_bits) {
        const bit = tail[0].read_bit;
        if (tail[1] == .guard_bail_if_false) {
            const fe2 = match_field_eq(prog, tail[2..]);
            return .{ .bit_test = .{
                .bit = bit,
                .want = 1,
                .skip_ops = if (fe2 != null) 6 else 2,
                .then_fe = fe2,
            } };
        }
        if (tail.len >= 3 and tail[1] == .bool_not and tail[2] == .guard_bail_if_false) {
            const fe2 = match_field_eq(prog, tail[3..]);
            return .{ .bit_test = .{
                .bit = bit,
                .want = 0,
                .skip_ops = if (fe2 != null) 7 else 3,
                .then_fe = fe2,
            } };
        }
    }
    return .none;
}

pub fn match_field_eq(prog: *const GpuProgram, tail: []const GpuOp) ?FieldEqGuard {
    assert(tail.len <= prog.ops.len);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (tail.len < 4) return null;
    if (tail[0] != .read_field or tail[1] != .push or
        tail[2] != .eq or tail[3] != .guard_bail_if_false) return null;
    const rf = tail[0].read_field;
    const f = rf.field;
    if (rf.source != .current or f.int_base != null or f.width == 0 or f.width > 64) {
        return null;
    }
    if (@as(u32, f.offset) + f.width > prog.total_bits) return null;
    return .{ .off = f.offset, .width = f.width, .max_code = f.max_code, .imm = tail[1].push };
}

pub fn collect_mask_cases(
    gpa: Allocator,
    lanes: u8,
    act_guards: []const LeadingGuard,
    start_i: usize,
    mask: WordVal,
    ln: usize,
    contig: bool,
    cases: *std.ArrayList(ValCase),
) Error!usize {
    assert(start_i < act_guards.len and ln < lanes);
    const m = mask[ln];
    const tz: u6 = @intCast(@ctz(m));
    var i = start_i;
    while (i < act_guards.len and act_guards[i] == .guard_mask) {
        const g = act_guards[i].guard_mask;
        if (!mask_words_eql(lanes, g.mask, mask)) break;
        if (!mask_val_valid(lanes, g.val, ln, m)) break;
        const key = if (contig) g.val[ln] >> tz else g.val[ln];
        if (cases_has_val(cases.items, key)) break;
        const lo = i;
        while (i < act_guards.len and act_guards[i] == .guard_mask) {
            const g2 = act_guards[i].guard_mask;
            if (!mask_words_eql(lanes, g2.mask, mask)) break;
            if (!mask_val_valid(lanes, g2.val, ln, m)) break;
            const k2 = if (contig) g2.val[ln] >> tz else g2.val[ln];
            if (k2 != key) break;
            i += 1;
        }
        try cases.append(gpa, .{ .val = key, .lo = lo, .hi = i });
    }
    assert(i >= start_i);
    return i;
}

// ------------------------------------------------------------ symmetry plan jittability

fn sym_leaf_jittable(
    sym: *const jrt.JitSym,
    instr: jrt.SymInstr,
    shift: u16,
    lim: u32,
    est: *u32,
) bool {
    assert(lim >= 64 and lim <= 256);
    assert(shift < lim);
    switch (instr) {
        .copy_field => |cf| {
            if (cf.width == 0 or cf.width > 64) return false;
            if (@as(u32, cf.src_off) + shift + cf.width > lim) return false;
            if (@as(u32, cf.dst_off) + shift + cf.width > lim) return false;
            est.* +|= 5;
            return true;
        },
        .map_enum => |me| {
            if (me.width == 0 or me.width > 64 or me.domain_len == 0) return false;
            if (@as(u32, me.src_off) + shift + me.width > lim) return false;
            if (@as(u32, me.dst_off) + shift + me.width > lim) return false;
            if (@as(u64, me.table_start) + me.domain_len > sym.maps.len) return false;
            est.* +|= 10;
            return true;
        },
        .map_subset => |ms| {
            if (ms.len == 0 or ms.len > 32) return false;
            if (@as(u32, ms.src_off) + shift + ms.len > lim) return false;
            if (@as(u64, ms.map_start) + ms.len > sym.maps.len) return false;
            for (sym.maps[ms.map_start..][0..ms.len]) |db| {
                if (@as(u32, db) + shift >= lim) return false;
            }
            est.* +|= @as(u32, ms.len) * 2;
            return true;
        },
        .map_wide_subset, .map_seq => return false,
    }
}

pub fn sym_plan_jittable(sym: *const jrt.JitSym, active: usize) bool {
    assert(active >= 1 and active <= 4);
    assert(sym.perm_count >= 1 and sym.perm_count <= jrt.max_sym_perms);
    const lim: u32 = @intCast(active * 64);
    var est: u32 = 0;
    for (0..sym.perm_count) |p| {
        for (active..8) |ln| {
            if (sym.perm_inv[p][ln] != 0) return false;
        }
        const r = sym.perm_ranges[p];
        if (r.start > sym.instrs.len or r.len > sym.instrs.len - r.start) return false;
        for (sym.instrs[r.start..][0..r.len]) |instr| {
            if (instr == .map_seq) {
                const sq = instr.map_seq;
                if (sq.capacity > 16 or sq.len_width > 64) return false;
                if (@as(u32, sq.src_len_off) + sq.len_width > lim) return false;
                if (@as(u32, sq.dst_len_off) + sq.len_width > lim) return false;
                if (sq.body_start > sym.seq_body.len or
                    sq.body_len > sym.seq_body.len - sq.body_start)
                {
                    return false;
                }
                const body = sym.seq_body[sq.body_start..][0..sq.body_len];
                est +|= 8;
                for (0..sq.capacity) |idx| {
                    const sh = std.math.cast(u16, idx * @as(usize, sq.stride)) orelse {
                        return false;
                    };
                    if (sh >= lim) return false;
                    for (body) |bi| {
                        if (!sym_leaf_jittable(sym, bi, sh, lim, &est)) return false;
                    }
                }
            } else if (!sym_leaf_jittable(sym, instr, 0, lim, &est)) {
                return false;
            }
        }
        est +|= 24;
    }
    return est <= 8192;
}

// ------------------------------------------------------------ native candidate emit helpers

pub fn cand_fn_addr(prog: *const GpuProgram, lanes: u8, skip_cons: bool) usize {
    assert(lanes >= 1 and lanes <= 8);
    const fast = skip_cons or (prog.constraints == null and
        prog.constraints_fast == null and prog.implied_actions.len == 0);
    const addr: usize = if (fast) switch (lanes) {
        1 => @intFromPtr(&jrt.jit_emit_cand_fast_1),
        2 => @intFromPtr(&jrt.jit_emit_cand_fast_2),
        4 => @intFromPtr(&jrt.jit_emit_cand_fast_4),
        8 => @intFromPtr(&jrt.jit_emit_cand_fast_8),
        else => unreachable,
    } else switch (lanes) {
        1 => @intFromPtr(&jrt.jit_emit_cand_1),
        2 => @intFromPtr(&jrt.jit_emit_cand_2),
        4 => @intFromPtr(&jrt.jit_emit_cand_4),
        8 => @intFromPtr(&jrt.jit_emit_cand_8),
        else => unreachable,
    };
    assert(addr != 0);
    return addr;
}

pub fn offs_to_preds(gpa: Allocator, base: usize, offs: []const u32) Error![]const jrt.PredFn {
    assert(base != 0);
    if (offs.len == 0) return &.{};
    const out = try gpa.alloc(jrt.PredFn, offs.len);
    for (offs, out) |o, *dst| dst.* = @ptrFromInt(base + o);
    assert(out.len == offs.len);
    return out;
}

/// Builds the `JitProg` for finished executable memory `code_ptr[0..code_len]`; the caller
/// owns the mapping and unmaps it if this fails.
pub fn link_prog(
    gpa: Allocator,
    prog: *const GpuProgram,
    lanes: u8,
    code: []align(jrt.page_size) u8,
    sym_plan: ?jrt.JitSym,
    offs: FinalOffs,
) Error!jrt.JitProg {
    assert(code.len > 0 and lanes >= 1 and lanes <= 8);
    assert(offs.expand_off < code.len);
    const base = @intFromPtr(code.ptr);
    const inv_fns = try offs_to_preds(gpa, base, offs.inv_offs);
    errdefer if (inv_fns.len > 0) gpa.free(inv_fns);
    const impl_fns = try offs_to_preds(gpa, base, offs.impl_offs);
    errdefer if (impl_fns.len > 0) gpa.free(impl_fns);
    const impl_init_fns = try offs_to_preds(gpa, base, offs.impl_init_offs);
    errdefer if (impl_init_fns.len > 0) gpa.free(impl_init_fns);
    return .{
        .code_ptr = code.ptr,
        .code_len = code.len,
        .prog = prog,
        .lanes = lanes,
        .expand_fn = @ptrFromInt(base + offs.expand_off),
        .inv_fns = inv_fns,
        .cons_fn = if (offs.cons_off) |o| @ptrFromInt(base + o) else null,
        .dom_fn = if (offs.dom_off) |o| @ptrFromInt(base + o) else null,
        .impl_fns = impl_fns,
        .impl_init_fns = impl_init_fns,
        .sym = sym_plan,
        .sym_fn = if (offs.sym_off) |o| @ptrFromInt(base + o) else null,
    };
}

// ------------------------------------------------------------ compile driver

/// Code offsets of every predicate tape; caller owns `inv`, `impl`, and `impl_init`.
const PredOffs = struct {
    inv: []u32,
    cons: ?u32,
    dom: ?u32,
    impl: []u32,
    impl_init: []u32,
};

fn compile_inv_offs(gpa: Allocator, c: anytype, invs: []const gpu_ir.GpuInvariant) Error![]u32 {
    assert(c.lanes >= 1 and c.lanes <= 8);
    const out = try gpa.alloc(u32, invs.len);
    errdefer gpa.free(out);
    for (invs, out) |inv, *dst| {
        dst.* = if (inv.fast) |fp|
            try c.compile_fast_pred(fp)
        else if (inv.ops.len > 0)
            try c.compile_pred(inv.ops)
        else
            return error.Unsupported;
    }
    assert(out.len == invs.len);
    return out;
}

fn compile_pred_list(gpa: Allocator, c: anytype, ranges: []const ir.Range) Error![]u32 {
    assert(c.lanes >= 1 and c.lanes <= 8);
    const out = try gpa.alloc(u32, ranges.len);
    errdefer gpa.free(out);
    for (ranges, out) |r, *dst| dst.* = try c.compile_pred(r);
    assert(out.len == ranges.len);
    return out;
}

fn compile_pred_tapes(gpa: Allocator, c: anytype, prog: *const GpuProgram) Error!PredOffs {
    assert(prog.vars.len > 0);
    assert(c.lanes >= 1 and c.lanes <= 8);
    const inv = try compile_inv_offs(gpa, c, prog.invariants);
    errdefer gpa.free(inv);
    const cons: ?u32 = if (prog.constraints_fast) |fp|
        try c.compile_fast_pred(fp)
    else if (prog.constraints) |r|
        try c.compile_pred(r)
    else
        null;
    const dom: ?u32 = if (!prog.trusted_domains) blk: {
        if (prog.state_domain) |r| break :blk try c.compile_pred(r);
        break :blk null;
    } else null;
    const impl = try compile_pred_list(gpa, c, prog.implied_actions);
    errdefer gpa.free(impl);
    const impl_init = try compile_pred_list(gpa, c, prog.implied_inits);
    return .{ .inv = inv, .cons = cons, .dom = dom, .impl = impl, .impl_init = impl_init };
}

/// Compiles `prog` with backend `B`. `B` provides `supported`, `new_compiler` (a
/// compiler with `deinit`, `compile_*`, `a.buf`), `program_decline_reason`,
/// `action_declined`, and `finalize_code`; all analysis and ordering lives here so the two
/// ISA backends cannot drift apart.
pub fn compile_program(
    comptime B: type,
    gpa: Allocator,
    prog: *const GpuProgram,
    sym_override: ?*const jrt.JitSym,
) Error!jrt.JitProg {
    if (comptime !B.supported) return error.Unsupported;
    assert(prog.vars.len > 0);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    if (B.program_decline_reason(prog) != null) return error.Unsupported;

    const lanes = gpu_ir.kind_lanes(prog.word_kind);
    var c = B.new_compiler(gpa, prog, lanes);
    defer c.deinit();

    const preds = try compile_pred_tapes(gpa, &c, prog);
    defer {
        gpa.free(preds.inv);
        gpa.free(preds.impl);
        gpa.free(preds.impl_init);
    }
    const bit_off = try c.compile_bit_rules();
    const delta_offs = try gpa.alloc(u32, prog.delta_rules.len);
    defer gpa.free(delta_offs);
    for (prog.delta_rules, delta_offs) |dr, *dst| dst.* = try c.compile_delta_rule(dr);

    const act_offs = try gpa.alloc(u32, prog.actions.len);
    defer gpa.free(act_offs);
    const act_guards = try gpa.alloc(LeadingGuard, prog.actions.len);
    defer gpa.free(act_guards);
    for (prog.actions, act_offs, act_guards) |act, *dst, *lg| {
        if (B.action_declined(act)) return error.Unsupported;
        lg.* = classify_action_guard(prog, act);
        dst.* = try c.compile_action(act, lg.*);
    }
    const expand_off = try c.compile_expand_all(bit_off, delta_offs, act_offs, act_guards);
    var sym_plan: ?jrt.JitSym = if (prog.symmetry) |sym|
        try jrt.JitSym.from_gpu_sym(gpa, prog.total_bits, sym)
    else
        null;
    errdefer if (sym_plan) |*s| s.deinit(gpa);
    const sym_ref: ?*const jrt.JitSym = if (sym_plan) |*sp| sp else sym_override;
    const sym_off: ?u32 = if (sym_ref) |sp| try c.compile_sym_canon(sp) else null;
    return B.finalize_code(gpa, prog, lanes, c.a.buf.items, sym_plan, .{
        .expand_off = expand_off,
        .inv_offs = preds.inv,
        .cons_off = preds.cons,
        .dom_off = preds.dom,
        .impl_offs = preds.impl,
        .impl_init_offs = preds.impl_init,
        .sym_off = sym_off,
    });
}

// ------------------------------------------------------------ shared emitters
//
// ISA-independent emitter skeletons run by both native backends. `C` is a backend `Compiler`
// providing the assembler `a` (with `pos`, `buf`, `gpa`), `gpa`, `prog`, `lanes`, and:
//   regs    `isa_acc`, `isa_tmp` (scratch), `isa_cur` (current-state base), `isa_state_arg`
//           (state argument), `isa_val_reg` (dispatch value);
//   conds   `isa_cc_ne`, `isa_cc_hi`, `isa_cc_lo`, `isa_cc_hs`;
//   caps    `isa_linear_cap` / `isa_linear_below` (linear value-dispatch limits);
//   hooks   `isa_jump_fwd`, `isa_patch_fwd`, `isa_acc_add_i64`, `isa_set_acc_bool`,
//           `isa_jtab_open`, `isa_branch_eq`, `isa_bit_test_skip`, `isa_load_val_masked`;
// plus the `pub` instruction emitters (`emit_gf`, `emit_setf_os`, `emit_cmp_u64_imm`,
// `emit_bail_jcc`, `emit_read_field`, `emit_mtest_fail`, `emit_expand_call`, `load_slot`,
// `flush_cache`, `can_fuse`) that each backend already has. Everything is `comptime`-resolved,
// so each backend emits exactly the machine code of its former hand-written copy.

/// Emits the field update `f := uv` into the out-state; unencodable updates jump to `bails`.
pub fn emit_update_val(
    comptime C: type,
    self: *C,
    f: ir.Field,
    uv: ir.UpdateValue,
    bails: *std.ArrayList(u32),
) Error!void {
    const kb = gpu_ir.kind_bits(self.prog.word_kind);
    assert(kb >= 32);
    assert(self.lanes >= 1 and self.lanes <= 8);
    if (uv == .keep) return;
    if (f.width > 64 or f.offset > kb or f.width > kb - f.offset) {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    }
    switch (uv) {
        .keep => {},
        .constant => |cval| {
            if (cval > ir.mask64(f.width)) {
                try bails.append(self.gpa, try self.isa_jump_fwd(null));
                return;
            }
            try self.a.mov_ri64(C.isa_acc, cval);
            try self.emit_setf_os(f.offset, f.width, C.isa_acc);
        },
        .copy => |src| try emit_update_copy_delta(C, self, f, src, 0, true, bails),
        .delta => |d| try emit_update_copy_delta(C, self, f, d.source, d.step, false, bails),
    }
}

fn emit_update_copy_delta(
    comptime C: type,
    self: *C,
    f: ir.Field,
    src: ir.Field,
    step: i8,
    is_copy: bool,
    bails: *std.ArrayList(u32),
) Error!void {
    const kb = gpu_ir.kind_bits(self.prog.word_kind);
    assert(f.width <= 64);
    assert(kb >= 32 and self.lanes >= 1);
    if (src.width > 64 or src.offset > kb or src.width > kb - src.offset) {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    }
    const limit = @min(f.max_code, ir.mask64(f.width));
    if (is_copy) {
        const same = if (src.int_base) |a|
            (if (f.int_base) |b| a == b else false)
        else
            f.int_base == null;
        if (same) {
            try self.emit_gf(C.isa_cur, src.offset, src.width, C.isa_acc, C.isa_tmp);
            if (limit < std.math.maxInt(u64)) {
                try self.emit_cmp_u64_imm(C.isa_acc, limit);
                try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
            }
            try self.emit_setf_os(f.offset, f.width, C.isa_acc);
            return;
        }
    }
    const sb = src.int_base orelse {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    };
    const fb = f.int_base orelse {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    };
    if (f.max_code > std.math.maxInt(i64) or src.width >= 63) {
        try bails.append(self.gpa, try self.isa_jump_fwd(null));
        return;
    }
    try self.emit_gf(C.isa_cur, src.offset, src.width, C.isa_acc, C.isa_tmp);
    if (is_copy and src.max_code < ir.mask64(src.width)) {
        try self.emit_cmp_u64_imm(C.isa_acc, src.max_code);
        try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
    }
    const bias: i64 = @as(i64, sb) + @as(i64, step) - @as(i64, fb);
    if (bias != 0) try self.isa_acc_add_i64(bias);
    try self.emit_cmp_u64_imm(C.isa_acc, limit);
    try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
    try self.emit_setf_os(f.offset, f.width, C.isa_acc);
}

/// Dispatches on the value in `C.isa_val_reg`: linear compares, a jump table for dense cases, or a
/// binary search for sparse ones.
pub fn emit_val_dispatch(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 1);
    assert(act_offs.len > 0);
    if (cases.len < C.isa_linear_below) return emit_val_linear(C, self, act_offs, cases, fails);
    var min_v = cases[0].val;
    var max_v = cases[0].val;
    for (cases[1..]) |cs| {
        if (cs.val < min_v) min_v = cs.val;
        if (cs.val > max_v) max_v = cs.val;
    }
    const diff = max_v - min_v;
    if (diff < max_jtab_span and diff + 1 <= cases.len * 2) {
        return emit_val_jtab(C, self, act_offs, cases, min_v, diff + 1, fails);
    }
    return emit_val_bsearch(C, self, act_offs, cases, fails);
}

fn emit_val_linear(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 1 and cases.len <= C.isa_linear_cap);
    var done_jmps: [C.isa_linear_cap]u32 = undefined;
    var nd: usize = 0;
    for (cases, 0..) |cs, ci| {
        try self.emit_cmp_u64_imm(C.isa_val_reg, cs.val);
        const j_next = try self.isa_jump_fwd(C.isa_cc_ne);
        for (cs.lo..cs.hi) |ai| try self.emit_expand_call(act_offs[ai], fails);
        if (ci + 1 < cases.len) {
            assert(nd < done_jmps.len);
            done_jmps[nd] = try self.isa_jump_fwd(null);
            nd += 1;
        }
        self.isa_patch_fwd(j_next, self.a.pos());
    }
    const done_pos = self.a.pos();
    for (done_jmps[0..nd]) |p| self.isa_patch_fwd(p, done_pos);
    assert(done_pos > 0);
}

/// Read-only PC-relative jump table: `jtab_open` emits the bounds check and indirect jump, the
/// 32-bit entries (offsets from the table start) follow, then one body per case.
fn emit_val_jtab(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    min_v: u64,
    span: u64,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 4 and span >= cases.len and span <= max_jtab_span);
    assert(span <= std.math.maxInt(usize));
    const j_oob = try self.isa_jtab_open(min_v, span);
    const tbl_pos = self.a.pos();
    const span_u: usize = @intCast(span);
    try self.a.buf.appendNTimes(self.a.gpa, 0, span_u * 4);
    var done_jmps: std.ArrayList(u32) = .empty;
    defer done_jmps.deinit(self.gpa);
    var filled: [max_jtab_span]bool = @splat(false);
    for (cases, 0..) |cs, ci| {
        const idx: usize = @intCast(cs.val - min_v);
        assert(idx < span_u and !filled[idx]);
        filled[idx] = true;
        const off: u32 = self.a.pos() - tbl_pos;
        const bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, off));
        @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &bytes);
        for (cs.lo..cs.hi) |ai| try self.emit_expand_call(act_offs[ai], fails);
        if (ci + 1 < cases.len) try done_jmps.append(self.gpa, try self.isa_jump_fwd(null));
    }
    const done_pos = self.a.pos();
    assert(done_pos >= tbl_pos and done_pos - tbl_pos <= std.math.maxInt(i32));
    self.isa_patch_fwd(j_oob, done_pos);
    for (done_jmps.items) |p| self.isa_patch_fwd(p, done_pos);
    const done_bytes: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, done_pos - tbl_pos));
    for (0..span_u) |idx| {
        if (!filled[idx]) @memcpy(self.a.buf.items[tbl_pos + idx * 4 ..][0..4], &done_bytes);
    }
}

fn emit_val_bsearch(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    cases: []const ValCase,
    fails: *std.ArrayList(u32),
) Error!void {
    assert(cases.len >= 4);
    const sorted = try self.gpa.dupe(ValCase, cases);
    defer self.gpa.free(sorted);
    std.mem.sort(ValCase, sorted, {}, val_case_less);
    const Node = struct { lo: usize, hi: usize, patch: ?u32 };
    var stack: [64]Node = undefined;
    var sp: usize = 1;
    stack[0] = .{ .lo = 0, .hi = sorted.len, .patch = null };
    var done_jmps: std.ArrayList(u32) = .empty;
    defer done_jmps.deinit(self.gpa);
    while (sp > 0) {
        sp -= 1;
        const nd = stack[sp];
        if (nd.patch) |p| self.isa_patch_fwd(p, self.a.pos());
        if (nd.hi - nd.lo <= 3) {
            try emit_val_linear(C, self, act_offs, sorted[nd.lo..nd.hi], fails);
            if (sp > 0) try done_jmps.append(self.gpa, try self.isa_jump_fwd(null));
            continue;
        }
        const mid = nd.lo + (nd.hi - nd.lo) / 2;
        try self.emit_cmp_u64_imm(C.isa_val_reg, sorted[mid].val);
        const j_right = try self.isa_jump_fwd(C.isa_cc_hs);
        assert(sp + 2 <= stack.len);
        stack[sp] = .{ .lo = mid, .hi = nd.hi, .patch = j_right };
        sp += 1;
        stack[sp] = .{ .lo = nd.lo, .hi = mid, .patch = null };
        sp += 1;
    }
    const done_pos = self.a.pos();
    for (done_jmps.items) |p| self.isa_patch_fwd(p, done_pos);
    assert(done_pos > 0);
}

/// Fuses `read_field; push; eq; <branch>` into one compare-and-branch; false if not fusable.
pub fn try_fuse_read_field_eq(
    comptime C: type,
    self: *C,
    t: anytype,
    i: usize,
    h: u32,
    rf: ir.FieldRead,
) Error!bool {
    assert(i < t.ops.len);
    const f = rf.field;
    if (rf.source != .current or f.int_base != null or f.width == 0 or f.width > 64) {
        return false;
    }
    if (@as(u32, f.offset) + f.width > self.prog.total_bits) return false;
    if (!C.can_fuse(t, i + 1) or !C.can_fuse(t, i + 2) or !C.can_fuse(t, i + 3)) return false;
    if (t.ops[i + 1] != .push or t.ops[i + 2] != .eq or !is_branch_op(t.ops[i + 3])) {
        return false;
    }
    try self.emit_gf(C.isa_cur, f.offset, f.width, C.isa_acc, C.isa_tmp);
    if (f.max_code < ir.mask64(f.width)) {
        try self.emit_cmp_u64_imm(C.isa_acc, f.max_code);
        try self.emit_bail_jcc(t, C.isa_cc_hi);
    }
    const br = t.ops[i + 3];
    if (br != .guard_bail_if_false) try self.flush_cache(t, h);
    try self.emit_cmp_u64_imm(C.isa_acc, t.ops[i + 1].push);
    try self.isa_branch_eq(t, i + 3, br);
    assert(self.a.pos() > 0);
    return true;
}

/// Constant 1-based `seq[idx_v]`: bounds-checks the length field, then reads element `idx_v`
/// directly. False (nothing emitted) when the index or element offset is out of range.
pub fn try_emit_const_seq_index(
    comptime C: type,
    self: *C,
    t: anytype,
    r: ir.SequenceRead,
    idx_v: u64,
    h: u32,
) Error!bool {
    assert(h < max_stack);
    if (r.layout >= self.prog.sequences.len) return false;
    const seq = self.prog.sequences[r.layout];
    const sv: i64 = @bitCast(idx_v);
    const iv = std.math.cast(i32, sv) orelse return false;
    if (iv < 1 or @as(u64, @intCast(iv)) > seq.capacity) return false;
    const idx0: u32 = @intCast(iv - 1);
    const stride: u32 = if (seq.stride == 0) seq.first.width else seq.stride;
    const off: u32 = @as(u32, seq.first.offset) + idx0 * stride;
    if (off > std.math.maxInt(u16)) return false;
    var ef = seq.first;
    ef.offset = @intCast(off);
    try self.emit_read_field(t, .{ .field = seq.len, .source = r.source }, h);
    try self.load_slot(t, C.isa_acc, h);
    try self.emit_cmp_u64_imm(C.isa_acc, seq.capacity);
    try self.emit_bail_jcc(t, C.isa_cc_hi);
    try self.emit_cmp_u64_imm(C.isa_acc, @intCast(iv));
    try self.emit_bail_jcc(t, C.isa_cc_lo);
    try self.emit_read_field(t, .{ .field = ef, .source = r.source }, h);
    assert(self.a.pos() > 0);
    return true;
}

/// Leaves 1 in `C.isa_acc` when no `pattern_masks`/`pattern_values` entry of `r` rejects the state
/// at `base`, else 0.
pub fn emit_fast_reject_pats(
    comptime C: type,
    self: *C,
    base: @TypeOf(C.isa_cur),
    r: ir.Range,
) Error!void {
    const pm = self.prog.pattern_masks;
    const pv = self.prog.pattern_values;
    if (r.start > pm.len or r.len > pm.len - r.start or
        r.start > pv.len or r.len > pv.len - r.start) return error.Unsupported;
    assert(base == C.isa_state_arg or base == C.isa_cur);
    var rej: std.ArrayList(u32) = .empty;
    defer rej.deinit(self.gpa);
    for (pm[r.start..][0..r.len], pv[r.start..][0..r.len]) |m, v| {
        var next: std.ArrayList(u32) = .empty;
        defer next.deinit(self.gpa);
        try self.emit_mtest_fail(base, m, v, &next);
        try rej.append(self.gpa, try self.isa_jump_fwd(null));
        const np = self.a.pos();
        for (next.items) |p| self.isa_patch_fwd(p, np);
    }
    try self.isa_set_acc_bool(true);
    if (rej.items.len > 0) {
        const j_end = try self.isa_jump_fwd(null);
        const rp = self.a.pos();
        for (rej.items) |p| self.isa_patch_fwd(p, rp);
        try self.isa_set_acc_bool(false);
        self.isa_patch_fwd(j_end, self.a.pos());
    }
    assert(self.a.pos() > 0);
}

/// Dispatches the compiled actions: unguarded ones are called directly, guarded ones are
/// grouped into runs that share one extraction and one dispatch.
pub fn emit_expand_actions(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
    fails: *std.ArrayList(u32),
    bails: *std.ArrayList(u32),
) Error!void {
    assert(act_offs.len == act_guards.len);
    var i: usize = 0;
    while (i < act_offs.len) {
        switch (act_guards[i]) {
            .none => {
                try self.emit_expand_call(act_offs[i], fails);
                i += 1;
            },
            .guard_mask => |gm| {
                i = try emit_guard_mask_run(C, self, act_offs, act_guards, i, gm.mask, fails);
            },
            .bit_test => |bt| {
                try emit_bit_test_action(C, self, act_offs[i], bt, fails, bails);
                i += 1;
            },
            .field_eq => |fe| {
                i = try emit_field_eq_run(C, self, act_offs, act_guards, i, fe, fails, bails);
            },
        }
    }
    assert(i == act_offs.len);
}

fn emit_bit_test_action(
    comptime C: type,
    self: *C,
    act_off: u32,
    bt: BitTest,
    fails: *std.ArrayList(u32),
    bails: *std.ArrayList(u32),
) Error!void {
    assert(act_off < self.a.pos());
    assert(self.lanes >= 1 and (bt.bit >> 6) < self.lanes);
    const j_skip = try self.isa_bit_test_skip(bt);
    var j_skip2: ?u32 = null;
    if (bt.then_fe) |fe| {
        try self.emit_gf(C.isa_cur, fe.off, fe.width, C.isa_acc, C.isa_tmp);
        if (fe.max_code < ir.mask64(fe.width)) {
            try self.emit_cmp_u64_imm(C.isa_acc, fe.max_code);
            try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
        }
        try self.emit_cmp_u64_imm(C.isa_acc, fe.imm);
        j_skip2 = try self.isa_jump_fwd(C.isa_cc_ne);
    }
    try self.emit_expand_call(act_off, fails);
    const end_bt = self.a.pos();
    self.isa_patch_fwd(j_skip, end_bt);
    if (j_skip2) |j2| self.isa_patch_fwd(j2, end_bt);
}

/// Emits a consecutive run of actions guarded by the same `(off, width, max_code)` field:
/// extracts once into `C.isa_val_reg`, then dispatches by jump table, binary search, or
/// compare chain.
fn emit_field_eq_run(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
    start_i: usize,
    first: FieldEqGuard,
    fails: *std.ArrayList(u32),
    bails: *std.ArrayList(u32),
) Error!usize {
    assert(start_i < act_offs.len and first.width > 0);
    var cases: std.ArrayList(ValCase) = .empty;
    defer cases.deinit(self.gpa);
    var i = start_i;
    while (i < act_offs.len and act_guards[i] == .field_eq) {
        const g = act_guards[i].field_eq;
        if (g.off != first.off or g.width != first.width or g.max_code != first.max_code) break;
        if (cases_has_val(cases.items, g.imm)) break;
        const lo = i;
        while (i < act_offs.len and act_guards[i] == .field_eq) {
            const g2 = act_guards[i].field_eq;
            if (g2.off != first.off or g2.width != first.width or
                g2.max_code != first.max_code or g2.imm != g.imm) break;
            i += 1;
        }
        try cases.append(self.gpa, .{ .val = g.imm, .lo = lo, .hi = i });
    }
    try self.emit_gf(C.isa_cur, first.off, first.width, C.isa_val_reg, C.isa_tmp);
    if (first.max_code < ir.mask64(first.width)) {
        try self.emit_cmp_u64_imm(C.isa_val_reg, first.max_code);
        try bails.append(self.gpa, try self.isa_jump_fwd(C.isa_cc_hi));
    }
    try emit_val_dispatch(C, self, act_offs, cases.items, fails);
    assert(i > start_i);
    return i;
}

/// Dispatches consecutive `.guard_mask` actions sharing a single-lane mask once via
/// `C.isa_val_reg` (contiguous masks shift into a compact index for O(1) jump-table dispatch).
fn emit_guard_mask_run(
    comptime C: type,
    self: *C,
    act_offs: []const u32,
    act_guards: []const LeadingGuard,
    start_i: usize,
    mask: WordVal,
    fails: *std.ArrayList(u32),
) Error!usize {
    assert(start_i < act_offs.len and self.lanes >= 1);
    if (single_active_lane(self.lanes, mask)) |ln| {
        const m = mask[ln];
        const tz: u6 = @intCast(@ctz(m));
        const wd: u8 = @intCast(@popCount(m));
        const contig = (m >> tz) == ir.mask64(wd);
        var cases: std.ArrayList(ValCase) = .empty;
        defer cases.deinit(self.gpa);
        const end_i = try collect_mask_cases(
            self.gpa,
            self.lanes,
            act_guards,
            start_i,
            mask,
            ln,
            contig,
            &cases,
        );
        if (cases.items.len >= 2) {
            if (contig) {
                const off: u16 = @intCast(ln * 64 + tz);
                try self.emit_gf(C.isa_cur, off, wd, C.isa_val_reg, C.isa_tmp);
            } else {
                try self.isa_load_val_masked(ln, m);
            }
            try emit_val_dispatch(C, self, act_offs, cases.items, fails);
            assert(end_i > start_i);
            return end_i;
        }
    }
    const gm = act_guards[start_i].guard_mask;
    var skips: std.ArrayList(u32) = .empty;
    defer skips.deinit(self.gpa);
    try self.emit_mtest_fail(C.isa_cur, gm.mask, gm.val, &skips);
    try self.emit_expand_call(act_offs[start_i], fails);
    const np = self.a.pos();
    for (skips.items) |p| self.isa_patch_fwd(p, np);
    return start_i + 1;
}

// ------------------------------------------------------------ test support

/// Minimal valid `GpuProgram` for codegen unit tests: no rules, actions, or invariants.
pub fn test_prog(
    spec_name: []const u8,
    kind: gpu_ir.WordKind,
    total_bits: u32,
    state_mask: WordVal,
    vars: []const gpu_ir.VarInfo,
    ops: []const GpuOp,
) GpuProgram {
    assert(total_bits < gpu_ir.kind_bits(kind));
    assert(vars.len > 0);
    return .{
        .spec_name = spec_name,
        .word_kind = kind,
        .total_bits = total_bits,
        .state_mask = state_mask,
        .required_assignments = 0,
        .check_deadlock = false,
        .trusted_domains = true,
        .hash_layout = gpu_ir.HashLayout.for_word_kind(kind),
        .vars = vars,
        .init_states = &.{},
        .bit_rules = &.{},
        .delta_rules = &.{},
        .actions = &.{},
        .ops = ops,
        .compact_guards = &.{},
        .rule_guards = &.{},
        .rule_updates = &.{},
        .pred_ops = &.{},
        .pattern_masks = &.{},
        .pattern_values = &.{},
        .reject_bits = &.{},
        .pop_grid_cells = &.{},
        .sequences = &.{},
        .functions = &.{},
        .values = &.{},
        .invariants = &.{},
        .except_invs = &.{},
        .action_inv_indices = &.{},
        .inv_indices = &.{},
        .constraints = null,
        .constraints_fast = null,
        .implied_inits = &.{},
        .implied_actions = &.{},
        .state_fields = &.{},
        .state_sequences = &.{},
        .state_domain = null,
        .view = null,
        .symmetry = null,
        .lowered_from_bitpack = true,
        .arena = undefined,
    };
}
