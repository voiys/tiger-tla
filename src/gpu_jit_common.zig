//! Shared GPU-IR static analysis and compile orchestration for the native JIT backends
//! (`gpu_jit_a64`, `gpu_jit_x64`).
//!
//! Everything here is ISA-independent: leading-guard classification, value-dispatch case
//! collection, jump-target / first-write / stack-height analysis, symmetry-plan jittability,
//! and `compile_program`, the one `comptime`-parameterised driver that both backends run.
//! Backends supply only machine-code emission plus a few ISA hooks.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const jrt = @import("gpu_jit_rt.zig");
pub const lr = @import("gpu_jit_lower_rules.zig");
pub const lseq = @import("gpu_jit_lower_seq.zig");
pub const lt = @import("gpu_jit_lower_tape.zig");
pub const lw = @import("gpu_jit_lower_write.zig");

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
    assert(e.pop <= 2);
    assert(e.push <= 2);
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
    assert(ops.len > 0);
    assert(entry <= ops.len);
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
    assert(k >= entry);
    assert(k <= ops.len);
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
    assert(h >= 0);
    assert(h <= max_stack);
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
    assert(h >= 0);
    assert(h <= max_stack);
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
    assert(h >= 0);
    assert(h <= max_stack);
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
    assert(a.lo < a.hi);
    assert(b.lo < b.hi);
    assert(a.val != b.val or a.lo == b.lo);
    return a.val < b.val;
}

pub fn single_active_lane(lanes: u8, mask: WordVal) ?usize {
    assert(lanes >= 1);
    assert(lanes <= 8);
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
    assert(lanes >= 1);
    assert(lanes <= 8);
    for (0..lanes) |ln| {
        if (a[ln] != b[ln]) return false;
    }
    assert(a[0] == b[0]);
    return true;
}

pub fn mask_val_valid(lanes: u8, val: WordVal, active_ln: usize, active_mask: u64) bool {
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(active_ln < lanes);
    assert(active_mask != 0);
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
    assert(start_i < act_guards.len);
    assert(ln < lanes);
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
    assert(lim >= 64);
    assert(lim <= 256);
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

fn sym_seq_jittable(
    sym: *const jrt.JitSym,
    sq: anytype,
    lim: u32,
    est: *u32,
) bool {
    assert(lim >= 64);
    assert(lim <= 256);
    assert(sym.perm_count >= 1);
    if (sq.capacity > 16 or sq.len_width > 64) return false;
    if (@as(u32, sq.src_len_off) + sq.len_width > lim) return false;
    if (@as(u32, sq.dst_len_off) + sq.len_width > lim) return false;
    if (sq.body_start > sym.seq_body.len or
        sq.body_len > sym.seq_body.len - sq.body_start)
    {
        return false;
    }
    const body = sym.seq_body[sq.body_start..][0..sq.body_len];
    est.* +|= 8;
    for (0..sq.capacity) |idx| {
        const sh = std.math.cast(u16, idx * @as(usize, sq.stride)) orelse return false;
        if (sh >= lim) return false;
        for (body) |bi| {
            if (!sym_leaf_jittable(sym, bi, sh, lim, est)) return false;
        }
    }
    return true;
}

pub fn sym_plan_jittable(sym: *const jrt.JitSym, active: usize) bool {
    assert(active >= 1);
    assert(active <= 4);
    assert(sym.perm_count >= 1);
    assert(sym.perm_count <= jrt.max_sym_perms);
    const lim: u32 = @intCast(active * 64);
    var est: u32 = 0;
    for (0..sym.perm_count) |p| {
        for (active..8) |ln| {
            if (sym.perm_inv[p][ln] != 0) return false;
        }
        const r = sym.perm_ranges[p];
        if (r.start > sym.instrs.len or r.len > sym.instrs.len - r.start) return false;
        for (sym.instrs[r.start..][0..r.len]) |instr| {
            const ok = if (instr == .map_seq)
                sym_seq_jittable(sym, instr.map_seq, lim, &est)
            else
                sym_leaf_jittable(sym, instr, 0, lim, &est);
            if (!ok) return false;
        }
        est +|= 24;
    }
    return est <= 8192;
}

// ------------------------------------------------------------ native candidate emit helpers

pub fn cand_fn_addr(prog: *const GpuProgram, lanes: u8, skip_cons: bool) usize {
    assert(lanes >= 1);
    assert(lanes <= 8);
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
    assert(code.len > 0);
    assert(lanes >= 1);
    assert(lanes <= 8);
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

// ------------------------------------------------------------ shared backend helpers

pub fn base_program_decline_reason(
    comptime prefix: []const u8,
    prog: *const GpuProgram,
) ?[]const u8 {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(prog.init_states.len <= gpu_ir.max_init_states);
    if (prog.actions.len == 0 and prog.bit_rules.len == 0 and prog.delta_rules.len == 0) {
        return prefix ++ "no lowered actions";
    }
    if (prog.view != null) return prefix ++ "VIEW not supported";
    if (prog.symmetry) |sym| {
        if (!jrt.JitSym.gpu_sym_supported(sym)) {
            return prefix ++ "SYMMETRY group exceeds |G| <= 24 limit";
        }
    }
    if (prog.except_invs.len > 0) return prefix ++ "except-invariants not supported";
    for (prog.actions) |act| {
        if (act.pop_grid != null) return prefix ++ "pop_grid actions not supported";
    }
    return null;
}

pub fn slot_disp(comptime base: u32, h: u32) i32 {
    assert(h < max_stack);
    assert(h <= 63);
    const disp: i32 = @intCast(base + h * 8);
    assert(disp >= @as(i32, @intCast(base)));
    assert((disp & 7) == 0);
    return disp;
}

pub const BaseTape = struct {
    in_h: []i32,
    pc_pos: []u32,
    is_target: []bool,
    first_write_pc: u32,
    pflags: PredFlags,
};

pub fn init_tape_base(
    comptime loops: bool,
    gpa: Allocator,
    ops: []const GpuOp,
    is_action: bool,
    entry: u32,
) Error!BaseTape {
    assert(ops.len > 0);
    assert(entry <= ops.len);
    const in_h = try gpa.alloc(i32, ops.len + 1);
    errdefer gpa.free(in_h);
    const pc_pos = try gpa.alloc(u32, ops.len + 1);
    errdefer gpa.free(pc_pos);
    const is_tgt = try mark_jump_targets(loops, gpa, ops);
    return .{
        .in_h = in_h,
        .pc_pos = pc_pos,
        .is_target = is_tgt,
        .first_write_pc = if (is_action) compute_first_write_pc(loops, ops, entry) else 0,
        .pflags = if (is_action) PredFlags{} else scan_pred_flags(loops, ops),
    };
}

pub fn deinit_tape_base(gpa: Allocator, t: anytype) void {
    assert(t.in_h.len == t.ops.len + 1);
    assert(t.pc_pos.len == t.ops.len + 1);
    gpa.free(t.in_h);
    gpa.free(t.pc_pos);
    gpa.free(t.is_target);
    t.bail_patches.deinit(gpa);
    t.done_patches.deinit(gpa);
    t.jmp_patches.deinit(gpa);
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
    assert(c.lanes >= 1);
    assert(c.lanes <= 8);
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
    assert(c.lanes >= 1);
    assert(c.lanes <= 8);
    const out = try gpa.alloc(u32, ranges.len);
    errdefer gpa.free(out);
    for (ranges, out) |r, *dst| dst.* = try c.compile_pred(r);
    assert(out.len == ranges.len);
    return out;
}

fn compile_pred_tapes(gpa: Allocator, c: anytype, prog: *const GpuProgram) Error!PredOffs {
    assert(prog.vars.len > 0);
    assert(c.lanes >= 1);
    assert(c.lanes <= 8);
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
    B: type,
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
        .arena = undefined,
    };
}
