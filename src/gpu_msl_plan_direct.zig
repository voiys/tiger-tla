//! Direct-action analysis for the MSL/CUDA emitter: loop discovery, stack-depth
//! and assignment-CFG validation of the op tape.

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const Allocator = std.mem.Allocator;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;

const types = @import("gpu_msl_types.zig");

const DirectActPlan = types.DirectActPlan;
const LoopAnaInfo = types.LoopAnaInfo;
const NeGuardMatch = types.NeGuardMatch;
const max_direct_ops = types.max_direct_ops;
const max_direct_value_ops = types.max_direct_value_ops;

pub fn match_ne_guard5(tape: []const GpuOp, plan: *const DirectActPlan, pc: usize) ?NeGuardMatch {
    assert(pc + 5 <= tape.len);
    assert(tape.len <= max_direct_ops);
    if (plan.labels[pc + 1] or plan.labels[pc + 2] or
        plan.labels[pc + 3] or plan.labels[pc + 4]) return null;
    const rf = switch (tape[pc]) {
        .read_field => |r| r,
        else => return null,
    };
    if (rf.source != .current or rf.field.int_base != null) return null;
    if (rf.field.width == 0 or rf.field.width > 8) return null;
    if (rf.field.max_code != ir.mask64(rf.field.width)) return null;
    const val = switch (tape[pc + 1]) {
        .push => |v| v,
        else => return null,
    };
    if (val > rf.field.max_code) return null;
    if (tape[pc + 2] != .eq or tape[pc + 3] != .bool_not or
        tape[pc + 4] != .guard_bail_if_false) return null;
    return .{ .off = rf.field.offset, .w = rf.field.width, .val = val };
}

fn loop_of_op(op: GpuOp) ir.Loop {
    assert(op == .loop_int or op == .loop_idx or op == .loop_set_bit);
    const l: ir.Loop = switch (op) {
        .loop_int => |x| x,
        .loop_idx => |x| x.loop,
        .loop_set_bit => |x| x.loop,
        else => unreachable,
    };
    assert(l.slot < 16);
    return l;
}

pub fn analyze_direct_loops(
    tape: []const GpuOp,
    entry: u32,
    allow_emit: bool,
    loop_id_at: []u16,
    plan: *DirectActPlan,
) bool {
    assert(entry < tape.len);
    assert(tape.len <= max_direct_value_ops);
    assert(loop_id_at.len == tape.len + 1);
    var lstack: [8]LoopAnaInfo = undefined;
    var lc: u8 = 0;
    var next_id: u16 = 1;
    var pc: usize = entry;
    while (pc < tape.len) : (pc += 1) {
        const cur_id: u16 = if (lc > 0) lstack[lc - 1].id else 0;
        loop_id_at[pc] = cur_id;
        switch (tape[pc]) {
            .loop_int, .loop_idx, .loop_set_bit => {
                if (lc >= 8) return false;
                const l = loop_of_op(tape[pc]);
                if (!allow_emit and l.mode == .emit) return false;
                if (l.end <= pc + 1 or l.end > tape.len) return false;
                if (tape[l.end - 1] != .loop_end) return false;
                plan.uses_loops = true;
                plan.used_locs |= @as(u16, 1) << l.slot;
                lstack[lc] = .{ .end_pc = l.end, .mode = l.mode, .entry_sp = 0, .id = next_id };
                next_id += 1;
                lc += 1;
            },
            .loop_end => {
                if (lc == 0 or pc != lstack[lc - 1].end_pc - 1) return false;
                lc -= 1;
            },
            else => {},
        }
    }
    loop_id_at[tape.len] = 0;
    return lc == 0;
}

pub fn merge_sp(slot: *?u8, sp: u8) bool {
    assert(sp <= 64);
    if (slot.*) |cur| {
        assert(cur <= 64);
        return cur == sp;
    }
    slot.* = sp;
    return true;
}

pub fn op_stack_io(op: GpuOp) ?[2]u8 {
    assert(@backingInt(op) <= @backingInt(GpuOp.bail));
    return switch (op) {
        .push,
        .load_local,
        .read_bit,
        .read_next_bit,
        .read_field,
        .pop_count,
        .pop_rule,
        .test_mask_any,
        .test_mask_all,
        .test_mask_none,
        .seq_len,
        .seq_head,
        .at,
        => .{ 0, 1 },
        .drop,
        .store_local,
        .save_at,
        .seq_append,
        .assign_field,
        .patch_field,
        .patch_bit_set_dyn,
        => .{ 1, 0 },
        .dup => .{ 1, 2 },
        .bool_not,
        .int_neg,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        .set_card,
        .seq_index,
        .fcn_index,
        .lut_lookup,
        => .{ 1, 1 },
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
        => .{ 2, 1 },
        .except_update => .{ 2, 0 },
        .seq_tail,
        .seq_copy,
        .or_bit,
        .clear_bit,
        .patch_bit_set,
        .patch_bit_clear,
        .unchanged,
        .copy_unchanged,
        .mark_assigned,
        .write_zero_mask,
        .bool_pop_grid,
        => .{ 0, 0 },
        .emit_state_mult, .host_eval_scalar, .host_write_place => null,
        else => null,
    };
}

pub fn is_direct_write_op(op: GpuOp) bool {
    assert(@backingInt(op) <= @backingInt(GpuOp.bail));
    return switch (op) {
        .assign_field,
        .patch_field,
        .or_bit,
        .clear_bit,
        .patch_bit_set,
        .patch_bit_clear,
        .patch_bit_set_dyn,
        .except_update,
        .unchanged,
        .copy_unchanged,
        .mark_assigned,
        .write_zero_mask,
        .bool_pop_grid,
        .seq_tail,
        .seq_append,
        .seq_copy,
        => true,
        else => false,
    };
}

pub fn direct_field_mask(prog: *const GpuProgram, f: ir.Field) ?WordVal {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    if (f.width > 64 or f.offset > prog.total_bits or f.width > prog.total_bits - f.offset) {
        return null;
    }
    assert(@as(u32, f.offset) + f.width <= prog.total_bits);
    return gpu_ir.word_set_field(kind, gpu_ir.word_zero, f.offset, f.width, ir.mask64(f.width));
}

/// `acc` OR the field masks of `count` copies of `first` spaced `stride` bits apart (a zero
/// stride means packed back to back). The whole state mask when any copy leaves the word.
pub fn direct_strided_mask(
    prog: *const GpuProgram,
    acc: WordVal,
    first: ir.Field,
    stride: u32,
    count: usize,
) WordVal {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    const step: u32 = if (stride == 0) first.width else stride;
    var mask = acc;
    for (0..count) |i| {
        const off: u64 = @as(u64, first.offset) + @as(u64, @intCast(i)) * step;
        if (off > prog.total_bits or first.width > prog.total_bits - off) return prog.state_mask;
        var f = first;
        f.offset = @intCast(off);
        const fm = direct_field_mask(prog, f) orelse return prog.state_mask;
        mask = gpu_ir.word_or(kind, mask, fm);
    }
    assert(gpu_ir.word_eql(kind, gpu_ir.word_or(kind, mask, acc), mask));
    return mask;
}

pub fn direct_fcn_write_mask(prog: *const GpuProgram, layout: u32) WordVal {
    assert(layout < prog.functions.len);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    const fc = prog.functions[layout];
    return direct_strided_mask(prog, gpu_ir.word_zero, fc.first, fc.stride, fc.count);
}

pub fn direct_seq_write_mask(prog: *const GpuProgram, layout: u32) WordVal {
    assert(layout < prog.sequences.len);
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    const sq = prog.sequences[layout];
    const len_mask = direct_field_mask(prog, sq.len) orelse return prog.state_mask;
    return direct_strided_mask(prog, len_mask, sq.first, sq.stride, sq.capacity);
}

pub fn step_direct_asgn_write(
    prog: *const GpuProgram,
    wm: WordVal,
    patch: bool,
    may: *WordVal,
    must: *WordVal,
) bool {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    const in_mask = gpu_ir.word_eql(kind, gpu_ir.word_and(kind, wm, prog.state_mask), wm);
    const ok = if (patch)
        gpu_ir.word_eql(kind, gpu_ir.word_and(kind, must.*, wm), wm)
    else
        gpu_ir.word_eql(kind, gpu_ir.word_and(kind, may.*, wm), gpu_ir.word_zero);
    may.* = gpu_ir.word_or(kind, may.*, wm);
    must.* = gpu_ir.word_or(kind, must.*, wm);
    assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, may.*, must.*), must.*));
    return in_mask and ok;
}

pub fn step_direct_asgn_op(
    prog: *const GpuProgram,
    op: GpuOp,
    may: *WordVal,
    must: *WordVal,
    must_log: *u64,
) bool {
    const kind = prog.word_kind;
    assert(prog.total_bits < gpu_ir.kind_bits(kind));
    assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, may.*, must.*), must.*));
    switch (op) {
        .read_next_bit => |b| {
            if (b >= prog.total_bits) return false;
            const rm = gpu_ir.word_set_bit(kind, gpu_ir.word_zero, b);
            return gpu_ir.word_eql(kind, gpu_ir.word_and(kind, must.*, rm), rm);
        },
        .read_field => |r| {
            if (r.source != .next) return false;
            const rm = direct_field_mask(prog, r.field) orelse return false;
            if (r.field.width > 0) {
                return gpu_ir.word_eql(kind, gpu_ir.word_and(kind, must.*, rm), rm);
            }
            if (r.field.assignment) |slot| return (must_log.* & (@as(u64, 1) << slot)) != 0;
            return true;
        },
        .assign_field, .patch_field => |f| {
            const wm = direct_field_mask(prog, f) orelse {
                may.* = prog.state_mask;
                return false;
            };
            const fast = step_direct_asgn_write(prog, wm, op == .patch_field, may, must);
            if (f.assignment) |slot| must_log.* |= @as(u64, 1) << slot;
            return fast;
        },
        .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => |b| {
            if (b >= prog.total_bits) {
                may.* = prog.state_mask;
                return false;
            }
            const wm = gpu_ir.word_set_bit(kind, gpu_ir.word_zero, b);
            const patch = op == .patch_bit_set or op == .patch_bit_clear;
            return step_direct_asgn_write(prog, wm, patch, may, must);
        },
        .unchanged => |m| return step_direct_asgn_write(prog, m, false, may, must),
        .copy_unchanged => |c| {
            const fast = step_direct_asgn_write(prog, c.mask, false, may, must);
            must_log.* |= c.logical;
            return fast;
        },
        .write_zero_mask => |m| return step_direct_asgn_write(prog, m, false, may, must),
        .mark_assigned => |slot| {
            must_log.* |= @as(u64, 1) << slot;
            return false;
        },
        .except_update => |l| {
            may.* = gpu_ir.word_or(kind, may.*, direct_fcn_write_mask(prog, l));
            return false;
        },
        .seq_tail, .seq_append, .seq_copy => |w| {
            may.* = gpu_ir.word_or(kind, may.*, direct_seq_write_mask(prog, w.to));
            return false;
        },
        .patch_bit_set_dyn, .bool_pop_grid => {
            may.* = prog.state_mask;
            return false;
        },
        else => return false,
    }
}

pub fn merge_asgn_edge(
    kind: WordKind,
    target: usize,
    may: WordVal,
    must: WordVal,
    log: u64,
    seen: []bool,
    may_arr: []WordVal,
    must_arr: []WordVal,
    log_arr: []u64,
) void {
    assert(target < may_arr.len);
    assert(may_arr.len == must_arr.len);
    assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, may, must), must));
    if (!seen[target]) {
        seen[target] = true;
        may_arr[target] = may;
        must_arr[target] = must;
        log_arr[target] = log;
        return;
    }
    may_arr[target] = gpu_ir.word_or(kind, may_arr[target], may);
    must_arr[target] = gpu_ir.word_and(kind, must_arr[target], must);
    log_arr[target] &= log;
}

pub fn analyze_direct_asgn_cfg(
    gpa: Allocator,
    prog: *const GpuProgram,
    tape: []const GpuOp,
    entry: u32,
    plan: *DirectActPlan,
) Allocator.Error!void {
    const kind = prog.word_kind;
    assert(plan.uses_jumps);
    assert(!plan.uses_loops);
    assert(entry < tape.len);
    assert(tape.len <= max_direct_ops);
    const may_arr = try gpa.alloc(WordVal, tape.len + 1);
    defer gpa.free(may_arr);
    const must_arr = try gpa.alloc(WordVal, tape.len + 1);
    defer gpa.free(must_arr);
    const seen = try gpa.alloc(bool, tape.len + 1);
    defer gpa.free(seen);
    @memset(seen, false);
    const log_arr = try gpa.alloc(u64, tape.len + 1);
    defer gpa.free(log_arr);
    @memset(log_arr, 0);
    seen[entry] = true;
    may_arr[entry] = gpu_ir.word_zero;
    must_arr[entry] = gpu_ir.word_zero;
    var pc: usize = entry;
    while (pc < tape.len) : (pc += 1) {
        if (!seen[pc]) continue;
        var may = may_arr[pc];
        var must = must_arr[pc];
        var log = log_arr[pc];
        plan.fast_chk[pc] = step_direct_asgn_op(prog, tape[pc], &may, &must, &log);
        switch (tape[pc]) {
            .jump => |t| merge_asgn_edge(
                kind,
                t,
                may,
                must,
                log,
                seen,
                may_arr,
                must_arr,
                log_arr,
            ),
            .jump_if_false, .jump_if_true => |t| {
                merge_asgn_edge(kind, t, may, must, log, seen, may_arr, must_arr, log_arr);
                merge_asgn_edge(kind, pc + 1, may, must, log, seen, may_arr, must_arr, log_arr);
            },
            .emit_state, .emit_state_mult, .bail => {},
            else => merge_asgn_edge(
                kind,
                pc + 1,
                may,
                must,
                log,
                seen,
                may_arr,
                must_arr,
                log_arr,
            ),
        }
    }
}

pub fn analyze_direct_asgn_linear(
    prog: *const GpuProgram,
    tape: []const GpuOp,
    entry: u32,
    plan: *DirectActPlan,
) void {
    assert(!plan.uses_jumps);
    assert(entry < tape.len);
    assert(tape.len <= max_direct_ops);
    var may = gpu_ir.word_zero;
    var must = gpu_ir.word_zero;
    var log: u64 = 0;
    var saved_may: [8]WordVal = undefined;
    var saved_must: [8]WordVal = undefined;
    var saved_log: [8]u64 = undefined;
    var lc: u8 = 0;
    var pc: usize = entry;
    while (pc < tape.len) : (pc += 1) {
        if (plan.sp_at[pc] == null) continue;
        switch (tape[pc]) {
            .loop_int, .loop_idx, .loop_set_bit => {
                assert(lc < 8);
                saved_may[lc] = may;
                saved_must[lc] = must;
                saved_log[lc] = log;
                lc += 1;
            },
            .loop_end => {
                assert(lc > 0);
                lc -= 1;
                may = saved_may[lc];
                must = saved_must[lc];
                log = saved_log[lc];
            },
            else => plan.fast_chk[pc] = step_direct_asgn_op(prog, tape[pc], &may, &must, &log),
        }
    }
}

fn alloc_plan(gpa: Allocator, n: usize, need_fast_chk: bool) Allocator.Error!DirectActPlan {
    assert(n > 0);
    assert(n <= max_direct_value_ops);
    const labels = try gpa.alloc(bool, n + 1);
    errdefer gpa.free(labels);
    @memset(labels, false);
    const sp_at = try gpa.alloc(?u8, n + 1);
    errdefer gpa.free(sp_at);
    @memset(sp_at, null);
    const fast_chk: []bool = if (need_fast_chk) blk: {
        const fc = try gpa.alloc(bool, n);
        @memset(fc, false);
        break :blk fc;
    } else &.{};
    return .{ .labels = labels, .sp_at = sp_at, .fast_chk = fast_chk };
}

pub fn analyze_direct_action(
    gpa: Allocator,
    prog: *const GpuProgram,
    act: gpu_ir.GpuAction,
) Allocator.Error!?DirectActPlan {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(act.ops.start + act.ops.len <= prog.ops.len);
    if (act.pop_grid != null or act.entry >= act.ops.len or act.ops.len > max_direct_ops) {
        return null;
    }
    const tape = prog.ops[act.ops.start..][0..act.ops.len];
    var plan = try alloc_plan(gpa, tape.len, true);
    errdefer plan.deinit(gpa);
    const loop_id_at = try gpa.alloc(u16, tape.len + 1);
    defer gpa.free(loop_id_at);
    @memset(loop_id_at, 0);
    if (!analyze_direct_loops(tape, act.entry, true, loop_id_at, &plan) or
        !analyze_direct_stack(prog, tape, act.entry, true, loop_id_at, &plan) or
        (plan.uses_jumps and plan.uses_loops))
    {
        plan.deinit(gpa);
        return null;
    }
    if (plan.uses_jumps) {
        try analyze_direct_asgn_cfg(gpa, prog, tape, act.entry, &plan);
    } else {
        analyze_direct_asgn_linear(prog, tape, act.entry, &plan);
    }
    return plan;
}

pub fn analyze_direct_value(
    gpa: Allocator,
    prog: *const GpuProgram,
    range: ir.Range,
    has_nxt: bool,
) Allocator.Error!?DirectActPlan {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(range.start + range.len <= prog.ops.len);
    if (range.len == 0 or range.len > max_direct_value_ops) return null;
    const tape = prog.ops[range.start..][0..range.len];
    var plan = try alloc_plan(gpa, tape.len, false);
    errdefer plan.deinit(gpa);
    plan.has_nxt = has_nxt;
    const loop_id_at = try gpa.alloc(u16, tape.len + 1);
    defer gpa.free(loop_id_at);
    @memset(loop_id_at, 0);
    if (!analyze_direct_loops(tape, 0, false, loop_id_at, &plan) or
        !analyze_direct_stack(prog, tape, 0, false, loop_id_at, &plan))
    {
        plan.deinit(gpa);
        return null;
    }
    if (plan.sp_at[tape.len]) |end_sp| {
        if (end_sp != 1) {
            plan.deinit(gpa);
            return null;
        }
    }
    return plan;
}

pub fn step_direct_stack_op(
    prog: *const GpuProgram,
    tape: []const GpuOp,
    pc: usize,
    sp: u8,
    is_action: bool,
    lstack: *[8]LoopAnaInfo,
    lc: *u8,
    loop_id_at: []const u16,
    plan: *DirectActPlan,
) bool {
    assert(pc < tape.len);
    assert(tape.len <= max_direct_value_ops);
    assert(lc.* <= 8);
    const floor: u8 = if (lc.* > 0) lstack[lc.* - 1].entry_sp else 0;
    const can_emit = is_action and (lc.* == 0 or lstack[lc.* - 1].mode == .emit);
    switch (tape[pc]) {
        .jump => |t| {
            if (t <= pc or t > tape.len or loop_id_at[t] != loop_id_at[pc]) return false;
            plan.uses_jumps = true;
            plan.labels[t] = true;
            return merge_sp(&plan.sp_at[t], sp);
        },
        .jump_if_false, .jump_if_true => |t| {
            if (sp < floor + 1 or t <= pc or t > tape.len) return false;
            if (loop_id_at[t] != loop_id_at[pc]) return false;
            plan.uses_jumps = true;
            plan.labels[t] = true;
            return merge_sp(&plan.sp_at[t], sp - 1) and merge_sp(&plan.sp_at[pc + 1], sp - 1);
        },
        .guard_bail_if_false => return is_action and sp >= floor + 1 and can_emit and
            merge_sp(&plan.sp_at[pc + 1], sp - 1),
        .loop_int, .loop_idx, .loop_set_bit => {
            const pops: u8 = if (tape[pc] == .loop_int) 2 else @intFromBool(
                tape[pc] == .loop_set_bit,
            );
            const l = loop_of_op(tape[pc]);
            if (sp < floor + pops or (l.mode == .emit and !can_emit)) return false;
            lstack[lc.*] = .{ .end_pc = l.end, .mode = l.mode, .entry_sp = sp - pops, .id = 0 };
            lc.* += 1;
            return merge_sp(&plan.sp_at[pc + 1], sp - pops);
        },
        .loop_end => {
            lc.* -= 1;
            const top = lstack[lc.*];
            const want: u8 = if (top.mode == .emit) top.entry_sp else top.entry_sp + 1;
            if (sp != want) return false;
            plan.max_sp = @max(plan.max_sp, want);
            return merge_sp(&plan.sp_at[pc + 1], want);
        },
        .emit_state => return is_action and (lc.* == 0 or
            (can_emit and merge_sp(&plan.sp_at[pc + 1], sp))),
        .emit_state_mult => return is_action and sp >= floor + 1 and
            (lc.* == 0 or (can_emit and merge_sp(&plan.sp_at[pc + 1], sp - 1))),
        .bail => return true,
        else => {
            if (!is_action and (tape[pc] == .at or tape[pc] == .save_at)) return false;
            if (!can_emit and is_direct_write_op(tape[pc])) return false;
            const io = op_stack_io(tape[pc]) orelse return false;
            if (!validate_direct_op_refs(prog, tape[pc], plan) or sp < floor + io[0]) return false;
            const nsp = sp - io[0] + io[1];
            if (nsp > 64) return false;
            plan.max_sp = @max(plan.max_sp, nsp);
            return merge_sp(&plan.sp_at[pc + 1], nsp);
        },
    }
}

pub fn analyze_direct_stack(
    prog: *const GpuProgram,
    tape: []const GpuOp,
    entry: u32,
    is_action: bool,
    loop_id_at: []const u16,
    plan: *DirectActPlan,
) bool {
    assert(entry < tape.len);
    assert(tape.len <= max_direct_value_ops);
    assert(plan.sp_at[entry] == null);
    var lstack: [8]LoopAnaInfo = undefined;
    var lc: u8 = 0;
    plan.sp_at[entry] = 0;
    var pc: usize = entry;
    while (pc < tape.len) : (pc += 1) {
        const sp = plan.sp_at[pc] orelse {
            switch (tape[pc]) {
                .loop_int, .loop_idx, .loop_set_bit, .loop_end => return false,
                else => continue,
            }
        };
        if (!step_direct_stack_op(
            prog,
            tape,
            pc,
            sp,
            is_action,
            &lstack,
            &lc,
            loop_id_at,
            plan,
        )) return false;
    }
    return lc == 0;
}

pub fn validate_direct_op_refs(prog: *const GpuProgram, op: GpuOp, plan: *DirectActPlan) bool {
    assert(prog.total_bits < gpu_ir.kind_bits(prog.word_kind));
    assert(plan.max_sp <= 64);
    switch (op) {
        .load_local, .store_local => |slot| plan.used_locs |= @as(u16, 1) << slot,
        .at, .save_at => plan.uses_at = true,
        .seq_len, .seq_head, .seq_index => |r| if (r.layout >= prog.sequences.len) return false,
        .seq_tail, .seq_append, .seq_copy => |w| {
            if (w.from.layout >= prog.sequences.len or w.to >= prog.sequences.len) return false;
        },
        .fcn_index => |r| if (r.layout >= prog.functions.len) return false,
        .except_update => |l| if (l >= prog.functions.len) return false,
        else => {},
    }
    return true;
}
