//! GPU-IR tape pre-lowering optimizer (T1698) and CFG predecessor counting.
//! Rewrites a mutable copy of a tape slice in place (no index compaction) so action ranges,
//! `entry`, and loop boundaries stay valid while folding constant branches, threading bool
//! merges, dropping dead per-set-bit blocks, and coalescing adjacent `unchanged` masks.

const std = @import("std");
const assert = std.debug.assert;
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const static_oa = @import("gpu_jit_static_oa.zig");

const Allocator = std.mem.Allocator;
const Error = common.Error;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;

/// Optimizes a tape slice into a freshly allocated mutable copy of equal length.
/// Caller owns the returned slice.
pub fn optimize_tape(
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
    raw_ops: []const GpuOp,
    entry: u32,
    is_action: bool,
) Error![]GpuOp {
    assert(raw_ops.len > 0);
    assert(entry <= raw_ops.len);
    const ops = try gpa.dupe(GpuOp, raw_ops);
    errdefer gpa.free(ops);
    if (entry >= ops.len) return ops;

    const n = ops.len;
    const loop_id = try gpa.alloc(i32, n + 1);
    defer gpa.free(loop_id);
    mark_loop_ids(ops, loop_id);

    const reach = try gpa.alloc(bool, n + 1);
    defer gpa.free(reach);
    const pred_cnt = try gpa.alloc(u32, n + 1);
    defer gpa.free(pred_cnt);

    for (0..8) |_| {
        compute_reach_and_preds(ops, entry, loop_id, reach, pred_cnt);
        var changed = compress_jumps(ops, entry, loop_id, reach);
        if (fold_const_and_dead_branches(ops, entry, prog.total_bits, loop_id, reach)) {
            changed = true;
        }
        if (pull_branch_and_not(ops, entry, loop_id, reach, pred_cnt)) changed = true;
        if (is_action and coalesce_unchanged(ops, entry, prog, loop_id, reach, pred_cnt)) {
            changed = true;
        }
        if (!changed) break;
    }

    compute_reach_and_preds(ops, entry, loop_id, reach, pred_cnt);
    for (entry..n) |i| {
        if (reach[i]) continue;
        switch (ops[i]) {
            .jump, .jump_if_false, .jump_if_true => ops[i] = .bail,
            else => {},
        }
    }
    return ops;
}

/// Computes live incoming CFG edge counts for every PC (`0..ops.len`) using `in_h`.
pub fn compute_live_preds(
    comptime has_loops: bool,
    gpa: Allocator,
    ops: []const GpuOp,
    in_h: []const i32,
    entry: u32,
) Error![]u32 {
    assert(ops.len > 0);
    assert(in_h.len == ops.len + 1);
    const cnt = try gpa.alloc(u32, ops.len + 1);
    @memset(cnt, 0);
    if (entry <= ops.len) cnt[entry] += 1;
    for (ops[entry..], entry..) |op, i| {
        if (in_h[i] < 0) continue;
        switch (op) {
            .jump => |tgt| if (tgt > i and tgt <= ops.len) {
                cnt[tgt] += 1;
            },
            .jump_if_false, .jump_if_true => |tgt| {
                if (tgt > i and tgt <= ops.len) cnt[tgt] += 1;
                cnt[i + 1] += 1;
            },
            .bail => {},
            .loop_int, .loop_idx, .loop_set_bit => {
                if (comptime has_loops) {
                    const end = common.jump_target_of(true, op) orelse 0;
                    if (end > i + 1 and end <= ops.len and ops[end - 1] == .loop_end) {
                        cnt[i + 1] += 1;
                        cnt[end] += 1;
                    }
                }
            },
            else => cnt[i + 1] += 1,
        }
    }
    return cnt;
}

fn mark_loop_ids(ops: []const GpuOp, loop_id: []i32) void {
    assert(loop_id.len == ops.len + 1);
    @memset(loop_id, -1);
    var ends: [common.max_loops]u32 = undefined;
    var ids: [common.max_loops]i32 = undefined;
    var depth: usize = 0;
    var next_id: i32 = 0;
    for (ops, 0..) |op, i| {
        const pc: u32 = @intCast(i);
        while (depth > 0 and pc >= ends[depth - 1]) depth -= 1;
        loop_id[i] = if (depth > 0) ids[depth - 1] else -1;
        const info = common.loop_info(op, pc) orelse continue;
        const parent_end: u32 = if (depth > 0) ends[depth - 1] else @intCast(ops.len + 1);
        const valid = info.end > pc + 1 and info.end <= ops.len and
            ops[info.end - 1] == .loop_end and depth < common.max_loops and info.end < parent_end;
        if (!valid) continue;
        ends[depth] = info.end;
        ids[depth] = next_id;
        next_id += 1;
        depth += 1;
    }
    loop_id[ops.len] = -1;
}

fn compute_reach_and_preds(
    ops: []const GpuOp,
    entry: u32,
    loop_id: []const i32,
    reach: []bool,
    pred_cnt: []u32,
) void {
    assert(reach.len == ops.len + 1);
    assert(pred_cnt.len == ops.len + 1);
    @memset(reach, false);
    @memset(pred_cnt, 0);
    reach[entry] = true;
    pred_cnt[entry] = 1;
    for (ops[entry..], entry..) |op, i| {
        if (!reach[i]) continue;
        switch (op) {
            .jump => |tgt| if (valid_fwd(ops, loop_id, i, tgt)) {
                reach[tgt] = true;
                pred_cnt[tgt] += 1;
            },
            .jump_if_false, .jump_if_true => |tgt| {
                if (valid_fwd(ops, loop_id, i, tgt)) {
                    reach[tgt] = true;
                    pred_cnt[tgt] += 1;
                }
                reach[i + 1] = true;
                pred_cnt[i + 1] += 1;
            },
            .bail => {},
            .loop_int, .loop_idx, .loop_set_bit => {
                const info = common.loop_info(op, @intCast(i)) orelse continue;
                if (info.end > i + 1 and info.end <= ops.len and ops[info.end - 1] == .loop_end) {
                    reach[i + 1] = true;
                    pred_cnt[i + 1] += 1;
                    reach[info.end] = true;
                    pred_cnt[info.end] += 1;
                }
            },
            else => {
                reach[i + 1] = true;
                pred_cnt[i + 1] += 1;
            },
        }
    }
}

fn valid_fwd(ops: []const GpuOp, loop_id: []const i32, from: usize, tgt: u32) bool {
    assert(from < ops.len);
    assert(loop_id.len == ops.len + 1);
    return tgt > from and tgt <= ops.len and loop_id[tgt] == loop_id[from];
}

fn follow_jumps(ops: []const GpuOp, loop_id: []const i32, base_lid: i32, start: u32) u32 {
    assert(start <= ops.len);
    assert(loop_id.len == ops.len + 1);
    var cur = start;
    for (0..64) |_| {
        if (cur >= ops.len) break;
        if (loop_id[cur] != base_lid) break;
        if (ops[cur] != .jump) break;
        const nxt = ops[cur].jump;
        if (nxt <= cur or nxt > ops.len or loop_id[nxt] != base_lid) break;
        cur = nxt;
    }
    return cur;
}

fn compress_jumps(
    ops: []GpuOp,
    entry: u32,
    loop_id: []const i32,
    reach: []const bool,
) bool {
    assert(reach.len == ops.len + 1);
    assert(loop_id.len == ops.len + 1);
    var changed = false;
    for (entry..ops.len) |i| {
        if (!reach[i]) continue;
        const lid = loop_id[i];
        switch (ops[i]) {
            .jump => |tgt| if (valid_fwd(ops, loop_id, i, tgt)) {
                const fin = follow_jumps(ops, loop_id, lid, tgt);
                if (fin != tgt) {
                    ops[i] = .{ .jump = fin };
                    changed = true;
                }
            },
            .jump_if_false => |tgt| if (valid_fwd(ops, loop_id, i, tgt)) {
                const fin = follow_jumps(ops, loop_id, lid, tgt);
                if (fin != tgt) {
                    ops[i] = .{ .jump_if_false = fin };
                    changed = true;
                }
            },
            .jump_if_true => |tgt| if (valid_fwd(ops, loop_id, i, tgt)) {
                const fin = follow_jumps(ops, loop_id, lid, tgt);
                if (fin != tgt) {
                    ops[i] = .{ .jump_if_true = fin };
                    changed = true;
                }
            },
            else => {},
        }
    }
    return changed;
}

fn is_safe_bool_src(op: GpuOp, total_bits: u32) bool {
    assert(total_bits <= 512);
    return switch (op) {
        .read_bit => |b| b < total_bits,
        .test_mask_any, .test_mask_all, .test_mask_none => true,
        else => false,
    };
}

fn is_bool_result_op(op: GpuOp) bool {
    assert(@backingInt(op) < 128);
    return switch (op) {
        .eq,
        .int_cmp,
        .bool_not,
        .read_bit,
        .read_next_bit,
        .int_in_range,
        .int_in_bit_mask,
        .int_in_slice,
        .set_subseteq,
        .set_bit_test,
        .test_mask_any,
        .test_mask_all,
        .test_mask_none,
        => true,
        else => false,
    };
}

fn fold_const_bool_push(
    ops: []GpuOp,
    loop_id: []const i32,
    pc: usize,
    c: u64,
) bool {
    assert(pc < ops.len);
    assert(loop_id.len == ops.len + 1);
    if (c > 1 or pc + 1 >= ops.len) return false;
    const lid = loop_id[pc];
    if (loop_id[pc + 1] != lid) return false;
    var val: u1 = @intCast(c);
    var cur: u32 = follow_jumps(ops, loop_id, lid, @intCast(pc + 1));
    for (0..8) |_| {
        if (cur >= ops.len or loop_id[cur] != lid) return false;
        if (ops[cur] != .bool_not) break;
        if (cur + 1 >= ops.len or loop_id[cur + 1] != lid) return false;
        val ^= 1;
        cur = follow_jumps(ops, loop_id, lid, cur + 1);
    }
    if (cur >= ops.len or loop_id[cur] != lid) return false;
    switch (ops[cur]) {
        .jump_if_false => |t| {
            if (!valid_fwd(ops, loop_id, cur, t)) return false;
            const dest: u32 = if (val == 0) t else cur + 1;
            if (loop_id[dest] != lid) return false;
            ops[pc] = .{ .jump = dest };
            return true;
        },
        .jump_if_true => |t| {
            if (!valid_fwd(ops, loop_id, cur, t)) return false;
            const dest: u32 = if (val == 1) t else cur + 1;
            if (loop_id[dest] != lid) return false;
            ops[pc] = .{ .jump = dest };
            return true;
        },
        .guard_bail_if_false => {
            if (val == 1 and cur + 1 <= ops.len and loop_id[cur + 1] == lid) {
                ops[pc] = .{ .jump = cur + 1 };
                return true;
            }
            return false;
        },
        else => return false,
    }
}

fn fold_dead_bit_branch(
    ops: []GpuOp,
    loop_id: []const i32,
    pc: usize,
    total_bits: u32,
) bool {
    assert(pc < ops.len);
    assert(loop_id.len == ops.len + 1);
    if (!is_safe_bool_src(ops[pc], total_bits)) return false;
    const lid = loop_id[pc];
    var br_pc: usize = pc + 1;
    if (br_pc >= ops.len or loop_id[br_pc] != lid) return false;
    if (ops[br_pc] == .bool_not) {
        br_pc += 1;
        if (br_pc >= ops.len or loop_id[br_pc] != lid) return false;
    }
    const tgt: u32 = switch (ops[br_pc]) {
        .jump_if_false, .jump_if_true => |t| t,
        else => return false,
    };
    if (!valid_fwd(ops, loop_id, br_pc, tgt)) return false;
    const ft = follow_jumps(ops, loop_id, lid, @intCast(br_pc + 1));
    if (ft != tgt) return false;
    ops[pc] = .{ .jump = tgt };
    return true;
}

fn fold_const_and_dead_branches(
    ops: []GpuOp,
    entry: u32,
    total_bits: u32,
    loop_id: []const i32,
    reach: []const bool,
) bool {
    assert(reach.len == ops.len + 1);
    assert(loop_id.len == ops.len + 1);
    var changed = false;
    for (entry..ops.len) |i| {
        if (!reach[i]) continue;
        if (ops[i] == .push) {
            if (fold_const_bool_push(ops, loop_id, i, ops[i].push)) changed = true;
        } else if (fold_dead_bit_branch(ops, loop_id, i, total_bits)) {
            changed = true;
        }
    }
    return changed;
}

fn pull_branch_and_not(
    ops: []GpuOp,
    entry: u32,
    loop_id: []const i32,
    reach: []const bool,
    pred_cnt: []const u32,
) bool {
    assert(reach.len == ops.len + 1);
    assert(pred_cnt.len == ops.len + 1);
    var changed = false;
    for (entry..ops.len) |i| {
        if (!reach[i]) continue;
        const lid = loop_id[i];
        // Pull `jump m` -> `jif/jit t` forward when `i + 1` unconditionally jumps to `m + 1`.
        if (ops[i] == .jump) {
            const m = ops[i].jump;
            if (m > i + 1 and m < ops.len and loop_id[m] == lid and loop_id[i + 1] == lid) {
                const is_cond = ops[m] == .jump_if_false or ops[m] == .jump_if_true;
                if (is_cond and ops[i + 1] == .jump and ops[i + 1].jump == m + 1) {
                    const t = if (ops[m] == .jump_if_false)
                        ops[m].jump_if_false
                    else
                        ops[m].jump_if_true;
                    if (valid_fwd(ops, loop_id, m, t)) {
                        ops[i] = ops[m];
                        changed = true;
                        continue;
                    }
                }
            }
        }
        // Collapse `bool_producer; bool_not; jif/jit t` when interior ops have single pred.
        if (i + 2 < ops.len and is_bool_result_op(ops[i]) and ops[i + 1] == .bool_not and
            pred_cnt[i + 1] == 1 and pred_cnt[i + 2] == 1 and
            loop_id[i + 1] == lid and loop_id[i + 2] == lid)
        {
            switch (ops[i + 2]) {
                .jump_if_false => |t| if (valid_fwd(ops, loop_id, i + 2, t)) {
                    ops[i + 1] = .{ .jump_if_true = t };
                    ops[i + 2] = .{ .jump = @intCast(i + 3) };
                    changed = true;
                },
                .jump_if_true => |t| if (valid_fwd(ops, loop_id, i + 2, t)) {
                    ops[i + 1] = .{ .jump_if_false = t };
                    ops[i + 2] = .{ .jump = @intCast(i + 3) };
                    changed = true;
                },
                else => {},
            }
        }
    }
    return changed;
}

fn step_single_pred_jump(
    ops: []const GpuOp,
    pred_cnt: []const u32,
    loop_id: []const i32,
    lid: i32,
    start: usize,
) ?usize {
    assert(pred_cnt.len == ops.len + 1);
    assert(loop_id.len == ops.len + 1);
    var p = start;
    for (0..16) |_| {
        if (p >= ops.len or pred_cnt[p] != 1 or loop_id[p] != lid) return null;
        if (ops[p] != .jump) return p;
        const nxt = ops[p].jump;
        if (nxt <= p or nxt >= ops.len) return null;
        p = nxt;
    }
    return null;
}

fn coalesce_unchanged(
    ops: []GpuOp,
    entry: u32,
    prog: *const gpu_ir.GpuProgram,
    loop_id: []const i32,
    reach: []const bool,
    pred_cnt: []const u32,
) bool {
    assert(reach.len == ops.len + 1);
    assert(pred_cnt.len == ops.len + 1);
    const lanes = gpu_ir.kind_lanes(prog.word_kind);
    const sm = prog.state_mask;
    var changed = false;
    for (entry..ops.len) |i| {
        if (!reach[i]) continue;
        const lid = loop_id[i];
        switch (ops[i]) {
            .unchanged, .copy_unchanged => {
                var m0: WordVal = if (ops[i] == .unchanged)
                    ops[i].unchanged
                else
                    ops[i].copy_unchanged.mask;
                var lg0: u64 = if (ops[i] == .copy_unchanged)
                    ops[i].copy_unchanged.logical
                else
                    0;
                if (!static_oa.mask_within(lanes, m0, sm)) continue;
                const nxt = step_single_pred_jump(ops, pred_cnt, loop_id, lid, i + 1) orelse
                    continue;
                switch (ops[nxt]) {
                    .unchanged => |m1| {
                        if (!static_oa.mask_within(lanes, m1, sm) or
                            !static_oa.masks_disjoint(lanes, m0, m1)) continue;
                        m0 = static_oa.masks_or(lanes, m0, m1);
                    },
                    .copy_unchanged => |cu1| {
                        if (!static_oa.mask_within(lanes, cu1.mask, sm) or
                            !static_oa.masks_disjoint(lanes, m0, cu1.mask)) continue;
                        m0 = static_oa.masks_or(lanes, m0, cu1.mask);
                        lg0 |= cu1.logical;
                    },
                    .mark_assigned => |a| lg0 |= @as(u64, 1) << a,
                    else => continue,
                }
                ops[i] = if (lg0 != 0)
                    .{ .copy_unchanged = .{ .mask = m0, .logical = lg0 } }
                else
                    .{ .unchanged = m0 };
                ops[nxt] = .{ .jump = @intCast(nxt + 1) };
                changed = true;
            },
            .write_zero_mask => |m0| {
                if (!static_oa.mask_within(lanes, m0, sm)) continue;
                const nxt = step_single_pred_jump(ops, pred_cnt, loop_id, lid, i + 1) orelse
                    continue;
                if (ops[nxt] != .write_zero_mask) continue;
                const m1 = ops[nxt].write_zero_mask;
                if (!static_oa.mask_within(lanes, m1, sm) or
                    !static_oa.masks_disjoint(lanes, m0, m1)) continue;
                ops[i] = .{ .write_zero_mask = static_oa.masks_or(lanes, m0, m1) };
                ops[nxt] = .{ .jump = @intCast(nxt + 1) };
                changed = true;
            },
            else => {},
        }
    }
    return changed;
}

test "gpu_jit_tape_opt: const-branch fold, bool merge threading, non-bool bail guard" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};

    // 1. Slush-style dead per-set-bit block: `read_bit 0; jif 6; push 0; jif 6; push 1; set_union`
    const dead_bit_ops = [_]GpuOp{
        .{ .push = 0 },
        .{ .read_bit = 0 },
        .{ .jump_if_false = 7 },
        .{ .push = 0 },
        .{ .jump_if_false = 7 },
        .{ .push = 1 },
        .set_union,
        .{ .push = 0 },
        .eq,
    };
    const prog1 = common.test_prog(
        "DeadBit",
        .w64,
        8,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &dead_bit_ops,
    );
    const opt1 = try optimize_tape(gpa, &prog1, &dead_bit_ops, 0, false);
    defer gpa.free(opt1);
    // Entire dead per-set-bit block collapses to `jump 7` at pc 1; ops 2..6 become dead!
    try testing.expectEqual(GpuOp{ .jump = 7 }, opt1[1]);
    try testing.expectEqual(GpuOp.bail, opt1[2]);
    try testing.expectEqual(GpuOp.bail, opt1[4]);

    // 2. Non-boolean literal `push 2; jif` MUST NOT fold (must still reach as_bool bail).
    const nonbool_ops = [_]GpuOp{
        .{ .push = 2 },
        .{ .jump_if_false = 3 },
        .{ .push = 1 },
        .{ .push = 0 },
    };
    const prog2 = common.test_prog(
        "NonBool",
        .w64,
        8,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &nonbool_ops,
    );
    const opt2 = try optimize_tape(gpa, &prog2, &nonbool_ops, 0, false);
    defer gpa.free(opt2);
    try testing.expectEqual(GpuOp{ .push = 2 }, opt2[0]);
    try testing.expectEqual(GpuOp{ .jump_if_false = 3 }, opt2[1]);

    // 3. MCBoulanger-style bool merge cascade + NOT inversion:
    //    `read_bit 0; jif 4; push 1; jump 5; push 0; not; jif 8; push 1; push 0`
    const merge_ops = [_]GpuOp{
        .{ .read_bit = 0 },
        .{ .jump_if_false = 4 },
        .{ .push = 1 },
        .{ .jump = 5 },
        .{ .push = 0 },
        .bool_not,
        .{ .jump_if_false = 8 },
        .{ .push = 1 },
        .{ .jump = 9 },
        .{ .push = 0 },
    };
    const prog3 = common.test_prog(
        "BoolMerge",
        .w64,
        8,
        .{ 0xff, 0, 0, 0, 0, 0, 0, 0 },
        &dummy_vars,
        &merge_ops,
    );
    const opt3 = try optimize_tape(gpa, &prog3, &merge_ops, 0, false);
    defer gpa.free(opt3);
    // pc 2 (`push 1; jump 5; not; jif 8`) threads directly to `jump 8` -> `jump 9`!
    // pc 4 (`push 0; not; jif 8`) threads directly to `jump 7`!
    // pc 1 (`jif 4`) compresses directly to `jif 7`!
    try testing.expectEqual(GpuOp{ .jump_if_false = 7 }, opt3[1]);
    try testing.expectEqual(GpuOp{ .jump = 9 }, opt3[2]);
    try testing.expectEqual(GpuOp.bail, opt3[6]);

    // 4. Out-of-bounds `read_bit 99` MUST NOT collapse (can bail!).
    const oob_bit_ops = [_]GpuOp{
        .{ .read_bit = 99 },
        .{ .jump_if_false = 3 },
        .{ .jump = 3 },
        .{ .push = 1 },
    };
    const opt4 = try optimize_tape(gpa, &prog1, &oob_bit_ops, 0, false);
    defer gpa.free(opt4);
    try testing.expectEqual(GpuOp{ .read_bit = 99 }, opt4[0]);

    // 5. Coalesce adjacent disjoint `unchanged` ops into one mask.
    const unch_ops = [_]GpuOp{
        .{ .unchanged = .{ 0x0f, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .unchanged = .{ 0xf0, 0, 0, 0, 0, 0, 0, 0 } },
        .emit_state,
    };
    const opt5 = try optimize_tape(gpa, &prog1, &unch_ops, 0, true);
    defer gpa.free(opt5);
    try testing.expectEqual(GpuOp{ .unchanged = .{ 0xff, 0, 0, 0, 0, 0, 0, 0 } }, opt5[0]);
    try testing.expectEqual(GpuOp{ .jump = 2 }, opt5[1]);
}

test "gpu_jit_tape_opt: native parity on bit-gather pos/neg deltas, dead blocks, non-bool bail" {
    const jit_a64 = @import("gpu_jit_a64.zig");
    if (comptime !jit_a64.supported) return error.SkipZigTest;
    const testing = std.testing;
    const ops_t = @import("gpu_jit_tests_ops.zig");
    const gpa = testing.allocator;

    // 1. Multi-delta branchless bit-gather (positive & negative shifts) + dead per-set-bit block.
    // Gathers: bit 1 -> dst 4 (+3), bit 3 -> dst 6 (+3), bit 5 -> dst 2 (-3), bit 7 -> dead.
    const gather_ops = [_]GpuOp{
        .{ .push = 0 },
        .{ .read_bit = 1 },
        .{ .jump_if_false = 5 },
        .{ .push = 1 << 4 },
        .set_union,
        .{ .read_bit = 3 },
        .{ .jump_if_false = 9 },
        .{ .push = 1 << 6 },
        .set_union,
        .{ .read_bit = 5 },
        .{ .jump_if_false = 13 },
        .{ .push = 1 << 2 },
        .set_union,
        .{ .read_bit = 7 },
        .{ .jump_if_false = 19 },
        .{ .push = 0 },
        .{ .jump_if_false = 19 },
        .{ .push = 1 << 0 },
        .set_union,
        .{ .push = (1 << 4) | (1 << 2) },
        .eq,
    };
    for (0..16) |m| {
        const s: u64 = (@as(u64, m & 1) << 1) |
            (@as(u64, (m >> 1) & 1) << 3) |
            (@as(u64, (m >> 2) & 1) << 5) |
            (@as(u64, (m >> 3) & 1) << 7);
        const want: u32 = if (((s >> 1) & 1) == 1 and ((s >> 3) & 1) == 0 and ((s >> 5) & 1) == 1)
            1
        else
            0;
        const cur: WordVal = .{ s, 0, 0, 0, 0, 0, 0, 0 };
        const r = try ops_t.test_run_pred_ops(gpa, &gather_ops, &.{}, cur, null);
        try testing.expectEqual(@as(c_int, 0), r.status);
        try testing.expectEqual(want, r.ok);
    }

    // 2. Non-boolean `push 2; jump_if_false` MUST bail at runtime (never folded!).
    const bad_ops = [_]GpuOp{
        .{ .push = 2 },
        .{ .jump_if_false = 4 },
        .{ .push = 1 },
        .{ .jump = 5 },
        .{ .push = 0 },
    };
    const br = try ops_t.test_run_pred_ops(gpa, &bad_ops, &.{}, gpu_ir.word_zero, null);
    try testing.expect(br.status != 0);
}
