//! Native AArch64 GPU JIT execution tests: arithmetic, NEON popcount, multi-lane, fast preds.

const std = @import("std");
const assert = std.debug.assert;
const aot = @import("aot.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");
const jit = @import("gpu_jit_a64.zig");
const jrt = @import("gpu_jit_rt.zig");

const Allocator = std.mem.Allocator;
const GpuProgram = gpu_ir.GpuProgram;
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const ExecCtx = jrt.ExecCtx;
const supported = jit.supported;
const compile = jit.compile;
const deinit_prog = jit.deinit_prog;

const gpu_sim = @import("gpu_sim.zig");

const test_dummy_vars = [_]gpu_ir.VarInfo{.{ .name = "x", .offset = 0, .width = 8 }};

pub fn test_base_prog(kind: gpu_ir.WordKind, total_bits: u32, smask: WordVal) GpuProgram {
    assert(total_bits < gpu_ir.kind_bits(kind));
    assert(total_bits > 0);
    return common.test_prog("JitA64Test", kind, total_bits, smask, &test_dummy_vars, &.{});
}

pub const PredEvalRes = struct { status: c_int, ok: u32 };

pub fn test_eval_pred(
    gpa: Allocator,
    prog_in: *const GpuProgram,
    cur: *const WordVal,
    nx: ?*const WordVal,
) !PredEvalRes {
    assert(supported);
    assert(prog_in.invariants.len == 1);
    var jp = try compile(gpa, prog_in);
    defer deinit_prog(&jp, gpa);
    var dummy_tab: [16]u64 = @splat(0);
    var reserved: u64 = 0;
    var stop: u32 = 0;
    var cursor: u64 = 0;
    var sh: aot.Shared = .{
        .tab = &dummy_tab,
        .tab_mask = 15,
        .grow_at = 8,
        .reserved = &reserved,
        .stop = &stop,
        .front = cur,
        .front_len = 1,
        .cursor = &cursor,
        .chunk = 1,
        .jit_ctx = &jp,
        .single_worker = 1,
    };
    var w: aot.Worker = std.mem.zeroes(aot.Worker);
    w.sh = &sh;
    var ctx: ExecCtx = .{ .sh = &sh, .w = &w, .jp = &jp, .cur = cur, .single_worker = 1 };
    var ok: u32 = 99;
    const nx_ptr: ?[*]const u64 = if (nx) |p| p else null;
    const rc = jp.inv_fns[0](&ctx, cur, nx_ptr, &ok);
    return .{ .status = rc, .ok = ok };
}

pub fn test_run_pred_ops(
    gpa: Allocator,
    ops: []const GpuOp,
    vals: []const u64,
    cur: WordVal,
    nx: ?WordVal,
) !PredEvalRes {
    assert(ops.len > 0);
    assert(supported);
    const dummy_act = [_]gpu_ir.GpuBitRule{.{
        .guard_mask = gpu_ir.word_zero,
        .guard_val = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        .write_keep = gpu_ir.word_zero,
        .write_set = gpu_ir.word_zero,
        .check_inv_mask = 0,
        .action_id = 0,
    }};
    const invs = [_]gpu_ir.GpuInvariant{.{
        .name = "P",
        .ops = .{ .start = 0, .len = @intCast(ops.len) },
    }};
    var prog = test_base_prog(.w64, 63, .{ ir.mask64(63), 0, 0, 0, 0, 0, 0, 0 });
    prog.ops = ops;
    prog.values = vals;
    prog.bit_rules = &dummy_act;
    prog.invariants = &invs;
    return test_eval_pred(gpa, &prog, &cur, if (nx) |*n| n else null);
}

pub const JitRunStats = struct {
    status: c_int = 0,
    viol_kind: u32 = 0,
    viol_inv: i32 = -1,
    distinct: u64 = 0,
    generated: u64 = 0,
    depth: u32 = 0,
};

pub fn test_bfs_levels(
    gpa: Allocator,
    sh: *aot.Shared,
    w: *aot.Worker,
    out_buf: []u64,
    lanes: usize,
) !JitRunStats {
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(w.out_len <= w.out_cap);
    var cur_front = try gpa.alloc(u64, @max(w.out_len, 1) * lanes);
    defer gpa.free(cur_front);
    var cur_len: u64 = w.out_len;
    if (cur_len > 0) @memcpy(cur_front[0 .. cur_len * lanes], out_buf[0 .. cur_len * lanes]);
    w.out_len = 0;
    var depth: u32 = 0;
    while (cur_len > 0) {
        depth += 1;
        sh.cursor.* = 0;
        sh.front = cur_front.ptr;
        sh.front_len = cur_len;
        w.out_len = 0;
        const wr = jrt.work_entry(sh, w);
        if (wr != aot.status_done) {
            return .{
                .status = wr,
                .viol_kind = w.viol_kind,
                .viol_inv = w.viol_inv,
                .distinct = w.distinct,
                .generated = w.generated,
                .depth = depth,
            };
        }
        cur_len = w.out_len;
        if (cur_len > 0) {
            gpa.free(cur_front);
            cur_front = try gpa.alloc(u64, cur_len * lanes);
            @memcpy(cur_front[0 .. cur_len * lanes], out_buf[0 .. cur_len * lanes]);
        }
    }
    return .{ .status = 0, .distinct = w.distinct, .generated = w.generated, .depth = depth };
}

pub fn test_run_jit_bfs(
    gpa: Allocator,
    prog: *const GpuProgram,
    check_deadlock: bool,
    host_ctx: ?*anyopaque,
    host_eval: ?aot.HostEvalFn,
) !JitRunStats {
    assert(supported);
    assert(prog.init_states.len > 0);
    var jp = try compile(gpa, prog);
    defer deinit_prog(&jp, gpa);
    const lanes: usize = jp.lanes;
    const cap_slots: usize = 16384;
    const tab = try gpa.alloc(u64, cap_slots * lanes);
    defer gpa.free(tab);
    @memset(tab, 0);
    const out_cap: usize = aot.max_fresh + 1024;
    const out_buf = try gpa.alloc(u64, out_cap * lanes);
    defer gpa.free(out_buf);
    const front = try gpa.alloc(u64, prog.init_states.len * lanes);
    defer gpa.free(front);
    for (prog.init_states, 0..) |s, i| @memcpy(front[i * lanes ..][0..lanes], s[0..lanes]);
    var reserved: u64 = 0;
    var stop: u32 = 0;
    var cursor: u64 = 0;
    var sh: aot.Shared = .{
        .tab = tab.ptr,
        .tab_mask = cap_slots - 1,
        .grow_at = cap_slots - 256,
        .reserved = &reserved,
        .stop = &stop,
        .front = front.ptr,
        .front_len = prog.init_states.len,
        .cursor = &cursor,
        .chunk = 64,
        .host_ctx = host_ctx,
        .host_eval = host_eval,
        .jit_ctx = &jp,
        .single_worker = 1,
    };
    var w: aot.Worker = std.mem.zeroes(aot.Worker);
    w.sh = &sh;
    w.out = out_buf.ptr;
    w.out_cap = out_cap;
    w.budget = cap_slots - 512;
    w.check_deadlock = @intFromBool(check_deadlock);
    const sr = jrt.seed_entry(&sh, &w, front.ptr, prog.init_states.len, lanes);
    if (sr != 0) {
        return .{
            .status = sr,
            .viol_kind = w.viol_kind,
            .viol_inv = w.viol_inv,
            .distinct = w.distinct,
            .generated = w.generated,
        };
    }
    return test_bfs_levels(gpa, &sh, &w, out_buf, lanes);
}

test "gpu_jit_a64: native arithmetic, overflow traps, floor div, mod, cmp, range, mask, slice" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const zero = gpu_ir.word_zero;
    const iv = ir.int_value;
    const min32 = std.math.minInt(i32);
    const max32 = std.math.maxInt(i32);

    // Arithmetic & floor-div / Euclidean-mod exact results.
    const ArithCase = struct { a: i32, b: i32, op: GpuOp, want: i32 };
    const arith_cases = [_]ArithCase{
        .{ .a = 10, .b = 20, .op = .int_add, .want = 30 },
        .{ .a = -15, .b = 7, .op = .int_add, .want = -8 },
        .{ .a = max32 - 5, .b = 5, .op = .int_add, .want = max32 },
        .{ .a = 10, .b = 25, .op = .int_sub, .want = -15 },
        .{ .a = min32 + 5, .b = 5, .op = .int_sub, .want = min32 },
        .{ .a = -46340, .b = 46340, .op = .int_mul, .want = -2147395600 },
        .{ .a = 7, .b = 2, .op = .int_div_floor, .want = 3 },
        .{ .a = -7, .b = 2, .op = .int_div_floor, .want = -4 },
        .{ .a = -6, .b = 2, .op = .int_div_floor, .want = -3 },
        .{ .a = min32, .b = 1, .op = .int_div_floor, .want = min32 },
        .{ .a = 7, .b = 2, .op = .int_mod, .want = 1 },
        .{ .a = -7, .b = 2, .op = .int_mod, .want = 1 },
        .{ .a = -6, .b = 2, .op = .int_mod, .want = 0 },
        .{ .a = -1, .b = 5, .op = .int_mod, .want = 4 },
    };
    for (arith_cases) |tc| {
        const ops = [_]GpuOp{
            .{ .push = iv(tc.a) },
            .{ .push = iv(tc.b) },
            tc.op,
            .{ .push = iv(tc.want) },
            .eq,
        };
        const r = try test_run_pred_ops(gpa, &ops, &.{}, zero, null);
        try testing.expectEqual(@as(c_int, 0), r.status);
        try testing.expectEqual(@as(u32, 1), r.ok);
    }

    // Overflow and divide-by-zero / negative-mod runtime bails.
    const BailCase = struct { a: i32, b: i32, op: GpuOp };
    const bail_cases = [_]BailCase{
        .{ .a = max32, .b = 1, .op = .int_add },
        .{ .a = min32, .b = -1, .op = .int_add },
        .{ .a = min32, .b = 1, .op = .int_sub },
        .{ .a = 0, .b = min32, .op = .int_sub },
        .{ .a = 50000, .b = 50000, .op = .int_mul },
        .{ .a = min32, .b = -1, .op = .int_mul },
        .{ .a = 7, .b = 0, .op = .int_div_floor },
        .{ .a = 7, .b = -2, .op = .int_div_floor },
        .{ .a = -7, .b = -2, .op = .int_div_floor },
        .{ .a = min32, .b = -1, .op = .int_div_floor },
        .{ .a = 7, .b = 0, .op = .int_mod },
        .{ .a = 7, .b = -2, .op = .int_mod },
    };
    for (bail_cases) |tc| {
        const ops = [_]GpuOp{
            .{ .push = iv(tc.a) }, .{ .push = iv(tc.b) }, tc.op, .drop, .{ .push = 1 },
        };
        const r = try test_run_pred_ops(gpa, &ops, &.{}, zero, null);
        try testing.expectEqual(@as(c_int, 1), r.status);
    }

    // int_neg normal and INT32_MIN overflow bail.
    const neg_ok = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(-42) }, .int_neg, .{ .push = iv(42) }, .eq },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), neg_ok.status);
    try testing.expectEqual(@as(u32, 1), neg_ok.ok);
    const neg_bail = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(min32) }, .int_neg, .drop, .{ .push = 1 } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 1), neg_bail.status);

    // int_cmp, int_in_range (full i32 & empty), int_in_bit_mask, int_in_slice (<=8 and >8).
    const r_cmp = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(min32) }, .{ .push = iv(max32) }, .{ .int_cmp = .lt } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), r_cmp.status);
    try testing.expectEqual(@as(u32, 1), r_cmp.ok);

    const r_rng = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(min32) }, .{ .int_in_range = .{ .lo = min32, .hi = max32 } } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(u32, 1), r_rng.ok);

    const r_empty_rng = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(3) }, .{ .int_in_range = .{ .lo = 5, .hi = 2 } } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(u32, 0), r_empty_rng.ok);

    const r_bm = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(-2) }, .{ .int_in_bit_mask = .{ .base = -5, .mask = 0b101000 } } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(u32, 1), r_bm.ok);

    const slice_vals = [_]u64{
        iv(-10), iv(-5), iv(0), iv(3), iv(7), iv(11), iv(13), iv(17), iv(19), iv(23),
    };
    const r_sl_inline = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(-5) }, .{ .int_in_slice = .{ .start = 0, .len = 4 } } },
        &slice_vals,
        zero,
        null,
    );
    try testing.expectEqual(@as(u32, 1), r_sl_inline.ok);
    const r_sl_call = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = iv(23) }, .{ .int_in_slice = .{ .start = 0, .len = 10 } } },
        &slice_vals,
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), r_sl_call.status);
    try testing.expectEqual(@as(u32, 1), r_sl_call.ok);
}

test "gpu_jit_a64: hardware NEON set_card popcount and set element ops" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const zero = gpu_ir.word_zero;
    const iv = ir.int_value;

    const samples = [_]u64{
        0,
        1,
        @as(u64, 1) << 63,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x0123_4567_89AB_CDEF,
        std.math.maxInt(u64),
    };
    for (samples) |v| {
        const want: u64 = @popCount(v);
        const ops = [_]GpuOp{ .{ .push = v }, .set_card, .{ .push = want }, .eq };
        const r = try test_run_pred_ops(gpa, &ops, &.{}, zero, null);
        try testing.expectEqual(@as(c_int, 0), r.status);
        try testing.expectEqual(@as(u32, 1), r.ok);
    }

    // set_union, set_inter, set_diff, set_subseteq, set_bit_test, set_add_int, set_rem_int.
    const dom: ir.IntRange = .{ .lo = -2, .hi = 5 };
    const r_set = try test_run_pred_ops(
        gpa,
        &.{
            .{ .push = 0b0101 },
            .{ .push = iv(1) },
            .{ .set_add_int = dom }, // sets bit 3 -> 0b1101
            .{ .push = iv(10) },
            .{ .set_rem_int = dom }, // out-of-domain remove -> unchanged (no bail!)
            .{ .push = iv(-2) },
            .{ .set_rem_int = dom }, // clears bit 0 -> 0b1100
            .{ .push = 0b1110 },
            .set_subseteq,
        },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), r_set.status);
    try testing.expectEqual(@as(u32, 1), r_set.ok);

    // Out-of-domain set_add_int must bail; out-of-domain set_bit_test returns 0.
    const r_add_bail = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = 0 }, .{ .push = iv(6) }, .{ .set_add_int = dom }, .drop, .{ .push = 1 } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 1), r_add_bail.status);

    const r_bt_oob = try test_run_pred_ops(
        gpa,
        &.{ .{ .push = std.math.maxInt(u64) }, .{ .push = iv(6) }, .{ .set_bit_test = dom } },
        &.{},
        zero,
        null,
    );
    try testing.expectEqual(@as(c_int, 0), r_bt_oob.status);
    try testing.expectEqual(@as(u32, 0), r_bt_oob.ok);
}

test "gpu_jit_a64: multi-lane cross-lane fields, jump tables, fast preds, bit/delta rules" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Multi-lane w256 with cross-lane field at offset 60 width 8 (lanes 0..1) and offset 124
    // width 10 (lanes 1..2), plus guard_mask O(1) PC-relative jump table over 4 values (0..3).
    const f_tag: ir.Field = .{ .offset = 0, .width = 4, .max_code = 3 };
    const f_x1: ir.Field = .{ .offset = 60, .width = 8, .max_code = 255, .int_base = -10 };
    const f_x2: ir.Field = .{ .offset = 124, .width = 10, .max_code = 100, .int_base = 0 };
    const rest_m: WordVal = .{
        @as(u64, 0xF) << 60, 0xF | (@as(u64, 0xF) << 60), 0x3F, 0, 0, 0, 0, 0,
    };
    const smask: WordVal = .{
        0xF | (@as(u64, 0xF) << 60),
        0xF | (@as(u64, 0xF) << 60),
        0x3F,
        0,
        0,
        0,
        0,
        0,
    };
    const act0 = [_]GpuOp{
        .{ .push = 1 },
        .{ .assign_field = f_tag },
        .{ .read_field = .{ .field = f_x1 } },
        .{ .push = 1 },
        .int_add,
        .{ .assign_field = f_x1 },
        .{ .read_field = .{ .field = f_x2 } },
        .{ .push = 2 },
        .int_add,
        .{ .assign_field = f_x2 },
        .emit_state,
    };
    const act1 = [_]GpuOp{
        .{ .push = 2 }, .{ .assign_field = f_tag }, .{ .unchanged = rest_m }, .emit_state,
    };
    const act2 = [_]GpuOp{
        .{ .push = 3 }, .{ .assign_field = f_tag }, .{ .unchanged = rest_m }, .emit_state,
    };
    const act3 = [_]GpuOp{
        .{ .push = 0 }, .{ .assign_field = f_tag }, .{ .unchanged = rest_m }, .emit_state,
    };
    const all_ops = act0 ++ act1 ++ act2 ++ act3;
    const gm: WordVal = .{ 0xF, 0, 0, 0, 0, 0, 0, 0 };
    const acts = [_]gpu_ir.GpuAction{
        .{
            .ops = .{ .start = 0, .len = act0.len },
            .action_id = 0,
            .has_guard_mask = true,
            .guard_mask = gm,
            .guard_val = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
        },
        .{
            .ops = .{ .start = act0.len, .len = act1.len },
            .action_id = 1,
            .has_guard_mask = true,
            .guard_mask = gm,
            .guard_val = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
        },
        .{
            .ops = .{ .start = act0.len + act1.len, .len = act2.len },
            .action_id = 2,
            .has_guard_mask = true,
            .guard_mask = gm,
            .guard_val = .{ 2, 0, 0, 0, 0, 0, 0, 0 },
        },
        .{
            .ops = .{ .start = act0.len + act1.len + act2.len, .len = act3.len },
            .action_id = 3,
            .has_guard_mask = true,
            .guard_mask = gm,
            .guard_val = .{ 3, 0, 0, 0, 0, 0, 0, 0 },
        },
    };
    // Fast predicates: program (implies + limit + relation + membership) + reject_table + patterns.
    const pred_ops = [_]gpu_ir.GpuPredOp{
        .{ .test_ = .{ .limit = .{ .field = f_x2, .cutoff = 10, .lower = true } } },
        .{ .test_ = .{ .membership = .{ .field = f_tag, .codes = 0b1111, .negate = false } } },
        .and_,
        .{ .test_ = .{ .relation = .{ .lhs = f_x1, .rhs = f_x2, .cmp = .le } } },
        .implies,
    };
    const reject_bits = [_]u64{0};
    const pat_masks = [_]WordVal{.{ 0xF, 0, 0, 0, 0, 0, 0, 0 }};
    const pat_vals = [_]WordVal{.{ 15, 0, 0, 0, 0, 0, 0, 0 }};
    const invs = [_]gpu_ir.GpuInvariant{
        .{
            .name = "Prog",
            .ops = .{},
            .fast = .{ .program = .{ .start = 0, .len = pred_ops.len } },
        },
        .{ .name = "RejTbl", .ops = .{}, .fast = .{ .reject_table = .{
            .offset = 0,
            .width = 4,
            .rejects = .{ .start = 0, .len = 1 },
        } } },
        .{
            .name = "RejPat",
            .ops = .{},
            .fast = .{ .reject_patterns = .{ .start = 0, .len = 1 } },
        },
    };
    // Constraint stops x2 <= 4 (only raw 0, 2, 4 allowed).
    const cons_fp: gpu_ir.GpuFastPred = .{
        .test_ = .{ .limit = .{ .field = f_x2, .cutoff = 5, .lower = true } },
    };
    const init_s = [_]WordVal{gpu_ir.word_zero};
    var prog = test_base_prog(.w256, 134, smask);
    prog.init_states = &init_s;
    prog.ops = &all_ops;
    prog.actions = &acts;
    prog.pred_ops = &pred_ops;
    prog.reject_bits = &reject_bits;
    prog.pattern_masks = &pat_masks;
    prog.pattern_values = &pat_vals;
    prog.invariants = &invs;
    prog.constraints_fast = cons_fp;

    const jit_res = try test_run_jit_bfs(gpa, &prog, false, null, null);
    const sim_res = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(@as(c_int, 0), jit_res.status);
    try testing.expectEqual(@import("types.zig").CheckStatus.ok, sim_res.status);
    try testing.expectEqual(sim_res.distinct, jit_res.distinct);
    try testing.expectEqual(sim_res.generated, jit_res.generated);
    try testing.expectEqual(sim_res.depth, jit_res.depth);

    // 2. Verify delta_rule + compact_guards + bit_rule parity vs gpu_sim.
    const f_a: ir.Field = .{ .offset = 0, .width = 4, .max_code = 5, .int_base = 0 };
    const f_b: ir.Field = .{ .offset = 4, .width = 4, .max_code = 5, .int_base = 0 };
    const cguards = [_]ir.CompactGuard{.{
        .kind = .limit_lt,
        .off_a = 0,
        .width_a = 4,
        .imm = 3,
    }};
    const rupdates = [_]gpu_ir.GpuRuleUpdate{.{ .field = .{
        .field = f_a,
        .yes = .{ .delta = .{ .source = f_a, .step = 1 } },
    } }};
    const drules = [_]gpu_ir.GpuDeltaRule{.{
        .rule = .{
            .guard_mask = gpu_ir.word_zero,
            .guard_val = gpu_ir.word_zero,
            .write_keep = .{ 0xFF, 0, 0, 0, 0, 0, 0, 0 },
            .write_set = gpu_ir.word_zero,
            .check_inv_mask = gpu_ir.all_invariants,
            .action_id = 0,
        },
        .compact_start = 0,
        .compact_len = 1,
        .update_start = 0,
        .update_len = 1,
    }};
    const brules = [_]gpu_ir.GpuBitRule{.{
        .guard_mask = .{ 0xF0, 0, 0, 0, 0, 0, 0, 0 },
        .guard_val = gpu_ir.word_zero,
        .write_keep = .{ 0x0F, 0, 0, 0, 0, 0, 0, 0 },
        .write_set = .{ 0x10, 0, 0, 0, 0, 0, 0, 0 },
        .check_inv_mask = gpu_ir.all_invariants,
        .action_id = 1,
    }};
    const inv_ab = [_]gpu_ir.GpuInvariant{.{
        .name = "Rel",
        .ops = .{},
        .fast = .{ .test_ = .{ .relation = .{ .lhs = f_b, .rhs = f_a, .cmp = .le } } },
    }};
    var prog_r = test_base_prog(.w64, 8, .{ 0xFF, 0, 0, 0, 0, 0, 0, 0 });
    prog_r.init_states = &init_s;
    prog_r.bit_rules = &brules;
    prog_r.delta_rules = &drules;
    prog_r.compact_guards = &cguards;
    prog_r.rule_updates = &rupdates;
    prog_r.invariants = &inv_ab;
    // Note: from (a=0, b=0), bit_rule sets b=1 while a=0 -> violates b <= a!
    const jit_r = try test_run_jit_bfs(gpa, &prog_r, false, null, null);
    const sim_r = try gpu_sim.run_sim(gpa, &prog_r, .{ .check_deadlock = false });
    try testing.expectEqual(aot.status_violation, jit_r.status);
    try testing.expectEqual(aot.viol_invariant, jit_r.viol_kind);
    try testing.expectEqual(@import("types.zig").CheckStatus.invariant, sim_r.status);
}
