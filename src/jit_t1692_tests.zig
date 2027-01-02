//! Differential JIT-vs-VM unit tests for T1692 Packed-JIT native paths:
//! batched inline builders, inline & fused `in_domain` (incl. scratch small-int fcn),
//! inline `rec0_mru` + zero-copy primed memo probes (with `gen`/`local_epoch`/`local_pool`
//! invalidation), native `except_step`/`except_unwind` + packed non-leaf `fixed_record`
//! `except_var_step`/`except_var_write`, and host-independent x86_64 lowering coverage.
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const jit_a64 = @import("jit_a64.zig");
const jit_x64 = @import("jit_x64.zig");
const jc = @import("jit_common.zig");
const lc = @import("jit_lower_cold.zig");
const packed_row = @import("packed_row.zig");
const rt = @import("jit_rt.zig");
const value = @import("value.zig");
const x64 = @import("x64_asm.zig");

const Inst = general_ir.Inst;
const CompiledModel = general_ir.CompiledModel;
const PackedCode = general_ir.PackedCode;
const PackedSchema = packed_row.PackedSchema;
const ValueId = value.ValueId;
const TestEnv = jit_a64.A64TestEnv;
const testing = std.testing;

fn init_single_var_schema(nodes: []packed_row.ShapeNode, total_slots: u16) PackedSchema {
    assert(nodes.len >= 2);
    assert(total_slots >= 1);
    var sc: PackedSchema = .{
        .active = true,
        .n_vars = 1,
        .total_slots = total_slots,
        .nodes = nodes,
    };
    sc.var_roots[0] = 0;
    sc.var_slot_start[0] = 0;
    sc.var_slot_count[0] = total_slots;
    return sc;
}

const PredRun = struct {
    model: CompiledModel,
    jit: jit_a64.NativeJit,
    rc: general_ir.VmExec.RunCtx,

    fn init(
        env: *TestEnv,
        gpa: std.mem.Allocator,
        code: []const Inst,
        spans: []const u32,
        consts: []const ValueId,
        preds: []const general_ir.CompiledPred,
    ) !PredRun {
        assert(code.len > 0);
        assert(preds.len > 0);
        const model: CompiledModel = .{
            .code = code,
            .spans = spans,
            .consts = consts,
            .invariants = preds,
        };
        const jit = try jit_a64.NativeJit.build_model(gpa, &model, &env.pool);
        return .{ .model = model, .jit = jit, .rc = env.run_ctx(&model, code, spans) };
    }
};

test "T1692: inline builders (filter, val, kv, growth, dedup, non-bool bail) match interp" {
    if (comptime !jit_a64.supported) return;
    const gpa = testing.allocator;
    var env: TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    const consts = [_]ValueId{
        try env.pool.mk_int(1),
        try env.pool.mk_int(2),
        try env.pool.mk_int(3),
        try env.pool.mk_interval(1, 40),
        try env.pool.mk_int(20),
    };
    const code = [_]Inst{
        // Unit 0 (0..10): filtered set over 1..40 keeping x > 20 (triggers buffer growth!).
        .{ .op = .build_begin, .flags = 0 },
        .{ .op = .load_const, .a = 3 },
        .{ .op = .iter_push, .a = 0, .b = 9 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_const, .a = 4 },
        .{ .op = .gt },
        .{ .op = .build_push_filter, .a = 0 },
        .{ .op = .iter_next, .a = 3 },
        .{ .op = .build_end },
        .{ .op = .ret_val },
        // Unit 1 (10..19): unsorted set map with duplicate values + build_push_val.
        .{ .op = .build_begin, .flags = 1 },
        .{ .op = .load_const, .a = 2 },
        .{ .op = .build_push_val },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .build_push_val },
        .{ .op = .load_const, .a = 2 },
        .{ .op = .build_push_val },
        .{ .op = .build_end },
        .{ .op = .ret_val },
        // Unit 2 (19..30): function builder with build_push_kv over 1..40 (triggers growth!).
        .{ .op = .build_begin, .flags = 2 },
        .{ .op = .load_const, .a = 3 },
        .{ .op = .iter_push, .a = 0, .b = 9 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .add },
        .{ .op = .build_push_kv },
        .{ .op = .iter_next, .a = 3 },
        .{ .op = .build_end },
        .{ .op = .ret_val },
        // Unit 3 (30..35): non-bool filter MUST bail with eval_failed!
        .{ .op = .build_begin, .flags = 0 },
        .{ .op = .load_const, .a = 1 },
        .{ .op = .build_push_filter, .a = 0 },
        .{ .op = .build_end },
        .{ .op = .ret_val },
    };
    const spans: [code.len]u32 = @splat(0);
    const preds = [_]general_ir.CompiledPred{
        .{ .entry = 0, .code_len = 10 },
        .{ .entry = 10, .code_len = 9 },
        .{ .entry = 19, .code_len = 11 },
        .{ .entry = 30, .code_len = 5 },
    };
    var run = try PredRun.init(&env, gpa, &code, &spans, &consts, &preds);
    defer run.jit.deinit(gpa);
    run.rc.model = &run.model;
    for ([_]u32{ 0, 10, 19 }) |ep| _ = try env.diff_val(&run.rc, &run.jit, ep);
    const bad = try env.diff_val(&run.rc, &run.jit, 30);
    try testing.expectEqual(general_ir.RunOutcome.eval_failed, bad);
}

test "T1692: inline in_domain (tuple/record/deep & scratch fcn/non-fcn/incomp) matches interp" {
    if (comptime !jit_a64.supported) return;
    const gpa = testing.allocator;
    var env: TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    const s_type = try env.strings.intern(gpa, "type");
    const s_q = try env.strings.intern(gpa, "q");
    const v_pl = try env.pool.mk_str(try env.strings.intern(gpa, "pl"));
    const v_tok = try env.pool.mk_str(try env.strings.intern(gpa, "tok"));
    const r_pl = try env.pool.promote(try env.pool.mk_record(&.{s_type}, &.{v_pl}));
    const r_tok = try env.pool.promote(try env.pool.mk_record(
        &.{ s_q, s_type },
        &.{ try env.pool.mk_int(0), v_tok },
    ));
    const f_empty = try env.pool.mk_fcn_sorted(.perm, &.{}, &.{});
    const f_tok = try env.pool.mk_fcn_sorted(.perm, &.{r_tok}, &.{try env.pool.mk_int(1)});
    const f_both = try env.pool.mk_fcn_sorted(
        .perm,
        &.{ r_pl, r_tok },
        &.{ try env.pool.mk_int(2), try env.pool.mk_int(1) },
    );
    const f_int_perm = try env.pool.mk_fcn_sorted(
        .perm,
        &.{ try env.pool.mk_int(1), try env.pool.mk_int(3) },
        &.{ try env.pool.mk_int(10), try env.pool.mk_int(30) },
    );
    // Scratch small-int fcn (`deep == false` when values are non-deep, or scratch entry):
    const f_int_scr = try env.pool.mk_fcn_sorted(
        .scratch,
        &.{ try env.pool.mk_int(0), try env.pool.mk_int(2) },
        &.{ try env.pool.mk_int(5), try env.pool.mk_int(9) },
    );
    const tup = try env.pool.promote(try env.pool.mk_tuple(
        &.{ try env.pool.mk_int(7), try env.pool.mk_int(8) },
    ));
    const code = [_]Inst{
        .{ .op = .load_local, .a = 0 },    .{ .op = .load_local, .a = 1 },
        .{ .op = .in_domain, .flags = 0 }, .{ .op = .ret_bool },
        .{ .op = .load_local, .a = 0 },    .{ .op = .load_local, .a = 1 },
        .{ .op = .in_domain, .flags = 1 }, .{ .op = .ret_bool },
    };
    const spans: [code.len]u32 = @splat(0);
    const preds = [_]general_ir.CompiledPred{
        .{ .entry = 0, .code_len = 4 },
        .{ .entry = 4, .code_len = 4 },
    };
    var run = try PredRun.init(&env, gpa, &code, &spans, &.{}, &preds);
    defer run.jit.deinit(gpa);
    run.rc.model = &run.model;
    const objs = [_]ValueId{
        tup, r_tok, f_empty, f_tok, f_both, f_int_perm, f_int_scr, try env.pool.mk_int(5),
    };
    const keys = [_]ValueId{
        try env.pool.mk_int(0), try env.pool.mk_int(1),      try env.pool.mk_int(2),
        try env.pool.mk_int(3), try env.pool.mk_str(s_type), v_pl,
        r_pl,                   r_tok,
    };
    for (objs) |obj| {
        for (keys) |key| {
            env.vm.locals[0] = key;
            env.vm.locals[1] = obj;
            _ = try env.diff_val(&run.rc, &run.jit, 0);
            _ = try env.diff_val(&run.rc, &run.jit, 4);
        }
    }
}

test "T1692: native except_step / except_unwind (hit, nested, OOB no-op, non-fcn bail)" {
    if (comptime !jit_a64.supported) return;
    const gpa = testing.allocator;
    var env: TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    const s_a = try env.strings.intern(gpa, "a");
    const s_b = try env.strings.intern(gpa, "b");
    const v_a = try env.pool.mk_str(s_a);
    const v_b = try env.pool.mk_str(s_b);
    const v_z = try env.pool.mk_str(try env.strings.intern(gpa, "z"));
    const inner_rec = try env.pool.promote(try env.pool.mk_record(
        &.{ s_a, s_b },
        &.{ try env.pool.mk_int(10), try env.pool.mk_int(20) },
    ));
    const outer_tup = try env.pool.promote(try env.pool.mk_tuple(&.{ inner_rec, inner_rec }));
    const f_small = try env.pool.mk_fcn_sorted(
        .perm,
        &.{ try env.pool.mk_int(1), try env.pool.mk_int(2) },
        &.{ try env.pool.mk_int(100), try env.pool.mk_int(200) },
    );
    const consts = [_]ValueId{try env.pool.mk_int(5)};
    const code = [_]Inst{
        // Unit 0 (0..8): [base EXCEPT ![k] = @ + 5], miss jumps to ret_val (rel 7).
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .except_step, .a = 3, .b = 7, .c = 0, .flags = 1 },
        .{ .op = .load_local, .a = 3 },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .add },
        .{ .op = .except_unwind, .a = 1 },
        .{ .op = .ret_val },
        // Unit 1 (8..18): nested [base EXCEPT ![k1][k2] = @ + 5], miss jumps to rel 9.
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .except_step, .a = 0, .b = 9, .c = 0, .flags = 0 },
        .{ .op = .load_local, .a = 2 },
        .{ .op = .except_step, .a = 3, .b = 9, .c = 1, .flags = 1 },
        .{ .op = .load_local, .a = 3 },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .add },
        .{ .op = .except_unwind, .a = 2 },
        .{ .op = .ret_val },
    };
    const spans: [code.len]u32 = @splat(0);
    const preds = [_]general_ir.CompiledPred{
        .{ .entry = 0, .code_len = 8 },
        .{ .entry = 8, .code_len = 10 },
    };
    var run = try PredRun.init(&env, gpa, &code, &spans, &consts, &preds);
    defer run.jit.deinit(gpa);
    run.rc.model = &run.model;
    for ([_][2]ValueId{
        .{ inner_rec, v_a },
        .{ inner_rec, v_z },
        .{ f_small, try env.pool.mk_int(2) },
        .{ f_small, try env.pool.mk_int(9) },
        .{ try env.pool.mk_int(42), try env.pool.mk_int(1) },
    }) |pair| {
        env.vm.locals[0] = pair[0];
        env.vm.locals[1] = pair[1];
        _ = try env.diff_val(&run.rc, &run.jit, 0);
    }
    for ([_][3]ValueId{
        .{ outer_tup, try env.pool.mk_int(1), v_b },
        .{ outer_tup, try env.pool.mk_int(2), v_z },
        .{ outer_tup, try env.pool.mk_int(9), v_a },
    }) |tri| {
        env.vm.locals[0] = tri[0];
        env.vm.locals[1] = tri[1];
        env.vm.locals[2] = tri[2];
        _ = try env.diff_val(&run.rc, &run.jit, 8);
    }
}

test "T1692: packed non-leaf fixed_record except_var_step (@) & except_var_write match interp" {
    if (comptime !jit_a64.supported) return;
    const gpa = testing.allocator;
    var env: TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    const s_d = try env.strings.intern(gpa, "den");
    const s_n = try env.strings.intern(gpa, "num");
    var fnames = [_]value.StrId{ s_d, s_n };
    var nodes = [_]packed_row.ShapeNode{
        .{
            .kind = .fixed_tuple,
            .dom_kind = .int_range,
            .int_lo = 1,
            .len = 2,
            .uniform = true,
            .child_node = 1,
            .slot_count = 4,
        },
        .{
            .kind = .fixed_record,
            .len = 2,
            .key_start = 0,
            .uniform = true,
            .child_node = 2,
            .slot_count = 2,
        },
        .{ .kind = .leaf, .len = 1, .slot_count = 1 },
    };
    var sc = init_single_var_schema(&nodes, 4);
    sc.field_names = &fnames;
    var leaves: packed_row.PackedLeafPool = .{};
    defer leaves.deinit(gpa);
    const l1 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(1));
    const l2 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(2));
    const l4 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(4));
    const l8 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(8));
    const consts = [_]ValueId{ try env.pool.mk_int(1), try env.pool.mk_int(3) };
    // Action: w' = [w EXCEPT ![k] = [den |-> @.den + 1, num |-> @.num + 3]]; emit_action
    var code = [_]Inst{
        .{ .op = .except_var_begin, .a = 0, .flags = 0 },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .except_var_step, .a = 1, .b = 13, .c = 0, .flags = 1 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .field_access, .a = 0 },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .add },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .field_access, .a = 1 },
        .{ .op = .load_const, .a = 1 },
        .{ .op = .add },
        .{ .op = .mk_record, .a = 2, .b = 0 },
        .{ .op = .except_var_write, .a = 1, .flags = 0 },
        .{ .op = .except_var_end, .a = 0 },
        .{ .op = .emit_action },
    };
    var spans: [code.len]u32 = @splat(0);
    var act_e = [_]u32{0};
    const acts_m = [_]general_ir.CompiledAction{.{
        .fast_body_entry = 0,
        .fast_body_len = code.len,
    }};
    const model: CompiledModel = .{
        .code = &code,
        .spans = &spans,
        .consts = &consts,
        .field_names = &fnames,
        .actions = &acts_m,
    };
    var pcode: PackedCode = .{ .code = &code, .spans = &spans, .action_entries = &act_e };
    pcode.jit = try jit_a64.NativeJit.build_packed(gpa, &model, &env.pool, &pcode, &sc);
    defer pcode.jit.deinit(gpa);
    var cur_s = [_]packed_row.LeafId{ l1, l2, l4, l8 };
    const MasterWrap = struct {
        leaves: *packed_row.PackedLeafPool,
        gpa: std.mem.Allocator,
        fn intern(ptr: *anyopaque, pool: *value.ValuePool, vid: ValueId) packed_row.PackError!u32 {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            assert(vid != value.none);
            assert(w.leaves.val_ids.items.len <= packed_row.max_global_leaves);
            return w.leaves.intern_master(w.gpa, pool, vid);
        }
    };
    var mw: MasterWrap = .{ .leaves = &leaves, .gpa = gpa };
    const intr: packed_row.LeafInterner = .{
        .ctx = &mw,
        .leaves = &leaves,
        .intern_fn = MasterWrap.intern,
    };
    for ([_]ValueId{ try env.pool.mk_int(1), try env.pool.mk_int(2), try env.pool.mk_int(9) }) |k| {
        var rows_i: std.ArrayList(packed_row.LeafId) = .empty;
        defer rows_i.deinit(gpa);
        var acts_i: std.ArrayList(u32) = .empty;
        defer acts_i.deinit(gpa);
        var rows_j: std.ArrayList(packed_row.LeafId) = .empty;
        defer rows_j.deinit(gpa);
        var acts_j: std.ArrayList(u32) = .empty;
        defer acts_j.deinit(gpa);
        var pctx_i: general_ir.PackedExecCtx = .{
            .schema = &sc,
            .leaves = &leaves,
            .cur_slots = &cur_s,
            .out_packed_rows = &rows_i,
            .interner = intr,
            .code = &code,
            .spans = &spans,
            .pcode = &pcode,
        };
        var rc_i = env.run_ctx(&model, &code, &spans);
        rc_i.n_vars = 1;
        rc_i.acts = &acts_i;
        rc_i.packed_ctx = &pctx_i;
        env.vm.locals[0] = k;
        const oi = try env.vm.run_interp(&rc_i, 0);
        var pctx_j = pctx_i;
        pctx_j.out_packed_rows = &rows_j;
        var rc_j = rc_i;
        rc_j.acts = &acts_j;
        rc_j.packed_ctx = &pctx_j;
        env.vm.locals[0] = k;
        const oj = try rt.exec_run(&env.vm, &rc_j, 0, &pcode.jit.buf, pcode.jit.entry_addr(0).?);
        try testing.expectEqual(@backingInt(oi), @backingInt(oj));
        try testing.expectEqualSlices(packed_row.LeafId, rows_i.items, rows_j.items);
    }
}

test "T1692: inline rec0_mru probe, primed distinction, gen/epoch/pool invalidation" {
    if (comptime !jit_a64.supported) return;
    const gpa = testing.allocator;
    var env: TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    var nodes = [_]packed_row.ShapeNode{
        .{
            .kind = .fixed_tuple,
            .dom_kind = .int_range,
            .int_lo = 1,
            .len = 2,
            .uniform = true,
            .child_node = 1,
            .slot_count = 2,
        },
        .{ .kind = .leaf, .len = 1, .slot_count = 1 },
    };
    var sc = init_single_var_schema(&nodes, 2);
    var leaves: packed_row.PackedLeafPool = .{};
    defer leaves.deinit(gpa);
    const l1 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(10));
    const l2 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(20));
    const l3 = try leaves.intern_master(gpa, &env.pool, try env.pool.mk_int(30));
    const consts = [_]ValueId{ try env.pool.mk_int(1), try env.pool.mk_int(2) };
    var code = [_]Inst{
        .{ .op = .load_const, .a = 0 },
        .{ .op = .load_cur_var_idx1, .a = 0 },
        .{ .op = .load_const, .a = 1 },
        .{ .op = .load_cur_var_idx1, .a = 0 },
        .{ .op = .add },
        .{ .op = .load_const, .a = 1 },
        .{ .op = .load_cur_var_idx1, .a = 0 },
        .{ .op = .mk_tuple, .a = 2 },
        .{ .op = .ret_def },
        .{ .op = .call_def, .a = 0, .flags = 0 },
        .{ .op = .ret_val },
        .{ .op = .call_def, .a = 0, .flags = 1 },
        .{ .op = .ret_val },
    };
    var spans: [code.len]u32 = @splat(0);
    const defs = [_]general_ir.CompiledDef{.{
        .entry = 0,
        .code_len = 9,
        .arity = 0,
        .is_pure = true,
        .read_cur_mask = 1,
    }};
    var rec_e = [_]u32{0};
    var inv_e = [_]u32{ 9, 11 };
    const model: CompiledModel = .{
        .code = &code,
        .spans = &spans,
        .consts = &consts,
        .rec_defs = &defs,
    };
    var pcode: PackedCode = .{
        .code = &code,
        .spans = &spans,
        .inv_entries = &inv_e,
        .rec_entries = &rec_e,
    };
    pcode.jit = try jit_a64.NativeJit.build_packed(gpa, &model, &env.pool, &pcode, &sc);
    defer pcode.jit.deinit(gpa);
    var cur_s = [_]packed_row.LeafId{ l1, l2 };
    var nxt_s = [_]packed_row.LeafId{ l2, l3 };
    var pctx: general_ir.PackedExecCtx = .{
        .schema = &sc,
        .leaves = &leaves,
        .cur_slots = &cur_s,
        .nxt_slots = &nxt_s,
        .code = &code,
        .spans = &spans,
        .pcode = &pcode,
    };
    var rc = env.run_ctx(&model, &code, &spans);
    rc.packed_ctx = &pctx;
    for (0..3) |_| {
        const u_res = try env.diff_val(&rc, &pcode.jit, 9);
        const p_res = try env.diff_val(&rc, &pcode.jit, 11);
        try testing.expect(!(try env.pool.value_eq(u_res.val, p_res.val)));
    }
    const sentinel = try env.pool.mk_int(999);
    const saved_res = env.vm.rec0_mru[0][0].result;
    env.vm.rec0_mru[0][0].is_perm = true;
    env.vm.rec0_mru[0][0].result = sentinel;
    const hit_direct = try rt.exec_run(&env.vm, &rc, 9, &pcode.jit.buf, pcode.jit.entry_addr(9).?);
    try testing.expectEqual(sentinel, hit_direct.val);
    env.vm.rec_memo_gen += 1;
    const after_gen = try env.diff_val(&rc, &pcode.jit, 9);
    try testing.expectEqual(try env.pool.mk_int(30), env.pool.kid(after_gen.val, 0));
    env.vm.rec0_mru[0][0].gen = env.vm.rec_memo_gen;
    env.vm.rec0_mru[0][0].is_perm = false;
    env.vm.rec0_mru[0][0].result = saved_res;
    env.vm.rec0_mru[0][0].local_epoch = env.pool.scratch_epoch;
    env.vm.rec0_mru[0][0].local_pool = &env.pool;
    env.vm.rec0_mru[0][0].local_result = sentinel;
    const hit_local = try rt.exec_run(&env.vm, &rc, 9, &pcode.jit.buf, pcode.jit.entry_addr(9).?);
    try testing.expectEqual(sentinel, hit_local.val);
    env.pool.reset_scratch();
    const after_ep = try env.diff_val(&rc, &pcode.jit, 9);
    try testing.expectEqual(try env.pool.mk_int(30), env.pool.kid(after_ep.val, 0));
    env.vm.rec0_mru[0][0].gen = env.vm.rec_memo_gen;
    env.vm.rec0_mru[0][0].is_perm = false;
    env.vm.rec0_mru[0][0].local_epoch = env.pool.scratch_epoch;
    env.vm.rec0_mru[0][0].local_pool = null;
    env.vm.rec0_mru[0][0].local_result = sentinel;
    const after_pool = try env.diff_val(&rc, &pcode.jit, 9);
    try testing.expectEqual(try env.pool.mk_int(30), env.pool.kid(after_pool.val, 0));
}

test "T1692: x64 lowering compiles builders, in_domain, except_step/unwind and inline rec0_mru" {
    const gpa = testing.allocator;
    var env: TestEnv = undefined;
    try env.init(gpa);
    defer env.deinit(gpa);
    const consts = [_]ValueId{ try env.pool.mk_int(1), try env.pool.mk_int(2) };
    var nodes = [_]packed_row.ShapeNode{
        .{
            .kind = .fixed_fcn,
            .dom_kind = .int_range,
            .int_lo = 0,
            .len = 2,
            .uniform = true,
            .child_node = 1,
            .slot_count = 2,
        },
        .{ .kind = .leaf, .len = 1, .slot_count = 1 },
    };
    var sc = init_single_var_schema(&nodes, 2);
    const defs = [_]general_ir.CompiledDef{.{
        .entry = 0,
        .code_len = 2,
        .arity = 0,
        .is_pure = true,
        .read_cur_mask = 1,
    }};
    const code = [_]Inst{
        .{ .op = .load_const, .a = 0 },
        .{ .op = .ret_def },
        .{ .op = .build_begin, .flags = 0 },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .build_push_filter, .a = 0 },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .build_push_val },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .load_const, .a = 1 },
        .{ .op = .build_push_kv },
        .{ .op = .build_end },
        .{ .op = .load_const, .a = 0 },
        .{ .op = .load_cur_var, .a = 0 },
        .{ .op = .in_domain, .flags = 0 },
        .{ .op = .pop },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .in_domain, .flags = 1 },
        .{ .op = .pop },
        .{ .op = .load_local, .a = 0 },
        .{ .op = .load_local, .a = 1 },
        .{ .op = .except_step, .a = 2, .b = 24, .c = 0, .flags = 1 },
        .{ .op = .load_local, .a = 2 },
        .{ .op = .except_unwind, .a = 1 },
        .{ .op = .pop },
        .{ .op = .call_def, .a = 0, .flags = 0 },
        .{ .op = .pop },
        .{ .op = .call_def, .a = 0, .flags = 1 },
        .{ .op = .ret_val },
    };
    const spans: [code.len]u32 = @splat(0);
    const model: CompiledModel = .{
        .code = &code,
        .spans = &spans,
        .consts = &consts,
        .rec_defs = &defs,
    };
    const units = [_]jc.UnitSpan{
        .{ .entry = 0, .len = 2 },
        .{ .entry = 2, .len = code.len - 2 },
    };
    const pc_to_off = try gpa.alloc(u32, code.len);
    defer gpa.free(pc_to_off);
    @memset(pc_to_off, rt.invalid_pc);
    var comp: jit_x64.JitCompiler = .{
        .gpa = gpa,
        .model = &model,
        .pool = &env.pool,
        .pcode = null,
        .schema = &sc,
        .code = &code,
        .a = x64.Asm.init(gpa),
        .pc_to_off = pc_to_off,
    };
    defer comp.deinit();
    try lc.Emitter(jit_x64.JitCompiler).run(&comp, &units);
    try testing.expect(comp.a.buf.items.len > 256);
    try testing.expectEqual(rt.invalid_pc, pc_to_off[13]);
}
