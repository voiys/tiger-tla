//! Native AArch64 GPU JIT end-to-end tests: loops, host callbacks, aot parity, sym_fn.

const std = @import("std");
const assert = std.debug.assert;
const a64 = @import("a64_asm.zig");
const aot = @import("aot.zig");
const common = @import("gpu_jit_common.zig");
const gpu_ir = @import("gpu_ir.zig");
const gpu_sim = @import("gpu_sim.zig");
const ir = @import("bitpack_ir.zig");
const jit = @import("gpu_jit_a64.zig");
const jit_common = @import("jit_common.zig");
const jrt = @import("gpu_jit_rt.zig");
const lower_tape = @import("gpu_jit_lower_tape.zig");
const th = @import("gpu_jit_tests_ops.zig");
const types = @import("types.zig");

const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const Asm = a64.Asm;
const Compiler = jit.Compiler;
const ValCase = common.ValCase;
const supported = jit.supported;
const program_decline_reason = jit.program_decline_reason;
const alloc_exec_mem = jit_common.alloc_exec_mem;
const free_exec_mem = jit_common.free_a64_exec_mem;
const test_base_prog = th.test_base_prog;
const test_run_jit_bfs = th.test_run_jit_bfs;

test "gpu_jit_a64: sequences, functions, except_update, lut, loops parity vs gpu_sim" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    // State layout (w128, 70 bits):
    // seq (capacity 3): len at bit 0 (width 2, max 3), elems at bit 2,6,10 (width 4, int_base 0)
    // fcn [1..3 -> 0..7]: first at bit 14 (width 3, int_base 0), count 3 -> bits 14..22
    // bitset var s at bit 64 (width 4) -> lane 1 bits 0..3
    const seq_lay: ir.Sequence = .{
        .len = .{ .offset = 0, .width = 2, .max_code = 3 },
        .first = .{ .offset = 2, .width = 4, .max_code = 7, .int_base = 0 },
        .capacity = 3,
    };
    const fcn_lay: ir.Function = .{
        .first = .{ .offset = 14, .width = 3, .max_code = 7, .int_base = 0 },
        .count = 3,
        .key_base = 1,
    };
    const f_set: ir.Field = .{ .offset = 64, .width = 4, .max_code = 15 };
    const smask: WordVal = .{ ir.mask64(23), 0xF, 0, 0, 0, 0, 0, 0 };
    const lut_vals = [_]u64{ 1, 2, 3 };

    // Action 0: emit loop over k \in 1..3 (loop_int mode=.emit, slot 0):
    //   skip if f[k] >= 2 (guard_bail_if_false inside emit loop!),
    //   copy seq (or append lut[k-1] if len < 2 else tail),
    //   except_update f[k] = @ + 1 (uses save_at/at + local slot 1),
    //   add k to bitset s (domain 1..4), emit_state.
    const full_act = [_]GpuOp{
        .{ .push = 1 }, // 0
        .{ .push = 3 }, // 1
        .{ .loop_int = .{ .mode = .emit, .slot = 0, .end = 35 } }, // 2 (loop_end at 34)
        .{ .load_local = 0 }, // 3
        .{ .fcn_index = .{ .layout = 0, .source = .current } }, // 4
        .dup, // 5
        .save_at, // 6
        .{ .push = 2 }, // 7
        .{ .int_cmp = .lt }, // 8
        .guard_bail_if_false, // 9
        .{ .load_local = 0 }, // 10
        .{ .push = 1 }, // 11
        .int_sub, // 12
        .{ .lut_lookup = .{ .start = 0, .len = 3 } }, // 13
        .{ .store_local = 1 }, // 14
        .{ .seq_len = .{ .layout = 0, .source = .current } }, // 15
        .{ .push = 2 }, // 16
        .{ .int_cmp = .lt }, // 17
        .{ .jump_if_false = 22 }, // 18
        .{ .load_local = 1 }, // 19
        .{ .seq_append = .{ .from = .{ .layout = 0 }, .to = 0 } }, // 20
        .{ .jump = 23 }, // 21
        .{ .seq_tail = .{ .from = .{ .layout = 0 }, .to = 0 } }, // 22
        .{ .unchanged = .{ ir.mask64(9) << 14, 0, 0, 0, 0, 0, 0, 0 } }, // 23
        .{ .load_local = 0 }, // 24
        .at, // 25
        .{ .push = 1 }, // 26
        .int_add, // 27
        .{ .except_update = 0 }, // 28
        .{ .read_field = .{ .field = f_set } }, // 29
        .{ .load_local = 0 }, // 30
        .{ .set_add_int = .{ .lo = 1, .hi = 4 } }, // 31
        .{ .assign_field = f_set }, // 32
        .emit_state, // 33
        .loop_end, // 34
    };

    // Invariant 0: \A k \in {1,2,3} (loop_idx mode=.all) : f[k] <= 2
    const inv0 = [_]GpuOp{
        .{ .loop_idx = .{
            .loop = .{ .mode = .all, .slot = 0, .end = 6 },
            .values = .{ .start = 0, .len = 3 },
        } }, // 0
        .{ .load_local = 0 }, // 1
        .{ .fcn_index = .{ .layout = 0, .source = .current } }, // 2
        .{ .push = 2 }, // 3
        .{ .int_cmp = .le }, // 4
        .loop_end, // 5
    };

    // Invariant 1: (s = {}) \/ (\E x \in s (loop_set_bit mode=.any) : x >= 1) /\
    //              (Len(seq) = 0 \/ Head(seq) = seq[1])
    const inv1_clean = [_]GpuOp{
        .{ .read_field = .{ .field = f_set } }, // 0
        .{ .push = 0 }, // 1
        .eq, // 2
        .{ .jump_if_true = 11 }, // 3
        .{ .read_field = .{ .field = f_set } }, // 4
        .{ .loop_set_bit = .{ .loop = .{ .mode = .any, .slot = 0, .end = 10 }, .base = 1 } }, // 5
        .{ .load_local = 0 }, // 6
        .{ .push = 1 }, // 7
        .{ .int_cmp = .ge }, // 8
        .loop_end, // 9
        .{ .jump_if_false = 22 }, // 10 -> push 0
        .{ .seq_len = .{ .layout = 0, .source = .current } }, // 11
        .{ .push = 0 }, // 12
        .eq, // 13
        .{ .jump_if_true = 20 }, // 14 -> push 1
        .{ .seq_head = .{ .layout = 0, .source = .current } }, // 15
        .{ .push = 1 }, // 16
        .{ .seq_index = .{ .layout = 0, .source = .current } }, // 17
        .eq, // 18
        .{ .jump = 23 }, // 19 -> end
        .{ .push = 1 }, // 20
        .{ .jump = 23 }, // 21 -> end
        .{ .push = 0 }, // 22
    };

    const all_ops = full_act ++ inv0 ++ inv1_clean;
    const seqs = [_]ir.Sequence{seq_lay};
    const fcns = [_]ir.Function{fcn_lay};
    const acts = [_]gpu_ir.GpuAction{.{
        .ops = .{ .start = 0, .len = full_act.len },
        .action_id = 0,
    }};
    const invs = [_]gpu_ir.GpuInvariant{
        .{ .name = "All", .ops = .{ .start = full_act.len, .len = inv0.len } },
        .{ .name = "AnySeq", .ops = .{ .start = full_act.len + inv0.len, .len = inv1_clean.len } },
    };
    const init_s = [_]WordVal{gpu_ir.word_zero};
    var prog = test_base_prog(.w128, 70, smask);
    prog.init_states = &init_s;
    prog.ops = &all_ops;
    prog.values = &lut_vals;
    prog.sequences = &seqs;
    prog.functions = &fcns;
    prog.actions = &acts;
    prog.invariants = &invs;

    const jit_res = try test_run_jit_bfs(gpa, &prog, false, null, null);
    const sim_res = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(@as(c_int, 0), jit_res.status);
    try testing.expectEqual(types.CheckStatus.ok, sim_res.status);
    try testing.expectEqual(sim_res.distinct, jit_res.distinct);
    try testing.expectEqual(sim_res.generated, jit_res.generated);
    try testing.expectEqual(sim_res.depth, jit_res.depth);
    try testing.expect(jit_res.distinct > 10);
}

test "gpu_jit_a64: host_eval C-ABI callbacks, null-host bail, and decline reasons" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;

    const MockHost = struct {
        var calls: u32 = 0;
        fn eval_c(
            hctx: ?*anyopaque,
            wid: u32,
            rid: u32,
            cur: [*]const u64,
            os: ?[*]u64,
            oa: ?[*]u64,
            out_val: ?*u64,
        ) callconv(.c) c_int {
            assert(wid == 0);
            const tag: *u32 = @ptrCast(@alignCast(hctx orelse return 1));
            assert(tag.* == 0xCAFE);
            calls += 1;
            if (rid == 0) {
                const dst = out_val orelse return 1;
                dst.* = (cur[0] & 0xF) + 1;
                return 0;
            }
            if (rid == 1) {
                const s = os orelse return 1;
                const a = oa orelse return 1;
                s[0] = (cur[0] + 1) & 0x3;
                a[0] = 0x3;
                return 0;
            }
            return 1;
        }
    };

    const f_x: ir.Field = .{ .offset = 0, .width = 2, .max_code = 3 };
    const hregs = [_]gpu_ir.HostRegion{
        .{
            .node = 0,
            .base_env = 0,
            .bindings = &.{},
            .kind = .eval_scalar,
            .read_vars_mask = 1,
            .read_word_mask = .{ 3, 0, 0, 0, 0, 0, 0, 0 },
            .memo_group = 0,
        },
        .{
            .node = 0,
            .base_env = 0,
            .bindings = &.{},
            .kind = .write_place,
            .read_vars_mask = 1,
            .read_word_mask = .{ 3, 0, 0, 0, 0, 0, 0, 0 },
            .memo_group = 1,
        },
    };
    const ops = [_]GpuOp{
        .{ .host_eval_scalar = 0 },
        .{ .push = 4 },
        .{ .int_cmp = .le },
        .guard_bail_if_false,
        .{ .host_write_place = 1 },
        .emit_state,
    };
    const acts = [_]gpu_ir.GpuAction{.{
        .ops = .{ .start = 0, .len = ops.len },
        .action_id = 0,
    }};
    const init_s = [_]WordVal{gpu_ir.word_zero};
    var prog = test_base_prog(.w64, 2, .{ 3, 0, 0, 0, 0, 0, 0, 0 });
    prog.init_states = &init_s;
    prog.ops = &ops;
    prog.actions = &acts;
    prog.host_regions = &hregs;
    _ = f_x;

    // With host callback: explores 0 -> 1 -> 2 -> 3 -> 0 (4 distinct states).
    var tag: u32 = 0xCAFE;
    MockHost.calls = 0;
    const ok_res = try test_run_jit_bfs(gpa, &prog, false, &tag, MockHost.eval_c);
    try testing.expectEqual(@as(c_int, 0), ok_res.status);
    try testing.expectEqual(@as(u64, 4), ok_res.distinct);
    try testing.expectEqual(@as(u32, 8), MockHost.calls);

    // Without host callback (null): must bail cleanly with status_bail.
    const bail_res = try test_run_jit_bfs(gpa, &prog, false, null, null);
    try testing.expectEqual(aot.status_bail, bail_res.status);

    // Decline reasons: empty actions, VIEW, pop_rule, bool_pop_grid.
    var empty_p = test_base_prog(.w64, 4, .{ 0xF, 0, 0, 0, 0, 0, 0, 0 });
    try testing.expect(program_decline_reason(&empty_p) != null);
    var view_p = prog;
    view_p.view = .{ .mask = .{ 3, 0, 0, 0, 0, 0, 0, 0 } };
    try testing.expect(program_decline_reason(&view_p) != null);
    const z = gpu_ir.word_zero;
    const bad_ops = [_]GpuOp{
        .{ .pop_rule = .{ .self_bit = 0, .nbr_mask = z, .alive_lut = 0, .dead_lut = 0 } },
        .{ .bool_pop_grid = .{} },
    };
    for (0..bad_ops.len) |i| {
        const rng: ir.Range = .{ .start = @intCast(i), .len = 1 };
        var bp = test_base_prog(.w64, 4, .{ 0xF, 0, 0, 0, 0, 0, 0, 0 });
        bp.ops = &bad_ops;
        bp.actions = &.{.{ .ops = rng, .action_id = 0 }};
        try testing.expect(program_decline_reason(&bp) != null);
    }
}

test "gpu_jit_a64: end-to-end aot.try_run_jit parity vs gpu_sim (multi-action, host, violations)" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const Case = struct {
        tla: []const u8,
        cfg: []const u8,
        expect_jit_ok: bool,
        expect_sim_status: types.CheckStatus,
        has_host: bool = false,
    };
    const cases = [_]Case{
        // 1. Multi-action functions + sets + \E witness (bounded TypeOK for gpu_ir lowering).
        .{
            .tla =
            \\---- MODULE A64Witness ----
            \\EXTENDS Integers, FiniteSets
            \\VARIABLES f, s
            \\TypeOK == f \in [1..2 -> 0..2] /\ s \in SUBSET (0..2)
            \\Init == f = [k \in {1, 2} |-> 0] /\ s = {}
            \\Next ==
            \\  \/ /\ \E x \in {1, 2, 3} : x > f[1]
            \\     /\ f' = [f EXCEPT ![1] = IF f[1] < 2 THEN f[1] + 1 ELSE 0]
            \\     /\ s' = s \cup {f[1]}
            \\  \/ /\ f' = [f EXCEPT ![2] = IF f[2] < 2 THEN f[2] + 1 ELSE 0]
            \\     /\ UNCHANGED s
            \\Inv == TypeOK /\ Cardinality(s) <= 3
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n",
            .expect_jit_ok = true,
            .expect_sim_status = .ok,
        },
        // 2. StateConstraint filtering + implied action.
        .{
            .tla =
            \\---- MODULE A64ConsImpl ----
            \\EXTENDS Integers
            \\VARIABLES f
            \\TypeOK == f \in [1..2 -> 0..4]
            \\Init == f = [k \in {1, 2} |-> 0]
            \\Next == \E k \in {1, 2} : f[k] < 4 /\ f' = [f EXCEPT ![k] = f[k] + 1]
            \\Cons == f[1] <= 3 /\ f[2] <= 3
            \\Inv == TypeOK /\ f[1] + f[2] <= 7
            \\Mono == [][f'[1] >= f[1] /\ f'[2] >= f[2]]_f
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nCONSTRAINT Cons\nINVARIANT Inv\nPROPERTY Mono\n" ++
                "CHECK_DEADLOCK FALSE\n",
            .expect_jit_ok = true,
            .expect_sim_status = .ok,
        },
        // 3. Mixed-mode RECURSIVE host region.
        .{
            .tla =
            \\---- MODULE A64HostRec ----
            \\EXTENDS Integers, Sequences
            \\VARIABLES x, log
            \\RECURSIVE SumTo(_)
            \\SumTo(n) == IF n <= 0 THEN 0 ELSE n + SumTo(n - 1)
            \\TypeOK == x \in 0..4 /\ log \in Seq(0..10) /\ Len(log) <= 1
            \\Init == x = 0 /\ log = <<>>
            \\Next ==
            \\  /\ x < 4
            \\  /\ x' = x + 1
            \\  /\ log' = IF x > 1 THEN <<SumTo(x)>> ELSE log
            \\Inv == TypeOK /\ (Len(log) = 1 => log[1] <= 6)
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n",
            .expect_jit_ok = true,
            .expect_sim_status = .ok,
            .has_host = true,
        },
        // 4. Invariant violation -> declines cleanly for default trace rendering.
        .{
            .tla =
            \\---- MODULE A64InvFail ----
            \\EXTENDS Integers
            \\VARIABLES f
            \\TypeOK == f \in [1..2 -> 0..3]
            \\Init == f = [k \in {1, 2} |-> 0]
            \\Next == f' = [f EXCEPT ![1] = (f[1] + 1) % 4]
            \\Bad == TypeOK /\ f[1] < 3
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT Bad\n",
            .expect_jit_ok = false,
            .expect_sim_status = .invariant,
        },
        // 5. Deadlock -> declines cleanly for default trace rendering.
        .{
            .tla =
            \\---- MODULE A64Deadlock ----
            \\EXTENDS Integers
            \\VARIABLES f
            \\TypeOK == f \in [1..2 -> 0..2]
            \\Init == f = [k \in {1, 2} |-> 0]
            \\Next == f[1] < 2 /\ f' = [f EXCEPT ![1] = f[1] + 1]
            \\====
            ,
            .cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n",
            .expect_jit_ok = false,
            .expect_sim_status = .deadlock,
        },
    };

    for (cases) |tc| {
        var loaded: gpu_ir.LoadedEnv = undefined;
        try loaded.load_buffers(gpa, io, tc.tla, tc.cfg);
        defer loaded.deinit(gpa);
        const opts: types.CheckOptions = .{ .workers = 2 };
        const out = try aot.try_run_jit(gpa, &loaded.env, opts);
        if (tc.expect_jit_ok) {
            if (out == .declined) {
                std.debug.print("unexpected aarch64 JIT decline: {s}\n", .{out.declined});
                return error.TestUnexpectedResult;
            }
            var got = out.checked;
            defer got.deinit(gpa);
            try testing.expectEqual(types.CheckStatus.ok, got.status);
            if (!tc.has_host) {
                try testing.expectEqual(types.SubTier.jit_pure, got.perf.subtier);
                var diag: gpu_ir.LowerDiag = .{};
                var prog = try gpu_ir.lower_env(gpa, &loaded.env, opts, &diag);
                defer prog.deinit(gpa);
                const sim = try gpu_sim.run_sim(gpa, &prog, .{
                    .check_deadlock = prog.check_deadlock,
                });
                try testing.expectEqual(tc.expect_sim_status, sim.status);
                try testing.expectEqual(sim.distinct, got.distinct);
                try testing.expectEqual(sim.generated, got.generated);
                try testing.expectEqual(sim.depth, got.depth);
            } else {
                try testing.expectEqual(types.SubTier.jit_host_rt, got.perf.subtier);
                try testing.expectEqual(@as(u64, 5), got.distinct);
            }
        } else {
            try testing.expect(out == .declined);
            var diag: gpu_ir.LowerDiag = .{};
            var prog = try gpu_ir.lower_env(gpa, &loaded.env, opts, &diag);
            defer prog.deinit(gpa);
            const sim = try gpu_sim.run_sim(gpa, &prog, .{
                .check_deadlock = prog.check_deadlock,
            });
            try testing.expectEqual(tc.expect_sim_status, sim.status);
        }
    }
}

test "gpu_jit_a64: seq_copy, dynamic ops, emit_mult, nested loops, implied viol, jtab codegen" {
    const testing = std.testing;
    const gpa = testing.allocator;

    // 1. Codegen verification (runs on all hosts): NEON popcnt, PC-rel jump table vs bsearch.
    const ops_pop = [_]GpuOp{ .{ .push = 10 }, .{ .push = 20 }, .int_add, .set_card };
    var p_enc = test_base_prog(.w64, 8, .{ 0xFF, 0, 0, 0, 0, 0, 0, 0 });
    p_enc.ops = &ops_pop;
    var c: Compiler = .{ .gpa = gpa, .prog = &p_enc, .lanes = 1, .a = Asm.init(gpa) };
    defer c.deinit();
    const pop_off = try c.compile_pred(.{ .start = 0, .len = ops_pop.len });
    const pop_words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, c.a.buf.items[pop_off..]));
    try testing.expect(std.mem.indexOfScalar(u32, pop_words, 0x0E205800) != null); // cnt v0.8b
    try testing.expect(std.mem.indexOfScalar(u32, pop_words, 0x0E31B800) != null); // addv b0

    const dummy_off = c.a.pos();
    try c.a.ret();
    const act_offs = [_]u32{ dummy_off, dummy_off, dummy_off, dummy_off, dummy_off };
    var fails: std.ArrayList(u32) = .empty;
    defer fails.deinit(gpa);
    const dense = [_]ValCase{
        .{ .val = 2, .lo = 0, .hi = 1 },
        .{ .val = 3, .lo = 1, .hi = 2 },
        .{ .val = 4, .lo = 2, .hi = 3 },
        .{ .val = 5, .lo = 3, .hi = 4 },
    };
    const jt_start = c.a.pos();
    try lower_tape.emit_val_dispatch(Compiler, &c, &act_offs, &dense, &fails);
    const jt_words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, c.a.buf.items[jt_start..]));
    try testing.expect(std.mem.indexOfScalar(u32, jt_words, 0xD61F0040) != null); // br x2

    const sparse = [_]ValCase{
        .{ .val = 1, .lo = 0, .hi = 1 },
        .{ .val = 1000, .lo = 1, .hi = 2 },
        .{ .val = 2000, .lo = 2, .hi = 3 },
        .{ .val = 3000, .lo = 3, .hi = 4 },
        .{ .val = 4000, .lo = 4, .hi = 5 },
    };
    const bs_start = c.a.pos();
    try lower_tape.emit_val_dispatch(Compiler, &c, &act_offs, &sparse, &fails);
    const bs_words: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, c.a.buf.items[bs_start..]));
    try testing.expect(std.mem.indexOfScalar(u32, bs_words, 0xD61F0040) == null);

    if (comptime !supported) return;

    // 2. Execute nested loops (outer .all slot 0, inner .any slot 1, local 2 shadowing/restore),
    // test_mask_any/all/none, read_next_bit, dynamic seq_index.
    const nested_ops = [_]GpuOp{
        .{ .push = 99 }, // 0
        .{ .store_local = 2 }, // 1: outer local 2 = 99
        .{ .push = 1 }, // 2
        .{ .push = 3 }, // 3
        .{ .loop_int = .{ .mode = .all, .slot = 0, .end = 17 } }, // 4: x \in 1..3
        .{ .load_local = 0 }, // 5
        .{ .store_local = 2 }, // 6: shadow local 2 inside outer loop
        .{ .push = 1 }, // 7
        .{ .push = 3 }, // 8
        .{ .loop_int = .{ .mode = .any, .slot = 1, .end = 16 } }, // 9: y \in 1..3
        .{ .load_local = 2 }, // 10
        .{ .load_local = 1 }, // 11
        .int_add, // 12
        .{ .push = 4 }, // 13: x + y == 4
        .eq, // 14
        .loop_end, // 15
        .loop_end, // 16
        .{ .jump_if_false = 22 }, // 17
        .{ .load_local = 2 }, // 18: outer local 2 MUST be restored to 99!
        .{ .push = 99 }, // 19
        .eq, // 20
        .{ .jump = 23 }, // 21
        .{ .push = 0 }, // 22
    };
    const r_nest = try th.test_run_pred_ops(gpa, &nested_ops, &.{}, gpu_ir.word_zero, null);
    try testing.expectEqual(@as(c_int, 0), r_nest.status);
    try testing.expectEqual(@as(u32, 1), r_nest.ok);

    // 3. seq_copy, patch_field, or_bit/clear_bit/patch_bit_set/clear/dyn, write_zero_mask,
    // copy_unchanged, mark_assigned, emit_state_mult (0 and 3), and implied action violation!
    const seq_l: ir.Sequence = .{
        .len = .{ .offset = 0, .width = 2, .max_code = 2 },
        .first = .{ .offset = 2, .width = 3, .max_code = 7, .int_base = 0 },
        .capacity = 2,
    };
    // Bits: 0..7 = seq, 8 = flagA, 9 = flagB, 10..11 = tag.
    const act_ops = [_]GpuOp{
        .{ .seq_copy = .{ .from = .{ .layout = 0 }, .to = 0 } },
        .{ .write_zero_mask = .{ 0xF00, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .patch_bit_set = 8 },
        .{ .patch_bit_clear = 8 },
        .{ .push = 9 },
        .patch_bit_set_dyn,
        .{ .push = 2 },
        .{ .patch_field = .{ .offset = 10, .width = 2, .max_code = 3 } },
        .{ .mark_assigned = 0 },
        .{ .read_next_bit = 9 },
        .guard_bail_if_false,
        .{ .push = 0 },
        .emit_state_mult, // mult == 0 -> must not emit
        .{ .push = 3 },
        .emit_state_mult, // mult == 3 -> emits with generated += 3
    };
    // Implied action requiring next bit 9 == 0 -> violated when bit 9 becomes 1!
    const impl_ops = [_]GpuOp{ .{ .read_next_bit = 9 }, .bool_not };
    const all_ops = act_ops ++ impl_ops;
    const seqs = [_]ir.Sequence{seq_l};
    const acts = [_]gpu_ir.GpuAction{.{
        .ops = .{ .start = 0, .len = act_ops.len },
        .action_id = 0,
    }};
    const impls = [_]ir.Range{.{ .start = act_ops.len, .len = impl_ops.len }};
    const init_s = [_]WordVal{.{ 0x1, 0, 0, 0, 0, 0, 0, 0 }}; // seq = <<0>>
    var prog = test_base_prog(.w64, 12, .{ 0xFFF, 0, 0, 0, 0, 0, 0, 0 });
    prog.required_assignments = 1;
    prog.init_states = &init_s;
    prog.ops = &all_ops;
    prog.sequences = &seqs;
    prog.actions = &acts;
    prog.implied_actions = &impls;

    const jit_r = try test_run_jit_bfs(gpa, &prog, false, null, null);
    const sim_r = try gpu_sim.run_sim(gpa, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(aot.status_violation, jit_r.status);
    try testing.expectEqual(aot.viol_implied, jit_r.viol_kind);
    try testing.expectEqual(types.CheckStatus.action_property, sim_r.status);
    try testing.expectEqual(sim_r.generated, jit_r.generated);
}

test "gpu_jit_a64: native sym_fn matches canonicalize_lanes across composite fields and seqs" {
    if (comptime !supported) return;
    const testing = std.testing;
    const gpa = testing.allocator;

    // 4-lane (w256) program with total_bits = 140 (active_lanes = 3, lane 3 must be zeroed):
    //   [0..1]: 2-bit enum (domain 0..2, swaps 1 <-> 2; raw=3 must bail)
    //   [2..4]: 3-bit subset (swaps bit 2 <-> bit 4, bit 3 fixed)
    //   [5..7]: 3-bit invariant counter
    //   [8..15]: seq (2-bit len cap 2, stride 2, 2-bit enum elem swaps 1 <-> 2)
    //   [62..65]: 4-bit field crossing lane 0 -> lane 1, copied to [68..71] and vice versa
    //   [128..131]: 4-bit full-width enum on lane 2
    const maps_arr = [_]u16{
        0, 2, 1, // table_start=0: domain 3 enum swap 1<->2
        4, 3, 2, // map_start=3: 3-bit subset swap 2<->4
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, // table_start=6: 4-bit full enum
    };
    const seq_body = [_]jrt.SymInstr{.{ .map_enum = .{
        .src_off = 10,
        .dst_off = 10,
        .width = 2,
        .table_start = 0,
        .domain_len = 3,
    } }};
    const instrs = [_]jrt.SymInstr{
        .{ .map_enum = .{
            .src_off = 0,
            .dst_off = 0,
            .width = 2,
            .table_start = 0,
            .domain_len = 3,
        } },
        .{ .map_subset = .{ .src_off = 2, .len = 3, .map_start = 3 } },
        .{ .map_seq = .{
            .src_len_off = 8,
            .dst_len_off = 8,
            .len_width = 2,
            .capacity = 2,
            .stride = 2,
            .body_start = 0,
            .body_len = 1,
        } },
        .{ .copy_field = .{ .src_off = 62, .dst_off = 68, .width = 4 } },
        .{ .copy_field = .{ .src_off = 68, .dst_off = 62, .width = 4 } },
        .{ .map_enum = .{
            .src_off = 128,
            .dst_off = 128,
            .width = 4,
            .table_start = 6,
            .domain_len = 16,
        } },
    };
    var sym: jrt.JitSym = .{
        .perm_count = 1,
        .perm_inv = @splat(@splat(0)),
        .perm_ranges = @splat(.{}),
        .instrs = &instrs,
        .seq_body = &seq_body,
        .maps = &maps_arr,
    };
    sym.perm_inv[0][0] = 0b111 << 5;
    sym.perm_ranges[0] = .{ .start = 0, .len = instrs.len };

    const prog = test_base_prog(.w256, 140, .{ std.math.maxInt(u64), 0xFFF, 0xFFF, 0, 0, 0, 0, 0 });
    var c: Compiler = .{ .gpa = gpa, .prog = &prog, .lanes = 4, .a = Asm.init(gpa) };
    defer c.deinit();
    const off = (try c.compile_sym_canon(&sym)) orelse return error.TestUnexpectedResult;
    const mem = alloc_exec_mem(c.a.buf.items) orelse return error.TestUnexpectedResult;
    defer free_exec_mem(mem.ptr, mem.len);
    const sf: jrt.SymCanonFn = @ptrFromInt(@intFromPtr(mem.ptr) + off);

    const cases = [_][4]u64{
        .{
            2 | (@as(u64, 0b100) << 2) | (@as(u64, 5) << 5) |
                (@as(u64, 2) << 8) | (@as(u64, 2) << 10) | (@as(u64, 1) << 12) |
                (@as(u64, 0b11) << 62),
            0b10 | (@as(u64, 0b0101) << 4),
            13,
            0,
        },
        .{
            1 | (@as(u64, 0b001) << 2) | (@as(u64, 3) << 5) | (@as(u64, 0) << 8),
            @as(u64, 0b1010) << 4,
            0,
            0,
        },
        .{
            0 | (@as(u64, 0b010) << 2) | (@as(u64, 1) << 8) | (@as(u64, 2) << 10),
            0b01 | (@as(u64, 0b1111) << 4),
            8,
            0,
        },
    };
    for (cases) |st| {
        var ref: [4]u64 = .{ 9, 9, 9, 9 };
        var got: [4]u64 = .{ 9, 9, 9, 9 };
        const ref_ok = jrt.canonicalize_lanes(4, &sym, &st, &ref);
        const got_ok = sf(&st, &got, sym.maps.ptr) != 0;
        try testing.expectEqual(ref_ok, got_ok);
        try testing.expectEqual(ref, got);
    }

    // Out-of-domain enum (raw=3) and seq len (3 > cap=2) must bail (return 0).
    const bad_enum = [4]u64{ 3, 0, 0, 0 };
    var out_bad: [4]u64 = undefined;
    try testing.expectEqual(@as(u32, 0), sf(&bad_enum, &out_bad, sym.maps.ptr));
    const bad_len = [4]u64{ @as(u64, 3) << 8, 0, 0, 0 };
    try testing.expectEqual(@as(u32, 0), sf(&bad_len, &out_bad, sym.maps.ptr));
}

test "gpu_jit_a64: pop_count matches word_popcount on w32, w64, w256" {
    if (comptime !supported) return error.SkipZigTest;
    const testing = std.testing;
    const f = std.math.maxInt(u64);
    const hi: u64 = @as(u64, 1) << 63;
    const all: WordVal = .{ f, f, f, f, 0, 0, 0, 0 };
    const cases = [_]struct { k: gpu_ir.WordKind, b: u32, cur: WordVal, m: WordVal }{
        .{ .k = .w32, .b = 31, .cur = all, .m = gpu_ir.word_zero },
        .{ .k = .w32, .b = 31, .cur = all, .m = .{ 0xFFFF_FFFF_0000_0000, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .k = .w32, .b = 31, .cur = all, .m = all },
        .{ .k = .w64, .b = 63, .cur = all, .m = gpu_ir.word_zero },
        .{ .k = .w64, .b = 63, .cur = all, .m = .{ hi, 0, 0, 0, 0, 0, 0, 0 } },
        .{ .k = .w64, .b = 63, .cur = all, .m = all },
        .{ .k = .w256, .b = 255, .cur = all, .m = .{ 0, 0, 0, hi, 0, 0, 0, 0 } },
        .{ .k = .w256, .b = 255, .cur = all, .m = .{ f, 0, hi | 3, hi, 0, 0, 0, 0 } },
        .{ .k = .w256, .b = 255, .cur = all, .m = all },
    };
    for (cases) |tc| {
        const want = gpu_ir.word_popcount(tc.k, tc.cur, tc.m);
        const ops = [_]GpuOp{
            .{ .pop_count = tc.m }, .{ .push = want }, .eq, .{ .pop_count = tc.m }, .drop,
        };
        var p = test_base_prog(tc.k, tc.b, .{ 1, 0, 0, 0, 0, 0, 0, 0 });
        p.ops = &ops;
        p.actions = &.{.{ .ops = .{ .start = 3, .len = 2 }, .action_id = 0 }};
        p.invariants = &.{.{ .name = "P", .ops = .{ .start = 0, .len = 3 } }};
        try testing.expectEqual(@as(?[]const u8, null), program_decline_reason(&p));
        const r = try th.test_eval_pred(testing.allocator, &p, &tc.cur, null);
        try testing.expectEqual(@as(c_int, 0), r.status);
        try testing.expectEqual(@as(u32, 1), r.ok);
    }
}
