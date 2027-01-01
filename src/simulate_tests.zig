//! Unit tests for `simulate.zig`.
const std = @import("std");
const assert = std.debug.assert;
const simulate = @import("simulate.zig");
const simulate_fmt = @import("simulate_fmt.zig");
const types = @import("types.zig");

const testing = std.testing;
const Rng = simulate.Rng;
const SimOptions = simulate.SimOptions;
const SimOutcome = simulate.SimOutcome;
const TestModel = simulate.TestModel;

const counter_tla =
    \\---- MODULE Counter ----
    \\EXTENDS Naturals
    \\VARIABLES x, y
    \\Init == x = 0 /\ y \in {0, 1}
    \\Inc == x < 6 /\ x' = x + 1 /\ y' = y
    \\Flip == y' = 1 - y /\ x' = x
    \\Next == Inc \/ Flip
    \\Small == x < 4
    \\Mono == [][x' >= x]_<<x, y>>
    \\====
;

fn simulate_text(tla: []const u8, cfg: []const u8, opts: SimOptions) !SimOutcome {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    assert(opts.max_depth >= 1);
    const m = try TestModel.create(testing.allocator, tla, cfg);
    defer m.destroy(testing.allocator);
    return simulate.run_general(testing.allocator, testing.io, &m.env, opts);
}

test "simulate: Rng matches everystate's splitmix64 seeding" {
    var r = Rng.init(0, 0);
    // splitmix64 with state 0: after one draw the second output is the reference value
    try testing.expectEqual(@as(u64, 0x6E78_9E6A_A1B9_65F4), r.next());
    var a = Rng.init(42, 7);
    var b = Rng.init(42, 7);
    var c = Rng.init(42, 8);
    var same = true;
    var k: u32 = 0;
    while (k < 16) : (k += 1) {
        const x = a.below(1000);
        try testing.expectEqual(x, b.below(1000));
        if (x != c.below(1000)) same = false;
    }
    try testing.expect(!same);
}

test "simulate: a passing model runs every behaviour to max_depth" {
    const cfg = "INIT Init\nNEXT Next\n";
    var out = try simulate_text(counter_tla, cfg, .{ .seed = 1, .num_traces = 20, .max_depth = 5 });
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, out.result.status);
    try testing.expectEqual(@as(u64, 20), out.stats.traces_completed);
    try testing.expectEqual(@as(u32, 6), out.stats.max_depth_reached);
    try testing.expectEqual(@as(u32, 6), out.stats.avg_depth);
    try testing.expectEqual(@as(u64, 1), out.stats.seed_used);
    try testing.expect(out.stats.states_generated > 20 * 5);
    try testing.expectEqual(out.stats.states_generated, out.result.generated);
}

test "simulate: identical seeds give identical runs, other seeds other traces" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Small\n";
    var a = try simulate_text(counter_tla, cfg, .{ .seed = 99, .num_traces = 50 });
    defer a.deinit(testing.allocator);
    var b = try simulate_text(counter_tla, cfg, .{ .seed = 99, .num_traces = 50 });
    defer b.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, a.result.status);
    try testing.expectEqualStrings(a.result.trace_text.?, b.result.trace_text.?);
    try testing.expectEqual(a.stats.states_generated, b.stats.states_generated);
    try testing.expectEqual(a.stats.traces_completed, b.stats.traces_completed);
    var differs = false;
    var seed: u64 = 100;
    while (seed < 110 and !differs) : (seed += 1) {
        var c = try simulate_text(counter_tla, cfg, .{ .seed = seed, .num_traces = 50 });
        defer c.deinit(testing.allocator);
        differs = c.stats.states_generated != a.stats.states_generated or
            !std.mem.eql(u8, c.result.trace_text.?, a.result.trace_text.?);
    }
    try testing.expect(differs);
}

test "simulate: an invariant violation reports the behaviour without stuttering" {
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Small\n";
    var out = try simulate_text(counter_tla, cfg, .{ .seed = 5, .num_traces = 100 });
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, out.result.status);
    try testing.expectEqual(@as(u8, 12), out.result.exit_code());
    try testing.expectEqualStrings("Small", out.result.violated_name.?);
    try testing.expectEqualStrings("Invariant Small is violated.", out.result.message.?);
    const text = out.result.trace_text.?;
    try testing.expect(std.mem.startsWith(u8, text, "State 1: <Initial predicate>\n/\\ x = 0\n"));
    try testing.expect(std.mem.indexOf(u8, text, "/\\ x = 4\n") != null);
    try testing.expect(std.mem.indexOf(u8, text, "/\\ x = 5\n") == null);
    // Flip changes y, so no two consecutive states are equal; Inc steps are labelled.
    try testing.expect(std.mem.indexOf(u8, text, "<Inc line 5, col 8 to line 5, col") != null);
}

test "simulate: deadlock is a state without successors; off with check_deadlock" {
    const tla =
        \\---- MODULE Dead ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    var out = try simulate_text(tla, cfg, .{ .seed = 3, .num_traces = 5 });
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.deadlock, out.result.status);
    try testing.expectEqual(@as(u8, 11), out.result.exit_code());
    try testing.expectEqualStrings(
        "State 1: <Initial predicate>\nx = 0\n\n" ++
            "State 2: <Next line 5, col 9 to line 5, col 27 of module Dead>\nx = 1\n\n" ++
            "State 3: <Next line 5, col 9 to line 5, col 27 of module Dead>\nx = 2\n\n" ++
            "State 4: <Next line 5, col 9 to line 5, col 27 of module Dead>\nx = 3\n",
        out.result.trace_text.?,
    );
    var off = try simulate_text(tla, cfg, .{ .seed = 3, .num_traces = 5, .check_deadlock = false });
    defer off.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, off.result.status);
    try testing.expectEqual(@as(u64, 5), off.stats.traces_completed);
    try testing.expectEqual(@as(u32, 4), off.stats.max_depth_reached);
}

test "simulate: max_depth, max_states and constraints bound the behaviours" {
    const cfg = "INIT Init\nNEXT Next\nCONSTRAINT Small\n";
    var out = try simulate_text(counter_tla, cfg, .{ .seed = 8, .num_traces = 30, .max_depth = 3 });
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, out.result.status);
    try testing.expectEqual(@as(u32, 4), out.stats.max_depth_reached);
    var deep = try simulate_text(counter_tla, cfg, .{ .seed = 8, .num_traces = 30 });
    defer deep.deinit(testing.allocator);
    // CONSTRAINT x < 4 is not a deadlock: Flip always stays admissible, so no behaviour ends early
    try testing.expectEqual(types.CheckStatus.ok, deep.result.status);
    try testing.expectEqual(@as(u32, simulate.default_depth + 1), deep.stats.max_depth_reached);
    var capped = try simulate_text(counter_tla, cfg, .{ .seed = 8, .max_states = 50 });
    defer capped.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, capped.result.status);
    try testing.expect(capped.stats.states_generated >= 50);
    try testing.expect(capped.stats.states_generated < 60);
}

test "simulate: action properties are checked on every step" {
    const tla =
        \\---- MODULE Down ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 3
        \\Next == x' \in {x - 1, x + 1}
        \\Mono == [][x' >= x]_x
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nPROPERTY Mono\n";
    var out = try simulate_text(tla, cfg, .{ .seed = 11, .num_traces = 10 });
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.action_property, out.result.status);
    try testing.expectEqual(@as(u8, 13), out.result.exit_code());
    try testing.expectEqualStrings("Mono", out.result.violated_name.?);
    try testing.expect(std.mem.endsWith(u8, out.result.trace_text.?, "x = 2\n"));
}

test "simulate: evaluation errors and unsatisfiable Init are runtime errors" {
    const tla =
        \\---- MODULE Bad ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = x + 1
        \\Inv == x \div (1 - x) >= 0
        \\NoInit == x = 0 /\ x = 1
        \\====
    ;
    var out = try simulate_text(tla, "INIT Init\nNEXT Next\nINVARIANT Inv\n", .{ .seed = 1 });
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, out.result.status);
    try testing.expectEqual(types.eval_code_invariant, out.result.eval_code);
    try testing.expect(std.mem.startsWith(u8, out.result.message.?, "Evaluating invariant Inv"));
    try testing.expect(std.mem.endsWith(u8, out.result.trace_text.?, "x = 1\n"));
    var none_init = try simulate_text(tla, "INIT NoInit\nNEXT Next\n", .{ .seed = 1 });
    defer none_init.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, none_init.result.status);
    try testing.expectEqualStrings(
        "There is no state satisfying the initial state predicate.",
        none_init.result.message.?,
    );
}

test "simulate: trace_file writes one TLA+ module per behaviour" {
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd_path = try std.fmt.allocPrint(testing.allocator, ".zig-cache/tmp/{s}/sim", .{
        tmp.sub_path,
    });
    defer testing.allocator.free(cwd_path);
    const cfg = "INIT Init\nNEXT Next\n";
    const opts: SimOptions = .{
        .seed = 2,
        .num_traces = 2,
        .max_depth = 2,
        .trace_file = cwd_path,
    };
    var out = try simulate_text(counter_tla, cfg, opts);
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, out.result.status);
    const got = try tmp.dir.readFileAlloc(testing.io, "sim_0_1", testing.allocator, .limited(4096));
    defer testing.allocator.free(got);
    try testing.expect(std.mem.startsWith(u8, got, "---------------- MODULE sim_0_1 ----"));
    try testing.expect(std.mem.indexOf(u8, got, "\\* <Initial predicate>\nSTATE_1 == \n") != null);
    try testing.expect(std.mem.indexOf(u8, got, "STATE_3 == \n") != null);
    const footer = "\n=================================================\n";
    try testing.expect(std.mem.endsWith(u8, got, footer));
}

test "simulate: 100-seed differential parity between compiled/packed and AST paths" {
    const tla =
        \\---- MODULE Parity ----
        \\EXTENDS Integers
        \\VARIABLES f, phase, cnt
        \\Init == /\ f = [i \in 1..3 |-> 0]
        \\        /\ phase = "a"
        \\        /\ cnt = 0
        \\StepF(i) == /\ f[i] < 4
        \\            /\ f' = [f EXCEPT ![i] = (@ + 1) % 5]
        \\            /\ cnt' = cnt + 1
        \\            /\ UNCHANGED phase
        \\Flip == /\ phase' = IF phase = "a" THEN "b" ELSE "a"
        \\        /\ UNCHANGED <<f, cnt>>
        \\Next == (\E i \in 1..3 : StepF(i)) \/ Flip
        \\Inv == (\A i \in 1..3 : f[i] < 5) /\ cnt < 10
        \\Con == cnt <= 12
        \\Mono == [][cnt' >= cnt]_<<f, phase, cnt>>
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCONSTRAINT Con\nPROPERTY Mono\n";
    const m_fast = try TestModel.create(testing.allocator, tla, cfg);
    defer m_fast.destroy(testing.allocator);
    const m_ast = try TestModel.create(testing.allocator, tla, cfg);
    defer m_ast.destroy(testing.allocator);
    var seed: u64 = 1;
    while (seed <= 100) : (seed += 1) {
        const opts_fast: SimOptions = .{
            .seed = seed,
            .num_traces = 4,
            .max_depth = 15,
            .use_compiled = true,
        };
        const opts_ast: SimOptions = .{
            .seed = seed,
            .num_traces = 4,
            .max_depth = 15,
            .use_compiled = false,
        };
        var a = try simulate.run_general(testing.allocator, testing.io, &m_fast.env, opts_fast);
        defer a.deinit(testing.allocator);
        var b = try simulate.run_general(testing.allocator, testing.io, &m_ast.env, opts_ast);
        defer b.deinit(testing.allocator);
        try testing.expectEqual(b.result.status, a.result.status);
        try testing.expectEqual(b.stats.states_generated, a.stats.states_generated);
        try testing.expectEqual(b.stats.traces_completed, a.stats.traces_completed);
        try testing.expectEqual(b.stats.max_depth_reached, a.stats.max_depth_reached);
        try testing.expectEqual(b.stats.avg_depth, a.stats.avg_depth);
        if (b.result.trace_text) |bt| {
            try testing.expectEqualStrings(bt, a.result.trace_text.?);
        } else {
            try testing.expect(a.result.trace_text == null);
        }
    }
}

test "simulate: parallel workers determinism and violation detection" {
    const ok_cfg = "INIT Init\nNEXT Next\n";
    const par_opts: SimOptions = .{ .seed = 17, .num_traces = 40, .max_depth = 12, .workers = 4 };
    var p1 = try simulate_text(counter_tla, ok_cfg, par_opts);
    defer p1.deinit(testing.allocator);
    var p2 = try simulate_text(counter_tla, ok_cfg, par_opts);
    defer p2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, p1.result.status);
    try testing.expectEqual(p1.stats.traces_completed, p2.stats.traces_completed);
    try testing.expectEqual(@as(u64, 40), p1.stats.traces_completed);
    try testing.expectEqual(p1.stats.states_generated, p2.stats.states_generated);
    try testing.expectEqual(p1.stats.max_depth_reached, p2.stats.max_depth_reached);
    try testing.expectEqual(p1.stats.avg_depth, p2.stats.avg_depth);

    const bad_cfg = "INIT Init\nNEXT Next\nINVARIANT Small\n";
    var bad = try simulate_text(
        counter_tla,
        bad_cfg,
        .{ .seed = 5, .num_traces = 80, .max_depth = 40, .workers = 4 },
    );
    defer bad.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, bad.result.status);
    try testing.expectEqualStrings("Small", bad.result.violated_name.?);
    try testing.expect(std.mem.indexOf(u8, bad.result.trace_text.?, "/\\ x = 4\n") != null);
}

test "simulate: lazy action eval never masks runtime error in untried action" {
    const tla =
        \\---- MODULE UntriedErr ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Good == x' = x + 1
        \\Boom == x' = x \div 0
        \\Next == Good \/ Boom
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\n";
    var out = try simulate_text(tla, cfg, .{ .seed = 1, .num_traces = 5, .max_depth = 5 });
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, out.result.status);
}

test "simulate: mid-trace shape change degrades cleanly with exact AST parity" {
    const tla =
        \\---- MODULE ShapeShift ----
        \\EXTENDS Sequences, Integers
        \\VARIABLES q, x
        \\Init == q = <<1, 2>> /\ x = 0
        \\Grow == Len(q) < 4 /\ q' = Append(q, x) /\ x' = x + 1
        \\Reset == Len(q) >= 4 /\ q' = <<1, 2>> /\ x' = x
        \\Next == Grow \/ Reset
        \\Inv == Len(q) <= 4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var fast = try simulate_text(
        tla,
        cfg,
        .{ .seed = 42, .num_traces = 12, .max_depth = 10, .use_compiled = true },
    );
    defer fast.deinit(testing.allocator);
    var ast_ref = try simulate_text(
        tla,
        cfg,
        .{ .seed = 42, .num_traces = 12, .max_depth = 10, .use_compiled = false },
    );
    defer ast_ref.deinit(testing.allocator);
    try testing.expectEqual(ast_ref.result.status, fast.result.status);
    try testing.expectEqual(ast_ref.stats.states_generated, fast.stats.states_generated);
    try testing.expectEqual(ast_ref.stats.traces_completed, fast.stats.traces_completed);
    try testing.expectEqual(ast_ref.stats.max_depth_reached, fast.stats.max_depth_reached);
}

test "simulate: gated stats hashing and TLCGet detection" {
    const cfg = "INIT Init\nNEXT Next\n";
    const pure_m = try TestModel.create(testing.allocator, counter_tla, cfg);
    defer pure_m.destroy(testing.allocator);
    try testing.expect(!simulate_fmt.ast_uses_tlc_get(&pure_m.env));

    const tlc_tla =
        \\---- MODULE TlcGetProbe ----
        \\EXTENDS Integers, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = (x + 1) % 3
        \\Inv == TLCGet("stats").generated >= 0
        \\====
    ;
    const tlc_m = try TestModel.create(
        testing.allocator,
        tlc_tla,
        "INIT Init\nNEXT Next\nINVARIANT Inv\n",
    );
    defer tlc_m.destroy(testing.allocator);
    try testing.expect(simulate_fmt.ast_uses_tlc_get(&tlc_m.env));
    var out = try simulate.run_general(
        testing.allocator,
        testing.io,
        &tlc_m.env,
        .{ .seed = 1, .num_traces = 5, .max_depth = 5, .stats = false },
    );
    defer out.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, out.result.status);
}
