//! Unit tests for `simulate.zig`.
const std = @import("std");
const assert = std.debug.assert;
const simulate = @import("simulate.zig");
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
