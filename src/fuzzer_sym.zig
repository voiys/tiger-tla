//! Mode C fuzzer: `--symbolic` checks against the explicit engine.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const pipeline = tiger_tla.pipeline;
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Writer = std.Io.Writer;
const fuzzer_plan = @import("fuzzer_plan.zig");

const Buffers = fuzzer_plan.Buffers;
const Config = fuzzer_plan.Config;

// ==================================================================== Mode C (--symbolic) fuzzing

const sym_depth_fuzz: u32 = 16;

const SymFamily = enum(u8) {
    counters,
    transfer,
    record_fcn,
    constraint_trap,
};

const SymCase = struct {
    seed: u64,
    family: SymFamily,
    check_deadlock: bool,
    tla: []const u8,
    cfg: []const u8,
};

pub const SymFuzzStats = struct {
    cases: u32 = 0,
    ok_proved: u32 = 0,
    ok_bounded: u32 = 0,
    inv_found: u32 = 0,
    dl_found: u32 = 0,
    max_k_proved: u32 = 0,

    fn record(self: *SymFuzzStats, s: *const types.CheckResult) void {
        assert(s.symbolic_active);
        assert(s.status == .ok or s.status == .invariant or s.status == .deadlock);
        self.cases += 1;
        switch (s.status) {
            .ok => {
                if (s.symbolic_proved) {
                    self.ok_proved += 1;
                    self.max_k_proved = @max(self.max_k_proved, s.symbolic_k);
                } else {
                    self.ok_bounded += 1;
                }
            },
            .invariant => self.inv_found += 1,
            .deadlock => self.dl_found += 1,
            else => unreachable,
        }
    }
};

pub fn generate_sym_case(bufs: *Buffers, seed: u64) Writer.Error!SymCase {
    assert(bufs.tla.len >= 4096);
    assert(bufs.cfg.len >= 256);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const n_fam = @typeInfo(SymFamily).@"enum".field_names.len;
    const fam: SymFamily = @fromBackingInt(@intCast(seed % n_fam));
    var tw = Writer.fixed(&bufs.tla);
    var cw = Writer.fixed(&bufs.cfg);
    const check_dl = switch (fam) {
        .counters => try emit_sym_counters(rng, &tw, &cw),
        .transfer => try emit_sym_transfer(rng, &tw, &cw),
        .record_fcn => try emit_sym_record_fcn(rng, &tw, &cw),
        .constraint_trap => try emit_sym_constraint(rng, &tw, &cw),
    };
    assert(tw.end > 0);
    assert(cw.end > 0);
    return .{
        .seed = seed,
        .family = fam,
        .check_deadlock = check_dl,
        .tla = tw.buffered(),
        .cfg = cw.buffered(),
    };
}

pub fn write_check_deadlock(cw: *Writer, check_dl: bool) Writer.Error!void {
    assert(cw.end > 0);
    assert(cw.end <= cw.buffer.len);
    try cw.print("CHECK_DEADLOCK {s}\n", .{if (check_dl) "TRUE" else "FALSE"});
}

/// Closes the spec text and completes the config with `cfg_head` and the deadlock switch.
fn finish_spec(tw: *Writer, cw: *Writer, cfg_head: []const u8, check_dl: bool) Writer.Error!bool {
    assert(tw.end > 0);
    assert(cfg_head.len > 0);
    try tw.writeAll("====\n");
    try cw.writeAll(cfg_head);
    try write_check_deadlock(cw, check_dl);
    return check_dl;
}

fn emit_sym_counters(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!bool {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const hi_x = rng.intRangeAtMost(i32, 2, 6);
    const hi_y = rng.intRangeAtMost(i32, 2, 5);
    const saturates = rng.boolean();
    const has_bug = rng.uintLessThan(u8, 3) == 0;
    const check_dl = rng.boolean();
    const bug_target = rng.intRangeAtMost(i32, 0, hi_x);
    try tw.writeAll("---- MODULE FuzzSym ----\nEXTENDS Integers\nVARIABLES x, y, flag, st\n");
    try tw.writeAll("Init == x = 0 /\\ y = 0 /\\ flag = FALSE /\\ st = \"a\"\n");
    if (saturates) {
        try tw.print(
            "StepX == x < {d} /\\ x' = x + 1 /\\ y' = y /\\ flag' = ~flag /\\ st' = st\n",
            .{hi_x},
        );
        try tw.print(
            "StepY == y < {d} /\\ y' = y + 1 /\\ x' = x /\\ flag' = flag /\\ st' = \"b\"\n",
            .{hi_y},
        );
    } else {
        try tw.print(
            "StepX == x' = (x + 1) % {d} /\\ y' = y /\\ flag' = ~flag /\\ st' = st\n",
            .{hi_x + 1},
        );
        try tw.print(
            "StepY == y' = (IF y < {d} THEN y + 1 ELSE 0) /\\ x' = x /\\ flag' = flag /\\ " ++
                "st' = (IF st = \"a\" THEN \"b\" ELSE \"a\")\n",
            .{hi_y},
        );
    }
    try tw.writeAll("Next == StepX \\/ StepY\n");
    if (has_bug) {
        try tw.print("Inv == ~(x = {d} /\\ y = {d})\n", .{ bug_target, @min(hi_y, 2) });
    } else {
        try tw.print(
            "Inv == x >= 0 /\\ x <= {d} /\\ y >= 0 /\\ y <= {d} /\\ st \\in {{\"a\", \"b\"}}\n",
            .{ hi_x, hi_y },
        );
    }
    return finish_spec(tw, cw, "INIT Init\nNEXT Next\nINVARIANT Inv\n", check_dl);
}

fn emit_sym_transfer(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!bool {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const total = rng.intRangeAtMost(i32, 4, 12);
    const step_cap = rng.intRangeAtMost(i32, 1, @divTrunc(total, 2));
    const has_bug = rng.uintLessThan(u8, 3) == 0;
    const stutter = rng.boolean();
    const check_dl = rng.boolean();
    try tw.writeAll("---- MODULE FuzzSym ----\nEXTENDS Integers\nVARIABLES a, b\n");
    try tw.print("Init == a = {d} /\\ b = 0\n", .{total});
    try tw.print(
        "Transfer(d) == d <= {d} /\\ d <= a /\\ a' = a - d /\\ b' = b + d\n",
        .{step_cap},
    );
    if (stutter) {
        try tw.print(
            "Next == (\\E d \\in 1..{d} : Transfer(d)) \\/ UNCHANGED <<a, b>>\n",
            .{total},
        );
    } else {
        try tw.print("Next == \\E d \\in 1..{d} : Transfer(d)\n", .{total});
    }
    if (has_bug) {
        try tw.print("Inv == b < {d}\n", .{rng.intRangeAtMost(i32, 1, total)});
    } else {
        try tw.print("Inv == a >= 0 /\\ b >= 0 /\\ a + b = {d}\n", .{total});
    }
    return finish_spec(tw, cw, "INIT Init\nNEXT Next\nINVARIANT Inv\n", check_dl);
}

fn emit_sym_record_fcn(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!bool {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const cap = rng.intRangeAtMost(i32, 2, 4);
    const has_bug = rng.uintLessThan(u8, 3) == 0;
    const check_dl = rng.boolean();
    const bug_sum = rng.intRangeAtMost(i32, 1, cap * 2);
    try tw.writeAll("---- MODULE FuzzSym ----\nEXTENDS Integers, Sequences\nVARIABLES r, f\n");
    try tw.writeAll("Init == r = [c |-> 0, ok |-> TRUE] /\\ f = [i \\in 1..2 |-> 0]\n");
    try tw.print(
        "Bump(i) ==\n" ++
            "    LET nxt == (r.c + 1) % {d}\n" ++
            "    IN /\\ f[i] < {d}\n" ++
            "       /\\ r' = [r EXCEPT !.c = nxt, !.ok = (nxt \\div 2) <= {d}]\n" ++
            "       /\\ f' = [f EXCEPT ![i] = @ + 1]\n",
        .{ cap + 1, cap, cap },
    );
    if (rng.boolean()) {
        try tw.writeAll("Next == (\\E i \\in 1..2 : Bump(i)) \\/ UNCHANGED <<r, f>>\n");
    } else {
        try tw.writeAll("Next == \\E i \\in 1..2 : Bump(i)\n");
    }
    if (has_bug) {
        try tw.print("Inv == f[1] + f[2] < {d}\n", .{bug_sum});
    } else {
        try tw.print(
            "Inv == r.ok /\\ r.c >= 0 /\\ r.c <= {d} /\\ f[1] <= {d} /\\ f[2] <= {d}\n",
            .{ cap, cap, cap },
        );
    }
    return finish_spec(tw, cw, "INIT Init\nNEXT Next\nINVARIANT Inv\n", check_dl);
}

fn emit_sym_constraint(rng: Random, tw: *Writer, cw: *Writer) Writer.Error!bool {
    assert(tw.end == 0);
    assert(cw.end == 0);
    const bound = rng.intRangeAtMost(i32, 2, 5);
    const trap = rng.boolean();
    const check_dl = rng.boolean();
    try tw.writeAll("---- MODULE FuzzSym ----\nEXTENDS Integers\nVARIABLES x, m\n");
    try tw.writeAll("Init == x = 0 /\\ m = 0\n");
    try tw.print(
        "Next ==\n" ++
            "    \\/ (m = 0 /\\ x' = x + 1 /\\ m' = 0)\n" ++
            "    \\/ (m = 1 /\\ x' = x /\\ m' = 2)\n" ++
            "    \\/ (m = 2 /\\ x' = x /\\ m' = 1)\n" ++
            "    \\/ (m = 2 /\\ x' = x /\\ m' = 3)\n" ++
            "C == x < {d}\n",
        .{bound},
    );
    if (trap) {
        try tw.print("Inv == x < {d} /\\ m # 3\n", .{bound});
    } else {
        try tw.print("Inv == x <= {d} /\\ m # 3\n", .{bound});
    }
    return finish_spec(tw, cw, "INIT Init\nNEXT Next\nCONSTRAINT C\nINVARIANT Inv\n", check_dl);
}

pub fn check_sym_case(
    gpa: Allocator,
    io: std.Io,
    case: *const SymCase,
    stats: *SymFuzzStats,
) ?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    var ma = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer ma.deinit(gpa);
    var sy = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .symbolic = true,
        .symbolic_depth = sym_depth_fuzz,
    });
    defer sy.deinit(gpa);
    if (ma.status != .ok and ma.status != .invariant and ma.status != .deadlock) {
        return "unexpected Mode A verdict on generated symbolic spec";
    }
    if (!sy.symbolic_active) return "symbolic_active flag not set";
    if (sy.status != .ok and sy.status != .invariant and sy.status != .deadlock) {
        if (sy.message) |m| std.debug.print("  symbolic msg: {s}\n", .{m});
        return "unexpected --symbolic failure on valid symbolic fragment spec";
    }
    if (ma.status == .ok) {
        if (sy.status != .ok) return "--symbolic false counterexample on safe spec";
    } else {
        if (sy.symbolic_proved) return "--symbolic false k-induction proof on buggy spec";
        if (sy.status == .ok and ma.depth <= sym_depth_fuzz) {
            return "--symbolic missed reachable violation within BMC depth";
        }
        // In TLC/Mode A, an invariant failure on a successor of level `d` reports `depth = d`
        // for a `d + 1`-state trace (`k = d`); a deadlock at level `d` reports `depth = d`
        // (`k = d - 1`). Thus BMC's minimum `symbolic_k` must satisfy `symbolic_k <= ma.depth`.
        if (sy.status != .ok and sy.symbolic_k > ma.depth) {
            return "--symbolic counterexample deeper than Mode A BFS shortest depth";
        }
    }
    stats.record(&sy);
    return null;
}

pub fn fuzz_symbolic(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
) !bool {
    assert(config.symbolic_iters > 0);
    assert(config.symbolic_iters < 1 << 31);
    var stats: SymFuzzStats = .{};
    var index: u32 = 0;
    while (index < config.symbolic_iters) : (index += 1) {
        const case = try generate_sym_case(bufs, config.seed +% index);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const why_opt = check_sym_case(debug.allocator(), io, &case, &stats);
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "Mode C (--symbolic) leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nSYMBOLIC FUZZ FAILURE (seed {d}, {s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), reason, case.tla, case.cfg,
            });
            return false;
        }
    }
    try out.print(
        "symbolic-fuzz: {d} cases from seed {d}: 0 mismatches, 0 false proofs, 0 leaks\n",
        .{ stats.cases, config.seed },
    );
    try out.print(
        "  verdicts: proved-ok {d} (max k={d}), bounded-ok {d}, invariant {d}, deadlock {d}\n",
        .{ stats.ok_proved, stats.max_k_proved, stats.ok_bounded, stats.inv_found, stats.dl_found },
    );
    return true;
}
