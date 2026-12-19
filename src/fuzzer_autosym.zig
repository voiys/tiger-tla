//! Auto-symmetry fuzzer: reduced checks against unreduced baselines.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const pipeline = tiger_tla.pipeline;
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Writer = std.Io.Writer;
const fuzzer_plan = @import("fuzzer_plan.zig");

const Buffers = fuzzer_plan.Buffers;
const Config = fuzzer_plan.Config;

// ==================================================================== Auto-symmetry VOPR parity

const AutoSymFamily = enum(u8) {
    sym_one_block,
    sym_two_blocks,
    sym_with_sentinel_and_int,
    asym_pinned_leader,
    asym_breaker_op,
    sym_cex_replay,
};

const auto_sym_family_count = @typeInfo(AutoSymFamily).@"enum".field_names.len;

const AutoSymCase = struct {
    seed: u64,
    family: AutoSymFamily,
    expect_active: bool,
    diff_trace: bool,
    tla: []const u8,
    cfg: []const u8,
};

pub const AutoSymStats = struct {
    cases: u32 = 0,
    active: u32 = 0,
    fallback: u32 = 0,
    ok_cases: u32 = 0,
    inv_cases: u32 = 0,
    deadlock_cases: u32 = 0,
    max_ratio: f64 = 1.0,
    ratio_log_sum: f64 = 0.0,
    ratio_count: u32 = 0,
};

pub fn write_model_set(w: *Writer, prefix: []const u8, count: u8) !void {
    assert(prefix.len > 0);
    assert(count >= 2);
    assert(count <= 6);
    try w.writeAll("{");
    var i: u8 = 0;
    while (i < count) : (i += 1) {
        if (i > 0) try w.writeAll(", ");
        try w.print("{s}{d}", .{ prefix, i + 1 });
    }
    try w.writeAll("}");
}

pub fn generate_auto_sym_case(bufs: *Buffers, seed: u64) !AutoSymCase {
    assert(bufs.tla.len >= 4096);
    assert(bufs.cfg.len >= 256);
    var prng = Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const fam: AutoSymFamily = @fromBackingInt(@intCast(seed % auto_sym_family_count));
    var tla_w = Writer.fixed(&bufs.tla);
    var cfg_w = Writer.fixed(&bufs.cfg);
    const expect_active = switch (fam) {
        .sym_one_block => try emit_sym_one_block(rng, &tla_w, &cfg_w),
        .sym_two_blocks => try emit_sym_two_blocks(rng, &tla_w, &cfg_w),
        .sym_with_sentinel_and_int => try emit_sym_sentinel_int(rng, &tla_w, &cfg_w),
        .asym_pinned_leader => try emit_asym_pinned(rng, &tla_w, &cfg_w),
        .asym_breaker_op => try emit_asym_breaker(rng, &tla_w, &cfg_w),
        .sym_cex_replay => try emit_sym_cex(rng, &tla_w, &cfg_w),
    };
    const tla = tla_w.buffered();
    const cfg = cfg_w.buffered();
    assert(tla.len > 0);
    assert(cfg.len > 0);
    return .{
        .seed = seed,
        .family = fam,
        .expect_active = expect_active,
        .diff_trace = rng.boolean(),
        .tla = tla,
        .cfg = cfg,
    };
}

fn emit_sym_one_block(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 4);
    const max_val = rng.intRangeAtMost(u8, 1, 2);
    const allow_dl = rng.boolean();
    const bad_inv = rng.intRangeAtMost(u8, 0, 3) == 0;
    const inv_limit = if (bad_inv) rng.intRangeAtMost(u8, 1, k - 1) else k;
    try tla.writeAll("---- MODULE AutoSymOne ----\nEXTENDS Naturals, FiniteSets\n");
    try tla.writeAll("CONSTANT P\nVARIABLES st, done\n");
    try tla.writeAll("Init == st = [p \\in P |-> 0] /\\ done = {}\n");
    try tla.print("Step(p) == st[p] < {d} /\\ st' = [st EXCEPT ![p] = @ + 1] " ++
        "/\\ done' = done \\cup {{p}}\n", .{max_val});
    if (allow_dl) {
        try tla.writeAll("Next == \\E p \\in P : Step(p)\n");
    } else {
        try tla.writeAll("Next == (\\E p \\in P : Step(p)) \\/ UNCHANGED <<st, done>>\n");
    }
    try tla.print("Inv == Cardinality(done) <= {d}\n====\n", .{inv_limit});
    try cfg.writeAll("CONSTANT P = ");
    try write_model_set(cfg, "p", k);
    try cfg.writeAll("\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    if (!allow_dl and rng.boolean()) try cfg.writeAll("CHECK_DEADLOCK FALSE\n");
    return true;
}

fn emit_sym_two_blocks(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const np = rng.intRangeAtMost(u8, 2, 3);
    const nd = rng.intRangeAtMost(u8, 2, 3);
    const bad_inv = rng.boolean();
    try tla.writeAll("---- MODULE AutoSymTwo ----\nEXTENDS Naturals, FiniteSets\n");
    try tla.writeAll("CONSTANTS P, D\nVARIABLE msgs\n");
    try tla.writeAll("Init == msgs = {}\n");
    try tla.writeAll("Send(p, d) == Cardinality(msgs) < 2 /\\ " ++
        "msgs' = msgs \\cup {[from |-> p, data |-> d]}\n");
    try tla.writeAll("Next == (\\E p \\in P, d \\in D : Send(p, d)) \\/ UNCHANGED msgs\n");
    if (bad_inv) {
        try tla.writeAll("Inv == Cardinality(msgs) < 2\n====\n");
    } else {
        try tla.writeAll("Inv == Cardinality(msgs) <= 2\n====\n");
    }
    try cfg.writeAll("CONSTANTS P = ");
    try write_model_set(cfg, "p", np);
    try cfg.writeAll("\nD = ");
    try write_model_set(cfg, "d", nd);
    try cfg.writeAll("\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    return true;
}

fn emit_sym_sentinel_int(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 4);
    const lim = rng.intRangeAtMost(u8, 1, 2);
    const bad_inv = rng.boolean();
    try tla.writeAll("---- MODULE AutoSymSent ----\nEXTENDS Naturals\n");
    try tla.writeAll("CONSTANTS P, None\nVARIABLES owner, epoch\n");
    try tla.writeAll("Init == owner = None /\\ epoch = 0\n");
    try tla.print("Acquire(p) == owner = None /\\ epoch < {d} /\\ " ++
        "owner' = p /\\ epoch' = epoch + 1\n", .{lim});
    try tla.writeAll("Release == owner # None /\\ owner' = None /\\ UNCHANGED epoch\n");
    try tla.writeAll("Next == (\\E p \\in P : Acquire(p)) \\/ Release \\/ " ++
        "UNCHANGED <<owner, epoch>>\n");
    if (bad_inv) {
        try tla.print("Inv == epoch < {d}\n====\n", .{lim});
    } else {
        try tla.print("Inv == owner \\in P \\cup {{None}} /\\ epoch <= {d}\n====\n", .{lim});
    }
    try write_p_cfg(cfg, k, "None = None", null);
    return true;
}

fn write_p_cfg(
    cfg: *Writer,
    k: u8,
    extra: ?[]const u8,
    view_name: ?[]const u8,
) Writer.Error!void {
    assert(k >= 2);
    assert(k <= 4);
    assert(cfg.end == 0);
    try cfg.writeAll(if (extra != null) "CONSTANTS P = " else "CONSTANT P = ");
    try write_model_set(cfg, "p", k);
    if (extra) |ex| try cfg.print("\n{s}", .{ex});
    try cfg.writeAll("\nINIT Init\nNEXT Next\nINVARIANT Inv\n");
    if (view_name) |v| try cfg.print("VIEW {s}\n", .{v});
}

fn emit_asym_pinned(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 4);
    const bad = rng.boolean();
    try tla.writeAll("---- MODULE AsymPin ----\nCONSTANTS P, Leader\nVARIABLE x\n");
    try tla.writeAll("Init == x = Leader\n");
    try tla.writeAll("Next == x' \\in P\n");
    if (bad) {
        try tla.writeAll("Inv == x = Leader\n====\n");
    } else {
        try tla.writeAll("Inv == x \\in P\n====\n");
    }
    try write_p_cfg(cfg, k, "Leader = p1", null);
    return false;
}

fn emit_asym_breaker(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 3);
    const kind = rng.intRangeAtMost(u8, 0, 3);
    try tla.writeAll("---- MODULE AsymBreak ----\nEXTENDS Naturals, TLC\n");
    try tla.writeAll("CONSTANT P\nVARIABLE x\n");
    const bodies = [_][]const u8{
        "Init == x = CHOOSE p \\in P : TRUE\nNext == x' \\in P\nInv == x \\in P\n====\n",
        "Init == x \\in P\nNext == x' \\in P\nInv == ToString(x) # \"p1\"\n====\n",
        "Init == x \\in P\nNext == TLCGet(\"level\") < 2 /\\ x' \\in P\nInv == x \\in P\n====\n",
        "Init == x \\in P\nNext == x' \\in P\nV == ToString(x)\nInv == x \\in P\n====\n",
    };
    try tla.writeAll(bodies[kind]);
    try write_p_cfg(cfg, k, null, if (kind == 3) "V" else null);
    return false;
}

fn emit_sym_cex(rng: Random, tla: *Writer, cfg: *Writer) !bool {
    assert(tla.buffer.len > 0);
    assert(cfg.buffer.len > 0);
    const k = rng.intRangeAtMost(u8, 2, 4);
    const mode = rng.intRangeAtMost(u8, 0, 2);
    try tla.writeAll("---- MODULE AutoSymCex ----\nEXTENDS Naturals, FiniteSets\n");
    try tla.writeAll("CONSTANT P\nVARIABLES phase, active\n");
    try tla.writeAll("Init == phase = [p \\in P |-> \"idle\"] /\\ active = {}\n");
    try tla.writeAll("Start(p) == phase[p] = \"idle\" /\\ " ++
        "phase' = [phase EXCEPT ![p] = \"run\"] /\\ active' = active \\cup {{p}}\n");
    const bodies = [_][]const u8{
        "Next == \\E p \\in P : Start(p)\nInv == TRUE\n====\n",
        "Next == (\\E p \\in P : Start(p)) \\/ UNCHANGED <<phase, active>>\n" ++
            "Inv == Cardinality(active) < 2\n====\n",
        "Next == (\\E p \\in P : Start(p)) \\/ UNCHANGED <<phase, active>>\n" ++
            "Inv == Cardinality(active) < 1\n====\n",
    };
    try tla.writeAll(bodies[mode]);
    try write_p_cfg(cfg, k, null, null);
    return true;
}

pub fn check_auto_sym_case(
    gpa: Allocator,
    io: std.Io,
    case: *const AutoSymCase,
    stats: *AutoSymStats,
) ?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.cfg.len > 0);
    var base = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .diff_trace = case.diff_trace,
    });
    defer base.deinit(gpa);
    var reduced = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .auto_symmetry = true,
        .diff_trace = case.diff_trace,
    });
    defer reduced.deinit(gpa);
    if (base.status != reduced.status or base.exit_code() != reduced.exit_code()) {
        return "auto-symmetry status/exit-code mismatch vs unreduced";
    }
    if (!case.expect_active and reduced.auto_sym_active) {
        return "auto-symmetry falsely activated on asymmetric spec";
    }
    if (case.expect_active and !reduced.auto_sym_active) {
        return "auto-symmetry unexpectedly declined clean symmetric spec";
    }
    if (reduced.auto_sym_active and base.status == .ok and reduced.distinct > base.distinct) {
        return "auto-symmetry expanded distinct states above unreduced";
    }
    stats.cases += 1;
    if (reduced.auto_sym_active) stats.active += 1 else stats.fallback += 1;
    switch (reduced.status) {
        .ok => {
            stats.ok_cases += 1;
            if (reduced.auto_sym_active and reduced.distinct > 0) {
                const ratio = @as(f64, @floatFromInt(base.distinct)) /
                    @as(f64, @floatFromInt(reduced.distinct));
                if (ratio > stats.max_ratio) stats.max_ratio = ratio;
                stats.ratio_log_sum += @log(ratio);
                stats.ratio_count += 1;
            }
        },
        .invariant => stats.inv_cases += 1,
        .deadlock => stats.deadlock_cases += 1,
        else => {},
    }
    return null;
}

pub fn fuzz_auto_sym(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
) !bool {
    assert(config.auto_sym_iters > 0);
    assert(config.auto_sym_iters < 1 << 31);
    var stats: AutoSymStats = .{};
    var index: u32 = 0;
    while (index < config.auto_sym_iters) : (index += 1) {
        const case = try generate_auto_sym_case(bufs, config.seed +% index);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const why_opt = check_auto_sym_case(debug.allocator(), io, &case, &stats);
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "--auto-symmetry leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nAUTO-SYMMETRY FUZZ FAILURE (seed {d}, {s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), reason, case.tla, case.cfg,
            });
            return false;
        }
    }
    const geomean = if (stats.ratio_count > 0)
        @exp(stats.ratio_log_sum / @as(f64, @floatFromInt(stats.ratio_count)))
    else
        1.0;
    try out.print(
        "auto-symmetry-fuzz: {d} cases from seed {d}: " ++
            "0 mismatches, 0 false positives/negatives, 0 leaks\n",
        .{ stats.cases, config.seed },
    );
    try out.print(
        "  active {d}, fallback {d}, verdicts: ok {d}, invariant {d}, deadlock {d}; " ++
            "reduction geomean {d:.2}x, max {d:.2}x\n",
        .{
            stats.active,    stats.fallback,       stats.ok_cases,
            stats.inv_cases, stats.deadlock_cases, geomean,
            stats.max_ratio,
        },
    );
    return true;
}
