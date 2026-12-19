//! Mode B fuzzer: concurrent models checked with and without partial-order reduction.

const std = @import("std");
const assert = std.debug.assert;
const tiger_tla = @import("tiger_tla_internal");
const types = tiger_tla.types;
const pipeline = tiger_tla.pipeline;
const Allocator = std.mem.Allocator;
const Random = std.Random;
const Writer = std.Io.Writer;
const fuzzer_plan = @import("fuzzer_plan.zig");
const fuzzer_write = @import("fuzzer_write.zig");

const Buffers = fuzzer_plan.Buffers;
const Case = fuzzer_plan.Case;
const Config = fuzzer_plan.Config;
const Family = fuzzer_plan.Family;
const module_name = fuzzer_plan.module_name;
const tla_capacity = fuzzer_plan.tla_capacity;
const generate = fuzzer_write.generate;

// ==================================================================== Mode B (--por) fuzzing

const por_actors_max: usize = 4;

const por_invs_max: usize = 3;

const PorActorMode = enum(u8) {
    saturate,
    cycle,
    bidir,
    nondet_stop,
    cycle_escape,
};

const PorShareMode = enum(u8) {
    none,
    guard_sh,
    write_sh,
};

const PorActor = struct {
    hi: u8 = 2,
    mode: PorActorMode = .saturate,
    share: PorShareMode = .none,
    guard_val: u8 = 0,
};

const PorModelPlan = struct {
    n_actors: u8 = 2,
    actors: [por_actors_max]PorActor = undefined,
    has_shared: bool = false,
    shared_hi: u8 = 2,
    shared_cycles: bool = false,
    has_pc: bool = false,
    pc_slots: u8 = 2,
    pc_hi: u8 = 2,
    pc_cycle_mask: u8 = 0,
    pc_dynamic: bool = false,
    pc_coupled: bool = false,
    has_halt: bool = false,
    cross_guard: bool = false,
    n_invs: u8 = 2,
    inv_kinds: [por_invs_max]u8 = .{ 0, 1, 2 },
};

const PorCase = struct {
    seed: u64,
    n_invs: u8,
    tla: []const u8,
};

fn plan_por_model(rng: Random) PorModelPlan {
    var p: PorModelPlan = .{};
    p.has_pc = rng.uintLessThan(u8, 3) == 0;
    p.has_shared = rng.boolean();
    p.shared_hi = rng.intRangeAtMost(u8, 1, 2);
    p.shared_cycles = rng.boolean();
    p.has_halt = rng.uintLessThan(u8, 5) == 0;
    p.n_actors = if (p.has_pc) rng.intRangeAtMost(u8, 1, 2) else rng.intRangeAtMost(u8, 2, 3);
    p.pc_slots = if (p.n_actors >= 2) 2 else rng.intRangeAtMost(u8, 2, 3);
    p.pc_hi = if (p.pc_slots >= 3) 1 else rng.intRangeAtMost(u8, 1, 2);
    p.pc_cycle_mask = rng.uintLessThan(u8, 8);
    p.pc_dynamic = p.has_pc and rng.uintLessThan(u8, 6) == 0;
    p.pc_coupled = p.has_pc and !p.pc_dynamic and rng.uintLessThan(u8, 5) == 0;
    p.cross_guard = p.n_actors >= 2 and rng.uintLessThan(u8, 4) == 0;
    for (0..p.n_actors) |i| {
        const hi: u8 = if (p.has_pc or p.has_shared) 2 else rng.intRangeAtMost(u8, 2, 3);
        const share: PorShareMode = if (!p.has_shared)
            .none
        else if (i == 0)
            (if (rng.uintLessThan(u8, 3) == 0) .guard_sh else .write_sh)
        else switch (rng.uintLessThan(u8, 5)) {
            0 => .write_sh,
            1 => .guard_sh,
            else => .none,
        };
        p.actors[i] = .{
            .hi = hi,
            .mode = rng.enumValue(PorActorMode),
            .share = share,
            .guard_val = rng.intRangeAtMost(u8, 0, p.shared_hi),
        };
    }
    p.n_invs = rng.intRangeAtMost(u8, 1, por_invs_max);
    for (0..p.n_invs) |k| p.inv_kinds[k] = rng.uintLessThan(u8, 6);
    assert(p.n_actors >= 1);
    assert(p.n_actors <= por_actors_max);
    assert(p.n_invs >= 1);
    assert(p.n_invs <= por_invs_max);
    return p;
}

fn write_por_vars_list(w: *Writer, p: *const PorModelPlan) Writer.Error!void {
    assert(p.n_actors >= 1);
    assert(p.n_actors <= por_actors_max);
    var first = true;
    for (0..p.n_actors) |i| {
        if (!first) try w.writeAll(", ");
        try w.print("a{d}", .{i});
        first = false;
    }
    if (p.has_shared) try w.writeAll(", sh");
    if (p.has_pc) try w.writeAll(", pc");
}

fn write_por_vars_decl(w: *Writer, p: *const PorModelPlan) Writer.Error!void {
    assert(p.n_actors >= 1);
    assert(p.n_actors <= por_actors_max);
    try w.writeAll("VARIABLES ");
    try write_por_vars_list(w, p);
    try w.writeAll("\nvars == <<");
    try write_por_vars_list(w, p);
    try w.writeAll(">>\n\n");
}

fn write_por_unchanged(
    w: *Writer,
    p: *const PorModelPlan,
    skip_actor: ?usize,
    skip_sh: bool,
    skip_pc: bool,
) Writer.Error!void {
    assert(p.n_actors >= 1);
    assert(p.n_actors <= por_actors_max);
    var count: u32 = 0;
    for (0..p.n_actors) |i| {
        if (skip_actor != null and skip_actor.? == i) continue;
        count += 1;
    }
    if (p.has_shared and !skip_sh) count += 1;
    if (p.has_pc and !skip_pc) count += 1;
    if (count == 0) return;
    try w.writeAll("    /\\ UNCHANGED <<");
    var written: u32 = 0;
    for (0..p.n_actors) |i| {
        if (skip_actor != null and skip_actor.? == i) continue;
        if (written > 0) try w.writeAll(", ");
        try w.print("a{d}", .{i});
        written += 1;
    }
    if (p.has_shared and !skip_sh) {
        if (written > 0) try w.writeAll(", ");
        try w.writeAll("sh");
        written += 1;
    }
    if (p.has_pc and !skip_pc) {
        if (written > 0) try w.writeAll(", ");
        try w.writeAll("pc");
    }
    try w.writeAll(">>\n");
}

fn write_por_actor_step(w: *Writer, i: usize, a: PorActor) Writer.Error!void {
    assert(i < por_actors_max);
    assert(a.hi >= 1);
    switch (a.mode) {
        .saturate => try w.print("a{d} < {d} /\\ a{d}' = a{d} + 1", .{ i, a.hi, i, i }),
        .cycle => try w.print("a{d}' = (a{d} + 1) % {d}", .{ i, i, a.hi + 1 }),
        .bidir => try w.print(
            "\\E d \\in {{-1, 1}} : a{d} + d \\in 0..{d} /\\ a{d}' = a{d} + d",
            .{ i, a.hi, i, i },
        ),
        .nondet_stop => try w.print("a{d} = 0 /\\ a{d}' \\in 1..{d}", .{ i, i, a.hi }),
        .cycle_escape => try w.print(
            "(a{d} < {d} /\\ a{d}' = (a{d} + 1) % {d}) \\/ (a{d} = {d} /\\ a{d}' = {d})",
            .{ i, a.hi, i, i, a.hi, i, a.hi - 1, i, a.hi },
        ),
    }
}

fn write_por_actions(w: *Writer, p: *const PorModelPlan) Writer.Error!u32 {
    assert(p.n_actors >= 1);
    assert(p.n_actors <= por_actors_max);
    var act_count: u32 = 0;
    for (0..p.n_actors) |i| {
        const a = p.actors[i];
        try w.print("Act{d} ==\n", .{act_count});
        if (p.cross_guard and i == 1) try w.writeAll("    /\\ a0 >= 1\n");
        if (a.share == .guard_sh) try w.print("    /\\ sh = {d}\n", .{a.guard_val});
        try w.writeAll("    /\\ ");
        try write_por_actor_step(w, i, a);
        try w.writeAll("\n");
        if (a.share == .write_sh) {
            if (p.shared_cycles) {
                try w.print("    /\\ sh' = (sh + 1) % {d}\n", .{p.shared_hi + 1});
            } else {
                try w.print("    /\\ sh < {d} /\\ sh' = sh + 1\n", .{p.shared_hi});
            }
        }
        try write_por_unchanged(w, p, i, a.share == .write_sh, false);
        try w.writeAll("\n");
        act_count += 1;
    }
    if (p.has_pc) act_count += try write_por_pc_actions(w, p, act_count);
    if (p.has_halt) {
        if (p.has_pc) {
            try w.print(
                "Act{d} == (\\A k \\in 1..{d} : pc[k] = {d}) /\\ UNCHANGED vars\n\n",
                .{ act_count, p.pc_slots, p.pc_hi },
            );
        } else if (p.n_actors >= 2) {
            try w.print(
                "Act{d} == a0 = {d} /\\ a1 = {d} /\\ UNCHANGED vars\n\n",
                .{ act_count, p.actors[0].hi, p.actors[1].hi },
            );
        } else {
            try w.print("Act{d} == UNCHANGED vars\n\n", .{act_count});
        }
        act_count += 1;
    }
    return act_count;
}

fn write_por_pc_actions(w: *Writer, p: *const PorModelPlan, base: u32) Writer.Error!u32 {
    assert(p.has_pc);
    assert(p.pc_slots >= 2);
    assert(p.pc_slots <= 3);
    var added: u32 = 0;
    var s: u8 = 1;
    while (s <= p.pc_slots) : (s += 1) {
        try w.print("Act{d} ==\n", .{base + added});
        const cyc = ((p.pc_cycle_mask >> @intCast(s - 1)) & 1) != 0;
        if (cyc) {
            try w.print(
                "    /\\ pc' = [pc EXCEPT ![{d}] = IF @ = {d} THEN 0 ELSE @ + 1]\n",
                .{ s, p.pc_hi },
            );
        } else {
            try w.print(
                "    /\\ pc[{d}] < {d} /\\ pc' = [pc EXCEPT ![{d}] = @ + 1]\n",
                .{ s, p.pc_hi, s },
            );
        }
        try write_por_unchanged(w, p, null, false, true);
        try w.writeAll("\n");
        added += 1;
    }
    if (p.pc_coupled) {
        try w.print(
            "Act{d} ==\n    /\\ pc[1] = 1 /\\ pc[2] < {d}\n" ++
                "    /\\ pc' = [pc EXCEPT ![1] = 0, ![2] = @ + 1]\n",
            .{ base + added, p.pc_hi },
        );
        try write_por_unchanged(w, p, null, false, true);
        try w.writeAll("\n");
        added += 1;
    } else if (p.pc_dynamic) {
        if (p.has_shared) {
            try w.print(
                "Act{d} ==\n    /\\ LET k == (sh % {d}) + 1 IN pc[k] = 0 /\\ " ++
                    "pc' = [pc EXCEPT ![k] = 1]\n",
                .{ base + added, p.pc_slots },
            );
        } else {
            try w.print(
                "Act{d} ==\n    /\\ \\E k \\in 1..{d} : pc[k] = 0 /\\ " ++
                    "pc' = [pc EXCEPT ![k] = 1]\n",
                .{ base + added, p.pc_slots },
            );
        }
        try write_por_unchanged(w, p, null, false, true);
        try w.writeAll("\n");
        added += 1;
    }
    return added;
}

fn write_por_invariants(w: *Writer, rng: Random, p: *const PorModelPlan) Writer.Error!void {
    assert(p.n_invs >= 1);
    assert(p.n_invs <= por_invs_max);
    assert(p.n_actors >= 1);
    for (0..p.n_invs) |k| {
        const idx = rng.uintLessThan(u8, p.n_actors);
        const lim = rng.intRangeAtMost(u8, 1, p.actors[idx].hi);
        try w.print("Inv{d} == ", .{k});
        switch (p.inv_kinds[k]) {
            0 => try w.print("a{d} < {d}", .{ idx, lim }),
            1 => try w.print("a{d} <= {d}", .{ idx, p.actors[idx].hi }),
            2 => if (p.has_shared)
                try w.print("sh < {d}", .{rng.intRangeAtMost(u8, 1, p.shared_hi)})
            else
                try w.print("a{d} /= {d}", .{ idx, lim }),
            3 => if (p.has_pc)
                try w.print("pc[{d}] < {d}", .{
                    rng.intRangeAtMost(u8, 1, p.pc_slots),
                    rng.intRangeAtMost(u8, 1, p.pc_hi),
                })
            else if (p.n_actors >= 2)
                try w.print("~(a0 = {d} /\\ a1 = {d})", .{ p.actors[0].hi, p.actors[1].hi })
            else
                try w.print("a0 < {d}", .{p.actors[0].hi}),
            4 => if (p.has_shared)
                try w.print("~(a0 = {d} /\\ sh = {d})", .{ p.actors[0].hi, p.shared_hi })
            else
                try w.print("a0 <= {d}", .{p.actors[0].hi}),
            else => {
                for (0..p.n_actors) |j| {
                    if (j > 0) try w.writeAll(" /\\ ");
                    try w.print("a{d} >= 0", .{j});
                }
            },
        }
        try w.writeAll("\n");
    }
}

pub fn generate_por_case(bufs: *Buffers, seed: u64) Writer.Error!PorCase {
    assert(bufs.tla.len == tla_capacity);
    var prng = std.Random.DefaultPrng.init(seed ^ 0x9E37_79B9_7F4A_7C15);
    const rng = prng.random();
    const p = plan_por_model(rng);
    var w: Writer = .fixed(&bufs.tla);
    try w.print("---- MODULE {s} ----\nEXTENDS Integers\n\n", .{module_name});
    try write_por_vars_decl(&w, &p);
    try w.writeAll("Init ==\n");
    for (0..p.n_actors) |i| try w.print("    /\\ a{d} = 0\n", .{i});
    if (p.has_shared) try w.writeAll("    /\\ sh = 0\n");
    if (p.has_pc) try w.print("    /\\ pc = [k \\in 1..{d} |-> 0]\n", .{p.pc_slots});
    try w.writeAll("\n");
    const n_acts = try write_por_actions(&w, &p);
    assert(n_acts >= 2);
    try w.writeAll("Next ==\n");
    for (0..n_acts) |a| try w.print("    \\/ Act{d}\n", .{a});
    try w.writeAll("\n");
    try write_por_invariants(&w, rng, &p);
    try w.writeAll("\n====\n");
    return .{ .seed = seed, .n_invs = p.n_invs, .tla = w.buffered() };
}

pub const PorFuzzStats = struct {
    cases: u32 = 0,
    checks: u32 = 0,
    active_checks: u32 = 0,
    fallback_checks: u32 = 0,
    reduced_checks: u32 = 0,
    ok_checks: u32 = 0,
    deadlock_checks: u32 = 0,
    inv_checks: u32 = 0,
    parallel_checks: u32 = 0,
    sum_log_ratio: f64 = 0,
    max_ratio: f64 = 1.0,
    ratios: std.ArrayList(f64) = .empty,

    pub fn deinit(self: *PorFuzzStats, gpa: Allocator) void {
        assert(self.active_checks + self.fallback_checks == self.checks);
        assert(self.reduced_checks <= self.active_checks);
        self.ratios.deinit(gpa);
    }

    fn record_pair(
        self: *PorFuzzStats,
        gpa: Allocator,
        a: *const types.CheckResult,
        b: *const types.CheckResult,
    ) !void {
        assert(a.status == b.status);
        assert(a.status != .ok or b.distinct <= a.distinct);
        self.checks += 1;
        switch (a.status) {
            .ok => self.ok_checks += 1,
            .deadlock => self.deadlock_checks += 1,
            .invariant => self.inv_checks += 1,
            else => {},
        }
        if (!b.por_active) {
            self.fallback_checks += 1;
            return;
        }
        self.active_checks += 1;
        if (a.status == .ok and a.distinct > 0 and b.distinct > 0) {
            const ratio = @as(f64, @floatFromInt(a.distinct)) / @as(f64, @floatFromInt(b.distinct));
            if (b.distinct < a.distinct) self.reduced_checks += 1;
            self.sum_log_ratio += @log(ratio);
            if (ratio > self.max_ratio) self.max_ratio = ratio;
            try self.ratios.append(gpa, ratio);
        }
    }
};

fn compare_por_cfg(
    gpa: Allocator,
    io: std.Io,
    tla: []const u8,
    cfg: []const u8,
    check_parallel: bool,
    stats: *PorFuzzStats,
    stats_gpa: Allocator,
) !?[]const u8 {
    assert(tla.len > 0);
    assert(cfg.len > 0);
    assert(stats.active_checks <= stats.checks);
    var a = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
        .por = false,
    });
    defer a.deinit(gpa);
    var b = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
        .por = true,
    });
    defer b.deinit(gpa);
    if (a.status != .ok and a.status != .deadlock and a.status != .invariant) {
        return "unexpected Mode A status on generated POR spec";
    }
    if (a.status != b.status) return "Mode B (--por) verdict disagrees with Mode A";
    if (a.status == .ok and b.distinct > a.distinct) {
        return "Mode B (--por) visited more distinct states than Mode A";
    }
    if (check_parallel and b.por_active) {
        var b4 = pipeline.check_buffers(gpa, io, tla, cfg, .{
            .workers = 4,
            .tier_mode = .force_general,
            .por = true,
        });
        defer b4.deinit(gpa);
        stats.parallel_checks += 1;
        if (b4.status != b.status or b4.distinct != b.distinct or
            b4.generated != b.generated or b4.por_ample_commits != b.por_ample_commits)
        {
            return "parallel Mode B (w=4) disagrees with serial Mode B (w=1)";
        }
    }
    try stats.record_pair(stats_gpa, &a, &b);
    return null;
}

pub fn check_por_case(
    gpa: Allocator,
    io: std.Io,
    case: *const PorCase,
    check_parallel: bool,
    stats: *PorFuzzStats,
    stats_gpa: Allocator,
) !?[]const u8 {
    assert(case.tla.len > 0);
    assert(case.n_invs >= 1);
    assert(case.n_invs <= por_invs_max);
    const dl_cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK TRUE\n";
    if (try compare_por_cfg(gpa, io, case.tla, dl_cfg, check_parallel, stats, stats_gpa)) |why| {
        return why;
    }
    var cfg_buf: [128]u8 = undefined;
    var k: u8 = 0;
    while (k < case.n_invs) : (k += 1) {
        const inv_cfg = std.fmt.bufPrint(
            &cfg_buf,
            "INIT Init\nNEXT Next\nINVARIANT Inv{d}\nCHECK_DEADLOCK FALSE\n",
            .{k},
        ) catch unreachable;
        if (try compare_por_cfg(gpa, io, case.tla, inv_cfg, false, stats, stats_gpa)) |why| {
            return why;
        }
    }
    return null;
}

fn print_por_summary(w: *Writer, config: *const Config, stats: *PorFuzzStats) Writer.Error!void {
    assert(stats.cases == config.por_iters);
    assert(stats.active_checks + stats.fallback_checks == stats.checks);
    const n_rat = stats.ratios.items.len;
    var geomean: f64 = 1.0;
    var median: f64 = 1.0;
    if (n_rat > 0) {
        geomean = @exp(stats.sum_log_ratio / @as(f64, @floatFromInt(n_rat)));
        std.mem.sort(f64, stats.ratios.items, {}, std.sort.asc(f64));
        median = stats.ratios.items[n_rat / 2];
    }
    try w.print(
        "por-fuzz: {d} cases ({d} property checks) from seed {d}: " ++
            "0 mismatches, 0 false positives, 0 leaks\n",
        .{ stats.cases, stats.checks, config.seed },
    );
    try w.print(
        "  verdicts: ok {d}, deadlock {d}, invariant {d}; parallel w=4 verified: {d}\n",
        .{ stats.ok_checks, stats.deadlock_checks, stats.inv_checks, stats.parallel_checks },
    );
    try w.print(
        "  por active: {d}/{d} checks ({d} strictly reduced, {d} Mode A fallback)\n",
        .{ stats.active_checks, stats.checks, stats.reduced_checks, stats.fallback_checks },
    );
    try w.print(
        "  distinct reduction ratio (active ok, n={d}): geomean {d:.3}x, median {d:.3}x, " ++
            "max {d:.3}x\n",
        .{ n_rat, geomean, median, stats.max_ratio },
    );
}

pub fn fuzz_por(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
    stats_gpa: Allocator,
) !bool {
    assert(config.por_iters > 0);
    assert(config.por_iters < 1 << 31);
    var stats: PorFuzzStats = .{};
    defer stats.deinit(stats_gpa);
    var index: u32 = 0;
    while (index < config.por_iters) : (index += 1) {
        const case = try generate_por_case(bufs, config.seed +% index);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const why_opt = try check_por_case(
            debug.allocator(),
            io,
            &case,
            (index % 16) == 0,
            &stats,
            stats_gpa,
        );
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "Mode B (--por) leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nPOR FUZZ FAILURE (seed {d}): {s}\n{s}\n", .{
                case.seed, reason, case.tla,
            });
            return false;
        }
        stats.cases += 1;
    }
    try print_por_summary(out, config, &stats);
    return true;
}

// ==================================================================== Disk-spill VOPR parity

pub fn check_disk_case(
    gpa: Allocator,
    io: std.Io,
    case: *const Case,
    work_dir: []const u8,
) !?[]const u8 {
    assert(case.tla.len > 0);
    assert(work_dir.len > 0);
    var ref = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer ref.deinit(gpa);
    const cwd = std.Io.Dir.cwd();
    for ([_]u32{ 1, 4 }) |w| {
        var pbuf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const sdir = try std.fmt.bufPrint(&pbuf, "{s}/disk-{d}-w{d}", .{ work_dir, case.seed, w });
        defer cwd.deleteTree(io, sdir) catch {};
        var res = pipeline.check_buffers(gpa, io, case.tla, case.cfg, .{
            .workers = w,
            .tier_mode = .force_general,
            .store_dir = sdir,
            .fp_spill_threshold = 16,
        });
        defer res.deinit(gpa);
        if (res.status != ref.status) return "forced-spill -store verdict differs from RAM";
        if (res.generated != ref.generated or res.distinct != ref.distinct or
            res.depth != ref.depth)
        {
            return "forced-spill -store state counts/depth differ from RAM";
        }
        if (ref.trace_text) |rt| {
            const st = res.trace_text orelse return "forced-spill -store missing trace";
            if (!std.mem.eql(u8, rt, st)) return "forced-spill -store trace differs from RAM";
        }
    }
    return null;
}

pub fn fuzz_disk(
    io: std.Io,
    config: *const Config,
    bufs: *Buffers,
    out: *Writer,
) !bool {
    assert(config.disk_iters > 0);
    assert(config.disk_iters < 1 << 31);
    const families = [_]Family{ .small, .wide, .negative };
    var index: u32 = 0;
    while (index < config.disk_iters) : (index += 1) {
        const fam = config.family orelse families[index % families.len];
        const case = try generate(bufs, config.seed +% index, fam);
        var debug: std.heap.SafeAllocator = .init(std.heap.page_allocator, .{});
        const why_opt = try check_disk_case(debug.allocator(), io, &case, config.work_dir);
        const leaked = debug.deinit() != 0;
        const why = if (leaked) "forced-spill -store leaked memory" else why_opt;
        if (why) |reason| {
            try out.print("\nDISK FUZZ FAILURE (seed {d}, {s}): {s}\n{s}\n{s}\n", .{
                case.seed, @tagName(case.family), reason, case.tla, case.cfg,
            });
            return false;
        }
    }
    try out.print("disk-fuzz: {d} forced-spill -store (w=1,w=4) cases from seed {d}: " ++
        "0 mismatches, 0 leaks\n", .{ config.disk_iters, config.seed });
    return true;
}
