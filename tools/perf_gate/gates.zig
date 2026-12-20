//! Ring orchestration: assembles the canary / arena / wild / gpu cases, runs them (single
//! or interleaved ABABAB against `--base`), applies every structural, timing and memory
//! lock, then writes the baseline / JSON report and returns the gate exit code. The `scale`
//! tier lives here too; `dst-sentinel` is dispatched to `sentinel.zig`.

const cli = @import("cli.zig");
const compare = @import("compare.zig");
const models = @import("models.zig");
const pmu = @import("pmu.zig");
const proc = @import("proc.zig");
const report = @import("report.zig");
const scale = @import("scale.zig");
const sentinel = @import("sentinel.zig");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Ctx = proc.Ctx;
const Json = proc.Json;
const Res = proc.Res;
const Opts = cli.Opts;
const Findings = report.Findings;

const probe_timeout_s: f64 = 15.0;
const cold_rounds: u32 = 20;
const cold_distinct: i64 = 4;
const timing_floor_ms: f64 = 25.0;
const arena_progress_every: usize = 20;

const Meta = struct {
    target: []const u8,
    build_mode: []const u8,
};

const Assembled = struct {
    cases: []const models.Case,
    extra_args: []const []const u8,
};

/// Everything resolved before the first case runs.
const Env = struct {
    ctx: *const Ctx,
    o: Opts,
    cand_bin: []const u8,
    base_bin: ?[]const u8,
    meta: Meta,
    extra_args: []const []const u8,
    rounds: u32,
    holdout: []const u8,
    baseline: ?Json,
    pmu_ok: bool,
};

const State = struct {
    f: Findings,
    results: std.ArrayList(report.Named) = .empty,
    ratios: std.ArrayList(f64) = .empty,
    compared_cases: usize = 0,
};

fn pyBool(b: bool) []const u8 {
    return if (b) "True" else "False";
}

/// Python list-of-str repr: `['a', 'b']`.
fn pyList(a: Allocator, items: []const []const u8) ![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    try buf.append(a, '[');
    for (items, 0..) |item, i| {
        if (i > 0) try buf.appendSlice(a, ", ");
        try buf.print(a, "'{s}'", .{item});
    }
    try buf.append(a, ']');
    return buf.items;
}

// ---------------------------------------------------------------------------
// binaries, cold start, case assembly
// ---------------------------------------------------------------------------

fn coldArgs(ctx: *const Ctx, holdout: []const u8, bin: []const u8) !proc.CaseArgs {
    const files = try models.holdoutFiles(ctx, holdout, "ColdStartMicro");
    return .{ .bin = bin, .spec = files.spec, .cfg = files.cfg, .timeout_s = probe_timeout_s };
}

fn probeMeta(ctx: *const Ctx, holdout: []const u8, bin: []const u8) !Meta {
    const r = try proc.runCaseOnce(ctx, try coldArgs(ctx, holdout, bin));
    return .{
        .target = proc.strField(r.perf, "target") orelse "unknown",
        .build_mode = proc.strField(r.perf, "build_mode") orelse "unknown",
    };
}

fn measureColdStart(ev: *const Env, bin: []const u8) !report.ColdRes {
    const a = ev.ctx.a;
    const ca = try coldArgs(ev.ctx, ev.holdout, bin);
    const first = try proc.runCaseOnce(ev.ctx, ca);
    const walls = try a.alloc(f64, cold_rounds);
    const cpus = try a.alloc(f64, cold_rounds);
    for (walls, cpus) |*w, *c| {
        const r = try proc.runCaseOnce(ev.ctx, ca);
        if (!std.mem.eql(u8, r.status, "ok") or r.distinct != cold_distinct) {
            return proc.fatal(ev.ctx, "ColdStartMicro failed: status={s} distinct={any}\n{s}", .{
                r.status, r.distinct, r.tail,
            });
        }
        w.* = r.wall_ms;
        c.* = r.cpu_ms;
    }
    const sorted = try a.dupe(f64, walls);
    std.mem.sort(f64, sorted, {}, std.sort.asc(f64));
    return .{
        .rounds = cold_rounds,
        .median_wall_ms = proc.roundTo(try report.median(a, walls), 3),
        .median_cpu_ms = proc.roundTo(try report.median(a, cpus), 3),
        .p90_wall_ms = proc.roundTo(sorted[report.p90Index(sorted.len)], 3),
        .build_mode = proc.strField(first.perf, "build_mode") orelse "unknown",
        .target = proc.strField(first.perf, "target") orelse "unknown",
    };
}

fn cacheDir(ctx: *const Ctx, o: Opts) ![]const u8 {
    return o.cache_dir orelse try models.defaultCacheDir(ctx);
}

fn findCase(cases: []const models.Case, arena_id: []const u8) ?models.Case {
    for (cases) |c| {
        if (std.mem.eql(u8, c.arena_id, arena_id)) return c;
    }
    return null;
}

/// The Examples checkout used by the canary ring, or null when none is available.
fn canaryExamples(ctx: *const Ctx, o: Opts) !?[]const u8 {
    if (o.examples_dir) |dir| {
        if (!try proc.exists(ctx, dir)) {
            return proc.fatal(ctx, "--examples-dir not found: {s}", .{dir});
        }
        return dir;
    }
    const cand = try std.fs.path.join(ctx.a, &.{ try cacheDir(ctx, o), "Examples" });
    if (!try proc.exists(ctx, cand) and !o.allow_fetch) return null;
    const url = models.examples_url;
    return try models.ensureGitCheckout(ctx, url, models.examples_sha, cand, o.allow_fetch);
}

fn canaryCases(ctx: *const Ctx, o: Opts) ![]const models.Case {
    var cases: std.ArrayList(models.Case) = .empty;
    try cases.appendSlice(ctx.a, try models.loadHoldoutCases(ctx));
    if (o.holdout_only) return cases.items;
    const ex_dir = try canaryExamples(ctx, o) orelse return cases.items;
    const by_id = try models.loadArenaModels(ctx, ex_dir, o.max_runtime);
    var missing: std.ArrayList([]const u8) = .empty;
    for (models.arena_canary_ids) |id| {
        const found = findCase(by_id, id) orelse {
            try missing.append(ctx.a, id);
            continue;
        };
        try cases.append(ctx.a, found);
    }
    if (missing.items.len > 0) {
        const list = try pyList(ctx.a, missing.items);
        return proc.fatal(ctx, "missing ARENA_CANARY_IDS in {s}: {s}", .{ ex_dir, list });
    }
    return cases.items;
}

fn assemble(ctx: *const Ctx, o: Opts) !Assembled {
    const none: []const []const u8 = &.{};
    const cases = switch (o.tier) {
        .canary => try canaryCases(ctx, o),
        .arena => blk: {
            const dir = o.examples_dir orelse try models.ensureGitCheckout(
                ctx,
                models.examples_url,
                models.examples_sha,
                try std.fs.path.join(ctx.a, &.{ try cacheDir(ctx, o), "Examples" }),
                o.allow_fetch,
            );
            break :blk try models.loadArenaModels(ctx, dir, o.max_runtime);
        },
        .wild => try models.loadWildCases(ctx, try cacheDir(ctx, o), o.allow_fetch),
        .gpu => try models.gpuCases(ctx),
        .scale, .dst_sentinel => {
            return proc.fatal(ctx, "tier {s} has no case ring", .{o.tier.text()});
        },
    };
    const gpu_args: []const []const u8 = &.{"--gpu"};
    return .{ .cases = cases, .extra_args = if (o.tier == .gpu) gpu_args else none };
}

// ---------------------------------------------------------------------------
// measuring one case
// ---------------------------------------------------------------------------

fn caseArgs(ev: *const Env, bin: []const u8, c: models.Case) proc.CaseArgs {
    return .{
        .bin = bin,
        .spec = c.spec,
        .cfg = c.cfg,
        .workers = ev.o.workers,
        .timeout_s = ev.o.timeout,
        .extra_args = ev.extra_args,
    };
}

/// The median-of-trials view of `runs`: the last run's verdict with median timings.
fn summarize(a: Allocator, runs: []const Res) !Res {
    std.debug.assert(runs.len > 0);
    const walls = try a.alloc(f64, runs.len);
    const cpus = try a.alloc(f64, runs.len);
    const rsss = try a.alloc(f64, runs.len);
    for (runs, walls, cpus, rsss) |r, *w, *c, *m| {
        w.* = r.wall_ms;
        c.* = r.cpu_ms;
        m.* = r.rss_mb;
    }
    var rep = runs[runs.len - 1];
    rep.wall_ms = proc.roundTo(try report.median(a, walls), 3);
    rep.cpu_ms = proc.roundTo(try report.median(a, cpus), 3);
    rep.rss_mb = proc.roundTo(try report.median(a, rsss), 2);
    rep.trials = @intCast(runs.len);
    return rep;
}

const Duel = struct { base: Res, cand: Res };

/// Interleaved ABABAB trials so thermal/turbo drift affects both binaries equally.
fn interleaved(ev: *const Env, base_bin: []const u8, c: models.Case, rounds: u32) !Duel {
    const a = ev.ctx.a;
    var base_runs: std.ArrayList(Res) = .empty;
    var cand_runs: std.ArrayList(Res) = .empty;
    var r: u32 = 0;
    while (r < rounds) : (r += 1) {
        const order = if (r % 2 == 0) [2]bool{ true, false } else [2]bool{ false, true };
        for (order) |is_base| {
            const bin = if (is_base) base_bin else ev.cand_bin;
            const res = try proc.runCaseOnce(ev.ctx, caseArgs(ev, bin, c));
            try (if (is_base) &base_runs else &cand_runs).append(a, res);
        }
    }
    const base = try summarize(a, base_runs.items);
    return .{ .base = base, .cand = try summarize(a, cand_runs.items) };
}

fn baselineRes(ev: *const Env, name: []const u8) !?Res {
    const doc = ev.baseline orelse return null;
    const cases = proc.objGet(doc, "cases") orelse return null;
    const entry = proc.objGet(cases, name) orelse return null;
    return try report.resFromJson(ev.ctx, name, entry);
}

fn attachPmu(ev: *const Env, c: models.Case, res: *Res) !void {
    if (!ev.pmu_ok or res.timed_out) return;
    const argv = try proc.buildArgv(ev.ctx.a, caseArgs(ev, ev.cand_bin, c));
    const cwd = std.fs.path.dirname(c.spec) orelse ".";
    if (try pmu.measure(ev.ctx, argv, cwd, ev.o.timeout, res.distinct)) |p| res.pmu = p;
}

/// Hard checks every case must pass regardless of any baseline: RSS cap, verdict, gpu tier.
fn checkParity(ev: *const Env, st: *State, c: models.Case, cand: Res) !bool {
    const name = c.name;
    if (ev.o.max_rss_mb) |cap| {
        if (cand.rss_mb > cap) {
            try st.f.fail("{s}: rss_mb {d:.1}MB > hard RSS ceiling {d:.1}MB", .{
                name, cand.rss_mb, cap,
            });
        }
    }
    const verdict = try compare.verdictMatches(ev.ctx.a, c, cand);
    if (!verdict.ok) try st.f.fail("{s}: parity failure ({s})", .{ name, verdict.why });
    if (ev.o.tier == .gpu) {
        const tier = proc.strField(cand.perf, "tier");
        if (tier == null or !std.mem.eql(u8, tier.?, "gpu")) {
            const sub = proc.strField(cand.perf, "subtier") orelse "None";
            const shown = tier orelse "None";
            try st.f.fail("{s}: expected gpu tier, got {s}/{s}", .{ name, shown, sub });
        }
    }
    return verdict.ok;
}

const Timing = struct { ratio: f64, b_ms: f64, c_ms: f64 };

fn timingRatio(ev: *const Env, c: models.Case, base: Res, cand: *Res) !?Timing {
    var b_ms = base.cpu_ms;
    var c_ms = cand.cpu_ms;
    if (@max(b_ms, c_ms) < timing_floor_ms or b_ms <= 0.0) return null;
    var ratio = c_ms / b_ms;
    const confirm = ev.o.confirm_rounds;
    if (ratio > 1.12 and ev.rounds < confirm) {
        if (ev.base_bin) |bb| {
            const duel = try interleaved(ev, bb, c, confirm);
            b_ms = duel.base.cpu_ms;
            c_ms = duel.cand.cpu_ms;
            ratio = if (b_ms > 0) c_ms / b_ms else 1.0;
            cand.confirmed_cpu_ms = c_ms;
            cand.confirmed_base_cpu_ms = b_ms;
        }
    }
    return .{ .ratio = ratio, .b_ms = b_ms, .c_ms = c_ms };
}

fn checkTiming(ev: *const Env, st: *State, c: models.Case, base: Res, cand: *Res) !void {
    const name = c.name;
    if (try timingRatio(ev, c, base, cand)) |t| {
        try st.ratios.append(ev.ctx.a, t.ratio);
        const args = .{ name, t.ratio, t.b_ms, t.c_ms };
        if (t.ratio > 1.20) {
            try st.f.fail("{s}: cpu_ms regressed {d:.2}x ({d:.1}ms -> {d:.1}ms)", args);
        } else if (t.ratio > 1.10) {
            try st.f.warn("{s}: cpu_ms slower {d:.2}x ({d:.1}ms -> {d:.1}ms)", args);
        } else if (t.ratio < 0.90) {
            try st.f.win("{s}: cpu_ms faster {d:.2}x ({d:.1}ms -> {d:.1}ms)", args);
        }
    }
    if (base.rss_mb > 0 and cand.rss_mb > @max(base.rss_mb * 1.20, base.rss_mb + 16.0)) {
        try st.f.fail("{s}: rss_mb spiked {d:.1}MB -> {d:.1}MB", .{
            name, base.rss_mb, cand.rss_mb,
        });
    }
}

fn printCaseLine(
    ev: *const Env,
    idx: usize,
    total: usize,
    name: []const u8,
    r: Res,
    ok: bool,
) !void {
    const quiet = ev.o.tier == .arena and idx % arena_progress_every != 0 and idx != total and ok;
    if (quiet) return;
    const dist: []const u8 = if (r.distinct) |d|
        try std.fmt.allocPrint(ev.ctx.a, "{d}", .{d})
    else
        "None";
    const sub = proc.strField(r.perf, "subtier") orelse "?";
    try proc.out(
        ev.ctx,
        "  [{d:>3}/{d}] {s:<46} {s:<13} dist={s:>8} cpu={d:>7.1}ms rss={d:>5.1}MB {s}\n",
        .{ idx, total, name, r.status, dist, r.cpu_ms, r.rss_mb, sub },
    );
}

fn compareAgainstBase(
    ev: *const Env,
    st: *State,
    c: models.Case,
    base: ?Res,
    cand: *Res,
) !void {
    if (base) |b| {
        st.compared_cases += 1;
        try compare.compareStructural(&st.f, c.name, b, cand.*, .{
            .workers = ev.o.workers,
            .allow_non_safe = ev.o.allow_non_safe,
        });
        if (!ev.o.structural_only) try checkTiming(ev, st, c, b, cand);
        return;
    }
    if (ev.baseline != null and !ev.o.allow_new_cases) {
        try st.f.fail(
            "{s}: missing from baseline (run --update-baseline or pass --allow-new-cases)",
            .{c.name},
        );
    }
}

fn runCase(ev: *const Env, st: *State, idx: usize, total: usize, c: models.Case) !void {
    var base: ?Res = null;
    var cand: Res = undefined;
    if (ev.base_bin) |bb| {
        const duel = try interleaved(ev, bb, c, ev.rounds);
        base = duel.base;
        cand = duel.cand;
    } else {
        cand = try proc.runCaseOnce(ev.ctx, caseArgs(ev, ev.cand_bin, c));
        base = try baselineRes(ev, c.name);
    }
    try attachPmu(ev, c, &cand);
    const ok = try checkParity(ev, st, c, cand);
    try compareAgainstBase(ev, st, c, base, &cand);
    try st.results.append(ev.ctx.a, .{ .name = c.name, .res = cand });
    try printCaseLine(ev, idx, total, c.name, cand, ok);
}

// ---------------------------------------------------------------------------
// suite-level checks and the report
// ---------------------------------------------------------------------------

fn baselineColdMedian(ev: *const Env) !?f64 {
    const doc = ev.baseline orelse return null;
    const cold = proc.objGet(doc, "cold_start") orelse return null;
    if (cold != .object) return null;
    return proc.f64Of(proc.objGet(cold, "median_wall_ms")) orelse
        return proc.fatal(ev.ctx, "baseline cold_start has no numeric median_wall_ms", .{});
}

fn coldChecks(ev: *const Env, st: *State) !?report.ColdRes {
    if (ev.o.tier != .canary or ev.o.structural_only) return null;
    const cold = try measureColdStart(ev, ev.cand_bin);
    const b_cold: ?f64 = if (ev.base_bin) |bb|
        (try measureColdStart(ev, bb)).median_wall_ms
    else
        try baselineColdMedian(ev);
    if (b_cold) |bc| {
        const cc = cold.median_wall_ms;
        if (cc > @max(bc * 1.25, bc + 1.5)) {
            try st.f.fail("cold_start median {d:.2}ms -> {d:.2}ms", .{ bc, cc });
        }
    }
    try proc.out(ev.ctx, "  [cold] ColdStartMicro x{d} median={d:.2}ms p90={d:.2}ms\n", .{
        cold.rounds, cold.median_wall_ms, cold.p90_wall_ms,
    });
    return cold;
}

fn baselineWasmBytes(ev: *const Env) !?u64 {
    const doc = ev.baseline orelse return null;
    const wasm = proc.objGet(doc, "wasm") orelse return null;
    const raw = proc.objGet(wasm, "bytes") orelse return null;
    if (raw == .null) return null;
    const n = proc.intOf(raw) orelse
        return proc.fatal(ev.ctx, "baseline wasm.bytes is not an integer", .{});
    return std.math.cast(u64, n) orelse
        return proc.fatal(ev.ctx, "baseline wasm.bytes is negative", .{});
}

fn wasmRepr(a: Allocator, w: report.WasmRes) ![]const u8 {
    const bytes = w.bytes orelse return std.fmt.allocPrint(a, "{{'present': False}}", .{});
    const imports: []const u8 = if (w.imports) |n|
        try std.fmt.allocPrint(a, "{d}", .{n})
    else
        "None";
    return std.fmt.allocPrint(
        a,
        "{{'present': True, 'bytes': {d}, 'imports': {s}}}",
        .{ bytes, imports },
    );
}

fn wasmChecks(ev: *const Env, st: *State) !?report.WasmRes {
    const path = ev.o.wasm orelse return null;
    const res = try compare.checkWasm(ev.ctx, &st.f, path, try baselineWasmBytes(ev));
    try proc.out(ev.ctx, "  [wasm] {s}\n", .{try wasmRepr(ev.ctx.a, res)});
    return res;
}

fn suiteSummary(
    a: Allocator,
    results: []const report.Named,
    geo: f64,
    timed_cases: usize,
) !report.Summary {
    var cpu_ms: f64 = 0.0;
    var wall_ms: f64 = 0.0;
    var rss_max: f64 = 0.0;
    const rss = try a.alloc(f64, results.len);
    for (results, rss) |n, *slot| {
        cpu_ms += n.res.cpu_ms;
        wall_ms += n.res.wall_ms;
        rss_max = @max(rss_max, n.res.rss_mb);
        slot.* = n.res.rss_mb;
    }
    return .{
        .cases = results.len,
        .total_cpu_s = proc.roundTo(cpu_ms / 1000.0, 3),
        .total_wall_s = proc.roundTo(wall_ms / 1000.0, 3),
        .median_rss_mb = proc.roundTo(try report.median(a, rss), 2),
        .max_rss_mb = proc.roundTo(rss_max, 2),
        .geomean = geo,
        .timed_cases = timed_cases,
    };
}

fn buildReport(
    ev: *const Env,
    st: *const State,
    sum: report.Summary,
    cold: ?report.ColdRes,
    wasm: ?report.WasmRes,
) ![]u8 {
    const a = ev.ctx.a;
    const cpus = std.Thread.getCpuCount() catch |e| {
        return proc.fatal(ev.ctx, "cannot count CPUs: {s}", .{@errorName(e)});
    };
    const now_s = std.Io.Clock.real.now(ev.ctx.io).toSeconds();
    return report.renderReport(a, .{
        .tier = ev.o.tier.text(),
        .holdout_only = ev.o.holdout_only,
        .target = ev.meta.target,
        .build_mode = ev.meta.build_mode,
        .workers = ev.o.workers,
        .git_sha = report.gitSha(ev.ctx),
        .machine = try report.machineString(a, cpus),
        .timestamp_utc = try report.utcStamp(a, now_s),
        .summary = sum,
        .hard_fails = st.f.fails.items.len,
        .warns = st.f.warns.items.len,
        .wins = st.f.wins.items.len,
        .cold = cold,
        .wasm = wasm,
        .cases = st.results.items,
    });
}

fn hasTimedFloorCase(results: []const report.Named) bool {
    for (results) |n| {
        if (n.res.cpu_ms >= timing_floor_ms) return true;
    }
    return false;
}

fn checkComparisonCoverage(ev: *const Env, st: *State) !void {
    if (ev.o.structural_only or ev.o.update_baseline or ev.o.no_baseline) return;
    if (ev.baseline == null or st.ratios.items.len > 0 or st.results.items.len == 0) return;
    if (st.compared_cases == 0) {
        try st.f.fail(
            "0/{d} cases compared against baseline (refusing silent pass)",
            .{st.results.items.len},
        );
    } else if (hasTimedFloorCase(st.results.items)) {
        try st.f.fail(
            "0/{d} timed cases produced a timing ratio against baseline",
            .{st.results.items.len},
        );
    }
}

fn finish(ev: *const Env, st: *State, baseline_path: []const u8) !u8 {
    const a = ev.ctx.a;
    const geo = report.geomean(st.ratios.items);
    const n = st.ratios.items.len;
    try checkComparisonCoverage(ev, st);
    if (!ev.o.structural_only and n > 0) {
        if (geo > 1.06) {
            try st.f.fail("suite geomean regressed {d:.3}x across {d} models", .{ geo, n });
        } else if (geo > 1.03) {
            try st.f.warn("suite geomean slower {d:.3}x across {d} models", .{ geo, n });
        }
    }
    const cold = try coldChecks(ev, st);
    const wasm = try wasmChecks(ev, st);
    const sum = try suiteSummary(a, st.results.items, geo, n);
    const text = try buildReport(ev, st, sum, cold, wasm);
    if (ev.o.update_baseline) {
        try proc.writeFile(ev.ctx, baseline_path, text);
        try proc.out(ev.ctx, "Wrote baseline: {s}\n", .{baseline_path});
    }
    if (ev.o.json_out) |path| try proc.writeFile(ev.ctx, path, text);
    try report.printSummary(ev.ctx, sum);
    return report.printVerdict(ev.ctx, &st.f);
}

fn runRing(ev: *const Env, baseline_path: []const u8, cases: []const models.Case) !u8 {
    var st: State = .{ .f = Findings.init(ev.ctx.a) };
    try proc.out(
        ev.ctx,
        "=== ttla perf_gate tier={s} cases={d} target={s} mode={s} workers={d} " ++
            "structural_only={s} ===\n",
        .{
            ev.o.tier.text(),   cases.len,    ev.meta.target,
            ev.meta.build_mode, ev.o.workers, pyBool(ev.o.structural_only),
        },
    );
    for (cases, 1..) |c, idx| try runCase(ev, &st, idx, cases.len, c);
    return finish(ev, &st, baseline_path);
}

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------

fn resolveBin(ctx: *const Ctx, raw: []const u8, what: []const u8) ![]const u8 {
    const path = try proc.absPath(ctx, raw);
    if (!try proc.exists(ctx, path)) {
        return proc.fatal(ctx, "{s} binary not found: {s}", .{ what, path });
    }
    return path;
}

fn baselineFile(ctx: *const Ctx, o: Opts, target: []const u8) ![]const u8 {
    if (o.baseline) |given| return given;
    const suffix = if (o.tier == .canary and o.holdout_only) "canary-holdout" else o.tier.text();
    const file = try std.fmt.allocPrint(ctx.a, "{s}-{s}.json", .{ suffix, target });
    return std.fs.path.join(ctx.a, &.{ ctx.root, "bench", "baselines", file });
}

/// The parsed baseline lockfile. A missing file is fatal unless optional (e.g. dueling
/// against `--base`); any malformed document is fatal, never a silent green gate.
fn loadBaseline(
    ctx: *const Ctx,
    path: []const u8,
    explicit: bool,
    require_default: bool,
) !?Json {
    if (try proc.fileSize(ctx, path) == null) {
        if (explicit) return proc.fatal(ctx, "--baseline file not found: {s}", .{path});
        if (require_default) {
            return proc.fatal(
                ctx,
                "baseline file not found: {s} (pass --update-baseline to create " ++
                    "or --no-baseline to skip baseline locks)",
                .{path},
            );
        }
        return null;
    }
    const doc = try proc.parseJsonFile(ctx, path);
    try proc.requireBaselineShape(ctx, path, doc);
    return doc;
}

fn maybeLoadBaseline(ctx: *const Ctx, o: Opts, path: []const u8) !?Json {
    if (o.update_baseline or o.no_baseline) return null;
    return loadBaseline(ctx, path, o.baseline != null, o.base == null);
}

fn defaultRounds(o: Opts, has_base: bool) u32 {
    if (o.rounds) |n| return n;
    const single = o.structural_only or o.tier == .arena or o.tier == .wild or !has_base;
    return if (single) 1 else 3;
}

/// Run the selected tier and return the gate exit code (0 green, 1 hard fail, 2 warnings).
pub fn run(ctx: *const Ctx, o: Opts) !u8 {
    if (o.diff_baseline) |pair| return report.diffBaselines(ctx, pair[0], pair[1]);
    if (o.tier == .dst_sentinel) return sentinel.run(ctx);
    const default_bin = try std.fs.path.join(ctx.a, &.{ ctx.root, "zig-out", "bin", "ttla" });
    const cand_bin = try resolveBin(ctx, o.bin orelse default_bin, "candidate");
    const base_bin: ?[]const u8 = if (o.base) |raw| try resolveBin(ctx, raw, "baseline") else null;
    const holdout = try models.holdoutDir(ctx);
    const meta = try probeMeta(ctx, holdout, cand_bin);
    if (!o.allow_non_safe and !models.isSafeMode(meta.build_mode)) {
        return proc.fatal(
            ctx,
            "candidate {s} built with mode='{s}'; ReleaseSafe (`safe`) required " ++
                "(use --allow-non-safe only for experiments).",
            .{ cand_bin, meta.build_mode },
        );
    }
    var ev: Env = .{
        .ctx = ctx,
        .o = o,
        .cand_bin = cand_bin,
        .base_bin = base_bin,
        .meta = meta,
        .extra_args = &.{},
        .rounds = defaultRounds(o, base_bin != null),
        .holdout = holdout,
        .baseline = null,
        .pmu_ok = o.perf_stat and try pmu.available(ctx),
    };
    if (o.tier == .scale) return scale.run(ctx, cand_bin, holdout, o.timeout);
    const baseline_path = try baselineFile(ctx, o, meta.target);
    ev.baseline = try maybeLoadBaseline(ctx, o, baseline_path);
    const assembled = try assemble(ctx, o);
    if (assembled.cases.len == 0) {
        return proc.fatal(ctx, "no cases assembled for selected tier.", .{});
    }
    ev.extra_args = assembled.extra_args;
    return runRing(&ev, baseline_path, assembled.cases);
}

test "loadBaseline fails loud on missing required paths and malformed documents" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = proc.testCtx(arena.allocator(), &env);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(ctx.a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    const missing = try std.fs.path.join(ctx.a, &.{ dir, "none.json" });
    const bad = try std.fs.path.join(ctx.a, &.{ dir, "bad.json" });
    const good = try std.fs.path.join(ctx.a, &.{ dir, "good.json" });
    try tmp.dir.writeFile(ctx.io, .{ .sub_path = "bad.json", .data = "{\"cases\": []}" });
    try tmp.dir.writeFile(ctx.io, .{ .sub_path = "good.json", .data = "{\"cases\": {}}" });
    try std.testing.expect(try loadBaseline(&ctx, missing, false, false) == null);
    try std.testing.expectError(error.Fatal, loadBaseline(&ctx, missing, false, true));
    try std.testing.expectError(error.Fatal, loadBaseline(&ctx, missing, true, false));
    try std.testing.expectError(error.Fatal, loadBaseline(&ctx, bad, false, true));
    try std.testing.expect(try maybeLoadBaseline(&ctx, .{ .no_baseline = true }, missing) == null);
    try std.testing.expectError(error.Fatal, maybeLoadBaseline(&ctx, .{}, missing));
    const doc = (try loadBaseline(&ctx, good, true, true)).?;
    try std.testing.expect(doc.object.get("cases").? == .object);
}

fn testRes(cpu_ms: f64) Res {
    return .{
        .rc = 0,
        .timed_out = false,
        .status = "ok",
        .distinct = 1,
        .generated = 1,
        .depth = 0,
        .wall_ms = cpu_ms,
        .cpu_ms = cpu_ms,
        .rss_mb = 10.0,
        .perf = .null,
        .tail = "",
    };
}

fn testEnv(ctx: *const Ctx, doc: Json, o: Opts) Env {
    return .{
        .ctx = ctx,
        .o = o,
        .cand_bin = "ttla",
        .base_bin = null,
        .meta = .{ .target = "t", .build_mode = "safe" },
        .extra_args = &.{},
        .rounds = 1,
        .holdout = "h",
        .baseline = doc,
        .pmu_ok = false,
    };
}

test "compareAgainstBase fails missing baseline case unless allow_new_cases is set" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = proc.testCtx(arena.allocator(), &env);
    const doc = try std.json.parseFromSliceLeaky(Json, ctx.a, "{\"cases\": {}}", .{});
    const case: models.Case = .{ .name = "arena/NewModel", .spec = "s.tla", .cfg = null };
    var cand = testRes(50.0);
    const ev_strict = testEnv(&ctx, doc, .{});
    var st_strict: State = .{ .f = Findings.init(ctx.a) };
    try compareAgainstBase(&ev_strict, &st_strict, case, null, &cand);
    try std.testing.expectEqual(@as(usize, 1), st_strict.f.fails.items.len);
    const msg = st_strict.f.fails.items[0];
    try std.testing.expect(std.mem.indexOf(u8, msg, "missing from baseline") != null);

    const ev_allow = testEnv(&ctx, doc, .{ .allow_new_cases = true });
    var st_allow: State = .{ .f = Findings.init(ctx.a) };
    try compareAgainstBase(&ev_allow, &st_allow, case, null, &cand);
    try std.testing.expectEqual(@as(usize, 0), st_allow.f.fails.items.len);
}

test "checkComparisonCoverage fails loud on zero compared or zero timed ratios" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var env: std.process.Environ.Map = .init(std.testing.allocator);
    defer env.deinit();
    const ctx = proc.testCtx(arena.allocator(), &env);
    const doc = try std.json.parseFromSliceLeaky(Json, ctx.a, "{\"cases\": {}}", .{});
    const ev = testEnv(&ctx, doc, .{});
    const res = testRes(50.0);
    var st0: State = .{ .f = Findings.init(ctx.a) };
    try st0.results.append(ctx.a, .{ .name = "arena/A", .res = res });
    try checkComparisonCoverage(&ev, &st0);
    try std.testing.expectEqual(@as(usize, 1), st0.f.fails.items.len);
    const msg0 = st0.f.fails.items[0];
    try std.testing.expect(std.mem.indexOf(u8, msg0, "0/1 cases compared") != null);

    var st1: State = .{ .f = Findings.init(ctx.a), .compared_cases = 1 };
    try st1.results.append(ctx.a, .{ .name = "arena/A", .res = res });
    try checkComparisonCoverage(&ev, &st1);
    try std.testing.expectEqual(@as(usize, 1), st1.f.fails.items.len);
    const msg1 = st1.f.fails.items[0];
    try std.testing.expect(std.mem.indexOf(u8, msg1, "0/1 timed cases") != null);

    const ev_skip = testEnv(&ctx, doc, .{ .no_baseline = true });
    var st2: State = .{ .f = Findings.init(ctx.a) };
    try st2.results.append(ctx.a, .{ .name = "arena/A", .res = res });
    try checkComparisonCoverage(&ev_skip, &st2);
    try std.testing.expectEqual(@as(usize, 0), st2.f.fails.items.len);
}
