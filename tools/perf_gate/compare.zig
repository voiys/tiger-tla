//! Parity verdicts, the zero-jitter structural comparison and the WASM byte/import budget.

const models = @import("models.zig");
const proc = @import("proc.zig");
const report = @import("report.zig");
const std = @import("std");
const Allocator = std.mem.Allocator;
const Ctx = proc.Ctx;
const Json = proc.Json;
const Res = proc.Res;
const Findings = report.Findings;

const min_table_bytes: i64 = 1_048_576;
const big_table_bytes: i64 = 64_000_000;
const wasm_growth_pct: f64 = 1.03;
const wasm_growth_floor: f64 = 15_360.0;
const node_imports_script =
    "const fs=require('fs');" ++
    "const m=new WebAssembly.Module(fs.readFileSync(process.argv[1]));" ++
    "console.log(WebAssembly.Module.imports(m).length);";

pub const Verdict = struct {
    ok: bool,
    why: []const u8 = "",
};

fn optNum(a: Allocator, v: ?i64) ![]const u8 {
    const n = v orelse return "None";
    return std.fmt.allocPrint(a, "{d}", .{n});
}

/// Python `repr` of an optional string: `'text'` or `None`.
fn reprOpt(a: Allocator, v: ?[]const u8) ![]const u8 {
    const s = v orelse return "None";
    return std.fmt.allocPrint(a, "'{s}'", .{s});
}

/// Does `res` satisfy the case's expected verdict and distinct-state count?
pub fn verdictMatches(a: Allocator, case: models.Case, res: Res) !Verdict {
    if (res.timed_out) return .{ .ok = false, .why = "timeout" };
    const st = res.status;
    if (case.expect_exact) |want| {
        if (!std.mem.eql(u8, st, want)) {
            const why = try std.fmt.allocPrint(a, "status '{s}' != expected '{s}'", .{ st, want });
            return .{ .ok = false, .why = why };
        }
    }
    if (case.expect_kind) |kind| {
        const bad = switch (kind) {
            .ok => !std.mem.eql(u8, st, "ok"),
            .violation => !models.isViolation(st),
        };
        const rule: []const u8 = if (kind == .ok) "!= ok" else "not a violation";
        if (bad) {
            const why = try std.fmt.allocPrint(a, "status '{s}' {s}", .{ st, rule });
            return .{ .ok = false, .why = why };
        }
    }
    if (case.expect_distinct) |want| {
        if (res.distinct != want) {
            const got = try optNum(a, res.distinct);
            const why = try std.fmt.allocPrint(a, "distinct {s} != expected {d}", .{ got, want });
            return .{ .ok = false, .why = why };
        }
    }
    return .{ .ok = true };
}

/// `c > max(int(b * factor), b + add)`, evaluated in f64 so no integer can overflow.
fn exceeds(c: i64, b: i64, factor: f64, add: f64) bool {
    const bf: f64 = @floatFromInt(b);
    return @as(f64, @floatFromInt(c)) > @max(@trunc(bf * factor), bf + add);
}

fn counter(perf: Json, key: []const u8) i64 {
    return proc.intField(perf, key) orelse 0;
}

fn pctUp(c: i64, b: i64) f64 {
    return (@as(f64, @floatFromInt(c)) / @as(f64, @floatFromInt(b)) - 1.0) * 100.0;
}

pub const Params = struct {
    workers: u32,
    allow_non_safe: bool,
};

/// A same-tier VM step count that grew: a hard failure unless the CPU time clearly dropped.
fn compareVmSteps(f: *Findings, name: []const u8, base: Res, cand: Res) !void {
    const b_st = counter(base.perf, "vm_interp_steps");
    const c_st = counter(cand.perf, "vm_interp_steps");
    if (b_st <= 0) return;
    const faster = base.cpu_ms > 0 and cand.cpu_ms > 0 and cand.cpu_ms <= base.cpu_ms * 0.90;
    const hard = exceeds(c_st, b_st, 1.15, 1000.0);
    if (!hard and !exceeds(c_st, b_st, 1.05, 500.0)) return;
    const fmt = "{s}: vm_interp_steps +{d:.1}% ({d}->{d})";
    const args = .{ name, pctUp(c_st, b_st), b_st, c_st };
    if (hard and !faster) try f.fail(fmt, args) else try f.warn(fmt, args);
}

fn compareGeneral(
    f: *Findings,
    name: []const u8,
    base: Res,
    cand: Res,
    p: Params,
    same_sub: bool,
) !void {
    const fields = [_][]const u8{ "ir_actions_compiled", "ir_preds_compiled" };
    for (fields) |fld| {
        const bv = counter(base.perf, fld);
        const cv = counter(cand.perf, fld);
        if (cv < bv) try f.fail("{s}: {s} dropped {d} -> {d}", .{ name, fld, bv, cv });
        if (cv > bv) try f.win("{s}: {s} rose {d} -> {d}", .{ name, fld, bv, cv });
    }
    const view_was = proc.isTrue(proc.objGet(base.perf, "ir_view_compiled"));
    const view_is = proc.isTrue(proc.objGet(cand.perf, "ir_view_compiled"));
    if (view_was and !view_is) try f.fail("{s}: ir_view_compiled True -> False", .{name});
    const b_fb = counter(base.perf, "eval_fallbacks");
    const c_fb = counter(cand.perf, "eval_fallbacks");
    if ((b_fb == 0 and c_fb > 0) or (b_fb > 0 and exceeds(c_fb, b_fb, 1.01, 2.0))) {
        try f.fail("{s}: eval_fallbacks spiked {d} -> {d}", .{ name, b_fb, c_fb });
    }
    if (p.workers == 1 and same_sub) try compareVmSteps(f, name, base, cand);
}

fn compareTable(f: *Findings, name: []const u8, bp: Json, cp: Json, same_sub: bool) !void {
    const b_tbl = counter(bp, "peak_table_bytes");
    const c_tbl = counter(cp, "peak_table_bytes");
    const bf: f64 = @floatFromInt(b_tbl);
    const cf: f64 = @floatFromInt(c_tbl);
    const fmt = "{s}: peak_table_bytes {d:.2}x ({d:.2}MB -> {d:.2}MB)";
    if (b_tbl > 0 and c_tbl > min_table_bytes) {
        const ratio = cf / bf;
        const args = .{ name, ratio, bf / 1.0e6, cf / 1.0e6 };
        if (same_sub) {
            if (ratio > 1.10) try f.fail(fmt, args) else if (ratio > 1.05) try f.warn(fmt, args);
        } else if (c_tbl > big_table_bytes and ratio > 1.50) {
            try f.fail(fmt, args);
        }
    } else if (b_tbl > min_table_bytes and cf < bf * 0.85) {
        try f.win("{s}: peak_table_bytes {d:.2}MB -> {d:.2}MB", .{ name, bf / 1.0e6, cf / 1.0e6 });
    }
}

fn compareGpu(f: *Findings, name: []const u8, bp: Json, cp: Json) !void {
    const gpu = "gpu";
    if (!std.mem.eql(u8, proc.strField(bp, "tier") orelse "", gpu)) return;
    const c_tier = proc.strField(cp, "tier");
    if (c_tier == null or !std.mem.eql(u8, c_tier.?, gpu)) {
        const shown = c_tier orelse "None";
        const sub = proc.strField(cp, "subtier") orelse "unknown";
        try f.fail("{s}: GPU fell back to {s}/{s}", .{ name, shown, sub });
        return;
    }
    const b_ex = counter(bp, "metal_exec_ms");
    const c_ex = counter(cp, "metal_exec_ms");
    if (b_ex > 0 and exceeds(c_ex, b_ex, 1.15, 5.0)) {
        try f.fail("{s}: metal_exec_ms {d}ms -> {d}ms", .{ name, b_ex, c_ex });
    }
    const b_cm = counter(bp, "metal_compile_ms");
    const c_cm = counter(cp, "metal_compile_ms");
    if (b_cm > 0 and exceeds(c_cm, b_cm, 1.25, 20.0)) {
        try f.fail("{s}: metal_compile_ms {d}ms -> {d}ms", .{ name, b_cm, c_cm });
    }
}

/// Zero-jitter structural and memory counters; findings append to `f`.
pub fn compareStructural(
    f: *Findings,
    name: []const u8,
    base: Res,
    cand: Res,
    p: Params,
) !void {
    const bp = base.perf;
    const cp = cand.perf;
    if (!p.allow_non_safe and !models.isSafeMode(proc.strField(cp, "build_mode"))) {
        const mode = try reprOpt(f.a, proc.strField(cp, "build_mode"));
        try f.fail("{s}: build_mode={s} (must be ReleaseSafe/safe)", .{ name, mode });
    }
    if (!std.mem.eql(u8, base.status, cand.status)) {
        try f.fail("{s}: status {s} -> {s}", .{ name, base.status, cand.status });
    }
    if (base.distinct != null and base.distinct != cand.distinct) {
        const was = try optNum(f.a, base.distinct);
        try f.fail("{s}: distinct {s} -> {s}", .{ name, was, try optNum(f.a, cand.distinct) });
    }
    const b_sub = proc.strField(bp, "subtier") orelse "unknown";
    const c_sub = proc.strField(cp, "subtier") orelse "unknown";
    const b_rank = models.subtierRank(b_sub);
    const c_rank = models.subtierRank(c_sub);
    if (c_rank < b_rank) {
        try f.fail("{s}: subtier demotion {s}({d}) -> {s}({d})", .{
            name, b_sub, b_rank, c_sub, c_rank,
        });
    } else if (c_rank > b_rank) {
        try f.win("{s}: subtier promoted {s} -> {s}", .{ name, b_sub, c_sub });
    }
    const general = "general";
    const b_tier = proc.strField(bp, "tier") orelse "";
    const c_tier = proc.strField(cp, "tier") orelse "";
    const same_sub = std.mem.eql(u8, b_sub, c_sub);
    if (std.mem.eql(u8, b_tier, general) and std.mem.eql(u8, c_tier, general)) {
        try compareGeneral(f, name, base, cand, p, same_sub);
    }
    try compareTable(f, name, bp, cp, same_sub);
    try compareGpu(f, name, bp, cp);
}

// ---------------------------------------------------------------------------
// WASM
// ---------------------------------------------------------------------------

/// Growth budget: more than max(+3%, +15 KiB) over the baseline size fails.
pub fn wasmGrewPastBudget(size: u64, base: u64) bool {
    const bf: f64 = @floatFromInt(base);
    const limit = @max(@trunc(bf * wasm_growth_pct), bf + wasm_growth_floor);
    return @as(f64, @floatFromInt(size)) > limit;
}

/// Host import count via `node`, or null when node is not installed.
fn wasmImports(ctx: *const Ctx, f: *Findings, path: []const u8) !?i64 {
    const argv = [_][]const u8{ "node", "-e", node_imports_script, path };
    const r = proc.runPlain(ctx, &argv, null) catch |e| switch (e) {
        error.FileNotFound => return null,
        else => return proc.fatal(ctx, "wasm: cannot run node: {s}", .{@errorName(e)}),
    };
    if (r.code != 0) {
        const err = std.mem.trim(u8, r.stderr, proc.trim_set);
        try f.fail("wasm: node validation failed: {s}", .{err});
        return null;
    }
    const text = std.mem.trim(u8, r.stdout, proc.trim_set);
    const n = std.fmt.parseInt(i64, text, 10) catch
        return proc.fatal(ctx, "wasm: node printed a non-numeric import count: '{s}'", .{text});
    if (n != 0) try f.fail("wasm: host imports={d} (expected 0)", .{n});
    return n;
}

/// Byte-size budget plus the zero-host-import check for the WASM core.
pub fn checkWasm(
    ctx: *const Ctx,
    f: *Findings,
    path: []const u8,
    base_bytes: ?u64,
) !report.WasmRes {
    const size = try proc.fileSize(ctx, path) orelse {
        try f.fail("wasm: missing {s}", .{path});
        return .{ .present = false };
    };
    const imports = try wasmImports(ctx, f, path);
    if (base_bytes) |base| {
        if (wasmGrewPastBudget(size, base)) {
            try f.fail("wasm: size grew {d} -> {d} bytes (+{d} B)", .{ base, size, size - base });
        }
    }
    return .{ .present = true, .bytes = size, .imports = imports };
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

fn mk(a: Allocator, perf: []const u8, status: []const u8, cpu_ms: f64) !Res {
    return .{
        .rc = 0,
        .timed_out = false,
        .status = status,
        .distinct = 4,
        .generated = 9,
        .depth = 2,
        .wall_ms = cpu_ms,
        .cpu_ms = cpu_ms,
        .rss_mb = 10.0,
        .perf = try std.json.parseFromSliceLeaky(Json, a, perf, .{}),
        .tail = "",
    };
}

fn run(a: Allocator, base: Res, cand: Res, p: Params) !Findings {
    var f = Findings.init(a);
    try compareStructural(&f, "case", base, cand, p);
    return f;
}

const safe: Params = .{ .workers = 1, .allow_non_safe = false };

test "subtier demotion fails, promotion is a win, unknown names rank as zero" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const jit = try mk(a, "{\"build_mode\":\"safe\",\"subtier\":\"jit_pure\"}", "ok", 5.0);
    const vm = try mk(a, "{\"build_mode\":\"safe\",\"subtier\":\"general_packed_vm\"}", "ok", 5.0);
    const down = try run(a, jit, vm, safe);
    try std.testing.expectEqual(@as(usize, 1), down.fails.items.len);
    try std.testing.expectEqualStrings(
        "case: subtier demotion jit_pure(90) -> general_packed_vm(50)",
        down.fails.items[0],
    );
    const up = try run(a, vm, jit, safe);
    try std.testing.expectEqual(@as(usize, 0), up.fails.items.len);
    try std.testing.expectEqualStrings(
        "case: subtier promoted general_packed_vm -> jit_pure",
        up.wins.items[0],
    );
}

test "structural locks: build mode, verdict, distinct, IR coverage and fallbacks" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = "{\"build_mode\":\"safe\",\"tier\":\"general\"," ++
        "\"subtier\":\"general_packed_vm\"," ++
        "\"ir_actions_compiled\":5,\"ir_preds_compiled\":2,\"ir_view_compiled\":true," ++
        "\"eval_fallbacks\":0}";
    const worse = "{\"build_mode\":\"fast\",\"tier\":\"general\"," ++
        "\"subtier\":\"general_packed_vm\"," ++
        "\"ir_actions_compiled\":4,\"ir_preds_compiled\":2,\"ir_view_compiled\":false," ++
        "\"eval_fallbacks\":1}";
    var cand = try mk(a, worse, "violation", 5.0);
    cand.distinct = 5;
    const f = try run(a, try mk(a, good, "ok", 5.0), cand, safe);
    const want = [_][]const u8{
        "case: build_mode='fast' (must be ReleaseSafe/safe)",
        "case: status ok -> violation",
        "case: distinct 4 -> 5",
        "case: ir_actions_compiled dropped 5 -> 4",
        "case: ir_view_compiled True -> False",
        "case: eval_fallbacks spiked 0 -> 1",
    };
    try std.testing.expectEqual(want.len, f.fails.items.len);
    for (want, f.fails.items) |w, got| try std.testing.expectEqualStrings(w, got);
    const lenient = try run(a, try mk(a, good, "ok", 5.0), try mk(a, worse, "ok", 5.0), .{
        .workers = 1,
        .allow_non_safe = true,
    });
    try std.testing.expectEqual(@as(usize, 3), lenient.fails.items.len);
}

test "vm step growth and table growth honour thresholds and clear speedups" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const head = "{\"build_mode\":\"safe\",\"tier\":\"general\",\"subtier\":\"general_ast\",";
    const lo = head ++ "\"vm_interp_steps\":100000,\"peak_table_bytes\":2000000}";
    const hi = head ++ "\"vm_interp_steps\":130000,\"peak_table_bytes\":2300000}";
    const base = try mk(a, lo, "ok", 10.0);
    const slow = try mk(a, hi, "ok", 10.0);
    const quick = try mk(a, hi, "ok", 8.0);
    const hard = try run(a, base, slow, safe);
    try std.testing.expectEqual(@as(usize, 2), hard.fails.items.len);
    try std.testing.expectEqualStrings(
        "case: vm_interp_steps +30.0% (100000->130000)",
        hard.fails.items[0],
    );
    try std.testing.expectEqualStrings(
        "case: peak_table_bytes 1.15x (2.00MB -> 2.30MB)",
        hard.fails.items[1],
    );
    const eased = try run(a, base, quick, safe);
    try std.testing.expectEqual(@as(usize, 1), eased.fails.items.len);
    try std.testing.expectEqual(@as(usize, 1), eased.warns.items.len);
}

test "a gpu baseline that falls back to cpu fails loudly" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const gpu = "{\"build_mode\":\"safe\",\"tier\":\"gpu\",\"subtier\":\"gpu_metal_hash\"," ++
        "\"metal_exec_ms\":100,\"metal_compile_ms\":50}";
    const cpu = "{\"build_mode\":\"safe\",\"tier\":\"jit\",\"subtier\":\"jit_pure\"}";
    const slow = "{\"build_mode\":\"safe\",\"tier\":\"gpu\",\"subtier\":\"gpu_metal_hash\"," ++
        "\"metal_exec_ms\":130,\"metal_compile_ms\":50}";
    const fell = try run(a, try mk(a, gpu, "ok", 1.0), try mk(a, cpu, "ok", 1.0), safe);
    try std.testing.expectEqualStrings(
        "case: GPU fell back to jit/jit_pure",
        fell.fails.items[fell.fails.items.len - 1],
    );
    const drift = try run(a, try mk(a, gpu, "ok", 1.0), try mk(a, slow, "ok", 1.0), safe);
    try std.testing.expectEqualStrings("case: metal_exec_ms 100ms -> 130ms", drift.fails.items[0]);
}

test "verdictMatches checks status, violation kind and distinct count" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ok = try mk(a, "{}", "ok", 1.0);
    const dead = try mk(a, "{}", "deadlock", 1.0);
    const exact: models.Case = .{ .name = "n", .spec = "s", .cfg = null, .expect_exact = "ok" };
    const viol: models.Case = .{ .name = "n", .spec = "s", .cfg = null, .expect_kind = .violation };
    const dist: models.Case = .{ .name = "n", .spec = "s", .cfg = null, .expect_distinct = 7 };
    try std.testing.expect((try verdictMatches(a, exact, ok)).ok);
    try std.testing.expectEqualStrings(
        "status 'deadlock' != expected 'ok'",
        (try verdictMatches(a, exact, dead)).why,
    );
    try std.testing.expect((try verdictMatches(a, viol, dead)).ok);
    const not_viol = try verdictMatches(a, viol, ok);
    try std.testing.expectEqualStrings("status 'ok' not a violation", not_viol.why);
    const wrong_n = try verdictMatches(a, dist, ok);
    try std.testing.expectEqualStrings("distinct 4 != expected 7", wrong_n.why);
    var timed = ok;
    timed.timed_out = true;
    try std.testing.expectEqualStrings("timeout", (try verdictMatches(a, exact, timed)).why);
}

test "wasm budget allows max of +3 percent and +15 KiB, no more" {
    try std.testing.expect(!wasmGrewPastBudget(115_360, 100_000));
    try std.testing.expect(wasmGrewPastBudget(115_361, 100_000));
    try std.testing.expect(!wasmGrewPastBudget(1_030_000, 1_000_000));
    try std.testing.expect(wasmGrewPastBudget(1_030_001, 1_000_000));
    try std.testing.expect(!wasmGrewPastBudget(50_000, 100_000));
}
