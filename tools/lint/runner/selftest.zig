//! `--mode self-test`: prove the tooling itself still works.
//!
//! Five canaries: `ast-grep test`, zlinter rule tests plus the `legacy_limits` deleted-file
//! pin check, the suppression-bypass canary, the zwanzig single+multi-file canary and the
//! jscpd Type-2 clone + clean-file canary. Token spellings are built with `++` so this file
//! never trips the suppression scanners.

const std = @import("std");
const proc = @import("proc.zig");
const suppression = @import("suppression.zig");
const zwanzig = @import("zwanzig.zig");
const jscpd = @import("jscpd.zig");
const tools = @import("tools.zig");
const task = @import("task.zig");
const zigmax = @import("zigmax.zig");
const xfile_recursion = @import("xfile_recursion.zig");
const xfile_layers = @import("xfile_layers.zig");
const arch_rules = @import("arch_rules.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;
const Args = task.Args;

const zlinter_token = "zlinter-" ++ "disable";
const legacy_marker = "pub const legacy_limits =";
const pin_rule_rel = "tools/lint/rules/tiger_file_length.zig";

const canary_zig =
    \\const std = @import("std");
    \\const std_again = @import("std");
    \\
    \\pub fn f(x: u32) u32 {
    \\    _ = std_again;
    \\    return x;
    \\    _ = std;
    \\}
    \\
;

const canary_snake_zig =
    \\const std = @import("std");
    \\
    \\pub fn snake_case_fn(my_val: u32) u32 {
    \\    std.debug.assert(my_val < 100);
    \\    return my_val + 1;
    \\}
    \\
;

const canary_alpha =
    \\const std = @import("std");
    \\
    \\pub fn alpha(items: []const u64, seed: u64) u64 {
    \\    std.debug.assert(items.len > 0);
    \\    std.debug.assert(seed < 1000);
    \\    var acc: u64 = seed;
    \\    for (items, 0..) |v, idx| {
    \\        const mixed = (v ^ (@as(u64, idx) *% 0x9e3779b97f4a7c15)) +% 17;
    \\        acc = (acc *% 31) ^ (mixed >> 3);
    \\        acc +%= (mixed << 5) ^ v;
    \\    }
    \\    return acc ^ seed;
    \\}
    \\
    \\
;

const canary_beta =
    \\pub fn beta(values: []const u64, init_v: u64) u64 {
    \\    std.debug.assert(values.len > 0);
    \\    std.debug.assert(init_v < 2048);
    \\    var total: u64 = init_v;
    \\    for (values, 0..) |elem, pos| {
    \\        const scrambled = (elem ^ (@as(u64, pos) *% 0x517cc1b727220a95)) +% 41;
    \\        total = (total *% 63) ^ (scrambled >> 4);
    \\        total +%= (scrambled << 2) ^ elem;
    \\    }
    \\    return total ^ init_v;
    \\}
    \\
;

const canary_gamma =
    \\pub fn gamma(a: i64, b: i64, c: i64) i64 {
    \\    if (a == 0) return b - c;
    \\    if (b == 0) return a + c;
    \\    var out: i64 = a *% b;
    \\    if (c > 0) {
    \\        out += @divTrunc(out, c);
    \\    } else if (c < 0) {
    \\        out -= c *% 2;
    \\    }
    \\    return out;
    \\}
    \\
;

const canary_dup = canary_alpha ++ canary_beta;
const canary_clean = canary_alpha ++ canary_gamma;

fn writeIn(job: *Job, dir: []const u8, name: []const u8, text: []const u8) !void {
    const path = try std.fs.path.join(job.alloc(), &.{ dir, name });
    try proc.makeParent(job, path);
    try proc.writeFile(job, path, text);
}

fn lineCount(text: []const u8) usize {
    if (text.len == 0) return 0;
    return std.mem.count(u8, text, "\n") + @intFromBool(text[text.len - 1] != '\n');
}

fn strLess(_: void, l: []const u8, r: []const u8) bool {
    return std.mem.order(u8, l, r) == .lt;
}

/// Python-style list repr of strings: `['a', 'b']`.
fn listRepr(a: Allocator, items: []const []const u8) ![]const u8 {
    var parts: std.ArrayList([]const u8) = .empty;
    for (items) |it| try parts.append(a, try std.fmt.allocPrint(a, "'{s}'", .{it}));
    return std.fmt.allocPrint(a, "[{s}]", .{try std.mem.join(a, ", ", parts.items)});
}

/// Sorted unique `rule` names of a zwanzig JSON diagnostics list.
fn ruleSet(job: *Job, doc: proc.Json) ![]const []const u8 {
    assert(doc == .object or doc == .array);
    const a = job.alloc();
    var out: std.ArrayList([]const u8) = .empty;
    for (proc.jsonArr(proc.objGet(doc, "diagnostics"))) |d| {
        const rule = proc.jsonStr(proc.objGet(d, "rule"), "");
        if (rule.len == 0) continue;
        var seen = false;
        for (out.items) |known| seen = seen or std.mem.eql(u8, known, rule);
        if (!seen) try out.append(a, rule);
    }
    std.mem.sort([]const u8, out.items, {}, strLess);
    return out.items;
}

fn missingFrom(
    a: Allocator,
    want: []const []const u8,
    got: []const []const u8,
) ![]const []const u8 {
    var out: std.ArrayList([]const u8) = .empty;
    for (want) |w| {
        var found = false;
        for (got) |g| found = found or std.mem.eql(u8, w, g);
        if (!found) try out.append(a, w);
    }
    return out.items;
}

fn has(rules: []const []const u8, name: []const u8) bool {
    for (rules) |r| {
        if (std.mem.eql(u8, r, name)) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// canaries
// ---------------------------------------------------------------------------

fn astGrepTest(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    const exe = try proc.needTool(job, "ast-grep");
    const r = try proc.run(job, &.{ exe, "test", "--skip-snapshot-tests" }, .{
        .cwd = job.ctx.root,
        .timeout_s = proc.t_med,
    });
    try job.out.appendSlice(job.alloc(), try r.combined(job.alloc()));
    return r.code == 0;
}

/// Names in `legacy_limits` whose files no longer exist; null when none are stale.
fn stalePins(job: *Job, text: []const u8, table_start: usize) !?[]const u8 {
    assert(table_start < text.len);
    assert(std.mem.startsWith(u8, text[table_start..], legacy_marker));
    const a = job.alloc();
    var missing: std.ArrayList([]const u8) = .empty;
    var pos = table_start;
    while (std.mem.indexOfPos(u8, text, pos, ".path")) |at| {
        pos = at + 5;
        var i = pos;
        while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
        if (i >= text.len or text[i] != '=') continue;
        i += 1;
        while (i < text.len and std.ascii.isWhitespace(text[i])) i += 1;
        if (i >= text.len or text[i] != '"') continue;
        const close = std.mem.indexOfScalarPos(u8, text, i + 1, '"') orelse continue;
        if (close == i + 1) continue;
        const rel = text[i + 1 .. close];
        if (!try proc.isFile(job, try std.fs.path.join(a, &.{ job.ctx.root, rel }))) {
            try missing.append(a, rel);
        }
        pos = close + 1;
    }
    if (missing.items.len == 0) return null;
    const joined = try std.mem.join(a, ", ", missing.items);
    return try std.fmt.allocPrint(a, "stale legacy_limits pins for deleted files: {s}", .{joined});
}

fn checkPins(job: *Job) !?[]const u8 {
    const a = job.alloc();
    const rule_path = try std.fs.path.join(a, &.{ job.ctx.root, pin_rule_rel });
    const text = try proc.readFile(job, rule_path);
    const start = std.mem.indexOf(u8, text, legacy_marker) orelse {
        return try std.fmt.allocPrint(a, "missing legacy_limits table in {s}", .{rule_path});
    };
    return stalePins(job, text, start);
}

fn zlinterTests(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    const a = job.alloc();
    const lint_dir = try std.fs.path.join(a, &.{ job.ctx.root, "tools", "lint" });
    if (!try proc.isDir(job, lint_dir)) return job.fail("{s} does not exist", .{lint_dir});
    if (try checkPins(job)) |problem| {
        try job.out.appendSlice(a, problem);
        return false;
    }
    const zig = try proc.needTool(job, "zig");
    const r = try proc.run(job, &.{ zig, "build", "test", "install" }, .{
        .cwd = lint_dir,
        .timeout_s = proc.t_long,
    });
    try job.out.appendSlice(a, try r.combined(a));
    return r.code == 0;
}

/// Result text of `step` captured and cleared from `job.out`, with its verdict.
fn captured(job: *Job, ok: bool) !struct { ok: bool, text: []const u8 } {
    const text = try job.alloc().dupe(u8, job.out.items);
    job.out.clearRetainingCapacity();
    return .{ .ok = ok, .text = text };
}

fn suppressionCanary(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    const tmp = try proc.makeTemp(job, "suppress-canary-");
    defer proc.removeTree(job, tmp);
    const ag = suppression.ast_grep_token;
    const zw = suppression.zwanzig_token;
    const stub = "\npub fn f() void {}\n";
    const build_zig = "const std = @import(\"std\");\npub fn build(_: *std.Build) void {}\n";
    try writeIn(job, tmp, "build.zig", build_zig);
    try writeIn(job, tmp, "bad_ag.zig", "// " ++ ag ++ stub);
    try writeIn(job, tmp, "bad_py.py", "# " ++ ag ++ "\nx = 1\n");
    try writeIn(job, tmp, "bad_zw.zig", "// " ++ zw ++ ": dupe-import, - ok" ++ stub);
    try writeIn(job, tmp, "ok.zig", "// " ++ zw ++ ": integer-overflow" ++ stub);
    const doc_src = "/// " ++ zlinter_token ++ "\npub fn f(x: u32) u32 {\n    return x;\n}\n";
    try writeIn(job, tmp, "bad_doc.zig", doc_src);
    const bad_files = [_][]const u8{ "bad_ag.zig", "bad_py.py", "bad_zw.zig" };
    const bad = try captured(job, try suppression.auditFiles(job, &bad_files, tmp));
    if (bad.ok or lineCount(bad.text) != 3) {
        return job.fail(
            "suppression audit should flag all 3 bad files, got ok={}:\n{s}",
            .{ bad.ok, bad.text },
        );
    }
    const good = try captured(job, try suppression.auditFiles(job, &.{"ok.zig"}, tmp));
    if (!good.ok) {
        return job.fail("suppression audit false-positived on ok.zig:\n{s}", .{good.text});
    }
    const doc = try captured(job, try tools.zlinterPrecommit(job, &.{"bad_doc.zig"}, tmp));
    if (doc.ok or std.mem.indexOf(u8, doc.text, "tiger_disable_guard") == null) {
        return job.fail("zlinter did not reject doc-comment disable:\n{s}", .{doc.text});
    }
    try job.say("rejected ast-grep/zwanzig/doc-zlinter bypasses, ", .{});
    try job.say("allowed non-precommit zwanzig", .{});
    return true;
}

fn zwanzigJson(
    job: *Job,
    exe: []const u8,
    extra: []const []const u8,
    what: []const u8,
) !proc.Json {
    assert(extra.len > 0);
    const a = job.alloc();
    var argv: std.ArrayList([]const u8) = .empty;
    try argv.append(a, exe);
    try argv.appendSlice(a, extra);
    const r = try proc.run(job, argv.items, .{ .cwd = job.ctx.root, .timeout_s = proc.t_short });
    if (r.code != 1) {
        const text = try r.combined(a);
        return job.fail("{s} canary should exit 1, got {d}:\n{s}", .{ what, r.code, text });
    }
    const label = try std.fmt.allocPrint(a, "zwanzig {s} canary", .{what});
    return proc.parseJsonBlob(job, r.stdout, label, r.stderr);
}

/// Fail unless `rules` has every wanted rule; the Python-style miss message is built here.
fn requireRules(job: *Job, what: []const u8, rules: []const []const u8) !void {
    const a = job.alloc();
    const want = [_][]const u8{ "dupe-import", "unreachable-code" };
    const missing = try missingFrom(a, &want, rules);
    if (missing.len == 0) return;
    return job.fail("{s} canary missed {s} (got {s})", .{
        what, try listRepr(a, missing), try listRepr(a, rules),
    });
}

fn zwanzigCanary(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    const a = job.alloc();
    const exe = try zwanzig.resolve(job);
    const tmp = try proc.makeTemp(job, "zwanzig-canary-");
    defer proc.removeTree(job, tmp);
    try writeIn(job, tmp, "canary.zig", canary_zig);
    try writeIn(job, tmp, "clean.zig", canary_snake_zig);
    const f1 = try std.fs.path.join(a, &.{ tmp, "canary.zig" });
    const f2 = try std.fs.path.join(a, &.{ tmp, "clean.zig" });
    const single = [_][]const u8{ "--config", ".zwanzig.precommit.json", "--format", "json", f1 };
    const rules1 = try ruleSet(job, try zwanzigJson(job, exe, &single, "single-file"));
    try requireRules(job, "single-file", rules1);
    var multi: std.ArrayList([]const u8) = .empty;
    try multi.appendSlice(a, &.{ "--format", "json" });
    const cfg = try proc.resolveCfg(job, job.ctx.root, ".zwanzig.precommit.json");
    for (try proc.enabledRules(job, cfg)) |rule| {
        if (!std.mem.eql(u8, rule, "unused-decl")) try multi.appendSlice(a, &.{ "--do", rule });
    }
    try multi.appendSlice(a, &.{ f1, f2 });
    const rules2 = try ruleSet(job, try zwanzigJson(job, exe, multi.items, "multi-file"));
    try requireRules(job, "multi-file", rules2);
    if (has(rules2, "identifier-style") or has(rules2, "unused-decl")) {
        return job.fail("multi-file canary leaked disabled rule: {s}", .{try listRepr(a, rules2)});
    }
    try job.say("single+multi ok: {s}", .{try listRepr(a, rules2)});
    return true;
}

fn jscpdCanary(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    const a = job.alloc();
    const tmp = try proc.makeTemp(job, "jscpd-canary-");
    defer proc.removeTree(job, tmp);
    try writeIn(job, tmp, "src/dup.zig", canary_dup);
    const base_json = "{\"version\": 2, \"fingerprints\": {}}";
    try writeIn(job, tmp, "tools/hygiene/jscpd-baseline.json", base_json);
    try writeIn(job, tmp, "tools/hygiene/hygiene-baseline.json",
        \\{"version": 2, "total_dup_lines": 0, "per_file_unique_dup": {},
        \\ "t2_precommit_dup_lines": 0, "t2_precommit_per_file_unique_dup": {}}
    );
    const baseline = try std.fs.path.join(a, &.{ tmp, "tools", "hygiene", "jscpd-baseline.json" });
    const files: []const []const u8 = &.{"src/dup.zig"};
    const first = try captured(job, try jscpd.precommit(job, baseline, files, tmp));
    if (first.ok or std.mem.indexOf(u8, first.text, "[T2-renamed]") == null) {
        return job.fail(
            "jscpd canary should fail with [T2-renamed], got ok={}:\n{s}",
            .{ first.ok, first.text },
        );
    }
    try writeIn(job, tmp, "src/dup.zig", canary_clean);
    const clean = try captured(job, try jscpd.precommit(job, baseline, files, tmp));
    if (!clean.ok) return job.fail("jscpd canary clean file failed:\n{s}", .{clean.text});
    try job.say("rejected renamed-var+literal T2 clone and passed clean file", .{});
    return true;
}

fn zigmaxCanary(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    return zigmax.canary(job);
}

fn xfileCanary(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    return xfile_recursion.canary(job);
}

fn layersCanary(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    return xfile_layers.canary(job);
}

fn archCanary(job: *Job, args: *const Args) !bool {
    assert(args.files.len == 0);
    return arch_rules.canary(job);
}

/// The nine self-test tasks in report order; the suppression canary runs only after the
/// zlinter tests pass so both never race on `tools/lint/.zig-cache`.
pub fn build(a: Allocator, ctx: *const proc.Ctx, args: *const Args) ![]task.Task {
    assert(args.files.len == 0);
    const tasks = try a.alloc(task.Task, 9);
    tasks[0] = task.Task.init(ctx, "ast-grep test", astGrepTest, args);
    tasks[1] = task.Task.init(ctx, "zlinter tests", zlinterTests, args);
    tasks[2] = task.Task.init(ctx, "suppression canary", suppressionCanary, args);
    tasks[3] = task.Task.init(ctx, "zwanzig canary", zwanzigCanary, args);
    tasks[4] = task.Task.init(ctx, "jscpd canary", jscpdCanary, args);
    tasks[5] = task.Task.init(ctx, "zigmax policy", zigmaxCanary, args);
    tasks[6] = task.Task.init(ctx, "xfile recursion", xfileCanary, args);
    tasks[7] = task.Task.init(ctx, "xfile layers", layersCanary, args);
    tasks[8] = task.Task.init(ctx, "arch rules", archCanary, args);
    task.chain(&tasks[1], &tasks[2]);
    return tasks;
}

test "line counting matches splitlines for canary text" {
    try std.testing.expectEqual(@as(usize, 0), lineCount(""));
    try std.testing.expectEqual(@as(usize, 1), lineCount("x"));
    try std.testing.expectEqual(@as(usize, 2), lineCount("a\nb\n"));
    try std.testing.expectEqual(@as(usize, 3), lineCount("a\nb\nc"));
}

test "canary sources carry the clone and the clean variant" {
    try std.testing.expect(std.mem.indexOf(u8, canary_dup, "pub fn beta") != null);
    try std.testing.expect(std.mem.indexOf(u8, canary_clean, "pub fn gamma") != null);
    try std.testing.expect(std.mem.indexOf(u8, canary_clean, "pub fn beta") == null);
    try std.testing.expect(std.mem.startsWith(u8, canary_zig, "const std = @import"));
}

test "rule set helpers sort, dedupe and report misses" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const want = [_][]const u8{ "dupe-import", "unreachable-code" };
    const got = [_][]const u8{"dupe-import"};
    const missing = try missingFrom(a, &want, &got);
    try std.testing.expectEqual(@as(usize, 1), missing.len);
    try std.testing.expectEqualStrings("['unreachable-code']", try listRepr(a, missing));
    try std.testing.expect(has(&want, "dupe-import"));
    try std.testing.expect(!has(&got, "unreachable-code"));
}
