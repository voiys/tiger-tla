//! Zigmax language policy: keep the repository pure Zig `0.17.1` outside explicit,
//! justified platform/consumer boundaries, and monotonically burn down legacy scripts.
//!
//! - Permanently allowed non-Zig homes exist ONLY where the target ecosystem mandates it
//!   (Apple Metal ObjC bridge, C11/C++17 SDK ABI headers & smoke consumers, published PyPI/
//!   npm/JS wrappers, Homebrew Formula, curl-pipe-sh installer, browser web app, and tiny
//!   POSIX bootstrap shims).
//! - Legacy burn-down scripts (`legacy_burndown`) are shrink-only: touching one prints a
//!   non-blocking nudge; deleting one requires removing its pin (`--mode self-test` checks
//!   every pin still exists on disk).
//! - Any brand-new non-Zig code file outside the allowlist fails pre-commit immediately.
//!   Extensions match case-insensitively (`.PY`), and extensionless files whose first line
//!   is a scripting `#!` shebang are governed exactly like their `.py`/`.sh` cousins.

const std = @import("std");
const proc = @import("proc.zig");
const assert = std.debug.assert;
const Job = proc.Job;

pub const Verdict = enum { zig_or_data, allowed, legacy, forbidden };

const governed_exts = [_][]const u8{
    ".py",  ".sh", ".bash", ".zsh", ".js",  ".mjs", ".cjs", ".ts",
    ".tsx", ".c",  ".cc",   ".cpp", ".cxx", ".h",   ".hpp", ".m",
    ".mm",  ".rb", ".pl",   ".lua", ".go",  ".rs",
};

const allowed_prefixes = [_][]const u8{
    "site/", // Astro documentation & playground website
    "docs/", // Browser playground JS (GitHub Pages)
    "examples/", // Upstream TLA+ example suites
    "stitch/harness/", // External C++ conformance harness
    "packaging/pypi/src/tiger_tla/", // Published PyPI wheel wrapper (must be Python)
    "packaging/npm/", // Published npm CLI launcher
    "packaging/npm-ttla/", // Published npm `ttla` CLI launcher
    "sdk/js/", // Published JS/TS WASM SDK wrapper & smoke test
    "tools/editor/", // Browser playground editor bundle
};

const allowed_exact = [_][]const u8{
    "src/metal_host.m", // Apple Metal ObjC ARC runtime bridge
    "include/ttla_metal.h", // Metal C ABI bridge header
    "include/tiger_tla.h", // Public C11 SDK ABI header
    "include/tiger_tla.hpp", // Public C++17 SDK header
    "tools/embed_c_smoke.c", // C11 SDK consumer smoke test
    "tools/embed_cpp_smoke.cpp", // C++17 SDK consumer smoke test
    "tools/embed_host_safety.c", // C11 host-safety smoke test
    "Formula/tiger-tla.rb", // Homebrew formula manifest
    "install.sh", // curl | sh user installer
    ".githooks/pre-commit", // POSIX git hook shim
    "tools/lint/run.sh", // POSIX linter bootstrap shim
    "tools/hygiene/install_hooks.sh", // POSIX git hooksPath setup shim
};

/// Shrink-only legacy scripts slated to be ported to Zig 0.17.1 or deleted.
/// Strictly sorted. Remove an entry the moment its file is deleted.
pub const legacy_burndown = [_][]const u8{
    "bench/bench_competitors.py",
    "bench/boat_autoresearch.py",
    "bench/check_harvest_tiger.py",
    "bench/gpu_bench.py",
    "bench/harvest_examples.py",
    "bench/symbolic_bench.py",
    "bench/sync_release_assets.py",
    "bench/test_bench_gates.py",
    "tools/corpus_harness.py",
    "tools/fuzztla/run_upstream_check.sh",
    "tools/perf_gate.py",
    "tools/run_conformance.py",
};

fn hasGovernedExt(rel: []const u8) bool {
    const ext = std.fs.path.extension(rel);
    if (ext.len == 0) return false;
    for (governed_exts) |g| {
        if (std.ascii.eqlIgnoreCase(ext, g)) return true;
    }
    return false;
}

/// Allow / legacy / forbid verdict for a path already known to hold governed code.
fn classifyGoverned(rel: []const u8) Verdict {
    for (allowed_exact) |a| {
        if (std.mem.eql(u8, rel, a)) return .allowed;
    }
    for (allowed_prefixes) |p| {
        if (std.mem.startsWith(u8, rel, p)) return .allowed;
    }
    for (legacy_burndown) |leg| {
        if (std.mem.eql(u8, rel, leg)) return .legacy;
    }
    return .forbidden;
}

/// Extension-only verdict (case-insensitive); content is not consulted.
pub fn classify(rel: []const u8) Verdict {
    assert(rel.len > 0);
    assert(rel[0] != '/');
    if (!hasGovernedExt(rel)) return .zig_or_data;
    return classifyGoverned(rel);
}

const shebang_exact = [_][]const u8{ "sh", "bash", "zsh" };
const shebang_prefix = [_][]const u8{ "python", "node", "ruby", "perl", "lua" };

/// True when `head` starts with a `#!` line naming a governed scripting interpreter.
fn shebangScript(head: []const u8) bool {
    if (!std.mem.startsWith(u8, head, "#!")) return false;
    const line_end = std.mem.indexOfAny(u8, head, "\r\n") orelse head.len;
    var tokens = std.mem.tokenizeAny(u8, head[2..line_end], "/ \t");
    while (tokens.next()) |tok| {
        for (shebang_exact) |e| {
            if (std.mem.eql(u8, tok, e)) return true;
        }
        for (shebang_prefix) |p| {
            if (std.mem.startsWith(u8, tok, p)) return true;
        }
    }
    return false;
}

/// First bytes of the regular file `<work_root>/<rel>`; null for non-files (dirs, gitlinks).
fn readHead(job: *Job, work_root: []const u8, rel: []const u8, buf: []u8) !?[]const u8 {
    assert(buf.len > 2);
    const full = try std.fs.path.join(job.alloc(), &.{ work_root, rel });
    if (!try proc.isFile(job, full)) return null;
    return try std.Io.Dir.cwd().readFile(job.ctx.io, full, buf);
}

/// Verdict for `rel` under `work_root`: extension first, then a `#!` scripting shebang on
/// extensionless files (so `tools/helper` with `#!/usr/bin/env python3` cannot slip through).
pub fn classifyFile(job: *Job, work_root: []const u8, rel: []const u8) !Verdict {
    const by_ext = classify(rel);
    if (by_ext != .zig_or_data) return by_ext;
    if (std.fs.path.extension(rel).len != 0) return .zig_or_data;
    var buf: [128]u8 = undefined;
    const head = try readHead(job, work_root, rel, &buf) orelse return .zig_or_data;
    if (!shebangScript(head)) return .zig_or_data;
    return classifyGoverned(rel);
}

const forbidden_note = "{s}: new non-Zig code file forbidden (we zigmax here): write tooling in " ++
    "Zig 0.17.1 (allowed non-Zig homes: Metal ObjC bridge, C/C++ SDK headers/smokes, " ++
    "published PyPI/npm/JS wrappers, Formula, install.sh, site/)\n";

/// Check `files` (relative to `work_root`) under Zigmax: forbidden files fail; legacy files
/// emit a `warn ` nudge.
pub fn auditFiles(job: *Job, files: []const []const u8, work_root: []const u8) !bool {
    assert(files.len > 0);
    assert(std.fs.path.isAbsolute(work_root));
    var bad: usize = 0;
    for (files) |rel| {
        switch (try classifyFile(job, work_root, rel)) {
            .zig_or_data, .allowed => {},
            .legacy => try job.say(
                "warn {s}:1:1 [zigmax] legacy non-Zig script slated for Zig 0.17.1 port/removal\n",
                .{rel},
            ),
            .forbidden => {
                bad += 1;
                try job.say(forbidden_note, .{rel});
            },
        }
    }
    return bad == 0;
}

/// Fail if any `legacy_burndown` entry was deleted from disk without removing its pin.
pub fn checkBurndownPins(job: *Job) ![]const []const u8 {
    const a = job.alloc();
    var missing: std.ArrayList([]const u8) = .empty;
    for (legacy_burndown) |rel| {
        const full = try std.fs.path.join(a, &.{ job.ctx.root, rel });
        if (!try proc.isFile(job, full)) try missing.append(a, rel);
    }
    return missing.items;
}

/// Full-repo sweep over `git ls-files`: enforces zero unauthorized non-Zig files and live pins.
pub fn sweep(job: *Job) !bool {
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const a = job.alloc();
    const r = try proc.run(job, &.{ "git", "ls-files", "-z" }, .{
        .cwd = job.ctx.root,
        .timeout_s = 30,
    });
    if (r.code != 0) return job.fail("zigmax: git ls-files failed:\n{s}", .{try r.combined(a)});
    var allowed_n: usize = 0;
    var legacy_n: usize = 0;
    var bad_n: usize = 0;
    var it = std.mem.splitScalar(u8, r.stdout, 0);
    while (it.next()) |rel| {
        if (rel.len == 0) continue;
        switch (try classifyFile(job, job.ctx.root, rel)) {
            .zig_or_data => {},
            .allowed => allowed_n += 1,
            .legacy => legacy_n += 1,
            .forbidden => {
                bad_n += 1;
                try job.say("forbidden: {s}\n", .{rel});
            },
        }
    }
    const stale = try checkBurndownPins(job);
    for (stale) |rel| try job.say("stale legacy_burndown pin (file deleted): {s}\n", .{rel});
    try job.say(
        "zigmax: {d} allowed boundary file(s), {d} legacy burn-down, {d} forbidden, " ++
            "{d} stale pin(s)",
        .{ allowed_n, legacy_n, bad_n, stale.len },
    );
    return bad_n == 0 and stale.len == 0;
}

/// Pure classification canary: extension rules (any case), allowlist, legacy pin.
fn classifyCanary(job: *Job) !void {
    const bad = [_][]const u8{
        "tools/new_helper.py", "tools/new_script.sh", "src/hack.js", "tools/HACK.PY", "src/x.Sh",
    };
    for (bad) |p| {
        if (classify(p) != .forbidden) return job.fail("zigmax failed to forbid {s}", .{p});
    }
    const ok = [_][]const u8{
        "tools/check_version_sync.zig",
        "packaging/pypi/src/tiger_tla/cli.py",
        "src/metal_host.m",
        "sdk/js/tiger-tla-core.mjs",
        "Formula/tiger-tla.rb",
    };
    for (ok) |p| {
        const v = classify(p);
        if (v != .zig_or_data and v != .allowed) {
            return job.fail("zigmax wrongly blocked {s}", .{p});
        }
    }
    if (classify("tools/perf_gate.py") != .legacy) {
        return job.fail("zigmax failed to mark tools/perf_gate.py as legacy", .{});
    }
}

const AuditCase = struct { rel: []const u8, text: []const u8, passes: bool };

const audit_cases = [_]AuditCase{
    .{ .rel = "tools/HACK.PY", .text = "print(1)\n", .passes = false },
    .{ .rel = "tools/helper", .text = "#!/usr/bin/env python3\nprint(1)\n", .passes = false },
    .{ .rel = "tools/runme", .text = "#!/bin/bash\necho hi\n", .passes = false },
    .{ .rel = "tools/notes", .text = "plain text, no shebang\n", .passes = true },
    .{ .rel = "tools/tool.zig", .text = "pub fn main() void {}\n", .passes = true },
    .{ .rel = ".githooks/pre-commit", .text = "#!/bin/sh\nexit 0\n", .passes = true },
};

/// End-to-end `auditFiles` canary on a temp tree: uppercase extensions and extensionless
/// shebang scripts must fail, allowlisted shims and plain files must pass.
fn auditCanary(job: *Job) !void {
    const a = job.alloc();
    const tmp = try proc.makeTemp(job, "zigmax-canary-");
    defer proc.removeTree(job, tmp);
    const mark = job.out.items.len;
    for (audit_cases) |c| {
        const path = try std.fs.path.join(a, &.{ tmp, c.rel });
        try proc.makeParent(job, path);
        try proc.writeFile(job, path, c.text);
        const ok = try auditFiles(job, &.{c.rel}, tmp);
        if (ok != c.passes) {
            const verb: []const u8 = if (c.passes) "pass" else "reject";
            return job.fail("zigmax auditFiles should {s} {s}", .{ verb, c.rel });
        }
    }
    job.out.shrinkRetainingCapacity(mark);
}

/// Self-test canary: burndown pin monotonicity, classification and end-to-end audit.
pub fn canary(job: *Job) !bool {
    assert(std.fs.path.isAbsolute(job.ctx.root));
    const stale = try checkBurndownPins(job);
    if (stale.len > 0) {
        return job.fail("stale zigmax legacy_burndown pins: {s}", .{
            try std.mem.join(job.alloc(), ", ", stale),
        });
    }
    try classifyCanary(job);
    try auditCanary(job);
    try job.say(
        "forbade new .py/.PY/.sh/.js + shebang scripts, kept {d} justified boundaries, " ++
            "verified {d} burndown pins",
        .{ allowed_exact.len + allowed_prefixes.len, legacy_burndown.len },
    );
    return true;
}

test "classify separates zig, justified boundaries, legacy burndown, and forbidden files" {
    try std.testing.expectEqual(Verdict.zig_or_data, classify("tools/foo.zig"));
    try std.testing.expectEqual(Verdict.zig_or_data, classify("README.md"));
    try std.testing.expectEqual(Verdict.allowed, classify("packaging/pypi/src/tiger_tla/cli.py"));
    try std.testing.expectEqual(Verdict.allowed, classify("packaging/npm/bin/ttla.mjs"));
    try std.testing.expectEqual(Verdict.allowed, classify("src/metal_host.m"));
    try std.testing.expectEqual(Verdict.allowed, classify("include/tiger_tla.h"));
    try std.testing.expectEqual(Verdict.allowed, classify("site/src/pages/index.ts"));
    try std.testing.expectEqual(Verdict.legacy, classify("tools/perf_gate.py"));
    try std.testing.expectEqual(Verdict.forbidden, classify("tools/hygiene/lint_runner.py"));
    try std.testing.expectEqual(Verdict.forbidden, classify("packaging/check_version_sync.py"));
    try std.testing.expectEqual(Verdict.forbidden, classify("tools/new_script.sh"));
}

test "extension matching is case-insensitive" {
    try std.testing.expectEqual(Verdict.forbidden, classify("tools/hack.PY"));
    try std.testing.expectEqual(Verdict.forbidden, classify("tools/HACK.Sh"));
    try std.testing.expectEqual(Verdict.forbidden, classify("src/x.JS"));
    try std.testing.expectEqual(Verdict.allowed, classify("sdk/js/Core.MJS"));
    try std.testing.expectEqual(Verdict.legacy, classify("tools/perf_gate.py"));
    try std.testing.expectEqual(Verdict.zig_or_data, classify("tools/readme.PYX"));
}

test "shebangScript flags scripting interpreters only" {
    try std.testing.expect(shebangScript("#!/usr/bin/env python3\nprint(1)\n"));
    try std.testing.expect(shebangScript("#!/bin/sh\n"));
    try std.testing.expect(shebangScript("#!/bin/bash -e\n"));
    try std.testing.expect(shebangScript("#!/usr/bin/env -S node --flag\n"));
    try std.testing.expect(shebangScript("#!/usr/bin/zsh\r\n"));
    try std.testing.expect(shebangScript("#! /usr/bin/ruby\n"));
    try std.testing.expect(shebangScript("#!/usr/bin/perl\n"));
    try std.testing.expect(shebangScript("#!/usr/bin/env lua5.4\n"));
    try std.testing.expect(!shebangScript("#!/usr/bin/env zig run\n"));
    try std.testing.expect(!shebangScript("echo '#!/bin/sh'\n"));
    try std.testing.expect(!shebangScript("plain text\n"));
    try std.testing.expect(!shebangScript(""));
    try std.testing.expect(!shebangScript("print(1)\n#!/usr/bin/python\n"));
}

test "governed shebang scripts follow the same allowlist as extensions" {
    try std.testing.expectEqual(Verdict.allowed, classifyGoverned(".githooks/pre-commit"));
    try std.testing.expectEqual(Verdict.forbidden, classifyGoverned("tools/helper"));
}

test "legacy_burndown table is strictly sorted with no duplicates" {
    for (legacy_burndown, 0..) |path, idx| {
        try std.testing.expect(hasGovernedExt(path));
        if (idx > 0) {
            try std.testing.expect(std.mem.lessThan(u8, legacy_burndown[idx - 1], path));
        }
    }
}
