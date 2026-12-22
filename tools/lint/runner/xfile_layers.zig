//! Declarative layer DAG linter and shrink-only `src/ast.zig` import fence (`--mode xfile-layers`).
//!
//! Generalizes `tools/ast-grep/rules/precommit/zig-no-pipeline-cycle.yml` across the ten engine
//! layers (`ast`, `core_ir`, `eval`, `general_ir`, `gpu`, `symbolic`, `btor2`, `por`, `pipeline`,
//! `cli`) using `std.zig.Tokenizer` (immune to comments, strings, and multiline literals, zero AST
//! allocation). Relative `@import("...")` paths are resolved against the importing file's directory
//! so nested modules such as `src/pcal/ast.zig` are never confused with `src/ast.zig`.
//!
//! Both legacy layer edges and legacy `src/ast.zig` importers are shrink-only ratchets: adding a
//! new violation or leaving a stale pin fails loudly.

const std = @import("std");
const assert = std.debug.assert;
const proc = @import("proc.zig");
const pins_mod = @import("ast_fence_pins.zig");
const Allocator = std.mem.Allocator;
const Job = proc.Job;

const skip_dirs = [_][]const u8{ ".zig-cache", "zig-out", "zig-pkg", "node_modules", ".git" };
const max_report: usize = 30;

pub const Layer = enum {
    ast,
    core_ir,
    eval,
    general_ir,
    gpu,
    symbolic,
    btor2,
    por,
    pipeline,
    cli,
};

pub const EdgePin = struct {
    from: []const u8,
    to: []const u8,
};

/// Allowed cross-layer dependencies (strict DAG; `from` may import `to`).
fn layerAllows(from: Layer, to: Layer) bool {
    if (from == to) return true;
    return switch (from) {
        .ast => false,
        .core_ir => to == .ast,
        .eval => to == .ast or to == .core_ir,
        .general_ir => to == .ast or to == .core_ir or to == .eval,
        .por => to == .ast or to == .core_ir or to == .eval,
        .gpu => to == .ast or to == .core_ir or to == .eval or to == .general_ir,
        .symbolic => to == .ast or to == .core_ir or to == .eval,
        .btor2 => to == .ast or to == .core_ir or to == .eval,
        .pipeline => to != .pipeline and to != .cli,
        .cli => to != .cli,
    };
}

/// Shrink-only legacy layer violations pinned until the upward edges are removed.
/// Strictly sorted by `(from, to)`.
pub const legacy_layer_edges = [_]EdgePin{
    .{ .from = "src/btor2_schema.zig", .to = "src/gpu_lower.zig" },
    .{ .from = "src/eval.zig", .to = "src/general_ir.zig" },
    .{ .from = "src/eval_calls_b.zig", .to = "src/general_ir.zig" },
    .{ .from = "src/eval_entry.zig", .to = "src/general_ir.zig" },
    .{ .from = "src/eval_setup_props.zig", .to = "src/general_ir.zig" },
};

pub const Config = struct {
    ast_pins: []const []const u8 = &pins_mod.ast_import_pins,
    edge_pins: []const EdgePin = &legacy_layer_edges,
};

fn layerOf(rel: []const u8) ?Layer {
    assert(rel.len > 0);
    if (!std.mem.startsWith(u8, rel, "src/")) return null;
    const sub = rel["src/".len..];
    if (std.mem.indexOfScalar(u8, sub, '/') != null) return null;
    if (!std.mem.endsWith(u8, sub, ".zig")) return null;
    const stem = sub[0 .. sub.len - 4];
    if (std.mem.eql(u8, stem, "main")) return .cli;
    const entries = [_]struct { name: []const u8, prefix: []const u8, layer: Layer }{
        .{ .name = "ast", .prefix = "ast_", .layer = .ast },
        .{ .name = "core_ir", .prefix = "core_ir_", .layer = .core_ir },
        .{ .name = "eval", .prefix = "eval_", .layer = .eval },
        .{ .name = "core_desugar", .prefix = "core_desugar_", .layer = .eval },
        .{ .name = "general_ir", .prefix = "general_ir_", .layer = .general_ir },
        .{ .name = "gpu", .prefix = "gpu_", .layer = .gpu },
        .{ .name = "symbolic", .prefix = "symbolic_", .layer = .symbolic },
        .{ .name = "btor2", .prefix = "btor2_", .layer = .btor2 },
        .{ .name = "por", .prefix = "por_", .layer = .por },
        .{ .name = "pipeline", .prefix = "pipeline_", .layer = .pipeline },
        .{ .name = "cli", .prefix = "cli_", .layer = .cli },
    };
    for (entries) |e| {
        if (std.mem.eql(u8, stem, e.name) or std.mem.startsWith(u8, stem, e.prefix)) {
            return e.layer;
        }
    }
    return null;
}

fn isAstFenceExempt(rel: []const u8) bool {
    assert(rel.len > 0);
    if (std.mem.eql(u8, rel, "src/ast.zig")) return true;
    if (std.mem.eql(u8, rel, "src/core_desugar.zig")) return true;
    if (std.mem.eql(u8, rel, "src/core_desugar_forms.zig")) return true;
    if (std.mem.eql(u8, rel, "src/core_desugar_rec.zig")) return true;
    if (std.mem.eql(u8, rel, "src/core_desugar_res.zig")) return true;
    return std.mem.startsWith(u8, rel, "src/parser") or
        std.mem.startsWith(u8, rel, "src/core_ir");
}

fn findPinIdx(pins: []const []const u8, rel: []const u8) ?usize {
    for (pins, 0..) |p, idx| {
        if (std.mem.eql(u8, p, rel)) return idx;
    }
    return null;
}

fn findEdgeIdx(edges: []const EdgePin, from: []const u8, to: []const u8) ?usize {
    for (edges, 0..) |e, idx| {
        if (std.mem.eql(u8, e.from, from) and std.mem.eql(u8, e.to, to)) return idx;
    }
    return null;
}

fn unquoteZigImport(a: Allocator, from_rel: []const u8, tok_slice: []const u8) !?[]const u8 {
    assert(from_rel.len > 0);
    if (tok_slice.len < 2 or tok_slice[0] != '"' or tok_slice[tok_slice.len - 1] != '"') {
        return null;
    }
    const raw = tok_slice[1 .. tok_slice.len - 1];
    if (!std.mem.endsWith(u8, raw, ".zig")) return null;
    const dir = std.fs.path.dirname(from_rel) orelse "";
    const resolved = if (dir.len == 0)
        try std.fs.path.resolvePosix(a, &.{raw})
    else
        try std.fs.path.resolvePosix(a, &.{ dir, raw });
    assert(resolved.len > 0);
    return resolved;
}

/// Extract resolved `.zig` targets from `@import("...")` tokens in `src`.
fn scanImports(
    a: Allocator,
    from_rel: []const u8,
    src: [:0]const u8,
    out: *std.ArrayList([]const u8),
) !void {
    assert(from_rel.len > 0);
    out.clearRetainingCapacity();
    var tok = std.zig.Tokenizer.init(src);
    while (true) {
        const t = tok.next();
        if (t.tag == .eof) break;
        if (t.tag != .builtin) continue;
        const name = src[t.loc.start..t.loc.end];
        if (!std.mem.eql(u8, name, "@import")) continue;
        const lp = tok.next();
        if (lp.tag != .l_paren) continue;
        const lit = tok.next();
        if (lit.tag != .string_literal) continue;
        const lit_slice = src[lit.loc.start..lit.loc.end];
        const resolved = try unquoteZigImport(a, from_rel, lit_slice) orelse continue;
        try out.append(a, resolved);
    }
}

const State = struct {
    seen_ast: []bool,
    seen_edge: []bool,
    issues: std.ArrayList([]const u8) = .empty,
    edges_checked: usize = 0,
    ast_imports: usize = 0,
};

fn recordIssue(a: Allocator, s: *State, comptime fmt: []const u8, args: anytype) !void {
    if (s.issues.items.len < max_report) {
        try s.issues.append(a, try std.fmt.allocPrint(a, fmt, args));
    } else {
        try s.issues.append(a, "");
    }
}

fn checkFile(
    a: Allocator,
    cfg: Config,
    rel: []const u8,
    src: [:0]const u8,
    imports: *std.ArrayList([]const u8),
    st: *State,
) !void {
    assert(rel.len > 0);
    try scanImports(a, rel, src, imports);
    const from_layer = layerOf(rel);
    var file_imports_ast = false;
    for (imports.items) |tgt| {
        if (std.mem.eql(u8, tgt, "src/ast.zig")) file_imports_ast = true;
        const fl = from_layer orelse continue;
        const tl = layerOf(tgt) orelse continue;
        if (fl == tl) continue;
        st.edges_checked += 1;
        if (layerAllows(fl, tl)) continue;
        if (findEdgeIdx(cfg.edge_pins, rel, tgt)) |ei| {
            st.seen_edge[ei] = true;
            continue;
        }
        try recordIssue(
            a,
            st,
            "layer violation: {s} ({s}) must not @import \"{s}\" ({s})",
            .{ rel, @tagName(fl), tgt, @tagName(tl) },
        );
    }
    if (!file_imports_ast or isAstFenceExempt(rel)) return;
    st.ast_imports += 1;
    if (findPinIdx(cfg.ast_pins, rel)) |pi| {
        st.seen_ast[pi] = true;
        return;
    }
    try recordIssue(
        a,
        st,
        "ast.zig import fence: {s} is not in parser*/core_ir* or ast_fence_pins.zig",
        .{rel},
    );
}

fn reportStalePins(a: Allocator, cfg: Config, st: *State) !void {
    assert(st.seen_ast.len == cfg.ast_pins.len);
    assert(st.seen_edge.len == cfg.edge_pins.len);
    for (cfg.ast_pins, st.seen_ast) |pin, seen| {
        if (!seen) {
            try recordIssue(
                a,
                st,
                "stale ast.zig fence pin: remove {s} from ast_fence_pins.zig",
                .{pin},
            );
        }
    }
    for (cfg.edge_pins, st.seen_edge) |edge, seen| {
        if (!seen) {
            try recordIssue(
                a,
                st,
                "stale layer edge pin: remove {s} -> {s} from legacy_layer_edges",
                .{ edge.from, edge.to },
            );
        }
    }
}

/// Run the layer DAG + `src/ast.zig` import fence across `<work_root>/src`.
pub fn runWithConfig(job: *Job, work_root: []const u8, cfg: Config) !bool {
    assert(work_root.len > 0);
    assert(std.fs.path.isAbsolute(work_root));
    const a = job.alloc();
    const src_dir = try std.fs.path.join(a, &.{ work_root, "src" });
    const abs_files = try proc.listTree(job, src_dir, &.{".zig"}, &skip_dirs);
    var st: State = .{
        .seen_ast = try a.alloc(bool, cfg.ast_pins.len),
        .seen_edge = try a.alloc(bool, cfg.edge_pins.len),
    };
    @memset(st.seen_ast, false);
    @memset(st.seen_edge, false);
    var imports: std.ArrayList([]const u8) = .empty;
    for (abs_files) |abs| {
        assert(abs.len > work_root.len + 1);
        const rel = abs[work_root.len + 1 ..];
        const raw = try proc.readFile(job, abs);
        if (std.mem.indexOf(u8, raw, "@import") == null) continue;
        const src = try a.dupeSentinel(u8, raw, 0);
        try checkFile(a, cfg, rel, src, &imports, &st);
    }
    try reportStalePins(a, cfg, &st);
    if (st.issues.items.len > 0) {
        const shown = @min(st.issues.items.len, max_report);
        for (st.issues.items[0..shown]) |msg| try job.say("{s}\n", .{msg});
        if (st.issues.items.len > max_report) {
            try job.say("... and {d} more\n", .{st.issues.items.len - max_report});
        }
        try job.say(
            "xfile_layers: {d} violation(s) ({d} files, {d} ast pins, {d} edge pins)",
            .{ st.issues.items.len, abs_files.len, cfg.ast_pins.len, cfg.edge_pins.len },
        );
        return false;
    }
    try job.say(
        "0 violation(s) across {d} files ({d} layer edges, {d} ast pins, {d} edge pins)",
        .{ abs_files.len, st.edges_checked, cfg.ast_pins.len, cfg.edge_pins.len },
    );
    return true;
}

pub fn run(job: *Job, work_root: []const u8) !bool {
    return runWithConfig(job, work_root, .{});
}

const Fixture = struct { rel: []const u8, src: []const u8 };

fn canaryCase(
    job: *Job,
    files: []const Fixture,
    cfg: Config,
    want_clean: bool,
    what: []const u8,
) !void {
    assert(files.len > 0);
    assert(what.len > 0);
    const tmp = try proc.makeTemp(job, "xfile-layers-canary-");
    defer proc.removeTree(job, tmp);
    const a = job.alloc();
    for (files) |f| {
        const full = try std.fs.path.join(a, &.{ tmp, f.rel });
        try proc.makeParent(job, full);
        try proc.writeFile(job, full, f.src);
    }
    const clean = try runWithConfig(job, tmp, cfg);
    job.out.clearRetainingCapacity();
    if (clean != want_clean) return job.fail("xfile_layers {s}", .{what});
}

/// Self-test proving layer DAG violations, ast.zig fence, relative imports, and stale pins fire.
pub fn canary(job: *Job) !bool {
    assert(job.ctx.root.len > 0);
    const clean_files = [_]Fixture{
        .{ .rel = "src/ast.zig", .src = "pub const X = u32;\n" },
        .{ .rel = "src/parser_x.zig", .src = "const ast = @import(\"ast.zig\");\n" },
        .{ .rel = "src/eval.zig", .src = "const ast = @import(\"ast.zig\");\n" },
        .{ .rel = "src/pcal/action.zig", .src = "const ast = @import(\"ast.zig\");\n" },
    };
    const clean_pins = [_][]const u8{"src/eval.zig"};
    try canaryCase(job, &clean_files, .{ .ast_pins = &clean_pins, .edge_pins = &.{} }, true, "fp");

    const unpinned_ast = [_]Fixture{
        .{ .rel = "src/ast.zig", .src = "pub const X = u32;\n" },
        .{ .rel = "src/eval.zig", .src = "const ast = @import(\"ast.zig\");\n" },
    };
    try canaryCase(
        job,
        &unpinned_ast,
        .{ .ast_pins = &.{}, .edge_pins = &.{} },
        false,
        "missed unpinned ast.zig import",
    );

    const bad_layer = [_]Fixture{
        .{ .rel = "src/ast.zig", .src = "const e = @import(\"eval.zig\");\n" },
        .{ .rel = "src/eval.zig", .src = "pub const Y = u32;\n" },
    };
    try canaryCase(
        job,
        &bad_layer,
        .{ .ast_pins = &.{}, .edge_pins = &.{} },
        false,
        "missed ast -> eval layer violation",
    );

    const stale_ast = [_]Fixture{
        .{ .rel = "src/ast.zig", .src = "pub const X = u32;\n" },
    };
    try canaryCase(
        job,
        &stale_ast,
        .{ .ast_pins = &.{"src/eval.zig"}, .edge_pins = &.{} },
        false,
        "missed stale ast fence pin",
    );

    const stale_edge = [_]Fixture{
        .{ .rel = "src/ast.zig", .src = "pub const X = u32;\n" },
    };
    const old_edges = [_]EdgePin{.{ .from = "src/eval.zig", .to = "src/general_ir.zig" }};
    try canaryCase(
        job,
        &stale_edge,
        .{ .ast_pins = &.{}, .edge_pins = &old_edges },
        false,
        "missed stale layer edge pin",
    );

    try job.say("caught layer violation, unpinned ast import, stale pins; ignored pcal/ast", .{});
    return true;
}

test "ast_import_pins and legacy_layer_edges are strictly sorted" {
    const ast_pins: []const []const u8 = &pins_mod.ast_import_pins;
    for (ast_pins, 0..) |p, idx| {
        try std.testing.expect(!isAstFenceExempt(p));
        if (idx > 0) try std.testing.expect(std.mem.lessThan(u8, ast_pins[idx - 1], p));
    }
    const edges: []const EdgePin = &legacy_layer_edges;
    for (edges, 0..) |e, idx| {
        const fl = layerOf(e.from).?;
        const tl = layerOf(e.to).?;
        try std.testing.expect(!layerAllows(fl, tl));
        if (idx > 0) {
            const prev = edges[idx - 1];
            const ord = std.mem.order(u8, prev.from, e.from);
            try std.testing.expect(
                ord == .lt or (ord == .eq and std.mem.lessThan(u8, prev.to, e.to)),
            );
        }
    }
}

test "layerAllows enforces strict DAG" {
    try std.testing.expect(layerAllows(.eval, .ast));
    try std.testing.expect(layerAllows(.gpu, .general_ir));
    try std.testing.expect(layerAllows(.pipeline, .symbolic));
    try std.testing.expect(layerAllows(.cli, .pipeline));
    try std.testing.expect(!layerAllows(.ast, .eval));
    try std.testing.expect(!layerAllows(.eval, .general_ir));
    try std.testing.expect(!layerAllows(.general_ir, .por));
    try std.testing.expect(!layerAllows(.btor2, .gpu));
    try std.testing.expect(!layerAllows(.pipeline, .cli));
}
