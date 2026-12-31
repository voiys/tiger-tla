//! Built-in agent skill loader for `ttla skill` (stdout, `--list`, `--guide <slug>`, `--json`)
//! and MCP `ttla://skill` + `ttla://skill/references/<slug>.md` resources.
//!
//! Embeds the canonical `skills/tiger-tla/` tree directly from disk via `build.zig` anonymous
//! imports attached ONLY to the CLI executable (never to WASM or `libtiger_tla`).
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const error_codes = @import("tiger_tla_internal").error_codes;

pub const skill_version: []const u8 = build_options.version;
pub const resource_uri = "ttla://skill";

pub const mcp_tool_names = [_][]const u8{
    "sany_parse",
    "sany_symbol",
    "tlc_smoke",
    "tlc_explore",
    "tlc_check",
    "ttla_conform",
    "ttla_explain",
};

pub const Guide = struct {
    slug: []const u8,
    uri: []const u8,
    title: []const u8,
    summary: []const u8,
    content: []const u8,
};

pub const skill_markdown: []const u8 = @embedFile("skill_root");

pub const guides = [_]Guide{
    .{
        .slug = "model",
        .uri = "ttla://skill/references/model.md",
        .title = "Modeling real code in TLA+",
        .summary = "Code-to-model boundaries, PlusCal, .cfg review, action framing, safety shapes.",
        .content = @embedFile("skill_guide_model"),
    },
    .{
        .slug = "evidence",
        .uri = "ttla://skill/references/evidence.md",
        .title = "Evidence, anti-theater & quality gates",
        .summary = "Vacuity, observations, oracle-only mutation, negative controls, bounds.",
        .content = @embedFile("skill_guide_evidence"),
    },
    .{
        .slug = "diagnose",
        .uri = "ttla://skill/references/diagnose.md",
        .title = "Diagnosing slow checks and high RAM",
        .summary = "--perf-report -json, candidate fanout, cheap-clause contrast, engine levers.",
        .content = @embedFile("skill_guide_diagnose"),
    },
    .{
        .slug = "rewrite",
        .uri = "ttla://skill/references/rewrite.md",
        .title = "Same-state rewrites and ghost variables",
        .summary = "Keyed joins, quorum cardinality, 1-bit latches, 3-valued partiality, replay.",
        .content = @embedFile("skill_guide_rewrite"),
    },
    .{
        .slug = "reduce",
        .uri = "ttla://skill/references/reduce.md",
        .title = "State-graph reductions",
        .summary = "Symmetry, VIEW, POR, count/zone quotients, mover contraction, refinement.",
        .content = @embedFile("skill_guide_reduce"),
    },
    .{
        .slug = "prove",
        .uri = "ttla://skill/references/prove.md",
        .title = "Unbounded proofs & symbolic checking",
        .summary = "--prove CTI loop, --symbolic, IC3/BTOR2, domain/totality invariants, scope.",
        .content = @embedFile("skill_guide_prove"),
    },
    .{
        .slug = "progress",
        .uri = "ttla://skill/references/progress.md",
        .title = "Temporal properties, stability judo & liveness",
        .summary = "6-shape temporal menu, [][A]_vars stability judo, WF/SF, lasso debugging.",
        .content = @embedFile("skill_guide_progress"),
    },
    .{
        .slug = "trace",
        .uri = "ttla://skill/references/trace.md",
        .title = "Trace validation & counterexample triage",
        .summary = "--diff-trace, NDJSON/ITF validation, per-row --require-all-fields, replay.",
        .content = @embedFile("skill_guide_trace"),
    },
    .{
        .slug = "hunt",
        .uri = "ttla://skill/references/hunt.md",
        .title = "Autonomous bug hunting & release audits",
        .summary = "5-phase code audit: brief, MC_hunt configs, ttla conform, repro ledger.",
        .content = @embedFile("skill_guide_hunt"),
    },
};

comptime {
    assert(skill_markdown.len > 1000);
    assert(mcp_tool_names.len == 7);
    assert(guides.len == 9);
    for (guides) |g| {
        assert(g.slug.len > 0);
        assert(g.content.len > 500);
    }
}

pub fn find_guide(slug: []const u8) ?*const Guide {
    assert(guides.len == 9);
    assert(slug.len <= 1024);
    for (&guides) |*g| {
        if (std.mem.eql(u8, g.slug, slug)) return g;
    }
    return null;
}

pub fn find_guide_by_uri(uri: []const u8) ?*const Guide {
    assert(guides.len == 9);
    assert(uri.len <= 4096);
    for (&guides) |*g| {
        if (std.mem.eql(u8, g.uri, uri)) return g;
    }
    return null;
}

pub fn write_skill_markdown(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(skill_markdown.len > 1000);
    assert(resource_uri.len > 0);
    try w.writeAll(skill_markdown);
}

pub fn write_guides_json_array(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(guides.len == 9);
    assert(resource_uri.len > 0);
    try w.writeByte('[');
    for (guides, 0..) |g, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"slug\":");
        try error_codes.write_json_string(w, g.slug);
        try w.writeAll(",\"uri\":");
        try error_codes.write_json_string(w, g.uri);
        try w.writeAll(",\"title\":");
        try error_codes.write_json_string(w, g.title);
        try w.writeAll(",\"summary\":");
        try error_codes.write_json_string(w, g.summary);
        try w.writeByte('}');
    }
    try w.writeByte(']');
}

pub fn write_skill_json(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(skill_markdown.len > 1000);
    assert(mcp_tool_names.len == 7);
    try w.writeAll("{\"name\":\"tiger-tla\",\"version\":");
    try error_codes.write_json_string(w, skill_version);
    try w.writeAll(",\"uri\":");
    try error_codes.write_json_string(w, resource_uri);
    try w.writeAll(",\"mimeType\":\"text/markdown\",\"tools\":[");
    for (mcp_tool_names, 0..) |t, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, t);
    }
    try w.writeAll("],\"guides\":");
    try write_guides_json_array(w);
    try w.writeAll(",\"content\":");
    try error_codes.write_json_string(w, skill_markdown);
    try w.writeAll("}\n");
}

fn write_guide_json(w: *std.Io.Writer, g: *const Guide) std.Io.Writer.Error!void {
    assert(g.slug.len > 0);
    assert(g.content.len > 500);
    try w.writeAll("{\"slug\":");
    try error_codes.write_json_string(w, g.slug);
    try w.writeAll(",\"version\":");
    try error_codes.write_json_string(w, skill_version);
    try w.writeAll(",\"uri\":");
    try error_codes.write_json_string(w, g.uri);
    try w.writeAll(",\"title\":");
    try error_codes.write_json_string(w, g.title);
    try w.writeAll(",\"mimeType\":\"text/markdown\",\"content\":");
    try error_codes.write_json_string(w, g.content);
    try w.writeAll("}\n");
}

fn write_list_text(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(guides.len == 9);
    assert(skill_version.len > 0);
    try w.print("tiger-tla skill v{s} (root: {s})\n\nGuides (`ttla skill --guide <slug>`):\n", .{
        skill_version, resource_uri,
    });
    for (guides) |g| {
        try w.print("  {s:<10}  {s}  ({s})\n", .{ g.slug, g.summary, g.uri });
    }
}

fn write_list_json(w: *std.Io.Writer) std.Io.Writer.Error!void {
    assert(guides.len == 9);
    assert(skill_version.len > 0);
    try w.writeAll("{\"name\":\"tiger-tla\",\"version\":");
    try error_codes.write_json_string(w, skill_version);
    try w.writeAll(",\"uri\":");
    try error_codes.write_json_string(w, resource_uri);
    try w.writeAll(",\"guides\":");
    try write_guides_json_array(w);
    try w.writeAll("}\n");
}

pub const skill_usage =
    \\Usage: ttla skill [--list | --guide <slug>] [--json|-json]
    \\
    \\Emit the built-in tiger-tla agent SKILL.md or a focused deep guide to stdout.
    \\
    \\  --list           list available deep guide slugs and MCP resource URIs
    \\  --guide SLUG     emit one guide (model, evidence, diagnose, rewrite,
    \\                   reduce, prove, progress, trace, hunt)
    \\  --json, -json    emit structured JSON
    \\  --help, -h       show this help
    \\
;

const ParsedSkillArgs = struct {
    json_out: bool = false,
    list_guides: bool = false,
    help: bool = false,
    guide_slug: ?[]const u8 = null,
};

fn parse_skill_args(
    argv: []const []const u8,
    w: *std.Io.Writer,
) std.Io.Writer.Error!?ParsedSkillArgs {
    assert(argv.len < std.math.maxInt(u32));
    assert(guides.len == 9);
    var out: ParsedSkillArgs = .{};
    var i: usize = 0;
    while (i < argv.len) : (i += 1) {
        const arg = argv[i];
        if (std.mem.eql(u8, arg, "--json") or std.mem.eql(u8, arg, "-json")) {
            out.json_out = true;
        } else if (std.mem.eql(u8, arg, "--list") or std.mem.eql(u8, arg, "-list")) {
            out.list_guides = true;
        } else if (std.mem.eql(u8, arg, "--guide") or std.mem.eql(u8, arg, "-guide")) {
            i += 1;
            if (i >= argv.len or argv[i].len == 0) {
                try w.writeAll("Error: --guide requires a guide slug.\n" ++ skill_usage);
                return null;
            }
            out.guide_slug = argv[i];
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-help") or
            std.mem.eql(u8, arg, "-h"))
        {
            out.help = true;
            return out;
        } else {
            try w.print("Error: unsupported skill option {s}\n{s}", .{ arg, skill_usage });
            return null;
        }
    }
    return out;
}

/// CLI entry point for `ttla skill [--list | --guide <slug>] [--json]`.
pub fn run_skill_cli(argv: []const []const u8, w: *std.Io.Writer) std.Io.Writer.Error!u8 {
    assert(argv.len < std.math.maxInt(u32));
    assert(skill_markdown.len > 1000);
    const parsed = (try parse_skill_args(argv, w)) orelse return 1;
    if (parsed.help) {
        try w.writeAll(skill_usage);
        return 0;
    }
    if (parsed.list_guides and parsed.guide_slug != null) {
        try w.writeAll("Error: combine either --list or --guide, not both.\n" ++ skill_usage);
        return 1;
    }
    if (parsed.list_guides) {
        if (parsed.json_out) try write_list_json(w) else try write_list_text(w);
        return 0;
    }
    if (parsed.guide_slug) |slug| {
        const g = find_guide(slug) orelse {
            try w.print("Error: unknown skill guide '{s}'.\n{s}", .{ slug, skill_usage });
            return 1;
        };
        if (parsed.json_out) try write_guide_json(w, g) else try w.writeAll(g.content);
        return 0;
    }
    if (parsed.json_out) try write_skill_json(w) else try write_skill_markdown(w);
    return 0;
}

// ---- unit tests ----

const testing = std.testing;

test "skill: emits canonical 1+9 markdown, guides, list, and JSON with zero em-dashes" {
    const gpa = testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    try testing.expectEqual(@as(u8, 0), try run_skill_cli(&.{}, &aw.writer));
    const md = aw.written();
    try testing.expect(std.mem.startsWith(u8, md, "---\nname: tiger-tla\n"));
    try testing.expect(std.mem.indexOf(u8, md, "\xe2\x80\x94") == null);
    for ([_][]const u8{
        "ttla mcp",
        "ttla conform",
        "ttla explain",
        "ttla fix --auto-cfg --write",
        "ttla typecheck",
        "ttla quality",
        "ttla mutate",
        "ttla suite",
        "ttla debug",
        "--portfolio",
        "--hunters",
        "--diff-trace",
        "--vacuity",
        "--observation",
        "--oracle-only",
        "| 24 |",
        "/tmp",
        "Never weaken an invariant",
        "ttla://skill",
        "E4200",
    }) |needle| {
        try testing.expect(std.mem.indexOf(u8, md, needle) != null);
    }
    for (mcp_tool_names) |tool| {
        try testing.expect(std.mem.indexOf(u8, md, tool) != null);
    }
    for (guides) |g| {
        try testing.expect(std.mem.indexOf(u8, g.content, "\xe2\x80\x94") == null);
        try testing.expect(std.mem.indexOf(u8, md, g.slug) != null);
    }

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_skill_cli(&.{"--json"}, &aw.writer));
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try testing.expectEqualStrings("tiger-tla", parsed.value.object.get("name").?.string);
    try testing.expectEqualStrings(skill_version, parsed.value.object.get("version").?.string);
    try testing.expectEqualStrings("ttla://skill", parsed.value.object.get("uri").?.string);
    try testing.expectEqual(@as(usize, 7), parsed.value.object.get("tools").?.array.items.len);
    try testing.expectEqual(@as(usize, 9), parsed.value.object.get("guides").?.array.items.len);
    try testing.expectEqualStrings(skill_markdown, parsed.value.object.get("content").?.string);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_skill_cli(&.{"--list"}, &aw.writer));
    try testing.expect(
        std.mem.indexOf(u8, aw.written(), "ttla://skill/references/progress.md") != null,
    );

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 0), try run_skill_cli(&.{ "--guide", "progress" }, &aw.writer));
    try testing.expect(std.mem.indexOf(u8, aw.written(), "implied_inits") != null);

    aw.clearRetainingCapacity();
    try testing.expectEqual(
        @as(u8, 0),
        try run_skill_cli(&.{ "--guide", "hunt" }, &aw.writer),
    );
    try testing.expect(std.mem.indexOf(u8, aw.written(), "modeling-brief.md") != null);

    aw.clearRetainingCapacity();
    try testing.expectEqual(
        @as(u8, 0),
        try run_skill_cli(&.{ "--guide", "evidence", "--json" }, &aw.writer),
    );
    const gjson = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer gjson.deinit();
    try testing.expectEqualStrings("evidence", gjson.value.object.get("slug").?.string);

    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 1), try run_skill_cli(&.{ "--guide", "bogus" }, &aw.writer));
    aw.clearRetainingCapacity();
    try testing.expectEqual(@as(u8, 1), try run_skill_cli(&.{"--bogus"}, &aw.writer));
}
