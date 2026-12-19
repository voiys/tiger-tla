//! Pure-Zig counterexample / trace visualizer: Mermaid (`stateDiagram-v2` & `sequenceDiagram`),
//! self-contained vector SVG state-timeline diagrams, and direct `SVG.tla` / `AnimView` rendering.
//!
//! Core parsing and formatting routines have zero OS/file dependencies so `wasm32-freestanding`
//! builds can render counterexamples directly in the browser. All tree walks use explicit bounded
//! stacks (zero runtime recursion).
const std = @import("std");
const trace_viz_anim = @import("trace_viz_anim.zig");
const trace_viz_mermaid = @import("trace_viz_mermaid.zig");
const trace_viz_parse = @import("trace_viz_parse.zig");
const trace_viz_svg = @import("trace_viz_svg.zig");
const trace_viz_types = @import("trace_viz_types.zig");
const value = @import("value.zig");

const ValueId = value.ValueId;

pub const MermaidStyle = trace_viz_types.MermaidStyle;
pub const SvgTheme = trace_viz_types.SvgTheme;
pub const TraceMeta = trace_viz_types.TraceMeta;
pub const MermaidOptions = trace_viz_types.MermaidOptions;
pub const SvgOptions = trace_viz_types.SvgOptions;
pub const VarEntry = trace_viz_types.VarEntry;
pub const TraceStep = trace_viz_types.TraceStep;
pub const ParsedTrace = trace_viz_types.ParsedTrace;
pub const parse_trace = trace_viz_parse.parse_trace;
pub const format_mermaid_from_text = trace_viz_mermaid.format_mermaid_from_text;
pub const format_mermaid = trace_viz_mermaid.format_mermaid;
pub const format_svg_from_text = trace_viz_svg.format_svg_from_text;
pub const format_svg = trace_viz_svg.format_svg;
pub const is_svg_elem_value = trace_viz_anim.is_svg_elem_value;
pub const render_svg_value = trace_viz_anim.render_svg_value;
pub const try_render_anim_view = trace_viz_anim.try_render_anim_view;
pub const try_render_spec_anim_svg = trace_viz_anim.try_render_spec_anim_svg;
pub const promote_row = trace_viz_anim.promote_row;
pub const find_matching_row = trace_viz_anim.find_matching_row;

// ==================================================================== Unit Tests

const testing = std.testing;

test "trace_viz: parses safety trace, computes diffs, and emits Mermaid stateDiagram-v2" {
    const gpa = testing.allocator;
    const raw =
        \\State 1: <Initial predicate>
        \\/\ x = 0
        \\/\ y = "idle"
        \\
        \\State 2: <Inc line 8, col 1 to line 9, col 15 of module Counter>
        \\/\ x = 1
        \\/\ y = "idle"
        \\
        \\State 3: <Crash line 11, col 1 to line 12, col 18 of module Counter>
        \\/\ x = 2
        \\/\ y = "boom"
    ;
    const m = TraceMeta{ .status = .invariant, .violated_name = "Inv", .title = "Counter" };
    var parsed = try parse_trace(gpa, raw, m);
    defer parsed.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), parsed.steps.items.len);
    try testing.expectEqualStrings("Inc", parsed.steps.items[1].action_short);
    try testing.expect(parsed.steps.items[1].find_var("x").?.changed);
    try testing.expect(!parsed.steps.items[1].find_var("y").?.changed);
    try testing.expectEqualStrings("0", parsed.steps.items[1].find_var("x").?.prev_value.?);

    const mmd = try format_mermaid(gpa, &parsed, .{ .style = .state });
    defer gpa.free(mmd);
    try testing.expect(std.mem.indexOf(u8, mmd, "stateDiagram-v2") != null);
    try testing.expect(std.mem.indexOf(u8, mmd, "S1 --> S2: Inc") != null);
    try testing.expect(std.mem.indexOf(u8, mmd, "S2 : * x = 0 -> 1") != null);
    try testing.expect(std.mem.indexOf(u8, mmd, "class S3 violation") != null);
}

test "trace_viz: liveness lasso counterexample emits Mermaid back-edge and SVG lasso rail" {
    const gpa = testing.allocator;
    const raw =
        \\State 1: <Initial predicate>
        \\x = 0
        \\
        \\State 2: <Step line 5, col 1 to line 5, col 10 of module Live>
        \\x = 1
        \\
        \\State 3: <Flip line 6, col 1 to line 6, col 10 of module Live>
        \\x = 2
        \\
        \\Back to state 2: <Loop line 7, col 1 to line 7, col 10 of module Live>
    ;
    const meta = TraceMeta{ .status = .property, .violated_name = "EventuallyDone", .loop_to = 1 };
    const mmd = try format_mermaid_from_text(gpa, raw, meta, .{ .style = .state });
    defer gpa.free(mmd);
    try testing.expect(std.mem.indexOf(u8, mmd, "S3 --> S2: Back to State 2 (Loop)") != null);
    try testing.expect(std.mem.indexOf(u8, mmd, "class S2 lasso") != null);

    const svg_dark = try format_svg_from_text(gpa, raw, meta, .{ .theme = .dark });
    defer gpa.free(svg_dark);
    try testing.expect(std.mem.startsWith(u8, svg_dark, "<svg "));
    try testing.expect(std.mem.endsWith(u8, svg_dark, "</svg>\n"));
    try testing.expect(std.mem.indexOf(u8, svg_dark, "LIVENESS LASSO") != null);
    try testing.expect(std.mem.indexOf(u8, svg_dark, "Back to S2") != null);

    const svg_light = try format_svg_from_text(gpa, raw, meta, .{ .theme = .light });
    defer gpa.free(svg_light);
    try testing.expect(std.mem.indexOf(u8, svg_light, "#f8fafc") != null);
}

test "trace_viz: sequenceDiagram detects message records and process interactions" {
    const gpa = testing.allocator;
    const raw =
        \\State 1: <Initial predicate>
        \\/\ msgs = {}
        \\/\ state = (n1 :> "init" @@ n2 :> "init")
        \\
        \\State 2: <Send(n1, n2) line 10, col 1 to line 12, col 10 of module Proto>
        \\/\ msgs = {[type |-> "Prepare", src |-> "n1", dst |-> "n2"]}
        \\/\ state = (n1 :> "sent" @@ n2 :> "init")
        \\
        \\State 3: <Recv(n2) line 14, col 1 to line 16, col 10 of module Proto>
        \\/\ msgs = {[type |-> "Prepare", src |-> "n1", dst |-> "n2"],
        \\           [type |-> "Ack", src |-> "n2", dst |-> "n1"]}
        \\/\ state = (n1 :> "sent" @@ n2 :> "acked")
    ;
    const m: TraceMeta = .{ .status = .invariant, .violated_name = "Safety" };
    const seq = try format_mermaid_from_text(gpa, raw, m, .{ .style = .sequence });
    defer gpa.free(seq);
    try testing.expect(std.mem.indexOf(u8, seq, "sequenceDiagram") != null);
    try testing.expect(std.mem.indexOf(u8, seq, "participant n1 as n1") != null);
    try testing.expect(std.mem.indexOf(u8, seq, "participant n2 as n2") != null);
    try testing.expect(std.mem.indexOf(u8, seq, "n1->>n2: Send(n1, n2) [Prepare]") != null);
    try testing.expect(std.mem.indexOf(u8, seq, "n2->>n1: Recv(n2) [Ack]") != null);
}

test "trace_viz: diff-trace partial states carry forward unchanged vars and XML escapes safely" {
    const gpa = testing.allocator;
    const raw =
        \\State 1: <Initial predicate>
        \\/\ a = <<1, 2>>
        \\/\ b = "a & b < c"
        \\
        \\State 2: <Step>
        \\a = <<1, 2, 3>>
        \\
        \\State 3: <Idle>
        \\(unchanged)
    ;
    var parsed = try parse_trace(gpa, raw, .{ .status = .deadlock });
    defer parsed.deinit(gpa);
    try testing.expectEqual(@as(usize, 3), parsed.steps.items.len);
    try testing.expectEqualStrings("\"a & b < c\"", parsed.steps.items[1].find_var("b").?.value);
    try testing.expect(!parsed.steps.items[1].find_var("b").?.changed);
    try testing.expectEqual(@as(u32, 0), parsed.steps.items[2].changed_count());

    const svg = try format_svg(gpa, &parsed, .{ .theme = .dark });
    defer gpa.free(svg);
    try testing.expect(std.mem.indexOf(u8, svg, "&lt;&lt;1, 2, 3&gt;&gt;") != null);
    try testing.expect(std.mem.indexOf(u8, svg, "&amp;") != null);
    try testing.expect(std.mem.indexOf(u8, svg, "DEADLOCK REACHED") != null);
}

test "trace_viz: renders SVG.tla element trees and AnimView frames directly to SVG" {
    const gpa = testing.allocator;
    const tla =
        \\---- MODULE AnimDemo ----
        \\EXTENDS Naturals, SVG
        \\VARIABLES x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\AnimView == SVGDoc(
        \\  Group(<<Circle(20 + x * 30, 40, 12, [fill |-> "steelblue", stroke_width |-> "2"]),
        \\          Text(10, 80, "step", <<>>)>>, <<>>),
        \\  0, 0, 200, 100, <<>>)
        \\====
    ;
    const test_support = @import("test_support.zig");
    var tm: test_support.TestModel = undefined;
    try tm.init_loaded_in_place(gpa, tla, test_support.cfg_init_next);
    defer tm.deinit(gpa);
    const env = &tm.env;

    var s0 = [_]ValueId{try env.pool.promote(try env.pool.mk_int(0))};
    var s1 = [_]ValueId{try env.pool.promote(try env.pool.mk_int(1))};
    const states = [_][]const ValueId{ &s0, &s1 };
    const labels = [_][]const u8{ "Initial predicate", "Next" };

    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    const ok = try try_render_anim_view(gpa, env, &states, &labels, null, &out);
    try testing.expect(ok);
    try testing.expect(std.mem.indexOf(u8, out.items, "AnimView Storyboard (2 frames)") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "stroke-width=\"2\"") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "<circle ") != null);
    try testing.expect(std.mem.indexOf(u8, out.items, "<text ") != null);

    var single: std.ArrayList(u8) = .empty;
    defer single.deinit(gpa);
    const ok1 = try try_render_anim_view(gpa, env, states[0..1], labels[0..1], null, &single);
    try testing.expect(ok1);
    try testing.expect(std.mem.startsWith(u8, single.items, "<svg "));
    try testing.expect(std.mem.indexOf(u8, single.items, "cx=\"20\"") != null);
}
