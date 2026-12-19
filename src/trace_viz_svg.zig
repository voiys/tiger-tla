//! Self-contained SVG state-timeline exporter for the trace visualizer.
const std = @import("std");
const assert = std.debug.assert;
const trace_viz_parse = @import("trace_viz_parse.zig");
const trace_viz_text = @import("trace_viz_text.zig");
const trace_viz_types = @import("trace_viz_types.zig");

const Allocator = std.mem.Allocator;
const max_trace_steps = trace_viz_types.max_trace_steps;
const SvgTheme = trace_viz_types.SvgTheme;
const TraceMeta = trace_viz_types.TraceMeta;
const SvgOptions = trace_viz_types.SvgOptions;
const TraceStep = trace_viz_types.TraceStep;
const ParsedTrace = trace_viz_types.ParsedTrace;
const parse_trace = trace_viz_parse.parse_trace;
const is_violation_status = trace_viz_text.is_violation_status;
const append_xml_escaped = trace_viz_text.append_xml_escaped;

const Palette = struct {
    bg: []const u8,
    card_bg: []const u8,
    card_header: []const u8,
    border: []const u8,
    text: []const u8,
    muted: []const u8,
    init_accent: []const u8,
    diff_bg: []const u8,
    diff_accent: []const u8,
    viol_accent: []const u8,
    viol_bg: []const u8,
    lasso_accent: []const u8,
    pill_bg: []const u8,
    arrow: []const u8,
};

fn theme_palette(theme: SvgTheme) Palette {
    const dark_pal: Palette = .{
        .bg = "#0d1117",
        .card_bg = "#161b22",
        .card_header = "#1f2630",
        .border = "#30363d",
        .text = "#e6edf3",
        .muted = "#8b949e",
        .init_accent = "#58a6ff",
        .diff_bg = "#2b2111",
        .diff_accent = "#f0b429",
        .viol_accent = "#f85149",
        .viol_bg = "#2d1619",
        .lasso_accent = "#bc8cff",
        .pill_bg = "#21262d",
        .arrow = "#6e7681",
    };
    const light_pal: Palette = .{
        .bg = "#f8fafc",
        .card_bg = "#ffffff",
        .card_header = "#f1f5f9",
        .border = "#cbd5e1",
        .text = "#0f172a",
        .muted = "#64748b",
        .init_accent = "#2563eb",
        .diff_bg = "#fef9c3",
        .diff_accent = "#b45309",
        .viol_accent = "#dc2626",
        .viol_bg = "#fee2e2",
        .lasso_accent = "#7c3aed",
        .pill_bg = "#e2e8f0",
        .arrow = "#94a3b8",
    };
    const pal = if (theme == .dark) dark_pal else light_pal;
    assert(pal.bg[0] == '#');
    assert(pal.text[0] == '#');
    return pal;
}

const CardLayout = struct {
    y: u32,
    height: u32,
};

/// Pure WASM-safe helper: parses `trace_text` and renders a self-contained dark/light vector SVG
/// timeline diagram of the counterexample trace. Caller owns the returned slice.
pub fn format_svg_from_text(
    gpa: Allocator,
    trace_text: []const u8,
    meta: TraceMeta,
    opts: SvgOptions,
) ![]u8 {
    assert(opts.max_value_len >= 8);
    assert(trace_text.len <= 64 * 1024 * 1024);
    var parsed = try parse_trace(gpa, trace_text, meta);
    defer parsed.deinit(gpa);
    return format_svg(gpa, &parsed, opts);
}

/// Renders a self-contained vector SVG timeline diagram with highlighted variable diffs and lasso
/// cycle arcs. Zero external fonts or scripts.
pub fn format_svg(gpa: Allocator, trace: *const ParsedTrace, opts: SvgOptions) ![]u8 {
    assert(opts.max_value_len >= 8);
    assert(trace.steps.items.len <= max_trace_steps);
    const pal = theme_palette(opts.theme);
    const has_rail = trace.loop_to != null or trace.stuttering;
    const card_x: u32 = 28;
    const card_w: u32 = 704;
    const total_w: u32 = if (has_rail) card_x + card_w + 176 else card_x + card_w + 28;

    var cards: std.ArrayList(CardLayout) = .empty;
    defer cards.deinit(gpa);
    const total_h = try compute_svg_layout(gpa, trace, &cards);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try write_svg_preamble(gpa, &out, total_w, total_h, pal, trace);
    try write_svg_banner(gpa, &out, total_w, pal, trace);

    if (trace.steps.items.len == 0) {
        try write_svg_ok_card(gpa, &out, card_x, 96, card_w, pal);
    } else {
        for (trace.steps.items, 0..) |*st, idx| {
            const c = cards.items[idx];
            const is_last = idx + 1 == trace.steps.items.len;
            const is_viol = is_last and is_violation_status(trace.status);
            const is_lasso = if (trace.loop_to) |lt| lt == st.state_num else false;
            try write_svg_step_card(
                gpa,
                &out,
                st,
                idx,
                card_x,
                c.y,
                card_w,
                c.height,
                is_viol,
                is_lasso,
                pal,
                opts,
            );
            if (idx + 1 < trace.steps.items.len) {
                const nxt = &trace.steps.items[idx + 1];
                try write_svg_connector(
                    gpa,
                    &out,
                    card_x + card_w / 2,
                    c.y + c.height,
                    cards.items[idx + 1].y,
                    nxt.action_short,
                    pal,
                );
            }
        }
        try write_svg_lasso_or_stutter(gpa, &out, trace, cards.items, card_x + card_w, pal);
    }
    try out.appendSlice(gpa, "</svg>\n");
    assert(std.mem.startsWith(u8, out.items, "<svg "));
    return out.toOwnedSlice(gpa);
}

fn compute_svg_layout(
    gpa: Allocator,
    trace: *const ParsedTrace,
    cards: *std.ArrayList(CardLayout),
) !u32 {
    assert(cards.items.len == 0);
    assert(trace.steps.items.len <= max_trace_steps);
    if (trace.steps.items.len == 0) return 210;
    var y: u32 = 96;
    const gap: u32 = 44;
    for (trace.steps.items) |*st| {
        const rows: u32 = @max(@as(u32, 1), @as(u32, @intCast(st.vars.items.len)));
        const h: u32 = 42 + rows * 24 + 14;
        try cards.append(gpa, .{ .y = y, .height = h });
        y += h + gap;
    }
    return y + 16;
}

fn write_svg_preamble(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    w: u32,
    h: u32,
    pal: Palette,
    trace: *const ParsedTrace,
) !void {
    assert(w >= 200);
    assert(h >= 120);
    try out.print(
        gpa,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {d} {d}\" " ++
            "width=\"{d}\" height=\"{d}\" role=\"img\" aria-label=\"TLA+ Trace Diagram\">\n",
        .{ w, h, w, h },
    );
    try out.appendSlice(gpa, "<defs>\n");
    try out.print(
        gpa,
        "  <marker id=\"arrow\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" " ++
            "markerWidth=\"7\" markerHeight=\"7\" orient=\"auto-start-reverse\">\n" ++
            "    <path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"{s}\"/>\n  </marker>\n",
        .{pal.arrow},
    );
    try out.print(
        gpa,
        "  <marker id=\"lasso-arrow\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" " ++
            "markerWidth=\"8\" markerHeight=\"8\" orient=\"auto-start-reverse\">\n" ++
            "    <path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"{s}\"/>\n  </marker>\n",
        .{pal.lasso_accent},
    );
    try out.appendSlice(gpa, "</defs>\n<style>\n");
    try out.appendSlice(
        gpa,
        "  .title { font: 700 16px ui-sans-serif, system-ui, -apple-system, sans-serif; }\n" ++
            "  .label { font: 600 12px ui-sans-serif, system-ui, -apple-system, sans-serif; }\n" ++
            "  .meta  { font: 500 11px ui-sans-serif, system-ui, -apple-system, sans-serif; }\n" ++
            "  .mono  { font: 500 12px ui-monospace, SFMono-Regular, Menlo, monospace; }\n" ++
            "</style>\n",
    );
    try out.print(
        gpa,
        "<rect width=\"{d}\" height=\"{d}\" fill=\"{s}\" rx=\"12\"/>\n",
        .{ w, h, pal.bg },
    );
    _ = trace;
}

fn write_svg_banner(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    total_w: u32,
    pal: Palette,
    trace: *const ParsedTrace,
) !void {
    assert(total_w >= 200);
    assert(trace.steps.items.len <= max_trace_steps);
    const title = trace.title orelse "TLA+ Counterexample Trace";
    try out.print(
        gpa,
        "<rect x=\"28\" y=\"18\" width=\"{d}\" height=\"60\" rx=\"10\" " ++
            "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"1\"/>\n",
        .{ total_w - 56, pal.card_bg, pal.border },
    );
    try out.print(gpa, "<text x=\"46\" y=\"44\" class=\"title\" fill=\"{s}\">", .{pal.text});
    try append_xml_escaped(gpa, out, title, 56);
    try out.appendSlice(gpa, "</text>\n");

    const badge = status_badge_text(trace);
    const badge_color = status_badge_color(trace, pal);
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"28\" width=\"176\" height=\"24\" rx=\"12\" " ++
            "fill=\"{s}\" fill-opacity=\"0.18\" stroke=\"{s}\" stroke-width=\"1\"/>\n",
        .{ total_w - 220, badge_color, badge_color },
    );
    try out.print(
        gpa,
        "<text x=\"{d}\" y=\"44\" text-anchor=\"middle\" class=\"label\" fill=\"{s}\">",
        .{ total_w - 132, badge_color },
    );
    try append_xml_escaped(gpa, out, badge, 28);
    try out.appendSlice(gpa, "</text>\n");

    try out.print(
        gpa,
        "<text x=\"46\" y=\"64\" class=\"meta\" fill=\"{s}\">{d} state(s)",
        .{ pal.muted, trace.steps.items.len },
    );
    if (trace.violated_name) |vn| {
        try out.appendSlice(gpa, "  |  Violated: ");
        try append_xml_escaped(gpa, out, vn, 44);
    }
    if (trace.loop_to) |lt| {
        try out.print(gpa, "  |  Lasso -&gt; State {d}", .{lt});
    } else if (trace.stuttering) {
        try out.appendSlice(gpa, "  |  Stuttering loop");
    }
    try out.appendSlice(gpa, "</text>\n");
}

fn write_svg_ok_card(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    x: u32,
    y: u32,
    w: u32,
    pal: Palette,
) !void {
    assert(w >= 200);
    assert(y >= 60);
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"84\" rx=\"10\" " ++
            "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"1.5\"/>\n",
        .{ x, y, w, pal.card_bg, pal.init_accent },
    );
    try out.print(
        gpa,
        "<text x=\"{d}\" y=\"{d}\" class=\"title\" fill=\"{s}\">" ++
            "Model checking succeeded - no counterexample trace.</text>\n",
        .{ x + 22, y + 48, pal.text },
    );
}

fn write_svg_step_card(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    st: *const TraceStep,
    idx: usize,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    is_viol: bool,
    is_lasso: bool,
    pal: Palette,
    opts: SvgOptions,
) !void {
    assert(st.state_num >= 1);
    assert(h >= 56);
    const accent = if (is_viol)
        pal.viol_accent
    else if (is_lasso)
        pal.lasso_accent
    else if (idx == 0)
        pal.init_accent
    else
        pal.border;

    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"{d}\" rx=\"10\" " ++
            "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"{s}\"/>\n",
        .{ x, y, w, h, pal.card_bg, accent, if (is_viol or is_lasso) "1.8" else "1" },
    );
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"6\" height=\"{d}\" rx=\"3\" fill=\"{s}\"/>\n",
        .{ x, y, h, accent },
    );
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"34\" rx=\"8\" fill=\"{s}\"/>\n",
        .{ x + 6, y + 1, w - 7, pal.card_header },
    );
    try out.print(
        gpa,
        "<text x=\"{d}\" y=\"{d}\" class=\"label\" fill=\"{s}\">State {d}: ",
        .{ x + 18, y + 22, pal.text, st.state_num },
    );
    try append_xml_escaped(gpa, out, st.action_short, 48);
    try out.appendSlice(gpa, "</text>\n");

    if (st.location) |loc| {
        try out.print(
            gpa,
            "<text x=\"{d}\" y=\"{d}\" text-anchor=\"end\" class=\"meta\" fill=\"{s}\">",
            .{ x + w - 14, y + 22, pal.muted },
        );
        try append_xml_escaped(gpa, out, loc, 42);
        try out.appendSlice(gpa, "</text>\n");
    }

    try write_svg_step_vars(gpa, out, st, idx, x, y + 42, w, pal, opts);
}

fn write_svg_step_vars(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    st: *const TraceStep,
    idx: usize,
    x: u32,
    start_y: u32,
    w: u32,
    pal: Palette,
    opts: SvgOptions,
) !void {
    assert(st.state_num >= 1);
    assert(opts.max_value_len >= 8);
    if (st.vars.items.len == 0) {
        try out.print(
            gpa,
            "<text x=\"{d}\" y=\"{d}\" class=\"mono\" fill=\"{s}\">(no variables)</text>\n",
            .{ x + 20, start_y + 16, pal.muted },
        );
        return;
    }
    for (st.vars.items, 0..) |v, k| {
        const ry = start_y + @as(u32, @intCast(k)) * 24;
        const highlight = idx > 0 and v.changed;
        if (highlight) {
            try out.print(
                gpa,
                "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"21\" rx=\"4\" fill=\"{s}\"/>\n",
                .{ x + 14, ry + 1, w - 28, pal.diff_bg },
            );
        }
        const fg = if (highlight) pal.diff_accent else if (idx == 0) pal.text else pal.muted;
        try out.print(gpa, "<text x=\"{d}\" y=\"{d}\" class=\"mono\" fill=\"{s}\">", .{
            x + 22, ry + 16, fg,
        });
        if (highlight) try out.appendSlice(gpa, "* ");
        try append_xml_escaped(gpa, out, v.name, 26);
        try out.appendSlice(gpa, " = ");
        try append_xml_escaped(gpa, out, v.value, opts.max_value_len);
        if (highlight) {
            if (v.prev_value) |pv| {
                if (pv.len + v.value.len <= opts.max_value_len) {
                    try out.appendSlice(gpa, "  (was ");
                    try append_xml_escaped(gpa, out, pv, 32);
                    try out.append(gpa, ')');
                }
            }
        }
        try out.appendSlice(gpa, "</text>\n");
    }
}

fn write_svg_connector(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    cx: u32,
    y1: u32,
    y2: u32,
    action: []const u8,
    pal: Palette,
) !void {
    assert(y2 > y1);
    assert(cx > 20);
    const mid = (y1 + y2) / 2;
    try out.print(
        gpa,
        "<line x1=\"{d}\" y1=\"{d}\" x2=\"{d}\" y2=\"{d}\" stroke=\"{s}\" " ++
            "stroke-width=\"1.8\" marker-end=\"url(#arrow)\"/>\n",
        .{ cx, y1 + 2, cx, y2 - 3, pal.arrow },
    );
    const raw_w: u32 = @as(u32, @intCast(action.len)) * 8 + 24;
    const pill_w: u32 = @min(@as(u32, 260), @max(@as(u32, 92), raw_w));
    try out.print(
        gpa,
        "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"20\" rx=\"10\" " ++
            "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"1\"/>\n",
        .{ cx - pill_w / 2, mid - 10, pill_w, pal.pill_bg, pal.border },
    );
    try out.print(
        gpa,
        "<text x=\"{d}\" y=\"{d}\" text-anchor=\"middle\" class=\"meta\" fill=\"{s}\">",
        .{ cx, mid + 4, pal.text },
    );
    try append_xml_escaped(gpa, out, action, 30);
    try out.appendSlice(gpa, "</text>\n");
}

fn write_svg_lasso_or_stutter(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    trace: *const ParsedTrace,
    cards: []const CardLayout,
    right_edge: u32,
    pal: Palette,
) !void {
    assert(cards.len == trace.steps.items.len);
    assert(cards.len > 0);
    const last_card = cards[cards.len - 1];
    const y_from = last_card.y + last_card.height / 2;
    const rail_x = right_edge + 54;

    if (trace.loop_to) |lt| {
        const target_idx = find_state_index(trace, lt) orelse 0;
        const target_card = cards[target_idx];
        const y_to = target_card.y + target_card.height / 2;
        try out.print(
            gpa,
            "<path d=\"M {d} {d} L {d} {d} L {d} {d} L {d} {d}\" fill=\"none\" " ++
                "stroke=\"{s}\" stroke-width=\"2.2\" stroke-dasharray=\"6 4\" " ++
                "marker-end=\"url(#lasso-arrow)\"/>\n",
            .{
                right_edge + 2,   y_from, rail_x,         y_from,
                rail_x,           y_to,   right_edge + 5, y_to,
                pal.lasso_accent,
            },
        );
        const mid_y = (y_from + y_to) / 2;
        try out.print(
            gpa,
            "<rect x=\"{d}\" y=\"{d}\" width=\"112\" height=\"26\" rx=\"6\" " ++
                "fill=\"{s}\" stroke=\"{s}\" stroke-width=\"1.2\"/>\n",
            .{ rail_x - 10, mid_y - 13, pal.card_bg, pal.lasso_accent },
        );
        try out.print(
            gpa,
            "<text x=\"{d}\" y=\"{d}\" text-anchor=\"middle\" class=\"meta\" fill=\"{s}\">" ++
                "Back to S{d}</text>\n",
            .{ rail_x + 46, mid_y + 4, pal.lasso_accent, lt },
        );
    } else if (trace.stuttering) {
        try out.print(
            gpa,
            "<path d=\"M {d} {d} C {d} {d}, {d} {d}, {d} {d}\" fill=\"none\" " ++
                "stroke=\"{s}\" stroke-width=\"2.2\" stroke-dasharray=\"5 4\" " ++
                "marker-end=\"url(#lasso-arrow)\"/>\n",
            .{
                right_edge + 2,   y_from + 12, rail_x + 20,    y_from + 26,
                rail_x + 20,      y_from - 26, right_edge + 5, y_from - 12,
                pal.lasso_accent,
            },
        );
        try out.print(
            gpa,
            "<text x=\"{d}\" y=\"{d}\" class=\"meta\" fill=\"{s}\">Stuttering</text>\n",
            .{ rail_x + 12, y_from + 4, pal.lasso_accent },
        );
    }
}

fn find_state_index(trace: *const ParsedTrace, state_num: u32) ?usize {
    assert(state_num >= 1);
    assert(trace.steps.items.len <= max_trace_steps);
    for (trace.steps.items, 0..) |st, i| {
        if (st.state_num == state_num) return i;
    }
    return null;
}

fn status_badge_text(trace: *const ParsedTrace) []const u8 {
    assert(trace.steps.items.len <= max_trace_steps);
    const label: []const u8 = switch (trace.status) {
        .ok => "MODEL CHECKING OK",
        .invariant => "INVARIANT VIOLATED",
        .deadlock => "DEADLOCK REACHED",
        .property => if (trace.loop_to != null or trace.stuttering)
            "LIVENESS LASSO"
        else
            "PROPERTY VIOLATED",
        .action_property => "ACTION VIOLATED",
        .assertion => "ASSERTION FAILED",
        else => "COUNTEREXAMPLE",
    };
    assert(label.len > 0);
    return label;
}

fn status_badge_color(trace: *const ParsedTrace, pal: Palette) []const u8 {
    assert(pal.init_accent[0] == '#');
    assert(pal.viol_accent[0] == '#');
    return switch (trace.status) {
        .ok => pal.init_accent,
        .property => if (trace.loop_to != null or trace.stuttering)
            pal.lasso_accent
        else
            pal.viol_accent,
        else => pal.viol_accent,
    };
}
