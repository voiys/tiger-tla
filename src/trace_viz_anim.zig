//! `SVG.tla` element-tree and `AnimView` storyboard renderers for the trace visualizer.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const builtin = @import("builtin");
const cfg_parser = @import("cfg_parser.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const module_loader = @import("module_loader.zig");
const trace_viz_parse = @import("trace_viz_parse.zig");
const trace_viz_text = @import("trace_viz_text.zig");
const trace_viz_types = @import("trace_viz_types.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const invalid = intern.invalid_id;
const max_svg_nodes = trace_viz_types.max_svg_nodes;
const max_line_scan = trace_viz_types.max_line_scan;
const TraceMeta = trace_viz_types.TraceMeta;
const TraceStep = trace_viz_types.TraceStep;
const ParsedTrace = trace_viz_types.ParsedTrace;
const parse_trace = trace_viz_parse.parse_trace;
const append_xml_escaped = trace_viz_text.append_xml_escaped;

/// Returns true when `id` is a TLA+ `SVG.tla` `SVGElem` record (`name`, `attrs`, `children`,
/// `innerText`).
pub fn is_svg_elem_value(pool: *const value.ValuePool, id: ValueId) bool {
    assert(id != value.none);
    assert(pool.empty_tuple != value.none);
    if (pool.tag(id) != .record) return false;
    const name = record_field_val(pool, id, "name") orelse return false;
    if (pool.tag(name) != .str_v) return false;
    if (record_field_val(pool, id, "attrs") == null) return false;
    if (record_field_val(pool, id, "children") == null) return false;
    if (record_field_val(pool, id, "innerText") == null) return false;
    return true;
}

/// Renders a TLA+ `SVG.tla` element tree (`SVGElem` / `SVGDoc`) directly to standalone SVG XML
/// using an explicit bounded stack (zero recursion).
pub fn render_svg_value(
    gpa: Allocator,
    pool: *const value.ValuePool,
    root: ValueId,
    ensure_svg_wrapper: bool,
    out: *std.ArrayList(u8),
) !void {
    assert(root != value.none);
    if (!is_svg_elem_value(pool, root)) return error.InvalidSvgElement;
    const root_name = pool.text_of(record_field_val(pool, root, "name").?);
    const wrap = ensure_svg_wrapper and !std.mem.eql(u8, root_name, "svg");
    if (wrap) {
        try out.appendSlice(
            gpa,
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 800 600\">\n",
        );
    }

    const Frame = struct { elem: ValueId, close: bool, is_root: bool };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, .{ .elem = root, .close = false, .is_root = true });

    var visited: usize = 0;
    while (stack.pop()) |job| {
        if (visited >= max_svg_nodes) return error.SvgTreeTooLarge;
        visited += 1;
        if (!is_svg_elem_value(pool, job.elem)) return error.InvalidSvgElement;
        const name = pool.text_of(record_field_val(pool, job.elem, "name").?);
        if (job.close) {
            try out.print(gpa, "</{s}>", .{name});
            continue;
        }
        try out.print(gpa, "<{s}", .{name});
        const attrs = record_field_val(pool, job.elem, "attrs").?;
        const has_xmlns = try write_svg_elem_attrs(gpa, pool, attrs, out);
        if (job.is_root and std.mem.eql(u8, name, "svg") and !has_xmlns) {
            try out.appendSlice(gpa, " xmlns=\"http://www.w3.org/2000/svg\"");
        }
        try out.append(gpa, '>');
        const inner = record_field_val(pool, job.elem, "innerText").?;
        if (pool.tag(inner) == .str_v) {
            try append_xml_escaped(gpa, out, pool.text_of(inner), max_line_scan);
        }
        try stack.append(gpa, .{ .elem = job.elem, .close = true, .is_root = job.is_root });
        try push_svg_children(gpa, pool, record_field_val(pool, job.elem, "children").?, &stack);
    }
    if (wrap) try out.appendSlice(gpa, "\n</svg>\n");
    assert(out.items.len > 0);
}

fn push_svg_children(
    gpa: Allocator,
    pool: *const value.ValuePool,
    children: ValueId,
    stack: anytype,
) !void {
    assert(children != value.none);
    assert(pool.empty_tuple != value.none);
    if (children == pool.empty_tuple) return;
    if (!pool.is_fcn_like(children)) return error.InvalidSvgElement;
    const len = pool.fcn_len(children);
    var k: u32 = len;
    while (k > 0) {
        k -= 1;
        try stack.append(gpa, .{
            .elem = pool.fcn_val_at(children, k),
            .close = false,
            .is_root = false,
        });
    }
}

fn write_svg_elem_attrs(
    gpa: Allocator,
    pool: *const value.ValuePool,
    attrs: ValueId,
    out: *std.ArrayList(u8),
) !bool {
    assert(attrs != value.none);
    assert(pool.empty_tuple != value.none);
    var saw_xmlns = false;
    if (attrs == pool.empty_tuple) return false;
    const t = pool.tag(attrs);
    if (t == .record) {
        const n = pool.fcn_len(attrs);
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const key = pool.strings.get(pool.kid(attrs, k));
            if (std.mem.eql(u8, key, "xmlns")) saw_xmlns = true;
            try write_svg_attr_kv(gpa, pool, key, pool.fcn_val_at(attrs, k), out);
        }
        return saw_xmlns;
    }
    if (t == .fcn) {
        const n = pool.fcn_len(attrs);
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const dom = pool.kid(attrs, k);
            if (pool.tag(dom) != .str_v) continue;
            const key = pool.text_of(dom);
            if (std.mem.eql(u8, key, "xmlns")) saw_xmlns = true;
            try write_svg_attr_kv(gpa, pool, key, pool.fcn_val_at(attrs, k), out);
        }
        return saw_xmlns;
    }
    return false;
}

fn write_svg_attr_kv(
    gpa: Allocator,
    pool: *const value.ValuePool,
    key: []const u8,
    val: ValueId,
    out: *std.ArrayList(u8),
) !void {
    assert(key.len > 0);
    assert(val != value.none);
    try out.append(gpa, ' ');
    for (key) |ch| {
        try out.append(gpa, if (ch == '_') '-' else ch);
    }
    try out.appendSlice(gpa, "=\"");
    if (pool.tag(val) == .str_v) {
        try append_xml_escaped(gpa, out, pool.text_of(val), max_line_scan);
    } else if (pool.tag(val) == .int_v) {
        try out.print(gpa, "{d}", .{pool.int_of(val)});
    } else if (pool.tag(val) == .bool_v) {
        try out.appendSlice(gpa, if (pool.bool_of(val)) "true" else "false");
    }
    try out.append(gpa, '"');
}

fn record_field_val(pool: *const value.ValuePool, rec: ValueId, key: []const u8) ?ValueId {
    assert(rec != value.none);
    assert(key.len > 0);
    if (pool.tag(rec) != .record) return null;
    const n = pool.fcn_len(rec);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const name = pool.strings.get(pool.kid(rec, k));
        if (std.mem.eql(u8, name, key)) return pool.fcn_val_at(rec, k);
    }
    return null;
}

/// Checks if `env`'s root module defines a 0-arity `AnimView`, `SVGView`, or `SVG` operator that
/// evaluates to an `SVG.tla` element record. When present, renders all `states` to standalone SVG
/// (or a labeled multi-frame storyboard strip) into `out_svg` and returns `true`.
pub fn try_render_anim_view(
    gpa: Allocator,
    env: *eval.ModelEnv,
    states: []const []const ValueId,
    labels: []const []const u8,
    loop_to: ?u32,
    out_svg: *std.ArrayList(u8),
) !bool {
    assert(env.frozen);
    assert(states.len == labels.len);
    const anim_def = find_anim_view_def(env) orelse return false;
    if (states.len == 0) return false;

    var frames: std.ArrayList([]u8) = .empty;
    defer {
        for (frames.items) |f| gpa.free(f);
        frames.deinit(gpa);
    }
    for (states, 0..) |cur, i| {
        const nxt: ?[]const ValueId = if (i + 1 < states.len)
            states[i + 1]
        else if (loop_to) |lt|
            (if (lt >= 1 and lt <= states.len) states[lt - 1] else null)
        else
            null;
        const pred: eval.Pred = .{
            .name = anim_def.name,
            .node = anim_def.body,
            .env = env.root_env(),
        };
        const v = env.eval_value(pred, cur, nxt) catch {
            env.reset_scratch();
            return false;
        };
        defer env.reset_scratch();
        if (!is_svg_elem_value(&env.pool, v)) return false;
        var frame_buf: std.ArrayList(u8) = .empty;
        errdefer frame_buf.deinit(gpa);
        try render_svg_value(gpa, &env.pool, v, true, &frame_buf);
        try frames.append(gpa, try frame_buf.toOwnedSlice(gpa));
    }
    if (frames.items.len == 1) {
        try out_svg.appendSlice(gpa, frames.items[0]);
        return true;
    }
    try compose_anim_storyboard(gpa, frames.items, labels, loop_to, out_svg);
    return true;
}

fn find_anim_view_def(env: *const eval.ModelEnv) ?ast.DefNode {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    const candidates = [_][]const u8{ "AnimView", "SVGView", "SVGDocView" };
    const mod = env.store.modules.items[env.root_module];
    const defs = ast.AstStore.get_slice(ast.DefId, &env.store.def_ids, mod.defs);
    for (candidates) |cand| {
        for (defs) |did| {
            const d = env.def_of(did);
            if (env.def_params(did).len != 0 or d.body == invalid) continue;
            if (std.mem.eql(u8, env.name_text(d.name), cand)) return d;
        }
    }
    return null;
}

fn compose_anim_storyboard(
    gpa: Allocator,
    frames: []const []u8,
    labels: []const []const u8,
    loop_to: ?u32,
    out: *std.ArrayList(u8),
) !void {
    assert(frames.len >= 2);
    assert(frames.len == labels.len);
    const frame_w: u32 = 360;
    const frame_h: u32 = 270;
    const cols: u32 = @min(@as(u32, 3), @as(u32, @intCast(frames.len)));
    const rows: u32 = @intCast((frames.len + cols - 1) / cols);
    const total_w: u32 = 24 + cols * (frame_w + 20);
    const total_h: u32 = 64 + rows * (frame_h + 44) + 16;

    try out.print(
        gpa,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {d} {d}\" " ++
            "width=\"{d}\" height=\"{d}\">\n" ++
            "<rect width=\"{d}\" height=\"{d}\" fill=\"#0d1117\" rx=\"12\"/>\n" ++
            "<text x=\"24\" y=\"38\" fill=\"#e6edf3\" " ++
            "font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"16\" " ++
            "font-weight=\"700\">TLA+ AnimView Storyboard ({d} frames)",
        .{ total_w, total_h, total_w, total_h, total_w, total_h, frames.len },
    );
    if (loop_to) |lt| try out.print(gpa, "  |  Lasso -&gt; State {d}", .{lt});
    try out.appendSlice(gpa, "</text>\n");

    for (frames, 0..) |svg_str, i| {
        const col: u32 = @intCast(i % cols);
        const row: u32 = @intCast(i / cols);
        const x: u32 = 24 + col * (frame_w + 20);
        const y: u32 = 64 + row * (frame_h + 44);
        try out.print(
            gpa,
            "<rect x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"{d}\" rx=\"8\" " ++
                "fill=\"#161b22\" stroke=\"#30363d\"/>\n" ++
                "<text x=\"{d}\" y=\"{d}\" fill=\"#e6edf3\" " ++
                "font-family=\"ui-sans-serif, system-ui, sans-serif\" font-size=\"12\" " ++
                "font-weight=\"600\">State {d}: ",
            .{ x, y, frame_w, frame_h + 28, x + 10, y + 18, i + 1 },
        );
        try append_xml_escaped(gpa, out, labels[i], 36);
        try out.appendSlice(gpa, "</text>\n");
        try embed_nested_svg(gpa, svg_str, x + 4, y + 24, frame_w - 8, frame_h, out);
    }
    try out.appendSlice(gpa, "</svg>\n");
}

fn embed_nested_svg(
    gpa: Allocator,
    raw_svg: []const u8,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out: *std.ArrayList(u8),
) !void {
    assert(w > 0);
    assert(h > 0);
    assert(raw_svg.len > 0);
    if (std.mem.startsWith(u8, raw_svg, "<svg")) {
        try out.print(gpa, "<svg x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"{d}\"", .{
            x, y, w, h,
        });
        try out.appendSlice(gpa, raw_svg[4..]);
        try out.append(gpa, '\n');
    } else {
        try out.print(gpa, "<svg x=\"{d}\" y=\"{d}\" width=\"{d}\" height=\"{d}\">{s}</svg>\n", .{
            x, y, w, h, raw_svg,
        });
    }
}

// ---- Optional native spec AnimView + file export helpers (disabled on wasm32/freestanding) ----

const has_native_io = builtin.target.cpu.arch != .wasm32 and builtin.target.os.tag != .freestanding;

/// Attempts to load `spec_path` + `cfg_path` and render its `AnimView` operator across the
/// counterexample states (or the first initial state when `trace_text == null`). Returns `null`
/// when the spec has no `AnimView` operator or cannot be hydrated cleanly.
pub fn try_render_spec_anim_svg(
    gpa: Allocator,
    io: std.Io,
    spec_path: []const u8,
    cfg_path: ?[]const u8,
    library_dirs: []const []const u8,
    trace_text: ?[]const u8,
    meta: TraceMeta,
) !?[]u8 {
    assert(spec_path.len > 0);
    assert(library_dirs.len <= 64);
    if (comptime !has_native_io) return null;

    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    store.init_in_place();
    defer store.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    cfg.init_in_place();
    defer cfg.deinit(gpa);

    var loaded: module_loader.Loaded = undefined;
    var load_diag: module_loader.LoadDiagnostic = .{};
    defer load_diag.deinit(gpa);
    module_loader.load_diag_opts(gpa, io, &strings, &store, spec_path, &loaded, &load_diag, .{
        .library_dirs = library_dirs,
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return null,
    };
    defer loaded.deinit(gpa);

    if (cfg_path) |cp| {
        const cfg_max = 4 * 1024 * 1024;
        const cfg_src = mem_util.read_file_capped(gpa, io, cp, cfg_max) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => null,
        };
        if (cfg_src) |cs| {
            defer gpa.free(cs);
            var cfg_diag: cfg_parser.Diagnostic = .{};
            const pr = cfg_parser.parse_diagnostic(gpa, &strings, cs, &cfg, &cfg_diag);
            pr catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return null,
            };
        }
    }
    var env: eval.ModelEnv = undefined;
    const init_res = eval.ModelEnv.init_in_place_io(
        &env,
        gpa,
        &strings,
        &store,
        loaded.root,
        &cfg,
        null,
        io,
    );
    init_res catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ConfigFailed, error.EvalFailed, error.ParseFailed => return null,
    };
    defer env.deinit();
    if (find_anim_view_def(&env) == null) return null;

    return try render_hydrated_anim_svg(gpa, &env, trace_text, meta);
}

fn render_hydrated_anim_svg(
    gpa: Allocator,
    env: *eval.ModelEnv,
    trace_text: ?[]const u8,
    meta: TraceMeta,
) !?[]u8 {
    assert(env.frozen);
    assert(env.var_count() <= 4096);
    var states: std.ArrayList([]ValueId) = .empty;
    defer {
        for (states.items) |row| gpa.free(row);
        states.deinit(gpa);
    }
    var labels: std.ArrayList([]const u8) = .empty;
    defer labels.deinit(gpa);

    var parsed: ParsedTrace = .{};
    defer parsed.deinit(gpa);
    if (trace_text) |txt| {
        parsed = try parse_trace(gpa, txt, meta);
        try hydrate_trace_states(gpa, env, &parsed, &states, &labels);
    }
    if (states.items.len == 0) {
        var init_rows: std.ArrayList(ValueId) = .empty;
        defer init_rows.deinit(gpa);
        env.eval_init(&init_rows) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const n = env.var_count();
        if (n == 0 or init_rows.items.len < n) return null;
        const row = try promote_row(gpa, env, init_rows.items[0..n]);
        try states.append(gpa, row);
        try labels.append(gpa, "Initial predicate");
        env.reset_scratch();
    }
    var out_svg: std.ArrayList(u8) = .empty;
    errdefer out_svg.deinit(gpa);
    const rendered = try try_render_anim_view(
        gpa,
        env,
        states.items,
        labels.items,
        parsed.loop_to,
        &out_svg,
    );
    if (!rendered) {
        out_svg.deinit(gpa);
        return null;
    }
    return try out_svg.toOwnedSlice(gpa);
}

fn hydrate_trace_states(
    gpa: Allocator,
    env: *eval.ModelEnv,
    parsed: *const ParsedTrace,
    states: *std.ArrayList([]ValueId),
    labels: *std.ArrayList([]const u8),
) !void {
    assert(env.frozen);
    assert(states.items.len == 0);
    const n = env.var_count();
    if (n == 0 or parsed.steps.items.len == 0) return;

    var init_rows: std.ArrayList(ValueId) = .empty;
    defer init_rows.deinit(gpa);
    env.eval_init(&init_rows) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return,
    };
    const first_idx = try find_matching_row(
        gpa,
        env,
        init_rows.items,
        &parsed.steps.items[0],
        null,
        null,
    ) orelse {
        env.reset_scratch();
        return;
    };
    const row0 = try promote_row(gpa, env, init_rows.items[first_idx * n .. (first_idx + 1) * n]);
    try states.append(gpa, row0);
    try labels.append(gpa, parsed.steps.items[0].action_short);
    env.reset_scratch();

    var succ_rows: std.ArrayList(ValueId) = .empty;
    defer succ_rows.deinit(gpa);
    var succ_acts: std.ArrayList(u32) = .empty;
    defer succ_acts.deinit(gpa);

    var i: usize = 1;
    while (i < parsed.steps.items.len) : (i += 1) {
        succ_rows.clearRetainingCapacity();
        succ_acts.clearRetainingCapacity();
        env.eval_next(states.items[i - 1], &succ_rows, &succ_acts) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => break,
        };
        const m = try find_matching_row(
            gpa,
            env,
            succ_rows.items,
            &parsed.steps.items[i],
            null,
            null,
        ) orelse {
            env.reset_scratch();
            break;
        };
        const r = try promote_row(gpa, env, succ_rows.items[m * n .. (m + 1) * n]);
        try states.append(gpa, r);
        try labels.append(gpa, parsed.steps.items[i].action_short);
        env.reset_scratch();
    }
}

/// Promotes every value of one raw state row (`env.var_count()` of them) into the long-lived
/// pool; the result is owned by `gpa`.
pub fn promote_row(gpa: Allocator, env: *eval.ModelEnv, raw: []const ValueId) ![]ValueId {
    assert(env.frozen);
    assert(raw.len == env.var_count());
    assert(raw.len > 0);
    const out = try gpa.alloc(ValueId, raw.len);
    errdefer gpa.free(out);
    for (raw, 0..) |v, k| out[k] = try env.pool.promote(v);
    return out;
}

/// Index of the first row of `rows` (row-major, `env.var_count()` values each) whose rendered
/// values equal every variable the `step` records. With `acts_opt` (one action index per row)
/// and `want_action`, a row whose action name prefixes `want_action` wins over earlier plain
/// matches; otherwise the first plain match is returned.
pub fn find_matching_row(
    gpa: Allocator,
    env: *eval.ModelEnv,
    rows: []const ValueId,
    step: *const TraceStep,
    acts_opt: ?[]const u32,
    want_action: ?[]const u8,
) error{OutOfMemory}!?usize {
    const n = env.var_count();
    assert(env.frozen);
    assert(n > 0);
    assert(rows.len % n == 0);
    const count = rows.len / n;
    assert(acts_opt == null or acts_opt.?.len >= count);
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    var first_match: ?usize = null;
    var r: usize = 0;
    while (r < count) : (r += 1) {
        var all_ok = true;
        for (env.vars.items, 0..) |vname, k| {
            const want = step.find_var(env.name_text(vname)) orelse continue;
            buf.clearRetainingCapacity();
            env.pool.format_value(rows[r * n + k], &buf) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    all_ok = false;
                    break;
                },
            };
            if (!std.mem.eql(u8, buf.items, want.value)) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) continue;
        if (first_match == null) first_match = r;
        if (acts_opt != null and want_action != null) {
            const a = env.actions.items[acts_opt.?[r]];
            if (std.mem.startsWith(u8, want_action.?, env.name_text(a.name))) return r;
        } else {
            return r;
        }
    }
    return first_match;
}
