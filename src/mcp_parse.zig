//! MCP `sany_parse` and `sany_symbol` tool runners.
const std = @import("std");
const assert = std.debug.assert;
const eng = @import("tiger_tla_internal");
const ast = eng.ast;
const error_codes = eng.error_codes;
const intern = eng.intern;
const jsonrpc = eng.lsp.jsonrpc;
const lsp_an = eng.lsp_analyze;
const lsp_cat = eng.lsp_catalog;
const lsp_text = eng.lsp_text;
const module_loader = eng.module_loader;
const parser = eng.parser;
const unicode_norm = eng.unicode_norm;
const tools = @import("mcp_tools.zig");

const allow_os_io = tools.allow_os_io;
const max_file_bytes = tools.max_file_bytes;
const ToolOutcome = tools.ToolOutcome;
const LoadedSpec = tools.LoadedSpec;
const load_spec_inputs = tools.load_spec_inputs;
const read_optional_cfg_file = tools.read_optional_cfg_file;
const get_str = jsonrpc.get_str;
const get_bool = jsonrpc.get_bool;

pub fn run_sany_parse(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_file_bytes == 16 * 1024 * 1024);
    const do_unicode = get_bool(args, "unicode") orelse false;
    const do_fix = get_bool(args, "auto_fix") orelse false;
    const raw_loaded = switch (try load_spec_inputs(gpa, io, args, false)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    var spec = raw_loaded;
    defer spec.deinit(gpa);

    // Run LLM failure-class detector (without altering text again if already applied).
    var fix_scan = try unicode_norm.analyze_and_fix(gpa, spec.tla_src, .{
        .unicode_only = false,
        .auto_fix = false,
    });
    defer fix_scan.deinit(gpa);

    var cat = lsp_cat.ModuleCatalog.init(gpa);
    defer cat.deinit();
    var an = lsp_an.DocAnalysis.init(gpa);
    defer an.deinit();
    try lsp_an.analyze_tla(spec.tla_src, &cat, &an);

    var cfg_an = lsp_an.DocAnalysis.init(gpa);
    defer cfg_an.deinit();
    const cfg_arg = get_str(args, "cfg") orelse get_str(args, "config");
    var cfg_buf: ?[]u8 = null;
    defer if (cfg_buf) |b| gpa.free(b);
    if (cfg_arg) |ca| {
        if (allow_os_io and std.mem.indexOfScalar(u8, ca, '\n') == null and
            std.ascii.endsWithIgnoreCase(ca, ".cfg"))
        {
            cfg_buf = switch (try read_optional_cfg_file(gpa, io, ca)) {
                .found => |bytes| bytes,
                .missing => try gpa.dupe(u8, ca),
                .err => |err_out| return err_out,
            };
        } else {
            cfg_buf = try gpa.dupe(u8, ca);
        }
        try lsp_an.analyze_cfg(cfg_buf.?, &cfg_an);
        try lsp_an.couple_workspace(&an, &cfg_an, &cat);
    }

    const strict_ok = an.strict_parse_ok and try strict_load_ok(gpa, io, spec.tla_src);
    assert(an.line_index.starts.items.len >= 1);
    return try format_sany_parse_json(
        gpa,
        &spec,
        &an,
        if (cfg_buf) |cb| .{ .src = cb, .an = &cfg_an } else null,
        &fix_scan,
        strict_ok,
        do_unicode or do_fix,
    );
}

const CfgDiagsView = struct {
    src: []const u8,
    an: *const lsp_an.DocAnalysis,
};

fn strict_load_ok(gpa: std.mem.Allocator, io: std.Io, src: []const u8) !bool {
    assert(src.len <= max_file_bytes + 65536);
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var diag: parser.Diagnostic = .{};
    var loaded: module_loader.Loaded = undefined;
    module_loader.load_source(gpa, io, &strings, &store, src, &loaded, &diag) catch |e| {
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return false;
    };
    loaded.deinit(gpa);
    assert(store.modules.items.len >= 1);
    return true;
}

fn format_sany_parse_json(
    gpa: std.mem.Allocator,
    spec: *const LoadedSpec,
    an: *const lsp_an.DocAnalysis,
    cfg_view: ?CfgDiagsView,
    fix_scan: *const unicode_norm.FixResult,
    strict_ok: bool,
    emit_fixed: bool,
) !ToolOutcome {
    assert(an.line_index.starts.items.len >= 1);
    var err_count: u32 = 0;
    var warn_count: u32 = 0;
    count_lsp_diags(an.diags.items, &err_count, &warn_count);
    count_lsp_diags(an.coupling_diags.items, &err_count, &warn_count);
    if (cfg_view) |cv| {
        count_lsp_diags(cv.an.diags.items, &err_count, &warn_count);
        count_lsp_diags(cv.an.coupling_diags.items, &err_count, &warn_count);
    }
    for (fix_scan.diagnostics.items) |_| warn_count += 1;
    const ok = strict_ok and err_count == 0;

    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.print("{{\"ok\":{s},\"module\":", .{if (ok) "true" else "false"});
    try error_codes.write_json_string(w, an.module_name);
    try w.print(
        ",\"strict_parse_ok\":{s},\"unicode_normalized\":{s}," ++
            "\"error_count\":{d},\"warning_count\":{d},\"diagnostics\":[",
        .{
            if (strict_ok) "true" else "false",
            if (spec.unicode_changed) "true" else "false",
            err_count,
            warn_count,
        },
    );
    var first = true;
    try write_lsp_diags_json(w, spec.tla_src, an, an.diags.items, &first);
    try write_lsp_diags_json(w, spec.tla_src, an, an.coupling_diags.items, &first);
    if (cfg_view) |cv| {
        try write_lsp_diags_json(w, cv.src, cv.an, cv.an.diags.items, &first);
        try write_lsp_diags_json(w, cv.src, cv.an, cv.an.coupling_diags.items, &first);
    }
    try write_fix_diags_json(w, fix_scan.diagnostics.items, &first);
    try w.writeByte(']');
    if (emit_fixed and spec.unicode_changed) {
        try w.writeAll(",\"fixed_source\":");
        try error_codes.write_json_string(w, spec.tla_src);
    }
    try w.writeByte('}');
    const out = try aw.toOwnedSlice();
    assert(out.len > 2);
    return .{ .payload = out, .is_error = false };
}

fn count_lsp_diags(list: []const lsp_an.Diag, errs: *u32, warns: *u32) void {
    assert(list.len <= 100_000);
    var seen: usize = 0;
    for (list) |d| {
        if (d.severity <= 1) errs.* += 1 else warns.* += 1;
        seen += 1;
    }
    assert(seen == list.len);
}

fn write_lsp_diags_json(
    w: *std.Io.Writer,
    src: []const u8,
    an: *const lsp_an.DocAnalysis,
    list: []const lsp_an.Diag,
    first: *bool,
) !void {
    assert(src.len <= max_file_bytes + 65536);
    assert(an.line_index.starts.items.len >= 1);
    for (list) |d| {
        if (!first.*) try w.writeByte(',');
        first.* = false;
        const info = error_codes.classify_lsp_code(d.code, d.message);
        const clamped = lsp_text.clamp_span(d.span, @intCast(src.len));
        const pos = an.line_index.byte_to_pos(src, clamped.start);
        const sev = if (d.severity <= 1) "error" else "warning";
        try w.writeAll("{\"code\":");
        try error_codes.write_json_string(w, info.code);
        try w.writeAll(",\"slug\":");
        try error_codes.write_json_string(w, info.slug);
        try w.print(",\"severity\":\"{s}\",\"line\":{d},\"column\":{d},\"message\":", .{
            sev, pos.line + 1, pos.character + 1,
        });
        try error_codes.write_json_string(w, d.message);
        try w.writeAll(",\"hint\":");
        try error_codes.write_json_string(w, info.hints[0]);
        if (d.fix_kind != .none) {
            try w.print(",\"fix_kind\":\"{s}\",\"fix_data\":", .{@tagName(d.fix_kind)});
            try error_codes.write_json_string(w, d.fix_data);
        }
        try w.writeByte('}');
    }
}

fn write_fix_diags_json(
    w: *std.Io.Writer,
    list: []const unicode_norm.FixDiag,
    first: *bool,
) !void {
    assert(list.len <= 1024);
    var emitted: usize = 0;
    for (list) |d| {
        if (!first.*) try w.writeByte(',');
        first.* = false;
        try w.writeAll("{\"code\":");
        try error_codes.write_json_string(w, d.code);
        try w.print(",\"severity\":\"warning\",\"line\":{d},\"column\":{d},\"message\":", .{
            d.line, d.column,
        });
        try error_codes.write_json_string(w, d.message);
        try w.writeAll(",\"hint\":");
        try error_codes.write_json_string(w, d.suggestion);
        try w.writeByte('}');
        emitted += 1;
    }
    assert(emitted == list.len);
}

// ---- Tool 2: sany_symbol ----

pub fn run_sany_symbol(gpa: std.mem.Allocator, io: std.Io, args: ?std.json.Value) !ToolOutcome {
    assert(max_file_bytes == 16 * 1024 * 1024);
    var spec = switch (try load_spec_inputs(gpa, io, args, false)) {
        .ok => |s| s,
        .err => |e| return e,
    };
    defer spec.deinit(gpa);

    var cat = lsp_cat.ModuleCatalog.init(gpa);
    defer cat.deinit();
    var an = lsp_an.DocAnalysis.init(gpa);
    defer an.deinit();
    try lsp_an.analyze_tla(spec.tla_src, &cat, &an);
    assert(an.line_index.starts.items.len >= 1);

    var aw: std.Io.Writer.Allocating = .init(gpa);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\"ok\":true,\"module\":");
    try error_codes.write_json_string(w, an.module_name);
    try w.print(",\"has_pluscal\":{s},\"extends\":[", .{
        if (an.has_pluscal) "true" else "false",
    });
    for (an.extends.items, 0..) |ext, i| {
        if (i > 0) try w.writeByte(',');
        try error_codes.write_json_string(w, ext.name);
    }
    try w.writeAll("],\"variables\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .variable);
    try w.writeAll("],\"constants\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .constant);
    try w.writeAll("],\"operators\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .operator);
    try w.writeAll("],\"instances\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .instance);
    try w.writeAll("],\"assumptions\":[");
    try write_sym_kind_array(w, spec.tla_src, &an, .assumption);
    try w.writeAll("],\"theorems\":[");
    try write_theorems_array(w, spec.tla_src, &an);
    try w.writeAll("]}");
    return .{ .payload = try aw.toOwnedSlice(), .is_error = false };
}

fn write_sym_kind_array(
    w: *std.Io.Writer,
    src: []const u8,
    an: *const lsp_an.DocAnalysis,
    kind: lsp_an.SymKind,
) !void {
    assert(src.len <= max_file_bytes + 65536);
    assert(an.line_index.starts.items.len >= 1);
    var first = true;
    for (an.symbols.items) |s| {
        if (s.kind != kind) continue;
        if (!first) try w.writeByte(',');
        first = false;
        const off = @min(s.name_span.start, @as(u32, @intCast(src.len)));
        const pos = an.line_index.byte_to_pos(src, off);
        try w.writeAll("{\"name\":");
        try error_codes.write_json_string(w, s.name);
        try w.print(",\"arity\":{d},\"local\":{s},\"line\":{d},\"column\":{d}", .{
            s.arity,
            if (s.is_local) "true" else "false",
            pos.line + 1,
            pos.character + 1,
        });
        if (s.detail.len > 0) {
            try w.writeAll(",\"detail\":");
            try error_codes.write_json_string(w, s.detail);
        }
        try w.writeByte('}');
    }
}

fn write_theorems_array(w: *std.Io.Writer, src: []const u8, an: *const lsp_an.DocAnalysis) !void {
    assert(src.len <= max_file_bytes + 65536);
    assert(an.line_index.starts.items.len >= 1);
    const toks = an.tokens.items;
    var first = true;
    var i: usize = 0;
    while (i < toks.len) : (i += 1) {
        if (toks[i].kind != .keyword) continue;
        const kw = toks[i].slice(src);
        if (!std.mem.eql(u8, kw, "THEOREM") and !std.mem.eql(u8, kw, "LEMMA") and
            !std.mem.eql(u8, kw, "PROPOSITION") and !std.mem.eql(u8, kw, "COROLLARY"))
        {
            continue;
        }
        var name: []const u8 = kw;
        var j = i + 1;
        while (j < toks.len and toks[j].kind == .comment) : (j += 1) {}
        if (j + 1 < toks.len and toks[j].kind == .ident and toks[j + 1].is_text(src, "==")) {
            name = toks[j].slice(src);
        }
        if (!first) try w.writeByte(',');
        first = false;
        const pos = an.line_index.byte_to_pos(src, toks[i].start);
        try w.writeAll("{\"kind\":");
        try error_codes.write_json_string(w, kw);
        try w.writeAll(",\"name\":");
        try error_codes.write_json_string(w, name);
        try w.print(",\"line\":{d},\"column\":{d}}}", .{ pos.line + 1, pos.character + 1 });
    }
}
