//! LSP 3.17 signatureHelp and codeAction handlers extracted from `lsp_features.zig`.
const std = @import("std");
const assert = std.debug.assert;
const lsp_an = @import("lsp_analyze.zig");
const lsp_cat = @import("lsp_catalog.zig");
const lsp_text = @import("lsp_text.zig");

const Position = lsp_text.Position;
const Range = lsp_text.Range;

pub const DocView = struct {
    uri: []const u8,
    text: []const u8,
    analysis: *const lsp_an.DocAnalysis,
};

pub fn lookup_extended_op(
    an: *const lsp_an.DocAnalysis,
    catalog: *lsp_cat.ModuleCatalog,
    name: []const u8,
) !?lsp_cat.ExportedOp {
    assert(name.len > 0);
    assert(an.extends.items.len <= 100_000);
    var buf: [32][]const u8 = undefined;
    const n = @min(an.extends.items.len, buf.len);
    for (0..n) |i| buf[i] = an.extends.items[i].name;
    return catalog.lookup_in_extends(buf[0..n], name);
}

// ---- signatureHelp ----

pub fn write_signature_help(
    gpa: std.mem.Allocator,
    doc: DocView,
    pos: Position,
    catalog: *lsp_cat.ModuleCatalog,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    assert(doc.analysis.tokens.items.len >= 1);
    if (doc.analysis.is_cfg) {
        try out.appendSlice(gpa, "null");
        return;
    }
    const off = doc.analysis.line_index.pos_to_byte(doc.text, pos);
    const call = find_enclosing_call(doc.text, off) orelse {
        try out.appendSlice(gpa, "null");
        return;
    };
    const sig = try resolve_signature(gpa, doc.analysis, call.name, catalog) orelse {
        try out.appendSlice(gpa, "null");
        return;
    };
    defer sig.deinit(gpa);
    const active: u32 = if (sig.params.len > 0)
        @min(call.arg_index, @as(u32, @intCast(sig.params.len - 1)))
    else
        0;
    try out.appendSlice(gpa, "{\"signatures\":[{\"label\":");
    try lsp_text.append_json_string(gpa, out, sig.label);
    try out.appendSlice(gpa, ",\"documentation\":");
    try lsp_text.append_json_string(gpa, out, sig.doc);
    try out.appendSlice(gpa, ",\"parameters\":[");
    for (sig.params, 0..) |p, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"label\":");
        try lsp_text.append_json_string(gpa, out, p);
        try out.append(gpa, '}');
    }
    try out.print(gpa, "]}}],\"activeSignature\":0,\"activeParameter\":{d}}}", .{active});
}

const CallCtx = struct { name: []const u8, arg_index: u32 };

fn find_enclosing_call(text: []const u8, off: u32) ?CallCtx {
    assert(off <= text.len);
    assert(text.len <= lsp_text.max_doc_bytes);
    var i: usize = off;
    var depth: i32 = 0;
    var commas: u32 = 0;
    while (i > 0) {
        i -= 1;
        const c = text[i];
        if (c == ')' or c == ']' or c == '}') {
            depth += 1;
        } else if (c == '(') {
            if (depth == 0) {
                var end = i;
                while (end > 0 and (text[end - 1] == ' ' or text[end - 1] == '\t')) : (end -= 1) {}
                var start = end;
                while (start > 0 and (std.ascii.isAlphanumeric(text[start - 1]) or
                    text[start - 1] == '_')) : (start -= 1)
                {}
                if (start < end) return .{ .name = text[start..end], .arg_index = commas };
                return null;
            }
            depth -= 1;
        } else if (c == '[' or c == '{') {
            if (depth > 0) depth -= 1;
        } else if (c == ',' and depth == 0) {
            commas += 1;
        }
    }
    return null;
}

const SigResult = struct {
    label: []u8,
    doc: []const u8,
    params: [][]u8,

    fn deinit(self: SigResult, gpa: std.mem.Allocator) void {
        assert(self.label.len > 0);
        assert(self.params.len <= 255);
        for (self.params) |p| gpa.free(p);
        gpa.free(self.params);
        gpa.free(self.label);
    }
};

fn resolve_signature(
    gpa: std.mem.Allocator,
    an: *const lsp_an.DocAnalysis,
    name: []const u8,
    catalog: *lsp_cat.ModuleCatalog,
) !?SigResult {
    assert(name.len > 0);
    assert(an.symbols.items.len <= 1_000_000);
    if (an.find_symbol(name, .operator)) |sym| {
        if (sym.params.len == 0) return null;
        const params = try dupe_str_slice(gpa, sym.params);
        errdefer free_str_slice(gpa, params);
        return .{
            .label = try gpa.dupe(u8, sym.detail),
            .doc = "Module operator",
            .params = params,
        };
    }
    if (try lookup_extended_op(an, catalog, name)) |op| {
        const params = try extract_sig_params(gpa, op.signature, op.params);
        errdefer free_str_slice(gpa, params);
        return .{ .label = try gpa.dupe(u8, op.signature), .doc = op.doc, .params = params };
    }
    if (lsp_cat.find_std_op_doc(name)) |op| {
        const params = try extract_sig_params(gpa, op.sig, &.{});
        errdefer free_str_slice(gpa, params);
        return .{ .label = try gpa.dupe(u8, op.sig), .doc = op.doc, .params = params };
    }
    return null;
}

fn dupe_str_slice(gpa: std.mem.Allocator, items: []const []const u8) ![][]u8 {
    assert(items.len <= 255);
    const out = try gpa.alloc([]u8, items.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |s| gpa.free(s);
        gpa.free(out);
    }
    for (items, 0..) |s, i| {
        out[i] = try gpa.dupe(u8, s);
        filled = i + 1;
    }
    assert(filled == items.len);
    return out;
}

fn free_str_slice(gpa: std.mem.Allocator, items: [][]u8) void {
    assert(items.len <= 255);
    for (items) |s| gpa.free(s);
    gpa.free(items);
    assert(items.len <= 255);
}

fn extract_sig_params(
    gpa: std.mem.Allocator,
    sig: []const u8,
    known: []const []const u8,
) ![][]u8 {
    assert(sig.len > 0);
    assert(known.len <= 255);
    if (known.len > 0) return dupe_str_slice(gpa, known);
    const open = std.mem.indexOfScalar(u8, sig, '(') orelse return gpa.alloc([]u8, 0);
    const close = std.mem.lastIndexOfScalar(u8, sig, ')') orelse return gpa.alloc([]u8, 0);
    if (close <= open + 1) return gpa.alloc([]u8, 0);
    var list: std.ArrayList([]u8) = .empty;
    errdefer {
        for (list.items) |s| gpa.free(s);
        list.deinit(gpa);
    }
    var it = std.mem.splitScalar(u8, sig[open + 1 .. close], ',');
    while (it.next()) |part| {
        const t = std.mem.trim(u8, part, " \t");
        if (t.len > 0) try list.append(gpa, try gpa.dupe(u8, t));
    }
    return list.toOwnedSlice(gpa);
}

// ---- codeAction ----

pub fn write_code_actions(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    range: Range,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    assert(doc.analysis.line_index.starts.items.len >= 1);
    const q_start = doc.analysis.line_index.pos_to_byte(doc.text, range.start);
    const q_end = doc.analysis.line_index.pos_to_byte(doc.text, range.end);
    try out.append(gpa, '[');
    var first = true;
    try emit_actions_from_diags(
        gpa,
        doc,
        partner,
        doc.analysis.diags.items,
        q_start,
        q_end,
        &first,
        out,
    );
    try emit_actions_from_diags(
        gpa,
        doc,
        partner,
        doc.analysis.coupling_diags.items,
        q_start,
        q_end,
        &first,
        out,
    );
    try out.append(gpa, ']');
}

fn emit_actions_from_diags(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    diags: []const lsp_an.Diag,
    q_start: u32,
    q_end: u32,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(q_start <= doc.text.len);
    assert(q_end <= doc.text.len);
    for (diags) |d| {
        if (d.fix_kind == .none) continue;
        if (d.span.end < q_start or d.span.start > q_end) continue;
        try emit_single_action(gpa, doc, partner, d, first, out);
    }
}

fn emit_single_action(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    d: lsp_an.Diag,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(d.fix_kind != .none);
    assert(doc.uri.len > 0);
    switch (d.fix_kind) {
        .add_unchanged => try emit_unchanged_fix(gpa, doc, d, first, out),
        .replace_ident => {
            const title = try std.fmt.allocPrint(gpa, "Replace with '{s}'", .{d.fix_data});
            defer gpa.free(title);
            const r = doc.analysis.line_index.span_to_range(doc.text, d.fix_span);
            try append_quickfix(gpa, title, doc.uri, r, d.fix_data, first, out);
        },
        .assign_constant => {
            const cfg = partner orelse return;
            const title = try std.fmt.allocPrint(
                gpa,
                "Assign CONSTANT {s} in config",
                .{d.fix_data},
            );
            defer gpa.free(title);
            const edit_txt = try std.fmt.allocPrint(gpa, "\nCONSTANT {s} = 1\n", .{d.fix_data});
            defer gpa.free(edit_txt);
            const end_p = cfg.analysis.line_index.byte_to_pos(cfg.text, @intCast(cfg.text.len));
            const r: Range = .{ .start = end_p, .end = end_p };
            try append_quickfix(gpa, title, cfg.uri, r, edit_txt, first, out);
        },
        .define_op => {
            const tla = partner orelse return;
            const title = try std.fmt.allocPrint(gpa, "Define '{s}' in spec", .{d.fix_data});
            defer gpa.free(title);
            const edit_txt = try std.fmt.allocPrint(gpa, "\n{s} == TRUE\n", .{d.fix_data});
            defer gpa.free(edit_txt);
            const p = tla.analysis.line_index.byte_to_pos(tla.text, tla.analysis.module_end_byte);
            const r: Range = .{ .start = p, .end = p };
            try append_quickfix(gpa, title, tla.uri, r, edit_txt, first, out);
        },
        .declare_constant => {
            const tla = partner orelse return;
            const title = try std.fmt.allocPrint(
                gpa,
                "Declare CONSTANT {s} in spec",
                .{d.fix_data},
            );
            defer gpa.free(title);
            const edit_txt = try std.fmt.allocPrint(gpa, "CONSTANT {s}\n", .{d.fix_data});
            defer gpa.free(edit_txt);
            const p = tla.analysis.line_index.byte_to_pos(
                tla.text,
                tla.analysis.const_insert_byte,
            );
            const r: Range = .{ .start = p, .end = p };
            try append_quickfix(gpa, title, tla.uri, r, edit_txt, first, out);
        },
        .adjust_arity => try emit_arity_fix(gpa, doc, d, first, out),
        .none => {},
    }
}

fn emit_unchanged_fix(
    gpa: std.mem.Allocator,
    doc: DocView,
    d: lsp_an.Diag,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(d.fix_kind == .add_unchanged);
    assert(d.fix_data.len > 0);
    const multi = std.mem.indexOfScalar(u8, d.fix_data, ',') != null;
    const expr = if (multi)
        try std.fmt.allocPrint(gpa, "<<{s}>>", .{d.fix_data})
    else
        try gpa.dupe(u8, d.fix_data);
    defer gpa.free(expr);
    const title = try std.fmt.allocPrint(gpa, "Add UNCHANGED {s}", .{expr});
    defer gpa.free(title);
    const def_raw = doc.text[d.fix_span.start..d.fix_span.end];
    const eq_rel = std.mem.indexOf(u8, def_raw, "==");
    if (eq_rel) |rel| {
        const body_off = d.fix_span.start + rel + 2;
        if (conj_bullet_indent(doc.text, body_off, d.fix_span.end)) |indent| {
            const edit_txt = try std.fmt.allocPrint(gpa, "\n{s}/\\ UNCHANGED {s}", .{
                indent, expr,
            });
            defer gpa.free(edit_txt);
            const ins = doc.analysis.line_index.byte_to_pos(doc.text, d.fix_span.end);
            const r: Range = .{ .start = ins, .end = ins };
            try append_quickfix(gpa, title, doc.uri, r, edit_txt, first, out);
            return;
        }
        const raw_body = doc.text[body_off..d.fix_span.end];
        const trimmed = std.mem.trim(u8, raw_body, " \t\r\n");
        const has_nl = std.mem.indexOfScalar(u8, trimmed, '\n') != null;
        const edit_txt = if (has_nl)
            try std.fmt.allocPrint(gpa, " (\n{s}\n) /\\ UNCHANGED {s}", .{
                std.mem.trim(u8, raw_body, "\r\n"), expr,
            })
        else
            try std.fmt.allocPrint(gpa, " ({s}) /\\ UNCHANGED {s}", .{ trimmed, expr });
        defer gpa.free(edit_txt);
        const r = doc.analysis.line_index.span_to_range(doc.text, .{
            .start = @intCast(body_off),
            .end = d.fix_span.end,
        });
        try append_quickfix(gpa, title, doc.uri, r, edit_txt, first, out);
        return;
    }
    const edit_txt = try std.fmt.allocPrint(gpa, "\n  /\\ UNCHANGED {s}", .{expr});
    defer gpa.free(edit_txt);
    const ins = doc.analysis.line_index.byte_to_pos(doc.text, d.fix_span.end);
    try append_quickfix(gpa, title, doc.uri, .{ .start = ins, .end = ins }, edit_txt, first, out);
}

fn conj_bullet_indent(text: []const u8, body_off: usize, body_end: usize) ?[]const u8 {
    assert(body_off <= body_end);
    assert(body_end <= text.len);
    var p = body_off;
    while (p < body_end and (text[p] == ' ' or text[p] == '\t' or text[p] == '\r')) : (p += 1) {}
    if (p >= body_end or text[p] != '\n') return null;
    const line_start = p + 1;
    var q = line_start;
    while (q < body_end and (text[q] == ' ' or text[q] == '\t')) : (q += 1) {}
    if (q + 2 > body_end or !std.mem.eql(u8, text[q .. q + 2], "/\\")) return null;
    const indent_len = q - line_start;
    var scan = q + 2;
    while (scan < body_end) : (scan += 1) {
        if (text[scan] != '\n') continue;
        var k = scan + 1;
        while (k < body_end and (text[k] == ' ' or text[k] == '\t')) : (k += 1) {}
        if (k + 2 <= body_end and k - (scan + 1) <= indent_len and
            std.mem.eql(u8, text[k .. k + 2], "\\/")) return null;
    }
    return text[line_start..q];
}

fn split_call_args(
    gpa: std.mem.Allocator,
    inner: []const u8,
) !std.ArrayList([]const u8) {
    assert(inner.len <= lsp_text.max_doc_bytes);
    var args: std.ArrayList([]const u8) = .empty;
    errdefer args.deinit(gpa);
    const trimmed_all = std.mem.trim(u8, inner, " \t\r\n");
    if (trimmed_all.len == 0) return args;
    var depth: u32 = 0;
    var in_str = false;
    var start: usize = 0;
    var i: usize = 0;
    while (i < inner.len) : (i += 1) {
        const c = inner[i];
        if (in_str) {
            if (c == '\\' and i + 1 < inner.len) {
                i += 1;
            } else if (c == '"') {
                in_str = false;
            }
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == '(' or c == '[' or c == '{') {
            depth += 1;
        } else if ((c == ')' or c == ']' or c == '}') and depth > 0) {
            depth -= 1;
        } else if (c == '<' and i + 1 < inner.len and inner[i + 1] == '<') {
            depth += 1;
            i += 1;
        } else if (c == '>' and i + 1 < inner.len and inner[i + 1] == '>' and depth > 0) {
            depth -= 1;
            i += 1;
        } else if (c == ',' and depth == 0) {
            try args.append(gpa, std.mem.trim(u8, inner[start..i], " \t\r\n"));
            start = i + 1;
        }
    }
    try args.append(gpa, std.mem.trim(u8, inner[start..], " \t\r\n"));
    assert(args.items.len > 0);
    return args;
}

fn emit_arity_fix(
    gpa: std.mem.Allocator,
    doc: DocView,
    d: lsp_an.Diag,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(d.fix_kind == .adjust_arity);
    assert(d.fix_span.end <= doc.text.len);
    const colon = std.mem.indexOfScalar(u8, d.fix_data, ':') orelse return;
    const expected = std.fmt.parseUnsigned(u32, d.fix_data[0..colon], 10) catch return;
    const raw = doc.text[d.fix_span.start..d.fix_span.end];
    const open = std.mem.indexOfScalar(u8, raw, '(') orelse return;
    const close = std.mem.lastIndexOfScalar(u8, raw, ')') orelse raw.len;
    const op_name = raw[0..open];
    var existing = try split_call_args(gpa, if (close > open) raw[open + 1 .. close] else "");
    defer existing.deinit(gpa);
    var repl: std.ArrayList(u8) = .empty;
    defer repl.deinit(gpa);
    try repl.appendSlice(gpa, op_name);
    if (expected > 0) {
        try repl.append(gpa, '(');
        for (0..expected) |k| {
            if (k > 0) try repl.appendSlice(gpa, ", ");
            if (k < existing.items.len and existing.items[k].len > 0) {
                try repl.appendSlice(gpa, existing.items[k]);
            } else {
                try repl.print(gpa, "arg{d}", .{k + 1});
            }
        }
        try repl.append(gpa, ')');
    }
    const title = try std.fmt.allocPrint(gpa, "Update call to {d} argument(s)", .{expected});
    defer gpa.free(title);
    const r = doc.analysis.line_index.span_to_range(doc.text, d.fix_span);
    try append_quickfix(gpa, title, doc.uri, r, repl.items, first, out);
}

fn append_quickfix(
    gpa: std.mem.Allocator,
    title: []const u8,
    target_uri: []const u8,
    range: Range,
    new_text: []const u8,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(title.len > 0);
    assert(target_uri.len > 0);
    if (!first.*) try out.append(gpa, ',');
    first.* = false;
    try out.appendSlice(gpa, "{\"title\":");
    try lsp_text.append_json_string(gpa, out, title);
    try out.appendSlice(gpa, ",\"kind\":\"quickfix\",\"edit\":{\"changes\":{");
    try lsp_text.append_json_string(gpa, out, target_uri);
    try out.appendSlice(gpa, ":[{\"range\":");
    try lsp_text.append_range_json(gpa, out, range);
    try out.appendSlice(gpa, ",\"newText\":");
    try lsp_text.append_json_string(gpa, out, new_text);
    try out.appendSlice(gpa, "}]}}}");
}
