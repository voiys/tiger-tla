//! LSP 3.17 feature handlers (semanticTokens/full, completion, hover, definition, references,
//! documentSymbol, signatureHelp, codeAction, publishDiagnostics) over analyzed documents.
const std = @import("std");
const assert = std.debug.assert;
const bundled = @import("bundled.zig");
const lsp_an = @import("lsp_analyze.zig");
const lsp_cat = @import("lsp_catalog.zig");
const lsp_lex = @import("lsp_lex.zig");
const lsp_text = @import("lsp_text.zig");
const stdlib = @import("stdlib.zig");

const ByteSpan = lsp_text.ByteSpan;
const Position = lsp_text.Position;
const Range = lsp_text.Range;

pub const DocView = struct {
    uri: []const u8,
    text: []const u8,
    analysis: *const lsp_an.DocAnalysis,
};

pub const TokenType = enum(u32) {
    namespace = 0,
    keyword = 1,
    variable = 2,
    enum_member = 3,
    function = 4,
    parameter = 5,
    operator = 6,
    number = 7,
    string = 8,
    comment = 9,
    property = 10,
    macro = 11,
};

pub const mod_declaration: u32 = 1 << 0;
pub const mod_definition: u32 = 1 << 1;
pub const mod_readonly: u32 = 1 << 2;
pub const mod_modification: u32 = 1 << 3;
pub const mod_default_lib: u32 = 1 << 4;

pub const legend_types_json =
    "[\"namespace\",\"keyword\",\"variable\",\"enumMember\",\"function\"," ++
    "\"parameter\",\"operator\",\"number\",\"string\",\"comment\",\"property\",\"macro\"]";
pub const legend_mods_json =
    "[\"declaration\",\"definition\",\"readonly\",\"modification\",\"defaultLibrary\"]";

// ---- publishDiagnostics ----

pub fn write_publish_diagnostics(
    gpa: std.mem.Allocator,
    doc: DocView,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.uri.len > 0);
    assert(doc.analysis.line_index.starts.items.len >= 1);
    try out.appendSlice(
        gpa,
        "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/publishDiagnostics\",",
    );
    try out.appendSlice(gpa, "\"params\":{\"uri\":");
    try lsp_text.append_json_string(gpa, out, doc.uri);
    try out.appendSlice(gpa, ",\"diagnostics\":[");
    var first = true;
    try append_diag_list(gpa, doc, doc.analysis.diags.items, &first, out);
    try append_diag_list(gpa, doc, doc.analysis.coupling_diags.items, &first, out);
    try out.appendSlice(gpa, "]}}");
}

fn append_diag_list(
    gpa: std.mem.Allocator,
    doc: DocView,
    list: []const lsp_an.Diag,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    assert(doc.analysis.line_index.starts.items.len >= 1);
    for (list) |d| {
        if (!first.*) try out.append(gpa, ',');
        first.* = false;
        const clamped = lsp_text.clamp_span(d.span, @intCast(doc.text.len));
        const r = doc.analysis.line_index.span_to_range(doc.text, clamped);
        try out.appendSlice(gpa, "{\"range\":");
        try lsp_text.append_range_json(gpa, out, r);
        try out.print(gpa, ",\"severity\":{d},\"source\":\"tiger-tla\",\"code\":", .{d.severity});
        try lsp_text.append_json_string(gpa, out, d.code);
        try out.appendSlice(gpa, ",\"message\":");
        try lsp_text.append_json_string(gpa, out, d.message);
        try out.append(gpa, '}');
    }
}

// ---- semanticTokens/full ----

const SemEmit = struct {
    prev_line: u32 = 0,
    prev_char: u32 = 0,
    first: bool = true,

    fn push_span(
        self: *SemEmit,
        gpa: std.mem.Allocator,
        doc: DocView,
        span: ByteSpan,
        tt: TokenType,
        mods: u32,
        out: *std.ArrayList(u8),
    ) !void {
        assert(span.start <= span.end);
        assert(span.end <= doc.text.len);
        if (span.start == span.end) return;
        const idx = &doc.analysis.line_index;
        const p_start = idx.byte_to_pos(doc.text, span.start);
        const p_end = idx.byte_to_pos(doc.text, span.end);
        if (p_start.line == p_end.line) {
            const ulen = p_end.character - p_start.character;
            if (ulen > 0) {
                try self.emit_one(gpa, p_start.line, p_start.character, ulen, tt, mods, out);
            }
            return;
        }
        // Split multi-line token (e.g., block comments) into single-line LSP tokens.
        var line = p_start.line;
        while (line <= p_end.line and line < idx.line_count()) : (line += 1) {
            const l_start = idx.starts.items[line];
            const l_end = idx.line_content_end(doc.text, line);
            const seg_s = if (line == p_start.line) span.start else l_start;
            const seg_e = if (line == p_end.line) @min(span.end, l_end) else l_end;
            if (seg_e <= seg_s) continue;
            const ch = if (line == p_start.line) p_start.character else 0;
            const ulen = lsp_text.utf16_len(doc.text[seg_s..seg_e]);
            if (ulen > 0) try self.emit_one(gpa, line, ch, ulen, tt, mods, out);
        }
    }

    fn emit_one(
        self: *SemEmit,
        gpa: std.mem.Allocator,
        line: u32,
        ch: u32,
        ulen: u32,
        tt: TokenType,
        mods: u32,
        out: *std.ArrayList(u8),
    ) !void {
        assert(ulen > 0);
        assert(line >= self.prev_line);
        if (line == self.prev_line and !self.first and ch < self.prev_char) return;
        const dline = line - self.prev_line;
        const dchar = if (dline == 0) ch - self.prev_char else ch;
        if (!self.first) try out.append(gpa, ',');
        self.first = false;
        try out.print(gpa, "{d},{d},{d},{d},{d}", .{ dline, dchar, ulen, @intFromEnum(tt), mods });
        self.prev_line = line;
        self.prev_char = ch;
    }
};

pub fn write_semantic_tokens(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    catalog: *lsp_cat.ModuleCatalog,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.analysis.tokens.items.len >= 1);
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    try out.appendSlice(gpa, "{\"data\":[");
    var em: SemEmit = .{};
    const toks = doc.analysis.tokens.items;
    var i: usize = 0;
    while (i < toks.len and toks[i].kind != .eof) {
        const tok = toks[i];
        const span: ByteSpan = .{ .start = tok.start, .end = tok.end };
        if (doc.analysis.is_cfg) {
            try emit_cfg_sem_token(gpa, doc, partner, tok, &em, out);
            i += 1;
            continue;
        }
        const cls = try classify_tla_token(doc, toks, i, catalog);
        // Merge primed variable `x'` on the same line into a single modified-variable token.
        if (cls.tt == .variable and i + 1 < toks.len and toks[i + 1].is_text(doc.text, "'") and
            toks[i + 1].start == tok.end)
        {
            const primed: ByteSpan = .{ .start = tok.start, .end = toks[i + 1].end };
            try em.push_span(gpa, doc, primed, .variable, cls.mods | mod_modification, out);
            i += 2;
            continue;
        }
        try em.push_span(gpa, doc, span, cls.tt, cls.mods, out);
        i += 1;
    }
    try out.appendSlice(gpa, "]}");
}

fn emit_cfg_sem_token(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    tok: lsp_lex.Tok,
    em: *SemEmit,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.analysis.is_cfg);
    assert(tok.end <= doc.text.len);
    const span: ByteSpan = .{ .start = tok.start, .end = tok.end };
    switch (tok.kind) {
        .cfg_kw, .keyword => try em.push_span(gpa, doc, span, .keyword, 0, out),
        .comment => try em.push_span(gpa, doc, span, .comment, 0, out),
        .integer => try em.push_span(gpa, doc, span, .number, 0, out),
        .string => try em.push_span(gpa, doc, span, .string, 0, out),
        .op => try em.push_span(gpa, doc, span, .operator, 0, out),
        .ident => {
            const word = tok.slice(doc.text);
            var tt: TokenType = .variable;
            var mods: u32 = 0;
            if (partner) |tla| {
                if (tla.analysis.find_symbol(word, .constant) != null) {
                    tt = .enum_member;
                    mods = mod_readonly;
                } else if (tla.analysis.find_symbol(word, .operator) != null or
                    tla.analysis.has_pcal_name(word))
                {
                    tt = .function;
                } else {
                    tt = .enum_member;
                }
            } else {
                tt = .function;
            }
            try em.push_span(gpa, doc, span, tt, mods, out);
        },
        else => {},
    }
}

const TokenClass = struct { tt: TokenType, mods: u32 = 0 };

fn classify_tla_token(
    doc: DocView,
    toks: []const lsp_lex.Tok,
    idx: usize,
    catalog: *lsp_cat.ModuleCatalog,
) !TokenClass {
    assert(idx < toks.len);
    assert(toks[idx].end <= doc.text.len);
    const tok = toks[idx];
    switch (tok.kind) {
        .comment => return .{ .tt = .comment },
        .keyword, .pcal_kw, .cfg_kw => return .{ .tt = .keyword },
        .integer => return .{ .tt = .number },
        .string => return .{ .tt = .string },
        .op, .sep, .end, .step => return .{ .tt = .operator },
        .pcal_label => return .{ .tt = .macro, .mods = mod_declaration },
        .ident, .pcal_ident => return classify_ident(doc, toks, idx, catalog),
        else => return .{ .tt = .operator },
    }
}

fn classify_ident(
    doc: DocView,
    toks: []const lsp_lex.Tok,
    idx: usize,
    catalog: *lsp_cat.ModuleCatalog,
) !TokenClass {
    const tok = toks[idx];
    const word = tok.slice(doc.text);
    const an = doc.analysis;
    assert(word.len > 0);
    assert(idx < toks.len);
    // Record field access `r.field` or record literal `[field |-> val]`
    if (idx > 0 and toks[idx - 1].is_text(doc.text, ".")) {
        return .{ .tt = .property };
    }
    if (idx + 1 < toks.len and toks[idx + 1].is_text(doc.text, "|->")) {
        return .{ .tt = .property };
    }
    // Module name in header or EXTENDS
    if (std.mem.eql(u8, an.module_name, word) and is_at_decl(an, tok, .module)) {
        return .{ .tt = .namespace, .mods = mod_declaration };
    }
    for (an.extends.items) |ext| {
        if (ext.span.start == tok.start) return .{ .tt = .namespace };
    }
    // Scoped parameter inside enclosing operator definition
    if (enclosing_param_or_bound(an, tok.start, word)) |kind| {
        return .{ .tt = if (kind == .parameter) .parameter else .parameter };
    }
    if (an.find_symbol(word, .variable) != null or an.find_symbol(word, .pcal_var) != null or
        (an.has_pluscal and (std.mem.eql(u8, word, "pc") or std.mem.eql(u8, word, "stack"))))
    {
        const m: u32 = if (is_at_decl(an, tok, .variable) or is_at_decl(an, tok, .pcal_var))
            mod_declaration
        else
            0;
        return .{ .tt = .variable, .mods = m };
    }
    if (an.find_symbol(word, .constant)) |csym| {
        const m: u32 = mod_readonly | if (csym.name_span.start == tok.start) mod_declaration else 0;
        return .{ .tt = .enum_member, .mods = m };
    }
    if (an.find_symbol(word, .operator)) |osym| {
        const m: u32 = if (osym.name_span.start == tok.start) mod_definition else 0;
        return .{ .tt = .function, .mods = m };
    }
    if (an.find_symbol(word, .instance) != null) return .{ .tt = .namespace };
    if (an.find_symbol(word, .pcal_label) != null) return .{ .tt = .macro };
    if (an.has_pcal_name(word)) return .{ .tt = .function };
    if (try lookup_extended_op(an, catalog, word) != null) {
        return .{ .tt = .function, .mods = mod_default_lib };
    }
    if (lsp_cat.find_std_op_doc(word) != null) {
        return .{ .tt = .function, .mods = mod_default_lib };
    }
    return .{ .tt = .parameter };
}

fn is_at_decl(an: *const lsp_an.DocAnalysis, tok: lsp_lex.Tok, kind: lsp_an.SymKind) bool {
    assert(tok.start <= tok.end);
    assert(an.symbols.items.len <= 1_000_000);
    for (an.symbols.items) |s| {
        if (s.kind == kind and s.name_span.start == tok.start) return true;
    }
    return false;
}

fn enclosing_param_or_bound(
    an: *const lsp_an.DocAnalysis,
    byte_off: u32,
    word: []const u8,
) ?lsp_an.SymKind {
    assert(word.len > 0);
    assert(an.symbols.items.len <= 1_000_000);
    for (an.symbols.items) |s| {
        if (s.kind != .parameter and s.kind != .bound_var) continue;
        if (!std.mem.eql(u8, s.name, word)) continue;
        if (s.kind == .bound_var) {
            if (byte_off >= s.full_span.start and byte_off <= s.full_span.end) return .bound_var;
        } else if (s.parent_idx < an.symbols.items.len) {
            const p = an.symbols.items[s.parent_idx];
            if (byte_off >= p.full_span.start and byte_off <= p.full_span.end) return .parameter;
        }
    }
    return null;
}

fn lookup_extended_op(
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

// ---- Token lookup at cursor ----

pub fn token_at_pos(doc: DocView, pos: Position) ?usize {
    assert(doc.analysis.tokens.items.len >= 1);
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    const off = doc.analysis.line_index.pos_to_byte(doc.text, pos);
    const toks = doc.analysis.tokens.items;
    for (toks, 0..) |t, i| {
        if (t.kind == .eof) break;
        if (off >= t.start and off < t.end) return i;
    }
    if (off > 0) {
        for (toks, 0..) |t, i| {
            if (t.kind == .eof) break;
            if (off == t.end and (t.kind == .ident or t.kind == .pcal_ident or
                t.kind == .keyword or t.kind == .cfg_kw)) return i;
        }
    }
    return null;
}

// ---- hover ----

pub fn write_hover(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    pos: Position,
    catalog: *lsp_cat.ModuleCatalog,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    assert(doc.analysis.tokens.items.len >= 1);
    const idx = token_at_pos(doc, pos) orelse {
        try out.appendSlice(gpa, "null");
        return;
    };
    const tok = doc.analysis.tokens.items[idx];
    const word = tok.slice(doc.text);
    var md: std.ArrayList(u8) = .empty;
    defer md.deinit(gpa);
    if (doc.analysis.is_cfg) {
        try build_cfg_hover(gpa, partner, tok, word, &md);
    } else {
        try build_tla_hover(gpa, doc, idx, word, catalog, &md);
    }
    if (md.items.len == 0) {
        try out.appendSlice(gpa, "null");
        return;
    }
    const span: ByteSpan = .{ .start = tok.start, .end = tok.end };
    const r = doc.analysis.line_index.span_to_range(doc.text, span);
    try out.appendSlice(gpa, "{\"contents\":{\"kind\":\"markdown\",\"value\":");
    try lsp_text.append_json_string(gpa, out, md.items);
    try out.appendSlice(gpa, "},\"range\":");
    try lsp_text.append_range_json(gpa, out, r);
    try out.append(gpa, '}');
}

fn build_cfg_hover(
    gpa: std.mem.Allocator,
    partner: ?DocView,
    tok: lsp_lex.Tok,
    word: []const u8,
    md: *std.ArrayList(u8),
) !void {
    assert(word.len > 0);
    assert(tok.start <= tok.end);
    if (tok.kind == .cfg_kw) {
        if (lsp_cat.find_cfg_doc(word)) |d| {
            try md.print(gpa, "```tla\n{s}\n```\n{s}", .{ word, d });
        }
        return;
    }
    const tla = partner orelse return;
    if (tla.analysis.find_top_symbol(word)) |sym| {
        try format_symbol_hover(gpa, tla, sym, false, md);
    }
}

fn build_tla_hover(
    gpa: std.mem.Allocator,
    doc: DocView,
    idx: usize,
    word: []const u8,
    catalog: *lsp_cat.ModuleCatalog,
    md: *std.ArrayList(u8),
) !void {
    const an = doc.analysis;
    const toks = an.tokens.items;
    assert(idx < toks.len);
    assert(word.len > 0);
    const tok = toks[idx];
    if (tok.kind == .keyword) {
        if (lsp_cat.find_keyword_doc(word)) |d| {
            try md.print(gpa, "```tla\n{s}\n```\n{s}", .{ word, d });
            return;
        }
    }
    for (an.extends.items) |ext| {
        if (ext.span.start == tok.start) {
            const kind_str = if (stdlib.is_std_module(word))
                "Standard TLA+ module"
            else if (bundled.get(word) != null)
                "Bundled CommunityModule"
            else
                "Module";
            try md.print(gpa, "```tla\nMODULE {s}\n```\n{s}", .{ word, kind_str });
            return;
        }
    }
    const is_primed = idx + 1 < toks.len and toks[idx + 1].is_text(doc.text, "'");
    if (enclosing_param_or_bound(an, tok.start, word)) |pk| {
        const label = if (pk == .parameter) "operator parameter" else "bound variable";
        try md.print(gpa, "```tla\n{s}\n```\n{s}", .{ word, label });
        return;
    }
    if (an.find_top_symbol(word)) |sym| {
        try format_symbol_hover(gpa, doc, sym, is_primed, md);
        return;
    }
    if (try lookup_extended_op(an, catalog, word)) |op| {
        try md.print(
            gpa,
            "```tla\n{s}\n```\nFrom `{s}` (arity {d}). {s}",
            .{ op.signature, op.module, op.arity, op.doc },
        );
        return;
    }
    if (lsp_cat.find_std_op_doc(word)) |op| {
        try md.print(gpa, "```tla\n{s}\n```\nFrom `{s}`. {s}", .{ op.sig, op.module, op.doc });
    }
}

fn format_symbol_hover(
    gpa: std.mem.Allocator,
    doc: DocView,
    sym: *const lsp_an.Symbol,
    is_primed: bool,
    md: *std.ArrayList(u8),
) !void {
    assert(sym.name.len > 0);
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    switch (sym.kind) {
        .variable, .pcal_var => {
            if (is_primed) {
                try md.print(
                    gpa,
                    "```tla\n{s}'\n```\nNext-state value of state variable `{s}`.",
                    .{ sym.name, sym.name },
                );
            } else {
                try md.print(gpa, "```tla\nVARIABLE {s}\n```\nState variable.", .{sym.name});
            }
        },
        .constant => {
            if (doc.analysis.const_cfg_values.get(sym.name)) |val| {
                try md.print(
                    gpa,
                    "```tla\nCONSTANT {s}\n```\nConfig value: `{s} = {s}`",
                    .{ sym.name, sym.name, val },
                );
            } else {
                try md.print(gpa, "```tla\nCONSTANT {s}\n```\nModel constant.", .{sym.name});
            }
        },
        .operator, .instance => {
            const clamped = lsp_text.clamp_span(sym.full_span, @intCast(doc.text.len));
            const raw = doc.text[clamped.start..clamped.end];
            const preview = raw[0..@min(raw.len, 220)];
            try md.print(gpa, "```tla\n{s}\n```\nOperator `{s}` (arity {d}).", .{
                preview,
                sym.detail,
                sym.arity,
            });
        },
        .pcal_label => try md.print(gpa, "```tla\n{s}:\n```\nPlusCal step label.", .{sym.name}),
        .assumption => try md.print(
            gpa,
            "```tla\nASSUME {s}\n```\nNamed assumption/theorem.",
            .{sym.name},
        ),
        else => {},
    }
}

// ---- definition ----

pub fn write_definition(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    pos: Position,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    assert(doc.analysis.tokens.items.len >= 1);
    const idx = token_at_pos(doc, pos) orelse {
        try out.appendSlice(gpa, "null");
        return;
    };
    const tok = doc.analysis.tokens.items[idx];
    const word = tok.slice(doc.text);
    const target_doc = if (doc.analysis.is_cfg) (partner orelse {
        try out.appendSlice(gpa, "null");
        return;
    }) else doc;
    const span = find_def_target_span(
        target_doc.analysis,
        tok.start,
        word,
        doc.analysis.is_cfg,
    ) orelse {
        try out.appendSlice(gpa, "null");
        return;
    };
    const r = target_doc.analysis.line_index.span_to_range(target_doc.text, span);
    try out.appendSlice(gpa, "{\"uri\":");
    try lsp_text.append_json_string(gpa, out, target_doc.uri);
    try out.appendSlice(gpa, ",\"range\":");
    try lsp_text.append_range_json(gpa, out, r);
    try out.append(gpa, '}');
}

fn find_def_target_span(
    an: *const lsp_an.DocAnalysis,
    cursor_byte: u32,
    word: []const u8,
    from_cfg: bool,
) ?ByteSpan {
    assert(word.len > 0);
    assert(an.symbols.items.len <= 1_000_000);
    if (!from_cfg) {
        for (an.symbols.items) |s| {
            if (s.kind != .parameter) continue;
            if (!std.mem.eql(u8, s.name, word)) continue;
            if (s.parent_idx < an.symbols.items.len) {
                const p = an.symbols.items[s.parent_idx];
                if (cursor_byte >= p.full_span.start and cursor_byte <= p.full_span.end) {
                    return s.name_span;
                }
            }
        }
    }
    if (an.find_top_symbol(word)) |sym| return sym.name_span;
    return null;
}

// ---- references ----

pub fn write_references(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    pos: Position,
    include_decl: bool,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    assert(doc.analysis.tokens.items.len >= 1);
    const idx = token_at_pos(doc, pos) orelse {
        try out.appendSlice(gpa, "[]");
        return;
    };
    const word = doc.analysis.tokens.items[idx].slice(doc.text);
    const tla_doc = if (doc.analysis.is_cfg) partner else doc;
    const decl_span: ?ByteSpan = if (tla_doc) |td|
        (if (td.analysis.find_top_symbol(word)) |s| s.name_span else null)
    else
        null;

    try out.append(gpa, '[');
    var first = true;
    const doc_decl = if (!doc.analysis.is_cfg) decl_span else null;
    try append_doc_refs(gpa, doc, word, doc_decl, include_decl, &first, out);
    if (partner) |p| {
        const p_decl = if (!p.analysis.is_cfg) decl_span else null;
        try append_doc_refs(gpa, p, word, p_decl, include_decl, &first, out);
    }
    try out.append(gpa, ']');
}

fn append_doc_refs(
    gpa: std.mem.Allocator,
    doc: DocView,
    word: []const u8,
    decl_span: ?ByteSpan,
    include_decl: bool,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(word.len > 0);
    assert(doc.analysis.tokens.items.len >= 1);
    for (doc.analysis.tokens.items) |t| {
        if (t.kind != .ident and t.kind != .pcal_ident and t.kind != .pcal_label) continue;
        if (!std.mem.eql(u8, t.slice(doc.text), word)) continue;
        if (!include_decl) {
            if (decl_span) |ds| {
                if (t.start == ds.start and t.end == ds.end) continue;
            }
        }
        if (!first.*) try out.append(gpa, ',');
        first.* = false;
        const tspan: ByteSpan = .{ .start = t.start, .end = t.end };
        const r = doc.analysis.line_index.span_to_range(doc.text, tspan);
        try out.appendSlice(gpa, "{\"uri\":");
        try lsp_text.append_json_string(gpa, out, doc.uri);
        try out.appendSlice(gpa, ",\"range\":");
        try lsp_text.append_range_json(gpa, out, r);
        try out.append(gpa, '}');
    }
}

// ---- documentSymbol ----

pub fn write_document_symbols(
    gpa: std.mem.Allocator,
    doc: DocView,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    assert(doc.analysis.line_index.starts.items.len >= 1);
    try out.append(gpa, '[');
    var first = true;
    const syms = doc.analysis.symbols.items;
    for (syms) |s| {
        if (s.kind == .parameter or s.kind == .bound_var) continue;
        if (!first) try out.append(gpa, ',');
        first = false;
        const full = clamp_containing(s.full_span, s.name_span, @intCast(doc.text.len));
        const sel = lsp_text.clamp_span(s.name_span, @intCast(doc.text.len));
        const r_full = doc.analysis.line_index.span_to_range(doc.text, full);
        const r_sel = doc.analysis.line_index.span_to_range(doc.text, sel);
        try out.appendSlice(gpa, "{\"name\":");
        try lsp_text.append_json_string(gpa, out, s.name);
        try out.appendSlice(gpa, ",\"detail\":");
        try lsp_text.append_json_string(gpa, out, s.detail);
        try out.print(gpa, ",\"kind\":{d},\"range\":", .{lsp_symbol_kind(s.kind)});
        try lsp_text.append_range_json(gpa, out, r_full);
        try out.appendSlice(gpa, ",\"selectionRange\":");
        try lsp_text.append_range_json(gpa, out, r_sel);
        try out.append(gpa, '}');
    }
    try out.append(gpa, ']');
}

fn clamp_containing(full: ByteSpan, sel: ByteSpan, limit: u32) ByteSpan {
    assert(limit <= lsp_text.max_doc_bytes);
    const s_clamped = lsp_text.clamp_span(sel, limit);
    const f_clamped = lsp_text.clamp_span(full, limit);
    const start = @min(f_clamped.start, s_clamped.start);
    const end = @max(f_clamped.end, s_clamped.end);
    assert(start <= end);
    return .{ .start = start, .end = end };
}

fn lsp_symbol_kind(kind: lsp_an.SymKind) u32 {
    assert(@intFromEnum(kind) <= @intFromEnum(lsp_an.SymKind.cfg_section));
    assert(@sizeOf(lsp_an.SymKind) == 1);
    return switch (kind) {
        .module => 2,
        .variable, .pcal_var => 13,
        .constant => 14,
        .operator => 12,
        .instance => 3,
        .assumption => 18,
        .pcal_label => 24,
        .cfg_section => 7,
        .parameter, .bound_var => 13,
    };
}

// ---- completion ----

pub fn write_completion(
    gpa: std.mem.Allocator,
    doc: DocView,
    partner: ?DocView,
    pos: Position,
    catalog: *lsp_cat.ModuleCatalog,
    out: *std.ArrayList(u8),
) !void {
    assert(doc.text.len <= lsp_text.max_doc_bytes);
    assert(doc.analysis.line_index.starts.items.len >= 1);
    const off = doc.analysis.line_index.pos_to_byte(doc.text, pos);
    try out.appendSlice(gpa, "{\"isIncomplete\":false,\"items\":[");
    var first = true;
    if (doc.analysis.is_cfg) {
        try emit_cfg_completions(gpa, partner, &first, out);
    } else if (is_after_extends(doc.text, off)) {
        try emit_module_completions(gpa, &first, out);
    } else if (is_after_backslash(doc.text, off)) {
        try emit_backslash_completions(gpa, &first, out);
    } else {
        try emit_tla_completions(gpa, doc, off, catalog, &first, out);
    }
    try out.appendSlice(gpa, "]}");
}

fn is_after_extends(text: []const u8, off: u32) bool {
    assert(off <= text.len);
    assert(text.len <= lsp_text.max_doc_bytes);
    var line_start = off;
    while (line_start > 0 and text[line_start - 1] != '\n') : (line_start -= 1) {}
    const prefix = std.mem.trimStart(u8, text[line_start..off], " \t");
    return std.mem.startsWith(u8, prefix, "EXTENDS ") or
        std.mem.startsWith(u8, prefix, "EXTENDS\t");
}

fn is_after_backslash(text: []const u8, off: u32) bool {
    assert(off <= text.len);
    assert(text.len <= lsp_text.max_doc_bytes);
    var i = off;
    while (i > 0 and std.ascii.isAlphabetic(text[i - 1])) : (i -= 1) {}
    return i > 0 and text[i - 1] == '\\';
}

fn append_comp_item(
    gpa: std.mem.Allocator,
    label: []const u8,
    kind: u32,
    detail: []const u8,
    doc_str: []const u8,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(label.len > 0);
    assert(kind >= 1 and kind <= 25);
    if (!first.*) try out.append(gpa, ',');
    first.* = false;
    try out.appendSlice(gpa, "{\"label\":");
    try lsp_text.append_json_string(gpa, out, label);
    try out.print(gpa, ",\"kind\":{d}", .{kind});
    if (detail.len > 0) {
        try out.appendSlice(gpa, ",\"detail\":");
        try lsp_text.append_json_string(gpa, out, detail);
    }
    if (doc_str.len > 0) {
        try out.appendSlice(gpa, ",\"documentation\":{\"kind\":\"markdown\",\"value\":");
        try lsp_text.append_json_string(gpa, out, doc_str);
        try out.append(gpa, '}');
    }
    try out.append(gpa, '}');
}

fn emit_cfg_completions(
    gpa: std.mem.Allocator,
    partner: ?DocView,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(lsp_cat.cfg_section_docs.len > 0);
    assert(out.items.len <= lsp_text.max_doc_bytes * 4);
    for (lsp_cat.cfg_section_docs) |k| {
        try append_comp_item(gpa, k.name, 14, "TLC config section", k.doc, first, out);
    }
    const tla = partner orelse return;
    for (tla.analysis.symbols.items) |s| {
        if (s.kind == .operator and s.arity == 0) {
            try append_comp_item(gpa, s.name, 3, "TLA+ operator", s.detail, first, out);
        } else if (s.kind == .constant) {
            try append_comp_item(gpa, s.name, 21, "TLA+ CONSTANT", "", first, out);
        }
    }
    for (tla.analysis.pcal_generated.items) |pn| {
        try append_comp_item(gpa, pn, 3, "PlusCal generated", "", first, out);
    }
}

fn emit_module_completions(
    gpa: std.mem.Allocator,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(stdlib.std_modules.len == 10);
    assert(bundled.names.len == 52);
    for (stdlib.std_modules) |m| {
        try append_comp_item(gpa, m, 9, "Standard TLA+ module", "", first, out);
    }
    for (bundled.names) |m| {
        try append_comp_item(gpa, m, 9, "CommunityModules", "", first, out);
    }
}

fn emit_backslash_completions(
    gpa: std.mem.Allocator,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(lsp_cat.backslash_ops.len > 0);
    assert(out.items.len <= lsp_text.max_doc_bytes * 4);
    for (lsp_cat.backslash_ops) |op| {
        try append_comp_item(gpa, op.label, 24, op.detail, op.doc, first, out);
    }
}

fn emit_tla_completions(
    gpa: std.mem.Allocator,
    doc: DocView,
    off: u32,
    catalog: *lsp_cat.ModuleCatalog,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    const an = doc.analysis;
    assert(off <= doc.text.len);
    assert(an.symbols.items.len <= 1_000_000);
    for (an.symbols.items) |s| {
        switch (s.kind) {
            .variable, .pcal_var => try append_comp_item(
                gpa,
                s.name,
                6,
                "VARIABLE",
                "",
                first,
                out,
            ),
            .constant => try append_comp_item(gpa, s.name, 21, "CONSTANT", "", first, out),
            .operator => try append_comp_item(gpa, s.name, 3, s.detail, "", first, out),
            .pcal_label => try append_comp_item(gpa, s.name, 14, "PlusCal label", "", first, out),
            .parameter => {
                if (s.parent_idx < an.symbols.items.len) {
                    const p = an.symbols.items[s.parent_idx];
                    if (off >= p.full_span.start and off <= p.full_span.end) {
                        try append_comp_item(gpa, s.name, 6, "parameter", "", first, out);
                    }
                }
            },
            else => {},
        }
    }
    try emit_extended_completions(gpa, an, catalog, first, out);
    for (lsp_cat.keyword_docs) |k| {
        try append_comp_item(gpa, k.name, 14, "keyword", k.doc, first, out);
    }
}

fn emit_extended_completions(
    gpa: std.mem.Allocator,
    an: *const lsp_an.DocAnalysis,
    catalog: *lsp_cat.ModuleCatalog,
    first: *bool,
    out: *std.ArrayList(u8),
) !void {
    assert(an.extends.items.len <= 100_000);
    assert(stdlib.std_modules.len == 10);
    for (an.extends.items) |ext| {
        if (stdlib.is_std_module(ext.name)) {
            for (lsp_cat.std_op_docs) |op| {
                if (stdlib.std_module_exports(ext.name, op.name)) {
                    try append_comp_item(gpa, op.name, 3, op.sig, op.doc, first, out);
                }
            }
        } else if (bundled.get(ext.name) != null) {
            const ops = try catalog.bundled_exports(ext.name);
            for (ops) |op| {
                try append_comp_item(gpa, op.name, 3, op.signature, op.doc, first, out);
            }
        }
    }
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
