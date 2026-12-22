//! Document & workspace analysis for tiger-tla LSP 3.17:
//! strict parsing, definition-boundary recovery, PlusCal extraction, and .tla/.cfg coupling.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const lsp_analyze_cfg = @import("lsp_analyze_cfg.zig");
const lsp_ast = @import("lsp_analyze_ast.zig");
const lsp_catalog = @import("lsp_catalog.zig");
const lsp_lex = @import("lsp_lex.zig");
const lsp_text = @import("lsp_text.zig");
const parser = @import("parser.zig");
const pcal = @import("pcal/mod.zig");

const next_code_idx = lsp_analyze_cfg.next_code_idx;
const skip_balanced_delim = lsp_analyze_cfg.skip_balanced_delim;
const append_lex_diags = lsp_analyze_cfg.append_lex_diags;
const check_extends_modules = lsp_analyze_cfg.check_extends_modules;

const ByteSpan = lsp_text.ByteSpan;
pub const invalid_idx: u32 = std.math.maxInt(u32);

pub const SymKind = enum(u8) {
    module,
    variable,
    constant,
    operator,
    parameter,
    bound_var,
    instance,
    assumption,
    pcal_var,
    pcal_label,
    cfg_section,
};

pub const Symbol = struct {
    kind: SymKind,
    name: []const u8,
    name_span: ByteSpan,
    full_span: ByteSpan,
    arity: u8 = 0,
    params: []const []const u8 = &.{},
    detail: []const u8 = "",
    parent_idx: u32 = invalid_idx,
    is_local: bool = false,
    from_pcal: bool = false,
};

pub const ExtendsRef = struct {
    name: []const u8,
    span: ByteSpan,
};

pub const CfgSection = enum(u8) {
    constants,
    invariants,
    properties,
    constraints,
    action_constraints,
    specification,
    init,
    next,
    symmetry,
    view,
    alias,
    postcondition,
    check_deadlock,
    other,
};

pub const CfgRef = struct {
    section: CfgSection,
    name: []const u8,
    span: ByteSpan,
    value_text: []const u8 = "",
    is_override: bool = false,
    override_name: []const u8 = "",
    override_span: ByteSpan = .{},
};

pub const FixKind = enum(u8) {
    none,
    add_unchanged,
    assign_constant,
    replace_ident,
    define_op,
    declare_constant,
    adjust_arity,
};

pub const Diag = struct {
    span: ByteSpan,
    severity: u8,
    code: []const u8,
    message: []const u8,
    fix_kind: FixKind = .none,
    fix_span: ByteSpan = .{},
    fix_data: []const u8 = "",
};

const DefChunk = struct {
    sym_idx: u32,
    start_byte: u32,
    end_byte: u32,
};

pub const DocAnalysis = struct {
    arena: std.heap.ArenaAllocator,
    coupling_arena: std.heap.ArenaAllocator,
    is_cfg: bool = false,
    module_name: []const u8 = "",
    module_end_byte: u32 = 0,
    const_insert_byte: u32 = 0,
    has_pluscal: bool = false,
    strict_parse_ok: bool = false,
    total_defs: u32 = 0,
    parsed_defs: u32 = 0,
    line_index: lsp_text.LineIndex = .{},
    tokens: std.ArrayList(lsp_lex.Tok) = .empty,
    symbols: std.ArrayList(Symbol) = .empty,
    extends: std.ArrayList(ExtendsRef) = .empty,
    pcal_generated: std.ArrayList([]const u8) = .empty,
    cfg_refs: std.ArrayList(CfgRef) = .empty,
    diags: std.ArrayList(Diag) = .empty,
    coupling_diags: std.ArrayList(Diag) = .empty,
    const_cfg_values: std.StringHashMapUnmanaged([]const u8) = .empty,
    sibling_modules: std.ArrayList([]const u8) = .empty,

    pub fn init(gpa: std.mem.Allocator) DocAnalysis {
        assert(invalid_idx == std.math.maxInt(u32));
        return .{
            .arena = std.heap.ArenaAllocator.init(gpa),
            .coupling_arena = std.heap.ArenaAllocator.init(gpa),
        };
    }

    pub fn deinit(self: *DocAnalysis) void {
        assert(self.parsed_defs <= self.total_defs);
        assert(self.module_end_byte <= lsp_text.max_doc_bytes);
        self.coupling_arena.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn reset_all(self: *DocAnalysis) void {
        assert(self.parsed_defs <= self.total_defs);
        assert(self.module_end_byte <= lsp_text.max_doc_bytes);
        _ = self.coupling_arena.reset(.retain_capacity);
        _ = self.arena.reset(.retain_capacity);
        self.is_cfg = false;
        self.module_name = "";
        self.module_end_byte = 0;
        self.const_insert_byte = 0;
        self.has_pluscal = false;
        self.strict_parse_ok = false;
        self.total_defs = 0;
        self.parsed_defs = 0;
        self.line_index = .{};
        self.tokens = .empty;
        self.symbols = .empty;
        self.extends = .empty;
        self.pcal_generated = .empty;
        self.cfg_refs = .empty;
        self.diags = .empty;
        self.coupling_diags = .empty;
        self.const_cfg_values = .empty;
        self.sibling_modules = .empty;
    }

    pub fn reset_coupling(self: *DocAnalysis) void {
        assert(self.parsed_defs <= self.total_defs);
        assert(self.module_end_byte <= lsp_text.max_doc_bytes);
        _ = self.coupling_arena.reset(.retain_capacity);
        self.coupling_diags = .empty;
        self.const_cfg_values = .empty;
    }

    pub fn has_pcal_name(self: *const DocAnalysis, name: []const u8) bool {
        assert(name.len > 0);
        assert(self.pcal_generated.items.len <= 100_000);
        for (self.pcal_generated.items) |n| {
            if (std.mem.eql(u8, n, name)) return true;
        }
        return false;
    }

    pub fn find_symbol(self: *const DocAnalysis, name: []const u8, kind: SymKind) ?*const Symbol {
        assert(name.len > 0);
        assert(self.symbols.items.len <= 1_000_000);
        for (self.symbols.items) |*s| {
            if (s.kind == kind and std.mem.eql(u8, s.name, name)) return s;
        }
        return null;
    }

    pub fn find_top_symbol(self: *const DocAnalysis, name: []const u8) ?*const Symbol {
        assert(name.len > 0);
        assert(self.symbols.items.len <= 1_000_000);
        for (self.symbols.items) |*s| {
            if (s.kind == .parameter or s.kind == .bound_var or s.kind == .module) continue;
            if (std.mem.eql(u8, s.name, name)) return s;
        }
        return null;
    }
};

pub fn analyze_tla(
    source: []const u8,
    catalog: *lsp_catalog.ModuleCatalog,
    out: *DocAnalysis,
) !void {
    assert(source.len <= lsp_text.max_doc_bytes);
    out.reset_all();
    out.is_cfg = false;
    out.module_end_byte = @intCast(source.len);
    const a = out.arena.allocator();
    try out.line_index.build(a, source);
    var lex_diags: std.ArrayList(lsp_lex.LexDiag) = .empty;
    try lsp_lex.lex_tla(a, source, &out.tokens, &lex_diags);
    try append_lex_diags(a, lex_diags.items, &out.diags);
    var chunks: std.ArrayList(DefChunk) = .empty;
    try scan_tla_structure(a, source, out, &chunks);
    out.total_defs = @intCast(chunks.items.len);
    try analyze_pluscal_if_present(a, source, out);
    try check_extends_modules(a, out);
    try parse_and_check_tla(a, source, catalog, out, chunks.items);
    assert(out.parsed_defs <= out.total_defs);
}

fn scan_tla_structure(
    a: std.mem.Allocator,
    source: []const u8,
    out: *DocAnalysis,
    chunks: *std.ArrayList(DefChunk),
) !void {
    const toks = out.tokens.items;
    assert(toks.len >= 1);
    assert(toks[toks.len - 1].kind == .eof);
    var mod_sym_idx: u32 = invalid_idx;
    var i: usize = 0;
    var let_depth: u32 = 0;
    var paren_depth: u32 = 0;
    var mod_depth: u32 = 0;

    while (i < toks.len and toks[i].kind != .eof) {
        const t = toks[i];
        if (t.kind == .comment) {
            i += 1;
            continue;
        }
        if (t.in_pcal) {
            out.has_pluscal = true;
            try scan_pcal_token(a, source, toks, i, mod_sym_idx, out);
            i += 1;
            continue;
        }
        if (t.kind == .sep and is_module_header_at(source, toks, i)) {
            mod_depth += 1;
            i = try parse_header_tokens(a, source, toks, i, mod_depth, &mod_sym_idx, out);
            continue;
        }
        if (t.kind == .end) {
            if (mod_depth == 1) out.module_end_byte = t.start;
            if (mod_depth > 0) mod_depth -= 1;
            i += 1;
            continue;
        }
        if (mod_depth != 1) {
            i += 1;
            continue;
        }
        const txt = t.slice(source);
        if (t.kind == .op and is_open_delim(txt)) {
            paren_depth += 1;
            i += 1;
        } else if (t.kind == .op and is_close_delim(txt)) {
            if (paren_depth > 0) paren_depth -= 1;
            i += 1;
        } else if (t.kind == .keyword and std.mem.eql(u8, txt, "LET")) {
            let_depth += 1;
            i += 1;
        } else if (t.kind == .keyword and std.mem.eql(u8, txt, "IN")) {
            if (let_depth > 0) let_depth -= 1;
            i += 1;
        } else if (let_depth == 0 and paren_depth == 0) {
            i = try scan_top_unit(a, source, toks, i, mod_sym_idx, out, chunks);
        } else {
            i += 1;
        }
    }
    finalize_chunk_ends(source, out, chunks.items);
}

fn is_open_delim(s: []const u8) bool {
    assert(s.len > 0);
    assert(s.len <= lsp_text.max_doc_bytes);
    return std.mem.eql(u8, s, "(") or std.mem.eql(u8, s, "[") or
        std.mem.eql(u8, s, "{") or std.mem.eql(u8, s, "<<");
}

fn is_close_delim(s: []const u8) bool {
    assert(s.len > 0);
    assert(s.len <= lsp_text.max_doc_bytes);
    return std.mem.eql(u8, s, ")") or std.mem.eql(u8, s, "]") or std.mem.eql(u8, s, "]_") or
        std.mem.eql(u8, s, "}") or std.mem.eql(u8, s, ">>") or std.mem.eql(u8, s, ">>_");
}

fn is_module_header_at(source: []const u8, toks: []const lsp_lex.Tok, idx: usize) bool {
    assert(idx < toks.len);
    assert(toks[idx].kind == .sep);
    const n1 = next_code_idx(toks, idx + 1);
    return toks[n1].is_text(source, "MODULE");
}

fn parse_header_tokens(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    start_idx: usize,
    mod_depth: u32,
    mod_sym_idx: *u32,
    out: *DocAnalysis,
) !usize {
    assert(toks[start_idx].kind == .sep);
    assert(mod_depth >= 1);
    const kw = next_code_idx(toks, start_idx + 1);
    const name_i = next_code_idx(toks, kw + 1);
    var cur = name_i;
    if (toks[name_i].kind == .ident) {
        const nm = try a.dupe(u8, toks[name_i].slice(source));
        if (mod_depth == 1 and mod_sym_idx.* == invalid_idx) {
            out.module_name = nm;
            mod_sym_idx.* = @intCast(out.symbols.items.len);
            try out.symbols.append(a, .{
                .kind = .module,
                .name = nm,
                .name_span = .{ .start = toks[name_i].start, .end = toks[name_i].end },
                .full_span = .{ .start = toks[start_idx].start, .end = @intCast(source.len) },
            });
        } else {
            try out.sibling_modules.append(a, nm);
        }
        cur = next_code_idx(toks, name_i + 1);
    }
    if (toks[cur].kind == .sep) cur = next_code_idx(toks, cur + 1);
    if (mod_depth == 1 and out.const_insert_byte == 0) {
        out.const_insert_byte = line_after(source, toks[if (cur > 0) cur - 1 else 0].end);
    }
    if (mod_depth == 1 and toks[cur].is_text(source, "EXTENDS")) {
        cur = try scan_extends_list(a, source, toks, cur + 1, out);
    }
    return cur;
}

fn line_after(source: []const u8, pos: u32) u32 {
    assert(pos <= source.len);
    assert(source.len <= lsp_text.max_doc_bytes);
    const nl = std.mem.indexOfScalarPos(u8, source, pos, '\n') orelse return @intCast(source.len);
    return @intCast(nl + 1);
}

fn scan_extends_list(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    start_idx: usize,
    out: *DocAnalysis,
) !usize {
    assert(start_idx <= toks.len);
    assert(toks.len >= 1);
    var cur = next_code_idx(toks, start_idx);
    while (toks[cur].kind == .ident) {
        const nm = try a.dupe(u8, toks[cur].slice(source));
        try out.extends.append(a, .{
            .name = nm,
            .span = .{ .start = toks[cur].start, .end = toks[cur].end },
        });
        out.const_insert_byte = line_after(source, toks[cur].end);
        const after = next_code_idx(toks, cur + 1);
        if (!toks[after].is_text(source, ",")) return after;
        cur = next_code_idx(toks, after + 1);
    }
    return cur;
}

fn scan_pcal_token(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    idx: usize,
    mod_sym_idx: u32,
    out: *DocAnalysis,
) !void {
    assert(idx < toks.len);
    assert(toks[idx].in_pcal);
    const t = toks[idx];
    if (t.kind == .pcal_label) {
        const nm = try a.dupe(u8, t.slice(source));
        try out.symbols.append(a, .{
            .kind = .pcal_label,
            .name = nm,
            .name_span = .{ .start = t.start, .end = t.end },
            .full_span = .{ .start = t.start, .end = t.end },
            .detail = "PlusCal label",
            .parent_idx = mod_sym_idx,
            .from_pcal = true,
        });
        return;
    }
    if (t.kind == .pcal_kw and
        (t.is_text(source, "variable") or t.is_text(source, "variables")))
    {
        try scan_pcal_vars(a, source, toks, idx + 1, mod_sym_idx, out);
    }
}

fn scan_pcal_vars(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    start_idx: usize,
    mod_sym_idx: u32,
    out: *DocAnalysis,
) !void {
    assert(start_idx <= toks.len);
    assert(toks.len >= 1);
    var cur = start_idx;
    var depth: u32 = 0;
    var expect_name = true;
    while (cur < toks.len and toks[cur].in_pcal) : (cur += 1) {
        const tok = toks[cur];
        if (tok.kind == .comment) continue;
        const s = tok.slice(source);
        if (tok.kind == .op and is_open_delim(s)) {
            depth += 1;
            continue;
        }
        if (tok.kind == .op and is_close_delim(s)) {
            if (depth == 0) break;
            depth -= 1;
            continue;
        }
        if (depth > 0) continue;
        if (tok.kind == .pcal_kw) break;
        if (tok.is_text(source, ";") or tok.is_text(source, ",")) {
            expect_name = true;
        } else if (expect_name and tok.kind == .pcal_ident) {
            const nm = try a.dupe(u8, s);
            try out.symbols.append(a, .{
                .kind = .pcal_var,
                .name = nm,
                .name_span = .{ .start = tok.start, .end = tok.end },
                .full_span = .{ .start = tok.start, .end = tok.end },
                .detail = "PlusCal variable",
                .parent_idx = mod_sym_idx,
                .from_pcal = true,
            });
            expect_name = false;
        }
    }
}

fn scan_top_unit(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    idx: usize,
    mod_sym_idx: u32,
    out: *DocAnalysis,
    chunks: *std.ArrayList(DefChunk),
) !usize {
    assert(idx < toks.len);
    assert(toks[idx].kind != .eof);
    const t = toks[idx];
    const txt = t.slice(source);
    if (t.kind == .keyword and
        (std.mem.eql(u8, txt, "VARIABLE") or std.mem.eql(u8, txt, "VARIABLES")))
    {
        return scan_var_decl(a, source, toks, idx + 1, mod_sym_idx, out);
    }
    if (t.kind == .keyword and
        (std.mem.eql(u8, txt, "CONSTANT") or std.mem.eql(u8, txt, "CONSTANTS")))
    {
        return scan_const_decl(a, source, toks, idx + 1, mod_sym_idx, out);
    }
    if (t.kind == .keyword and
        (std.mem.eql(u8, txt, "ASSUME") or std.mem.eql(u8, txt, "THEOREM") or
            std.mem.eql(u8, txt, "AXIOM") or std.mem.eql(u8, txt, "ASSUMPTION")))
    {
        return scan_named_stmt(a, source, toks, idx, mod_sym_idx, out);
    }
    if (try try_scan_def_header(a, source, toks, idx, mod_sym_idx, out, chunks)) |next_i| {
        return next_i;
    }
    return idx + 1;
}

fn scan_var_decl(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    start_idx: usize,
    mod_sym_idx: u32,
    out: *DocAnalysis,
) !usize {
    assert(start_idx <= toks.len);
    assert(toks.len >= 1);
    var cur = next_code_idx(toks, start_idx);
    while (toks[cur].kind == .ident) {
        const nm = try a.dupe(u8, toks[cur].slice(source));
        try out.symbols.append(a, .{
            .kind = .variable,
            .name = nm,
            .name_span = .{ .start = toks[cur].start, .end = toks[cur].end },
            .full_span = .{ .start = toks[cur].start, .end = toks[cur].end },
            .detail = "VARIABLE",
            .parent_idx = mod_sym_idx,
        });
        const after = next_code_idx(toks, cur + 1);
        if (!toks[after].is_text(source, ",")) return after;
        cur = next_code_idx(toks, after + 1);
    }
    return cur;
}

fn scan_const_decl(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    start_idx: usize,
    mod_sym_idx: u32,
    out: *DocAnalysis,
) !usize {
    assert(start_idx <= toks.len);
    assert(toks.len >= 1);
    var cur = next_code_idx(toks, start_idx);
    while (toks[cur].kind == .ident) {
        const name_tok = toks[cur];
        var arity: u8 = 0;
        var after = next_code_idx(toks, cur + 1);
        if (toks[after].is_text(source, "(")) {
            after = next_code_idx(toks, after + 1);
            while (toks[after].kind != .eof and !toks[after].is_text(source, ")")) {
                if (toks[after].is_text(source, "_") or toks[after].kind == .ident) {
                    if (arity < 255) arity += 1;
                }
                after = next_code_idx(toks, after + 1);
            }
            if (toks[after].is_text(source, ")")) after = next_code_idx(toks, after + 1);
        }
        const nm = try a.dupe(u8, name_tok.slice(source));
        try out.symbols.append(a, .{
            .kind = .constant,
            .name = nm,
            .name_span = .{ .start = name_tok.start, .end = name_tok.end },
            .full_span = .{ .start = name_tok.start, .end = name_tok.end },
            .arity = arity,
            .detail = "CONSTANT",
            .parent_idx = mod_sym_idx,
        });
        if (!toks[after].is_text(source, ",")) return after;
        cur = next_code_idx(toks, after + 1);
    }
    return cur;
}

fn scan_named_stmt(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    idx: usize,
    mod_sym_idx: u32,
    out: *DocAnalysis,
) !usize {
    assert(idx < toks.len);
    assert(toks[idx].kind == .keyword);
    const n1 = next_code_idx(toks, idx + 1);
    const n2 = next_code_idx(toks, n1 + 1);
    if (toks[n1].kind == .ident and toks[n2].is_text(source, "==")) {
        const nm = try a.dupe(u8, toks[n1].slice(source));
        try out.symbols.append(a, .{
            .kind = .assumption,
            .name = nm,
            .name_span = .{ .start = toks[n1].start, .end = toks[n1].end },
            .full_span = .{ .start = toks[idx].start, .end = toks[n2].end },
            .detail = toks[idx].slice(source),
            .parent_idx = mod_sym_idx,
        });
        return n2 + 1;
    }
    return idx + 1;
}

fn try_scan_def_header(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    idx: usize,
    mod_sym_idx: u32,
    out: *DocAnalysis,
    chunks: *std.ArrayList(DefChunk),
) !?usize {
    assert(idx < toks.len);
    assert(toks.len >= 1);
    var cur = idx;
    const is_local = toks[cur].is_text(source, "LOCAL");
    if (is_local) cur = next_code_idx(toks, cur + 1);
    if (toks[cur].kind != .ident) return null;
    const name_tok = toks[cur];
    var p_idx = next_code_idx(toks, cur + 1);
    var param_names: std.ArrayList([]const u8) = .empty;
    var param_spans: std.ArrayList(ByteSpan) = .empty;
    if (toks[p_idx].is_text(source, "(")) {
        p_idx = try scan_def_params(a, source, toks, p_idx + 1, &param_names, &param_spans);
    } else if (toks[p_idx].is_text(source, "[")) {
        p_idx = next_code_idx(toks, skip_balanced_delim(source, toks, p_idx, "[", "]"));
    }
    if (!toks[p_idx].is_text(source, "==")) return null;
    const after_eq = next_code_idx(toks, p_idx + 1);
    const is_inst = toks[after_eq].is_text(source, "INSTANCE");
    const nm = try a.dupe(u8, name_tok.slice(source));
    const pslice = try param_names.toOwnedSlice(a);
    const sig = try lsp_catalog.format_signature(a, nm, pslice);
    const sym_idx: u32 = @intCast(out.symbols.items.len);
    try out.symbols.append(a, .{
        .kind = if (is_inst) .instance else .operator,
        .name = nm,
        .name_span = .{ .start = name_tok.start, .end = name_tok.end },
        .full_span = .{ .start = toks[idx].start, .end = toks[p_idx].end },
        .arity = @intCast(@min(pslice.len, 255)),
        .params = pslice,
        .detail = sig,
        .parent_idx = mod_sym_idx,
        .is_local = is_local,
    });
    for (pslice, param_spans.items) |pname, pspan| {
        try out.symbols.append(a, .{
            .kind = .parameter,
            .name = pname,
            .name_span = pspan,
            .full_span = pspan,
            .detail = "parameter",
            .parent_idx = sym_idx,
        });
    }
    try chunks.append(a, .{
        .sym_idx = sym_idx,
        .start_byte = toks[idx].start,
        .end_byte = @intCast(source.len),
    });
    return p_idx + 1;
}

fn scan_def_params(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    start_idx: usize,
    names: *std.ArrayList([]const u8),
    spans: *std.ArrayList(ByteSpan),
) !usize {
    assert(start_idx <= toks.len);
    assert(toks.len >= 1);
    var cur = next_code_idx(toks, start_idx);
    var depth: u32 = 0;
    while (toks[cur].kind != .eof) {
        if (toks[cur].is_text(source, ")") and depth == 0) {
            return next_code_idx(toks, cur + 1);
        }
        if (toks[cur].is_text(source, "(")) {
            depth += 1;
        } else if (toks[cur].is_text(source, ")")) {
            if (depth > 0) depth -= 1;
        } else if (depth == 0 and toks[cur].kind == .ident) {
            try names.append(a, try a.dupe(u8, toks[cur].slice(source)));
            try spans.append(a, .{ .start = toks[cur].start, .end = toks[cur].end });
        }
        cur = next_code_idx(toks, cur + 1);
    }
    return cur;
}

fn finalize_chunk_ends(source: []const u8, out: *DocAnalysis, chunks: []DefChunk) void {
    assert(out.module_end_byte <= source.len);
    assert(chunks.len <= out.symbols.items.len);
    for (chunks, 0..) |*ch, idx| {
        const raw_end: u32 = if (idx + 1 < chunks.len)
            chunks[idx + 1].start_byte
        else
            out.module_end_byte;
        var end = @min(raw_end, @as(u32, @intCast(source.len)));
        while (end > ch.start_byte and std.ascii.isWhitespace(source[end - 1])) : (end -= 1) {}
        ch.end_byte = @max(end, ch.start_byte);
        out.symbols.items[ch.sym_idx].full_span.end = ch.end_byte;
    }
}

fn analyze_pluscal_if_present(a: std.mem.Allocator, source: []const u8, out: *DocAnalysis) !void {
    assert(source.len <= lsp_text.max_doc_bytes);
    assert(out.tokens.items.len >= 1);
    if (!out.has_pluscal) return;
    const tr = pcal.translate_with_map(a, source, .{ .nocfg = true }) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const pspan = find_first_pcal_span(out.tokens.items);
        const msg = try std.fmt.allocPrint(a, "PlusCal translation error: {s}", .{@errorName(err)});
        try out.diags.append(a, .{
            .span = pspan,
            .severity = 1,
            .code = "pluscal-error",
            .message = msg,
        });
        return;
    };
    try extract_pcal_generated_names(a, source, tr.output, tr.src_map, out);
}

fn find_first_pcal_span(toks: []const lsp_lex.Tok) ByteSpan {
    assert(toks.len >= 1);
    assert(toks[toks.len - 1].kind == .eof);
    for (toks) |t| {
        if (t.in_pcal) return .{ .start = t.start, .end = t.end };
    }
    return .{ .start = 0, .end = 0 };
}

fn extract_pcal_generated_names(
    a: std.mem.Allocator,
    source: []const u8,
    translated: []const u8,
    src_map: []const pcal.SrcMapEntry,
    out: *DocAnalysis,
) !void {
    assert(translated.len <= lsp_text.max_doc_bytes);
    assert(out.has_pluscal);
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(a);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    var diag: parser.Diagnostic = .{};
    const mid = parser.parse_module_diagnostic(a, &pool, &store, translated, &diag) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const pcal_loc = if (diag.line > 0) pcal.map_gen_line(src_map, diag.line) else null;
        const line_1 = if (pcal_loc) |pl| pl.line_start else if (diag.line > 0) diag.line else 1;
        const col_1 = if (pcal_loc) |pl| pl.col_start else if (diag.column > 0) diag.column else 1;
        const off = out.line_index.tlc_to_byte(source, line_1, col_1);
        const msg = try std.fmt.allocPrint(a, "PlusCal output error: {s}", .{@errorName(err)});
        try out.diags.append(a, .{
            .span = token_span_at(source, out.tokens.items, off),
            .severity = 1,
            .code = "pluscal-error",
            .message = msg,
        });
        return;
    };
    const mod = store.modules.items[mid];
    const vars = ast.AstStore.get_slice(ast.StrId, &store.str_ids, mod.variables);
    for (vars) |vid| try out.pcal_generated.append(a, try a.dupe(u8, pool.get(vid)));
    const defs = ast.AstStore.get_slice(ast.DefId, &store.def_ids, mod.defs);
    for (defs) |did| {
        try out.pcal_generated.append(a, try a.dupe(u8, pool.get(store.defs.items[did].name)));
    }
}

fn parse_and_check_tla(
    a: std.mem.Allocator,
    source: []const u8,
    catalog: *lsp_catalog.ModuleCatalog,
    out: *DocAnalysis,
    chunks: []const DefChunk,
) !void {
    assert(source.len <= lsp_text.max_doc_bytes);
    assert(out.line_index.starts.items.len >= 1);
    const lists = try build_check_lists(a, out);
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(a);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    var pdiag: parser.Diagnostic = .{};
    if (parser.parse_module_diagnostic(a, &pool, &store, source, &pdiag)) |mid| {
        out.strict_parse_ok = true;
        out.parsed_defs = out.total_defs;
        try run_ast_on_module(
            a,
            source,
            catalog,
            out,
            &pool,
            &store,
            mid,
            lists,
            0,
            out.has_pluscal,
        );
        return;
    } else |err| {
        out.strict_parse_ok = false;
        try record_parse_diag(a, source, out, pdiag, err);
        try recover_chunks(a, source, catalog, out, chunks, lists);
    }
}

const CheckLists = struct {
    extends: []const []const u8,
    vars: []const []const u8,
    consts: []const []const u8,
    const_arities: []const u8,
    metas: []const lsp_ast.DefMeta,
};

fn build_check_lists(a: std.mem.Allocator, out: *const DocAnalysis) !CheckLists {
    assert(out.symbols.items.len <= 1_000_000);
    assert(out.extends.items.len <= 100_000);
    var exts: std.ArrayList([]const u8) = .empty;
    var vars: std.ArrayList([]const u8) = .empty;
    var consts: std.ArrayList([]const u8) = .empty;
    var carities: std.ArrayList(u8) = .empty;
    var metas: std.ArrayList(lsp_ast.DefMeta) = .empty;
    for (out.extends.items) |e| try exts.append(a, e.name);
    for (out.symbols.items) |s| {
        switch (s.kind) {
            .variable => try vars.append(a, s.name),
            .constant => {
                try consts.append(a, s.name);
                try carities.append(a, s.arity);
            },
            .operator => try metas.append(a, .{
                .name = s.name,
                .name_span = s.name_span,
                .full_span = s.full_span,
                .arity = s.arity,
            }),
            else => {},
        }
    }
    return .{
        .extends = exts.items,
        .vars = vars.items,
        .consts = consts.items,
        .const_arities = carities.items,
        .metas = metas.items,
    };
}

fn run_ast_on_module(
    a: std.mem.Allocator,
    source: []const u8,
    catalog: *lsp_catalog.ModuleCatalog,
    out: *DocAnalysis,
    pool: *const intern.StringPool,
    store: *const ast.AstStore,
    mod_id: ast.ModuleId,
    lists: CheckLists,
    line_offset: u32,
    skip_unchanged: bool,
) !void {
    assert(mod_id < store.modules.items.len);
    assert(lists.consts.len == lists.const_arities.len);
    const input: lsp_ast.CheckInput = .{
        .source = source,
        .line_index = &out.line_index,
        .pool = pool,
        .store = store,
        .mod_id = mod_id,
        .extends = lists.extends,
        .var_names = lists.vars,
        .const_names = lists.consts,
        .const_arities = lists.const_arities,
        .def_metas = lists.metas,
        .line_offset = line_offset,
        .catalog = catalog,
        .skip_unchanged = skip_unchanged,
    };
    var ast_diags: std.ArrayList(lsp_ast.AstDiag) = .empty;
    var bounds: std.ArrayList(lsp_ast.BoundSpan) = .empty;
    try lsp_ast.run_ast_checks(a, &input, &ast_diags, &bounds);
    for (ast_diags.items) |ad| {
        const is_arity = ad.kind == .arity_mismatch;
        const fix_span = if (is_arity) ad.span else lists.metas[ad.def_idx].full_span;
        try out.diags.append(a, .{
            .span = ad.span,
            .severity = if (is_arity) 1 else 2,
            .code = if (is_arity) "arity-mismatch" else "missing-unchanged",
            .message = ad.message,
            .fix_kind = if (is_arity) .adjust_arity else .add_unchanged,
            .fix_span = fix_span,
            .fix_data = ad.fix_data,
        });
    }
    for (bounds.items) |b| {
        try out.symbols.append(a, .{
            .kind = .bound_var,
            .name = b.name,
            .name_span = b.span,
            .full_span = b.span,
            .detail = "bound variable",
            .parent_idx = if (b.def_idx < lists.metas.len) b.def_idx else invalid_idx,
        });
    }
}

fn record_parse_diag(
    a: std.mem.Allocator,
    source: []const u8,
    out: *DocAnalysis,
    pdiag: parser.Diagnostic,
    err: anyerror,
) !void {
    assert(source.len <= lsp_text.max_doc_bytes);
    assert(out.line_index.starts.items.len >= 1);
    const line_1 = if (pdiag.line > 0) pdiag.line else 1;
    const col_1 = if (pdiag.column > 0) pdiag.column else 1;
    const byte_off = out.line_index.tlc_to_byte(source, line_1, col_1);
    const span = token_span_at(source, out.tokens.items, byte_off);
    const pos_line = out.line_index.byte_to_pos(source, span.start).line;
    for (out.diags.items) |existing| {
        if (out.line_index.byte_to_pos(source, existing.span.start).line == pos_line) return;
    }
    const msg = try std.fmt.allocPrint(a, "Syntax error: {s}", .{@errorName(err)});
    try out.diags.append(a, .{
        .span = span,
        .severity = 1,
        .code = "syntax-error",
        .message = msg,
    });
}

fn token_span_at(source: []const u8, toks: []const lsp_lex.Tok, byte_off: u32) ByteSpan {
    assert(toks.len >= 1);
    assert(source.len <= lsp_text.max_doc_bytes);
    for (toks) |t| {
        if (t.kind == .eof) break;
        if (byte_off >= t.start and byte_off <= t.end) {
            return .{ .start = t.start, .end = t.end };
        }
        if (t.start >= byte_off) {
            return .{ .start = t.start, .end = t.end };
        }
    }
    const end: u32 = @intCast(source.len);
    const start: u32 = if (end > 0) end - 1 else 0;
    return .{ .start = start, .end = end };
}

fn recover_chunks(
    a: std.mem.Allocator,
    source: []const u8,
    catalog: *lsp_catalog.ModuleCatalog,
    out: *DocAnalysis,
    chunks: []const DefChunk,
    lists: CheckLists,
) !void {
    assert(source.len <= lsp_text.max_doc_bytes);
    assert(chunks.len <= out.symbols.items.len);
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(a);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    var buf: std.ArrayList(u8) = .empty;
    for (chunks) |ch| {
        if (ch.end_byte <= ch.start_byte or ch.end_byte > source.len) continue;
        buf.clearRetainingCapacity();
        try buf.appendSlice(a, "---- MODULE _R ----\n");
        try buf.appendSlice(a, source[ch.start_byte..ch.end_byte]);
        try buf.appendSlice(a, "\n====\n");
        var cdiag: parser.Diagnostic = .{};
        if (parser.parse_module_diagnostic(a, &pool, &store, buf.items, &cdiag)) |mid| {
            out.parsed_defs += 1;
            const line0 = out.line_index.byte_to_pos(source, ch.start_byte).line;
            try run_ast_on_module(
                a,
                source,
                catalog,
                out,
                &pool,
                &store,
                mid,
                lists,
                line0,
                out.has_pluscal,
            );
        } else |_| {}
    }
}

pub const analyze_cfg = lsp_analyze_cfg.analyze_cfg;
pub const couple_workspace = lsp_analyze_cfg.couple_workspace;

test {
    _ = @import("lsp_analyze_tests.zig");
}
