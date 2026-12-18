//! `.cfg` analysis, EXTENDS validation, shared token-skip helpers, and `.tla`/`.cfg` coupling
//! extracted from `lsp_analyze.zig`.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const bundled = @import("bundled.zig");
const cfg_parser = @import("cfg_parser.zig");
const intern = @import("intern.zig");
const lsp_an = @import("lsp_analyze.zig");
const lsp_catalog = @import("lsp_catalog.zig");
const lsp_lex = @import("lsp_lex.zig");
const lsp_text = @import("lsp_text.zig");
const stdlib = @import("stdlib.zig");

const ByteSpan = lsp_text.ByteSpan;
const CfgRef = lsp_an.CfgRef;
const CfgSection = lsp_an.CfgSection;
const Diag = lsp_an.Diag;
const DocAnalysis = lsp_an.DocAnalysis;
const SymKind = lsp_an.SymKind;

pub fn next_code_idx(tokens: []const lsp_lex.Tok, from: usize) usize {
    assert(tokens.len >= 1);
    assert(from <= tokens.len);
    var i = from;
    while (i < tokens.len and tokens[i].kind == .comment) : (i += 1) {}
    return if (i < tokens.len) i else tokens.len - 1;
}

pub fn skip_balanced_delim(
    source: []const u8,
    toks: []const lsp_lex.Tok,
    start_idx: usize,
    open: []const u8,
    close: []const u8,
) usize {
    assert(start_idx < toks.len);
    assert(toks[start_idx].is_text(source, open));
    var cur = start_idx + 1;
    var depth: u32 = 1;
    while (cur < toks.len and toks[cur].kind != .eof and depth > 0) : (cur += 1) {
        if (toks[cur].is_text(source, open)) {
            depth += 1;
        } else if (toks[cur].is_text(source, close)) {
            depth -= 1;
        }
    }
    return cur;
}

pub fn append_lex_diags(
    a: std.mem.Allocator,
    lex_diags: []const lsp_lex.LexDiag,
    diags: *std.ArrayList(Diag),
) !void {
    assert(lex_diags.len <= 1_000_000);
    assert(diags.items.len <= 1_000_000);
    for (lex_diags) |ld| {
        try diags.append(a, .{
            .span = ld.span,
            .severity = 1,
            .code = ld.code,
            .message = ld.message,
        });
    }
}

pub fn check_extends_modules(a: std.mem.Allocator, out: *DocAnalysis) !void {
    assert(out.extends.items.len <= out.tokens.items.len);
    assert(bundled.names.len == 52);
    for (out.extends.items) |ext| {
        if (lsp_catalog.module_exists(ext.name)) continue;
        var is_sibling = false;
        for (out.sibling_modules.items) |sm| {
            if (std.mem.eql(u8, sm, ext.name)) is_sibling = true;
        }
        if (is_sibling) continue;
        const suggestion = closest_known_module(ext.name);
        const msg = if (suggestion) |s|
            try std.fmt.allocPrint(
                a,
                "Unknown module '{s}' (did you mean '{s}'?)",
                .{ ext.name, s },
            )
        else
            try std.fmt.allocPrint(a, "Unknown module '{s}'", .{ext.name});
        try out.diags.append(a, .{
            .span = ext.span,
            .severity = 1,
            .code = "unknown-module",
            .message = msg,
            .fix_kind = if (suggestion != null) .replace_ident else .none,
            .fix_span = ext.span,
            .fix_data = suggestion orelse "",
        });
    }
}

fn closest_known_module(name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    assert(stdlib.std_modules.len == 10);
    var best: ?[]const u8 = null;
    var best_d: u8 = 3;
    for (stdlib.std_modules) |m| {
        const d = lsp_text.edit_distance_capped(name, m);
        if (d < best_d) {
            best_d = d;
            best = m;
        }
    }
    for (bundled.names) |m| {
        const d = lsp_text.edit_distance_capped(name, m);
        if (d < best_d) {
            best_d = d;
            best = m;
        }
    }
    return best;
}

// ---- .cfg analysis ----

pub fn analyze_cfg(source: []const u8, out: *DocAnalysis) !void {
    assert(source.len <= lsp_text.max_doc_bytes);
    out.reset_all();
    out.is_cfg = true;
    const a = out.arena.allocator();
    try out.line_index.build(a, source);
    var lex_diags: std.ArrayList(lsp_lex.LexDiag) = .empty;
    try lsp_lex.lex_cfg(a, source, &out.tokens, &lex_diags);
    try append_lex_diags(a, lex_diags.items, &out.diags);
    try scan_cfg_refs(a, source, out);
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(a);
    var spec: ast.CfgSpec = undefined;
    cfg_parser.parse(a, &pool, source, &spec) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (out.diags.items.len == 0) {
            const end_off: u32 = @intCast(source.len);
            const msg = try std.fmt.allocPrint(a, "Config syntax error: {s}", .{@errorName(err)});
            try out.diags.append(a, .{
                .span = .{ .start = if (end_off > 0) end_off - 1 else 0, .end = end_off },
                .severity = 1,
                .code = "cfg-syntax-error",
                .message = msg,
            });
        }
    };
    assert(out.is_cfg);
}

fn cfg_section_of(word: []const u8) ?CfgSection {
    assert(word.len > 0);
    assert(word.len <= lsp_text.max_doc_bytes);
    if (std.mem.eql(u8, word, "CONSTANT") or std.mem.eql(u8, word, "CONSTANTS")) return .constants;
    if (std.mem.eql(u8, word, "INVARIANT") or std.mem.eql(u8, word, "INVARIANTS")) {
        return .invariants;
    }
    if (std.mem.eql(u8, word, "PROPERTY") or std.mem.eql(u8, word, "PROPERTIES")) {
        return .properties;
    }
    if (std.mem.eql(u8, word, "CONSTRAINT") or std.mem.eql(u8, word, "CONSTRAINTS")) {
        return .constraints;
    }
    if (std.mem.eql(u8, word, "ACTION_CONSTRAINT") or
        std.mem.eql(u8, word, "ACTION_CONSTRAINTS")) return .action_constraints;
    if (std.mem.eql(u8, word, "SPECIFICATION")) return .specification;
    if (std.mem.eql(u8, word, "INIT")) return .init;
    if (std.mem.eql(u8, word, "NEXT")) return .next;
    if (std.mem.eql(u8, word, "SYMMETRY")) return .symmetry;
    if (std.mem.eql(u8, word, "VIEW")) return .view;
    if (std.mem.eql(u8, word, "ALIAS")) return .alias;
    if (std.mem.eql(u8, word, "POSTCONDITION") or std.mem.eql(u8, word, "POSTCONDITIONS")) {
        return .postcondition;
    }
    if (std.mem.eql(u8, word, "CHECK_DEADLOCK")) return .check_deadlock;
    if (std.mem.eql(u8, word, "_POSSIBLE") or std.mem.eql(u8, word, "_RL_REWARD")) return .other;
    return null;
}

fn scan_cfg_refs(a: std.mem.Allocator, source: []const u8, out: *DocAnalysis) !void {
    const toks = out.tokens.items;
    assert(toks.len >= 1);
    assert(toks[toks.len - 1].kind == .eof);
    var cur: usize = 0;
    var active: ?CfgSection = null;
    while (cur < toks.len and toks[cur].kind != .eof) {
        if (toks[cur].kind == .comment) {
            cur += 1;
            continue;
        }
        if (toks[cur].kind == .cfg_kw) {
            const word = toks[cur].slice(source);
            active = cfg_section_of(word);
            try out.symbols.append(a, .{
                .kind = .cfg_section,
                .name = try a.dupe(u8, word),
                .name_span = .{ .start = toks[cur].start, .end = toks[cur].end },
                .full_span = .{ .start = toks[cur].start, .end = toks[cur].end },
            });
            cur += 1;
            continue;
        }
        const sec = active orelse {
            cur += 1;
            continue;
        };
        if (sec == .constants) {
            cur = try scan_cfg_constant_entry(a, source, toks, cur, out);
        } else if (sec == .check_deadlock) {
            cur += 1;
        } else if (toks[cur].kind == .ident or toks[cur].kind == .keyword) {
            try out.cfg_refs.append(a, .{
                .section = sec,
                .name = try a.dupe(u8, toks[cur].slice(source)),
                .span = .{ .start = toks[cur].start, .end = toks[cur].end },
            });
            cur += 1;
        } else {
            cur += 1;
        }
    }
}

fn scan_cfg_constant_entry(
    a: std.mem.Allocator,
    source: []const u8,
    toks: []const lsp_lex.Tok,
    idx: usize,
    out: *DocAnalysis,
) !usize {
    assert(idx < toks.len);
    assert(toks.len >= 1);
    if (toks[idx].kind != .ident) return idx + 1;
    const name_tok = toks[idx];
    const op_i = next_code_idx(toks, idx + 1);
    const is_ov = toks[op_i].is_text(source, "<-");
    if (!is_ov and !toks[op_i].is_text(source, "=")) return idx + 1;
    var val_i = next_code_idx(toks, op_i + 1);
    if (toks[val_i].is_text(source, "[")) {
        val_i = next_code_idx(toks, skip_balanced_delim(source, toks, val_i, "[", "]"));
    }
    const val_start = toks[val_i].start;
    var end_i = val_i;
    var ov_name: []const u8 = "";
    var ov_span: ByteSpan = .{};
    if (is_ov and (toks[val_i].kind == .ident or toks[val_i].kind == .keyword)) {
        ov_name = try a.dupe(u8, toks[val_i].slice(source));
        ov_span = .{ .start = toks[val_i].start, .end = toks[val_i].end };
        end_i = val_i + 1;
    } else if (toks[val_i].is_text(source, "{")) {
        end_i = skip_balanced_delim(source, toks, val_i, "{", "}");
    } else if (toks[val_i].kind != .eof) {
        end_i = val_i + 1;
    }
    const val_end = if (end_i > val_i) toks[end_i - 1].end else val_start;
    try out.cfg_refs.append(a, .{
        .section = .constants,
        .name = try a.dupe(u8, name_tok.slice(source)),
        .span = .{ .start = name_tok.start, .end = name_tok.end },
        .value_text = try a.dupe(u8, source[val_start..val_end]),
        .is_override = is_ov,
        .override_name = ov_name,
        .override_span = ov_span,
    });
    return end_i;
}

// ---- Coupled .tla <-> .cfg workspace checks ----

pub fn couple_workspace(
    tla: *DocAnalysis,
    cfg: *DocAnalysis,
    catalog: *lsp_catalog.ModuleCatalog,
) !void {
    assert(!tla.is_cfg);
    assert(cfg.is_cfg);
    tla.reset_coupling();
    cfg.reset_coupling();
    const ta = tla.coupling_arena.allocator();
    const ca = cfg.coupling_arena.allocator();

    try check_cfg_references(ca, ta, tla, cfg, catalog);
    try check_unassigned_constants(ta, tla, cfg);
}

fn check_cfg_references(
    ca: std.mem.Allocator,
    ta: std.mem.Allocator,
    tla: *DocAnalysis,
    cfg: *DocAnalysis,
    catalog: *lsp_catalog.ModuleCatalog,
) !void {
    assert(!tla.is_cfg);
    assert(cfg.is_cfg);
    for (cfg.cfg_refs.items) |ref| {
        if (ref.section == .constants) {
            try check_cfg_const_ref(ca, ta, tla, cfg, ref, catalog);
            continue;
        }
        try check_cfg_op_ref(ca, tla, cfg, ref.name, ref.span, ref.section, catalog);
    }
}

fn check_cfg_const_ref(
    ca: std.mem.Allocator,
    ta: std.mem.Allocator,
    tla: *DocAnalysis,
    cfg: *DocAnalysis,
    ref: CfgRef,
    catalog: *lsp_catalog.ModuleCatalog,
) !void {
    assert(ref.section == .constants);
    assert(ref.name.len > 0);
    const has_const = tla.find_symbol(ref.name, .constant) != null;
    const has_op = tla.find_symbol(ref.name, .operator) != null;
    if (has_const) {
        const k = try ta.dupe(u8, ref.name);
        const v = try ta.dupe(u8, ref.value_text);
        try tla.const_cfg_values.put(ta, k, v);
    } else if (!(ref.is_override and has_op)) {
        const sug = closest_symbol(tla, ref.name, .constant);
        const msg = if (sug) |s|
            try std.fmt.allocPrint(
                ca,
                "Constant '{s}' is not declared in module (did you mean '{s}'?)",
                .{ ref.name, s },
            )
        else
            try std.fmt.allocPrint(ca, "Constant '{s}' is not declared in module", .{ref.name});
        try cfg.coupling_diags.append(ca, .{
            .span = ref.span,
            .severity = 2,
            .code = "cfg-undeclared-constant",
            .message = msg,
            .fix_kind = if (sug != null) .replace_ident else .declare_constant,
            .fix_span = ref.span,
            .fix_data = sug orelse try ca.dupe(u8, ref.name),
        });
    }
    if (ref.is_override and ref.override_name.len > 0) {
        try check_cfg_op_ref(
            ca,
            tla,
            cfg,
            ref.override_name,
            ref.override_span,
            .constants,
            catalog,
        );
    }
}

fn check_cfg_op_ref(
    ca: std.mem.Allocator,
    tla: *const DocAnalysis,
    cfg: *DocAnalysis,
    name: []const u8,
    span: ByteSpan,
    section: CfgSection,
    catalog: *lsp_catalog.ModuleCatalog,
) !void {
    assert(name.len > 0);
    assert(span.start <= span.end);
    if (std.mem.indexOfScalar(u8, name, '!') != null) return;
    if (tla.find_symbol(name, .operator)) |sym| {
        const need_zero = section == .init or section == .next or section == .specification or
            section == .invariants or section == .properties or section == .view or
            section == .alias;
        if (need_zero and sym.arity > 0) {
            const msg = try std.fmt.allocPrint(
                ca,
                "Operator '{s}' takes {d} argument(s) and cannot be used here without arguments",
                .{ name, sym.arity },
            );
            try cfg.coupling_diags.append(ca, .{
                .span = span,
                .severity = 1,
                .code = "arity-mismatch",
                .message = msg,
            });
        }
        return;
    }
    if (tla.has_pcal_name(name)) return;
    if (tla.find_symbol(name, .assumption) != null) return;
    if (tla.find_symbol(name, .constant) != null) return;
    var exts: [32][]const u8 = undefined;
    const ext_n = @min(tla.extends.items.len, exts.len);
    for (0..ext_n) |k| exts[k] = tla.extends.items[k].name;
    if (try catalog.lookup_in_extends(exts[0..ext_n], name) != null) return;

    const sug = closest_symbol(tla, name, .operator);
    const msg = if (sug) |s|
        try std.fmt.allocPrint(
            ca,
            "Undefined operator '{s}' in config (did you mean '{s}'?)",
            .{ name, s },
        )
    else
        try std.fmt.allocPrint(ca, "Undefined operator '{s}' referenced in config", .{name});
    try cfg.coupling_diags.append(ca, .{
        .span = span,
        .severity = 1,
        .code = "cfg-undefined-ref",
        .message = msg,
        .fix_kind = if (sug != null) .replace_ident else .define_op,
        .fix_span = span,
        .fix_data = sug orelse try ca.dupe(u8, name),
    });
}

fn check_unassigned_constants(
    ta: std.mem.Allocator,
    tla: *DocAnalysis,
    cfg: *const DocAnalysis,
) !void {
    assert(!tla.is_cfg);
    assert(cfg.is_cfg);
    for (tla.symbols.items) |sym| {
        if (sym.kind != .constant) continue;
        var assigned = false;
        for (cfg.cfg_refs.items) |ref| {
            if (ref.section == .constants and std.mem.eql(u8, ref.name, sym.name)) {
                assigned = true;
                break;
            }
        }
        if (assigned) continue;
        const msg = try std.fmt.allocPrint(
            ta,
            "CONSTANT '{s}' is not assigned in the configuration file",
            .{sym.name},
        );
        try tla.coupling_diags.append(ta, .{
            .span = sym.name_span,
            .severity = 1,
            .code = "unassigned-constant",
            .message = msg,
            .fix_kind = .assign_constant,
            .fix_span = sym.name_span,
            .fix_data = try ta.dupe(u8, sym.name),
        });
    }
}

fn closest_symbol(tla: *const DocAnalysis, name: []const u8, kind: SymKind) ?[]const u8 {
    assert(name.len > 0);
    assert(!tla.is_cfg);
    var best: ?[]const u8 = null;
    var best_d: u8 = 3;
    for (tla.symbols.items) |s| {
        if (s.kind != kind) continue;
        const d = lsp_text.edit_distance_capped(name, s.name);
        if (d < best_d) {
            best_d = d;
            best = s.name;
        }
    }
    return best;
}
