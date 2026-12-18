//! RFC-5 Unicode operator tables and automatic `.cfg` inference helpers for `unicode_norm.zig`.
const std = @import("std");
const assert = std.debug.assert;
const lsp_an = @import("lsp_analyze.zig");
const lsp_cat = @import("lsp_catalog.zig");
const lsp_lex = @import("lsp_lex.zig");

pub const max_source_bytes: usize = 16 * 1024 * 1024;

pub const InferredCfg = struct {
    cfg_text: []u8,
    has_spec: bool = false,
    has_init_next: bool = false,
    ready: bool = false,
    no_properties_inferred: bool = false,
    invariants: std.ArrayList([]u8) = .empty,
    properties: std.ArrayList([]u8) = .empty,
    unassigned_constants: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *InferredCfg, gpa: std.mem.Allocator) void {
        assert(self.cfg_text.len <= max_source_bytes);
        assert(self.invariants.items.len <= 1024);
        gpa.free(self.cfg_text);
        free_str_list(gpa, &self.invariants);
        free_str_list(gpa, &self.properties);
        free_str_list(gpa, &self.unassigned_constants);
        self.* = undefined;
    }
};

fn free_str_list(gpa: std.mem.Allocator, list: *std.ArrayList([]u8)) void {
    assert(list.items.len <= 100_000);
    var freed: usize = 0;
    for (list.items) |s| {
        gpa.free(s);
        freed += 1;
    }
    assert(freed == list.items.len);
    list.deinit(gpa);
}

pub const UnicodeMapping = struct {
    ascii: []const u8,
    pad_left: bool = false,
    pad_right: bool = false,
    is_def_eq: bool = false,
    is_junct: bool = false,
};

pub fn map_unicode(cp: u21) ?UnicodeMapping {
    assert(cp >= 0x80);
    assert(cp <= 0x10FFFF);
    return switch (cp) {
        0x00A0 => .{ .ascii = " " }, // NBSP
        0x00AC => .{ .ascii = "~" }, // ¬
        0x00D7 => .{ .ascii = "\\X", .pad_left = true, .pad_right = true }, // ×
        0x00F7 => .{ .ascii = "\\div", .pad_left = true, .pad_right = true }, // ÷
        0x2019 => .{ .ascii = "'" }, // ’ smart prime
        0x201C, 0x201D => .{ .ascii = "\"" }, // “ ” smart quotes
        0x2025 => .{ .ascii = ".." }, // ‥
        0x2026 => .{ .ascii = "..." }, // …
        0x2032 => .{ .ascii = "'" }, // ′
        0x2033 => .{ .ascii = "''" }, // ″
        0x2115 => .{ .ascii = "Nat", .pad_left = true, .pad_right = true }, // ℕ
        0x211D => .{ .ascii = "Real", .pad_left = true, .pad_right = true }, // ℝ
        0x2124 => .{ .ascii = "Int", .pad_left = true, .pad_right = true }, // ℤ
        0x2190 => .{ .ascii = "<-" }, // ←
        0x2192 => .{ .ascii = "->" }, // →
        0x219D => .{ .ascii = "~>" }, // ↝
        0x21A6 => .{ .ascii = "|->" }, // ↦
        0x21D2 => .{ .ascii = "=>" }, // ⇒
        0x21D4 => .{ .ascii = "<=>" }, // ⇔
        else => map_unicode_math(cp),
    };
}

fn map_unicode_math(cp: u21) ?UnicodeMapping {
    assert(cp >= 0x80);
    assert(cp <= 0x10FFFF);
    return switch (cp) {
        0x2200 => .{ .ascii = "\\A", .pad_left = true, .pad_right = true }, // ∀
        0x2203 => .{ .ascii = "\\E", .pad_left = true, .pad_right = true }, // ∃
        0x2205 => .{ .ascii = "{}" }, // ∅
        0x2208 => .{ .ascii = "\\in", .pad_left = true, .pad_right = true }, // ∈
        0x2209 => .{ .ascii = "\\notin", .pad_left = true, .pad_right = true }, // ∉
        0x2212 => .{ .ascii = "-" }, // −
        0x2216 => .{ .ascii = "\\", .pad_left = true, .pad_right = true }, // ∖
        0x2218 => .{ .ascii = "\\o", .pad_left = true, .pad_right = true }, // ∘
        0x221D => .{ .ascii = "\\propto", .pad_left = true, .pad_right = true }, // ∝
        0x2227 => .{ .ascii = "/\\", .is_junct = true }, // ∧
        0x2228 => .{ .ascii = "\\/", .is_junct = true }, // ∨
        0x2229 => .{ .ascii = "\\cap", .pad_left = true, .pad_right = true }, // ∩
        0x222A => .{ .ascii = "\\cup", .pad_left = true, .pad_right = true }, // ∪
        0x223C => .{ .ascii = "\\sim", .pad_left = true, .pad_right = true }, // ∼
        0x2243 => .{ .ascii = "\\simeq", .pad_left = true, .pad_right = true }, // ≃
        0x2245 => .{ .ascii = "\\cong", .pad_left = true, .pad_right = true }, // ≅
        0x2248 => .{ .ascii = "\\approx", .pad_left = true, .pad_right = true }, // ≈
        0x224D => .{ .ascii = "\\asymp", .pad_left = true, .pad_right = true }, // ≍
        0x2250 => .{ .ascii = "\\doteq", .pad_left = true, .pad_right = true }, // ≐
        0x2254 => .{ .ascii = ":=" }, // ≔
        0x2259, 0x225C => .{ .ascii = "==", .is_def_eq = true }, // ≙, ≜
        0x2260 => .{ .ascii = "/=" }, // ≠
        0x2261 => .{ .ascii = "<=>" }, // ≡
        0x2264 => .{ .ascii = "<=" }, // ≤
        0x2265 => .{ .ascii = ">=" }, // ≥
        0x226A => .{ .ascii = "\\ll", .pad_left = true, .pad_right = true }, // ≪
        0x226B => .{ .ascii = "\\gg", .pad_left = true, .pad_right = true }, // ≫
        else => map_unicode_sets_and_temporal(cp),
    };
}

fn map_unicode_sets_and_temporal(cp: u21) ?UnicodeMapping {
    assert(cp >= 0x80);
    assert(cp <= 0x10FFFF);
    return switch (cp) {
        0x227A => .{ .ascii = "\\prec", .pad_left = true, .pad_right = true }, // ≺
        0x227B => .{ .ascii = "\\succ", .pad_left = true, .pad_right = true }, // ≻
        0x2282 => .{ .ascii = "\\subset", .pad_left = true, .pad_right = true }, // ⊂
        0x2283 => .{ .ascii = "\\supset", .pad_left = true, .pad_right = true }, // ⊃
        0x2286 => .{ .ascii = "\\subseteq", .pad_left = true, .pad_right = true }, // ⊆
        0x2287 => .{ .ascii = "\\supseteq", .pad_left = true, .pad_right = true }, // ⊇
        0x228E => .{ .ascii = "\\uplus", .pad_left = true, .pad_right = true }, // ⊎
        0x228F => .{ .ascii = "\\sqsubset", .pad_left = true, .pad_right = true }, // ⊏
        0x2290 => .{ .ascii = "\\sqsupset", .pad_left = true, .pad_right = true }, // ⊐
        0x2291 => .{ .ascii = "\\sqsubseteq", .pad_left = true, .pad_right = true }, // ⊑
        0x2292 => .{ .ascii = "\\sqsupseteq", .pad_left = true, .pad_right = true }, // ⊒
        0x2293 => .{ .ascii = "\\sqcap", .pad_left = true, .pad_right = true }, // ⊓
        0x2294 => .{ .ascii = "\\sqcup", .pad_left = true, .pad_right = true }, // ⊔
        0x2295 => .{ .ascii = "\\oplus", .pad_left = true, .pad_right = true }, // ⊕
        0x2296 => .{ .ascii = "\\ominus", .pad_left = true, .pad_right = true }, // ⊖
        0x2297 => .{ .ascii = "\\otimes", .pad_left = true, .pad_right = true }, // ⊗
        0x2298 => .{ .ascii = "\\oslash", .pad_left = true, .pad_right = true }, // ⊘
        0x2299 => .{ .ascii = "\\odot", .pad_left = true, .pad_right = true }, // ⊙
        0x22A2 => .{ .ascii = "|-" }, // ⊢
        0x22A3 => .{ .ascii = "-|" }, // ⊣
        0x22A4 => .{ .ascii = "TRUE", .pad_left = true, .pad_right = true }, // ⊤
        0x22A5 => .{ .ascii = "FALSE", .pad_left = true, .pad_right = true }, // ⊥
        0x22A8 => .{ .ascii = "|=" }, // ⊨
        0x22C5 => .{ .ascii = "\\cdot", .pad_left = true, .pad_right = true }, // ⋅
        0x22C6 => .{ .ascii = "\\star", .pad_left = true, .pad_right = true }, // ⋆
        0x25A1 => .{ .ascii = "[]" }, // □
        0x25C7 => .{ .ascii = "<>" }, // ◇
        0x25EF => .{ .ascii = "\\bigcirc", .pad_left = true, .pad_right = true }, // ◯
        0x27E8, 0x27EA => .{ .ascii = "<<" }, // ⟨, ⟪
        0x27E9, 0x27EB => .{ .ascii = ">>" }, // ⟩, ⟫
        0x2AAF => .{ .ascii = "\\preceq", .pad_left = true, .pad_right = true }, // ⪯
        0x2AB0 => .{ .ascii = "\\succeq", .pad_left = true, .pad_right = true }, // ⪰
        else => null,
    };
}

// ---- Automatic .cfg inference ----

const excluded_inv_names = std.StaticStringMap(void).initComptime(.{
    .{"Init"},
    .{"Next"},
    .{"Spec"},
    .{"Vars"},
    .{"vars"},
    .{"Liveness"},
    .{"Live"},
    .{"Termination"},
    .{"Fairness"},
});

const exact_inv_names = std.StaticStringMap(void).initComptime(.{
    .{"TypeOK"},
    .{"TypeInvariant"},
    .{"TypeInv"},
    .{"Inv"},
    .{"Invariant"},
    .{"Safety"},
    .{"SafetyInv"},
    .{"Safe"},
    .{"MutualExclusion"},
    .{"Mutex"},
    .{"Agreement"},
    .{"Consistency"},
});

const prop_names = std.StaticStringMap(void).initComptime(.{
    .{"Liveness"},
    .{"Live"},
    .{"Termination"},
});

const non_bool_call_names = std.StaticStringMap(void).initComptime(.{
    .{"Append"},
    .{"SubSeq"},
    .{"Head"},
    .{"Tail"},
    .{"Len"},
    .{"Cardinality"},
    .{"ToString"},
    .{"SelectSeq"},
});

fn is_candidate_inv_name(name: []const u8) bool {
    assert(name.len > 0);
    assert(name.len <= 256);
    if (excluded_inv_names.has(name) or is_candidate_prop_name(name)) return false;
    if (exact_inv_names.has(name)) return true;
    if (std.mem.endsWith(u8, name, "Inv") or std.mem.endsWith(u8, name, "Invariant")) return true;
    if (std.mem.startsWith(u8, name, "Invariant")) return true;
    if (std.mem.startsWith(u8, name, "Safety")) return true;
    if (std.mem.startsWith(u8, name, "Consistent")) return true;
    return has_camel_prefix(name, "Inv") or
        has_camel_prefix(name, "Safe") or
        has_camel_prefix(name, "Never") or
        has_camel_prefix(name, "No") or
        has_camel_prefix(name, "Always") or
        has_camel_prefix(name, "Valid");
}

fn has_camel_prefix(name: []const u8, prefix: []const u8) bool {
    assert(name.len > 0);
    assert(prefix.len > 0);
    if (name.len <= prefix.len or !std.mem.startsWith(u8, name, prefix)) return false;
    const ch = name[prefix.len];
    return std.ascii.isUpper(ch) or std.ascii.isDigit(ch) or ch == '_';
}

fn is_candidate_prop_name(name: []const u8) bool {
    assert(name.len > 0);
    assert(name.len <= 256);
    return prop_names.has(name) or
        std.mem.startsWith(u8, name, "Eventually") or
        std.mem.startsWith(u8, name, "Prop");
}

const BodyLevel = enum(u8) { state, action, temporal };

const TokRange = struct { start: usize = 0, end: usize = 0 };

fn find_body_tok_range(
    source: []const u8,
    an: *const lsp_an.DocAnalysis,
    sym: lsp_an.Symbol,
) TokRange {
    assert(sym.full_span.start <= sym.full_span.end);
    assert(sym.full_span.end <= source.len);
    const toks = an.tokens.items;
    var saw_eq = false;
    var first: usize = toks.len;
    var last: usize = toks.len;
    for (toks, 0..) |tok, i| {
        if (tok.start < sym.name_span.end) continue;
        if (tok.start >= sym.full_span.end) break;
        if (tok.kind == .comment or tok.kind == .eof) continue;
        if (!saw_eq) {
            if (tok.kind != .string and std.mem.eql(u8, tok.slice(source), "==")) {
                saw_eq = true;
            }
            continue;
        }
        if (first == toks.len) first = i;
        last = i + 1;
    }
    if (!saw_eq or first >= last) return .{};
    return .{ .start = first, .end = last };
}

fn classify_direct_level(source: []const u8, toks: []const lsp_lex.Tok, r: TokRange) BodyLevel {
    assert(r.start <= r.end);
    assert(r.end <= toks.len);
    var level: BodyLevel = .state;
    for (toks[r.start..r.end]) |tok| {
        if (tok.kind == .comment or tok.kind == .string) continue;
        const txt = tok.slice(source);
        if (std.mem.eql(u8, txt, "[]") or std.mem.eql(u8, txt, "<>") or
            std.mem.eql(u8, txt, "~>") or std.mem.startsWith(u8, txt, "WF_") or
            std.mem.startsWith(u8, txt, "SF_"))
        {
            return .temporal;
        }
        if (std.mem.eql(u8, txt, "'") or std.mem.eql(u8, txt, "UNCHANGED")) {
            level = .action;
        }
    }
    return level;
}

fn compute_op_levels(
    gpa: std.mem.Allocator,
    source: []const u8,
    an: *const lsp_an.DocAnalysis,
    ranges: []TokRange,
    levels: []BodyLevel,
) !void {
    assert(ranges.len == an.symbols.items.len);
    assert(levels.len == an.symbols.items.len);
    var name_to_idx: std.StringHashMapUnmanaged(usize) = .empty;
    defer name_to_idx.deinit(gpa);
    for (an.symbols.items, 0..) |sym, i| {
        if (sym.kind != .operator) continue;
        ranges[i] = find_body_tok_range(source, an, sym);
        levels[i] = classify_direct_level(source, an.tokens.items, ranges[i]);
        try name_to_idx.put(gpa, sym.name, i);
    }
    var pass: u32 = 0;
    while (pass < 8) : (pass += 1) {
        if (!propagate_op_levels(source, an, ranges, levels, &name_to_idx)) break;
    }
}

fn propagate_op_levels(
    source: []const u8,
    an: *const lsp_an.DocAnalysis,
    ranges: []const TokRange,
    levels: []BodyLevel,
    name_to_idx: *const std.StringHashMapUnmanaged(usize),
) bool {
    assert(ranges.len == levels.len);
    assert(an.symbols.items.len == levels.len);
    var changed = false;
    for (an.symbols.items, 0..) |sym, i| {
        if (sym.kind != .operator or levels[i] == .temporal) continue;
        const r = ranges[i];
        var prev_enabled = false;
        for (an.tokens.items[r.start..r.end]) |tok| {
            if (tok.kind == .comment) continue;
            if (tok.kind == .ident) {
                if (name_to_idx.get(tok.slice(source))) |ref_i| {
                    const ref_lvl = levels[ref_i];
                    if (ref_lvl == .temporal) {
                        levels[i] = .temporal;
                        changed = true;
                        break;
                    } else if (ref_lvl == .action and !prev_enabled and levels[i] == .state) {
                        levels[i] = .action;
                        changed = true;
                    }
                }
            }
            prev_enabled = tok.kind == .keyword and std.mem.eql(u8, tok.slice(source), "ENABLED");
        }
    }
    return changed;
}

fn is_enclosed_aggregate(source: []const u8, toks: []const lsp_lex.Tok, r: TokRange) bool {
    assert(r.start <= r.end);
    assert(r.end <= toks.len);
    if (r.start >= r.end) return false;
    const first = toks[r.start];
    if (first.kind == .comment or first.kind == .string) return false;
    const open = first.slice(source);
    const close: []const u8 = if (std.mem.eql(u8, open, "{"))
        "}"
    else if (std.mem.eql(u8, open, "<<"))
        ">>"
    else if (std.mem.eql(u8, open, "["))
        "]"
    else
        return false;
    var depth: u32 = 0;
    var last_code: usize = r.start;
    for (toks[r.start..r.end], r.start..) |t, idx| {
        if (t.kind != .comment) last_code = idx;
    }
    for (toks[r.start..r.end], r.start..) |t, idx| {
        if (t.kind == .comment or t.kind == .string) continue;
        const txt = t.slice(source);
        if (std.mem.eql(u8, txt, open)) {
            depth += 1;
        } else if (std.mem.eql(u8, txt, close) and depth > 0) {
            depth -= 1;
            if (depth == 0) return idx == last_code;
        }
    }
    return false;
}

fn is_boolean_token(kind: lsp_lex.TokKind, txt: []const u8) bool {
    assert(txt.len > 0);
    assert(@backingInt(kind) <= @backingInt(lsp_lex.TokKind.eof));
    if (kind == .comment or kind == .string) return false;
    return std.mem.eql(u8, txt, "/\\") or std.mem.eql(u8, txt, "\\/") or
        std.mem.eql(u8, txt, "=>") or std.mem.eql(u8, txt, "<=>") or
        std.mem.eql(u8, txt, "~") or std.mem.eql(u8, txt, "\\A") or
        std.mem.eql(u8, txt, "\\E") or std.mem.eql(u8, txt, "TRUE") or
        std.mem.eql(u8, txt, "FALSE") or std.mem.eql(u8, txt, "ENABLED") or
        std.mem.eql(u8, txt, "IF") or std.mem.eql(u8, txt, "CASE") or
        std.mem.eql(u8, txt, "=") or std.mem.eql(u8, txt, "/=") or
        std.mem.eql(u8, txt, "#") or std.mem.eql(u8, txt, "<") or
        std.mem.eql(u8, txt, "<=") or std.mem.eql(u8, txt, "=<") or
        std.mem.eql(u8, txt, ">") or std.mem.eql(u8, txt, ">=") or
        std.mem.eql(u8, txt, "\\in") or std.mem.eql(u8, txt, "\\notin") or
        std.mem.eql(u8, txt, "\\subseteq");
}

fn is_likely_boolean_body(source: []const u8, toks: []const lsp_lex.Tok, r: TokRange) bool {
    assert(r.start <= r.end);
    assert(r.end <= toks.len);
    if (r.start >= r.end) return false;
    if (is_enclosed_aggregate(source, toks, r)) return false;
    var code_count: u32 = 0;
    var first_code: ?lsp_lex.Tok = null;
    var second_is_lparen = false;
    for (toks[r.start..r.end]) |t| {
        if (t.kind == .comment) continue;
        code_count += 1;
        if (first_code == null) {
            first_code = t;
        } else if (code_count == 2 and t.kind != .string) {
            second_is_lparen = std.mem.eql(u8, t.slice(source), "(");
        }
        if (is_boolean_token(t.kind, t.slice(source))) return true;
    }
    const fc = first_code orelse return false;
    if (code_count == 1) return fc.kind == .ident;
    return fc.kind == .ident and second_is_lparen and !non_bool_call_names.has(fc.slice(source));
}

/// Infers a runnable TLC `.cfg` from already Unicode-normalized TLA+ source.
pub fn infer_cfg_normalized(gpa: std.mem.Allocator, src: []const u8) !InferredCfg {
    assert(src.len <= max_source_bytes + 65536);

    var cat = lsp_cat.ModuleCatalog.init(gpa);
    defer cat.deinit();
    var an = lsp_an.DocAnalysis.init(gpa);
    defer an.deinit();
    try lsp_an.analyze_tla(src, &cat, &an);

    var res: InferredCfg = .{ .cfg_text = &.{}, .ready = false };
    errdefer {
        free_str_list(gpa, &res.invariants);
        free_str_list(gpa, &res.properties);
        free_str_list(gpa, &res.unassigned_constants);
    }

    var has_init = false;
    var has_next = false;
    try collect_cfg_candidates(gpa, src, &an, &res, &has_init, &has_next);
    res.has_init_next = !res.has_spec and has_init and has_next;
    const active_props = if (res.has_spec) res.properties.items.len else 0;
    res.no_properties_inferred = res.invariants.items.len == 0 and active_props == 0;
    res.ready = (res.has_spec or res.has_init_next) and
        res.unassigned_constants.items.len == 0 and
        !res.no_properties_inferred;
    res.cfg_text = try render_inferred_cfg(gpa, &res);
    assert(res.cfg_text.len > 0);
    return res;
}

fn collect_cfg_candidates(
    gpa: std.mem.Allocator,
    src: []const u8,
    an: *const lsp_an.DocAnalysis,
    res: *InferredCfg,
    has_init: *bool,
    has_next: *bool,
) !void {
    assert(an.symbols.items.len <= 1_000_000);
    assert(src.len <= max_source_bytes + 65536);
    const ranges = try gpa.alloc(TokRange, an.symbols.items.len);
    defer gpa.free(ranges);
    @memset(ranges, TokRange{});
    const levels = try gpa.alloc(BodyLevel, an.symbols.items.len);
    defer gpa.free(levels);
    @memset(levels, .state);
    try compute_op_levels(gpa, src, an, ranges, levels);
    for (an.symbols.items, 0..) |sym, i| {
        if (sym.is_local) continue;
        if (sym.kind == .constant) {
            try res.unassigned_constants.append(gpa, try gpa.dupe(u8, sym.name));
            continue;
        }
        if (sym.kind != .operator or sym.arity != 0) continue;
        if (std.mem.eql(u8, sym.name, "Spec")) {
            res.has_spec = true;
        } else if (std.mem.eql(u8, sym.name, "Init")) {
            has_init.* = true;
        } else if (std.mem.eql(u8, sym.name, "Next")) {
            has_next.* = true;
        } else if (levels[i] == .state and is_candidate_inv_name(sym.name) and
            is_likely_boolean_body(src, an.tokens.items, ranges[i]))
        {
            try res.invariants.append(gpa, try gpa.dupe(u8, sym.name));
        } else if (levels[i] == .temporal and
            (is_candidate_prop_name(sym.name) or std.mem.startsWith(u8, sym.name, "Always")))
        {
            try res.properties.append(gpa, try gpa.dupe(u8, sym.name));
        }
    }
}

fn render_inferred_cfg(gpa: std.mem.Allocator, res: *const InferredCfg) ![]u8 {
    assert(res.invariants.items.len <= 1024);
    assert(res.properties.items.len <= 1024);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.appendSlice(gpa, "\\* Auto-inferred by ttla --auto-cfg\n");
    assert(!res.ready or !res.no_properties_inferred);
    if (res.no_properties_inferred) {
        try buf.appendSlice(
            gpa,
            "\\* WARNING: 0 invariants and 0 temporal properties inferred; " ++
                "add INVARIANT or PROPERTY\n",
        );
    }
    for (res.unassigned_constants.items) |c| {
        try buf.print(gpa, "\\* TODO: assign CONSTANT {s} = ...\n", .{c});
    }
    if (res.has_spec) {
        try buf.appendSlice(gpa, "SPECIFICATION Spec\n");
    } else if (res.has_init_next) {
        try buf.appendSlice(gpa, "INIT Init\nNEXT Next\n");
    }
    for (res.invariants.items) |inv| {
        try buf.print(gpa, "INVARIANT {s}\n", .{inv});
    }
    if (res.has_spec) {
        for (res.properties.items) |prop| {
            try buf.print(gpa, "PROPERTY {s}\n", .{prop});
        }
    }
    return buf.toOwnedSlice(gpa);
}
