//! Pure-Zig TLA+ RFC-5 Unicode operator normalizer, LLM failure-class detector/auto-fixer
//! (arXiv:2606.05792 & TLA+-Bench), and automatic `.cfg` inference when `.cfg` is absent.
const std = @import("std");
const assert = std.debug.assert;
const error_codes = @import("error_codes.zig");
const lsp_an = @import("lsp_analyze.zig");
const lsp_cat = @import("lsp_catalog.zig");
const lsp_lex = @import("lsp_lex.zig");
const lsp_text = @import("lsp_text.zig");

pub const max_source_bytes: usize = 16 * 1024 * 1024;
const max_diags: usize = 256;
const max_comment_depth: u32 = 1024;

pub const FixOptions = struct {
    module_name_hint: []const u8 = "Spec",
    unicode_only: bool = false,
    auto_fix: bool = true,
};

pub const FixDiag = struct {
    code: []const u8,
    line: u32,
    column: u32,
    auto_fixed: bool,
    message: []u8,
    suggestion: []const u8,
};

pub const FixResult = struct {
    output: []u8,
    changed: bool = false,
    unicode_replacements: u32 = 0,
    cross_lang_fixes: u32 = 0,
    framing_fixes: u32 = 0,
    diagnostics: std.ArrayList(FixDiag) = .empty,

    pub fn deinit(self: *FixResult, gpa: std.mem.Allocator) void {
        assert(self.output.len <= max_source_bytes + 65536);
        assert(self.diagnostics.items.len <= max_diags);
        gpa.free(self.output);
        for (self.diagnostics.items) |d| gpa.free(d.message);
        self.diagnostics.deinit(gpa);
        self.* = undefined;
    }
};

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

const UnicodeMapping = struct {
    ascii: []const u8,
    pad_left: bool = false,
    pad_right: bool = false,
    is_def_eq: bool = false,
    is_junct: bool = false,
};

fn map_unicode(cp: u21) ?UnicodeMapping {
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

fn is_word_byte(b: u8) bool {
    return std.ascii.isAlphanumeric(b) or b == '_';
}

/// Convenience wrapper: normalizes RFC-5 Unicode TLA+ operators in memory only.
pub fn normalize_unicode(gpa: std.mem.Allocator, source: []const u8) !FixResult {
    assert(source.len <= max_source_bytes);
    const res = try analyze_and_fix(gpa, source, .{ .unicode_only = true, .auto_fix = true });
    assert(res.output.len <= max_source_bytes + 65536);
    return res;
}

/// Runs Unicode normalization + LLM failure-class detection and optional auto-fixing.
pub fn analyze_and_fix(
    gpa: std.mem.Allocator,
    source: []const u8,
    opts: FixOptions,
) !FixResult {
    assert(source.len <= max_source_bytes);
    assert(opts.module_name_hint.len > 0);
    var diags: std.ArrayList(FixDiag) = .empty;
    errdefer {
        for (diags.items) |d| gpa.free(d.message);
        diags.deinit(gpa);
    }

    var unicode_count: u32 = 0;
    var cross_count: u32 = 0;
    var framing_count: u32 = 0;

    // Step 1: Strip accidental Markdown code fences and repair duplicate/missing headers.
    const framed = if (!opts.unicode_only)
        try repair_module_framing(gpa, source, opts, &framing_count, &diags)
    else
        try gpa.dupe(u8, source);
    defer gpa.free(framed);

    // Step 2: Scan outside comments and strings to normalize Unicode & detect/fix cross-lang ops.
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, framed.len + 64);

    var sc: PassScanner = .{
        .gpa = gpa,
        .src = framed,
        .opts = opts,
        .out = &out,
        .diags = &diags,
        .unicode_count = &unicode_count,
        .cross_count = &cross_count,
        .has_amp_amp_def = has_operator_def(framed, "&&"),
        .has_pipe_pipe_def = has_operator_def(framed, "||"),
    };
    try sc.run();

    const final_bytes = try out.toOwnedSlice(gpa);
    const changed = !std.mem.eql(u8, source, final_bytes);
    return .{
        .output = final_bytes,
        .changed = changed,
        .unicode_replacements = unicode_count,
        .cross_lang_fixes = cross_count,
        .framing_fixes = framing_count,
        .diagnostics = diags,
    };
}

fn push_diag(
    gpa: std.mem.Allocator,
    diags: *std.ArrayList(FixDiag),
    code: []const u8,
    line: u32,
    column: u32,
    auto_fixed: bool,
    suggestion: []const u8,
    comptime fmt: []const u8,
    args: anytype,
) !void {
    assert(code.len == 5);
    assert(line >= 1);
    if (diags.items.len >= max_diags) return;
    const msg = try std.fmt.allocPrint(gpa, fmt, args);
    errdefer gpa.free(msg);
    try diags.append(gpa, .{
        .code = code,
        .line = line,
        .column = column,
        .auto_fixed = auto_fixed,
        .message = msg,
        .suggestion = suggestion,
    });
}

fn is_module_header_line(trimmed: []const u8) bool {
    assert(trimmed.len <= max_source_bytes);
    if (!std.mem.startsWith(u8, trimmed, "----")) return false;
    var i: usize = 4;
    while (i < trimmed.len and trimmed[i] == '-') : (i += 1) {}
    const rest = std.mem.trimStart(u8, trimmed[i..], " \t");
    if (!std.mem.startsWith(u8, rest, "MODULE")) return false;
    assert(rest.len >= 6);
    return rest.len == 6 or !is_word_byte(rest[6]);
}

fn is_module_footer_line(trimmed: []const u8) bool {
    assert(trimmed.len <= max_source_bytes);
    if (trimmed.len < 4) return false;
    for (trimmed) |c| {
        if (c != '=') return false;
    }
    assert(trimmed[0] == '=');
    return true;
}

fn has_tla_body_cue(trimmed: []const u8) bool {
    assert(trimmed.len <= max_source_bytes);
    if (trimmed.len == 0) return false;
    return std.mem.startsWith(u8, trimmed, "EXTENDS ") or
        std.mem.startsWith(u8, trimmed, "VARIABLES ") or
        std.mem.startsWith(u8, trimmed, "VARIABLE ") or
        std.mem.startsWith(u8, trimmed, "CONSTANTS ") or
        std.mem.startsWith(u8, trimmed, "CONSTANT ") or
        std.mem.indexOf(u8, trimmed, "==") != null or
        std.mem.indexOf(u8, trimmed, "≜") != null;
}

const FramingScan = struct {
    saw_header: bool = false,
    unclosed_header: bool = false,
    saw_tla_cue: bool = false,
    has_leading_fence: bool = false,
    last_line_no: u32 = 1,
};

fn repair_module_framing(
    gpa: std.mem.Allocator,
    source: []const u8,
    opts: FixOptions,
    framing_count: *u32,
    diags: *std.ArrayList(FixDiag),
) ![]u8 {
    assert(source.len <= max_source_bytes);
    assert(opts.module_name_hint.len > 0);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var scan: FramingScan = .{};
    var it = std.mem.splitScalar(u8, source, '\n');
    var line_no: u32 = 0;
    while (it.next()) |raw_line| {
        line_no += 1;
        scan.last_line_no = line_no;
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        const trimmed = std.mem.trim(u8, line, " \t");
        const skip = try handle_framing_line(
            gpa,
            raw_line,
            trimmed,
            line_no,
            opts,
            &scan,
            framing_count,
            diags,
        );
        if (skip) continue;
        if (out.items.len > 0) try out.append(gpa, '\n');
        try out.appendSlice(gpa, raw_line);
    }
    return finalize_framing(gpa, source, &out, opts, scan, framing_count, diags);
}

fn handle_framing_line(
    gpa: std.mem.Allocator,
    raw_line: []const u8,
    trimmed: []const u8,
    line_no: u32,
    opts: FixOptions,
    scan: *FramingScan,
    framing_count: *u32,
    diags: *std.ArrayList(FixDiag),
) !bool {
    assert(line_no >= 1);
    assert(raw_line.len <= max_source_bytes);
    if (std.mem.startsWith(u8, trimmed, "```")) {
        scan.has_leading_fence = true;
        framing_count.* += 1;
        try push_diag(
            gpa,
            diags,
            "E1005",
            line_no,
            1,
            opts.auto_fix,
            "Remove Markdown code fence around TLA+ module",
            "Markdown code fence `{s}` inside `.tla` source",
            .{trimmed},
        );
        return opts.auto_fix;
    }
    if (is_module_header_line(trimmed)) {
        if (scan.unclosed_header) {
            framing_count.* += 1;
            try push_diag(
                gpa,
                diags,
                "E1006",
                line_no,
                1,
                opts.auto_fix,
                "Remove duplicate `---- MODULE` header",
                "Duplicate `---- MODULE` header without closing `====`",
                .{},
            );
            return opts.auto_fix;
        }
        scan.saw_header = true;
        scan.unclosed_header = true;
        return false;
    }
    if (is_module_footer_line(trimmed)) {
        scan.unclosed_header = false;
    } else if (!scan.saw_header and has_tla_body_cue(trimmed)) {
        scan.saw_tla_cue = true;
    }
    return false;
}

fn finalize_framing(
    gpa: std.mem.Allocator,
    source: []const u8,
    out: *std.ArrayList(u8),
    opts: FixOptions,
    scan: FramingScan,
    framing_count: *u32,
    diags: *std.ArrayList(FixDiag),
) ![]u8 {
    assert(scan.last_line_no >= 1);
    assert(opts.module_name_hint.len > 0);
    if (!scan.saw_header and scan.saw_tla_cue) {
        framing_count.* += 1;
        try push_diag(
            gpa,
            diags,
            "E1005",
            1,
            1,
            opts.auto_fix,
            "Add `---- MODULE <Name> ----` header",
            "Missing `---- MODULE {s} ----` header",
            .{opts.module_name_hint},
        );
        if (opts.auto_fix) {
            const hdr = try std.fmt.allocPrint(gpa, "---- MODULE {s} ----\n", .{
                opts.module_name_hint,
            });
            defer gpa.free(hdr);
            try out.insertSlice(gpa, 0, hdr);
        }
    }
    const needs_footer = scan.unclosed_header or (!scan.saw_header and scan.saw_tla_cue);
    if (needs_footer) {
        framing_count.* += 1;
        try push_diag(
            gpa,
            diags,
            "E1005",
            scan.last_line_no,
            1,
            opts.auto_fix,
            "Append closing `====` module footer",
            "Missing closing `====` module footer",
            .{},
        );
        if (opts.auto_fix) {
            if (out.items.len > 0 and out.items[out.items.len - 1] != '\n') {
                try out.append(gpa, '\n');
            }
            try out.appendSlice(gpa, "====\n");
        }
    }
    if (!opts.auto_fix) {
        out.clearRetainingCapacity();
        try out.appendSlice(gpa, source);
    }
    return out.toOwnedSlice(gpa);
}

fn has_operator_def(src: []const u8, op_name: []const u8) bool {
    assert(op_name.len >= 2);
    assert(src.len <= max_source_bytes);
    var it = std.mem.splitScalar(u8, src, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (std.mem.indexOf(u8, trimmed, "==") == null) continue;
        const eq = std.mem.indexOf(u8, trimmed, "==").?;
        const lhs = std.mem.trim(u8, trimmed[0..eq], " \t");
        if (std.mem.indexOf(u8, lhs, op_name) != null) return true;
    }
    return false;
}

const PassScanner = struct {
    gpa: std.mem.Allocator,
    src: []const u8,
    opts: FixOptions,
    out: *std.ArrayList(u8),
    diags: *std.ArrayList(FixDiag),
    unicode_count: *u32,
    cross_count: *u32,
    has_amp_amp_def: bool,
    has_pipe_pipe_def: bool,
    pos: usize = 0,
    line: u32 = 1,
    col: u32 = 1,
    line_saw_def_eq: bool = false,
    line_has_code_before_pos: bool = false,
    in_let_header: bool = false,
    /// When `≜` shifts inline `∧`/`∨` right by +1 col, align continuation bullets.
    pending_junct_col: u32 = 0,
    pending_junct_shift: u32 = 0,
    line_def_shift: u32 = 0,

    fn run(self: *PassScanner) !void {
        assert(self.pos == 0);
        assert(self.src.len <= max_source_bytes);
        while (self.pos < self.src.len) {
            const b = self.src[self.pos];
            if (b == '\n') {
                try self.emit_newline();
                continue;
            }
            if (b == '\\' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '*') {
                try self.copy_line_comment();
                continue;
            }
            if (b == '(' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '*') {
                try self.copy_block_comment();
                continue;
            }
            if (b == '"') {
                try self.copy_string_literal();
                continue;
            }
            if (b >= 0x80) {
                try self.handle_utf8();
                continue;
            }
            try self.handle_ascii(b);
        }
        assert(self.pos == self.src.len);
    }

    fn emit_newline(self: *PassScanner) !void {
        assert(self.src[self.pos] == '\n');
        try self.out.append(self.gpa, '\n');
        self.pos += 1;
        self.line += 1;
        self.col = 1;
        self.line_saw_def_eq = false;
        self.line_has_code_before_pos = false;
        self.line_def_shift = 0;
        assert(self.col == 1);
    }

    fn copy_line_comment(self: *PassScanner) !void {
        assert(self.pos + 1 < self.src.len);
        assert(self.src[self.pos] == '\\' and self.src[self.pos + 1] == '*');
        const start = self.pos;
        while (self.pos < self.src.len and self.src[self.pos] != '\n') : (self.pos += 1) {}
        try self.out.appendSlice(self.gpa, self.src[start..self.pos]);
        self.col += @intCast(self.pos - start);
    }

    fn copy_block_comment(self: *PassScanner) !void {
        assert(self.pos + 1 < self.src.len);
        assert(self.src[self.pos] == '(' and self.src[self.pos + 1] == '*');
        const start = self.pos;
        self.pos += 2;
        self.col += 2;
        var depth: u32 = 1;
        while (self.pos < self.src.len and depth > 0) {
            const c = self.src[self.pos];
            if (c == '\n') {
                self.pos += 1;
                self.line += 1;
                self.col = 1;
            } else if (c == '(' and self.pos + 1 < self.src.len and
                self.src[self.pos + 1] == '*' and depth < max_comment_depth)
            {
                depth += 1;
                self.pos += 2;
                self.col += 2;
            } else if (c == '*' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == ')') {
                depth -= 1;
                self.pos += 2;
                self.col += 2;
            } else {
                self.pos += 1;
                self.col += 1;
            }
        }
        try self.out.appendSlice(self.gpa, self.src[start..self.pos]);
    }

    fn copy_string_literal(self: *PassScanner) !void {
        assert(self.src[self.pos] == '"');
        const start = self.pos;
        self.pos += 1;
        self.col += 1;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '\n') break;
            if (c == '\\' and self.pos + 1 < self.src.len) {
                self.pos += 2;
                self.col += 2;
                continue;
            }
            self.pos += 1;
            self.col += 1;
            if (c == '"') break;
        }
        try self.out.appendSlice(self.gpa, self.src[start..self.pos]);
        self.line_has_code_before_pos = true;
        assert(self.pos > start);
    }

    fn handle_utf8(self: *PassScanner) !void {
        assert(self.pos < self.src.len);
        const seq_len = std.unicode.utf8ByteSequenceLength(self.src[self.pos]) catch {
            try self.out.append(self.gpa, self.src[self.pos]);
            self.pos += 1;
            self.col += 1;
            return;
        };
        if (self.pos + seq_len > self.src.len) {
            try self.out.appendSlice(self.gpa, self.src[self.pos..]);
            self.pos = self.src.len;
            return;
        }
        const slice = self.src[self.pos .. self.pos + seq_len];
        const cp = std.unicode.utf8Decode(slice) catch {
            try self.out.appendSlice(self.gpa, slice);
            self.pos += seq_len;
            self.col += 1;
            return;
        };
        const mapped = map_unicode(cp) orelse {
            try self.out.appendSlice(self.gpa, slice);
            self.pos += seq_len;
            self.col += 1;
            self.line_has_code_before_pos = true;
            return;
        };
        try self.emit_unicode_replacement(slice, mapped);
        self.pos += seq_len;
        self.col += 1;
        assert(self.pos <= self.src.len);
    }

    fn emit_unicode_replacement(
        self: *PassScanner,
        slice: []const u8,
        mapped: UnicodeMapping,
    ) !void {
        assert(slice.len >= 2);
        assert(mapped.ascii.len >= 1);
        self.unicode_count.* += 1;
        if (self.unicode_count.* <= 16) {
            try push_diag(
                self.gpa,
                self.diags,
                "E1004",
                self.line,
                self.col,
                self.opts.auto_fix,
                mapped.ascii,
                "Unicode TLA+ operator `{s}` normalized to `{s}`",
                .{ slice, mapped.ascii },
            );
        }
        if (!self.opts.auto_fix) {
            try self.out.appendSlice(self.gpa, slice);
            self.line_has_code_before_pos = true;
            return;
        }
        if (mapped.is_junct and !self.line_has_code_before_pos and
            self.pending_junct_shift > 0 and self.col == self.pending_junct_col)
        {
            var k: u32 = 0;
            while (k < self.pending_junct_shift) : (k += 1) try self.out.append(self.gpa, ' ');
        } else if (!self.line_has_code_before_pos) {
            self.pending_junct_shift = 0;
        }
        if (mapped.is_def_eq) {
            self.line_saw_def_eq = true;
            self.line_def_shift += 1;
        }
        if (mapped.is_junct and self.line_def_shift > 0) {
            self.pending_junct_col = self.col;
            self.pending_junct_shift = self.line_def_shift;
        }
        if (mapped.pad_left and self.out.items.len > 0 and
            is_word_byte(self.out.items[self.out.items.len - 1]))
        {
            try self.out.append(self.gpa, ' ');
        }
        try self.out.appendSlice(self.gpa, mapped.ascii);
        const next_pos = self.pos + slice.len;
        if (mapped.pad_right and next_pos < self.src.len and is_word_byte(self.src[next_pos])) {
            try self.out.append(self.gpa, ' ');
        }
        self.line_has_code_before_pos = true;
    }

    fn handle_ascii(self: *PassScanner, b: u8) !void {
        assert(b < 0x80);
        assert(self.pos < self.src.len);
        if (b == ' ' or b == '\t' or b == '\r') {
            try self.out.append(self.gpa, b);
            self.pos += 1;
            self.col += 1;
            return;
        }
        if (!self.line_has_code_before_pos) self.pending_junct_shift = 0;
        if (std.ascii.isAlphabetic(b) or b == '_') {
            try self.handle_ident_word();
            return;
        }
        if (!self.opts.unicode_only) {
            if (try self.try_cross_lang_op()) return;
        }
        try self.out.append(self.gpa, b);
        self.pos += 1;
        self.col += 1;
        self.line_has_code_before_pos = true;
    }

    fn handle_ident_word(self: *PassScanner) !void {
        const start = self.pos;
        while (self.pos < self.src.len and is_word_byte(self.src[self.pos])) : (self.pos += 1) {}
        const word = self.src[start..self.pos];
        assert(word.len >= 1);
        assert(self.pos <= self.src.len);
        if (std.mem.eql(u8, word, "LET")) {
            self.in_let_header = true;
        } else if (std.mem.eql(u8, word, "IN")) {
            self.in_let_header = false;
        }
        try self.out.appendSlice(self.gpa, word);
        self.col += @intCast(word.len);
        self.line_has_code_before_pos = true;
        if (!self.opts.unicode_only and self.pos < self.src.len and self.src[self.pos] == '[') {
            try self.check_primed_func_assign(word);
        }
    }

    fn check_primed_func_assign(self: *PassScanner, ident: []const u8) !void {
        assert(ident.len >= 1);
        assert(self.src[self.pos] == '[');
        var i = self.pos + 1;
        var depth: u32 = 1;
        while (i < self.src.len and depth > 0 and self.src[i] != '\n') : (i += 1) {
            if (self.src[i] == '[') depth += 1 else if (self.src[i] == ']') depth -= 1;
        }
        if (depth == 0 and i < self.src.len and self.src[i] == '\'') {
            try push_diag(
                self.gpa,
                self.diags,
                "E4202",
                self.line,
                self.col,
                false,
                "Use f' = [f EXCEPT ![k] = v]",
                "Cannot prime function element `{s}[...]'`; use `{s}' = [{s} EXCEPT ![k] = v]`",
                .{ ident, ident, ident },
            );
        }
    }

    fn try_cross_lang_op(self: *PassScanner) !bool {
        assert(self.pos < self.src.len);
        assert(!self.opts.unicode_only);
        if (self.pos + 1 >= self.src.len) return false;
        const a = self.src[self.pos];
        const b = self.src[self.pos + 1];
        if (a == '&' and b == '&' and !self.has_amp_amp_def) {
            return try self.emit_cross_pair("&&", "/\\", "Replace `&&` with TLA+ `/\\`");
        }
        if (a == '|' and b == '|' and !self.has_pipe_pipe_def) {
            return try self.emit_cross_pair("||", "\\/", "Replace `||` with TLA+ `\\/`");
        }
        if (a == '!' and b == '=') {
            return try self.emit_cross_pair("!=", "/=", "Replace `!=` with TLA+ `/=`");
        }
        if (a == ':' and b == '=' and !self.is_triple_colon_eq()) {
            try push_diag(
                self.gpa,
                self.diags,
                "E1007",
                self.line,
                self.col,
                false,
                "Use `=` or `x' = ...` in TLA+ (`:=` is PlusCal only)",
                "Non-TLA+ assignment `:=` outside PlusCal block",
                .{},
            );
            return false;
        }
        if (a == '=' and b == '=') {
            return try self.handle_double_eq();
        }
        return false;
    }

    fn is_triple_colon_eq(self: *PassScanner) bool {
        assert(self.pos + 1 < self.src.len);
        assert(self.src[self.pos] == ':');
        return self.pos > 0 and self.src[self.pos - 1] == ':';
    }

    fn emit_cross_pair(
        self: *PassScanner,
        bad: []const u8,
        good: []const u8,
        suggestion: []const u8,
    ) !bool {
        assert(bad.len == 2);
        assert(good.len == 2);
        self.cross_count.* += 1;
        try push_diag(
            self.gpa,
            self.diags,
            "E1007",
            self.line,
            self.col,
            self.opts.auto_fix,
            suggestion,
            "Cross-language operator `{s}` in TLA+ expression (expected `{s}`)",
            .{ bad, good },
        );
        try self.out.appendSlice(self.gpa, if (self.opts.auto_fix) good else bad);
        self.pos += 2;
        self.col += 2;
        self.line_has_code_before_pos = true;
        return true;
    }

    fn handle_double_eq(self: *PassScanner) !bool {
        assert(self.pos + 1 < self.src.len);
        assert(self.src[self.pos] == '=' and self.src[self.pos + 1] == '=');
        // Module footer `====` (3+ `=` in a row)
        if (self.pos + 2 < self.src.len and self.src[self.pos + 2] == '=') {
            const start = self.pos;
            while (self.pos < self.src.len and self.src[self.pos] == '=') : (self.pos += 1) {}
            try self.out.appendSlice(self.gpa, self.src[start..self.pos]);
            self.col += @intCast(self.pos - start);
            self.line_has_code_before_pos = true;
            return true;
        }
        const is_expr_eq = self.line_saw_def_eq or
            (!self.in_let_header and !self.line_starts_with_def_lhs());
        if (!is_expr_eq) {
            self.line_saw_def_eq = true;
            try self.out.appendSlice(self.gpa, "==");
            self.pos += 2;
            self.col += 2;
            self.line_has_code_before_pos = true;
            return true;
        }
        self.cross_count.* += 1;
        try push_diag(
            self.gpa,
            self.diags,
            "E1007",
            self.line,
            self.col,
            self.opts.auto_fix,
            "Use `=` for equality comparison; `==` is only for operator definitions",
            "Used `==` for equality comparison inside an expression (expected `=`)",
            .{},
        );
        try self.out.appendSlice(self.gpa, if (self.opts.auto_fix) "=" else "==");
        self.pos += 2;
        self.col += 2;
        self.line_has_code_before_pos = true;
        return true;
    }

    fn line_starts_with_def_lhs(self: *const PassScanner) bool {
        assert(self.pos <= self.src.len);
        var line_start = self.pos;
        while (line_start > 0 and self.src[line_start - 1] != '\n') : (line_start -= 1) {}
        var lhs = std.mem.trim(u8, self.src[line_start..self.pos], " \t");
        if (std.mem.startsWith(u8, lhs, "LOCAL ")) {
            lhs = std.mem.trimStart(u8, lhs["LOCAL ".len..], " \t");
        }
        if (lhs.len == 0) return false;
        assert(lhs.len <= self.pos - line_start);
        // Valid definition headers: `Ident`, `Ident(p1, p2)`, `a \op b`, or `INSTANCE ...`
        if (std.mem.startsWith(u8, lhs, "/\\") or std.mem.startsWith(u8, lhs, "\\/") or
            std.mem.startsWith(u8, lhs, "IF ") or std.mem.startsWith(u8, lhs, "THEN ") or
            std.mem.startsWith(u8, lhs, "ELSE ") or std.mem.startsWith(u8, lhs, "(") or
            std.mem.startsWith(u8, lhs, "\\A ") or std.mem.startsWith(u8, lhs, "\\E "))
        {
            return false;
        }
        if (std.mem.indexOf(u8, lhs, "/\\") != null or
            std.mem.indexOf(u8, lhs, "\\/") != null or
            std.mem.indexOf(u8, lhs, "=>") != null or
            std.mem.indexOf(u8, lhs, " IF ") != null or
            std.mem.indexOf(u8, lhs, " THEN ") != null or
            std.mem.indexOf(u8, lhs, ":") != null)
        {
            return false;
        }
        return true;
    }
};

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
    assert(@intFromEnum(kind) <= @intFromEnum(lsp_lex.TokKind.eof));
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

/// Infers a runnable TLC `.cfg` from a TLA+ module when no `.cfg` file is provided.
pub fn infer_cfg(gpa: std.mem.Allocator, tla_source: []const u8) !InferredCfg {
    assert(tla_source.len <= max_source_bytes);
    var norm = try normalize_unicode(gpa, tla_source);
    defer norm.deinit(gpa);
    const src = norm.output;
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

// ---- Text & JSON formatters for `ttla fix` ----

pub fn write_fix_text(
    w: *std.Io.Writer,
    path: []const u8,
    res: *const FixResult,
    wrote_file: bool,
    cfg_opt: ?*const InferredCfg,
) std.Io.Writer.Error!void {
    assert(path.len > 0);
    assert(res.diagnostics.items.len <= max_diags);
    try w.print(
        "{s}: {d} diagnostic(s) (unicode={d}, cross_lang={d}, framing={d}, " ++
            "changed={s}, wrote={s})\n",
        .{
            path,
            res.diagnostics.items.len,
            res.unicode_replacements,
            res.cross_lang_fixes,
            res.framing_fixes,
            if (res.changed) "true" else "false",
            if (wrote_file) "true" else "false",
        },
    );
    for (res.diagnostics.items) |d| {
        const tag = if (d.auto_fixed) "fixed" else "hint";
        try w.print(
            "  [{s}] {s}:{d}:{d} ({s}): {s} -> {s}\n",
            .{ d.code, path, d.line, d.column, tag, d.message, d.suggestion },
        );
    }
    if (cfg_opt) |cfg| {
        try w.print("\nInferred .cfg (ready={s}, no_properties_inferred={s}):\n{s}", .{
            if (cfg.ready) "true" else "false",
            if (cfg.no_properties_inferred) "true" else "false",
            cfg.cfg_text,
        });
        if (cfg.no_properties_inferred) {
            try w.writeAll(
                "WARNING: 0 invariants and 0 temporal properties inferred; " ++
                    "add INVARIANT or PROPERTY before treating check as verified.\n",
            );
        }
    }
}

pub fn write_fix_json(
    w: *std.Io.Writer,
    path: []const u8,
    res: *const FixResult,
    wrote_file: bool,
    cfg_opt: ?*const InferredCfg,
) std.Io.Writer.Error!void {
    assert(path.len > 0);
    assert(res.diagnostics.items.len <= max_diags);
    try w.writeAll("{\"file\":");
    try error_codes.write_json_string(w, path);
    try w.print(
        ",\"changed\":{s},\"wrote\":{s},\"unicode_replacements\":{d}," ++
            "\"cross_lang_fixes\":{d},\"framing_fixes\":{d},\"diagnostics\":[",
        .{
            if (res.changed) "true" else "false",
            if (wrote_file) "true" else "false",
            res.unicode_replacements,
            res.cross_lang_fixes,
            res.framing_fixes,
        },
    );
    for (res.diagnostics.items, 0..) |d, i| {
        if (i > 0) try w.writeByte(',');
        try w.writeAll("{\"code\":");
        try error_codes.write_json_string(w, d.code);
        try w.print(",\"line\":{d},\"column\":{d},\"auto_fixed\":{s},\"message\":", .{
            d.line, d.column, if (d.auto_fixed) "true" else "false",
        });
        try error_codes.write_json_string(w, d.message);
        try w.writeAll(",\"suggestion\":");
        try error_codes.write_json_string(w, d.suggestion);
        try w.writeByte('}');
    }
    try w.writeAll("],\"fixed_source\":");
    try error_codes.write_json_string(w, res.output);
    if (cfg_opt) |cfg| {
        try w.print(",\"inferred_cfg_ready\":{s},\"no_properties_inferred\":{s}", .{
            if (cfg.ready) "true" else "false",
            if (cfg.no_properties_inferred) "true" else "false",
        });
        if (cfg.no_properties_inferred) {
            try w.writeAll(
                ",\"inferred_cfg_warning\":" ++
                    "\"0 invariants and 0 temporal properties inferred\"",
            );
        }
        try w.writeAll(",\"inferred_cfg\":");
        try error_codes.write_json_string(w, cfg.cfg_text);
    }
    try w.writeAll("}\n");
}

// ---- unit tests ----

const testing = std.testing;
const pipeline = @import("pipeline.zig");
const types = @import("types.zig");

test "unicode_norm: normalizes RFC-5 operators, preserves comments/strings and bullet alignment" {
    const gpa = testing.allocator;
    const src =
        "---- MODULE UniDemo ----\n" ++
        "EXTENDS Naturals\n" ++
        "VARIABLES x, s\n" ++
        "\\* Keep unicode in line comments: ∧ ∨ ∈ ≜ ′\n" ++
        "(* Keep (* nested *) unicode: ∀x∈S ∧ ¬y *)\n" ++
        "Init ≜ ∧ x = 0\n" ++
        "       ∧ s = {1, 2}\n" ++
        "Step ≜ x < 2 ∧ x′ = x + 1 ∧ s′ = (s ∪ {3}) ∖ {1}\n" ++
        "Next ≜ Step ∨ (x = 2 ∧ x′ = x ∧ s′ = s)\n" ++
        "Inv ≜ ∀v∈s : v ≠ 0 ∧ v ≤ 3 ∧ \"∧ ∈ ≜\" = \"∧ ∈ ≜\"\n" ++
        "====\n";

    var res = try normalize_unicode(gpa, src);
    defer res.deinit(gpa);
    try testing.expect(res.changed);
    try testing.expect(res.unicode_replacements >= 15);
    const lc = "\\* Keep unicode in line comments: ∧ ∨ ∈ ≜ ′";
    const bc = "(* Keep (* nested *) unicode: ∀x∈S ∧ ¬y *)";
    try testing.expect(std.mem.indexOf(u8, res.output, lc) != null);
    try testing.expect(std.mem.indexOf(u8, res.output, bc) != null);
    try testing.expect(std.mem.indexOf(u8, res.output, "\"∧ ∈ ≜\"") != null);
    // Word spacing & prime & setdiff normalized cleanly!
    try testing.expect(std.mem.indexOf(u8, res.output, "\\A v \\in s : v /= 0 /\\ v <= 3") != null);
    try testing.expect(std.mem.indexOf(u8, res.output, "x' = x + 1") != null);
    try testing.expect(std.mem.indexOf(u8, res.output, "\\ {1}") != null);
    // Bullet alignment preserved after `Init ≜ ∧ ...`!
    const aligned = "Init == /\\ x = 0\n        /\\ s = {1, 2}";
    try testing.expect(std.mem.indexOf(u8, res.output, aligned) != null);

    // End-to-end: normalized module parses and model-checks cleanly in tiger-tla!
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var chk = pipeline.check_buffers(gpa, .failing, res.output, cfg, .{});
    defer chk.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, chk.status);
    try testing.expectEqual(@as(u64, 3), chk.distinct);
}

test "unicode_norm: detects and fixes LLM cross-lang operators, duplicate headers, missing footer" {
    const gpa = testing.allocator;
    const raw =
        "```tla\n" ++
        "---- MODULE LlmBad ----\n" ++
        "---- MODULE LlmBad ----\n" ++
        "EXTENDS Naturals\n" ++
        "VARIABLES x, f\n" ++
        "Init == x == 0 && f = [i \\in {1} |-> 0]\n" ++
        "Next == (x != 2 && x' = x + 1 && UNCHANGED f) || (x == 2 && UNCHANGED <<x, f>>)\n" ++
        "TypeOK == x \\in 0..2\n" ++
        "```\n";

    var res = try analyze_and_fix(gpa, raw, .{ .module_name_hint = "LlmBad" });
    defer res.deinit(gpa);
    try testing.expect(res.changed);
    try testing.expect(res.framing_fixes >= 3);
    try testing.expect(res.cross_lang_fixes >= 6);
    try testing.expect(std.mem.indexOf(u8, res.output, "```") == null);
    try testing.expect(std.mem.indexOf(u8, res.output, "&&") == null);
    try testing.expect(std.mem.indexOf(u8, res.output, "||") == null);
    try testing.expect(std.mem.indexOf(u8, res.output, "!=") == null);
    try testing.expect(std.mem.indexOf(u8, res.output, "Init == x = 0 /\\ f =") != null);
    try testing.expect(std.mem.endsWith(u8, res.output, "====\n"));

    var cfg = try infer_cfg(gpa, res.output);
    defer cfg.deinit(gpa);
    try testing.expect(cfg.ready);
    try testing.expect(cfg.has_init_next);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INIT Init\nNEXT Next\n") != null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT TypeOK\n") != null);

    var chk = pipeline.check_buffers(gpa, .failing, res.output, cfg.cfg_text, .{});
    defer chk.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, chk.status);
    try testing.expectEqual(@as(u64, 3), chk.distinct);
}

test "unicode_norm: infer_cfg detects Spec, properties, and unassigned constants" {
    const gpa = testing.allocator;
    const spec =
        "---- MODULE AutoSpec ----\n" ++
        "EXTENDS Naturals\n" ++
        "CONSTANT Max\n" ++
        "VARIABLE x\n" ++
        "Init == x = 0\n" ++
        "Next == x < Max /\\ x' = x + 1\n" ++
        "Spec == Init /\\ [][Next]_x /\\ WF_x(Next)\n" ++
        "TypeOK == x \\in 0..Max\n" ++
        "EventuallyDone == <>(x = Max)\n" ++
        "====\n";

    var cfg = try infer_cfg(gpa, spec);
    defer cfg.deinit(gpa);
    try testing.expect(cfg.has_spec);
    try testing.expect(!cfg.ready);
    try testing.expectEqual(@as(usize, 1), cfg.unassigned_constants.items.len);
    try testing.expectEqualStrings("Max", cfg.unassigned_constants.items[0]);
    try testing.expect(!cfg.no_properties_inferred);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "SPECIFICATION Spec\n") != null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT TypeOK\n") != null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "PROPERTY EventuallyDone\n") != null);
}

test "unicode_norm: infer_cfg picks up broadened safety invariants and skips actions/non-bools" {
    const gpa = testing.allocator;
    const spec =
        "---- MODULE BroadInv ----\n" ++
        "EXTENDS Naturals, FiniteSets\n" ++
        "VARIABLES stock, sold, writers\n" ++
        "Vars == <<stock, sold, writers>>\n" ++
        "Nodes == {\"n1\", \"n2\"}\n" ++
        "NonNeg(v) == v >= 0\n" ++
        "Init == stock = 2 /\\ sold = 0 /\\ writers = {}\n" ++
        "NoOp == UNCHANGED Vars\n" ++
        "NoOpAlias == NoOp\n" ++
        "Next == NoOpAlias \\/ (stock > 0 /\\ stock' = stock - 1 /\\ sold' = sold + 1 " ++
        "/\\ UNCHANGED writers)\n" ++
        "NeverOversold == sold <= 2 /\\ NonNeg(stock)\n" ++
        "NoSplitBrainWrite == Cardinality(writers) <= 1\n" ++
        "ConsistentState == stock + sold = 2\n" ++
        "====\n";

    var cfg = try infer_cfg(gpa, spec);
    defer cfg.deinit(gpa);
    try testing.expect(cfg.ready);
    try testing.expect(!cfg.no_properties_inferred);
    try testing.expectEqual(@as(usize, 3), cfg.invariants.items.len);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT NeverOversold\n") != null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT NoSplitBrainWrite\n") != null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT ConsistentState\n") != null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT Nodes") == null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT NoOp") == null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT NonNeg") == null);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "INVARIANT Vars") == null);
}

test "unicode_norm: infer_cfg flags 0-property warning and never marks ready" {
    const gpa = testing.allocator;
    const spec =
        "---- MODULE NoInvs ----\n" ++
        "EXTENDS Naturals\n" ++
        "VARIABLE x\n" ++
        "Init == x = 0\n" ++
        "Next == x < 2 /\\ x' = x + 1\n" ++
        "Helper(v) == v >= 0\n" ++
        "====\n";

    var cfg = try infer_cfg(gpa, spec);
    defer cfg.deinit(gpa);
    try testing.expect(cfg.has_init_next);
    try testing.expect(!cfg.ready);
    try testing.expect(cfg.no_properties_inferred);
    try testing.expectEqual(@as(usize, 0), cfg.invariants.items.len);
    try testing.expect(std.mem.indexOf(u8, cfg.cfg_text, "WARNING:") != null);

    var fix_res = try analyze_and_fix(gpa, spec, .{ .auto_fix = false });
    defer fix_res.deinit(gpa);
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try write_fix_json(&aw.writer, "NoInvs.tla", &fix_res, false, &cfg);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"inferred_cfg_ready\":false") != null);
    const has_no_props = std.mem.indexOf(u8, aw.written(), "\"no_properties_inferred\":true");
    try testing.expect(has_no_props != null);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "\"inferred_cfg_warning\":") != null);

    aw.clearRetainingCapacity();
    try write_fix_text(&aw.writer, "NoInvs.tla", &fix_res, false, &cfg);
    try testing.expect(std.mem.indexOf(u8, aw.written(), "WARNING:") != null);
}
