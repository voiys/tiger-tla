//! Pure-Zig TLA+ RFC-5 Unicode operator normalizer, LLM failure-class detector/auto-fixer
//! (arXiv:2606.05792 & TLA+-Bench), and automatic `.cfg` inference when `.cfg` is absent.
const std = @import("std");
const assert = std.debug.assert;
const error_codes = @import("error_codes.zig");
const tables = @import("unicode_norm_tables.zig");

pub const max_source_bytes = tables.max_source_bytes;
pub const InferredCfg = tables.InferredCfg;
const UnicodeMapping = tables.UnicodeMapping;
const map_unicode = tables.map_unicode;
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
        assert(self.src[self.pos] == '\\');
        assert(self.src[self.pos + 1] == '*');
        const start = self.pos;
        while (self.pos < self.src.len and self.src[self.pos] != '\n') : (self.pos += 1) {}
        try self.out.appendSlice(self.gpa, self.src[start..self.pos]);
        self.col += @intCast(self.pos - start);
    }

    fn copy_block_comment(self: *PassScanner) !void {
        assert(self.pos + 1 < self.src.len);
        assert(self.src[self.pos] == '(');
        assert(self.src[self.pos + 1] == '*');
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
        assert(self.src[self.pos] == '=');
        assert(self.src[self.pos + 1] == '=');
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

/// Infers a runnable TLC `.cfg` from a TLA+ module when no `.cfg` file is provided.
pub fn infer_cfg(gpa: std.mem.Allocator, tla_source: []const u8) !InferredCfg {
    assert(tla_source.len <= max_source_bytes);
    var norm = try normalize_unicode(gpa, tla_source);
    defer norm.deinit(gpa);
    assert(norm.output.len <= max_source_bytes + 65536);
    return tables.infer_cfg_normalized(gpa, norm.output);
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
