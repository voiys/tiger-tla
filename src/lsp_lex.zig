//! Error-tolerant, trivia-preserving lexer for TLA+, embedded PlusCal, and TLC .cfg files.
//! Never aborts on incomplete drafts; records lex diagnostics and continues scanning to EOF.
const std = @import("std");
const assert = std.debug.assert;
const lsp_text = @import("lsp_text.zig");

const ByteSpan = lsp_text.ByteSpan;
const max_bytes = lsp_text.max_doc_bytes;

pub const TokKind = enum(u8) {
    ident,
    keyword,
    integer,
    string,
    op,
    sep,
    end,
    step,
    comment,
    pcal_kw,
    pcal_label,
    pcal_ident,
    cfg_kw,
    bad,
    eof,
};

pub const Tok = struct {
    kind: TokKind,
    start: u32,
    end: u32,
    in_pcal: bool = false,

    pub fn slice(self: Tok, source: []const u8) []const u8 {
        assert(self.start <= self.end);
        assert(self.end <= source.len);
        return source[self.start..self.end];
    }

    pub fn is_text(self: Tok, source: []const u8, text: []const u8) bool {
        assert(self.end <= source.len);
        assert(text.len > 0);
        return self.kind != .string and self.kind != .comment and
            std.mem.eql(u8, source[self.start..self.end], text);
    }
};

pub const LexDiag = struct {
    span: ByteSpan,
    code: []const u8,
    message: []const u8,
};

pub const tla_keywords = std.StaticStringMap(void).initComptime(.{
    .{"MODULE"},    .{"EXTENDS"},  .{"INSTANCE"},    .{"WITH"},     .{"LOCAL"},     .{"RECURSIVE"},
    .{"VARIABLES"}, .{"VARIABLE"}, .{"CONSTANTS"},   .{"CONSTANT"}, .{"ASSUME"},    .{"ASSUMPTION"},
    .{"AXIOM"},     .{"THEOREM"},  .{"PROPOSITION"}, .{"LEMMA"},    .{"COROLLARY"}, .{"LET"},
    .{"IN"},        .{"IF"},       .{"THEN"},        .{"ELSE"},     .{"CASE"},      .{"OTHER"},
    .{"CHOOSE"},    .{"DOMAIN"},   .{"SUBSET"},      .{"UNION"},    .{"ENABLED"},   .{"UNCHANGED"},
    .{"LAMBDA"},    .{"TRUE"},     .{"FALSE"},       .{"EXCEPT"},   .{"BY"},        .{"OBVIOUS"},
    .{"OMITTED"},   .{"PROOF"},    .{"QED"},         .{"HAVE"},     .{"TAKE"},      .{"WITNESS"},
    .{"PICK"},      .{"SUFFICES"}, .{"PROVE"},       .{"DEFINE"},   .{"DEF"},       .{"DEFS"},
    .{"USE"},       .{"HIDE"},     .{"ONLY"},        .{"NEW"},      .{"STATE"},     .{"ACTION"},
    .{"TEMPORAL"},  .{"BOOLEAN"},  .{"STRING"},
});

pub const pcal_keywords = std.StaticStringMap(void).initComptime(.{
    .{"algorithm"}, .{"fair"},    .{"variables"}, .{"variable"}, .{"define"}, .{"macro"},
    .{"procedure"}, .{"process"}, .{"begin"},     .{"end"},      .{"if"},     .{"then"},
    .{"else"},      .{"elsif"},   .{"either"},    .{"or"},       .{"while"},  .{"with"},
    .{"do"},        .{"await"},   .{"when"},      .{"skip"},     .{"call"},   .{"return"},
    .{"goto"},      .{"print"},   .{"assert"},    .{"self"},     .{"pc"},     .{"stack"},
    .{"Done"},      .{"TRUE"},    .{"FALSE"},     .{"BOOLEAN"},  .{"STRING"}, .{"DOMAIN"},
    .{"SUBSET"},    .{"UNION"},   .{"CHOOSE"},    .{"IF"},       .{"THEN"},   .{"ELSE"},
    .{"LET"},       .{"IN"},      .{"CASE"},      .{"OTHER"},    .{"EXCEPT"}, .{"UNCHANGED"},
    .{"ENABLED"},   .{"LAMBDA"},
});

pub const cfg_keywords = std.StaticStringMap(void).initComptime(.{
    .{"CONSTANT"},          .{"CONSTANTS"},          .{"INVARIANT"},     .{"INVARIANTS"},
    .{"PROPERTY"},          .{"PROPERTIES"},         .{"CONSTRAINT"},    .{"CONSTRAINTS"},
    .{"ACTION_CONSTRAINT"}, .{"ACTION_CONSTRAINTS"}, .{"SPECIFICATION"}, .{"INIT"},
    .{"NEXT"},              .{"SYMMETRY"},           .{"VIEW"},          .{"ALIAS"},
    .{"POSTCONDITION"},     .{"POSTCONDITIONS"},     .{"_POSSIBLE"},     .{"_RL_REWARD"},
    .{"CHECK_DEADLOCK"},
});

const symbols = [_][]const u8{
    "-+->", "(\\X)", "<=>", "...", "::=", "|->", "(+)", "(-)", "(.)", "(/)", ">>_",
    "=>",   "~>",    "->",  "<-",  "==",  "=<",  "<=",  ">=",  "/=",  "/\\", "\\/",
    "..",   ":=",    "::",  ":>",  "<:",  "@@",  "!!",  "##",  "$$",  "??",  "%%",
    "&&",   "**",    "++",  "--",  "//",  "^^",  "||",  "|-",  "|=",  "-|",  "=|",
    "<<",   ">>",    "]_",  "[]",  "<>",  "^+",  "^*",  "^#",  "-.",  "~",   "=",
    "<",    ">",     "#",   "$",   "%",   "&",   "*",   "+",   "-",   "/",   "^",
    "|",    "(",     ")",   "[",   "]",   "{",   "}",   ",",   ":",   ";",   ".",
    "!",    "@",     "_",   "'",   "\\",
};

fn is_word(byte: u8) bool {
    return std.ascii.isAlphanumeric(byte) or byte == '_';
}

pub fn lex_tla(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *std.ArrayList(Tok),
    diags: *std.ArrayList(LexDiag),
) !void {
    assert(source.len <= max_bytes);
    tokens.clearRetainingCapacity();
    diags.clearRetainingCapacity();
    var s: Scanner = .{
        .gpa = gpa,
        .src = source,
        .tokens = tokens,
        .diags = diags,
        .is_cfg = false,
    };
    try s.scan_all();
    assert(tokens.items.len >= 1);
    assert(tokens.items[tokens.items.len - 1].kind == .eof);
}

pub fn lex_cfg(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *std.ArrayList(Tok),
    diags: *std.ArrayList(LexDiag),
) !void {
    assert(source.len <= max_bytes);
    tokens.clearRetainingCapacity();
    diags.clearRetainingCapacity();
    var s: Scanner = .{
        .gpa = gpa,
        .src = source,
        .tokens = tokens,
        .diags = diags,
        .is_cfg = true,
    };
    try s.scan_all();
    assert(tokens.items.len >= 1);
    assert(tokens.items[tokens.items.len - 1].kind == .eof);
}

const Scanner = struct {
    gpa: std.mem.Allocator,
    src: []const u8,
    tokens: *std.ArrayList(Tok),
    diags: *std.ArrayList(LexDiag),
    is_cfg: bool,
    pos: u32 = 0,

    fn len(self: *const Scanner) u32 {
        assert(self.src.len <= max_bytes);
        assert(self.pos <= self.src.len);
        return @intCast(self.src.len);
    }

    fn at(self: *const Scanner, idx: u32) u8 {
        assert(self.src.len <= max_bytes);
        assert(idx <= max_bytes + 4);
        return if (idx < self.src.len) self.src[idx] else 0;
    }

    fn starts_at(self: *const Scanner, idx: u32, prefix: []const u8) bool {
        assert(idx <= self.src.len);
        assert(prefix.len > 0);
        return std.mem.startsWith(u8, self.src[idx..], prefix);
    }

    fn emit(self: *Scanner, kind: TokKind, start: u32, end: u32, in_pcal: bool) !void {
        assert(start <= end);
        assert(end <= self.src.len);
        try self.tokens.append(self.gpa, .{
            .kind = kind,
            .start = start,
            .end = end,
            .in_pcal = in_pcal,
        });
    }

    fn scan_all(self: *Scanner) !void {
        assert(self.pos == 0);
        assert(self.src.len <= max_bytes);
        const end = self.len();
        while (self.pos < end) {
            const b = self.src[self.pos];
            if (std.ascii.isWhitespace(b)) {
                self.pos += 1;
            } else if (self.starts_at(self.pos, "\\*")) {
                try self.scan_line_comment(false);
            } else if (self.starts_at(self.pos, "(*")) {
                try self.scan_block_comment();
            } else {
                try self.scan_code_token(false);
            }
        }
        try self.emit(.eof, end, end, false);
    }

    fn scan_line_comment(self: *Scanner, in_pcal: bool) !void {
        assert(self.starts_at(self.pos, "\\*"));
        const start = self.pos;
        const end = self.len();
        self.pos += 2;
        while (self.pos < end and self.src[self.pos] != '\n' and self.src[self.pos] != '\r') {
            self.pos += 1;
        }
        assert(self.pos >= start + 2);
        try self.emit(.comment, start, self.pos, in_pcal);
    }

    fn scan_block_comment(self: *Scanner) !void {
        assert(self.starts_at(self.pos, "(*"));
        assert(self.pos + 2 <= self.src.len);
        if (!self.is_cfg) {
            if (self.find_pcal_start(self.pos + 2)) |pcal_start| {
                try self.scan_pcal_block(pcal_start);
                return;
            }
        }
        const start = self.pos;
        const end = self.len();
        self.pos += 2;
        var depth: u32 = 1;
        while (self.pos < end and depth > 0) {
            if (self.starts_at(self.pos, "(*")) {
                depth += 1;
                self.pos += 2;
            } else if (self.starts_at(self.pos, "*)")) {
                depth -= 1;
                self.pos += 2;
            } else {
                self.pos += 1;
            }
        }
        if (depth > 0) {
            try self.diags.append(self.gpa, .{
                .span = .{ .start = start, .end = @min(start + 2, end) },
                .code = "unterminated-comment",
                .message = "Unterminated block comment '(*'",
            });
        }
        try self.emit(.comment, start, self.pos, false);
    }

    fn find_pcal_start(self: *const Scanner, after_open: u32) ?u32 {
        assert(after_open <= self.src.len);
        assert(self.src.len <= max_bytes);
        var i = after_open;
        const end = self.len();
        var depth: u32 = 1;
        while (i < end) {
            if (self.starts_at(i, "(*")) {
                depth += 1;
                i += 2;
            } else if (self.starts_at(i, "*)")) {
                depth -= 1;
                if (depth == 0) return null;
                i += 2;
            } else if (depth == 1 and self.starts_at(i, "\\*")) {
                while (i < end and self.src[i] != '\n') : (i += 1) {}
            } else if (depth == 1 and self.is_pcal_header_at(i)) {
                return i;
            } else {
                i += 1;
            }
        }
        return null;
    }

    fn is_pcal_header_at(self: *const Scanner, pos: u32) bool {
        assert(pos < self.src.len);
        assert(self.src.len <= max_bytes);
        var i = pos;
        if (self.starts_at(i, "--fair")) {
            i += "--fair".len;
            if (i >= self.src.len or !std.ascii.isWhitespace(self.src[i])) return false;
            while (i < self.src.len and std.ascii.isWhitespace(self.src[i])) : (i += 1) {}
            if (!self.starts_at(i, "algorithm")) return false;
            i += "algorithm".len;
        } else if (self.starts_at(i, "--algorithm")) {
            i += "--algorithm".len;
        } else {
            return false;
        }
        return i == self.src.len or std.ascii.isWhitespace(self.src[i]);
    }

    fn scan_pcal_block(self: *Scanner, pcal_start: u32) !void {
        assert(self.starts_at(self.pos, "(*"));
        assert(pcal_start >= self.pos + 2);
        const open_start = self.pos;
        try self.emit(.comment, open_start, pcal_start, false);
        self.pos = pcal_start;
        const end = self.len();
        while (self.pos < end) {
            if (self.starts_at(self.pos, "*)")) {
                try self.emit(.comment, self.pos, self.pos + 2, false);
                self.pos += 2;
                return;
            }
            const b = self.src[self.pos];
            if (std.ascii.isWhitespace(b)) {
                self.pos += 1;
            } else if (self.starts_at(self.pos, "\\*")) {
                try self.scan_line_comment(true);
            } else if (self.starts_at(self.pos, "(*")) {
                try self.scan_nested_pcal_comment();
            } else if (self.starts_at(self.pos, "--algorithm")) {
                const kw_len: u32 = @intCast("--algorithm".len);
                try self.emit(.pcal_kw, self.pos, self.pos + kw_len, true);
                self.pos += kw_len;
            } else if (self.starts_at(self.pos, "--fair")) {
                const kw_len: u32 = @intCast("--fair".len);
                try self.emit(.pcal_kw, self.pos, self.pos + kw_len, true);
                self.pos += kw_len;
            } else {
                try self.scan_code_token(true);
            }
        }
        try self.diags.append(self.gpa, .{
            .span = .{ .start = open_start, .end = @min(open_start + 2, end) },
            .code = "unterminated-comment",
            .message = "Unterminated PlusCal comment block '(*'",
        });
    }

    fn scan_nested_pcal_comment(self: *Scanner) !void {
        assert(self.starts_at(self.pos, "(*"));
        const start = self.pos;
        const end = self.len();
        self.pos += 2;
        var depth: u32 = 1;
        while (self.pos < end and depth > 0) {
            if (self.starts_at(self.pos, "(*")) {
                depth += 1;
                self.pos += 2;
            } else if (self.starts_at(self.pos, "*)")) {
                depth -= 1;
                self.pos += 2;
            } else {
                self.pos += 1;
            }
        }
        assert(self.pos > start);
        try self.emit(.comment, start, self.pos, true);
    }

    fn scan_code_token(self: *Scanner, in_pcal: bool) !void {
        assert(self.pos < self.src.len);
        assert(!std.ascii.isWhitespace(self.src[self.pos]));
        const start = self.pos;
        const b = self.src[start];
        if (!in_pcal and !self.is_cfg and
            (self.starts_at(start, "----") or self.starts_at(start, "====")))
        {
            while (self.pos < self.src.len and self.src[self.pos] == b) : (self.pos += 1) {}
            try self.emit(if (b == '-') .sep else .end, start, self.pos, false);
            return;
        }
        if (b == '"') return self.scan_string(in_pcal);
        if (is_word(b)) return self.scan_word(in_pcal);
        if (b == '\\' and std.ascii.isAlphabetic(self.at(start + 1))) {
            return self.scan_backslash(in_pcal);
        }
        if (!in_pcal and !self.is_cfg and b == '<') {
            if (try self.try_scan_step()) return;
        }
        for (&symbols) |sym| {
            if (!self.starts_at(start, sym)) continue;
            self.pos += @intCast(sym.len);
            try self.emit(.op, start, self.pos, in_pcal);
            return;
        }
        try self.scan_unicode_or_bad(in_pcal);
    }

    fn scan_string(self: *Scanner, in_pcal: bool) !void {
        assert(self.src[self.pos] == '"');
        const start = self.pos;
        const end = self.len();
        self.pos += 1;
        while (self.pos < end) {
            const c = self.src[self.pos];
            if (c == '"') {
                self.pos += 1;
                try self.emit(.string, start, self.pos, in_pcal);
                return;
            }
            if (c == '\n' or c == '\r') break;
            if (c == '\\') {
                self.pos += 1;
                if (self.pos >= end or self.src[self.pos] == '\n' or self.src[self.pos] == '\r') {
                    break;
                }
            }
            self.pos += 1;
        }
        assert(self.pos > start);
        try self.diags.append(self.gpa, .{
            .span = .{ .start = start, .end = self.pos },
            .code = "unterminated-string",
            .message = "Unterminated string literal",
        });
        try self.emit(.string, start, self.pos, in_pcal);
    }

    fn scan_word(self: *Scanner, in_pcal: bool) !void {
        const start = self.pos;
        assert(is_word(self.src[start]));
        if (!self.is_cfg and !in_pcal and
            (self.starts_at(start, "WF_") or self.starts_at(start, "SF_")))
        {
            self.pos += 3;
            try self.emit(.keyword, start, self.pos, false);
            return;
        }
        var all_digits = true;
        while (self.pos < self.src.len and is_word(self.src[self.pos])) : (self.pos += 1) {
            all_digits = all_digits and std.ascii.isDigit(self.src[self.pos]);
        }
        const word = self.src[start..self.pos];
        assert(word.len > 0);
        if (all_digits) {
            try self.emit(.integer, start, self.pos, in_pcal);
        } else if (std.mem.eql(u8, word, "_")) {
            try self.emit(.op, start, self.pos, in_pcal);
        } else if (self.is_cfg) {
            const kind: TokKind = if (cfg_keywords.has(word))
                .cfg_kw
            else if (std.mem.eql(u8, word, "TRUE") or std.mem.eql(u8, word, "FALSE"))
                .keyword
            else
                .ident;
            try self.emit(kind, start, self.pos, false);
        } else if (in_pcal) {
            const kind = self.classify_pcal_word(word, self.pos);
            try self.emit(kind, start, self.pos, true);
        } else {
            const kind: TokKind = if (tla_keywords.has(word)) .keyword else .ident;
            try self.emit(kind, start, self.pos, false);
        }
    }

    fn classify_pcal_word(self: *const Scanner, word: []const u8, after: u32) TokKind {
        assert(word.len > 0);
        assert(after <= self.src.len);
        if (pcal_keywords.has(word)) return .pcal_kw;
        // Detect PlusCal label `lbl:` (excluding `:=` and `::`).
        var i = after;
        while (i < self.src.len and (self.src[i] == ' ' or self.src[i] == '\t')) : (i += 1) {}
        if (i < self.src.len and self.src[i] == ':' and
            self.at(i + 1) != '=' and self.at(i + 1) != ':' and self.at(i + 1) != '>')
        {
            return .pcal_label;
        }
        return .pcal_ident;
    }

    fn scan_backslash(self: *Scanner, in_pcal: bool) !void {
        const start = self.pos;
        assert(self.src[start] == '\\');
        const next_ch = std.ascii.toLower(self.at(start + 1));
        const base: u8 = switch (next_ch) {
            'b' => 2,
            'o' => 8,
            'h' => 16,
            else => 0,
        };
        if (base != 0) {
            var end = start + 2;
            var ok = end < self.src.len and is_word(self.src[end]);
            while (end < self.src.len and is_word(self.src[end])) : (end += 1) {
                if ((std.fmt.charToDigit(self.src[end], base) catch null) == null) ok = false;
            }
            if (ok) {
                self.pos = end;
                try self.emit(.integer, start, end, in_pcal);
                return;
            }
        }
        self.pos = start + 1;
        while (self.pos < self.src.len and std.ascii.isAlphabetic(self.src[self.pos])) {
            self.pos += 1;
        }
        assert(self.pos > start + 1);
        try self.emit(.op, start, self.pos, in_pcal);
    }

    fn try_scan_step(self: *Scanner) !bool {
        const start = self.pos;
        assert(self.src[start] == '<');
        assert(start < self.src.len);
        var i = start + 1;
        switch (self.at(i)) {
            '*', '+' => i += 1,
            '0'...'9' => while (std.ascii.isDigit(self.at(i))) : (i += 1) {},
            else => return false,
        }
        if (self.at(i) != '>') return false;
        i += 1;
        while (is_word(self.at(i))) : (i += 1) {}
        while (self.at(i) == '.') : (i += 1) {}
        self.pos = i;
        try self.emit(.step, start, i, false);
        return true;
    }

    fn scan_unicode_or_bad(self: *Scanner, in_pcal: bool) !void {
        const start = self.pos;
        const b = self.src[start];
        assert(start < self.src.len);
        const seq_len: u32 = std.unicode.utf8ByteSequenceLength(b) catch 1;
        const step: u32 = if (start + seq_len <= self.src.len) seq_len else 1;
        self.pos += step;
        assert(self.pos > start);
        if (b >= 0x80 and step >= 2) {
            try self.emit(.op, start, self.pos, in_pcal);
        } else {
            try self.diags.append(self.gpa, .{
                .span = .{ .start = start, .end = self.pos },
                .code = "unexpected-char",
                .message = "Unexpected character",
            });
            try self.emit(.bad, start, self.pos, in_pcal);
        }
    }
};

const testing = std.testing;

test "tolerant lexer preserves comments, PlusCal tokens, and recovers from broken input" {
    const gpa = testing.allocator;
    const src =
        \\\* header comment
        \\---- MODULE M ----
        \\(* --algorithm M { variable x = 0; { a1: x := "unterminated
    ;
    var toks: std.ArrayList(Tok) = .empty;
    defer toks.deinit(gpa);
    var diags: std.ArrayList(LexDiag) = .empty;
    defer diags.deinit(gpa);
    try lex_tla(gpa, src, &toks, &diags);
    try testing.expect(toks.items.len > 10);
    try testing.expectEqual(TokKind.comment, toks.items[0].kind);
    try testing.expect(diags.items.len >= 2);
    var saw_pcal_kw = false;
    var saw_pcal_label = false;
    for (toks.items) |t| {
        if (t.kind == .pcal_kw) saw_pcal_kw = true;
        if (t.kind == .pcal_label) saw_pcal_label = true;
    }
    try testing.expect(saw_pcal_kw);
    try testing.expect(saw_pcal_label);
}
