const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");

pub const source_size_max: u32 = 16 * 1024 * 1024;
pub const TokenKind = enum(u8) { eof, ident, keyword, integer, string, op, sep, end, step };
pub const Mode = enum { tokens, module, module_file, config };

pub const Token = struct {
    kind: TokenKind,
    text: []const u8,
    line: u32,
    col: u32,
    col_end: u32,
    magnitude: u64 = 0,

    pub fn is(self: Token, text: []const u8) bool {
        assert(self.line > 0);
        assert(self.col_end >= self.col);
        return self.kind != .string and std.mem.eql(u8, self.text, text);
    }
};

const keywords = std.StaticStringMap(void).initComptime(.{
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

const aliases = std.StaticStringMap([]const u8).initComptime(.{
    .{ "\\land", "/\\" },
    .{ "\\lor", "\\/" },
    .{ "\\lnot", "~" },
    .{ "\\neg", "~" },
    .{ "\\equiv", "<=>" },
    .{ "#", "/=" },
    .{ "\\neq", "/=" },
    .{ "=<", "<=" },
    .{ "\\leq", "<=" },
    .{ "\\geq", ">=" },
    .{ "\\union", "\\cup" },
    .{ "\\intersect", "\\cap" },
    .{ "\\times", "\\X" },
    .{ "\\circ", "\\o" },
    .{ "(+)", "\\oplus" },
    .{ "(-)", "\\ominus" },
    .{ "(.)", "\\odot" },
    .{ "(/)", "\\oslash" },
    .{ "(\\X)", "\\otimes" },
    .{ "\\forall", "\\A" },
    .{ "\\exists", "\\E" },
    .{ "∧", "/\\" },
    .{ "∨", "\\/" },
    .{ "¬", "~" },
    .{ "∈", "\\in" },
    .{ "∉", "\\notin" },
    .{ "⇒", "=>" },
    .{ "≡", "<=>" },
    .{ "⇔", "<=>" },
    .{ "≠", "/=" },
    .{ "≤", "<=" },
    .{ "≥", ">=" },
    .{ "∪", "\\cup" },
    .{ "∩", "\\cap" },
    .{ "⊆", "\\subseteq" },
    .{ "×", "\\X" },
    .{ "∀", "\\A" },
    .{ "∃", "\\E" },
    .{ "□", "[]" },
    .{ "◇", "<>" },
    .{ "↦", "|->" },
    .{ "→", "->" },
    .{ "←", "<-" },
    .{ "≜", "==" },
    .{ "⟨", "<<" },
    .{ "⟩", ">>" },
    .{ "∘", "\\o" },
    .{ "÷", "\\div" },
    .{ "⊂", "\\subset" },
    .{ "⊃", "\\supset" },
    .{ "⊇", "\\supseteq" },
    .{ "↝", "~>" },
    .{ "‥", ".." },
    .{ "⋅", "\\cdot" },
    .{ "≺", "\\prec" },
    .{ "≻", "\\succ" },
    .{ "⪯", "\\preceq" },
    .{ "⪰", "\\succeq" },
    .{ "⊏", "\\sqsubset" },
    .{ "⊐", "\\sqsupset" },
    .{ "⊑", "\\sqsubseteq" },
    .{ "⊒", "\\sqsupseteq" },
    .{ "⊓", "\\sqcap" },
    .{ "⊔", "\\sqcup" },
    .{ "⊕", "\\oplus" },
    .{ "⊖", "\\ominus" },
    .{ "⊗", "\\otimes" },
    .{ "⊘", "\\oslash" },
    .{ "⊙", "\\odot" },
    .{ "≈", "\\approx" },
    .{ "≅", "\\cong" },
    .{ "≃", "\\simeq" },
    .{ "∼", "\\sim" },
    .{ "≍", "\\asymp" },
    .{ "≐", "\\doteq" },
    .{ "≪", "\\ll" },
    .{ "≫", "\\gg" },
    .{ "∝", "\\propto" },
    .{ "⊢", "|-" },
    .{ "⊣", "-|" },
    .{ "⊨", "|=" },
    .{ "⊎", "\\uplus" },
    .{ "⋆", "\\star" },
    .{ "◯", "\\bigcirc" },
});

const known_backslash_ops = std.StaticStringMap(void).initComptime(.{
    .{"\\A"},        .{"\\AA"},         .{"\\E"},      .{"\\EE"},       .{"\\X"},
    .{"\\o"},        .{"\\in"},         .{"\\notin"},  .{"\\cup"},      .{"\\cap"},
    .{"\\land"},     .{"\\lor"},        .{"\\lnot"},   .{"\\neg"},      .{"\\equiv"},
    .{"\\neq"},      .{"\\leq"},        .{"\\geq"},    .{"\\union"},    .{"\\intersect"},
    .{"\\times"},    .{"\\circ"},       .{"\\forall"}, .{"\\exists"},   .{"\\subseteq"},
    .{"\\subset"},   .{"\\supseteq"},   .{"\\supset"}, .{"\\div"},      .{"\\cdot"},
    .{"\\prec"},     .{"\\preceq"},     .{"\\succ"},   .{"\\succeq"},   .{"\\ll"},
    .{"\\gg"},       .{"\\sim"},        .{"\\simeq"},  .{"\\approx"},   .{"\\cong"},
    .{"\\doteq"},    .{"\\asymp"},      .{"\\propto"}, .{"\\sqsubset"}, .{"\\sqsubseteq"},
    .{"\\sqsupset"}, .{"\\sqsupseteq"}, .{"\\sqcap"},  .{"\\sqcup"},    .{"\\uplus"},
    .{"\\wr"},       .{"\\oplus"},      .{"\\ominus"}, .{"\\odot"},     .{"\\oslash"},
    .{"\\otimes"},   .{"\\bigcirc"},    .{"\\bullet"}, .{"\\star"},
});

// Match longer spellings before their prefixes.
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

/// Token images borrow source. The caller owns the returned token allocation.
pub fn lex(gpa: std.mem.Allocator, source: []const u8, mode: Mode) ![]Token {
    if (source.len > source_size_max) return error.SourceTooLarge;
    assert(source.len <= source_size_max);
    var scan: Scanner = .{ .source = source, .split_fairness = mode != .config };
    const framed = mode == .module or mode == .module_file;
    if (framed) try scan.seek_module();
    var tokens: std.ArrayList(Token) = .empty;
    defer tokens.deinit(gpa);
    var depth: u32 = 0;
    while (true) {
        const token = try scan.next();
        try tokens.append(gpa, token);
        if (token.kind == .eof) break;
        if (!framed) continue;
        if (token.kind == .sep and is_module_header(source[scan.offset..])) depth += 1;
        if (token.kind == .end and depth > 0) {
            depth -= 1;
            if (depth == 0) {
                if (mode == .module_file) {
                    try scan.seek_module();
                } else {
                    try tokens.append(gpa, scan.token(.eof, "", scan.col));
                    break;
                }
            }
        }
    }
    assert(tokens.items.len <= source.len + 1);
    assert(tokens.items[tokens.items.len - 1].kind == .eof);
    return tokens.toOwnedSlice(gpa);
}

fn is_module_header(after_dashes: []const u8) bool {
    assert(after_dashes.len <= source_size_max);
    const rest = std.mem.trimStart(u8, after_dashes, " \t");
    if (!std.mem.startsWith(u8, rest, "MODULE")) return false;
    assert(rest.len >= "MODULE".len);
    return rest.len == "MODULE".len or !word_byte(rest["MODULE".len]);
}

fn word_byte(byte: u8) bool {
    return std.ascii.isAlphanumeric(byte) or byte == '_';
}

const Scanner = struct {
    source: []const u8,
    split_fairness: bool,
    offset: u32 = 0,
    line: u32 = 1,
    col: u32 = 1,

    fn seek_module(self: *Scanner) !void {
        assert(self.offset <= self.source.len);
        assert(self.line > 0);
        while (self.offset < self.source.len) {
            self.skip_preamble_trivia();
            if (self.offset == self.source.len) return;
            if (self.starts("----")) {
                var end = self.offset + 4;
                while (self.at(end) == '-') end += 1;
                if (is_module_header(self.source[end..])) return;
                self.advance(end - self.offset);
            } else {
                self.advance(1);
            }
        }
    }

    fn skip_preamble_trivia(self: *Scanner) void {
        assert(self.offset <= self.source.len);
        assert(self.line > 0);
        while (self.offset < self.source.len) {
            const byte = self.at(self.offset);
            if (std.ascii.isWhitespace(byte)) {
                self.advance(1);
            } else if (self.starts("\\*")) {
                while (self.offset < self.source.len and self.at(self.offset) != '\n') {
                    self.advance(1);
                }
            } else if (self.starts("(*")) {
                const save_off = self.offset;
                const save_line = self.line;
                const save_col = self.col;
                self.skip_block() catch {
                    self.offset = save_off;
                    self.line = save_line;
                    self.col = save_col;
                    self.advance(2);
                };
            } else break;
        }
    }

    fn at(self: *const Scanner, index: u32) u8 {
        assert(self.offset <= self.source.len);
        assert(index <= source_size_max + 1);
        return if (index < self.source.len) self.source[index] else 0;
    }

    fn starts(self: *const Scanner, prefix: []const u8) bool {
        assert(self.offset <= self.source.len);
        assert(prefix.len > 0);
        return std.mem.startsWith(u8, self.source[self.offset..], prefix);
    }

    fn advance(self: *Scanner, len: u32) void {
        assert(len > 0);
        assert(self.offset + len <= self.source.len);
        for (self.source[self.offset..][0..len]) |byte| {
            switch (byte) {
                '\n' => {
                    self.line += 1;
                    self.col = 1;
                },
                '\t' => self.col += 8 - (self.col - 1) % 8,
                else => {
                    // TLC columns count UTF-16 code units.
                    if (byte & 0xC0 != 0x80) self.col += if (byte >= 0xF0) @as(u32, 2) else 1;
                },
            }
        }
        self.offset += len;
    }

    fn skip_trivia(self: *Scanner) !void {
        assert(self.col > 0);
        assert(self.line > 0);
        while (self.offset < self.source.len) {
            const byte = self.at(self.offset);
            if (std.ascii.isWhitespace(byte)) {
                self.advance(1);
            } else if (self.starts("\\*")) {
                while (self.offset < self.source.len and self.at(self.offset) != '\n') {
                    self.advance(1);
                }
            } else if (self.starts("(*")) {
                try self.skip_block();
            } else break;
        }
    }

    fn skip_block(self: *Scanner) !void {
        assert(self.starts("(*"));
        self.advance(2);
        var depth: u32 = 1;
        while (depth > 0 and self.offset < self.source.len) {
            if (self.starts("(*")) {
                depth += 1;
                self.advance(2);
            } else if (self.starts("*)")) {
                depth -= 1;
                self.advance(2);
            } else {
                self.advance(1);
            }
        }
        if (depth != 0) return error.UnterminatedComment;
        assert(self.offset <= self.source.len);
    }

    fn token(self: *const Scanner, kind: TokenKind, image: []const u8, col: u32) Token {
        assert(col > 0);
        assert(self.col >= col);
        return .{
            .kind = kind,
            .text = image,
            .line = self.line,
            .col = col,
            .col_end = if (kind == .eof) self.col else self.col - 1,
        };
    }

    fn next(self: *Scanner) !Token {
        try self.skip_trivia();
        const col = self.col;
        const start = self.offset;
        assert(col > 0);
        assert(start <= self.source.len);
        if (start == self.source.len) return self.token(.eof, "", col);
        const byte = self.at(start);
        if (self.starts("----") or self.starts("====")) {
            while (self.at(self.offset) == byte) self.advance(1);
            if (byte == '-') return self.token(.sep, "----", col);
            return self.token(.end, "====", col);
        }
        if (byte == '"') return self.scan_string(col);
        if (word_byte(byte)) return self.scan_word(col);
        if (byte == '\\' and std.ascii.isAlphabetic(self.at(start + 1))) {
            return self.scan_backslash(col);
        }
        if (byte == '<') {
            if (self.scan_step(col)) |step| return step;
        }
        for (&symbols) |symbol| {
            if (!self.starts(symbol)) continue;
            self.advance(@intCast(symbol.len));
            return self.token(.op, aliases.get(symbol) orelse symbol, col);
        }
        const len = std.unicode.utf8ByteSequenceLength(byte) catch return error.InvalidToken;
        if (start + len > self.source.len) return error.InvalidToken;
        const symbol = aliases.get(self.source[start..][0..len]) orelse return error.InvalidToken;
        self.advance(len);
        if (std.mem.eql(u8, symbol, ">>") and self.at(self.offset) == '_') {
            self.advance(1);
            return self.token(.op, ">>_", col);
        }
        return self.token(.op, symbol, col);
    }

    fn scan_string(self: *Scanner, col: u32) !Token {
        assert(self.at(self.offset) == '"');
        assert(self.col == col);
        self.advance(1);
        const start = self.offset;
        while (self.offset < self.source.len) {
            const byte = self.at(self.offset);
            if (byte == '"') {
                const image = self.source[start..self.offset];
                self.advance(1);
                return self.token(.string, image, col);
            }
            if (byte == '\n' or byte == '\r') break;
            if (byte == '\\') {
                self.advance(1);
                if (self.offset == self.source.len) break;
                if (self.at(self.offset) == '\n' or self.at(self.offset) == '\r') break;
            }
            self.advance(1);
        }
        return error.UnterminatedString;
    }

    fn scan_word(self: *Scanner, col: u32) !Token {
        const start = self.offset;
        assert(word_byte(self.at(start)));
        assert(self.col == col);
        if (self.split_fairness and (self.starts("WF_") or self.starts("SF_"))) {
            self.advance(3);
            return self.token(.keyword, self.source[start..self.offset], col);
        }
        var numeric = true;
        while (word_byte(self.at(self.offset))) {
            numeric = numeric and std.ascii.isDigit(self.at(self.offset));
            self.advance(1);
        }
        const image = self.source[start..self.offset];
        if (numeric) return self.number(col, image, 10);
        if (std.mem.eql(u8, image, "_")) return self.token(.op, image, col);
        return self.token(if (keywords.has(image)) .keyword else .ident, image, col);
    }

    fn number(self: *const Scanner, col: u32, image: []const u8, base: u8) !Token {
        assert(image.len > 0);
        assert(base >= 2);
        var value = self.token(.integer, image, col);
        // Accumulate digits explicitly so Zig-specific integer syntax is never accepted. A
        // literal past u64 saturates: it is still a literal (TLC rejects it as "a number this
        // big" when it processes the spec, not as a syntax error), and every consumer bounds it.
        for (image) |byte| {
            const digit = std.fmt.charToDigit(byte, base) catch return error.InvalidInteger;
            const shifted = std.math.mul(u64, value.magnitude, base) catch magnitude_max;
            value.magnitude = std.math.add(u64, shifted, digit) catch magnitude_max;
        }
        assert(value.magnitude > 0 or std.mem.allEqual(u8, image, '0'));
        return value;
    }

    fn scan_backslash(self: *Scanner, col: u32) !Token {
        const start = self.offset;
        assert(self.at(start) == '\\');
        assert(self.col == col);
        const base: u8 = switch (std.ascii.toLower(self.at(start + 1))) {
            'b' => 2,
            'o' => 8,
            'h' => 16,
            else => 0,
        };
        if (base != 0) {
            var end = start + 2;
            var all_digits = end < self.source.len and word_byte(self.at(end));
            while (end < self.source.len and word_byte(self.at(end))) : (end += 1) {
                if ((std.fmt.charToDigit(self.at(end), base) catch null) == null) {
                    all_digits = false;
                }
            }
            if (all_digits) {
                self.advance(2);
                const digits = self.offset;
                self.advance(end - digits);
                return self.number(col, self.source[digits..self.offset], base);
            }
        }
        var end = start + 1;
        while (end < self.source.len and std.ascii.isAlphabetic(self.at(end))) : (end += 1) {}
        const full = self.source[start..end];
        var chosen = full;
        if (!known_backslash_ops.has(full)) {
            var k = full.len;
            while (k > 2) : (k -= 1) {
                const prefix = full[0 .. k - 1];
                if (known_backslash_ops.has(prefix)) {
                    chosen = prefix;
                    break;
                }
            }
        }
        self.advance(@intCast(chosen.len));
        return self.token(.op, aliases.get(chosen) orelse chosen, col);
    }

    fn scan_step(self: *Scanner, col: u32) ?Token {
        assert(self.at(self.offset) == '<');
        assert(self.col == col);
        const start = self.offset;
        var end = start + 1;
        switch (self.at(end)) {
            '*', '+' => end += 1,
            '0'...'9' => while (std.ascii.isDigit(self.at(end))) : (end += 1) {},
            else => return null,
        }
        if (self.at(end) != '>') return null;
        end += 1;
        while (word_byte(self.at(end))) end += 1;
        while (self.at(end) == '.') end += 1;
        self.advance(end - start);
        return self.token(.step, self.source[start..end], col);
    }
};

pub fn decode_string(
    gpa: std.mem.Allocator,
    pool: *intern.StringPool,
    tok: Token,
) !intern.StrId {
    assert(tok.kind == .string);
    assert(tok.text.len <= source_size_max);
    if (std.mem.indexOfScalar(u8, tok.text, '\\') == null) return pool.intern(gpa, tok.text);
    const buffer = try gpa.alloc(u8, tok.text.len);
    defer gpa.free(buffer);
    var src: u32 = 0;
    var dst: u32 = 0;
    while (src < tok.text.len) : (src += 1) {
        var byte = tok.text[src];
        if (byte == '\\') {
            src += 1;
            assert(src < tok.text.len);
            byte = switch (tok.text[src]) {
                'n' => '\n',
                't' => '\t',
                'r' => '\r',
                'f' => '\x0c',
                else => tok.text[src],
            };
        }
        buffer[dst] = byte;
        dst += 1;
    }
    return pool.intern(gpa, buffer[0..dst]);
}

/// The value a saturated integer token keeps (see `Scanner.number`).
pub const magnitude_max: u64 = std.math.maxInt(u64);

/// A TLA+ integer literal as written (unary minus is an operator, except for `-2^63`), saturated
/// to i64. Literals outside TLC's `-2147483648..2147483647` are kept so that `ModelEnv` rejects
/// them, wherever they occur, with TLC's "TLC can't handle a number this big." (exit 255).
pub fn literal_integer(token: Token, negative: bool) i64 {
    assert(token.kind == .integer);
    assert(token.text.len > 0);
    const limit: u64 = @as(u64, std.math.maxInt(i64)) + 1;
    if (negative and token.magnitude == limit) return std.math.minInt(i64);
    if (token.magnitude >= limit) return std.math.maxInt(i64);
    const value: i64 = @intCast(token.magnitude);
    return if (negative) -value else value;
}

pub fn signed_integer(token: Token, negative: bool) !i64 {
    assert(token.kind == .integer);
    assert(token.text.len > 0);
    const limit: u64 = if (negative) @as(u64, std.math.maxInt(i64)) + 1 else std.math.maxInt(i64);
    if (token.magnitude > limit) return error.IntegerOverflow;
    if (negative and token.magnitude == limit) return std.math.minInt(i64);
    const value: i64 = @intCast(token.magnitude);
    return if (negative) -value else value;
}

pub const fixtures = [_][]const u8{
    "../formal-verification/models/Pipeline36/Pipeline36",
    "../formal-verification/models/Commit/Commit",
    "../formal-verification/models/GameOfLife/GameOfLife",
    "../formal-verification/models/Philosophers/Philosophers",
    "../formal-verification/models/Queue/Queue",
    "../formal-verification/models/Store/Store",
    "../formal-verification/bench/adversarial/AdvBitpackPopGrid",
    "../formal-verification/bench/adversarial/AdvConstraintInv",
    "../formal-verification/bench/adversarial/AdvDynTypeChange",
    "../formal-verification/bench/adversarial/AdvExceptOutOfDomain",
    "../formal-verification/bench/adversarial/AdvFilterMembership",
    "../formal-verification/bench/adversarial/AdvImpureInv",
    "../formal-verification/bench/adversarial/AdvLivenessFairness",
    "../formal-verification/bench/adversarial/AdvPackedLiveFairness",
    "../formal-verification/bench/adversarial/AdvQuantLicmShortCircuit",
    "../formal-verification/bench/adversarial/AdvRecursiveMemo",
    "../formal-verification/bench/adversarial/AdvShortCircuit",
    "../formal-verification/bench/adversarial/AdvSignedDomain",
    "../formal-verification/bench/adversarial/AdvSubsetIdentity",
    "../formal-verification/bench/adversarial/AdvSymmetryViewConstraint",
    "../formal-verification/bench/adversarial/AdvUnchanged36",
    "../formal-verification/bench/adversarial/AdvWideDomain",
};

test "lex all official and adversarial modules" {
    const gpa = std.testing.allocator;
    const probe = fixtures[0] ++ ".tla";
    std.Io.Dir.cwd().access(std.testing.io, probe, .{}) catch return error.SkipZigTest;
    inline for (fixtures) |base| {
        const source = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            base ++ ".tla",
            gpa,
            .limited(source_size_max),
        );
        defer gpa.free(source);
        const tokens = lex(gpa, source, .module) catch |err| {
            std.debug.print("{s}: {s}\n", .{ base, @errorName(err) });
            return err;
        };
        defer gpa.free(tokens);
        try std.testing.expectEqual(.sep, tokens[0].kind);
        try std.testing.expectEqual(.end, tokens[tokens.len - 2].kind);
    }
}

test "tab columns, nested comments, aliases, and integer bases" {
    const gpa = std.testing.allocator;
    const tokens = try lex(gpa, "(* (* x *) *)\n\t/\\ x \\union \\b11 \\o11 \\hF \\* y", .tokens);
    defer gpa.free(tokens);
    try std.testing.expectEqual(@as(u32, 2), tokens[0].line);
    try std.testing.expectEqual(@as(u32, 9), tokens[0].col);
    try std.testing.expect(tokens[2].is("\\cup"));
    try std.testing.expectEqual(@as(u64, 3), tokens[3].magnitude);
    try std.testing.expectEqual(@as(u64, 9), tokens[4].magnitude);
    try std.testing.expectEqual(@as(u64, 15), tokens[5].magnitude);
    try std.testing.expectError(error.UnterminatedString, lex(gpa, "\"one", .tokens));
    const big = try lex(gpa, "9223372036854775808 850884247036052841491", .tokens);
    defer gpa.free(big);
    try std.testing.expectEqual(@as(u64, 1) << 63, big[0].magnitude);
    try std.testing.expectEqual(magnitude_max, big[1].magnitude);
    try std.testing.expectEqual(@as(i64, std.math.maxInt(i64)), literal_integer(big[1], false));
    try std.testing.expectEqual(@as(i64, std.math.minInt(i64)), literal_integer(big[0], true));
    try std.testing.expectError(error.IntegerOverflow, signed_integer(big[1], false));
    try std.testing.expectError(error.UnterminatedComment, lex(gpa, "(* (* *)", .tokens));
}

test "module framing ignores header text in comments and trailing prose" {
    const gpa = std.testing.allocator;
    const tokens = try lex(gpa,
        \\(* ---- MODULE Ignored ---- *)
        \\\* ---- MODULE AlsoIgnored ----
        \\---- MODULE Outer ----
        \\---- MODULE Inner ----
        \\====
        \\====
        \\This prose contains invalid source @ `
    , .module);
    defer gpa.free(tokens);
    try std.testing.expectEqualStrings("Outer", tokens[2].text);
    try std.testing.expectEqual(@as(u32, 3), tokens[0].line);
    try std.testing.expectEqual(.end, tokens[tokens.len - 3].kind);
    try std.testing.expectEqual(.end, tokens[tokens.len - 2].kind);
    try std.testing.expectEqual(.eof, tokens[tokens.len - 1].kind);

    // Unclosed `(*` preamble lines before `---- MODULE` are ignored as free-form prose.
    const preamble_tokens = try lex(gpa,
        \\(* Licensed to the Apache Software Foundation
        \\(* under one or more agreements.
        \\---- MODULE PreambleOk ----
        \\X == 1
        \\====
    , .module);
    defer gpa.free(preamble_tokens);
    try std.testing.expectEqualStrings("PreambleOk", preamble_tokens[2].text);
}
