//! Snowcat type-expression lexing (`TypeLexer`), the `parse_type_expr` entry point and
//! iterative `$alias` resolution.

const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const Allocator = std.mem.Allocator;

const typecheck = @import("typecheck.zig");
const typecheck_annot = @import("typecheck_annot.zig");
const typecheck_parser = @import("typecheck_parser.zig");
const typecheck_store = @import("typecheck_store.zig");
const typecheck_unify = @import("typecheck_unify.zig");

const TypeId = typecheck.TypeId;
const none_type = typecheck.none_type;
const steps_max = typecheck_store.steps_max;
const Diagnostic = typecheck.Diagnostic;
const TypeStore = typecheck_store.TypeStore;
const skip_to_eol = typecheck_annot.skip_to_eol;
const is_ident_start = typecheck_annot.is_ident_start;
const is_ident_cont = typecheck_annot.is_ident_cont;
const AliasEntry = typecheck_parser.AliasEntry;
const TypeParser = typecheck_parser.TypeParser;
const add_diag = typecheck_unify.add_diag;

// ============================================================ Snowcat TS 1.2 Type Parser

pub const TypeTokKind = enum(u8) {
    ident,
    alias_ref,
    arrow,
    fat_arrow,
    l_tup,
    r_tup,
    l_row,
    r_row,
    lparen,
    rparen,
    lbrack,
    rbrack,
    lbrace,
    rbrace,
    pipe,
    comma,
    colon,
    eof,
    invalid,
};

pub const TypeTok = struct {
    kind: TypeTokKind,
    text: []const u8,
    pos: usize,
};

const TypeLexer = struct {
    src: []const u8,
    pos: usize = 0,

    pub fn next(self: *TypeLexer) TypeTok {
        assert(self.pos <= self.src.len);
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                self.pos += 1;
            } else if (c == '/' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '/') {
                self.pos = skip_to_eol(self.src, self.pos + 2);
            } else {
                break;
            }
        }
        if (self.pos >= self.src.len) return .{ .kind = .eof, .text = "", .pos = self.pos };
        const start = self.pos;
        const c = self.src[start];
        if (self.pos + 1 < self.src.len) {
            const c2 = self.src[start + 1];
            const two: ?TypeTokKind = if (c == '-' and c2 == '>')
                .arrow
            else if (c == '=' and c2 == '>')
                .fat_arrow
            else if (c == '<' and c2 == '<')
                .l_tup
            else if (c == '>' and c2 == '>')
                .r_tup
            else if (c == '(' and c2 == '|')
                .l_row
            else if (c == '|' and c2 == ')')
                .r_row
            else
                null;
            if (two) |k| {
                self.pos += 2;
                return .{ .kind = k, .text = self.src[start..self.pos], .pos = start };
            }
        }
        if (c == '$') {
            self.pos += 1;
            const id_start = self.pos;
            while (self.pos < self.src.len and is_ident_cont(self.src[self.pos])) {
                self.pos += 1;
            }
            if (self.pos == id_start) return .{ .kind = .invalid, .text = "$", .pos = start };
            return .{ .kind = .alias_ref, .text = self.src[id_start..self.pos], .pos = start };
        }
        if (is_ident_start(c)) {
            while (self.pos < self.src.len and is_ident_cont(self.src[self.pos])) {
                self.pos += 1;
            }
            return .{ .kind = .ident, .text = self.src[start..self.pos], .pos = start };
        }
        self.pos += 1;
        const single: TypeTokKind = switch (c) {
            '(' => .lparen,
            ')' => .rparen,
            '[' => .lbrack,
            ']' => .rbrack,
            '{' => .lbrace,
            '}' => .rbrace,
            '|' => .pipe,
            ',' => .comma,
            ':' => .colon,
            else => .invalid,
        };
        assert(self.pos == start + 1);
        return .{ .kind = single, .text = self.src[start..self.pos], .pos = start };
    }
};

pub fn is_all_upper_ident(s: []const u8) bool {
    assert(s.len > 0);
    var has_upper = false;
    for (s) |c| {
        if (c >= 'a' and c <= 'z') return false;
        if (c >= 'A' and c <= 'Z') has_upper = true;
    }
    assert(s.len < 1 << 20);
    return has_upper;
}

fn lex_type_tokens(gpa: Allocator, text: []const u8) !std.ArrayList(TypeTok) {
    assert(text.len <= 1 << 20);
    var lex: TypeLexer = .{ .src = text };
    var out: std.ArrayList(TypeTok) = .empty;
    errdefer out.deinit(gpa);
    var steps: u32 = 0;
    while (steps < steps_max) : (steps += 1) {
        const tok = lex.next();
        try out.append(gpa, tok);
        if (tok.kind == .eof) break;
    }
    assert(out.items.len > 0);
    assert(out.items[out.items.len - 1].kind == .eof);
    return out;
}

pub fn parse_type_expr(
    gpa: Allocator,
    strings: *intern.StringPool,
    ts: *TypeStore,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
    text: []const u8,
    line: u32,
    col: u32,
) !TypeId {
    assert(line >= 1);
    assert(col >= 1);
    var toks = try lex_type_tokens(gpa, text);
    defer toks.deinit(gpa);
    var tp: TypeParser = .{
        .gpa = gpa,
        .strings = strings,
        .ts = ts,
        .aliases = aliases,
        .diags = diags,
        .base_line = line,
        .base_col = col,
        .toks = toks.items,
    };
    return tp.parse_root() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.BadTypeSyntax => {
            try add_diag(
                gpa,
                diags,
                .bad_annotation,
                line,
                col,
                "Invalid Snowcat type syntax: '{s}'.",
                .{text},
            );
            return ts.add(gpa, .any);
        },
    };
}

/// Resolves all `@typeAlias:` definitions in topological order without recursion,
/// detecting cyclic aliases and undeclared alias references.
pub fn resolve_all_aliases(
    gpa: Allocator,
    strings: *intern.StringPool,
    ts: *TypeStore,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
) !void {
    assert(aliases.count() <= 1 << 16);
    var keys: std.ArrayList([]const u8) = .empty;
    defer keys.deinit(gpa);
    var it = aliases.keyIterator();
    while (it.next()) |k| try keys.append(gpa, k.*);

    var stack: std.ArrayList([]const u8) = .empty;
    defer stack.deinit(gpa);
    for (keys.items) |root_key| {
        if (aliases.get(root_key).?.state == .done) continue;
        try stack.append(gpa, root_key);
        var guard: u32 = 0;
        while (stack.items.len > 0) : (guard += 1) {
            assert(guard < steps_max);
            const cur = stack.items[stack.items.len - 1];
            const entry = aliases.getPtr(cur).?;
            if (entry.state == .done) {
                _ = stack.pop();
                continue;
            }
            entry.state = .visiting;
            const pushed = try push_alias_deps(gpa, entry.raw, aliases, diags, entry, &stack);
            if (pushed) continue;
            entry.resolved = try parse_type_expr(
                gpa,
                strings,
                ts,
                aliases,
                diags,
                entry.raw,
                entry.line,
                entry.col,
            );
            entry.state = .done;
            _ = stack.pop();
        }
    }
    assert(stack.items.len == 0);
}

fn push_alias_deps(
    gpa: Allocator,
    raw: []const u8,
    aliases: *std.StringHashMapUnmanaged(AliasEntry),
    diags: *std.ArrayList(Diagnostic),
    owner: *const AliasEntry,
    stack: *std.ArrayList([]const u8),
) !bool {
    assert(owner.line >= 1);
    var toks = try lex_type_tokens(gpa, raw);
    defer toks.deinit(gpa);
    var pushed = false;
    for (toks.items) |tok| {
        const dep_name: ?[]const u8 = if (tok.kind == .alias_ref)
            tok.text
        else if (tok.kind == .ident and is_all_upper_ident(tok.text) and
            aliases.contains(tok.text))
            tok.text
        else
            null;
        const dn = dep_name orelse continue;
        const dep = aliases.getPtr(dn) orelse continue;
        if (dep.state == .unvisited) {
            try stack.append(gpa, dn);
            pushed = true;
        } else if (dep.state == .visiting) {
            try add_diag(
                gpa,
                diags,
                .cyclic_alias,
                owner.line,
                owner.col,
                "Cyclic type alias reference to '${s}'.",
                .{dn},
            );
            dep.resolved = none_type;
            dep.state = .done;
        }
    }
    assert(stack.items.len <= 1 << 16);
    return pushed;
}
