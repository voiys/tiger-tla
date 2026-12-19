//! TLC's print format for pool values (`ValuePool.format_value`), split out of `value.zig`.
//!
//! The walk is iterative: (`FmtKind`, payload) pairs wait on `ValuePool.fmt_stack`, pushed in
//! reverse so they pop in print order. Nothing here enumerates a set: a derived set prints its
//! elements only when `ensure` has cached them already.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const StrId = value.StrId;
const Error = value.Error;
const none = value.none;
const truncate_list = value.truncate_list;

const Tok = enum(u32) {
    lbrace,
    rbrace,
    comma,
    ltup,
    rtup,
    lbrack,
    rbrack,
    maps,
    lparen,
    rparen,
    atat,
    colon_gt,
    arrow,
    subset_kw,
    seq_kw,
    times,
    colon,
    ksubset_kw,
    ksubset_mid,
    cup_kw,
    cap_kw,
    diff_kw,
    union_kw,
    filter_kw,
    lazy_kw,
};

const tok_text = [_][]const u8{
    "{",
    "}",
    ", ",
    "<<",
    ">>",
    "[",
    "]",
    " |-> ",
    "(",
    ")",
    " @@ ",
    " :> ",
    " -> ",
    "SUBSET ",
    "Seq(",
    " \\X ",
    ": ",
    "{s \\in SUBSET (",
    ") : Cardinality(s) = ",
    " \\cup ",
    " \\cap ",
    " \\ ",
    "UNION ",
    "{x \\in ",
    "<lazy function>",
};

comptime {
    assert(tok_text.len == @typeInfo(Tok).@"enum".field_names.len);
}

const FmtKind = enum(u32) { val, tok, field, int };

fn fmt_push(self: *ValuePool, kind: FmtKind, payload: u32) Error!void {
    assert(self.consistent());
    assert(self.fmt_stack.items.len % 2 == 0);
    try self.fmt_stack.append(self.gpa, @backingInt(kind));
    try self.fmt_stack.append(self.gpa, payload);
}

fn fmt_tok(self: *ValuePool, t: Tok) Error!void {
    comptime assert(@typeInfo(Tok).@"enum".field_names.len == tok_text.len);
    assert(self.consistent());
    assert(self.fmt_stack.items.len % 2 == 0);
    return fmt_push(self, .tok, @backingInt(t));
}

/// Appends `v` in TLC's print format. Lazy sets print in their lazy form; a derived set
/// (\cup, \cap, \, UNION) prints its elements when they have been enumerated already.
pub fn format_value(self: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(v != none);
    assert(self.fmt_stack.items.len % 2 == 0);
    const base = self.fmt_stack.items.len;
    defer truncate_list(&self.fmt_stack, base);
    try fmt_push(self, .val, v);
    while (self.fmt_stack.items.len > base) {
        const len = self.fmt_stack.items.len;
        const kind: FmtKind = @fromBackingInt(@intCast(self.fmt_stack.items[len - 2]));
        const p = self.fmt_stack.items[len - 1];
        truncate_list(&self.fmt_stack, len - 2);
        switch (kind) {
            .tok => try out.appendSlice(self.gpa, tok_text[p]),
            .field => try fmt_field(self, p, out),
            .int => try out.print(self.gpa, "{d}", .{p}),
            .val => try fmt_value_step(self, p, out),
        }
    }
    assert(self.fmt_stack.items.len == base);
}

fn fmt_field(self: *ValuePool, s: StrId, out: *std.ArrayList(u8)) Error!void {
    assert(s != intern.invalid_id);
    const text = self.strings.get(s);
    assert(text.len <= std.math.maxInt(u32));
    if (is_ident(text)) return out.appendSlice(self.gpa, text);
    try fmt_string(self.gpa, text, out);
}

pub fn is_ident(s: []const u8) bool {
    assert(s.len <= std.math.maxInt(u32));
    var alpha = false;
    for (s) |c| {
        if (!std.ascii.isAlphanumeric(c) and c != '_') return false;
        if (std.ascii.isAlphabetic(c)) alpha = true;
    }
    return alpha;
}

pub fn fmt_string(gpa: std.mem.Allocator, s: []const u8, out: *std.ArrayList(u8)) Error!void {
    assert(s.len <= std.math.maxInt(u32));
    const start = out.items.len;
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '"' => try out.appendSlice(gpa, "\\\""),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            0x0c => try out.appendSlice(gpa, "\\f"),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
    assert(out.items.len >= start + s.len + 2);
}

/// Pushes the kids of `x` from `start` (count of them) separated by `sep`, last first.
fn fmt_push_list(self: *ValuePool, x: ValueId, start: u32, count: u32, sep: Tok) Error!void {
    assert(x != none);
    assert(start + count <= ValuePool.kid_slots(self.get(x)));
    var k: u32 = count;
    while (k > 0) {
        k -= 1;
        try fmt_push(self, .val, self.kid(x, start + k));
        if (k > 0) try fmt_tok(self, sep);
    }
}

fn fmt_value_step(self: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(v != none);
    assert(self.consistent());
    const e = self.get(v);
    const gpa = self.gpa;
    switch (e.tag) {
        .undef => try out.appendSlice(gpa, "<undefined>"),
        .int_v => try out.print(gpa, "{d}", .{e.i}),
        .bool_v => try out.appendSlice(gpa, if (e.i != 0) "TRUE" else "FALSE"),
        .str_v => try fmt_string(gpa, self.strings.get(e.a), out),
        .model_v => try out.appendSlice(gpa, self.strings.get(e.a)),
        .tuple => {
            try fmt_tok(self, .rtup);
            try fmt_push_list(self, v, 0, e.n, .comma);
            try fmt_tok(self, .ltup);
        },
        .record => try fmt_record(self, v),
        .fcn => try fmt_fcn(self, v),
        .lazy_fcn => try out.appendSlice(gpa, "<lazy function>"),
        else => try fmt_set(self, v, out),
    }
}

const PairFmt = struct { open: Tok, close: Tok, link: Tok, sep: Tok, key: FmtKind };

fn fmt_record(self: *ValuePool, v: ValueId) Error!void {
    assert(v != none);
    assert(self.get(v).tag == .record);
    try fmt_pairs(self, v, .{
        .open = .lbrack,
        .close = .rbrack,
        .link = .maps,
        .sep = .comma,
        .key = .field,
    });
}

/// Queues the `key link value` pairs of `v` (kids `0..n` keys, `n..2n` values) in
/// reverse between the `open`/`close` tokens, separated by `sep`.
fn fmt_pairs(self: *ValuePool, v: ValueId, shape: PairFmt) Error!void {
    assert(v != none);
    const e = self.get(v);
    assert(e.tag == .record or e.tag == .fcn or e.tag == .rec_set);
    try fmt_tok(self, shape.close);
    var k: u32 = e.n;
    while (k > 0) {
        k -= 1;
        try fmt_push(self, .val, self.kid(v, e.n + k));
        try fmt_tok(self, shape.link);
        try fmt_push(self, shape.key, self.kid(v, k));
        if (k > 0) try fmt_tok(self, shape.sep);
    }
    try fmt_tok(self, shape.open);
}

fn fmt_fcn(self: *ValuePool, v: ValueId) Error!void {
    assert(v != none);
    assert(self.get(v).tag == .fcn);
    try fmt_pairs(self, v, .{
        .open = .lparen,
        .close = .rparen,
        .link = .colon_gt,
        .sep = .atat,
        .key = .val,
    });
}

fn fmt_set(self: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(v != none);
    const e = self.get(v);
    assert(ValuePool.is_set_tag(e.tag));
    const gpa = self.gpa;
    switch (e.tag) {
        .set_enum => try fmt_enum(self, v),
        .interval => try out.print(gpa, "{d}..{d}", .{ e.i, self.interval_hi(v) }),
        .subset => {
            try fmt_push(self, .val, e.a);
            try fmt_tok(self, .subset_kw);
        },
        .fcn_set => {
            if (self.known_size(e.a) == 0) return out.appendSlice(gpa, "{<<>>}");
            if (self.known_size(v) == 0) return out.appendSlice(gpa, "{}");
            try fmt_tok(self, .rbrack);
            try fmt_push(self, .val, e.b);
            try fmt_tok(self, .arrow);
            try fmt_push(self, .val, e.a);
            try fmt_tok(self, .lbrack);
        },
        .rec_set => {
            if (self.known_size(v) == 0) return out.appendSlice(gpa, "{}");
            try fmt_rec_set(self, v);
        },
        .cross => {
            if (self.known_size(v) == 0) return out.appendSlice(gpa, "{}");
            try fmt_tok(self, .rparen);
            try fmt_push_list(self, v, 0, e.n, .times);
            try fmt_tok(self, .lparen);
        },
        .seq_set => {
            try fmt_tok(self, .rparen);
            try fmt_push(self, .val, e.a);
            try fmt_tok(self, .seq_kw);
        },
        .k_subset => try fmt_k_subset(self, v, out),
        .inf_nat => try out.appendSlice(gpa, "Nat"),
        .inf_int => try out.appendSlice(gpa, "Int"),
        .inf_real => try out.appendSlice(gpa, "Real"),
        .inf_string => try out.appendSlice(gpa, "STRING"),
        .any_set => try out.appendSlice(gpa, "Any"),
        else => try fmt_derived(self, v),
    }
}

fn fmt_enum(self: *ValuePool, v: ValueId) Error!void {
    assert(v != none);
    const e = self.get(v);
    assert(e.tag == .set_enum);
    const target = if (e.b != 0 and self.cached_enum(v) != none) self.cached_enum(v) else v;
    try fmt_tok(self, .rbrace);
    try fmt_push_list(self, target, 0, self.get(target).n, .comma);
    try fmt_tok(self, .lbrace);
}

fn fmt_rec_set(self: *ValuePool, v: ValueId) Error!void {
    assert(v != none);
    assert(self.get(v).tag == .rec_set);
    try fmt_pairs(self, v, .{
        .open = .lbrack,
        .close = .rbrack,
        .link = .colon,
        .sep = .comma,
        .key = .field,
    });
}

fn fmt_k_subset(self: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
    assert(v != none);
    const e = self.get(v);
    assert(e.tag == .k_subset);
    if (e.b == 0) return out.appendSlice(self.gpa, "{{}}");
    if (self.known_size(v) == 0) return out.appendSlice(self.gpa, "{}");
    try fmt_tok(self, .rbrace);
    try fmt_push(self, .int, e.b);
    try fmt_tok(self, .ksubset_mid);
    try fmt_push(self, .val, e.a);
    try fmt_tok(self, .ksubset_kw);
}

fn fmt_derived(self: *ValuePool, v: ValueId) Error!void {
    assert(v != none);
    const e = self.get(v);
    assert(ValuePool.is_derived(e.tag));
    const c = self.cached_enum(v);
    if (c != none) return fmt_enum(self, c);
    switch (e.tag) {
        .cup, .cap, .diff => {
            const t: Tok = switch (e.tag) {
                .cup => .cup_kw,
                .cap => .cap_kw,
                else => .diff_kw,
            };
            try fmt_push(self, .val, e.b);
            try fmt_tok(self, t);
            try fmt_push(self, .val, e.a);
        },
        .union_set => {
            try fmt_tok(self, .rbrace);
            try fmt_push_list(self, v, 0, e.n, .comma);
            try fmt_tok(self, .lbrace);
            try fmt_tok(self, .union_kw);
        },
        else => {
            try fmt_tok(self, .rbrace);
            try fmt_push(self, .val, e.a);
            try fmt_tok(self, .filter_kw);
        },
    }
}
