//! Renders TLA+ token spans, replacing free PlusCal identifiers with their current values.
const ast = @import("ast.zig");
const lx = @import("lexer.zig");
const std = @import("std");
const syntax = @import("parser.zig");
const Text = @import("emit.zig").Text;
const assert = std.debug.assert;
const Error = lx.Error;
const continuation_indent = 24;

pub const Name = struct { name: []const u8, value: []const u8 };
const Shadow = struct { token: usize, first: usize, end: usize };

pub fn format(a: lx.Allocator, x: ast.Expr, names: []const Name) Error![]const u8 {
    assert(x.len <= lx.source_max);
    assert(names.len <= lx.source_max);
    if (x.len == 0) return "defaultInitValue";
    if (x.len == 1) return find_name(names, x[0]) orelse x[0].text;
    var t: Text = .{ .a = a };
    try write(&t, x, names, true);
    return t.bytes.items;
}

pub fn write(t: *Text, x: ast.Expr, names: []const Name, wrap: bool) Error!void {
    assert(x.len > 0);
    assert(x.len <= lx.source_max);
    const multi = x[0].line != x[x.len - 1].line;
    if (wrap) try t.put("(");
    const pad: usize = if (wrap) continuation_indent else 0;
    if (multi) try t.indent(pad + x[0].col);
    const shadows = if (names.len == 0) &.{} else try scope(t.a, x);
    for (x, 0..) |token, i| {
        if (i > 0) try space(t, x[i - 1], token, pad);
        const value = if (token.identifier() and !field(x, i) and !shadowed(x, i, shadows))
            find_name(names, token)
        else
            null;
        try t.put(value orelse token.text);
    }
    if (multi) try t.indent(pad);
    if (wrap) try t.put(")");
}

fn find_name(names: []const Name, t: lx.Token) ?[]const u8 {
    assert(t.text.len > 0);
    assert(names.len <= lx.source_max);
    var j = names.len;
    while (j > 0) {
        j -= 1;
        if (t.is(names[j].name)) return names[j].value;
    }
    return null;
}

fn space(t: *Text, prior: lx.Token, next: lx.Token, pad: usize) Error!void {
    assert(prior.text.len > 0);
    assert(next.text.len > 0);
    if (next.line > prior.line) return t.indent(pad + next.col);
    if (next.line == prior.line and next.col == prior.col + prior.text.len) return;
    const next_is_sub = next.is("[") or next.is("(") or next.is(".") or next.is("'");
    if (next_is_sub or prior.is(".") or prior.is("!") or next.is("!")) return;
    try t.put(" ");
}

pub fn field(x: ast.Expr, i: usize) bool {
    assert(i < x.len);
    assert(x[i].text.len != 0);
    if (i > 0 and (x[i - 1].is(".") or x[i - 1].is("!"))) return true;
    if (i == 0 or i + 1 == x.len) return false;
    const starts_field = x[i - 1].is("[") or x[i - 1].is(",");
    return starts_field and (x[i + 1].is("|->") or x[i + 1].is(":"));
}

pub fn shadowed(x: ast.Expr, i: usize, bounds: []const Shadow) bool {
    assert(i < x.len);
    assert(x[i].text.len > 0);
    for (bounds) |b| {
        if (i == b.token or (i >= b.first and i < b.end and x[i].is(x[b.token].text))) return true;
    }
    return false;
}

pub fn scope(a: lx.Allocator, x: ast.Expr) Error![]const Shadow {
    assert(x.len > 0);
    assert(x.len <= lx.source_max);
    var bounds: std.ArrayList(Shadow) = .empty;
    for (x[0 .. x.len - 1], 0..) |t, i| {
        if (t.is("\\E") or t.is("\\A") or t.is("CHOOSE") or t.is("LAMBDA")) {
            try headers(a, x, &bounds, i + 1, null);
        } else if (t.is("[")) {
            if (is_binder(x, i + 1) and top_token(x, i + 1, "|->") != null) {
                try headers(a, x, &bounds, i + 1, null);
            }
        } else if (t.is("{")) {
            if (top_token(x, i + 1, ":")) |colon| {
                if (is_binder(x, i + 1)) {
                    try headers(a, x, &bounds, i + 1, null);
                } else if (is_binder(x, colon + 1)) {
                    try headers(a, x, &bounds, colon + 1, i + 1);
                }
            }
        }
    }
    return bounds.items;
}

fn is_binder(x: ast.Expr, start: usize) bool {
    assert(start <= x.len);
    assert(x.len > 0);
    var i = start;
    while (i + 1 < x.len and x[i].identifier()) : (i += 2) {
        if (x[i + 1].is("\\in")) return true;
        if (!x[i + 1].is(",")) break;
    }
    return false;
}

fn headers(
    a: lx.Allocator,
    x: ast.Expr,
    bounds: *std.ArrayList(Shadow),
    start: usize,
    image: ?usize,
) Error!void {
    assert(start > 0);
    assert(start < x.len);
    assert(bounds.items.len <= x.len);
    const end = region_end(x, start, false);
    const before = bounds.items.len;
    var pos = start;
    while (pos < end and x[pos].identifier()) {
        const token = pos;
        pos += 1;
        if (pos < end and x[pos].is("\\in")) pos = region_end(x[0..end], pos + 1, true);
        try bounds.append(a, .{ .token = token, .first = 0, .end = 0 });
        if (pos == end or !x[pos].is(",")) break;
        pos += 1;
    }
    for (bounds.items[before..]) |*b| {
        b.first = image orelse @min(pos + 1, end);
        b.end = if (image != null) start - 1 else scope_end(x, b.first);
    }
}

fn top_token(x: ast.Expr, start: usize, match: []const u8) ?usize {
    assert(start <= x.len);
    assert(match.len > 0);
    var depth: usize = 0;
    for (x[start..], start..) |t, i| {
        if (depth == 0 and t.is(match)) return i;
        if (syntax.opener(t) != null) depth += 1;
        if (syntax.closer(t) != null) {
            if (depth == 0) break;
            depth -= 1;
        }
    }
    return null;
}

fn scope_end(x: ast.Expr, start: usize) usize {
    assert(start <= x.len);
    assert(x.len <= lx.source_max);
    var depth: usize = 0;
    var header: usize = 0;
    for (x[start..], start..) |t, i| {
        if (depth == 0) {
            if (t.is(",") and header == 0) return i;
            if (t.is("\\E") or t.is("\\A") or t.is("CHOOSE") or t.is("LAMBDA")) header += 1;
            if (t.is(":") and header != 0) header -= 1;
        }
        if (syntax.opener(t) != null) depth += 1;
        if (syntax.closer(t) != null) {
            if (depth == 0) return i;
            depth -= 1;
        }
    }
    return x.len;
}

fn region_end(x: ast.Expr, start: usize, comma: bool) usize {
    assert(start <= x.len);
    assert(x.len <= lx.source_max);
    var depth: usize = 0;
    for (x[start..], start..) |t, i| {
        if (depth == 0 and (t.is(":") or t.is("|->") or (comma and t.is(",")))) return i;
        if (syntax.opener(t) != null) depth += 1;
        if (syntax.closer(t) != null) {
            if (depth == 0) return i;
            depth -= 1;
        }
    }
    return x.len;
}
