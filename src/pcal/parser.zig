//! Iterative statement parser. TLA+ expressions are preserved as token spans.
const ast = @import("ast.zig");
const lx = @import("lexer.zig");
const std = @import("std");
const assert = std.debug.assert;
const eq = std.mem.eql;
const Error = lx.Error;

const Mode = enum { single, brace, pascal };
const Kind = enum { root, group, conditional, choice, loop, with };
const Frame = struct {
    body: ast.Id,
    mode: Mode,
    kind: Kind,
    stmt: ast.Id = ast.none,
    root_end: []const u8 = "",
};

const Parser = struct {
    tokens: []const lx.Token,
    pos: usize = 0,
    c: bool = false,
    m: ast.Algorithm,
    frames: std.ArrayList(Frame) = .empty,

    fn peek(p: *const Parser, offset: usize) lx.Token {
        assert(p.pos <= p.tokens.len);
        assert(offset <= 2);
        return if (offset >= p.tokens.len - p.pos) .{ .text = "" } else p.tokens[p.pos + offset];
    }

    fn take(p: *Parser, text: []const u8) bool {
        assert(text.len != 0);
        assert(p.pos <= p.tokens.len);
        if (!p.peek(0).is(text)) return false;
        p.pos += 1;
        return true;
    }

    fn need(p: *Parser, text: []const u8) Error!void {
        assert(text.len > 0);
        const start = p.pos;
        if (!p.take(text)) return error.UnexpectedToken;
        assert(p.pos == start + 1);
    }

    fn name(p: *Parser) Error![]const u8 {
        const t = p.peek(0);
        if (!t.identifier()) return error.UnexpectedToken;
        assert(t.text.len > 0);
        assert(p.pos < p.tokens.len);
        p.pos += 1;
        return t.text;
    }

    fn expression(p: *Parser, stops: []const []const u8) Error!ast.Expr {
        assert(stops.len > 0);
        assert(p.pos <= p.tokens.len);
        const start = p.pos;
        var delimiters: [lx.nested_max]u8 = undefined;
        var depth: usize = 0;
        var quantifiers: usize = 0;
        while (p.pos < p.tokens.len) : (p.pos += 1) {
            const t = p.peek(0);
            if (depth == 0) {
                if (quantifiers == 0 and is_stop(t, stops)) {
                    if (!t.is("{") or (p.pos > start and ends_operand(p.tokens[p.pos - 1]))) {
                        break;
                    }
                }
                if (t.is("\\E") or t.is("\\A")) quantifiers += 1;
                if (t.is(":") and quantifiers > 0) quantifiers -= 1;
            }
            if (opener(t)) |d| {
                if (depth == delimiters.len) return error.NestingLimit;
                delimiters[depth] = d;
                depth += 1;
            } else if (closer(t)) |d| {
                if (depth == 0 or delimiters[depth - 1] != d) return error.InvalidExpression;
                depth -= 1;
            }
        }
        if (depth != 0 or quantifiers != 0 or p.pos == start) return error.InvalidExpression;
        return p.tokens[start..p.pos];
    }

    fn binding(p: *Parser, stops: []const []const u8) Error!ast.Binding {
        assert(stops.len != 0);
        assert(p.pos <= p.tokens.len);
        const tok = p.peek(0);
        const n = try p.name();
        if (p.take("=")) return .{
            .name = n,
            .expr = try p.expression(stops),
            .line = tok.line,
            .col = tok.col,
        };
        if (p.take("\\in")) return .{
            .name = n,
            .expr = try p.expression(stops),
            .member = true,
            .line = tok.line,
            .col = tok.col,
        };
        return .{ .name = n, .line = tok.line, .col = tok.col };
    }

    fn bindings(p: *Parser, stops: []const []const u8) Error![]const ast.Binding {
        assert(stops.len > 1);
        assert(eq(u8, stops[0], ","));
        var list: std.ArrayList(ast.Binding) = .empty;
        while (p.pos < p.tokens.len) {
            try list.append(p.m.a, try p.binding(stops));
            if (!p.take(",") and !p.take(";")) break;
        }
        if (list.items.len == 0) return error.UnexpectedToken;
        return list.items;
    }

    fn variables(p: *Parser) Error![]const ast.Binding {
        assert(p.pos <= p.tokens.len);
        if (!p.take("variables") and !p.take("variable")) return &.{};
        var list: std.ArrayList(ast.Binding) = .empty;
        while (p.pos < p.tokens.len) {
            try list.append(p.m.a, try p.binding(&var_stops));
            if (p.take(",") or p.take(";")) {
                if (!is_stop(p.peek(0), &after_vars)) continue;
            } else if (!is_stop(p.peek(0), &after_vars)) {
                return error.UnexpectedToken;
            }
            break;
        }
        if (list.items.len == 0) return error.UnexpectedToken;
        assert(list.items.len > 0);
        return list.items;
    }

    const Params = struct { names: [][]const u8, values: []ast.Expr };

    fn params(p: *Parser, procedure: bool) Error!Params {
        assert(p.pos <= p.tokens.len);
        try p.need("(");
        var names: std.ArrayList([]const u8) = .empty;
        var values: std.ArrayList(ast.Expr) = .empty;
        if (!p.peek(0).is(")")) {
            while (p.pos < p.tokens.len) {
                const ident = try p.name();
                const val = if (procedure and p.take("="))
                    try p.expression(&.{ ",", ")" })
                else
                    &.{};
                try names.append(p.m.a, ident);
                try values.append(p.m.a, val);
                if (!p.take(",")) break;
            }
        }
        try p.need(")");
        assert(names.items.len == values.items.len);
        return .{ .names = names.items, .values = values.items };
    }

    fn invoke(p: *Parser) Error!ast.Invoke {
        assert(p.pos <= p.tokens.len);
        const n = try p.name();
        assert(n.len > 0);
        try p.need("(");
        var args: std.ArrayList(ast.Expr) = .empty;
        if (!p.peek(0).is(")")) {
            while (p.pos < p.tokens.len) {
                try args.append(p.m.a, try p.expression(&.{ ",", ")" }));
                if (!p.take(",")) break;
            }
        }
        try p.need(")");
        return .{ .name = n, .args = args.items };
    }

    fn definitions(p: *Parser) Error!ast.Expr {
        assert(p.pos <= p.tokens.len);
        try p.need("define");
        const brace = p.take("{");
        const stop = if (brace) "}" else "end";
        const result = if (p.peek(0).is(stop)) &.{} else try p.expression(&.{stop});
        try p.need(stop);
        if (!brace) try p.need("define");
        _ = p.take(";");
        assert(result.len <= p.tokens.len);
        return result;
    }

    fn process(p: *Parser, fairness: ast.Fair) Error!ast.Owner {
        assert(p.pos <= p.tokens.len);
        const start_tok = p.peek(0);
        const paren = p.take("(");
        const stops: []const []const u8 = if (paren) &.{")"} else &.{
            "variables", "variable", "begin", "{",
        };
        const domain = try p.binding(stops);
        if (domain.expr.len == 0) return error.InvalidExpression;
        if (paren) try p.need(")");
        const vars = try p.variables();
        const body_id = try p.body("process", true);
        assert(body_id < p.m.blocks.items.len);
        return .{
            .name = domain.name,
            .domain = domain.expr,
            .member = domain.member,
            .vars = vars,
            .body = body_id,
            .fair = fairness,
            .line = if (domain.line != 0) domain.line else start_tok.line,
            .col = if (domain.line != 0) domain.col else start_tok.col,
        };
    }

    fn routine(p: *Parser, procedure: bool) Error!ast.Owner {
        assert(p.pos <= p.tokens.len);
        const name_tok = p.peek(0);
        const n = try p.name();
        const parameters = try p.params(procedure);
        const vars = if (procedure) try p.variables() else &.{};
        const body_id = try p.body(if (procedure) "procedure" else "macro", true);
        assert(body_id < p.m.blocks.items.len);
        return .{
            .name = n,
            .vars = vars,
            .params = parameters.names,
            .param_values = parameters.values,
            .body = body_id,
            .line = name_tok.line,
            .col = name_tok.col,
        };
    }

    fn body(p: *Parser, end: []const u8, consume_begin: bool) Error!ast.Id {
        assert(p.frames.items.len == 0);
        assert(end.len > 0);
        if (consume_begin) try p.need(if (p.c) "{" else "begin");
        const b = try p.m.block();
        try p.push(.{
            .body = b,
            .mode = if (p.c) .brace else .pascal,
            .kind = .root,
            .root_end = end,
        });
        while (p.frames.items.len != 0) {
            const f = p.frames.getLast();
            if (p.is_end(f)) {
                try p.finish(f);
            } else if (!p.take(";")) {
                try p.statement(f.body);
            }
        }
        if (p.m.blocks.items[b].items.len == 0) return error.MissingStatement;
        return b;
    }

    fn push(p: *Parser, frame: Frame) Error!void {
        assert(frame.body < p.m.blocks.items.len);
        assert(frame.kind == .root or frame.stmt < p.m.statements.items.len);
        if (p.frames.items.len == lx.nested_max) return error.NestingLimit;
        try p.frames.append(p.m.a, frame);
    }

    fn is_end(p: *const Parser, f: Frame) bool {
        assert(f.body < p.m.blocks.items.len);
        assert(f.mode != .pascal or !p.c);
        return switch (f.mode) {
            .single => p.m.blocks.items[f.body].items.len != 0,
            .brace => p.peek(0).is("}"),
            .pascal => p.peek(0).is("end") or switch (f.kind) {
                .conditional => is_stop(p.peek(0), &.{ "elsif", "else" }),
                .choice => p.peek(0).is("or"),
                else => false,
            },
        };
    }

    fn finish(p: *Parser, f: Frame) Error!void {
        assert(p.frames.items.len != 0);
        assert(f.body < p.m.blocks.items.len);
        if (f.mode == .brace) try p.need("}");
        if (p.c and f.kind != .root) _ = p.take(";");
        switch (f.kind) {
            .conditional, .choice => if (try p.another_branch(f)) return,
            else => {},
        }
        if (f.mode == .pascal) {
            try p.need("end");
            try p.need(switch (f.kind) {
                .root => f.root_end,
                .conditional => "if",
                .choice => "either",
                .loop => "while",
                .with => "with",
                .group => unreachable,
            });
        }
        if (f.kind == .choice and p.m.statements.items[f.stmt].op.branch.items.len < 2) {
            return error.MissingStatement;
        }
        _ = p.frames.pop();
        _ = p.take(";");
    }

    fn another_branch(p: *Parser, f: Frame) Error!bool {
        assert(f.kind == .conditional or f.kind == .choice);
        assert(f.stmt < p.m.statements.items.len);
        const branches = &p.m.statements.items[f.stmt].op.branch;
        const test_expr = if (f.kind == .choice) blk: {
            if (!p.take("or")) return false;
            break :blk &.{};
        } else if (p.take("elsif")) blk: {
            if (branches.getLast().test_expr.len == 0) return error.UnexpectedToken;
            break :blk try p.condition("then");
        } else if (p.take("else")) blk: {
            if (branches.getLast().test_expr.len == 0) return error.UnexpectedToken;
            break :blk &.{};
        } else return false;
        const b = try p.m.block();
        try branches.append(p.m.a, .{ .test_expr = test_expr, .body = b });
        const mode = p.sub_mode();
        p.frames.items[p.frames.items.len - 1] = .{
            .body = b,
            .mode = mode,
            .kind = f.kind,
            .stmt = f.stmt,
        };
        return true;
    }

    fn sub_mode(p: *Parser) Mode {
        assert(p.pos <= p.tokens.len);
        if (!p.c) return .pascal;
        const begin = p.peek(0);
        const brace = p.take("{");
        assert(brace == begin.is("{"));
        return if (brace) .brace else .single;
    }

    fn condition(p: *Parser, keyword: []const u8) Error!ast.Expr {
        assert(keyword.len > 0);
        assert(p.pos <= p.tokens.len);
        if (p.c) try p.need("(");
        const stop = if (p.c) ")" else keyword;
        const e = try p.expression(&.{stop});
        try p.need(stop);
        return e;
    }

    fn label(p: *Parser) Error!ast.Label {
        assert(p.pos <= p.tokens.len);
        if (!p.peek(0).identifier() or !p.peek(1).is(":")) return .{};
        const tok = p.peek(0);
        const n = try p.name();
        try p.need(":");
        assert(n.len != 0);
        const modifier: @FieldType(ast.Label, "modifier") =
            if (p.take("+")) .plus else if (p.take("-")) .minus else .none;
        return .{ .name = n, .modifier = modifier, .line = tok.line, .col = tok.col };
    }

    fn statement(p: *Parser, parent: ast.Id) Error!void {
        assert(parent < p.m.blocks.items.len);
        assert(p.pos <= p.tokens.len);
        const l = try p.label();
        const t = p.peek(0);
        if (is_stop(t, &.{ "if", "either", "while", "with", "{" })) {
            return p.compound(parent, l, t);
        }
        const op = try p.simple(t);
        _ = p.take(";");
        _ = try p.m.append(parent, .{
            .label = l,
            .op = op,
            .line = if (l.line != 0) l.line else t.line,
            .col = if (l.line != 0) l.col else t.col,
        });
    }

    fn compound(p: *Parser, parent: ast.Id, l: ast.Label, t: lx.Token) Error!void {
        assert(parent < p.m.blocks.items.len);
        assert(t.text.len != 0);
        const b = try p.m.block();
        var kind: Kind = undefined;
        var op: ast.Operation = undefined;
        if (t.is("{")) {
            if (!p.c) return error.UnexpectedToken;
            kind = .group;
            op = .{ .group = b };
        } else if (p.take("while")) {
            kind = .loop;
            op = .{ .loop = .{ .body = b, .test_expr = try p.condition("do") } };
        } else if (p.take("with")) {
            kind = .with;
            op = .{ .with = .{ .body = b, .bindings = try p.with_bindings() } };
        } else {
            const is_if = p.take("if");
            if (!is_if) try p.need("either");
            const test_expr = if (is_if) try p.condition("then") else &.{};
            var branches: std.ArrayList(ast.Branch) = .empty;
            try branches.append(p.m.a, .{ .test_expr = test_expr, .body = b });
            kind = if (is_if) .conditional else .choice;
            op = .{ .branch = branches };
        }
        const stmt = try p.m.append(parent, .{
            .label = l,
            .op = op,
            .line = if (l.line != 0) l.line else t.line,
            .col = if (l.line != 0) l.col else t.col,
        });
        try p.push(.{ .body = b, .mode = p.sub_mode(), .kind = kind, .stmt = stmt });
    }

    fn with_bindings(p: *Parser) Error![]const ast.Binding {
        assert(p.pos <= p.tokens.len);
        const paren = p.take("(");
        const stop = if (paren) ")" else "do";
        const bindings_ = try p.bindings(&.{ ",", ";", stop });
        try p.need(stop);
        if (paren and !p.c) try p.need("do");
        for (bindings_) |b| if (b.expr.len == 0) return error.InvalidExpression;
        assert(bindings_.len != 0);
        return bindings_;
    }

    fn simple(p: *Parser, t: lx.Token) Error!ast.Operation {
        assert(p.pos <= p.tokens.len);
        if (t.text.len == 0) return error.UnexpectedToken;
        if (p.take("skip")) return .skip;
        if (p.take("return")) return .ret;
        if (p.take("goto")) return .{ .jump = try p.jump_target() };
        if (p.take("call")) return .{ .call = try p.call() };
        if (p.take("await") or p.take("when")) return .{ .guard = try p.expression(stmt_stops) };
        if (p.take("assert")) return .{ .assertion = try p.expression(stmt_stops) };
        if (p.take("print")) return .{ .print = try p.expression(stmt_stops) };
        if (!t.identifier()) return error.UnexpectedToken;
        assert(p.pos < p.tokens.len);
        if (p.peek(1).is("(")) return .{ .invoke = try p.invoke() };
        return .{ .assign = try p.assignments() };
    }

    fn jump_target(p: *Parser) Error![]const u8 {
        assert(p.pos <= p.tokens.len);
        const t = p.peek(0);
        if (p.take("\"Done\"")) return "Done";
        const label_name = try p.name();
        assert(t.is(label_name));
        return label_name;
    }

    fn call(p: *Parser) Error!ast.Invoke {
        assert(p.pos <= p.tokens.len);
        var invocation = try p.invoke();
        assert(invocation.name.len != 0);
        _ = p.take(";");
        if (p.take("return")) invocation.continuation = .ret;
        if (invocation.continuation == .next and p.take("goto")) {
            invocation.continuation = .{ .jump = try p.jump_target() };
        }
        return invocation;
    }

    fn assignments(p: *Parser) Error![]const ast.Assignment {
        assert(p.pos < p.tokens.len);
        assert(p.peek(0).identifier());
        var list: std.ArrayList(ast.Assignment) = .empty;
        while (p.pos < p.tokens.len) {
            const lhs = try p.expression(&.{ ":=", ";", "}" });
            try p.need(":=");
            const rhs = try p.expression(stmt_stops);
            try list.append(p.m.a, .{ .lhs = lhs, .rhs = rhs });
            if (!p.take("||")) break;
        }
        return list.items;
    }

    fn owners(p: *Parser) Error!void {
        assert(p.m.name.len > 0);
        assert(p.frames.items.len == 0);
        while (p.pos < p.tokens.len) {
            if (p.peek(0).is("define")) {
                if (p.m.definitions.len > 0) return error.DuplicateName;
                p.m.definitions = try p.definitions();
            } else if (p.take("macro")) {
                try p.m.macros.append(p.m.a, try p.routine(false));
            } else if (p.take("procedure")) {
                try p.m.procedures.append(p.m.a, try p.routine(true));
            } else if (is_stop(p.peek(0), &.{ "process", "fair" })) {
                const fair: ast.Fair =
                    if (!p.take("fair")) .none else if (p.take("+")) .strong else .weak;
                try p.need("process");
                try p.m.processes.append(p.m.a, try p.process(fair));
            } else break;
        }
    }
};

const after_vars = [_][]const u8{ "begin", "{", "define", "macro", "procedure", "process", "fair" };
const var_stops = [_][]const u8{ ",", ";" } ++ after_vars;

fn ends_operand(t: lx.Token) bool {
    assert(t.text.len > 0);
    assert(t.text.len <= lx.source_max);
    if (t.identifier()) return !is_stop(t, &.{ "THEN", "ELSE", "IN", "UNION", "SUBSET", "DOMAIN" });
    return closer(t) != null or std.ascii.isDigit(t.text[0]) or t.text[0] == '"' or t.is("'");
}

const stmt_stops = &.{ ";", "}", "end", "else", "elsif", "or", "||" };

pub fn opener(t: lx.Token) ?u8 {
    assert(t.text.len <= lx.source_max);
    assert(t.line != 0 or t.col == 0);
    if (t.is("(")) return '(';
    if (t.is("[")) return '[';
    if (t.is("{")) return '{';
    if (t.is("<<")) return '<';
    return null;
}

pub fn closer(t: lx.Token) ?u8 {
    assert(t.text.len <= lx.source_max);
    assert(t.line != 0 or t.col == 0);
    if (t.is(")")) return '(';
    if (t.is("]")) return '[';
    if (t.is("}")) return '{';
    if (t.is(">>")) return '<';
    return null;
}

fn is_stop(t: lx.Token, stops: []const []const u8) bool {
    assert(stops.len != 0);
    assert(stops.len < 32);
    for (stops) |stop| if (t.is(stop)) return true;
    return false;
}

pub fn parse(a: lx.Allocator, tokens: []const lx.Token) Error!ast.Algorithm {
    assert(tokens.len <= lx.source_max);
    var p: Parser = .{ .tokens = tokens, .m = .{ .a = a } };
    const head_tok = p.peek(0);
    p.m.line = head_tok.line;
    p.m.col = head_tok.col;
    p.m.fair = p.take("--fair");
    try p.need(if (p.m.fair) "algorithm" else "--algorithm");
    p.m.name = try p.name();
    p.c = p.take("{");
    p.m.variables = try p.variables();
    try p.owners();
    assert(p.frames.items.len == 0);
    if (p.m.processes.items.len == 0) {
        if (!p.c or p.peek(0).is("{")) {
            p.m.main = try p.body("algorithm", true);
            if (p.c) try p.need("}");
        } else {
            p.m.main = try p.body("algorithm", false);
        }
    } else if (p.c) {
        try p.need("}");
    } else {
        try p.need("end");
        try p.need("algorithm");
    }
    return p.m;
}
