//! Flattens statement groups and expands macro invocations with an explicit work stack.
const ast = @import("ast.zig");
const expr = @import("expr.zig");
const lx = @import("lexer.zig");
const std = @import("std");
const syntax = @import("parser.zig");
const assert = std.debug.assert;
const eq = std.mem.eql;
const Error = lx.Error;
const macro_max = 64;
const work_max = 1 << 20;

const Formal = struct { name: []const u8, value: ast.Expr };
const Frame = struct {
    source: ast.Id,
    dest: ast.Id,
    context: []const Formal = &.{},
    macro: ast.Id = ast.none,
    label: ast.Label = .{},
    start: usize = 0,
    pos: usize = 0,
};

const Expander = struct {
    m: *ast.Algorithm,
    stack: std.ArrayList(Frame) = .empty,

    fn root(e: *Expander, source: ast.Id) Error!ast.Id {
        assert(e.stack.items.len == 0);
        assert(source < e.m.blocks.items.len);
        const dest = try e.m.block();
        try e.push(.{ .source = source, .dest = dest });
        while (e.stack.items.len > 0) {
            const f = e.stack.items[e.stack.items.len - 1];
            const body = e.m.blocks.items[f.source].items;
            if (f.pos == body.len) {
                try e.finish(f);
            } else {
                e.stack.items[e.stack.items.len - 1].pos += 1;
                try e.step(e.m.statements.items[body[f.pos]], f);
            }
        }
        return dest;
    }

    fn push(e: *Expander, f: Frame) Error!void {
        assert(f.source < e.m.blocks.items.len);
        assert(f.dest < e.m.blocks.items.len);
        if (e.stack.items.len >= lx.nested_max * 2) return error.NestingLimit;
        try e.stack.append(e.m.a, f);
    }

    fn finish(e: *Expander, f: Frame) Error!void {
        assert(e.stack.items.len != 0);
        const body = e.m.blocks.items[f.dest].items;
        assert(f.start <= body.len);
        if (f.label.name.len != 0) {
            if (f.start == body.len) return error.MissingStatement;
            const s = &e.m.statements.items[body[f.start]];
            if (s.label.name.len != 0) return error.DuplicateName;
            s.label = f.label;
        }
        _ = e.stack.pop();
    }

    fn step(e: *Expander, s: ast.Statement, f: Frame) Error!void {
        assert(f.dest < e.m.blocks.items.len);
        assert(f.source != f.dest);
        if (e.m.statements.items.len >= work_max) return error.TranslationLimit;
        if (s.op == .invoke) return e.expand_call(s, f);
        if (s.op == .group) return e.push(.{
            .source = s.op.group,
            .dest = f.dest,
            .context = f.context,
            .label = s.label,
            .start = e.m.blocks.items[f.dest].items.len,
        });
        const op: ast.Operation = switch (s.op) {
            .branch => .{ .branch = try e.branch(s.op.branch, f.context) },
            .loop => .{ .loop = .{
                .body = try e.child(s.op.loop.body, f.context),
                .test_expr = try substitute(e.m.a, s.op.loop.test_expr, f.context, false),
            } },
            .with => try e.with(s.op.with.bindings, s.op.with.body, f.context),
            .assign => .{ .assign = try e.assign(s.op.assign, f.context) },
            .guard => |x| .{ .guard = try substitute(e.m.a, x, f.context, false) },
            .assertion => |x| .{ .assertion = try substitute(e.m.a, x, f.context, false) },
            .print => |x| .{ .print = try substitute(e.m.a, x, f.context, false) },
            .call => |x| .{ .call = .{
                .name = x.name,
                .args = try e.args(x.args, f.context, false),
                .continuation = x.continuation,
            } },
            .skip, .jump, .ret => s.op,
            .group, .invoke => unreachable,
        };
        _ = try e.m.append(f.dest, .{ .label = s.label, .op = op, .line = s.line, .col = s.col });
    }

    fn child(e: *Expander, id: ast.Id, context: []const Formal) Error!ast.Id {
        assert(id < e.m.blocks.items.len);
        const dest = try e.m.block();
        assert(dest != id);
        try e.push(.{ .source = id, .dest = dest, .context = context });
        return dest;
    }

    fn branch(
        e: *Expander,
        branches: std.ArrayList(ast.Branch),
        context: []const Formal,
    ) Error!std.ArrayList(ast.Branch) {
        assert(branches.items.len > 0);
        assert(e.stack.items.len > 0);
        var out: std.ArrayList(ast.Branch) = .empty;
        for (branches.items) |b| try out.append(e.m.a, .{
            .body = try e.child(b.body, context),
            .test_expr = try substitute(e.m.a, b.test_expr, context, false),
        });
        return out;
    }

    fn with(
        e: *Expander,
        binds: []const ast.Binding,
        body: ast.Id,
        ctx: []const Formal,
    ) Error!ast.Operation {
        assert(binds.len > 0);
        assert(body < e.m.blocks.items.len);
        if (ctx.len == 0) {
            return .{ .with = .{ .bindings = binds, .body = try e.child(body, ctx) } };
        }
        var scopes: std.ArrayList(Formal) = .empty;
        try scopes.appendSlice(e.m.a, ctx);
        const bindings = try e.m.a.dupe(ast.Binding, binds);
        for (bindings) |*b| {
            b.expr = try substitute(e.m.a, b.expr, scopes.items, false);
            try scopes.append(e.m.a, .{ .name = b.name, .value = &.{} });
        }
        return .{ .with = .{ .bindings = bindings, .body = try e.child(body, scopes.items) } };
    }

    fn assign(
        e: *Expander,
        all: []const ast.Assignment,
        ctx: []const Formal,
    ) Error![]const ast.Assignment {
        assert(all.len > 0);
        assert(e.stack.items.len > 0);
        if (ctx.len == 0) return all;
        const result = try e.m.a.dupe(ast.Assignment, all);
        for (result) |*s| {
            s.lhs = try substitute(e.m.a, s.lhs, ctx, true);
            s.rhs = try substitute(e.m.a, s.rhs, ctx, false);
        }
        return result;
    }

    fn args(
        e: *Expander,
        all: []const ast.Expr,
        ctx: []const Formal,
        lvalues: bool,
    ) Error![]const ast.Expr {
        assert(all.len <= lx.source_max);
        assert(e.stack.items.len > 0);
        if (ctx.len == 0) return all;
        const result = try e.m.a.dupe(ast.Expr, all);
        for (result) |*x| x.* = try substitute(e.m.a, x.*, ctx, lvalues and assignment_target(x.*));
        return result;
    }

    fn expand_call(e: *Expander, stmt: ast.Statement, caller: Frame) Error!void {
        assert(stmt.op == .invoke);
        assert(caller.dest < e.m.blocks.items.len);
        const invocation = stmt.op.invoke;
        const id = find_owner(e.m.macros.items, invocation.name) orelse return error.UnknownMacro;
        const decl = e.m.macros.items[id];
        if (decl.params.len != invocation.args.len) return error.WrongArgumentCount;
        var depth: usize = 0;
        for (e.stack.items) |f| {
            if (f.macro == id) return error.MacroCycle;
            if (f.macro != ast.none) depth += 1;
        }
        if (depth >= macro_max) return error.NestingLimit;
        const actuals = try e.args(invocation.args, caller.context, true);
        const ctx = try e.m.a.alloc(Formal, actuals.len);
        for (ctx, decl.params, actuals) |*formal, name, actual| {
            formal.* = .{ .name = name, .value = actual };
        }
        try e.push(.{
            .source = decl.body,
            .dest = caller.dest,
            .context = ctx,
            .macro = id,
            .label = stmt.label,
            .start = e.m.blocks.items[caller.dest].items.len,
        });
    }
};

fn find_formal(ctx: []const Formal, t: lx.Token) ast.Expr {
    assert(ctx.len <= lx.source_max);
    assert(t.text.len > 0);
    var i = ctx.len;
    while (i > 0) {
        i -= 1;
        if (t.is(ctx[i].name)) return ctx[i].value;
    }
    return &.{};
}

fn substitute(a: lx.Allocator, x: ast.Expr, ctx: []const Formal, lvalue: bool) Error!ast.Expr {
    assert(x.len <= lx.source_max);
    assert(ctx.len <= lx.source_max);
    if (ctx.len == 0 or x.len == 0) return x;
    var out: std.ArrayList(lx.Token) = .empty;
    const shadows = try expr.scope(a, x);
    for (x, 0..) |token, i| {
        const actual = if (token.identifier() and !expr.field(x, i) and
            !expr.shadowed(x, i, shadows)) find_formal(ctx, token) else &.{};
        if (actual.len == 0) {
            try out.append(a, token);
            continue;
        }
        const wrap = (i != 0 or !lvalue) and actual.len > 1;
        if (wrap) try out.append(a, .{ .text = "(", .line = token.line, .col = token.col });
        for (actual) |part| {
            if (out.items.len >= lx.source_max) return error.TranslationLimit;
            try out.append(a, .{ .text = part.text, .line = token.line, .col = token.col });
        }
        if (wrap) try out.append(a, .{ .text = ")", .line = token.line, .col = token.col });
    }
    return out.items;
}

fn assignment_target(x: ast.Expr) bool {
    assert(x.len > 0);
    assert(x.len <= lx.source_max);
    if (!x[0].identifier()) return false;
    var i: usize = 1;
    var depth: usize = 0;
    while (i < x.len) : (i += 1) {
        if (depth == 0) {
            if (x[i].is(".") and i + 1 < x.len and x[i + 1].identifier()) {
                i += 1;
                continue;
            }
            if (!x[i].is("[")) return false;
        }
        if (syntax.opener(x[i]) != null) depth += 1;
        if (syntax.closer(x[i]) != null) depth -= 1;
    }
    return depth == 0;
}

pub fn find_owner(owners: []const ast.Owner, name: []const u8) ?ast.Id {
    assert(name.len != 0);
    assert(owners.len <= lx.source_max);
    for (owners, 0..) |o, i| if (eq(u8, o.name, name)) return i;
    return null;
}

fn validate_owners(owners: []const ast.Owner) Error!void {
    assert(owners.len <= work_max);
    for (owners, 0..) |o, i| {
        assert(o.name.len > 0);
        if (find_owner(owners[0..i], o.name) != null) return error.DuplicateName;
        for (o.params, 0..) |name, j| {
            for (o.params[0..j]) |prior| if (eq(u8, prior, name)) return error.DuplicateName;
        }
    }
}

pub fn expand(m: *ast.Algorithm) Error!void {
    assert(m.name.len != 0);
    assert(m.main != ast.none or m.processes.items.len != 0);
    try validate_owners(m.macros.items);
    try validate_owners(m.procedures.items);
    try validate_owners(m.processes.items);
    var e: Expander = .{ .m = m };
    if (m.main != ast.none) m.main = try e.root(m.main);
    for (m.processes.items) |*o| o.body = try e.root(o.body);
    for (m.procedures.items) |*o| o.body = try e.root(o.body);
}
