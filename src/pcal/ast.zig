//! Arena-owned syntax and translation inputs.
const lex = @import("lexer.zig");
const std = @import("std");
const assert = std.debug.assert;

pub const Expr = []const lex.Token;
pub const Id = usize;
pub const none = std.math.maxInt(Id);
pub const Fair = enum { none, weak, strong };
pub const Label = struct {
    name: []const u8 = "",
    modifier: enum { none, plus, minus } = .none,
    line: usize = 0,
    col: usize = 0,
};
pub const Binding = struct {
    name: []const u8,
    expr: Expr = &.{},
    member: bool = false,
    line: usize = 0,
    col: usize = 0,
};
pub const Assignment = struct { lhs: Expr, rhs: Expr };
pub const Invoke = struct {
    name: []const u8,
    args: []const Expr,
    continuation: union(enum) { next, jump: []const u8, ret } = .next,
};
pub const Branch = struct { test_expr: Expr = &.{}, body: Id };
pub const Block = std.ArrayList(Id);
pub const Operation = union(enum) {
    skip,
    assign: []const Assignment,
    guard: Expr,
    assertion: Expr,
    print: Expr,
    branch: std.ArrayList(Branch),
    loop: Branch,
    with: struct { bindings: []const Binding, body: Id },
    group: Id,
    jump: []const u8,
    invoke: Invoke,
    call: Invoke,
    ret,
};
pub const Statement = struct { label: Label = .{}, op: Operation, line: usize = 0, col: usize = 0 };
pub const Owner = struct {
    name: []const u8 = "",
    vars: []const Binding = &.{},
    params: []const []const u8 = &.{},
    param_values: []const Expr = &.{},
    domain: Expr = &.{},
    member: bool = false,
    fair: Fair = .none,
    body: Id = none,
    line: usize = 0,
    col: usize = 0,
};
pub const Algorithm = struct {
    a: lex.Allocator,
    name: []const u8 = "",
    fair: bool = false,
    line: usize = 0,
    col: usize = 0,
    variables: []const Binding = &.{},
    definitions: Expr = &.{},
    main: Id = none,
    processes: std.ArrayList(Owner) = .empty,
    procedures: std.ArrayList(Owner) = .empty,
    macros: std.ArrayList(Owner) = .empty,
    statements: std.ArrayList(Statement) = .empty,
    blocks: std.ArrayList(Block) = .empty,

    pub fn block(m: *Algorithm) lex.Error!Id {
        const id = m.blocks.items.len;
        if (id >= lex.source_max) return error.TranslationLimit;
        try m.blocks.append(m.a, .empty);
        assert(m.blocks.items.len == id + 1);
        assert(m.blocks.items[id].capacity == 0);
        return id;
    }

    pub fn append(m: *Algorithm, id: Id, statement: Statement) lex.Error!Id {
        assert(id < m.blocks.items.len);
        const next = m.statements.items.len;
        if (next >= lex.source_max) return error.TranslationLimit;
        try m.statements.append(m.a, statement);
        try m.blocks.items[id].append(m.a, next);
        assert(m.blocks.items[id].getLast() < m.statements.items.len);
        return next;
    }
};
