//! Parser operator tables, frame types and token predicates.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lexer = @import("lexer.zig");

const none = ast.invalid_id;
const NodeId = ast.NodeId;
const Range = ast.RangeSlice;

pub const Operator = struct {
    lo: u8,
    hi: u8,
    kind: ?ast.OpKind = null,
};

pub const binary_ops = std.StaticStringMap(Operator).initComptime(.{
    .{ "=>", Operator{ .lo = 1, .hi = 1, .kind = .imp } },
    .{ "-+->", Operator{ .lo = 2, .hi = 2, .kind = .guarantee } },
    .{ "<=>", Operator{ .lo = 2, .hi = 2, .kind = .eqv } },
    .{ "~>", Operator{ .lo = 2, .hi = 2, .kind = .leads_to } },
    .{ "/\\", Operator{ .lo = 3, .hi = 3, .kind = .and_op } },
    .{ "\\/", Operator{ .lo = 3, .hi = 3, .kind = .or_op } },
    .{ "=", Operator{ .lo = 5, .hi = 5, .kind = .eq } },
    .{ "/=", Operator{ .lo = 5, .hi = 5, .kind = .ne } },
    .{ "<", Operator{ .lo = 5, .hi = 5, .kind = .lt } },
    .{ "<=", Operator{ .lo = 5, .hi = 5, .kind = .le } },
    .{ ">", Operator{ .lo = 5, .hi = 5, .kind = .gt } },
    .{ ">=", Operator{ .lo = 5, .hi = 5, .kind = .ge } },
    .{ "\\in", Operator{ .lo = 5, .hi = 5, .kind = .in_set } },
    .{ "\\notin", Operator{ .lo = 5, .hi = 5, .kind = .not_in_set } },
    .{ "\\subseteq", Operator{ .lo = 5, .hi = 5, .kind = .subseteq } },
    .{ "\\subset", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\supseteq", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\supset", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\prec", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\preceq", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\succ", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\succeq", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\ll", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\gg", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\sim", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\simeq", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\approx", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\cong", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\doteq", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\asymp", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\propto", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\sqsubset", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\sqsubseteq", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\sqsupset", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\sqsupseteq", Operator{ .lo = 5, .hi = 5 } },
    .{ "::=", Operator{ .lo = 5, .hi = 5 } },
    .{ ":=", Operator{ .lo = 5, .hi = 5 } },
    .{ "|-", Operator{ .lo = 5, .hi = 5 } },
    .{ "|=", Operator{ .lo = 5, .hi = 5 } },
    .{ "-|", Operator{ .lo = 5, .hi = 5 } },
    .{ "=|", Operator{ .lo = 5, .hi = 5 } },
    .{ "\\cdot", Operator{ .lo = 5, .hi = 14, .kind = .cdot } },
    .{ "@@", Operator{ .lo = 6, .hi = 6, .kind = .fcn_combine } },
    .{ ":>", Operator{ .lo = 7, .hi = 7, .kind = .fcn_single } },
    .{ "<:", Operator{ .lo = 7, .hi = 7 } },
    .{ "\\", Operator{ .lo = 8, .hi = 8, .kind = .set_diff } },
    .{ "\\cup", Operator{ .lo = 8, .hi = 8, .kind = .cup } },
    .{ "\\cap", Operator{ .lo = 8, .hi = 8, .kind = .cap } },
    .{ "..", Operator{ .lo = 9, .hi = 9, .kind = .dot_dot } },
    .{ "...", Operator{ .lo = 9, .hi = 9 } },
    .{ "!!", Operator{ .lo = 9, .hi = 13 } },
    .{ "##", Operator{ .lo = 9, .hi = 13 } },
    .{ "$", Operator{ .lo = 9, .hi = 13 } },
    .{ "$$", Operator{ .lo = 9, .hi = 13 } },
    .{ "??", Operator{ .lo = 9, .hi = 13 } },
    .{ "\\sqcap", Operator{ .lo = 9, .hi = 13 } },
    .{ "\\sqcup", Operator{ .lo = 9, .hi = 13 } },
    .{ "\\uplus", Operator{ .lo = 9, .hi = 13 } },
    .{ "\\wr", Operator{ .lo = 9, .hi = 14 } },
    .{ "+", Operator{ .lo = 10, .hi = 10, .kind = .add } },
    .{ "\\oplus", Operator{ .lo = 10, .hi = 10 } },
    .{ "++", Operator{ .lo = 10, .hi = 10 } },
    .{ "%", Operator{ .lo = 10, .hi = 11, .kind = .mod_op } },
    .{ "%%", Operator{ .lo = 10, .hi = 11 } },
    .{ "|", Operator{ .lo = 10, .hi = 11 } },
    .{ "||", Operator{ .lo = 10, .hi = 11 } },
    .{ "\\X", Operator{ .lo = 10, .hi = 13, .kind = .cross } },
    .{ "-", Operator{ .lo = 11, .hi = 11, .kind = .sub } },
    .{ "--", Operator{ .lo = 11, .hi = 11 } },
    .{ "\\ominus", Operator{ .lo = 11, .hi = 11 } },
    .{ "&", Operator{ .lo = 13, .hi = 13 } },
    .{ "&&", Operator{ .lo = 13, .hi = 13 } },
    .{ "*", Operator{ .lo = 13, .hi = 13, .kind = .mul } },
    .{ "**", Operator{ .lo = 13, .hi = 13 } },
    .{ "/", Operator{ .lo = 13, .hi = 13, .kind = .div_real } },
    .{ "//", Operator{ .lo = 13, .hi = 13 } },
    .{ "\\div", Operator{ .lo = 13, .hi = 13, .kind = .div_floor } },
    .{ "\\odot", Operator{ .lo = 13, .hi = 13 } },
    .{ "\\oslash", Operator{ .lo = 13, .hi = 13 } },
    .{ "\\otimes", Operator{ .lo = 13, .hi = 13 } },
    .{ "\\bigcirc", Operator{ .lo = 13, .hi = 13 } },
    .{ "\\bullet", Operator{ .lo = 13, .hi = 13 } },
    .{ "\\o", Operator{ .lo = 13, .hi = 13, .kind = .seq_cat } },
    .{ "\\star", Operator{ .lo = 13, .hi = 13 } },
    .{ "^", Operator{ .lo = 14, .hi = 14, .kind = .pow_op } },
    .{ "^^", Operator{ .lo = 14, .hi = 14 } },
});

pub const prefix_ops = std.StaticStringMap(Operator).initComptime(.{
    .{ "~", Operator{ .lo = 4, .hi = 4, .kind = .not_op } },
    .{ "[]", Operator{ .lo = 4, .hi = 15, .kind = .always } },
    .{ "<>", Operator{ .lo = 4, .hi = 15, .kind = .eventually } },
    .{ "ENABLED", Operator{ .lo = 4, .hi = 15, .kind = .enabled } },
    .{ "UNCHANGED", Operator{ .lo = 4, .hi = 15, .kind = .unchanged } },
    .{ "SUBSET", Operator{ .lo = 8, .hi = 8, .kind = .powerset } },
    .{ "UNION", Operator{ .lo = 8, .hi = 8, .kind = .big_union } },
    .{ "DOMAIN", Operator{ .lo = 9, .hi = 9, .kind = .domain } },
    .{ "-", Operator{ .lo = 12, .hi = 12, .kind = .neg } },
});

pub const postfix_ops = std.StaticStringMap(void).initComptime(.{
    .{"'"}, .{"^+"}, .{"^*"}, .{"^#"},
});

pub const Context = struct {
    bullet_col: u32 = 0,
    min: u8 = 0,
    subscript: bool = false,
    allow_bare_op: bool = false,
};

pub const ExprTail = struct {
    context: Context,
    start: u32,
    left: NodeId = none,
};

pub const Binary = struct {
    tail: ExprTail,
    token: u32,
    op: Operator,
    cross: std.ArrayList(NodeId) = .empty,
};

pub const Sequence = struct {
    kind: enum { tuple, set, arguments, indices, except_key },
    context: Context = .{},
    start: u32,
    values: std.ArrayList(NodeId) = .empty,
    waiting: bool = false,
};

pub const Bounds = struct {
    require_set: bool,
    single: bool = false,
    waiting: bool = false,
    names: Range = .{},
    tuple: bool = false,
    values: std.ArrayList(ast.Bound) = .empty,
};

pub const BoundExpr = struct {
    kind: enum { forall, exists, choose, set_map, set_filter, function },
    start: u32,
    context: Context,
    element: NodeId = none,
    range: ?Range = null,
};

pub const Record = struct {
    start: u32,
    is_record: bool,
    fields: std.ArrayList(ast.FieldNode) = .empty,
    pending: ast.StrId = none,
};

pub const Except = struct {
    start: u32,
    base: NodeId,
    state: enum { update, key, value } = .update,
    updates: std.ArrayList(ast.ExceptUpdate) = .empty,
    path: std.ArrayList(ast.ExceptPathElem) = .empty,
};

pub const If = struct {
    start: u32,
    context: Context,
    cond: NodeId = none,
    then_br: NodeId = none,
};

pub const Case = struct {
    start: u32,
    context: Context,
    arms: std.ArrayList(ast.CaseArm) = .empty,
    guard: NodeId = none,
    state: enum { arm, guard, body, other } = .arm,
};

pub const Junction = struct {
    start: u32,
    items: std.ArrayList(NodeId) = .empty,
};

pub const Definition = struct {
    start: u32,
    name: ast.StrId,
    params: Range,
    is_local: bool,
    bounds: ?Range = null,
};

pub const Instance = struct {
    start: u32,
    value: ast.InstNode,
    items: std.ArrayList(ast.Subst) = .empty,
    pending: ast.StrId = none,
};

pub const Let = struct {
    start: u32,
    context: Context,
    defs: std.ArrayList(ast.DefId) = .empty,
    insts: std.ArrayList(ast.InstId) = .empty,
    recursive: std.ArrayList(ast.StrId) = .empty,
    state: enum { unit, definition, body } = .unit,
};

pub const Module = struct {
    imports: std.ArrayList(ast.StrId) = .empty,
    name: ast.StrId,
    start_pos: u64 = 0,
    extends: Range,
    variables: std.ArrayList(ast.StrId) = .empty,
    var_pos: std.ArrayList(u64) = .empty,
    constants: std.ArrayList(ast.Param) = .empty,
    defs: std.ArrayList(ast.DefId) = .empty,
    insts: std.ArrayList(ast.InstId) = .empty,
    assumes: std.ArrayList(ast.AssumeDecl) = .empty,
    submodules: std.ArrayList(ast.ModuleId) = .empty,
    use_defs: std.ArrayList(ast.StrId) = .empty,
    recursive: std.ArrayList(ast.StrId) = .empty,
};

pub const Result = union(enum) {
    node: NodeId,
    range: Range,
    definition: ast.DefId,
    instance: ast.InstId,
};

pub const Frame = union(enum) {
    expr: Context,
    tail: ExprTail,
    binary: Binary,
    prefix: struct { start: u32, op: Operator, context: Context },
    close: []const u8,
    sequence: Sequence,
    call: struct { start: u32, callee: NodeId, indices: bool },
    bounds: Bounds,
    bound_expr: BoundExpr,
    set: u32,
    bracket: struct { start: u32, context: Context },
    fn_set: struct { start: u32, domain: NodeId },
    action: struct { start: u32, kind: ast.OpKind, action: NodeId },
    fairness: struct { start: u32, kind: ast.OpKind, subscript: NodeId = none },
    record: Record,
    except: Except,
    branch: If,
    cases: Case,
    junction: Junction,
    lambda: struct { start: u32, params: Range },
    temporal: struct { start: u32, names: Range, is_forall: bool },
    label: struct { start: u32, name: ast.StrId, params: Range },
    subexpr_args: struct { start: u32, base: NodeId },
    let: Let,
    definition_start: void,
    definition_bounds: Definition,
    definition_body: Definition,
    instance: Instance,
};

pub const PendingStr = struct {
    node: NodeId,
    token: u32,
};

pub const unit_keywords = std.StaticStringMap(void).initComptime(.{
    .{"VARIABLE"},    .{"VARIABLES"}, .{"CONSTANT"}, .{"CONSTANTS"},
    .{"RECURSIVE"},   .{"LOCAL"},     .{"INSTANCE"}, .{"ASSUME"},
    .{"ASSUMPTION"},  .{"AXIOM"},     .{"THEOREM"},  .{"LEMMA"},
    .{"PROPOSITION"}, .{"COROLLARY"}, .{"USE"},      .{"HIDE"},
});

pub fn introduces_bound_header(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return token.is("\\A") or token.is("\\E") or token.is("CHOOSE") or token.is("LAMBDA") or
        token.is("\\AA") or token.is("\\EE");
}

pub fn is_theorem(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return token.is("THEOREM") or token.is("LEMMA") or token.is("PROPOSITION") or
        token.is("COROLLARY");
}

pub fn is_prefix_definition(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return token.kind == .op and (prefix_ops.has(token.text) or token.is("-."));
}

pub fn is_operator(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    if (token.kind != .keyword and token.kind != .op) return false;
    return prefix_ops.has(token.text) or binary_ops.has(token.text) or
        postfix_ops.has(token.text) or token.is("-.");
}

pub fn is_qualified_part(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return token.kind == .ident or is_operator(token);
}

pub fn is_bang_part(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return is_qualified_part(token) or token.kind == .integer or
        token.is("<<") or token.is(">>") or token.is(":") or token.is("@") or token.is("(");
}

pub fn operand_context(context: Context) Context {
    assert(context.bullet_col <= lexer.source_size_max * 8 + 1);
    assert(context.min <= 16);
    return .{ .bullet_col = context.bullet_col };
}

pub fn subscript_context(context: Context) Context {
    assert(context.bullet_col <= lexer.source_size_max * 8 + 1);
    assert(context.min <= 16);
    return .{ .bullet_col = context.bullet_col, .subscript = true };
}
