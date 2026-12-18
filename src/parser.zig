const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const lexer = @import("lexer.zig");
const mem_util = @import("mem_util.zig");

const none = ast.invalid_id;
const NodeId = ast.NodeId;
const Range = ast.RangeSlice;
const brace_open = "{";
const brace_close = "}";

pub const Diagnostic = struct {
    line: u32 = 0,
    column: u32 = 0,
};

/// Appends a module and its AST to store. Source is borrowed only during parsing.
pub fn parse_module(
    gpa: std.mem.Allocator,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    source: []const u8,
) !ast.ModuleId {
    assert(!pool.read_only);
    assert(store.nodes.items.len == store.locs.items.len);
    var diagnostic: Diagnostic = .{};
    return parse_module_diagnostic(gpa, pool, store, source, &diagnostic);
}

pub const Imports = struct {
    allocator: std.mem.Allocator,
    modules: std.ArrayList(Range) = .empty,
    names: std.ArrayList(ast.StrId) = .empty,

    pub fn deinit(self: *Imports) void {
        for (self.modules.items) |r| {
            assert(r.start <= self.names.items.len);
            assert(r.len <= self.names.items.len - r.start);
        }
        mem_util.deinit_fields(self, self.allocator);
    }
};

pub fn parse_module_diagnostic(
    gpa: std.mem.Allocator,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    source: []const u8,
    diagnostic: *Diagnostic,
) !ast.ModuleId {
    assert(!pool.read_only);
    assert(store.nodes.items.len == store.locs.items.len);
    return parse_module_imports(gpa, pool, store, source, diagnostic, null);
}

/// Records imported names in AST module ID order, including instances inside expressions.
pub fn parse_module_imports(
    gpa: std.mem.Allocator,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    source: []const u8,
    diagnostic: *Diagnostic,
    imports: ?*Imports,
) !ast.ModuleId {
    assert(!pool.read_only);
    assert(store.nodes.items.len == store.locs.items.len);
    const modules_before: u32 = if (imports) |i| @intCast(i.modules.items.len) else 0;
    const names_before: u32 = if (imports) |i| @intCast(i.names.items.len) else 0;
    errdefer if (imports) |i| {
        i.modules.shrinkRetainingCapacity(modules_before);
        i.names.shrinkRetainingCapacity(names_before);
    };
    diagnostic.* = .{};
    const tokens = try lexer.lex(gpa, source, if (imports != null) .module_file else .module);
    defer gpa.free(tokens);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const checkpoint = StoreCheckpoint.init(store);
    errdefer checkpoint.restore(store);
    var parser: Parser = .{
        .gpa = gpa,
        .scratch = arena.allocator(),
        .pool = pool,
        .store = store,
        .tokens = tokens,
        .pairs = try delimiter_pairs(arena.allocator(), tokens, diagnostic),
        .imports = imports,
    };
    errdefer {
        const token = parser.peek(0);
        diagnostic.* = .{ .line = token.line, .column = token.col };
    }
    const root = try parser.module();
    try parser.intern_pending_strings();
    return root;
}

const store_field_names = @typeInfo(ast.AstStore).@"struct".field_names;

pub const StoreCheckpoint = struct {
    lengths: [store_field_names.len]u32,

    pub fn init(store: *const ast.AstStore) StoreCheckpoint {
        assert(store.nodes.items.len == store.locs.items.len);
        var checkpoint: StoreCheckpoint = undefined;
        inline for (store_field_names, 0..) |name, index| {
            const len = @field(store, name).items.len;
            assert(len < none);
            checkpoint.lengths[index] = @intCast(len);
        }
        return checkpoint;
    }

    pub fn restore(self: *const StoreCheckpoint, store: *ast.AstStore) void {
        assert(store.nodes.items.len == store.locs.items.len);
        inline for (store_field_names, 0..) |name, index| {
            const list = &@field(store, name);
            assert(list.items.len >= self.lengths[index]);
            list.shrinkRetainingCapacity(self.lengths[index]);
        }
    }
};

const closing_delimiters = std.StaticStringMap([]const u8).initComptime(.{
    .{ ")", "(" },
    .{ "]", "[" },
    .{ "]_", "[" },
    .{ brace_close, brace_open },
    .{ ">>", "<<" },
    .{ ">>_", "<<" },
});

fn delimiter_pairs(
    gpa: std.mem.Allocator,
    tokens: []const lexer.Token,
    diagnostic: *Diagnostic,
) ![]u32 {
    assert(tokens.len > 0);
    assert(tokens.len < none);
    const pairs = try gpa.alloc(u32, tokens.len);
    @memset(pairs, none);
    var opens: std.ArrayList(u32) = .empty;
    defer opens.deinit(gpa);
    for (tokens, 0..) |token, index| {
        if (token.kind != .op) continue;
        if (index > 0 and tokens[index - 1].kind == .op and tokens[index - 1].is("!") and
            (token.is("<<") or token.is(">>")))
        {
            continue;
        }
        if (token.is("(") or token.is("[") or token.is(brace_open) or token.is("<<")) {
            try opens.append(gpa, @intCast(index));
            continue;
        }
        const opening = closing_delimiters.get(token.text) orelse continue;
        const open = opens.pop() orelse return delimiter_error(diagnostic, token);
        if (!tokens[open].is(opening)) return delimiter_error(diagnostic, token);
        pairs[open] = @intCast(index);
    }
    if (opens.pop()) |open| return delimiter_error(diagnostic, tokens[open]);
    return pairs;
}

fn delimiter_error(diagnostic: *Diagnostic, token: lexer.Token) error{MismatchedDelimiter} {
    assert(token.line > 0);
    assert(token.col > 0);
    diagnostic.* = .{ .line = token.line, .column = token.col };
    return error.MismatchedDelimiter;
}

const Operator = struct {
    lo: u8,
    hi: u8,
    kind: ?ast.OpKind = null,
};

const binary_ops = std.StaticStringMap(Operator).initComptime(.{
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

const prefix_ops = std.StaticStringMap(Operator).initComptime(.{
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

const postfix_ops = std.StaticStringMap(void).initComptime(.{
    .{"'"}, .{"^+"}, .{"^*"}, .{"^#"},
});

const Context = struct {
    bullet_col: u32 = 0,
    min: u8 = 0,
    subscript: bool = false,
    allow_bare_op: bool = false,
};

const ExprTail = struct {
    context: Context,
    start: u32,
    left: NodeId = none,
};

const Binary = struct {
    tail: ExprTail,
    token: u32,
    op: Operator,
    cross: std.ArrayList(NodeId) = .empty,
};

const Sequence = struct {
    kind: enum { tuple, set, arguments, indices, except_key },
    context: Context = .{},
    start: u32,
    values: std.ArrayList(NodeId) = .empty,
    waiting: bool = false,
};

const Bounds = struct {
    require_set: bool,
    single: bool = false,
    waiting: bool = false,
    names: Range = .{},
    tuple: bool = false,
    values: std.ArrayList(ast.Bound) = .empty,
};

const BoundExpr = struct {
    kind: enum { forall, exists, choose, set_map, set_filter, function },
    start: u32,
    context: Context,
    element: NodeId = none,
    range: ?Range = null,
};

const Record = struct {
    start: u32,
    is_record: bool,
    fields: std.ArrayList(ast.FieldNode) = .empty,
    pending: ast.StrId = none,
};

const Except = struct {
    start: u32,
    base: NodeId,
    state: enum { update, key, value } = .update,
    updates: std.ArrayList(ast.ExceptUpdate) = .empty,
    path: std.ArrayList(ast.ExceptPathElem) = .empty,
};

const If = struct {
    start: u32,
    context: Context,
    cond: NodeId = none,
    then_br: NodeId = none,
};

const Case = struct {
    start: u32,
    context: Context,
    arms: std.ArrayList(ast.CaseArm) = .empty,
    guard: NodeId = none,
    state: enum { arm, guard, body, other } = .arm,
};

const Junction = struct {
    start: u32,
    items: std.ArrayList(NodeId) = .empty,
};

const Definition = struct {
    start: u32,
    name: ast.StrId,
    params: Range,
    is_local: bool,
    bounds: ?Range = null,
};

const Instance = struct {
    start: u32,
    value: ast.InstNode,
    items: std.ArrayList(ast.Subst) = .empty,
    pending: ast.StrId = none,
};

const Let = struct {
    start: u32,
    context: Context,
    defs: std.ArrayList(ast.DefId) = .empty,
    insts: std.ArrayList(ast.InstId) = .empty,
    recursive: std.ArrayList(ast.StrId) = .empty,
    state: enum { unit, definition, body } = .unit,
};

const Module = struct {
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

const Result = union(enum) {
    node: NodeId,
    range: Range,
    definition: ast.DefId,
    instance: ast.InstId,
};

const Frame = union(enum) {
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

const PendingStr = struct {
    node: NodeId,
    token: u32,
};

const Parser = struct {
    gpa: std.mem.Allocator,
    scratch: std.mem.Allocator,
    pool: *intern.StringPool,
    store: *ast.AstStore,
    tokens: []const lexer.Token,
    pairs: []const u32,
    imports: ?*Imports,
    pos: u32 = 0,
    module_name: ast.StrId = none,
    frames: std.ArrayList(Frame) = .empty,
    pending_strs: std.ArrayList(PendingStr) = .empty,
    result: Result = undefined,

    fn push(self: *Parser, frame: Frame) !void {
        assert(self.pos < self.tokens.len);
        assert(self.frames.items.len < self.tokens.len * 4);
        try self.frames.append(self.scratch, frame);
    }

    fn call(self: *Parser, continuation: Frame, child: Frame) !void {
        assert(self.pos < self.tokens.len);
        assert(self.frames.items.len < self.tokens.len * 4);
        try self.push(continuation);
        try self.push(child);
    }

    fn run(self: *Parser, first: Frame) !Result {
        assert(self.frames.items.len == 0);
        assert(self.module_name != none);
        try self.push(first);
        var remaining: u64 = @as(u64, @intCast(self.tokens.len)) * 64;
        while (self.frames.pop()) |frame| {
            if (remaining == 0) return error.ParserWorkLimit;
            remaining -= 1;
            try self.step(frame);
        }
        return self.result;
    }

    fn step(self: *Parser, frame: Frame) !void {
        assert(self.pos < self.tokens.len);
        assert(self.module_name != none);
        switch (frame) {
            .expr => |context| try self.expression(context),
            .tail => |tail| try self.expression_tail(tail),
            .binary => |frame_binary| try self.binary(frame_binary),
            .prefix => |prefix| try self.finish_prefix(prefix.start, prefix.op, prefix.context),
            .close => |text| try self.expect(text),
            .sequence => |frame_sequence| try self.sequence(frame_sequence),
            .call => |apply| try self.finish_call(apply.start, apply.callee, apply.indices),
            .bounds => |frame_bounds| try self.bounds(frame_bounds),
            .bound_expr => |bound| try self.bound_expr(bound),
            .set => |start| try self.set_tail(start),
            .bracket => |bracket| try self.bracket_tail(bracket.start, bracket.context),
            .fn_set => |fcn| {
                const range = self.result.node;
                try self.expect("]");
                const args = [_]NodeId{ fcn.domain, range };
                self.result = .{ .node = try self.op(fcn.start, .fcn_set, &args) };
            },
            .action => |a| {
                const args = [_]NodeId{ a.action, self.result.node };
                self.result = .{ .node = try self.op(a.start, a.kind, &args) };
            },
            .fairness => |f| try self.fairness(f.start, f.kind, f.subscript),
            .record => |frame_record| try self.record(frame_record),
            .except => |frame_except| try self.except(frame_except),
            .branch => |frame_branch| try self.branch(frame_branch),
            .cases => |frame_cases| try self.cases(frame_cases),
            .junction => |frame_junction| try self.junction(frame_junction),
            .lambda => |lambda| self.result = .{ .node = try self.node(lambda.start, .{
                .lambda = .{ .params = lambda.params, .body = self.result.node },
            }) },
            .temporal => |temporal| self.result = .{ .node = try self.node(temporal.start, .{
                .temporal_quant = .{
                    .is_forall = temporal.is_forall,
                    .names = temporal.names,
                    .body = self.result.node,
                },
            }) },
            .label => |lab| self.result = .{ .node = try self.node(lab.start, .{
                .label = .{
                    .name = lab.name,
                    .params = lab.params,
                    .body = self.result.node,
                },
            }) },
            .subexpr_args => |sa| {
                const args = self.result.range;
                self.result = .{ .node = try self.node(sa.start, .{
                    .subexpr = .{
                        .base = sa.base,
                        .part = .{ .bind_args = args },
                    },
                }) };
            },
            .let => |frame_let| try self.let(frame_let),
            .definition_start => try self.definition_start(),
            .definition_bounds => |definition| try self.definition_bounds(definition),
            .definition_body => |definition| try self.definition_body(definition),
            .instance => |frame_instance| try self.instance(frame_instance),
        }
    }

    fn peek(self: *const Parser, ahead: u32) lexer.Token {
        assert(self.tokens.len > 0);
        assert(self.pos < self.tokens.len);
        return self.tokens[@min(self.pos + ahead, self.tokens.len - 1)];
    }

    fn next(self: *Parser) lexer.Token {
        const token = self.peek(0);
        assert(token.kind != .eof);
        self.pos += 1;
        assert(self.pos < self.tokens.len);
        return token;
    }

    fn eat(self: *Parser, text: []const u8) bool {
        assert(text.len > 0);
        if (!self.peek(0).is(text)) return false;
        assert(self.peek(0).kind != .eof);
        _ = self.next();
        return true;
    }

    fn expect(self: *Parser, text: []const u8) !void {
        assert(text.len > 0);
        assert(self.pos < self.tokens.len);
        if (!self.eat(text)) return error.UnexpectedToken;
    }

    fn name(self: *Parser, allow_keyword: bool) !ast.StrId {
        const token = self.peek(0);
        assert(!self.pool.read_only);
        assert(self.pos < self.tokens.len);
        if (token.kind != .ident and !(allow_keyword and token.kind == .keyword)) {
            return error.ExpectedIdentifier;
        }
        _ = self.next();
        return self.intern_name(token.text);
    }

    fn intern_name(self: *Parser, text: []const u8) !ast.StrId {
        assert(!self.pool.read_only);
        assert(text.len > 0);
        return self.pool.intern(self.gpa, text);
    }

    fn slice(
        self: *Parser,
        comptime T: type,
        list: *std.ArrayList(T),
        items: []const T,
    ) !Range {
        assert(list.items.len < none);
        assert(items.len < none);
        return ast.AstStore.add_slice(T, list, self.gpa, items);
    }

    fn loc(self: *const Parser, start: u32) ast.SrcLoc {
        assert(start < self.pos);
        assert(self.pos < self.tokens.len);
        const first = self.tokens[start];
        const last = self.tokens[self.pos - 1];
        return .{
            .line_start = first.line,
            .col_start = first.col,
            .line_end = last.line,
            .col_end = last.col_end,
            .module_name = self.module_name,
        };
    }

    fn node(self: *Parser, start: u32, expr: ast.Expr) !NodeId {
        assert(start < self.pos);
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        // Keep the shared store's parallel arrays in sync on allocation failure.
        try self.store.nodes.ensureUnusedCapacity(self.gpa, 1);
        try self.store.locs.ensureUnusedCapacity(self.gpa, 1);
        return self.store.add_node(self.gpa, expr, self.loc(start));
    }

    fn op(self: *Parser, start: u32, kind: ast.OpKind, items: []const NodeId) !NodeId {
        assert(start < self.pos);
        assert(items.len < none);
        const args = try self.slice(NodeId, &self.store.node_ids, items);
        return self.node(start, .{ .op = .{ .kind = kind, .args = args } });
    }

    fn expression(self: *Parser, context: Context) !void {
        const start = self.pos;
        const token = self.peek(0);
        assert(start < self.tokens.len);
        if (token.kind == .eof or token.col <= context.bullet_col) {
            return error.ExpectedExpression;
        }
        try self.push(.{ .tail = .{ .context = context, .start = start } });
        _ = self.next();
        if (try self.literal(start, token)) |value| {
            self.result = .{ .node = value };
            return;
        }
        assert(self.pos == start + 1);
        switch (token.kind) {
            .ident => self.result = .{ .node = try self.identifier(start, token.text) },
            .op, .keyword => try self.special(start, context, token),
            else => return error.ExpectedExpression,
        }
    }

    /// Interns string literals after all identifiers in the module (matching SANY's pass-2
    /// `StringNode` interning order so record field order matches Java TLC).
    fn intern_pending_strings(self: *Parser) !void {
        assert(!self.pool.read_only);
        assert(self.pending_strs.items.len <= self.tokens.len);
        for (self.pending_strs.items) |ps| {
            assert(ps.node < self.store.nodes.items.len);
            assert(ps.token < self.tokens.len);
            self.pos = ps.token;
            const sid = try lexer.decode_string(self.gpa, self.pool, self.tokens[ps.token]);
            self.store.nodes.items[ps.node] = .{ .str_lit = sid };
        }
    }

    fn literal(self: *Parser, start: u32, token: lexer.Token) !?NodeId {
        assert(self.pos == start + 1);
        assert(self.tokens[start].kind == token.kind);
        const value: ast.Expr = switch (token.kind) {
            .integer => .{ .int_lit = lexer.literal_integer(token, false) },
            .string => .{ .str_lit = none },
            else => if (token.is("TRUE") or token.is("FALSE"))
                .{ .bool_lit = token.is("TRUE") }
            else if (token.is("@"))
                .{ .at_val = {} }
            else
                return null,
        };
        const id = try self.node(start, value);
        if (token.kind == .string) {
            try self.pending_strs.append(self.scratch, .{ .node = id, .token = start });
        }
        return id;
    }

    fn identifier(self: *Parser, start: u32, text: []const u8) !NodeId {
        assert(start < self.pos);
        assert(text.len > 0);
        return self.node(start, .{ .ident = .{
            .name = try self.intern_name(text),
            .module_alias = none,
        } });
    }

    fn special(self: *Parser, start: u32, context: Context, token: lexer.Token) !void {
        assert(token.kind == .op or token.kind == .keyword);
        assert(self.pos == start + 1);
        if (context.allow_bare_op and is_operator(token) and self.ends_operator_arg()) {
            self.result = .{ .node = try self.operator_reference(start, token) };
        } else if (prefix_ops.get(token.text)) |op_info| {
            try self.start_prefix(start, context, op_info);
        } else if (token.is("(")) {
            try self.call(.{ .close = ")" }, .{ .expr = .{} });
        } else if (token.is("/\\") or token.is("\\/")) {
            self.pos = start;
            try self.junction(.{ .start = start });
        } else if (token.is("<<")) {
            try self.sequence(.{ .kind = .tuple, .start = start, .context = context });
        } else if (token.is(brace_open)) {
            try self.set_start(start);
        } else if (token.is("[")) {
            try self.bracket_start(start, context);
        } else if (token.is("\\A") or token.is("\\E") or token.is("CHOOSE")) {
            try self.start_bounds(.{
                .kind = if (token.is("CHOOSE"))
                    .choose
                else if (token.is("\\A"))
                    .forall
                else
                    .exists,
                .start = start,
                .context = context,
            });
        } else if (token.is("IF")) {
            try self.call(
                .{ .branch = .{ .start = start, .context = context } },
                .{ .expr = operand_context(context) },
            );
        } else if (token.is("CASE")) {
            try self.cases(.{ .start = start, .context = context });
        } else if (token.is("LET")) {
            try self.let(.{ .start = start, .context = context });
        } else if (token.is("WF_") or token.is("SF_")) {
            const kind: ast.OpKind = if (token.is("WF_")) .wf else .sf;
            try self.call(
                .{ .fairness = .{ .start = start, .kind = kind } },
                .{ .expr = subscript_context(context) },
            );
        } else if (token.is("LAMBDA") or token.is("\\AA") or token.is("\\EE")) {
            try self.start_named_body(start, context, token);
        } else if (token.is("BOOLEAN") or token.is("STRING") or is_operator(token)) {
            if (is_operator(token) and !self.peek(0).is("(")) return error.ExpectedExpression;
            self.result = .{ .node = try self.identifier(start, token.text) };
        } else {
            return error.ExpectedExpression;
        }
    }

    fn start_prefix(self: *Parser, start: u32, context: Context, info: Operator) !void {
        assert(info.kind != null);
        assert(start < self.pos);
        if (info.kind.? == .neg and self.peek(0).kind == .integer and
            self.peek(0).magnitude == @as(u64, std.math.maxInt(i64)) + 1)
        {
            const token = self.next();
            self.result = .{ .node = try self.node(start, .{
                .int_lit = lexer.literal_integer(token, true),
            }) };
            return;
        }
        try self.call(
            .{ .prefix = .{ .start = start, .op = info, .context = context } },
            .{ .expr = .{ .min = info.hi + 1, .bullet_col = context.bullet_col } },
        );
    }

    fn finish_prefix(self: *Parser, start: u32, info: Operator, context: Context) !void {
        const token = self.peek(0);
        assert(info.kind != null);
        assert(start < self.pos);
        if (token.col > context.bullet_col and token.kind == .op) {
            if (binary_ops.get(token.text)) |next_op| {
                if (next_op.lo <= info.hi and next_op.hi >= info.lo) {
                    return error.PrecedenceConflict;
                }
            }
        }
        self.result = .{ .node = try self.op(start, info.kind.?, &.{self.result.node}) };
    }

    fn expression_tail(self: *Parser, input: ExprTail) !void {
        var tail = input;
        if (tail.left == none) tail.left = self.result.node;
        assert(tail.left < self.store.nodes.items.len);
        assert(tail.start < self.pos);
        while (self.peek(0).col > tail.context.bullet_col) {
            const token = self.peek(0);
            if (token.kind != .op) break;
            if (token.is("!") and is_bang_part(self.peek(1))) {
                if (try self.parse_bang(&tail)) return;
            } else if (self.eat(".")) {
                const field = try self.name(true);
                tail.left = try self.node(tail.start, .{
                    .field_access = .{ .rec = tail.left, .field = field },
                });
            } else if (token.is("[") or (token.is("(") and !tail.context.subscript)) {
                const indices = token.is("[");
                _ = self.next();
                const continuation = Frame{ .call = .{
                    .start = tail.start,
                    .callee = tail.left,
                    .indices = indices,
                } };
                tail.left = none;
                try self.push(.{ .tail = tail });
                return self.call(continuation, .{ .sequence = .{
                    .start = self.pos - 1,
                    .kind = if (indices) .indices else .arguments,
                } });
            } else if (tail.context.subscript) {
                break;
            } else if (postfix_ops.has(token.text)) {
                _ = self.next();
                tail.left = if (token.is("'"))
                    try self.op(tail.start, .prime, &.{tail.left})
                else
                    try self.operator_application(tail.start, token, &.{tail.left});
            } else if (self.eat("::")) {
                return self.start_label(tail);
            } else {
                const info = binary_ops.get(token.text) orelse break;
                if (info.lo < tail.context.min) break;
                const operator = self.pos;
                _ = self.next();
                try self.binary_operand(.{ .tail = tail, .token = operator, .op = info });
                return;
            }
        }
        self.result = .{ .node = tail.left };
    }

    fn binary_operand(self: *Parser, frame: Binary) !void {
        assert(frame.token < self.pos);
        assert(frame.tail.left != none);
        if (frame.op.lo > 12 and self.peek(0).is("-")) return error.PrecedenceConflict;
        try self.call(.{ .binary = frame }, .{ .expr = .{
            .min = frame.op.hi + 1,
            .bullet_col = frame.tail.context.bullet_col,
        } });
    }

    fn binary(self: *Parser, input: Binary) !void {
        var frame = input;
        const right = self.result.node;
        const start = frame.tail.start;
        assert(right < self.store.nodes.items.len);
        assert(frame.tail.left < self.store.nodes.items.len);
        if (frame.op.kind == .cross) {
            if (frame.cross.items.len == 0) try frame.cross.append(self.scratch, frame.tail.left);
            try frame.cross.append(self.scratch, right);
            if (self.peek(0).col > frame.tail.context.bullet_col and self.eat("\\X")) {
                return self.binary_operand(frame);
            }
            frame.tail.left = try self.op(start, .cross, frame.cross.items);
            frame.cross.deinit(self.scratch);
        } else if (frame.op.kind) |kind| {
            frame.tail.left = try self.op(start, kind, &.{ frame.tail.left, right });
        } else {
            frame.tail.left = try self.operator_application(
                start,
                self.tokens[frame.token],
                &.{ frame.tail.left, right },
            );
        }
        try self.push(.{ .tail = frame.tail });
    }

    fn operator_application(
        self: *Parser,
        start: u32,
        token: lexer.Token,
        items: []const NodeId,
    ) !NodeId {
        assert(start < self.pos);
        assert(token.kind == .op);
        const args = try self.slice(NodeId, &self.store.node_ids, items);
        return self.node(start, .{ .apply = .{
            .op_name = try self.intern_name(token.text),
            .module_alias = none,
            .args = args,
        } });
    }

    fn ends_operator_arg(self: *const Parser) bool {
        const token = self.peek(0);
        assert(token.line > 0);
        assert(token.col > 0);
        return token.is(",") or token.is(")") or token.kind == .end or
            token.kind == .eof or token.kind == .sep or token.is("IN") or
            (token.kind == .keyword and unit_keywords.has(token.text)) or
            self.looks_like_definition();
    }

    fn operator_reference(self: *Parser, start: u32, token: lexer.Token) !NodeId {
        assert(start + 1 == self.pos);
        assert(is_operator(token));
        const is_neg_sym = token.is("-.");
        const binary_op = if (is_neg_sym) null else binary_ops.get(token.text);
        const prefix = if (is_neg_sym or binary_op != null) null else prefix_ops.get(token.text);
        const kind: ast.OpKind = if (is_neg_sym)
            .neg
        else if (binary_op) |found|
            found.kind orelse return self.identifier(start, token.text)
        else if (prefix) |found|
            found.kind.?
        else if (token.is("'"))
            .prime
        else
            return self.identifier(start, token.text);
        const arity: u8 = if (binary_op != null) 2 else 1;
        var params: [2]ast.Param = undefined;
        var args: [2]NodeId = undefined;
        for (([_][]const u8{ "_a", "_b" })[0..arity], 0..) |name_text, index| {
            params[index] = .{ .name = try self.intern_name(name_text), .arity = 0 };
            args[index] = try self.identifier(start, name_text);
        }
        return self.node(start, .{ .lambda = .{
            .params = try self.slice(ast.Param, &self.store.params, params[0..arity]),
            .body = try self.op(start, kind, args[0..arity]),
        } });
    }

    fn parse_bang(self: *Parser, tail: *ExprTail) !bool {
        assert(self.peek(0).is("!"));
        assert(tail.left < self.store.nodes.items.len);
        const p1 = self.peek(1);
        if (p1.is("(")) {
            _ = self.next();
            _ = self.next();
            const base = tail.left;
            tail.left = none;
            try self.push(.{ .tail = tail.* });
            try self.call(
                .{ .subexpr_args = .{ .start = tail.start, .base = base } },
                .{ .sequence = .{ .start = self.pos - 1, .kind = .arguments } },
            );
            return true;
        }
        const part: ?ast.SubexprPart = if (p1.kind == .integer) blk: {
            if (p1.magnitude == 0 or p1.magnitude > std.math.maxInt(u32)) {
                return error.InvalidSubexprIndex;
            }
            break :blk .{ .index = @intCast(p1.magnitude) };
        } else if (p1.is("<<"))
            .left
        else if (p1.is(">>"))
            .right
        else if (p1.is(":"))
            .body
        else if (p1.is("@"))
            .at
        else
            null;
        if (part) |sp| {
            _ = self.next();
            _ = self.next();
            tail.left = try self.node(tail.start, .{ .subexpr = .{
                .base = tail.left,
                .part = sp,
            } });
            return false;
        }
        const prev = self.store.node(tail.left);
        if (prev == .ident or prev == .apply) {
            tail.left = try self.qualify(tail.start, tail.left);
        } else {
            _ = self.next();
            const member = try self.intern_name(self.next().text);
            tail.left = try self.node(tail.start, .{ .subexpr = .{
                .base = tail.left,
                .part = .{ .name = member },
            } });
        }
        return false;
    }

    fn start_label(self: *Parser, tail: ExprTail) !void {
        assert(tail.left < self.store.nodes.items.len);
        assert(tail.start < self.pos);
        var lab_name: ast.StrId = none;
        var lab_params: Range = .{};
        switch (self.store.node(tail.left)) {
            .ident => |id| if (id.module_alias == none) {
                lab_name = id.name;
            },
            .apply => |ap| if (ap.module_alias == none) {
                lab_name = ap.op_name;
                const args = ast.AstStore.get_slice(NodeId, &self.store.node_ids, ap.args);
                var names: std.ArrayList(ast.StrId) = .empty;
                defer names.deinit(self.scratch);
                var all_ident = true;
                for (args) |arg| {
                    switch (self.store.node(arg)) {
                        .ident => |ai| if (ai.module_alias == none) {
                            try names.append(self.scratch, ai.name);
                        } else {
                            all_ident = false;
                        },
                        else => all_ident = false,
                    }
                }
                if (all_ident and names.items.len > 0) {
                    lab_params = try self.slice(ast.StrId, &self.store.str_ids, names.items);
                }
            },
            else => {},
        }
        if (lab_name != none) {
            return self.call(
                .{ .label = .{ .start = tail.start, .name = lab_name, .params = lab_params } },
                .{ .expr = operand_context(tail.context) },
            );
        }
        return self.push(.{ .expr = operand_context(tail.context) });
    }

    fn qualify(self: *Parser, start: u32, left: NodeId) !NodeId {
        assert(self.peek(0).is("!"));
        assert(left < self.store.nodes.items.len);
        const previous = self.store.node(left);
        const name_id = switch (previous) {
            .ident => |ident| ident.name,
            .apply => |apply| apply.op_name,
            else => return error.InvalidInstanceSelector,
        };
        const module_alias = switch (previous) {
            .ident => |ident| ident.module_alias,
            .apply => |apply| apply.module_alias,
            else => unreachable,
        };
        _ = self.next();
        const member = try self.intern_name(self.next().text);
        const alias = try self.join_alias(module_alias, name_id);
        switch (previous) {
            .apply => |apply| return self.node(start, .{ .apply = .{
                .op_name = member,
                .module_alias = alias,
                .args = apply.args,
            } }),
            else => return self.node(start, .{
                .ident = .{ .name = member, .module_alias = alias },
            }),
        }
    }

    fn join_alias(self: *Parser, alias: ast.StrId, name_id: ast.StrId) !ast.StrId {
        assert(name_id < self.pool.count());
        assert(alias == none or alias < self.pool.count());
        if (alias == none) return name_id;
        const text = try std.fmt.allocPrint(
            self.scratch,
            "{s}!{s}",
            .{ self.pool.get(alias), self.pool.get(name_id) },
        );
        defer self.scratch.free(text);
        return self.intern_name(text);
    }

    fn sequence(self: *Parser, input: Sequence) !void {
        var seq = input;
        assert(seq.start < self.pos);
        assert(seq.values.items.len < self.tokens.len);
        const close: []const u8 = switch (seq.kind) {
            .tuple => ">>",
            .set => brace_close,
            .arguments => ")",
            .indices, .except_key => "]",
        };
        const token = self.peek(0);
        const at_close = token.is(close) or (seq.kind == .tuple and token.is(">>_"));
        if (seq.waiting) {
            try seq.values.append(self.scratch, self.result.node);
            if (!at_close) try self.expect(",");
        }
        if (!at_close) {
            seq.waiting = true;
            return self.call(.{ .sequence = seq }, .{
                .expr = .{ .allow_bare_op = seq.kind == .arguments },
            });
        }
        _ = self.next();
        defer seq.values.deinit(self.scratch);
        if (token.is(">>_")) {
            if (seq.values.items.len != 1) return error.ExpectedSingleAction;
            return self.call(.{ .action = .{
                .start = seq.start,
                .kind = .angle_act,
                .action = seq.values.items[0],
            } }, .{ .expr = subscript_context(seq.context) });
        }
        switch (seq.kind) {
            .tuple, .set => self.result = .{ .node = try self.op(
                seq.start,
                if (seq.kind == .tuple) .tuple else .set_enum,
                seq.values.items,
            ) },
            .arguments, .indices => {
                if (seq.kind == .indices and seq.values.items.len == 0) {
                    return error.ExpectedExpression;
                }
                self.result = .{ .range = try self.slice(
                    NodeId,
                    &self.store.node_ids,
                    seq.values.items,
                ) };
            },
            .except_key => self.result = .{ .node = switch (seq.values.items.len) {
                0 => return error.ExpectedExpression,
                1 => seq.values.items[0],
                else => try self.op(seq.start, .tuple, seq.values.items),
            } },
        }
    }

    fn finish_call(self: *Parser, start: u32, callee: NodeId, indices: bool) !void {
        assert(start < self.pos);
        assert(callee < self.store.nodes.items.len);
        var args = self.result.range;
        const value = self.store.node(callee);
        const expr: ast.Expr = blk: {
            if (indices) break :blk .{ .fcn_apply = .{ .fcn = callee, .args = args } };
            switch (value) {
                .ident => |id| {
                    const op_text = self.pool.get(id.name);
                    if (id.module_alias == none) {
                        if (binary_ops.get(op_text)) |info| {
                            if (args.len != 2) return error.InvalidOperatorArity;
                            if (info.kind) |kind| {
                                break :blk .{ .op = .{ .kind = kind, .args = args } };
                            }
                        }
                        if (postfix_ops.has(op_text) or std.mem.eql(u8, op_text, "-.")) {
                            if (args.len != 1) return error.InvalidOperatorArity;
                            if (std.mem.eql(u8, op_text, "'")) {
                                break :blk .{ .op = .{ .kind = .prime, .args = args } };
                            }
                            if (std.mem.eql(u8, op_text, "-.")) {
                                break :blk .{ .op = .{ .kind = .neg, .args = args } };
                            }
                        }
                    }
                    break :blk .{ .apply = .{
                        .op_name = id.name,
                        .module_alias = id.module_alias,
                        .args = args,
                    } };
                },
                .apply => |apply| if (apply.module_alias != none) {
                    args = try self.join_args(apply.args, args);
                    break :blk .{ .apply = .{
                        .op_name = apply.op_name,
                        .module_alias = apply.module_alias,
                        .args = args,
                    } };
                },
                else => {},
            }
            break :blk .{ .apply_expr = .{ .callee = callee, .args = args } };
        };
        self.result = .{ .node = try self.node(start, expr) };
    }

    fn join_args(self: *Parser, first: Range, second: Range) !Range {
        assert(first.start + first.len <= self.store.node_ids.items.len);
        assert(second.start + second.len <= self.store.node_ids.items.len);
        const list = &self.store.node_ids;
        try list.ensureUnusedCapacity(self.gpa, first.len + second.len);
        const start: u32 = @intCast(list.items.len);
        list.appendSliceAssumeCapacity(ast.AstStore.get_slice(NodeId, list, first));
        list.appendSliceAssumeCapacity(ast.AstStore.get_slice(NodeId, list, second));
        return .{ .start = start, .len = first.len + second.len };
    }

    fn bounds(self: *Parser, input: Bounds) !void {
        var frame = input;
        assert(frame.values.items.len < self.tokens.len);
        if (frame.waiting) {
            assert(frame.names.len > 0);
            try frame.values.append(self.scratch, .{
                .names = frame.names,
                .is_tuple = frame.tuple,
                .set_node = self.result.node,
            });
            if (frame.single or !self.eat(",")) return self.finish_bounds(frame);
        }
        frame.tuple = self.eat("<<");
        frame.names = try self.name_list(!frame.single or frame.tuple);
        if (frame.tuple) try self.expect(">>");
        if (self.eat("\\in")) {
            frame.waiting = true;
            return self.call(.{ .bounds = frame }, .{ .expr = .{} });
        }
        if (frame.require_set or frame.tuple or frame.values.items.len != 0) {
            return error.ExpectedBoundSet;
        }
        try frame.values.append(self.scratch, .{
            .names = frame.names,
            .is_tuple = false,
            .set_node = none,
        });
        try self.finish_bounds(frame);
    }

    fn finish_bounds(self: *Parser, frame: Bounds) !void {
        assert(frame.values.items.len > 0);
        assert(!frame.single or frame.values.items.len == 1);
        var values = frame.values;
        defer values.deinit(self.scratch);
        self.result = .{ .range = try self.slice(ast.Bound, &self.store.bounds, values.items) };
    }

    fn start_bounds(self: *Parser, bound: BoundExpr) !void {
        assert(bound.range == null);
        assert(bound.start < self.pos);
        try self.call(.{ .bound_expr = bound }, .{ .bounds = .{
            .require_set = switch (bound.kind) {
                .forall, .exists, .choose => false,
                .set_map, .set_filter, .function => true,
            },
            .single = bound.kind == .choose or bound.kind == .set_filter,
        } });
    }

    fn bound_expr(self: *Parser, input: BoundExpr) !void {
        var bound = input;
        assert(bound.start < self.pos);
        assert(self.pos < self.tokens.len);
        if (bound.range == null) {
            bound.range = self.result.range;
            if (bound.kind == .set_map) {
                try self.expect(brace_close);
                self.result = .{ .node = try self.node(bound.start, .{ .set_map = .{
                    .elem = bound.element,
                    .bounds = bound.range.?,
                } }) };
                return;
            }
            try self.expect(if (bound.kind == .function) "|->" else ":");
            return self.call(.{ .bound_expr = bound }, .{ .expr = operand_context(bound.context) });
        }
        const body = self.result.node;
        const range = bound.range.?;
        const expr: ast.Expr = switch (bound.kind) {
            .forall, .exists => .{ .quant = .{
                .is_forall = bound.kind == .forall,
                .bounds = range,
                .body = body,
            } },
            .choose => .{ .choose = .{
                .bound = self.store.bounds.items[range.start],
                .body = body,
            } },
            .set_filter => blk: {
                try self.expect(brace_close);
                break :blk .{ .set_filter = .{
                    .bound = self.store.bounds.items[range.start],
                    .pred = body,
                } };
            },
            .function => blk: {
                try self.expect("]");
                break :blk .{ .fcn_def = .{ .bounds = range, .body = body, .rec_name = none } };
            },
            .set_map => unreachable,
        };
        self.result = .{ .node = try self.node(bound.start, expr) };
    }

    fn set_start(self: *Parser, start: u32) !void {
        assert(self.tokens[start].is(brace_open));
        assert(self.pos == start + 1);
        if (self.peek(0).is(brace_close)) return self.sequence(.{ .kind = .set, .start = start });
        if (self.bound_head(start + 1, false) and self.top_marker(start, ":", ",")) {
            return self.start_bounds(.{ .kind = .set_filter, .start = start, .context = .{} });
        }
        try self.call(.{ .set = start }, .{ .expr = .{} });
    }

    fn set_tail(self: *Parser, start: u32) !void {
        const first = self.result.node;
        assert(first < self.store.nodes.items.len);
        assert(self.tokens[start].is(brace_open));
        if (self.eat(":")) {
            return self.start_bounds(.{
                .kind = .set_map,
                .start = start,
                .context = .{},
                .element = first,
            });
        }
        var values: std.ArrayList(NodeId) = .empty;
        try values.append(self.scratch, first);
        if (self.eat(brace_close)) {
            defer values.deinit(self.scratch);
            self.result = .{ .node = try self.op(start, .set_enum, values.items) };
            return;
        }
        try self.expect(",");
        try self.call(.{ .sequence = .{
            .kind = .set,
            .start = start,
            .values = values,
            .waiting = true,
        } }, .{ .expr = .{} });
    }

    fn bracket_start(self: *Parser, start: u32, context: Context) !void {
        assert(self.tokens[start].is("["));
        assert(self.pos == start + 1);
        const first = self.peek(0);
        const second = self.peek(1);
        if ((first.kind == .ident or first.kind == .keyword) and
            (second.is("|->") or second.is(":")))
        {
            return self.record(.{ .start = start, .is_record = second.is("|->") });
        }
        if (self.bound_head(start + 1, true) and self.top_marker(start, "|->", "->")) {
            return self.start_bounds(.{ .kind = .function, .start = start, .context = .{} });
        }
        try self.call(.{ .bracket = .{ .start = start, .context = context } }, .{ .expr = .{} });
    }

    fn bracket_tail(self: *Parser, start: u32, context: Context) !void {
        const value = self.result.node;
        assert(self.tokens[start].is("["));
        assert(value < self.store.nodes.items.len);
        if (self.eat("EXCEPT")) {
            try self.except(.{ .start = start, .base = value });
        } else if (self.eat("->")) {
            try self.call(.{ .fn_set = .{ .start = start, .domain = value } }, .{ .expr = .{} });
        } else if (self.eat("]_")) {
            try self.call(
                .{ .action = .{ .start = start, .kind = .box_act, .action = value } },
                .{ .expr = subscript_context(context) },
            );
        } else {
            return error.ExpectedBracketForm;
        }
    }

    fn bound_head(self: *const Parser, start: u32, multiple: bool) bool {
        assert(start < self.tokens.len);
        assert(start == self.pos);
        var index = start;
        if (self.tokens[index].is("<<")) {
            const close = self.pairs[index];
            assert(close != none);
            index += 1;
            while (index < close) {
                if (self.tokens[index].kind != .ident) return false;
                index += 1;
                if (index == close) break;
                if (!self.tokens[index].is(",")) return false;
                index += 1;
                if (index == close) return false;
            }
            if (close == start + 1 or !self.tokens[close].is(">>")) return false;
            index = close + 1;
        } else {
            while (self.tokens[index].kind == .ident) {
                index += 1;
                if (!multiple or !self.tokens[index].is(",")) break;
                index += 1;
            }
        }
        return index > start and self.tokens[index].is("\\in");
    }

    fn top_marker(self: *const Parser, open: u32, want: []const u8, stop: []const u8) bool {
        const close = self.pairs[open];
        assert(close != none);
        assert(close > open);
        var index = open + 1;
        var bound_headers: u32 = 0;
        // `->` tokens still owed to CASE arms (`CASE p -> e [] q -> f`), not to the bracket.
        var case_arrows: u32 = 0;
        var in_case = false;
        while (index < close) {
            const token = self.tokens[index];
            if (want[0] == ':') {
                if (introduces_bound_header(token)) bound_headers += 1;
                if (token.is(":") and bound_headers > 0) {
                    bound_headers -= 1;
                    index += 1;
                    continue;
                }
            }
            if (token.is("CASE") or (in_case and token.is("[]"))) {
                in_case = true;
                case_arrows += 1;
            } else if (case_arrows > 0 and token.is("->")) {
                case_arrows -= 1;
                index += 1;
                continue;
            }
            if (bound_headers == 0) {
                if (token.is(want)) return true;
                if (token.is(stop)) return false;
            }
            const pair = self.pairs[index];
            index = if (pair != none) pair + 1 else index + 1;
        }
        return false;
    }

    fn record(self: *Parser, input: Record) !void {
        var frame = input;
        assert(self.tokens[frame.start].is("["));
        assert(frame.fields.items.len < self.tokens.len);
        if (frame.pending != none) {
            for (frame.fields.items) |field| {
                if (field.name == frame.pending) return error.DuplicateRecordField;
            }
            try frame.fields.append(self.scratch, .{
                .name = frame.pending,
                .node = self.result.node,
            });
            if (self.eat("]")) {
                defer frame.fields.deinit(self.scratch);
                const range = try self.slice(
                    ast.FieldNode,
                    &self.store.field_nodes,
                    frame.fields.items,
                );
                self.result = .{ .node = try self.node(frame.start, if (frame.is_record)
                    .{ .record = range }
                else
                    .{ .record_set = range }) };
                return;
            }
            try self.expect(",");
        }
        frame.pending = try self.name(true);
        try self.expect(if (frame.is_record) "|->" else ":");
        try self.call(.{ .record = frame }, .{ .expr = .{} });
    }

    fn except(self: *Parser, input: Except) !void {
        var frame = input;
        assert(self.tokens[frame.start].is("["));
        assert(frame.base < self.store.nodes.items.len);
        switch (frame.state) {
            .update => try self.expect("!"),
            .key => try frame.path.append(self.scratch, .{
                .is_field = false,
                .key_node = self.result.node,
                .field_name = none,
            }),
            .value => {
                const path = try self.slice(
                    ast.ExceptPathElem,
                    &self.store.except_paths,
                    frame.path.items,
                );
                try frame.updates.append(self.scratch, .{
                    .path = path,
                    .value = self.result.node,
                });
                if (self.eat("]")) {
                    defer frame.updates.deinit(self.scratch);
                    defer frame.path.deinit(self.scratch);
                    self.result = .{ .node = try self.node(frame.start, .{ .except = .{
                        .base = frame.base,
                        .updates = try self.slice(
                            ast.ExceptUpdate,
                            &self.store.except_updates,
                            frame.updates.items,
                        ),
                    } }) };
                    return;
                }
                try self.expect(",");
                try self.expect("!");
                frame.path.clearRetainingCapacity();
            },
        }
        while (self.eat(".")) {
            try frame.path.append(self.scratch, .{
                .is_field = true,
                .field_name = try self.name(true),
                .key_node = none,
            });
        }
        if (self.eat("[")) {
            frame.state = .key;
            return self.call(.{ .except = frame }, .{ .sequence = .{
                .kind = .except_key,
                .start = self.pos - 1,
            } });
        }
        if (frame.path.items.len == 0) return error.ExpectedExceptPath;
        try self.expect("=");
        frame.state = .value;
        try self.call(.{ .except = frame }, .{ .expr = .{} });
    }

    fn branch(self: *Parser, input: If) !void {
        var frame = input;
        const value = self.result.node;
        assert(value < self.store.nodes.items.len);
        assert(self.tokens[frame.start].is("IF"));
        if (frame.cond == none) {
            frame.cond = value;
            try self.expect("THEN");
        } else if (frame.then_br == none) {
            frame.then_br = value;
            try self.expect("ELSE");
        } else {
            self.result = .{ .node = try self.node(frame.start, .{ .if_expr = .{
                .cond = frame.cond,
                .then_br = frame.then_br,
                .else_br = value,
            } }) };
            return;
        }
        try self.call(.{ .branch = frame }, .{ .expr = operand_context(frame.context) });
    }

    fn cases(self: *Parser, input: Case) !void {
        var frame = input;
        assert(self.tokens[frame.start].is("CASE"));
        assert(frame.arms.items.len < self.tokens.len);
        const context = operand_context(frame.context);
        switch (frame.state) {
            .arm => {},
            .guard => {
                frame.guard = self.result.node;
                try self.expect("->");
                frame.state = .body;
                return self.call(.{ .cases = frame }, .{ .expr = context });
            },
            .body => {
                try frame.arms.append(self.scratch, .{
                    .guard = frame.guard,
                    .body = self.result.node,
                });
                if (!self.eat("[]")) return self.finish_case(frame, none);
            },
            .other => return self.finish_case(frame, self.result.node),
        }
        const other = self.eat("OTHER");
        if (other) try self.expect("->");
        frame.state = if (other) .other else .guard;
        try self.call(.{ .cases = frame }, .{ .expr = context });
    }

    fn finish_case(self: *Parser, input: Case, other: NodeId) !void {
        var frame = input;
        assert(other != none or frame.arms.items.len > 0);
        assert(frame.start < self.pos);
        defer frame.arms.deinit(self.scratch);
        self.result = .{ .node = try self.node(frame.start, .{ .case_expr = .{
            .arms = try self.slice(ast.CaseArm, &self.store.case_arms, frame.arms.items),
            .other = other,
        } }) };
    }

    fn fairness(self: *Parser, start: u32, kind: ast.OpKind, subscript: NodeId) !void {
        assert(kind == .wf or kind == .sf);
        assert(start < self.pos);
        if (subscript == none) {
            const vars = self.result.node;
            try self.expect("(");
            try self.push(.{ .fairness = .{ .start = start, .kind = kind, .subscript = vars } });
            return self.call(.{ .close = ")" }, .{ .expr = .{} });
        }
        self.result = .{ .node = try self.op(start, kind, &.{ subscript, self.result.node }) };
    }

    fn junction(self: *Parser, input: Junction) !void {
        var frame = input;
        const bullet = self.tokens[frame.start];
        assert(bullet.is("/\\") or bullet.is("\\/"));
        assert(frame.start <= self.pos);
        if (self.pos > frame.start) try frame.items.append(self.scratch, self.result.node);
        const token = self.peek(0);
        if (token.col == bullet.col and self.eat(bullet.text)) {
            return self.call(.{ .junction = frame }, .{ .expr = .{ .bullet_col = bullet.col } });
        }
        assert(frame.items.items.len > 0);
        defer frame.items.deinit(self.scratch);
        const kind: ast.OpKind = if (bullet.is("/\\")) .conj_list else .disj_list;
        self.result = .{ .node = try self.op(frame.start, kind, frame.items.items) };
    }

    fn start_named_body(self: *Parser, start: u32, context: Context, token: lexer.Token) !void {
        assert(start < self.pos);
        assert(token.is("LAMBDA") or token.is("\\AA") or token.is("\\EE"));
        var continuation: Frame = undefined;
        if (token.is("LAMBDA")) {
            var params: std.ArrayList(ast.Param) = .empty;
            defer params.deinit(self.scratch);
            while (true) {
                try params.append(self.scratch, .{ .name = try self.name(false), .arity = 0 });
                if (!self.eat(",")) break;
            }
            continuation = .{ .lambda = .{
                .start = start,
                .params = try self.slice(ast.Param, &self.store.params, params.items),
            } };
        } else {
            continuation = .{ .temporal = .{
                .start = start,
                .is_forall = token.is("\\AA"),
                .names = try self.name_list(true),
            } };
        }
        try self.expect(":");
        try self.call(continuation, .{ .expr = operand_context(context) });
    }

    fn name_list(self: *Parser, multiple: bool) !Range {
        assert(self.pos < self.tokens.len);
        var names: std.ArrayList(ast.StrId) = .empty;
        defer names.deinit(self.scratch);
        try self.collect_names(&names, multiple);
        assert(names.items.len > 0);
        return self.slice(ast.StrId, &self.store.str_ids, names.items);
    }

    fn collect_names(self: *Parser, names: *std.ArrayList(ast.StrId), multiple: bool) !void {
        assert(self.pos < self.tokens.len);
        assert(!self.pool.read_only);
        while (true) {
            try names.append(self.scratch, try self.name(false));
            if (!multiple or !self.eat(",")) break;
        }
    }

    fn collect_var_names(
        self: *Parser,
        names: *std.ArrayList(ast.StrId),
        positions: *std.ArrayList(u64),
    ) !void {
        assert(self.pos < self.tokens.len);
        assert(names.items.len == positions.items.len);
        while (true) {
            const tok = self.peek(0);
            try names.append(self.scratch, try self.name(false));
            try positions.append(self.scratch, (@as(u64, tok.line) << 32) | tok.col);
            if (!self.eat(",")) break;
        }
    }

    fn let(self: *Parser, input: Let) !void {
        var frame = input;
        assert(self.tokens[frame.start].is("LET"));
        assert(frame.start < self.pos);
        switch (frame.state) {
            .unit => {},
            .definition => try self.add_unit(&frame.defs, &frame.insts, self.result),
            .body => {
                defer frame.defs.deinit(self.scratch);
                defer frame.insts.deinit(self.scratch);
                defer frame.recursive.deinit(self.scratch);
                self.mark_recursive(frame.defs.items, frame.recursive.items);
                self.result = .{ .node = try self.node(frame.start, .{ .let_in = .{
                    .defs = try self.slice(ast.DefId, &self.store.def_ids, frame.defs.items),
                    .insts = try self.slice(ast.InstId, &self.store.inst_ids, frame.insts.items),
                    .body = self.result.node,
                } }) };
                return;
            },
        }
        while (self.eat("RECURSIVE")) try self.declarations(&frame.recursive);
        if (self.eat("IN")) {
            if (frame.defs.items.len == 0 and frame.insts.items.len == 0) {
                return error.ExpectedDefinition;
            }
            frame.state = .body;
            return self.call(.{ .let = frame }, .{ .expr = operand_context(frame.context) });
        }
        frame.state = .definition;
        try self.call(.{ .let = frame }, .{ .definition_start = {} });
    }

    fn definition_start(self: *Parser) !void {
        const start = self.pos;
        const is_local = self.eat("LOCAL");
        assert(self.module_name != none);
        if (self.peek(0).is("INSTANCE")) {
            return self.start_instance(start, none, .{}, is_local);
        }
        assert(start <= self.pos);
        const first = self.peek(0);
        const next_token = self.peek(1);
        var params: std.ArrayList(ast.Param) = .empty;
        defer params.deinit(self.scratch);
        var name_id: ast.StrId = undefined;
        if (first.kind == .op and is_prefix_definition(first) and next_token.kind == .ident) {
            _ = self.next();
            name_id = try self.intern_name(if (first.is("-")) "-." else first.text);
            try params.append(self.scratch, .{ .name = try self.name(false), .arity = 0 });
        } else {
            if (first.kind != .ident) return error.ExpectedDefinition;
            const first_name = try self.name(false);
            name_id = first_name;
            if (self.eat("(")) {
                if (!self.eat(")")) {
                    while (true) {
                        try params.append(self.scratch, try self.parameter(false));
                        if (!self.eat(",")) break;
                    }
                    try self.expect(")");
                }
            } else if (self.eat("[")) {
                return self.call(.{ .definition_bounds = .{
                    .start = start,
                    .name = name_id,
                    .params = .{},
                    .is_local = is_local,
                } }, .{ .bounds = .{ .require_set = true } });
            } else if (next_token.kind == .op and (postfix_ops.has(next_token.text) or
                (binary_ops.has(next_token.text) and self.peek(1).kind == .ident)))
            {
                _ = self.next();
                name_id = try self.intern_name(next_token.text);
                try params.append(self.scratch, .{ .name = first_name, .arity = 0 });
                if (!postfix_ops.has(next_token.text)) {
                    try params.append(self.scratch, .{ .name = try self.name(false), .arity = 0 });
                }
            }
        }
        try self.definition_rhs(.{
            .start = start,
            .name = name_id,
            .params = try self.slice(ast.Param, &self.store.params, params.items),
            .is_local = is_local,
        });
    }

    fn parameter(self: *Parser, recursive: bool) !ast.Param {
        const token = self.peek(0);
        assert(token.line > 0);
        assert(token.col > 0);
        if (token.kind == .ident) {
            const name_id = try self.name(false);
            var arity: u8 = 0;
            if (self.eat("(")) {
                while (true) {
                    if (!self.eat("_")) {
                        if (!recursive) return error.ExpectedOperatorParameter;
                        _ = try self.name(false);
                    }
                    if (arity == std.math.maxInt(u8)) return error.OperatorArityOverflow;
                    arity += 1;
                    if (!self.eat(",")) break;
                }
                try self.expect(")");
            }
            return .{ .name = name_id, .arity = arity };
        }
        if (self.eat("_")) {
            const operator = self.peek(0);
            if (operator.kind != .op or !is_operator(operator)) return error.ExpectedOperator;
            _ = self.next();
            return .{
                .name = try self.intern_name(operator.text),
                .arity = if (self.eat("_")) 2 else 1,
            };
        }
        if (token.kind == .op and is_prefix_definition(token)) {
            _ = self.next();
            try self.expect("_");
            const operator = if (token.is("-")) "-." else token.text;
            return .{ .name = try self.intern_name(operator), .arity = 1 };
        }
        return error.ExpectedOperatorParameter;
    }

    fn definition_bounds(self: *Parser, input: Definition) !void {
        var frame = input;
        assert(frame.bounds == null);
        assert(frame.start < self.pos);
        frame.bounds = self.result.range;
        try self.expect("]");
        try self.definition_rhs(frame);
    }

    fn definition_rhs(self: *Parser, frame: Definition) !void {
        assert(frame.start < self.pos);
        assert(frame.name != none);
        try self.expect("==");
        if (self.peek(0).is("INSTANCE")) {
            if (frame.bounds != null) return error.UnexpectedInstance;
            return self.start_instance(frame.start, frame.name, frame.params, frame.is_local);
        }
        try self.call(.{ .definition_body = frame }, .{ .expr = .{} });
    }

    fn definition_body(self: *Parser, frame: Definition) !void {
        var body = self.result.node;
        assert(body < self.store.nodes.items.len);
        assert(frame.name != none);
        if (frame.bounds) |range| {
            body = try self.node(frame.start, .{ .fcn_def = .{
                .bounds = range,
                .body = body,
                .rec_name = frame.name,
            } });
        }
        self.result = .{ .definition = try self.store.add_def(self.gpa, .{
            .name = frame.name,
            .params = frame.params,
            .body = body,
            .is_local = frame.is_local,
            .is_recursive = false,
            .inst_id = none,
            .loc = self.loc(frame.start),
        }) };
    }

    fn start_instance(
        self: *Parser,
        start: u32,
        alias: ast.StrId,
        params: Range,
        is_local: bool,
    ) !void {
        assert(start <= self.pos);
        assert(self.peek(0).is("INSTANCE"));
        try self.expect("INSTANCE");
        const frame: Instance = .{
            .start = start,
            .value = .{
                .alias = alias,
                .module_name = try self.name(false),
                .params = params,
                .substs = .{},
                .is_local = is_local,
                .loc = undefined,
            },
        };
        if (self.eat("WITH")) return self.instance(frame);
        try self.finish_instance(frame);
    }

    fn instance(self: *Parser, input: Instance) !void {
        var frame = input;
        assert(frame.start < self.pos);
        assert(frame.value.module_name != none);
        if (frame.pending != none) {
            try frame.items.append(self.scratch, .{
                .target = frame.pending,
                .expr = self.result.node,
            });
            if (!self.eat(",")) return self.finish_instance(frame);
        }
        const target = self.peek(0);
        if (target.kind != .ident and !is_operator(target)) return error.ExpectedSubstitutionTarget;
        _ = self.next();
        frame.pending = try self.intern_name(target.text);
        try self.expect("<-");
        try self.call(.{ .instance = frame }, .{ .expr = .{ .allow_bare_op = true } });
    }

    fn finish_instance(self: *Parser, input: Instance) !void {
        var frame = input;
        assert(frame.start < self.pos);
        assert(frame.value.module_name != none);
        defer frame.items.deinit(self.scratch);
        frame.value.loc = self.loc(frame.start);
        frame.value.substs = try self.slice(ast.Subst, &self.store.substs, frame.items.items);
        self.result = .{ .instance = try self.store.add_inst(self.gpa, frame.value) };
    }

    fn looks_like_definition(self: *const Parser) bool {
        assert(self.pos < self.tokens.len);
        assert(self.tokens.len == self.pairs.len);
        const first = self.peek(0);
        const second = self.peek(1);
        if (first.kind == .ident) {
            if (second.is("==")) return true;
            if (second.is("(") or second.is("[")) {
                const end = self.pairs[self.pos + 1];
                return end != none and self.tokens[end + 1].is("==");
            }
            if (second.kind == .op and postfix_ops.has(second.text)) return self.peek(2).is("==");
            return second.kind == .op and binary_ops.has(second.text) and
                self.peek(2).kind == .ident and self.peek(3).is("==");
        }
        return first.kind == .op and is_prefix_definition(first) and second.kind == .ident and
            self.peek(2).is("==");
    }

    fn declarations(self: *Parser, into: *std.ArrayList(ast.StrId)) !void {
        assert(self.pos < self.tokens.len);
        assert(!self.pool.read_only);
        while (true) {
            const param = try self.parameter(true);
            try into.append(self.scratch, param.name);
            if (!self.eat(",")) break;
        }
    }

    fn constant_declarations(self: *Parser, into: *std.ArrayList(ast.Param)) !void {
        assert(self.pos < self.tokens.len);
        assert(!self.pool.read_only);
        while (true) {
            const param = try self.parameter(true);
            try into.append(self.scratch, param);
            if (!self.eat(",")) break;
        }
    }

    fn add_unit(
        self: *Parser,
        defs: *std.ArrayList(ast.DefId),
        insts: *std.ArrayList(ast.InstId),
        result: Result,
    ) !void {
        switch (result) {
            .definition => |id| {
                assert(id < self.store.defs.items.len);
                try defs.append(self.scratch, id);
            },
            .instance => |id| {
                assert(id < self.store.insts.items.len);
                try insts.append(self.scratch, id);
                const inst = self.store.insts.items[id];
                if (inst.alias == none) return;
                assert(self.pool.get(inst.alias).len > 0);
                // A named instance is also a definition so `I!Op` resolves through scope.
                const def_id = try self.store.add_def(self.gpa, .{
                    .name = inst.alias,
                    .params = inst.params,
                    .body = none,
                    .is_local = inst.is_local,
                    .is_recursive = false,
                    .inst_id = id,
                    .loc = inst.loc,
                });
                try defs.append(self.scratch, def_id);
            },
            else => unreachable,
        }
    }

    fn mark_recursive(self: *Parser, defs: []const ast.DefId, recursive: []const ast.StrId) void {
        assert(defs.len <= self.store.defs.items.len);
        assert(recursive.len <= self.tokens.len);
        if (recursive.len == 0) return;
        for (defs) |id| {
            const def = &self.store.defs.items[id];
            def.is_recursive = std.mem.indexOfScalar(ast.StrId, recursive, def.name) != null;
        }
    }

    fn module(self: *Parser) !ast.ModuleId {
        assert(self.pos == 0);
        assert(self.module_name == none);
        var modules: std.ArrayList(Module) = .empty;
        defer modules.deinit(self.scratch);
        var root: ast.ModuleId = none;
        while (true) {
            if (modules.items.len == 0) {
                if (root != none and (self.imports == null or self.peek(0).kind == .eof)) {
                    return root;
                }
                try modules.append(self.scratch, try self.module_header());
            }
            const active = &modules.items[modules.items.len - 1];
            self.module_name = active.name;
            const token = self.peek(0);
            switch (token.kind) {
                .sep => {
                    if (self.peek(1).is("MODULE")) {
                        try modules.append(self.scratch, try self.module_header());
                    } else {
                        _ = self.next();
                    }
                },
                .end => {
                    _ = self.next();
                    const id = try self.finish_module(active);
                    _ = modules.pop();
                    if (modules.items.len == 0) {
                        if (root == none) root = id;
                    } else {
                        const enclosing = &modules.items[modules.items.len - 1];
                        try enclosing.submodules.append(self.scratch, id);
                    }
                },
                .eof => return error.UnterminatedModule,
                else => {
                    const first_inst: u32 = @intCast(self.store.insts.items.len);
                    try self.module_unit(active);
                    if (self.imports != null) {
                        for (self.store.insts.items[first_inst..]) |inst| {
                            try active.imports.append(self.scratch, inst.module_name);
                        }
                    }
                },
            }
        }
    }

    fn module_header(self: *Parser) !Module {
        assert(self.frames.items.len == 0);
        assert(self.pos < self.tokens.len);
        const hdr = self.peek(0);
        if (hdr.kind != .sep) return error.ExpectedModuleHeader;
        _ = self.next();
        try self.expect("MODULE");
        const name_id = try self.name(false);
        if (self.peek(0).kind != .sep) return error.ExpectedModuleHeader;
        _ = self.next();
        const extends = if (self.eat("EXTENDS")) try self.name_list(true) else Range{};
        return .{
            .name = name_id,
            .start_pos = (@as(u64, hdr.line) << 32) | hdr.col,
            .extends = extends,
        };
    }

    fn module_unit(self: *Parser, active: *Module) !void {
        const token = self.peek(0);
        assert(active.name == self.module_name);
        assert(token.kind != .eof);
        if (token.is("VARIABLE") or token.is("VARIABLES")) {
            _ = self.next();
            try self.collect_var_names(&active.variables, &active.var_pos);
        } else if (token.is("RECURSIVE")) {
            _ = self.next();
            try self.declarations(&active.recursive);
        } else if (token.is("CONSTANT") or token.is("CONSTANTS")) {
            _ = self.next();
            try self.constant_declarations(&active.constants);
        } else if (token.is("ASSUME") or token.is("ASSUMPTION") or token.is("AXIOM") or
            is_theorem(token))
        {
            try self.statement(active, is_theorem(token));
        } else if (token.is("USE") or token.is("HIDE")) {
            const is_hide = token.is("HIDE");
            _ = self.next();
            if (is_hide) {
                try self.validate_hide_facts();
            } else {
                try self.collect_use_defs(active);
            }
            self.skip_proof();
        } else {
            const result = try self.run(.{ .definition_start = {} });
            try self.add_unit(&active.defs, &active.insts, result);
        }
    }

    fn statement(self: *Parser, active: *Module, theorem: bool) !void {
        const start = self.pos;
        const token = self.next();
        assert(self.module_name == active.name);
        assert(token.kind == .keyword);
        const name_id = if (self.peek(0).kind == .ident and self.peek(1).is("==")) blk: {
            const id = try self.name(false);
            try self.expect("==");
            break :blk id;
        } else none;
        if (theorem and self.peek(0).is("ASSUME")) {
            self.skip_sequent_theorem();
            if (name_id != none) {
                const id = try self.store.add_def(self.gpa, .{
                    .name = name_id,
                    .params = .{},
                    .body = none,
                    .is_local = false,
                    .is_recursive = false,
                    .is_statement = true,
                    .is_theorem = true,
                    .is_sequent = true,
                    .inst_id = none,
                    .loc = self.loc(start),
                });
                try active.defs.append(self.scratch, id);
            }
            return;
        }
        const body = (try self.run(.{ .expr = .{} })).node;
        assert(body < self.store.nodes.items.len);
        // Named assumptions and theorems are 0-arity definitions later expressions may cite.
        if (name_id != none) {
            const id = try self.store.add_def(self.gpa, .{
                .name = name_id,
                .params = .{},
                .body = body,
                .is_local = false,
                .is_recursive = false,
                .is_statement = true,
                .is_theorem = theorem,
                .inst_id = none,
                .loc = self.loc(start),
            });
            try active.defs.append(self.scratch, id);
        }
        if (!theorem) {
            try active.assumes.append(self.scratch, .{
                .name = name_id,
                .body = body,
                .is_axiom = token.is("AXIOM"),
                .loc = self.loc(start),
            });
            return;
        }
        const proof = self.peek(0);
        if (proof.kind == .step or proof.is("PROOF") or proof.is("BY") or
            proof.is("OBVIOUS") or proof.is("OMITTED"))
        {
            self.skip_proof();
        }
    }

    /// Skips `ASSUME ... PROVE ... [proof]` in TLAPS-style theorems; TLC ignores theorems.
    fn skip_sequent_theorem(self: *Parser) void {
        assert(self.frames.items.len == 0);
        assert(self.peek(0).is("ASSUME"));
        var depth: u32 = 0;
        while (true) {
            const token = self.peek(0);
            if (token.kind == .eof or token.kind == .end or token.kind == .sep) return;
            if (token.is("ASSUME")) {
                _ = self.next();
                depth += 1;
            } else if (token.is("PROVE")) {
                _ = self.next();
                assert(depth > 0);
                depth -= 1;
                if (depth == 0) break;
            } else if (self.pairs[self.pos] != none) {
                self.pos = self.pairs[self.pos] + 1;
            } else {
                _ = self.next();
            }
        }
        assert(depth == 0);
        self.skip_proof();
    }

    /// Proofs have no entries in the model-checking AST. A proof (or the `PROVE` formula before
    /// it) ends at the next module unit: a unit keyword or a definition outside every `LET` and,
    /// once a step `<n>` has been seen, at or left of that step's column (definitions after
    /// `DEFINE` and `ASSUME`/`USE` inside steps sit right of their step).
    fn skip_proof(self: *Parser) void {
        assert(self.frames.items.len == 0);
        assert(self.module_name != none);
        var step_col: u32 = 0;
        var lets: u32 = 0;
        while (self.pos < self.tokens.len) {
            const token = self.peek(0);
            if (token.kind == .eof or token.kind == .end or token.kind == .sep) return;
            if (token.kind == .step) {
                step_col = if (step_col == 0) token.col else @min(step_col, token.col);
            } else if (token.is("LET")) {
                lets += 1;
            } else if (token.is("IN") and lets > 0) {
                lets -= 1;
            } else if (lets == 0 and (step_col == 0 or token.col <= step_col) and
                ((token.kind == .keyword and unit_keywords.has(token.text)) or
                    self.looks_like_definition())) return;
            const pair = self.pairs[self.pos];
            if (pair != none) {
                self.pos = pair + 1;
            } else {
                _ = self.next();
            }
        }
    }

    /// SANY allows only theorem, assumption, step, or MODULE names as facts in HIDE.
    fn collect_use_defs(self: *Parser, active: *Module) !void {
        assert(self.frames.items.len == 0);
        assert(self.module_name == active.name);
        if (!self.eat("DEF") and !self.eat("DEFS")) return;
        while (self.pos < self.tokens.len) {
            const tok = self.peek(0);
            if (tok.kind != .ident) return;
            _ = self.next();
            if (self.peek(0).is("!")) {
                while (self.eat("!")) {
                    if (self.pos < self.tokens.len) _ = self.next();
                }
            } else {
                const sid = try self.pool.intern(self.gpa, tok.text);
                try active.use_defs.append(self.scratch, sid);
            }
            if (!self.eat(",")) return;
        }
    }

    fn validate_hide_facts(self: *Parser) !void {
        assert(self.frames.items.len == 0);
        assert(self.module_name != none);
        while (self.pos < self.tokens.len) {
            const tok = self.peek(0);
            if (tok.kind == .eof or tok.kind == .end or tok.kind == .sep) return;
            if (tok.is("DEF") or tok.is("DEFS")) return;
            if (tok.kind == .keyword and unit_keywords.has(tok.text)) return;
            if (self.looks_like_definition()) return;
            if (self.eat("MODULE")) {
                if (self.peek(0).kind != .ident) return error.InvalidHideFact;
                _ = self.next();
            } else if (tok.kind == .ident or tok.kind == .step) {
                _ = self.next();
                while (self.eat("!")) {
                    if (self.peek(0).kind != .ident and self.peek(0).kind != .integer and
                        !self.peek(0).is(":")) return error.InvalidHideFact;
                    _ = self.next();
                }
            } else {
                return error.InvalidHideFact;
            }
            if (!self.eat(",")) return;
        }
    }

    fn finish_module(self: *Parser, active: *Module) !ast.ModuleId {
        assert(self.module_name == active.name);
        assert(self.frames.items.len == 0);
        defer active.imports.deinit(self.scratch);
        defer active.variables.deinit(self.scratch);
        defer active.var_pos.deinit(self.scratch);
        defer active.constants.deinit(self.scratch);
        defer active.defs.deinit(self.scratch);
        defer active.insts.deinit(self.scratch);
        defer active.assumes.deinit(self.scratch);
        defer active.submodules.deinit(self.scratch);
        defer active.use_defs.deinit(self.scratch);
        defer active.recursive.deinit(self.scratch);
        self.mark_recursive(active.defs.items, active.recursive.items);
        if (self.imports) |imports| {
            const start: u32 = @intCast(imports.names.items.len);
            const extends = ast.AstStore.get_slice(ast.StrId, &self.store.str_ids, active.extends);
            try imports.names.appendSlice(imports.allocator, extends);
            try imports.names.appendSlice(imports.allocator, active.imports.items);
            const end: u32 = @intCast(imports.names.items.len);
            try imports.modules.append(imports.allocator, .{ .start = start, .len = end - start });
        }
        const id = try self.store.add_module(self.gpa, .{
            .name = active.name,
            .start_pos = active.start_pos,
            .extends = active.extends,
            .variables = try self.slice(ast.StrId, &self.store.str_ids, active.variables.items),
            .var_pos = try self.slice(u64, &self.store.var_pos, active.var_pos.items),
            .constants = try self.slice(ast.Param, &self.store.params, active.constants.items),
            .defs = try self.slice(ast.DefId, &self.store.def_ids, active.defs.items),
            .insts = try self.slice(ast.InstId, &self.store.inst_ids, active.insts.items),
            .assumes = try self.slice(ast.AssumeDecl, &self.store.assumes, active.assumes.items),
            .submodules = try self.slice(
                ast.ModuleId,
                &self.store.module_ids,
                active.submodules.items,
            ),
            .use_defs = try self.slice(ast.StrId, &self.store.str_ids, active.use_defs.items),
        });
        for (active.submodules.items) |child| {
            assert(child < id);
            self.store.modules.items[child].parent_module = id;
        }
        return id;
    }
};

const unit_keywords = std.StaticStringMap(void).initComptime(.{
    .{"VARIABLE"},    .{"VARIABLES"}, .{"CONSTANT"}, .{"CONSTANTS"},
    .{"RECURSIVE"},   .{"LOCAL"},     .{"INSTANCE"}, .{"ASSUME"},
    .{"ASSUMPTION"},  .{"AXIOM"},     .{"THEOREM"},  .{"LEMMA"},
    .{"PROPOSITION"}, .{"COROLLARY"}, .{"USE"},      .{"HIDE"},
});

fn introduces_bound_header(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return token.is("\\A") or token.is("\\E") or token.is("CHOOSE") or token.is("LAMBDA") or
        token.is("\\AA") or token.is("\\EE");
}

fn is_theorem(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return token.is("THEOREM") or token.is("LEMMA") or token.is("PROPOSITION") or
        token.is("COROLLARY");
}

fn is_prefix_definition(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return token.kind == .op and (prefix_ops.has(token.text) or token.is("-."));
}

fn is_operator(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    if (token.kind != .keyword and token.kind != .op) return false;
    return prefix_ops.has(token.text) or binary_ops.has(token.text) or
        postfix_ops.has(token.text) or token.is("-.");
}

fn is_qualified_part(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return token.kind == .ident or is_operator(token);
}

fn is_bang_part(token: lexer.Token) bool {
    assert(token.line > 0);
    assert(token.col > 0);
    return is_qualified_part(token) or token.kind == .integer or
        token.is("<<") or token.is(">>") or token.is(":") or token.is("@") or token.is("(");
}

fn operand_context(context: Context) Context {
    assert(context.bullet_col <= lexer.source_size_max * 8 + 1);
    assert(context.min <= 16);
    return .{ .bullet_col = context.bullet_col };
}

fn subscript_context(context: Context) Context {
    assert(context.bullet_col <= lexer.source_size_max * 8 + 1);
    assert(context.min <= 16);
    return .{ .bullet_col = context.bullet_col, .subscript = true };
}

test "parse all official and adversarial module ASTs" {
    const gpa = std.testing.allocator;
    const probe = lexer.fixtures[0] ++ ".tla";
    std.Io.Dir.cwd().access(std.testing.io, probe, .{}) catch return error.SkipZigTest;
    inline for (lexer.fixtures) |base| {
        const source = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            base ++ ".tla",
            gpa,
            .limited(lexer.source_size_max),
        );
        defer gpa.free(source);
        var pool: intern.StringPool = undefined;
        try pool.init_in_place(gpa);
        defer pool.deinit(gpa);
        var store: ast.AstStore = undefined;
        ast.AstStore.init_in_place(&store);
        defer store.deinit(gpa);
        var diagnostic: Diagnostic = .{};
        const module_id = parse_module_diagnostic(
            gpa,
            &pool,
            &store,
            source,
            &diagnostic,
        ) catch |err| {
            std.debug.print(
                "{s}:{d}:{d}: {s}\n",
                .{ base, diagnostic.line, diagnostic.column, @errorName(err) },
            );
            return err;
        };
        const module_ast = store.modules.items[module_id];
        try std.testing.expectEqualStrings(std.fs.path.basename(base), pool.get(module_ast.name));
        try std.testing.expect(module_ast.defs.len > 0);
        try std.testing.expectEqual(store.nodes.items.len, store.locs.items.len);
        const bullet_count = try check_bullet_lists(&store);
        const module_name = pool.get(module_ast.name);
        const no_bullets = std.mem.eql(u8, module_name, "AdvFilterMembership") or
            std.mem.eql(u8, module_name, "AdvSubsetIdentity");
        try std.testing.expectEqual(no_bullets, bullet_count == 0);
        if (std.mem.eql(u8, module_name, "Pipeline36")) {
            const next_def = try definition_named(&store, &pool, module_id, "Next");
            const next_steps = try args_for(&store, next_def.body, .disj_list);
            try std.testing.expectEqual(@as(u32, 21), next_steps.len);
        }
    }
}

fn check_bullet_lists(store: *const ast.AstStore) !u32 {
    assert(store.nodes.items.len == store.locs.items.len);
    assert(store.nodes.items.len < none);
    var count: u32 = 0;
    for (store.nodes.items, 0..) |expr, i| {
        if (expr != .op) continue;
        if (expr.op.kind != .conj_list and expr.op.kind != .disj_list) continue;
        count += 1;
        const args = ast.AstStore.get_slice(NodeId, &store.node_ids, expr.op.args);
        const loc = store.loc_of(@intCast(i));
        try std.testing.expect(args.len > 0);
        var previous_line = loc.line_start;
        for (args) |item| {
            const item_loc = store.loc_of(item);
            try std.testing.expectEqual(loc.module_name, item_loc.module_name);
            try std.testing.expect(item_loc.line_start >= previous_line);
            try std.testing.expect(item_loc.line_end <= loc.line_end);
            previous_line = item_loc.line_end;
        }
    }
    return count;
}

fn definition_named(
    store: *const ast.AstStore,
    pool: *const intern.StringPool,
    module_id: ast.ModuleId,
    name: []const u8,
) !*const ast.DefNode {
    assert(module_id < store.modules.items.len);
    assert(name.len > 0);
    const module_ast = store.modules.items[module_id];
    const defs = ast.AstStore.get_slice(ast.DefId, &store.def_ids, module_ast.defs);
    const name_id = pool.lookup(name) orelse return error.MissingDefinition;
    for (defs) |id| {
        if (store.defs.items[id].name == name_id) return &store.defs.items[id];
    }
    return error.MissingDefinition;
}

fn args_for(store: *const ast.AstStore, id: NodeId, kind: ast.OpKind) ![]const NodeId {
    assert(id < store.nodes.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    const expr = store.node(id);
    try std.testing.expect(expr == .op);
    try std.testing.expectEqual(kind, expr.op.kind);
    return ast.AstStore.get_slice(NodeId, &store.node_ids, expr.op.args);
}

test "bullet alignment separates nested lists and parenthesized infix expressions" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module_id = try parse_module(gpa, &pool, &store,
        \\---- MODULE Bullets ----
        \\Body ==
        \\  /\ TRUE
        \\  /\ \/ FALSE
        \\     \/ TRUE
        \\  /\ (FALSE /\ TRUE)
        \\====
    );
    const def = try definition_named(&store, &pool, module_id, "Body");
    const outer = try args_for(&store, def.body, .conj_list);
    try std.testing.expectEqual(@as(u32, 3), outer.len);
    const inner = try args_for(&store, outer[1], .disj_list);
    try std.testing.expectEqual(@as(u32, 2), inner.len);
    try std.testing.expectEqual(false, store.node(inner[0]).bool_lit);
    try std.testing.expectEqual(true, store.node(inner[1]).bool_lit);
    try std.testing.expectEqual(@as(u32, 2), (try args_for(&store, outer[2], .and_op)).len);
    try std.testing.expectEqual(@as(u32, 3), store.loc_of(def.body).col_start);
    try std.testing.expectEqual(@as(u32, 6), store.loc_of(outer[1]).col_start);
}

test "w29 F2: CASE as an unparenthesized function-constructor domain" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module_id = try parse_module(gpa, &pool, &store,
        \\---- MODULE CaseDomain ----
        \\F == [a \in CASE TRUE -> {1, 2} |-> a]
        \\G == [a \in CASE FALSE -> {1} [] OTHER -> {1, 2} |-> a]
        \\H == [CASE TRUE -> {1} -> {2}]
        \\====
    );
    const f = try definition_named(&store, &pool, module_id, "F");
    const f_fcn = store.node(f.body).fcn_def;
    const f_bound = store.bounds.items[f_fcn.bounds.start];
    try std.testing.expectEqual(@as(u32, 1), store.node(f_bound.set_node).case_expr.arms.len);
    const g = try definition_named(&store, &pool, module_id, "G");
    const g_bound = store.bounds.items[store.node(g.body).fcn_def.bounds.start];
    const g_case = store.node(g_bound.set_node).case_expr;
    try std.testing.expectEqual(@as(u32, 1), g_case.arms.len);
    try std.testing.expect(g_case.other != none);
    const h = try definition_named(&store, &pool, module_id, "H");
    try std.testing.expectEqual(ast.OpKind.fcn_set, store.node(h.body).op.kind);
}

test "definitions wire recursive bounds, CASE and assumptions into the store" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module_id = try parse_module(gpa, &pool, &store,
        \\---- MODULE Bounds ----
        \\EXTENDS Naturals
        \\CONSTANT K
        \\AXIOM Named == TRUE
        \\ASSUME K \in Nat
        \\RECURSIVE F(_)
        \\F[<<x, y>> \in {<<1, 2>>}] == CASE x # y -> x [] OTHER -> y
        \\B == \A x, y \in K, z \in K : x \in K
        \\Mapped == {<<x + 1, y>> \in K : x, y \in K}
        \\====
    );
    const f = try definition_named(&store, &pool, module_id, "F");
    try std.testing.expect(f.is_recursive);
    const fcn = store.node(f.body).fcn_def;
    try std.testing.expectEqual(f.name, fcn.rec_name);
    const fcn_bound = store.bounds.items[fcn.bounds.start];
    try std.testing.expect(fcn_bound.is_tuple);
    try std.testing.expectEqual(@as(u32, 2), fcn_bound.names.len);
    const case_expr = store.node(fcn.body).case_expr;
    try std.testing.expectEqual(@as(u32, 1), case_expr.arms.len);
    try std.testing.expectEqualStrings("y", pool.get(store.node(case_expr.other).ident.name));

    const b = try definition_named(&store, &pool, module_id, "B");
    const quant = store.node(b.body).quant;
    try std.testing.expect(quant.is_forall);
    const bounds = ast.AstStore.get_slice(ast.Bound, &store.bounds, quant.bounds);
    try std.testing.expectEqual(@as(u32, 2), bounds.len);
    try std.testing.expectEqual(@as(u32, 2), bounds[0].names.len);
    try std.testing.expectEqual(@as(u32, 1), bounds[1].names.len);
    const mapped = try definition_named(&store, &pool, module_id, "Mapped");
    try std.testing.expectEqual(.set_map, std.meta.activeTag(store.node(mapped.body)));

    const module_ast = store.modules.items[module_id];
    const constants = ast.AstStore.get_slice(ast.Param, &store.params, module_ast.constants);
    try std.testing.expectEqual(@as(usize, 1), constants.len);
    try std.testing.expectEqualStrings("K", pool.get(constants[0].name));
    try std.testing.expectEqual(@as(u8, 0), constants[0].arity);
    const assumptions = ast.AstStore.get_slice(ast.AssumeDecl, &store.assumes, module_ast.assumes);
    try std.testing.expectEqual(@as(u32, 2), assumptions.len);
    try std.testing.expect(assumptions[0].is_axiom);
    try std.testing.expectEqualStrings("Named", pool.get(assumptions[0].name));
    try std.testing.expect(!assumptions[1].is_axiom);
}

test "EXCEPT paths, local instances, operator parameters and action forms" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module_id = try parse_module(gpa, &pool, &store,
        \\---- MODULE Actions ----
        \\VARIABLE v
        \\Edit == [v EXCEPT ![1][2].f = @ + 1, !.g = 0]
        \\Q == LET LOCAL M == INSTANCE Other WITH S <- K
        \\         H(f(_), S) == f(S)
        \\     IN H(M!Op, M!Op(K))
        \\Temporal ==
        \\  /\ WF_v(Edit)
        \\  /\ SF_<<v>>(Edit)
        \\  /\ [Edit]_v
        \\  /\ <<Edit>>_v
        \\====
    );
    const edit = try definition_named(&store, &pool, module_id, "Edit");
    const change = store.node(edit.body).except;
    const updates = ast.AstStore.get_slice(ast.ExceptUpdate, &store.except_updates, change.updates);
    try std.testing.expectEqual(@as(u32, 2), updates.len);
    const path = ast.AstStore.get_slice(ast.ExceptPathElem, &store.except_paths, updates[0].path);
    try std.testing.expectEqual(@as(u32, 3), path.len);
    try std.testing.expectEqual(@as(i64, 1), store.node(path[0].key_node).int_lit);
    try std.testing.expectEqual(@as(i64, 2), store.node(path[1].key_node).int_lit);
    try std.testing.expectEqualStrings("f", pool.get(path[2].field_name));
    const add = try args_for(&store, updates[0].value, .add);
    try std.testing.expectEqual(.at_val, std.meta.activeTag(store.node(add[0])));

    const q = try definition_named(&store, &pool, module_id, "Q");
    const let_expr = store.node(q.body).let_in;
    const inst = store.insts.items[store.inst_ids.items[let_expr.insts.start]];
    try std.testing.expect(inst.is_local);
    try std.testing.expectEqualStrings("Other", pool.get(inst.module_name));
    try std.testing.expectEqual(@as(u32, 2), let_expr.defs.len);
    const m = store.defs.items[store.def_ids.items[let_expr.defs.start]];
    try std.testing.expectEqualStrings("M", pool.get(m.name));
    try std.testing.expectEqual(store.inst_ids.items[let_expr.insts.start], m.inst_id);
    const h = store.defs.items[store.def_ids.items[let_expr.defs.start + 1]];
    try std.testing.expectEqualStrings("H", pool.get(h.name));
    try std.testing.expectEqual(@as(u8, 1), store.params.items[h.params.start].arity);
    const call = store.node(let_expr.body).apply;
    const values = ast.AstStore.get_slice(NodeId, &store.node_ids, call.args);
    try std.testing.expectEqualStrings("M", pool.get(store.node(values[0]).ident.module_alias));
    try std.testing.expectEqualStrings("Op", pool.get(store.node(values[1]).apply.op_name));

    const temporal = try definition_named(&store, &pool, module_id, "Temporal");
    const items = try args_for(&store, temporal.body, .conj_list);
    const operators = [_]ast.OpKind{ .wf, .sf, .box_act, .angle_act };
    try std.testing.expectEqual(operators.len, items.len);
    for (items, operators) |item, kind| {
        const action_args = try args_for(&store, item, kind);
        try std.testing.expectEqual(@as(u32, 2), action_args.len);
    }
}

test "deep expressions use the explicit stack and syntax errors preserve existing ASTs" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var source: std.ArrayList(u8) = .empty;
    defer source.deinit(gpa);
    try source.appendSlice(gpa, "---- MODULE Deep ----\nA == ");
    try source.appendNTimes(gpa, '(', 4096);
    try source.appendSlice(gpa, "TRUE");
    try source.appendNTimes(gpa, ')', 4096);
    try source.appendSlice(gpa, "\n====");
    const module_id = try parse_module(gpa, &pool, &store, source.items);
    const def = try definition_named(&store, &pool, module_id, "A");
    try std.testing.expect(store.node(def.body).bool_lit);
    const before = StoreCheckpoint.init(&store);
    const invalid = "---- MODULE Broken ----\nA == 1\nB == IF TRUE THEN FALSE\n====";
    try std.testing.expectError(error.UnexpectedToken, parse_module(gpa, &pool, &store, invalid));
    const after = StoreCheckpoint.init(&store);
    try std.testing.expectEqual(before.lengths, after.lengths);
}

test "named instances and named assumptions also become definitions" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module_id = try parse_module(gpa, &pool, &store,
        \\---- MODULE Named ----
        \\VARIABLE v
        \\I == INSTANCE Inner WITH x <- v
        \\J(a) == INSTANCE Inner
        \\LOCAL K == INSTANCE Inner
        \\INSTANCE Plain
        \\ASSUME A1 == TRUE
        \\ASSUMPTION A2 == A1
        \\AXIOM A3 == A2 /\ A1
        \\ASSUME TRUE
        \\Q == LET L == INSTANCE Inner IN L!Op
        \\====
    );
    const module_ast = store.modules.items[module_id];
    const insts = ast.AstStore.get_slice(ast.InstId, &store.inst_ids, module_ast.insts);
    try std.testing.expectEqual(@as(usize, 4), insts.len);
    try std.testing.expectEqual(none, store.insts.items[insts[3]].alias);
    const aliases = [_][]const u8{ "I", "J", "K" };
    for (aliases, insts[0..3], [_]u32{ 0, 1, 0 }, [_]bool{ false, false, true }) |
        alias,
        inst_id,
        arity,
        local,
    | {
        const def = try definition_named(&store, &pool, module_id, alias);
        try std.testing.expectEqual(inst_id, def.inst_id);
        try std.testing.expectEqual(none, def.body);
        try std.testing.expectEqual(arity, def.params.len);
        try std.testing.expectEqual(local, def.is_local);
    }
    const assumes = ast.AstStore.get_slice(ast.AssumeDecl, &store.assumes, module_ast.assumes);
    try std.testing.expectEqual(@as(usize, 4), assumes.len);
    for ([_][]const u8{ "A1", "A2", "A3" }, assumes[0..3]) |name_text, assume| {
        const def = try definition_named(&store, &pool, module_id, name_text);
        try std.testing.expectEqual(assume.body, def.body);
        try std.testing.expectEqual(none, def.inst_id);
        try std.testing.expectEqual(@as(u32, 0), def.params.len);
    }
    const a2 = try definition_named(&store, &pool, module_id, "A2");
    try std.testing.expectEqualStrings("A1", pool.get(store.node(a2.body).ident.name));
    try std.testing.expectEqual(none, assumes[3].name);

    const q = try definition_named(&store, &pool, module_id, "Q");
    const let_expr = store.node(q.body).let_in;
    try std.testing.expectEqual(@as(u32, 1), let_expr.insts.len);
    try std.testing.expectEqual(@as(u32, 1), let_expr.defs.len);
    const let_def = store.defs.items[store.def_ids.items[let_expr.defs.start]];
    try std.testing.expectEqual(store.inst_ids.items[let_expr.insts.start], let_def.inst_id);
    try std.testing.expectEqualStrings("L", pool.get(let_def.name));
}

test "fairness subscripts accept chained module qualifiers" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module_id = try parse_module(gpa, &pool, &store,
        \\---- MODULE Fairness ----
        \\I == INSTANCE Inner
        \\Fair == WF_I!v(I!Next) /\ SF_I!J!w(I!J!Step(1))
        \\THEOREM Spec => R!Init /\ [][R!Next]_R!vars
        \\THEOREM Spec => WF_R!vars(R!Next)
        \\====
    );
    const fair = try definition_named(&store, &pool, module_id, "Fair");
    const both = try args_for(&store, fair.body, .and_op);
    const weak = try args_for(&store, both[0], .wf);
    try std.testing.expectEqualStrings("v", pool.get(store.node(weak[0]).ident.name));
    try std.testing.expectEqualStrings("I", pool.get(store.node(weak[0]).ident.module_alias));
    try std.testing.expectEqualStrings("Next", pool.get(store.node(weak[1]).ident.name));
    const strong = try args_for(&store, both[1], .sf);
    try std.testing.expectEqualStrings("w", pool.get(store.node(strong[0]).ident.name));
    try std.testing.expectEqualStrings("I!J", pool.get(store.node(strong[0]).ident.module_alias));
    const step = store.node(strong[1]).apply;
    try std.testing.expectEqualStrings("Step", pool.get(step.op_name));
    try std.testing.expectEqualStrings("I!J", pool.get(step.module_alias));
    try std.testing.expectEqual(@as(u32, 1), step.args.len);
}

test "sequent THEOREM ASSUME ... PROVE ... is skipped cleanly before subsequent defs" {
    const gpa = std.testing.allocator;
    var pool: intern.StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module_id = try parse_module(gpa, &pool, &store,
        \\---- MODULE Sequent ----
        \\THEOREM ASSUME IsFiniteSet(S)
        \\        PROVE  Spec => <>(pc = "Done")
        \\<1>1. QED OBVIOUS
        \\THEOREM T2 == ASSUME x \in S, ASSUME y \in S PROVE P(y)
        \\              PROVE Q(x)
        \\Done == TRUE
        \\====
    );
    const done = try definition_named(&store, &pool, module_id, "Done");
    try std.testing.expect(store.node(done.body).bool_lit);
}
