const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const intern = @import("intern.zig");
const lexer = @import("lexer.zig");
const mem_util = @import("mem_util.zig");
const parser_types = @import("parser_types.zig");
const parser_expr = @import("parser_expr.zig");
const parser_bounds = @import("parser_bounds.zig");
const parser_defs = @import("parser_defs.zig");
const parser_module = @import("parser_module.zig");

const none = ast.invalid_id;
const NodeId = ast.NodeId;
const Range = ast.RangeSlice;
const brace_open = "{";
const brace_close = "}";

const Result = parser_types.Result;
const Frame = parser_types.Frame;
const PendingStr = parser_types.PendingStr;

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

pub const Parser = struct {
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

    pub fn push(self: *Parser, frame: Frame) !void {
        assert(self.pos < self.tokens.len);
        assert(self.frames.items.len < self.tokens.len * 4);
        try self.frames.append(self.scratch, frame);
    }

    pub fn call(self: *Parser, continuation: Frame, child: Frame) !void {
        assert(self.pos < self.tokens.len);
        assert(self.frames.items.len < self.tokens.len * 4);
        try self.push(continuation);
        try self.push(child);
    }

    pub fn run(self: *Parser, first: Frame) !Result {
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

    pub fn step(self: *Parser, frame: Frame) !void {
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

    pub fn peek(self: *const Parser, ahead: u32) lexer.Token {
        assert(self.tokens.len > 0);
        assert(self.pos < self.tokens.len);
        return self.tokens[@min(self.pos + ahead, self.tokens.len - 1)];
    }

    pub fn next(self: *Parser) lexer.Token {
        const token = self.peek(0);
        assert(token.kind != .eof);
        self.pos += 1;
        assert(self.pos < self.tokens.len);
        return token;
    }

    pub fn eat(self: *Parser, text: []const u8) bool {
        assert(text.len > 0);
        if (!self.peek(0).is(text)) return false;
        assert(self.peek(0).kind != .eof);
        _ = self.next();
        return true;
    }

    pub fn expect(self: *Parser, text: []const u8) !void {
        assert(text.len > 0);
        assert(self.pos < self.tokens.len);
        if (!self.eat(text)) return error.UnexpectedToken;
    }

    pub fn name(self: *Parser, allow_keyword: bool) !ast.StrId {
        const token = self.peek(0);
        assert(!self.pool.read_only);
        assert(self.pos < self.tokens.len);
        if (token.kind != .ident and !(allow_keyword and token.kind == .keyword)) {
            return error.ExpectedIdentifier;
        }
        _ = self.next();
        return self.intern_name(token.text);
    }

    pub fn intern_name(self: *Parser, text: []const u8) !ast.StrId {
        assert(!self.pool.read_only);
        assert(text.len > 0);
        return self.pool.intern(self.gpa, text);
    }

    pub fn slice(
        self: *Parser,
        comptime T: type,
        list: *std.ArrayList(T),
        items: []const T,
    ) !Range {
        assert(list.items.len < none);
        assert(items.len < none);
        return ast.AstStore.add_slice(T, list, self.gpa, items);
    }

    pub fn loc(self: *const Parser, start: u32) ast.SrcLoc {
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

    pub fn node(self: *Parser, start: u32, expr: ast.Expr) !NodeId {
        assert(start < self.pos);
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        // Keep the shared store's parallel arrays in sync on allocation failure.
        try self.store.nodes.ensureUnusedCapacity(self.gpa, 1);
        try self.store.locs.ensureUnusedCapacity(self.gpa, 1);
        return self.store.add_node(self.gpa, expr, self.loc(start));
    }

    pub fn op(self: *Parser, start: u32, kind: ast.OpKind, items: []const NodeId) !NodeId {
        assert(start < self.pos);
        assert(items.len < none);
        const args = try self.slice(NodeId, &self.store.node_ids, items);
        return self.node(start, .{ .op = .{ .kind = kind, .args = args } });
    }

    pub const expression = parser_expr.expression;
    pub const intern_pending_strings = parser_expr.intern_pending_strings;
    pub const literal = parser_expr.literal;
    pub const identifier = parser_expr.identifier;
    pub const special = parser_expr.special;
    pub const start_prefix = parser_expr.start_prefix;
    pub const finish_prefix = parser_expr.finish_prefix;
    pub const expression_tail = parser_expr.expression_tail;
    pub const binary_operand = parser_expr.binary_operand;
    pub const binary = parser_expr.binary;
    pub const operator_application = parser_expr.operator_application;
    pub const ends_operator_arg = parser_expr.ends_operator_arg;
    pub const operator_reference = parser_expr.operator_reference;
    pub const parse_bang = parser_expr.parse_bang;
    pub const start_label = parser_expr.start_label;
    pub const qualify = parser_expr.qualify;
    pub const join_alias = parser_expr.join_alias;
    pub const sequence = parser_expr.sequence;
    pub const finish_call = parser_expr.finish_call;
    pub const join_args = parser_expr.join_args;
    pub const bounds = parser_bounds.bounds;
    pub const finish_bounds = parser_bounds.finish_bounds;
    pub const start_bounds = parser_bounds.start_bounds;
    pub const bound_expr = parser_bounds.bound_expr;
    pub const set_start = parser_bounds.set_start;
    pub const set_tail = parser_bounds.set_tail;
    pub const bracket_start = parser_bounds.bracket_start;
    pub const bracket_tail = parser_bounds.bracket_tail;
    pub const bound_head = parser_bounds.bound_head;
    pub const top_marker = parser_bounds.top_marker;
    pub const record = parser_bounds.record;
    pub const except = parser_bounds.except;
    pub const branch = parser_bounds.branch;
    pub const cases = parser_bounds.cases;
    pub const finish_case = parser_bounds.finish_case;
    pub const fairness = parser_bounds.fairness;
    pub const junction = parser_bounds.junction;
    pub const start_named_body = parser_bounds.start_named_body;
    pub const name_list = parser_defs.name_list;
    pub const collect_names = parser_defs.collect_names;
    pub const collect_var_names = parser_defs.collect_var_names;
    pub const let = parser_defs.let;
    pub const definition_start = parser_defs.definition_start;
    pub const parameter = parser_defs.parameter;
    pub const definition_bounds = parser_defs.definition_bounds;
    pub const definition_rhs = parser_defs.definition_rhs;
    pub const definition_body = parser_defs.definition_body;
    pub const start_instance = parser_defs.start_instance;
    pub const instance = parser_defs.instance;
    pub const finish_instance = parser_defs.finish_instance;
    pub const looks_like_definition = parser_defs.looks_like_definition;
    pub const declarations = parser_defs.declarations;
    pub const constant_declarations = parser_defs.constant_declarations;
    pub const add_unit = parser_defs.add_unit;
    pub const mark_recursive = parser_defs.mark_recursive;
    pub const module = parser_module.module;
    pub const module_header = parser_module.module_header;
    pub const module_unit = parser_module.module_unit;
    pub const statement = parser_module.statement;
    pub const skip_sequent_theorem = parser_module.skip_sequent_theorem;
    pub const skip_proof = parser_module.skip_proof;
    pub const collect_use_defs = parser_module.collect_use_defs;
    pub const validate_hide_facts = parser_module.validate_hide_facts;
    pub const finish_module = parser_module.finish_module;
};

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
