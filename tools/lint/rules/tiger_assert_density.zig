//! TigerStyle: asserts must say something, and functions should have some.
//!
//! 1. Tautological ("padded") asserts are always reported at `severity`.
//!    These can never fail, so they only inflate an assert count:
//!      `assert(true)`, `assert(!false)`, `assert(x == x)` (also `<=`, `>=`
//!      on identical call-free operands), `assert(a.len >= 0)`,
//!      `assert(a.count() >= 0)`, `assert(@intFromPtr(p) != 0)` (also `> 0`),
//!      `assert(@sizeOf(T) > 0)` (also `!= 0`). Reversed forms such as
//!      `0 <= a.len` and `0 < @sizeOf(T)` are reported too.
//! 2. `per_fn_min` (off by default) reports every function that has fewer
//!    than `len` non-tautological asserts. Calls whose final name starts with
//!    `assert` (`assert`, `std.debug.assert`, `assertEq`, ...) count. Asserts
//!    are attributed to the innermost function that contains them, `test`
//!    blocks are ignored, and `type`-returning factories are skipped.
//!
//! Tautology problems come first, in source order, then the per-function
//! minimum problems, in source order.

/// Config for tiger_assert_density rule.
pub const Config = struct {
    /// Severity of tautological asserts (off, warning, error).
    severity: zlinter.rules.LintProblemSeverity = .@"error",

    /// Minimum non-tautological asserts per function; off by default.
    per_fn_min: zlinter.rules.LenAndSeverity = .off,
};

/// Builds and returns the tiger_assert_density rule.
pub fn buildRule(options: zlinter.rules.RuleOptions) zlinter.rules.LintRule {
    _ = options;

    return zlinter.rules.LintRule{
        .rule_id = "tiger_assert_density",
        .run = &run,
    };
}

/// Runs the tiger_assert_density rule.
fn run(
    rule: zlinter.rules.LintRule,
    session: *zlinter.session.LintSession,
    doc: *const zlinter.session.LintDocument,
    options: zlinter.rules.RunOptions,
) zlinter.rules.RunError!?zlinter.results.LintResult {
    const config = options.getConfig(Config);
    const check_min = config.per_fn_min.severity() != .off;
    if (config.severity == .off and !check_min) return null;

    const arena = session.runtime.sessionArena();
    const scratch = session.runtime.ruleArena();
    const tree = doc.tree(session);
    var problems: std.ArrayList(zlinter.results.LintProblem) = .empty;
    var fns: std.ArrayList(Ast.Node.Index) = .empty;
    var counts: std.AutoHashMapUnmanaged(Ast.Node.Index, u32) = .empty;
    var call_buffer: [1]Ast.Node.Index = undefined;

    var index: u32 = 1;
    while (index < tree.nodes.len) : (index += 1) {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(index));
        if (tree.nodeTag(node) == .fn_decl) {
            try fns.append(scratch, node);
            continue;
        }
        const call = tree.fullCall(&call_buffer, node) orelse continue;
        if (!isAssertCall(tree, call)) continue;

        const in_comptime = isInsideComptime(doc, tree, node);
        const reason = if (call.ast.params.len == 1)
            tautology(tree, call.ast.params[0], in_comptime)
        else
            null;
        if (reason) |why| {
            if (config.severity == .off) continue;
            try problems.append(arena, .{
                .rule_id = rule.rule_id,
                .severity = config.severity,
                .start = .startOfNode(tree, node),
                .end = .endOfNode(tree, node),
                .message = try arena.print("tautological assert: {s}", .{why}),
            });
        } else if (check_min) {
            if (owningFn(doc, tree, node)) |owner| {
                const entry = try counts.getOrPut(scratch, owner);
                entry.value_ptr.* = if (entry.found_existing) entry.value_ptr.* + 1 else 1;
            }
        }
    }
    std.debug.assert(counts.count() <= fns.items.len);
    if (check_min) try reportThin(&problems, arena, rule, tree, config, fns.items, &counts);

    return if (problems.items.len > 0)
        try zlinter.results.LintResult.init(doc.file_id, problems.items)
    else
        null;
}

/// Reports functions with fewer real asserts than `config.per_fn_min`.
fn reportThin(
    problems: *std.ArrayList(zlinter.results.LintProblem),
    arena: std.mem.Allocator,
    rule: zlinter.rules.LintRule,
    tree: Ast,
    config: Config,
    fns: []const Ast.Node.Index,
    counts: *const std.AutoHashMapUnmanaged(Ast.Node.Index, u32),
) error{OutOfMemory}!void {
    const minimum: u32 = config.per_fn_min.len() orelse return;
    std.debug.assert(config.per_fn_min.severity() != .off);

    var fn_buffer: [1]Ast.Node.Index = undefined;
    for (fns) |node| {
        const decl = zlinter.ast.fnDecl(tree, node, &fn_buffer) orelse continue;
        if (returnsType(tree, decl.proto)) continue;
        const name_token = decl.proto.name_token orelse continue;
        const found = counts.get(node) orelse 0;
        if (found >= minimum) continue;

        try problems.append(arena, .{
            .rule_id = rule.rule_id,
            .severity = config.per_fn_min.severity(),
            .start = .startOfToken(tree, decl.proto.firstToken()),
            .end = .endOfToken(tree, name_token),
            .message = try arena.print(
                "fn `{s}` has {d} real asserts, minimum is {d}",
                .{ tree.tokenSlice(name_token), found, minimum },
            ),
        });
    }
}

/// The innermost function declaration around `node`, null inside a test
/// block or outside any function.
fn owningFn(
    doc: *const zlinter.session.LintDocument,
    tree: Ast,
    node: Ast.Node.Index,
) ?Ast.Node.Index {
    var ancestors = doc.nodeAncestorIterator(node);
    while (ancestors.next()) |ancestor| {
        switch (tree.nodeTag(ancestor)) {
            .fn_decl => return ancestor,
            .test_decl => return null,
            else => {},
        }
    }
    return null;
}

fn returnsType(tree: Ast, proto: Ast.full.FnProto) bool {
    const return_type = proto.ast.return_type.unwrap() orelse return false;
    if (tree.nodeTag(return_type) != .identifier) return false;
    return std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(return_type)), "type");
}

/// `assert(...)`, `std.debug.assert(...)`, `assertFoo(...)`, `x.assertFoo(...)`.
fn isAssertCall(tree: Ast, call: Ast.full.Call) bool {
    const callee = call.ast.fn_expr;
    const name = switch (tree.nodeTag(callee)) {
        .identifier => tree.tokenSlice(tree.nodeMainToken(callee)),
        .field_access => tree.tokenSlice(tree.nodeData(callee).node_and_token[1]),
        else => return false,
    };
    return std.mem.startsWith(u8, name, "assert");
}

fn unwrapGroup(tree: Ast, node: Ast.Node.Index) Ast.Node.Index {
    var current = node;
    while (tree.nodeTag(current) == .grouped_expression) {
        current = tree.nodeData(current).node_and_token[0];
    }
    return current;
}

fn isInsideComptime(
    doc: *const zlinter.session.LintDocument,
    tree: Ast,
    node: Ast.Node.Index,
) bool {
    var ancestors = doc.nodeAncestorIterator(node);
    while (ancestors.next()) |ancestor| {
        const tag = tree.nodeTag(ancestor);
        if (tag == .@"comptime") return true;
        if (tag == .fn_decl or tag == .test_decl) return false;
    }
    return false;
}

/// Returns `(subject, is_true)` for `x == true` / `true == x` / `x == false` / `false == x`.
fn boolEqLiteral(tree: Ast, node: Ast.Node.Index) ?struct { subject: Ast.Node.Index, val: bool } {
    const inner = unwrapGroup(tree, node);
    if (tree.nodeTag(inner) != .equal_equal) return null;
    const lhs, const rhs = tree.nodeData(inner).node_and_node;
    const ul = unwrapGroup(tree, lhs);
    const ur = unwrapGroup(tree, rhs);
    if (boolIdent(tree, ur)) |v| return .{ .subject = ul, .val = v };
    if (boolIdent(tree, ul)) |v| return .{ .subject = ur, .val = v };
    return null;
}

fn boolIdent(tree: Ast, node: Ast.Node.Index) ?bool {
    if (tree.nodeTag(node) != .identifier) return null;
    const sl = tree.tokenSlice(tree.nodeMainToken(node));
    if (std.mem.eql(u8, sl, "true")) return true;
    if (std.mem.eql(u8, sl, "false")) return false;
    return null;
}

/// Why `condition` (or any conjunct/disjunct within it) can never be false, or null.
fn tautology(tree: Ast, condition: Ast.Node.Index, in_comptime: bool) ?[]const u8 {
    var stack: [64]Ast.Node.Index = undefined;
    var sp: usize = 1;
    stack[0] = condition;

    while (sp > 0) {
        sp -= 1;
        const node = unwrapGroup(tree, stack[sp]);
        switch (tree.nodeTag(node)) {
            .identifier => {
                if (std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(node)), "true")) {
                    return "the condition is the constant `true`";
                }
            },
            .bool_not => {
                const inner = unwrapGroup(tree, tree.nodeData(node).node);
                const is_false = tree.nodeTag(inner) == .identifier and
                    std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(inner)), "false");
                if (is_false) return "the condition is the constant `!false`";
            },
            .bool_and, .bool_or => {
                const lhs, const rhs = tree.nodeData(node).node_and_node;
                if (tree.nodeTag(node) == .bool_or and isExcludedMiddleBool(tree, lhs, rhs)) {
                    return "a bool is always `true` or `false`";
                }
                if (sp < stack.len) {
                    stack[sp] = rhs;
                    sp += 1;
                }
                if (sp < stack.len) {
                    stack[sp] = lhs;
                    sp += 1;
                }
            },
            .equal_equal, .less_or_equal, .greater_or_equal => {
                const lhs, const rhs = tree.nodeData(node).node_and_node;
                if (sameOperand(tree, lhs, rhs)) return "an operand is compared with itself";
                if (zeroComparison(tree, node, in_comptime)) |why| return why;
            },
            .greater_than, .less_than, .bang_equal => {
                if (zeroComparison(tree, node, in_comptime)) |why| return why;
            },
            else => {},
        }
    }
    return null;
}

fn isExcludedMiddleBool(tree: Ast, lhs: Ast.Node.Index, rhs: Ast.Node.Index) bool {
    const a = boolEqLiteral(tree, lhs) orelse return false;
    const b = boolEqLiteral(tree, rhs) orelse return false;
    return a.val != b.val and sameOperand(tree, a.subject, b.subject);
}

/// Identical call-free source text on both sides (unwrapping parens).
fn sameOperand(tree: Ast, lhs: Ast.Node.Index, rhs: Ast.Node.Index) bool {
    const left = tree.getNodeSource(unwrapGroup(tree, lhs));
    const right = tree.getNodeSource(unwrapGroup(tree, rhs));
    if (left.len == 0 or std.mem.findScalar(u8, left, '(') != null) return false;
    return std.mem.eql(u8, left, right);
}

/// Comparisons of a length, count, pointer address or size with zero that
/// hold for every value the left operand can take.
fn zeroComparison(tree: Ast, node: Ast.Node.Index, in_comptime: bool) ?[]const u8 {
    const lhs, const rhs = tree.nodeData(node).node_and_node;
    const tag = tree.nodeTag(node);
    // Normalise to `subject <op> 0`: zero on the right, or on the left with
    // the operator mirrored.
    const subject, const at_least_zero, const non_zero = if (isZero(tree, rhs))
        .{ lhs, tag == .greater_or_equal, tag == .greater_than or tag == .bang_equal }
    else if (isZero(tree, lhs))
        .{ rhs, tag == .less_or_equal, tag == .less_than or tag == .bang_equal }
    else
        return null;

    const target = unwrapGroup(tree, subject);
    if (at_least_zero and (isLengthLike(tree, target) or
        zlinter.ast.isBuiltinCallNamed(tree, target, "@intFromPtr") or
        zlinter.ast.isBuiltinCallNamed(tree, target, "@intFromEnum") or
        zlinter.ast.isBuiltinCallNamed(tree, target, "@sizeOf")))
    {
        return "an unsigned quantity is never negative";
    }
    if (non_zero and zlinter.ast.isBuiltinCallNamed(tree, target, "@intFromPtr")) {
        return "a pointer address is never zero";
    }
    if (non_zero and !in_comptime and zlinter.ast.isBuiltinCallNamed(tree, target, "@sizeOf")) {
        return "a runtime `@sizeOf(T) > 0` check should be inside `comptime`";
    }
    return null;
}

fn isZero(tree: Ast, node: Ast.Node.Index) bool {
    const inner = unwrapGroup(tree, node);
    if (tree.nodeTag(inner) != .number_literal) return false;
    return std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(inner)), "0");
}

/// `x.len`, `x.count()` or `x.len()`.
fn isLengthLike(tree: Ast, node: Ast.Node.Index) bool {
    var buffer: [1]Ast.Node.Index = undefined;
    const accessed = if (tree.fullCall(&buffer, node)) |call| call.ast.fn_expr else node;
    if (tree.nodeTag(accessed) != .field_access) return false;
    const member = tree.tokenSlice(tree.nodeData(accessed).node_and_token[1]);
    const is_call = accessed != node;
    if (is_call) return std.mem.eql(u8, member, "count") or std.mem.eql(u8, member, "len");
    return std.mem.eql(u8, member, "len");
}

fn expectTautology(source: [:0]const u8, slice: []const u8, reason: []const u8) !void {
    try zlinter.testing.testRunRule(buildRule(.{}), source, .{}, Config{}, &.{.{
        .rule_id = "tiger_assert_density",
        .severity = .@"error",
        .slice = slice,
        .message = reason,
    }});
}

test "valid: asserts that can fail" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\const std = @import("std");
        \\fn f(a: []const u8, b: u32, c: u32, p: *u8) void {
        \\    assert(a.len > 0);
        \\    std.debug.assert(b == c);
        \\    assert(a.len >= 1);
        \\    assert(b >= 0 + c);
        \\    assert(@intFromPtr(p) % 8 == 0);
        \\    assert(@sizeOf(u32) == 4);
        \\    assert(next() == next());
        \\    assert(b <= c);
        \\}
        \\
    ,
        .{},
        Config{},
        &.{},
    );
}

test "valid: severity off ignores tautologies" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        "fn f() void {\n    assert(true);\n}\n",
        .{},
        Config{ .severity = .off },
        &.{},
    );
}

test "invalid: constant conditions" {
    try expectTautology(
        "fn f() void {\n    assert(true);\n}\n",
        "assert(true)",
        "tautological assert: the condition is the constant `true`",
    );
    try expectTautology(
        "fn f() void {\n    std.debug.assert((true));\n}\n",
        "std.debug.assert((true))",
        "tautological assert: the condition is the constant `true`",
    );
    try expectTautology(
        "fn f() void {\n    assert(!false);\n}\n",
        "assert(!false)",
        "tautological assert: the condition is the constant `!false`",
    );
}

test "invalid: an operand compared with itself" {
    try expectTautology(
        "fn f(x: u32) void {\n    std.debug.assert(x == x);\n}\n",
        "std.debug.assert(x == x)",
        "tautological assert: an operand is compared with itself",
    );
    try expectTautology(
        "fn f(s: S) void {\n    assert(s.a.b >= s.a.b);\n}\n",
        "assert(s.a.b >= s.a.b)",
        "tautological assert: an operand is compared with itself",
    );
}

test "invalid: lengths and counts are never negative" {
    try expectTautology(
        "fn f(a: []u8) void {\n    assert(a.len >= 0);\n}\n",
        "assert(a.len >= 0)",
        "tautological assert: an unsigned quantity is never negative",
    );
    try expectTautology(
        "fn f(a: List) void {\n    assert(a.count() >= 0);\n}\n",
        "assert(a.count() >= 0)",
        "tautological assert: an unsigned quantity is never negative",
    );
    try expectTautology(
        "fn f(a: []u8) void {\n    assert(0 <= a.len);\n}\n",
        "assert(0 <= a.len)",
        "tautological assert: an unsigned quantity is never negative",
    );
    try expectTautology(
        "fn f(p: *u8) void {\n    assert(@intFromPtr(p) >= 0);\n}\n",
        "assert(@intFromPtr(p) >= 0)",
        "tautological assert: an unsigned quantity is never negative",
    );
}

test "invalid: pointer addresses, runtime sizeof, parens, and compound tautologies" {
    try expectTautology(
        "fn f(p: *u8) void {\n    assert(@intFromPtr(p) != 0);\n}\n",
        "assert(@intFromPtr(p) != 0)",
        "tautological assert: a pointer address is never zero",
    );
    try expectTautology(
        "fn f(p: *u8) void {\n    assert(@intFromPtr(p) > 0);\n}\n",
        "assert(@intFromPtr(p) > 0)",
        "tautological assert: a pointer address is never zero",
    );
    try expectTautology(
        "fn f() void {\n    assert(@sizeOf(u32) > 0);\n}\n",
        "assert(@sizeOf(u32) > 0)",
        "tautological assert: a runtime `@sizeOf(T) > 0` check should be inside `comptime`",
    );
    try expectTautology(
        "fn f() void {\n    assert(0 < @sizeOf(u32));\n}\n",
        "assert(0 < @sizeOf(u32))",
        "tautological assert: a runtime `@sizeOf(T) > 0` check should be inside `comptime`",
    );
    try expectTautology(
        "fn f(x: u32) void {\n    assert(x == (x));\n}\n",
        "assert(x == (x))",
        "tautological assert: an operand is compared with itself",
    );
    try expectTautology(
        "fn f(v: bool) void {\n    assert(v == true or v == false);\n}\n",
        "assert(v == true or v == false)",
        "tautological assert: a bool is always `true` or `false`",
    );
    try expectTautology(
        "fn f(a: []u8, b: []u8) void {\n    assert(a.len >= 0 and b.len > 0);\n}\n",
        "assert(a.len >= 0 and b.len > 0)",
        "tautological assert: an unsigned quantity is never negative",
    );
}

test "valid: comptime @sizeOf(T) > 0 is allowed" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn f(comptime T: type) void {
        \\    comptime {
        \\        assert(@sizeOf(T) > 0);
        \\    }
        \\    comptime assert(@sizeOf(T) > 0);
        \\}
        \\
    ,
        .{},
        Config{},
        &.{},
    );
}

test "per_fn_min: counts only real asserts of the innermost fn" {
    const config = Config{ .per_fn_min = .{ .warning = .{ .len = 2 } } };
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn good(a: []u8) void {
        \\    assert(a.len > 0);
        \\    std.debug.assert(a[0] != 0);
        \\}
        \\fn padded(a: []u8) void {
        \\    assert(a.len > 0);
        \\    assert(true);
        \\}
        \\fn bare() void {}
        \\fn Factory(comptime T: type) type {
        \\    return struct {
        \\        fn inner(x: T) void {
        \\            assert(x == x);
        \\        }
        \\    };
        \\}
        \\test "tests do not count" {
        \\    assert(1 > 0);
        \\}
        \\
    ,
        .{},
        config,
        &.{
            .{
                .rule_id = "tiger_assert_density",
                .severity = .@"error",
                .slice = "assert(true)",
                .message = "tautological assert: the condition is the constant `true`",
            },
            .{
                .rule_id = "tiger_assert_density",
                .severity = .@"error",
                .slice = "assert(x == x)",
                .message = "tautological assert: an operand is compared with itself",
            },
            .{
                .rule_id = "tiger_assert_density",
                .severity = .warning,
                .slice = "fn padded",
                .message = "fn `padded` has 1 real asserts, minimum is 2",
            },
            .{
                .rule_id = "tiger_assert_density",
                .severity = .warning,
                .slice = "fn bare",
                .message = "fn `bare` has 0 real asserts, minimum is 2",
            },
            .{
                .rule_id = "tiger_assert_density",
                .severity = .warning,
                .slice = "fn inner",
                .message = "fn `inner` has 0 real asserts, minimum is 2",
            },
        },
    );
}

test "per_fn_min: assert-prefixed helpers count and nested fns do not leak" {
    const config = Config{ .severity = .off, .per_fn_min = .{ .@"error" = .{ .len = 1 } } };
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn outer(a: u32) void {
        \\    const S = struct {
        \\        fn inner(b: u32) void {
        \\            assertValid(b);
        \\        }
        \\    };
        \\    _ = S;
        \\    _ = a;
        \\}
        \\
    ,
        .{},
        config,
        &.{.{
            .rule_id = "tiger_assert_density",
            .severity = .@"error",
            .slice = "fn outer",
            .message = "fn `outer` has 0 real asserts, minimum is 1",
        }},
    );
}

const std = @import("std");
const zlinter = @import("zlinter");
const Ast = std.zig.Ast;
