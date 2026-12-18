//! TigerStyle: control flow nests at most `max_depth` (default 5) deep inside
//! one function.
//!
//! Depth counts the enclosing `if`, `while`, `for`, `switch` and `catch`
//! constructs of a statement, measured on the AST. An `else if` chain is
//! flat: an `if` that is the direct `else` branch of another `if` shares its
//! parent's depth, while an `if` inside an `else { ... }` block does not.
//! A function declared inside another function (for example a method of a
//! local struct) is measured on its own and does not add to its parent.
//! `test` blocks are not functions and are not measured.
//!
//! Functions that were already too deep when this rule landed are pinned in
//! `legacy_limits` by `path` and `fn_name` at their depth back then. A pinned
//! function may only get shallower: nesting deeper than its pin is an error,
//! so no new deep function can appear. Remove an entry once its function is
//! within `max_depth`; never raise one.

/// A function pinned to the depth it had when the rule landed.
pub const NestingLimit = struct {
    /// Repo-relative path, matched as a suffix on a `/` boundary.
    path: []const u8,
    fn_name: []const u8,
    max_depth: u32,
};

/// Config for tiger_max_nesting rule.
pub const Config = struct {
    /// The severity (off, warning, error).
    severity: zlinter.rules.LintProblemSeverity = .@"error",

    /// Inclusive maximum control flow depth of a function.
    max_depth: u32 = 5,

    /// Ratchet pins for functions that were deeper than `max_depth` already.
    legacy: []const NestingLimit = &legacy_limits,
};

/// Builds and returns the tiger_max_nesting rule.
pub fn buildRule(options: zlinter.rules.RuleOptions) zlinter.rules.LintRule {
    _ = options;

    return zlinter.rules.LintRule{
        .rule_id = "tiger_max_nesting",
        .run = &run,
    };
}

/// One pending node of the explicit depth-first walk.
const Entry = struct {
    node: Ast.Node.Index,
    /// Control flow constructs enclosing `node`, excluding `node` itself.
    depth: u32,
    /// `node` is an `if` in the `else` branch of its parent `if`.
    else_if: bool,
};

/// Runs the tiger_max_nesting rule.
fn run(
    rule: zlinter.rules.LintRule,
    session: *zlinter.session.LintSession,
    doc: *const zlinter.session.LintDocument,
    options: zlinter.rules.RunOptions,
) zlinter.rules.RunError!?zlinter.results.LintResult {
    const config = options.getConfig(Config);
    if (config.severity == .off) return null;
    std.debug.assert(config.max_depth > 0);

    const arena = session.runtime.sessionArena();
    const tree = doc.tree(session);
    var stack: std.ArrayList(Entry) = .empty;
    var problems: std.ArrayList(zlinter.results.LintProblem) = .empty;
    var fn_buffer: [1]Ast.Node.Index = undefined;

    var index: u32 = 1;
    while (index < tree.nodes.len) : (index += 1) {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(index));
        const decl = zlinter.ast.fnDecl(tree, node, &fn_buffer) orelse continue;
        const name_token = decl.proto.name_token orelse continue;
        const name = tree.tokenSlice(name_token);

        const depth = try maxDepth(doc, tree, decl.block, &stack, session.runtime.ruleArena());
        const pin = findPin(config.legacy, doc.absPath(session), name);
        const limit = if (pin) |entry| entry.max_depth else config.max_depth;
        if (depth <= limit) continue;

        const limit_kind = if (pin != null) "legacy ratchet pins it at" else "limit is";
        try problems.append(arena, .{
            .rule_id = rule.rule_id,
            .severity = config.severity,
            .start = .startOfToken(tree, decl.proto.firstToken()),
            .end = .endOfToken(tree, name_token),
            .message = try arena.print(
                "fn `{s}` nests control flow {d} deep, {s} {d}",
                .{ name, depth, limit_kind, limit },
            ),
        });
    }

    return if (problems.items.len > 0)
        try zlinter.results.LintResult.init(doc.file_id, problems.items)
    else
        null;
}

/// Deepest control flow nesting under `body`, without recursion.
fn maxDepth(
    doc: *const zlinter.session.LintDocument,
    tree: Ast,
    body: Ast.Node.Index,
    stack: *std.ArrayList(Entry),
    scratch: std.mem.Allocator,
) error{OutOfMemory}!u32 {
    std.debug.assert(tree.nodeTag(body) == .block or tree.nodeTag(body) == .block_semicolon or
        tree.nodeTag(body) == .block_two or tree.nodeTag(body) == .block_two_semicolon);
    const children_of = doc.lineage.items(.children);

    stack.clearRetainingCapacity();
    try stack.append(scratch, .{ .node = body, .depth = 0, .else_if = false });
    var deepest: u32 = 0;
    while (stack.pop()) |entry| {
        const tag = tree.nodeTag(entry.node);
        if (tag == .fn_decl) continue; // measured on its own

        const is_flow = isControlFlow(tag);
        const depth = if (is_flow and !entry.else_if) entry.depth + 1 else entry.depth;
        if (is_flow) deepest = @max(deepest, depth);

        const chained = elseIfOf(tree, entry.node);
        for (children_of[@backingInt(entry.node)] orelse &.{}) |child| {
            try stack.append(scratch, .{
                .node = child,
                .depth = depth,
                .else_if = chained != null and chained.? == child,
            });
        }
    }
    std.debug.assert(stack.items.len == 0);
    return deepest;
}

fn isControlFlow(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .if_simple, .@"if" => true,
        .while_simple, .while_cont, .@"while" => true,
        .for_simple, .@"for" => true,
        .@"switch", .switch_comma => true,
        .@"catch" => true,
        else => false,
    };
}

/// The `else` branch of an `if` node when that branch is itself an `if`.
fn elseIfOf(tree: Ast, node: Ast.Node.Index) ?Ast.Node.Index {
    const full = tree.fullIf(node) orelse return null;
    const else_node = full.ast.else_expr.unwrap() orelse return null;
    return switch (tree.nodeTag(else_node)) {
        .if_simple, .@"if" => else_node,
        else => null,
    };
}

fn findPin(legacy: []const NestingLimit, abs_path: []const u8, name: []const u8) ?NestingLimit {
    for (legacy) |entry| {
        if (!std.mem.eql(u8, entry.fn_name, name)) continue;
        if (!std.mem.endsWith(u8, abs_path, entry.path)) continue;
        const prefix_len = abs_path.len - entry.path.len;
        if (prefix_len == 0 or
            abs_path[prefix_len - 1] == '/' or
            abs_path[prefix_len - 1] == '\\')
        {
            return entry;
        }
    }
    return null;
}

const depth_5 =
    \\fn deep(a: bool) void {
    \\    if (a) {
    \\        while (a) {
    \\            for (0..1) |_| {
    \\                switch (a) {
    \\                    else => {
    \\                        if (a) {}
    \\                    },
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\
;

const depth_6 =
    \\fn deep(a: bool) void {
    \\    if (a) {
    \\        while (a) {
    \\            for (0..1) |_| {
    \\                switch (a) {
    \\                    else => {
    \\                        if (a) {
    \\                            if (a) {}
    \\                        }
    \\                    },
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\
;

test "valid: depth exactly at the limit" {
    try zlinter.testing.testRunRule(buildRule(.{}), depth_5, .{}, Config{}, &.{});
}

test "valid: severity off" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        depth_6,
        .{},
        Config{ .severity = .off },
        &.{},
    );
}

test "valid: an else-if chain is flat" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn chain(a: bool) void {
        \\    if (a) {} else if (a) {} else if (a) {} else if (a) {} else if (a) {} else {}
        \\}
        \\
    ,
        .{},
        Config{ .max_depth = 1 },
        &.{},
    );
}

test "valid: a nested fn is measured on its own" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn outer(a: bool) void {
        \\    if (a) {}
        \\    const S = struct {
        \\        fn inner(b: bool) void {
        \\            if (b) {}
        \\        }
        \\    };
        \\    _ = S;
        \\}
        \\
    ,
        .{},
        Config{ .max_depth = 1 },
        &.{},
    );
}

test "valid: a pinned fn at its pin, and a test block" {
    const pins = [_]NestingLimit{.{ .path = "src/deep.zig", .fn_name = "deep", .max_depth = 6 }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        depth_6,
        .{ .filename = "src/deep.zig" },
        Config{ .legacy = &pins },
        &.{},
    );
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\test "deep" {
        \\    if (true) { if (true) { if (true) {} } }
        \\}
        \\
    ,
        .{},
        Config{ .max_depth = 1 },
        &.{},
    );
}

test "invalid: depth one past the limit" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        depth_6,
        .{},
        Config{},
        &.{.{
            .rule_id = "tiger_max_nesting",
            .severity = .@"error",
            .slice = "fn deep",
            .message = "fn `deep` nests control flow 6 deep, limit is 5",
        }},
    );
}

test "invalid: an if inside an else block is not an else-if" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\pub fn sneaky(a: bool) void {
        \\    if (a) {} else {
        \\        if (a) {}
        \\    }
        \\}
        \\
    ,
        .{},
        Config{ .max_depth = 1, .severity = .warning },
        &.{.{
            .rule_id = "tiger_max_nesting",
            .severity = .warning,
            .slice = "pub fn sneaky",
            .message = "fn `sneaky` nests control flow 2 deep, limit is 1",
        }},
    );
}

test "invalid: catch counts and only the inner fn is reported" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn outer(a: bool) void {
        \\    if (a) {}
        \\    const S = struct {
        \\        fn inner(b: bool) void {
        \\            const r = g() catch |e| {
        \\                if (b) {
        \\                    _ = e;
        \\                }
        \\                return;
        \\            };
        \\            _ = r;
        \\        }
        \\    };
        \\    _ = S;
        \\}
        \\
    ,
        .{},
        Config{ .max_depth = 1 },
        &.{.{
            .rule_id = "tiger_max_nesting",
            .severity = .@"error",
            .slice = "fn inner",
            .message = "fn `inner` nests control flow 2 deep, limit is 1",
        }},
    );
}

test "invalid: a pinned fn may not get deeper, other fns have no pin" {
    const pins = [_]NestingLimit{.{ .path = "src/deep.zig", .fn_name = "deep", .max_depth = 5 }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        depth_6,
        .{ .filename = "src/deep.zig" },
        Config{ .legacy = &pins },
        &.{.{
            .rule_id = "tiger_max_nesting",
            .severity = .@"error",
            .slice = "fn deep",
            .message = "fn `deep` nests control flow 6 deep, legacy ratchet pins it at 5",
        }},
    );
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        depth_6,
        .{ .filename = "src/other.zig" },
        Config{ .max_depth = 5, .legacy = &pins },
        &.{.{
            .rule_id = "tiger_max_nesting",
            .severity = .@"error",
            .slice = "fn deep",
            .message = "fn `deep` nests control flow 6 deep, limit is 5",
        }},
    );
}

/// Functions deeper than `Config.max_depth` when the rule landed.
pub const legacy_limits = [_]NestingLimit{
    .{ .path = "src/bitpack_infer.zig", .fn_name = "propagate_subsets", .max_depth = 6 },
    .{ .path = "src/bitpack_infer.zig", .fn_name = "set_shape", .max_depth = 6 },
    .{ .path = "src/eval.zig", .fn_name = "ev_def_call_no_over", .max_depth = 7 },
    .{ .path = "src/eval.zig", .fn_name = "subexpr_search_label", .max_depth = 6 },
    .{ .path = "src/general_bfs.zig", .fn_name = "run_commit_scatter_packed", .max_depth = 6 },
    .{
        .path = "src/general_bfs.zig",
        .fn_name = "run_commit_scatter_record_states",
        .max_depth = 6,
    },
    .{ .path = "src/general_ir.zig", .fn_name = "eval_bool_packed", .max_depth = 6 },
    .{ .path = "src/general_ir.zig", .fn_name = "exec_eq_record", .max_depth = 7 },
    .{ .path = "src/general_ir.zig", .fn_name = "mix_state_mask_fp", .max_depth = 6 },
    .{ .path = "src/general_ir.zig", .fn_name = "run", .max_depth = 6 },
    .{ .path = "src/gpu_dom_infer.zig", .fn_name = "observe_seq_len_into", .max_depth = 6 },
    .{ .path = "src/gpu_jit_common.zig", .fn_name = "sym_plan_jittable", .max_depth = 6 },
    .{ .path = "src/gpu_jit_rt.zig", .fn_name = "canonicalize_lanes", .max_depth = 6 },
    .{ .path = "src/gpu_lower.zig", .fn_name = "scan_term_for_domains", .max_depth = 6 },
    .{ .path = "src/jit_rt.zig", .fn_name = "jit_op_binary_stdlib", .max_depth = 6 },
    .{ .path = "src/liveness.zig", .fn_name = "streett_edge_pass", .max_depth = 6 },
    .{ .path = "src/pipeline.zig", .fn_name = "eval_atom_row", .max_depth = 6 },
    .{ .path = "src/por.zig", .fn_name = "step_fcn_apply", .max_depth = 6 },
    .{ .path = "src/symbolic.zig", .fn_name = "expr_uses_var", .max_depth = 6 },
};

const std = @import("std");
const zlinter = @import("zlinter");
const Ast = std.zig.Ast;
