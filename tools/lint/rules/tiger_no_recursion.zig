//! TigerStyle: no recursion. Use an explicit bounded worklist instead.
//!
//! The rule builds a call graph of the functions declared in the file and
//! reports every function that can reach itself, either directly or through
//! other functions of the same file (mutual recursion). Calls inside `test`
//! blocks never create edges.
//!
//! Callees are resolved lexically, so the graph is an under-approximation
//! that never reports a cycle which does not exist:
//!   - `name(...)` resolves to the function `name` declared in the nearest
//!     enclosing container (or the file root) that declares one;
//!   - `Self.name(...)`, `Type.name(...)` and `self.name(...)` (where `self`
//!     is the first parameter of the calling function) resolve to the method
//!     `name` of that container;
//!   - calls through other receivers, function pointers and `@call` are not
//!     followed.
//!
//! Recursion that existed when the rule landed is pinned in `legacy_pins`
//! by `path` and `fn_name`. A pinned function is not reported; any other
//! function that recurses is, so no new recursion can enter the codebase.
//! Remove an entry once the function is iterative; never add one.

/// A function that recursed when the rule landed.
pub const RecursionPin = struct {
    /// Repo-relative path, matched as a suffix on a `/` boundary.
    path: []const u8,
    fn_name: []const u8,
};

/// Config for tiger_no_recursion rule.
pub const Config = struct {
    /// The severity (off, warning, error).
    severity: zlinter.rules.LintProblemSeverity = .@"error",

    /// Functions that are allowed to recurse for now.
    legacy: []const RecursionPin = &legacy_pins,
};

/// Builds and returns the tiger_no_recursion rule.
pub fn buildRule(options: zlinter.rules.RuleOptions) zlinter.rules.LintRule {
    _ = options;

    return zlinter.rules.LintRule{
        .rule_id = "tiger_no_recursion",
        .run = &run,
    };
}

const FnInfo = struct {
    node: Ast.Node.Index,
    name: []const u8,
    first_token: Ast.TokenIndex,
    name_token: Ast.TokenIndex,
    /// The container (or file root) that declares this function.
    scope: Ast.Node.Index,
    /// Name of the first parameter, the receiver of method style calls.
    self_name: ?[]const u8,
};

const Graph = struct {
    fns: std.ArrayList(FnInfo) = .empty,
    /// "<scope node>:<name>" to index in `fns`.
    by_key: std.StringHashMapUnmanaged(u32) = .empty,
    by_node: std.AutoHashMapUnmanaged(Ast.Node.Index, u32) = .empty,
    /// `const Name = struct { ... }` declarations to their container node.
    containers: std.StringHashMapUnmanaged(Ast.Node.Index) = .empty,
    container_names: std.AutoHashMapUnmanaged(Ast.Node.Index, []const u8) = .empty,
    /// Callee indexes per function.
    edges: []std.ArrayList(u32) = &.{},
};

/// Runs the tiger_no_recursion rule.
fn run(
    rule: zlinter.rules.LintRule,
    session: *zlinter.session.LintSession,
    doc: *const zlinter.session.LintDocument,
    options: zlinter.rules.RunOptions,
) zlinter.rules.RunError!?zlinter.results.LintResult {
    const config = options.getConfig(Config);
    if (config.severity == .off) return null;

    const scratch = session.runtime.ruleArena();
    const arena = session.runtime.sessionArena();
    const tree = doc.tree(session);
    var graph: Graph = .{};
    try collectDecls(&graph, doc, tree, scratch);
    graph.edges = try scratch.alloc(std.ArrayList(u32), graph.fns.items.len);
    for (graph.edges) |*list| list.* = .empty;
    try collectEdges(&graph, doc, tree, scratch);
    std.debug.assert(graph.edges.len == graph.fns.items.len);

    const visited = try scratch.alloc(u32, graph.fns.items.len);
    const hop = try scratch.alloc(u32, graph.fns.items.len);
    @memset(visited, 0);
    var queue: std.ArrayList(u32) = .empty;
    var problems: std.ArrayList(zlinter.results.LintProblem) = .empty;

    for (graph.fns.items, 0..) |info, from| {
        const through = try findCycle(&graph, @intCast(from), visited, hop, &queue, scratch);
        const first_hop = through orelse continue;
        if (isPinned(config.legacy, doc.absPath(session), info.name)) continue;

        const message = if (first_hop == from)
            try arena.print("fn `{s}` calls itself, use an explicit worklist", .{info.name})
        else
            try arena.print(
                "fn `{s}` is in a call cycle through `{s}`, use an explicit worklist",
                .{ info.name, graph.fns.items[first_hop].name },
            );
        try problems.append(arena, .{
            .rule_id = rule.rule_id,
            .severity = config.severity,
            .start = .startOfToken(tree, info.first_token),
            .end = .endOfToken(tree, info.name_token),
            .message = message,
        });
    }

    std.debug.assert(problems.items.len <= graph.fns.items.len);
    return if (problems.items.len > 0)
        try zlinter.results.LintResult.init(doc.file_id, problems.items)
    else
        null;
}

/// Registers every `const Name = struct { ... }` container, then every
/// function (containers first: a declaration's node follows its initialiser).
fn collectDecls(
    graph: *Graph,
    doc: *const zlinter.session.LintDocument,
    tree: Ast,
    scratch: std.mem.Allocator,
) error{OutOfMemory}!void {
    var index: u32 = 1;
    while (index < tree.nodes.len) : (index += 1) {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(index));
        const var_decl = tree.fullVarDecl(node) orelse continue;
        const init_node = var_decl.ast.init_node.unwrap() orelse continue;
        if (!isContainer(tree.nodeTag(init_node))) continue;
        const name = tree.tokenSlice(var_decl.ast.mut_token + 1);
        const entry = try graph.containers.getOrPut(scratch, name);
        if (entry.found_existing) continue;
        entry.value_ptr.* = init_node;
        try graph.container_names.put(scratch, init_node, name);
    }

    var fn_buffer: [1]Ast.Node.Index = undefined;
    index = 1;
    while (index < tree.nodes.len) : (index += 1) {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(index));
        const decl = zlinter.ast.fnDecl(tree, node, &fn_buffer) orelse continue;
        const name_token = decl.proto.name_token orelse continue;
        const scope = enclosingScope(doc, tree, node);
        const fn_index: u32 = @intCast(graph.fns.items.len);
        try graph.fns.append(scratch, .{
            .node = node,
            .name = tree.tokenSlice(name_token),
            .first_token = decl.proto.firstToken(),
            .name_token = name_token,
            .scope = scope,
            .self_name = receiverName(graph, tree, decl.proto, scope),
        });
        const key = try scratch.print("{d}:{s}", .{
            @backingInt(scope), tree.tokenSlice(name_token),
        });
        try graph.by_key.put(scratch, key, fn_index);
        try graph.by_node.put(scratch, node, fn_index);
    }
}

/// The first parameter's name when its type is the declaring container
/// (`*Self`, `Self`, `*const @This()`, `*Name`), else null: only then does
/// `param.method()` call a method of the same container.
fn receiverName(
    graph: *const Graph,
    tree: Ast,
    proto: Ast.full.FnProto,
    scope: Ast.Node.Index,
) ?[]const u8 {
    var params = proto.iterate(&tree);
    const first = params.next() orelse return null;
    const name_token = first.name_token orelse return null;
    const type_expr = first.type_expr orelse return null;

    var text = tree.getNodeSource(type_expr);
    while (text.len > 0) {
        const trimmed = std.mem.trim(u8, text, " \t\n*?");
        if (std.mem.startsWith(u8, trimmed, "const ")) {
            text = trimmed["const ".len..];
        } else {
            text = trimmed;
            break;
        }
    }
    if (std.mem.eql(u8, text, "Self") or std.mem.eql(u8, text, "@This()"))
        return tree.tokenSlice(name_token);
    const container_name = graph.container_names.get(scope) orelse return null;
    if (!std.mem.eql(u8, text, container_name)) return null;
    return tree.tokenSlice(name_token);
}

/// Adds a caller-to-callee edge for every resolvable call outside tests.
fn collectEdges(
    graph: *Graph,
    doc: *const zlinter.session.LintDocument,
    tree: Ast,
    scratch: std.mem.Allocator,
) error{OutOfMemory}!void {
    std.debug.assert(graph.edges.len == graph.fns.items.len);
    var call_buffer: [1]Ast.Node.Index = undefined;
    var index: u32 = 1;
    while (index < tree.nodes.len) : (index += 1) {
        const node: Ast.Node.Index = @fromBackingInt(@intCast(index));
        const call = tree.fullCall(&call_buffer, node) orelse continue;

        const site = try scanAncestors(graph, doc, tree, scratch, node, call.ast.fn_expr);
        const from = site.owner orelse continue;
        const target = site.by_identifier orelse
            try resolveMethod(graph, scratch, tree, graph.fns.items[from], call.ast.fn_expr) orelse
            continue;
        std.debug.assert(target < graph.fns.items.len);
        try graph.edges[from].append(scratch, target);
    }
}

/// What the ancestors of a call tell us about it.
const CallSite = struct {
    /// The function the call is written in; null in tests and at file level.
    owner: ?u32 = null,
    /// The function a bare `name(...)` callee resolves to.
    by_identifier: ?u32 = null,
};

fn scanAncestors(
    graph: *const Graph,
    doc: *const zlinter.session.LintDocument,
    tree: Ast,
    scratch: std.mem.Allocator,
    call_node: Ast.Node.Index,
    callee: Ast.Node.Index,
) error{OutOfMemory}!CallSite {
    var site: CallSite = .{};
    const bare_name = calleeName(tree, callee, .identifier);
    var ancestors = doc.nodeAncestorIterator(call_node);
    while (ancestors.next()) |ancestor| {
        const tag = tree.nodeTag(ancestor);
        if (tag == .test_decl and site.owner == null) return .{};
        if (tag == .fn_decl and site.owner == null) site.owner = graph.by_node.get(ancestor);
        const is_scope = ancestor == .root or isContainer(tag);
        if (is_scope and site.by_identifier == null) {
            site.by_identifier = try lookup(graph, scratch, ancestor, bare_name);
        }
    }
    return site;
}

/// `name` when `callee` is a bare identifier (or the member of a field access
/// for `.member`), otherwise null.
fn calleeName(
    tree: Ast,
    callee: Ast.Node.Index,
    comptime kind: enum { identifier, member },
) ?[]const u8 {
    switch (kind) {
        .identifier => {
            if (tree.nodeTag(callee) != .identifier) return null;
            return tree.tokenSlice(tree.nodeMainToken(callee));
        },
        .member => {
            if (tree.nodeTag(callee) != .field_access) return null;
            return tree.tokenSlice(tree.nodeData(callee).node_and_token[1]);
        },
    }
}

/// Resolves `receiver.member(...)` for `Self`, `@This()`, receiver params, or container types.
fn resolveMethod(
    graph: *const Graph,
    scratch: std.mem.Allocator,
    tree: Ast,
    caller: FnInfo,
    callee: Ast.Node.Index,
) error{OutOfMemory}!?u32 {
    const member = calleeName(tree, callee, .member) orelse return null;
    const receiver = tree.nodeData(callee).node_and_token[0];
    if (zlinter.ast.isBuiltinCallNamed(tree, receiver, "@This")) {
        return lookup(graph, scratch, caller.scope, member);
    }
    if (tree.nodeTag(receiver) != .identifier) return null;
    const receiver_name = tree.tokenSlice(tree.nodeMainToken(receiver));

    const is_self = std.mem.eql(u8, receiver_name, "Self") or
        (caller.self_name != null and std.mem.eql(u8, receiver_name, caller.self_name.?));
    const scope = if (is_self)
        caller.scope
    else
        graph.containers.get(receiver_name) orelse return null;
    return lookup(graph, scratch, scope, member);
}

fn lookup(
    graph: *const Graph,
    scratch: std.mem.Allocator,
    scope: Ast.Node.Index,
    name: ?[]const u8,
) error{OutOfMemory}!?u32 {
    const wanted = name orelse return null;
    const key = try scratch.print("{d}:{s}", .{ @backingInt(scope), wanted });
    return graph.by_key.get(key);
}

/// Breadth-first search from the callees of `start` back to `start`.
/// Returns the first function of a path that returns to `start`, which is
/// `start` itself for a direct self call, or null when `start` is acyclic.
fn findCycle(
    graph: *const Graph,
    start: u32,
    visited: []u32,
    hop: []u32,
    queue: *std.ArrayList(u32),
    scratch: std.mem.Allocator,
) error{OutOfMemory}!?u32 {
    std.debug.assert(start < graph.fns.items.len);
    std.debug.assert(visited.len == graph.fns.items.len and hop.len == visited.len);

    queue.clearRetainingCapacity();
    const stamp = start + 1;
    for (graph.edges[start].items) |callee| {
        if (callee == start) return start;
        if (visited[callee] == stamp) continue;
        visited[callee] = stamp;
        hop[callee] = callee;
        try queue.append(scratch, callee);
    }
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const current = queue.items[head];
        callees: for (graph.edges[current].items) |callee| {
            if (callee == start) return hop[current];
            if (visited[callee] == stamp) continue :callees;
            visited[callee] = stamp;
            hop[callee] = hop[current];
            try queue.append(scratch, callee);
        }
    }
    return null;
}

fn isContainer(tag: Ast.Node.Tag) bool {
    return switch (tag) {
        .container_decl,
        .container_decl_trailing,
        .container_decl_two,
        .container_decl_two_trailing,
        .container_decl_arg,
        .container_decl_arg_trailing,
        .tagged_union,
        .tagged_union_trailing,
        .tagged_union_two,
        .tagged_union_two_trailing,
        .tagged_union_enum_tag,
        .tagged_union_enum_tag_trailing,
        => true,
        else => false,
    };
}

fn enclosingScope(
    doc: *const zlinter.session.LintDocument,
    tree: Ast,
    node: Ast.Node.Index,
) Ast.Node.Index {
    var ancestors = doc.nodeAncestorIterator(node);
    while (ancestors.next()) |ancestor| {
        if (ancestor == .root or isContainer(tree.nodeTag(ancestor))) return ancestor;
    }
    return .root;
}

fn isPinned(legacy: []const RecursionPin, abs_path: []const u8, name: []const u8) bool {
    for (legacy) |entry| {
        if (!std.mem.eql(u8, entry.fn_name, name)) continue;
        if (!std.mem.endsWith(u8, abs_path, entry.path)) continue;
        const prefix_len = abs_path.len - entry.path.len;
        if (prefix_len == 0 or
            abs_path[prefix_len - 1] == '/' or
            abs_path[prefix_len - 1] == '\\')
        {
            return true;
        }
    }
    return false;
}

fn expectOne(source: [:0]const u8, name: []const u8, message: []const u8) !void {
    try zlinter.testing.testRunRule(buildRule(.{}), source, .{}, Config{}, &.{.{
        .rule_id = "tiger_no_recursion",
        .severity = .@"error",
        .slice = name,
        .message = message,
    }});
}

test "valid: calls without a cycle, tests and other receivers" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn leaf() void {}
        \\fn mid() void {
        \\    leaf();
        \\}
        \\fn top() void {
        \\    mid();
        \\    leaf();
        \\}
        \\const Foo = struct {
        \\    child: *Foo,
        \\    fn deinit(self: *Foo) void {
        \\        self.child.deinit();
        \\    }
        \\    fn init() Foo {
        \\        return Bar.init();
        \\    }
        \\};
        \\const Bar = struct {
        \\    fn init() Foo {
        \\        return undefined;
        \\    }
        \\    fn create(gpa: Allocator) void {
        \\        gpa.create();
        \\    }
        \\    fn fp_of(leaves: *const Other, id: u32) void {
        \\        leaves.fp_of(id);
        \\    }
        \\};
        \\test "calls" {
        \\    top();
        \\}
        \\
    ,
        .{},
        Config{},
        &.{},
    );
}

test "valid: severity off and pinned legacy recursion" {
    const source =
        \\fn walk(n: u32) void {
        \\    if (n > 0) walk(n - 1);
        \\}
        \\
    ;
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        source,
        .{},
        Config{ .severity = .off },
        &.{},
    );
    const pins = [_]RecursionPin{.{ .path = "src/walk.zig", .fn_name = "walk" }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        source,
        .{ .filename = "src/walk.zig" },
        Config{ .legacy = &pins },
        &.{},
    );
}

test "invalid: direct recursion" {
    try expectOne(
        \\fn walk(n: u32) void {
        \\    if (n > 0) walk(n - 1);
        \\}
        \\
    , "fn walk", "fn `walk` calls itself, use an explicit worklist");
}

test "invalid: mutual recursion reports every member" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn ping(n: u32) void {
        \\    if (n > 0) pong(n - 1);
        \\}
        \\fn pong(n: u32) void {
        \\    if (n > 0) ping(n - 1);
        \\}
        \\fn bystander() void {
        \\    ping(1);
        \\}
        \\
    ,
        .{},
        Config{},
        &.{
            .{
                .rule_id = "tiger_no_recursion",
                .severity = .@"error",
                .slice = "fn ping",
                .message = "fn `ping` is in a call cycle through `pong`, use an explicit worklist",
            },
            .{
                .rule_id = "tiger_no_recursion",
                .severity = .@"error",
                .slice = "fn pong",
                .message = "fn `pong` is in a call cycle through `ping`, use an explicit worklist",
            },
        },
    );
}

test "invalid: a three function cycle is found through the first hop" {
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn a() void {
        \\    b();
        \\}
        \\fn b() void {
        \\    c();
        \\}
        \\fn c() void {
        \\    a();
        \\}
        \\
    ,
        .{},
        Config{ .severity = .warning },
        &.{
            .{
                .rule_id = "tiger_no_recursion",
                .severity = .warning,
                .slice = "fn a",
                .message = "fn `a` is in a call cycle through `b`, use an explicit worklist",
            },
            .{
                .rule_id = "tiger_no_recursion",
                .severity = .warning,
                .slice = "fn b",
                .message = "fn `b` is in a call cycle through `c`, use an explicit worklist",
            },
            .{
                .rule_id = "tiger_no_recursion",
                .severity = .warning,
                .slice = "fn c",
                .message = "fn `c` is in a call cycle through `a`, use an explicit worklist",
            },
        },
    );
}

test "invalid: method recursion through self, Self, @This() and the type name" {
    inline for (.{
        "self.visit(node)",
        "Self.visit(self, node)",
        "@This().visit(self, node)",
        "Tree.visit(self, node)",
    }) |call| {
        try expectOne(
            "const Tree = struct {\n" ++
                "    const Self = @This();\n" ++
                "    pub fn visit(self: *Self, node: u32) void {\n" ++
                "        " ++ call ++ ";\n" ++
                "    }\n" ++
                "};\n",
            "pub fn visit",
            "fn `visit` calls itself, use an explicit worklist",
        );
    }
}

test "invalid: recursion inside a generic factory method" {
    try expectOne(
        \\fn List(comptime T: type) type {
        \\    return struct {
        \\        fn len(self: *@This(), n: T) usize {
        \\            return len(self, n);
        \\        }
        \\    };
        \\}
        \\
    , "fn len", "fn `len` calls itself, use an explicit worklist");
}

test "invalid: a pin only excuses the named fn" {
    const pins = [_]RecursionPin{.{ .path = "src/walk.zig", .fn_name = "walk" }};
    try zlinter.testing.testRunRule(
        buildRule(.{}),
        \\fn walk() void {
        \\    walk();
        \\}
        \\fn crawl() void {
        \\    crawl();
        \\}
        \\
    ,
        .{ .filename = "src/walk.zig" },
        Config{ .legacy = &pins },
        &.{.{
            .rule_id = "tiger_no_recursion",
            .severity = .@"error",
            .slice = "fn crawl",
            .message = "fn `crawl` calls itself, use an explicit worklist",
        }},
    );
}

/// Functions that recursed when the rule landed.
pub const legacy_pins = [_]RecursionPin{
    .{ .path = "src/bitpack_infer.zig", .fn_name = "total_int_bounds" },
    .{ .path = "src/bitpack_infer.zig", .fn_name = "tuple_sibling_total" },
    .{ .path = "src/btor2.zig", .fn_name = "enum_eq_other" },
    .{ .path = "src/btor2.zig", .fn_name = "eval_bound_set" },
    .{ .path = "src/btor2.zig", .fn_name = "eval_in_bv_set" },
    .{ .path = "src/btor2.zig", .fn_name = "eval_in_const_set" },
    .{ .path = "src/btor2.zig", .fn_name = "eval_in_set" },
    .{ .path = "src/btor2.zig", .fn_name = "eval_set_bin" },
    .{ .path = "src/btor2.zig", .fn_name = "eval_subseteq" },
    .{ .path = "src/btor2.zig", .fn_name = "expand_quant_tuples" },
    .{ .path = "src/btor2.zig", .fn_name = "fcn_eq_fcn" },
    .{ .path = "src/btor2.zig", .fn_name = "lower" },
    .{ .path = "src/btor2.zig", .fn_name = "rec_eq_const" },
    .{ .path = "src/btor2.zig", .fn_name = "rec_eq_rec" },
    .{ .path = "src/btor2.zig", .fn_name = "seq_eq_seq" },
    .{ .path = "src/btor2.zig", .fn_name = "set_eq_set" },
    .{ .path = "src/btor2.zig", .fn_name = "start_choose" },
    .{ .path = "src/btor2.zig", .fn_name = "start_fcn_def" },
    .{ .path = "src/btor2.zig", .fn_name = "start_quant" },
    .{ .path = "src/btor2.zig", .fn_name = "start_set_filter" },
    .{ .path = "src/btor2.zig", .fn_name = "start_set_map" },
    .{ .path = "src/btor2.zig", .fn_name = "step_expr" },
    .{ .path = "src/btor2.zig", .fn_name = "step_expr_compound" },
    .{ .path = "src/btor2.zig", .fn_name = "step_frame" },
    .{ .path = "src/btor2.zig", .fn_name = "sym_eq" },
    .{ .path = "src/btor2.zig", .fn_name = "sym_ite" },
    .{ .path = "src/eval.zig", .fn_name = "alias_label" },
    .{ .path = "src/eval.zig", .fn_name = "alias_target" },
    .{ .path = "src/eval.zig", .fn_name = "bind_arg" },
    .{ .path = "src/eval.zig", .fn_name = "bind_op_arg" },
    .{ .path = "src/eval.zig", .fn_name = "expand_goal" },
    .{ .path = "src/eval.zig", .fn_name = "expand_local" },
    .{ .path = "src/eval.zig", .fn_name = "resolve" },
    .{ .path = "src/eval.zig", .fn_name = "resolve_ref" },
    .{ .path = "src/eval.zig", .fn_name = "resolve_ref_cutoff" },
    .{ .path = "src/eval.zig", .fn_name = "resolve_subexpr_apply" },
    .{ .path = "src/eval.zig", .fn_name = "subexpr_bind_one" },
    .{ .path = "src/eval.zig", .fn_name = "subexpr_find_name" },
    .{ .path = "src/eval.zig", .fn_name = "subexpr_search_label" },
    .{ .path = "src/eval.zig", .fn_name = "subexpr_start" },
    .{ .path = "src/eval.zig", .fn_name = "subexpr_start_def" },
    .{ .path = "src/eval.zig", .fn_name = "subst_res" },
    .{ .path = "src/general_ir.zig", .fn_name = "dead_step_inst" },
    .{ .path = "src/general_ir.zig", .fn_name = "exec_choice_domain_init" },
    .{ .path = "src/general_ir.zig", .fn_name = "exec_choice_iter_init" },
    .{ .path = "src/general_ir.zig", .fn_name = "exec_except_var_write" },
    .{ .path = "src/general_ir.zig", .fn_name = "exec_except_var_write_rec" },
    .{ .path = "src/general_ir.zig", .fn_name = "exec_except_var_write_tuple" },
    .{ .path = "src/general_ir.zig", .fn_name = "flat_set_upper" },
    .{ .path = "src/general_ir.zig", .fn_name = "product_set_upper" },
    .{ .path = "src/general_ir.zig", .fn_name = "set_upper_impl" },
    .{ .path = "src/general_ir.zig", .fn_name = "verify_thunk_slice" },
    .{ .path = "src/gpu_dom_infer.zig", .fn_name = "collect_set_rhs" },
    .{ .path = "src/gpu_dom_infer.zig", .fn_name = "resolve_superset" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_apply_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_bool_expr" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_choose_narrow" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_choose_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_choose_or_minmax" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_compound_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_dyn_fcn_apply" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_dyn_tuple_fcn" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_enum_index_lut" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_expr" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_expr_inner" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_field_access" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_filtered_bitset_quant" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_filtered_const_quant" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_fold_fcn_on_set" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_in_set" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_in_set_filter" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_int_expr" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_op_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_op_node_ext" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_quant_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_set_enum_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_set_filter_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_set_map_bitems_dyn" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_set_map_narrow" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_set_map_narrow_dyn" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_set_map_node" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "compile_set_map_non_bitems" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "emit_bounded_int_quant" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "eval_node_or_host" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "infer_seq_hi_cap" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "lower_domain_tree" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "run_expr_task" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "step_dom_item" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "step_seq_item" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "term_is_total" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "try_compile_dyn_fcn_def" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "try_compile_in_seq_domain" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "try_compile_minmax_choose" },
    .{ .path = "src/gpu_lower.zig", .fn_name = "try_compile_seq_dom_quant" },
    .{ .path = "src/symbolic.zig", .fn_name = "collect_fin_universe" },
    .{ .path = "src/symbolic.zig", .fn_name = "extract_const_domain" },
    .{ .path = "src/symbolic.zig", .fn_name = "materialize_leaf" },
    .{ .path = "src/symbolic.zig", .fn_name = "materialize_over_universe" },
    .{ .path = "src/value.zig", .fn_name = "bsearch_kids" },
    .{ .path = "src/value.zig", .fn_name = "bsearch_perm_scalar_pos" },
    .{ .path = "src/value.zig", .fn_name = "bsearch_perm_tuple2_pos" },
    .{ .path = "src/value.zig", .fn_name = "bsearch_slice_pos" },
    .{ .path = "src/value.zig", .fn_name = "cmp_fcns" },
    .{ .path = "src/value.zig", .fn_name = "cmp_sets" },
    .{ .path = "src/value.zig", .fn_name = "cmp_step" },
    .{ .path = "src/value.zig", .fn_name = "core_cmp" },
    .{ .path = "src/value.zig", .fn_name = "core_contains" },
    .{ .path = "src/value.zig", .fn_name = "core_eq" },
    .{ .path = "src/value.zig", .fn_name = "elems" },
    .{ .path = "src/value.zig", .fn_name = "ensure" },
    .{ .path = "src/value.zig", .fn_name = "enum_for_core" },
    .{ .path = "src/value.zig", .fn_name = "eq_sets" },
    .{ .path = "src/value.zig", .fn_name = "eq_step" },
    .{ .path = "src/value.zig", .fn_name = "fcn_dom_at" },
    .{ .path = "src/value.zig", .fn_name = "finish_task" },
    .{ .path = "src/value.zig", .fn_name = "fp_compute" },
    .{ .path = "src/value.zig", .fn_name = "fp_target" },
    .{ .path = "src/value.zig", .fn_name = "mat_filter_binary" },
    .{ .path = "src/value.zig", .fn_name = "mat_k_subset" },
    .{ .path = "src/value.zig", .fn_name = "mat_set_enum" },
    .{ .path = "src/value.zig", .fn_name = "mat_union" },
    .{ .path = "src/value.zig", .fn_name = "materialize" },
    .{ .path = "src/value.zig", .fn_name = "mem_fcn_set" },
    .{ .path = "src/value.zig", .fn_name = "mem_goal" },
    .{ .path = "src/value.zig", .fn_name = "mem_set_enum" },
    .{ .path = "src/value.zig", .fn_name = "mem_step" },
    .{ .path = "src/value.zig", .fn_name = "mem_subset" },
    .{ .path = "src/value.zig", .fn_name = "merge_run" },
    .{ .path = "src/value.zig", .fn_name = "merge_sort" },
    .{ .path = "src/value.zig", .fn_name = "mk_named" },
    .{ .path = "src/value.zig", .fn_name = "mk_str" },
    .{ .path = "src/value.zig", .fn_name = "same_domain" },
    .{ .path = "src/value.zig", .fn_name = "sort_dedup" },
    .{ .path = "src/value.zig", .fn_name = "sort_dedup_slice" },
    .{ .path = "src/value.zig", .fn_name = "strictly_sorted" },
    .{ .path = "src/value.zig", .fn_name = "value_eq" },
};

const std = @import("std");
const zlinter = @import("zlinter");
const Ast = std.zig.Ast;
