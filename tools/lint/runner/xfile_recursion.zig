//! Pure-Zig iterative cross-file recursion detector (`--mode xfile-recursion`).
//!
//! Complements single-file `tiger_no_recursion.zig` by resolving `@import("*.zig")` bindings,
//! re-export aliases (`pub const f = other.f;`), explicit receiver types (`*mod.T` / `mod.T`),
//! and `self: anytype` callbacks from split siblings (`<prefix>_*.zig`) back to `<prefix>.zig`.
//!
//! Strictly iterative (zero recursion inside this checker) and under-approximating: every
//! reported cycle is a concrete call chain spanning at least two distinct files.

const std = @import("std");
const assert = std.debug.assert;
const proc = @import("proc.zig");
const xfile_ast = @import("xfile_ast.zig");
const Allocator = std.mem.Allocator;
const Ast = std.zig.Ast;
const Job = proc.Job;
const isContainer = xfile_ast.isContainer;
const isImportTag = xfile_ast.isImportTag;
const pushChildren = xfile_ast.pushChildren;

const max_alias_hops: usize = 16;
const max_report_cycles: usize = 20;
const skip_dirs = [_][]const u8{ ".zig-cache", "zig-out", "zig-pkg", "node_modules", ".git" };
const scan_roots = [_][]const u8{ "src", "tools" };

const TypeRef = struct {
    file: u32,
    scope_name: ?[]const u8,
};

const ImportInfo = struct { file: u32, member: ?[]const u8 };
const AliasInfo = struct { target_alias: []const u8, member: []const u8 };

const FnInfo = struct {
    file: u32,
    scope: Ast.Node.Index,
    scope_name: ?[]const u8,
    name: []const u8,
    line: u32,
    self_name: ?[]const u8,
    self_type: ?TypeRef,
    self_anytype: bool,
};

const CallInfo = struct {
    caller: u32,
    callee_name: []const u8,
    recv_name: ?[]const u8,
    recv_sub: ?[]const u8,
    scope_chain: []const Ast.Node.Index,
};

const FileInfo = struct {
    rel: []const u8,
    imports: std.StringHashMapUnmanaged(ImportInfo) = .empty,
    aliases: std.StringHashMapUnmanaged(AliasInfo) = .empty,
    containers: std.StringHashMapUnmanaged(Ast.Node.Index) = .empty,
    container_names: std.AutoHashMapUnmanaged(Ast.Node.Index, []const u8) = .empty,
    fn_by_scope: std.StringHashMapUnmanaged(u32) = .empty,
    fn_by_name_count: std.StringHashMapUnmanaged(u32) = .empty,
    fn_by_name_last: std.StringHashMapUnmanaged(u32) = .empty,
};

const Graph = struct {
    files: std.ArrayList(FileInfo) = .empty,
    file_by_rel: std.StringHashMapUnmanaged(u32) = .empty,
    fns: std.ArrayList(FnInfo) = .empty,
    calls: std.ArrayList(CallInfo) = .empty,
    edges: []std.ArrayList(u32) = &.{},
};

const Frame = struct {
    node: Ast.Node.Index,
    scope: Ast.Node.Index,
    owner: ?u32,
    scopes: []const Ast.Node.Index,
};

fn lineOf(source: []const u8, offset: usize) u32 {
    assert(offset <= source.len);
    const n = std.mem.count(u8, source[0..offset], "\n") + 1;
    assert(n >= 1);
    return @intCast(n);
}

fn importLit(a: Allocator, tree: Ast, from_rel: []const u8, n: Ast.Node.Index) !?[]const u8 {
    assert(from_rel.len > 0);
    var buf: [2]Ast.Node.Index = undefined;
    const params = tree.builtinCallParams(&buf, n) orelse return null;
    if (params.len != 1) return null;
    if (!std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(n)), "@import")) return null;
    if (tree.nodeTag(params[0]) != .string_literal) return null;
    const tok = tree.tokenSlice(tree.nodeMainToken(params[0]));
    if (tok.len < 2 or tok[0] != '"' or tok[tok.len - 1] != '"') return null;
    const raw = tok[1 .. tok.len - 1];
    if (!std.mem.endsWith(u8, raw, ".zig")) return null;
    const dir = std.fs.path.dirname(from_rel) orelse "";
    const resolved = if (dir.len == 0)
        try std.fs.path.resolvePosix(a, &.{raw})
    else
        try std.fs.path.resolvePosix(a, &.{ dir, raw });
    assert(resolved.len > 0);
    return resolved;
}

fn unwrapTypeText(tree: Ast, type_expr: Ast.Node.Index) []const u8 {
    assert(type_expr != .root);
    var text = tree.getNodeSource(type_expr);
    var guard: usize = 0;
    while (guard < 8 and text.len > 0) : (guard += 1) {
        const trimmed = std.mem.trim(u8, text, " \t\r\n*?");
        if (std.mem.startsWith(u8, trimmed, "const ")) {
            text = trimmed["const ".len..];
        } else {
            assert(guard < 8);
            return trimmed;
        }
    }
    return text;
}

fn parseSelfType(fi: *const FileInfo, tree: Ast, type_expr: Ast.Node.Index) ?TypeRef {
    assert(fi.rel.len > 0);
    assert(type_expr != .root);
    const clean = unwrapTypeText(tree, type_expr);
    if (std.mem.indexOfScalar(u8, clean, '.')) |dot| {
        const mod = clean[0..dot];
        const rest = clean[dot + 1 ..];
        if (std.mem.indexOfScalar(u8, rest, '.') != null) return null;
        const imp = fi.imports.get(mod) orelse return null;
        if (imp.member != null) return null;
        return .{ .file = imp.file, .scope_name = rest };
    }
    if (fi.imports.get(clean)) |imp| return .{ .file = imp.file, .scope_name = imp.member };
    const al = fi.aliases.get(clean) orelse return null;
    const imp = fi.imports.get(al.target_alias) orelse return null;
    if (imp.member != null) return null;
    return .{ .file = imp.file, .scope_name = al.member };
}

fn recordVarDecl(a: Allocator, g: *Graph, file_id: u32, tree: Ast, n: Ast.Node.Index) !void {
    assert(file_id < g.files.items.len);
    const vd = tree.fullVarDecl(n) orelse return;
    const init_n = vd.ast.init_node.unwrap() orelse return;
    const name = tree.tokenSlice(vd.ast.mut_token + 1);
    const fi = &g.files.items[file_id];
    const tag = tree.nodeTag(init_n);
    assert(name.len > 0);
    if (isContainer(tag)) {
        if (!fi.containers.contains(name)) {
            try fi.containers.put(a, name, init_n);
            try fi.container_names.put(a, init_n, name);
        }
        return;
    }
    if (isImportTag(tag)) {
        if (try importLit(a, tree, fi.rel, init_n)) |rel| {
            if (g.file_by_rel.get(rel)) |target| {
                try fi.imports.put(a, name, .{ .file = target, .member = null });
            }
        }
        return;
    }
    if (tag != .field_access) return;
    const lhs, const mem_tok = tree.nodeData(init_n).node_and_token;
    const member = tree.tokenSlice(mem_tok);
    if (isImportTag(tree.nodeTag(lhs))) {
        if (try importLit(a, tree, fi.rel, lhs)) |rel| {
            if (g.file_by_rel.get(rel)) |target| {
                try fi.imports.put(a, name, .{ .file = target, .member = member });
            }
        }
    } else if (tree.nodeTag(lhs) == .identifier) {
        const alias_name = tree.tokenSlice(tree.nodeMainToken(lhs));
        try fi.aliases.put(a, name, .{ .target_alias = alias_name, .member = member });
    }
}

fn recordFnDecl(
    a: Allocator,
    g: *Graph,
    file_id: u32,
    tree: Ast,
    source: []const u8,
    n: Ast.Node.Index,
    scope: Ast.Node.Index,
) !?u32 {
    assert(file_id < g.files.items.len);
    const proto_n = tree.nodeData(n).node_and_node[0];
    var buf: [1]Ast.Node.Index = undefined;
    const proto = tree.fullFnProto(&buf, proto_n) orelse return null;
    const name_tok = proto.name_token orelse return null;
    const name = tree.tokenSlice(name_tok);
    const fi = &g.files.items[file_id];
    var self_name: ?[]const u8 = null;
    var self_type: ?TypeRef = null;
    var self_anytype = false;
    var params = proto.iterate(&tree);
    if (params.next()) |first| {
        if (first.anytype_ellipsis3) |tok| {
            if (std.mem.eql(u8, tree.tokenSlice(tok), "anytype") and first.name_token != null) {
                self_name = tree.tokenSlice(first.name_token.?);
                self_anytype = true;
            }
        } else if (first.name_token != null and first.type_expr != null) {
            self_name = tree.tokenSlice(first.name_token.?);
            self_type = parseSelfType(fi, tree, first.type_expr.?);
        }
    }
    const id: u32 = @intCast(g.fns.items.len);
    assert(id == g.fns.items.len);
    try g.fns.append(a, .{
        .file = file_id,
        .scope = scope,
        .scope_name = fi.container_names.get(scope),
        .name = name,
        .line = lineOf(source, tree.tokenStart(name_tok)),
        .self_name = self_name,
        .self_type = self_type,
        .self_anytype = self_anytype,
    });
    const sk = try std.fmt.allocPrint(a, "{d}:{s}", .{ @backingInt(scope), name });
    try fi.fn_by_scope.put(a, sk, id);
    const prev = fi.fn_by_name_count.get(name) orelse 0;
    try fi.fn_by_name_count.put(a, name, prev + 1);
    try fi.fn_by_name_last.put(a, name, id);
    return id;
}

fn recordCall(
    a: Allocator,
    g: *Graph,
    tree: Ast,
    owner: u32,
    scopes: []const Ast.Node.Index,
    n: Ast.Node.Index,
) !void {
    assert(owner < g.fns.items.len);
    assert(scopes.len > 0);
    var buf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&buf, n) orelse return;
    const fe = call.ast.fn_expr;
    const tag = tree.nodeTag(fe);
    if (tag == .identifier) {
        try g.calls.append(a, .{
            .caller = owner,
            .callee_name = tree.tokenSlice(tree.nodeMainToken(fe)),
            .recv_name = null,
            .recv_sub = null,
            .scope_chain = scopes,
        });
        return;
    }
    if (tag != .field_access) return;
    const recv, const mem_tok = tree.nodeData(fe).node_and_token;
    const member = tree.tokenSlice(mem_tok);
    if (tree.nodeTag(recv) == .identifier) {
        try g.calls.append(a, .{
            .caller = owner,
            .callee_name = member,
            .recv_name = tree.tokenSlice(tree.nodeMainToken(recv)),
            .recv_sub = null,
            .scope_chain = scopes,
        });
    } else if (tree.nodeTag(recv) == .field_access) {
        const inner, const sub_tok = tree.nodeData(recv).node_and_token;
        if (tree.nodeTag(inner) == .identifier) {
            try g.calls.append(a, .{
                .caller = owner,
                .callee_name = member,
                .recv_name = tree.tokenSlice(tree.nodeMainToken(inner)),
                .recv_sub = tree.tokenSlice(sub_tok),
                .scope_chain = scopes,
            });
        }
    }
}

fn extractFilePass1(a: Allocator, g: *Graph, file_id: u32, tree: Ast) !void {
    assert(file_id < g.files.items.len);
    assert(tree.nodes.len > 0);
    var stack: std.ArrayList(Ast.Node.Index) = .empty;
    var kids: std.ArrayList(Ast.Node.Index) = .empty;
    try stack.append(a, .root);
    while (stack.pop()) |n| {
        const tag = tree.nodeTag(n);
        if (tag == .test_decl) continue;
        switch (tag) {
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                try recordVarDecl(a, g, file_id, tree, n);
            },
            else => {},
        }
        kids.clearRetainingCapacity();
        try pushChildren(a, tree, n, &kids);
        for (kids.items) |k| try stack.append(a, k);
    }
}

fn extractFilePass2(a: Allocator, g: *Graph, file_id: u32, tree: Ast, source: []const u8) !void {
    assert(file_id < g.files.items.len);
    assert(source.len > 0 or tree.nodes.len == 1);
    const root_scopes = try a.alloc(Ast.Node.Index, 1);
    root_scopes[0] = .root;
    var stack: std.ArrayList(Frame) = .empty;
    var kids: std.ArrayList(Ast.Node.Index) = .empty;
    try stack.append(a, .{ .node = .root, .scope = .root, .owner = null, .scopes = root_scopes });
    while (stack.pop()) |fr| {
        const tag = tree.nodeTag(fr.node);
        if (tag == .test_decl) continue;
        if (tag == .fn_decl) {
            const new_owner = try recordFnDecl(a, g, file_id, tree, source, fr.node, fr.scope);
            const body = tree.nodeData(fr.node).node_and_node[1];
            if (body != .root) {
                try stack.append(a, .{
                    .node = body,
                    .scope = fr.scope,
                    .owner = new_owner orelse fr.owner,
                    .scopes = fr.scopes,
                });
            }
            continue;
        }
        if (fr.owner) |own| {
            switch (tag) {
                .call, .call_comma, .call_one, .call_one_comma => {
                    try recordCall(a, g, tree, own, fr.scopes, fr.node);
                },
                else => {},
            }
        }
        var next_scope = fr.scope;
        var next_scopes = fr.scopes;
        if (isContainer(tag)) {
            next_scope = fr.node;
            const buf = try a.alloc(Ast.Node.Index, fr.scopes.len + 1);
            @memcpy(buf[0..fr.scopes.len], fr.scopes);
            buf[fr.scopes.len] = fr.node;
            next_scopes = buf;
        }
        kids.clearRetainingCapacity();
        try pushChildren(a, tree, fr.node, &kids);
        for (kids.items) |k| {
            try stack.append(a, .{
                .node = k,
                .scope = next_scope,
                .owner = fr.owner,
                .scopes = next_scopes,
            });
        }
    }
}

fn lookupScopeFn(a: Allocator, fi: *const FileInfo, scope: Ast.Node.Index, name: []const u8) !?u32 {
    assert(fi.rel.len > 0);
    assert(name.len > 0);
    const key = try std.fmt.allocPrint(a, "{d}:{s}", .{ @backingInt(scope), name });
    return fi.fn_by_scope.get(key);
}

fn resolveInFile(
    a: Allocator,
    g: *const Graph,
    start_file: u32,
    start_scope: ?[]const u8,
    start_name: []const u8,
) !?u32 {
    assert(start_file < g.files.items.len);
    assert(start_name.len > 0);
    var file_id = start_file;
    var scope_name = start_scope;
    var name = start_name;
    var hops: usize = 0;
    while (hops < max_alias_hops) : (hops += 1) {
        const fi = &g.files.items[file_id];
        if (scope_name) |sn| {
            const sc = fi.containers.get(sn) orelse return null;
            if (try lookupScopeFn(a, fi, sc, name)) |id| return id;
            if (fi.aliases.get(name)) |al| {
                const imp = fi.imports.get(al.target_alias) orelse return null;
                file_id = imp.file;
                scope_name = imp.member;
                name = al.member;
                continue;
            }
            return null;
        }
        if (try lookupScopeFn(a, fi, .root, name)) |id| return id;
        if (fi.aliases.get(name)) |al| {
            const imp = fi.imports.get(al.target_alias) orelse return null;
            file_id = imp.file;
            scope_name = imp.member;
            name = al.member;
            continue;
        }
        if (fi.imports.get(name)) |imp| {
            if (imp.member) |m| {
                file_id = imp.file;
                scope_name = null;
                name = m;
                continue;
            }
        }
        return null;
    }
    return null;
}

fn resolveUniqueInParent(g: *const Graph, fi: *const FileInfo, name: []const u8) ?u32 {
    assert(fi.rel.len > 0);
    assert(name.len > 0);
    const base = std.fs.path.basename(fi.rel);
    if (!std.mem.endsWith(u8, base, ".zig")) return null;
    const stem = base[0 .. base.len - 4];
    const dir = std.fs.path.dirname(fi.rel) orelse "";
    var end = stem.len;
    while (std.mem.lastIndexOfScalar(u8, stem[0..end], '_')) |pos| {
        end = pos;
        const pbase = stem[0..pos];
        var buf: [512]u8 = undefined;
        const rel = if (dir.len == 0)
            std.fmt.bufPrint(&buf, "{s}.zig", .{pbase}) catch return null
        else
            std.fmt.bufPrint(&buf, "{s}/{s}.zig", .{ dir, pbase }) catch return null;
        const pid = g.file_by_rel.get(rel) orelse continue;
        const pfi = &g.files.items[pid];
        if ((pfi.fn_by_name_count.get(name) orelse 0) == 1) return pfi.fn_by_name_last.get(name);
    }
    return null;
}

fn resolveCall(a: Allocator, g: *const Graph, c: CallInfo) !?u32 {
    assert(c.caller < g.fns.items.len);
    const caller = g.fns.items[c.caller];
    const fi = &g.files.items[caller.file];
    assert(fi.rel.len > 0);
    if (c.recv_name == null) {
        var i = c.scope_chain.len;
        while (i > 0) {
            i -= 1;
            if (try lookupScopeFn(a, fi, c.scope_chain[i], c.callee_name)) |id| return id;
        }
        return resolveInFile(a, g, caller.file, null, c.callee_name);
    }
    const rname = c.recv_name.?;
    if (c.recv_sub) |sub| {
        const imp = fi.imports.get(rname) orelse return null;
        if (imp.member != null) return null;
        return resolveInFile(a, g, imp.file, sub, c.callee_name);
    }
    const is_self = std.mem.eql(u8, rname, "Self") or
        (caller.self_name != null and std.mem.eql(u8, rname, caller.self_name.?));
    if (is_self) {
        if (try lookupScopeFn(a, fi, caller.scope, c.callee_name)) |id| return id;
        if (caller.self_type) |tr| {
            return resolveInFile(a, g, tr.file, tr.scope_name, c.callee_name);
        }
        if (caller.self_anytype) return resolveUniqueInParent(g, fi, c.callee_name);
        return null;
    }
    if (fi.containers.get(rname)) |sc| return lookupScopeFn(a, fi, sc, c.callee_name);
    if (fi.imports.get(rname)) |imp| {
        return resolveInFile(a, g, imp.file, imp.member, c.callee_name);
    }
    if (fi.aliases.get(rname)) |al| {
        const imp = fi.imports.get(al.target_alias) orelse return null;
        if (imp.member != null) return null;
        return resolveInFile(a, g, imp.file, al.member, c.callee_name);
    }
    return null;
}

fn findXfileCycle(
    a: Allocator,
    g: *const Graph,
    start: u32,
    visited: []u32,
    parent: []u32,
    queue: *std.ArrayList(u32),
) !?[]u32 {
    assert(start < g.fns.items.len);
    assert(visited.len == g.fns.items.len);
    assert(parent.len == visited.len);
    queue.clearRetainingCapacity();
    const stamp = start + 1;
    const start_file = g.fns.items[start].file;
    var found_end: ?u32 = null;
    for (g.edges[start].items) |callee| {
        if (callee == start or visited[callee] == stamp) continue;
        visited[callee] = stamp;
        parent[callee] = start;
        try queue.append(a, callee);
    }
    var head: usize = 0;
    search: while (head < queue.items.len) : (head += 1) {
        const cur = queue.items[head];
        for (g.edges[cur].items) |callee| {
            if (callee == start) {
                found_end = cur;
                break :search;
            }
            if (visited[callee] == stamp) continue;
            visited[callee] = stamp;
            parent[callee] = cur;
            try queue.append(a, callee);
        }
    }
    const end = found_end orelse return null;
    var path: std.ArrayList(u32) = .empty;
    var cur = end;
    var multi_file = false;
    while (cur != start) {
        if (g.fns.items[cur].file != start_file) multi_file = true;
        try path.append(a, cur);
        cur = parent[cur];
    }
    if (!multi_file) return null;
    try path.append(a, start);
    std.mem.reverse(u32, path.items);
    return path.items;
}

fn collectFiles(job: *Job, root: []const u8) ![]const []const u8 {
    assert(root.len > 0);
    assert(std.fs.path.isAbsolute(root));
    const a = job.alloc();
    var out: std.ArrayList([]const u8) = .empty;
    for (scan_roots) |sub| {
        const abs = try std.fs.path.join(a, &.{ root, sub });
        const listed = try proc.listTree(job, abs, &.{".zig"}, &skip_dirs);
        for (listed) |p| {
            assert(p.len > root.len + 1);
            const rel = p[root.len + 1 ..];
            try out.append(a, rel);
        }
    }
    return out.items;
}

fn analyzeGraph(job: *Job, root: []const u8, rels: []const []const u8) !Graph {
    assert(std.fs.path.isAbsolute(root));
    const a = job.alloc();
    var g: Graph = .{};
    const sources = try a.alloc([:0]const u8, rels.len);
    const trees = try a.alloc(Ast, rels.len);
    for (rels, 0..) |rel, idx| {
        const fi_id: u32 = @intCast(idx);
        try g.files.append(a, .{ .rel = rel });
        try g.file_by_rel.put(a, rel, fi_id);
        const abs = try std.fs.path.join(a, &.{ root, rel });
        const raw = try proc.readFile(job, abs);
        const src = try a.dupeSentinel(u8, raw, 0);
        sources[idx] = src;
        trees[idx] = try Ast.parse(a, src, .{});
    }
    assert(g.files.items.len == rels.len);
    for (trees, 0..) |tree, idx| {
        if (tree.errors.len == 0) try extractFilePass1(a, &g, @intCast(idx), tree);
    }
    for (trees, 0..) |tree, idx| {
        if (tree.errors.len == 0) try extractFilePass2(a, &g, @intCast(idx), tree, sources[idx]);
    }
    g.edges = try a.alloc(std.ArrayList(u32), g.fns.items.len);
    for (g.edges) |*list| list.* = .empty;
    for (g.calls.items) |c| {
        const target = try resolveCall(a, &g, c) orelse continue;
        try g.edges[c.caller].append(a, target);
    }
    return g;
}

/// Check `root` for cross-file call cycles spanning `src/` and `tools/`.
pub fn run(job: *Job, work_root: []const u8) !bool {
    assert(work_root.len > 0);
    assert(std.fs.path.isAbsolute(work_root));
    const a = job.alloc();
    const rels = try collectFiles(job, work_root);
    const g = try analyzeGraph(job, work_root, rels);
    const n = g.fns.items.len;
    const visited = try a.alloc(u32, n);
    const parent = try a.alloc(u32, n);
    @memset(visited, 0);
    var queue: std.ArrayList(u32) = .empty;
    var reported = try a.alloc(bool, n);
    @memset(reported, false);
    var cycles: usize = 0;
    for (0..n) |i| {
        const start: u32 = @intCast(i);
        if (reported[start]) continue;
        const cyc = try findXfileCycle(a, &g, start, visited, parent, &queue) orelse continue;
        cycles += 1;
        for (cyc) |fid| reported[fid] = true;
        if (cycles <= max_report_cycles) {
            for (cyc, 0..) |fid, k| {
                const fn_i = g.fns.items[fid];
                const rel = g.files.items[fn_i.file].rel;
                if (k > 0) try job.say(" -> ", .{});
                try job.say("{s}:{d} {s}", .{ rel, fn_i.line, fn_i.name });
            }
            const first = g.fns.items[cyc[0]];
            const first_rel = g.files.items[first.file].rel;
            try job.say(" -> {s}:{d} {s}\n", .{ first_rel, first.line, first.name });
        }
    }
    if (cycles > 0) {
        try job.say("xfile_recursion: {d} cross-file cycle(s) across {d} files / {d} fns", .{
            cycles, g.files.items.len, n,
        });
        return false;
    }
    try job.say("0 cross-file cycle(s) across {d} files / {d} fns", .{ g.files.items.len, n });
    return true;
}

/// Canary proving direct cross-file, `self: anytype` parent/child, and acyclic calls behave.
pub fn canary(job: *Job) !bool {
    assert(job.ctx.root.len > 0);
    const tmp = try proc.makeTemp(job, "xfile-rec-canary-");
    defer proc.removeTree(job, tmp);
    try proc.makePath(job, try std.fs.path.join(job.alloc(), &.{ tmp, "src" }));
    const a_src = "const b = @import(\"b.zig\");\npub fn fa() void { b.fb(); }\n";
    const b_src = "const a = @import(\"a.zig\");\npub fn fb() void { a.fa(); }\n";
    try proc.writeFile(job, try std.fs.path.join(job.alloc(), &.{ tmp, "src", "a.zig" }), a_src);
    try proc.writeFile(job, try std.fs.path.join(job.alloc(), &.{ tmp, "src", "b.zig" }), b_src);
    if (try run(job, tmp)) return job.fail("xfile_recursion missed direct a<->b cycle", .{});
    job.out.clearRetainingCapacity();

    const tmp2 = try proc.makeTemp(job, "xfile-rec-any-");
    defer proc.removeTree(job, tmp2);
    try proc.makePath(job, try std.fs.path.join(job.alloc(), &.{ tmp2, "src" }));
    const p_src =
        \\const sub = @import("parent_sub.zig");
        \\const S = struct { pub fn tick(self: *S) void { sub.step(self); } };
        \\
    ;
    const s_src = "pub fn step(self: anytype) void { self.tick(); }\n";
    const p_path = try std.fs.path.join(job.alloc(), &.{ tmp2, "src", "parent.zig" });
    const s_path = try std.fs.path.join(job.alloc(), &.{ tmp2, "src", "parent_sub.zig" });
    try proc.writeFile(job, p_path, p_src);
    try proc.writeFile(job, s_path, s_src);
    if (try run(job, tmp2)) {
        return job.fail("xfile_recursion missed parent<->sub anytype cycle", .{});
    }
    job.out.clearRetainingCapacity();

    const tmp3 = try proc.makeTemp(job, "xfile-rec-ok-");
    defer proc.removeTree(job, tmp3);
    try proc.makePath(job, try std.fs.path.join(job.alloc(), &.{ tmp3, "src" }));
    const ok_a = "const b = @import(\"b.zig\");\npub fn fa() void { b.fb(); }\n";
    const ok_b = "pub fn fb() void {}\n";
    try proc.writeFile(job, try std.fs.path.join(job.alloc(), &.{ tmp3, "src", "a.zig" }), ok_a);
    try proc.writeFile(job, try std.fs.path.join(job.alloc(), &.{ tmp3, "src", "b.zig" }), ok_b);
    if (!try run(job, tmp3)) return job.fail("xfile_recursion false-positived acyclic pair", .{});
    job.out.clearRetainingCapacity();

    const tmp4 = try proc.makeTemp(job, "xfile-rec-alias-");
    defer proc.removeTree(job, tmp4);
    try proc.makePath(job, try std.fs.path.join(job.alloc(), &.{ tmp4, "src" }));
    const al_a =
        \\const b = @import("b.zig");
        \\const S = b.S;
        \\pub fn f(self: *S) void { self.bar(); }
        \\
    ;
    const al_b =
        \\const a = @import("a.zig");
        \\pub const S = struct { pub fn bar(self: *S) void { a.f(self); } };
        \\
    ;
    try proc.writeFile(job, try std.fs.path.join(job.alloc(), &.{ tmp4, "src", "a.zig" }), al_a);
    try proc.writeFile(job, try std.fs.path.join(job.alloc(), &.{ tmp4, "src", "b.zig" }), al_b);
    if (try run(job, tmp4)) return job.fail("xfile_recursion missed alias-mediated cycle", .{});
    job.out.clearRetainingCapacity();
    try job.say("caught direct + anytype + alias cycles and passed acyclic pair", .{});
    return true;
}

test "lineOf counts 1-based line numbers" {
    try std.testing.expectEqual(@as(u32, 1), lineOf("abc", 0));
    try std.testing.expectEqual(@as(u32, 2), lineOf("a\nb\nc", 2));
    try std.testing.expectEqual(@as(u32, 3), lineOf("a\nb\nc", 4));
}
