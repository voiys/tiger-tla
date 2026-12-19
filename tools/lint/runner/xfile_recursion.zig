//! Pure-Zig iterative cross-file recursion detector (`--mode xfile-recursion`).
//!
//! Complements single-file `tiger_no_recursion.zig` by resolving `@import("*.zig")` bindings,
//! re-export aliases (`pub const f = other.f;`), explicit receiver types (`*mod.T` / `mod.T`),
//! and `self: anytype` callbacks from split siblings (`<prefix>_*.zig`) back to `<prefix>.zig`.
//!
//! Strictly iterative (zero recursion inside this checker) and under-approximating: every
//! reported cycle is a concrete call chain spanning at least two distinct files. Cycles come
//! from iterative Tarjan SCCs (`xfile_scc.zig`), so shorter same-file cycles cannot mask one.

const std = @import("std");
const assert = std.debug.assert;
const proc = @import("proc.zig");
const xfile_ast = @import("xfile_ast.zig");
const xfile_scc = @import("xfile_scc.zig");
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

/// Pass-1 work item: `scope` names the enclosing container (`null` at file level).
const DeclFrame = struct { node: Ast.Node.Index, scope: ?[]const u8 };

const Hop = struct { file: u32, scope: ?[]const u8, name: []const u8 };

/// Map key for a binding declared inside container `scope` (plain `name` at file level).
fn bindKey(a: Allocator, scope: ?[]const u8, name: []const u8) ![]const u8 {
    assert(name.len > 0);
    assert(std.mem.indexOfScalar(u8, name, 0) == null);
    const sn = scope orelse return name;
    assert(sn.len > 0);
    return std.fmt.allocPrint(a, "{s}\x00{s}", .{ sn, name });
}

/// Binding declared exactly in `scope` (no fallback): member-style lookups.
fn getScoped(
    V: type,
    a: Allocator,
    map: std.StringHashMapUnmanaged(V),
    scope: ?[]const u8,
    name: []const u8,
) !?V {
    assert(name.len > 0);
    assert(std.mem.indexOfScalar(u8, name, 0) == null);
    return map.get(try bindKey(a, scope, name));
}

/// Binding visible from `scope`: the container's own declaration, else the file level one.
fn getLexical(
    V: type,
    a: Allocator,
    map: std.StringHashMapUnmanaged(V),
    scope: ?[]const u8,
    name: []const u8,
) !?V {
    assert(name.len > 0);
    assert(std.mem.indexOfScalar(u8, name, 0) == null);
    if (scope != null) {
        if (try getScoped(V, a, map, scope, name)) |v| return v;
    }
    return getScoped(V, a, map, null, name);
}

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

fn parseSelfType(
    a: Allocator,
    fi: *const FileInfo,
    file_id: u32,
    scope: ?[]const u8,
    tree: Ast,
    type_expr: Ast.Node.Index,
) !?TypeRef {
    assert(fi.rel.len > 0);
    assert(type_expr != .root);
    const clean = unwrapTypeText(tree, type_expr);
    if (std.mem.indexOfScalar(u8, clean, '.')) |dot| {
        const rest = clean[dot + 1 ..];
        if (std.mem.indexOfScalar(u8, rest, '.') != null) return null;
        const imp = try getLexical(ImportInfo, a, fi.imports, scope, clean[0..dot]);
        if (imp == null or imp.?.member != null) return null;
        return .{ .file = imp.?.file, .scope_name = rest };
    }
    if (try getLexical(ImportInfo, a, fi.imports, scope, clean)) |imp| {
        return .{ .file = imp.file, .scope_name = imp.member };
    }
    if (fi.containers.contains(clean)) return .{ .file = file_id, .scope_name = clean };
    const al = (try getLexical(AliasInfo, a, fi.aliases, scope, clean)) orelse return null;
    const imp = (try getLexical(ImportInfo, a, fi.imports, scope, al.target_alias)) orelse
        return null;
    if (imp.member != null) return null;
    return .{ .file = imp.file, .scope_name = al.member };
}

fn recordVarDecl(
    a: Allocator,
    g: *Graph,
    file_id: u32,
    tree: Ast,
    n: Ast.Node.Index,
    scope: ?[]const u8,
) !void {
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
    const key = try bindKey(a, scope, name);
    if (isImportTag(tag)) {
        const rel = try importLit(a, tree, fi.rel, init_n) orelse return;
        const target = g.file_by_rel.get(rel) orelse return;
        try fi.imports.put(a, key, .{ .file = target, .member = null });
        return;
    }
    if (tag != .field_access) return;
    const lhs, const mem_tok = tree.nodeData(init_n).node_and_token;
    const member = tree.tokenSlice(mem_tok);
    if (isImportTag(tree.nodeTag(lhs))) {
        const rel = try importLit(a, tree, fi.rel, lhs) orelse return;
        const target = g.file_by_rel.get(rel) orelse return;
        try fi.imports.put(a, key, .{ .file = target, .member = member });
    } else if (tree.nodeTag(lhs) == .identifier) {
        const alias_name = tree.tokenSlice(tree.nodeMainToken(lhs));
        try fi.aliases.put(a, key, .{ .target_alias = alias_name, .member = member });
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
    const scope_name = fi.container_names.get(scope);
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
            self_type = try parseSelfType(a, fi, file_id, scope_name, tree, first.type_expr.?);
        }
    }
    const id: u32 = @intCast(g.fns.items.len);
    assert(id == g.fns.items.len);
    try g.fns.append(a, .{
        .file = file_id,
        .scope = scope,
        .scope_name = scope_name,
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

/// Name and init node when `n` is `const Name = struct/enum/union { ... }`.
fn containerBinding(
    tree: Ast,
    n: Ast.Node.Index,
) ?struct { init: Ast.Node.Index, name: []const u8 } {
    assert(n != .root);
    assert(@backingInt(n) < tree.nodes.len);
    const vd = tree.fullVarDecl(n) orelse return null;
    const init_n = vd.ast.init_node.unwrap() orelse return null;
    if (!isContainer(tree.nodeTag(init_n))) return null;
    return .{ .init = init_n, .name = tree.tokenSlice(vd.ast.mut_token + 1) };
}

fn extractFilePass1(a: Allocator, g: *Graph, file_id: u32, tree: Ast) !void {
    assert(file_id < g.files.items.len);
    assert(tree.nodes.len > 0);
    var stack: std.ArrayList(DeclFrame) = .empty;
    var kids: std.ArrayList(Ast.Node.Index) = .empty;
    try stack.append(a, .{ .node = .root, .scope = null });
    while (stack.pop()) |fr| {
        const tag = tree.nodeTag(fr.node);
        if (tag == .test_decl or tag == .fn_decl) continue;
        var cont: @TypeOf(containerBinding(tree, fr.node)) = null;
        switch (tag) {
            .global_var_decl, .local_var_decl, .simple_var_decl, .aligned_var_decl => {
                try recordVarDecl(a, g, file_id, tree, fr.node, fr.scope);
                cont = containerBinding(tree, fr.node);
            },
            else => {},
        }
        kids.clearRetainingCapacity();
        try pushChildren(a, tree, fr.node, &kids);
        for (kids.items) |k| {
            var sc = fr.scope;
            if (cont) |c| {
                if (c.init == k) sc = c.name;
            }
            try stack.append(a, .{ .node = k, .scope = sc });
        }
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

fn aliasHop(a: Allocator, g: *const Graph, file_id: u32, scope: ?[]const u8, al: AliasInfo) !?Hop {
    assert(file_id < g.files.items.len);
    assert(al.member.len > 0);
    const fi = &g.files.items[file_id];
    if (try getLexical(ImportInfo, a, fi.imports, scope, al.target_alias)) |imp| {
        return .{ .file = imp.file, .scope = imp.member, .name = al.member };
    }
    const inner = (try getLexical(AliasInfo, a, fi.aliases, scope, al.target_alias)) orelse
        return null;
    const imp = (try getLexical(ImportInfo, a, fi.imports, scope, inner.target_alias)) orelse
        return null;
    if (imp.member != null) return null;
    return .{ .file = imp.file, .scope = inner.member, .name = al.member };
}

fn nextHop(
    a: Allocator,
    g: *const Graph,
    file_id: u32,
    scope: ?[]const u8,
    name: []const u8,
) !?Hop {
    assert(file_id < g.files.items.len);
    assert(name.len > 0);
    const fi = &g.files.items[file_id];
    if (try getScoped(AliasInfo, a, fi.aliases, scope, name)) |al| {
        return aliasHop(a, g, file_id, scope, al);
    }
    const imp = (try getScoped(ImportInfo, a, fi.imports, scope, name)) orelse return null;
    const member = imp.member orelse return null;
    return .{ .file = imp.file, .scope = null, .name = member };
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
        var scope_node: Ast.Node.Index = .root;
        if (scope_name) |sn| scope_node = fi.containers.get(sn) orelse return null;
        if (try lookupScopeFn(a, fi, scope_node, name)) |id| return id;
        const hop = (try nextHop(a, g, file_id, scope_name, name)) orelse return null;
        file_id = hop.file;
        scope_name = hop.scope;
        name = hop.name;
    }
    return null;
}

/// Count `scope\x00name` bindings in `map`; `found` receives the scope of the last match.
fn scopedMatches(
    V: type,
    map: std.StringHashMapUnmanaged(V),
    name: []const u8,
    found: *?[]const u8,
) u32 {
    assert(name.len > 0);
    assert(std.mem.indexOfScalar(u8, name, 0) == null);
    var count: u32 = 0;
    var it = map.keyIterator();
    while (it.next()) |key| {
        const sep = std.mem.indexOfScalar(u8, key.*, 0) orelse continue;
        if (!std.mem.eql(u8, key.*[sep + 1 ..], name)) continue;
        found.* = key.*[0..sep];
        count += 1;
    }
    assert(count <= map.count());
    return count;
}

/// A parent file without a fn called `name` may still re-export it at file level or from
/// exactly one container (`pub const name = sub.name;`).
fn parentReexport(a: Allocator, g: *const Graph, pid: u32, name: []const u8) !?u32 {
    assert(pid < g.files.items.len);
    assert(name.len > 0);
    if (try resolveInFile(a, g, pid, null, name)) |id| return id;
    const pfi = &g.files.items[pid];
    var scope: ?[]const u8 = null;
    var matches = scopedMatches(AliasInfo, pfi.aliases, name, &scope);
    matches += scopedMatches(ImportInfo, pfi.imports, name, &scope);
    if (matches != 1) return null;
    return resolveInFile(a, g, pid, scope, name);
}

fn resolveUniqueInParent(
    a: Allocator,
    g: *const Graph,
    fi: *const FileInfo,
    name: []const u8,
) !?u32 {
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
        const count = pfi.fn_by_name_count.get(name) orelse 0;
        if (count == 1) return pfi.fn_by_name_last.get(name);
        if (count == 0) {
            if (try parentReexport(a, g, pid, name)) |id| return id;
        }
    }
    return null;
}

fn resolveSelfCall(a: Allocator, g: *const Graph, caller: FnInfo, name: []const u8) !?u32 {
    assert(caller.file < g.files.items.len);
    assert(name.len > 0);
    const fi = &g.files.items[caller.file];
    if (try lookupScopeFn(a, fi, caller.scope, name)) |id| return id;
    if (caller.self_type) |tr| return resolveInFile(a, g, tr.file, tr.scope_name, name);
    if (caller.scope_name != null) {
        if (try resolveInFile(a, g, caller.file, caller.scope_name, name)) |id| return id;
    }
    if (caller.self_anytype) return resolveUniqueInParent(a, g, fi, name);
    return null;
}

fn resolveReceiverCall(a: Allocator, g: *const Graph, caller: FnInfo, c: CallInfo) !?u32 {
    assert(c.recv_name != null);
    assert(caller.file < g.files.items.len);
    const fi = &g.files.items[caller.file];
    const rname = c.recv_name.?;
    const scope = caller.scope_name;
    if (c.recv_sub) |sub| {
        const imp = (try getLexical(ImportInfo, a, fi.imports, scope, rname)) orelse return null;
        if (imp.member != null) return null;
        return resolveInFile(a, g, imp.file, sub, c.callee_name);
    }
    const is_self = std.mem.eql(u8, rname, "Self") or
        (caller.self_name != null and std.mem.eql(u8, rname, caller.self_name.?));
    if (is_self) return resolveSelfCall(a, g, caller, c.callee_name);
    if (fi.containers.contains(rname)) {
        return resolveInFile(a, g, caller.file, rname, c.callee_name);
    }
    if (try getLexical(ImportInfo, a, fi.imports, scope, rname)) |imp| {
        return resolveInFile(a, g, imp.file, imp.member, c.callee_name);
    }
    const al = (try getLexical(AliasInfo, a, fi.aliases, scope, rname)) orelse return null;
    const imp = (try getLexical(ImportInfo, a, fi.imports, scope, al.target_alias)) orelse
        return null;
    if (imp.member != null) return null;
    return resolveInFile(a, g, imp.file, al.member, c.callee_name);
}

fn resolveCall(a: Allocator, g: *const Graph, c: CallInfo) !?u32 {
    assert(c.caller < g.fns.items.len);
    const caller = g.fns.items[c.caller];
    const fi = &g.files.items[caller.file];
    assert(fi.rel.len > 0);
    if (c.recv_name != null) return resolveReceiverCall(a, g, caller, c);
    var i = c.scope_chain.len;
    while (i > 0) {
        i -= 1;
        if (try lookupScopeFn(a, fi, c.scope_chain[i], c.callee_name)) |id| return id;
    }
    return resolveInFile(a, g, caller.file, null, c.callee_name);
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

fn reportCycles(job: *Job, g: *const Graph, cycles: []const []const u32) !void {
    assert(cycles.len > 0);
    assert(cycles[0].len >= 2);
    for (cycles[0..@min(cycles.len, max_report_cycles)]) |cyc| {
        for (cyc, 0..) |fid, k| {
            const fn_i = g.fns.items[fid];
            if (k > 0) try job.say(" -> ", .{});
            try job.say("{s}:{d} {s}", .{ g.files.items[fn_i.file].rel, fn_i.line, fn_i.name });
        }
        const first = g.fns.items[cyc[0]];
        const first_rel = g.files.items[first.file].rel;
        try job.say(" -> {s}:{d} {s}\n", .{ first_rel, first.line, first.name });
    }
}

/// Check `root` for cross-file call cycles spanning `src/` and `tools/`.
pub fn run(job: *Job, work_root: []const u8) !bool {
    assert(work_root.len > 0);
    assert(std.fs.path.isAbsolute(work_root));
    const a = job.alloc();
    const rels = try collectFiles(job, work_root);
    const g = try analyzeGraph(job, work_root, rels);
    const n = g.fns.items.len;
    const file_of = try a.alloc(u32, n);
    for (g.fns.items, file_of) |f, *slot| slot.* = f.file;
    const cycles = try xfile_scc.crossFileCycles(a, g.edges, file_of);
    if (cycles.len > 0) {
        try reportCycles(job, &g, cycles);
        try job.say("xfile_recursion: {d} cross-file cycle(s) across {d} files / {d} fns", .{
            cycles.len, g.files.items.len, n,
        });
        return false;
    }
    try job.say("0 cross-file cycle(s) across {d} files / {d} fns", .{ g.files.items.len, n });
    return true;
}

/// Write `files` under `<tmp>/src` and require `run` to report clean iff `want_clean`.
fn canaryCase(
    job: *Job,
    files: []const xfile_scc.Fixture,
    want_clean: bool,
    what: []const u8,
) !void {
    assert(files.len >= 2);
    assert(what.len > 0);
    const tmp = try proc.makeTemp(job, "xfile-rec-canary-");
    defer proc.removeTree(job, tmp);
    const a = job.alloc();
    try proc.makePath(job, try std.fs.path.join(a, &.{ tmp, "src" }));
    for (files) |f| {
        try proc.writeFile(job, try std.fs.path.join(a, &.{ tmp, "src", f.name }), f.src);
    }
    const clean = try run(job, tmp);
    job.out.clearRetainingCapacity();
    if (clean != want_clean) return job.fail("xfile_recursion {s}", .{what});
}

/// Canary proving direct, anytype, alias, re-export and masked cycles are caught while an
/// acyclic pair stays clean.
pub fn canary(job: *Job) !bool {
    assert(job.ctx.root.len > 0);
    assert(xfile_scc.canary_masked.len == 2);
    try canaryCase(job, &xfile_scc.canary_direct, false, "missed direct a<->b cycle");
    try canaryCase(job, &xfile_scc.canary_anytype, false, "missed parent<->sub anytype cycle");
    try canaryCase(job, &xfile_scc.canary_acyclic, true, "false-positived acyclic pair");
    try canaryCase(job, &xfile_scc.canary_alias, false, "missed alias-mediated cycle");
    try canaryCase(job, &xfile_scc.canary_reexport, false, "missed container re-export cycle");
    try canaryCase(job, &xfile_scc.canary_parent_reexport, false, "missed parent re-export cycle");
    try canaryCase(job, &xfile_scc.canary_masked, false, "missed cycle masked by same-file cycles");
    try job.say("caught direct + anytype + alias + re-export + masked cycles", .{});
    return true;
}

test "lineOf counts 1-based line numbers" {
    try std.testing.expectEqual(@as(u32, 1), lineOf("abc", 0));
    try std.testing.expectEqual(@as(u32, 2), lineOf("a\nb\nc", 2));
    try std.testing.expectEqual(@as(u32, 3), lineOf("a\nb\nc", 4));
}
