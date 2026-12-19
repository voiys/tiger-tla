//! Native Zig AST Type-3 structural function-clone detector.
//!
//! Parses Zig source files with `std.zig.Ast`, extracts every non-test
//! function body, hashes normalized subtrees (preserving AST tags, operators,
//! and builtin names while anonymizing local names/literals and ignoring
//! `assert(...)` calls), and finds near-miss / reordered function pairs via
//! inverted-index candidate generation + exact multiset Jaccard similarity.

pub const Config = struct {
    min_sim: f64 = 0.68,
    min_nodes: u32 = 30,
    min_lines: u32 = 10,
    min_unique: u32 = 14,
    top_pairs: usize = 25,
    top_clusters: usize = 15,
    json: bool = false,
};

pub const FnRecord = struct {
    path: []const u8,
    name: []const u8,
    start_line: u32,
    end_line: u32,
    node_count: u32,
    unique_hashes: u32,
    hashes: []u64,

    pub fn lineCount(self: FnRecord) u32 {
        assert(self.end_line >= self.start_line);
        return self.end_line - self.start_line + 1;
    }
};

pub const ClonePair = struct {
    a: u32,
    b: u32,
    sim: f64,
    shared_unique: u32,
    roi: f64,
};

pub const Cluster = struct {
    members: []u32,
    avg_lines: f64,
    min_sim: f64,
    score: f64,
};

const FlatNode = struct {
    node: Ast.Node.Index,
    child_start: u32,
    child_count: u32,
};

const max_posting_df: usize = 256;
const max_file_bytes: usize = 8 * 1024 * 1024;
const min_subtree_nodes: u32 = 4;

pub fn main(init: std.process.Init.Minimal) !void {
    var io_threaded: std.Io.Threaded = .init_single_threaded;
    const io = io_threaded.io();
    var arena_state: std.heap.ArenaAllocator = .init(std.heap.smp_allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var cfg: Config = .{};
    var roots: std.ArrayList([]const u8) = .empty;
    try parseArgs(init, arena, &cfg, &roots);
    if (roots.items.len == 0) try roots.append(arena, "src");

    var files: std.ArrayList([]const u8) = .empty;
    try collectZigFiles(io, arena, roots.items, &files);
    std.mem.sort([]const u8, files.items, {}, sliceLessThan);

    var funcs: std.ArrayList(FnRecord) = .empty;
    for (files.items) |path| {
        try analyzeFile(io, arena, path, cfg, &funcs);
    }

    const pairs = try findClonePairs(arena, funcs.items, cfg);
    const clusters = try buildClusters(arena, funcs.items, pairs);

    var out_buf: [8192]u8 = undefined;
    var out = std.Io.File.stdout().writer(io, &out_buf);
    if (cfg.json) {
        try writeJson(&out.interface, files.items.len, funcs.items, pairs, clusters, cfg);
    } else {
        try writeText(&out.interface, files.items.len, funcs.items, pairs, clusters, cfg);
    }
    try out.interface.flush();
}

fn parseArgs(
    init: std.process.Init.Minimal,
    arena: std.mem.Allocator,
    cfg: *Config,
    roots: *std.ArrayList([]const u8),
) !void {
    assert(cfg.min_sim > 0.0);
    assert(cfg.min_sim <= 1.0);
    assert(cfg.min_nodes > 0);
    var args = std.process.Args.Iterator.init(init.args);
    _ = args.next();
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--json")) {
            cfg.json = true;
        } else if (std.mem.eql(u8, arg, "--min-sim")) {
            const val = args.next() orelse return error.InvalidArgument;
            cfg.min_sim = try std.fmt.parseFloat(f64, val);
            if (cfg.min_sim <= 0.0 or cfg.min_sim > 1.0) return error.InvalidArgument;
        } else if (std.mem.eql(u8, arg, "--min-nodes")) {
            const val = args.next() orelse return error.InvalidArgument;
            cfg.min_nodes = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "--min-lines")) {
            const val = args.next() orelse return error.InvalidArgument;
            cfg.min_lines = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "--min-unique")) {
            const val = args.next() orelse return error.InvalidArgument;
            cfg.min_unique = try std.fmt.parseInt(u32, val, 10);
        } else if (std.mem.eql(u8, arg, "--top")) {
            const val = args.next() orelse return error.InvalidArgument;
            cfg.top_pairs = try std.fmt.parseInt(usize, val, 10);
        } else if (std.mem.startsWith(u8, arg, "-")) {
            return error.InvalidArgument;
        } else {
            try roots.append(arena, try arena.dupe(u8, arg));
        }
    }
}

fn collectZigFiles(
    io: std.Io,
    arena: std.mem.Allocator,
    roots: []const []const u8,
    out: *std.ArrayList([]const u8),
) !void {
    assert(roots.len > 0);
    var queue: std.ArrayList([]const u8) = .empty;
    for (roots) |r| {
        if (std.mem.endsWith(u8, r, ".zig")) {
            try out.append(arena, r);
        } else {
            try queue.append(arena, r);
        }
    }
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const dir_path = queue.items[head];
        var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{
            .iterate = true,
        }) catch |err| switch (err) {
            error.FileNotFound, error.NotDir, error.AccessDenied => continue,
            else => return err,
        };
        defer dir.close(io);
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if (shouldSkipEntry(entry.name)) continue;
            const joined = try std.fmt.allocPrint(arena, "{s}/{s}", .{ dir_path, entry.name });
            if (entry.kind == .directory) {
                try queue.append(arena, joined);
            } else if (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".zig")) {
                try out.append(arena, joined);
            }
        }
    }
    assert(head == queue.items.len);
}

fn shouldSkipEntry(name: []const u8) bool {
    assert(name.len > 0);
    if (name[0] == '.') return true;
    return std.mem.eql(u8, name, "zig-out") or
        std.mem.eql(u8, name, "zig-pkg") or
        std.mem.eql(u8, name, "node_modules");
}

fn analyzeFile(
    io: std.Io,
    arena: std.mem.Allocator,
    path: []const u8,
    cfg: Config,
    out: *std.ArrayList(FnRecord),
) !void {
    assert(path.len > 0);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, arena, .limited(max_file_bytes));
    const source = try arena.dupeSentinel(u8, raw, 0);
    try extractFunctions(arena, path, source, cfg, out);
    assert(source[source.len] == 0);
}

pub fn extractFunctions(
    arena: std.mem.Allocator,
    path: []const u8,
    source: [:0]const u8,
    cfg: Config,
    out: *std.ArrayList(FnRecord),
) !void {
    assert(path.len > 0);
    var tree = try Ast.parse(arena, source, .{});
    defer tree.deinit(arena);
    if (tree.errors.len > 0) return;

    const newlines = try buildNewlineIndex(arena, source);
    var stack: std.ArrayList(Ast.Node.Index) = .empty;
    try stack.append(arena, .root);
    var fn_buf: [1]Ast.Node.Index = undefined;

    while (stack.pop()) |node| {
        const tag = tree.nodeTag(node);
        if (tag == .test_decl) continue;
        if (tag == .fn_decl) {
            if (zlinter.ast.fnDecl(tree, node, &fn_buf)) |decl| {
                try maybeRecordFn(arena, tree, newlines, path, decl, cfg, out);
            }
        }
        var kids = zlinter.ast.ChildIterator.init(tree, node);
        while (kids.next(tree)) |child| {
            try stack.append(arena, child);
        }
    }
    assert(stack.items.len == 0);
}

fn maybeRecordFn(
    arena: std.mem.Allocator,
    tree: Ast,
    newlines: []const u32,
    path: []const u8,
    decl: zlinter.ast.FnDecl,
    cfg: Config,
    out: *std.ArrayList(FnRecord),
) !void {
    const name_tok = decl.proto.name_token orelse return;
    const start_off = tree.tokenStart(decl.proto.firstToken());
    const end_off = tree.tokenStart(tree.lastToken(decl.block));
    assert(end_off >= start_off);
    const start_line = offsetToLine(newlines, start_off);
    const end_line = offsetToLine(newlines, end_off);
    if (end_line - start_line + 1 < cfg.min_lines) return;

    const bag = try hashFunctionBody(arena, tree, decl.block);
    if (bag.node_count < cfg.min_nodes) return;
    if (bag.unique_hashes < cfg.min_unique) return;
    if (bag.hashes.len == 0) return;

    try out.append(arena, .{
        .path = path,
        .name = try arena.dupe(u8, tree.tokenSlice(name_tok)),
        .start_line = start_line,
        .end_line = end_line,
        .node_count = bag.node_count,
        .unique_hashes = bag.unique_hashes,
        .hashes = bag.hashes,
    });
    assert(out.items[out.items.len - 1].hashes.len > 0);
}

const SubtreeBag = struct {
    node_count: u32,
    unique_hashes: u32,
    hashes: []u64,
};

fn hashFunctionBody(
    arena: std.mem.Allocator,
    tree: Ast,
    body: Ast.Node.Index,
) !SubtreeBag {
    assert(body != .root);
    var nodes: std.ArrayList(FlatNode) = .empty;
    var child_idx: std.ArrayList(u32) = .empty;
    try flattenBody(arena, tree, body, &nodes, &child_idx);

    const n = nodes.items.len;
    assert(n >= 1);
    const sizes = try arena.alloc(u32, n);
    const hashes = try arena.alloc(u64, n);
    var bag: std.ArrayList(u64) = .empty;

    var i: usize = n;
    while (i > 0) {
        i -= 1;
        const f = nodes.items[i];
        const tag = tree.nodeTag(f.node);
        var sz: u32 = 1;
        var h: u64 = nodeSeed(tree, f.node, tag, f.child_count);
        const kids = child_idx.items[f.child_start .. f.child_start + f.child_count];
        for (kids) |ci| {
            sz += sizes[ci];
            h = mix64(h ^ hashes[ci]);
        }
        sizes[i] = sz;
        hashes[i] = mix64(h ^ @as(u64, sz));
        if (i != 0 and sz >= min_subtree_nodes) {
            try bag.append(arena, hashes[i]);
        }
    }

    std.mem.sort(u64, bag.items, {}, std.sort.asc(u64));
    const unique = countUniqueSorted(bag.items);
    return .{
        .node_count = @intCast(n),
        .unique_hashes = unique,
        .hashes = bag.items,
    };
}

fn flattenBody(
    arena: std.mem.Allocator,
    tree: Ast,
    body: Ast.Node.Index,
    nodes: *std.ArrayList(FlatNode),
    child_idx: *std.ArrayList(u32),
) !void {
    assert(nodes.items.len == 0);
    try nodes.append(arena, .{ .node = body, .child_start = 0, .child_count = 0 });
    var head: usize = 0;
    while (head < nodes.items.len) : (head += 1) {
        const cur = nodes.items[head].node;
        const start: u32 = @intCast(child_idx.items.len);
        var count: u32 = 0;
        var kids = zlinter.ast.ChildIterator.init(tree, cur);
        while (kids.next(tree)) |child| {
            if (shouldSkipBodyChild(tree, child)) continue;
            const idx: u32 = @intCast(nodes.items.len);
            try nodes.append(arena, .{ .node = child, .child_start = 0, .child_count = 0 });
            try child_idx.append(arena, idx);
            count += 1;
        }
        nodes.items[head].child_start = start;
        nodes.items[head].child_count = count;
    }
    assert(head == nodes.items.len);
}

fn shouldSkipBodyChild(tree: Ast, node: Ast.Node.Index) bool {
    const tag = tree.nodeTag(node);
    if (tag == .fn_decl or tag == .test_decl) return true;
    if (isContainerDecl(tag)) return true;
    return isAssertCall(tree, node);
}

fn isContainerDecl(tag: Ast.Node.Tag) bool {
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

fn isAssertCall(tree: Ast, node: Ast.Node.Index) bool {
    var buf: [1]Ast.Node.Index = undefined;
    const call = tree.fullCall(&buf, node) orelse return false;
    const fn_expr = call.ast.fn_expr;
    const tag = tree.nodeTag(fn_expr);
    if (tag == .identifier) {
        return std.mem.eql(u8, tree.tokenSlice(tree.nodeMainToken(fn_expr)), "assert");
    }
    if (tag == .field_access) {
        const member_tok = tree.nodeData(fn_expr).node_and_token[1];
        return std.mem.eql(u8, tree.tokenSlice(member_tok), "assert");
    }
    return false;
}

fn nodeSeed(tree: Ast, node: Ast.Node.Index, tag: Ast.Node.Tag, arity: u32) u64 {
    assert(@backingInt(tag) < 512);
    var h = mix64(@as(u64, @backingInt(tag)) *% 0x9e3779b97f4a7c15 ^ @as(u64, arity));
    if (zlinter.ast.isBuiltinCall(tree, node)) {
        h = hashBytes(h, tree.tokenSlice(tree.nodeMainToken(node)));
    }
    assert(h != 0 or arity == 0);
    return h;
}

fn hashBytes(seed: u64, bytes: []const u8) u64 {
    assert(bytes.len < 4096);
    var h = seed;
    for (bytes) |b| {
        h = mix64(h ^ @as(u64, b));
    }
    return h;
}

fn mix64(x_in: u64) u64 {
    var x = x_in +% 0x9e3779b97f4a7c15;
    x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
    x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
    return x ^ (x >> 31);
}

fn countUniqueSorted(sorted: []const u64) u32 {
    if (sorted.len == 0) return 0;
    var unique: u32 = 1;
    var i: usize = 1;
    while (i < sorted.len) : (i += 1) {
        if (sorted[i] != sorted[i - 1]) unique += 1;
    }
    assert(unique <= sorted.len);
    return unique;
}

pub fn findClonePairs(
    arena: std.mem.Allocator,
    funcs: []const FnRecord,
    cfg: Config,
) ![]ClonePair {
    assert(cfg.min_sim > 0.0);
    assert(cfg.min_sim <= 1.0);
    if (funcs.len < 2) return &.{};

    var postings: std.AutoHashMapUnmanaged(u64, std.ArrayList(u32)) = .empty;
    for (funcs, 0..) |f, idx| {
        try indexFunction(arena, &postings, @intCast(idx), f.hashes);
    }

    var seen_pairs: std.AutoHashMapUnmanaged(u64, void) = .empty;
    var out: std.ArrayList(ClonePair) = .empty;
    var it = postings.valueIterator();
    while (it.next()) |list| {
        if (list.items.len < 2 or list.items.len > max_posting_df) continue;
        try scoreBucket(arena, funcs, list.items, cfg, &seen_pairs, &out);
    }

    std.mem.sort(ClonePair, out.items, {}, pairRoiDesc);
    assert(out.items.len <= seen_pairs.count());
    return out.items;
}

fn indexFunction(
    arena: std.mem.Allocator,
    postings: *std.AutoHashMapUnmanaged(u64, std.ArrayList(u32)),
    fn_idx: u32,
    sorted_hashes: []const u64,
) !void {
    assert(sorted_hashes.len > 0);
    var i: usize = 0;
    while (i < sorted_hashes.len) : (i += 1) {
        const h = sorted_hashes[i];
        if (i > 0 and h == sorted_hashes[i - 1]) continue;
        const gop = try postings.getOrPut(arena, h);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        if (gop.value_ptr.items.len <= max_posting_df) {
            try gop.value_ptr.append(arena, fn_idx);
        }
    }
}

fn scoreBucket(
    arena: std.mem.Allocator,
    funcs: []const FnRecord,
    bucket: []const u32,
    cfg: Config,
    seen_pairs: *std.AutoHashMapUnmanaged(u64, void),
    out: *std.ArrayList(ClonePair),
) !void {
    assert(bucket.len >= 2);
    assert(bucket.len <= max_posting_df);
    const min_shared_uniq: u32 = @max(1, cfg.min_unique / 2);
    for (bucket, 0..) |a, ai| {
        for (bucket[ai + 1 ..]) |b| {
            const lo = @min(a, b);
            const hi = @max(a, b);
            if (!sizeCompatible(funcs[lo].hashes.len, funcs[hi].hashes.len, cfg.min_sim)) continue;
            const key = (@as(u64, lo) << 32) | @as(u64, hi);
            const gop = try seen_pairs.getOrPut(arena, key);
            if (gop.found_existing) continue;

            const m = multisetJaccard(funcs[lo].hashes, funcs[hi].hashes);
            if (m.sim < cfg.min_sim or m.shared_unique < min_shared_uniq) continue;
            const min_l = @min(funcs[lo].lineCount(), funcs[hi].lineCount());
            const min_lines: f64 = @floatFromInt(min_l);
            try out.append(arena, .{
                .a = lo,
                .b = hi,
                .sim = m.sim,
                .shared_unique = m.shared_unique,
                .roi = m.sim * min_lines,
            });
        }
    }
}

fn sizeCompatible(n: usize, m: usize, min_sim: f64) bool {
    assert(n > 0);
    assert(m > 0);
    const lo: f64 = @floatFromInt(@min(n, m));
    const hi: f64 = @floatFromInt(@max(n, m));
    return lo >= min_sim * hi;
}

const JaccardMetrics = struct {
    sim: f64,
    shared_unique: u32,
};

fn multisetJaccard(a: []const u64, b: []const u64) JaccardMetrics {
    assert(a.len > 0);
    assert(b.len > 0);
    var i: usize = 0;
    var j: usize = 0;
    var inter: usize = 0;
    var shared_unique: u32 = 0;
    var last_shared: u64 = 0;
    var have_shared = false;
    while (i < a.len and j < b.len) {
        if (a[i] == b[j]) {
            inter += 1;
            if (!have_shared or a[i] != last_shared) {
                shared_unique += 1;
                last_shared = a[i];
                have_shared = true;
            }
            i += 1;
            j += 1;
        } else if (a[i] < b[j]) {
            i += 1;
        } else {
            j += 1;
        }
    }
    const uni = a.len + b.len - inter;
    assert(uni >= inter);
    assert(uni > 0);
    return .{
        .sim = @as(f64, @floatFromInt(inter)) / @as(f64, @floatFromInt(uni)),
        .shared_unique = shared_unique,
    };
}

fn buildClusters(
    arena: std.mem.Allocator,
    funcs: []const FnRecord,
    pairs: []const ClonePair,
) ![]Cluster {
    if (pairs.len == 0) return &.{};
    assert(funcs.len >= 2);
    const parent = try arena.alloc(u32, funcs.len);
    for (parent, 0..) |*p, i| p.* = @intCast(i);
    for (pairs) |pr| ufUnion(parent, pr.a, pr.b);

    var groups: std.AutoHashMapUnmanaged(u32, std.ArrayList(u32)) = .empty;
    var min_sims: std.AutoHashMapUnmanaged(u32, f64) = .empty;
    for (pairs) |pr| {
        const root = ufFind(parent, pr.a);
        const sim_gop = try min_sims.getOrPut(arena, root);
        sim_gop.value_ptr.* = if (sim_gop.found_existing)
            @min(sim_gop.value_ptr.*, pr.sim)
        else
            pr.sim;
    }
    for (0..funcs.len) |idx| {
        const root = ufFind(parent, @intCast(idx));
        if (!min_sims.contains(root)) continue;
        const gop = try groups.getOrPut(arena, root);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try gop.value_ptr.append(arena, @intCast(idx));
    }

    var out: std.ArrayList(Cluster) = .empty;
    var it = groups.iterator();
    while (it.next()) |e| {
        const mems = e.value_ptr.items;
        if (mems.len < 2) continue;
        var sum_lines: u64 = 0;
        for (mems) |m| sum_lines += funcs[m].lineCount();
        const avg: f64 = @as(f64, @floatFromInt(sum_lines)) / @as(f64, @floatFromInt(mems.len));
        const copies: f64 = @floatFromInt(mems.len - 1);
        try out.append(arena, .{
            .members = mems,
            .avg_lines = avg,
            .min_sim = min_sims.get(e.key_ptr.*).?,
            .score = avg * copies,
        });
    }
    std.mem.sort(Cluster, out.items, {}, clusterScoreDesc);
    return out.items;
}

fn ufFind(parent: []u32, x_in: u32) u32 {
    assert(x_in < parent.len);
    var x = x_in;
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    assert(parent[x] == x);
    return x;
}

fn ufUnion(parent: []u32, a: u32, b: u32) void {
    assert(a < parent.len);
    assert(b < parent.len);
    const ra = ufFind(parent, a);
    const rb = ufFind(parent, b);
    if (ra != rb) parent[ra] = rb;
}

fn buildNewlineIndex(arena: std.mem.Allocator, source: []const u8) ![]u32 {
    var lines: std.ArrayList(u32) = .empty;
    for (source, 0..) |c, idx| {
        if (c == '\n') try lines.append(arena, @intCast(idx));
    }
    assert(lines.items.len <= source.len);
    return lines.items;
}

fn offsetToLine(newlines: []const u32, offset: u32) u32 {
    var lo: usize = 0;
    var hi: usize = newlines.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (newlines[mid] < offset) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    assert(lo <= newlines.len);
    return @intCast(lo + 1);
}

fn writeText(
    w: *std.Io.Writer,
    file_count: usize,
    funcs: []const FnRecord,
    pairs: []const ClonePair,
    clusters: []const Cluster,
    cfg: Config,
) !void {
    assert(cfg.min_sim > 0.0);
    var cross_count: usize = 0;
    for (pairs) |pr| {
        if (!std.mem.eql(u8, funcs[pr.a].path, funcs[pr.b].path)) cross_count += 1;
    }
    try w.print(
        "== ast-clones (Type-3 Zig AST, min_sim={d:.2}, min_nodes={d}, min_lines={d}) ==\n" ++
            "  files={d}  indexed_fns={d}  clone_pairs={d} (cross={d}, intra={d})  clusters={d}\n",
        .{
            cfg.min_sim,
            cfg.min_nodes,
            cfg.min_lines,
            file_count,
            funcs.len,
            pairs.len,
            cross_count,
            pairs.len - cross_count,
            clusters.len,
        },
    );

    const show_p = @min(pairs.len, cfg.top_pairs);
    try w.print("\nTop {d} Type-3 function clone pairs (ranked by sim * min_lines)\n", .{show_p});
    for (pairs[0..show_p], 1..) |pr, rank| {
        const fa = funcs[pr.a];
        const fb = funcs[pr.b];
        const kind = if (std.mem.eql(u8, fa.path, fb.path)) "intra" else "cross";
        try w.print(
            "  {d:>2}. sim={d:>3}% roi={d:>4.0} [{s}] {s}:{d}-{d} `{s}` ({d}L) <-> " ++
                "{s}:{d}-{d} `{s}` ({d}L)\n",
            .{
                rank,
                @as(u32, @intFromFloat(@round(pr.sim * 100.0))),
                pr.roi,
                kind,
                fa.path,
                fa.start_line,
                fa.end_line,
                fa.name,
                fa.lineCount(),
                fb.path,
                fb.start_line,
                fb.end_line,
                fb.name,
                fb.lineCount(),
            },
        );
    }

    try writeTextClusters(w, funcs, clusters, cfg);
}

fn writeTextClusters(
    w: *std.Io.Writer,
    funcs: []const FnRecord,
    clusters: []const Cluster,
    cfg: Config,
) !void {
    assert(cfg.min_sim > 0.0);
    const show_c = @min(clusters.len, cfg.top_clusters);
    try w.print("\nTop {d} Type-3 function clone clusters (avg_lines * (copies - 1))\n", .{show_c});
    for (clusters[0..show_c], 1..) |cl, rank| {
        try w.print(
            "  {d:>2}. score={d:>5.0} copies={d} avg={d:.1}L min_sim={d}%:",
            .{
                rank,
                cl.score,
                cl.members.len,
                cl.avg_lines,
                @as(u32, @intFromFloat(@round(cl.min_sim * 100.0))),
            },
        );
        const cap = @min(cl.members.len, 4);
        for (cl.members[0..cap], 0..) |m, mi| {
            const fm = funcs[m];
            const sep = if (mi == 0) " " else ", ";
            try w.print("{s}{s}:{d} `{s}`", .{ sep, fm.path, fm.start_line, fm.name });
        }
        if (cl.members.len > cap) try w.print(", +{d} more", .{cl.members.len - cap});
        try w.writeAll("\n");
    }
}

fn writeJson(
    w: *std.Io.Writer,
    file_count: usize,
    funcs: []const FnRecord,
    pairs: []const ClonePair,
    clusters: []const Cluster,
    cfg: Config,
) !void {
    assert(cfg.min_sim > 0.0);
    try w.print(
        "{{\"files\":{d},\"indexed_fns\":{d},\"clone_pairs\":{d},\"clusters\":{d},\"pairs\":[",
        .{ file_count, funcs.len, pairs.len, clusters.len },
    );
    const show_p = @min(pairs.len, cfg.top_pairs);
    for (pairs[0..show_p], 0..) |pr, idx| {
        const fa = funcs[pr.a];
        const fb = funcs[pr.b];
        if (idx > 0) try w.writeByte(',');
        try w.print(
            "{{\"sim\":{d:.4},\"roi\":{d:.1},\"a\":{{\"path\":\"{s}\",\"name\":\"{s}\"," ++
                "\"start\":{d},\"end\":{d}}},\"b\":{{\"path\":\"{s}\",\"name\":\"{s}\"," ++
                "\"start\":{d},\"end\":{d}}}}}",
            .{
                pr.sim,
                pr.roi,
                fa.path,
                fa.name,
                fa.start_line,
                fa.end_line,
                fb.path,
                fb.name,
                fb.start_line,
                fb.end_line,
            },
        );
    }
    try w.writeAll("]}\n");
}

fn sliceLessThan(_: void, a: []const u8, b: []const u8) bool {
    return std.mem.order(u8, a, b) == .lt;
}

fn pairRoiDesc(_: void, a: ClonePair, b: ClonePair) bool {
    if (a.roi != b.roi) return a.roi > b.roi;
    if (a.sim != b.sim) return a.sim > b.sim;
    return if (a.a != b.a) a.a < b.a else a.b < b.b;
}

fn clusterScoreDesc(_: void, a: Cluster, b: Cluster) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.members.len > b.members.len;
}

test "type-3 detects reordered and near-miss functions across files" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const src_a: [:0]const u8 =
        \\pub fn hash_a(items: []const u64, seed: u64) u64 {
        \\    var acc: u64 = seed;
        \\    var bonus: u64 = 0;
        \\    for (items, 0..) |v, idx| {
        \\        const mixed = (v ^ (@as(u64, idx) *% 17)) +% 3;
        \\        acc = (acc *% 31) ^ (mixed >> 3);
        \\        bonus +%= (mixed << 5) ^ v;
        \\        if (acc > 1000) acc ^= bonus;
        \\    }
        \\    return acc ^ bonus;
        \\}
    ;
    // Reordered init, renamed vars, different literals, extra guard line in the middle:
    const src_b: [:0]const u8 =
        \\pub fn hash_b(vals: []const u64, init_v: u64) u64 {
        \\    var extra: u64 = 0;
        \\    var total: u64 = init_v;
        \\    for (vals, 0..) |elem, pos| {
        \\        const scrambled = (elem ^ (@as(u64, pos) *% 99)) +% 7;
        \\        if (elem == 0) continue;
        \\        total = (total *% 63) ^ (scrambled >> 4);
        \\        extra +%= (scrambled << 2) ^ elem;
        \\        if (total > 2048) total ^= extra;
        \\    }
        \\    return total ^ extra;
        \\}
    ;
    const cfg: Config = .{ .min_sim = 0.72, .min_nodes = 20, .min_lines = 8, .min_unique = 10 };
    var funcs: std.ArrayList(FnRecord) = .empty;
    try extractFunctions(arena, "a.zig", src_a, cfg, &funcs);
    try extractFunctions(arena, "b.zig", src_b, cfg, &funcs);
    try std.testing.expectEqual(@as(usize, 2), funcs.items.len);

    const pairs = try findClonePairs(arena, funcs.items, cfg);
    try std.testing.expectEqual(@as(usize, 1), pairs.len);
    try std.testing.expect(pairs[0].sim >= 0.72);
}

test "ignores test blocks, asserts, and repetitive deinit frees" {
    var arena_state: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const src: [:0]const u8 =
        \\pub fn deinit_a(self: *A, gpa: Allocator) void {
        \\    gpa.free(self.a);
        \\    gpa.free(self.b);
        \\    gpa.free(self.c);
        \\    gpa.free(self.d);
        \\    gpa.free(self.e);
        \\    gpa.free(self.f);
        \\    gpa.free(self.g);
        \\    gpa.free(self.h);
        \\    gpa.free(self.i);
        \\    gpa.free(self.j);
        \\}
        \\pub fn deinit_b(self: *B, gpa: Allocator) void {
        \\    gpa.free(self.p);
        \\    gpa.free(self.q);
        \\    gpa.free(self.r);
        \\    gpa.free(self.s);
        \\    gpa.free(self.t);
        \\    gpa.free(self.u);
        \\    gpa.free(self.v);
        \\    gpa.free(self.w);
        \\    gpa.free(self.x);
        \\    gpa.free(self.y);
        \\}
        \\test "ignored" {
        \\    const Local = struct {
        \\        fn f(x: u64) u64 {
        \\            var a: u64 = x;
        \\            a = (a *% 31) ^ (a >> 3);
        \\            a = (a *% 17) ^ (a << 5);
        \\            a = (a +% 11) ^ (a >> 7);
        \\            a = (a *% 29) ^ (a << 2);
        \\            a = (a +% 37) ^ (a >> 1);
        \\            a = (a *% 41) ^ (a << 4);
        \\            return a;
        \\        }
        \\    };
        \\    _ = Local;
        \\}
    ;
    const cfg: Config = .{ .min_sim = 0.72, .min_nodes = 20, .min_lines = 8, .min_unique = 10 };
    var funcs: std.ArrayList(FnRecord) = .empty;
    try extractFunctions(arena, "clean.zig", src, cfg, &funcs);
    try std.testing.expectEqual(@as(usize, 0), funcs.items.len);
}

const std = @import("std");
const assert = std.debug.assert;
const zlinter = @import("zlinter");
const Ast = std.zig.Ast;
