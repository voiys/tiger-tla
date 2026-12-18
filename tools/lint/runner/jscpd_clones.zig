//! Clone records and the pure algorithms over them: span unions, per-file unique counts and
//! the Type-2 noise filter (self-overlap, low token density, import blocks).

const std = @import("std");
const proc = @import("proc.zig");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Job = proc.Job;

const Strs = []const []const u8;

pub const FileCount = struct {
    file: []const u8,
    n: i64,
};

pub const Span = struct {
    s: i64,
    e: i64,
};

/// One clone, normalized so `(f1, s1) <= (f2, s2)`; names are repo-relative (`src/...`).
pub const Hit = struct {
    f1: []const u8,
    s1: i64,
    e1: i64,
    f2: []const u8,
    s2: i64,
    e2: i64,
    lines: i64,
    tokens: i64,
    is_new: bool,

    pub fn normalized(h: Hit) Hit {
        assert(h.lines >= 0);
        assert(h.tokens >= 0);
        const order = std.mem.order(u8, h.f1, h.f2);
        const swap = order == .gt or (order == .eq and h.s1 > h.s2);
        if (!swap) return h;
        var out = h;
        out.f1 = h.f2;
        out.s1 = h.s2;
        out.e1 = h.e2;
        out.f2 = h.f1;
        out.s2 = h.s1;
        out.e2 = h.e1;
        assert(out.s1 <= out.s2 or !std.mem.eql(u8, out.f1, out.f2));
        return out;
    }

    pub fn fmt(h: Hit, a: Allocator) ![]const u8 {
        assert(h.f1.len > 0);
        assert(h.f2.len > 0);
        return std.fmt.allocPrint(
            a,
            "{s}:{d}-{d} <-> {s}:{d}-{d} ({d} lines, {d} tokens)",
            .{ h.f1, h.s1, h.e1, h.f2, h.s2, h.e2, h.lines, h.tokens },
        );
    }

    pub fn touches(h: Hit, files: Strs) bool {
        assert(h.f1.len > 0);
        for (files) |f| {
            if (std.mem.eql(u8, f, h.f1) or std.mem.eql(u8, f, h.f2)) return true;
        }
        return false;
    }
};

// ---------------------------------------------------------------------------
// span arithmetic
// ---------------------------------------------------------------------------

fn spanLess(_: void, l: Span, r: Span) bool {
    assert(l.s >= 0);
    assert(r.s >= 0);
    return if (l.s != r.s) l.s < r.s else l.e < r.e;
}

/// Total covered lines of spans already sorted by `(s, e)` (touching spans merge).
fn unionLenSorted(spans: []const Span) i64 {
    assert(spans.len == 0 or spans[0].s <= spans[spans.len - 1].s);
    var total: i64 = 0;
    var cur: ?Span = null;
    for (spans) |sp| {
        if (cur) |c| {
            if (sp.s <= c.e + 1) {
                cur = .{ .s = c.s, .e = @max(c.e, sp.e) };
                continue;
            }
            total += c.e - c.s + 1;
        }
        cur = sp;
    }
    if (cur) |c| total += c.e - c.s + 1;
    return total;
}

pub fn unionLen(spans: []Span) i64 {
    assert(spans.len == 0 or spans[0].e >= 0);
    std.mem.sort(Span, spans, {}, spanLess);
    return unionLenSorted(spans);
}

/// Overlapping (not merely touching) spans merged, sorted.
pub fn mergeSpans(a: Allocator, spans: []Span) ![]const Span {
    std.mem.sort(Span, spans, {}, spanLess);
    var out: std.ArrayList(Span) = .empty;
    for (spans) |sp| {
        if (out.items.len > 0 and sp.s <= out.items[out.items.len - 1].e) {
            const last = &out.items[out.items.len - 1];
            last.e = @max(last.e, sp.e);
        } else {
            try out.append(a, sp);
        }
    }
    assert(out.items.len <= spans.len);
    return out.items;
}

const Item = struct {
    file: []const u8,
    span: Span,
};

fn itemLess(_: void, l: Item, r: Item) bool {
    assert(l.file.len > 0);
    assert(r.file.len > 0);
    const order = std.mem.order(u8, l.file, r.file);
    if (order != .eq) return order == .lt;
    return spanLess({}, l.span, r.span);
}

/// Unique duplicated lines per file (union of every clone span), sorted by file.
pub fn perFileUnique(a: Allocator, hits: []const Hit) ![]const FileCount {
    assert(hits.len == 0 or hits[0].f1.len > 0);
    var items: std.ArrayList(Item) = .empty;
    for (hits) |h| {
        try items.append(a, .{ .file = h.f1, .span = .{ .s = h.s1, .e = h.e1 } });
        try items.append(a, .{ .file = h.f2, .span = .{ .s = h.s2, .e = h.e2 } });
    }
    std.mem.sort(Item, items.items, {}, itemLess);
    var out: std.ArrayList(FileCount) = .empty;
    var i: usize = 0;
    while (i < items.items.len) {
        var spans: std.ArrayList(Span) = .empty;
        const file = items.items[i].file;
        while (i < items.items.len and std.mem.eql(u8, items.items[i].file, file)) : (i += 1) {
            try spans.append(a, items.items[i].span);
        }
        try out.append(a, .{ .file = file, .n = unionLenSorted(spans.items) });
    }
    return out.items;
}

pub fn sumCounts(counts: []const FileCount) i64 {
    var sum: i64 = 0;
    for (counts) |c| sum += c.n;
    assert(sum >= 0);
    return sum;
}

pub fn countOf(counts: []const FileCount, file: []const u8) i64 {
    assert(file.len > 0);
    for (counts) |c| {
        if (std.mem.eql(u8, c.file, file)) return c.n;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Type-2 filtering
// ---------------------------------------------------------------------------

pub const Filtered = struct {
    kept: []const Hit,
    self_overlap: usize,
    low_density: usize,
    import_blocks: usize,
};

/// True when at least 3/4 of the code lines in `[start, end]` are `@import(` lines.
fn spanIsImports(lines: []const []const u8, start: i64, end: i64) bool {
    assert(start >= 0 or end >= 0);
    const from: usize = @intCast(@max(start - 1, 0));
    const to: usize = @intCast(@min(@as(i64, @intCast(lines.len)), @max(end, 0)));
    var code: usize = 0;
    var imports: usize = 0;
    var i = from;
    while (i < to) : (i += 1) {
        const s = std.mem.trim(u8, lines[i], proc.trim_set);
        if (s.len == 0 or std.mem.startsWith(u8, s, "//")) continue;
        code += 1;
        if (std.mem.indexOf(u8, s, "@import(") != null) imports += 1;
    }
    return code > 0 and imports * 4 >= code * 3;
}

const LineCache = std.StringHashMapUnmanaged(Strs);

fn fileLines(job: *Job, root: []const u8, rel: []const u8, cache: *LineCache) !Strs {
    assert(rel.len > 0);
    assert(root.len > 0);
    if (cache.get(rel)) |hit| return hit;
    const a = job.alloc();
    const text = try proc.readFile(job, try std.fs.path.join(a, &.{ root, rel }));
    var lines: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |ln| try lines.append(a, ln);
    try cache.put(a, rel, lines.items);
    return lines.items;
}

/// Drop self-overlaps, low-token-density and import-block clones (Type-2 noise).
pub fn filterT2(job: *Job, hits: []const Hit, root: []const u8) !Filtered {
    assert(root.len > 0);
    var kept: std.ArrayList(Hit) = .empty;
    var out: Filtered = .{ .kept = &.{}, .self_overlap = 0, .low_density = 0, .import_blocks = 0 };
    var cache: LineCache = .empty;
    for (hits) |h| {
        if (std.mem.eql(u8, h.f1, h.f2) and h.s1 <= h.e2 and h.s2 <= h.e1) {
            out.self_overlap += 1;
        } else if (h.tokens * 2 < 9 * @max(h.lines, 1)) {
            out.low_density += 1;
        } else if (spanIsImports(try fileLines(job, root, h.f1, &cache), h.s1, h.e1) or
            spanIsImports(try fileLines(job, root, h.f2, &cache), h.s2, h.e2))
        {
            out.import_blocks += 1;
        } else {
            try kept.append(job.alloc(), h);
        }
    }
    out.kept = kept.items;
    return out;
}

pub fn testHit(f1: []const u8, r1: [2]i64, f2: []const u8, r2: [2]i64, is_new: bool) Hit {
    const lines = r1[1] - r1[0] + 1;
    assert(lines > 0);
    assert(r2[1] >= r2[0]);
    return .{
        .f1 = f1,
        .s1 = r1[0],
        .e1 = r1[1],
        .f2 = f2,
        .s2 = r2[0],
        .e2 = r2[1],
        .lines = lines,
        .tokens = lines * 12,
        .is_new = is_new,
    };
}

test "union length merges overlapping and touching spans" {
    var spans = [_]Span{
        .{ .s = 5, .e = 8 },
        .{ .s = 1, .e = 3 },
        .{ .s = 4, .e = 4 },
        .{ .s = 20, .e = 22 },
    };
    try std.testing.expectEqual(@as(i64, 11), unionLen(&spans));
    var one = [_]Span{.{ .s = 3, .e = 3 }};
    try std.testing.expectEqual(@as(i64, 1), unionLen(&one));
    try std.testing.expectEqual(@as(i64, 0), unionLenSorted(&.{}));
}

test "merge spans keeps touching spans separate" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var spans = [_]Span{ .{ .s = 4, .e = 6 }, .{ .s = 1, .e = 3 }, .{ .s = 2, .e = 5 } };
    const merged = try mergeSpans(arena.allocator(), &spans);
    try std.testing.expectEqual(@as(usize, 1), merged.len);
    try std.testing.expectEqual(@as(i64, 6), merged[0].e);
}

test "hits normalize and aggregate per file" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const h = testHit("src/b.zig", .{ 10, 19 }, "src/a.zig", .{ 1, 10 }, false).normalized();
    try std.testing.expectEqualStrings("src/a.zig", h.f1);
    try std.testing.expectEqual(@as(i64, 10), h.e1);
    const same = testHit("src/a.zig", .{ 30, 39 }, "src/a.zig", .{ 5, 14 }, true).normalized();
    try std.testing.expectEqual(@as(i64, 5), same.s1);
    const counts = try perFileUnique(a, &.{ h, same });
    try std.testing.expectEqual(@as(usize, 2), counts.len);
    try std.testing.expectEqual(@as(i64, 24), countOf(counts, "src/a.zig"));
    try std.testing.expectEqual(@as(i64, 10), countOf(counts, "src/b.zig"));
    try std.testing.expectEqual(@as(i64, 34), sumCounts(counts));
}

test "import-block detection needs three quarters import lines" {
    const lines = [_][]const u8{
        "const a = @import(\"a\");",
        "const b = @import(\"b\");",
        "const c = @import(\"c\");",
        "fn f() void {}",
        "// note",
    };
    try std.testing.expect(spanIsImports(&lines, 1, 4));
    try std.testing.expect(!spanIsImports(&lines, 3, 4));
    try std.testing.expect(!spanIsImports(&lines, 5, 5));
}
