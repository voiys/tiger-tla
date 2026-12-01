const std = @import("std");
const assert = std.debug.assert;

pub const invalid_id: u32 = std.math.maxInt(u32);
pub const StrId = u32;
pub const ModelId = u32;

pub const Span = struct {
    offset: u32,
    len: u32,
};

/// Flat contiguous arena string & model-value interner.
/// Preserves exact first-seen insertion order (0, 1, 2, ...) matching TLC semantics.
/// Single-writer during parsing/setup; thread-safe read-only (`get`, `lookup`) during BFS.
pub const StringPool = struct {
    bytes: std.ArrayList(u8),
    spans: std.ArrayList(Span),
    buckets: std.ArrayList(u32),
    mask: u32,
    read_only: bool,

    pub fn init_in_place(target: *StringPool, gpa: std.mem.Allocator) !void {
        const initial_buckets: u32 = 256;
        comptime assert(std.math.isPowerOfTwo(initial_buckets));

        var buckets: std.ArrayList(u32) = .empty;
        try buckets.resize(gpa, initial_buckets);
        @memset(buckets.items, invalid_id);

        target.* = .{
            .bytes = .empty,
            .spans = .empty,
            .buckets = buckets,
            .mask = initial_buckets - 1,
            .read_only = false,
        };
        assert(target.buckets.items.len == initial_buckets);
        assert(target.mask == initial_buckets - 1);
    }

    pub fn deinit(self: *StringPool, gpa: std.mem.Allocator) void {
        assert(self.buckets.items.len == @as(usize, self.mask) + 1);
        assert(std.math.isPowerOfTwo(self.buckets.items.len));
        self.buckets.deinit(gpa);
        self.spans.deinit(gpa);
        self.bytes.deinit(gpa);
    }

    pub fn freeze(self: *StringPool) void {
        assert(!self.read_only);
        assert(self.buckets.items.len >= 16);
        self.read_only = true;
    }

    pub fn count(self: *const StringPool) u32 {
        assert(self.spans.items.len < invalid_id);
        return @intCast(self.spans.items.len);
    }

    pub fn get(self: *const StringPool, id: StrId) []const u8 {
        assert(id < self.spans.items.len);
        const span = self.spans.items[@intCast(id)];
        const start: usize = @intCast(span.offset);
        const end: usize = start + @as(usize, @intCast(span.len));
        assert(end <= self.bytes.items.len);
        return self.bytes.items[start..end];
    }

    pub fn lookup(self: *const StringPool, text: []const u8) ?StrId {
        assert(self.buckets.items.len > 0);
        assert(std.math.isPowerOfTwo(self.buckets.items.len));
        const h = hash_bytes(text);
        var slot: u32 = h & self.mask;
        var probes: u32 = 0;
        while (probes <= self.mask) : (probes += 1) {
            const candidate = self.buckets.items[@intCast(slot)];
            if (candidate == invalid_id) return null;
            if (std.mem.eql(u8, self.get(candidate), text)) return candidate;
            slot = (slot + 1) & self.mask;
        }
        unreachable;
    }

    pub fn intern(self: *StringPool, gpa: std.mem.Allocator, text: []const u8) !StrId {
        assert(!self.read_only);
        assert(text.len <= std.math.maxInt(u32));
        if (self.lookup(text)) |existing| {
            return existing;
        }
        if ((self.spans.items.len + 1) * 4 >= self.buckets.items.len * 3) {
            try self.grow_table(gpa);
        }
        const id: u32 = @intCast(self.spans.items.len);
        assert(id < invalid_id);
        const offset: u32 = @intCast(self.bytes.items.len);
        try self.bytes.appendSlice(gpa, text);
        try self.spans.append(gpa, .{
            .offset = offset,
            .len = @intCast(text.len),
        });
        self.insert_bucket(id, hash_bytes(text));
        return id;
    }

    fn insert_bucket(self: *StringPool, id: u32, hash: u32) void {
        assert(id < self.spans.items.len);
        var slot: u32 = hash & self.mask;
        var probes: u32 = 0;
        while (probes <= self.mask) : (probes += 1) {
            if (self.buckets.items[@intCast(slot)] == invalid_id) {
                self.buckets.items[@intCast(slot)] = id;
                return;
            }
            slot = (slot + 1) & self.mask;
        }
        unreachable;
    }

    fn grow_table(self: *StringPool, gpa: std.mem.Allocator) !void {
        const new_cap: usize = self.buckets.items.len * 2;
        assert(std.math.isPowerOfTwo(new_cap));
        assert(new_cap <= 1 << 28);
        try self.buckets.resize(gpa, new_cap);
        @memset(self.buckets.items, invalid_id);
        self.mask = @intCast(new_cap - 1);

        var id: u32 = 0;
        while (id < self.spans.items.len) : (id += 1) {
            const text = self.get(id);
            self.insert_bucket(id, hash_bytes(text));
        }
    }
};

pub fn hash_bytes(bytes: []const u8) u32 {
    assert(bytes.len <= std.math.maxInt(u32));
    var h: u64 = 0xCBF2_9CE4_8422_2325;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x0100_0000_01B3;
    }
    h ^= h >> 30;
    h *%= 0xBF58_476D_1CE4_E5B9;
    h ^= h >> 27;
    return @truncate(h);
}

test "StringPool interns, deduplicates, freezes, and preserves order" {
    const gpa = std.testing.allocator;
    var pool: StringPool = undefined;
    try pool.init_in_place(gpa);
    defer pool.deinit(gpa);

    const a = try pool.intern(gpa, "alpha");
    const b = try pool.intern(gpa, "beta");
    const a2 = try pool.intern(gpa, "alpha");
    try std.testing.expectEqual(@as(StrId, 0), a);
    try std.testing.expectEqual(@as(StrId, 1), b);
    try std.testing.expectEqual(a, a2);
    try std.testing.expectEqualStrings("beta", pool.get(b));

    var idx: u32 = 0;
    var buf: [32]u8 = undefined;
    while (idx < 300) : (idx += 1) {
        const s = try std.fmt.bufPrint(&buf, "sym_{d}", .{idx});
        const id = try pool.intern(gpa, s);
        try std.testing.expectEqual(idx + 2, id);
    }
    pool.freeze();
    try std.testing.expectEqual(@as(?StrId, 1), pool.lookup("beta"));
    try std.testing.expectEqual(@as(?StrId, null), pool.lookup("missing"));
}
