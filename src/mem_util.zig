//! Comptime deinit/clear of every unmanaged std container field of a struct (std shapes only).
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Names = []const []const u8;

/// True for std ArrayList, *HashMapUnmanaged, *ArrayHashMapUnmanaged, MultiArrayList, bitsets.
pub fn is_unmanaged_container(comptime T: type) bool {
    if (@typeInfo(T) != .@"struct" or !has_gpa_deinit(T)) return false;
    if (T == std.DynamicBitSetUnmanaged) return true;
    const list_like = @hasField(T, "items") and @hasField(T, "capacity") and
        @hasDecl(T, "append") and @hasDecl(T, "Slice");
    const hash_like = @hasDecl(T, "KV") and @hasDecl(T, "Entry") and @hasDecl(T, "getOrPut");
    const multi_like = @hasField(T, "bytes") and @hasField(T, "len") and
        @hasDecl(T, "toOwnedSlice") and @hasDecl(T, "Field");
    return list_like or hash_like or multi_like;
}

fn has_gpa_deinit(comptime T: type) bool {
    if (!@hasDecl(T, "deinit")) return false;
    const info = @typeInfo(@TypeOf(T.deinit));
    if (info != .@"fn") return false;
    const f = info.@"fn";
    if (f.param_types.len != 2) return false;
    const self_t = f.param_types[0] orelse return false;
    const gpa_t = f.param_types[1] orelse return false;
    return self_t == *T and gpa_t == Allocator and (f.return_type orelse return false) == void;
}

fn struct_of(comptime P: type) type {
    const info = @typeInfo(P);
    if (info != .pointer or info.pointer.size != .one or info.pointer.attrs.@"const" or
        @typeInfo(info.pointer.child) != .@"struct")
    {
        @compileError("mem_util expects a mutable *Struct, got " ++ @typeName(P));
    }
    return info.pointer.child;
}

fn is_listed(comptime S: type, comptime skip: Names, comptime name: []const u8) bool {
    inline for (skip) |s| {
        if (!@hasField(S, s)) @compileError("mem_util skip names unknown field: " ++ s);
    }
    inline for (skip) |s| {
        if (std.mem.eql(u8, s, name)) return true;
    }
    return false;
}

/// Calls `.deinit(gpa)` on every unmanaged std container field of `*self`. Elements a list
/// owns (heap slices, nested structs) must be freed by the caller first.
pub fn deinit_fields(self: anytype, gpa: Allocator) void {
    const S = struct_of(@TypeOf(self));
    comptime assert(@typeInfo(S) == .@"struct");
    deinit_fields_except(self, gpa, &.{});
}

/// Like `deinit_fields`, but leaves the fields named in `skip` untouched.
pub fn deinit_fields_except(self: anytype, gpa: Allocator, comptime skip: Names) void {
    const S = struct_of(@TypeOf(self));
    comptime {
        assert(@typeInfo(S) == .@"struct");
        for (skip) |s| assert(@hasField(S, s));
    }
    const info = @typeInfo(S).@"struct";
    inline for (info.field_names, info.field_types) |name, F| {
        if (comptime is_unmanaged_container(F) and !is_listed(S, skip, name)) {
            @field(self, name).deinit(gpa);
        }
    }
}

/// Calls `clearRetainingCapacity()` on every container field that has it (not bitsets).
pub fn clear_retaining_fields(self: anytype) void {
    const S = struct_of(@TypeOf(self));
    comptime assert(@typeInfo(S) == .@"struct");
    const info = @typeInfo(S).@"struct";
    inline for (info.field_names, info.field_types) |name, F| {
        if (comptime is_unmanaged_container(F) and @hasDecl(F, "clearRetainingCapacity")) {
            @field(self, name).clearRetainingCapacity();
            if (comptime @hasField(F, "items")) {
                assert(@field(self, name).items.len == 0);
            } else if (comptime @hasDecl(F, "count")) {
                assert(@field(self, name).count() == 0);
            }
        }
    }
}

const Domain = struct {
    calls: u32 = 0,
    pub fn deinit(self: *Domain, _: Allocator) void {
        self.calls += 1;
    }
};

const Fixture = struct {
    list: std.ArrayList(u32) = .empty,
    map: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    names: std.StringHashMapUnmanaged(u8) = .empty,
    order: std.AutoArrayHashMapUnmanaged(u32, u32) = .empty,
    bits: std.DynamicBitSetUnmanaged = .{},
    scalar: u32 = 7,
    domain: Domain = .{},

    fn fill(f: *Fixture, gpa: Allocator) !void {
        try f.list.appendSlice(gpa, &.{ 1, 2, 3 });
        try f.map.put(gpa, 1, 2);
        try f.names.put(gpa, "k", 9);
        try f.order.put(gpa, 4, 5);
        f.bits = try std.DynamicBitSetUnmanaged.initEmpty(gpa, 130);
        assert(f.list.items.len == 3);
        assert(f.map.count() == 1);
        assert(f.bits.bit_length == 130);
    }
};

test "is_unmanaged_container accepts std unmanaged containers only" {
    const yes = .{
        std.ArrayList(u8),                     std.AutoHashMapUnmanaged(u32, u32),
        std.StringHashMapUnmanaged(u8),        std.AutoArrayHashMapUnmanaged(u32, u8),
        std.StringArrayHashMapUnmanaged(u8),   std.DynamicBitSetUnmanaged,
        std.MultiArrayList(struct { a: u32 }),
    };
    inline for (yes) |T| try std.testing.expect(is_unmanaged_container(T));
    try std.testing.expect(!is_unmanaged_container(Domain));
    try std.testing.expect(!is_unmanaged_container(std.AutoHashMap(u32, u32)));
}

test "clear_retaining_fields then deinit_fields: no leaks, non-containers untouched" {
    const gpa = std.testing.allocator;
    var f: Fixture = .{};
    try f.fill(gpa);
    const cap = f.list.capacity;
    clear_retaining_fields(&f);
    try std.testing.expectEqual(@as(usize, 0), f.list.items.len);
    try std.testing.expectEqual(cap, f.list.capacity);
    try std.testing.expectEqual(@as(u32, 0), f.map.count());
    deinit_fields(&f, gpa);
    try std.testing.expectEqual(@as(u32, 7), f.scalar);
    try std.testing.expectEqual(@as(u32, 0), f.domain.calls);
}

test "deinit_fields_except skips listed fields" {
    const gpa = std.testing.allocator;
    var f: Fixture = .{};
    try f.fill(gpa);
    deinit_fields_except(&f, gpa, &.{ "list", "bits" });
    try std.testing.expectEqual(@as(usize, 3), f.list.items.len);
    f.list.deinit(gpa);
    f.bits.deinit(gpa);
}

/// Make `dir_path` exist. Empty, `.` and `/` are no-ops. An existing directory (reached
/// through symlinks such as `/tmp -> /private/tmp`, which `createDirPath` rejects with
/// `NotDir`) is left alone; only `FileNotFound` creates it, concurrent `PathAlreadyExists`
/// is ignored, and any other error is returned loudly.
pub fn ensure_dir_path(io: std.Io, dir_path: []const u8) !void {
    if (dir_path.len == 0 or std.mem.eql(u8, dir_path, ".")) return;
    if (std.mem.eql(u8, dir_path, "/")) return;
    const cwd = std.Io.Dir.cwd();
    if (cwd.openDir(io, dir_path, .{})) |opened| {
        opened.close(io);
        return;
    } else |e| switch (e) {
        error.FileNotFound => {},
        else => return e,
    }
    cwd.createDirPath(io, dir_path) catch |e| switch (e) {
        error.PathAlreadyExists => {},
        else => return e,
    };
}

test "ensure_dir_path handles symlinks, nested subdirs, and rejects regular files" {
    if (@import("builtin").target.os.tag == .freestanding) return error.SkipZigTest;
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDir(io, "real", .default_dir);
    try tmp.dir.symLink(io, "real", "link", .{ .is_directory = true });
    const base = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(base);
    const link_dir = try std.fs.path.join(gpa, &.{ base, "link" });
    defer gpa.free(link_dir);
    const nested = try std.fs.path.join(gpa, &.{ base, "link", "sub", "deep" });
    defer gpa.free(nested);
    const file_path = try std.fs.path.join(gpa, &.{ base, "regular.txt" });
    defer gpa.free(file_path);
    try tmp.dir.writeFile(io, .{ .sub_path = "regular.txt", .data = "x" });
    try ensure_dir_path(io, "");
    try ensure_dir_path(io, ".");
    try ensure_dir_path(io, "/");
    try ensure_dir_path(io, link_dir);
    try ensure_dir_path(io, nested);
    var d = try tmp.dir.openDir(io, "real/sub/deep", .{});
    d.close(io);
    try std.testing.expectError(error.NotDir, ensure_dir_path(io, file_path));
}
