//! Canonical BLAKE3 hashing primitives and sorted-input helpers for `cache.zig` keys.

const std = @import("std");
const assert = std.debug.assert;
const Blake3 = std.crypto.hash.Blake3;
const cache_types = @import("cache_types.zig");

const Allocator = std.mem.Allocator;
const Error = cache_types.Error;
const ModuleSlice = cache_types.ModuleSlice;
const SemanticsOptions = cache_types.SemanticsOptions;

pub fn hash_u8(h: *Blake3, v: u8) void {
    assert(@sizeOf(u8) == 1);
    const b = [1]u8{v};
    h.update(&b);
    assert(b[0] == v);
}

pub fn hash_u32(h: *Blake3, v: u32) void {
    assert(@sizeOf(u32) == 4);
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    h.update(&b);
    assert(std.mem.readInt(u32, &b, .little) == v);
}

pub fn hash_u64(h: *Blake3, v: u64) void {
    assert(@sizeOf(u64) == 8);
    var b: [8]u8 = undefined;
    std.mem.writeInt(u64, &b, v, .little);
    h.update(&b);
    assert(std.mem.readInt(u64, &b, .little) == v);
}

pub fn hash_i64(h: *Blake3, v: i64) void {
    assert(@sizeOf(i64) == 8);
    assert(@bitSizeOf(i64) == 64);
    hash_u64(h, @bitCast(v));
}

pub fn hash_bytes(h: *Blake3, bytes: []const u8) void {
    assert(bytes.len <= std.math.maxInt(u64));
    hash_u64(h, bytes.len);
    h.update(bytes);
    assert(bytes.len <= std.math.maxInt(u64));
}

pub fn less_mod_slice(_: void, a: ModuleSlice, b: ModuleSlice) bool {
    assert(a.name.len <= std.math.maxInt(u32));
    assert(b.name.len <= std.math.maxInt(u32));
    const ord = std.mem.order(u8, a.name, b.name);
    if (ord != .eq) return ord == .lt;
    return std.mem.order(u8, a.bytes, b.bytes) == .lt;
}

pub fn less_bytes(_: void, a: []const u8, b: []const u8) bool {
    assert(a.len <= std.math.maxInt(u32));
    assert(b.len <= std.math.maxInt(u32));
    return std.mem.order(u8, a, b) == .lt;
}

pub fn sorted_modules(gpa: Allocator, mods: []const ModuleSlice) Error![]ModuleSlice {
    assert(mods.len <= std.math.maxInt(u32));
    const copy = try gpa.dupe(ModuleSlice, mods);
    std.mem.sort(ModuleSlice, copy, {}, less_mod_slice);
    assert(copy.len == mods.len);
    return copy;
}

pub fn hash_stage1_options(h: *Blake3, o: SemanticsOptions) void {
    assert(o.workers >= 1);
    assert(@backingInt(o.tier_mode) <= 3);
    hash_u32(h, o.workers);
    hash_u8(h, @intFromBool(o.check_deadlock));
    hash_u8(h, @intFromBool(o.symmetry));
    hash_u8(h, @intFromBool(o.auto_symmetry));
    hash_u8(h, @intFromBool(o.por));
    hash_u8(h, @intFromBool(o.liveness));
    hash_u8(h, @intFromBool(o.symbolic));
    hash_u32(h, o.symbolic_depth);
    hash_u32(h, o.dfid_depth);
    hash_u8(h, @intFromBool(o.apply_view));
    hash_u8(h, @intFromBool(o.exact_keys));
    hash_u8(h, @intFromBool(o.continue_on_error));
    hash_u64(h, o.max_set_size);
    hash_u8(h, @backingInt(o.tier_mode));
    hash_u8(h, o.fp_index);
    hash_u8(h, @intFromBool(o.sim_seed_set));
    hash_u64(h, o.sim_seed);
    hash_u64(h, o.sim_aril);
}

pub fn hash_stage2_options(h: *Blake3, o: SemanticsOptions) void {
    assert(o.workers >= 1);
    assert(@backingInt(o.tier_mode) <= 3);
    hash_u32(h, o.workers);
    hash_u8(h, @intFromBool(o.check_deadlock));
    hash_u8(h, @intFromBool(o.symmetry));
    hash_u8(h, @intFromBool(o.auto_symmetry));
    hash_u8(h, @intFromBool(o.por));
    hash_u32(h, o.dfid_depth);
    hash_u8(h, @intFromBool(o.apply_view));
    hash_u8(h, @intFromBool(o.exact_keys));
    hash_u64(h, o.max_set_size);
    hash_u8(h, o.fp_index);
    hash_u8(h, @intFromBool(o.sim_seed_set));
    hash_u64(h, o.sim_seed);
    hash_u64(h, o.sim_aril);
}

pub fn hash_sorted_clauses(gpa: Allocator, h: *Blake3, clauses: []const []const u8) Error!void {
    assert(clauses.len <= std.math.maxInt(u32));
    const sorted = try gpa.dupe([]const u8, clauses);
    defer gpa.free(sorted);
    std.mem.sort([]const u8, sorted, {}, less_bytes);
    hash_u32(h, @intCast(sorted.len));
    for (sorted) |c| hash_bytes(h, std.mem.trim(u8, c, " \t\r\n"));
    assert(sorted.len == clauses.len);
}
