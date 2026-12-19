//! Single-cache-line 4-way 128-bit fingerprint set and 64/128-bit mixing primitives.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const fpset = @import("general_bfs_fpset.zig");
const value = @import("value.zig");

const BfsError = fpset.BfsError;

pub const FastFpBucket = struct {
    fps: [4]value.Fp128 = @splat(value.Fp128.zero),
};

comptime {
    assert(@sizeOf(FastFpBucket) == 64);
}

/// Single-cache-line 4-way open-addressing 128-bit fingerprint set for serial packed BFS.
/// Each bucket is one 64-byte cache line with zero separate ctrl array (1 DRAM fetch/probe).
pub const FastFpSet128 = struct {
    buckets: []align(64) FastFpBucket = &.{},
    mask: usize = 0,
    size: u32 = 0,
    mmap_len: usize = 0,
    has_zero: bool = false,
    table_grows: u32 = 0,

    const can_mmap = builtin.target.os.tag == .linux or builtin.target.os.tag == .macos;

    pub fn init(gpa: std.mem.Allocator, cap: u64) BfsError!FastFpSet128 {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= 16);
        const nb_u64 = cap / 4;
        if (nb_u64 > std.math.maxInt(usize) / @sizeOf(FastFpBucket)) return error.OutOfMemory;
        const nb: usize = @intCast(nb_u64);
        assert(nb >= 4);
        assert(@as(u64, nb) * 4 == cap);
        const bytes = nb * @sizeOf(FastFpBucket);
        if (comptime can_mmap) {
            if (bytes >= 65536) {
                const mem = std.posix.mmap(
                    null,
                    bytes,
                    .{ .READ = true, .WRITE = true },
                    .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                    -1,
                    0,
                ) catch return error.OutOfMemory;
                if (comptime builtin.target.os.tag == .linux) {
                    if (bytes >= 2 * 1024 * 1024) {
                        std.posix.madvise(mem.ptr, mem.len, std.posix.MADV.HUGEPAGE) catch {};
                    }
                }
                const ptr: [*]align(64) FastFpBucket = @ptrCast(@alignCast(mem.ptr));
                return .{
                    .buckets = ptr[0..nb],
                    .mask = nb - 1,
                    .size = 0,
                    .mmap_len = mem.len,
                    .has_zero = false,
                };
            }
        }
        const buckets = try gpa.alignedAlloc(FastFpBucket, .@"64", nb);
        @memset(buckets, .{});
        return .{
            .buckets = buckets,
            .mask = nb - 1,
            .size = 0,
            .mmap_len = 0,
            .has_zero = false,
        };
    }

    fn free_buckets(self: *FastFpSet128, gpa: std.mem.Allocator) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (self.buckets.len == 0) return;
        if (comptime can_mmap) {
            if (self.mmap_len > 0) {
                const raw: []align(std.heap.page_size_min) u8 =
                    @alignCast(std.mem.sliceAsBytes(self.buckets)[0..self.mmap_len]);
                std.posix.munmap(raw);
                return;
            }
        }
        gpa.free(self.buckets);
    }

    pub fn deinit(self: *FastFpSet128, gpa: std.mem.Allocator) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        self.free_buckets(gpa);
        self.* = .{};
    }

    pub inline fn max_load(self: *const FastFpSet128) u32 {
        assert(self.buckets.len > 0);
        assert(self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return @intCast(self.buckets.len * 3);
    }

    pub inline fn count(self: *const FastFpSet128) u32 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return self.size + @intFromBool(self.has_zero);
    }

    pub fn clear(self: *FastFpSet128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (self.buckets.len > 0) @memset(self.buckets, .{});
        self.size = 0;
        self.has_zero = false;
        assert(self.count() == 0);
    }

    pub inline fn contains(self: *const FastFpSet128, fp: value.Fp128) bool {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (fp.lo == 0 and fp.hi == 0) return self.has_zero;
        if (self.buckets.len == 0) return false;
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..4) |lane| {
                const e = bkt.fps[lane];
                if (e.lo == fp.lo and e.hi == fp.hi) return true;
                if (e.lo == 0 and e.hi == 0) return false;
            }
            step += 1;
            assert(step <= self.mask);
            b = (b + step) & self.mask;
        }
    }

    pub inline fn prefetch(self: *const FastFpSet128, fp: value.Fp128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if ((fp.lo == 0 and fp.hi == 0) or self.buckets.len == 0) return;
        const b: usize = @intCast(fp.lo & self.mask);
        @prefetch(&self.buckets[b], .{ .rw = .read, .locality = 0 });
    }

    /// Inserts `fp`. Returns `true` if already present, `false` if newly inserted.
    pub inline fn put(self: *FastFpSet128, gpa: std.mem.Allocator, fp: value.Fp128) BfsError!bool {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (fp.lo == 0 and fp.hi == 0) {
            const hit = self.has_zero;
            self.has_zero = true;
            return hit;
        }
        if (self.buckets.len == 0) try self.ensureTotalCapacity(gpa, 16);
        assert(self.buckets.len > 0);
        assert(self.size < self.buckets.len * 4);
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..4) |lane| {
                const e = bkt.fps[lane];
                if (e.lo == fp.lo and e.hi == fp.hi) return true;
                if (e.lo == 0 and e.hi == 0) {
                    if (self.size >= self.max_load()) {
                        try self.grow(gpa);
                        self.place_empty(fp);
                    } else {
                        bkt.fps[lane] = fp;
                        self.size += 1;
                    }
                    return false;
                }
            }
            step += 1;
            assert(step <= self.mask);
            b = (b + step) & self.mask;
        }
    }

    /// Inserts `fp`. Returns `true` if newly inserted, `false` if already present.
    pub inline fn insert(
        self: *FastFpSet128,
        gpa: std.mem.Allocator,
        fp: value.Fp128,
    ) BfsError!bool {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return !(try self.put(gpa, fp));
    }

    pub fn place_empty(self: *FastFpSet128, fp: value.Fp128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (fp.lo == 0 and fp.hi == 0) {
            self.has_zero = true;
            return;
        }
        assert(self.buckets.len > 0);
        assert(self.size < self.buckets.len * 4);
        var b: usize = @intCast(fp.lo & self.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.buckets[b];
            inline for (0..4) |lane| {
                if (bkt.fps[lane].lo == 0 and bkt.fps[lane].hi == 0) {
                    bkt.fps[lane] = fp;
                    self.size += 1;
                    return;
                }
            }
            step += 1;
            assert(step <= self.mask);
            b = (b + step) & self.mask;
        }
    }

    fn rehash_to(self: *FastFpSet128, gpa: std.mem.Allocator, new_cap: u64) BfsError!void {
        assert(std.math.isPowerOfTwo(new_cap));
        assert(new_cap >= 16);
        assert(self.size < new_cap);
        var next = try FastFpSet128.init(gpa, new_cap);
        errdefer next.deinit(gpa);
        next.has_zero = self.has_zero;
        for (self.buckets) |*bkt| {
            for (bkt.fps) |e| {
                if (e.lo != 0 or e.hi != 0) next.place_empty(e);
            }
        }
        assert(next.size == self.size);
        assert(next.has_zero == self.has_zero);
        self.free_buckets(gpa);
        self.* = next;
    }

    pub fn ensureTotalCapacity(
        self: *FastFpSet128,
        gpa: std.mem.Allocator,
        min_keys: u64,
    ) BfsError!void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        const target_entries = @max(min_keys, @as(u64, self.size) + 1);
        var cap: u64 = 16;
        while ((cap / 4) * 3 < target_entries) {
            if (cap > std.math.maxInt(u64) / 2) return error.OutOfMemory;
            cap *= 2;
        }
        if (self.buckets.len > 0 and self.max_load() >= target_entries) return;
        if (self.buckets.len == 0) {
            var next = try FastFpSet128.init(gpa, cap);
            next.has_zero = self.has_zero;
            self.* = next;
            return;
        }
        try self.rehash_to(gpa, cap);
    }

    noinline fn grow(self: *FastFpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.buckets.len == self.mask + 1);
        assert(self.buckets.len >= 4);
        assert(self.size <= self.buckets.len * 4);
        const cur_cap: u64 = @as(u64, self.buckets.len) * 4;
        if (cur_cap > std.math.maxInt(u64) / 2) return error.OutOfMemory;
        try self.rehash_to(gpa, cur_cap * 2);
        self.table_grows += 1;
    }

    pub fn allocated_bytes(self: *const FastFpSet128) u64 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return @as(u64, self.buckets.len) * @sizeOf(FastFpBucket);
    }
};

inline fn mix64_core(
    x0: u64,
    comptime s1: u6,
    comptime mult_a: u64,
    comptime s2: u6,
    comptime mult_b: u64,
    comptime s3: u6,
) u64 {
    comptime {
        assert(mult_a & 1 == 1);
        assert(mult_b & 1 == 1);
    }
    var x = x0;
    x ^= x >> s1;
    x *%= mult_a;
    x ^= x >> s2;
    x *%= mult_b;
    return x ^ (x >> s3);
}

pub fn mix64(x0: u64) u64 {
    return mix64_core(x0, 30, 0xBF58_476D_1CE4_E5B9, 27, 0x94D0_49BB_1331_11EB, 31);
}

pub fn mix64_b(x0: u64) u64 {
    return mix64_core(x0, 32, 0xD6E8_FEB8_6659_FD93, 29, 0xA076_1D64_78BD_642F, 32);
}

pub fn var_term128(i: u32, vfp: value.Fp128) value.Fp128 {
    assert(i < std.math.maxInt(u32));
    assert(!vfp.is_zero());
    const idx: u64 = @as(u64, i) + 1;
    return .{
        .lo = mix64(vfp.lo ^ (idx *% 0x9E37_79B9_7F4A_7C15)),
        .hi = mix64_b(vfp.hi ^ (idx *% 0x517C_C1B7_2722_0A95)),
    };
}

pub inline fn fp128_to_u128(fp: value.Fp128) u128 {
    comptime assert(@sizeOf(value.Fp128) == @sizeOf(u128));
    comptime assert(@bitSizeOf(u64) * 2 == @bitSizeOf(u128));
    return (@as(u128, fp.hi) << 64) | @as(u128, fp.lo);
}

pub inline fn fp128_from_u128(v: u128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == @sizeOf(u128));
    comptime assert(@bitSizeOf(u64) * 2 == @bitSizeOf(u128));
    return .{ .lo = @truncate(v), .hi = @truncate(v >> 64) };
}

pub inline fn fp128_add(a: value.Fp128, b: value.Fp128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == 16);
    comptime assert(@bitSizeOf(u128) == 128);
    return fp128_from_u128(fp128_to_u128(a) +% fp128_to_u128(b));
}

pub inline fn fp128_delta(acc: value.Fp128, old_t: value.Fp128, new_t: value.Fp128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == 16);
    comptime assert(@bitSizeOf(u128) == 128);
    return fp128_from_u128(fp128_to_u128(acc) -% fp128_to_u128(old_t) +% fp128_to_u128(new_t));
}

pub fn mix128(acc: value.Fp128) value.Fp128 {
    const seed_a: u64 = 0x243F_6A88_85A3_08D3;
    const seed_b: u64 = 0x1319_8A2E_0370_7344;
    comptime {
        assert(seed_a != seed_b);
        assert(seed_a != 0);
        assert(seed_b != 0);
    }
    const a = mix64(acc.lo ^ seed_a);
    const b = mix64_b(acc.hi ^ seed_b);
    const u = a ^ std.math.rotl(u64, b, 29);
    const v = b ^ std.math.rotl(u64, u, 37);
    return .{ .lo = mix64(u), .hi = mix64_b(v) };
}
