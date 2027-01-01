//! Lane-specialized open-addressing memo table for `gpu_host_rt.zig`.
//!
//! Packs `(tag48 | group16)` into one `u64` and stores only the active key lanes and required
//! result lanes per slot (`3..17` `u64`s = `24..136` bytes/slot instead of a fixed 144 bytes).

const std = @import("std");
const assert = std.debug.assert;
const gpu_ir = @import("gpu_ir.zig");
const ir = @import("bitpack_ir.zig");

const Allocator = std.mem.Allocator;
const WordVal = gpu_ir.WordVal;

pub const memo_init_slots: usize = 256;
pub const memo_max_slots: usize = 1 << 17;
const memo_probe: usize = 16;

pub const RegionMeta = struct {
    key_lanes: u8 = 0,
    val_lanes: u8 = 0,
    lane_idx: [8]u8 = @splat(0),
};

pub const MemoLayout = struct {
    key_lanes: u8,
    val_lanes: u8,
    stride: u8,
};

pub const BuiltMeta = struct {
    regions: []RegionMeta,
    layout: MemoLayout,
};

pub const MemoTable = struct {
    words: []u64 = &.{},
    slots: usize = 0,
    used: usize = 0,

    pub fn deinit(self: *MemoTable, gpa: Allocator) void {
        assert((self.slots == 0) == (self.words.len == 0));
        assert(self.used <= self.slots);
        if (self.words.len > 0) gpa.free(self.words);
        self.* = .{};
    }

    pub fn lookup(
        self: *const MemoTable,
        layout: MemoLayout,
        group: u16,
        key: *const WordVal,
        h: u64,
        tag: u64,
        out_val: *WordVal,
    ) bool {
        assert(self.slots > 0);
        assert(tag >= 0x1_0000);
        const slot = probe_slot(self.words, self.slots, layout, group, key, h, tag);
        if (!slot.hit) return false;
        const off = slot.idx * @as(usize, layout.stride) + 1 + @as(usize, layout.key_lanes);
        @memcpy(out_val[0..layout.val_lanes], self.words[off..][0..layout.val_lanes]);
        return true;
    }

    pub fn store(
        self: *MemoTable,
        layout: MemoLayout,
        group: u16,
        key: *const WordVal,
        val: *const WordVal,
        h: u64,
        tag: u64,
    ) void {
        assert(self.slots > 0);
        assert(tag >= 0x1_0000);
        const slot = probe_slot(self.words, self.slots, layout, group, key, h, tag);
        if (slot.empty) self.used += 1;
        const base = slot.idx * @as(usize, layout.stride);
        const kl: usize = layout.key_lanes;
        const vl: usize = layout.val_lanes;
        self.words[base] = tag;
        @memcpy(self.words[base + 1 ..][0..kl], key[0..kl]);
        @memcpy(self.words[base + 1 + kl ..][0..vl], val[0..vl]);
    }

    pub fn ensure_cap(
        self: *MemoTable,
        gpa: Allocator,
        layout: MemoLayout,
        cap: usize,
    ) Allocator.Error!void {
        assert(cap >= memo_init_slots);
        assert(std.math.isPowerOfTwo(cap));
        assert(layout.stride == 1 + layout.key_lanes + layout.val_lanes);
        if (self.slots == 0) {
            const mem = try gpa.alloc(u64, memo_init_slots * @as(usize, layout.stride));
            @memset(mem, 0);
            self.words = mem;
            self.slots = memo_init_slots;
            self.used = 0;
            return;
        }
        assert(std.math.isPowerOfTwo(self.slots));
        if ((self.used + 1) * 2 <= self.slots or self.slots >= cap) return;
        const mult: usize = if (self.slots < 4096) 4 else 2;
        const new_slots = @min(self.slots * mult, cap);
        const next_words = try gpa.alloc(u64, new_slots * @as(usize, layout.stride));
        @memset(next_words, 0);
        var next: MemoTable = .{ .words = next_words, .slots = new_slots, .used = 0 };
        rehash_entries(self, &next, layout);
        gpa.free(self.words);
        self.* = next;
    }
};

fn rehash_entries(src: *const MemoTable, dst: *MemoTable, layout: MemoLayout) void {
    assert(src.slots > 0);
    assert(dst.slots > src.slots);
    const stride: usize = layout.stride;
    const kl: usize = layout.key_lanes;
    const vl: usize = layout.val_lanes;
    var k: WordVal = gpu_ir.word_zero;
    var v: WordVal = gpu_ir.word_zero;
    for (0..src.slots) |si| {
        const base = si * stride;
        const tag = src.words[base];
        if (tag == 0) continue;
        const grp: u16 = @truncate(tag);
        @memcpy(k[0..kl], src.words[base + 1 ..][0..kl]);
        @memcpy(v[0..vl], src.words[base + 1 + kl ..][0..vl]);
        const eh = hash_key(grp, &k, kl);
        dst.store(layout, grp, &k, &v, eh, tag);
    }
}

pub fn build_region_meta(
    gpa: Allocator,
    prog: *const gpu_ir.GpuProgram,
) Allocator.Error!BuiltMeta {
    const lanes: usize = gpu_ir.kind_lanes(prog.word_kind);
    assert(lanes >= 1);
    assert(lanes <= 8);
    assert(prog.host_regions.len > 0);
    const out = try gpa.alloc(RegionMeta, prog.host_regions.len);
    var max_k: u8 = 1;
    var max_v: u8 = 1;
    for (prog.host_regions, out) |reg, *rm| {
        var idx: [8]u8 = @splat(0);
        var kl: u8 = 0;
        for (0..lanes) |i| {
            if (reg.read_word_mask[i] != 0) {
                idx[kl] = @intCast(i);
                kl += 1;
            }
        }
        const vl: u8 = if (reg.kind == .eval_scalar)
            1
        else
            @intCast(@max(@as(u32, 1), (@as(u32, reg.target_bits) + 63) / 64));
        assert(vl >= 1);
        assert(vl <= lanes);
        rm.* = .{ .key_lanes = kl, .val_lanes = vl, .lane_idx = idx };
        if (!reg.reads_primed) {
            if (kl > max_k) max_k = kl;
            if (vl > max_v) max_v = vl;
        }
    }
    return .{
        .regions = out,
        .layout = .{ .key_lanes = max_k, .val_lanes = max_v, .stride = 1 + max_k + max_v },
    };
}

pub inline fn pack_key(
    cur: *const WordVal,
    mask: *const WordVal,
    rm: RegionMeta,
    out: *WordVal,
) void {
    assert(rm.key_lanes <= 8);
    assert(rm.val_lanes <= 8);
    out.* = gpu_ir.word_zero;
    for (0..rm.key_lanes) |j| {
        const ln: usize = rm.lane_idx[j];
        out[j] = cur[ln] & mask[ln];
    }
}

pub fn hash_key(group: u16, key: *const WordVal, key_lanes: usize) u64 {
    assert(key_lanes >= 1);
    assert(key_lanes <= 8);
    var h: u64 = ir.mix64(@as(u64, group) ^ 0x9e3779b97f4a7c15);
    for (0..key_lanes) |i| h = ir.mix64(h ^ key[i]);
    return h;
}

pub inline fn make_tag(group: u16, h: u64) u64 {
    const hi = h & ~@as(u64, 0xFFFF);
    const nz: u64 = if (hi == 0) 0x1_0000 else hi;
    const tag = nz | @as(u64, group);
    assert(tag >= 0x1_0000);
    assert(@as(u16, @truncate(tag)) == group);
    return tag;
}

fn probe_slot(
    words: []const u64,
    slots: usize,
    layout: MemoLayout,
    group: u16,
    key: *const WordVal,
    h: u64,
    tag: u64,
) struct { idx: usize, hit: bool, empty: bool } {
    assert(slots > 0);
    assert(std.math.isPowerOfTwo(slots));
    assert(tag >= 0x1_0000);
    assert(@as(u16, @truncate(tag)) == group);
    const mask = slots - 1;
    const base: usize = @intCast(h & mask);
    const stride: usize = layout.stride;
    const kl: usize = layout.key_lanes;
    for (0..memo_probe) |p| {
        const idx = (base + p) & mask;
        const off = idx * stride;
        const cur_tag = words[off];
        if (cur_tag == 0) return .{ .idx = idx, .hit = false, .empty = true };
        if (cur_tag == tag and std.mem.eql(u64, words[off + 1 ..][0..kl], key[0..kl])) {
            return .{ .idx = idx, .hit = true, .empty = false };
        }
    }
    return .{ .idx = base, .hit = false, .empty = false };
}
