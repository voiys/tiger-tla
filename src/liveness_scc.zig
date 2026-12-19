//! Liveness SCC support: sub-Tarjan frames, bitmask helpers and per-component
//! scratch masks (`SccMasks`).

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");

const liveness_normalize = @import("liveness_normalize.zig");
const liveness_pool = @import("liveness_pool.zig");

const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const Error = liveness_pool.Error;
const Range = liveness_pool.Range;
const Normalized = liveness_normalize.Normalized;

pub const Target = struct {
    node: u32,
    /// Adjacency index of the edge to take from `node`, or `invalid_id` for none.
    adj: u32,
};

pub const Goal = union(enum) {
    component: u32,
    node: u32,
};

const SubFrame = struct {
    nodes_start: u32,
    nodes_len: u32,
    ea_a_start: u32,
    ea_a_len: u32,
};

/// Auxiliary sparse-reset Tarjan workspace for Streett (`SF`) SCC pruning. Allocated lazily
/// only when a PEM contains at least one Streett pair.
pub const SubTarjan = struct {
    index: []u32 = &.{},
    low: []u32 = &.{},
    comp: []u32 = &.{},
    on_stack: []bool = &.{},
    member_gen: []u32 = &.{},
    gen: u32 = 0,
    next_index: u32 = 0,
    comp_count: u32 = 0,
    stack: std.ArrayList(u32) = .empty,
    call_n: std.ArrayList(u32) = .empty,
    call_j: std.ArrayList(u32) = .empty,
    work_nodes: std.ArrayList(u32) = .empty,
    work_ea_a: std.ArrayList(TempId) = .empty,
    cur_ea_a: std.ArrayList(TempId) = .empty,
    frames: std.ArrayList(SubFrame) = .empty,
    scc_nodes: std.ArrayList(u32) = .empty,
    scc_ranges: std.ArrayList(Range) = .empty,
    scc_cids: std.ArrayList(u32) = .empty,
    viol_s: std.ArrayList(TempId) = .empty,
    viol_a: std.ArrayList(TempId) = .empty,

    pub fn ensure_init(self: *SubTarjan, gpa: std.mem.Allocator, n: u32) Error!void {
        assert(n < invalid_id);
        if (self.index.len == n) return;
        assert(self.index.len == 0);
        const index = try gpa.alloc(u32, n);
        errdefer gpa.free(index);
        const low = try gpa.alloc(u32, n);
        errdefer gpa.free(low);
        const comp = try gpa.alloc(u32, n);
        errdefer gpa.free(comp);
        const on_stack = try gpa.alloc(bool, n);
        errdefer gpa.free(on_stack);
        const member_gen = try gpa.alloc(u32, n);
        @memset(comp, invalid_id);
        @memset(member_gen, 0);
        self.index = index;
        self.low = low;
        self.comp = comp;
        self.on_stack = on_stack;
        self.member_gen = member_gen;
    }

    pub fn deinit(self: *SubTarjan, gpa: std.mem.Allocator) void {
        assert(self.index.len == self.low.len);
        assert(self.index.len == self.comp.len);
        if (self.index.len > 0) {
            gpa.free(self.index);
            gpa.free(self.low);
            gpa.free(self.comp);
            gpa.free(self.on_stack);
            gpa.free(self.member_gen);
        }
        mem_util.deinit_fields(self, gpa);
    }
};

pub inline fn mask_words_len(count: usize) usize {
    assert(count <= invalid_id);
    const words = (count + 63) >> 6;
    assert(words * 64 >= count);
    return words;
}

pub inline fn mask_set(words: []u64, idx: usize) void {
    const wi = idx >> 6;
    assert(wi < words.len);
    assert((idx & 63) < 64);
    words[wi] |= @as(u64, 1) << @intCast(idx & 63);
}

pub inline fn mask_clear(words: []u64, idx: usize) void {
    const wi = idx >> 6;
    assert(wi < words.len);
    assert((idx & 63) < 64);
    words[wi] &= ~(@as(u64, 1) << @intCast(idx & 63));
}

pub inline fn mask_test(words: []const u64, idx: usize) bool {
    const wi = idx >> 6;
    assert(wi < words.len);
    assert((idx & 63) < 64);
    return (words[wi] & (@as(u64, 1) << @intCast(idx & 63))) != 0;
}

/// Ascending bit indices of a `u64` mask; each word is read when reached, so clearing bits of
/// words already passed (or of the current one) while iterating does not disturb the walk.
pub const MaskIter = struct {
    words: []const u64,
    wi: usize,
    w: u64,

    pub fn init(words: []const u64) MaskIter {
        assert(words.len < invalid_id);
        return .{ .words = words, .wi = 0, .w = 0 };
    }

    pub fn next(self: *MaskIter) ?usize {
        assert(self.wi <= self.words.len);
        while (self.w == 0) {
            if (self.wi == self.words.len) return null;
            self.w = self.words[self.wi];
            self.wi += 1;
        }
        const bit: usize = @ctz(self.w);
        self.w &= self.w - 1;
        assert(self.wi > 0);
        assert(bit < 64);
        return ((self.wi - 1) << 6) + bit;
    }
};

pub fn fill_mask_bits(words: []u64, count: usize) void {
    assert(words.len == mask_words_len(count));
    assert(count <= invalid_id);
    if (words.len == 0) return;
    @memset(words, std.math.maxInt(u64));
    const rem: u6 = @intCast(count & 63);
    if (rem != 0) words[words.len - 1] = (@as(u64, 1) << rem) - 1;
}

/// Reusable witness-mask buffers for single-pass SCC promise, AE, and Streett verification.
pub const SccMasks = struct {
    prom_rem: std.ArrayList(u64) = .empty,
    prom_wit: std.ArrayList(u32) = .empty,
    class_ae_s: std.ArrayList(TempId) = .empty,
    class_ae_a: std.ArrayList(TempId) = .empty,
    pem_ae_s_idx: std.ArrayList(u32) = .empty,
    pem_ae_s_range: std.ArrayList(Range) = .empty,
    pem_ae_a_idx: std.ArrayList(u32) = .empty,
    pem_ae_a_range: std.ArrayList(Range) = .empty,
    done_s: std.ArrayList(u64) = .empty,
    sat_s: std.ArrayList(u64) = .empty,
    todo_s: std.ArrayList(u64) = .empty,
    wit_s: std.ArrayList(u32) = .empty,
    done_a: std.ArrayList(u64) = .empty,
    sat_a: std.ArrayList(u64) = .empty,
    todo_a: std.ArrayList(u64) = .empty,
    wit_a: std.ArrayList(Target) = .empty,
    sp_ea_s: std.ArrayList(u64) = .empty,
    sp_ae_s: std.ArrayList(u64) = .empty,
    sp_ea_a: std.ArrayList(u64) = .empty,
    sp_ae_a: std.ArrayList(u64) = .empty,
    sp_has_wit: std.ArrayList(u64) = .empty,
    sp_wit: std.ArrayList(Target) = .empty,

    pub fn deinit(self: *SccMasks, gpa: std.mem.Allocator) void {
        assert(self.pem_ae_s_range.items.len == self.pem_ae_a_range.items.len);
        assert(self.done_s.items.len == self.sat_s.items.len);
        mem_util.deinit_fields(self, gpa);
    }

    fn intern_lit(gpa: std.mem.Allocator, list: *std.ArrayList(TempId), id: TempId) Error!u32 {
        assert(id < invalid_id);
        assert(list.items.len < invalid_id);
        for (list.items, 0..) |cur, i| {
            if (cur == id) return @intCast(i);
        }
        const idx: u32 = @intCast(list.items.len);
        try list.append(gpa, id);
        return idx;
    }

    pub fn build_class_tables(
        self: *SccMasks,
        gpa: std.mem.Allocator,
        norm: *const Normalized,
        class: []const u32,
    ) Error!void {
        assert(class.len > 0);
        assert(class.len <= norm.pems.items.len);
        self.class_ae_s.clearRetainingCapacity();
        self.class_ae_a.clearRetainingCapacity();
        self.pem_ae_s_idx.clearRetainingCapacity();
        self.pem_ae_s_range.clearRetainingCapacity();
        self.pem_ae_a_idx.clearRetainingCapacity();
        self.pem_ae_a_range.clearRetainingCapacity();
        for (class) |pi| {
            const pem = norm.pems.items[pi];
            const s_start: u32 = @intCast(self.pem_ae_s_idx.items.len);
            for (norm.range_lits(pem.ae_state)) |x| {
                const u = try intern_lit(gpa, &self.class_ae_s, x);
                try self.pem_ae_s_idx.append(gpa, u);
            }
            try self.pem_ae_s_range.append(gpa, .{
                .start = s_start,
                .len = @intCast(self.pem_ae_s_idx.items.len - s_start),
            });
            const a_start: u32 = @intCast(self.pem_ae_a_idx.items.len);
            for (norm.range_lits(pem.ae_action)) |x| {
                const u = try intern_lit(gpa, &self.class_ae_a, x);
                try self.pem_ae_a_idx.append(gpa, u);
            }
            try self.pem_ae_a_range.append(gpa, .{
                .start = a_start,
                .len = @intCast(self.pem_ae_a_idx.items.len - a_start),
            });
        }
        const sw = mask_words_len(self.class_ae_s.items.len);
        try self.done_s.resize(gpa, sw);
        try self.sat_s.resize(gpa, sw);
        try self.todo_s.resize(gpa, sw);
        try self.wit_s.resize(gpa, self.class_ae_s.items.len);
        const aw = mask_words_len(self.class_ae_a.items.len);
        try self.done_a.resize(gpa, aw);
        try self.sat_a.resize(gpa, aw);
        try self.todo_a.resize(gpa, aw);
        try self.wit_a.resize(gpa, self.class_ae_a.items.len);
    }

    pub fn reset_scc(self: *SccMasks) void {
        assert(self.done_s.items.len == self.sat_s.items.len);
        assert(self.done_a.items.len == self.sat_a.items.len);
        @memset(self.done_s.items, 0);
        @memset(self.sat_s.items, 0);
        @memset(self.done_a.items, 0);
        @memset(self.sat_a.items, 0);
    }

    pub fn ensure_streett(self: *SccMasks, gpa: std.mem.Allocator, count: usize) Error!void {
        assert(count > 0);
        assert(count < invalid_id);
        const w = mask_words_len(count);
        try self.sp_ea_s.resize(gpa, w);
        try self.sp_ae_s.resize(gpa, w);
        try self.sp_ea_a.resize(gpa, w);
        try self.sp_ae_a.resize(gpa, w);
        try self.sp_has_wit.resize(gpa, w);
        try self.sp_wit.resize(gpa, count);
        @memset(self.sp_ea_s.items, 0);
        @memset(self.sp_ae_s.items, 0);
        @memset(self.sp_ea_a.items, 0);
        @memset(self.sp_ae_a.items, 0);
        @memset(self.sp_has_wit.items, 0);
    }
};
