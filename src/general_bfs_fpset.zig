//! Cache-line 16-slot SIMD-tagged open-addressing 128-bit fingerprint set.
//!
//! `ctrl == 0x00`: empty, `0x01`: claiming (lock-free insert), `0x80|tag6`: committed,
//! `0xC0|tag6`: current-level concurrent insert. `Fp128.zero` is a valid key.
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const dst_yield = @import("dst_yield.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");

pub const BfsError = error{OutOfMemory};

pub const no_parent: u32 = std.math.maxInt(u32);
pub const disk_seen_id: u32 = no_parent - 1;
pub const max_general_workers: u32 = plan.GeneralThresholds.max_general_workers;

pub const group_width: usize = 16;
pub const ctrl_empty: u8 = 0x00;
pub const ctrl_claiming: u8 = 0x01;
pub const ctrl_present_bit: u8 = 0x80;
pub const ctrl_level_bit: u8 = 0x40;
pub const ctrl_committed_mask: u8 = 0xBF;

pub const FpGroup = struct {
    ctrl: [group_width]u8 align(16),
    fps: [group_width]value.Fp128,
};

pub inline fn tag_byte(fp: value.Fp128) u8 {
    const low6: u6 = @truncate(fp.hi >> 58);
    const t: u8 = ctrl_present_bit | @as(u8, low6);
    assert(t >= ctrl_present_bit);
    assert(t < (ctrl_present_bit | ctrl_level_bit));
    assert((t & 0x3F) == low6);
    return t;
}

pub inline fn match_byte(ctrl: *const [group_width]u8, needle: u8) u16 {
    comptime {
        assert(group_width == 16);
        const probe_v: @Vector(16, u8) = .{ 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
        const ones: @Vector(16, u8) = @splat(1);
        const bits: u16 = @bitCast(probe_v == ones);
        assert(bits == 0x0009);
    }
    assert(needle == ctrl_empty or needle == ctrl_claiming or needle >= ctrl_present_bit);
    const v: @Vector(group_width, u8) = ctrl.*;
    const target: @Vector(group_width, u8) = @splat(needle);
    return @bitCast(v == target);
}

pub inline fn match_tag_any_level(ctrl: [group_width]u8, tag: u8) u16 {
    assert(tag >= ctrl_present_bit);
    assert((tag & ctrl_level_bit) == 0);
    assert(ctrl_committed_mask == ~ctrl_level_bit);
    const v: @Vector(group_width, u8) = ctrl;
    const mask: @Vector(group_width, u8) = @splat(ctrl_committed_mask);
    const target: @Vector(group_width, u8) = @splat(tag);
    return @bitCast((v & mask) == target);
}

pub inline fn load_ctrl(
    grp: *const FpGroup,
    comptime order: std.builtin.AtomicOrder,
) [group_width]u8 {
    assert(group_width == 16);
    assert(@intFromPtr(&grp.ctrl) % 8 == 0);
    if (comptime builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding) {
        return grp.ctrl;
    }
    const lo_ptr: *const u64 = @ptrCast(@alignCast(&grp.ctrl[0]));
    const hi_ptr: *const u64 = @ptrCast(@alignCast(&grp.ctrl[8]));
    const words: [2]u64 = .{
        @atomicLoad(u64, lo_ptr, order),
        @atomicLoad(u64, hi_ptr, order),
    };
    return @bitCast(words);
}

pub const AtomicCurHit = struct {
    slot: u32,
    need_stage: bool,
};

pub const AtomicLookupResult = union(enum) {
    old_level: u32,
    cur_level: AtomicCurHit,
    miss,
};

pub const AtomicInsertResult = union(enum) {
    inserted: u32,
    old_level: u32,
    cur_level: AtomicCurHit,
    table_full,
};

const SlotLoc = struct {
    g: usize,
    lane: usize,
};

const ProbeOutcome = union(enum) {
    hit: SlotLoc,
    empty: SlotLoc,
    full,
};

const PlaceKind = enum { id, owner };

pub const FpSet128 = struct {
    groups: []FpGroup,
    ids: []u32,
    owner_sids: []std.atomic.Value(u32) = &.{},
    group_mask: usize,
    size: u32,
    table_grows: u32 = 0,
    provisional_epoch_open: bool = false,
    _pad_atomic: [std.atomic.cache_line]u8 = undefined,
    atomic_size: std.atomic.Value(u32) = .init(0),
    _pad_atomic_tail: [std.atomic.cache_line]u8 = undefined,
    compact_bytes: u64 = 0,

    pub const ProbeIter = struct {
        set: *const FpSet128,
        fp: value.Fp128,
        tag: u8,
        g: usize,
        step: usize,
        hits: u16,
        done: bool,

        pub fn next(self: *ProbeIter) ?u32 {
            assert(self.tag >= 0x80);
            assert(self.g <= self.set.group_mask);
            while (true) {
                while (self.hits != 0) {
                    const lane: usize = @intCast(@ctz(self.hits));
                    self.hits &= self.hits - 1;
                    const grp = &self.set.groups[self.g];
                    if (grp.fps[lane].eql(self.fp)) {
                        if (self.set.ids.len == 0) return 0;
                        return self.set.ids[self.g * group_width + lane];
                    }
                }
                if (self.done) return null;
                if (self.step >= self.set.group_mask) {
                    self.done = true;
                    return null;
                }
                self.step += 1;
                self.g = (self.g + self.step) & self.set.group_mask;
                const grp = &self.set.groups[self.g];
                self.hits = match_byte(&grp.ctrl, self.tag);
                if (match_byte(&grp.ctrl, 0) != 0) self.done = true;
            }
        }
    };

    pub fn init(gpa: std.mem.Allocator, cap: u64) BfsError!FpSet128 {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= group_width);
        return init_mode(gpa, cap, true);
    }

    pub fn init_mode(gpa: std.mem.Allocator, cap: u64, save_ids: bool) BfsError!FpSet128 {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= group_width);
        const num_groups_u64 = cap / group_width;
        if (num_groups_u64 > std.math.maxInt(usize) / @sizeOf(FpGroup)) return error.OutOfMemory;
        const num_groups: usize = @intCast(num_groups_u64);
        const groups = try gpa.alloc(FpGroup, num_groups);
        errdefer gpa.free(groups);
        const id_len: usize = if (save_ids) num_groups * group_width else 0;
        const ids = try gpa.alloc(u32, id_len);
        for (groups) |*grp| grp.ctrl = @splat(0);
        @memset(ids, 0);
        return .{ .groups = groups, .ids = ids, .size = 0, .group_mask = num_groups - 1 };
    }

    pub fn deinit(self: *FpSet128, gpa: std.mem.Allocator) void {
        if (self.groups.len == 0) {
            assert(self.ids.len == 0);
            assert(self.owner_sids.len == 0);
            return;
        }
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 or self.ids.len == self.groups.len * group_width);
        if (self.owner_sids.len > 0) gpa.free(self.owner_sids);
        gpa.free(self.groups);
        gpa.free(self.ids);
        self.groups = &.{};
        self.ids = &.{};
        self.owner_sids = &.{};
        self.size = 0;
        self.group_mask = 0;
        self.provisional_epoch_open = false;
        self.compact_bytes = 0;
    }

    pub fn capacity(self: *const FpSet128) usize {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.groups.len >= 1);
        return self.groups.len * group_width;
    }

    pub fn allocated_bytes(self: *const FpSet128) u64 {
        assert(self.groups.len == 0 or self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 or self.ids.len == self.groups.len * group_width);
        return @as(u64, self.groups.len) * @sizeOf(FpGroup) +
            @as(u64, self.ids.len) * @sizeOf(u32) +
            @as(u64, self.owner_sids.len) * @sizeOf(std.atomic.Value(u32)) +
            self.compact_bytes;
    }

    pub fn max_load(self: *const FpSet128) usize {
        const cap = self.capacity();
        assert(cap >= group_width);
        return (cap / 4) * 3;
    }

    pub fn probe(self: *const FpSet128, fp: value.Fp128) ProbeIter {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 or self.ids.len == self.groups.len * group_width);
        const tag = tag_byte(fp);
        const g: usize = @intCast(fp.lo & self.group_mask);
        const grp = &self.groups[g];
        return .{
            .set = self,
            .fp = fp,
            .tag = tag,
            .g = g,
            .step = 0,
            .hits = match_byte(&grp.ctrl, tag),
            .done = match_byte(&grp.ctrl, 0) != 0,
        };
    }

    inline fn probe_slot(
        self: *const FpSet128,
        fp: value.Fp128,
        tag: u8,
        comptime any_level: bool,
    ) ProbeOutcome {
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var hits = if (any_level)
                match_tag_any_level(grp.ctrl, tag)
            else
                match_byte(&grp.ctrl, tag);
            while (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                hits &= hits - 1;
                if (grp.fps[lane].eql(fp)) return .{ .hit = .{ .g = g, .lane = lane } };
            }
            const empties = match_byte(&grp.ctrl, ctrl_empty);
            if (empties != 0) {
                return .{ .empty = .{ .g = g, .lane = @intCast(@ctz(empties)) } };
            }
            step += 1;
            if (step > self.group_mask) return .full;
            g = (g + step) & self.group_mask;
        }
    }

    inline fn place_empty_kind(
        self: *FpSet128,
        fp: value.Fp128,
        comptime kind: PlaceKind,
        val: u32,
    ) void {
        assert(self.size < self.capacity());
        const save_ids = self.ids.len != 0;
        const tag = if (kind == .owner) tag_byte(fp) | ctrl_level_bit else tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            const empties = match_byte(&grp.ctrl, ctrl_empty);
            if (empties != 0) {
                const lane: usize = @intCast(@ctz(empties));
                grp.ctrl[lane] = tag;
                grp.fps[lane] = fp;
                if (kind == .owner) {
                    self.owner_sids[g * group_width + lane].raw = val;
                } else {
                    if (save_ids) self.ids[g * group_width + lane] = val;
                    self.size += 1;
                }
                return;
            }
            step += 1;
            assert(step <= self.group_mask);
            g = (g + step) & self.group_mask;
        }
    }

    pub inline fn prefetch_fp(self: *const FpSet128, fp: value.Fp128) void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        if (self.groups.len == 0) return;
        const g: usize = @intCast(fp.lo & self.group_mask);
        @prefetch(&self.groups[g], .{ .rw = .read, .locality = 3 });
    }

    pub fn get(self: *const FpSet128, fp: value.Fp128) ?u32 {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        return switch (self.probe_slot(fp, tag_byte(fp), false)) {
            .hit => |loc| if (self.ids.len != 0) self.ids[loc.g * group_width + loc.lane] else 0,
            .empty, .full => null,
        };
    }

    /// Inserts `(fp, id)` if `fp` is not present; returns existing ID (or 0 without IDs) on hit.
    pub fn put(self: *FpSet128, gpa: std.mem.Allocator, fp: value.Fp128, id: u32) BfsError!?u32 {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        const save_ids = self.ids.len != 0;
        const tag = tag_byte(fp);
        switch (self.probe_slot(fp, tag, false)) {
            .hit => |loc| return if (save_ids) self.ids[loc.g * group_width + loc.lane] else 0,
            .empty => |loc| {
                if (self.size >= self.max_load()) {
                    try self.grow(gpa);
                    self.place_empty(fp, id);
                } else {
                    const grp = &self.groups[loc.g];
                    grp.ctrl[loc.lane] = tag;
                    grp.fps[loc.lane] = fp;
                    if (save_ids) self.ids[loc.g * group_width + loc.lane] = id;
                    self.size += 1;
                }
                return null;
            },
            .full => unreachable,
        }
    }

    /// Inserts `(fp, id)` unconditionally into the first empty slot (used after exact-key probe).
    pub fn insert_new(
        self: *FpSet128,
        gpa: std.mem.Allocator,
        fp: value.Fp128,
        id: u32,
    ) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        if (self.size >= self.max_load()) try self.grow(gpa);
        self.place_empty(fp, id);
    }

    pub fn place_empty(self: *FpSet128, fp: value.Fp128, id: u32) void {
        assert(self.size < self.capacity());
        self.place_empty_kind(fp, .id, id);
    }

    pub fn grow(self: *FpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        const cap: u64 = @as(u64, self.capacity()) * 2;
        const save_ids = self.ids.len != 0;
        var bigger = try init_mode(gpa, cap, save_ids);
        for (self.groups, 0..) |*grp, g| {
            for (0..group_width) |lane| {
                if (grp.ctrl[lane] == 0) continue;
                const old_id = if (save_ids) self.ids[g * group_width + lane] else 0;
                bigger.place_empty(grp.fps[lane], old_id);
            }
        }
        assert(bigger.size == self.size);
        const next_grows = self.table_grows + 1;
        self.deinit(gpa);
        self.* = bigger;
        self.table_grows = next_grows;
        self.provisional_epoch_open = false;
        assert(self.capacity() == cap);
    }

    pub fn clear(self: *FpSet128) void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.groups.len >= 1);
        for (self.groups) |*grp| grp.ctrl = @splat(0);
        self.size = 0;
        self.provisional_epoch_open = false;
    }

    pub fn collect_all(
        self: *const FpSet128,
        gpa: std.mem.Allocator,
        out: *std.ArrayList(value.Fp128),
    ) error{OutOfMemory}!void {
        assert(self.groups.len == self.group_mask + 1);
        const before = out.items.len;
        try out.ensureUnusedCapacity(gpa, self.size);
        for (self.groups) |*grp| {
            for (0..group_width) |lane| {
                if (grp.ctrl[lane] != 0) out.appendAssumeCapacity(grp.fps[lane]);
            }
        }
        assert(out.items.len == before + self.size);
    }

    pub fn collect_all_pairs(
        self: *const FpSet128,
        gpa: std.mem.Allocator,
        out: *std.ArrayList(disk_store.FpIdPair),
    ) error{OutOfMemory}!void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == self.groups.len * group_width);
        const before = out.items.len;
        try out.ensureUnusedCapacity(gpa, self.size);
        for (self.groups, 0..) |*grp, g| {
            for (0..group_width) |lane| {
                if (grp.ctrl[lane] == 0) continue;
                out.appendAssumeCapacity(.{
                    .fp = grp.fps[lane],
                    .id = self.ids[g * group_width + lane],
                });
            }
        }
        assert(out.items.len == before + self.size);
    }

    pub fn prepare_atomic(
        self: *FpSet128,
        gpa: std.mem.Allocator,
        batch_len: u32,
        wcount: u32,
    ) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 or self.ids.len == self.capacity());
        assert(wcount >= 1);
        assert(wcount <= max_general_workers);
        const guard: usize = @as(usize, wcount) * (atomic_batch_sz + 1);
        const headroom: usize = @min(@as(usize, batch_len) * 2, 131072) + guard;
        while (self.max_load() <= guard * 2 or
            @as(usize, self.size) + headroom >= self.max_load())
        {
            try self.grow(gpa);
        }
        const cap = self.capacity();
        if (self.owner_sids.len != cap) {
            const next = try gpa.alloc(std.atomic.Value(u32), cap);
            @memset(std.mem.sliceAsBytes(next), 0xff);
            if (self.owner_sids.len > 0) gpa.free(self.owner_sids);
            self.owner_sids = next;
        }
        self.atomic_size.store(self.size, .monotonic);
        dst_yield.record_u32(&self.atomic_size.raw, self.size);
        self.provisional_epoch_open = true;
    }

    inline fn atomic_match_in_group(
        self: *FpSet128,
        grp: *const FpGroup,
        g: usize,
        ctrl: [group_width]u8,
        fp: value.Fp128,
        tag: u8,
        sid: u32,
    ) ?AtomicLookupResult {
        assert(g <= self.group_mask);
        assert(tag >= ctrl_present_bit);
        assert((tag & ctrl_level_bit) == 0);
        var hits = match_tag_any_level(ctrl, tag);
        while (hits != 0) {
            const lane: usize = @intCast(@ctz(hits));
            hits &= hits - 1;
            if (grp.fps[lane].eql(fp)) {
                const slot: u32 = @intCast(g * group_width + lane);
                if ((ctrl[lane] & ctrl_level_bit) == 0) {
                    return .{ .old_level = if (self.ids.len > 0) self.ids[slot] else 0 };
                }
                const cur_owner = dst_yield.maybe_stale_u32(
                    .fpset_before_owner_min,
                    &self.owner_sids[slot].raw,
                    self.owner_sids[slot].load(.monotonic),
                );
                if (sid >= cur_owner) {
                    return .{ .cur_level = .{ .slot = slot, .need_stage = false } };
                }
                dst_yield.yield_point(.fpset_before_owner_min);
                const prev = self.owner_sids[slot].fetchMin(sid, .acq_rel);
                return .{ .cur_level = .{ .slot = slot, .need_stage = sid < prev } };
            }
        }
        return null;
    }

    pub fn atomic_lookup(self: *FpSet128, fp: value.Fp128, sid: u32) AtomicLookupResult {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var ctrl = load_ctrl(grp, .acquire);
            while (match_byte(&ctrl, ctrl_claiming) != 0) {
                std.atomic.spinLoopHint();
                ctrl = load_ctrl(grp, .acquire);
            }
            if (self.atomic_match_in_group(grp, g, ctrl, fp, tag, sid)) |hit| return hit;
            if (match_byte(&ctrl, ctrl_empty) != 0) return .miss;
            step += 1;
            if (step > self.group_mask) return .miss;
            g = (g + step) & self.group_mask;
        }
    }

    const atomic_batch_sz: u32 = 128;

    pub fn atomic_insert_level(
        self: *FpSet128,
        fp: value.Fp128,
        sid: u32,
        wcount: u32,
        local_ins: *u32,
    ) AtomicInsertResult {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        assert(wcount >= 1);
        assert(wcount <= max_general_workers);
        const limit = self.max_load();
        const guard: usize = @as(usize, wcount) * (atomic_batch_sz + 1);
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            if (self.atomic_insert_in_group(
                grp,
                g,
                fp,
                tag,
                sid,
                limit,
                guard,
                local_ins,
            )) |res| return res;
            step += 1;
            if (step > self.group_mask) return .table_full;
            g = (g + step) & self.group_mask;
        }
    }

    fn atomic_insert_in_group(
        self: *FpSet128,
        grp: *FpGroup,
        g: usize,
        fp: value.Fp128,
        tag: u8,
        sid: u32,
        limit: usize,
        guard: usize,
        local_ins: *u32,
    ) ?AtomicInsertResult {
        assert(g <= self.group_mask);
        assert(tag >= ctrl_present_bit);
        assert((tag & ctrl_level_bit) == 0);
        while (true) {
            var ctrl = load_ctrl(grp, .acquire);
            while (match_byte(&ctrl, ctrl_claiming) != 0) {
                std.atomic.spinLoopHint();
                ctrl = load_ctrl(grp, .acquire);
            }
            if (self.atomic_match_in_group(grp, g, ctrl, fp, tag, sid)) |hit| {
                return switch (hit) {
                    .old_level => |old_id| .{ .old_level = old_id },
                    .cur_level => |cl| .{ .cur_level = cl },
                    .miss => unreachable,
                };
            }
            const empties = match_byte(&ctrl, ctrl_empty);
            if (empties == 0) return null;
            const seen_sz = dst_yield.maybe_stale_u32_ordered(
                .fpset_cap_guard,
                &self.atomic_size.raw,
                self.atomic_size.load(.monotonic),
                .non_decreasing,
            );
            if (limit <= guard or @as(usize, seen_sz) >= limit - guard) {
                return .table_full;
            }
            const lane: usize = @intCast(@ctz(empties));
            if (@cmpxchgWeak(
                u8,
                &grp.ctrl[lane],
                ctrl_empty,
                ctrl_claiming,
                .acq_rel,
                .acquire,
            ) == null) {
                dst_yield.yield_point(.fpset_after_claim_ctrl);
                const slot: u32 = @intCast(g * group_width + lane);
                grp.fps[lane] = fp;
                self.owner_sids[slot].store(sid, .monotonic);
                local_ins.* += 1;
                if (local_ins.* >= atomic_batch_sz) {
                    dst_yield.yield_point(.fpset_before_batch_flush);
                    const batch = local_ins.*;
                    const old_sz = self.atomic_size.fetchAdd(batch, .monotonic);
                    dst_yield.record_u32(&self.atomic_size.raw, old_sz +% batch);
                    local_ins.* = 0;
                }
                dst_yield.yield_point(.fpset_before_publish_ctrl);
                @atomicStore(u8, &grp.ctrl[lane], tag | ctrl_level_bit, .release);
                return .{ .inserted = slot };
            }
        }
    }

    pub inline fn commit_slot_mode(
        self: *FpSet128,
        slot: u32,
        sid: u32,
        comptime parallel: bool,
    ) bool {
        assert(slot < self.capacity());
        assert(self.owner_sids.len == self.capacity());
        if (parallel) dst_yield.yield_point(.fpset_commit_slot);
        if (self.owner_sids[slot].raw != sid) return false;
        const g: usize = slot / group_width;
        const lane: usize = slot % group_width;
        const c = if (parallel)
            @atomicLoad(u8, &self.groups[g].ctrl[lane], .monotonic)
        else
            self.groups[g].ctrl[lane];
        if ((c & ctrl_level_bit) == 0) return false;
        if (parallel) {
            @atomicStore(u8, &self.groups[g].ctrl[lane], c & ctrl_committed_mask, .monotonic);
        } else {
            self.groups[g].ctrl[lane] = c & ctrl_committed_mask;
            self.size += 1;
            self.provisional_epoch_open = false;
        }
        return true;
    }

    pub fn commit_slot(self: *FpSet128, slot: u32, sid: u32) bool {
        return self.commit_slot_mode(slot, sid, false);
    }

    pub inline fn commit_slot_parallel(self: *FpSet128, slot: u32, sid: u32) bool {
        return self.commit_slot_mode(slot, sid, true);
    }

    pub fn commit_by_fp(self: *FpSet128, fp: value.Fp128, sid: u32) bool {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        return switch (self.probe_slot(fp, tag_byte(fp), true)) {
            .hit => |loc| blk: {
                if ((self.groups[loc.g].ctrl[loc.lane] & ctrl_level_bit) == 0) break :blk false;
                const slot: u32 = @intCast(loc.g * group_width + loc.lane);
                break :blk self.commit_slot(slot, sid);
            },
            .empty, .full => false,
        };
    }

    pub fn commit_or_put(
        self: *FpSet128,
        gpa: std.mem.Allocator,
        fp: value.Fp128,
        sid: u32,
        grew: *bool,
    ) BfsError!bool {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        self.provisional_epoch_open = false;
        const tag = tag_byte(fp);
        switch (self.probe_slot(fp, tag, true)) {
            .hit => |loc| {
                const grp = &self.groups[loc.g];
                if ((grp.ctrl[loc.lane] & ctrl_level_bit) == 0) return false;
                const slot: u32 = @intCast(loc.g * group_width + loc.lane);
                if (self.owner_sids[slot].raw < sid) return false;
                grp.ctrl[loc.lane] &= ctrl_committed_mask;
                self.owner_sids[slot].raw = no_parent;
                self.size += 1;
                return true;
            },
            .empty => |loc| {
                if (self.atomic_size.load(.monotonic) >= self.max_load()) {
                    try self.grow_preserving_level(gpa);
                    grew.* = true;
                    self.place_empty(fp, 0);
                } else {
                    const grp = &self.groups[loc.g];
                    grp.ctrl[loc.lane] = tag;
                    grp.fps[loc.lane] = fp;
                    self.size += 1;
                }
                _ = self.atomic_size.fetchAdd(1, .monotonic);
                return true;
            },
            .full => unreachable,
        }
    }

    pub fn place_empty_level(self: *FpSet128, fp: value.Fp128, owner: u32) void {
        assert(self.owner_sids.len == self.capacity());
        self.place_empty_kind(fp, .owner, owner);
    }

    pub fn grow_preserving_level(self: *FpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0);
        assert(self.owner_sids.len == self.capacity());
        const cap: u64 = @as(u64, self.capacity()) * 2;
        var bigger = try init_mode(gpa, cap, false);
        errdefer bigger.deinit(gpa);
        bigger.owner_sids = try gpa.alloc(std.atomic.Value(u32), bigger.capacity());
        for (bigger.owner_sids) |*sl| sl.* = .init(no_parent);
        for (self.groups, 0..) |*grp, g| {
            for (0..group_width) |lane| {
                const c = grp.ctrl[lane];
                if (c == ctrl_empty) continue;
                if ((c & ctrl_level_bit) != 0) {
                    bigger.place_empty_level(
                        grp.fps[lane],
                        self.owner_sids[g * group_width + lane].raw,
                    );
                } else {
                    bigger.place_empty(grp.fps[lane], 0);
                }
            }
        }
        bigger.atomic_size.store(self.atomic_size.load(.monotonic), .monotonic);
        assert(bigger.size == self.size);
        self.deinit(gpa);
        self.* = bigger;
        self.provisional_epoch_open = false;
    }

    pub fn close_provisional_epoch(self: *FpSet128) void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size <= self.capacity());
        self.provisional_epoch_open = false;
    }

    /// Clears only the exact provisional slots claimed in a pre-commit, no-grow epoch.
    pub fn undo_claimed_slots(self: *FpSet128, slots: []const u32) void {
        assert(self.provisional_epoch_open);
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        for (slots) |slot| {
            assert(slot < self.capacity());
            const g: usize = slot / group_width;
            const lane: usize = slot % group_width;
            assert((self.groups[g].ctrl[lane] & ctrl_level_bit) != 0);
            self.groups[g].ctrl[lane] = ctrl_empty;
            self.owner_sids[slot].raw = no_parent;
        }
    }

    pub fn finish_undo_provisional(self: *FpSet128) void {
        assert(self.provisional_epoch_open);
        assert(self.size <= self.capacity());
        self.atomic_size.store(self.size, .monotonic);
        dst_yield.record_u32(&self.atomic_size.raw, self.size);
        self.provisional_epoch_open = false;
    }

    /// Infallible SIMD in-place strip of provisional lanes during a pre-commit, no-grow epoch.
    /// Keeps `groups`, `ids`, and `owner_sids` intact; committed probe chains remain unbroken.
    pub fn strip_uncommitted_in_place(self: *FpSet128) void {
        assert(self.provisional_epoch_open);
        assert(self.groups.len == self.group_mask + 1);
        const has_owners = self.owner_sids.len == self.capacity();
        const level_mask: @Vector(group_width, u8) = @splat(ctrl_level_bit);
        const zeros: @Vector(group_width, u8) = @splat(0);
        for (self.groups, 0..) |*grp, g| {
            const v: @Vector(group_width, u8) = grp.ctrl;
            var prov: u16 = @bitCast((v & level_mask) != zeros);
            while (prov != 0) {
                const lane: usize = @intCast(@ctz(prov));
                prov &= prov - 1;
                grp.ctrl[lane] = ctrl_empty;
                if (has_owners) self.owner_sids[g * group_width + lane].raw = no_parent;
            }
        }
        self.finish_undo_provisional();
    }

    pub fn strip_uncommitted(self: *FpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        if (self.provisional_epoch_open) {
            self.strip_uncommitted_in_place();
            return;
        }
        const save_ids = self.ids.len != 0;
        assert(!save_ids or self.ids.len == self.capacity());
        const cap: u64 = @intCast(self.capacity());
        var clean = try init_mode(gpa, cap, save_ids);
        errdefer clean.deinit(gpa);
        for (self.groups, 0..) |*grp, g| {
            for (0..group_width) |lane| {
                const c = grp.ctrl[lane];
                if (c >= ctrl_present_bit and (c & ctrl_level_bit) == 0) {
                    const oid = if (save_ids) self.ids[g * group_width + lane] else 0;
                    clean.place_empty(grp.fps[lane], oid);
                }
            }
        }
        assert(clean.size == self.size);
        self.deinit(gpa);
        self.* = clean;
    }
};
