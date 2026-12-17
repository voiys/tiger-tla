//! Tier-2 breadth-first model checker over the general evaluator (`eval.ModelEnv`).
//!
//! Semantics follow TLC (and fasttlc's checker): initial states are counted as generated, a
//! state outside the CONSTRAINT is not stored but its invariants are still checked, invariants
//! are checked on every initial state and on every new successor in generation order, and a
//! violation reports the shortest trace (BFS parents) up to the offending state.
//!
//! Safety searches retain two levels of state values and replay the recorded shortest path.
//! Graph searches keep permanent rows for liveness. The search runs on one worker:
//! the evaluator and the value arenas are single-threaded, so `CheckOptions.workers` is accepted
//! but the search does not split across threads.
const std = @import("std");
const builtin = @import("builtin");
const build_options = @import("build_options");
const ast = @import("ast.zig");
const assert = std.debug.assert;
const types = @import("types.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const por = @import("por.zig");
const spin_barrier = @import("spin_barrier.zig");
const disk_store = @import("disk_store.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const none = value.none;
const no_parent: u32 = std.math.maxInt(u32);
const disk_seen_id: u32 = no_parent - 1;

pub const BfsError = error{OutOfMemory};

pub const TemporalHit = union(enum) {
    violated: struct {
        prop_name: []const u8,
        states: []u32,
        actions: []i32,
    },
    eval_error: []const u8,
};

/// Packed state-row storage returned from `run_general_bfs_packed` when record mode runs packed.
pub const PackedGraph = struct {
    schema: packed_row.PackedSchema = .empty,
    leaves: packed_row.PackedLeafPool = .empty,
    store: packed_row.PackedRowStore = .empty,

    pub const empty: PackedGraph = .{};

    pub fn active(self: *const PackedGraph) bool {
        assert(!self.schema.active or self.schema.total_slots > 0);
        return self.schema.active;
    }

    pub fn deinit(self: *PackedGraph, gpa: std.mem.Allocator) void {
        assert(!self.schema.active or self.schema.total_slots > 0);
        self.store.deinit(gpa);
        self.leaves.deinit(gpa);
        self.schema.deinit(gpa);
        self.* = .empty;
    }

    pub inline fn read_row(
        self: *const PackedGraph,
        s: u32,
        buf: *[packed_row.max_flat_slots]packed_row.LeafId,
    ) []const packed_row.LeafId {
        assert(self.schema.active);
        return self.store.read_row(s, buf);
    }

    pub fn materialize_state(
        self: *const PackedGraph,
        pool: *value.ValuePool,
        s: u32,
        out: *[packed_row.max_vars]ValueId,
    ) value.Error![]const ValueId {
        assert(self.schema.active);
        var buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        const slots = self.store.read_row(s, &buf);
        return materialize_row_buf(&self.schema, &self.leaves, null, pool, slots, out);
    }
};

pub const TemporalHooks = struct {
    ctx: *anyopaque,
    on_init_fn: ?*const fn (
        ctx: *anyopaque,
        state_id: u32,
        row: []const ValueId,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    on_step_fn: ?*const fn (
        ctx: *anyopaque,
        src_id: u32,
        dst_id: u32,
        dst_row: []const ValueId,
        act: i32,
        all_rows: []const ValueId,
        n: u32,
    ) BfsError!?TemporalHit = null,
    periodic_live_fn: ?*const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        all_rows: []const ValueId,
        result: *types.CheckResult,
    ) BfsError!bool = null,
    periodic_live_packed_fn: ?*const fn (
        ctx: *anyopaque,
        graph: *const types.CsrGraph,
        packed_graph: *const PackedGraph,
        result: *types.CheckResult,
    ) BfsError!bool = null,
};

// ==================================================================== fingerprint set

const group_width: usize = 16;
const ctrl_empty: u8 = 0x00;
const ctrl_claiming: u8 = 0x01;
const ctrl_present_bit: u8 = 0x80;
const ctrl_level_bit: u8 = 0x40;
const ctrl_committed_mask: u8 = 0xBF;

const FpGroup = struct {
    ctrl: [group_width]u8 align(16),
    fps: [group_width]value.Fp128,
};

inline fn tag_byte(fp: value.Fp128) u8 {
    const low6: u6 = @truncate(fp.hi >> 58);
    const t: u8 = ctrl_present_bit | @as(u8, low6);
    assert(t >= ctrl_present_bit and t < (ctrl_present_bit | ctrl_level_bit));
    assert((t & 0x3F) == low6);
    return t;
}

inline fn match_byte(ctrl: *const [group_width]u8, needle: u8) u16 {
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

inline fn match_tag_any_level(ctrl: [group_width]u8, tag: u8) u16 {
    assert(tag >= ctrl_present_bit and (tag & ctrl_level_bit) == 0);
    assert(ctrl_committed_mask == ~ctrl_level_bit);
    const v: @Vector(group_width, u8) = ctrl;
    const mask: @Vector(group_width, u8) = @splat(ctrl_committed_mask);
    const target: @Vector(group_width, u8) = @splat(tag);
    return @bitCast((v & mask) == target);
}

inline fn load_ctrl_atomic(grp: *const FpGroup) [group_width]u8 {
    assert(group_width == 16);
    assert(@intFromPtr(&grp.ctrl) % 8 == 0);
    if (comptime builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding) {
        return grp.ctrl;
    }
    const lo_ptr: *const u64 = @ptrCast(@alignCast(&grp.ctrl[0]));
    const hi_ptr: *const u64 = @ptrCast(@alignCast(&grp.ctrl[8]));
    const words: [2]u64 = .{
        @atomicLoad(u64, lo_ptr, .acquire),
        @atomicLoad(u64, hi_ptr, .acquire),
    };
    return @bitCast(words);
}

inline fn load_ctrl_relaxed(grp: *const FpGroup) [group_width]u8 {
    assert(group_width == 16);
    assert(@intFromPtr(&grp.ctrl) % 8 == 0);
    if (comptime builtin.target.cpu.arch == .wasm32 or builtin.target.os.tag == .freestanding) {
        return grp.ctrl;
    }
    const lo_ptr: *const u64 = @ptrCast(@alignCast(&grp.ctrl[0]));
    const hi_ptr: *const u64 = @ptrCast(@alignCast(&grp.ctrl[8]));
    const words: [2]u64 = .{
        @atomicLoad(u64, lo_ptr, .monotonic),
        @atomicLoad(u64, hi_ptr, .monotonic),
    };
    return @bitCast(words);
}

const AtomicCurHit = struct {
    slot: u32,
    need_stage: bool,
};

const AtomicLookupResult = union(enum) {
    old_level: u32,
    cur_level: AtomicCurHit,
    miss,
};

const AtomicInsertResult = union(enum) {
    inserted: u32,
    old_level: u32,
    cur_level: AtomicCurHit,
    table_full,
};

/// Cache-line 16-slot SIMD-tagged open-addressing 128-bit fingerprint set.
/// `ctrl == 0x00`: empty, `0x01`: claiming (lock-free insert), `0x80|tag6`: committed,
/// `0xC0|tag6`: current-level concurrent insert. `Fp128.zero` is a valid key.
pub const FpSet128 = struct {
    groups: []FpGroup,
    ids: []u32,
    owner_sids: []std.atomic.Value(u32) = &.{},
    group_mask: usize,
    size: u32,
    table_grows: u32 = 0,
    _pad_atomic: [std.atomic.cache_line]u8 = undefined,
    atomic_size: std.atomic.Value(u32) = .init(0),
    _pad_atomic_tail: [std.atomic.cache_line]u8 = undefined,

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

    fn init_mode(gpa: std.mem.Allocator, cap: u64, save_ids: bool) BfsError!FpSet128 {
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
            assert(self.ids.len == 0 and self.owner_sids.len == 0);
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
    }

    fn capacity(self: *const FpSet128) usize {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.groups.len >= 1);
        return self.groups.len * group_width;
    }

    fn allocated_bytes(self: *const FpSet128) u64 {
        assert(self.groups.len == 0 or self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 or self.ids.len == self.groups.len * group_width);
        return @as(u64, self.groups.len) * @sizeOf(FpGroup) +
            @as(u64, self.ids.len) * @sizeOf(u32) +
            @as(u64, self.owner_sids.len) * @sizeOf(std.atomic.Value(u32));
    }

    fn max_load(self: *const FpSet128) usize {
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

    pub fn get(self: *const FpSet128, fp: value.Fp128) ?u32 {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        const save_ids = self.ids.len != 0;
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var hits = match_byte(&grp.ctrl, tag);
            while (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                hits &= hits - 1;
                if (grp.fps[lane].eql(fp)) {
                    return if (save_ids) self.ids[g * group_width + lane] else 0;
                }
            }
            if (match_byte(&grp.ctrl, 0) != 0) return null;
            step += 1;
            if (step > self.group_mask) return null;
            g = (g + step) & self.group_mask;
        }
    }

    /// Inserts `(fp, id)` if `fp` is not present; returns existing ID (or 0 without IDs) on hit.
    pub fn put(self: *FpSet128, gpa: std.mem.Allocator, fp: value.Fp128, id: u32) BfsError!?u32 {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.size < self.capacity());
        const save_ids = self.ids.len != 0;
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var hits = match_byte(&grp.ctrl, tag);
            while (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                hits &= hits - 1;
                if (grp.fps[lane].eql(fp)) {
                    return if (save_ids) self.ids[g * group_width + lane] else 0;
                }
            }
            const empties = match_byte(&grp.ctrl, 0);
            if (empties != 0) {
                if (self.size >= self.max_load()) {
                    try self.grow(gpa);
                    self.place_empty(fp, id);
                } else {
                    const lane: usize = @intCast(@ctz(empties));
                    grp.ctrl[lane] = tag;
                    grp.fps[lane] = fp;
                    if (save_ids) self.ids[g * group_width + lane] = id;
                    self.size += 1;
                }
                return null;
            }
            step += 1;
            assert(step <= self.group_mask);
            g = (g + step) & self.group_mask;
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

    fn place_empty(self: *FpSet128, fp: value.Fp128, id: u32) void {
        assert(self.size < self.capacity());
        const save_ids = self.ids.len != 0;
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            const empties = match_byte(&grp.ctrl, 0);
            if (empties != 0) {
                const lane: usize = @intCast(@ctz(empties));
                grp.ctrl[lane] = tag;
                grp.fps[lane] = fp;
                if (save_ids) self.ids[g * group_width + lane] = id;
                self.size += 1;
                return;
            }
            step += 1;
            assert(step <= self.group_mask);
            g = (g + step) & self.group_mask;
        }
    }

    fn grow(self: *FpSet128, gpa: std.mem.Allocator) BfsError!void {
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
        assert(self.capacity() == cap);
    }

    pub fn clear(self: *FpSet128) void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.groups.len >= 1);
        for (self.groups) |*grp| grp.ctrl = @splat(0);
        self.size = 0;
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

    fn prepare_atomic(
        self: *FpSet128,
        gpa: std.mem.Allocator,
        batch_len: u32,
    ) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 or self.ids.len == self.capacity());
        const guard: usize = max_general_workers * (atomic_batch_sz + 1);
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
        assert(tag >= ctrl_present_bit and (tag & ctrl_level_bit) == 0);
        var hits = match_tag_any_level(ctrl, tag);
        while (hits != 0) {
            const lane: usize = @intCast(@ctz(hits));
            hits &= hits - 1;
            if (grp.fps[lane].eql(fp)) {
                const slot: u32 = @intCast(g * group_width + lane);
                if ((ctrl[lane] & ctrl_level_bit) == 0) {
                    return .{ .old_level = if (self.ids.len > 0) self.ids[slot] else 0 };
                }
                const cur_owner = self.owner_sids[slot].load(.monotonic);
                if (sid >= cur_owner) {
                    return .{ .cur_level = .{ .slot = slot, .need_stage = false } };
                }
                const prev = self.owner_sids[slot].fetchMin(sid, .acq_rel);
                return .{ .cur_level = .{ .slot = slot, .need_stage = sid < prev } };
            }
        }
        return null;
    }

    fn atomic_lookup(self: *FpSet128, fp: value.Fp128, sid: u32) AtomicLookupResult {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var ctrl = load_ctrl_atomic(grp);
            while (match_byte(&ctrl, ctrl_claiming) != 0) {
                std.atomic.spinLoopHint();
                ctrl = load_ctrl_atomic(grp);
            }
            if (self.atomic_match_in_group(grp, g, ctrl, fp, tag, sid)) |hit| return hit;
            if (match_byte(&ctrl, ctrl_empty) != 0) return .miss;
            step += 1;
            if (step > self.group_mask) return .miss;
            g = (g + step) & self.group_mask;
        }
    }

    const atomic_batch_sz: u32 = 128;

    fn atomic_insert_level(
        self: *FpSet128,
        fp: value.Fp128,
        sid: u32,
        local_ins: *u32,
    ) AtomicInsertResult {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        const limit = self.max_load();
        const guard: usize = max_general_workers * (atomic_batch_sz + 1);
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
        assert(tag >= ctrl_present_bit and (tag & ctrl_level_bit) == 0);
        while (true) {
            var ctrl = load_ctrl_atomic(grp);
            while (match_byte(&ctrl, ctrl_claiming) != 0) {
                std.atomic.spinLoopHint();
                ctrl = load_ctrl_atomic(grp);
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
            if (limit <= guard or @as(usize, self.atomic_size.load(.monotonic)) >= limit - guard) {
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
                const slot: u32 = @intCast(g * group_width + lane);
                grp.fps[lane] = fp;
                self.owner_sids[slot].store(sid, .monotonic);
                local_ins.* += 1;
                if (local_ins.* >= atomic_batch_sz) {
                    _ = self.atomic_size.fetchAdd(local_ins.*, .monotonic);
                    local_ins.* = 0;
                }
                @atomicStore(u8, &grp.ctrl[lane], tag | ctrl_level_bit, .release);
                return .{ .inserted = slot };
            }
        }
    }

    fn commit_slot(self: *FpSet128, slot: u32, sid: u32) bool {
        assert(slot < self.capacity());
        assert(self.owner_sids.len == self.capacity());
        if (self.owner_sids[slot].raw != sid) return false;
        const g: usize = slot / group_width;
        const lane: usize = slot % group_width;
        if ((self.groups[g].ctrl[lane] & ctrl_level_bit) == 0) return false;
        self.groups[g].ctrl[lane] &= ctrl_committed_mask;
        self.size += 1;
        return true;
    }

    inline fn commit_slot_parallel(self: *FpSet128, slot: u32, sid: u32) bool {
        assert(slot < self.capacity());
        assert(self.owner_sids.len == self.capacity());
        if (self.owner_sids[slot].raw != sid) return false;
        const g: usize = slot / group_width;
        const lane: usize = slot % group_width;
        const c = @atomicLoad(u8, &self.groups[g].ctrl[lane], .monotonic);
        if ((c & ctrl_level_bit) == 0) return false;
        @atomicStore(u8, &self.groups[g].ctrl[lane], c & ctrl_committed_mask, .monotonic);
        return true;
    }

    fn commit_by_fp(self: *FpSet128, fp: value.Fp128, sid: u32) bool {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var hits = match_tag_any_level(grp.ctrl, tag);
            while (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                hits &= hits - 1;
                if (grp.fps[lane].eql(fp)) {
                    if ((grp.ctrl[lane] & ctrl_level_bit) == 0) return false;
                    const slot: u32 = @intCast(g * group_width + lane);
                    return self.commit_slot(slot, sid);
                }
            }
            if (match_byte(&grp.ctrl, ctrl_empty) != 0) return false;
            step += 1;
            if (step > self.group_mask) return false;
            g = (g + step) & self.group_mask;
        }
    }

    fn commit_or_put(
        self: *FpSet128,
        gpa: std.mem.Allocator,
        fp: value.Fp128,
        sid: u32,
        grew: *bool,
    ) BfsError!bool {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.owner_sids.len == self.capacity());
        const tag = tag_byte(fp);
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            var hits = match_tag_any_level(grp.ctrl, tag);
            while (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                hits &= hits - 1;
                if (grp.fps[lane].eql(fp)) {
                    if ((grp.ctrl[lane] & ctrl_level_bit) == 0) return false;
                    const slot: u32 = @intCast(g * group_width + lane);
                    if (self.owner_sids[slot].raw < sid) return false;
                    grp.ctrl[lane] &= ctrl_committed_mask;
                    self.owner_sids[slot].raw = no_parent;
                    self.size += 1;
                    return true;
                }
            }
            const empties = match_byte(&grp.ctrl, ctrl_empty);
            if (empties != 0) {
                if (self.atomic_size.load(.monotonic) >= self.max_load()) {
                    try self.grow_preserving_level(gpa);
                    grew.* = true;
                    self.place_empty(fp, 0);
                } else {
                    const lane: usize = @intCast(@ctz(empties));
                    grp.ctrl[lane] = tag;
                    grp.fps[lane] = fp;
                    self.size += 1;
                }
                _ = self.atomic_size.fetchAdd(1, .monotonic);
                return true;
            }
            step += 1;
            assert(step <= self.group_mask);
            g = (g + step) & self.group_mask;
        }
    }

    fn place_empty_level(self: *FpSet128, fp: value.Fp128, owner: u32) void {
        assert(self.owner_sids.len == self.capacity());
        assert(self.size < self.capacity());
        const tag = tag_byte(fp) | ctrl_level_bit;
        var g: usize = @intCast(fp.lo & self.group_mask);
        var step: usize = 0;
        while (true) {
            const grp = &self.groups[g];
            const empties = match_byte(&grp.ctrl, ctrl_empty);
            if (empties != 0) {
                const lane: usize = @intCast(@ctz(empties));
                grp.ctrl[lane] = tag;
                grp.fps[lane] = fp;
                self.owner_sids[g * group_width + lane].raw = owner;
                return;
            }
            step += 1;
            assert(step <= self.group_mask);
            g = (g + step) & self.group_mask;
        }
    }

    fn grow_preserving_level(self: *FpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
        assert(self.ids.len == 0 and self.owner_sids.len == self.capacity());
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
    }

    fn strip_uncommitted(self: *FpSet128, gpa: std.mem.Allocator) BfsError!void {
        assert(self.groups.len == self.group_mask + 1);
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

const FastFpBucket = struct {
    fps: [4]value.Fp128 = @splat(value.Fp128.zero),
};

comptime {
    assert(@sizeOf(FastFpBucket) == 64);
}

/// Single-cache-line 4-way open-addressing 128-bit fingerprint set for serial packed BFS.
/// Each bucket is one 64-byte cache line with zero separate ctrl array (1 DRAM fetch/probe).
const FastFpSet128 = struct {
    buckets: []align(64) FastFpBucket = &.{},
    mask: usize = 0,
    size: u32 = 0,
    mmap_len: usize = 0,
    has_zero: bool = false,
    table_grows: u32 = 0,

    const can_mmap = builtin.target.os.tag == .linux or builtin.target.os.tag == .macos;

    fn init(gpa: std.mem.Allocator, cap: u64) BfsError!FastFpSet128 {
        assert(std.math.isPowerOfTwo(cap) and cap >= 16);
        const nb_u64 = cap / 4;
        if (nb_u64 > std.math.maxInt(usize) / @sizeOf(FastFpBucket)) return error.OutOfMemory;
        const nb: usize = @intCast(nb_u64);
        assert(nb >= 4 and @as(u64, nb) * 4 == cap);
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

    fn deinit(self: *FastFpSet128, gpa: std.mem.Allocator) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        self.free_buckets(gpa);
        self.* = .{};
    }

    inline fn max_load(self: *const FastFpSet128) u32 {
        assert(self.buckets.len > 0 and self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return @intCast(self.buckets.len * 3);
    }

    inline fn count(self: *const FastFpSet128) u32 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return self.size + @intFromBool(self.has_zero);
    }

    fn clear(self: *FastFpSet128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (self.buckets.len > 0) @memset(self.buckets, .{});
        self.size = 0;
        self.has_zero = false;
        assert(self.count() == 0);
    }

    inline fn contains(self: *const FastFpSet128, fp: value.Fp128) bool {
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

    inline fn prefetch(self: *const FastFpSet128, fp: value.Fp128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if ((fp.lo == 0 and fp.hi == 0) or self.buckets.len == 0) return;
        const b: usize = @intCast(fp.lo & self.mask);
        @prefetch(&self.buckets[b], .{ .rw = .read, .locality = 0 });
    }

    /// Inserts `fp`. Returns `true` if already present, `false` if newly inserted.
    inline fn put(self: *FastFpSet128, gpa: std.mem.Allocator, fp: value.Fp128) BfsError!bool {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (fp.lo == 0 and fp.hi == 0) {
            const hit = self.has_zero;
            self.has_zero = true;
            return hit;
        }
        if (self.buckets.len == 0) try self.ensureTotalCapacity(gpa, 16);
        assert(self.buckets.len > 0 and self.size < self.buckets.len * 4);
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
    inline fn insert(self: *FastFpSet128, gpa: std.mem.Allocator, fp: value.Fp128) BfsError!bool {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return !(try self.put(gpa, fp));
    }

    fn place_empty(self: *FastFpSet128, fp: value.Fp128) void {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        if (fp.lo == 0 and fp.hi == 0) {
            self.has_zero = true;
            return;
        }
        assert(self.buckets.len > 0 and self.size < self.buckets.len * 4);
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
        assert(std.math.isPowerOfTwo(new_cap) and new_cap >= 16);
        assert(self.size < new_cap);
        var next = try FastFpSet128.init(gpa, new_cap);
        errdefer next.deinit(gpa);
        next.has_zero = self.has_zero;
        for (self.buckets) |*bkt| {
            for (bkt.fps) |e| {
                if (e.lo != 0 or e.hi != 0) next.place_empty(e);
            }
        }
        assert(next.size == self.size and next.has_zero == self.has_zero);
        self.free_buckets(gpa);
        self.* = next;
    }

    fn ensureTotalCapacity(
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
        assert(self.buckets.len == self.mask + 1 and self.buckets.len >= 4);
        assert(self.size <= self.buckets.len * 4);
        const cur_cap: u64 = @as(u64, self.buckets.len) * 4;
        if (cur_cap > std.math.maxInt(u64) / 2) return error.OutOfMemory;
        try self.rehash_to(gpa, cur_cap * 2);
        self.table_grows += 1;
    }

    fn allocated_bytes(self: *const FastFpSet128) u64 {
        assert(self.buckets.len == 0 or self.buckets.len == self.mask + 1);
        assert(self.size <= self.buckets.len * 4);
        return @as(u64, self.buckets.len) * @sizeOf(FastFpBucket);
    }
};

pub const FpSet = FpSet128;

// ==================================================================== state fingerprints

fn mix64(x0: u64) u64 {
    const mult_a: u64 = 0xBF58_476D_1CE4_E5B9;
    const mult_b: u64 = 0x94D0_49BB_1331_11EB;
    comptime {
        assert(mult_a & 1 == 1);
        assert(mult_b & 1 == 1);
    }
    var x = x0;
    x ^= x >> 30;
    x *%= mult_a;
    x ^= x >> 27;
    x *%= mult_b;
    return x ^ (x >> 31);
}

fn mix64_b(x0: u64) u64 {
    const mult_a: u64 = 0xD6E8_FEB8_6659_FD93;
    const mult_b: u64 = 0xA076_1D64_78BD_642F;
    comptime {
        assert(mult_a & 1 == 1);
        assert(mult_b & 1 == 1);
    }
    var x = x0;
    x ^= x >> 32;
    x *%= mult_a;
    x ^= x >> 29;
    x *%= mult_b;
    return x ^ (x >> 32);
}

fn var_term128(i: u32, vfp: value.Fp128) value.Fp128 {
    assert(i < std.math.maxInt(u32));
    assert(!vfp.is_zero());
    const idx: u64 = @as(u64, i) + 1;
    return .{
        .lo = mix64(vfp.lo ^ (idx *% 0x9E37_79B9_7F4A_7C15)),
        .hi = mix64_b(vfp.hi ^ (idx *% 0x517C_C1B7_2722_0A95)),
    };
}

inline fn fp128_to_u128(fp: value.Fp128) u128 {
    comptime assert(@sizeOf(value.Fp128) == @sizeOf(u128));
    comptime assert(@bitSizeOf(u64) * 2 == @bitSizeOf(u128));
    return (@as(u128, fp.hi) << 64) | @as(u128, fp.lo);
}

inline fn fp128_from_u128(v: u128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == @sizeOf(u128));
    comptime assert(@bitSizeOf(u64) * 2 == @bitSizeOf(u128));
    return .{ .lo = @truncate(v), .hi = @truncate(v >> 64) };
}

inline fn fp128_add(a: value.Fp128, b: value.Fp128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == 16);
    comptime assert(@bitSizeOf(u128) == 128);
    return fp128_from_u128(fp128_to_u128(a) +% fp128_to_u128(b));
}

inline fn fp128_delta(acc: value.Fp128, old_t: value.Fp128, new_t: value.Fp128) value.Fp128 {
    comptime assert(@sizeOf(value.Fp128) == 16);
    comptime assert(@bitSizeOf(u128) == 128);
    return fp128_from_u128(fp128_to_u128(acc) -% fp128_to_u128(old_t) +% fp128_to_u128(new_t));
}

fn mix128(acc: value.Fp128) value.Fp128 {
    const seed_a: u64 = 0x243F_6A88_85A3_08D3;
    const seed_b: u64 = 0x1319_8A2E_0370_7344;
    comptime {
        assert(seed_a != seed_b);
        assert(seed_a != 0 and seed_b != 0);
    }
    const a = mix64(acc.lo ^ seed_a);
    const b = mix64_b(acc.hi ^ seed_b);
    const u = a ^ std.math.rotl(u64, b, 29);
    const v = b ^ std.math.rotl(u64, u, 37);
    return .{ .lo = mix64(u), .hi = mix64_b(v) };
}

// ==================================================================== the checker

const Failure = struct {
    status: types.CheckStatus,
    name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    /// state ids of the trace (the last one may be `trace_extra` instead)
    trace_to: u32 = no_parent,
    /// a successor that is not (or not yet) stored, appended after `trace_to`
    extra_row: ?[]const ValueId = null,
    extra_act: i32 = -1,
    queue_adjust: u64 = 0,
    /// TLC's error code for an evaluation error (`eval_code_invariant`/`eval_code_spec`), or 0.
    eval_code: u16 = 0,
    /// the evaluation error happened on a state outside the model
    eval_nested: bool = false,
    initial_violation: bool = false,
    safety_temporal: bool = false,
    /// Pre-formatted trace from an on-the-fly safety temporal monitor or periodic liveness check.
    custom_trace: ?[]const u8 = null,
    periodic_result: ?types.CheckResult = null,
    /// Violated invariant index for Mode B unreduced trace verification.
    violated_inv_idx: u32 = invalid,
};

const PermMap = std.AutoHashMapUnmanaged(u32, u32);
const max_flat_sym: usize = 32;

const FlatPerm = struct {
    from_id: [max_flat_sym]ValueId = @splat(none),
    to_id: [max_flat_sym]ValueId = @splat(none),
    len: u8 = 0,
};

fn try_sort_model_pairs(
    pool: *const value.ValuePool,
    keys: []ValueId,
    vals: []ValueId,
) bool {
    assert(keys.len == vals.len);
    assert(pool.empty_set != none);
    if (keys.len == 0 or keys.len > 16) return false;
    const first = pool.get(keys[0]);
    if (first.tag != .model_v) return false;
    const mt = first.b;
    var str_ids: [16]u32 = undefined;
    str_ids[0] = first.a;
    for (keys[1..], 1..) |k, idx| {
        const e = pool.get(k);
        if (e.tag != .model_v or e.b != mt) return false;
        str_ids[idx] = e.a;
    }
    var i: usize = 1;
    while (i < keys.len) : (i += 1) {
        const ks = str_ids[i];
        const kv = keys[i];
        const vv = vals[i];
        var j = i;
        while (j > 0 and str_ids[j - 1] > ks) : (j -= 1) {
            str_ids[j] = str_ids[j - 1];
            keys[j] = keys[j - 1];
            vals[j] = vals[j - 1];
        }
        str_ids[j] = ks;
        keys[j] = kv;
        vals[j] = vv;
    }
    return true;
}

fn try_sort_model_set(pool: *const value.ValuePool, vals: []ValueId) bool {
    assert(pool.empty_set != none);
    assert(vals.len <= std.math.maxInt(u32));
    if (vals.len == 0 or vals.len > 16) return false;
    const first = pool.get(vals[0]);
    if (first.tag != .model_v) return false;
    const mt = first.b;
    var str_ids: [16]u32 = undefined;
    str_ids[0] = first.a;
    for (vals[1..], 1..) |v, idx| {
        const e = pool.get(v);
        if (e.tag != .model_v or e.b != mt) return false;
        str_ids[idx] = e.a;
    }
    var i: usize = 1;
    while (i < vals.len) : (i += 1) {
        const vs = str_ids[i];
        const vv = vals[i];
        var j = i;
        while (j > 0 and str_ids[j - 1] > vs) : (j -= 1) {
            str_ids[j] = str_ids[j - 1];
            vals[j] = vals[j - 1];
        }
        str_ids[j] = vs;
        vals[j] = vv;
    }
    return true;
}

const sym_group_max: usize = 1 << 16;
const direct_sym_threshold: u64 = 1;
const max_sym_blocks: usize = 8;
const max_sym_elems: usize = 64;

const SymElemRef = struct {
    block: u8,
    idx: u8,
};

const SymCell = struct {
    block: u8,
    src: u64,
    dst: u64,
};

const SymUndo = struct {
    ci: u8,
    prev: SymCell,
};

const SymRel = enum(u8) { eq, lt };

const SymFrame = struct {
    k: u32,
    rel: SymRel,
    branch_ci: u8,
    branch_u: u8,
    rem_dst: u64,
    undo_base: u32,
    cell_count_base: u8,
    child_undo_base: u32,
    child_cell_count: u8,
};

const SymBranch = struct {
    ci: u8,
    u: u8,
};

const RefineResult = union(enum) {
    invariant,
    resolved,
    need_branch: SymBranch,
};

fn sat_factorial(n: usize) u64 {
    assert(n <= max_sym_elems);
    assert(direct_sym_threshold >= 1);
    var acc: u64 = 1;
    var k: u64 = 2;
    while (k <= n) : (k += 1) acc = acc *| k;
    return acc;
}

fn low_bits(mask: u64, count: u32) u64 {
    assert(@popCount(mask) >= count);
    assert(count <= 64);
    var rem = mask;
    var out: u64 = 0;
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const bit = rem & (~rem +% 1);
        out |= bit;
        rem ^= bit;
    }
    assert(@popCount(out) == count);
    return out;
}

fn block_full_mask(len: u8) u64 {
    assert(len >= 1 and len <= 64);
    const full: u64 = if (len == 64) std.math.maxInt(u64) else (@as(u64, 1) << @intCast(len)) - 1;
    assert(@popCount(full) == len);
    return full;
}

const max_flat_nodes: usize = 4096;
const max_perm_cells: usize = 8;
const direct_fp_salt_lo: u64 = 0xD1AE_C759_4D00_0001;
const direct_fp_salt_hi: u64 = 0x594D_4650_5341_4C54;

const FlatKind = enum(u8) {
    const_val,
    sym_elem,
    tuple,
    record,
    set_enum,
    fcn,
};

const FlatNode = struct {
    kind: FlatKind,
    elem_idx: u8 = 0,
    child_start: u32 = 0,
    child_len: u32 = 0,
    meta_start: u32 = 0,
    fp: value.Fp128 = .zero,
};

const BuildFrame = struct {
    id: ValueId,
    expanded: bool = false,
    node_base: u32 = 0,
    child_base: u32 = 0,
    meta_base: u32 = 0,
    out_base: u32 = 0,
    child_count: u32 = 0,
};

const PermCell = struct {
    block: u8,
    len: u8,
    dst_start: u8,
    src: [5]u8 = undefined,
};

const max_small_group: usize = 48;
const max_small_elems: usize = 10;
const orbit_cache_size: usize = 8192;
const orbit_cache_mask: usize = orbit_cache_size - 1;
const orbit_sym_tag: u32 = 0x8000_0000;

inline fn pad_group_m(m: usize) usize {
    assert(m >= 2 and m <= max_small_group);
    const mp = (m + 3) & ~@as(usize, 3);
    assert(mp >= m and mp <= max_small_group);
    return mp;
}

const PackedOrbFrame = struct {
    node_idx: u16,
    slot_base: u16,
    next_child: u16 = 0,
    res_base: u32,
    fp_base: u32,
};

const PackedOrbSrc = enum(u8) {
    const_fp,
    sym_elem,
    global_leaf,
    local_leaf,
    ephem_leaf,
    tmp_stk,
};

const PackedOrbRes = struct {
    src: PackedOrbSrc,
    const_fp: value.Fp128 = .zero,
    off: u32 = 0,
};

const PackedOrbitDelta = struct {
    fp: value.Fp128,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask = packed_row.slot_mask_empty,
};

/// Precomputed schema & global-leaf symmetry orbit table for packed-row BFS (`|G| <= 48`).
const PackedSymPlan = struct {
    const max_slot_orb: usize = 8;

    active: bool = false,
    m: u8 = 0,
    node_meta_off: []u32 = &.{},
    key_is_sym: []bool = &.{},
    key_fps: []value.Fp128 = &.{},
    univ_off: []u32 = &.{},
    univ_has_sym: []bool = &.{},
    univ_is_sym: []bool = &.{},
    univ_fps: []value.Fp128 = &.{},
    empty_set_fp: value.Fp128 = .zero,
    leaf_orbs: std.ArrayList(OrbRes) = .empty,
    leaf_sym_fps: std.ArrayList(value.Fp128) = .empty,
    leaf_pm_lo: std.ArrayList(u64) = .empty,
    leaf_pm_hi: std.ArrayList(u64) = .empty,
    synced_leaves: u32 = 0,
    flat_active: bool = false,
    m_pad: u8 = 0,
    slot_perm_lo: []u64 = &.{},
    slot_perm_hi: []u64 = &.{},
    slot_fixed: [packed_row.max_flat_slots]bool = @splat(false),
    slot_orb_k: [packed_row.max_flat_slots]u8 = @splat(0),
    slot_orb_off: [packed_row.max_flat_slots]u16 = @splat(0),
    slot_orb_basis: []value.Fp128 = &.{},
    slot_orb_idx: []u8 = &.{},
    slot_basis: [packed_row.max_flat_slots]value.Fp128 = @splat(value.Fp128.zero),
    raw_slot_ui: [packed_row.max_flat_slots]u8 = @splat(0),
    raw_slot_word: [packed_row.max_flat_slots]u8 = @splat(0),
    bit_perm_lo: []u64 = &.{},
    bit_perm_hi: []u64 = &.{},

    fn deinit(self: *PackedSymPlan, gpa: std.mem.Allocator) void {
        assert(self.m <= max_small_group);
        assert(self.synced_leaves <= self.leaf_orbs.items.len);
        if (self.node_meta_off.len > 0) gpa.free(self.node_meta_off);
        if (self.key_is_sym.len > 0) gpa.free(self.key_is_sym);
        if (self.key_fps.len > 0) gpa.free(self.key_fps);
        if (self.univ_off.len > 0) gpa.free(self.univ_off);
        if (self.univ_has_sym.len > 0) gpa.free(self.univ_has_sym);
        if (self.univ_is_sym.len > 0) gpa.free(self.univ_is_sym);
        if (self.univ_fps.len > 0) gpa.free(self.univ_fps);
        if (self.slot_perm_lo.len > 0) gpa.free(self.slot_perm_lo);
        if (self.slot_perm_hi.len > 0) gpa.free(self.slot_perm_hi);
        if (self.slot_orb_basis.len > 0) gpa.free(self.slot_orb_basis);
        if (self.slot_orb_idx.len > 0) gpa.free(self.slot_orb_idx);
        if (self.bit_perm_lo.len > 0) gpa.free(self.bit_perm_lo);
        if (self.bit_perm_hi.len > 0) gpa.free(self.bit_perm_hi);
        self.leaf_orbs.deinit(gpa);
        self.leaf_sym_fps.deinit(gpa);
        self.leaf_pm_lo.deinit(gpa);
        self.leaf_pm_hi.deinit(gpa);
        self.* = .{};
    }

    fn init(
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        dsym: *DirectSym,
        pool: *value.ValuePool,
    ) value.Error!PackedSymPlan {
        assert(schema.active and dsym.small_m >= 2 and dsym.small_m <= max_small_group);
        try dsym.ensure_orbit_cache(gpa);
        const m: usize = dsym.small_m;
        const empty_fp = try Checker.fingerprint_value(pool, pool.empty_set);
        const node_meta_off = try gpa.alloc(u32, schema.nodes.len);
        errdefer gpa.free(node_meta_off);
        @memset(node_meta_off, 0);
        var key_is_sym: std.ArrayList(bool) = .empty;
        errdefer key_is_sym.deinit(gpa);
        var key_fps: std.ArrayList(value.Fp128) = .empty;
        errdefer key_fps.deinit(gpa);
        for (schema.nodes, 0..) |nd, ni| {
            if (nd.kind != .fixed_fcn) continue;
            node_meta_off[ni] = @intCast(key_is_sym.items.len);
            for (0..nd.len) |c| {
                const kv = try schema.slot_key_val(pool, @intCast(ni), @intCast(c));
                const orb = (try dsym.orb_eval_value(gpa, pool, kv)) orelse {
                    gpa.free(node_meta_off);
                    key_is_sym.deinit(gpa);
                    key_fps.deinit(gpa);
                    return .{};
                };
                try append_orb_entry(gpa, dsym, orb, m, &key_is_sym, &key_fps);
            }
        }
        return init_univs(
            gpa,
            schema,
            dsym,
            pool,
            empty_fp,
            node_meta_off,
            &key_is_sym,
            &key_fps,
        );
    }

    fn init_univs(
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        dsym: *DirectSym,
        pool: *value.ValuePool,
        empty_fp: value.Fp128,
        node_meta_off: []u32,
        key_is_sym: *std.ArrayList(bool),
        key_fps: *std.ArrayList(value.Fp128),
    ) value.Error!PackedSymPlan {
        assert(dsym.small_m >= 2 and dsym.small_m <= max_small_group);
        const m: usize = dsym.small_m;
        const univ_off = try gpa.alloc(u32, schema.bitset_univs.len);
        errdefer gpa.free(univ_off);
        const univ_has_sym = try gpa.alloc(bool, schema.bitset_univs.len);
        errdefer gpa.free(univ_has_sym);
        var univ_is_sym: std.ArrayList(bool) = .empty;
        errdefer univ_is_sym.deinit(gpa);
        var univ_fps: std.ArrayList(value.Fp128) = .empty;
        errdefer univ_fps.deinit(gpa);
        for (schema.bitset_univs, 0..) |bu, ui| {
            univ_off[ui] = @intCast(univ_is_sym.items.len);
            var any_u = false;
            for (bu.elems) |ev| {
                const orb = (try dsym.orb_eval_value(gpa, pool, ev)) orelse {
                    gpa.free(node_meta_off);
                    key_is_sym.deinit(gpa);
                    key_fps.deinit(gpa);
                    gpa.free(univ_off);
                    gpa.free(univ_has_sym);
                    univ_is_sym.deinit(gpa);
                    univ_fps.deinit(gpa);
                    return .{};
                };
                if (orb.is_sym) any_u = true;
                try append_orb_entry(gpa, dsym, orb, m, &univ_is_sym, &univ_fps);
            }
            univ_has_sym[ui] = any_u;
        }
        const kis = try key_is_sym.toOwnedSlice(gpa);
        errdefer gpa.free(kis);
        const kfps = try key_fps.toOwnedSlice(gpa);
        errdefer gpa.free(kfps);
        const uis = try univ_is_sym.toOwnedSlice(gpa);
        errdefer gpa.free(uis);
        const ufps = try univ_fps.toOwnedSlice(gpa);
        errdefer gpa.free(ufps);
        var plan: PackedSymPlan = .{
            .active = true,
            .m = dsym.small_m,
            .node_meta_off = node_meta_off,
            .key_is_sym = kis,
            .key_fps = kfps,
            .univ_off = univ_off,
            .univ_has_sym = univ_has_sym,
            .univ_is_sym = uis,
            .univ_fps = ufps,
            .empty_set_fp = empty_fp,
        };
        try plan.init_flat_perm(gpa, schema);
        return plan;
    }

    fn match_orbit_bijection(
        is_sym: []const bool,
        fps: []const value.Fp128,
        m: usize,
        out_perm: []u16,
    ) bool {
        const n = is_sym.len;
        assert(m >= 2 and m <= max_small_group);
        assert(fps.len == n * m and out_perm.len == n * m);
        if (n == 0 or n > packed_row.max_bitset_elems) return false;
        for (0..n) |i| {
            const fi = fps[i * m];
            for (i + 1..n) |j| if (fi.eql(fps[j * m])) return false;
        }
        var seen: [packed_row.max_bitset_elems]u8 = undefined;
        for (0..m) |p| {
            @memset(seen[0..n], 0);
            for (0..n) |c| {
                const dst: usize = if (!is_sym[c]) c else blk: {
                    const target = fps[c * m + p];
                    var found: usize = n;
                    for (0..n) |j| {
                        if (fps[j * m].eql(target)) {
                            found = j;
                            break;
                        }
                    }
                    if (found == n) return false;
                    break :blk found;
                };
                if (seen[dst] != 0) return false;
                seen[dst] = 1;
                out_perm[c * m + p] = @intCast(dst);
            }
            if (p == 0) {
                for (0..n) |c| if (out_perm[c * m] != c) return false;
            }
        }
        return true;
    }

    const FlatWalkFrame = struct {
        node_idx: u16,
        src_base: u16,
        dst_base: [max_small_group]u16,
    };

    fn walk_flat_fcn(
        self: *const PackedSymPlan,
        schema: *const packed_row.PackedSchema,
        fr: FlatWalkFrame,
        nd: packed_row.ShapeNode,
        kperm: *[packed_row.max_dom_len * max_small_group]u16,
        stk: *[packed_row.max_flat_slots]FlatWalkFrame,
        sp: *usize,
    ) bool {
        const m: usize = self.m;
        assert(nd.kind == .fixed_fcn and m >= 2 and m <= max_small_group);
        if (nd.len > packed_row.max_dom_len or sp.* + nd.len > stk.len) return false;
        const ko = self.node_meta_off[fr.node_idx];
        const kp = kperm[0 .. @as(usize, nd.len) * m];
        if (!match_orbit_bijection(
            self.key_is_sym[ko..][0..nd.len],
            self.key_fps[ko * m ..][0 .. @as(usize, nd.len) * m],
            m,
            kp,
        )) return false;
        if (!nd.uniform) {
            for (0..nd.len) |c| {
                for (0..m) |p| if (kp[c * m + p] != c) return false;
            }
        }
        for (0..nd.len) |c| {
            const ss = schema.child_at(fr.node_idx, @intCast(c));
            var nf: FlatWalkFrame = .{
                .node_idx = ss.child_node,
                .src_base = fr.src_base + ss.rel_slot,
                .dst_base = undefined,
            };
            for (0..m) |p| {
                const ds = schema.child_at(fr.node_idx, kp[c * m + p]);
                nf.dst_base[p] = fr.dst_base[p] + ds.rel_slot;
            }
            stk[sp.*] = nf;
            sp.* += 1;
        }
        return true;
    }

    fn walk_flat_var(
        self: *const PackedSymPlan,
        schema: *const packed_row.PackedSchema,
        vi: u16,
        slot_perm: []u16,
        raw_ui: *[packed_row.max_flat_slots]u8,
        raw_word: *[packed_row.max_flat_slots]u8,
    ) bool {
        const m: usize = self.m;
        assert(vi < schema.n_vars and m >= 2 and m <= max_small_group);
        var stk: [packed_row.max_flat_slots]FlatWalkFrame = undefined;
        var sp: usize = 1;
        stk[0] = .{
            .node_idx = schema.var_roots[vi],
            .src_base = schema.var_slot_start[vi],
            .dst_base = @splat(schema.var_slot_start[vi]),
        };
        var kperm: [packed_row.max_dom_len * max_small_group]u16 = undefined;
        while (sp > 0) {
            sp -= 1;
            const fr = stk[sp];
            const nd = schema.nodes[fr.node_idx];
            switch (nd.kind) {
                .leaf => {
                    for (0..m) |p| slot_perm[@as(usize, fr.src_base) * m + p] = fr.dst_base[p];
                },
                .bitset_set => {
                    for (0..m) |p| if (fr.dst_base[p] != fr.src_base) return false;
                    for (0..nd.slot_count) |wi| {
                        const si = fr.src_base + wi;
                        raw_ui[si] = @intCast(nd.key_start);
                        raw_word[si] = @intCast(wi);
                        for (0..m) |p| slot_perm[si * m + p] = @intCast(si);
                    }
                },
                .fixed_record, .fixed_tuple => {
                    if (sp + nd.len > stk.len) return false;
                    for (0..nd.len) |c| {
                        const step = schema.child_at(fr.node_idx, @intCast(c));
                        var nf: FlatWalkFrame = .{
                            .node_idx = step.child_node,
                            .src_base = fr.src_base + step.rel_slot,
                            .dst_base = undefined,
                        };
                        for (0..m) |p| nf.dst_base[p] = fr.dst_base[p] + step.rel_slot;
                        stk[sp] = nf;
                        sp += 1;
                    }
                },
                .fixed_fcn => {
                    if (!self.walk_flat_fcn(schema, fr, nd, &kperm, &stk, &sp)) return false;
                },
            }
        }
        return true;
    }

    fn init_flat_bitsets(
        self: *const PackedSymPlan,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        out_perm: *[]u16,
        out_basis: *[]value.Fp128,
    ) error{OutOfMemory}!bool {
        const m: usize = self.m;
        assert(self.active and m >= 2);
        if (self.univ_is_sym.len == 0) return true;
        const bperm = try gpa.alloc(u16, self.univ_is_sym.len * m);
        errdefer gpa.free(bperm);
        const bbasis = try gpa.alloc(value.Fp128, self.univ_is_sym.len);
        errdefer gpa.free(bbasis);
        for (schema.bitset_univs, 0..) |bu, ui| {
            const uo = self.univ_off[ui];
            const n = bu.elems.len;
            if (!match_orbit_bijection(
                self.univ_is_sym[uo..][0..n],
                self.univ_fps[uo * m ..][0 .. n * m],
                m,
                bperm[uo * m ..][0 .. n * m],
            )) {
                gpa.free(bperm);
                gpa.free(bbasis);
                return false;
            }
            for (0..n) |b| {
                const seed: u64 = (@as(u64, ui) << 24) | @as(u64, @intCast(b));
                bbasis[uo + b] = .{
                    .lo = mix64(seed *% 0x9E37_79B9_7F4A_7C15 ^ 0x4249_5453_4554_0001),
                    .hi = mix64_b(seed *% 0x517C_C1B7_2722_0A95 ^ 0x4249_5453_4554_0002),
                };
            }
        }
        out_perm.* = bperm;
        out_basis.* = bbasis;
        return true;
    }

    fn build_flat_soa(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        ts: usize,
        sperm: []const u16,
        bperm: []const u16,
        bbasis: []const value.Fp128,
    ) error{OutOfMemory}!void {
        const m: usize = self.m;
        const m_pad: usize = (m + 3) & ~@as(usize, 3);
        assert(m >= 2 and m_pad <= max_small_group and sperm.len == ts * m);
        const slo = try gpa.alloc(u64, ts * m_pad);
        errdefer gpa.free(slo);
        const shi = try gpa.alloc(u64, ts * m_pad);
        errdefer gpa.free(shi);
        @memset(slo, 0);
        @memset(shi, 0);
        for (0..ts) |si| {
            for (0..m) |p| {
                const b = self.slot_basis[sperm[si * m + p]];
                slo[si * m_pad + p] = b.lo;
                shi[si * m_pad + p] = b.hi;
            }
        }
        const nb = self.univ_is_sym.len;
        const blo: []u64 = if (nb > 0) try gpa.alloc(u64, nb * m_pad) else &.{};
        errdefer if (blo.len > 0) gpa.free(blo);
        const bhi: []u64 = if (nb > 0) try gpa.alloc(u64, nb * m_pad) else &.{};
        errdefer if (bhi.len > 0) gpa.free(bhi);
        if (nb > 0) {
            @memset(blo, 0);
            @memset(bhi, 0);
            for (schema.bitset_univs, 0..) |bu, ui| {
                const uo = self.univ_off[ui];
                for (0..bu.elems.len) |bi| {
                    const idx = uo + bi;
                    for (0..m) |p| {
                        const term = bbasis[uo + bperm[idx * m + p]];
                        blo[idx * m_pad + p] = term.lo;
                        bhi[idx * m_pad + p] = term.hi;
                    }
                }
            }
        }
        self.m_pad = @intCast(m_pad);
        self.slot_perm_lo = slo;
        self.slot_perm_hi = shi;
        self.bit_perm_lo = blo;
        self.bit_perm_hi = bhi;
    }

    fn free_flat_soa(self: *PackedSymPlan, gpa: std.mem.Allocator) void {
        assert(!self.flat_active);
        assert(self.slot_perm_lo.len == self.slot_perm_hi.len);
        if (self.slot_perm_lo.len > 0) gpa.free(self.slot_perm_lo);
        if (self.slot_perm_hi.len > 0) gpa.free(self.slot_perm_hi);
        if (self.bit_perm_lo.len > 0) gpa.free(self.bit_perm_lo);
        if (self.bit_perm_hi.len > 0) gpa.free(self.bit_perm_hi);
        self.slot_perm_lo = &.{};
        self.slot_perm_hi = &.{};
        self.bit_perm_lo = &.{};
        self.bit_perm_hi = &.{};
    }

    fn build_slot_orbits(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        ts: usize,
        sperm: []const u16,
    ) error{OutOfMemory}!void {
        const m: usize = self.m;
        const m_pad: usize = self.m_pad;
        assert(m >= 2 and m_pad == pad_group_m(m));
        assert(ts > 0 and ts <= packed_row.max_flat_slots and sperm.len == ts * m);
        var basis_list: std.ArrayList(value.Fp128) = .empty;
        errdefer basis_list.deinit(gpa);
        const orb_idx = try gpa.alloc(u8, ts * m_pad);
        errdefer gpa.free(orb_idx);
        @memset(orb_idx, 0);
        for (0..ts) |si| {
            if (self.slot_fixed[si]) {
                self.slot_orb_k[si] = 1;
                continue;
            }
            var uniq: [max_slot_orb]u16 = undefined;
            var k: usize = 0;
            var overflow = false;
            for (0..m) |p| {
                const dst = sperm[si * m + p];
                var found: usize = k;
                for (0..k) |j| {
                    if (uniq[j] == dst) {
                        found = j;
                        break;
                    }
                }
                if (found == k) {
                    if (k >= max_slot_orb) {
                        overflow = true;
                        break;
                    }
                    uniq[k] = dst;
                    k += 1;
                }
                orb_idx[si * m_pad + p] = @intCast(found);
            }
            if (overflow) {
                self.slot_orb_k[si] = 0;
            } else {
                assert(k >= 2 and k <= max_slot_orb);
                self.slot_orb_k[si] = @intCast(k);
                self.slot_orb_off[si] = @intCast(basis_list.items.len);
                for (0..k) |j| try basis_list.append(gpa, self.slot_basis[uniq[j]]);
            }
        }
        self.slot_orb_basis = try basis_list.toOwnedSlice(gpa);
        self.slot_orb_idx = orb_idx;
    }

    fn init_flat_perm(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
    ) error{OutOfMemory}!void {
        const m: usize = self.m;
        const ts: usize = schema.total_slots;
        assert(self.active and m >= 2 and ts > 0 and ts <= packed_row.max_flat_slots);
        assert(m <= max_small_group);
        const sperm = try gpa.alloc(u16, ts * m);
        defer gpa.free(sperm);
        @memset(sperm, 0xFFFF);
        var raw_ui: [packed_row.max_flat_slots]u8 = @splat(0);
        var raw_word: [packed_row.max_flat_slots]u8 = @splat(0);
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            if (!self.walk_flat_var(schema, vi, sperm, &raw_ui, &raw_word)) return;
        }
        var seen: [packed_row.max_flat_slots]u8 = undefined;
        for (0..m) |p| {
            @memset(seen[0..ts], 0);
            for (0..ts) |si| {
                const d = sperm[si * m + p];
                if (d >= ts or seen[d] != 0) return;
                seen[d] = 1;
            }
        }
        var bperm: []u16 = &.{};
        defer if (bperm.len > 0) gpa.free(bperm);
        var bbasis: []value.Fp128 = &.{};
        defer if (bbasis.len > 0) gpa.free(bbasis);
        if (!try self.init_flat_bitsets(gpa, schema, &bperm, &bbasis)) return;
        for (0..ts) |si| {
            var fixed = true;
            for (0..m) |p| if (sperm[si * m + p] != si) {
                fixed = false;
                break;
            };
            self.slot_fixed[si] = fixed;
            self.slot_basis[si] = .{
                .lo = mix64(@as(u64, @intCast(si)) *% 0x9E37_79B9_7F4A_7C15 ^ 0x534C_4F54_0001),
                .hi = mix64_b(@as(u64, @intCast(si)) *% 0x517C_C1B7_2722_0A95 ^ 0x534C_4F54_0002),
            };
        }
        try self.build_flat_soa(gpa, schema, ts, sperm, bperm, bbasis);
        errdefer self.free_flat_soa(gpa);
        try self.build_slot_orbits(gpa, ts, sperm);
        self.raw_slot_ui = raw_ui;
        self.raw_slot_word = raw_word;
        self.flat_active = true;
    }

    fn append_orb_entry(
        gpa: std.mem.Allocator,
        dsym: *const DirectSym,
        orb: OrbRes,
        m: usize,
        is_sym_list: *std.ArrayList(bool),
        fp_list: *std.ArrayList(value.Fp128),
    ) error{OutOfMemory}!void {
        assert(m >= 2 and m <= max_small_group);
        assert(fp_list.items.len == is_sym_list.items.len * m);
        try is_sym_list.append(gpa, orb.is_sym);
        const base = fp_list.items.len;
        try ensure_len_uninit(gpa, fp_list, base + m);
        if (!orb.is_sym) {
            fp_list.items[base] = orb.const_fp;
        } else {
            for (0..m) |p| fp_list.items[base + p] = dsym.orb_res_fp(orb, p);
        }
    }

    fn append_compact_leaf(
        gpa: std.mem.Allocator,
        dsym: *const DirectSym,
        orb: OrbRes,
        m: usize,
        orbs: *std.ArrayList(OrbRes),
        sym_fps: *std.ArrayList(value.Fp128),
    ) error{OutOfMemory}!void {
        assert(m >= 2 and m <= max_small_group);
        assert(sym_fps.items.len % m == 0);
        if (!orb.is_sym) {
            try orbs.append(gpa, .{ .is_sym = false, .const_fp = orb.const_fp, .fp_off = 0 });
            return;
        }
        if ((orb.fp_off & orbit_sym_tag) != 0) {
            try orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = orb.fp_off });
            return;
        }
        const off: u32 = @intCast(sym_fps.items.len);
        try ensure_len_uninit(gpa, sym_fps, @as(usize, off) + m);
        for (0..m) |p| sym_fps.items[@as(usize, off) + p] = dsym.orb_res_fp(orb, p);
        try orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
    }

    fn append_compact_leaf_flat(
        gpa: std.mem.Allocator,
        dsym: *const DirectSym,
        orb: OrbRes,
        m: usize,
        m_pad: usize,
        orbs: *std.ArrayList(OrbRes),
        pm_lo: *std.ArrayList(u64),
        pm_hi: *std.ArrayList(u64),
    ) error{OutOfMemory}!void {
        assert(m >= 2 and m <= max_small_group and m_pad == pad_group_m(m));
        assert(pm_lo.items.len == pm_hi.items.len and pm_lo.items.len % m_pad == 0);
        if (!orb.is_sym) {
            try orbs.append(gpa, .{ .is_sym = false, .const_fp = orb.const_fp, .fp_off = 0 });
            return;
        }
        if ((orb.fp_off & orbit_sym_tag) != 0) {
            try orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = orb.fp_off });
            return;
        }
        const off: u32 = @intCast(pm_lo.items.len);
        try ensure_len_uninit(gpa, pm_lo, @as(usize, off) + m_pad);
        errdefer value.truncate_list(pm_lo, off);
        try ensure_len_uninit(gpa, pm_hi, @as(usize, off) + m_pad);
        errdefer value.truncate_list(pm_hi, off);
        const dlo = pm_lo.items[off..][0..m_pad];
        const dhi = pm_hi.items[off..][0..m_pad];
        for (0..m) |p| {
            const pm = DirectSym.flat_premix(dsym.orb_res_fp(orb, p));
            dlo[p] = pm.lo;
            dhi[p] = pm.hi;
        }
        for (m..m_pad) |p| {
            dlo[p] = 0;
            dhi[p] = 0;
        }
        try orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
    }

    fn sync_global_leaves(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        leaves: *const packed_row.PackedLeafPool,
        dsym: *DirectSym,
        pool: *value.ValuePool,
    ) value.Error!bool {
        assert(self.active and self.m >= 2);
        const target = leaves.count();
        assert(self.synced_leaves <= target);
        if (self.synced_leaves == target) return true;
        try dsym.ensure_orbit_cache(gpa);
        const m: usize = self.m;
        try self.leaf_orbs.ensureTotalCapacity(gpa, target);
        var lid = self.synced_leaves;
        while (lid < target) : (lid += 1) {
            const vid = leaves.val_of(lid);
            const orb = (try dsym.orb_eval_value(gpa, pool, vid)) orelse return false;
            if (self.flat_active) {
                try append_compact_leaf_flat(
                    gpa,
                    dsym,
                    orb,
                    m,
                    self.m_pad,
                    &self.leaf_orbs,
                    &self.leaf_pm_lo,
                    &self.leaf_pm_hi,
                );
            } else {
                try append_compact_leaf(gpa, dsym, orb, m, &self.leaf_orbs, &self.leaf_sym_fps);
            }
            self.synced_leaves = lid + 1;
        }
        return true;
    }

    fn copy_from_worker(
        self: *PackedSymPlan,
        gpa: std.mem.Allocator,
        lsym: *const WorkerLocalSym,
        li: usize,
    ) error{OutOfMemory}!void {
        assert(self.active and self.m >= 2);
        assert(li < lsym.orbs.items.len and self.synced_leaves == self.leaf_orbs.items.len);
        const o = lsym.orbs.items[li];
        if (!o.is_sym or (o.fp_off & orbit_sym_tag) != 0) {
            try self.leaf_orbs.append(gpa, o);
        } else if (self.flat_active) {
            assert(lsym.flat_mode);
            const mp: usize = self.m_pad;
            const off: u32 = @intCast(self.leaf_pm_lo.items.len);
            try self.leaf_pm_lo.appendSlice(gpa, lsym.pm_lo.items[o.fp_off..][0..mp]);
            errdefer value.truncate_list(&self.leaf_pm_lo, off);
            try self.leaf_pm_hi.appendSlice(gpa, lsym.pm_hi.items[o.fp_off..][0..mp]);
            errdefer value.truncate_list(&self.leaf_pm_hi, off);
            try self.leaf_orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
        } else {
            const m: usize = self.m;
            const off: u32 = @intCast(self.leaf_sym_fps.items.len);
            try self.leaf_sym_fps.appendSlice(gpa, lsym.sym_fps.items[o.fp_off..][0..m]);
            try self.leaf_orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
        }
        self.synced_leaves += 1;
    }
};

/// Per-worker orbit cache strictly parallel to `WorkerLeafBuf.vals` and `ephem_live_vals`.
const WorkerLocalSym = struct {
    flat_mode: bool = false,
    orbs: std.ArrayList(OrbRes) = .empty,
    sym_fps: std.ArrayList(value.Fp128) = .empty,
    pm_lo: std.ArrayList(u64) = .empty,
    pm_hi: std.ArrayList(u64) = .empty,
    ephem_orbs: std.ArrayList(OrbRes) = .empty,
    ephem_sym_fps: std.ArrayList(value.Fp128) = .empty,
    ephem_pm_lo: std.ArrayList(u64) = .empty,
    ephem_pm_hi: std.ArrayList(u64) = .empty,

    fn deinit(self: *WorkerLocalSym, gpa: std.mem.Allocator) void {
        assert(self.orbs.items.len <= packed_row.max_local_leaves);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        self.orbs.deinit(gpa);
        self.sym_fps.deinit(gpa);
        self.pm_lo.deinit(gpa);
        self.pm_hi.deinit(gpa);
        self.ephem_orbs.deinit(gpa);
        self.ephem_sym_fps.deinit(gpa);
        self.ephem_pm_lo.deinit(gpa);
        self.ephem_pm_hi.deinit(gpa);
        self.* = .{};
    }

    fn reset(self: *WorkerLocalSym) void {
        assert(self.orbs.items.len <= packed_row.max_local_leaves);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        value.truncate_list(&self.orbs, 0);
        value.truncate_list(&self.sym_fps, 0);
        value.truncate_list(&self.pm_lo, 0);
        value.truncate_list(&self.pm_hi, 0);
        self.clear_ephem();
    }

    fn clear_ephem(self: *WorkerLocalSym) void {
        assert(self.ephem_orbs.items.len <= self.ephem_orbs.capacity);
        assert(self.ephem_pm_lo.items.len == self.ephem_pm_hi.items.len);
        value.truncate_list(&self.ephem_orbs, 0);
        value.truncate_list(&self.ephem_sym_fps, 0);
        value.truncate_list(&self.ephem_pm_lo, 0);
        value.truncate_list(&self.ephem_pm_hi, 0);
    }

    /// Appends the orbit of `vid` to the persistent (`ephem == false`) or ephemeral lane.
    fn append_orbit(
        self: *WorkerLocalSym,
        comptime ephem: bool,
        gpa: std.mem.Allocator,
        dsym: *DirectSym,
        pool: *value.ValuePool,
        vid: ValueId,
    ) value.Error!bool {
        const lane = if (ephem) &self.ephem_orbs else &self.orbs;
        const lo = if (ephem) &self.ephem_pm_lo else &self.pm_lo;
        const hi = if (ephem) &self.ephem_pm_hi else &self.pm_hi;
        const fps = if (ephem) &self.ephem_sym_fps else &self.sym_fps;
        assert(dsym.small_m >= 2 and vid != none);
        assert(lo.items.len == hi.items.len);
        try dsym.ensure_orbit_cache(gpa);
        const orb = (try dsym.orb_eval_value(gpa, pool, vid)) orelse return false;
        if (self.flat_mode) {
            const pad = pad_group_m(dsym.small_m);
            const m = dsym.small_m;
            try PackedSymPlan.append_compact_leaf_flat(gpa, dsym, orb, m, pad, lane, lo, hi);
        } else {
            try PackedSymPlan.append_compact_leaf(gpa, dsym, orb, dsym.small_m, lane, fps);
        }
        return true;
    }

    fn promote_ephem(
        self: *WorkerLocalSym,
        gpa: std.mem.Allocator,
        ei: usize,
        m: usize,
    ) error{OutOfMemory}!void {
        assert(ei < self.ephem_orbs.items.len and m >= 2);
        assert(self.pm_lo.items.len == self.pm_hi.items.len);
        const o = self.ephem_orbs.items[ei];
        if (!o.is_sym or (o.fp_off & orbit_sym_tag) != 0) {
            try self.orbs.append(gpa, o);
            return;
        }
        if (self.flat_mode) {
            const mp = pad_group_m(m);
            const off: u32 = @intCast(self.pm_lo.items.len);
            try self.pm_lo.appendSlice(gpa, self.ephem_pm_lo.items[o.fp_off..][0..mp]);
            errdefer value.truncate_list(&self.pm_lo, off);
            try self.pm_hi.appendSlice(gpa, self.ephem_pm_hi.items[o.fp_off..][0..mp]);
            errdefer value.truncate_list(&self.pm_hi, off);
            try self.orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
            return;
        }
        const off: u32 = @intCast(self.sym_fps.items.len);
        try self.sym_fps.appendSlice(gpa, self.ephem_sym_fps.items[o.fp_off..][0..m]);
        try self.orbs.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
    }
};

const OrbitSlot = struct {
    vid: ValueId = none,
    epoch: u64 = 0,
    is_sym: bool = false,
    const_fp: value.Fp128 = .zero,
};

const OrbFrame = struct {
    orig_id: ValueId,
    norm_id: ValueId,
    tag: value.Tag,
    child_count: u32,
    res_base: u32,
    fp_base: u32,
    expanded: bool = false,
};

const OrbRes = struct {
    is_sym: bool,
    const_fp: value.Fp128,
    fp_off: u32,
};

inline fn ensure_len_uninit(
    gpa: std.mem.Allocator,
    list: anytype,
    n: usize,
) BfsError!void {
    assert(n <= std.math.maxInt(u32));
    assert(list.items.len <= list.capacity);
    if (builtin.mode == .debug) {
        try list.resize(gpa, n);
        return;
    }
    if (n > list.capacity) try list.ensureTotalCapacity(gpa, n);
    list.items.len = n;
}

/// Stabilizer-chain branch-and-bound canonicalizer for direct products of full symmetric groups
/// `Sym(B_0) x ... x Sym(B_{m-1})` with `|G| >= 2`. Strictly iterative (zero runtime recursion).
const DirectSym = struct {
    const term_cache_size: usize = 512;
    const term_cache_mask: usize = term_cache_size - 1;

    const TermCacheKey = struct {
        lid: packed_row.LeafId = packed_row.leaf_none,
        si: u16 = 0,
        epoch: u16 = 0,
    };

    block_count: u8 = 0,
    block_off: [max_sym_blocks]u8 = @splat(0),
    block_len: [max_sym_blocks]u8 = @splat(0),
    elem_count: u8 = 0,
    elem_strs: [max_sym_elems]intern.StrId = @splat(invalid),
    elem_block: [max_sym_elems]u8 = @splat(0),
    elem_local: [max_sym_elems]u8 = @splat(0),
    elem_fps: [max_sym_elems]value.Fp128 = @splat(value.Fp128.zero),
    small_m: u8 = 0,
    small_elem_fps: [max_small_elems][max_small_group]value.Fp128 = undefined,
    small_elem_img: [max_small_elems][max_small_group]u8 = undefined,
    small_elem_pm_lo: [max_small_elems][max_small_group]u64 = undefined,
    small_elem_pm_hi: [max_small_elems][max_small_group]u64 = undefined,
    model_lut: std.ArrayList(u8) = .empty,
    cells: [max_sym_elems]SymCell = undefined,
    cell_count: u8 = 0,
    undo: std.ArrayList(SymUndo) = .empty,
    frames: std.ArrayList(SymFrame) = .empty,
    memo: value.EpochMap(ValueId, ValueId) = .empty,
    scan_work: std.ArrayList(ValueId) = .empty,
    last_win_fwd: [max_sym_elems]u8 = @splat(0),
    has_last_win: bool = false,
    flat_nodes: std.ArrayList(FlatNode) = .empty,
    flat_children: std.ArrayList(u32) = .empty,
    flat_meta: std.ArrayList(u32) = .empty,
    flat_roots: std.ArrayList(u32) = .empty,
    build_stack: std.ArrayList(BuildFrame) = .empty,
    build_out: std.ArrayList(u32) = .empty,
    build_has_sym: std.ArrayList(bool) = .empty,
    node_h: std.ArrayList(u64) = .empty,
    node_ctx: std.ArrayList(u64) = .empty,
    fp_buf: std.ArrayList(value.Fp128) = .empty,
    moving_flags: std.ArrayList(u8) = .empty,
    moving_idx: std.ArrayList(u32) = .empty,
    moving_roots: std.ArrayList(u32) = .empty,
    sig_lo_buf: [max_sym_elems]u64 = @splat(0),
    sig_hi_buf: [max_sym_elems]u64 = @splat(0),
    color_buf: [max_sym_elems]u16 = @splat(0),
    new_color_buf: [max_sym_elems]u16 = @splat(0),
    order_buf: [max_sym_elems]u8 = @splat(0),
    fwd_buf: [max_sym_elems]u8 = @splat(0),
    perm_cells_buf: [max_perm_cells]PermCell = undefined,
    orbit_level_epoch: u64 = 1,
    orbit_parent_sid: u32 = no_parent,
    orbit_parent_level: u64 = 0,
    orbit_parent_acc: [max_small_group]value.Fp128 = @splat(value.Fp128.zero),
    orbit_work_acc: [max_small_group]value.Fp128 = @splat(value.Fp128.zero),
    orbit_parent_flat: FlatAcc = .{},
    orbit_work_flat: FlatAcc = .{},
    orbit_parent_min_fp: value.Fp128 = .zero,
    orbit_parent_slots: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    orbit_parent_slots_len: u16 = 0,
    orbit_parent_vars: std.ArrayList(value.Fp128) = .empty,
    orbit_parent_vids: std.ArrayList(ValueId) = .empty,
    orbit_slots: []OrbitSlot = &.{},
    orbit_fps: []value.Fp128 = &.{},
    term_cache_keys: []TermCacheKey = &.{},
    term_cache_lo: []u64 = &.{},
    term_cache_hi: []u64 = &.{},
    term_cache_m_pad: u8 = 0,
    term_local_epoch: u16 = 1,
    orb_stack: std.ArrayList(OrbFrame) = .empty,
    orb_res: std.ArrayList(OrbRes) = .empty,
    orb_fp_stk: std.ArrayList(value.Fp128) = .empty,
    packed_orb_res: std.ArrayList(PackedOrbRes) = .empty,
    packed_orb_fps: std.ArrayList(value.Fp128) = .empty,

    fn active(self: *const DirectSym) bool {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        return self.block_count > 0;
    }

    inline fn lookup_sym(self: *const DirectSym, s: intern.StrId) ?u8 {
        assert(self.elem_count <= max_sym_elems);
        assert(self.block_count <= max_sym_blocks);
        if (s >= self.model_lut.items.len) return null;
        const idx = self.model_lut.items[s];
        return if (idx == 0xFF) null else idx;
    }

    inline fn lookup_ref(self: *const DirectSym, s: intern.StrId) ?SymElemRef {
        assert(self.elem_count <= max_sym_elems);
        assert(self.block_count <= max_sym_blocks);
        const idx = self.lookup_sym(s) orelse return null;
        return .{ .block = self.elem_block[idx], .idx = self.elem_local[idx] };
    }

    fn clone_config(src: *const DirectSym, gpa: std.mem.Allocator) BfsError!DirectSym {
        assert(src.block_count <= max_sym_blocks);
        assert(src.elem_count <= max_sym_elems);
        var out: DirectSym = .{
            .block_count = src.block_count,
            .block_off = src.block_off,
            .block_len = src.block_len,
            .elem_count = src.elem_count,
            .elem_strs = src.elem_strs,
            .elem_block = src.elem_block,
            .elem_local = src.elem_local,
            .elem_fps = src.elem_fps,
            .small_m = src.small_m,
            .small_elem_fps = src.small_elem_fps,
            .small_elem_img = src.small_elem_img,
            .small_elem_pm_lo = src.small_elem_pm_lo,
            .small_elem_pm_hi = src.small_elem_pm_hi,
        };
        errdefer out.deinit(gpa);
        try out.model_lut.appendSlice(gpa, src.model_lut.items);
        return out;
    }

    fn deinit(self: *DirectSym, gpa: std.mem.Allocator) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        self.model_lut.deinit(gpa);
        self.undo.deinit(gpa);
        self.frames.deinit(gpa);
        self.memo.deinit(gpa);
        self.scan_work.deinit(gpa);
        self.flat_nodes.deinit(gpa);
        self.flat_children.deinit(gpa);
        self.flat_meta.deinit(gpa);
        self.flat_roots.deinit(gpa);
        self.build_stack.deinit(gpa);
        self.build_out.deinit(gpa);
        self.build_has_sym.deinit(gpa);
        self.node_h.deinit(gpa);
        self.node_ctx.deinit(gpa);
        self.fp_buf.deinit(gpa);
        self.moving_flags.deinit(gpa);
        self.moving_idx.deinit(gpa);
        self.moving_roots.deinit(gpa);
        self.orbit_parent_vars.deinit(gpa);
        self.orbit_parent_vids.deinit(gpa);
        if (self.orbit_slots.len > 0) gpa.free(self.orbit_slots);
        if (self.orbit_fps.len > 0) gpa.free(self.orbit_fps);
        if (self.term_cache_keys.len > 0) gpa.free(self.term_cache_keys);
        if (self.term_cache_lo.len > 0) gpa.free(self.term_cache_lo);
        if (self.term_cache_hi.len > 0) gpa.free(self.term_cache_hi);
        self.orb_stack.deinit(gpa);
        self.orb_res.deinit(gpa);
        self.orb_fp_stk.deinit(gpa);
        self.packed_orb_res.deinit(gpa);
        self.packed_orb_fps.deinit(gpa);
        self.* = .{};
    }

    fn begin_level(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        self.orbit_parent_sid = no_parent;
        self.orbit_parent_slots_len = 0;
        value.truncate_list(&self.orbit_parent_vids, 0);
        self.orbit_level_epoch +%= 1;
        if (self.orbit_level_epoch == 0) {
            self.orbit_level_epoch = 1;
            if (self.orbit_slots.len > 0) @memset(self.orbit_slots, .{});
        }
        self.term_local_epoch +%= 1;
        if (self.term_local_epoch == 0) {
            self.term_local_epoch = 1;
            if (self.term_cache_keys.len > 0) @memset(self.term_cache_keys, .{});
        }
    }

    fn reset(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        self.block_count = 0;
        self.elem_count = 0;
        self.small_m = 0;
        self.cell_count = 0;
        self.has_last_win = false;
        self.orbit_parent_sid = no_parent;
        self.orbit_parent_slots_len = 0;
        value.truncate_list(&self.orbit_parent_vids, 0);
        self.orbit_level_epoch = 1;
        self.term_local_epoch = 1;
        if (self.orbit_slots.len > 0) @memset(self.orbit_slots, .{});
        if (self.term_cache_keys.len > 0) @memset(self.term_cache_keys, .{});
        self.model_lut.clearRetainingCapacity();
        self.undo.clearRetainingCapacity();
        self.frames.clearRetainingCapacity();
        self.memo.clear();
        self.scan_work.clearRetainingCapacity();
        self.clear_flat_bufs();
    }

    fn clear_flat_bufs(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        value.truncate_list(&self.flat_nodes, 0);
        value.truncate_list(&self.flat_children, 0);
        value.truncate_list(&self.flat_meta, 0);
        value.truncate_list(&self.flat_roots, 0);
        value.truncate_list(&self.build_stack, 0);
        value.truncate_list(&self.build_out, 0);
        value.truncate_list(&self.build_has_sym, 0);
    }

    fn rebuild_small_group(self: *DirectSym) void {
        assert(self.block_count <= max_sym_blocks);
        assert(self.elem_count <= max_sym_elems);
        var order: u64 = 1;
        for (0..self.block_count) |b| order = order *| sat_factorial(self.block_len[b]);
        if (order < 2 or order > max_small_group or self.elem_count > max_small_elems) {
            self.small_m = 0;
            return;
        }
        self.small_m = @intCast(order);
        const m_pad = pad_group_m(@intCast(order));
        var p: u32 = 0;
        while (p < order) : (p += 1) {
            var rem = p;
            var fwd: [max_sym_elems]u8 = @splat(0);
            for (0..self.block_count) |b| {
                const off = self.block_off[b];
                const len = self.block_len[b];
                const fac: u32 = @intCast(sat_factorial(len));
                var src: [5]u8 = undefined;
                for (0..len) |j| src[j] = @intCast(off + j);
                apply_cell_perm(len, rem % fac, src[0..len], 0, &fwd);
                rem /= fac;
            }
            for (0..self.elem_count) |e| {
                const target = self.block_off[self.elem_block[e]] + fwd[e];
                const fp = self.elem_fps[target];
                const pm = flat_premix(fp);
                self.small_elem_fps[e][p] = fp;
                self.small_elem_img[e][p] = fwd[e];
                self.small_elem_pm_lo[e][p] = pm.lo;
                self.small_elem_pm_hi[e][p] = pm.hi;
            }
        }
        for (0..self.elem_count) |e| {
            for (@intCast(order)..m_pad) |q| {
                self.small_elem_img[e][q] = 0;
                self.small_elem_pm_lo[e][q] = 0;
                self.small_elem_pm_hi[e][q] = 0;
            }
        }
    }

    fn add_block(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        strs: []const intern.StrId,
    ) BfsError!void {
        assert(strs.len >= 2 and strs.len <= max_sym_elems);
        assert(self.block_count < max_sym_blocks);
        const b = self.block_count;
        const off = self.elem_count;
        assert(@as(usize, off) + strs.len <= max_sym_elems);
        self.block_off[b] = off;
        self.block_len[b] = @intCast(strs.len);
        const max_s = strs[strs.len - 1];
        if (@as(usize, max_s) + 1 > self.model_lut.items.len) {
            const old = self.model_lut.items.len;
            try self.model_lut.resize(gpa, @as(usize, max_s) + 1);
            @memset(self.model_lut.items[old..], 0xFF);
        }
        for (strs, 0..) |s, i| {
            assert(i == 0 or strs[i - 1] < s);
            const idx: u8 = @intCast(off + i);
            self.elem_strs[idx] = s;
            self.elem_block[idx] = b;
            self.elem_local[idx] = @intCast(i);
            const ef = mix128(.{
                .lo = 0x5359_4D45_4C45_4D00 ^ @as(u64, idx),
                .hi = (@as(u64, s) *% 0x9E37_79B9_7F4A_7C15) | 1,
            });
            self.elem_fps[idx] = .{ .lo = ef.lo | 1, .hi = ef.hi | 1 };
            self.model_lut.items[s] = idx;
        }
        self.elem_count += @intCast(strs.len);
        self.block_count += 1;
        self.rebuild_small_group();
    }

    fn find_cell(self: *const DirectSym, block: u8, u: u8) u8 {
        assert(block < self.block_count);
        assert(u < self.block_len[block]);
        const bit = @as(u64, 1) << @intCast(u);
        for (self.cells[0..self.cell_count], 0..) |c, ci| {
            if (c.block == block and (c.src & bit) != 0) return @intCast(ci);
        }
        unreachable;
    }

    fn split_singleton(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        ci: u8,
        u: u8,
        t: u8,
    ) BfsError!void {
        assert(ci < self.cell_count);
        const prev = self.cells[ci];
        const ubit = @as(u64, 1) << @intCast(u);
        const tbit = @as(u64, 1) << @intCast(t);
        assert((prev.src & ubit) != 0 and (prev.dst & tbit) != 0);
        if (prev.src == ubit) return;
        assert(self.cell_count < max_sym_elems);
        try self.undo.append(gpa, .{ .ci = ci, .prev = prev });
        self.cells[ci] = .{ .block = prev.block, .src = ubit, .dst = tbit };
        self.cells[self.cell_count] = .{
            .block = prev.block,
            .src = prev.src ^ ubit,
            .dst = prev.dst ^ tbit,
        };
        self.cell_count += 1;
    }

    fn restore(self: *DirectSym, undo_base: u32, cell_count_base: u8) void {
        assert(undo_base <= self.undo.items.len);
        assert(cell_count_base <= self.cell_count);
        while (self.undo.items.len > undo_base) {
            const e = self.undo.pop().?;
            self.cells[e.ci] = e.prev;
        }
        self.cell_count = cell_count_base;
    }

    fn fill_completion(self: *const DirectSym, fwd: *[max_sym_elems]u8) void {
        assert(self.block_count > 0);
        assert(self.cell_count <= self.elem_count);
        for (self.cells[0..self.cell_count]) |c| {
            assert(@popCount(c.src) == @popCount(c.dst));
            const off = self.block_off[c.block];
            var sm = c.src;
            var dm = c.dst;
            while (sm != 0) {
                const u: u8 = @intCast(@ctz(sm));
                const t: u8 = @intCast(@ctz(dm));
                fwd[off + u] = t;
                sm &= sm - 1;
                dm &= dm - 1;
            }
        }
    }

    fn permuted_fwd(
        self: *const DirectSym,
        pool: *value.ValuePool,
        id: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!?ValueId {
        assert(id != none);
        assert(self.block_count > 0);
        return switch (pool.tag(id)) {
            .bool_v, .int_v, .str_v, .interval => id,
            .model_v => blk: {
                const ref = self.lookup_ref(pool.str_of(id)) orelse break :blk id;
                const off = self.block_off[ref.block];
                const t = fwd[off + ref.idx];
                if (t == ref.idx) break :blk id;
                break :blk try pool.mk_model(self.elem_strs[off + t]);
            },
            else => self.memo.get(id),
        };
    }

    fn permute_fwd(
        self: *DirectSym,
        checker: anytype,
        root: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!ValueId {
        assert(root != none);
        assert(self.block_count > 0);
        const pool = &checker.env.pool;
        self.memo.clear();
        if (try self.permuted_fwd(pool, root, fwd)) |hit| return hit;
        assert(checker.perm_work.items.len == 0);
        try checker.perm_work.append(checker.gpa, .{ .id = root });
        defer value.truncate_list(&checker.perm_work, 0);
        while (checker.perm_work.items.len > 0) {
            const top = checker.perm_work.items.len - 1;
            const fr = checker.perm_work.items[top];
            if (!fr.expanded) {
                if (try self.permuted_fwd(pool, fr.id, fwd) != null) {
                    value.truncate_list(&checker.perm_work, top);
                    continue;
                }
                const src = if (pool.is_fcn_like(fr.id)) fr.id else try pool.elems(fr.id);
                checker.perm_work.items[top].src = src;
                checker.perm_work.items[top].expanded = true;
                if (try self.permute_fwd_push(checker, src, fwd)) continue;
            }
            const cur = checker.perm_work.items[top];
            const img = try self.permute_fwd_build(checker, cur.src, fwd);
            try self.memo.put(checker.gpa, cur.id, img);
            value.truncate_list(&checker.perm_work, top);
        }
        return (try self.permuted_fwd(pool, root, fwd)).?;
    }

    fn permute_fwd_push(
        self: *const DirectSym,
        checker: anytype,
        src: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        const kids = StoredValue.kid_count(e);
        const first = if (e.tag == .record) e.n else 0;
        assert(first <= kids);
        const before = checker.perm_work.items.len;
        for (pool.kids_slice(src)[first..kids]) |child| {
            switch (pool.tag(child)) {
                .bool_v, .int_v, .str_v, .interval, .model_v => continue,
                else => {},
            }
            if (try self.permuted_fwd(pool, child, fwd) == null) {
                try checker.perm_work.append(checker.gpa, .{ .id = child });
            }
        }
        return checker.perm_work.items.len != before;
    }

    fn permute_fwd_build(
        self: *const DirectSym,
        checker: anytype,
        src: ValueId,
        fwd: *const [max_sym_elems]u8,
    ) value.Error!ValueId {
        const pool = &checker.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        assert(self.block_count > 0);
        var unchanged = true;
        try checker.perm_values.resize(checker.gpa, e.n);
        const vals = checker.perm_values.items;
        const start = if (e.tag == .record or e.tag == .fcn) e.n else 0;
        for (vals, 0..) |*item, k| {
            const orig = pool.kid(src, start + @as(u32, @intCast(k)));
            item.* = (try self.permuted_fwd(pool, orig, fwd)).?;
            unchanged = unchanged and item.* == orig;
        }
        if (e.tag == .fcn) return self.permute_fwd_fcn(checker, src, fwd, unchanged);
        if (unchanged) return src;
        return switch (e.tag) {
            .tuple => pool.mk_tuple(vals),
            .set_enum => pool.mk_set(vals),
            .record => blk: {
                try checker.perm_keys.resize(checker.gpa, e.n);
                for (checker.perm_keys.items, 0..) |*key, k| key.* = pool.kid(src, @intCast(k));
                break :blk pool.mk_record_sorted(.scratch, checker.perm_keys.items, vals);
            },
            else => unreachable,
        };
    }

    fn permute_fwd_fcn(
        self: *const DirectSym,
        checker: anytype,
        src: ValueId,
        fwd: *const [max_sym_elems]u8,
        same_vals: bool,
    ) value.Error!ValueId {
        const pool = &checker.env.pool;
        const e = pool.get(src);
        assert(e.tag == .fcn);
        assert(e.n == checker.perm_values.items.len);
        try checker.perm_keys.resize(checker.gpa, e.n);
        var same_keys = true;
        for (checker.perm_keys.items, 0..) |*key, k| {
            const orig = pool.kid(src, @intCast(k));
            key.* = (try self.permuted_fwd(pool, orig, fwd)).?;
            same_keys = same_keys and key.* == orig;
        }
        if (same_keys and same_vals) return src;
        if (same_keys) {
            return pool.mk_fcn_sorted(.scratch, checker.perm_keys.items, checker.perm_values.items);
        }
        return pool.mk_fcn_pairs(checker.perm_keys.items, checker.perm_values.items);
    }

    fn norm_value(pool: *value.ValuePool, id: ValueId) value.Error!ValueId {
        assert(id != none);
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval, .model_v, .tuple, .record, .fcn => id,
            .set_enum => if (e.b == 0) id else pool.elems(id),
            else => pool.elems(id),
        };
    }

    fn scan_sym(
        self: *DirectSym,
        checker: anytype,
        roots: []const ValueId,
        saw_sym: *bool,
        need_branch: bool,
    ) value.Error!?SymBranch {
        assert(self.block_count > 0);
        assert(self.scan_work.items.len == 0);
        const pool = &checker.env.pool;
        try self.scan_work.appendSlice(checker.gpa, roots);
        defer self.scan_work.clearRetainingCapacity();
        var best: ?SymBranch = null;
        var best_sz: u32 = std.math.maxInt(u32);
        while (self.scan_work.pop()) |id0| {
            const id = try norm_value(pool, id0);
            const e = pool.get(id);
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => {
                    const ref = self.lookup_ref(e.a) orelse continue;
                    saw_sym.* = true;
                    if (!need_branch) return null;
                    const ci = self.find_cell(ref.block, ref.idx);
                    const sz = @popCount(self.cells[ci].src);
                    if (sz > 1 and sz < best_sz) {
                        best = .{ .ci = ci, .u = ref.idx };
                        best_sz = sz;
                        if (best_sz == 2) return best;
                    }
                },
                .tuple, .set_enum, .record, .fcn => {
                    const kids = StoredValue.kid_count(e);
                    const first = if (e.tag == .record) e.n else 0;
                    for (first..kids) |k| {
                        try self.scan_work.append(checker.gpa, pool.kid(id, @intCast(k)));
                    }
                },
                else => unreachable,
            }
        }
        return best;
    }

    fn refine_set_fast3(
        self: *DirectSym,
        checker: anytype,
        s: ValueId,
        saw_sym: *bool,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(s);
        assert(e.tag == .set_enum and e.b == 0);
        assert(self.block_count > 0);
        var hit_mask: [max_sym_blocks]u64 = @splat(0);
        var any_hit = false;
        for (0..e.n) |i| {
            const elem = pool.kid(s, @intCast(i));
            switch (pool.tag(elem)) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => if (self.lookup_ref(pool.str_of(elem))) |ref| {
                    hit_mask[ref.block] |= @as(u64, 1) << @intCast(ref.idx);
                    any_hit = true;
                    saw_sym.* = true;
                },
                else => return false,
            }
        }
        if (!any_hit) return true;
        const orig_count = self.cell_count;
        for (0..orig_count) |ci| {
            const prev = self.cells[ci];
            const hit = prev.src & hit_mask[prev.block];
            if (hit == 0 or hit == prev.src) continue;
            assert(self.cell_count < max_sym_elems);
            try self.undo.append(checker.gpa, .{ .ci = @intCast(ci), .prev = prev });
            const low = low_bits(prev.dst, @popCount(hit));
            self.cells[ci] = .{ .block = prev.block, .src = hit, .dst = low };
            self.cells[self.cell_count] = .{
                .block = prev.block,
                .src = prev.src ^ hit,
                .dst = prev.dst ^ low,
            };
            self.cell_count += 1;
        }
        return true;
    }

    fn refine_block_by_values(
        self: *DirectSym,
        checker: anytype,
        block: u8,
        val_of: *const [max_sym_elems]ValueId,
    ) value.Error!void {
        assert(block < self.block_count);
        const pool = &checker.env.pool;
        const off = self.block_off[block];
        const orig_count = self.cell_count;
        for (0..orig_count) |ci| {
            const prev = self.cells[ci];
            if (prev.block != block or @popCount(prev.src) <= 1) continue;
            var elems: [max_sym_elems]u8 = undefined;
            var r: usize = 0;
            var sm = prev.src;
            while (sm != 0) : (sm &= sm - 1) {
                elems[r] = @intCast(@ctz(sm));
                r += 1;
            }
            assert(r >= 2);
            var i: usize = 1;
            while (i < r) : (i += 1) {
                const cur = elems[i];
                var j = i;
                while (j > 0 and try pool.value_cmp(
                    val_of[off + elems[j - 1]],
                    val_of[off + cur],
                ) == .gt) : (j -= 1) {
                    elems[j] = elems[j - 1];
                }
                elems[j] = cur;
            }
            if (try pool.value_cmp(val_of[off + elems[0]], val_of[off + elems[r - 1]]) == .eq) {
                continue;
            }
            try self.split_cell_runs(checker, @intCast(ci), prev, elems[0..r], off, val_of);
        }
    }

    fn split_cell_runs(
        self: *DirectSym,
        checker: anytype,
        ci: u8,
        prev: SymCell,
        elems: []const u8,
        off: u8,
        val_of: *const [max_sym_elems]ValueId,
    ) value.Error!void {
        assert(elems.len >= 2);
        assert(ci < self.cell_count);
        const pool = &checker.env.pool;
        try self.undo.append(checker.gpa, .{ .ci = ci, .prev = prev });
        var rem_dst = prev.dst;
        var pos: usize = 0;
        var first = true;
        while (pos < elems.len) {
            const rep = val_of[off + elems[pos]];
            var run_src: u64 = @as(u64, 1) << @intCast(elems[pos]);
            var run_len: u32 = 1;
            pos += 1;
            while (pos < elems.len and
                try pool.value_cmp(val_of[off + elems[pos]], rep) == .eq) : (pos += 1)
            {
                run_src |= @as(u64, 1) << @intCast(elems[pos]);
                run_len += 1;
            }
            const sub_dst = low_bits(rem_dst, run_len);
            rem_dst ^= sub_dst;
            const cell: SymCell = .{ .block = prev.block, .src = run_src, .dst = sub_dst };
            if (first) {
                self.cells[ci] = cell;
                first = false;
            } else {
                assert(self.cell_count < max_sym_elems);
                self.cells[self.cell_count] = cell;
                self.cell_count += 1;
            }
        }
        assert(rem_dst == 0);
    }

    fn try_refine_fcn_fast4(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        saw_sym: *bool,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn);
        assert(self.block_count > 0);
        var seen: [max_sym_blocks]u64 = @splat(0);
        var val_of: [max_sym_elems]ValueId = @splat(none);
        var any_block = false;
        for (0..e.n) |i| {
            const key = pool.kid(f, @intCast(i));
            const val = pool.kid(f, e.n + @as(u32, @intCast(i)));
            if (pool.tag(key) == .model_v) {
                if (self.lookup_ref(pool.str_of(key))) |ref| {
                    seen[ref.block] |= @as(u64, 1) << @intCast(ref.idx);
                    val_of[self.block_off[ref.block] + ref.idx] = val;
                    any_block = true;
                    continue;
                }
            }
            var k_sym = false;
            _ = try self.scan_sym(checker, &.{key}, &k_sym, false);
            if (k_sym) return false;
        }
        if (!any_block) return false;
        for (0..self.block_count) |b| {
            if (seen[b] != 0 and seen[b] != block_full_mask(self.block_len[b])) return false;
        }
        for (0..e.n) |i| {
            var v_sym = false;
            const val = pool.kid(f, e.n + @as(u32, @intCast(i)));
            _ = try self.scan_sym(checker, &.{val}, &v_sym, false);
            if (v_sym) return false;
        }
        saw_sym.* = true;
        for (0..self.block_count) |b| {
            if (seen[b] != 0) try self.refine_block_by_values(checker, @intCast(b), &val_of);
        }
        return true;
    }

    fn refine_fcn_step(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        walk: *[64]ValueId,
        wp: *usize,
        saw_sym: *bool,
    ) value.Error!?SymBranch {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn and e.n > 0);
        assert(wp.* <= walk.len);
        var dom_sym = false;
        var dom_hit: ?SymBranch = null;
        var best_sz: u32 = std.math.maxInt(u32);
        for (0..e.n) |i| {
            if (try self.scan_sym(checker, &.{pool.kid(f, @intCast(i))}, &dom_sym, true)) |h| {
                const sz = @popCount(self.cells[h.ci].src);
                if (sz < best_sz) {
                    dom_hit = h;
                    best_sz = sz;
                }
            }
        }
        if (dom_sym) saw_sym.* = true;
        if (dom_hit) |dh| {
            if (try self.try_refine_fcn_fast4(checker, f, saw_sym)) return null;
            return dh;
        }
        return self.push_fixed_dom_fcn_vals(checker, f, dom_sym, walk, wp, saw_sym);
    }

    fn push_fixed_dom_fcn_vals(
        self: *DirectSym,
        checker: anytype,
        f: ValueId,
        dom_sym: bool,
        walk: *[64]ValueId,
        wp: *usize,
        saw_sym: *bool,
    ) value.Error!?SymBranch {
        const pool = &checker.env.pool;
        const e = pool.get(f);
        assert(e.tag == .fcn and e.n > 0);
        assert(wp.* <= walk.len);
        if (e.n > 32 or wp.* + e.n > walk.len) {
            return self.scan_sym(checker, &.{f}, saw_sym, true);
        }
        var order: [32]u32 = undefined;
        for (0..e.n) |i| order[i] = @intCast(i);
        if (dom_sym) {
            var fwd: [max_sym_elems]u8 = @splat(0);
            self.fill_completion(&fwd);
            var imgs: [32]ValueId = undefined;
            for (0..e.n) |i| {
                imgs[i] = try self.permute_fwd(checker, pool.kid(f, @intCast(i)), &fwd);
            }
            var i: usize = 1;
            while (i < e.n) : (i += 1) {
                const cur = order[i];
                var j = i;
                while (j > 0 and
                    try pool.value_cmp(imgs[order[j - 1]], imgs[cur]) == .gt) : (j -= 1)
                {
                    order[j] = order[j - 1];
                }
                order[j] = cur;
            }
        }
        var k: usize = e.n;
        while (k > 0) {
            k -= 1;
            walk[wp.*] = pool.kid(f, e.n + order[k]);
            wp.* += 1;
        }
        return null;
    }

    fn refine_value(self: *DirectSym, checker: anytype, root: ValueId) value.Error!RefineResult {
        assert(root != none);
        assert(self.block_count > 0);
        const pool = &checker.env.pool;
        var walk: [64]ValueId = undefined;
        var wp: usize = 1;
        walk[0] = root;
        var saw_sym = false;
        while (wp > 0) {
            wp -= 1;
            const v = try norm_value(pool, walk[wp]);
            const e = pool.get(v);
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .interval => {},
                .model_v => if (self.lookup_ref(e.a)) |ref| {
                    saw_sym = true;
                    const ci = self.find_cell(ref.block, ref.idx);
                    if (@popCount(self.cells[ci].src) > 1) {
                        const t: u8 = @intCast(@ctz(self.cells[ci].dst));
                        try self.split_singleton(checker.gpa, ci, ref.idx, t);
                    }
                },
                .tuple, .record => {
                    if (wp + e.n <= walk.len) {
                        const base_k = if (e.tag == .record) e.n else 0;
                        var k: usize = e.n;
                        while (k > 0) {
                            k -= 1;
                            walk[wp] = pool.kid(v, base_k + @as(u32, @intCast(k)));
                            wp += 1;
                        }
                    } else if (try self.scan_sym(checker, &.{v}, &saw_sym, true)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                .set_enum => {
                    if (e.n == 0) continue;
                    if (e.n == 1 and wp < walk.len) {
                        walk[wp] = pool.kid(v, 0);
                        wp += 1;
                        continue;
                    }
                    if (try self.refine_set_fast3(checker, v, &saw_sym)) continue;
                    if (try self.scan_sym(checker, &.{v}, &saw_sym, true)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                .fcn => {
                    if (e.n == 0) continue;
                    if (try self.refine_fcn_step(checker, v, &walk, &wp, &saw_sym)) |br| {
                        return .{ .need_branch = br };
                    }
                },
                else => unreachable,
            }
        }
        return if (saw_sym) .resolved else .invariant;
    }

    fn seed_from_last_win(
        self: *DirectSym,
        checker: anytype,
        base: []const ValueId,
    ) value.Error!void {
        assert(base.len == checker.n);
        assert(self.has_last_win);
        const order = checker.perm_order.items;
        const pool = &checker.env.pool;
        for (order, 0..) |slot, k| {
            const img = try self.permute_fwd(checker, base[slot], &self.last_win_fwd);
            checker.perm_candidate.items[slot] = img;
            const best = checker.perm_best.items[slot];
            if (img == best and pool.get(img).deep) continue;
            const cmp = try pool.value_cmp(img, best);
            if (cmp == .gt) return;
            if (cmp == .lt) {
                for (order[k + 1 ..]) |rem| {
                    checker.perm_candidate.items[rem] = try self.permute_fwd(
                        checker,
                        base[rem],
                        &self.last_win_fwd,
                    );
                }
                std.mem.swap(std.ArrayList(ValueId), &checker.perm_best, &checker.perm_candidate);
                return;
            }
        }
    }

    fn canonicalize(
        self: *DirectSym,
        checker: anytype,
        base: []const ValueId,
    ) value.Error![]const ValueId {
        assert(base.len == checker.n);
        assert(self.block_count > 0);
        try checker.perm_best.resize(checker.gpa, base.len);
        @memcpy(checker.perm_best.items, base);
        try checker.perm_candidate.resize(checker.gpa, base.len);
        try checker.perm_order.resize(checker.gpa, base.len);
        for (checker.perm_order.items, 0..) |*slot, i| slot.* = @intCast(i);
        checker.canonical_order(base);
        if (self.has_last_win) try self.seed_from_last_win(checker, base);
        for (0..self.block_count) |b| {
            const full = block_full_mask(self.block_len[b]);
            self.cells[b] = .{ .block = @intCast(b), .src = full, .dst = full };
        }
        self.cell_count = self.block_count;
        self.undo.clearRetainingCapacity();
        self.frames.clearRetainingCapacity();
        try self.frames.append(checker.gpa, .{
            .k = 0,
            .rel = .eq,
            .branch_ci = 0xFF,
            .branch_u = 0,
            .rem_dst = 0,
            .undo_base = 0,
            .cell_count_base = self.cell_count,
            .child_undo_base = 0,
            .child_cell_count = self.cell_count,
        });
        while (self.frames.items.len > 0) try self.step_search(checker, base);
        return checker.perm_best.items;
    }

    fn step_search(self: *DirectSym, checker: anytype, base: []const ValueId) value.Error!void {
        assert(self.frames.items.len > 0);
        assert(base.len == checker.n);
        const top = &self.frames.items[self.frames.items.len - 1];
        if (top.branch_ci != 0xFF) {
            self.restore(top.child_undo_base, top.child_cell_count);
            if (top.rem_dst == 0) {
                self.restore(top.undo_base, top.cell_count_base);
                _ = self.frames.pop();
                return;
            }
            const t: u8 = @intCast(@ctz(top.rem_dst));
            top.rem_dst &= top.rem_dst - 1;
            const k = top.k;
            const rel = top.rel;
            try self.split_singleton(checker.gpa, top.branch_ci, top.branch_u, t);
            try self.frames.append(checker.gpa, .{
                .k = k,
                .rel = rel,
                .branch_ci = 0xFF,
                .branch_u = 0,
                .rem_dst = 0,
                .undo_base = @intCast(self.undo.items.len),
                .cell_count_base = self.cell_count,
                .child_undo_base = @intCast(self.undo.items.len),
                .child_cell_count = self.cell_count,
            });
            return;
        }
        if (top.k == base.len) {
            if (top.rel == .lt) {
                @memcpy(checker.perm_best.items, checker.perm_candidate.items);
                self.fill_completion(&self.last_win_fwd);
                self.has_last_win = true;
                for (self.frames.items) |*fr| fr.rel = .eq;
            }
            self.restore(top.undo_base, top.cell_count_base);
            _ = self.frames.pop();
            return;
        }
        try self.step_slot(checker, base);
    }

    fn step_slot(self: *DirectSym, checker: anytype, base: []const ValueId) value.Error!void {
        assert(self.frames.items.len > 0);
        const top = &self.frames.items[self.frames.items.len - 1];
        const slot = checker.perm_order.items[top.k];
        assert(slot < base.len);
        const v = base[slot];
        const ref_res = try self.refine_value(checker, v);
        switch (ref_res) {
            .need_branch => |br| {
                top.branch_ci = br.ci;
                top.branch_u = br.u;
                top.rem_dst = self.cells[br.ci].dst;
                top.child_undo_base = @intCast(self.undo.items.len);
                top.child_cell_count = self.cell_count;
                return;
            },
            .invariant, .resolved => {},
        }
        const img = if (ref_res == .invariant) v else blk: {
            var fwd: [max_sym_elems]u8 = @splat(0);
            self.fill_completion(&fwd);
            break :blk try self.permute_fwd(checker, v, &fwd);
        };
        if (top.rel == .eq) {
            const best = checker.perm_best.items[slot];
            if (!(img == best and checker.env.pool.get(img).deep)) {
                const cmp = try checker.env.pool.value_cmp(img, best);
                if (cmp == .gt) {
                    self.restore(top.undo_base, top.cell_count_base);
                    _ = self.frames.pop();
                    return;
                }
                if (cmp == .lt) top.rel = .lt;
            }
        }
        checker.perm_candidate.items[slot] = img;
        top.k += 1;
    }

    fn emit_flat_node(self: *DirectSym, gpa: std.mem.Allocator, node: FlatNode) BfsError!u32 {
        assert(self.flat_nodes.items.len <= max_flat_nodes);
        assert(self.block_count > 0);
        const idx: u32 = @intCast(self.flat_nodes.items.len);
        try self.flat_nodes.append(gpa, node);
        return idx;
    }

    fn flatten_leaf(
        self: *DirectSym,
        checker: anytype,
        id: ValueId,
        used_mask: *u64,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(id);
        assert(self.block_count > 0);
        if (e.tag == .model_v) {
            if (self.lookup_sym(e.a)) |idx| {
                assert(idx < self.elem_count);
                used_mask.* |= @as(u64, 1) << @intCast(idx);
                const nid = try self.emit_flat_node(checker.gpa, .{
                    .kind = .sym_elem,
                    .elem_idx = idx,
                });
                try self.build_out.append(checker.gpa, nid);
                try self.build_has_sym.append(checker.gpa, true);
                return true;
            }
        }
        const nid = try self.emit_flat_node(checker.gpa, .{
            .kind = .const_val,
            .fp = try Checker.fingerprint_value(pool, id),
        });
        try self.build_out.append(checker.gpa, nid);
        try self.build_has_sym.append(checker.gpa, false);
        return true;
    }

    fn flatten_push_children(self: *DirectSym, checker: anytype, id: ValueId) BfsError!void {
        const pool = &checker.env.pool;
        const e = pool.get(id);
        const child_count: u32 = if (e.tag == .fcn) e.n * 2 else e.n;
        const start: u32 = if (e.tag == .record) e.n else 0;
        assert(child_count > 0 and child_count <= StoredValue.kid_count(e) - start);
        const top = &self.build_stack.items[self.build_stack.items.len - 1];
        top.id = id;
        top.expanded = true;
        top.node_base = @intCast(self.flat_nodes.items.len);
        top.child_base = @intCast(self.flat_children.items.len);
        top.meta_base = @intCast(self.flat_meta.items.len);
        top.out_base = @intCast(self.build_out.items.len);
        top.child_count = child_count;
        const kids = pool.kids_slice(id)[start .. start + child_count];
        try self.build_stack.ensureUnusedCapacity(checker.gpa, kids.len);
        var k: usize = kids.len;
        while (k > 0) {
            k -= 1;
            self.build_stack.appendAssumeCapacity(.{ .id = kids[k] });
        }
    }

    fn flatten_pop_compound(self: *DirectSym, checker: anytype, fr: BuildFrame) value.Error!bool {
        const pool = &checker.env.pool;
        const e = pool.get(fr.id);
        assert(self.build_out.items.len == fr.out_base + fr.child_count);
        assert(self.build_has_sym.items.len == fr.out_base + fr.child_count);
        var any_sym = false;
        for (self.build_has_sym.items[fr.out_base..]) |hs| if (hs) {
            any_sym = true;
            break;
        };
        if (!any_sym) {
            value.truncate_list(&self.flat_nodes, fr.node_base);
            value.truncate_list(&self.flat_children, fr.child_base);
            value.truncate_list(&self.flat_meta, fr.meta_base);
            const nid = try self.emit_flat_node(checker.gpa, .{
                .kind = .const_val,
                .fp = try Checker.fingerprint_value(pool, fr.id),
            });
            value.truncate_list(&self.build_out, fr.out_base);
            value.truncate_list(&self.build_has_sym, fr.out_base);
            try self.build_out.append(checker.gpa, nid);
            try self.build_has_sym.append(checker.gpa, false);
            return self.flat_nodes.items.len <= max_flat_nodes;
        }
        const cstart: u32 = @intCast(self.flat_children.items.len);
        try self.flat_children.appendSlice(checker.gpa, self.build_out.items[fr.out_base..]);
        const mstart: u32 = @intCast(self.flat_meta.items.len);
        if (e.tag == .record) {
            try self.flat_meta.appendSlice(checker.gpa, pool.kids_slice(fr.id)[0..e.n]);
        }
        const kind: FlatKind = switch (e.tag) {
            .tuple => .tuple,
            .record => .record,
            .set_enum => .set_enum,
            .fcn => .fcn,
            else => unreachable,
        };
        const nid = try self.emit_flat_node(checker.gpa, .{
            .kind = kind,
            .child_start = cstart,
            .child_len = fr.child_count,
            .meta_start = mstart,
        });
        value.truncate_list(&self.build_out, fr.out_base);
        value.truncate_list(&self.build_has_sym, fr.out_base);
        try self.build_out.append(checker.gpa, nid);
        try self.build_has_sym.append(checker.gpa, true);
        return self.flat_nodes.items.len <= max_flat_nodes;
    }

    fn flatten_value(
        self: *DirectSym,
        checker: anytype,
        root_id: ValueId,
        used_mask: *u64,
    ) value.Error!bool {
        const pool = &checker.env.pool;
        assert(root_id != none and self.block_count > 0);
        try self.build_stack.append(checker.gpa, .{ .id = root_id });
        while (self.build_stack.items.len > 0) {
            const fr = self.build_stack.items[self.build_stack.items.len - 1];
            if (fr.expanded) {
                _ = self.build_stack.pop();
                if (!(try self.flatten_pop_compound(checker, fr))) return false;
                continue;
            }
            const e0 = pool.get(fr.id);
            if (e0.tag == .bool_v or e0.tag == .int_v or e0.tag == .str_v or
                e0.tag == .model_v or e0.tag == .interval)
            {
                _ = self.build_stack.pop();
                _ = try self.flatten_leaf(checker, fr.id, used_mask);
                if (self.flat_nodes.items.len > max_flat_nodes) return false;
                continue;
            }
            if (e0.tag == .undef or e0.tag == .lazy_fcn or e0.tag == .filter_set or !e0.fin) {
                return false;
            }
            const id = if (e0.tag == .tuple or e0.tag == .record or e0.tag == .fcn or
                (e0.tag == .set_enum and e0.b == 0))
                fr.id
            else blk: {
                if (value.ValuePool.is_set_tag(e0.tag) and e0.tag != .set_enum and
                    pool.known_size(fr.id) > @as(i64, @intCast(max_flat_nodes)))
                {
                    return false;
                }
                break :blk try pool.elems(fr.id);
            };
            const e = pool.get(id);
            if (e.n == 0) {
                _ = self.build_stack.pop();
                _ = try self.flatten_leaf(checker, id, used_mask);
                if (self.flat_nodes.items.len > max_flat_nodes) return false;
                continue;
            }
            const cc: usize = if (e.tag == .fcn) e.n * 2 else e.n;
            if (self.flat_nodes.items.len + cc + 1 > max_flat_nodes) return false;
            try self.flatten_push_children(checker, id);
        }
        assert(self.build_out.items.len == 1);
        return true;
    }

    fn flatten_row(self: *DirectSym, checker: anytype, r: []const ValueId) value.Error!?u64 {
        assert(r.len == checker.n);
        assert(self.block_count > 0);
        self.clear_flat_bufs();
        var used_mask: u64 = 0;
        for (r) |root_id| {
            value.truncate_list(&self.build_stack, 0);
            value.truncate_list(&self.build_out, 0);
            value.truncate_list(&self.build_has_sym, 0);
            if (!(try self.flatten_value(checker, root_id, &used_mask))) return null;
            try self.flat_roots.append(checker.gpa, self.build_out.items[0]);
        }
        assert(self.flat_roots.items.len == r.len);
        return used_mask;
    }

    fn refine_bottom_up(
        self: *DirectSym,
        color: *const [max_sym_elems]u16,
        first_round: bool,
    ) void {
        const nodes = self.flat_nodes.items;
        const nh = self.node_h.items;
        const chs = self.flat_children.items;
        const fds = self.flat_meta.items;
        assert(nh.len == nodes.len);
        assert(nodes.len > 0);
        for (nodes, 0..) |nd, i| {
            if (!first_round and nd.kind == .const_val) continue;
            nh[i] = switch (nd.kind) {
                .const_val => mix64(nd.fp.lo ^ std.math.rotl(u64, nd.fp.hi, 17)),
                .sym_elem => mix64(0x5359_4D00 ^ @as(u64, color[nd.elem_idx])),
                .tuple => blk: {
                    var h = mix64(0x5455_5000 ^ nd.child_len);
                    for (chs[nd.child_start .. nd.child_start + nd.child_len], 0..) |c, k| {
                        h = mix64(h ^ nh[c] ^ (@as(u64, k) *% 0x9E37_79B9_7F4A_7C15));
                    }
                    break :blk h;
                },
                .record => blk: {
                    var h = mix64(0x5245_4300 ^ nd.child_len);
                    const rc = chs[nd.child_start .. nd.child_start + nd.child_len];
                    const rf = fds[nd.meta_start .. nd.meta_start + nd.child_len];
                    for (rc, rf) |c, fd| {
                        h = mix64(h ^ nh[c] ^ (@as(u64, fd) *% 0x9E37_79B9_7F4A_7C15));
                    }
                    break :blk h;
                },
                .set_enum => blk: {
                    var sum: u64 = 0;
                    var xacc: u64 = 0;
                    for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                        const m = mix64(nh[c] ^ 0x5345_5400);
                        sum +%= m;
                        xacc ^= m;
                    }
                    break :blk mix64(sum ^ std.math.rotl(u64, xacc, 19) ^ nd.child_len);
                },
                .fcn => blk: {
                    const half = nd.child_len / 2;
                    const ks = chs[nd.child_start .. nd.child_start + half];
                    const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
                    var sum: u64 = 0;
                    var xacc: u64 = 0;
                    for (ks, vs) |kc, vc| {
                        const p = mix64(nh[kc] ^ std.math.rotl(u64, nh[vc], 23) ^ 0x4643_4E00);
                        sum +%= p;
                        xacc ^= p;
                    }
                    break :blk mix64(sum ^ std.math.rotl(u64, xacc, 29) ^ half);
                },
            };
        }
    }

    fn refine_top_down(
        self: *DirectSym,
        sig_lo: *[max_sym_elems]u64,
        sig_hi: *[max_sym_elems]u64,
    ) void {
        const nodes = self.flat_nodes.items;
        const nh = self.node_h.items;
        const ctxs = self.node_ctx.items;
        const chs = self.flat_children.items;
        const fds = self.flat_meta.items;
        assert(ctxs.len == nodes.len and self.elem_count <= max_sym_elems);
        @memset(sig_lo[0..self.elem_count], 0);
        @memset(sig_hi[0..self.elem_count], 0);
        for (self.flat_roots.items, 0..) |root_idx, v_idx| {
            ctxs[root_idx] = mix64(0x5641_5200 ^ @as(u64, v_idx));
        }
        var rev: usize = nodes.len;
        while (rev > 0) {
            rev -= 1;
            const nd = nodes[rev];
            const pctx = ctxs[rev];
            switch (nd.kind) {
                .const_val => {},
                .sym_elem => {
                    sig_lo[nd.elem_idx] +%= mix64(pctx ^ 0xA1A1_A1A1_A1A1_A1A1);
                    sig_hi[nd.elem_idx] ^= mix64_b(pctx ^ 0xB2B2_B2B2_B2B2_B2B2);
                },
                .tuple => {
                    for (chs[nd.child_start .. nd.child_start + nd.child_len], 0..) |c, k| {
                        const km = @as(u64, k) *% 0x9E37_79B9_7F4A_7C15;
                        ctxs[c] = mix64(pctx ^ mix64(0x5455_5001 ^ km ^ nh[rev]));
                    }
                },
                .record => {
                    const rc = chs[nd.child_start .. nd.child_start + nd.child_len];
                    const rf = fds[nd.meta_start .. nd.meta_start + nd.child_len];
                    for (rc, rf) |c, fd| {
                        const fm = @as(u64, fd) *% 0x9E37_79B9_7F4A_7C15;
                        ctxs[c] = mix64(pctx ^ mix64(0x5245_4301 ^ fm ^ nh[rev]));
                    }
                },
                .set_enum => {
                    const sc = mix64(0x5345_5401 ^ nh[rev]);
                    for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                        ctxs[c] = mix64(pctx ^ sc);
                    }
                },
                .fcn => {
                    const half = nd.child_len / 2;
                    const ks = chs[nd.child_start .. nd.child_start + half];
                    const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
                    for (ks, vs) |kc, vc| {
                        ctxs[kc] = mix64(
                            pctx ^ mix64(0x464B_0001 ^ nh[vc] ^ std.math.rotl(u64, nh[rev], 13)),
                        );
                        ctxs[vc] = mix64(
                            pctx ^ mix64(0x4656_0002 ^ nh[kc] ^ std.math.rotl(u64, nh[rev], 29)),
                        );
                    }
                },
            }
        }
    }

    fn elem_key_less(
        a: u8,
        b: u8,
        used_mask: u64,
        color: *const [max_sym_elems]u16,
        sig_lo: *const [max_sym_elems]u64,
        sig_hi: *const [max_sym_elems]u64,
    ) bool {
        assert(a < max_sym_elems and b < max_sym_elems);
        assert(a != b);
        const ua = (used_mask >> @intCast(a)) & 1;
        const ub = (used_mask >> @intCast(b)) & 1;
        if (ua != ub) return ua > ub;
        if (color[a] != color[b]) return color[a] < color[b];
        if (sig_lo[a] != sig_lo[b]) return sig_lo[a] < sig_lo[b];
        return sig_hi[a] < sig_hi[b];
    }

    fn same_elem_key(
        a: u8,
        b: u8,
        used_mask: u64,
        color: *const [max_sym_elems]u16,
        sig_lo: *const [max_sym_elems]u64,
        sig_hi: *const [max_sym_elems]u64,
    ) bool {
        assert(a < max_sym_elems and b < max_sym_elems);
        assert(a != b);
        const ua = (used_mask >> @intCast(a)) & 1;
        const ub = (used_mask >> @intCast(b)) & 1;
        return ua == ub and color[a] == color[b] and
            sig_lo[a] == sig_lo[b] and sig_hi[a] == sig_hi[b];
    }

    fn sort_and_recolor_blocks(
        self: *DirectSym,
        used_mask: u64,
        color: *[max_sym_elems]u16,
        sig_lo: *const [max_sym_elems]u64,
        sig_hi: *const [max_sym_elems]u64,
        order: *[max_sym_elems]u8,
    ) struct { num_colors: u16, has_used_tie: bool } {
        assert(self.block_count > 0 and self.elem_count <= max_sym_elems);
        const new_color = &self.new_color_buf;
        @memset(new_color[0..self.elem_count], 0);
        var next_c: u16 = 0;
        var has_tie = false;
        for (0..self.block_count) |b| {
            const off = self.block_off[b];
            const len = self.block_len[b];
            for (0..len) |i| order[off + i] = @intCast(off + i);
            var i: usize = 1;
            while (i < len) : (i += 1) {
                const cur = order[off + i];
                var j = i;
                while (j > 0 and elem_key_less(
                    cur,
                    order[off + j - 1],
                    used_mask,
                    color,
                    sig_lo,
                    sig_hi,
                )) : (j -= 1) {
                    order[off + j] = order[off + j - 1];
                }
                order[off + j] = cur;
            }
            for (0..len) |k| {
                const e = order[off + k];
                if (k > 0) {
                    const prev = order[off + k - 1];
                    if (!same_elem_key(prev, e, used_mask, color, sig_lo, sig_hi)) {
                        next_c += 1;
                    } else if (((used_mask >> @intCast(e)) & 1) != 0) {
                        has_tie = true;
                    }
                }
                new_color[e] = next_c;
            }
            next_c += 1;
        }
        @memcpy(color[0..self.elem_count], new_color[0..self.elem_count]);
        assert(next_c >= self.block_count);
        return .{ .num_colors = next_c, .has_used_tie = has_tie };
    }

    fn refine_colors(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        used_mask: u64,
        color: *[max_sym_elems]u16,
        order: *[max_sym_elems]u8,
    ) BfsError!void {
        assert(self.block_count > 0 and self.elem_count <= max_sym_elems);
        for (0..self.elem_count) |idx| color[idx] = self.elem_block[idx];
        const sig_lo = &self.sig_lo_buf;
        const sig_hi = &self.sig_hi_buf;
        if (used_mask == 0) {
            @memset(sig_lo[0..self.elem_count], 0);
            @memset(sig_hi[0..self.elem_count], 0);
            _ = self.sort_and_recolor_blocks(used_mask, color, sig_lo, sig_hi, order);
            return;
        }
        const n_nodes = self.flat_nodes.items.len;
        assert(n_nodes > 0);
        try ensure_len_uninit(gpa, &self.node_h, n_nodes);
        try ensure_len_uninit(gpa, &self.node_ctx, n_nodes);
        var prev_colors: u16 = self.block_count;
        var round: u8 = 0;
        while (round < 6) : (round += 1) {
            self.refine_bottom_up(color, round == 0);
            self.refine_top_down(sig_lo, sig_hi);
            const res = self.sort_and_recolor_blocks(used_mask, color, sig_lo, sig_hi, order);
            if (!res.has_used_tie) break;
            if (res.num_colors == prev_colors) break;
            prev_colors = res.num_colors;
        }
    }

    fn build_perm_cells(
        self: *const DirectSym,
        used_mask: u64,
        color: *const [max_sym_elems]u16,
        order: *const [max_sym_elems]u8,
        fwd: *[max_sym_elems]u8,
        perm_cells: *[max_perm_cells]PermCell,
        n_perm: *usize,
    ) u32 {
        assert(self.block_count > 0 and self.elem_count <= max_sym_elems);
        n_perm.* = 0;
        var p_used: u64 = 1;
        for (0..self.block_count) |b| {
            const off = self.block_off[b];
            const len = self.block_len[b];
            var k: usize = 0;
            while (k < len) {
                const start_e = order[off + k];
                if (((used_mask >> @intCast(start_e)) & 1) == 0) break;
                const c = color[start_e];
                var end_k = k + 1;
                while (end_k < len and color[order[off + end_k]] == c and
                    ((used_mask >> @intCast(order[off + end_k])) & 1) != 0) : (end_k += 1)
                {}
                const sz = end_k - k;
                if (sz == 1) {
                    fwd[start_e] = @intCast(k);
                } else {
                    if (sz > 5 or n_perm.* >= max_perm_cells) return 257;
                    p_used = p_used *| sat_factorial(sz);
                    if (p_used > 256) return 257;
                    var pc: PermCell = .{
                        .block = @intCast(b),
                        .len = @intCast(sz),
                        .dst_start = @intCast(k),
                    };
                    for (0..sz) |j| pc.src[j] = order[off + k + j];
                    perm_cells[n_perm.*] = pc;
                    n_perm.* += 1;
                }
                k = end_k;
            }
        }
        assert(p_used >= 1 and p_used <= 256);
        return @intCast(p_used);
    }

    fn apply_cell_perm(
        sz: u8,
        rank: u32,
        src: []const u8,
        dst_start: u8,
        fwd: *[max_sym_elems]u8,
    ) void {
        assert(sz >= 2 and sz <= 5);
        assert(src.len == sz);
        var avail: [5]u8 = .{ 0, 1, 2, 3, 4 };
        var rem = rank;
        var rem_len: u32 = sz;
        for (0..sz) |j| {
            const pick = rem % rem_len;
            rem /= rem_len;
            fwd[src[j]] = dst_start + avail[pick];
            var t: u32 = pick;
            while (t + 1 < rem_len) : (t += 1) avail[t] = avail[t + 1];
            rem_len -= 1;
        }
    }

    fn fp_flat_ordered(self: *const DirectSym, nd: FlatNode) value.Fp128 {
        const fps = self.fp_buf.items;
        const chs = self.flat_children.items;
        const fds = self.flat_meta.items;
        assert(nd.kind == .tuple or nd.kind == .record);
        assert(nd.child_start + nd.child_len <= chs.len);
        if (nd.kind == .tuple) {
            var lo = mix64(0x5455_504C_4500_0000 ^ @as(u64, nd.child_len));
            var hi = mix64_b(0x5455_504C_4511_1111 ^ (@as(u64, nd.child_len) << 7));
            for (chs[nd.child_start .. nd.child_start + nd.child_len], 0..) |ch, k| {
                const cf = fps[ch];
                lo = mix64(lo ^ cf.lo ^ (@as(u64, k) *% 0x9E37_79B9_7F4A_7C15));
                hi = mix64_b(hi ^ cf.hi ^ (@as(u64, k) *% 0x517C_C1B7_2722_0A95));
            }
            return .{ .lo = lo | 1, .hi = hi | 1 };
        }
        var lo = mix64(0x5245_434F_5244_0000 ^ @as(u64, nd.child_len));
        var hi = mix64_b(0x5245_434F_5244_1111 ^ (@as(u64, nd.child_len) << 7));
        const rc = chs[nd.child_start .. nd.child_start + nd.child_len];
        const rf = fds[nd.meta_start .. nd.meta_start + nd.child_len];
        for (rc, rf) |ch, fd| {
            const cf = fps[ch];
            lo = mix64(lo ^ cf.lo ^ (@as(u64, fd) *% 0x9E37_79B9_7F4A_7C15));
            hi = mix64_b(hi ^ cf.hi ^ (@as(u64, fd) *% 0xBF58_476D_1CE4_E5B9));
        }
        return .{ .lo = lo | 1, .hi = hi | 1 };
    }

    fn fp_flat_unordered(self: *const DirectSym, nd: FlatNode) value.Fp128 {
        const fps = self.fp_buf.items;
        const chs = self.flat_children.items;
        assert(nd.kind == .set_enum or nd.kind == .fcn);
        assert(nd.child_start + nd.child_len <= chs.len);
        if (nd.kind == .set_enum) {
            var sum128: u128 = 0;
            var x_lo: u64 = 0;
            var x_hi: u64 = 0;
            for (chs[nd.child_start .. nd.child_start + nd.child_len]) |ch| {
                const cf = fps[ch];
                const mlo = mix64(cf.lo ^ 0x5345_5431);
                const mhi = mix64_b(cf.hi ^ 0x5345_5432);
                sum128 +%= (@as(u128, mhi) << 64) | mlo;
                x_lo ^= mlo;
                x_hi ^= mhi;
            }
            const sum_lo: u64 = @truncate(sum128);
            const sum_hi: u64 = @truncate(sum128 >> 64);
            const fin = mix128(.{
                .lo = mix64(sum_lo ^ @as(u64, nd.child_len)) ^ std.math.rotl(u64, x_lo, 19),
                .hi = mix64_b(sum_hi ^ (@as(u64, nd.child_len) << 11)) ^
                    std.math.rotl(u64, x_hi, 31),
            });
            return .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
        }
        const half = nd.child_len / 2;
        const ks = chs[nd.child_start .. nd.child_start + half];
        const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
        var sum128: u128 = 0;
        var x_lo: u64 = 0;
        var x_hi: u64 = 0;
        for (ks, vs) |kc, vc| {
            const kf = fps[kc];
            const vf = fps[vc];
            const plo = mix64(kf.lo ^ std.math.rotl(u64, vf.lo, 23) ^ 0x4643_4E31);
            const phi = mix64_b(kf.hi ^ std.math.rotl(u64, vf.hi, 37) ^ 0x4643_4E32);
            sum128 +%= (@as(u128, phi) << 64) | plo;
            x_lo ^= plo;
            x_hi ^= phi;
        }
        const sum_lo: u64 = @truncate(sum128);
        const sum_hi: u64 = @truncate(sum128 >> 64);
        const fin = mix128(.{
            .lo = mix64(sum_lo ^ @as(u64, half)) ^ std.math.rotl(u64, x_lo, 29),
            .hi = mix64_b(sum_hi ^ (@as(u64, half) << 13)) ^ std.math.rotl(u64, x_hi, 43),
        });
        return .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
    }

    fn fp_flat_permuted(self: *DirectSym, fwd: *const [max_sym_elems]u8) value.Fp128 {
        const nodes = self.flat_nodes.items;
        const fps = self.fp_buf.items;
        assert(fps.len == nodes.len and nodes.len > 0);
        assert(self.flat_roots.items.len > 0);
        for (nodes, 0..) |nd, i| {
            fps[i] = switch (nd.kind) {
                .const_val => nd.fp,
                .sym_elem => blk: {
                    const target = self.block_off[self.elem_block[nd.elem_idx]] + fwd[nd.elem_idx];
                    break :blk self.elem_fps[target];
                },
                .tuple, .record => self.fp_flat_ordered(nd),
                .set_enum, .fcn => self.fp_flat_unordered(nd),
            };
        }
        var acc: value.Fp128 = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        for (self.flat_roots.items, 0..) |root_idx, v_idx| {
            const term = var_term128(@intCast(v_idx), fps[root_idx]);
            acc = fp128_add(acc, term);
        }
        return acc;
    }

    fn build_moving_nodes(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        moving_mask: u64,
    ) BfsError!void {
        const nodes = self.flat_nodes.items;
        const chs = self.flat_children.items;
        assert(nodes.len > 0);
        assert(moving_mask != 0);
        try ensure_len_uninit(gpa, &self.moving_flags, nodes.len);
        value.truncate_list(&self.moving_idx, 0);
        value.truncate_list(&self.moving_roots, 0);
        for (nodes, 0..) |nd, i| {
            const mv: u8 = switch (nd.kind) {
                .const_val => 0,
                .sym_elem => blk: {
                    const bit = @as(u64, 1) << @intCast(nd.elem_idx);
                    break :blk @intFromBool((moving_mask & bit) != 0);
                },
                .tuple, .record, .set_enum, .fcn => blk: {
                    var any: u8 = 0;
                    for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                        if (self.moving_flags.items[c] != 0) {
                            any = 1;
                            break;
                        }
                    }
                    break :blk any;
                },
            };
            self.moving_flags.items[i] = mv;
            if (mv != 0) try self.moving_idx.append(gpa, @intCast(i));
        }
        for (self.flat_roots.items, 0..) |root_idx, v_idx| {
            if (self.moving_flags.items[root_idx] != 0) {
                try self.moving_roots.append(gpa, @intCast(v_idx));
            }
        }
    }

    fn fp_flat_permuted_subset(
        self: *DirectSym,
        fwd: *const [max_sym_elems]u8,
        fixed_acc: value.Fp128,
    ) value.Fp128 {
        const nodes = self.flat_nodes.items;
        const fps = self.fp_buf.items;
        assert(fps.len == nodes.len and nodes.len > 0);
        assert(self.flat_roots.items.len > 0);
        for (self.moving_idx.items) |idx| {
            const nd = nodes[idx];
            fps[idx] = switch (nd.kind) {
                .const_val => nd.fp,
                .sym_elem => blk: {
                    const target = self.block_off[self.elem_block[nd.elem_idx]] + fwd[nd.elem_idx];
                    break :blk self.elem_fps[target];
                },
                .tuple, .record => self.fp_flat_ordered(nd),
                .set_enum, .fcn => self.fp_flat_unordered(nd),
            };
        }
        var acc = fixed_acc;
        for (self.moving_roots.items) |v_idx| {
            const root_idx = self.flat_roots.items[v_idx];
            const term = var_term128(v_idx, fps[root_idx]);
            acc = fp128_add(acc, term);
        }
        return acc;
    }

    fn ensure_orbit_cache(self: *DirectSym, gpa: std.mem.Allocator) BfsError!void {
        assert(self.small_m >= 2 and self.small_m <= max_small_group);
        assert(self.elem_count <= max_small_elems);
        if (self.orbit_slots.len == orbit_cache_size) return;
        const slots = try gpa.alloc(OrbitSlot, orbit_cache_size);
        errdefer gpa.free(slots);
        @memset(slots, .{});
        const fps = try gpa.alloc(value.Fp128, orbit_cache_size * @as(usize, self.small_m));
        errdefer gpa.free(fps);
        try self.orb_stack.ensureTotalCapacity(gpa, 64);
        try self.orb_res.ensureTotalCapacity(gpa, 128);
        try self.orb_fp_stk.ensureTotalCapacity(gpa, 64 * @as(usize, self.small_m));
        try self.packed_orb_res.ensureTotalCapacity(gpa, 128);
        try self.packed_orb_fps.ensureTotalCapacity(gpa, 64 * @as(usize, self.small_m));
        self.orbit_slots = slots;
        self.orbit_fps = fps;
    }

    inline fn orbit_epoch(self: *const DirectSym, pool: *const value.ValuePool, id: ValueId) u64 {
        assert(id != none);
        assert(self.orbit_level_epoch > 0);
        if (!value.ValuePool.is_scratch(id)) return 1;
        if (pool.curr_entries > 0 and (id & ~value.scratch_bit) < pool.curr_entries) {
            return 2 +% (self.orbit_level_epoch << 1);
        }
        return (@as(u64, 1) << 63) | ((self.orbit_level_epoch << 32) ^ pool.scratch_epoch);
    }

    inline fn orbit_slot_idx(id: ValueId) usize {
        assert(id != none);
        return @as(usize, @truncate((id *% 0x9E37_79B1) >> 20)) & orbit_cache_mask;
    }

    inline fn orb_res_fp(self: *const DirectSym, r: OrbRes, p: usize) value.Fp128 {
        assert(p < self.small_m);
        if (!r.is_sym) return r.const_fp;
        if ((r.fp_off & orbit_sym_tag) != 0) {
            return self.small_elem_fps[r.fp_off & ~orbit_sym_tag][p];
        }
        return self.orb_fp_stk.items[r.fp_off + p];
    }

    fn orb_try_fast(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        id: ValueId,
    ) value.Error!?OrbRes {
        assert(id != none and self.small_m >= 2);
        const e = pool.get(id);
        switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => {
                return .{
                    .is_sym = false,
                    .const_fp = try Checker.fingerprint_value(pool, id),
                    .fp_off = 0,
                };
            },
            .model_v => {
                if (self.lookup_sym(e.a)) |idx| {
                    assert(idx < max_small_elems);
                    return .{ .is_sym = true, .const_fp = .zero, .fp_off = orbit_sym_tag | idx };
                }
                return .{
                    .is_sym = false,
                    .const_fp = try Checker.fingerprint_value(pool, id),
                    .fp_off = 0,
                };
            },
            else => {},
        }
        const sidx = orbit_slot_idx(id);
        const slot = self.orbit_slots[sidx];
        if (slot.vid == id and slot.epoch == self.orbit_epoch(pool, id)) {
            if (!slot.is_sym) {
                return .{ .is_sym = false, .const_fp = slot.const_fp, .fp_off = 0 };
            }
            const m: usize = self.small_m;
            const off: u32 = @intCast(self.orb_fp_stk.items.len);
            try self.orb_fp_stk.appendSlice(gpa, self.orbit_fps[sidx * m ..][0..m]);
            return .{ .is_sym = true, .const_fp = .zero, .fp_off = off };
        }
        return null;
    }

    fn orb_store_cache(
        self: *DirectSym,
        pool: *const value.ValuePool,
        id: ValueId,
        is_sym: bool,
        const_fp: value.Fp128,
        sym_fps: []const value.Fp128,
    ) void {
        assert(id != none and self.orbit_slots.len == orbit_cache_size);
        const m: usize = self.small_m;
        const sidx = orbit_slot_idx(id);
        self.orbit_slots[sidx] = .{
            .vid = id,
            .epoch = self.orbit_epoch(pool, id),
            .is_sym = is_sym,
            .const_fp = const_fp,
        };
        if (is_sym) {
            assert(sym_fps.len == m);
            @memcpy(self.orbit_fps[sidx * m ..][0..m], sym_fps);
        }
    }

    fn orb_compute_ordered(
        self: *const DirectSym,
        pool: *const value.ValuePool,
        fr: OrbFrame,
        kids: []const OrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        assert(m >= 2 and m <= max_small_group);
        assert(fr.tag == .tuple or fr.tag == .record);
        const is_tup = fr.tag == .tuple;
        const fnames = if (is_tup) &.{} else pool.kids_slice(fr.norm_id)[0..kids.len];
        var init_lo = if (is_tup)
            mix64(0x5455_504C_4500_0000 ^ @as(u64, kids.len))
        else
            mix64(0x5245_434F_5244_0000 ^ @as(u64, kids.len));
        var init_hi = if (is_tup)
            mix64_b(0x5455_504C_4511_1111 ^ (@as(u64, kids.len) << 7))
        else
            mix64_b(0x5245_434F_5244_1111 ^ (@as(u64, kids.len) << 7));
        var first_sym: usize = 0;
        while (first_sym < kids.len and !kids[first_sym].is_sym) : (first_sym += 1) {
            const salt_lo = if (is_tup)
                @as(u64, first_sym) *% 0x9E37_79B9_7F4A_7C15
            else
                @as(u64, fnames[first_sym]) *% 0x9E37_79B9_7F4A_7C15;
            const salt_hi = if (is_tup)
                @as(u64, first_sym) *% 0x517C_C1B7_2722_0A95
            else
                @as(u64, fnames[first_sym]) *% 0xBF58_476D_1CE4_E5B9;
            init_lo = mix64(init_lo ^ kids[first_sym].const_fp.lo ^ salt_lo);
            init_hi = mix64_b(init_hi ^ kids[first_sym].const_fp.hi ^ salt_hi);
        }
        var lo: [max_small_group]u64 = undefined;
        var hi: [max_small_group]u64 = undefined;
        @memset(lo[0..m], init_lo);
        @memset(hi[0..m], init_hi);
        for (kids[first_sym..], first_sym..) |kr, k| {
            const salt_lo = if (is_tup)
                @as(u64, k) *% 0x9E37_79B9_7F4A_7C15
            else
                @as(u64, fnames[k]) *% 0x9E37_79B9_7F4A_7C15;
            const salt_hi = if (is_tup)
                @as(u64, k) *% 0x517C_C1B7_2722_0A95
            else
                @as(u64, fnames[k]) *% 0xBF58_476D_1CE4_E5B9;
            if (!kr.is_sym) {
                const clo = kr.const_fp.lo ^ salt_lo;
                const chi = kr.const_fp.hi ^ salt_hi;
                for (0..m) |p| {
                    lo[p] = mix64(lo[p] ^ clo);
                    hi[p] = mix64_b(hi[p] ^ chi);
                }
            } else {
                for (0..m) |p| {
                    const cf = self.orb_res_fp(kr, p);
                    lo[p] = mix64(lo[p] ^ cf.lo ^ salt_lo);
                    hi[p] = mix64_b(hi[p] ^ cf.hi ^ salt_hi);
                }
            }
        }
        for (0..m) |p| out[p] = .{ .lo = lo[p] | 1, .hi = hi[p] | 1 };
    }

    fn orb_compute_set(
        self: *const DirectSym,
        kids: []const OrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        assert(m >= 2 and m <= max_small_group);
        assert(kids.len > 0);
        var sums: [max_small_group]u128 = @splat(0);
        var x_lo: [max_small_group]u64 = @splat(0);
        var x_hi: [max_small_group]u64 = @splat(0);
        var c_sum: u128 = 0;
        var c_xlo: u64 = 0;
        var c_xhi: u64 = 0;
        for (kids) |kr| {
            if (!kr.is_sym) {
                const mlo = mix64(kr.const_fp.lo ^ 0x5345_5431);
                const mhi = mix64_b(kr.const_fp.hi ^ 0x5345_5432);
                c_sum +%= (@as(u128, mhi) << 64) | mlo;
                c_xlo ^= mlo;
                c_xhi ^= mhi;
            } else if ((kr.fp_off & orbit_sym_tag) != 0) {
                const e = kr.fp_off & ~orbit_sym_tag;
                const b = self.elem_block[e];
                const boff = self.block_off[b];
                const blen = self.block_len[b];
                assert(blen <= 4);
                var mlo_t: [4]u64 = undefined;
                var mhi_t: [4]u64 = undefined;
                var add_t: [4]u128 = undefined;
                for (0..blen) |j| {
                    const ef = self.elem_fps[boff + j];
                    mlo_t[j] = mix64(ef.lo ^ 0x5345_5431);
                    mhi_t[j] = mix64_b(ef.hi ^ 0x5345_5432);
                    add_t[j] = (@as(u128, mhi_t[j]) << 64) | mlo_t[j];
                }
                const imgs = &self.small_elem_img[e];
                for (0..m) |p| {
                    const j = imgs[p];
                    sums[p] +%= add_t[j];
                    x_lo[p] ^= mlo_t[j];
                    x_hi[p] ^= mhi_t[j];
                }
            } else {
                const base_fps = self.orb_fp_stk.items[kr.fp_off..][0..m];
                for (0..m) |p| {
                    const mlo = mix64(base_fps[p].lo ^ 0x5345_5431);
                    const mhi = mix64_b(base_fps[p].hi ^ 0x5345_5432);
                    sums[p] +%= (@as(u128, mhi) << 64) | mlo;
                    x_lo[p] ^= mlo;
                    x_hi[p] ^= mhi;
                }
            }
        }
        for (0..m) |p| {
            const s = sums[p] +% c_sum;
            const xl = x_lo[p] ^ c_xlo;
            const xh = x_hi[p] ^ c_xhi;
            const fin = mix128(.{
                .lo = mix64(@as(u64, @truncate(s)) ^ @as(u64, kids.len)) ^
                    std.math.rotl(u64, xl, 19),
                .hi = mix64_b(@as(u64, @truncate(s >> 64)) ^ (@as(u64, kids.len) << 11)) ^
                    std.math.rotl(u64, xh, 31),
            });
            out[p] = .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
        }
    }

    fn orb_compute_fcn(
        self: *const DirectSym,
        kids: []const OrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        assert(m >= 2 and m <= max_small_group);
        assert(kids.len >= 2 and (kids.len & 1) == 0);
        var sums: [max_small_group]u128 = @splat(0);
        var x_lo: [max_small_group]u64 = @splat(0);
        var x_hi: [max_small_group]u64 = @splat(0);
        var c_sum: u128 = 0;
        var c_xlo: u64 = 0;
        var c_xhi: u64 = 0;
        const half = kids.len / 2;
        for (kids[0..half], kids[half..kids.len]) |kr, vr| {
            if (!kr.is_sym and !vr.is_sym) {
                const plo = mix64(
                    kr.const_fp.lo ^ std.math.rotl(u64, vr.const_fp.lo, 23) ^ 0x4643_4E31,
                );
                const phi = mix64_b(
                    kr.const_fp.hi ^ std.math.rotl(u64, vr.const_fp.hi, 37) ^ 0x4643_4E32,
                );
                c_sum +%= (@as(u128, phi) << 64) | plo;
                c_xlo ^= plo;
                c_xhi ^= phi;
            } else {
                for (0..m) |p| {
                    const kf = self.orb_res_fp(kr, p);
                    const vf = self.orb_res_fp(vr, p);
                    const plo = mix64(kf.lo ^ std.math.rotl(u64, vf.lo, 23) ^ 0x4643_4E31);
                    const phi = mix64_b(kf.hi ^ std.math.rotl(u64, vf.hi, 37) ^ 0x4643_4E32);
                    sums[p] +%= (@as(u128, phi) << 64) | plo;
                    x_lo[p] ^= plo;
                    x_hi[p] ^= phi;
                }
            }
        }
        for (0..m) |p| {
            const s = sums[p] +% c_sum;
            const xl = x_lo[p] ^ c_xlo;
            const xh = x_hi[p] ^ c_xhi;
            const fin = mix128(.{
                .lo = mix64(@as(u64, @truncate(s)) ^ @as(u64, half)) ^
                    std.math.rotl(u64, xl, 29),
                .hi = mix64_b(@as(u64, @truncate(s >> 64)) ^ (@as(u64, half) << 13)) ^
                    std.math.rotl(u64, xh, 43),
            });
            out[p] = .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
        }
    }

    fn orb_pop_compound(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        fr: OrbFrame,
    ) value.Error!void {
        assert(self.orb_res.items.len == fr.res_base + fr.child_count);
        const kids = self.orb_res.items[fr.res_base..];
        var any_sym = false;
        for (kids) |kr| if (kr.is_sym) {
            any_sym = true;
            break;
        };
        if (!any_sym) {
            const fp = try Checker.fingerprint_value(pool, fr.norm_id);
            self.orb_store_cache(pool, fr.orig_id, false, fp, &.{});
            value.truncate_list(&self.orb_res, fr.res_base);
            value.truncate_list(&self.orb_fp_stk, fr.fp_base);
            try self.orb_res.append(gpa, .{ .is_sym = false, .const_fp = fp, .fp_off = 0 });
            return;
        }
        var out: [max_small_group]value.Fp128 = undefined;
        if (fr.tag == .tuple or fr.tag == .record) {
            self.orb_compute_ordered(pool, fr, kids, &out);
        } else if (fr.tag == .set_enum) {
            self.orb_compute_set(kids, &out);
        } else {
            self.orb_compute_fcn(kids, &out);
        }
        const m: usize = self.small_m;
        self.orb_store_cache(pool, fr.orig_id, true, .zero, out[0..m]);
        value.truncate_list(&self.orb_res, fr.res_base);
        value.truncate_list(&self.orb_fp_stk, fr.fp_base);
        const off: u32 = @intCast(self.orb_fp_stk.items.len);
        try self.orb_fp_stk.appendSlice(gpa, out[0..m]);
        try self.orb_res.append(gpa, .{ .is_sym = true, .const_fp = .zero, .fp_off = off });
    }

    fn orb_expand_node(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        orig_id: ValueId,
    ) value.Error!bool {
        assert(self.orb_stack.items.len > 0 and orig_id != none);
        const e0 = pool.get(orig_id);
        if (e0.tag == .undef or e0.tag == .lazy_fcn or e0.tag == .filter_set or !e0.fin) {
            return false;
        }
        const nid = if (e0.tag == .tuple or e0.tag == .record or e0.tag == .fcn or
            (e0.tag == .set_enum and e0.b == 0))
            orig_id
        else blk: {
            if (value.ValuePool.is_set_tag(e0.tag) and e0.tag != .set_enum and
                pool.known_size(orig_id) > @as(i64, @intCast(max_flat_nodes)))
            {
                return false;
            }
            break :blk try pool.elems(orig_id);
        };
        const e = pool.get(nid);
        if (e.n == 0) {
            _ = self.orb_stack.pop();
            const fp = try Checker.fingerprint_value(pool, nid);
            self.orb_store_cache(pool, orig_id, false, fp, &.{});
            try self.orb_res.append(gpa, .{ .is_sym = false, .const_fp = fp, .fp_off = 0 });
            return true;
        }
        const cc: u32 = if (e.tag == .fcn) e.n * 2 else e.n;
        const start: u32 = if (e.tag == .record) e.n else 0;
        const top = &self.orb_stack.items[self.orb_stack.items.len - 1];
        top.norm_id = nid;
        top.tag = e.tag;
        top.child_count = cc;
        top.res_base = @intCast(self.orb_res.items.len);
        top.fp_base = @intCast(self.orb_fp_stk.items.len);
        top.expanded = true;
        const kids = pool.kids_slice(nid)[start .. start + cc];
        try self.orb_stack.ensureUnusedCapacity(gpa, kids.len);
        var k: usize = kids.len;
        while (k > 0) {
            k -= 1;
            self.orb_stack.appendAssumeCapacity(.{
                .orig_id = kids[k],
                .norm_id = none,
                .tag = .undef,
                .child_count = 0,
                .res_base = 0,
                .fp_base = 0,
            });
        }
        return true;
    }

    fn orb_eval_value(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        root_id: ValueId,
    ) value.Error!?OrbRes {
        assert(root_id != none and self.small_m >= 2);
        value.truncate_list(&self.orb_stack, 0);
        value.truncate_list(&self.orb_res, 0);
        value.truncate_list(&self.orb_fp_stk, 0);
        if (try self.orb_try_fast(gpa, pool, root_id)) |fast| return fast;
        try self.orb_stack.append(gpa, .{
            .orig_id = root_id,
            .norm_id = none,
            .tag = .undef,
            .child_count = 0,
            .res_base = 0,
            .fp_base = 0,
        });
        var steps: u32 = 0;
        while (self.orb_stack.items.len > 0) : (steps += 1) {
            if (steps > max_flat_nodes * 4) return null;
            const fr = self.orb_stack.items[self.orb_stack.items.len - 1];
            if (fr.expanded) {
                _ = self.orb_stack.pop();
                try self.orb_pop_compound(gpa, pool, fr);
                continue;
            }
            if (try self.orb_try_fast(gpa, pool, fr.orig_id)) |fast| {
                _ = self.orb_stack.pop();
                try self.orb_res.append(gpa, fast);
                continue;
            }
            if (!(try self.orb_expand_node(gpa, pool, fr.orig_id))) return null;
        }
        assert(self.orb_res.items.len == 1);
        return self.orb_res.items[0];
    }

    inline fn min_orbit_acc(acc: *const [max_small_group]value.Fp128, m: usize) value.Fp128 {
        assert(m >= 2 and m <= max_small_group);
        assert(acc.len == max_small_group);
        var best = acc[0];
        for (1..m) |p| {
            const cand = acc[p];
            if (cand.hi < best.hi or (cand.hi == best.hi and cand.lo < best.lo)) best = cand;
        }
        return mix128(best);
    }

    fn canonical_fp_small(
        self: *DirectSym,
        checker: anytype,
        r: []const ValueId,
    ) value.Error!?value.Fp128 {
        assert(r.len == checker.n and self.small_m >= 2);
        try self.ensure_orbit_cache(checker.gpa);
        const m: usize = self.small_m;
        var acc: [max_small_group]value.Fp128 = undefined;
        for (0..m) |p| acc[p] = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        for (r, 0..) |vid, v_idx| {
            const orb = (try self.orb_eval_value(checker.gpa, &checker.env.pool, vid)) orelse {
                return null;
            };
            if (!orb.is_sym) {
                const term = var_term128(@intCast(v_idx), orb.const_fp);
                for (0..m) |p| {
                    acc[p] = fp128_add(acc[p], term);
                }
            } else {
                for (0..m) |p| {
                    const term = var_term128(@intCast(v_idx), self.orb_res_fp(orb, p));
                    acc[p] = fp128_add(acc[p], term);
                }
            }
        }
        return min_orbit_acc(&acc, m);
    }

    fn seed_orbit_parent_var(
        self: *DirectSym,
        checker: anytype,
        vid: ValueId,
        v_idx: usize,
        delta: bool,
    ) value.Error!bool {
        const m: usize = self.small_m;
        assert(m >= 2 and (v_idx + 1) * m <= self.orbit_parent_vars.items.len);
        assert(vid != none);
        const orb = (try self.orb_eval_value(checker.gpa, &checker.env.pool, vid)) orelse {
            self.orbit_parent_sid = no_parent;
            value.truncate_list(&self.orbit_parent_vids, 0);
            return false;
        };
        const dst = self.orbit_parent_vars.items[v_idx * m ..][0..m];
        if (!orb.is_sym) {
            const term = var_term128(@intCast(v_idx), orb.const_fp);
            for (0..m) |p| {
                const prev = if (delta) dst[p] else value.Fp128.zero;
                dst[p] = term;
                self.orbit_parent_acc[p] = fp128_delta(self.orbit_parent_acc[p], prev, term);
            }
        } else {
            for (0..m) |p| {
                const term = var_term128(@intCast(v_idx), self.orb_res_fp(orb, p));
                const prev = if (delta) dst[p] else value.Fp128.zero;
                dst[p] = term;
                self.orbit_parent_acc[p] = fp128_delta(self.orbit_parent_acc[p], prev, term);
            }
        }
        return true;
    }

    fn seed_orbit_parent(
        self: *DirectSym,
        checker: anytype,
        sid: u32,
        s: []const ValueId,
    ) value.Error!bool {
        assert(s.len == checker.n and self.small_m >= 2);
        assert(self.small_m <= max_small_group);
        try self.ensure_orbit_cache(checker.gpa);
        const m: usize = self.small_m;
        if (self.orbit_parent_sid != no_parent and
            self.orbit_parent_level == self.orbit_level_epoch and
            self.orbit_parent_vids.items.len == s.len and
            self.orbit_parent_vars.items.len == s.len * m)
        {
            var diff: usize = 0;
            for (s, self.orbit_parent_vids.items) |nv, ov| if (nv != ov) {
                diff += 1;
            };
            if (diff * 2 < s.len) {
                for (s, 0..) |vid, v_idx| {
                    if (self.orbit_parent_vids.items[v_idx] == vid) continue;
                    if (!try self.seed_orbit_parent_var(checker, vid, v_idx, true)) return false;
                    self.orbit_parent_vids.items[v_idx] = vid;
                }
                self.orbit_parent_sid = sid;
                return true;
            }
        }
        try ensure_len_uninit(checker.gpa, &self.orbit_parent_vars, s.len * m);
        try ensure_len_uninit(checker.gpa, &self.orbit_parent_vids, s.len);
        for (0..m) |p| {
            self.orbit_parent_acc[p] = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        }
        for (s, 0..) |vid, v_idx| {
            if (!try self.seed_orbit_parent_var(checker, vid, v_idx, false)) return false;
            self.orbit_parent_vids.items[v_idx] = vid;
        }
        self.orbit_parent_sid = sid;
        self.orbit_parent_level = self.orbit_level_epoch;
        return true;
    }

    fn canonical_fp_small_delta(
        self: *DirectSym,
        checker: anytype,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
    ) value.Error!?value.Fp128 {
        assert(s.len == checker.n and t.len == checker.n and self.small_m >= 2);
        const m: usize = self.small_m;
        if (self.orbit_parent_sid != sid or self.orbit_parent_level != self.orbit_level_epoch or
            self.orbit_parent_vars.items.len != s.len * m)
        {
            if (!(try self.seed_orbit_parent(checker, sid, s))) return null;
        }
        var acc: [max_small_group]value.Fp128 = undefined;
        @memcpy(acc[0..m], self.orbit_parent_acc[0..m]);
        for (s, t, 0..) |sv, tv, v_idx| {
            if (sv == tv) continue;
            const orb = (try self.orb_eval_value(checker.gpa, &checker.env.pool, tv)) orelse {
                return null;
            };
            const old = self.orbit_parent_vars.items[v_idx * m ..][0..m];
            if (!orb.is_sym) {
                const nt = var_term128(@intCast(v_idx), orb.const_fp);
                for (0..m) |p| {
                    acc[p] = fp128_delta(acc[p], old[p], nt);
                }
            } else {
                for (0..m) |p| {
                    const nt = var_term128(@intCast(v_idx), self.orb_res_fp(orb, p));
                    acc[p] = fp128_delta(acc[p], old[p], nt);
                }
            }
        }
        return min_orbit_acc(&acc, m);
    }

    inline fn packed_orb_slice(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        r: PackedOrbRes,
    ) [*]const value.Fp128 {
        assert(r.src != .const_fp);
        assert(self.small_m >= 2 and self.small_m == plan.m);
        return switch (r.src) {
            .sym_elem => &self.small_elem_fps[r.off],
            .global_leaf => plan.leaf_sym_fps.items.ptr + r.off,
            .local_leaf => if (lsym) |ls| ls.sym_fps.items.ptr + r.off else unreachable,
            .ephem_leaf => if (lsym) |ls| ls.ephem_sym_fps.items.ptr + r.off else unreachable,
            .tmp_stk => self.packed_orb_fps.items.ptr + r.off,
            .const_fp => unreachable,
        };
    }

    inline fn packed_leaf_orb(
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        lid: packed_row.LeafId,
    ) PackedOrbRes {
        assert(plan.active and lid != packed_row.leaf_none);
        if ((lid & packed_row.local_leaf_bit) != 0) {
            const ls = lsym orelse unreachable;
            const li: usize = lid & packed_row.leaf_idx_mask;
            const is_ephem = (lid & packed_row.ephem_leaf_bit) != 0;
            const o = if (is_ephem) ls.ephem_orbs.items[li] else ls.orbs.items[li];
            if (!o.is_sym) return .{ .src = .const_fp, .const_fp = o.const_fp };
            if ((o.fp_off & orbit_sym_tag) != 0) {
                return .{ .src = .sym_elem, .off = o.fp_off & ~orbit_sym_tag };
            }
            return .{ .src = if (is_ephem) .ephem_leaf else .local_leaf, .off = o.fp_off };
        }
        assert(lid < plan.leaf_orbs.items.len);
        const o = plan.leaf_orbs.items[lid];
        if (!o.is_sym) return .{ .src = .const_fp, .const_fp = o.const_fp };
        if ((o.fp_off & orbit_sym_tag) != 0) {
            return .{ .src = .sym_elem, .off = o.fp_off & ~orbit_sym_tag };
        }
        return .{ .src = .global_leaf, .off = o.fp_off };
    }

    fn packed_eval_bitset_const(
        plan: *const PackedSymPlan,
        u_off: u32,
        words: []const packed_row.LeafId,
    ) PackedOrbRes {
        const m: usize = plan.m;
        assert(m >= 2 and words.len <= packed_row.max_bitset_words);
        var sum: u128 = 0;
        var x_lo: u64 = 0;
        var x_hi: u64 = 0;
        var cnt: u64 = 0;
        for (words, 0..) |w0, wi| {
            var w = w0;
            while (w != 0) {
                const bit: usize = wi * 32 + @as(usize, @ctz(w));
                w &= w - 1;
                const cf = plan.univ_fps[(u_off + bit) * m];
                const mlo = mix64(cf.lo ^ 0x5345_5431);
                const mhi = mix64_b(cf.hi ^ 0x5345_5432);
                sum +%= (@as(u128, mhi) << 64) | mlo;
                x_lo ^= mlo;
                x_hi ^= mhi;
                cnt += 1;
            }
        }
        assert(cnt > 0);
        const fin = mix128(.{
            .lo = mix64(@as(u64, @truncate(sum)) ^ cnt) ^ std.math.rotl(u64, x_lo, 19),
            .hi = mix64_b(@as(u64, @truncate(sum >> 64)) ^ (cnt << 11)) ^
                std.math.rotl(u64, x_hi, 31),
        });
        return .{ .src = .const_fp, .const_fp = .{ .lo = fin.lo | 1, .hi = fin.hi | 1 } };
    }

    fn packed_eval_bitset_sym(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        plan: *const PackedSymPlan,
        u_off: u32,
        words: []const packed_row.LeafId,
    ) BfsError!PackedOrbRes {
        const m: usize = plan.m;
        assert(m >= 2 and m <= max_small_group);
        assert(words.len <= packed_row.max_bitset_words);
        var sums: [max_small_group]u128 = @splat(0);
        var x_lo: [max_small_group]u64 = @splat(0);
        var x_hi: [max_small_group]u64 = @splat(0);
        var c_sum: u128 = 0;
        var c_xlo: u64 = 0;
        var c_xhi: u64 = 0;
        var cnt: u64 = 0;
        for (words, 0..) |w0, wi| {
            var w = w0;
            while (w != 0) {
                const bit: usize = wi * 32 + @as(usize, @ctz(w));
                w &= w - 1;
                cnt += 1;
                const ui = u_off + bit;
                if (!plan.univ_is_sym[ui]) {
                    const cf = plan.univ_fps[ui * m];
                    const mlo = mix64(cf.lo ^ 0x5345_5431);
                    const mhi = mix64_b(cf.hi ^ 0x5345_5432);
                    c_sum +%= (@as(u128, mhi) << 64) | mlo;
                    c_xlo ^= mlo;
                    c_xhi ^= mhi;
                } else {
                    const ufps = plan.univ_fps[ui * m ..][0..m];
                    for (0..m) |p| {
                        const mlo = mix64(ufps[p].lo ^ 0x5345_5431);
                        const mhi = mix64_b(ufps[p].hi ^ 0x5345_5432);
                        sums[p] +%= (@as(u128, mhi) << 64) | mlo;
                        x_lo[p] ^= mlo;
                        x_hi[p] ^= mhi;
                    }
                }
            }
        }
        assert(cnt > 0);
        const off: u32 = @intCast(self.packed_orb_fps.items.len);
        try ensure_len_uninit(gpa, &self.packed_orb_fps, @as(usize, off) + m);
        const dst = self.packed_orb_fps.items[off..][0..m];
        for (0..m) |p| {
            const s = sums[p] +% c_sum;
            const xl = x_lo[p] ^ c_xlo;
            const xh = x_hi[p] ^ c_xhi;
            const fin = mix128(.{
                .lo = mix64(@as(u64, @truncate(s)) ^ cnt) ^ std.math.rotl(u64, xl, 19),
                .hi = mix64_b(@as(u64, @truncate(s >> 64)) ^ (cnt << 11)) ^
                    std.math.rotl(u64, xh, 31),
            });
            dst[p] = .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
        }
        return .{ .src = .tmp_stk, .off = off };
    }

    fn packed_eval_bitset(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        node_idx: u16,
        slot_base: u16,
        slots: []const packed_row.LeafId,
    ) BfsError!PackedOrbRes {
        const nd = schema.nodes[node_idx];
        assert(nd.kind == .bitset_set and plan.active);
        const words = slots[slot_base..][0..nd.slot_count];
        var any_bit: packed_row.LeafId = 0;
        for (words) |w| any_bit |= w;
        if (any_bit == 0) return .{ .src = .const_fp, .const_fp = plan.empty_set_fp };
        const u_off = plan.univ_off[nd.key_start];
        var any_sym = false;
        if (plan.univ_has_sym[nd.key_start]) {
            outer: for (words, 0..) |w0, wi| {
                var w = w0;
                while (w != 0) {
                    const bit: usize = wi * 32 + @as(usize, @ctz(w));
                    if (plan.univ_is_sym[u_off + bit]) {
                        any_sym = true;
                        break :outer;
                    }
                    w &= w - 1;
                }
            }
        }
        if (!any_sym) return packed_eval_bitset_const(plan, u_off, words);
        return self.packed_eval_bitset_sym(gpa, plan, u_off, words);
    }

    fn packed_compute_ordered_const(
        schema: *const packed_row.PackedSchema,
        nd: packed_row.ShapeNode,
        kids: []const PackedOrbRes,
    ) value.Fp128 {
        assert(nd.kind == .fixed_tuple or nd.kind == .fixed_record);
        assert(kids.len == nd.len and kids.len > 0);
        if (nd.kind == .fixed_tuple) {
            var lo = mix64(0x5455_504C_4500_0000 ^ @as(u64, kids.len));
            var hi = mix64_b(0x5455_504C_4511_1111 ^ (@as(u64, kids.len) << 7));
            for (kids, 0..) |kr, k| {
                assert(kr.src == .const_fp);
                lo = mix64(lo ^ kr.const_fp.lo ^ (@as(u64, k) *% 0x9E37_79B9_7F4A_7C15));
                hi = mix64_b(hi ^ kr.const_fp.hi ^ (@as(u64, k) *% 0x517C_C1B7_2722_0A95));
            }
            return .{ .lo = lo | 1, .hi = hi | 1 };
        }
        const fnames = schema.field_names[nd.key_start..][0..kids.len];
        var lo = mix64(0x5245_434F_5244_0000 ^ @as(u64, kids.len));
        var hi = mix64_b(0x5245_434F_5244_1111 ^ (@as(u64, kids.len) << 7));
        for (kids, fnames) |kr, fd| {
            assert(kr.src == .const_fp);
            lo = mix64(lo ^ kr.const_fp.lo ^ (@as(u64, fd) *% 0x9E37_79B9_7F4A_7C15));
            hi = mix64_b(hi ^ kr.const_fp.hi ^ (@as(u64, fd) *% 0xBF58_476D_1CE4_E5B9));
        }
        return .{ .lo = lo | 1, .hi = hi | 1 };
    }

    fn packed_compute_ordered(
        self: *const DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        nd: packed_row.ShapeNode,
        kids: []const PackedOrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        assert(m >= 2 and m <= max_small_group);
        assert(nd.kind == .fixed_tuple or nd.kind == .fixed_record);
        const is_tup = nd.kind == .fixed_tuple;
        const init_lo = if (is_tup)
            mix64(0x5455_504C_4500_0000 ^ @as(u64, kids.len))
        else
            mix64(0x5245_434F_5244_0000 ^ @as(u64, kids.len));
        const init_hi = if (is_tup)
            mix64_b(0x5455_504C_4511_1111 ^ (@as(u64, kids.len) << 7))
        else
            mix64_b(0x5245_434F_5244_1111 ^ (@as(u64, kids.len) << 7));
        var lo: [max_small_group]u64 = undefined;
        var hi: [max_small_group]u64 = undefined;
        @memset(lo[0..m], init_lo);
        @memset(hi[0..m], init_hi);
        const fnames = if (is_tup) &.{} else schema.field_names[nd.key_start..][0..kids.len];
        for (kids, 0..) |kr, k| {
            const salt_lo = if (is_tup)
                @as(u64, k) *% 0x9E37_79B9_7F4A_7C15
            else
                @as(u64, fnames[k]) *% 0x9E37_79B9_7F4A_7C15;
            const salt_hi = if (is_tup)
                @as(u64, k) *% 0x517C_C1B7_2722_0A95
            else
                @as(u64, fnames[k]) *% 0xBF58_476D_1CE4_E5B9;
            if (kr.src == .const_fp) {
                const clo = kr.const_fp.lo ^ salt_lo;
                const chi = kr.const_fp.hi ^ salt_hi;
                for (0..m) |p| {
                    lo[p] = mix64(lo[p] ^ clo);
                    hi[p] = mix64_b(hi[p] ^ chi);
                }
            } else {
                const vp = self.packed_orb_slice(plan, lsym, kr);
                for (0..m) |p| {
                    lo[p] = mix64(lo[p] ^ vp[p].lo ^ salt_lo);
                    hi[p] = mix64_b(hi[p] ^ vp[p].hi ^ salt_hi);
                }
            }
        }
        for (0..m) |p| out[p] = .{ .lo = lo[p] | 1, .hi = hi[p] | 1 };
    }

    fn packed_compute_fcn_const(
        plan: *const PackedSymPlan,
        node_idx: u16,
        kids: []const PackedOrbRes,
    ) value.Fp128 {
        const m: usize = plan.m;
        const k_off = plan.node_meta_off[node_idx];
        assert(m >= 2 and kids.len > 0);
        var sum: u128 = 0;
        var x_lo: u64 = 0;
        var x_hi: u64 = 0;
        for (kids, 0..) |kr, c| {
            assert(!plan.key_is_sym[k_off + c] and kr.src == .const_fp);
            const kf = plan.key_fps[(k_off + c) * m];
            const vf = kr.const_fp;
            const plo = mix64(kf.lo ^ std.math.rotl(u64, vf.lo, 23) ^ 0x4643_4E31);
            const phi = mix64_b(kf.hi ^ std.math.rotl(u64, vf.hi, 37) ^ 0x4643_4E32);
            sum +%= (@as(u128, phi) << 64) | plo;
            x_lo ^= plo;
            x_hi ^= phi;
        }
        const fin = mix128(.{
            .lo = mix64(@as(u64, @truncate(sum)) ^ @as(u64, kids.len)) ^
                std.math.rotl(u64, x_lo, 29),
            .hi = mix64_b(@as(u64, @truncate(sum >> 64)) ^ (@as(u64, kids.len) << 13)) ^
                std.math.rotl(u64, x_hi, 43),
        });
        return .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
    }

    inline fn packed_fcn_acc_pair(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        k_sym: bool,
        kb: usize,
        vr: PackedOrbRes,
        sums: *[max_small_group]u128,
        x_lo: *[max_small_group]u64,
        x_hi: *[max_small_group]u64,
    ) void {
        const m: usize = self.small_m;
        assert(m >= 2 and m <= max_small_group);
        assert(kb + m <= plan.key_fps.len);
        if (!k_sym and vr.src == .const_fp) {
            const kf = plan.key_fps[kb];
            const plo = mix64(kf.lo ^ std.math.rotl(u64, vr.const_fp.lo, 23) ^ 0x4643_4E31);
            const phi = mix64_b(kf.hi ^ std.math.rotl(u64, vr.const_fp.hi, 37) ^ 0x4643_4E32);
            const add128 = (@as(u128, phi) << 64) | plo;
            for (0..m) |p| {
                sums[p] +%= add128;
                x_lo[p] ^= plo;
                x_hi[p] ^= phi;
            }
        } else if (k_sym and vr.src == .const_fp) {
            const kfps = plan.key_fps[kb..][0..m];
            const vlo = std.math.rotl(u64, vr.const_fp.lo, 23) ^ 0x4643_4E31;
            const vhi = std.math.rotl(u64, vr.const_fp.hi, 37) ^ 0x4643_4E32;
            for (0..m) |p| {
                const plo = mix64(kfps[p].lo ^ vlo);
                const phi = mix64_b(kfps[p].hi ^ vhi);
                sums[p] +%= (@as(u128, phi) << 64) | plo;
                x_lo[p] ^= plo;
                x_hi[p] ^= phi;
            }
        } else if (!k_sym) {
            const kf = plan.key_fps[kb];
            const vp = self.packed_orb_slice(plan, lsym, vr);
            for (0..m) |p| {
                const plo = mix64(kf.lo ^ std.math.rotl(u64, vp[p].lo, 23) ^ 0x4643_4E31);
                const phi = mix64_b(kf.hi ^ std.math.rotl(u64, vp[p].hi, 37) ^ 0x4643_4E32);
                sums[p] +%= (@as(u128, phi) << 64) | plo;
                x_lo[p] ^= plo;
                x_hi[p] ^= phi;
            }
        } else {
            const kfps = plan.key_fps[kb..][0..m];
            const vp = self.packed_orb_slice(plan, lsym, vr);
            for (0..m) |p| {
                const plo = mix64(kfps[p].lo ^ std.math.rotl(u64, vp[p].lo, 23) ^ 0x4643_4E31);
                const phi = mix64_b(kfps[p].hi ^ std.math.rotl(u64, vp[p].hi, 37) ^ 0x4643_4E32);
                sums[p] +%= (@as(u128, phi) << 64) | plo;
                x_lo[p] ^= plo;
                x_hi[p] ^= phi;
            }
        }
    }

    fn packed_compute_fcn(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        node_idx: u16,
        kids: []const PackedOrbRes,
        out: *[max_small_group]value.Fp128,
    ) void {
        const m: usize = self.small_m;
        const k_off = plan.node_meta_off[node_idx];
        assert(m >= 2 and m <= max_small_group);
        assert(kids.len > 0);
        var sums: [max_small_group]u128 = @splat(0);
        var x_lo: [max_small_group]u64 = @splat(0);
        var x_hi: [max_small_group]u64 = @splat(0);
        var c_sum: u128 = 0;
        var c_xlo: u64 = 0;
        var c_xhi: u64 = 0;
        for (kids, 0..) |vr, c| {
            const k_sym = plan.key_is_sym[k_off + c];
            const kb = (k_off + c) * m;
            if (!k_sym and vr.src == .const_fp) {
                const kf = plan.key_fps[kb];
                const plo = mix64(kf.lo ^ std.math.rotl(u64, vr.const_fp.lo, 23) ^ 0x4643_4E31);
                const phi = mix64_b(kf.hi ^ std.math.rotl(u64, vr.const_fp.hi, 37) ^ 0x4643_4E32);
                c_sum +%= (@as(u128, phi) << 64) | plo;
                c_xlo ^= plo;
                c_xhi ^= phi;
            } else {
                self.packed_fcn_acc_pair(plan, lsym, k_sym, kb, vr, &sums, &x_lo, &x_hi);
            }
        }
        for (0..m) |p| {
            const s = sums[p] +% c_sum;
            const xl = x_lo[p] ^ c_xlo;
            const xh = x_hi[p] ^ c_xhi;
            const fin = mix128(.{
                .lo = mix64(@as(u64, @truncate(s)) ^ @as(u64, kids.len)) ^
                    std.math.rotl(u64, xl, 29),
                .hi = mix64_b(@as(u64, @truncate(s >> 64)) ^ (@as(u64, kids.len) << 13)) ^
                    std.math.rotl(u64, xh, 43),
            });
            out[p] = .{ .lo = fin.lo | 1, .hi = fin.hi | 1 };
        }
    }

    fn packed_eval_compound(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        node_idx: u16,
        kids: []const PackedOrbRes,
        fp_base: u32,
    ) BfsError!PackedOrbRes {
        const nd = schema.nodes[node_idx];
        assert(kids.len == nd.len and kids.len > 0);
        assert(fp_base <= self.packed_orb_fps.items.len);
        var any_sym = false;
        for (kids) |kr| if (kr.src != .const_fp) {
            any_sym = true;
            break;
        };
        if (!any_sym and nd.kind == .fixed_fcn) {
            const k_off = plan.node_meta_off[node_idx];
            for (plan.key_is_sym[k_off..][0..kids.len]) |ks| if (ks) {
                any_sym = true;
                break;
            };
        }
        if (!any_sym) {
            const fp = if (nd.kind == .fixed_fcn)
                packed_compute_fcn_const(plan, node_idx, kids)
            else
                packed_compute_ordered_const(schema, nd, kids);
            value.truncate_list(&self.packed_orb_fps, fp_base);
            return .{ .src = .const_fp, .const_fp = fp };
        }
        var out: [max_small_group]value.Fp128 = undefined;
        if (nd.kind == .fixed_fcn) {
            self.packed_compute_fcn(plan, lsym, node_idx, kids, &out);
        } else {
            self.packed_compute_ordered(schema, plan, lsym, nd, kids, &out);
        }
        const m: usize = self.small_m;
        value.truncate_list(&self.packed_orb_fps, fp_base);
        const off: u32 = @intCast(self.packed_orb_fps.items.len);
        try self.packed_orb_fps.appendSlice(gpa, out[0..m]);
        return .{ .src = .tmp_stk, .off = off };
    }

    fn packed_eval_step_child(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        slots: []const packed_row.LeafId,
        stack: *[packed_row.max_shape_depth + 2]PackedOrbFrame,
        sp: *usize,
    ) BfsError!bool {
        assert(sp.* > 0 and sp.* <= stack.len);
        const fr = &stack[sp.* - 1];
        const nd = schema.nodes[fr.node_idx];
        assert(fr.next_child < nd.len);
        if (nd.uniform and schema.nodes[nd.child_node].kind == .leaf) {
            try self.packed_orb_res.ensureUnusedCapacity(gpa, nd.len);
            for (slots[fr.slot_base..][0..nd.len]) |lid| {
                self.packed_orb_res.appendAssumeCapacity(packed_leaf_orb(plan, lsym, lid));
            }
            fr.next_child = nd.len;
            return false;
        }
        const step = schema.child_at(fr.node_idx, fr.next_child);
        fr.next_child += 1;
        const cslot = fr.slot_base + step.rel_slot;
        const cnd = schema.nodes[step.child_node];
        if (cnd.kind == .leaf) {
            try self.packed_orb_res.append(gpa, packed_leaf_orb(plan, lsym, slots[cslot]));
            return true;
        }
        if (cnd.kind == .bitset_set) {
            const br = try self.packed_eval_bitset(
                gpa,
                schema,
                plan,
                step.child_node,
                cslot,
                slots,
            );
            try self.packed_orb_res.append(gpa, br);
            return true;
        }
        assert(sp.* < stack.len);
        stack[sp.*] = .{
            .node_idx = step.child_node,
            .slot_base = cslot,
            .res_base = @intCast(self.packed_orb_res.items.len),
            .fp_base = @intCast(self.packed_orb_fps.items.len),
        };
        sp.* += 1;
        return true;
    }

    fn packed_eval_node(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        root_idx: u16,
        slot_base: u16,
        slots: []const packed_row.LeafId,
    ) BfsError!PackedOrbRes {
        assert(schema.active and plan.active);
        assert(root_idx < schema.nodes.len and slot_base < slots.len);
        const nd0 = schema.nodes[root_idx];
        if (nd0.kind == .leaf) return packed_leaf_orb(plan, lsym, slots[slot_base]);
        value.truncate_list(&self.packed_orb_res, 0);
        value.truncate_list(&self.packed_orb_fps, 0);
        if (nd0.kind == .bitset_set) {
            return self.packed_eval_bitset(gpa, schema, plan, root_idx, slot_base, slots);
        }
        var stack: [packed_row.max_shape_depth + 2]PackedOrbFrame = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node_idx = root_idx, .slot_base = slot_base, .res_base = 0, .fp_base = 0 };
        while (sp > 0) {
            const fr = &stack[sp - 1];
            if (fr.next_child < schema.nodes[fr.node_idx].len) {
                if (try self.packed_eval_step_child(gpa, schema, plan, lsym, slots, &stack, &sp)) {
                    continue;
                }
            }
            const done = stack[sp - 1];
            sp -= 1;
            const res = try self.packed_eval_compound(
                gpa,
                schema,
                plan,
                lsym,
                done.node_idx,
                self.packed_orb_res.items[done.res_base..],
                done.fp_base,
            );
            value.truncate_list(&self.packed_orb_res, done.res_base);
            if (sp == 0) return res;
            try self.packed_orb_res.append(gpa, res);
        }
        unreachable;
    }

    const FlatV4 = @Vector(4, u64);

    const FlatAcc = struct {
        lo: [max_small_group]u64 = @splat(0),
        hi: [max_small_group]u64 = @splat(0),
    };

    inline fn mix64_v4(x0: FlatV4) FlatV4 {
        comptime assert(@bitSizeOf(FlatV4) == 256);
        var x = x0;
        x = (x ^ (x >> @as(FlatV4, @splat(30)))) *% @as(FlatV4, @splat(0xBF58_476D_1CE4_E5B9));
        x = (x ^ (x >> @as(FlatV4, @splat(27)))) *% @as(FlatV4, @splat(0x94D0_49BB_1331_11EB));
        return x ^ (x >> @as(FlatV4, @splat(31)));
    }

    inline fn mix64_b_v4(x0: FlatV4) FlatV4 {
        comptime assert(@bitSizeOf(FlatV4) == 256);
        var x = x0;
        x = (x ^ (x >> @as(FlatV4, @splat(32)))) *% @as(FlatV4, @splat(0xD6E8_FEB8_6659_FD93));
        x = (x ^ (x >> @as(FlatV4, @splat(29)))) *% @as(FlatV4, @splat(0xA076_1D64_78BD_642F));
        return x ^ (x >> @as(FlatV4, @splat(32)));
    }

    const flat_rot_a: u6 = 17;
    const flat_rot_b: u6 = 30;

    inline fn flat_premix(fp: value.Fp128) value.Fp128 {
        comptime {
            assert(((flat_rot_a + flat_rot_b) & 1) == 1);
            assert(flat_rot_a > 0 and flat_rot_b > 0 and flat_rot_a != flat_rot_b);
        }
        const u = fp.lo ^ std.math.rotl(u64, fp.hi, flat_rot_a);
        const v = fp.hi ^ std.math.rotl(u64, u, flat_rot_b);
        return .{ .lo = u, .hi = v };
    }

    inline fn flat_term_premixed(basis: value.Fp128, pm: value.Fp128) value.Fp128 {
        comptime assert(((flat_rot_a + flat_rot_b) & 1) == 1);
        assert(!basis.is_zero());
        return .{
            .lo = mix64(basis.lo ^ pm.lo),
            .hi = mix64_b(basis.hi ^ pm.hi),
        };
    }

    inline fn flat_term(basis: value.Fp128, fp: value.Fp128) value.Fp128 {
        comptime assert(((flat_rot_a + flat_rot_b) & 1) == 1);
        assert(!basis.is_zero());
        return flat_term_premixed(basis, flat_premix(fp));
    }

    const FlatV4Pair = struct { lo: FlatV4, hi: FlatV4 };

    inline fn flat_v4_add(alo: FlatV4, ahi: FlatV4, blo: FlatV4, bhi: FlatV4) FlatV4Pair {
        comptime assert(@sizeOf(FlatV4) == 32);
        comptime assert(@bitSizeOf(u64) == 64);
        const nlo = alo +% blo;
        const carry = @select(u64, nlo < alo, @as(FlatV4, @splat(1)), @as(FlatV4, @splat(0)));
        return .{ .lo = nlo, .hi = ahi +% bhi +% carry };
    }

    inline fn flat_v4_sub(alo: FlatV4, ahi: FlatV4, blo: FlatV4, bhi: FlatV4) FlatV4Pair {
        comptime assert(@sizeOf(FlatV4) == 32);
        comptime assert(@bitSizeOf(u64) == 64);
        const nlo = alo -% blo;
        const borrow = @select(u64, alo < blo, @as(FlatV4, @splat(1)), @as(FlatV4, @splat(0)));
        return .{ .lo = nlo, .hi = ahi -% bhi -% borrow };
    }

    inline fn flat_add_const_all_from(
        src: *const FlatAcc,
        dst: *FlatAcc,
        m_pad: usize,
        dlo: u64,
        dhi: u64,
    ) void {
        assert(m_pad >= 4 and m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        const vlo: FlatV4 = @splat(dlo);
        const vhi: FlatV4 = @splat(dhi);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            const alo: FlatV4 = src.lo[p..][0..4].*;
            const ahi: FlatV4 = src.hi[p..][0..4].*;
            const sum = flat_v4_add(alo, ahi, vlo, vhi);
            dst.lo[p..][0..4].* = sum.lo;
            dst.hi[p..][0..4].* = sum.hi;
        }
    }

    inline fn flat_add_const_all(acc: *FlatAcc, m_pad: usize, dlo: u64, dhi: u64) void {
        assert(m_pad >= 4 and m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        flat_add_const_all_from(acc, acc, m_pad, dlo, dhi);
    }

    inline fn min_orbit_acc_flat_add(
        acc: *const FlatAcc,
        m: usize,
        add_fp: value.Fp128,
    ) value.Fp128 {
        assert(m >= 2 and m <= max_small_group);
        assert(acc.lo.len == max_small_group and acc.hi.len == max_small_group);
        const alo_v: FlatV4 = @splat(add_fp.lo);
        const ahi_v: FlatV4 = @splat(add_fp.hi);
        var vmin: FlatV4 = @splat(std.math.maxInt(u64));
        var p: usize = 0;
        while (p + 4 <= m) : (p += 4) {
            const sum = flat_v4_add(
                acc.lo[p..][0..4].*,
                acc.hi[p..][0..4].*,
                alo_v,
                ahi_v,
            );
            vmin = @min(vmin, sum.hi);
        }
        var min_hi: u64 = @reduce(.Min, vmin);
        var t = p;
        while (t < m) : (t += 1) {
            const sum = fp128_add(.{ .lo = acc.lo[t], .hi = acc.hi[t] }, add_fp);
            if (sum.hi < min_hi) min_hi = sum.hi;
        }
        const mhi_v: FlatV4 = @splat(min_hi);
        var min_lo: u64 = std.math.maxInt(u64);
        p = 0;
        while (p + 4 <= m) : (p += 4) {
            const sum = flat_v4_add(
                acc.lo[p..][0..4].*,
                acc.hi[p..][0..4].*,
                alo_v,
                ahi_v,
            );
            var mask: u4 = @bitCast(sum.hi == mhi_v);
            while (mask != 0) {
                const lane: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const clo = acc.lo[p + lane] +% add_fp.lo;
                if (clo < min_lo) min_lo = clo;
            }
        }
        while (p < m) : (p += 1) {
            const sum = fp128_add(.{ .lo = acc.lo[p], .hi = acc.hi[p] }, add_fp);
            if (sum.hi == min_hi and sum.lo < min_lo) min_lo = sum.lo;
        }
        return mix128(.{ .lo = min_lo, .hi = min_hi });
    }

    inline fn min_orbit_acc_flat(acc: *const FlatAcc, m: usize) value.Fp128 {
        assert(m >= 2 and m <= max_small_group);
        assert(acc.lo.len == max_small_group);
        return min_orbit_acc_flat_add(acc, m, .zero);
    }

    inline fn flat_bitset_word_from(
        plan: *const PackedSymPlan,
        si: usize,
        bits: packed_row.LeafId,
        comptime is_sub: bool,
        src0: *const FlatAcc,
        dst: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4 and (m_pad & 3) == 0);
        assert(si < packed_row.max_flat_slots);
        const uo = plan.univ_off[plan.raw_slot_ui[si]];
        const wbase: u32 = @as(u32, plan.raw_slot_word[si]) * 32;
        var src = src0;
        var w = bits;
        while (w != 0) {
            const bit: u32 = wbase + @ctz(w);
            w &= w - 1;
            const off = @as(usize, uo + bit) * m_pad;
            const blo = plan.bit_perm_lo.ptr + off;
            const bhi = plan.bit_perm_hi.ptr + off;
            var p: usize = 0;
            while (p < m_pad) : (p += 4) {
                const alo: FlatV4 = src.lo[p..][0..4].*;
                const ahi: FlatV4 = src.hi[p..][0..4].*;
                const tlo: FlatV4 = blo[p..][0..4].*;
                const thi: FlatV4 = bhi[p..][0..4].*;
                const res = if (is_sub)
                    flat_v4_sub(alo, ahi, tlo, thi)
                else
                    flat_v4_add(alo, ahi, tlo, thi);
                dst.lo[p..][0..4].* = res.lo;
                dst.hi[p..][0..4].* = res.hi;
            }
            src = dst;
        }
    }

    inline fn flat_bitset_word(
        plan: *const PackedSymPlan,
        si: usize,
        bits: packed_row.LeafId,
        comptime is_sub: bool,
        acc: *FlatAcc,
    ) void {
        assert(plan.flat_active and si < packed_row.max_flat_slots);
        flat_bitset_word_from(plan, si, bits, is_sub, acc, acc);
    }

    const FlatPmPtrs = struct {
        lo: [*]const u64,
        hi: [*]const u64,
    };

    inline fn packed_orb_pm_ptrs(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        r: PackedOrbRes,
    ) FlatPmPtrs {
        assert(plan.flat_active and r.src != .const_fp);
        assert(self.small_m >= 2 and self.small_m == plan.m);
        return switch (r.src) {
            .sym_elem => .{
                .lo = &self.small_elem_pm_lo[r.off],
                .hi = &self.small_elem_pm_hi[r.off],
            },
            .global_leaf => .{
                .lo = plan.leaf_pm_lo.items.ptr + r.off,
                .hi = plan.leaf_pm_hi.items.ptr + r.off,
            },
            .local_leaf => if (lsym) |ls| .{
                .lo = ls.pm_lo.items.ptr + r.off,
                .hi = ls.pm_hi.items.ptr + r.off,
            } else unreachable,
            .ephem_leaf => if (lsym) |ls| .{
                .lo = ls.ephem_pm_lo.items.ptr + r.off,
                .hi = ls.ephem_pm_hi.items.ptr + r.off,
            } else unreachable,
            .const_fp, .tmp_stk => unreachable,
        };
    }

    fn ensure_term_cache(self: *DirectSym, gpa: std.mem.Allocator, m_pad: usize) BfsError!void {
        assert(m_pad >= 4 and m_pad <= max_small_group and (m_pad & 3) == 0);
        assert(self.small_m >= 2);
        if (self.term_cache_keys.len == term_cache_size and self.term_cache_m_pad == m_pad) return;
        const keys = try gpa.alloc(TermCacheKey, term_cache_size);
        errdefer gpa.free(keys);
        @memset(keys, .{});
        const clo = try gpa.alloc(u64, term_cache_size * m_pad);
        errdefer gpa.free(clo);
        const chi = try gpa.alloc(u64, term_cache_size * m_pad);
        errdefer gpa.free(chi);
        if (self.term_cache_keys.len > 0) gpa.free(self.term_cache_keys);
        if (self.term_cache_lo.len > 0) gpa.free(self.term_cache_lo);
        if (self.term_cache_hi.len > 0) gpa.free(self.term_cache_hi);
        self.term_cache_keys = keys;
        self.term_cache_lo = clo;
        self.term_cache_hi = chi;
        self.term_cache_m_pad = @intCast(m_pad);
    }

    inline fn term_cache_idx(si: usize, lid: packed_row.LeafId) usize {
        assert(si < packed_row.max_flat_slots);
        assert(lid != packed_row.leaf_none);
        const h: u32 = (@as(u32, @intCast(si)) *% 0x9E37_79B1) ^ (lid *% 0x85EB_CA6B);
        return @as(usize, h ^ (h >> 11)) & term_cache_mask;
    }

    inline fn term_leaf_epoch(self: *const DirectSym, lid: packed_row.LeafId) u16 {
        assert((lid & packed_row.ephem_leaf_bit) == 0);
        assert(self.term_local_epoch != 0);
        return if ((lid & packed_row.local_leaf_bit) == 0) 0 else self.term_local_epoch;
    }

    fn compute_flat_const_term(
        plan: *const PackedSymPlan,
        si: usize,
        const_fp: value.Fp128,
        out_lo: [*]u64,
        out_hi: [*]u64,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4 and m_pad <= max_small_group);
        assert(si < packed_row.max_flat_slots);
        const pm = flat_premix(const_fp);
        if (plan.slot_fixed[si]) {
            const t = flat_term_premixed(plan.slot_basis[si], pm);
            @memset(out_lo[0..m_pad], t.lo);
            @memset(out_hi[0..m_pad], t.hi);
            return;
        }
        const k: usize = plan.slot_orb_k[si];
        if (k >= 2) {
            var tlo: [PackedSymPlan.max_slot_orb]u64 = undefined;
            var thi: [PackedSymPlan.max_slot_orb]u64 = undefined;
            const bases = plan.slot_orb_basis[plan.slot_orb_off[si]..][0..k];
            for (bases, 0..) |b, j| {
                const t = flat_term_premixed(b, pm);
                tlo[j] = t.lo;
                thi[j] = t.hi;
            }
            const idx = plan.slot_orb_idx.ptr + si * m_pad;
            for (0..m_pad) |p| {
                const j = idx[p];
                out_lo[p] = tlo[j];
                out_hi[p] = thi[j];
            }
            return;
        }
        const blo = plan.slot_perm_lo.ptr + si * m_pad;
        const bhi = plan.slot_perm_hi.ptr + si * m_pad;
        const flo: FlatV4 = @splat(pm.lo);
        const fhi: FlatV4 = @splat(pm.hi);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            out_lo[p..][0..4].* = mix64_v4(@as(FlatV4, blo[p..][0..4].*) ^ flo);
            out_hi[p..][0..4].* = mix64_b_v4(@as(FlatV4, bhi[p..][0..4].*) ^ fhi);
        }
    }

    fn compute_flat_leaf_term(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        orb: PackedOrbRes,
        out_lo: [*]u64,
        out_hi: [*]u64,
    ) void {
        const m: usize = self.small_m;
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m >= 2 and m_pad == pad_group_m(m));
        assert(si < packed_row.max_flat_slots);
        if (orb.src == .const_fp) {
            compute_flat_const_term(plan, si, orb.const_fp, out_lo, out_hi);
            return;
        }
        if (orb.src == .sym_elem and plan.slot_fixed[si]) {
            const e = orb.off;
            const b = self.elem_block[e];
            const boff = self.block_off[b];
            const blen = self.block_len[b];
            assert(blen <= 4);
            var tlo: [4]u64 = undefined;
            var thi: [4]u64 = undefined;
            const sb = plan.slot_basis[si];
            for (0..blen) |j| {
                const t = flat_term(sb, self.elem_fps[boff + j]);
                tlo[j] = t.lo;
                thi[j] = t.hi;
            }
            const imgs = &self.small_elem_img[e];
            for (0..m_pad) |p| {
                const j = imgs[p];
                out_lo[p] = tlo[j];
                out_hi[p] = thi[j];
            }
            return;
        }
        const blo = plan.slot_perm_lo.ptr + si * m_pad;
        const bhi = plan.slot_perm_hi.ptr + si * m_pad;
        const pm = self.packed_orb_pm_ptrs(plan, lsym, orb);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            const b_lo: FlatV4 = blo[p..][0..4].*;
            const b_hi: FlatV4 = bhi[p..][0..4].*;
            const f_lo: FlatV4 = pm.lo[p..][0..4].*;
            const f_hi: FlatV4 = pm.hi[p..][0..4].*;
            out_lo[p..][0..4].* = mix64_v4(b_lo ^ f_lo);
            out_hi[p..][0..4].* = mix64_b_v4(b_hi ^ f_hi);
        }
    }

    inline fn fill_term_cache_slot(
        self: *DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        lid: packed_row.LeafId,
        cidx: usize,
    ) usize {
        const m_pad: usize = plan.m_pad;
        assert(cidx < self.term_cache_keys.len and self.term_cache_m_pad == m_pad);
        assert((lid & packed_row.ephem_leaf_bit) == 0);
        const ep = self.term_leaf_epoch(lid);
        const off = cidx * m_pad;
        const k = self.term_cache_keys[cidx];
        if (k.lid == lid and k.si == @as(u16, @intCast(si)) and k.epoch == ep) return off;
        const orb = packed_leaf_orb(plan, lsym, lid);
        self.compute_flat_leaf_term(
            plan,
            lsym,
            si,
            orb,
            self.term_cache_lo.ptr + off,
            self.term_cache_hi.ptr + off,
        );
        self.term_cache_keys[cidx] = .{ .lid = lid, .si = @intCast(si), .epoch = ep };
        return off;
    }

    inline fn flat_add_one_slice(
        src: *const FlatAcc,
        dst: *FlatAcc,
        m_pad: usize,
        comptime is_sub: bool,
        tlo: [*]const u64,
        thi: [*]const u64,
    ) void {
        assert(m_pad >= 4 and m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            const alo: FlatV4 = src.lo[p..][0..4].*;
            const ahi: FlatV4 = src.hi[p..][0..4].*;
            const vlo: FlatV4 = tlo[p..][0..4].*;
            const vhi: FlatV4 = thi[p..][0..4].*;
            const res = if (is_sub)
                flat_v4_sub(alo, ahi, vlo, vhi)
            else
                flat_v4_add(alo, ahi, vlo, vhi);
            dst.lo[p..][0..4].* = res.lo;
            dst.hi[p..][0..4].* = res.hi;
        }
    }

    inline fn flat_delta_two_slices(
        src: *const FlatAcc,
        dst: *FlatAcc,
        m_pad: usize,
        otlo: [*]const u64,
        othi: [*]const u64,
        ntlo: [*]const u64,
        nthi: [*]const u64,
    ) void {
        assert(m_pad >= 4 and m_pad <= max_small_group);
        assert((m_pad & 3) == 0);
        var p: usize = 0;
        while (p < m_pad) : (p += 4) {
            const alo: FlatV4 = src.lo[p..][0..4].*;
            const ahi: FlatV4 = src.hi[p..][0..4].*;
            const olo: FlatV4 = otlo[p..][0..4].*;
            const ohi: FlatV4 = othi[p..][0..4].*;
            const nlo: FlatV4 = ntlo[p..][0..4].*;
            const nhi: FlatV4 = nthi[p..][0..4].*;
            const sub = flat_v4_sub(alo, ahi, olo, ohi);
            const res = flat_v4_add(sub.lo, sub.hi, nlo, nhi);
            dst.lo[p..][0..4].* = res.lo;
            dst.hi[p..][0..4].* = res.hi;
        }
    }

    inline fn flat_add_leaf_one(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        lid: packed_row.LeafId,
        acc: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4 and m_pad <= max_small_group);
        assert(si < packed_row.max_flat_slots);
        const orb = packed_leaf_orb(plan, lsym, lid);
        if (orb.src == .const_fp and plan.slot_fixed[si]) {
            const t = flat_term(plan.slot_basis[si], orb.const_fp);
            flat_add_const_all(acc, m_pad, t.lo, t.hi);
            return;
        }
        var tlo: [max_small_group]u64 = undefined;
        var thi: [max_small_group]u64 = undefined;
        self.compute_flat_leaf_term(plan, lsym, si, orb, &tlo, &thi);
        flat_add_one_slice(acc, acc, m_pad, false, &tlo, &thi);
    }

    fn flat_delta_leaf_uncached(
        self: *const DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        old_lid: packed_row.LeafId,
        new_lid: packed_row.LeafId,
        src: *const FlatAcc,
        dst: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4 and m_pad <= max_small_group);
        assert(si < packed_row.max_flat_slots);
        var olo: [max_small_group]u64 = undefined;
        var ohi: [max_small_group]u64 = undefined;
        var nlo: [max_small_group]u64 = undefined;
        var nhi: [max_small_group]u64 = undefined;
        self.compute_flat_leaf_term(
            plan,
            lsym,
            si,
            packed_leaf_orb(plan, lsym, old_lid),
            &olo,
            &ohi,
        );
        self.compute_flat_leaf_term(
            plan,
            lsym,
            si,
            packed_leaf_orb(plan, lsym, new_lid),
            &nlo,
            &nhi,
        );
        flat_delta_two_slices(src, dst, m_pad, &olo, &ohi, &nlo, &nhi);
    }

    inline fn flat_delta_leaf_cached(
        self: *DirectSym,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        old_lid: packed_row.LeafId,
        new_lid: packed_row.LeafId,
        src: *const FlatAcc,
        dst: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4 and m_pad <= max_small_group);
        assert(self.term_cache_keys.len == term_cache_size);
        if (((old_lid | new_lid) & packed_row.ephem_leaf_bit) != 0) {
            self.flat_delta_leaf_uncached(plan, lsym, si, old_lid, new_lid, src, dst);
            return;
        }
        const idx0 = term_cache_idx(si, old_lid);
        const idx1 = term_cache_idx(si, new_lid);
        if (idx0 != idx1) {
            const o_off = self.fill_term_cache_slot(plan, lsym, si, old_lid, idx0);
            const n_off = self.fill_term_cache_slot(plan, lsym, si, new_lid, idx1);
            flat_delta_two_slices(
                src,
                dst,
                m_pad,
                self.term_cache_lo.ptr + o_off,
                self.term_cache_hi.ptr + o_off,
                self.term_cache_lo.ptr + n_off,
                self.term_cache_hi.ptr + n_off,
            );
            return;
        }
        const o_off = self.fill_term_cache_slot(plan, lsym, si, old_lid, idx0);
        flat_add_one_slice(
            src,
            dst,
            m_pad,
            true,
            self.term_cache_lo.ptr + o_off,
            self.term_cache_hi.ptr + o_off,
        );
        const n_off = self.fill_term_cache_slot(plan, lsym, si, new_lid, idx1);
        flat_add_one_slice(
            dst,
            dst,
            m_pad,
            false,
            self.term_cache_lo.ptr + n_off,
            self.term_cache_hi.ptr + n_off,
        );
    }

    fn flat_full_acc(
        self: *const DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        slots: []const packed_row.LeafId,
        acc: *FlatAcc,
    ) void {
        const m_pad: usize = plan.m_pad;
        assert(plan.flat_active and m_pad >= 4 and slots.len == schema.total_slots);
        assert(slots.len <= packed_row.max_flat_slots);
        var fixed: value.Fp128 = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        @memset(acc.lo[0..m_pad], 0);
        @memset(acc.hi[0..m_pad], 0);
        for (slots, 0..) |lid, si| {
            if (schema.slot_is_raw[si]) {
                if (lid != 0) flat_bitset_word(plan, si, lid, false, acc);
                continue;
            }
            const orb = packed_leaf_orb(plan, lsym, lid);
            if (orb.src == .const_fp and plan.slot_fixed[si]) {
                const t = flat_term(plan.slot_basis[si], orb.const_fp);
                fixed = fp128_add(fixed, t);
                continue;
            }
            self.flat_add_leaf_one(plan, lsym, si, lid, acc);
        }
        flat_add_const_all(acc, m_pad, fixed.lo, fixed.hi);
    }

    fn flat_step_parent_slot(
        self: *DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        old_lid: packed_row.LeafId,
        new_lid: packed_row.LeafId,
        fixed_delta: *value.Fp128,
    ) void {
        assert(plan.flat_active and si < schema.total_slots);
        assert(old_lid != new_lid);
        if (schema.slot_is_raw[si]) {
            const added = new_lid & ~old_lid;
            const removed = old_lid & ~new_lid;
            if (added != 0) flat_bitset_word(plan, si, added, false, &self.orbit_parent_flat);
            if (removed != 0) flat_bitset_word(plan, si, removed, true, &self.orbit_parent_flat);
            return;
        }
        if (plan.slot_fixed[si]) {
            const old_o = packed_leaf_orb(plan, lsym, old_lid);
            const new_o = packed_leaf_orb(plan, lsym, new_lid);
            if (old_o.src == .const_fp and new_o.src == .const_fp) {
                const b = plan.slot_basis[si];
                const t0 = flat_term(b, old_o.const_fp);
                const t1 = flat_term(b, new_o.const_fp);
                fixed_delta.* = fp128_delta(fixed_delta.*, t0, t1);
                return;
            }
        }
        self.flat_delta_leaf_cached(
            plan,
            lsym,
            si,
            old_lid,
            new_lid,
            &self.orbit_parent_flat,
            &self.orbit_parent_flat,
        );
    }

    fn flat_step_parent_acc(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        s_slots: []const packed_row.LeafId,
    ) BfsError!void {
        const m_pad: usize = plan.m_pad;
        const n = s_slots.len;
        assert(plan.flat_active and m_pad >= 4 and n == schema.total_slots);
        assert(n <= packed_row.max_flat_slots);
        try self.ensure_term_cache(gpa, m_pad);
        if (self.orbit_parent_sid != no_parent and
            self.orbit_parent_level == self.orbit_level_epoch and
            self.orbit_parent_slots_len == n)
        {
            var diff: usize = 0;
            for (0..n) |si| {
                if (s_slots[si] != self.orbit_parent_slots[si]) diff += 1;
            }
            if (diff * 2 < n) {
                var fixed_delta: value.Fp128 = .zero;
                for (0..n) |si| {
                    const old_lid = self.orbit_parent_slots[si];
                    const new_lid = s_slots[si];
                    if (old_lid == new_lid) continue;
                    self.orbit_parent_slots[si] = new_lid;
                    self.flat_step_parent_slot(
                        schema,
                        plan,
                        lsym,
                        si,
                        old_lid,
                        new_lid,
                        &fixed_delta,
                    );
                }
                if (fixed_delta.lo != 0 or fixed_delta.hi != 0) {
                    flat_add_const_all(
                        &self.orbit_parent_flat,
                        m_pad,
                        fixed_delta.lo,
                        fixed_delta.hi,
                    );
                }
                return;
            }
        }
        self.flat_full_acc(schema, plan, lsym, s_slots, &self.orbit_parent_flat);
        @memcpy(self.orbit_parent_slots[0..n], s_slots);
        self.orbit_parent_slots_len = @intCast(n);
    }

    fn seed_packed_orbit_var(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        vi: u16,
        s_slots: []const packed_row.LeafId,
        delta: bool,
    ) BfsError!void {
        const m: usize = self.small_m;
        assert(vi < schema.n_vars and m >= 2);
        assert((@as(usize, vi) + 1) * m <= self.orbit_parent_vars.items.len);
        const st = schema.var_slot_start[vi];
        const orb = try self.packed_eval_node(
            gpa,
            schema,
            plan,
            lsym,
            schema.var_roots[vi],
            st,
            s_slots,
        );
        const dst = self.orbit_parent_vars.items[@as(usize, vi) * m ..][0..m];
        if (orb.src == .const_fp) {
            const term = var_term128(vi, orb.const_fp);
            for (0..m) |p| {
                const prev = if (delta) dst[p] else value.Fp128.zero;
                dst[p] = term;
                self.orbit_parent_acc[p] = fp128_delta(self.orbit_parent_acc[p], prev, term);
            }
        } else {
            const vp = self.packed_orb_slice(plan, lsym, orb);
            for (0..m) |p| {
                const term = var_term128(vi, vp[p]);
                const prev = if (delta) dst[p] else value.Fp128.zero;
                dst[p] = term;
                self.orbit_parent_acc[p] = fp128_delta(self.orbit_parent_acc[p], prev, term);
            }
        }
    }

    fn seed_packed_orbit_parent(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        sid: u32,
        s_slots: []const packed_row.LeafId,
    ) BfsError!void {
        const m: usize = self.small_m;
        assert(m >= 2 and m == plan.m);
        assert(s_slots.len == schema.total_slots);
        if (plan.flat_active) {
            try self.flat_step_parent_acc(gpa, schema, plan, lsym, s_slots);
            self.orbit_parent_min_fp = min_orbit_acc_flat(&self.orbit_parent_flat, m);
            self.orbit_parent_sid = sid;
            self.orbit_parent_level = self.orbit_level_epoch;
            return;
        }
        const n = s_slots.len;
        if (self.orbit_parent_sid != no_parent and
            self.orbit_parent_level == self.orbit_level_epoch and
            self.orbit_parent_slots_len == n and
            self.orbit_parent_vars.items.len == @as(usize, schema.n_vars) * m)
        {
            var diff_vars: usize = 0;
            var vi: u16 = 0;
            while (vi < schema.n_vars) : (vi += 1) {
                const st = schema.var_slot_start[vi];
                const cnt = schema.var_slot_count[vi];
                if (!std.mem.eql(
                    packed_row.LeafId,
                    s_slots[st..][0..cnt],
                    self.orbit_parent_slots[st..][0..cnt],
                )) diff_vars += 1;
            }
            if (diff_vars * 2 < schema.n_vars) {
                vi = 0;
                while (vi < schema.n_vars) : (vi += 1) {
                    const st = schema.var_slot_start[vi];
                    const cnt = schema.var_slot_count[vi];
                    if (std.mem.eql(
                        packed_row.LeafId,
                        s_slots[st..][0..cnt],
                        self.orbit_parent_slots[st..][0..cnt],
                    )) continue;
                    try self.seed_packed_orbit_var(gpa, schema, plan, lsym, vi, s_slots, true);
                    @memcpy(self.orbit_parent_slots[st..][0..cnt], s_slots[st..][0..cnt]);
                }
                self.orbit_parent_min_fp = min_orbit_acc(&self.orbit_parent_acc, m);
                self.orbit_parent_sid = sid;
                return;
            }
        }
        try ensure_len_uninit(gpa, &self.orbit_parent_vars, @as(usize, schema.n_vars) * m);
        for (0..m) |p| {
            self.orbit_parent_acc[p] = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        }
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            try self.seed_packed_orbit_var(gpa, schema, plan, lsym, vi, s_slots, false);
        }
        @memcpy(self.orbit_parent_slots[0..n], s_slots);
        self.orbit_parent_slots_len = @intCast(n);
        self.orbit_parent_min_fp = min_orbit_acc(&self.orbit_parent_acc, m);
        self.orbit_parent_sid = sid;
        self.orbit_parent_level = self.orbit_level_epoch;
    }

    const FlatDeltaState = struct {
        changed_mask: u64 = 0,
        dmask: packed_row.SlotMask = packed_row.slot_mask_empty,
        has_work: bool = false,
        fixed_delta: value.Fp128 = .zero,
    };

    inline fn flat_apply_delta_slot(
        self: *DirectSym,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        si: usize,
        sl: packed_row.LeafId,
        tl: packed_row.LeafId,
        st: *FlatDeltaState,
    ) void {
        assert(plan.flat_active and si < schema.total_slots);
        assert(sl != tl);
        st.changed_mask |= @as(u64, 1) << @intCast(schema.slot_var_idx[si]);
        packed_row.slot_mask_set(&st.dmask, si);
        const acc = &self.orbit_work_flat;
        if (schema.slot_is_raw[si]) {
            const added = tl & ~sl;
            const removed = sl & ~tl;
            var src: *const FlatAcc = if (st.has_work) acc else &self.orbit_parent_flat;
            if (added != 0) {
                flat_bitset_word_from(plan, si, added, false, src, acc);
                src = acc;
                st.has_work = true;
            }
            if (removed != 0) {
                flat_bitset_word_from(plan, si, removed, true, src, acc);
                st.has_work = true;
            }
            return;
        }
        if (plan.slot_fixed[si]) {
            const old_o = packed_leaf_orb(plan, lsym, sl);
            const new_o = packed_leaf_orb(plan, lsym, tl);
            if (old_o.src == .const_fp and new_o.src == .const_fp) {
                const b = plan.slot_basis[si];
                const t0 = flat_term(b, old_o.const_fp);
                const t1 = flat_term(b, new_o.const_fp);
                st.fixed_delta = fp128_delta(st.fixed_delta, t0, t1);
                return;
            }
        }
        const src: *const FlatAcc = if (st.has_work) acc else &self.orbit_parent_flat;
        self.flat_delta_leaf_cached(plan, lsym, si, sl, tl, src, acc);
        st.has_work = true;
    }

    fn packed_orbit_delta_flat(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
    ) BfsError!PackedOrbitDelta {
        const m: usize = self.small_m;
        assert(plan.flat_active and m >= 2 and s_slots.len == schema.total_slots);
        assert(t_slots.len == s_slots.len);
        if (self.orbit_parent_sid != sid or self.orbit_parent_level != self.orbit_level_epoch) {
            try self.flat_step_parent_acc(gpa, schema, plan, lsym, s_slots);
            self.orbit_parent_min_fp = min_orbit_acc_flat(&self.orbit_parent_flat, m);
            self.orbit_parent_sid = sid;
            self.orbit_parent_level = self.orbit_level_epoch;
        } else {
            try self.ensure_term_cache(gpa, plan.m_pad);
        }
        var st: FlatDeltaState = .{};
        var s_base: usize = 0;
        while (s_base + 8 <= s_slots.len) : (s_base += 8) {
            const va: @Vector(8, u32) = s_slots[s_base..][0..8].*;
            const vb: @Vector(8, u32) = t_slots[s_base..][0..8].*;
            var diff: u8 = @bitCast(va != vb);
            while (diff != 0) {
                const si = s_base + @ctz(diff);
                diff &= diff - 1;
                self.flat_apply_delta_slot(schema, plan, lsym, si, s_slots[si], t_slots[si], &st);
            }
        }
        while (s_base < s_slots.len) : (s_base += 1) {
            const sl = s_slots[s_base];
            const tl = t_slots[s_base];
            if (sl != tl) {
                self.flat_apply_delta_slot(schema, plan, lsym, s_base, sl, tl, &st);
            }
        }
        if (st.changed_mask == 0) return .{ .fp = self.orbit_parent_min_fp, .changed_mask = 0 };
        const final_acc: *const FlatAcc = if (st.has_work)
            &self.orbit_work_flat
        else
            &self.orbit_parent_flat;
        return .{
            .fp = min_orbit_acc_flat_add(final_acc, m, st.fixed_delta),
            .changed_mask = st.changed_mask,
            .dirty_mask = st.dmask,
        };
    }

    fn packed_orbit_delta_fp(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        lsym: ?*const WorkerLocalSym,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
    ) BfsError!PackedOrbitDelta {
        const m: usize = self.small_m;
        assert(m >= 2 and m == plan.m);
        assert(s_slots.len == schema.total_slots and t_slots.len == schema.total_slots);
        if (plan.flat_active) {
            return self.packed_orbit_delta_flat(gpa, schema, plan, lsym, sid, s_slots, t_slots);
        }
        if (self.orbit_parent_sid != sid or self.orbit_parent_level != self.orbit_level_epoch or
            self.orbit_parent_vars.items.len != @as(usize, schema.n_vars) * m)
        {
            try self.seed_packed_orbit_parent(gpa, schema, plan, lsym, sid, s_slots);
        }
        const acc = &self.orbit_work_acc;
        var changed_mask: u64 = 0;
        var dmask = packed_row.slot_mask_empty;
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            const st = schema.var_slot_start[vi];
            const cnt = schema.var_slot_count[vi];
            if (!mark_changed_var_slots(s_slots, t_slots, st, cnt, &dmask)) continue;
            if (changed_mask == 0) @memcpy(acc[0..m], self.orbit_parent_acc[0..m]);
            changed_mask |= @as(u64, 1) << @intCast(vi);
            const orb = try self.packed_eval_node(
                gpa,
                schema,
                plan,
                lsym,
                schema.var_roots[vi],
                st,
                t_slots,
            );
            const old = self.orbit_parent_vars.items[@as(usize, vi) * m ..][0..m];
            if (orb.src == .const_fp) {
                const nt = var_term128(vi, orb.const_fp);
                for (0..m) |p| {
                    acc[p] = fp128_delta(acc[p], old[p], nt);
                }
            } else {
                const vp = self.packed_orb_slice(plan, lsym, orb);
                for (0..m) |p| {
                    const nt = var_term128(vi, vp[p]);
                    acc[p] = fp128_delta(acc[p], old[p], nt);
                }
            }
        }
        if (changed_mask == 0) return .{ .fp = self.orbit_parent_min_fp, .changed_mask = 0 };
        return .{
            .fp = min_orbit_acc(acc, m),
            .changed_mask = changed_mask,
            .dirty_mask = dmask,
        };
    }

    fn mark_changed_var_slots(
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        st: usize,
        cnt: usize,
        dmask: *packed_row.SlotMask,
    ) bool {
        assert(st + cnt <= s_slots.len and s_slots.len == t_slots.len);
        assert(cnt > 0);
        if (cnt == 1) {
            if (s_slots[st] == t_slots[st]) return false;
            packed_row.slot_mask_set(dmask, st);
            return true;
        }
        var any = false;
        for (0..cnt) |off| {
            if (s_slots[st + off] != t_slots[st + off]) {
                packed_row.slot_mask_set(dmask, st + off);
                any = true;
            }
        }
        return any;
    }

    fn packed_orbit_full_fp(
        self: *DirectSym,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        plan: *const PackedSymPlan,
        slots: []const packed_row.LeafId,
    ) BfsError!value.Fp128 {
        const m: usize = self.small_m;
        assert(m >= 2 and m == plan.m);
        assert(slots.len == schema.total_slots);
        if (plan.flat_active) {
            var facc: FlatAcc = undefined;
            self.flat_full_acc(schema, plan, null, slots, &facc);
            return min_orbit_acc_flat(&facc, m);
        }
        var acc: [max_small_group]value.Fp128 = undefined;
        for (0..m) |p| acc[p] = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        var vi: u16 = 0;
        while (vi < schema.n_vars) : (vi += 1) {
            const st = schema.var_slot_start[vi];
            const orb = try self.packed_eval_node(
                gpa,
                schema,
                plan,
                null,
                schema.var_roots[vi],
                st,
                slots,
            );
            if (orb.src == .const_fp) {
                const term = var_term128(vi, orb.const_fp);
                for (0..m) |p| {
                    acc[p] = fp128_add(acc[p], term);
                }
            } else {
                const vp = self.packed_orb_slice(plan, null, orb);
                for (0..m) |p| {
                    const term = var_term128(vi, vp[p]);
                    acc[p] = fp128_add(acc[p], term);
                }
            }
        }
        return min_orbit_acc(&acc, m);
    }

    fn canonical_fp(
        self: *DirectSym,
        checker: anytype,
        r: []const ValueId,
    ) value.Error!?value.Fp128 {
        assert(r.len == checker.n);
        assert(self.block_count > 0);
        if (self.small_m >= 2) return self.canonical_fp_small(checker, r);
        return self.canonical_fp_flat(checker, r);
    }

    fn flat_stationary_acc(self: *const DirectSym) value.Fp128 {
        assert(self.flat_roots.items.len > 0);
        assert(self.moving_flags.items.len == self.flat_nodes.items.len);
        var acc: value.Fp128 = .{ .lo = direct_fp_salt_lo, .hi = direct_fp_salt_hi };
        for (self.flat_roots.items, 0..) |root_idx, v_idx| {
            if (self.moving_flags.items[root_idx] == 0) {
                const t = var_term128(@intCast(v_idx), self.fp_buf.items[root_idx]);
                acc = fp128_add(acc, t);
            }
        }
        return acc;
    }

    fn canonical_fp_flat(
        self: *DirectSym,
        checker: anytype,
        r: []const ValueId,
    ) value.Error!?value.Fp128 {
        assert(r.len == checker.n);
        assert(self.block_count > 0);
        const used_mask = (try self.flatten_row(checker, r)) orelse return null;
        const color = &self.color_buf;
        const order = &self.order_buf;
        try self.refine_colors(checker.gpa, used_mask, color, order);
        const fwd = &self.fwd_buf;
        @memset(fwd[0..self.elem_count], 0);
        const perm_cells = &self.perm_cells_buf;
        var n_perm: usize = 0;
        const p_used = self.build_perm_cells(
            used_mask,
            color,
            order,
            fwd,
            perm_cells,
            &n_perm,
        );
        if (p_used > 256) return null;
        try ensure_len_uninit(checker.gpa, &self.fp_buf, self.flat_nodes.items.len);
        var moving_mask: u64 = 0;
        if (p_used > 1) {
            for (perm_cells[0..n_perm]) |pc| {
                for (pc.src[0..pc.len]) |ei| moving_mask |= @as(u64, 1) << @intCast(ei);
            }
            if (moving_mask != 0) try self.build_moving_nodes(checker.gpa, moving_mask);
        }
        var best_acc: value.Fp128 = .{
            .lo = std.math.maxInt(u64),
            .hi = std.math.maxInt(u64),
        };
        var fixed_acc: value.Fp128 = .zero;
        var rank: u32 = 0;
        while (rank < p_used) : (rank += 1) {
            var rem = rank;
            for (perm_cells[0..n_perm]) |pc| {
                const fac: u32 = switch (pc.len) {
                    2 => 2,
                    3 => 6,
                    4 => 24,
                    5 => 120,
                    else => unreachable,
                };
                apply_cell_perm(pc.len, rem % fac, pc.src[0..pc.len], pc.dst_start, fwd);
                rem /= fac;
            }
            const cand = if (rank == 0 or moving_mask == 0) blk: {
                const acc0 = self.fp_flat_permuted(fwd);
                if (rank == 0 and p_used > 1 and moving_mask != 0) {
                    fixed_acc = self.flat_stationary_acc();
                }
                break :blk acc0;
            } else self.fp_flat_permuted_subset(fwd, fixed_acc);
            if (cand.hi < best_acc.hi or (cand.hi == best_acc.hi and cand.lo < best_acc.lo)) {
                best_acc = cand;
            }
        }
        return mix128(best_acc);
    }
};

const ValueArena = @typeInfo(@FieldType(value.ValuePool, "arenas")).array.child;

const StoredValue = struct {
    entry: value.Entry,
    kids: []const ValueId,

    fn from_arena(arena: *const ValueArena, slot: u32) StoredValue {
        assert(slot < arena.entries.items.len);
        const entry = arena.entries.items[slot];
        const start = if (value.ValuePool.has_kids(entry.tag)) entry.a else 0;
        const end = start + kid_count(entry);
        assert(end <= arena.ids.items.len);
        return .{ .entry = entry, .kids = arena.ids.items[start..end] };
    }

    fn kid_count(entry: value.Entry) u32 {
        assert(entry.tag != .lazy_fcn and entry.tag != .filter_set);
        assert(entry.n <= std.math.maxInt(u32) / 2);
        return switch (entry.tag) {
            .record, .fcn, .rec_set => entry.n * 2,
            .tuple, .set_enum, .cross, .union_set => entry.n,
            else => 0,
        };
    }

    fn word(self: StoredValue) u64 {
        assert(self.kids.len == kid_count(self.entry));
        const e = self.entry;
        const a = if (value.ValuePool.has_kids(e.tag)) 0 else e.a;
        const header = [_]u64{ @backingInt(e.tag), e.n, a, e.b, @bitCast(e.i) };
        const seed = std.hash.Wyhash.hash(0, std.mem.asBytes(&header));
        assert(a == 0 or self.kids.len == 0);
        return std.hash.Wyhash.hash(seed, std.mem.sliceAsBytes(self.kids));
    }

    fn matches(self: StoredValue, other: StoredValue) bool {
        assert(self.kids.len == kid_count(self.entry));
        assert(other.kids.len == kid_count(other.entry));
        const a = self.entry;
        const b = other.entry;
        if (a.tag != b.tag or a.n != b.n or a.b != b.b or a.i != b.i) return false;
        if (!value.ValuePool.has_kids(a.tag)) return a.a == b.a;
        return std.mem.eql(ValueId, self.kids, other.kids);
    }
};

const LevelValueIndex = struct {
    arena: *const ValueArena,

    pub fn hash(self: LevelValueIndex, key: u32) u64 {
        assert(key < self.arena.entries.items.len);
        assert(self.arena.entries.items.len == self.arena.fps.items.len);
        return StoredValue.from_arena(self.arena, key).word();
    }

    pub fn eql(self: LevelValueIndex, a: u32, b: u32) bool {
        assert(a < self.arena.entries.items.len);
        assert(b < self.arena.entries.items.len);
        return a == b;
    }
};

const LevelValueLookup = struct {
    arena: *const ValueArena,

    pub fn hash(self: LevelValueLookup, key: StoredValue) u64 {
        assert(self.arena.entries.items.len == self.arena.fps.items.len);
        assert(key.kids.len == StoredValue.kid_count(key.entry));
        return key.word();
    }

    pub fn eql(self: LevelValueLookup, key: StoredValue, slot: u32) bool {
        assert(slot < self.arena.entries.items.len);
        assert(key.kids.len == StoredValue.kid_count(key.entry));
        return key.matches(StoredValue.from_arena(self.arena, slot));
    }
};

/// The evaluator's scratch arena contains the current level as a prefix, followed by temporary
/// values for one expansion. The next level has an independent arena with the same ID encoding.
const Frontier = struct {
    first: u32 = 0,
    end: u32 = 0,
    level: u32 = 1,
    curr_rows: std.ArrayList(ValueId) = .empty,
    next_rows: std.ArrayList(ValueId) = .empty,
    curr_packed: std.ArrayList(packed_row.LeafId) = .empty,
    next_packed: std.ArrayList(packed_row.LeafId) = .empty,
    curr_accs: std.ArrayList(value.Fp128) = .empty,
    next_accs: std.ArrayList(value.Fp128) = .empty,
    next_level_arena: ValueArena = .{},
    next_has_shallow: bool = false,
    curr_entries: usize = 0,
    curr_ids: usize = 0,
    /// Values whose lazy caches may refer to expansion temporaries after evaluation.
    shallow: std.ArrayList(struct { slot: u32, deep: bool, prep: bool }) = .empty,
    curr_remap: value.EpochMap(u32, ValueId) = .empty,
    temp_remap: value.EpochMap(u32, ValueId) = .empty,
    work: std.ArrayList(ValueId) = .empty,
    kids: std.ArrayList(ValueId) = .empty,
    index: std.HashMapUnmanaged(u32, void, LevelValueIndex, 80) = .empty,

    fn release_arena(arena: *ValueArena, alloc: std.mem.Allocator) void {
        assert(arena.entries.items.len == arena.fps.items.len);
        assert(arena.entries.items.len == arena.enums.items.len);
        arena.entries.deinit(alloc);
        arena.ids.deinit(alloc);
        arena.fps.deinit(alloc);
        arena.enums.deinit(alloc);
        arena.* = .{};
    }

    fn deinit(self: *Frontier, env: *ModelEnv, gpa: std.mem.Allocator) void {
        assert(self.first <= self.end);
        assert(env.pool.consistent());
        if (self.curr_entries != 0) release_arena(&env.pool.arenas[1], env.gpa);
        release_arena(&self.next_level_arena, env.gpa);
        inline for (.{
            &self.curr_rows,  &self.next_rows, &self.curr_packed, &self.next_packed,
            &self.curr_accs,  &self.next_accs, &self.shallow,     &self.curr_remap,
            &self.temp_remap, &self.work,      &self.kids,        &self.index,
        }) |list| list.deinit(gpa);
    }

    fn advance_packed(self: *Frontier, gpa: std.mem.Allocator, end: u32) void {
        assert(self.end <= end);
        assert(self.first <= self.end);
        if (self.next_packed.items.len == 0) {
            self.curr_packed.deinit(gpa);
            self.curr_packed = .empty;
            self.next_packed.deinit(gpa);
            self.next_packed = .empty;
            self.curr_accs.deinit(gpa);
            self.curr_accs = .empty;
            self.next_accs.deinit(gpa);
            self.next_accs = .empty;
        } else {
            value.truncate_list(&self.curr_packed, 0);
            std.mem.swap(std.ArrayList(packed_row.LeafId), &self.curr_packed, &self.next_packed);
            value.truncate_list(&self.curr_accs, 0);
            std.mem.swap(std.ArrayList(value.Fp128), &self.curr_accs, &self.next_accs);
        }
        self.first = self.end;
        self.end = end;
        self.level += 1;
    }

    fn advance(self: *Frontier, env: *ModelEnv, gpa: std.mem.Allocator, end: u32) BfsError!void {
        assert(self.end <= end);
        assert(env.drivers.items.len == 0);
        const curr_level_arena = &env.pool.arenas[1];
        if (self.next_rows.items.len == 0 and self.next_level_arena.entries.items.len == 0) {
            release_arena(curr_level_arena, env.gpa);
            release_arena(&self.next_level_arena, env.gpa);
            self.curr_rows.deinit(gpa);
            self.curr_rows = .empty;
            self.next_rows.deinit(gpa);
            self.next_rows = .empty;
            self.curr_accs.deinit(gpa);
            self.curr_accs = .empty;
            self.next_accs.deinit(gpa);
            self.next_accs = .empty;
        } else {
            curr_level_arena.reset();
            std.mem.swap(ValueArena, curr_level_arena, &self.next_level_arena);
            value.truncate_list(&self.curr_rows, 0);
            std.mem.swap(std.ArrayList(ValueId), &self.curr_rows, &self.next_rows);
            value.truncate_list(&self.curr_accs, 0);
            std.mem.swap(std.ArrayList(value.Fp128), &self.curr_accs, &self.next_accs);
        }
        env.pool.scratch_epoch +%= 1;
        if (env.pool.scratch_epoch == 0) env.pool.scratch_epoch = 1;
        self.curr_entries = curr_level_arena.entries.items.len;
        self.curr_ids = curr_level_arena.ids.items.len;
        self.first = self.end;
        self.end = end;
        self.level += 1;
        self.index.clearRetainingCapacity();
        self.curr_remap.clear();
        self.temp_remap.clear();
        value.truncate_list(&self.shallow, 0);
        if (self.next_has_shallow) {
            self.next_has_shallow = false;
            for (curr_level_arena.entries.items, 0..) |e, slot| {
                if (!e.deep or !e.prep) {
                    try self.shallow.append(gpa, .{
                        .slot = @intCast(slot),
                        .deep = e.deep,
                        .prep = e.prep,
                    });
                }
            }
        }
    }

    fn reset_expansion(self: *Frontier, env: *ModelEnv) void {
        assert(self.curr_entries <= env.pool.scratch_count());
        assert(self.curr_ids <= env.pool.arenas[1].ids.items.len);
        // Reset evaluator frames and bindings without resetting the frontier's value IDs.
        var retained: ValueArena = .{};
        std.mem.swap(ValueArena, &retained, &env.pool.arenas[1]);
        env.reset_scratch();
        std.mem.swap(ValueArena, &retained, &env.pool.arenas[1]);
        const arena = &env.pool.arenas[1];
        for (self.shallow.items) |item| {
            const e = &arena.entries.items[item.slot];
            assert(!item.deep or arena.enums.items[item.slot] == none);
            e.deep = item.deep;
            arena.enums.items[item.slot] = none;
            e.prep = item.prep;
        }
        value.truncate_list(&arena.entries, self.curr_entries);
        value.truncate_list(&arena.fps, self.curr_entries);
        value.truncate_list(&arena.enums, self.curr_entries);
        value.truncate_list(&arena.ids, self.curr_ids);
        self.temp_remap.clear();
    }

    fn prepare_parallel(self: *Frontier, env: *ModelEnv) BfsError!void {
        assert(self.curr_entries <= env.pool.scratch_count());
        assert(self.curr_ids <= env.pool.arenas[1].ids.items.len);
        if (self.level <= 1 or self.shallow.items.len == 0) return;
        const arena = &env.pool.arenas[1];
        var keep: usize = 0;
        for (self.shallow.items) |item| {
            const id: ValueId = item.slot | value.scratch_bit;
            const e = arena.entries.items[item.slot];
            const sz = if (value.ValuePool.is_set_tag(e.tag)) env.pool.known_size(id) else -1;
            const want_deep = (e.tag == .set_enum and e.b != 0) or
                (value.ValuePool.is_set_tag(e.tag) and e.fin and sz >= 0 and sz <= 256);
            if (want_deep) {
                env.pool.ensure(.deep, id) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => {},
                };
            }
            const after = arena.entries.items[item.slot];
            if (!after.deep or !after.prep) {
                self.shallow.items[keep] = .{
                    .slot = item.slot,
                    .deep = after.deep,
                    .prep = after.prep,
                };
                keep += 1;
            }
        }
        self.shallow.shrinkRetainingCapacity(keep);
        self.curr_entries = arena.entries.items.len;
        self.curr_ids = arena.ids.items.len;
    }

    fn store_row(
        self: *Frontier,
        env: *ModelEnv,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        row_values: []const ValueId,
    ) value.Error!void {
        assert(row_values.len == env.var_count());
        assert(self.work.items.len == 0);
        const before = self.next_rows.items.len;
        errdefer self.next_rows.shrinkRetainingCapacity(before);
        try self.next_rows.ensureUnusedCapacity(gpa, row_values.len);
        const allow_lazy = env.view != null;
        for (row_values) |id| {
            const c = try self.copy_value(env, arena_alloc, gpa, id, allow_lazy);
            self.next_rows.appendAssumeCapacity(c);
        }
        assert(self.next_rows.items.len == before + row_values.len);
    }

    fn source(env: *ModelEnv, id: ValueId, allow_lazy: bool) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(id));
        const pool = &env.pool;
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .lazy_fcn, .filter_set => if (allow_lazy) blk: {
                const kept = try pool.promote_keep_lazy(id);
                try env.end_persistent();
                break :blk kept;
            } else pool.fail(
                "Attempted to fingerprint a non-value (operator or lazy function).",
                .{},
            ),
            .set_enum => if (e.b != 0) pool.elems(id) else id,
            .cup, .cap, .diff, .union_set => if (e.fin) pool.elems(id) else id,
            else => id,
        };
    }

    fn resolved(self: *const Frontier, id: ValueId) ValueId {
        assert(id != none);
        if (!value.ValuePool.is_scratch(id)) return id;
        const slot = id & ~value.scratch_bit;
        assert(slot < value.arena_entries_max);
        return if (slot < self.curr_entries)
            self.curr_remap.get(slot) orelse none
        else
            self.temp_remap.get(slot) orelse none;
    }

    fn copy_value(
        self: *Frontier,
        env: *ModelEnv,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        root: ValueId,
        allow_lazy: bool,
    ) value.Error!ValueId {
        const pool = &env.pool;
        assert(root != none);
        assert(self.work.items.len == 0);
        const existing = self.resolved(root);
        if (existing != none) return existing;
        try self.work.append(gpa, root);
        defer self.work.clearRetainingCapacity();
        while (self.work.getLastOrNull()) |id| {
            if (self.resolved(id) != none) {
                _ = self.work.pop();
                continue;
            }
            const src = try source(env, id, allow_lazy);
            if (value.ValuePool.is_scratch(src) and try self.push_children(pool, gpa, src)) {
                continue;
            }
            const copy = if (value.ValuePool.is_scratch(src))
                try self.copy_entry(pool, arena_alloc, gpa, src)
            else
                src;
            const slot = id & ~value.scratch_bit;
            if (slot < self.curr_entries) {
                try self.curr_remap.put(gpa, slot, copy);
            } else {
                try self.temp_remap.put(gpa, slot, copy);
            }
            _ = self.work.pop();
        }
        assert(self.resolved(root) != none);
        return self.resolved(root);
    }

    fn push_children(
        self: *Frontier,
        pool: *const value.ValuePool,
        gpa: std.mem.Allocator,
        src: ValueId,
    ) BfsError!bool {
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = self.work.items.len;
        for (first..count) |k| try self.push_child(gpa, pool.kid(src, @intCast(k)));
        switch (e.tag) {
            .subset, .seq_set, .k_subset => try self.push_child(gpa, e.a),
            .fcn_set, .cup, .cap, .diff => {
                try self.push_child(gpa, e.a);
                try self.push_child(gpa, e.b);
            },
            else => {},
        }
        return self.work.items.len != before;
    }

    fn push_child(self: *Frontier, gpa: std.mem.Allocator, id: ValueId) BfsError!void {
        assert(id != none);
        assert(self.work.items.len > 0);
        if (self.resolved(id) == none) try self.work.append(gpa, id);
    }

    fn copy_entry(
        self: *Frontier,
        pool: *const value.ValuePool,
        arena_alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        src: ValueId,
    ) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(src));
        assert(self.work.items.len > 0);
        var e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        try self.kids.resize(gpa, count);
        for (self.kids.items, 0..) |*kid, k| {
            const id = pool.kid(src, @intCast(k));
            kid.* = if (k < first) id else self.resolved(id);
            assert(k < first or kid.* != none);
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => e.a = self.resolved(e.a),
            .fcn_set, .cup, .cap, .diff => {
                e.a = self.resolved(e.a);
                e.b = self.resolved(e.b);
            },
            else => {},
        }
        switch (e.tag) {
            .tuple, .record, .fcn, .set_enum => {
                if (e.tag == .set_enum and e.b != 0) {
                    e.deep = false;
                    e.prep = true;
                } else {
                    e.deep = true;
                    for (self.kids.items[first..]) |id| if (value.ValuePool.is_scratch(id)) {
                        e.deep = e.deep and
                            self.next_level_arena.entries.items[id & ~value.scratch_bit].deep;
                    } else {
                        e.deep = e.deep and pool.get(id).deep;
                    };
                    e.prep = true;
                }
            },
            .interval,
            .subset,
            .seq_set,
            .k_subset,
            .fcn_set,
            .rec_set,
            .cross,
            .cup,
            .cap,
            .diff,
            .union_set,
            => {
                e.deep = false;
                e.prep = false;
            },
            else => {},
        }
        const fp = pool.fp_cached(src);
        return self.intern_value(arena_alloc, gpa, .{ .entry = e, .kids = self.kids.items }, fp);
    }

    fn intern_value(
        self: *Frontier,
        alloc: std.mem.Allocator,
        gpa: std.mem.Allocator,
        item: StoredValue,
        fp: value.Fp128,
    ) BfsError!ValueId {
        const arena = &self.next_level_arena;
        assert(arena.entries.items.len == arena.fps.items.len);
        assert(arena.entries.items.len == arena.enums.items.len);
        const lookup: LevelValueLookup = .{ .arena = arena };
        if (self.index.getKeyAdapted(item, lookup)) |slot| {
            if (!fp.is_zero()) arena.fps.items[slot] = fp;
            return slot | value.scratch_bit;
        }
        const slot: u32 = @intCast(arena.entries.items.len);
        if (slot >= value.arena_entries_max) return error.OutOfMemory;
        try arena.reserve_one(alloc, item.kids.len);
        try self.index.ensureUnusedCapacityContext(gpa, 1, .{ .arena = arena });
        var e = item.entry;
        if (value.ValuePool.has_kids(e.tag)) {
            e.a = @intCast(arena.ids.items.len);
            arena.ids.appendSliceAssumeCapacity(item.kids);
        }
        arena.entries.appendAssumeCapacity(e);
        arena.fps.appendAssumeCapacity(fp);
        arena.enums.appendAssumeCapacity(none);
        if (!e.deep or !e.prep) self.next_has_shallow = true;
        self.index.putAssumeCapacityNoClobberContext(slot, {}, .{ .arena = arena });
        return slot | value.scratch_bit;
    }
};

/// Content identity of a loaded model for checkpoint recovery, mirroring the result cache's
/// Stage 1 key (`cache.zig`): every interned string (so each `StrId` stands for its text),
/// the full AST of every loaded module (root, EXTENDS, INSTANCE and library modules, with
/// every definition body and ASSUME), and the parsed configuration (constant values and
/// overrides, INIT/NEXT/INVARIANT/PROPERTY/CONSTRAINT names). Editing an invariant body, a
/// constant value, or an imported operator changes it. The worker count and on-disk options
/// (`-workers`, `-store`, `-dfid`) never enter it, so a resume may use a different worker count.
fn content_signature(env: *const ModelEnv) u64 {
    assert(env.frozen);
    assert(env.store.modules.items.len > 0);
    var h = std.hash.Wyhash.init(0x636b_7074_636f_6e74);
    const pool = env.strings;
    const n_str = pool.count();
    h.update(std.mem.asBytes(&n_str));
    var sid: u32 = 0;
    while (sid < n_str) : (sid += 1) {
        const text = pool.get(sid);
        const len: u32 = @intCast(text.len);
        h.update(std.mem.asBytes(&len));
        h.update(text);
    }
    hash_struct_lists(&h, ast.AstStore, env.store);
    hash_struct_lists(&h, ast.CfgSpec, env.cfg);
    return h.final();
}

/// Hashes every field of `obj` field-by-field (never raw struct bytes, so padding is ignored):
/// list fields element-wise with their length, scalar fields with `std.hash.autoHash`.
fn hash_struct_lists(h: *std.hash.Wyhash, comptime T: type, obj: *const T) void {
    comptime assert(@typeInfo(T) == .@"struct");
    const st = @typeInfo(T).@"struct";
    comptime assert(st.field_names.len > 0);
    inline for (st.field_names, st.field_types) |fname, ftype| {
        const fv = @field(obj, fname);
        if (comptime @typeInfo(ftype) == .@"struct" and @hasField(ftype, "items")) {
            hash_list_items(h, fv.items);
        } else {
            // Pointers would hash addresses, which differ between the saving and resuming run.
            comptime assert(@typeInfo(ftype) != .pointer);
            std.hash.autoHash(h, fv);
        }
    }
}

fn hash_list_items(h: *std.hash.Wyhash, items: anytype) void {
    const E = @typeInfo(@TypeOf(items)).pointer.child;
    comptime assert(@typeInfo(@TypeOf(items)).pointer.size == .slice);
    const len: u64 = items.len;
    assert(len <= std.math.maxInt(u32));
    h.update(std.mem.asBytes(&len));
    if (comptime E == u32) {
        h.update(std.mem.sliceAsBytes(items));
        return;
    }
    for (items) |it| std.hash.autoHash(h, it);
}

/// Re-executing an effectful transition may change its successors or repeat a side effect.
fn needs_retained_trace(env: *const ModelEnv) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    if (env.compiled.parallel_safe and env.alias == null) return false;
    const count = comptime blk: {
        var n: usize = 0;
        for (stdlib.table) |entry| {
            if (entry.info.kind == .impure and entry.info.id != .assert_op and
                entry.info.id != .assert_eq) n += 1;
        }
        break :blk n;
    };
    comptime assert(count > 0);
    var blocked: [count]intern.StrId = @splat(invalid);
    var n_blocked: usize = 0;
    inline for (stdlib.table) |entry| {
        if (entry.info.kind == .impure and entry.info.id != .assert_op and
            entry.info.id != .assert_eq)
        {
            if (env.strings.lookup(entry.name)) |id| {
                blocked[n_blocked] = id;
                n_blocked += 1;
            }
        }
    }
    if (n_blocked == 0) return false;
    const active = blocked[0..n_blocked];
    for (env.store.nodes.items) |node| {
        const name = switch (node) {
            .ident => |n| n.name,
            .apply => |n| n.op_name,
            else => continue,
        };
        assert(name != invalid);
        if (std.mem.indexOfScalar(intern.StrId, active, name) != null) return true;
    }
    return false;
}

/// Keep the original expansion's closures alive when its rejected row will be used by ALIAS.
const ReplayBindings = struct {
    cells: @FieldType(ModelEnv, "cells") = .empty,
    scopes: @FieldType(ModelEnv, "scopes") = .empty,
    lazy_fns: @FieldType(ModelEnv, "lazy_fns") = .empty,

    fn save(self: *ReplayBindings, gpa: std.mem.Allocator, env: *const ModelEnv) BfsError!void {
        assert(env.frozen);
        assert(env.frames.items.len == 0);
        try self.cells.appendSlice(gpa, env.cells.items[env.cells_frozen..]);
        try self.scopes.appendSlice(gpa, env.scopes.items[env.scopes_frozen..]);
        try self.lazy_fns.appendSlice(gpa, env.lazy_fns.items[env.lazy_frozen..]);
    }

    fn restore(self: *const ReplayBindings, env: *ModelEnv) void {
        assert(env.cells.items.len == env.cells_frozen);
        assert(env.scopes.items.len == env.scopes_frozen);
        assert(env.lazy_fns.items.len == env.lazy_frozen);
        env.cells.appendSliceAssumeCapacity(self.cells.items);
        env.scopes.appendSliceAssumeCapacity(self.scopes.items);
        env.lazy_fns.appendSliceAssumeCapacity(self.lazy_fns.items);
    }

    fn deinit(self: *ReplayBindings, gpa: std.mem.Allocator) void {
        assert(self.cells.items.len == 0 or self.cells.items[0].name != invalid);
        assert(self.scopes.items.len == 0 or self.scopes.items[0].root != invalid);
        self.cells.deinit(gpa);
        self.scopes.deinit(gpa);
        self.lazy_fns.deinit(gpa);
    }
};

const max_general_workers: u32 = 16;
const worker_spin_limit: u32 = 64;
const parallel_frontier_min_default: u32 = 512;
const parallel_packed_level_min: u32 = 1024;
const parallel_packed_spawn_min: u32 = 4096;
const parallel_packed_large_frontier: u32 = 32_768;
const parallel_packed_large_level: u32 = 8_192;
const parallel_commit_min_staged: usize = 4096;

const ThreadGate = spin_barrier.ThreadGate;
const SpinBarrier = spin_barrier.SpinBarrier;

const LevelSlot = struct {
    meta: std.atomic.Value(u32) = .init(0),
    min_sid: std.atomic.Value(u32) = .init(no_parent),
    fp_lo: u64 = 0,
    fp_hi: u64 = 0,
};

const LevelHit = struct {
    hit: bool,
    need_stage: bool,
};

/// Lock-free epoch-stamped same-level fingerprint filter shared by workers during parallel BFS.
/// Entries are published ONLY after a successor passes all state invariants, preserving exact
/// minimum-parent determinism and never skipping invariant checks on failing states.
const AtomicLevelSet = struct {
    slots: []LevelSlot = &.{},
    mask: usize = 0,
    epoch: u32 = 0,
    active: bool = false,

    const max_probe: usize = 8;
    const max_slots: usize = 1 << 20;
    const max_epoch: u32 = (1 << 30) - 1;

    fn deinit(self: *AtomicLevelSet, gpa: std.mem.Allocator) void {
        assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        if (self.slots.len > 0) gpa.free(self.slots);
        self.* = .{};
    }

    fn prepare(
        self: *AtomicLevelSet,
        gpa: std.mem.Allocator,
        level_len: u32,
        enable: bool,
    ) BfsError!void {
        assert(self.slots.len == 0 or self.mask + 1 == self.slots.len);
        self.active = enable;
        if (!enable) return;
        const want_raw = @max(@as(usize, 4096), @min(max_slots, @as(usize, level_len) * 4));
        const cap = std.math.ceilPowerOfTwoAssert(usize, want_raw);
        if (self.slots.len < cap) {
            const next = try gpa.alloc(LevelSlot, cap);
            @memset(next, .{});
            if (self.slots.len > 0) gpa.free(self.slots);
            self.slots = next;
            self.mask = cap - 1;
            self.epoch = 1;
            return;
        }
        self.epoch += 1;
        if (self.epoch > max_epoch) {
            @memset(self.slots, .{});
            self.epoch = 1;
        }
        assert(self.epoch > 0 and self.epoch <= max_epoch);
    }

    fn lookup(self: *AtomicLevelSet, fp: value.Fp128, sid: u32) LevelHit {
        assert(self.active and self.slots.len > 0);
        assert(self.epoch > 0 and self.epoch <= max_epoch);
        const ep = self.epoch;
        const ready: u32 = (ep << 2) | 2;
        var idx: usize = @intCast(fp.lo & self.mask);
        var p: usize = 0;
        while (p < max_probe) : (p += 1) {
            const sl = &self.slots[idx];
            const m = sl.meta.load(.acquire);
            if (m == ready) {
                if (sl.fp_lo == fp.lo and sl.fp_hi == fp.hi) {
                    const prev = sl.min_sid.fetchMin(sid, .acq_rel);
                    return .{ .hit = true, .need_stage = sid < prev };
                }
            } else if ((m >> 2) != ep) {
                return .{ .hit = false, .need_stage = true };
            }
            idx = (idx + 1) & self.mask;
        }
        return .{ .hit = false, .need_stage = true };
    }

    fn insert_ok(self: *AtomicLevelSet, fp: value.Fp128, sid: u32) bool {
        assert(self.active and self.slots.len > 0);
        assert(self.epoch > 0 and self.epoch <= max_epoch);
        const ep = self.epoch;
        const busy: u32 = (ep << 2) | 1;
        const ready: u32 = (ep << 2) | 2;
        var idx: usize = @intCast(fp.lo & self.mask);
        var p: usize = 0;
        while (p < max_probe) : (p += 1) {
            const sl = &self.slots[idx];
            var m = sl.meta.load(.acquire);
            if (m == ready) {
                if (sl.fp_lo == fp.lo and sl.fp_hi == fp.hi) {
                    const prev = sl.min_sid.fetchMin(sid, .acq_rel);
                    return sid < prev;
                }
            } else if ((m >> 2) != ep) {
                if (sl.meta.cmpxchgWeak(m, busy, .acq_rel, .acquire) == null) {
                    sl.fp_lo = fp.lo;
                    sl.fp_hi = fp.hi;
                    sl.min_sid.store(sid, .monotonic);
                    sl.meta.store(ready, .release);
                    return true;
                }
                m = sl.meta.load(.acquire);
                if (m == ready and sl.fp_lo == fp.lo and sl.fp_hi == fp.hi) {
                    const prev = sl.min_sid.fetchMin(sid, .acq_rel);
                    return sid < prev;
                }
            }
            idx = (idx + 1) & self.mask;
        }
        return true;
    }
};

const PendingSucc = struct {
    ordinal: u32,
    ai: i32,
    old_id: u32,
    fp_slot: u32 = no_parent,
    fp: value.Fp128,
    acc: value.Fp128,
    best_perm: u32,
    row_start: u32,
    view_val: ValueId,
    canon_start: u32,
};

const PackedPendingSucc = struct {
    ordinal: u32,
    ai: i32,
    old_id: u32 = no_parent,
    fp_slot: u32,
    row_start: u32,
    has_local_leaf: bool,
    fp: value.Fp128,
    acc: value.Fp128,
};

const PackedOldEdge = struct {
    to: u32,
    ai: i32,
};

const PendingParent = struct {
    sid: u32,
    gen_count: u32,
    succ_start: u32,
    succ_len: u32,
    old_start: u32 = 0,
    old_len: u32 = 0,
    por_ample: bool = false,
};

const ChunkMeta = struct {
    worker_id: u16 = 0,
    parent_start: u32 = 0,
    parent_count: u32 = 0,
    won_count: u32 = 0,
    gen_count: u64 = 0,
    dst_offset: u32 = 0,
    edge_count: u32 = 0,
    edge_offset: usize = 0,
};

const StageSlot = struct {
    val: ValueId = none,
    epoch: u32 = 0,
};

const StageFrame = struct {
    id: ValueId,
    src: ValueId = none,
    expanded: bool = false,
};

const PermFrame = struct {
    id: ValueId,
    src: ValueId = none,
    expanded: bool = false,
};

const max_flat_curr_stage: u32 = 4_000_000;

/// Evaluation, action-expansion and symmetry-permutation methods whose bodies are identical for
/// the serial `Checker` and the parallel `GeneralWorker`; each struct re-exports them as methods.
const SharedEval = struct {
    inline fn perm_maps(self: anytype) []const PermMap {
        const maps = if (comptime @TypeOf(self.perms) == []const PermMap)
            self.perms
        else
            self.perms.items;
        assert(maps.len <= sym_group_max);
        assert(self.env.frozen);
        return maps;
    }

    inline fn flat_perm_list(self: anytype) []const FlatPerm {
        const list = if (comptime @TypeOf(self.flat_perms) == []const FlatPerm)
            self.flat_perms
        else
            self.flat_perms.items;
        assert(list.len <= perm_maps(self).len);
        assert(self.env.frozen);
        return list;
    }

    /// Incremental clause evaluation is skipped under `continue_on_error`; workers never run
    /// in that mode (`parallel_ok` rejects it), so they always allow it.
    inline fn inc_eval_allowed(self: anytype) bool {
        const Self = @typeInfo(@TypeOf(self)).pointer.child;
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        if (comptime @hasField(Self, "opts")) return !self.opts.continue_on_error;
        return true;
    }

    fn eval_view(self: anytype, v: Pred, input: []const ValueId) value.Error!ValueId {
        assert(input.len == self.n);
        assert(v.node != invalid);
        const cm = &self.env.compiled;
        if (cm.view) |cv| {
            if (cv.entry != general_ir.invalid_pc and cv.source_node == v.node) {
                const res = try self.vm.eval_val(cm, cv.entry, self.env, input, null);
                switch (res) {
                    .ok => |val| return val,
                    .fallback, .eval_failed => {},
                }
            }
        }
        self.eval_fallbacks += 1;
        return self.env.eval_value(v, input, null);
    }

    fn eval_compiled_pred(
        self: anytype,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(cur.len == self.n);
        if (cp) |c| {
            const cm = &self.env.compiled;
            const can_memo = nxt == null and c.source_node == p.node and
                c.masks_closed and c.is_pure_total and c.read_cur_mask != 0;
            if (c.entry != general_ir.invalid_pc and c.source_node == p.node) {
                const res = if (can_memo)
                    try self.vm.eval_bool_memo(cm, c.entry, self.env, cur, c.read_cur_mask)
                else
                    try self.vm.eval_bool(cm, c.entry, self.env, cur, nxt);
                switch (res) {
                    .ok => |b| return b,
                    .fallback, .eval_failed => {},
                }
            }
            if (can_memo) {
                const pr = try self.vm.probe_ast_inv_memo(
                    cm,
                    p.node,
                    &self.env.pool,
                    cur,
                    c.read_cur_mask,
                );
                if (pr.hit) |b| return b;
                self.eval_fallbacks += 1;
                const b = try self.env.eval_pred(p, cur, null);
                if (pr.active) self.vm.store_ast_inv_memo(cm, p.node, pr, b);
                return b;
            }
        }
        self.eval_fallbacks += 1;
        return self.env.eval_pred(p, cur, nxt);
    }

    fn eval_pred_unpacked_inc(
        self: anytype,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
        dirty: u64,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(cur.len == self.n);
        if (nxt == null and s_row != null and inc_eval_allowed(self)) {
            if (cp) |ci| {
                if (ci.source_node == p.node and ci.masks_closed and ci.is_pure_total) {
                    if (ci.all_covered) return true;
                    if ((dirty & ci.read_cur_mask) == 0) return true;
                    if (ci.clause_len > 0) {
                        const r = try eval_clauses_unpacked(
                            &self.vm,
                            self.env,
                            ci,
                            s_row.?,
                            cur,
                            dirty,
                        );
                        if (r == .hold) return true;
                        if (r == .violated) return false;
                    }
                }
            }
        }
        return self.eval_compiled_pred(p, cp, cur, nxt);
    }

    fn all_hold_compiled(
        self: anytype,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        const dirty: u64 = if (nxt == null and s_row != null and inc_eval_allowed(self))
            unpacked_dirty_mask(s_row.?, cur, null)
        else
            std.math.maxInt(u64);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (!try self.eval_pred_unpacked_inc(p, cp, cur, nxt, s_row, dirty)) return false;
        }
        return true;
    }

    fn expand_one_action(
        self: anytype,
        ai: u32,
        cur: []const ValueId,
        record_ords: bool,
    ) value.Error!void {
        assert(cur.len == self.n);
        assert(ai < self.env.actions.items.len);
        const env = self.env;
        const cm = &env.compiled;
        const ca = cm.actions[ai];
        const before = self.acts.items.len;
        if (ca.index_var != general_ir.invalid_u16) {
            if (try general_ir.VmExec.dispatch_skip(ca, &env.pool, cur)) return;
        }
        var handled = false;
        if (ca.fast_body_entry != general_ir.invalid_pc) {
            const ar = try self.vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                cur,
                self.n,
                &self.rows,
                &self.acts,
                ai,
            );
            handled = ar == .done;
        } else if (ca.guard_entry != general_ir.invalid_pc) {
            const gr = try self.vm.eval_bool(cm, ca.guard_entry, env, cur, null);
            if (gr == .ok and !gr.ok) return;
        }
        if (!handled) {
            self.eval_fallbacks += 1;
            try env.eval_next_one(ai, cur, &self.rows, &self.acts);
        }
        if (record_ords) {
            const added = self.acts.items.len - before;
            try self.por_ords.ensureUnusedCapacity(self.gpa, added);
            for (0..added) |ord| self.por_ords.appendAssumeCapacity(@intCast(ord));
        }
    }

    fn expand_actions(self: anytype, cur: []const ValueId) value.Error!void {
        assert(cur.len == self.n);
        const env = self.env;
        assert(env.compiled.actions.len == env.actions.items.len);
        for (env.actions.items, 0..) |_, ai| {
            try self.expand_one_action(@intCast(ai), cur, false);
        }
    }

    inline fn permuted(self: anytype, id: ValueId, permutation: u32) value.Error!?ValueId {
        assert(id != none);
        assert(permutation < perm_maps(self).len);
        const pool = &self.env.pool;
        const e = pool.get(id);
        return switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => id,
            .tuple, .record, .fcn, .set_enum => if (e.n == 0)
                id
            else
                self.perm_memo.get((@as(u64, permutation) << 32) | id),
            .model_v => blk: {
                if (flat_perm_list(self).len > 0 and !value.ValuePool.is_scratch(id)) {
                    const fp = &flat_perm_list(self)[permutation];
                    for (fp.from_id[0..fp.len], 0..) |fid, idx| {
                        if (fid == id) break :blk fp.to_id[idx];
                    }
                    break :blk id;
                }
                break :blk try self.permuted_model_slow(id, permutation);
            },
            else => self.perm_memo.get((@as(u64, permutation) << 32) | id),
        };
    }

    noinline fn permuted_model_slow(
        self: anytype,
        id: ValueId,
        permutation: u32,
    ) value.Error!ValueId {
        assert(id != none);
        assert(permutation < perm_maps(self).len);
        const pool = &self.env.pool;
        return if (perm_maps(self)[permutation].get(pool.str_of(id))) |to|
            try pool.mk_model(to)
        else
            id;
    }

    fn permute(self: anytype, root: ValueId, permutation: u32) value.Error!ValueId {
        assert(root != none);
        assert(permutation < perm_maps(self).len);
        if (try self.permuted(root, permutation)) |id| return id;
        assert(self.perm_work.items.len == 0);
        try self.perm_work.append(self.gpa, .{ .id = root });
        defer value.truncate_list(&self.perm_work, 0);
        while (self.perm_work.items.len > 0) {
            const top = self.perm_work.items.len - 1;
            const fr = self.perm_work.items[top];
            if (!fr.expanded) {
                if (try self.permuted(fr.id, permutation) != null) {
                    value.truncate_list(&self.perm_work, top);
                    continue;
                }
                const src = if (self.env.pool.is_fcn_like(fr.id))
                    fr.id
                else
                    try self.env.pool.elems(fr.id);
                self.perm_work.items[top].src = src;
                self.perm_work.items[top].expanded = true;
                if (try self.permute_push_children(src, permutation)) continue;
            }
            const cur = self.perm_work.items[top];
            const image = try self.permute_build(cur.src, permutation);
            const key = (@as(u64, permutation) << 32) | cur.id;
            try self.perm_memo.put(self.gpa, key, image);
            value.truncate_list(&self.perm_work, top);
        }
        return (try self.permuted(root, permutation)).?;
    }

    fn permute_push_children(
        self: anytype,
        src: ValueId,
        permutation: u32,
    ) value.Error!bool {
        const pool = &self.env.pool;
        const entry = pool.get(src);
        assert(entry.tag == .set_enum or pool.is_fcn_like(src));
        const kids = StoredValue.kid_count(entry);
        const first = if (entry.tag == .record) entry.n else 0;
        assert(first <= kids);
        const before = self.perm_work.items.len;
        for (pool.kids_slice(src)[first..kids]) |child| {
            switch (pool.tag(child)) {
                .bool_v, .int_v, .str_v, .interval, .model_v => continue,
                else => {},
            }
            if (try self.permuted(child, permutation) == null) {
                try self.perm_work.append(self.gpa, .{ .id = child });
            }
        }
        return self.perm_work.items.len != before;
    }

    fn permute_build(self: anytype, src: ValueId, permutation: u32) value.Error!ValueId {
        const pool = &self.env.pool;
        const e = pool.get(src);
        assert(e.tag == .set_enum or pool.is_fcn_like(src));
        assert(permutation < perm_maps(self).len);
        var unchanged = true;
        try self.perm_values.resize(self.gpa, e.n);
        const values = self.perm_values.items;
        const start = if (e.tag == .record or e.tag == .fcn) e.n else 0;
        const src_vals = pool.kids_slice(src)[start .. start + e.n];
        for (values, src_vals) |*item, orig| {
            item.* = (try self.permuted(orig, permutation)).?;
            unchanged = unchanged and item.* == orig;
        }
        if (e.tag == .fcn) return self.permute_build_fcn(src, permutation, unchanged);
        if (unchanged) return src;
        return switch (e.tag) {
            .tuple => pool.mk_tuple(values),
            .set_enum => if (e.b == 0 and try_sort_model_set(pool, values))
                pool.mk_set_sorted(.scratch, values)
            else
                pool.mk_set(values),
            .record => blk: {
                try self.perm_keys.resize(self.gpa, e.n);
                @memcpy(self.perm_keys.items, pool.kids_slice(src)[0..e.n]);
                break :blk pool.mk_record_sorted(.scratch, self.perm_keys.items, values);
            },
            else => unreachable,
        };
    }

    fn permute_build_fcn(
        self: anytype,
        src: ValueId,
        permutation: u32,
        same_values: bool,
    ) value.Error!ValueId {
        const pool = &self.env.pool;
        const e = pool.get(src);
        assert(e.tag == .fcn);
        assert(e.n == self.perm_values.items.len);
        try self.perm_keys.resize(self.gpa, e.n);
        var same_keys = true;
        const src_keys = pool.kids_slice(src)[0..e.n];
        for (self.perm_keys.items, src_keys) |*key, orig| {
            key.* = (try self.permuted(orig, permutation)).?;
            same_keys = same_keys and key.* == orig;
        }
        if (same_keys and same_values) return src;
        const keys = self.perm_keys.items;
        if (same_keys or try_sort_model_pairs(pool, keys, self.perm_values.items)) {
            return pool.mk_fcn_sorted(.scratch, self.perm_keys.items, self.perm_values.items);
        }
        return pool.mk_fcn_pairs(self.perm_keys.items, self.perm_values.items);
    }

    fn try_perm_lazy(self: anytype, base: []const ValueId, perm_idx: u32) value.Error!bool {
        assert(base.len == self.n);
        assert(perm_idx < perm_maps(self).len);
        const order = self.perm_order.items;
        const pool = &self.env.pool;
        for (order, 0..) |slot, k| {
            const v = try self.permute(base[slot], perm_idx);
            self.perm_candidate.items[slot] = v;
            const b = self.perm_best.items[slot];
            if (v == b and pool.get(v).deep) continue;
            const cmp = try pool.value_cmp(v, b);
            if (cmp == .gt) return false;
            if (cmp == .lt) {
                for (order[k + 1 ..]) |rem| {
                    self.perm_candidate.items[rem] = try self.permute(base[rem], perm_idx);
                }
                std.mem.swap(std.ArrayList(ValueId), &self.perm_best, &self.perm_candidate);
                return true;
            }
        }
        return false;
    }

    fn canonical(
        self: anytype,
        base: []const ValueId,
        seed_perm: u32,
        out_perm: *u32,
    ) value.Error![]const ValueId {
        assert(base.len == self.n);
        assert(perm_maps(self).len > 0);
        try self.perm_best.resize(self.gpa, base.len);
        @memcpy(self.perm_best.items, base);
        try self.perm_candidate.resize(self.gpa, base.len);
        try self.perm_order.resize(self.gpa, base.len);
        for (self.perm_order.items, 0..) |*i, k| i.* = @intCast(k);
        self.canonical_order(base);
        var best_p: u32 = 0;
        if (seed_perm > 0 and seed_perm - 1 < perm_maps(self).len) {
            if (try self.try_perm_lazy(base, seed_perm - 1)) best_p = seed_perm;
        }
        for (0..perm_maps(self).len) |i| {
            if (i + 1 == seed_perm) continue;
            if (try self.try_perm_lazy(base, @intCast(i))) best_p = @intCast(i + 1);
        }
        out_perm.* = best_p;
        return self.perm_best.items;
    }

    fn canonical_order(self: anytype, base: []const ValueId) void {
        const order = self.perm_order.items;
        assert(order.len == base.len);
        assert(base.len == self.n);
        if (order.len <= 64) {
            var weights: [64]u64 = undefined;
            for (base, 0..) |v, idx| weights[idx] = self.weight(v);
            var i: usize = 1;
            while (i < order.len) : (i += 1) {
                const slot = order[i];
                const cost = weights[slot];
                var j = i;
                while (j > 0 and weights[order[j - 1]] > cost) : (j -= 1) {
                    order[j] = order[j - 1];
                }
                order[j] = slot;
            }
            return;
        }
        var i: usize = 1;
        while (i < order.len) : (i += 1) {
            const slot = order[i];
            const cost = self.weight(base[slot]);
            var j = i;
            while (j > 0 and self.weight(base[order[j - 1]]) > cost) : (j -= 1) {
                order[j] = order[j - 1];
            }
            order[j] = slot;
        }
    }

    /// Runs the compiled predicate on packed slots; null means the AST fallback must decide.
    inline fn eval_packed_compiled(
        self: anytype,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pctx: *general_ir.PackedExecCtx,
    ) value.Error!?bool {
        assert(p.node != invalid);
        assert(pctx.schema.active);
        if (cp) |ci| {
            const entry = if (pctx.code != null and packed_entry != general_ir.invalid_pc)
                packed_entry
            else
                ci.entry;
            if (ci.source_node == p.node and entry != general_ir.invalid_pc) {
                var saved_code: ?[]const general_ir.Inst = null;
                var saved_spans: ?[]const ast.NodeId = null;
                if (pctx.code != null and packed_entry == general_ir.invalid_pc) {
                    saved_code = pctx.code;
                    saved_spans = pctx.spans;
                    pctx.code = null;
                    pctx.spans = null;
                }
                defer if (saved_code != null) {
                    pctx.code = saved_code;
                    pctx.spans = saved_spans;
                };
                const res = try self.vm.eval_pred_packed_auto(
                    &self.env.compiled,
                    ci,
                    entry,
                    self.env,
                    pctx,
                );
                switch (res) {
                    .ok => |b| return b,
                    .fallback, .eval_failed => {},
                }
            }
        }
        return null;
    }
};

const GeneralWorker = struct {
    gpa: std.mem.Allocator,
    env_storage: ModelEnv,
    env: *ModelEnv,
    n: u32,
    vm: general_ir.VmExec = .{},
    rows: std.ArrayList(ValueId) = .empty,
    acts: std.ArrayList(u32) = .empty,
    stutter_count: u32 = 0,
    por_ords: std.ArrayList(u32) = .empty,
    por_keys: std.ArrayList(Checker.StateKey) = .empty,
    perms: []const PermMap = &.{},
    flat_perms: []const FlatPerm = &.{},
    direct_sym: DirectSym = .{},
    perm_memo: value.EpochMap(u64, ValueId) = .empty,
    perm_work: std.ArrayList(PermFrame) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    kept_arena: ValueArena = .{},
    staged_rows: std.ArrayList(ValueId) = .empty,
    parents: std.ArrayList(PendingParent) = .empty,
    succs: std.ArrayList(PendingSucc) = .empty,
    stage_work: std.ArrayList(StageFrame) = .empty,
    temp_stage: std.ArrayList(StageSlot) = .empty,
    temp_epoch: u32 = 1,
    curr_stage: std.ArrayList(StageSlot) = .empty,
    curr_epoch: u32 = 1,
    curr_stage_flat: bool = true,
    curr_stage_remap: value.EpochMap(u32, ValueId) = .empty,
    dedup_scratch: ?disk_store.LookupScratch = null,
    packed_rows: std.ArrayList(packed_row.LeafId) = .empty,
    staged_packed: std.ArrayList(packed_row.LeafId) = .empty,
    packed_succs: std.ArrayList(PackedPendingSucc) = .empty,
    packed_old_edges: std.ArrayList(PackedOldEdge) = .empty,
    outdeg: std.ArrayList(u32) = .empty,
    outdeg_count: u32 = 0,
    outdeg_sum: u64 = 0,
    packed_batch: [16]PackedBatchItem = @splat(PackedBatchItem{
        .key = .{ .fp = .zero, .acc = .zero },
        .cm = 0,
        .dmask = packed_row.slot_mask_empty,
    }),
    seen_fp_cache: []value.Fp128 = &.{},
    seen_probes: u32 = 0,
    seen_hits: u32 = 0,
    seen_disabled: bool = false,
    leaf_buf: packed_row.WorkerLeafBuf = .empty,
    local_sym: WorkerLocalSym = .{},
    op_cache: packed_row.WorkerOpCache = .{},
    packed_shape_mismatch: bool = false,
    packed_mismatch_mask: u64 = 0,
    had_table_full: bool = false,
    had_high_deg: bool = false,
    has_shallow: bool = false,
    local_atomic_ins: u32 = 0,
    eval_fallbacks: u64 = 0,
    initialized: bool = false,
    cur_slots_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined,
    mat_cur_buf: [packed_row.max_vars]ValueId = undefined,
    mat_nxt_buf: [packed_row.max_vars]ValueId = undefined,

    const eval_view = SharedEval.eval_view;
    const eval_packed_compiled = SharedEval.eval_packed_compiled;
    const eval_compiled_pred = SharedEval.eval_compiled_pred;
    const eval_pred_unpacked_inc = SharedEval.eval_pred_unpacked_inc;
    const all_hold_compiled = SharedEval.all_hold_compiled;
    const expand_one_action = SharedEval.expand_one_action;
    const expand_actions = SharedEval.expand_actions;
    const permuted = SharedEval.permuted;
    const permuted_model_slow = SharedEval.permuted_model_slow;
    const permute = SharedEval.permute;
    const permute_push_children = SharedEval.permute_push_children;
    const permute_build = SharedEval.permute_build;
    const permute_build_fcn = SharedEval.permute_build_fcn;
    const try_perm_lazy = SharedEval.try_perm_lazy;
    const canonical = SharedEval.canonical;
    const canonical_order = SharedEval.canonical_order;

    fn init_in_place(
        self: *GeneralWorker,
        gpa: std.mem.Allocator,
        ck: *const Checker,
    ) BfsError!void {
        assert(ck.env.frozen);
        assert(ck.n == ck.env.var_count());
        self.* = .{
            .gpa = gpa,
            .env_storage = undefined,
            .env = undefined,
            .n = ck.n,
            .perms = ck.perms.items,
            .flat_perms = ck.flat_perms.items,
        };
        self.env = &self.env_storage;
        try ModelEnv.init_worker(&self.env_storage, gpa, ck.env);
        errdefer self.env_storage.deinit_worker();
        if (ck.direct_sym.active()) {
            self.direct_sym = try DirectSym.clone_config(&ck.direct_sym, gpa);
        }
        self.local_sym.flat_mode = ck.packed_sym.flat_active;
        self.initialized = true;
    }

    fn deinit(self: *GeneralWorker) void {
        if (!self.initialized) return;
        assert(self.env == &self.env_storage);
        assert(self.env_storage.is_worker);
        const gpa = self.gpa;
        if (self.dedup_scratch) |*ds| {
            ds.deinit(gpa);
            self.dedup_scratch = null;
        }
        self.kept_arena.deinit(gpa);
        self.leaf_buf.deinit(gpa);
        self.local_sym.deinit(gpa);
        self.direct_sym.deinit(gpa);
        self.vm.deinit(gpa);
        self.outdeg.deinit(gpa);
        if (self.seen_fp_cache.len > 0) gpa.free(self.seen_fp_cache);
        self.seen_fp_cache = &.{};
        inline for (.{
            &self.rows,        &self.acts,             &self.por_ords,       &self.por_keys,
            &self.perm_memo,   &self.perm_work,        &self.perm_keys,      &self.perm_values,
            &self.perm_order,  &self.perm_best,        &self.perm_candidate, &self.staged_rows,
            &self.packed_rows, &self.staged_packed,    &self.packed_succs,   &self.packed_old_edges,
            &self.parents,     &self.succs,            &self.stage_work,     &self.temp_stage,
            &self.curr_stage,  &self.curr_stage_remap,
        }) |list| list.deinit(gpa);
        self.env_storage.deinit_worker();
        self.initialized = false;
    }

    fn reset_temp_stage(self: *GeneralWorker) void {
        assert(self.initialized);
        assert(self.temp_epoch != 0);
        self.temp_epoch +%= 1;
        if (self.temp_epoch == 0) {
            @memset(self.temp_stage.items, .{});
            self.temp_epoch = 1;
        }
    }

    fn reserve_packed_level(
        self: *GeneralWorker,
        per_w: usize,
        total_slots: usize,
    ) error{OutOfMemory}!void {
        assert(self.initialized);
        assert(total_slots > 0);
        const want_p = per_w + per_w / 8 + 16;
        if (self.parents.capacity < want_p) {
            try self.parents.ensureTotalCapacityPrecise(self.gpa, want_p);
        }
    }

    fn reset_level(self: *GeneralWorker) void {
        assert(self.initialized);
        assert(self.env == &self.env_storage);
        self.kept_arena.reset();
        self.leaf_buf.reset();
        self.local_sym.reset();
        self.packed_shape_mismatch = false;
        self.packed_mismatch_mask = 0;
        self.had_table_full = false;
        self.had_high_deg = false;
        self.has_shallow = false;
        self.local_atomic_ins = 0;
        self.outdeg_count = 0;
        self.outdeg_sum = 0;
        if (self.outdeg.items.len > 0) @memset(self.outdeg.items, 0);
        value.truncate_list(&self.staged_rows, 0);
        value.truncate_list(&self.staged_packed, 0);
        value.truncate_list(&self.packed_succs, 0);
        value.truncate_list(&self.packed_old_edges, 0);
        value.truncate_list(&self.parents, 0);
        value.truncate_list(&self.succs, 0);
        value.truncate_list(&self.por_ords, 0);
        value.truncate_list(&self.por_keys, 0);
        value.truncate_list(&self.stage_work, 0);
        self.reset_temp_stage();
        self.direct_sym.begin_level();
        self.curr_epoch +%= 1;
        if (self.curr_epoch == 0) {
            @memset(self.curr_stage.items, .{});
            self.curr_epoch = 1;
        }
        self.curr_stage_remap.clear();
        self.perm_memo.clear();
        self.env.reset_scratch();
    }

    fn weight(self: *const GeneralWorker, v: ValueId) u64 {
        assert(self.initialized);
        assert(v != none);
        return sym_order_weight(&self.env.pool, v);
    }

    inline fn stage_resolved(self: *const GeneralWorker, id: ValueId) ValueId {
        assert(id != none);
        if (!value.ValuePool.is_scratch(id)) return id;
        const slot = id & ~value.scratch_bit;
        const curr_entries = self.env.pool.curr_entries;
        if (slot < curr_entries) {
            if (self.curr_stage_flat) {
                if (slot < self.curr_stage.items.len and
                    self.curr_stage.items[slot].epoch == self.curr_epoch)
                {
                    return self.curr_stage.items[slot].val;
                }
                return none;
            }
            return self.curr_stage_remap.get(slot) orelse none;
        }
        const local = slot - curr_entries;
        if (local < self.temp_stage.items.len and
            self.temp_stage.items[local].epoch == self.temp_epoch)
        {
            return self.temp_stage.items[local].val;
        }
        return none;
    }

    fn stage_put(self: *GeneralWorker, id: ValueId, copy: ValueId) BfsError!void {
        assert(value.ValuePool.is_scratch(id));
        assert(copy != none);
        const slot = id & ~value.scratch_bit;
        const curr_entries = self.env.pool.curr_entries;
        if (slot < curr_entries) {
            if (self.curr_stage_flat) {
                if (slot >= self.curr_stage.items.len) {
                    const old_len = self.curr_stage.items.len;
                    const want = @min(
                        @as(usize, curr_entries),
                        @max(@as(usize, slot) + 1, old_len * 2 + 256),
                    );
                    try self.curr_stage.resize(self.gpa, want);
                    @memset(self.curr_stage.items[old_len..], .{});
                }
                self.curr_stage.items[slot] = .{ .val = copy, .epoch = self.curr_epoch };
                return;
            }
            try self.curr_stage_remap.put(self.gpa, slot, copy);
            return;
        }
        const local = slot - curr_entries;
        if (local >= self.temp_stage.items.len) {
            const old_len = self.temp_stage.items.len;
            const want = @max(@as(usize, local) + 1, old_len * 2 + 256);
            try self.temp_stage.resize(self.gpa, want);
            @memset(self.temp_stage.items[old_len..], .{});
        }
        self.temp_stage.items[local] = .{ .val = copy, .epoch = self.temp_epoch };
    }

    fn stage_source(self: *GeneralWorker, id: ValueId) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(id));
        const pool = &self.env.pool;
        assert(pool.empty_set != none);
        const e = pool.get(id);
        return switch (e.tag) {
            .lazy_fcn, .filter_set => blk: {
                pool.need_serial = true;
                break :blk error.EvalFailed;
            },
            .set_enum => if (e.b != 0) pool.elems(id) else id,
            .cup, .cap, .diff, .union_set => if (e.fin) pool.elems(id) else id,
            else => id,
        };
    }

    fn stage_try_direct(self: *GeneralWorker, root: ValueId) value.Error!?ValueId {
        assert(value.ValuePool.is_scratch(root));
        const pool = &self.env.pool;
        const e0 = pool.get(root);
        if (e0.tag != .tuple and e0.tag != .record and e0.tag != .fcn and
            !(e0.tag == .set_enum and e0.b == 0)) return null;
        const ar = &self.kept_arena;
        assert(ar.entries.items.len == ar.fps.items.len);
        const count = StoredValue.kid_count(e0);
        const first: u32 = if (e0.tag == .record) e0.n else 0;
        const src_kids = pool.kids_slice(root)[0..count];
        if (count > first and self.stage_resolved(src_kids[first]) == none) return null;
        if (ar.entries.items.len >= value.arena_entries_max or
            ar.ids.items.len + count > std.math.maxInt(u32))
        {
            pool.need_serial = true;
            return error.EvalFailed;
        }
        try ar.reserve_one(self.gpa, count);
        const dst_start: u32 = @intCast(ar.ids.items.len);
        const dst = ar.ids.allocatedSlice()[dst_start..][0..count];
        if (first > 0) @memcpy(dst[0..first], src_kids[0..first]);
        var all_deep = true;
        for (src_kids[first..count], dst[first..count]) |kid_id, *out| {
            const res = self.stage_resolved(kid_id);
            if (res == none) return null;
            out.* = res;
            const kdeep = if (value.ValuePool.is_scratch(res))
                ar.entries.items[res & ~value.scratch_bit].deep
            else
                pool.get(res).deep;
            all_deep = all_deep and kdeep;
        }
        ar.ids.items.len = dst_start + count;
        var e = e0;
        e.a = dst_start;
        e.deep = all_deep;
        e.prep = true;
        if (!all_deep) self.has_shallow = true;
        const local_idx: u32 = @intCast(ar.entries.items.len);
        ar.entries.appendAssumeCapacity(e);
        ar.fps.appendAssumeCapacity(pool.fp_cached(root));
        ar.enums.appendAssumeCapacity(none);
        const copy: ValueId = local_idx | value.scratch_bit;
        try self.stage_put(root, copy);
        return copy;
    }

    fn stage_value(self: *GeneralWorker, root: ValueId) value.Error!ValueId {
        assert(root != none);
        assert(self.stage_work.items.len == 0);
        if (!value.ValuePool.is_scratch(root)) return root;
        const existing = self.stage_resolved(root);
        if (existing != none) return existing;
        if (try self.stage_try_direct(root)) |direct| return direct;
        if (try self.stage_value_nested(root)) |nested| return nested;
        return self.stage_value_slow(root);
    }

    noinline fn stage_value_nested(self: *GeneralWorker, root: ValueId) value.Error!?ValueId {
        assert(value.ValuePool.is_scratch(root));
        assert(self.initialized);
        var work: [16]StageFrame = undefined;
        var wp: usize = 1;
        work[0] = .{ .id = root };
        while (wp > 0) {
            const top = wp - 1;
            const fr = work[top];
            if (!fr.expanded) {
                if (self.stage_resolved(fr.id) != none) {
                    wp = top;
                    continue;
                }
                const src = try self.stage_source(fr.id);
                work[top].src = src;
                work[top].expanded = true;
                if (self.stage_resolved(src) == none) {
                    const pushed = self.stage_push_fixed(src, &work, &wp) orelse return null;
                    if (pushed) continue;
                }
            }
            const cur = work[top];
            const copy = blk: {
                const res = self.stage_resolved(cur.src);
                if (res != none) break :blk res;
                break :blk try self.stage_copy_entry(cur.src);
            };
            try self.stage_put(cur.id, copy);
            if (cur.src != cur.id and value.ValuePool.is_scratch(cur.src)) {
                try self.stage_put(cur.src, copy);
            }
            wp = top;
        }
        return self.stage_resolved(root);
    }

    inline fn stage_push_fixed(
        self: *const GeneralWorker,
        src: ValueId,
        work: *[16]StageFrame,
        wp: *usize,
    ) ?bool {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = wp.*;
        if (count > first) {
            for (pool.kids_slice(src)[first..count]) |c| {
                if (self.stage_resolved(c) == none) {
                    if (wp.* >= work.len) return null;
                    work[wp.*] = .{ .id = c };
                    wp.* += 1;
                }
            }
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => {
                if (self.stage_resolved(e.a) == none) {
                    if (wp.* >= work.len) return null;
                    work[wp.*] = .{ .id = e.a };
                    wp.* += 1;
                }
            },
            .fcn_set, .cup, .cap, .diff => {
                if (self.stage_resolved(e.a) == none) {
                    if (wp.* >= work.len) return null;
                    work[wp.*] = .{ .id = e.a };
                    wp.* += 1;
                }
                if (self.stage_resolved(e.b) == none) {
                    if (wp.* >= work.len) return null;
                    work[wp.*] = .{ .id = e.b };
                    wp.* += 1;
                }
            },
            else => {},
        }
        return wp.* != before;
    }

    noinline fn stage_value_slow(self: *GeneralWorker, root: ValueId) value.Error!ValueId {
        assert(value.ValuePool.is_scratch(root));
        assert(self.stage_work.items.len == 0);
        try self.stage_work.append(self.gpa, .{ .id = root });
        defer value.truncate_list(&self.stage_work, 0);
        while (self.stage_work.items.len > 0) {
            const top = self.stage_work.items.len - 1;
            const fr = self.stage_work.items[top];
            if (!fr.expanded) {
                if (self.stage_resolved(fr.id) != none) {
                    value.truncate_list(&self.stage_work, top);
                    continue;
                }
                const src = try self.stage_source(fr.id);
                self.stage_work.items[top].src = src;
                self.stage_work.items[top].expanded = true;
                if (self.stage_resolved(src) == none and try self.stage_push_children(src)) {
                    continue;
                }
            }
            const cur = self.stage_work.items[top];
            const copy = blk: {
                const res = self.stage_resolved(cur.src);
                if (res != none) break :blk res;
                break :blk try self.stage_copy_entry(cur.src);
            };
            try self.stage_put(cur.id, copy);
            if (cur.src != cur.id and value.ValuePool.is_scratch(cur.src)) {
                try self.stage_put(cur.src, copy);
            }
            value.truncate_list(&self.stage_work, top);
        }
        return self.stage_resolved(root);
    }

    fn stage_push_children(self: *GeneralWorker, src: ValueId) BfsError!bool {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        assert(first <= count);
        const before = self.stage_work.items.len;
        if (count > first) {
            for (pool.kids_slice(src)[first..count]) |c| {
                if (self.stage_resolved(c) == none) {
                    try self.stage_work.append(self.gpa, .{ .id = c });
                }
            }
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset => {
                if (self.stage_resolved(e.a) == none) {
                    try self.stage_work.append(self.gpa, .{ .id = e.a });
                }
            },
            .fcn_set, .cup, .cap, .diff => {
                if (self.stage_resolved(e.a) == none) {
                    try self.stage_work.append(self.gpa, .{ .id = e.a });
                }
                if (self.stage_resolved(e.b) == none) {
                    try self.stage_work.append(self.gpa, .{ .id = e.b });
                }
            },
            else => {},
        }
        return self.stage_work.items.len != before;
    }

    fn stage_copy_entry(self: *GeneralWorker, src: ValueId) value.Error!ValueId {
        const pool = &self.env.pool;
        assert(value.ValuePool.is_scratch(src));
        const ar = &self.kept_arena;
        assert(ar.entries.items.len == ar.fps.items.len);
        var e = pool.get(src);
        const count = StoredValue.kid_count(e);
        const first: u32 = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
        if (ar.entries.items.len >= value.arena_entries_max or
            ar.ids.items.len + count > std.math.maxInt(u32))
        {
            pool.need_serial = true;
            return error.EvalFailed;
        }
        try ar.reserve_one(self.gpa, count);
        var all_deep = true;
        if (value.ValuePool.has_kids(e.tag)) {
            const dst_start: u32 = @intCast(ar.ids.items.len);
            const src_kids = pool.kids_slice(src)[0..count];
            const dst = ar.ids.allocatedSlice()[dst_start..][0..count];
            if (first > 0) @memcpy(dst[0..first], src_kids[0..first]);
            for (src_kids[first..count], dst[first..count]) |kid_id, *out| {
                const res = self.stage_resolved(kid_id);
                assert(res != none);
                out.* = res;
                const kdeep = if (value.ValuePool.is_scratch(res))
                    ar.entries.items[res & ~value.scratch_bit].deep
                else
                    pool.get(res).deep;
                all_deep = all_deep and kdeep;
            }
            e.a = dst_start;
            ar.ids.items.len = dst_start + count;
        } else {
            switch (e.tag) {
                .subset, .seq_set, .k_subset => e.a = self.stage_resolved(e.a),
                .fcn_set, .cup, .cap, .diff => {
                    e.a = self.stage_resolved(e.a);
                    e.b = self.stage_resolved(e.b);
                },
                else => {},
            }
        }
        stage_set_flags(&e, all_deep);
        if (!e.deep or !e.prep) self.has_shallow = true;
        const local_idx: u32 = @intCast(ar.entries.items.len);
        ar.entries.appendAssumeCapacity(e);
        ar.fps.appendAssumeCapacity(pool.fp_cached(src));
        ar.enums.appendAssumeCapacity(none);
        return local_idx | value.scratch_bit;
    }

    fn stage_set_flags(e: *value.Entry, all_deep: bool) void {
        assert(e.tag != .lazy_fcn and e.tag != .filter_set);
        assert(e.n <= std.math.maxInt(u32) / 2);
        switch (e.tag) {
            .tuple, .record, .fcn, .set_enum => {
                if (e.tag == .set_enum and e.b != 0) {
                    e.deep = false;
                    e.prep = true;
                } else {
                    e.deep = all_deep;
                    e.prep = true;
                }
            },
            .interval,
            .subset,
            .seq_set,
            .k_subset,
            .fcn_set,
            .rec_set,
            .cross,
            .cup,
            .cap,
            .diff,
            .union_set,
            => {
                e.deep = false;
                e.prep = false;
            },
            else => {},
        }
    }

    fn stage_row(self: *GeneralWorker, r: []const ValueId) value.Error!u32 {
        assert(r.len == self.n);
        assert(self.stage_work.items.len == 0);
        const start: u32 = @intCast(self.staged_rows.items.len);
        try self.staged_rows.ensureUnusedCapacity(self.gpa, r.len);
        for (r) |v| {
            const sv = if (value.ValuePool.is_scratch(v)) try self.stage_value(v) else v;
            self.staged_rows.appendAssumeCapacity(sv);
        }
        return start;
    }

    fn any_false_compiled(
        self: *GeneralWorker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        s_row: ?[]const ValueId,
        pins_action: ?general_ir.CompiledAction,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        const dirty: u64 = if (nxt == null and s_row != null)
            unpacked_dirty_mask(s_row.?, cur, pins_action)
        else
            std.math.maxInt(u64);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (!try self.eval_pred_unpacked_inc(p, cp, cur, nxt, s_row, dirty)) return true;
        }
        return false;
    }

    fn fingerprint_full(
        self: *GeneralWorker,
        ck: *const Checker,
        r: []const ValueId,
        seed_perm: u32,
    ) value.Error!Checker.StateKey {
        assert(r.len == self.n);
        assert(self.initialized);
        if (self.direct_sym.active() and !ck.exact_keys_active() and
            self.env.view == null and !ck.opts.force_zero_fp)
        {
            if (try self.direct_sym.canonical_fp(self, r)) |fp| {
                return .{ .fp = fp };
            }
        }
        var best_perm: u32 = 0;
        const input = if (self.direct_sym.active())
            try self.direct_sym.canonicalize(self, r)
        else if (self.perms.len > 0)
            try self.canonical(r, seed_perm, &best_perm)
        else
            r;
        if (self.env.view) |v| {
            const vv = try self.eval_view(v, input);
            const term = var_term128(0, try Checker.fingerprint_value(&self.env.pool, vv));
            const fp = if (ck.opts.force_zero_fp) value.Fp128.zero else mix128(term);
            return .{ .fp = fp, .best_perm = best_perm, .view_val = vv };
        }
        var acc: value.Fp128 = .zero;
        for (input, 0..) |x, i| {
            const term = var_term128(@intCast(i), try Checker.fingerprint_value(&self.env.pool, x));
            acc = fp128_add(acc, term);
        }
        const fp = if (ck.opts.force_zero_fp) value.Fp128.zero else mix128(acc);
        return .{
            .fp = fp,
            .acc = acc,
            .best_perm = best_perm,
            .canon_row = if (ck.has_symmetry()) input else &.{},
        };
    }

    fn fingerprint_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    ) value.Error!Checker.StateKey {
        assert(s.len == self.n and t.len == self.n);
        assert(sid < ck.count());
        _ = ai;
        if (ck.can_delta_fp() and !ck.opts.force_zero_fp) {
            var changed: u32 = 0;
            for (s, t) |sv, tv| {
                if (sv != tv) changed += 1;
            }
            if (changed == 0) {
                const acc = ck.state_acc(sid);
                return .{ .fp = mix128(acc), .acc = acc };
            }
            if (changed * 2 < self.n) {
                var acc = ck.state_acc(sid);
                for (s, t, 0..) |sv, tv, idx| {
                    if (sv == tv) continue;
                    const i: u32 = @intCast(idx);
                    const old_t = var_term128(
                        i,
                        try Checker.fingerprint_value(&self.env.pool, sv),
                    );
                    const new_t = var_term128(
                        i,
                        try Checker.fingerprint_value(&self.env.pool, tv),
                    );
                    acc = fp128_delta(acc, old_t, new_t);
                }
                return .{ .fp = mix128(acc), .acc = acc };
            }
        }
        if (self.direct_sym.small_m >= 2 and !ck.exact_keys_active() and
            self.env.view == null and !ck.opts.force_zero_fp)
        {
            if (try self.direct_sym.canonical_fp_small_delta(self, sid, s, t)) |fp| {
                return .{ .fp = fp };
            }
        }
        const seed_perm: u32 = if (ck.state_perm.items.len > 0) ck.state_perm.items[sid] else 0;
        return self.fingerprint_full(ck, t, seed_perm);
    }

    fn probe_frozen(
        self: *GeneralWorker,
        ck: *const Checker,
        r: []const ValueId,
        key: Checker.StateKey,
    ) value.Error!?u32 {
        assert(r.len == self.n);
        assert(self.initialized);
        if (!ck.exact_keys_active()) return ck.fps.get(key.fp);
        var it = ck.fps.probe(key.fp);
        while (it.next()) |stored_id| {
            const eq = if (self.env.view != null)
                try self.env.pool.value_eq(key.view_val, ck.view_keys.items[stored_id])
            else if (ck.has_symmetry())
                try Checker.rows_equal(
                    &self.env.pool,
                    key.canon_row,
                    ck.canon_keys.items[@as(usize, stored_id) * self.n ..][0..self.n],
                )
            else
                try Checker.rows_equal(&self.env.pool, r, ck.row(stored_id));
            if (eq) return stored_id;
        }
        return null;
    }

    const WorkerPorAttempt = enum(u8) { empty_or_c3_fail, committed, failed_parent };

    fn try_worker_por_component(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        full_level_end: u32,
        cur: []const ValueId,
        comp_idx: u16,
    ) value.Error!WorkerPorAttempt {
        assert(cur.len == self.n);
        assert(ck.por_plan.active());
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        value.truncate_list(&self.por_keys, 0);
        for (ck.por_plan.component_actions(comp_idx)) |ai| {
            self.expand_one_action(ai, cur, true) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .failed_parent,
            };
        }
        if (self.acts.items.len == 0) return .empty_or_c3_fail;
        const n = self.n;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const key = self.fingerprint_succ(ck, sid, cur, t, ai) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else .failed_parent;
            };
            const hit = self.probe_frozen(ck, t, key) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else .failed_parent;
            };
            if (hit != null and hit.? < full_level_end) return .empty_or_c3_fail;
            try self.por_keys.append(self.gpa, key);
        }
        const succ_start: u32 = @intCast(self.succs.items.len);
        k = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            if (!try self.check_succ_preds(cur, t, ai, true)) return .failed_parent;
            const ok = try self.stage_pending_succ(
                ck,
                t,
                ai,
                self.por_ords.items[k],
                no_parent,
                no_parent,
                self.por_keys.items[k],
            );
            if (!ok) return .failed_parent;
        }
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @intCast(self.acts.items.len),
            .succ_start = succ_start,
            .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
            .por_ample = true,
        });
        return .committed;
    }

    fn process_parent_por(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        full_level_end: u32,
        cur: []const ValueId,
        deadlock: bool,
    ) value.Error!bool {
        assert(cur.len == self.n);
        assert(ck.por_plan.active());
        for (ck.por_plan.ample_order) |comp_idx| {
            switch (try self.try_worker_por_component(ck, sid, full_level_end, cur, comp_idx)) {
                .empty_or_c3_fail => {},
                .committed => return true,
                .failed_parent => return false,
            }
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        for (self.env.actions.items, 0..) |_, ai| {
            self.expand_one_action(@intCast(ai), cur, true) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
        }
        if (self.acts.items.len == 0 and deadlock) return false;
        const succ_start: u32 = @intCast(self.succs.items.len);
        const n = self.n;
        var self_staged = false;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const ok = try self.process_succ(
                ck,
                null,
                null,
                sid,
                cur,
                t,
                ai,
                self.por_ords.items[k],
                succ_start,
                &self_staged,
            );
            if (!ok) return false;
        }
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @intCast(self.acts.items.len),
            .succ_start = succ_start,
            .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
            .por_ample = false,
        });
        return true;
    }

    fn process_parent(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        lset: ?*AtomicLevelSet,
        sid: u32,
        full_level_end: u32,
        deadlock: bool,
    ) value.Error!bool {
        assert(sid < ck.count());
        assert(self.initialized);
        defer {
            self.perm_memo.clear();
            self.reset_temp_stage();
            self.env.reset_scratch();
        }
        const cur = ck.row(sid);
        if (ck.por_plan.active()) {
            return self.process_parent_por(ck, sid, full_level_end, cur, deadlock);
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        self.expand_actions(cur) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (self.acts.items.len == 0 and deadlock) return false;
        const succ_start: u32 = @intCast(self.succs.items.len);
        const n = self.n;
        var self_staged = false;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const ok = try self.process_succ(
                ck,
                afps,
                lset,
                sid,
                cur,
                t,
                ai,
                @intCast(k),
                succ_start,
                &self_staged,
            );
            if (!ok) return false;
        }
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @as(u32, @intCast(self.acts.items.len)) + self.env.cdot_extra_generated,
            .succ_start = succ_start,
            .succ_len = @as(u32, @intCast(self.succs.items.len)) - succ_start,
        });
        return true;
    }

    fn parent_has_staged(
        self: *const GeneralWorker,
        succ_start: u32,
        old_id: u32,
        fp: value.Fp128,
    ) bool {
        assert(succ_start <= self.succs.items.len);
        const slice = self.succs.items[succ_start..];
        if (slice.len > 32) return false;
        if (old_id != no_parent) {
            for (slice) |ps| if (ps.old_id == old_id) return true;
        } else {
            for (slice) |ps| if (ps.old_id == no_parent and ps.fp.eql(fp)) return true;
        }
        return false;
    }

    fn process_self_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        self_staged: *bool,
    ) value.Error!bool {
        assert(s.len == self.n and t.len == self.n);
        assert(sid < ck.count());
        const env = self.env;
        if (env.action_constraints.items.len > 0) {
            const in_model = self.all_hold_compiled(
                env.action_constraints.items,
                env.compiled.action_constraints,
                s,
                t,
                null,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
            if (!in_model) return true;
        }
        if (env.implied_actions.items.len > 0) {
            if (!try self.check_succ_preds(s, t, ai, false)) return false;
        }
        if (!ck.record) return true;
        if (!ck.opts.wants_exact_graph()) {
            if (self_staged.*) return true;
            self_staged.* = true;
        }
        try self.succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .old_id = sid,
            .fp = .zero,
            .acc = .zero,
            .best_perm = 0,
            .row_start = 0,
            .view_val = none,
            .canon_start = 0,
        });
        return true;
    }

    fn check_succ_constraints(
        self: *GeneralWorker,
        s: []const ValueId,
        t: []const ValueId,
        in_model: *bool,
    ) value.Error!bool {
        assert(s.len == self.n and t.len == self.n);
        assert(in_model.*);
        const env = self.env;
        if (env.constraints.items.len > 0) {
            in_model.* = self.all_hold_compiled(
                env.constraints.items,
                env.compiled.constraints,
                t,
                null,
                s,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        }
        if (in_model.* and env.action_constraints.items.len > 0) {
            in_model.* = self.all_hold_compiled(
                env.action_constraints.items,
                env.compiled.action_constraints,
                s,
                t,
                null,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        }
        return true;
    }

    fn process_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        lset: ?*AtomicLevelSet,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        self_staged: *bool,
    ) value.Error!bool {
        assert(s.len == self.n and t.len == self.n);
        assert(sid < ck.count());
        if ((!ck.has_symmetry() or (ck.direct_sym.active() and !ck.record)) and
            ck.env.view == null and !ck.exact_keys_active() and ck.hooks == null and
            std.mem.eql(ValueId, s, t))
        {
            return self.process_self_succ(ck, sid, s, t, ai, ordinal, self_staged);
        }
        var in_model = true;
        if (!try self.check_succ_constraints(s, t, &in_model)) return false;
        var old_id: u32 = no_parent;
        var key: Checker.StateKey = .{ .fp = .zero };
        if (in_model) {
            key = self.fingerprint_succ(ck, sid, s, t, ai) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            if (afps) |af| {
                return self.process_succ_atomic_fp(ck, af, sid, s, t, ai, ordinal, key);
            }
            const hit = self.probe_frozen(ck, t, key) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            old_id = hit orelse no_parent;
        }
        if (in_model and old_id == no_parent) {
            if (lset) |ls| {
                if (ls.active) {
                    return self.process_succ_level_set(
                        ck,
                        ls,
                        sid,
                        s,
                        t,
                        ai,
                        ordinal,
                        succ_start,
                        key,
                    );
                }
            }
        }
        const unseen = !in_model or old_id == no_parent;
        if (!try self.check_succ_preds(s, t, ai, unseen)) return false;
        if (!in_model) return true;
        if (!ck.record and old_id != no_parent) return true;
        if (ck.record and !ck.has_symmetry() and !ck.opts.wants_exact_graph() and
            ck.env.view == null and !ck.exact_keys_active() and old_id != no_parent and
            self.parent_has_staged(succ_start, old_id, key.fp))
        {
            return true;
        }
        return self.stage_pending_succ(ck, t, ai, ordinal, old_id, no_parent, key);
    }

    fn process_succ_atomic_fp(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: *FpSet128,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        key: Checker.StateKey,
    ) value.Error!bool {
        assert(!ck.record and !ck.exact_keys_active());
        assert(s.len == self.n and t.len == self.n);
        switch (afps.atomic_lookup(key.fp, sid)) {
            .old_level => return self.check_succ_preds(s, t, ai, false),
            .cur_level => |cl| {
                if (!try self.check_succ_preds(s, t, ai, false)) return false;
                if (!cl.need_stage) return true;
                return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, cl.slot, key);
            },
            .miss => {},
        }
        if (!try self.check_succ_preds(s, t, ai, true)) return false;
        return switch (afps.atomic_insert_level(key.fp, sid, &self.local_atomic_ins)) {
            .old_level => true,
            .cur_level => |cl| if (!cl.need_stage)
                true
            else
                self.stage_pending_succ(ck, t, ai, ordinal, no_parent, cl.slot, key),
            .inserted => |slot| self.stage_pending_succ(ck, t, ai, ordinal, no_parent, slot, key),
            .table_full => self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key),
        };
    }

    fn process_succ_level_set(
        self: *GeneralWorker,
        ck: *const Checker,
        ls: *AtomicLevelSet,
        sid: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        key: Checker.StateKey,
    ) value.Error!bool {
        assert(ls.active and s.len == self.n and t.len == self.n);
        assert((!ck.has_symmetry() or ck.direct_sym.active()) and self.env.view == null);
        const lh = ls.lookup(key.fp, sid);
        if (lh.hit) {
            if (!try self.check_succ_preds(s, t, ai, false)) return false;
            if (!lh.need_stage) {
                if (!ck.record) return true;
                if (!ck.opts.wants_exact_graph() and
                    self.parent_has_staged(succ_start, no_parent, key.fp)) return true;
                try self.succs.append(self.gpa, .{
                    .ordinal = ordinal,
                    .ai = ai,
                    .old_id = no_parent,
                    .fp = key.fp,
                    .acc = key.acc,
                    .best_perm = key.best_perm,
                    .row_start = invalid,
                    .view_val = none,
                    .canon_start = 0,
                });
                return true;
            }
            return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key);
        }
        if (!try self.check_succ_preds(s, t, ai, true)) return false;
        if (!ls.insert_ok(key.fp, sid)) {
            if (!ck.record) return true;
            if (!ck.opts.wants_exact_graph() and
                self.parent_has_staged(succ_start, no_parent, key.fp)) return true;
            try self.succs.append(self.gpa, .{
                .ordinal = ordinal,
                .ai = ai,
                .old_id = no_parent,
                .fp = key.fp,
                .acc = key.acc,
                .best_perm = key.best_perm,
                .row_start = invalid,
                .view_val = none,
                .canon_start = 0,
            });
            return true;
        }
        return self.stage_pending_succ(ck, t, ai, ordinal, no_parent, no_parent, key);
    }

    fn check_succ_preds(
        self: *GeneralWorker,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        unseen: bool,
    ) value.Error!bool {
        assert(s.len == self.n and t.len == self.n);
        const env = self.env;
        if (unseen) {
            const pins_act: ?general_ir.CompiledAction = if (ai >= 0 and
                @as(usize, @intCast(ai)) < env.compiled.actions.len)
                env.compiled.actions[@intCast(ai)]
            else
                null;
            const bad = self.any_false_compiled(
                env.invariants.items,
                env.compiled.invariants,
                t,
                null,
                s,
                pins_act,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
            if (bad) return false;
        }
        if (env.implied_actions.items.len == 0) return true;
        const bad_act = self.any_false_compiled(
            env.implied_actions.items,
            env.compiled.implied_actions,
            s,
            t,
            null,
            null,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        return !bad_act;
    }

    fn stage_pending_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        t: []const ValueId,
        ai: i32,
        ordinal: u32,
        old_id: u32,
        fp_slot: u32,
        key: Checker.StateKey,
    ) value.Error!bool {
        assert(t.len == self.n);
        assert(old_id == no_parent or ck.record);
        const need_row = old_id == no_parent or (ck.record and ck.has_symmetry());
        const row_start: u32 = if (need_row)
            self.stage_row(t) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            }
        else
            0;
        var view_val: ValueId = none;
        var canon_start: u32 = 0;
        if (old_id == no_parent and ck.exact_keys_active()) {
            if (self.env.view != null) {
                view_val = self.stage_value(key.view_val) catch |err| {
                    return if (err == error.OutOfMemory) error.OutOfMemory else false;
                };
            } else if (ck.has_symmetry()) {
                canon_start = self.stage_row(key.canon_row) catch |err| {
                    return if (err == error.OutOfMemory) error.OutOfMemory else false;
                };
            }
        }
        try self.succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .old_id = old_id,
            .fp_slot = fp_slot,
            .fp = key.fp,
            .acc = key.acc,
            .best_perm = key.best_perm,
            .row_start = row_start,
            .view_val = view_val,
            .canon_start = canon_start,
        });
        return true;
    }

    const WorkerInternCtx = struct {
        w: *GeneralWorker,
        leaves: *const packed_row.PackedLeafPool,
    };

    fn intern_leaf_worker_cb(
        ctx_ptr: *anyopaque,
        pool: *value.ValuePool,
        vid: ValueId,
    ) packed_row.PackError!packed_row.LeafId {
        const ctx: *WorkerInternCtx = @ptrCast(@alignCast(ctx_ptr));
        assert(vid != none);
        assert(ctx.w.initialized);
        if (!value.ValuePool.is_scratch(vid) and vid < ctx.leaves.perm_to_leaf.items.len) {
            const lid = ctx.leaves.perm_to_leaf.items[vid];
            if (lid != packed_row.leaf_none) return lid;
        }
        const ev = pool.get(vid);
        if (!ev.fin or ev.tag == .lazy_fcn or ev.tag == .filter_set or ev.tag == .undef) {
            return error.ShapeMismatch;
        }
        const vfp = try pool.value_fp(vid);
        if (try ctx.leaves.lookup_frozen_fp(pool, vid, vfp)) |lid| return lid;
        if (try ctx.w.leaf_buf.find_local(pool, &ctx.w.kept_arena, vid, vfp)) |lid| return lid;
        if (try ctx.w.leaf_buf.find_ephem(pool, vid, vfp)) |lid| return lid;
        if (value.ValuePool.is_scratch(vid) and ctx.w.leaf_buf.ephem_fps.items.len < 256) {
            const lid = try ctx.w.leaf_buf.append_ephem(ctx.w.gpa, vid, vfp);
            if (ctx.w.direct_sym.small_m >= 2) {
                const ok = ctx.w.local_sym.append_orbit(
                    true,
                    ctx.w.gpa,
                    &ctx.w.direct_sym,
                    pool,
                    vid,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return error.ShapeMismatch,
                };
                if (!ok) return error.ShapeMismatch;
                assert(ctx.w.local_sym.ephem_orbs.items.len == ctx.w.leaf_buf.ephem_fps.items.len);
            }
            return lid;
        }
        const staged = if (value.ValuePool.is_scratch(vid))
            try ctx.w.stage_value(vid)
        else
            vid;
        const lid = try ctx.w.leaf_buf.append_local(ctx.w.gpa, staged, vid, vfp);
        if (ctx.w.direct_sym.small_m >= 2) {
            const ok = ctx.w.local_sym.append_orbit(
                false,
                ctx.w.gpa,
                &ctx.w.direct_sym,
                pool,
                vid,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return error.ShapeMismatch,
            };
            if (!ok) return error.ShapeMismatch;
            assert(ctx.w.local_sym.orbs.items.len == ctx.w.leaf_buf.vals.items.len);
        }
        return lid;
    }

    fn eval_compiled_pred_packed(
        self: *GeneralWorker,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pctx: *general_ir.PackedExecCtx,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(pctx.schema.active);
        if (try self.eval_packed_compiled(p, cp, packed_entry, pctx)) |b| return b;
        const cur_row = try materialize_row_buf(
            pctx.schema,
            pctx.leaves,
            pctx.wbuf,
            &self.env.pool,
            pctx.cur_slots,
            &self.mat_cur_buf,
        );
        const nxt_row: ?[]const ValueId = if (pctx.nxt_slots) |ns|
            try materialize_row_buf(
                pctx.schema,
                pctx.leaves,
                pctx.wbuf,
                &self.env.pool,
                ns,
                &self.mat_nxt_buf,
            )
        else
            null;
        self.eval_fallbacks += 1;
        return self.env.eval_pred(p, cur_row, nxt_row);
    }

    fn eval_pred_packed_maybe_inc(
        self: *GeneralWorker,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pred_slot_mask: ?packed_row.SlotMask,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        ck: ?*const Checker,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(pctx.schema.active);
        if (s_slots) |ss| {
            if (cp) |ci| {
                if (ci.source_node == p.node and ci.masks_closed and ci.is_pure_total) {
                    if (ci.all_covered) return true;
                    if ((changed_mask & ci.read_cur_mask) == 0) return true;
                    if (pred_slot_mask) |psm| {
                        if (packed_row.slot_mask_disjoint(dirty_mask, psm)) return true;
                    }
                    if (ci.clause_len > 0) {
                        const rc = if (ck) |c| &c.leaf_range_cache else null;
                        const pc = if (ck) |c| &c.leaf_pred_cache else null;
                        const r = try eval_clauses_packed(
                            &self.vm,
                            self.env,
                            ci,
                            pctx,
                            ss,
                            rc,
                            pc,
                            changed_mask,
                            dirty_mask,
                        );
                        if (r == .hold) return true;
                        if (r == .violated) return false;
                    }
                }
            }
        }
        return self.eval_compiled_pred_packed(p, cp, packed_entry, pctx);
    }

    fn any_false_packed(
        self: *GeneralWorker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        packed_entries: []const u32,
        pred_slot_masks: []const packed_row.SlotMask,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        ck: ?*const Checker,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(pctx.schema.active);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            const pe = if (k < packed_entries.len) packed_entries[k] else general_ir.invalid_pc;
            const pm: ?packed_row.SlotMask = if (k < pred_slot_masks.len)
                pred_slot_masks[k]
            else
                null;
            if (!try self.eval_pred_packed_maybe_inc(
                p,
                cp,
                pe,
                pm,
                pctx,
                s_slots,
                ck,
                changed_mask,
                dirty_mask,
            )) return true;
        }
        return false;
    }

    fn expand_actions_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        cur_slots: []const packed_row.LeafId,
    ) value.Error!bool {
        assert(ck.packed_active);
        assert(cur_slots.len == ck.packed_schema.total_slots);
        const env = self.env;
        const cm = &env.compiled;
        var ictx: WorkerInternCtx = .{ .w = self, .leaves = &ck.packed_leaves };
        const interner: packed_row.LeafInterner = .{
            .ctx = @ptrCast(&ictx),
            .leaves = &ck.packed_leaves,
            .intern_fn = intern_leaf_worker_cb,
        };
        var pctx: general_ir.PackedExecCtx = .{
            .schema = &ck.packed_schema,
            .leaves = &ck.packed_leaves,
            .wbuf = &self.leaf_buf,
            .interner = interner,
            .op_cache = &self.op_cache,
            .cur_slots = cur_slots,
            .out_packed_rows = &self.packed_rows,
            .out_packed_gpa = self.gpa,
            .code = if (ck.packed_code.code.len > 0) ck.packed_code.code else null,
            .spans = if (ck.packed_code.spans.len > 0) ck.packed_code.spans else null,
            .rec_entries = ck.packed_code.rec_entries,
            .bitset_descs = ck.packed_code.bitset_descs,
            .bitset_masks = ck.packed_code.bitset_masks,
            .pcode = if (ck.packed_code.code.len > 0) &ck.packed_code else null,
            .type_cache = if (ck.packed_code.type_sets.len > 0) &ck.packed_type_cache else null,
        };
        return self.expand_actions_packed_dispatch(ck, cm, cur_slots, interner, &pctx);
    }

    fn expand_actions_packed_dispatch(
        self: *GeneralWorker,
        ck: *const Checker,
        cm: *const general_ir.CompiledModel,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
    ) value.Error!bool {
        assert(ck.packed_active and cur_slots.len == ck.packed_schema.total_slots);
        const n_acts = self.env.actions.items.len;
        const p_entries = ck.packed_code.action_entries;
        var batch_opt = self.vm.prepare_action_batch(
            cm,
            self.env,
            pctx,
            self.n,
            &self.acts,
            ck.can_fast_stutter(),
        );
        const batch_ptr: ?*general_ir.VmExec.PackedActionBatch = if (batch_opt != null)
            &batch_opt.?
        else
            null;
        if (n_acts <= 64) {
            var active = ck.packed_dispatch.compute_active_mask(cur_slots, n_acts);
            if (batch_ptr) |bp| {
                if (general_ir.VmExec.batch_has_native_loop(bp) and p_entries.len > 0) {
                    return self.run_native_action_batch(
                        ck,
                        cm,
                        p_entries,
                        cur_slots,
                        interner,
                        pctx,
                        bp,
                        &active,
                    );
                }
            }
            while (active != 0) {
                const ai: usize = @intCast(@ctz(active));
                active &= active - 1;
                if (!try self.run_one_action_packed(
                    ck,
                    cm,
                    p_entries,
                    ai,
                    cur_slots,
                    interner,
                    pctx,
                    batch_ptr,
                )) return false;
            }
            return true;
        }
        for (0..n_acts) |ai| {
            if (ck.packed_dispatch.should_skip(ai, cur_slots)) continue;
            if (!try self.run_one_action_packed(
                ck,
                cm,
                p_entries,
                ai,
                cur_slots,
                interner,
                pctx,
                batch_ptr,
            )) return false;
        }
        return true;
    }

    fn run_native_action_batch(
        self: *GeneralWorker,
        ck: *const Checker,
        cm: *const general_ir.CompiledModel,
        p_entries: []const u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        bp: *general_ir.VmExec.PackedActionBatch,
        active: *u64,
    ) value.Error!bool {
        assert(ck.packed_active and p_entries.len > 0);
        while (active.* != 0) {
            const res = try general_ir.VmExec.exec_action_batch_mask(
                bp,
                p_entries,
                active,
                &self.stutter_count,
            );
            switch (res) {
                .done => return true,
                .uncompiled_ai => |ai| {
                    if (!try self.run_one_action_packed(
                        ck,
                        cm,
                        p_entries,
                        ai,
                        cur_slots,
                        interner,
                        pctx,
                        bp,
                    )) return false;
                },
                .fallback_ai => |ai| {
                    if (pctx.shape_mismatch) {
                        self.packed_shape_mismatch = true;
                        self.packed_mismatch_mask |= pctx.mismatch_var_mask;
                        return false;
                    }
                    if (!try self.expand_action_packed_fallback(ck, ai, cur_slots, interner)) {
                        return false;
                    }
                },
                .eval_failed => {
                    const ai = bp.vm.jit_ctx.action_id;
                    if (!try self.expand_action_packed_fallback(ck, ai, cur_slots, interner)) {
                        return false;
                    }
                },
            }
        }
        return true;
    }

    inline fn run_one_action_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        cm: *const general_ir.CompiledModel,
        p_entries: []const u32,
        ai: usize,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        batch_ptr: ?*general_ir.VmExec.PackedActionBatch,
    ) value.Error!bool {
        assert(ai < cm.actions.len);
        assert(ck.packed_active);
        const entry = if (ai < p_entries.len) p_entries[ai] else cm.actions[ai].fast_body_entry;
        if (entry != general_ir.invalid_pc) {
            const ar = if (batch_ptr) |bp|
                try general_ir.VmExec.exec_action_batch_one(
                    bp,
                    entry,
                    @intCast(ai),
                    &self.stutter_count,
                )
            else
                try self.vm.exec_action_packed(
                    cm,
                    entry,
                    self.env,
                    pctx,
                    self.n,
                    &self.acts,
                    @intCast(ai),
                );
            if (pctx.shape_mismatch) {
                self.packed_shape_mismatch = true;
                self.packed_mismatch_mask |= pctx.mismatch_var_mask;
                return false;
            }
            if (ar == .done) return true;
        }
        return self.expand_action_packed_fallback(ck, @intCast(ai), cur_slots, interner);
    }

    noinline fn expand_action_packed_fallback(
        self: *GeneralWorker,
        ck: *const Checker,
        ai: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
    ) value.Error!bool {
        assert(ck.packed_active);
        assert(ai < self.env.actions.items.len);
        const cur_row = try materialize_row_buf(
            &ck.packed_schema,
            &ck.packed_leaves,
            &self.leaf_buf,
            &self.env.pool,
            cur_slots,
            &self.mat_cur_buf,
        );
        value.truncate_list(&self.rows, 0);
        const acts_before = self.acts.items.len;
        self.eval_fallbacks += 1;
        try self.env.eval_next_one(ai, cur_row, &self.rows, &self.acts);
        const added = self.acts.items.len - acts_before;
        const stride: usize = ck.packed_schema.total_slots;
        const n = self.n;
        var k: usize = 0;
        while (k < added) : (k += 1) {
            const dst_start = self.packed_rows.items.len;
            try self.packed_rows.resize(self.gpa, dst_start + stride);
            const dst = self.packed_rows.items[dst_start..][0..stride];
            const r = self.rows.items[k * n .. (k + 1) * n];
            var vi: u16 = 0;
            while (vi < n) : (vi += 1) {
                const st = ck.packed_schema.var_slot_start[vi];
                const cnt = ck.packed_schema.var_slot_count[vi];
                packed_row.pack_node(
                    &ck.packed_schema,
                    interner,
                    &self.env.pool,
                    ck.packed_schema.var_roots[vi],
                    r[vi],
                    dst[st..][0..cnt],
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ShapeMismatch => {
                        self.packed_shape_mismatch = true;
                        self.packed_mismatch_mask |= (@as(u64, 1) << @intCast(vi));
                        return false;
                    },
                    error.LeafTableFull => {
                        self.packed_shape_mismatch = true;
                        return false;
                    },
                    error.EvalFailed => return error.EvalFailed,
                };
            }
        }
        return true;
    }

    const seen_cache_len: usize = 4096;

    fn ensure_seen_fp_cache(self: *GeneralWorker) BfsError!void {
        assert(self.initialized);
        assert(seen_cache_len & (seen_cache_len - 1) == 0);
        if (self.seen_fp_cache.len != 0) return;
        const buf = try self.gpa.alloc(value.Fp128, seen_cache_len);
        @memset(buf, .zero);
        self.seen_fp_cache = buf;
    }

    inline fn seen_cache_hit(self: *GeneralWorker, fp: value.Fp128) bool {
        assert(self.initialized);
        if (self.seen_disabled or self.seen_fp_cache.len == 0 or fp.is_zero()) return false;
        self.seen_probes += 1;
        const idx = @as(usize, @truncate(fp.lo)) & (seen_cache_len - 1);
        const hit = self.seen_fp_cache[idx].eql(fp);
        if (hit) self.seen_hits += 1;
        if (self.seen_probes >= 2048) {
            if (self.seen_hits * 7 < self.seen_probes) self.seen_disabled = true;
            self.seen_probes = 0;
            self.seen_hits = 0;
        }
        return hit;
    }

    inline fn seen_cache_put(self: *GeneralWorker, fp: value.Fp128) void {
        assert(self.initialized);
        if (self.seen_disabled or self.seen_fp_cache.len == 0 or fp.is_zero()) return;
        const idx = @as(usize, @truncate(fp.lo)) & (seen_cache_len - 1);
        self.seen_fp_cache[idx] = fp;
    }

    fn invalidate_seen_cache(self: *GeneralWorker) void {
        assert(self.initialized);
        assert(self.seen_fp_cache.len == 0 or self.seen_fp_cache.len == seen_cache_len);
        if (self.seen_fp_cache.len > 0) @memset(self.seen_fp_cache, .zero);
        self.seen_probes = 0;
        self.seen_hits = 0;
        self.seen_disabled = false;
    }

    const PackedBatchItem = struct {
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        seen_cached: bool = false,
    };

    inline fn compute_packed_succ_key(
        self: *GeneralWorker,
        ck: *const Checker,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
    ) BfsError!PackedBatchItem {
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == s_slots.len);
        if (ck.packed_sym.active) {
            const od = try self.direct_sym.packed_orbit_delta_fp(
                self.gpa,
                &ck.packed_schema,
                &ck.packed_sym,
                &self.local_sym,
                sid,
                s_slots,
                t_slots,
            );
            return .{
                .key = .{ .fp = od.fp, .acc = .zero },
                .cm = od.changed_mask,
                .dmask = od.dirty_mask,
            };
        }
        const sf = packed_row.slot_fp_delta(
            &ck.packed_schema,
            &ck.packed_leaves,
            &self.leaf_buf,
            s_slots,
            t_slots,
            cur_acc,
        );
        return .{
            .key = .{ .fp = mix128(sf.acc), .acc = sf.acc },
            .cm = sf.changed_mask,
            .dmask = sf.dirty_mask,
        };
    }

    fn process_one_batch_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        ls: *AtomicLevelSet,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        item: PackedBatchItem,
        k: usize,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        const stride: usize = ck.packed_schema.total_slots;
        assert(cur_slots.len == stride);
        assert(k < self.acts.items.len);
        const t_slots = self.packed_rows.items[k * stride ..][0..stride];
        const ai: i32 = @intCast(self.acts.items[k]);
        if (afps) |a| {
            if (ck.record) {
                return self.process_succ_packed_record_atomic(
                    ck,
                    a,
                    sid,
                    cur_slots,
                    t_slots,
                    item.key,
                    item.cm,
                    item.dmask,
                    ai,
                    @intCast(k),
                    succ_start,
                    old_start,
                );
            }
            return self.process_succ_packed(
                ck,
                a,
                sid,
                cur_slots,
                t_slots,
                item.key,
                item.cm,
                item.dmask,
                ai,
                @intCast(k),
                item.seen_cached,
            );
        }
        return self.process_succ_packed_record(
            ck,
            ls,
            sid,
            cur_slots,
            t_slots,
            item.key,
            item.cm,
            item.dmask,
            ai,
            @intCast(k),
            succ_start,
            old_start,
        );
    }

    fn prefetch_fp_lanes(
        self: *const GeneralWorker,
        pf_set: *const FpSet128,
        count: usize,
    ) void {
        assert(count <= self.packed_batch.len);
        assert(pf_set.groups.len == pf_set.group_mask + 1);
        for (self.packed_batch[0..count]) |item| {
            if (item.seen_cached) continue;
            const g: usize = @intCast(item.key.fp.lo & pf_set.group_mask);
            const grp = &pf_set.groups[g];
            const ctrl = load_ctrl_relaxed(grp);
            const hits = match_tag_any_level(ctrl, tag_byte(item.key.fp));
            if (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                @prefetch(&grp.fps[lane], .{ .rw = .read, .locality = 1, .cache = .data });
            }
        }
    }

    fn process_parent_packed_batch(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        ls: *AtomicLevelSet,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        assert(ck.packed_active);
        assert(cur_slots.len == ck.packed_schema.total_slots);
        const stride: usize = ck.packed_schema.total_slots;
        const total = self.acts.items.len;
        const batch_cap: usize = self.packed_batch.len;
        const pf_set: *const FpSet128 = afps orelse &ck.fps;
        const fast_safety = !ck.record and afps != null and ck.pure_state_constraints_only and
            !self.had_table_full;
        const use_seen = fast_safety and !self.seen_disabled;
        if (use_seen and self.seen_fp_cache.len == 0) try self.ensure_seen_fp_cache();
        var base: usize = 0;
        while (base < total) : (base += batch_cap) {
            const count = @min(batch_cap, total - base);
            var n_pf: usize = 0;
            for (0..count) |j| {
                const t_slots = self.packed_rows.items[(base + j) * stride ..][0..stride];
                var item = try self.compute_packed_succ_key(ck, sid, cur_slots, t_slots, cur_acc);
                const is_dup = fast_safety and
                    (item.cm == 0 or (use_seen and self.seen_cache_hit(item.key.fp)));
                if (is_dup) {
                    item.seen_cached = true;
                } else if (count > 1) {
                    const g: usize = @intCast(item.key.fp.lo & pf_set.group_mask);
                    @prefetch(&pf_set.groups[g], .{ .rw = .read, .locality = 0, .cache = .data });
                    n_pf += 1;
                }
                self.packed_batch[j] = item;
            }
            if (n_pf >= 2) self.prefetch_fp_lanes(pf_set, count);
            for (0..count) |j| {
                const ok = try self.process_one_batch_succ(
                    ck,
                    afps,
                    ls,
                    sid,
                    cur_slots,
                    self.packed_batch[j],
                    base + j,
                    succ_start,
                    old_start,
                );
                if (!ok) return false;
            }
        }
        return true;
    }

    fn process_parent_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: ?*FpSet128,
        ls: *AtomicLevelSet,
        sid: u32,
        deadlock: bool,
    ) value.Error!bool {
        assert(ck.packed_active);
        assert(sid < ck.count());
        self.leaf_buf.next_parent();
        var clean_ok = false;
        defer {
            self.leaf_buf.clear_ephem();
            self.local_sym.clear_ephem();
            self.reset_temp_stage();
            if (clean_ok) {
                maybe_reset_packed_scratch_env(self.env);
            } else {
                self.env.reset_scratch();
            }
        }
        const cur_slots = ck.read_packed_row(sid, &self.cur_slots_buf);
        value.truncate_list(&self.packed_rows, 0);
        value.truncate_list(&self.acts, 0);
        self.stutter_count = 0;
        const exp_ok = self.expand_actions_packed(ck, cur_slots) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!exp_ok) return false;
        if (self.acts.items.len + self.stutter_count == 0 and deadlock) return false;
        const succ_start: u32 = @intCast(self.packed_succs.items.len);
        const old_start: u32 = @intCast(self.packed_old_edges.items.len);
        const cur_acc: value.Fp128 = if (ck.packed_sym.active) .zero else ck.state_acc(sid);
        if (!try self.process_parent_packed_batch(
            ck,
            afps,
            ls,
            sid,
            cur_slots,
            cur_acc,
            succ_start,
            old_start,
        )) return false;
        const slen: u32 = @as(u32, @intCast(self.packed_succs.items.len)) - succ_start;
        const olen: u32 = @as(u32, @intCast(self.packed_old_edges.items.len)) - old_start;
        if (olen > 64 or slen > 64) self.had_high_deg = true;
        try self.parents.append(self.gpa, .{
            .sid = sid,
            .gen_count = @as(u32, @intCast(self.acts.items.len)) + self.stutter_count +
                self.env.cdot_extra_generated,
            .succ_start = succ_start,
            .succ_len = slen,
            .old_start = old_start,
            .old_len = olen,
        });
        clean_ok = true;
        return true;
    }

    fn parent_has_old_edge(self: *const GeneralWorker, old_start: u32, old_id: u32) bool {
        assert(old_start <= self.packed_old_edges.items.len);
        const existing = self.packed_old_edges.items[old_start..];
        if (existing.len > 64) return false;
        for (existing) |oe| {
            if (oe.to == old_id) return true;
        }
        return false;
    }

    fn parent_has_staged_fp(self: *const GeneralWorker, succ_start: u32, fp: value.Fp128) bool {
        assert(succ_start <= self.packed_succs.items.len);
        const existing = self.packed_succs.items[succ_start..];
        if (existing.len > 64) return false;
        for (existing) |ps| {
            if (ps.fp.eql(fp)) return true;
        }
        return false;
    }

    fn stage_packed_edge_only(
        self: *GeneralWorker,
        ordinal: u32,
        ai: i32,
        succ_start: u32,
        fp_slot: u32,
        key: PackedFpKey,
    ) BfsError!bool {
        assert(self.initialized);
        assert(succ_start <= self.packed_succs.items.len);
        if (self.parent_has_staged_fp(succ_start, key.fp)) return true;
        try self.packed_succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .old_id = no_parent,
            .fp_slot = fp_slot,
            .row_start = invalid,
            .has_local_leaf = false,
            .fp = key.fp,
            .acc = key.acc,
        });
        return true;
    }

    fn process_succ_packed_record_atomic(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: *FpSet128,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        assert(ck.record and !ck.packed_sym.active and afps.ids.len == afps.capacity());
        assert(s_slots.len == ck.packed_schema.total_slots and t_slots.len == s_slots.len);
        const in_model = (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
            return false;
        if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true);
        return switch (afps.atomic_insert_level(key.fp, sid, &self.local_atomic_ins)) {
            .old_level => |old_id| blk: {
                if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false)) {
                    break :blk false;
                }
                if (!self.parent_has_old_edge(old_start, old_id)) {
                    try self.packed_old_edges.append(self.gpa, .{ .to = old_id, .ai = ai });
                }
                break :blk true;
            },
            .cur_level => |cl| blk: {
                if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false)) {
                    break :blk false;
                }
                if (!cl.need_stage) {
                    break :blk self.stage_packed_edge_only(ordinal, ai, succ_start, cl.slot, key);
                }
                break :blk self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, cl.slot, key);
            },
            .inserted => |slot| blk: {
                if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true)) {
                    break :blk false;
                }
                break :blk self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, slot, key);
            },
            .table_full => blk: {
                self.had_table_full = true;
                if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true)) {
                    break :blk false;
                }
                break :blk self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key);
            },
        };
    }

    fn process_succ_packed_record(
        self: *GeneralWorker,
        ck: *const Checker,
        ls: *AtomicLevelSet,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        succ_start: u32,
        old_start: u32,
    ) value.Error!bool {
        assert(ck.record and ls.active and !ck.packed_sym.active);
        assert(s_slots.len == ck.packed_schema.total_slots and t_slots.len == s_slots.len);
        const in_model = (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
            return false;
        if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true);
        if (ck.fps.get(key.fp)) |old_id| {
            if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false)) {
                return false;
            }
            if (!self.parent_has_old_edge(old_start, old_id)) {
                try self.packed_old_edges.append(self.gpa, .{ .to = old_id, .ai = ai });
            }
            return true;
        }
        const lh = ls.lookup(key.fp, sid);
        if (lh.hit) {
            if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false)) {
                return false;
            }
            if (!lh.need_stage) {
                return self.stage_packed_edge_only(ordinal, ai, succ_start, no_parent, key);
            }
            return self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key);
        }
        if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true)) return false;
        if (!ls.insert_ok(key.fp, sid)) {
            return self.stage_packed_edge_only(ordinal, ai, succ_start, no_parent, key);
        }
        return self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key);
    }

    fn check_constraints_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
    ) BfsError!?bool {
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == ck.packed_schema.total_slots);
        const env = self.env;
        var in_model = true;
        if (env.constraints.items.len > 0) {
            var cctx = ck.make_pred_pctx(t_slots, null, &self.leaf_buf, &self.op_cache);
            in_model = !(self.any_false_packed(
                env.constraints.items,
                env.compiled.constraints,
                ck.packed_code.con_entries,
                ck.packed_code.con_slot_masks,
                &cctx,
                s_slots,
                ck,
                changed_mask,
                dirty_mask,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else null);
        }
        if (in_model and env.action_constraints.items.len > 0) {
            var actx = ck.make_pred_pctx(s_slots, t_slots, &self.leaf_buf, &self.op_cache);
            in_model = !(self.any_false_packed(
                env.action_constraints.items,
                env.compiled.action_constraints,
                ck.packed_code.acon_entries,
                &.{},
                &actx,
                null,
                null,
                std.math.maxInt(u64),
                packed_row.slot_mask_all,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else null);
        }
        return in_model;
    }

    fn try_lookup_seen_before_constraints(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: *FpSet128,
        sid: u32,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
    ) value.Error!?bool {
        assert(ck.pure_state_constraints_only);
        assert(t_slots.len == ck.packed_schema.total_slots);
        return switch (afps.atomic_lookup(key.fp, sid)) {
            .old_level => blk: {
                self.seen_cache_put(key.fp);
                break :blk true;
            },
            .cur_level => |cl| blk: {
                if (!cl.need_stage) {
                    self.seen_cache_put(key.fp);
                    break :blk true;
                }
                const ok = try self.stage_packed_succ(
                    ck,
                    t_slots,
                    dmask,
                    ai,
                    ordinal,
                    cl.slot,
                    key,
                );
                if (ok) self.seen_cache_put(key.fp);
                break :blk ok;
            },
            .miss => null,
        };
    }

    inline fn check_fast_constraints(
        ck: *const Checker,
        t_slots: []const packed_row.LeafId,
        dmask: packed_row.SlotMask,
    ) ?bool {
        assert(ck.fast_constraints_only);
        assert(t_slots.len == ck.packed_schema.total_slots);
        if (packed_row.slot_mask_disjoint(dmask, ck.fast_con_mask)) return true;
        for (ck.fast_con_slots) |fc| {
            if (!packed_row.slot_mask_has(dmask, fc.slot)) continue;
            const st = LeafPredCache.query(
                &ck.leaf_pred_cache.entries[fc.pred_row],
                t_slots[fc.slot],
            );
            if (st == LeafPredCache.violated) return false;
            if (st != LeafPredCache.hold) return null;
        }
        return true;
    }

    fn process_succ_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        afps: *FpSet128,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        key: PackedFpKey,
        cm: u64,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        seen_cached: bool,
    ) value.Error!bool {
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == ck.packed_schema.total_slots);
        if (seen_cached) return true;
        if (ck.env.constraints.items.len > 0 and ck.pure_state_constraints_only and
            !ck.fast_constraints_only)
        {
            if (try self.try_lookup_seen_before_constraints(
                ck,
                afps,
                sid,
                t_slots,
                key,
                dmask,
                ai,
                ordinal,
            )) |done| return done;
        }
        const in_model: bool = if (ck.fast_constraints_only)
            check_fast_constraints(ck, t_slots, dmask) orelse
                ((try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
                    return false)
        else
            (try self.check_constraints_packed(ck, s_slots, t_slots, cm, dmask)) orelse
                return false;
        if (!in_model) return self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true);
        return switch (afps.atomic_insert_level(key.fp, sid, &self.local_atomic_ins)) {
            .old_level => blk: {
                const ok = try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false);
                if (ok and ck.pure_state_constraints_only) self.seen_cache_put(key.fp);
                break :blk ok;
            },
            .cur_level => |cl| blk: {
                if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, false)) {
                    break :blk false;
                }
                if (ck.pure_state_constraints_only) self.seen_cache_put(key.fp);
                if (!cl.need_stage) break :blk true;
                break :blk self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, cl.slot, key);
            },
            .inserted => |slot| blk: {
                if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true)) {
                    break :blk false;
                }
                if (ck.pure_state_constraints_only) self.seen_cache_put(key.fp);
                break :blk self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, slot, key);
            },
            .table_full => blk: {
                self.had_table_full = true;
                if (!try self.check_succ_preds_packed(ck, s_slots, t_slots, cm, dmask, true)) {
                    break :blk false;
                }
                break :blk self.stage_packed_succ(ck, t_slots, dmask, ai, ordinal, no_parent, key);
            },
        };
    }

    fn check_succ_preds_packed(
        self: *GeneralWorker,
        ck: *const Checker,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        dirty_mask: packed_row.SlotMask,
        unseen: bool,
    ) value.Error!bool {
        assert(s_slots.len == ck.packed_schema.total_slots);
        assert(t_slots.len == ck.packed_schema.total_slots);
        const env = self.env;
        if (unseen and env.invariants.items.len > 0) {
            var ictx = ck.make_pred_pctx(t_slots, null, &self.leaf_buf, &self.op_cache);
            const bad = self.any_false_packed(
                env.invariants.items,
                env.compiled.invariants,
                ck.packed_code.inv_entries,
                ck.packed_code.inv_slot_masks,
                &ictx,
                s_slots,
                ck,
                changed_mask,
                dirty_mask,
            ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
            if (bad) return false;
        }
        if (env.implied_actions.items.len == 0) return true;
        var actx = ck.make_pred_pctx(s_slots, t_slots, &self.leaf_buf, &self.op_cache);
        const bad_act = self.any_false_packed(
            env.implied_actions.items,
            env.compiled.implied_actions,
            ck.packed_code.imp_entries,
            &.{},
            &actx,
            null,
            null,
            std.math.maxInt(u64),
            packed_row.slot_mask_all,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        return !bad_act;
    }

    fn promote_ephem_leaf(
        self: *GeneralWorker,
        lid: packed_row.LeafId,
    ) BfsError!?packed_row.LeafId {
        assert((lid & packed_row.ephem_leaf_bit) != 0);
        const ei: usize = lid & packed_row.leaf_idx_mask;
        assert(ei < self.leaf_buf.ephem_live_vals.items.len);
        const prev = self.leaf_buf.ephem_promoted.items[ei];
        if (prev != packed_row.leaf_none) return prev;
        const live = self.leaf_buf.ephem_live_vals.items[ei];
        const vfp = self.leaf_buf.ephem_fps.items[ei];
        const staged = self.stage_value(live) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        };
        const committed = self.leaf_buf.append_local(self.gpa, staged, live, vfp) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else null;
        };
        if (self.direct_sym.small_m >= 2) {
            try self.local_sym.promote_ephem(self.gpa, ei, self.direct_sym.small_m);
            assert(self.local_sym.orbs.items.len == self.leaf_buf.vals.items.len);
        }
        self.leaf_buf.ephem_promoted.items[ei] = committed;
        return committed;
    }

    fn stage_packed_succ(
        self: *GeneralWorker,
        ck: *const Checker,
        t_slots: []const packed_row.LeafId,
        dmask: packed_row.SlotMask,
        ai: i32,
        ordinal: u32,
        fp_slot: u32,
        key: PackedFpKey,
    ) BfsError!bool {
        assert(t_slots.len <= packed_row.max_flat_slots);
        assert(self.initialized);
        const row_start: u32 = @intCast(self.staged_packed.items.len);
        try self.staged_packed.appendSlice(self.gpa, t_slots);
        const dst = self.staged_packed.items[row_start..][0..t_slots.len];
        const raw = &ck.packed_schema.slot_is_raw;
        var has_local = false;
        if (self.leaf_buf.vals.items.len > 0 or self.leaf_buf.ephem_fps.items.len > 0) {
            for (0..4) |wi| {
                var w = dmask[wi];
                while (w != 0) {
                    const si = wi * 64 + @as(usize, @ctz(w));
                    w &= w - 1;
                    const lid = dst[si];
                    if (raw[si] or (lid & packed_row.local_leaf_bit) == 0) continue;
                    has_local = true;
                    if ((lid & packed_row.ephem_leaf_bit) != 0) {
                        dst[si] = (try self.promote_ephem_leaf(lid)) orelse {
                            self.staged_packed.shrinkRetainingCapacity(row_start);
                            return false;
                        };
                    }
                }
            }
        }
        try self.packed_succs.append(self.gpa, .{
            .ordinal = ordinal,
            .ai = ai,
            .fp_slot = fp_slot,
            .row_start = row_start,
            .has_local_leaf = has_local,
            .fp = key.fp,
            .acc = key.acc,
        });
        return true;
    }

    fn record_outdeg_local(self: *GeneralWorker, fresh: u32) BfsError!void {
        assert(self.initialized);
        assert(fresh <= std.math.maxInt(u32));
        if (fresh >= self.outdeg.items.len) {
            const old = self.outdeg.items.len;
            try self.outdeg.resize(self.gpa, @as(usize, fresh) + 1);
            @memset(self.outdeg.items[old..], 0);
        }
        self.outdeg.items[fresh] += 1;
        self.outdeg_count += 1;
        self.outdeg_sum += fresh;
    }
};

fn materialize_row_buf(
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    pool: *value.ValuePool,
    slots: []const packed_row.LeafId,
    out: *[packed_row.max_vars]ValueId,
) value.Error![]const ValueId {
    assert(schema.active);
    assert(slots.len == schema.total_slots);
    var v: u16 = 0;
    while (v < schema.n_vars) : (v += 1) {
        const st = schema.var_slot_start[v];
        out[v] = try packed_row.materialize_node(
            schema,
            leaves,
            wbuf,
            pool,
            schema.var_roots[v],
            slots[st..],
        );
    }
    return out[0..schema.n_vars];
}

const PackedFpKey = struct {
    fp: value.Fp128,
    acc: value.Fp128,
};

const PackedDispatchEntry = struct {
    slot: u16 = packed_row.max_flat_slots,
    watch_idx: u16 = packed_row.max_flat_slots,
    allow: std.ArrayList(u8) = .empty,
};

/// Pre-resolved per-action guard dispatch table indexed by global `LeafId`.
/// Uses compact watched-slot `u64` bitmasks when `actions.len <= 64`.
const PackedDispatchTable = struct {
    entries: []PackedDispatchEntry = &.{},
    watched_slots: std.ArrayList(u16) = .empty,
    skip_masks: std.ArrayList(u64) = .empty,
    mask_stride: u32 = 0,
    synced_leaves: u32 = 0,
    use_masks: bool = false,

    const empty: PackedDispatchTable = .{};

    fn deinit(self: *PackedDispatchTable, gpa: std.mem.Allocator) void {
        assert(self.entries.len <= std.math.maxInt(u32));
        for (self.entries) |*e| e.allow.deinit(gpa);
        if (self.entries.len > 0) gpa.free(self.entries);
        self.watched_slots.deinit(gpa);
        self.skip_masks.deinit(gpa);
        self.* = .empty;
        assert(self.entries.len == 0);
    }

    fn init_slots(
        self: *PackedDispatchTable,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        pool: *const value.ValuePool,
        actions: []const general_ir.CompiledAction,
    ) error{OutOfMemory}!void {
        assert(schema.active);
        assert(self.entries.len == 0);
        if (actions.len == 0) return;
        const ents = try gpa.alloc(PackedDispatchEntry, actions.len);
        errdefer gpa.free(ents);
        for (ents, actions) |*e, ca| {
            e.* = .{};
            if (ca.index_var != general_ir.invalid_u16 and ca.index_op != .none and
                ca.index_var < schema.n_vars)
            {
                if (schema.resolve_leaf_slot(pool, ca.index_var, ca.index_key, ca.index_key2)) |s| {
                    e.slot = s;
                }
            }
        }
        if (actions.len <= 64) {
            for (ents) |*e| {
                if (e.slot >= packed_row.max_flat_slots) continue;
                var found: ?u16 = null;
                for (self.watched_slots.items, 0..) |ws, wi| {
                    if (ws == e.slot) {
                        found = @intCast(wi);
                        break;
                    }
                }
                if (found) |wi| {
                    e.watch_idx = wi;
                } else {
                    e.watch_idx = @intCast(self.watched_slots.items.len);
                    try self.watched_slots.append(gpa, e.slot);
                }
            }
            self.use_masks = self.watched_slots.items.len > 0;
        }
        self.entries = ents;
    }

    fn sync_masks(
        self: *PackedDispatchTable,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        actions: []const general_ir.CompiledAction,
    ) error{OutOfMemory}!void {
        assert(self.use_masks and self.entries.len <= 64);
        assert(self.watched_slots.items.len > 0);
        const n_leaves: u32 = @min(leaves.count(), 32_768);
        if (n_leaves <= self.synced_leaves) return;
        const n_w = self.watched_slots.items.len;
        if (n_leaves > self.mask_stride) {
            var new_stride: u32 = @max(self.mask_stride, 256);
            while (new_stride < n_leaves) new_stride *= 2;
            var fresh: std.ArrayList(u64) = .empty;
            errdefer fresh.deinit(gpa);
            try fresh.resize(gpa, n_w * new_stride);
            @memset(fresh.items, 0);
            if (self.synced_leaves > 0) {
                for (0..n_w) |wi| {
                    const old_s: usize = self.mask_stride;
                    const src = self.skip_masks.items[wi * old_s ..][0..self.synced_leaves];
                    const dst = fresh.items[wi * new_stride ..][0..self.synced_leaves];
                    @memcpy(dst, src);
                }
            }
            self.skip_masks.deinit(gpa);
            self.skip_masks = fresh;
            self.mask_stride = new_stride;
        }
        const stride: usize = self.mask_stride;
        for (self.entries, actions, 0..) |e, ca, ai| {
            if (e.watch_idx >= n_w) continue;
            const vbit = @as(u64, 1) << @intCast(schema.slot_var_idx[e.slot]);
            const bit = @as(u64, 1) << @intCast(ai);
            const row_off = @as(usize, e.watch_idx) * stride;
            var lid: u32 = self.synced_leaves;
            while (lid < n_leaves) : (lid += 1) {
                if ((leaves.var_mask_of(lid) & vbit) == 0) continue;
                const v = leaves.val_of(@intCast(lid));
                if (try general_ir.VmExec.eval_dispatch_val_skip(ca, pool, v)) {
                    self.skip_masks.items[row_off + lid] |= bit;
                }
            }
        }
        self.synced_leaves = n_leaves;
    }

    fn sync(
        self: *PackedDispatchTable,
        gpa: std.mem.Allocator,
        pool: *value.ValuePool,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        actions: []const general_ir.CompiledAction,
    ) error{OutOfMemory}!void {
        assert(pool.shared_perm == null);
        assert(self.entries.len == 0 or self.entries.len == actions.len);
        const n_leaves: usize = @min(leaves.count(), 32_768);
        if (n_leaves == 0 or self.entries.len == 0) return;
        if (self.use_masks) return self.sync_masks(gpa, pool, schema, leaves, actions);
        for (self.entries, actions) |*e, ca| {
            if (e.slot >= packed_row.max_flat_slots) continue;
            if (e.allow.items.len >= n_leaves) continue;
            const vbit = @as(u64, 1) << @intCast(schema.slot_var_idx[e.slot]);
            const start = e.allow.items.len;
            try e.allow.ensureTotalCapacity(gpa, n_leaves);
            var lid: usize = start;
            while (lid < n_leaves) : (lid += 1) {
                if ((leaves.var_mask_of(@intCast(lid)) & vbit) == 0) {
                    e.allow.appendAssumeCapacity(1);
                    continue;
                }
                const skip = try general_ir.VmExec.eval_dispatch_val_skip(
                    ca,
                    pool,
                    leaves.val_of(@intCast(lid)),
                );
                e.allow.appendAssumeCapacity(@intFromBool(!skip));
            }
        }
    }

    inline fn active_mask(
        self: *const PackedDispatchTable,
        cur_slots: []const packed_row.LeafId,
        n_actions: usize,
    ) u64 {
        assert(self.use_masks and n_actions <= 64);
        assert(self.skip_masks.items.len == self.watched_slots.items.len * self.mask_stride);
        var active: u64 = if (n_actions == 64)
            std.math.maxInt(u64)
        else
            (@as(u64, 1) << @intCast(n_actions)) - 1;
        const synced = self.synced_leaves;
        const stride: usize = self.mask_stride;
        const masks = self.skip_masks.items;
        for (self.watched_slots.items, 0..) |slot, wi| {
            const lid = cur_slots[slot];
            if (lid < synced) active &= ~masks[wi * stride + lid];
        }
        return active;
    }

    inline fn compute_active_mask(
        self: *const PackedDispatchTable,
        cur_slots: []const packed_row.LeafId,
        n_actions: usize,
    ) u64 {
        assert(n_actions <= 64);
        assert(self.entries.len == 0 or self.entries.len >= n_actions);
        if (self.use_masks) return self.active_mask(cur_slots, n_actions);
        if (self.entries.len == 0) {
            return if (n_actions == 64)
                std.math.maxInt(u64)
            else
                (@as(u64, 1) << @intCast(n_actions)) - 1;
        }
        var active: u64 = 0;
        for (0..n_actions) |ai| {
            if (!self.should_skip(ai, cur_slots)) active |= (@as(u64, 1) << @intCast(ai));
        }
        return active;
    }

    inline fn should_skip(
        self: *const PackedDispatchTable,
        ai: usize,
        cur_slots: []const packed_row.LeafId,
    ) bool {
        assert(self.entries.len == 0 or ai < self.entries.len);
        if (ai >= self.entries.len) return false;
        const e = &self.entries[ai];
        if (e.slot >= cur_slots.len) return false;
        const lid = cur_slots[e.slot];
        return lid < e.allow.items.len and e.allow.items[lid] == 0;
    }
};

const LeafPredEntry = struct {
    clause_idx: u32 = 0,
    var_idx: u16 = 0,
    single_slot: u16 = general_ir.invalid_u16,
    is_2d: bool = false,
    k1: ValueId = none,
    k2: ValueId = none,
    allow: std.ArrayList(u8) = .empty,
};

/// Per-leaf truth cache for value-only `forall_fcn1` / `forall_fcn2` clauses (e.g.
/// `clock[p] <= maxClock`, `Len(network[p][q]) <= 3`), synced on master for lock-free worker reads.
fn node_all_direct_leaves(schema: *const packed_row.PackedSchema, ni: u16) bool {
    assert(schema.active and ni < schema.nodes.len);
    const nd = schema.nodes[ni];
    if (nd.kind == .leaf or nd.kind == .bitset_set or nd.len == 0) return false;
    assert(nd.slot_count >= nd.len);
    if (nd.uniform) return schema.nodes[nd.child_node].kind == .leaf;
    var k: u16 = 0;
    while (k < nd.len) : (k += 1) {
        if (schema.nodes[nd.child_node + k].kind != .leaf) return false;
    }
    return true;
}

const LeafPredCache = struct {
    entries: []LeafPredEntry = &.{},
    clause_to_row: []u16 = &.{},

    const empty: LeafPredCache = .{};
    const unknown: u8 = 0;
    const violated: u8 = 1;
    const hold: u8 = 2;
    const fallback: u8 = 3;

    fn deinit(self: *LeafPredCache, gpa: std.mem.Allocator) void {
        assert(self.entries.len <= std.math.maxInt(u16));
        for (self.entries) |*e| e.allow.deinit(gpa);
        if (self.entries.len > 0) gpa.free(self.entries);
        if (self.clause_to_row.len > 0) gpa.free(self.clause_to_row);
        self.* = .empty;
        assert(self.entries.len == 0);
    }

    fn schema_dom_subset(
        schema: *const packed_row.PackedSchema,
        pool: *value.ValuePool,
        ni: u16,
        dom: ValueId,
    ) error{OutOfMemory}!bool {
        assert(ni < schema.nodes.len and dom != none);
        const nd = schema.nodes[ni];
        assert(nd.kind != .leaf);
        var i: u16 = 0;
        while (i < nd.len) : (i += 1) {
            const kv = schema.slot_key_val(pool, ni, i) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            const m = (packed_row.fast_set_mem(pool, kv, dom) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            }) orelse return false;
            if (!m) return false;
        }
        return true;
    }

    fn init_clauses(
        self: *LeafPredCache,
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        pool: *value.ValuePool,
        clauses: []const general_ir.CompiledInvClause,
        pcode: *const general_ir.PackedCode,
    ) error{OutOfMemory}!void {
        assert(schema.active and self.entries.len == 0);
        if (clauses.len == 0) return;
        const map = try gpa.alloc(u16, clauses.len);
        errdefer gpa.free(map);
        @memset(map, general_ir.invalid_u16);
        var list: std.ArrayList(LeafPredEntry) = .empty;
        errdefer list.deinit(gpa);
        for (clauses, 0..) |cl, ci| {
            if (try try_add_single_slot_clause(gpa, schema, pcode, cl, ci, map, &list)) continue;
            if (!cl.value_only or cl.single_entry == general_ir.invalid_pc) continue;
            if (cl.target_var >= schema.n_vars) continue;
            const root_ni = schema.var_roots[cl.target_var];
            const nd = schema.nodes[root_ni];
            if (nd.kind == .leaf or nd.len == 0) continue;
            if (cl.kind == .forall_fcn1) {
                if (!node_all_direct_leaves(schema, root_ni)) continue;
                if (!try schema_dom_subset(schema, pool, root_ni, cl.dom1)) continue;
                const k1 = schema.slot_key_val(pool, root_ni, 0) catch continue;
                map[ci] = @intCast(list.items.len);
                try list.append(gpa, .{
                    .clause_idx = @intCast(ci),
                    .var_idx = cl.target_var,
                    .is_2d = false,
                    .k1 = k1,
                });
            } else if (cl.kind == .forall_fcn2) {
                if (!nd.uniform or nd.kind == .bitset_set or nd.child_node >= schema.nodes.len) {
                    continue;
                }
                if (!node_all_direct_leaves(schema, nd.child_node)) continue;
                if (!try schema_dom_subset(schema, pool, root_ni, cl.dom1)) continue;
                if (!try schema_dom_subset(schema, pool, nd.child_node, cl.dom2)) continue;
                const k1 = schema.slot_key_val(pool, root_ni, 0) catch continue;
                const k2 = schema.slot_key_val(pool, nd.child_node, 0) catch continue;
                map[ci] = @intCast(list.items.len);
                try list.append(gpa, .{
                    .clause_idx = @intCast(ci),
                    .var_idx = cl.target_var,
                    .is_2d = true,
                    .k1 = k1,
                    .k2 = k2,
                });
            }
        }
        if (list.items.len == 0) {
            gpa.free(map);
            return;
        }
        self.entries = try list.toOwnedSlice(gpa);
        self.clause_to_row = map;
    }

    fn try_add_single_slot_clause(
        gpa: std.mem.Allocator,
        schema: *const packed_row.PackedSchema,
        pcode: *const general_ir.PackedCode,
        cl: general_ir.CompiledInvClause,
        ci: usize,
        map: []u16,
        list: *std.ArrayList(LeafPredEntry),
    ) error{OutOfMemory}!bool {
        assert(schema.active and ci < map.len);
        if (cl.kind != .general or cl.entry == general_ir.invalid_pc) return false;
        if (ci >= pcode.clause_entries.len or ci >= pcode.clause_slot_masks.len) return false;
        if (pcode.clause_entries[ci] == general_ir.invalid_pc) return false;
        if (ci < pcode.clause_type_check.len and
            pcode.clause_type_check[ci] != general_ir.invalid_u16) return false;
        const slot = packed_row.slot_mask_single(pcode.clause_slot_masks[ci]) orelse return false;
        if (slot >= schema.total_slots or schema.slot_is_raw[slot]) return false;
        const vi = schema.slot_var_idx[slot];
        if (vi >= schema.n_vars) return false;
        if (cl.read_cur_mask != (@as(u64, 1) << @intCast(vi))) return false;
        map[ci] = @intCast(list.items.len);
        try list.append(gpa, .{
            .clause_idx = @intCast(ci),
            .var_idx = vi,
            .single_slot = slot,
        });
        return true;
    }

    fn sync(
        self: *LeafPredCache,
        gpa: std.mem.Allocator,
        vm: *general_ir.VmExec,
        env: *ModelEnv,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        pcode: *const general_ir.PackedCode,
        type_cache: *const packed_row.LeafRangeCache,
    ) error{OutOfMemory}!void {
        assert(env.pool.shared_perm == null);
        assert(schema.active);
        const n_leaves: usize = @min(leaves.count(), packed_row.max_leaf_cache_entries);
        if (n_leaves == 0 or self.entries.len == 0) return;
        const err_len = env.pool.err_msg.items.len;
        defer env.pool.restore_err_len(err_len);
        var dummy: [packed_row.max_flat_slots]packed_row.LeafId = @splat(0);
        const slots = dummy[0..schema.total_slots];
        for (self.entries) |*e| {
            if (e.allow.items.len >= n_leaves) continue;
            try sync_pred_entry(
                gpa,
                vm,
                env,
                schema,
                leaves,
                pcode,
                type_cache,
                slots,
                e,
                n_leaves,
            );
        }
    }

    fn sync_pred_entry(
        gpa: std.mem.Allocator,
        vm: *general_ir.VmExec,
        env: *ModelEnv,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        pcode: *const general_ir.PackedCode,
        type_cache: *const packed_row.LeafRangeCache,
        slots: []packed_row.LeafId,
        e: *LeafPredEntry,
        n_leaves: usize,
    ) error{OutOfMemory}!void {
        assert(schema.active and e.allow.items.len < n_leaves);
        const err_len = env.pool.err_msg.items.len;
        const cl = env.compiled.inv_clauses[e.clause_idx];
        const is_single = e.single_slot != general_ir.invalid_u16;
        const use_pc = if (is_single)
            (pcode.code.len > 0 and e.clause_idx < pcode.clause_entries.len and
                pcode.clause_entries[e.clause_idx] != general_ir.invalid_pc)
        else
            (pcode.code.len > 0 and e.clause_idx < pcode.clause_single_entries.len and
                pcode.clause_single_entries[e.clause_idx] != general_ir.invalid_pc);
        const entry = if (is_single)
            (if (use_pc) pcode.clause_entries[e.clause_idx] else cl.entry)
        else if (use_pc)
            pcode.clause_single_entries[e.clause_idx]
        else
            cl.single_entry;
        const st = if (is_single) e.single_slot else schema.var_slot_start[e.var_idx];
        const vbit = @as(u64, 1) << @intCast(e.var_idx);
        const start = e.allow.items.len;
        try e.allow.ensureTotalCapacity(gpa, n_leaves);
        var pctx: general_ir.PackedExecCtx = .{
            .schema = schema,
            .leaves = leaves,
            .cur_slots = slots,
            .code = if (use_pc) pcode.code else null,
            .spans = if (use_pc) pcode.spans else null,
            .rec_entries = if (use_pc) pcode.rec_entries else &.{},
            .bitset_descs = if (use_pc) pcode.bitset_descs else &.{},
            .bitset_masks = if (use_pc) pcode.bitset_masks else &.{},
            .pcode = if (use_pc) pcode else null,
            .type_cache = if (use_pc and pcode.type_sets.len > 0) type_cache else null,
        };
        const locals_buf = [_]ValueId{ e.k1, e.k2 };
        const locals: []const ValueId = if (e.is_2d) locals_buf[0..2] else locals_buf[0..1];
        const check_all = n_leaves <= 512;
        var lid: usize = start;
        while (lid < n_leaves) : (lid += 1) {
            if (!check_all and (leaves.var_mask_of(@intCast(lid)) & vbit) == 0) {
                e.allow.appendAssumeCapacity(unknown);
                continue;
            }
            slots[st] = @intCast(lid);
            const res = if (is_single)
                try vm.eval_bool_packed(&env.compiled, entry, env, &pctx)
            else
                try vm.eval_bool_with_locals(&env.compiled, entry, env, &.{}, &pctx, locals);
            env.pool.restore_err_len(err_len);
            const code: u8 = switch (res) {
                .ok => |b| if (b) hold else violated,
                .fallback, .eval_failed => fallback,
            };
            e.allow.appendAssumeCapacity(code);
        }
        slots[st] = 0;
    }

    inline fn row_of(self: *const LeafPredCache, clause_idx: u32) ?*const LeafPredEntry {
        assert(self.entries.len <= std.math.maxInt(u16));
        if (clause_idx >= self.clause_to_row.len) return null;
        const ri = self.clause_to_row[clause_idx];
        if (ri == general_ir.invalid_u16) return null;
        return &self.entries[ri];
    }

    inline fn query(entry: *const LeafPredEntry, lid: packed_row.LeafId) u8 {
        assert(entry.allow.items.len <= packed_row.max_global_leaves);
        if ((lid & packed_row.local_leaf_bit) != 0) return unknown;
        if (lid >= entry.allow.items.len) return unknown;
        return entry.allow.items[lid];
    }
};

const IncCheckOutcome = enum(u8) { hold, violated, fallback };

inline fn check_leaf_in_range(
    pool: *value.ValuePool,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: ?*const packed_row.WorkerLeafBuf,
    range_cache: ?*const packed_row.LeafRangeCache,
    cl: general_ir.CompiledInvClause,
    lid: packed_row.LeafId,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.range_set != none);
    assert(lid != packed_row.leaf_none);
    if (range_cache) |rc| {
        switch (rc.query(cl.range_cache_idx, lid)) {
            packed_row.LeafRangeCache.is_member => return .hold,
            packed_row.LeafRangeCache.not_member => return .violated,
            packed_row.LeafRangeCache.fallback => return .fallback,
            else => {},
        }
    }
    const lvid = packed_row.WorkerLeafBuf.val_of(leaves, wbuf, lid);
    const m = packed_row.fast_set_mem(pool, lvid, cl.range_set) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return .fallback,
    };
    return if (m) |b| (if (b) .hold else .violated) else .fallback;
}

fn eval_clause_fcn_set_packed(
    pool: *value.ValuePool,
    pctx: *const general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .fcn_set1 or cl.kind == .fcn_set2);
    assert(pctx.schema.active);
    const schema = pctx.schema;
    if (cl.target_var >= schema.n_vars) return .fallback;
    const root_idx = schema.var_roots[cl.target_var];
    const nd = schema.nodes[root_idx];
    if (nd.kind == .leaf or nd.kind == .bitset_set) return .fallback;
    if (cl.kind == .fcn_set1) {
        if (!node_all_direct_leaves(schema, root_idx)) return .fallback;
    } else {
        if (!nd.uniform or nd.child_node >= schema.nodes.len) return .fallback;
        if (!node_all_direct_leaves(schema, nd.child_node)) return .fallback;
    }
    const st = schema.var_slot_start[cl.target_var];
    const cnt = nd.slot_count;
    var off: usize = 0;
    while (off < cnt) : (off += 1) {
        const lid = pctx.cur_slots[st + off];
        if (lid == s_slots[st + off]) continue;
        const r = try check_leaf_in_range(pool, pctx.leaves, pctx.wbuf, range_cache, cl, lid);
        if (r != .hold) return r;
    }
    return .hold;
}

fn range_changed_in_mask(
    cur_slots: []const packed_row.LeafId,
    s_slots: []const packed_row.LeafId,
    off: usize,
    stride: usize,
    cmask: packed_row.SlotMask,
    all_mask: bool,
) bool {
    assert(off + stride <= cur_slots.len);
    assert(cur_slots.len == s_slots.len);
    if (all_mask) {
        return !std.mem.eql(
            packed_row.LeafId,
            cur_slots[off..][0..stride],
            s_slots[off..][0..stride],
        );
    }
    var k: usize = 0;
    while (k < stride) : (k += 1) {
        const si = off + k;
        if (cur_slots[si] != s_slots[si] and packed_row.slot_mask_has(cmask, si)) return true;
    }
    return false;
}

fn var_uniform_stride(schema: *const packed_row.PackedSchema, vi: u16) ?u16 {
    assert(schema.active);
    assert(vi < packed_row.max_vars);
    if (vi >= schema.n_vars) return null;
    const root_idx = schema.var_roots[vi];
    const nd = schema.nodes[root_idx];
    if (node_all_direct_leaves(schema, root_idx)) return 1;
    if (nd.kind != .leaf and nd.kind != .bitset_set and
        nd.uniform and nd.child_node < schema.nodes.len)
    {
        return schema.nodes[nd.child_node].slot_count;
    }
    return null;
}

fn eval_clause_forall1_single_var(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    single_pc: PackedEntryInfo,
    vi: u16,
    dom1: ValueId,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    const schema = pctx.schema;
    assert(schema.active and single_pc.entry != general_ir.invalid_pc);
    const stride = var_uniform_stride(schema, vi) orelse return .fallback;
    const root_idx = schema.var_roots[vi];
    const nd = schema.nodes[root_idx];
    const st = schema.var_slot_start[vi];
    const all_m = packed_row.slot_mask_is_all(cmask);
    var i: u16 = 0;
    while (i < nd.len) : (i += 1) {
        const off: usize = st + @as(usize, i) * stride;
        if (!range_changed_in_mask(pctx.cur_slots, s_slots, off, stride, cmask, all_m)) continue;
        const kvid = schema.slot_key_val(&env.pool, root_idx, i) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        };
        const in_d = (packed_row.fast_set_mem(&env.pool, kvid, dom1) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        }) orelse return .fallback;
        if (!in_d) continue;
        const res = try eval_packed_with_locals(vm, env, pctx, single_pc, &.{kvid});
        switch (res) {
            .ok => |b| if (!b) return .violated,
            .fallback, .eval_failed => return .fallback,
        }
    }
    return .hold;
}

fn push_unique_key(
    pool: *value.ValuePool,
    keys: *[8]ValueId,
    n_keys: *usize,
    kvid: ValueId,
) bool {
    assert(n_keys.* <= keys.len);
    assert(kvid != value.none);
    for (keys[0..n_keys.*]) |pk| {
        if (pk == kvid or (pool.value_eq(pk, kvid) catch false)) return true;
    }
    if (n_keys.* >= keys.len) return false;
    keys[n_keys.*] = kvid;
    n_keys.* += 1;
    return true;
}

fn eval_clause_forall1_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    changed_mask: u64,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_fcn1 and cl.single_entry != general_ir.invalid_pc);
    assert(pctx.schema.active);
    const tmask: u64 = if (cl.target_mask != 0)
        cl.target_mask
    else
        (@as(u64, 1) << @intCast(cl.target_var));
    var rem = changed_mask & tmask;
    if (rem == 0) return .hold;
    const single_pc = packed_clause_single_pc(pctx, clause_id, cl.single_entry);
    if ((rem & (rem - 1)) == 0) {
        return eval_clause_forall1_single_var(
            vm,
            env,
            pctx,
            s_slots,
            single_pc,
            @intCast(@ctz(rem)),
            cl.dom1,
            cmask,
        );
    }
    const schema = pctx.schema;
    const all_m = packed_row.slot_mask_is_all(cmask);
    var keys: [8]ValueId = @splat(value.none);
    var n_keys: usize = 0;
    while (rem != 0) {
        const vi: u16 = @intCast(@ctz(rem));
        rem &= rem - 1;
        const stride = var_uniform_stride(schema, vi) orelse return .fallback;
        const root_idx = schema.var_roots[vi];
        const nd = schema.nodes[root_idx];
        const st = schema.var_slot_start[vi];
        var i: u16 = 0;
        while (i < nd.len) : (i += 1) {
            const off: usize = st + @as(usize, i) * stride;
            if (!range_changed_in_mask(pctx.cur_slots, s_slots, off, stride, cmask, all_m)) {
                continue;
            }
            const kvid = schema.slot_key_val(&env.pool, root_idx, i) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            };
            const in_d = (packed_row.fast_set_mem(&env.pool, kvid, cl.dom1) catch |err|
                return if (err == error.OutOfMemory) error.OutOfMemory else .fallback) orelse
                return .fallback;
            if (!in_d) continue;
            if (!push_unique_key(&env.pool, &keys, &n_keys, kvid)) return .fallback;
        }
    }
    for (keys[0..n_keys]) |kvid| {
        const res = try eval_packed_with_locals(vm, env, pctx, single_pc, &.{kvid});
        switch (res) {
            .ok => |b| if (!b) return .violated,
            .fallback, .eval_failed => return .fallback,
        }
    }
    return .hold;
}

fn collect_dirty_dom_bits(
    schema: *const packed_row.PackedSchema,
    pool: *value.ValuePool,
    cur_slots: []const packed_row.LeafId,
    s_slots: []const packed_row.LeafId,
    vmask: u64,
    dom_set: ValueId,
    cmask: packed_row.SlotMask,
    bits_out: *u32,
) error{OutOfMemory}!bool {
    assert(schema.active and dom_set != none);
    assert(cur_slots.len == s_slots.len);
    const dn = pool.get(dom_set).n;
    assert(dn <= 32);
    const all_m = packed_row.slot_mask_is_all(cmask);
    var bits: u32 = 0;
    var rem = vmask;
    while (rem != 0) {
        const vi: u16 = @intCast(@ctz(rem));
        rem &= rem - 1;
        const stride = var_uniform_stride(schema, vi) orelse return false;
        const root_idx = schema.var_roots[vi];
        const nd = schema.nodes[root_idx];
        const st = schema.var_slot_start[vi];
        var i: u16 = 0;
        while (i < nd.len) : (i += 1) {
            const off: usize = st + @as(usize, i) * stride;
            if (!range_changed_in_mask(cur_slots, s_slots, off, stride, cmask, all_m)) continue;
            const kvid = schema.slot_key_val(pool, root_idx, i) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            var di: u32 = 0;
            while (di < dn) : (di += 1) {
                const dv = pool.kid(dom_set, di);
                const eq = (dv == kvid) or (pool.value_eq(dv, kvid) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                });
                if (eq) {
                    bits |= (@as(u32, 1) << @intCast(di));
                    break;
                }
            }
        }
    }
    bits_out.* = bits;
    return true;
}

fn eval_clause_forall_pair_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    changed_mask: u64,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_pair and cl.single_entry != general_ir.invalid_pc);
    assert(pctx.schema.active and cl.dom1 != none and cl.dom2 != none);
    var dirty1: u32 = 0;
    var dirty2: u32 = 0;
    const ok1 = try collect_dirty_dom_bits(
        pctx.schema,
        &env.pool,
        pctx.cur_slots,
        s_slots,
        changed_mask & cl.target_mask,
        cl.dom1,
        cmask,
        &dirty1,
    );
    if (!ok1) return .fallback;
    const ok2 = try collect_dirty_dom_bits(
        pctx.schema,
        &env.pool,
        pctx.cur_slots,
        s_slots,
        changed_mask & cl.target_mask2,
        cl.dom2,
        cmask,
        &dirty2,
    );
    if (!ok2) return .fallback;
    if (dirty1 == 0 and dirty2 == 0) return .hold;
    const n1 = env.pool.get(cl.dom1).n;
    const n2 = env.pool.get(cl.dom2).n;
    const single_pc = packed_clause_single_pc(pctx, clause_id, cl.single_entry);
    var i: u32 = 0;
    while (i < n1) : (i += 1) {
        const k1 = env.pool.kid(cl.dom1, i);
        if ((dirty1 & (@as(u32, 1) << @intCast(i))) != 0) {
            var j: u32 = 0;
            while (j < n2) : (j += 1) {
                const k2 = env.pool.kid(cl.dom2, j);
                const res = try eval_packed_with_locals(vm, env, pctx, single_pc, &.{ k1, k2 });
                switch (res) {
                    .ok => |b| if (!b) return .violated,
                    .fallback, .eval_failed => return .fallback,
                }
            }
        } else if (dirty2 != 0) {
            var rem = dirty2;
            while (rem != 0) {
                const j: u32 = @intCast(@ctz(rem));
                rem &= rem - 1;
                const k2 = env.pool.kid(cl.dom2, j);
                const res = try eval_packed_with_locals(vm, env, pctx, single_pc, &.{ k1, k2 });
                switch (res) {
                    .ok => |b| if (!b) return .violated,
                    .fallback, .eval_failed => return .fallback,
                }
            }
        }
    }
    return .hold;
}

fn eval_clause_forall2_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_fcn2 and cl.single_entry != general_ir.invalid_pc);
    assert(pctx.schema.active);
    const schema = pctx.schema;
    if (cl.target_var >= schema.n_vars) return .fallback;
    const root_idx = schema.var_roots[cl.target_var];
    const outer = schema.nodes[root_idx];
    if (outer.kind == .leaf or outer.kind == .bitset_set or !outer.uniform or
        outer.child_node >= schema.nodes.len)
    {
        return .fallback;
    }
    const inner = schema.nodes[outer.child_node];
    if (!node_all_direct_leaves(schema, outer.child_node)) return .fallback;
    const st = schema.var_slot_start[cl.target_var];
    const single_pc = packed_clause_single_pc(pctx, clause_id, cl.single_entry);
    var off: u16 = 0;
    while (off < outer.slot_count) : (off += 1) {
        if (pctx.cur_slots[st + off] == s_slots[st + off]) continue;
        const i: u16 = off / inner.len;
        const j: u16 = off % inner.len;
        const k1 = schema.slot_key_val(&env.pool, root_idx, i) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        };
        const d1 = (packed_row.fast_set_mem(&env.pool, k1, cl.dom1) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        }) orelse return .fallback;
        if (!d1) continue;
        const k2 = schema.slot_key_val(&env.pool, outer.child_node, j) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        };
        const d2 = (packed_row.fast_set_mem(&env.pool, k2, cl.dom2) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        }) orelse return .fallback;
        if (!d2) continue;
        const res = try eval_packed_with_locals(vm, env, pctx, single_pc, &.{ k1, k2 });
        switch (res) {
            .ok => |b| if (!b) return .violated,
            .fallback, .eval_failed => return .fallback,
        }
    }
    return .hold;
}

const PackedEntryInfo = struct { entry: u32, use_packed: bool };

inline fn packed_clause_single_pc(
    pctx: *const general_ir.PackedExecCtx,
    clause_id: u32,
    fallback_pc: u32,
) PackedEntryInfo {
    assert(pctx.schema.active and fallback_pc != general_ir.invalid_pc);
    if (pctx.code != null) {
        if (pctx.pcode) |pc| {
            if (clause_id < pc.clause_single_entries.len and
                pc.clause_single_entries[clause_id] != general_ir.invalid_pc)
            {
                return .{ .entry = pc.clause_single_entries[clause_id], .use_packed = true };
            }
        }
    }
    return .{ .entry = fallback_pc, .use_packed = false };
}

fn eval_packed_with_locals(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    pc_info: PackedEntryInfo,
    locals: []const ValueId,
) error{OutOfMemory}!general_ir.EvalBoolResult {
    assert(pctx.schema.active and locals.len <= 2);
    var saved_code: ?[]const general_ir.Inst = null;
    var saved_spans: ?[]const ast.NodeId = null;
    if (!pc_info.use_packed and pctx.code != null) {
        saved_code = pctx.code;
        saved_spans = pctx.spans;
        pctx.code = null;
        pctx.spans = null;
    }
    defer if (saved_code != null) {
        pctx.code = saved_code;
        pctx.spans = saved_spans;
    };
    return vm.eval_bool_with_locals(&env.compiled, pc_info.entry, env, &.{}, pctx, locals);
}

fn eval_clause_cached_pred_packed(
    pctx: *const general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    entry: *const LeafPredEntry,
) IncCheckOutcome {
    assert(pctx.schema.active);
    assert(entry.var_idx < pctx.schema.n_vars);
    const st = pctx.schema.var_slot_start[entry.var_idx];
    const cnt = pctx.schema.var_slot_count[entry.var_idx];
    var off: usize = 0;
    while (off < cnt) : (off += 1) {
        const lid = pctx.cur_slots[st + off];
        if (lid == s_slots[st + off]) continue;
        switch (LeafPredCache.query(entry, lid)) {
            LeafPredCache.hold => {},
            LeafPredCache.violated => return .violated,
            else => return .fallback,
        }
    }
    return .hold;
}

fn eval_clause_packed_type_inc(
    pool: *value.ValuePool,
    pctx: *const general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    clause_id: u32,
) error{OutOfMemory}!IncCheckOutcome {
    assert(pctx.schema.active and s_slots.len == pctx.schema.total_slots);
    const pc = pctx.pcode orelse return .fallback;
    if (clause_id >= pc.clause_type_check.len) return .fallback;
    const cid = pc.clause_type_check[clause_id];
    if (cid == general_ir.invalid_u16) return .fallback;
    const tc = pc.type_checks[cid];
    const base = pctx.schema.var_slot_start[tc.var_idx];
    const slots = pc.type_slots[tc.slot_start..][0..tc.slot_len];
    return switch (try general_ir.eval_packed_type_slots(pctx, pool, base, slots, s_slots)) {
        .hold => .hold,
        .violated => .violated,
        .fallback, .eval_failed => .fallback,
    };
}

fn eval_clause_special_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(pctx.schema.active);
    assert(s_slots.len == pctx.schema.total_slots);
    return switch (cl.kind) {
        .general => try eval_clause_packed_type_inc(&env.pool, pctx, s_slots, clause_id),
        .forall_set_grow => eval_clause_set_grow_packed(
            vm,
            env,
            pctx,
            s_slots,
            changed_mask,
            clause_id,
            cl,
        ),
        .subset_univ => if (pctx.schema.bitset_univ_of_var(cl.target_var)) |univ|
            (if (univ.univ_set == cl.range_set) .hold else .fallback)
        else
            try eval_clause_packed_type_inc(&env.pool, pctx, s_slots, clause_id),
        .fcn_set1, .fcn_set2 => blk: {
            const r = try eval_clause_fcn_set_packed(
                &env.pool,
                pctx,
                s_slots,
                range_cache,
                cl,
            );
            if (r != .fallback) break :blk r;
            break :blk try eval_clause_packed_type_inc(&env.pool, pctx, s_slots, clause_id);
        },
        .forall_pair => blk: {
            if ((changed_mask & cl.other_read_mask) != 0) break :blk .fallback;
            break :blk try eval_clause_forall_pair_packed(
                vm,
                env,
                pctx,
                s_slots,
                clause_id,
                cl,
                changed_mask,
                cmask,
            );
        },
        .forall_fcn1, .forall_fcn2 => eval_clause_forall_packed_dispatch(
            vm,
            env,
            clause_id,
            cl,
            pctx,
            s_slots,
            pred_cache,
            changed_mask,
            cmask,
        ),
    };
}

fn eval_clause_forall_packed_dispatch(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    cmask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_fcn1 or cl.kind == .forall_fcn2);
    assert(pctx.schema.active);
    if ((changed_mask & cl.other_read_mask) != 0) return .fallback;
    const tr = try eval_clause_packed_type_inc(&env.pool, pctx, s_slots, clause_id);
    if (tr != .fallback) return tr;
    if (pred_cache) |pc| {
        if (pc.row_of(clause_id)) |ent| {
            const cr = eval_clause_cached_pred_packed(pctx, s_slots, ent);
            if (cr != .fallback) return cr;
        }
    }
    return if (cl.kind == .forall_fcn1)
        eval_clause_forall1_packed(vm, env, pctx, s_slots, clause_id, cl, changed_mask, cmask)
    else
        eval_clause_forall2_packed(vm, env, pctx, s_slots, clause_id, cl);
}

inline fn eval_clause_general_cached(
    pctx: *const general_ir.PackedExecCtx,
    pred_cache: ?*const LeafPredCache,
    cid: u32,
) IncCheckOutcome {
    assert(pctx.schema.active);
    const pc = pred_cache orelse return .fallback;
    const ent = pc.row_of(cid) orelse return .fallback;
    if (ent.single_slot == general_ir.invalid_u16) return .fallback;
    return switch (LeafPredCache.query(ent, pctx.cur_slots[ent.single_slot])) {
        LeafPredCache.hold => .hold,
        LeafPredCache.violated => .violated,
        else => .fallback,
    };
}

inline fn eval_clause_general_vm(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    cl: general_ir.CompiledInvClause,
    cid: u32,
    cheaps: []const bool,
) error{OutOfMemory}!IncCheckOutcome {
    assert(pctx.schema.active);
    const use_pc = pctx.code != null and pctx.pcode != null and
        cid < pctx.pcode.?.clause_entries.len and
        pctx.pcode.?.clause_entries[cid] != general_ir.invalid_pc;
    const entry = if (use_pc) pctx.pcode.?.clause_entries[cid] else cl.entry;
    var saved_code: ?[]const general_ir.Inst = null;
    var saved_spans: ?[]const ast.NodeId = null;
    if (!use_pc and pctx.code != null) {
        saved_code = pctx.code;
        saved_spans = pctx.spans;
        pctx.code = null;
        pctx.spans = null;
    }
    defer if (saved_code != null) {
        pctx.code = saved_code;
        pctx.spans = saved_spans;
    };
    const res = if (use_pc and cid < cheaps.len and cheaps[cid])
        try vm.eval_bool_packed(&env.compiled, entry, env, pctx)
    else
        try vm.eval_bool_packed_memo(&env.compiled, entry, env, pctx, cl.read_cur_mask);
    return switch (res) {
        .ok => |b| if (b) .hold else .violated,
        .fallback, .eval_failed => .fallback,
    };
}

fn eval_clauses_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    ci: general_ir.CompiledPred,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    range_cache: ?*const packed_row.LeafRangeCache,
    pred_cache: ?*const LeafPredCache,
    changed_mask: u64,
    dirty_mask: packed_row.SlotMask,
) error{OutOfMemory}!IncCheckOutcome {
    assert(ci.clause_len > 0);
    assert(pctx.schema.active);
    const clauses = env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
    const slot_masks = if (pctx.pcode) |pc| pc.clause_slot_masks else &[_]packed_row.SlotMask{};
    const tcs = if (pctx.pcode) |pc| pc.clause_type_check else &[_]u16{};
    const cheaps = if (pctx.pcode) |pc| pc.clause_cheap_jit else &[_]bool{};
    for (clauses, 0..) |cl, c_off| {
        if ((changed_mask & cl.read_cur_mask) == 0) continue;
        const cid = ci.clause_start + @as(u32, @intCast(c_off));
        const cmask = if (cid < slot_masks.len) slot_masks[cid] else packed_row.slot_mask_all;
        if (packed_row.slot_mask_disjoint(dirty_mask, cmask)) continue;
        if (cl.kind == .general) {
            const cr = eval_clause_general_cached(pctx, pred_cache, cid);
            if (cr == .hold) continue;
            if (cr == .violated) return .violated;
        }
        const special: IncCheckOutcome = if (cl.kind == .general and
            (cid >= tcs.len or tcs[cid] == general_ir.invalid_u16))
            .fallback
        else
            try eval_clause_special_packed(
                vm,
                env,
                cid,
                cl,
                pctx,
                s_slots,
                range_cache,
                pred_cache,
                changed_mask,
                cmask,
            );
        if (special == .hold) continue;
        if (special == .violated) return .violated;
        const gr = try eval_clause_general_vm(vm, env, pctx, cl, cid, cheaps);
        if (gr != .hold) return gr;
    }
    return .hold;
}

fn same_unpacked_domain(pool: *const value.ValuePool, a: ValueId, b: ValueId) bool {
    assert(a != none and b != none);
    assert(pool.empty_set != none);
    const ea = pool.get(a);
    const eb = pool.get(b);
    if (ea.tag != eb.tag or ea.n != eb.n) return false;
    return switch (ea.tag) {
        .tuple => true,
        .record => std.mem.eql(u32, pool.kids_slice(a)[0..ea.n], pool.kids_slice(b)[0..eb.n]),
        .fcn => std.mem.eql(u32, pool.kids_slice(a)[0..ea.n], pool.kids_slice(b)[0..eb.n]),
        else => false,
    };
}

inline fn unpacked_val_offset(tag: value.Tag, n: u32) usize {
    assert(tag == .tuple or tag == .record or tag == .fcn);
    assert(n <= std.math.maxInt(u32));
    return if (tag == .tuple) 0 else @intCast(n);
}

fn unpacked_key_val(pool: *value.ValuePool, fvid: ValueId, idx: u32) value.Error!ValueId {
    assert(fvid != none);
    const e = pool.get(fvid);
    assert(idx < e.n);
    return switch (e.tag) {
        .tuple => pool.mk_int(@as(i64, idx) + 1),
        .record => pool.mk_str(pool.kid(fvid, idx)),
        .fcn => pool.kid(fvid, idx),
        else => unreachable,
    };
}

fn eval_clause_1d_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    s_row: []const ValueId,
    t_row: []const ValueId,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .fcn_set1 or cl.kind == .forall_fcn1);
    assert(cl.target_var < t_row.len and s_row.len == t_row.len);
    const pool = &env.pool;
    const sf = s_row[cl.target_var];
    const tf = t_row[cl.target_var];
    if (sf == tf) return .hold;
    if (!same_unpacked_domain(pool, sf, tf)) return .fallback;
    const ef = pool.get(tf);
    const off = unpacked_val_offset(ef.tag, ef.n);
    const sk = pool.kids_slice(sf);
    const tk = pool.kids_slice(tf);
    var i: u32 = 0;
    while (i < ef.n) : (i += 1) {
        const tv = tk[off + i];
        if (tv == sk[off + i]) continue;
        if (cl.kind == .fcn_set1) {
            const m = (packed_row.fast_set_mem(pool, tv, cl.range_set) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            }) orelse return .fallback;
            if (!m) return .violated;
        } else {
            const kv = unpacked_key_val(pool, tf, i) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            };
            const in_d = (packed_row.fast_set_mem(pool, kv, cl.dom1) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            }) orelse return .fallback;
            if (!in_d) continue;
            const res = try vm.eval_bool_with_locals(
                &env.compiled,
                cl.single_entry,
                env,
                t_row,
                null,
                &.{kv},
            );
            switch (res) {
                .ok => |b| if (!b) return .violated,
                .fallback, .eval_failed => return .fallback,
            }
        }
    }
    return .hold;
}

fn eval_clause_2d_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    s_row: []const ValueId,
    t_row: []const ValueId,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .fcn_set2 or cl.kind == .forall_fcn2);
    assert(cl.target_var < t_row.len and s_row.len == t_row.len);
    const pool = &env.pool;
    const sf = s_row[cl.target_var];
    const tf = t_row[cl.target_var];
    if (sf == tf) return .hold;
    if (!same_unpacked_domain(pool, sf, tf)) return .fallback;
    const ef = pool.get(tf);
    const off1 = unpacked_val_offset(ef.tag, ef.n);
    var i: u32 = 0;
    while (i < ef.n) : (i += 1) {
        const s_in = pool.kid(sf, @intCast(off1 + i));
        const t_in = pool.kid(tf, @intCast(off1 + i));
        if (s_in == t_in) continue;
        if (!same_unpacked_domain(pool, s_in, t_in)) return .fallback;
        const r = try eval_clause_2d_inner(vm, env, t_row, cl, tf, i, s_in, t_in);
        if (r != .hold) return r;
    }
    return .hold;
}

fn eval_clause_2d_inner(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    t_row: []const ValueId,
    cl: general_ir.CompiledInvClause,
    tf: ValueId,
    i: u32,
    s_in: ValueId,
    t_in: ValueId,
) error{OutOfMemory}!IncCheckOutcome {
    assert(s_in != none and t_in != none);
    assert(cl.kind == .fcn_set2 or cl.kind == .forall_fcn2);
    const pool = &env.pool;
    const ei = pool.get(t_in);
    const off2 = unpacked_val_offset(ei.tag, ei.n);
    var k1: ValueId = none;
    if (cl.kind == .forall_fcn2) {
        k1 = unpacked_key_val(pool, tf, i) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        };
        const d1 = (packed_row.fast_set_mem(pool, k1, cl.dom1) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        }) orelse return .fallback;
        if (!d1) return .hold;
    }
    var j: u32 = 0;
    while (j < ei.n) : (j += 1) {
        const tv = pool.kid(t_in, @intCast(off2 + j));
        if (tv == pool.kid(s_in, @intCast(off2 + j))) continue;
        if (cl.kind == .fcn_set2) {
            const m = (packed_row.fast_set_mem(pool, tv, cl.range_set) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            }) orelse return .fallback;
            if (!m) return .violated;
        } else {
            const k2 = unpacked_key_val(pool, t_in, j) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            };
            const d2 = (packed_row.fast_set_mem(pool, k2, cl.dom2) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            }) orelse return .fallback;
            if (!d2) continue;
            const res = try vm.eval_bool_with_locals(
                &env.compiled,
                cl.single_entry,
                env,
                t_row,
                null,
                &.{ k1, k2 },
            );
            switch (res) {
                .ok => |b| if (!b) return .violated,
                .fallback, .eval_failed => return .fallback,
            }
        }
    }
    return .hold;
}

fn unpacked_dirty_mask(
    s_row: []const ValueId,
    t_row: []const ValueId,
    pins_action: ?general_ir.CompiledAction,
) u64 {
    assert(s_row.len == t_row.len);
    const base: u64 = if (pins_action) |pa|
        (if (pa.masks_closed) (pa.write_mask | pa.read_nxt_mask) else std.math.maxInt(u64))
    else
        std.math.maxInt(u64);
    assert(s_row.len <= std.math.maxInt(u32));
    if (s_row.len > 64) return base;
    var dirty: u64 = 0;
    for (s_row, t_row, 0..) |sv, tv, v| {
        const bit = @as(u64, 1) << @intCast(v);
        if ((base & bit) != 0 and sv != tv) dirty |= bit;
    }
    return dirty;
}

fn is_sorted_set_subset(
    pool: *value.ValuePool,
    sub_id: ValueId,
    sup_id: ValueId,
) error{OutOfMemory}!?bool {
    assert(sub_id != none and sup_id != none);
    assert(pool.empty_set != none);
    if (sub_id == sup_id) return true;
    const se = pool.get(sub_id);
    const te = pool.get(sup_id);
    if (se.tag != .set_enum or te.tag != .set_enum or se.b != 0 or te.b != 0) return null;
    if (se.n > te.n) return false;
    if (se.n == 0) return true;
    var si: u32 = 0;
    var ti: u32 = 0;
    while (si < se.n and ti < te.n) {
        const sv = pool.kid(sub_id, si);
        const tv = pool.kid(sup_id, ti);
        if (sv == tv) {
            si += 1;
            ti += 1;
            continue;
        }
        const c = pool.value_cmp(sv, tv) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        if (c == .eq) {
            si += 1;
            ti += 1;
        } else if (c == .gt) {
            ti += 1;
        } else {
            return false;
        }
    }
    return si == se.n;
}

fn resolve_packed_leaf_val(
    pctx: *const general_ir.PackedExecCtx,
    lid: packed_row.LeafId,
) ?ValueId {
    assert(pctx.schema.active);
    assert(pctx.leaves.val_ids.items.len == pctx.leaves.val_fps.items.len);
    if (lid == packed_row.leaf_none) return null;
    if ((lid & packed_row.local_leaf_bit) == 0) return pctx.leaves.val_of(lid);
    const wb = pctx.wbuf orelse return null;
    const li: usize = lid & packed_row.leaf_idx_mask;
    if ((lid & packed_row.ephem_leaf_bit) != 0) {
        if (li >= wb.ephem_live_vals.items.len) return null;
        return wb.ephem_live_vals.items[li];
    }
    if (li >= wb.live_epochs.items.len or wb.live_epochs.items[li] != wb.cur_epoch) return null;
    return wb.live_vals.items[li];
}

fn eval_set_grow_elem(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    t_row: []const ValueId,
    pctx: ?*general_ir.PackedExecCtx,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
    elem: ValueId,
) error{OutOfMemory}!IncCheckOutcome {
    assert(elem != none and cl.kind == .forall_set_grow);
    assert(cl.single_entry != general_ir.invalid_pc);
    if (cl.dom1 != none) {
        const excl = (packed_row.fast_set_mem(&env.pool, elem, cl.dom1) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return .fallback,
        }) orelse return .fallback;
        if (excl) return .hold;
    }
    const res = if (pctx) |pc| blk: {
        const info = packed_clause_single_pc(pc, clause_id, cl.single_entry);
        break :blk try eval_packed_with_locals(vm, env, pc, info, &.{elem});
    } else try vm.eval_bool_with_locals(
        &env.compiled,
        cl.single_entry,
        env,
        t_row,
        null,
        &.{elem},
    );
    return switch (res) {
        .ok => |b| if (b) .hold else .violated,
        .fallback, .eval_failed => .fallback,
    };
}

fn eval_set_grow_diff(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    t_row: []const ValueId,
    pctx: ?*general_ir.PackedExecCtx,
    sv: ValueId,
    tv: ValueId,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(sv != none and tv != none);
    assert(cl.kind == .forall_set_grow);
    if (sv == tv) return .hold;
    const pool = &env.pool;
    const se = pool.get(sv);
    const te = pool.get(tv);
    if (se.tag != .set_enum or te.tag != .set_enum or se.b != 0 or te.b != 0) return .fallback;
    if (se.n > te.n) return .fallback;
    var si: u32 = 0;
    var ti: u32 = 0;
    while (ti < te.n) {
        const te_v = pool.kid(tv, ti);
        if (si < se.n) {
            const se_v = pool.kid(sv, si);
            if (se_v == te_v) {
                si += 1;
                ti += 1;
                continue;
            }
            const c = pool.value_cmp(se_v, te_v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return .fallback,
            };
            if (c == .eq) {
                si += 1;
                ti += 1;
                continue;
            }
            if (c == .lt) return .fallback;
        }
        const r = try eval_set_grow_elem(vm, env, t_row, pctx, clause_id, cl, te_v);
        ti += 1;
        if (r != .hold) return r;
    }
    return if (si == se.n) .hold else .fallback;
}

fn eval_clause_set_grow_packed(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    pctx: *general_ir.PackedExecCtx,
    s_slots: []const packed_row.LeafId,
    changed_mask: u64,
    clause_id: u32,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_set_grow);
    assert(pctx.schema.active);
    const schema = pctx.schema;
    if (cl.target_var >= schema.n_vars or schema.var_slot_count[cl.target_var] != 1) {
        return .fallback;
    }
    const tst: usize = schema.var_slot_start[cl.target_var];
    if (schema.slot_is_raw[tst]) return .fallback;
    const pool = &env.pool;
    var om = cl.other_read_mask & changed_mask;
    while (om != 0) {
        const w: usize = @intCast(@ctz(om));
        om &= om - 1;
        if (w >= schema.n_vars or schema.var_slot_count[w] != 1) return .fallback;
        const wst: usize = schema.var_slot_start[w];
        if (schema.slot_is_raw[wst]) return .fallback;
        const sw = resolve_packed_leaf_val(pctx, s_slots[wst]) orelse return .fallback;
        const tw = resolve_packed_leaf_val(pctx, pctx.cur_slots[wst]) orelse return .fallback;
        const ok = (try is_sorted_set_subset(pool, sw, tw)) orelse return .fallback;
        if (!ok) return .fallback;
    }
    if (s_slots[tst] == pctx.cur_slots[tst]) return .hold;
    const sv = resolve_packed_leaf_val(pctx, s_slots[tst]) orelse return .fallback;
    const tv = resolve_packed_leaf_val(pctx, pctx.cur_slots[tst]) orelse return .fallback;
    return eval_set_grow_diff(vm, env, &.{}, pctx, sv, tv, clause_id, cl);
}

fn eval_clause_set_grow_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    s_row: []const ValueId,
    t_row: []const ValueId,
    dirty: u64,
    cl: general_ir.CompiledInvClause,
) error{OutOfMemory}!IncCheckOutcome {
    assert(cl.kind == .forall_set_grow);
    assert(cl.target_var < t_row.len and s_row.len == t_row.len);
    const pool = &env.pool;
    var om = cl.other_read_mask & dirty;
    while (om != 0) {
        const w: usize = @intCast(@ctz(om));
        om &= om - 1;
        if (w >= t_row.len) return .fallback;
        const ok = (try is_sorted_set_subset(pool, s_row[w], t_row[w])) orelse return .fallback;
        if (!ok) return .fallback;
    }
    return eval_set_grow_diff(
        vm,
        env,
        t_row,
        null,
        s_row[cl.target_var],
        t_row[cl.target_var],
        0,
        cl,
    );
}

fn eval_clauses_unpacked(
    vm: *general_ir.VmExec,
    env: *ModelEnv,
    ci: general_ir.CompiledPred,
    s_row: []const ValueId,
    t_row: []const ValueId,
    dirty: u64,
) error{OutOfMemory}!IncCheckOutcome {
    assert(ci.clause_len > 0);
    assert(s_row.len == t_row.len);
    const clauses = env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
    for (clauses) |cl| {
        if ((dirty & cl.read_cur_mask) == 0) continue;
        const special: IncCheckOutcome = switch (cl.kind) {
            .general, .subset_univ, .forall_pair => .fallback,
            .fcn_set1 => try eval_clause_1d_unpacked(vm, env, s_row, t_row, cl),
            .fcn_set2 => try eval_clause_2d_unpacked(vm, env, s_row, t_row, cl),
            .forall_fcn1 => if ((dirty & cl.other_read_mask) == 0 and
                @popCount(cl.target_mask) <= 1)
                try eval_clause_1d_unpacked(vm, env, s_row, t_row, cl)
            else
                .fallback,
            .forall_fcn2 => if ((dirty & cl.other_read_mask) == 0)
                try eval_clause_2d_unpacked(vm, env, s_row, t_row, cl)
            else
                .fallback,
            .forall_set_grow => try eval_clause_set_grow_unpacked(vm, env, s_row, t_row, dirty, cl),
        };
        if (special == .hold) continue;
        if (special == .violated) return .violated;
        const res = try vm.eval_bool_memo(&env.compiled, cl.entry, env, t_row, cl.read_cur_mask);
        switch (res) {
            .ok => |b| if (!b) return .violated,
            .fallback, .eval_failed => return .fallback,
        }
    }
    return .hold;
}

const WorkerThread = if (builtin.target.os.tag == .freestanding) void else std.Thread;

const PoolTask = enum(u8) {
    expand,
    dedup_disk,
    commit_count_packed,
    commit_scatter_packed,
    commit_count_packed_record,
    commit_scatter_record_states,
    commit_scatter_record_edges,
};

fn encode_store_err(err: disk_store.StoreError) u8 {
    assert(err != error.OutOfMemory);
    const code: u8 = switch (err) {
        error.CorruptChunk => 1,
        error.BadMagic => 2,
        error.TruncatedStream => 3,
        error.CorruptData => 4,
        error.SignatureMismatch => 5,
        error.Unsupported => 6,
        error.IoError => 7,
        error.OutOfMemory => unreachable,
    };
    assert(code >= 1 and code <= 7);
    return code;
}

fn decode_store_err(code: u8) disk_store.StoreError {
    assert(code >= 1 and code <= 7);
    return switch (code) {
        1 => error.CorruptChunk,
        2 => error.BadMagic,
        3 => error.TruncatedStream,
        4 => error.CorruptData,
        5 => error.SignatureMismatch,
        6 => error.Unsupported,
        else => error.IoError,
    };
}

const GeneralWorkerPool = struct {
    gpa: std.mem.Allocator,
    workers: []GeneralWorker,
    threads: [max_general_workers - 1]WorkerThread = undefined,
    thread_count: u32 = 0,
    thread_gate: std.atomic.Value(ThreadGate) = .init(.pending),
    start: SpinBarrier,
    done: SpinBarrier,
    stopping: bool = false,
    task: PoolTask = .expand,
    checker: *const Checker = undefined,
    atomic_fps: ?*FpSet128 = null,
    packed_mode: bool = false,
    shape_mismatch_flag: std.atomic.Value(bool) = .init(false),
    mismatch_var_lo: std.atomic.Value(u32) = .init(0),
    mismatch_var_hi: std.atomic.Value(u32) = .init(0),
    level_start: u32 = 0,
    level_end: u32 = 0,
    full_level_end: u32 = 0,
    chunk_size: u32 = 32,
    num_chunks: u32 = 0,
    deadlock: bool = false,
    chunks: std.ArrayList(ChunkMeta) = .empty,
    level_set: AtomicLevelSet = .{},
    next_chunk: std.atomic.Value(u32) = .init(0),
    min_fail_parent: std.atomic.Value(u32) = .init(no_parent),
    need_serial_flag: std.atomic.Value(bool) = .init(false),
    oom_flag: std.atomic.Value(bool) = .init(false),
    dedup_store: ?*const disk_store.DiskFpStore = null,
    dedup_queries: []const disk_store.BatchQuery = &.{},
    dedup_starts: [disk_store.fp_num_partitions + 1]usize = @splat(0),
    dedup_hits: []bool = &.{},
    next_part: std.atomic.Value(u32) = .init(0),
    dedup_err: std.atomic.Value(u8) = .init(0),
    commit_next_packed: []packed_row.LeafId = &.{},
    commit_next_accs: []value.Fp128 = &.{},
    commit_parent: []u32 = &.{},
    commit_step: []u32 = &.{},
    commit_packed_all: ?*packed_row.PackedRowStore = null,
    commit_state_base: u32 = 0,
    commit_lvl: u32 = 0,
    commit_level: []u32 = &.{},
    commit_act: []i32 = &.{},
    commit_edge_to: []u32 = &.{},
    commit_edge_act: []i32 = &.{},
    commit_edge_deg: []u32 = &.{},

    fn create(
        gpa: std.mem.Allocator,
        ck: *const Checker,
        count: u32,
    ) BfsError!*GeneralWorkerPool {
        assert(count >= 1 and count <= max_general_workers);
        assert(ck.env.frozen);
        const pool = try gpa.create(GeneralWorkerPool);
        errdefer gpa.destroy(pool);
        const workers = try gpa.alloc(GeneralWorker, count);
        errdefer gpa.free(workers);
        for (workers) |*w| w.initialized = false;
        pool.* = .{
            .gpa = gpa,
            .workers = workers,
            .start = SpinBarrier.init(count, ck.env.ctx.io),
            .done = SpinBarrier.init(count, ck.env.ctx.io),
        };
        pool.start.spin_limit = worker_spin_limit;
        pool.done.spin_limit = worker_spin_limit;
        errdefer pool.deinit();
        for (pool.workers) |*w| try w.init_in_place(gpa, ck);
        return pool;
    }

    fn ensure_threads(self: *GeneralWorkerPool) BfsError!void {
        assert(self.workers.len >= 1 and self.workers.len <= max_general_workers);
        assert(!self.stopping);
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.workers.len <= 1 or self.thread_count > 0) return;
        try self.start_threads();
    }

    fn deinit(self: *GeneralWorkerPool) void {
        assert(self.workers.len >= 1 and self.workers.len <= max_general_workers);
        self.stop_threads();
        for (self.workers) |*w| w.deinit();
        const gpa = self.gpa;
        self.level_set.deinit(gpa);
        self.chunks.deinit(gpa);
        gpa.free(self.workers);
        gpa.destroy(self);
    }

    fn start_threads(self: *GeneralWorkerPool) BfsError!void {
        assert(self.thread_count == 0);
        assert(self.workers.len >= 1);
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.workers.len == 1) return;
        self.stopping = false;
        self.thread_gate.store(.pending, .monotonic);
        errdefer {
            self.thread_gate.store(.cancelled, .release);
            for (self.threads[0..self.thread_count]) |t| t.join();
            self.thread_count = 0;
        }
        while (self.thread_count + 1 < self.workers.len) : (self.thread_count += 1) {
            const id: u32 = self.thread_count + 1;
            self.threads[self.thread_count] = std.Thread.spawn(
                .{},
                thread_main,
                .{ self, id },
            ) catch return error.OutOfMemory;
        }
        self.thread_gate.store(.running, .release);
    }

    fn stop_threads(self: *GeneralWorkerPool) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        if (self.thread_count == 0) return;
        assert(self.thread_count + 1 == self.workers.len);
        assert(!self.stopping);
        self.stopping = true;
        self.start.wait();
        for (self.threads[0..self.thread_count]) |t| t.join();
        self.thread_count = 0;
    }

    fn dispatch(self: *GeneralWorkerPool, task: PoolTask) void {
        assert(self.workers.len >= 1);
        assert(!self.stopping);
        if (comptime builtin.target.os.tag != .freestanding) {
            assert(self.workers.len == 1 or self.thread_count + 1 == self.workers.len);
        }
        self.task = task;
        if (self.workers.len > 1) {
            self.start.wait();
            self.run_task(0);
            self.done.wait();
        } else {
            self.run_task(0);
        }
    }

    fn thread_main(self: *GeneralWorkerPool, id: u32) void {
        if (comptime builtin.target.os.tag == .freestanding) return;
        assert(id > 0 and id < self.workers.len);
        while (self.thread_gate.load(.acquire) == .pending) std.atomic.spinLoopHint();
        if (self.thread_gate.load(.acquire) == .cancelled) return;
        while (true) {
            self.start.wait();
            if (self.stopping) return;
            self.run_task(id);
            self.done.wait();
        }
    }

    fn run_task(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.workers.len <= max_general_workers);
        switch (self.task) {
            .expand => self.run_worker(id),
            .dedup_disk => self.run_dedup_worker(id),
            .commit_count_packed => self.run_commit_count_packed(id),
            .commit_scatter_packed => self.run_commit_scatter_packed(id),
            .commit_count_packed_record => self.run_commit_count_packed_record(id),
            .commit_scatter_record_states => self.run_commit_scatter_record_states(id),
            .commit_scatter_record_edges => self.run_commit_scatter_record_edges(id),
        }
    }

    fn run_dedup_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const store = self.dedup_store.?;
        const w = &self.workers[id];
        if (w.dedup_scratch == null) {
            w.dedup_scratch = disk_store.LookupScratch.init(w.gpa) catch {
                self.oom_flag.store(true, .release);
                return;
            };
        }
        while (true) {
            if (self.oom_flag.load(.acquire) or self.dedup_err.load(.acquire) != 0) break;
            const pid = self.next_part.fetchAdd(1, .monotonic);
            if (pid >= disk_store.fp_num_partitions) break;
            const s = self.dedup_starts[pid];
            const e = self.dedup_starts[pid + 1];
            if (s == e) continue;
            store.lookup_partition_queries(
                w.gpa,
                @intCast(pid),
                self.dedup_queries[s..e],
                self.dedup_hits,
                &w.dedup_scratch.?,
            ) catch |err| {
                if (err == error.OutOfMemory) {
                    self.oom_flag.store(true, .release);
                } else {
                    _ = self.dedup_err.cmpxchgStrong(0, encode_store_err(err), .acq_rel, .acquire);
                }
                return;
            };
        }
    }

    fn commit_chunk_range(self: *const GeneralWorkerPool, id: u32) struct { s: usize, e: usize } {
        const wcount: usize = self.workers.len;
        const nc: usize = self.chunks.items.len;
        assert(wcount > 0);
        assert(id < wcount);
        const s = (nc * id) / wcount;
        const e = (nc * (id + 1)) / wcount;
        return .{ .s = s, .e = e };
    }

    fn run_commit_count_packed(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const afps = self.atomic_fps.?;
        const rng = self.commit_chunk_range(id);
        const my_w = &self.workers[id];
        for (self.chunks.items[rng.s..rng.e]) |*cm| {
            if (cm.parent_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            var chunk_won: u32 = 0;
            var chunk_gen: u64 = 0;
            for (ps_slice) |pp| {
                chunk_gen += pp.gen_count;
                var fresh: u32 = 0;
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |*ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s) {
                        const pf_slot = w.packed_succs.items[pf_idx].fp_slot;
                        if (pf_slot != no_parent) {
                            @prefetch(&afps.owner_sids[pf_slot], .{
                                .rw = .read,
                                .locality = 1,
                                .cache = .data,
                            });
                            @prefetch(&afps.groups[pf_slot / group_width], .{
                                .rw = .write,
                                .locality = 1,
                                .cache = .data,
                            });
                        }
                    }
                    const slot = ps.fp_slot;
                    assert(slot != no_parent);
                    if (afps.commit_slot_parallel(slot, pp.sid)) {
                        fresh += 1;
                    } else {
                        ps.fp_slot = no_parent;
                    }
                }
                chunk_won += fresh;
                my_w.record_outdeg_local(fresh) catch {
                    self.oom_flag.store(true, .release);
                    return;
                };
            }
            cm.won_count = chunk_won;
            cm.gen_count = chunk_gen;
        }
    }

    fn run_commit_scatter_packed(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const ck = self.checker;
        const stride: usize = ck.packed_schema.total_slots;
        const raw = &ck.packed_schema.slot_is_raw;
        const save_accs = !ck.packed_sym.active;
        const rng = self.commit_chunk_range(id);
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.won_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            var out_idx: usize = cm.dst_offset;
            for (ps_slice) |pp| {
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss) |ps| {
                    if (ps.fp_slot == no_parent) continue;
                    const src = w.staged_packed.items[ps.row_start..][0..stride];
                    const dst = self.commit_next_packed[out_idx * stride ..][0..stride];
                    if (!ps.has_local_leaf) {
                        @memcpy(dst, src);
                    } else {
                        for (src, 0..) |lid, si| {
                            dst[si] = if (!raw[si] and (lid & packed_row.local_leaf_bit) != 0)
                                w.leaf_buf.remap.items[lid & ~packed_row.local_leaf_bit]
                            else
                                lid;
                        }
                    }
                    if (save_accs) self.commit_next_accs[out_idx] = ps.acc;
                    self.commit_parent[out_idx] = pp.sid;
                    self.commit_step[out_idx] = ps.ordinal;
                    out_idx += 1;
                }
            }
            assert(out_idx == cm.dst_offset + cm.won_count);
        }
    }

    fn run_commit_count_packed_record(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const afps = self.atomic_fps.?;
        const rng = self.commit_chunk_range(id);
        const my_w = &self.workers[id];
        for (self.chunks.items[rng.s..rng.e]) |*cm| {
            if (cm.parent_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const end_s = ps_slice[ps_slice.len - 1].succ_start +
                ps_slice[ps_slice.len - 1].succ_len;
            var chunk_won: u32 = 0;
            var chunk_gen: u64 = 0;
            var chunk_edges: u32 = 0;
            for (ps_slice) |pp| {
                chunk_gen += pp.gen_count;
                chunk_edges += pp.old_len + pp.succ_len;
                var fresh: u32 = 0;
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |*ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s) {
                        const pf = w.packed_succs.items[pf_idx];
                        if (pf.row_start != invalid and pf.fp_slot != no_parent) {
                            @prefetch(
                                &afps.owner_sids[pf.fp_slot],
                                .{ .rw = .read, .locality = 1 },
                            );
                            @prefetch(&afps.groups[pf.fp_slot / group_width], .{
                                .rw = .write,
                                .locality = 1,
                            });
                        }
                    }
                    assert(ps.fp_slot != no_parent);
                    if (ps.row_start != invalid and afps.commit_slot_parallel(ps.fp_slot, pp.sid)) {
                        ps.old_id = 1;
                        fresh += 1;
                    }
                }
                chunk_won += fresh;
                my_w.record_outdeg_local(fresh) catch {
                    self.oom_flag.store(true, .release);
                    return;
                };
            }
            cm.won_count = chunk_won;
            cm.gen_count = chunk_gen;
            cm.edge_count = chunk_edges;
        }
    }

    fn run_commit_scatter_record_states(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const ck = self.checker;
        const afps = self.atomic_fps.?;
        const store = self.commit_packed_all.?;
        const stride: usize = ck.packed_schema.total_slots;
        const raw = &ck.packed_schema.slot_is_raw;
        const rng = self.commit_chunk_range(id);
        var tmp: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.won_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            var out_idx: u32 = cm.dst_offset;
            for (ps_slice) |pp| {
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss) |ps| {
                    if (ps.old_id != 1) continue;
                    const new_id = self.commit_state_base + out_idx;
                    const src = w.staged_packed.items[ps.row_start..][0..stride];
                    const row = if (!ps.has_local_leaf) src else blk: {
                        for (src, 0..) |lid, si| {
                            tmp[si] = if (!raw[si] and (lid & packed_row.local_leaf_bit) != 0)
                                w.leaf_buf.remap.items[lid & ~packed_row.local_leaf_bit]
                            else
                                lid;
                        }
                        break :blk tmp[0..stride];
                    };
                    store.write_row(new_id, row);
                    self.commit_next_accs[out_idx] = ps.acc;
                    self.commit_parent[out_idx] = pp.sid;
                    self.commit_level[out_idx] = self.commit_lvl;
                    self.commit_act[out_idx] = ps.ai;
                    afps.ids[ps.fp_slot] = new_id;
                    out_idx += 1;
                }
            }
            assert(out_idx == cm.dst_offset + cm.won_count);
        }
    }

    fn run_commit_scatter_record_edges(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        const afps = self.atomic_fps.?;
        const rng = self.commit_chunk_range(id);
        for (self.chunks.items[rng.s..rng.e]) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &self.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const end_s = ps_slice[ps_slice.len - 1].succ_start +
                ps_slice[ps_slice.len - 1].succ_len;
            var e_idx: usize = cm.edge_offset;
            for (ps_slice) |pp| {
                const olds = w.packed_old_edges.items[pp.old_start..][0..pp.old_len];
                for (olds) |oe| {
                    self.commit_edge_to[e_idx] = oe.to;
                    self.commit_edge_act[e_idx] = oe.ai;
                    e_idx += 1;
                }
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s) {
                        const pf_slot = w.packed_succs.items[pf_idx].fp_slot;
                        @prefetch(&afps.ids[pf_slot], .{ .rw = .read, .locality = 1 });
                    }
                    const dst_id = afps.ids[ps.fp_slot];
                    assert(dst_id >= self.commit_state_base);
                    self.commit_edge_to[e_idx] = dst_id;
                    self.commit_edge_act[e_idx] = ps.ai;
                    e_idx += 1;
                }
                self.commit_edge_deg[pp.sid] = pp.old_len + pp.succ_len;
            }
            assert(e_idx == cm.edge_offset + cm.edge_count);
        }
    }

    fn run_worker_chunk(
        self: *GeneralWorkerPool,
        w: *GeneralWorker,
        ck: *const Checker,
        p_start: u32,
        p_end: u32,
    ) bool {
        assert(p_start <= p_end);
        assert(w.initialized);
        var sid = p_start;
        while (sid < p_end) : (sid += 1) {
            if (sid >= self.min_fail_parent.load(.acquire)) break;
            const ok = (if (self.packed_mode)
                w.process_parent_packed(ck, self.atomic_fps, &self.level_set, sid, self.deadlock)
            else
                w.process_parent(
                    ck,
                    self.atomic_fps,
                    &self.level_set,
                    sid,
                    self.full_level_end,
                    self.deadlock,
                )) catch {
                self.oom_flag.store(true, .release);
                return false;
            };
            if (w.packed_shape_mismatch) {
                const lo: u32 = @truncate(w.packed_mismatch_mask);
                const hi: u32 = @truncate(w.packed_mismatch_mask >> 32);
                _ = self.mismatch_var_lo.fetchOr(lo, .acq_rel);
                _ = self.mismatch_var_hi.fetchOr(hi, .acq_rel);
                self.shape_mismatch_flag.store(true, .release);
                return false;
            }
            if (w.env.pool.need_serial) {
                self.need_serial_flag.store(true, .release);
                return false;
            }
            if (!ok) {
                _ = self.min_fail_parent.fetchMin(sid, .acq_rel);
                break;
            }
        }
        return true;
    }

    fn run_worker(self: *GeneralWorkerPool, id: u32) void {
        assert(id < self.workers.len);
        assert(self.chunk_size > 0);
        const w = &self.workers[id];
        defer w.env.reset_scratch();
        const ck = self.checker;
        while (true) {
            if (self.oom_flag.load(.acquire) or self.need_serial_flag.load(.acquire) or
                self.shape_mismatch_flag.load(.acquire)) break;
            const cid = self.next_chunk.fetchAdd(1, .monotonic);
            if (cid >= self.num_chunks) break;
            const p_start = self.level_start + cid * self.chunk_size;
            const p_end = @min(self.level_end, p_start + self.chunk_size);
            if (p_start >= self.min_fail_parent.load(.acquire)) break;
            const parent_start: u32 = @intCast(w.parents.items.len);
            if (!self.run_worker_chunk(w, ck, p_start, p_end)) return;
            const p_count: u32 = @as(u32, @intCast(w.parents.items.len)) - parent_start;
            self.chunks.items[cid] = .{
                .worker_id = @intCast(id),
                .parent_start = parent_start,
                .parent_count = p_count,
            };
        }
        if (self.atomic_fps) |afps| {
            if (w.local_atomic_ins > 0) {
                _ = afps.atomic_size.fetchAdd(w.local_atomic_ins, .monotonic);
                w.local_atomic_ins = 0;
            }
        }
    }
};

fn maybe_reset_packed_scratch_env(env: *ModelEnv) void {
    assert(env.frozen);
    assert(env.pool.empty_set != none);
    if (env.pool.scratch_count() >= 4096 or
        env.cells.items.len > env.cells_frozen or
        env.scopes.items.len > env.scopes_frozen or
        env.lazy_fns.items.len > env.lazy_frozen or
        env.lazy_state_vals.items.len > env.lazy_vals_frozen or
        env.pool.scratch_lazy_end > 0 or
        env.pool.scratch_rewind_depth > 0 or
        env.pool.err_msg.items.len > 0 or
        env.memo.len > 0 or
        env.scratch_op_memo.len > 0 or
        env.frames.items.len > 0 or
        env.eval_marks.items.len > 0 or
        env.goals.items.len > 0 or
        env.cdot_extra_generated > 0)
    {
        env.reset_scratch();
    }
}

const FastConSlot = struct {
    slot: u16,
    pred_row: u16,
};

const Checker = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    n: u32,
    states: std.ArrayList(ValueId),
    parent: std.ArrayList(u32),
    level: std.ArrayList(u32),
    act: std.ArrayList(i32),
    step: std.ArrayList(u32),
    step_act: std.ArrayList(u16) = .empty,
    frontier: ?Frontier,
    packed_active: bool = false,
    packed_disabled: bool = false,
    allow_packed_record: bool = false,
    pure_state_constraints_only: bool = false,
    fast_constraints_only: bool = false,
    fast_con_slots: []FastConSlot = &.{},
    fast_con_mask: packed_row.SlotMask = packed_row.slot_mask_empty,
    seed_rows: ?[]const ValueId = null,
    max_distinct_cap: u64 = 0,
    hit_distinct_cap: bool = false,
    cancelled: bool = false,
    need_restart_unpacked: bool = false,
    packed_var_max_depth: [packed_row.max_vars]u8 = @splat(packed_row.max_shape_depth),
    packed_mismatch_mask: u64 = 0,
    packed_restarts: u8 = 0,
    packed_schema: packed_row.PackedSchema = .empty,
    packed_leaves: packed_row.PackedLeafPool = .empty,
    packed_all: packed_row.PackedRowStore = .empty,
    record_curr_accs: std.ArrayList(value.Fp128) = .empty,
    record_next_accs: std.ArrayList(value.Fp128) = .empty,
    record_accs_first: u32 = 0,
    packed_rows: std.ArrayList(packed_row.LeafId) = .empty,
    packed_op_cache: packed_row.WorkerOpCache = .{},
    leaf_range_cache: packed_row.LeafRangeCache = .empty,
    packed_type_cache: packed_row.LeafRangeCache = .empty,
    packed_dispatch: PackedDispatchTable = .empty,
    packed_code: general_ir.PackedCode = .empty,
    packed_sym: PackedSymPlan = .{},
    leaf_pred_cache: LeafPredCache = .empty,
    leaf_range_synced: u32 = 0,
    inits: std.ArrayList(u32),
    fps: FpSet128,
    state_accs: std.ArrayList(value.Fp128) = .empty,
    view_keys: std.ArrayList(ValueId) = .empty,
    canon_keys: std.ArrayList(ValueId) = .empty,
    generated: u64,
    init_generated: u64,
    init_distinct: u64,
    depth: u32,
    head: u32,
    outdeg: std.ArrayList(u32),
    outdeg_count: u32,
    outdeg_sum: u64,
    expand_row: std.ArrayList(ValueId),
    record: bool,
    edge_deg: std.ArrayList(u32),
    edge_to: std.ArrayList(u32),
    edge_act: std.ArrayList(i32),
    last_edge_from: u32 = no_parent,
    last_edge_start: usize = 0,
    edge_raw_rows: std.ArrayList(ValueId) = .empty,
    perms: std.ArrayList(PermMap),
    flat_perms: std.ArrayList(FlatPerm) = .empty,
    state_perm: std.ArrayList(u32) = .empty,
    direct_sym: DirectSym = .{},
    rows: std.ArrayList(ValueId),
    acts: std.ArrayList(u32),
    perm_memo: value.EpochMap(u64, ValueId) = .empty,
    perm_work: std.ArrayList(PermFrame) = .empty,
    perm_keys: std.ArrayList(ValueId) = .empty,
    perm_values: std.ArrayList(ValueId) = .empty,
    perm_order: std.ArrayList(u32) = .empty,
    perm_best: std.ArrayList(ValueId) = .empty,
    perm_candidate: std.ArrayList(ValueId) = .empty,
    possible_hits: std.ArrayList(u64) = .empty,
    hooks: ?TemporalHooks = null,
    skip_step_hooks: bool = false,
    next_live_check: u64 = 16384,
    next_live_gen: u64 = 262144,
    cached_level: u32 = 0,
    cached_level_end: u32 = 0,
    last_live_ms: i64 = 0,
    live_interval_ms: i64 = 5_000,
    vm: general_ir.VmExec = .{},
    eval_fallbacks: u64 = 0,
    worker_pool: ?*GeneralWorkerPool = null,
    parallel_disabled: bool = false,
    parallel_min_frontier: u32 = parallel_frontier_min_default,
    por_plan: por.PorPlan = .empty,
    por_ample_commits: u64 = 0,
    por_ords: std.ArrayList(u32) = .empty,
    por_keys: std.ArrayList(StateKey) = .empty,
    disk_writer: ?disk_store.DiskLevelWriter = null,
    disk_reader: ?disk_store.DiskLevelReader = null,
    disk_batch_first: u32 = 0,
    disk_batch_end: u32 = 0,
    disk_written_lvl: u32 = 0,
    disk_reading_lvl: u32 = 0,
    last_ckpt_ms: i64 = 0,
    /// Full model content identity (`content_signature`), set only when checkpointing or
    /// recovering. Part of `model_signature`; never depends on the worker count.
    content_sig: u64 = 0,
    total_distinct: u32 = 0,
    disk_fp: ?disk_store.DiskFpStore = null,
    fp_budget: ?disk_store.FpBudget = null,
    fp_spill_limit: u32 = 0,
    disk_fp_dir: ?[]const u8 = null,
    trace_log: ?disk_store.DiskTraceLog = null,
    dedup_queries: std.ArrayList(disk_store.BatchQuery) = .empty,
    dedup_refs: std.ArrayList(DedupRef) = .empty,
    dedup_hits: std.ArrayList(bool) = .empty,
    spill_buf: std.ArrayList(value.Fp128) = .empty,
    recent_fps: []value.Fp128 = &.{},
    fast_fps: FastFpSet128 = .{},
    fast_fps_active: bool = false,
    fast_fps_blocked: bool = false,
    packed_cur_buf: [packed_row.max_flat_slots]packed_row.LeafId = @splat(0),
    fast_cands: [64]FastPackedCand = undefined,
    dense_cands: [32]DenseCand = undefined,
    batch_sids: [16]u32 = @splat(0),
    batch_accs: [16]value.Fp128 = @splat(value.Fp128.zero),
    batch_succ_start: [16]u32 = @splat(0),
    batch_succ_end: [16]u32 = @splat(0),
    batch_fresh: [16]u32 = @splat(0),
    batch_stutters: [16]u32 = @splat(0),
    packed_inv_read_mask: u64 = std.math.maxInt(u64),
    dense_active: bool = false,
    dense_bits: []u64 = &.{},
    dense_flat_table: []u32 = &.{},
    dense_slot_radix: [64]u16 = @splat(0),
    dense_slot_weight: [64]u32 = @splat(0),
    dense_slot_rc: [64]u16 = @splat(general_ir.invalid_u16),
    dense_rc_elems: [packed_row.max_range_caches][]ValueId = @splat(&.{}),
    dense_ord_rows: [packed_row.max_range_caches]std.ArrayList(u16) = @splat(.empty),

    const DedupRef = struct { worker_id: u16, succ_idx: u32 };
    const recent_fp_len: usize = 2048;
    const recent_fp_mask: usize = recent_fp_len - 1;
    const recent_fp_min_states: u32 = 2048;
    const fast_fp_min_states: u32 = 4096;
    const dense_max_states: u64 = @as(u64, 1) << 28;
    const dense_min_states: u64 = 4096;
    const FastPackedCand = struct {
        k: usize,
        fp: value.Fp128,
        acc: value.Fp128,
        changed_mask: u64,
        parent_idx: u8 = 0,
    };
    const DenseCand = struct {
        k: usize,
        idx: u32,
    };
    const ckpt_format_version: u32 = 2;
    const ckpt_flag_frontier: u8 = 0x01;
    const ckpt_flag_disk_fp: u8 = 0x02;
    const ckpt_flag_trace_log: u8 = 0x04;

    const CkptHeader = struct {
        version: u32,
        sig: u64,
        n_vars: u32,
        flags: u8,
        generated: u64,
        init_generated: u64,
        init_distinct: u64,
        depth: u32,
        head: u32,
        total: u32,
        outdeg_count: u32,
        outdeg_sum: u64,
        fl: u32,
        ff: u32,
        fe: u32,
    };

    const disk_batch_max: u32 = 512;
    const disk_parallel_batch_max: u32 = 4096;
    const disk_parallel_batch_tight: u32 = 2048;
    const disk_batch_arena_cap: usize = 65536;

    const InitFpCfg = struct {
        budget: ?disk_store.FpBudget = null,
        spill_limit: u32 = 0,
        init_cap: u64 = 1 << 12,
        fp_dir: ?[]const u8 = null,
        trace_log: ?disk_store.DiskTraceLog = null,
    };

    fn init_fp_cfg(
        gpa: std.mem.Allocator,
        env: *const ModelEnv,
        opts: types.CheckOptions,
        retain_rows: bool,
        save_ids: bool,
    ) BfsError!InitFpCfg {
        assert(env.frozen);
        const want = !disk_store.is_wasm and opts.store_dir != null and !retain_rows and
            !save_ids and env.ctx.io != null and
            (opts.fp_mem_mib > 0 or opts.fp_spill_threshold > 0);
        if (!want) return .{};
        const budget = disk_store.compute_fp_budget(opts.fp_mem_mib, opts.fp_spill_threshold);
        const init_cap = @max(@as(u64, 64), @min(@as(u64, 1 << 12), budget.hot_cap));
        const tl = disk_store.DiskTraceLog.init(
            gpa,
            env.ctx.io,
            opts.store_dir.?,
            "trace.tgrd",
        ) catch |e| return if (e == error.OutOfMemory) error.OutOfMemory else unreachable;
        assert(budget.hot_limit > 0);
        return .{
            .budget = budget,
            .spill_limit = budget.hot_limit,
            .init_cap = init_cap,
            .fp_dir = opts.store_dir,
            .trace_log = tl,
        };
    }

    fn create(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        opts: types.CheckOptions,
        record: bool,
        keep_rows: bool,
        hooks: ?TemporalHooks,
    ) BfsError!*Checker {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        const ck = try gpa.create(Checker);
        errdefer gpa.destroy(ck);
        try ck.init_in_place(gpa, env, opts, record, keep_rows, hooks);
        return ck;
    }

    fn init(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        opts: types.CheckOptions,
        record: bool,
        keep_rows: bool,
        hooks: ?TemporalHooks,
    ) BfsError!Checker {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        var ck: Checker = undefined;
        try ck.init_in_place(gpa, env, opts, record, keep_rows, hooks);
        return ck;
    }

    fn init_in_place(
        self: *Checker,
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        opts: types.CheckOptions,
        record: bool,
        keep_rows: bool,
        hooks: ?TemporalHooks,
    ) BfsError!void {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        var possible_hits: std.ArrayList(u64) = .empty;
        errdefer possible_hits.deinit(gpa);
        if (env.possible.items.len > 0) {
            try possible_hits.resize(gpa, env.possible.items.len);
            @memset(possible_hits.items, 0);
        }
        var por_plan: por.PorPlan = .empty;
        if (opts.por) por_plan = try por.PorPlan.build(gpa, env, opts);
        errdefer por_plan.deinit(gpa);
        const exact = opts.exact_keys;
        const save_ids = record or exact or hooks != null or por_plan.active();
        const retain_rows = record or keep_rows or exact or hooks != null or
            needs_retained_trace(env);
        var fp_cfg = try init_fp_cfg(gpa, env, opts, retain_rows, save_ids);
        errdefer if (fp_cfg.trace_log) |*tl| tl.deinit(gpa);
        self.* = .{
            .gpa = gpa,
            .env = env,
            .opts = opts,
            .n = env.var_count(),
            .states = .empty,
            .parent = .empty,
            .level = .empty,
            .act = .empty,
            .step = .empty,
            .frontier = if (retain_rows) null else .{},
            .inits = .empty,
            .fps = try FpSet128.init_mode(gpa, fp_cfg.init_cap, save_ids),
            .generated = 0,
            .init_generated = 0,
            .init_distinct = 0,
            .depth = 0,
            .head = 0,
            .outdeg = .empty,
            .outdeg_count = 0,
            .outdeg_sum = 0,
            .expand_row = .empty,
            .record = record,
            .edge_deg = .empty,
            .edge_to = .empty,
            .edge_act = .empty,
            .perms = .empty,
            .rows = .empty,
            .acts = .empty,
            .possible_hits = possible_hits,
            .hooks = hooks,
            .por_plan = por_plan,
            .fp_budget = fp_cfg.budget,
            .fp_spill_limit = fp_cfg.spill_limit,
            .disk_fp_dir = fp_cfg.fp_dir,
            .trace_log = fp_cfg.trace_log,
            .content_sig = if (opts.checkpoint_dir != null or opts.recover_dir != null)
                content_signature(env)
            else
                0,
        };
    }

    fn deinit(self: *Checker) void {
        assert(self.metadata_valid());
        assert(self.head <= self.count());
        const gpa = self.gpa;
        if (self.disk_writer) |*dw| {
            dw.deinit(gpa);
            self.disk_writer = null;
            if (self.opts.store_dir) |d| {
                disk_store.delete_level_file(gpa, self.env.ctx.io, d, self.disk_written_lvl);
            }
        }
        if (self.disk_reader) |*dr| {
            dr.deinit(gpa);
            self.disk_reader = null;
            if (self.opts.store_dir) |d| {
                disk_store.delete_level_file(gpa, self.env.ctx.io, d, self.disk_reading_lvl);
            }
        }
        if (self.disk_fp) |*dfp| {
            dfp.deinit(gpa);
            self.disk_fp = null;
        }
        if (self.trace_log) |*tl| {
            tl.deinit(gpa);
            self.trace_log = null;
        }
        if (self.worker_pool) |pool| pool.deinit();
        if (self.frontier) |*front| front.deinit(self.env, gpa);
        self.por_plan.deinit(gpa);
        self.vm.deinit(gpa);
        inline for (.{
            &self.states,        &self.parent,         &self.level,       &self.act,
            &self.inits,         &self.outdeg,         &self.edge_deg,    &self.edge_to,
            &self.edge_act,      &self.edge_raw_rows,  &self.expand_row,  &self.perm_memo,
            &self.perm_work,     &self.perm_keys,      &self.perm_values, &self.perm_order,
            &self.perm_best,     &self.perm_candidate, &self.step,        &self.step_act,
            &self.possible_hits, &self.state_perm,     &self.state_accs,  &self.view_keys,
            &self.canon_keys,    &self.por_ords,       &self.por_keys,    &self.dedup_queries,
            &self.dedup_refs,    &self.dedup_hits,     &self.spill_buf,
        }) |list| list.deinit(gpa);
        self.direct_sym.deinit(gpa);
        self.rows.deinit(self.env.gpa);
        self.acts.deinit(self.env.gpa);
        for (self.perms.items) |*m| m.deinit(gpa);
        self.perms.deinit(gpa);
        self.flat_perms.deinit(gpa);
        self.leaf_pred_cache.deinit(gpa);
        if (self.fast_con_slots.len > 0) gpa.free(self.fast_con_slots);
        self.packed_sym.deinit(gpa);
        self.packed_code.deinit(gpa);
        self.packed_dispatch.deinit(gpa);
        self.packed_type_cache.deinit(gpa);
        self.leaf_range_cache.deinit(gpa);
        self.packed_schema.deinit(gpa);
        self.packed_leaves.deinit(gpa);
        self.packed_all.deinit(gpa);
        self.record_curr_accs.deinit(gpa);
        self.record_next_accs.deinit(gpa);
        if (self.recent_fps.len > 0) gpa.free(self.recent_fps);
        self.fast_fps.deinit(gpa);
        if (self.dense_bits.len > 0) gpa.free(self.dense_bits);
        if (self.dense_flat_table.len > 0) gpa.free(self.dense_flat_table);
        for (&self.dense_rc_elems) |*sl| if (sl.len > 0) gpa.free(sl.*);
        for (&self.dense_ord_rows) |*r| r.deinit(gpa);
        self.packed_rows.deinit(gpa);
        self.fps.deinit(gpa);
    }

    const eval_view = SharedEval.eval_view;
    const eval_packed_compiled = SharedEval.eval_packed_compiled;
    const eval_compiled_pred = SharedEval.eval_compiled_pred;
    const eval_pred_unpacked_inc = SharedEval.eval_pred_unpacked_inc;
    const all_hold_compiled = SharedEval.all_hold_compiled;
    const expand_one_action = SharedEval.expand_one_action;
    const expand_actions = SharedEval.expand_actions;
    const permuted = SharedEval.permuted;
    const permuted_model_slow = SharedEval.permuted_model_slow;
    const permute = SharedEval.permute;
    const permute_push_children = SharedEval.permute_push_children;
    const permute_build = SharedEval.permute_build;
    const permute_build_fcn = SharedEval.permute_build_fcn;
    const try_perm_lazy = SharedEval.try_perm_lazy;
    const canonical = SharedEval.canonical;
    const canonical_order = SharedEval.canonical_order;

    inline fn metadata_valid(self: *const Checker) bool {
        assert(self.total_distinct <= disk_seen_id);
        assert(self.level.items.len == self.act.items.len);
        if (self.trace_log) |*tl| {
            return self.frontier != null and self.parent.items.len == 0 and
                self.step.items.len == 0 and tl.total_count == self.total_distinct;
        }
        if (self.parent.items.len != self.total_distinct) return false;
        if (self.frontier != null) {
            if (self.por_plan.active() and self.step_act.items.len != self.step.items.len) {
                return false;
            }
            return self.step.items.len + self.init_distinct == self.parent.items.len;
        }
        if (self.packed_active) {
            return self.level.items.len == self.parent.items.len and
                self.packed_all.count == self.parent.items.len;
        }
        return self.level.items.len == self.parent.items.len and
            self.states.items.len == self.parent.items.len * self.n;
    }

    fn count(self: *const Checker) u32 {
        assert(self.metadata_valid());
        assert(self.init_distinct <= self.total_distinct);
        return self.total_distinct;
    }

    fn has_spilled_fps(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        const dfp = self.disk_fp orelse return false;
        return dfp.on_disk_count > 0;
    }

    fn spill_hot_fps(self: *Checker) disk_store.StoreError!void {
        assert(self.fp_spill_limit > 0 and self.fp_budget != null);
        assert(self.disk_fp_dir != null);
        if (self.fps.size == 0) return;
        if (self.disk_fp == null) {
            self.disk_fp = try disk_store.DiskFpStore.init(
                self.gpa,
                self.env.ctx.io,
                self.disk_fp_dir.?,
                self.fp_budget.?,
            );
        }
        self.spill_buf.clearRetainingCapacity();
        try self.fps.collect_all(self.gpa, &self.spill_buf);
        try self.disk_fp.?.spill_unsorted(self.gpa, self.spill_buf.items);
        self.spill_buf.clearRetainingCapacity();
        self.fps.clear();
        assert(self.fps.size == 0);
    }

    fn put_fp(
        self: *Checker,
        fp: value.Fp128,
        id: u32,
        check_disk: bool,
    ) disk_store.StoreError!?u32 {
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        assert(id < disk_seen_id);
        if (self.disk_fp == null) {
            const hit = try self.fps.put(self.gpa, fp, id);
            if (hit != null) return hit;
            if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
                try self.spill_hot_fps();
            }
            return null;
        }
        if (self.fps.get(fp)) |eid| return eid;
        if (check_disk and try self.disk_fp.?.contains(self.gpa, fp)) return 0;
        const dup = try self.fps.put(self.gpa, fp, id);
        assert(dup == null);
        if (self.fp_spill_limit > 0 and self.fps.size >= self.fp_spill_limit) {
            try self.spill_hot_fps();
        }
        return null;
    }

    fn append_trace_rec(
        self: *Checker,
        parent: u32,
        ordinal: u32,
        act: i32,
    ) disk_store.StoreError!void {
        assert(self.total_distinct < disk_seen_id);
        if (self.trace_log) |*tl| {
            const sa: u16 = if (self.por_plan.active() and parent != no_parent)
                @intCast(act)
            else
                0;
            try tl.append(self.gpa, .{ .parent = parent, .ordinal = ordinal, .step_act = sa });
            self.total_distinct += 1;
            assert(tl.total_count == self.total_distinct);
            return;
        }
        self.parent.appendAssumeCapacity(parent);
        if (self.frontier != null and parent != no_parent) {
            self.step.appendAssumeCapacity(ordinal);
            if (self.por_plan.active()) self.step_act.appendAssumeCapacity(@intCast(act));
        }
        self.total_distinct += 1;
        assert(self.parent.items.len == self.total_distinct);
    }

    fn get_trace_rec(self: *const Checker, sid: u32) disk_store.StoreError!disk_store.TraceRec {
        assert(sid < self.count());
        assert(self.metadata_valid());
        if (self.trace_log) |*tl| return tl.get(sid);
        if (self.frontier != null and sid >= self.init_distinct) {
            const slot: usize = @intCast(sid - self.init_distinct);
            return .{
                .parent = self.parent.items[sid],
                .ordinal = self.step.items[slot],
                .step_act = if (self.por_plan.active()) self.step_act.items[slot] else 0,
            };
        }
        return .{ .parent = self.parent.items[sid], .ordinal = 0, .step_act = 0 };
    }

    fn row(self: *const Checker, id: u32) []const ValueId {
        assert(id < self.count());
        var values = self.states.items;
        var index = id;
        if (self.frontier) |*front| {
            assert(id < front.end and id >= front.first);
            if (front.level > 1) {
                values = front.curr_rows.items;
                index -= if (self.disk_reader != null) self.disk_batch_first else front.first;
            }
        }
        const start = @as(usize, index) * self.n;
        assert(start + self.n <= values.len);
        return values[start .. start + self.n];
    }

    fn sync_stats(self: *Checker, lvl: u32) void {
        assert(self.metadata_valid());
        const total = self.count();
        assert(self.head <= total);
        const st = &self.env.ctx.stats;
        st.level = lvl;
        st.distinct = total;
        st.initial = @intCast(self.init_distinct);
        st.generated = @intCast(self.generated);
        st.queue = total - self.head;
        st.diameter = self.depth;
        st.worker = 0;
        st.sim_mode = false;
    }

    // ---------------------------------------------------------------- symmetry

    fn perm_key(gpa: std.mem.Allocator, m: *const PermMap) error{OutOfMemory}![]u8 {
        assert(m.count() > 0);
        assert(m.count() < invalid);
        var pairs: std.ArrayList(u64) = .empty;
        defer pairs.deinit(gpa);
        try pairs.ensureTotalCapacity(gpa, m.count());
        var it = m.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            const v = e.value_ptr.*;
            assert(k != v);
            pairs.appendAssumeCapacity((@as(u64, k) << 32) | v);
        }
        assert(pairs.items.len == m.count());
        std.mem.sort(u64, pairs.items, {}, std.sort.asc(u64));
        const bytes = try gpa.alloc(u8, pairs.items.len * 8);
        for (pairs.items, 0..) |pair, i| {
            std.mem.writeInt(u64, bytes[i * 8 ..][0..8], pair, .little);
        }
        return bytes;
    }

    fn compose_perm(
        gpa: std.mem.Allocator,
        p: *const PermMap,
        g: *const PermMap,
    ) error{OutOfMemory}!PermMap {
        assert(p.count() > 0);
        assert(g.count() > 0);
        var out: PermMap = .empty;
        errdefer out.deinit(gpa);
        var it_p = p.iterator();
        while (it_p.next()) |e| {
            const a = e.key_ptr.*;
            const b = e.value_ptr.*;
            const t = g.get(b) orelse b;
            if (a != t) try out.put(gpa, a, t);
        }
        var it_g = g.iterator();
        while (it_g.next()) |e| {
            const a = e.key_ptr.*;
            const b = e.value_ptr.*;
            if (!p.contains(a) and a != b) try out.put(gpa, a, b);
        }
        return out;
    }

    fn load_perm(gpa: std.mem.Allocator, env: *ModelEnv, f: ValueId) value.Error!PermMap {
        assert(f != none);
        if (!env.pool.is_fcn_like(f)) return env.pool.fail_value(
            "A symmetry permutation is not a function: ",
            f,
            "",
        );
        var m: PermMap = .empty;
        errdefer m.deinit(gpa);
        var j: u32 = 0;
        while (j < env.pool.fcn_len(f)) : (j += 1) {
            const from = try env.pool.fcn_dom_at(f, j);
            const to = env.pool.fcn_val_at(f, j);
            if (env.pool.tag(from) != .model_v or env.pool.tag(to) != .model_v) continue;
            const a = env.pool.str_of(from);
            const b = env.pool.str_of(to);
            if (a != b) try m.put(gpa, a, b);
        }
        assert(m.count() <= env.pool.fcn_len(f));
        return m;
    }

    fn add_unique_perm(
        self: *Checker,
        seen: *std.StringHashMapUnmanaged(void),
        m0: PermMap,
    ) error{OutOfMemory}!void {
        var m = m0;
        assert(self.perms.items.len <= sym_group_max);
        if (m.count() == 0 or self.perms.items.len >= sym_group_max) {
            m.deinit(self.gpa);
            return;
        }
        assert(m.count() > 0);
        errdefer m.deinit(self.gpa);
        const key = try perm_key(self.gpa, &m);
        errdefer self.gpa.free(key);
        const gop = try seen.getOrPut(self.gpa, key);
        if (gop.found_existing) {
            self.gpa.free(key);
            m.deinit(self.gpa);
            return;
        }
        errdefer {
            const removed = seen.remove(key);
            assert(removed);
        }
        try self.perms.append(self.gpa, m);
    }

    fn has_symmetry(self: *const Checker) bool {
        assert(self.perms.items.len <= sym_group_max);
        assert(self.direct_sym.block_count <= max_sym_blocks);
        return self.perms.items.len > 0 or self.direct_sym.active();
    }

    const SymSetNode = struct {
        node: ast.NodeId,
        env: u32,
    };

    fn push_sym_nodes_rev(
        stack: *[32]SymSetNode,
        sp: *usize,
        nodes: []const ast.NodeId,
        env_id: u32,
    ) bool {
        assert(sp.* <= stack.len);
        assert(nodes.len <= std.math.maxInt(u32));
        if (sp.* + nodes.len > stack.len) return false;
        var idx = nodes.len;
        while (idx > 0) {
            idx -= 1;
            stack[sp.*] = .{ .node = nodes[idx], .env = env_id };
            sp.* += 1;
        }
        return true;
    }

    fn extract_direct_perm_sets(
        env: *ModelEnv,
        root: Pred,
        out: *[max_sym_blocks]SymSetNode,
    ) value.Error!?usize {
        assert(root.node != invalid);
        assert(root.env < env.cells.items.len);
        var stack: [32]SymSetNode = undefined;
        var sp: usize = 1;
        stack[0] = .{ .node = root.node, .env = root.env };
        var count_sets: usize = 0;
        var hops: u32 = 0;
        while (sp > 0 and hops < 64) : (hops += 1) {
            sp -= 1;
            const cur = stack[sp];
            const e = env.node(cur.node);
            if (e == .label) {
                if (!push_sym_nodes_rev(&stack, &sp, &.{e.label.body}, cur.env)) return null;
                continue;
            }
            if (e == .if_expr) {
                const cond = env.eval_value(
                    .{ .name = root.name, .node = e.if_expr.cond, .env = cur.env },
                    null,
                    null,
                ) catch return null;
                if (env.pool.tag(cond) != .bool_v) return null;
                const br = if (env.pool.bool_of(cond)) e.if_expr.then_br else e.if_expr.else_br;
                if (!push_sym_nodes_rev(&stack, &sp, &.{br}, cur.env)) return null;
                continue;
            }
            if (e == .op and e.op.kind == .set_enum and e.op.args.len == 0) continue;
            if (e == .op and e.op.kind == .cup) {
                if (!push_sym_nodes_rev(&stack, &sp, env.node_ids(e.op.args), cur.env)) return null;
                continue;
            }
            if (e == .op and e.op.kind == .big_union) {
                const inner = env.node(env.node_ids(e.op.args)[0]);
                if (inner != .op or inner.op.kind != .set_enum) return null;
                if (!push_sym_nodes_rev(&stack, &sp, env.node_ids(inner.op.args), cur.env)) {
                    return null;
                }
                continue;
            }
            if (e == .apply) {
                const args = env.node_ids(e.apply.args);
                const res = env.resolve_ref(
                    e.apply.op_name,
                    e.apply.module_alias,
                    cur.env,
                    args,
                ) catch return null;
                if (res.kind == .builtin and stdlib.table[res.builtin].info.id == .permutations) {
                    if (args.len != 1 or count_sets >= out.len) return null;
                    out[count_sets] = .{ .node = args[0], .env = cur.env };
                    count_sets += 1;
                    continue;
                }
            }
            if (e == .ident or e == .apply) {
                const maybe = env.expand_goal(cur.node, cur.env) catch return null;
                const exp = maybe orelse return null;
                if (!push_sym_nodes_rev(&stack, &sp, &.{exp.node}, exp.env)) return null;
                continue;
            }
            return null;
        }
        return if (sp == 0 and count_sets > 0) count_sets else null;
    }

    fn try_load_direct_sym_ast(self: *Checker, p: Pred) value.Error!bool {
        assert(p.node != invalid);
        assert(!self.direct_sym.active());
        const env = self.env;
        const err_len = env.pool.err_msg.items.len;
        defer env.pool.restore_err_len(err_len);
        var set_nodes: [max_sym_blocks]SymSetNode = undefined;
        const n_sets = (try extract_direct_perm_sets(env, p, &set_nodes)) orelse return false;
        var total_order: u64 = 1;
        var total_elems: usize = 0;
        var seen_strs: std.AutoHashMapUnmanaged(intern.StrId, void) = .empty;
        defer seen_strs.deinit(self.gpa);
        var ok = false;
        defer if (!ok) self.direct_sym.reset();
        var block_buf: [max_sym_elems]intern.StrId = undefined;
        for (set_nodes[0..n_sets]) |sn| {
            const pred: Pred = .{ .name = p.name, .node = sn.node, .env = sn.env };
            const sv = env.eval_value(pred, null, null) catch return false;
            if (!env.pool.is_set(sv)) return false;
            const c = env.pool.elems(sv) catch return false;
            const cnt = env.pool.elem_count(c);
            if (cnt <= 1) continue;
            if (cnt > max_sym_elems or total_elems + cnt > max_sym_elems) return false;
            const first_v = env.pool.elem_at(c, 0);
            for (0..cnt) |k| {
                const elem = env.pool.elem_at(c, @intCast(k));
                if (env.pool.tag(elem) != .model_v) return false;
                if (k > 0) _ = env.pool.value_cmp(first_v, elem) catch return false;
                const sid = env.pool.str_of(elem);
                const gop = try seen_strs.getOrPut(self.gpa, sid);
                if (gop.found_existing) return false;
                block_buf[k] = sid;
            }
            std.mem.sort(intern.StrId, block_buf[0..cnt], {}, std.sort.asc(intern.StrId));
            try self.direct_sym.add_block(self.gpa, block_buf[0..cnt]);
            total_elems += cnt;
            total_order = total_order *| sat_factorial(cnt);
        }
        if (total_order <= direct_sym_threshold or !self.direct_sym.active()) return false;
        ok = true;
        return true;
    }

    fn try_init_direct_from_gens(self: *Checker) value.Error!bool {
        assert(self.perms.items.len > 0);
        assert(!self.direct_sym.active());
        var moved: [max_sym_elems]intern.StrId = undefined;
        var moved_map: std.AutoHashMapUnmanaged(intern.StrId, u8) = .empty;
        defer moved_map.deinit(self.gpa);
        var n_moved: usize = 0;
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            while (it.next()) |e| {
                for ([2]u32{ e.key_ptr.*, e.value_ptr.* }) |s| {
                    if (moved_map.contains(s)) continue;
                    if (n_moved >= max_sym_elems) return false;
                    moved[n_moved] = s;
                    try moved_map.put(self.gpa, s, @intCast(n_moved));
                    n_moved += 1;
                }
            }
        }
        if (n_moved < 2) return false;
        var parent_uf: [max_sym_elems]u8 = undefined;
        for (0..n_moved) |i| parent_uf[i] = @intCast(i);
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            while (it.next()) |e| {
                var a = moved_map.get(e.key_ptr.*).?;
                var b = moved_map.get(e.value_ptr.*).?;
                while (parent_uf[a] != a) a = parent_uf[a];
                while (parent_uf[b] != b) b = parent_uf[b];
                if (a != b) parent_uf[b] = a;
            }
        }
        return self.build_direct_from_orbits(moved[0..n_moved], &moved_map, &parent_uf);
    }

    fn build_direct_from_orbits(
        self: *Checker,
        moved: []const intern.StrId,
        moved_map: *const std.AutoHashMapUnmanaged(intern.StrId, u8),
        parent_uf: *const [max_sym_elems]u8,
    ) value.Error!bool {
        assert(moved.len >= 2 and moved.len <= max_sym_elems);
        assert(!self.direct_sym.active());
        var roots: [max_sym_blocks]u8 = undefined;
        var comp_of: [max_sym_elems]u8 = undefined;
        var comp_sz: [max_sym_blocks]u8 = @splat(0);
        var n_comp: usize = 0;
        for (0..moved.len) |i| {
            var r: u8 = @intCast(i);
            while (parent_uf[r] != r) r = parent_uf[r];
            var found: ?u8 = null;
            for (0..n_comp) |c| if (roots[c] == r) {
                found = @intCast(c);
                break;
            };
            const ci = found orelse blk: {
                if (n_comp >= max_sym_blocks) return false;
                roots[n_comp] = r;
                n_comp += 1;
                break :blk @as(u8, @intCast(n_comp - 1));
            };
            comp_of[i] = ci;
            comp_sz[ci] += 1;
        }
        var comp_gens: [max_sym_blocks]u64 = @splat(0);
        for (self.perms.items) |*pm| {
            var it = pm.iterator();
            const first_c = comp_of[moved_map.get(it.next().?.key_ptr.*).?];
            while (it.next()) |e| {
                if (comp_of[moved_map.get(e.key_ptr.*).?] != first_c) return false;
            }
            comp_gens[first_c] += 1;
        }
        var total_order: u64 = 1;
        for (0..n_comp) |c| {
            if (comp_sz[c] > 10) return false;
            const fac = sat_factorial(comp_sz[c]);
            if (comp_gens[c] != fac - 1) return false;
            total_order = total_order *| fac;
        }
        if (total_order <= direct_sym_threshold) return false;
        errdefer self.direct_sym.reset();
        var buf: [max_sym_elems]intern.StrId = undefined;
        for (0..n_comp) |c| {
            var k: usize = 0;
            for (moved, 0..) |s, i| if (comp_of[i] == c) {
                buf[k] = s;
                k += 1;
            };
            std.mem.sort(intern.StrId, buf[0..k], {}, std.sort.asc(intern.StrId));
            const mv0 = try self.env.pool.mk_model(buf[0]);
            for (buf[1..k]) |s| {
                _ = self.env.pool.value_cmp(mv0, try self.env.pool.mk_model(s)) catch {
                    self.direct_sym.reset();
                    return false;
                };
            }
            try self.direct_sym.add_block(self.gpa, buf[0..k]);
        }
        return true;
    }

    /// SYMMETRY: closes the generator permutations under composition into the symmetry group,
    /// or installs the direct-product stabilizer-chain fast path when `|G| >= 2`.
    fn load_symmetry(self: *Checker) value.Error!void {
        assert(self.metadata_valid());
        const p = self.env.symmetry orelse return;
        const env = self.env;
        if (try self.try_load_direct_sym_ast(p)) {
            env.reset_scratch();
            return;
        }
        env.reset_scratch();
        const set = try env.eval_value(p, null, null);
        const c = try env.pool.elems(set);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = seen.keyIterator();
            while (it.next()) |kp| self.gpa.free(kp.*);
            seen.deinit(self.gpa);
        }
        var k: u32 = 0;
        while (k < env.pool.elem_count(c)) : (k += 1) {
            const m = try load_perm(self.gpa, env, env.pool.elem_at(c, k));
            try self.add_unique_perm(&seen, m);
        }
        if (self.perms.items.len > 0 and try self.try_init_direct_from_gens()) {
            for (self.perms.items) |*m| m.deinit(self.gpa);
            self.perms.clearRetainingCapacity();
            env.reset_scratch();
            return;
        }
        const gen_count = self.perms.items.len;
        var i: usize = 0;
        while (i < self.perms.items.len and self.perms.items.len < sym_group_max) : (i += 1) {
            for (0..gen_count) |j| {
                const comp = try compose_perm(
                    self.gpa,
                    &self.perms.items[i],
                    &self.perms.items[j],
                );
                try self.add_unique_perm(&seen, comp);
                if (self.perms.items.len >= sym_group_max) break;
            }
        }
        assert(self.perms.items.len <= sym_group_max);
        try self.build_flat_perms();
    }

    fn build_flat_perms(self: *Checker) value.Error!void {
        assert(self.perms.items.len <= sym_group_max);
        assert(self.flat_perms.items.len == 0);
        if (self.perms.items.len == 0) return;
        for (self.perms.items) |*m| {
            if (m.count() > max_flat_sym) return;
        }
        try self.flat_perms.ensureTotalCapacity(self.gpa, self.perms.items.len);
        for (self.perms.items) |*m| {
            var fp: FlatPerm = .{};
            var it = m.iterator();
            while (it.next()) |e| {
                const fv = try self.env.pool.mk_model(e.key_ptr.*);
                const tv = try self.env.pool.mk_model(e.value_ptr.*);
                fp.from_id[fp.len] = fv;
                fp.to_id[fp.len] = tv;
                fp.len += 1;
            }
            self.flat_perms.appendAssumeCapacity(fp);
        }
    }

    fn weight(self: *const Checker, v: ValueId) u64 {
        assert(self.metadata_valid());
        assert(v != none);
        return sym_order_weight(&self.env.pool, v);
    }

    const StateKey = struct {
        fp: value.Fp128,
        acc: value.Fp128 = .zero,
        best_perm: u32 = 0,
        view_val: ValueId = none,
        canon_row: []const ValueId = &.{},
    };

    fn exact_keys_active(self: *const Checker) bool {
        assert(self.metadata_valid());
        const active = self.opts.exact_keys;
        assert(!active or self.frontier == null);
        return active;
    }

    fn can_delta_fp(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        const ckpt = self.opts.store_dir != null or self.opts.recover_dir != null or
            self.opts.checkpoint_mins > 0 or self.opts.checkpoint_levels > 0;
        return !ckpt and (self.env.view == null or self.packed_active) and !self.has_symmetry() and
            self.n <= 64;
    }

    fn state_acc(self: *const Checker, id: u32) value.Fp128 {
        assert(id < self.count());
        assert(self.can_delta_fp());
        if (self.frontier) |*front| {
            if (front.level > 1) {
                assert(id >= front.first and id < front.end);
                return front.curr_accs.items[id - front.first];
            }
        } else if (self.packed_active) {
            assert(id >= self.record_accs_first);
            return self.record_curr_accs.items[id - self.record_accs_first];
        }
        return self.state_accs.items[id];
    }

    /// Full 128-bit fingerprint of a state: VIEW and SYMMETRY applied, then u128 sum of var terms.
    fn fingerprint_full(
        self: *Checker,
        r: []const ValueId,
        seed_perm: u32,
    ) value.Error!StateKey {
        assert(r.len == self.n);
        assert(r.len <= std.math.maxInt(u32));
        if (self.direct_sym.active() and !self.exact_keys_active() and
            self.env.view == null and !self.opts.force_zero_fp)
        {
            if (try self.direct_sym.canonical_fp(self, r)) |fp| {
                return .{ .fp = fp };
            }
        }
        var best_perm: u32 = 0;
        const input = if (self.direct_sym.active())
            try self.direct_sym.canonicalize(self, r)
        else if (self.perms.items.len > 0)
            try self.canonical(r, seed_perm, &best_perm)
        else
            r;
        if (self.env.view) |v| {
            const vv = try self.eval_view(v, input);
            const term = var_term128(0, try fingerprint_value(&self.env.pool, vv));
            const fp = if (self.opts.force_zero_fp) value.Fp128.zero else mix128(term);
            return .{ .fp = fp, .best_perm = best_perm, .view_val = vv };
        }
        var acc: value.Fp128 = .zero;
        for (input, 0..) |x, i| {
            const term = var_term128(@intCast(i), try fingerprint_value(&self.env.pool, x));
            acc = fp128_add(acc, term);
        }
        const fp = if (self.opts.force_zero_fp) value.Fp128.zero else mix128(acc);
        return .{
            .fp = fp,
            .acc = acc,
            .best_perm = best_perm,
            .canon_row = if (self.has_symmetry()) input else &.{},
        };
    }

    fn fingerprint_succ(self: *Checker, x: Succ) value.Error!StateKey {
        assert(x.s.len == self.n and x.t.len == self.n);
        assert(x.sid < self.count());
        if (self.can_delta_fp() and !self.opts.force_zero_fp) {
            var changed: u32 = 0;
            for (x.s, x.t) |sv, tv| {
                if (sv != tv) changed += 1;
            }
            if (changed == 0) {
                const acc = self.state_acc(x.sid);
                return .{ .fp = mix128(acc), .acc = acc };
            }
            if (changed * 2 < self.n) {
                var acc = self.state_acc(x.sid);
                for (x.s, x.t, 0..) |sv, tv, idx| {
                    if (sv == tv) continue;
                    const i: u32 = @intCast(idx);
                    const old_t = var_term128(i, try fingerprint_value(&self.env.pool, sv));
                    const new_t = var_term128(i, try fingerprint_value(&self.env.pool, tv));
                    acc = fp128_delta(acc, old_t, new_t);
                }
                return .{ .fp = mix128(acc), .acc = acc };
            }
        }
        if (self.direct_sym.small_m >= 2 and !self.exact_keys_active() and
            self.env.view == null and !self.opts.force_zero_fp)
        {
            if (try self.direct_sym.canonical_fp_small_delta(self, x.sid, x.s, x.t)) |fp| {
                return .{ .fp = fp };
            }
        }
        const seed_perm: u32 = if (self.state_perm.items.len > 0)
            self.state_perm.items[x.sid]
        else
            0;
        return self.fingerprint_full(x.t, seed_perm);
    }

    fn rows_equal(
        pool: *value.ValuePool,
        a: []const ValueId,
        b: []const ValueId,
    ) value.Error!bool {
        assert(a.len == b.len);
        assert(pool.empty_set != none);
        for (a, b) |va, vb| {
            if (va == vb and pool.get(va).deep) continue;
            if (!try pool.value_eq(va, vb)) return false;
        }
        return true;
    }

    fn key_matches_stored(
        self: *Checker,
        r: []const ValueId,
        key: StateKey,
        stored_id: u32,
    ) value.Error!bool {
        assert(stored_id < self.count());
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            assert(stored_id < self.view_keys.items.len);
            return self.env.pool.value_eq(key.view_val, self.view_keys.items[stored_id]);
        }
        if (self.has_symmetry()) {
            const start = @as(usize, stored_id) * self.n;
            assert(start + self.n <= self.canon_keys.items.len);
            const stored = self.canon_keys.items[start..][0..self.n];
            return rows_equal(&self.env.pool, key.canon_row, stored);
        }
        return rows_equal(&self.env.pool, r, self.row(stored_id));
    }

    fn find_existing_exact(
        self: *Checker,
        r: []const ValueId,
        key: StateKey,
    ) value.Error!?u32 {
        assert(self.exact_keys_active());
        assert(r.len == self.n);
        var it = self.fps.probe(key.fp);
        while (it.next()) |stored_id| {
            if (try self.key_matches_stored(r, key, stored_id)) return stored_id;
        }
        return null;
    }

    inline fn fingerprint_value(pool: *value.ValuePool, id: ValueId) value.Error!value.Fp128 {
        assert(id != none);
        assert(pool.empty_set != none);
        const fp = pool.fp_cached(id);
        return if (!fp.is_zero()) fp else try pool.value_fp(id);
    }

    // ---------------------------------------------------------------- predicates

    /// The first violated predicate (index), or null; skips PINS-untouched invariants when valid.
    fn first_false_compiled(
        self: *Checker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        which: *usize,
        s_row: ?[]const ValueId,
        pins_action: ?general_ir.CompiledAction,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        const dirty: u64 = if (nxt == null and s_row != null and !self.opts.continue_on_error)
            unpacked_dirty_mask(s_row.?, cur, pins_action)
        else
            std.math.maxInt(u64);
        for (preds, 0..) |p, k| {
            which.* = k;
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            if (!try self.eval_pred_unpacked_inc(p, cp, cur, nxt, s_row, dirty)) return true;
        }
        return false;
    }

    /// The first violated predicate (index), or null.
    fn first_false(
        self: *Checker,
        preds: []const Pred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        which: *usize,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds, 0..) |p, k| {
            which.* = k;
            if (!try self.env.eval_pred(p, cur, nxt)) return true;
        }
        return false;
    }

    fn store_exact_key(self: *Checker, key: StateKey) value.Error!void {
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            assert(key.view_val != none);
            try self.view_keys.ensureUnusedCapacity(self.gpa, 1);
            const pv = try self.env.pool.promote(key.view_val);
            self.view_keys.appendAssumeCapacity(pv);
            return;
        }
        if (self.has_symmetry()) {
            assert(key.canon_row.len == self.n);
            const before = self.canon_keys.items.len;
            errdefer self.canon_keys.shrinkRetainingCapacity(before);
            try self.canon_keys.ensureUnusedCapacity(self.gpa, self.n);
            for (key.canon_row) |v| {
                self.canon_keys.appendAssumeCapacity(try self.env.pool.promote(v));
            }
        }
    }

    const StateStoreError = value.Error || disk_store.StoreError;

    fn store_state(
        self: *Checker,
        r: []const ValueId,
        parent: u32,
        lvl: u32,
        act: i32,
        ordinal: u32,
        key: StateKey,
    ) StateStoreError!u32 {
        const id = self.count();
        assert(r.len == self.n);
        assert(parent == no_parent or parent < id);
        const save_acc = self.can_delta_fp();
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, 1);
        if (self.perms.items.len > 0) try self.state_perm.ensureUnusedCapacity(self.gpa, 1);
        if (self.exact_keys_active()) try self.store_exact_key(key);
        errdefer if (self.exact_keys_active()) {
            if (self.env.view != null) _ = self.view_keys.pop();
            if (self.env.view == null and self.has_symmetry()) {
                self.canon_keys.shrinkRetainingCapacity(self.canon_keys.items.len - self.n);
            }
        };
        if (self.frontier) |*front| {
            if (parent == no_parent) {
                if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
                try self.store_permanent_row(r);
                if (save_acc) self.state_accs.appendAssumeCapacity(key.acc);
            } else {
                if (self.trace_log == null) {
                    try self.step.ensureUnusedCapacity(self.gpa, 1);
                    if (self.por_plan.active()) try self.step_act.ensureUnusedCapacity(self.gpa, 1);
                }
                if (save_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
                try front.store_row(self.env, self.env.gpa, self.gpa, r);
                if (save_acc) front.next_accs.appendAssumeCapacity(key.acc);
            }
        } else {
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.store_permanent_row(r);
            self.level.appendAssumeCapacity(lvl);
            self.act.appendAssumeCapacity(act);
            if (save_acc) self.state_accs.appendAssumeCapacity(key.acc);
        }
        try self.append_trace_rec(parent, ordinal, act);
        if (parent == no_parent) self.init_distinct += 1;
        if (self.perms.items.len > 0) self.state_perm.appendAssumeCapacity(key.best_perm);
        self.depth = @max(self.depth, lvl);
        assert(self.count() == id + 1);
        return id;
    }

    fn store_permanent_row(self: *Checker, r: []const ValueId) value.Error!void {
        assert(r.len == self.n);
        const before = self.states.items.len;
        assert(before % @max(self.n, 1) == 0);
        errdefer self.states.shrinkRetainingCapacity(before);
        try self.states.ensureUnusedCapacity(self.gpa, r.len);
        const allow_lazy = self.env.view != null;
        for (r) |v| {
            const p = if (allow_lazy)
                try self.env.pool.promote_keep_lazy(v)
            else
                try self.env.pool.promote(v);
            self.states.appendAssumeCapacity(p);
        }
        if (allow_lazy and self.env.lazy_fns.items.len > self.env.lazy_frozen) {
            try self.env.end_persistent();
        }
    }

    // ---------------------------------------------------------------- the search

    const max_packed_restarts: u8 = 8;

    fn run(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(!self.need_restart_unpacked);
        while (true) {
            const f = try self.run_once();
            if (!self.need_restart_unpacked) return f;
            assert(f.message == null and f.periodic_result == null);
            try self.reset_for_retry();
        }
    }

    fn compute_demoted_depths(
        self: *const Checker,
        out: *[packed_row.max_vars]u8,
    ) bool {
        assert(self.packed_active);
        assert(self.packed_restarts <= max_packed_restarts);
        out.* = self.packed_var_max_depth;
        if (self.packed_mismatch_mask == 0 or self.packed_restarts >= max_packed_restarts) {
            return false;
        }
        var mask = self.packed_mismatch_mask;
        var changed = false;
        while (mask != 0) {
            const vi: u16 = @intCast(@ctz(mask));
            mask &= mask - 1;
            if (vi >= self.packed_schema.n_vars) return false;
            const cur_d = self.packed_schema.var_tree_depth(vi);
            if (cur_d == 0) return false;
            const new_d: u8 = cur_d - 1;
            if (new_d < out[vi]) {
                out[vi] = new_d;
                changed = true;
            }
        }
        return changed;
    }

    fn reset_for_retry(self: *Checker) BfsError!void {
        assert(self.need_restart_unpacked);
        assert(!self.packed_disabled);
        var next_depths: [packed_row.max_vars]u8 = undefined;
        const can_demote = self.packed_active and self.compute_demoted_depths(&next_depths);
        var fresh = try Checker.init(
            self.gpa,
            self.env,
            self.opts,
            self.record,
            self.record or self.allow_packed_record,
            self.hooks,
        );
        fresh.allow_packed_record = self.allow_packed_record;
        fresh.seed_rows = self.seed_rows;
        fresh.max_distinct_cap = self.max_distinct_cap;
        fresh.parallel_min_frontier = self.parallel_min_frontier;
        fresh.parallel_disabled = self.parallel_disabled;
        fresh.content_sig = self.content_sig;
        if (can_demote) {
            fresh.packed_var_max_depth = next_depths;
            fresh.packed_restarts = self.packed_restarts + 1;
        } else {
            fresh.packed_disabled = true;
        }
        self.deinit();
        self.* = fresh;
        if (self.env.drivers.items.len == 0) self.env.reset_scratch();
    }

    inline fn effective_deadlock_check(self: *const Checker) bool {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        return self.opts.check_deadlock and self.env.check_deadlock and
            !self.opts.continue_on_error;
    }

    inline fn is_cancelled(self: *const Checker) bool {
        assert(self.env.frozen);
        assert(self.opts.workers >= 1);
        const flag = self.opts.cancel_flag orelse return false;
        return flag.load(.acquire);
    }

    fn should_stop_search(self: *Checker) bool {
        assert(self.env.frozen);
        assert(self.opts.workers >= 1);
        if (self.is_cancelled()) {
            self.cancelled = true;
            return true;
        }
        if (self.max_distinct_cap > 0 and self.count() > self.max_distinct_cap) {
            self.hit_distinct_cap = true;
            return true;
        }
        return self.env.ctx.stop_requested;
    }

    fn run_initial_phase(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        assert(self.head == 0);
        if (self.is_cancelled()) {
            self.cancelled = true;
            return try self.finish_ok();
        }
        if (self.opts.recover_dir) |rdir| {
            if (try self.load_checkpoint(rdir)) |f| return f;
        } else {
            if (try self.initial()) |f| return f;
            if (self.env.init_preds.items.len == 0) return try self.finish_ok();
            if (self.frontier) |*front| front.end = self.count();
            try self.try_init_packed();
        }
        if (self.should_stop_search()) return try self.finish_ok();
        if (self.env.actions.items.len == 0) {
            return .{
                .status = .runtime_error,
                .eval_code = types.eval_code_spec,
                .message = try self.gpa.dupe(
                    u8,
                    "No next state actions defined to generate successor states from.",
                ),
            };
        }
        return null;
    }

    inline fn checkpoint_blocked_for_graph(self: *const Checker) bool {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        return self.record or self.opts.record_graph or self.opts.wants_exact_graph() or
            self.env.live_props.items.len > 0 or self.hooks != null;
    }

    fn validate_checkpoint_config(self: *Checker) error{OutOfMemory}!?Failure {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        const want_save = self.opts.checkpoint_dir != null and
            (self.opts.checkpoint_mins > 0 or self.opts.checkpoint_levels > 0);
        const want_recover = self.opts.recover_dir != null;
        if ((want_save or want_recover) and self.checkpoint_blocked_for_graph()) {
            const msg = if (want_recover)
                "Checkpoint recovery is not supported with temporal/liveness " ++
                    "checking or graph recording."
            else
                "Checkpointing is not supported with temporal/liveness " ++
                    "checking or graph recording.";
            return .{ .status = .config_error, .message = try self.gpa.dupe(u8, msg) };
        }
        return null;
    }

    fn run_once(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(self.head == 0);
        if (try self.validate_checkpoint_config()) |f| return f;
        if (try self.assumptions()) |f| return f;
        if (self.env.possible.items.len > 0) try self.publish_possible();
        self.load_symmetry() catch |err| return self.spec_eval_failure(
            err,
            "Evaluating the symmetry set failed.\n",
            no_parent,
            null,
            -1,
        );
        if (try self.run_initial_phase()) |r| return r;
        self.last_ckpt_ms = self.now_ms();
        self.last_live_ms = self.last_ckpt_ms;
        const deadlock = self.effective_deadlock_check();
        while (self.head < self.count()) {
            if (self.need_restart_unpacked) return self.finish_ok();
            if (self.should_stop_search()) break;
            const lvl = if (self.frontier) |*front| front.level else self.level.items[self.head];
            if (self.opts.dfid_depth > 0 and lvl >= self.opts.dfid_depth) break;
            const level_end = self.current_level_end(lvl);
            if (try self.prepare_disk_state()) |f| return f;
            const batch_end = self.current_batch_end(level_end);
            try self.maybe_compile_jit(batch_end - self.head);
            if (self.can_parallel_level(batch_end - self.head)) {
                const par_f = if (self.packed_active)
                    try self.run_parallel_level_packed(batch_end, level_end, lvl, deadlock)
                else
                    try self.run_parallel_level(batch_end, level_end, lvl, deadlock);
                if (par_f) |f| return f;
                if (self.need_restart_unpacked) return self.finish_ok();
                if (self.head == level_end) {
                    if (try self.maybe_save_checkpoint(lvl)) |f| return f;
                }
                if (try self.maybe_periodic_live()) |f| return f;
                continue;
            }
            if (self.can_fast_serial_batch(level_end)) {
                if (try self.step_serial_packed_batch(lvl, level_end, deadlock)) |f| return f;
                continue;
            }
            if (try self.step_serial_state(lvl, level_end, deadlock)) |f| return f;
        }
        if (self.packed_active) self.env.reset_scratch();
        self.sync_stats(self.depth);
        return self.finish_ok();
    }

    fn active_jit_tried(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        return if (self.packed_active)
            self.packed_code.jit_tried
        else
            self.env.compiled.jit_tried;
    }

    fn fold_worker_interp_steps(self: *Checker, pool: *GeneralWorkerPool) void {
        assert(self.metadata_valid());
        assert(pool.workers.len <= max_general_workers);
        if (self.active_jit_tried()) return;
        for (pool.workers) |*w| {
            self.vm.interp_steps += w.vm.interp_steps;
            w.vm.interp_steps = 0;
        }
    }

    fn maybe_compile_jit(self: *Checker, frontier_len: u32) BfsError!void {
        assert(self.metadata_valid());
        if (comptime !build_options.enable_jit) return;
        if (self.active_jit_tried()) return;
        const jit_step_thresh: u64 = 300_000;
        const jit_state_thresh: u32 = 4096;
        const jit_frontier_thresh: u32 = 1024;
        if (self.vm.interp_steps < jit_step_thresh and
            self.count() < jit_state_thresh and
            frontier_len < jit_frontier_thresh)
        {
            return;
        }
        assert(self.env.frozen);
        if (self.packed_active) {
            try self.packed_code.ensure_jit(
                self.gpa,
                &self.env.compiled,
                &self.env.pool,
                &self.packed_schema,
            );
        } else {
            try self.env.compiled.ensure_jit(self.gpa, &self.env.pool);
        }
    }

    fn step_serial_state(
        self: *Checker,
        lvl: u32,
        level_end: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.head < level_end);
        assert(self.metadata_valid());
        const sid = self.head;
        self.head += 1;
        self.sync_stats(lvl);
        if (self.packed_active) {
            switch (try self.expand_packed(sid, lvl, deadlock)) {
                .ok => {
                    if (self.head == level_end) {
                        self.env.reset_scratch();
                        if (self.frontier) |*front| {
                            front.advance_packed(self.gpa, self.count());
                            self.direct_sym.begin_level();
                        } else {
                            self.advance_record_accs(level_end);
                        }
                    }
                    return self.maybe_periodic_live();
                },
                .failure => |f| return f,
                .fallback_unpacked => return null,
            }
        }
        if (try self.expand(sid, lvl, level_end)) |f| return f;
        if (self.acts.items.len == 0 and deadlock) {
            return .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = sid,
            };
        }
        if (try self.post_expand_step(lvl, level_end)) |f| return f;
        return self.maybe_periodic_live();
    }

    fn post_expand_step(self: *Checker, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(self.metadata_valid());
        assert(self.head <= self.count());
        self.perm_memo.clear();
        const at_level_end = self.head == level_end;
        if (self.frontier) |*front| {
            front.reset_expansion(self.env);
            if (self.disk_frontier_active()) {
                if (at_level_end) {
                    self.disk_advance(front, self.count()) catch |err| {
                        return try self.store_failure("Disk frontier advance failed", err);
                    };
                } else if (front.next_rows.items.len >=
                    @as(usize, disk_batch_max) * @max(self.n, 1))
                {
                    self.disk_flush_next(front) catch |err| {
                        return try self.store_failure("Disk frontier spill failed", err);
                    };
                }
            } else if (at_level_end) {
                try front.advance(self.env, self.gpa, self.count());
                self.direct_sym.begin_level();
            }
        } else {
            self.env.reset_scratch();
        }
        if (at_level_end) {
            if (try self.maybe_save_checkpoint(lvl)) |f| return f;
        }
        return null;
    }

    fn disk_frontier_active(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        return !disk_store.is_wasm and self.opts.store_dir != null and
            self.frontier != null and self.env.ctx.io != null;
    }

    fn now_ms(self: *const Checker) i64 {
        assert(self.metadata_valid());
        if (comptime disk_store.is_wasm) return 0;
        const io = self.env.ctx.io orelse return 0;
        const ns = std.Io.Timestamp.now(io, .awake).nanoseconds;
        assert(ns >= 0);
        return @intCast(@divTrunc(ns, std.time.ns_per_ms));
    }

    fn store_failure(
        self: *Checker,
        context: []const u8,
        err: disk_store.StoreError,
    ) BfsError!Failure {
        assert(context.len > 0);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const msg = try std.fmt.allocPrint(self.gpa, "{s}: {s}.", .{ context, @errorName(err) });
        assert(msg.len > 0);
        return .{ .status = .runtime_error, .message = msg };
    }

    fn prepare_disk_state(self: *Checker) BfsError!?Failure {
        assert(self.head < self.count());
        const front = &(self.frontier orelse return null);
        if (self.disk_reader == null or front.level <= 1) return null;
        if (self.head < self.disk_batch_end) return null;
        self.disk_refill_batch(front) catch |err| {
            return try self.store_failure("Disk frontier read failed", err);
        };
        assert(self.head < self.disk_batch_end);
        return null;
    }

    fn disk_flush_next(self: *Checker, front: *Frontier) disk_store.StoreError!void {
        assert(self.disk_frontier_active());
        if (front.next_rows.items.len == 0) return;
        const dir = self.opts.store_dir.?;
        if (self.disk_writer == null) {
            self.disk_writer = try disk_store.DiskLevelWriter.init(
                self.gpa,
                self.env.ctx.io,
                dir,
                front.level + 1,
            );
            self.disk_written_lvl = front.level + 1;
        }
        const n = self.n;
        const count_rows = if (n == 0) 0 else front.next_rows.items.len / n;
        std.mem.swap(ValueArena, &self.env.pool.arenas[1], &front.next_level_arena);
        defer std.mem.swap(ValueArena, &self.env.pool.arenas[1], &front.next_level_arena);
        var k: usize = 0;
        while (k < count_rows) : (k += 1) {
            const row_sl = front.next_rows.items[k * n .. (k + 1) * n];
            try self.disk_writer.?.append_row(self.gpa, &self.env.pool, row_sl);
        }
        Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
        self.direct_sym.begin_level();
        front.next_has_shallow = false;
        front.next_rows.clearRetainingCapacity();
        front.next_accs.clearRetainingCapacity();
        front.index.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        assert(front.next_rows.items.len == 0);
    }

    fn disk_advance(self: *Checker, front: *Frontier, end: u32) disk_store.StoreError!void {
        assert(self.disk_frontier_active());
        assert(front.end <= end);
        const dir = self.opts.store_dir.?;
        try self.disk_flush_next(front);
        if (self.disk_writer) |*dw| {
            try dw.finish();
            dw.deinit(self.gpa);
            self.disk_writer = null;
        }
        if (self.disk_reader) |*dr| {
            dr.deinit(self.gpa);
            self.disk_reader = null;
            disk_store.delete_level_file(self.gpa, self.env.ctx.io, dir, self.disk_reading_lvl);
        }
        Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
        self.direct_sym.begin_level();
        front.curr_rows.clearRetainingCapacity();
        front.curr_accs.clearRetainingCapacity();
        front.next_accs.clearRetainingCapacity();
        front.shallow.clearRetainingCapacity();
        front.index.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        front.first = front.end;
        front.end = end;
        front.level += 1;
        front.curr_entries = 0;
        front.curr_ids = 0;
        self.disk_batch_first = front.first;
        self.disk_batch_end = front.first;
        if (front.first < front.end) {
            self.disk_reader = try disk_store.DiskLevelReader.init(
                self.gpa,
                self.env.ctx.io,
                dir,
                front.level,
            );
            self.disk_reading_lvl = front.level;
            try self.disk_refill_batch(front);
        }
    }

    fn disk_batch_cap(self: *const Checker) u32 {
        assert(self.metadata_valid());
        assert(disk_batch_max <= disk_parallel_batch_tight);
        if (!self.can_parallel_base()) return disk_batch_max;
        if (self.opts.workers <= 1 and !self.has_spilled_fps()) return disk_batch_max;
        if (self.opts.fp_spill_threshold > 0) return disk_batch_max;
        if (self.opts.fp_mem_mib > 0 and self.opts.fp_mem_mib <= 32) {
            return disk_parallel_batch_tight;
        }
        return disk_parallel_batch_max;
    }

    fn current_batch_end(self: *const Checker, level_end: u32) u32 {
        assert(self.head < level_end and level_end <= self.count());
        if (!self.disk_frontier_active()) {
            if (self.record and self.opts.workers > 1) {
                return @min(level_end, self.head + 16_384);
            }
            if (self.opts.workers > 1 and !self.packed_active) {
                return @min(level_end, self.head + 65_536);
            }
            return level_end;
        }
        const front = &(self.frontier.?);
        if (front.level > 1 and self.disk_reader != null) {
            assert(self.head >= self.disk_batch_first and self.head < self.disk_batch_end);
            return @min(level_end, self.disk_batch_end);
        }
        return @min(level_end, self.head + self.disk_batch_cap());
    }

    fn disk_refill_batch(self: *Checker, front: *Frontier) disk_store.StoreError!void {
        assert(self.disk_reader != null);
        assert(self.head < front.end);
        const arena = &self.env.pool.arenas[1];
        Frontier.release_arena(arena, self.env.gpa);
        self.direct_sym.begin_level();
        front.curr_rows.clearRetainingCapacity();
        front.shallow.clearRetainingCapacity();
        front.curr_remap.clear();
        front.temp_remap.clear();
        try self.expand_row.resize(self.gpa, self.n);
        var loaded: u32 = 0;
        const limit = @min(self.disk_batch_cap(), front.end - self.head);
        while (loaded < limit) : (loaded += 1) {
            if (loaded >= 64 and arena.entries.items.len >= disk_batch_arena_cap) break;
            const ok = try self.disk_reader.?.next_row(
                self.gpa,
                &self.env.pool,
                self.n,
                self.expand_row.items,
            );
            if (!ok) return error.TruncatedStream;
            try front.curr_rows.appendSlice(self.gpa, self.expand_row.items);
        }
        try self.index_frontier_arena(front);
        self.disk_batch_first = self.head;
        self.disk_batch_end = self.head + loaded;
        assert(loaded > 0 and loaded <= limit);
    }

    fn index_frontier_arena(self: *Checker, front: *Frontier) error{OutOfMemory}!void {
        const arena = &self.env.pool.arenas[1];
        assert(arena.entries.items.len == arena.fps.items.len);
        front.curr_entries = arena.entries.items.len;
        front.curr_ids = arena.ids.items.len;
        front.shallow.clearRetainingCapacity();
        for (arena.entries.items, 0..) |e, slot_i| {
            if (!e.deep or !e.prep) {
                try front.shallow.append(self.gpa, .{
                    .slot = @intCast(slot_i),
                    .deep = e.deep,
                    .prep = e.prep,
                });
            }
        }
        assert(front.curr_entries == arena.entries.items.len);
    }

    fn model_signature(self: *const Checker) u64 {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        var h = std.hash.Wyhash.init(0x7469_6765_725f_636b);
        const hdr_vals: [4]u32 = .{
            self.n,
            @intCast(self.env.init_preds.items.len),
            @intCast(self.env.actions.items.len),
            @intCast(self.env.invariants.items.len),
        };
        var u32_buf: [4]u8 = undefined;
        for (hdr_vals) |v| {
            std.mem.writeInt(u32, &u32_buf, v, .little);
            h.update(&u32_buf);
        }
        for (self.env.vars.items) |v| {
            h.update(self.env.name_text(v));
            h.update(&.{0});
        }
        const flags: u8 = (@as(u8, @intFromBool(self.has_symmetry())) << 0) |
            (@as(u8, @intFromBool(self.env.view != null)) << 1) |
            (@as(u8, @intFromBool(self.por_plan.active())) << 2) |
            (@as(u8, @intFromBool(self.frontier != null)) << 3) |
            (@as(u8, @intFromBool(self.opts.check_deadlock)) << 4) |
            (@as(u8, @intFromBool(self.env.check_deadlock)) << 5) |
            (@as(u8, @intFromBool(self.effective_deadlock_check())) << 6) |
            (@as(u8, @intFromBool(self.opts.continue_on_error)) << 7);
        const extra: u8 = (@as(u8, @intFromBool(self.exact_keys_active())) << 0) |
            (@as(u8, @intFromBool(self.opts.force_zero_fp)) << 1) |
            (@as(u8, @intFromBool(self.opts.sim_seed_set)) << 2);
        h.update(&.{ flags, extra, self.opts.fp_index });
        var u64_buf: [8]u8 = undefined;
        for ([3]u64{ self.opts.sim_seed, self.opts.sim_aril, self.content_sig }) |v| {
            std.mem.writeInt(u64, &u64_buf, v, .little);
            h.update(&u64_buf);
        }
        return h.final();
    }

    fn maybe_save_checkpoint(self: *Checker, completed_lvl: u32) BfsError!?Failure {
        assert(self.metadata_valid());
        if (comptime disk_store.is_wasm) return null;
        const dir = self.opts.checkpoint_dir orelse return null;
        if (self.env.ctx.io == null) return null;
        var due = false;
        if (self.opts.checkpoint_levels > 0 and completed_lvl % self.opts.checkpoint_levels == 0) {
            due = true;
        }
        const now = self.now_ms();
        if (self.opts.checkpoint_mins > 0) {
            const iv_ms: i64 = @as(i64, self.opts.checkpoint_mins) * 60_000;
            if (now - self.last_ckpt_ms >= iv_ms) due = true;
        }
        if (!due) return null;
        self.save_checkpoint(dir) catch |err| {
            return try self.store_failure("Checkpoint write failed", err);
        };
        self.last_ckpt_ms = now;
        assert(self.last_ckpt_ms >= 0);
        return null;
    }

    fn save_checkpoint(self: *Checker, dir: []const u8) disk_store.StoreError!void {
        assert(dir.len > 0);
        assert(self.metadata_valid());
        if (self.checkpoint_blocked_for_graph()) return error.Unsupported;
        if (self.disk_fp) |*dfp| {
            if (dfp.on_disk_count > 0) try dfp.save_checkpoint(self.gpa, dir);
        }
        if (self.trace_log) |*tl| {
            try tl.write_checkpoint_snapshot(self.gpa, dir, "ckpt_trace.tgrd");
        }
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(self.gpa);
        try self.encode_ckpt_header(&out);
        try self.encode_ckpt_meta(&out);
        try self.encode_ckpt_fps(&out);
        try self.encode_ckpt_states(&out);
        try disk_store.write_atomic_file(
            self.gpa,
            self.env.ctx.io,
            dir,
            "checkpoint.tgrd",
            .checkpoint,
            out.items,
        );
    }

    fn encode_ckpt_header(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.metadata_valid());
        const gpa = self.gpa;
        var flags: u8 = 0;
        if (self.frontier != null) flags |= ckpt_flag_frontier;
        if (self.has_spilled_fps()) flags |= ckpt_flag_disk_fp;
        if (self.trace_log != null) flags |= ckpt_flag_trace_log;
        try disk_store.put_u32(gpa, out, ckpt_format_version);
        try disk_store.put_u64(gpa, out, self.model_signature());
        try disk_store.put_u32(gpa, out, self.n);
        try disk_store.put_u8(gpa, out, flags);
        try disk_store.put_u64(gpa, out, self.generated);
        try disk_store.put_u64(gpa, out, self.init_generated);
        try disk_store.put_u64(gpa, out, self.init_distinct);
        try disk_store.put_u32(gpa, out, self.depth);
        try disk_store.put_u32(gpa, out, self.head);
        try disk_store.put_u32(gpa, out, self.count());
        try disk_store.put_u32(gpa, out, self.outdeg_count);
        try disk_store.put_u64(gpa, out, self.outdeg_sum);
        const fl: u32 = if (self.frontier) |*fr| fr.level else 0;
        const ff: u32 = if (self.frontier) |*fr| fr.first else 0;
        const fe: u32 = if (self.frontier) |*fr| fr.end else 0;
        try disk_store.put_u32(gpa, out, fl);
        try disk_store.put_u32(gpa, out, ff);
        try disk_store.put_u32(gpa, out, fe);
        assert(out.items.len > 0);
    }

    fn encode_ckpt_meta(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.metadata_valid());
        const gpa = self.gpa;
        if (self.trace_log == null) {
            for (self.parent.items) |p| try disk_store.put_u32(gpa, out, p);
            if (self.frontier != null) {
                try disk_store.put_u32(gpa, out, @intCast(self.step.items.len));
                for (self.step.items) |s| try disk_store.put_u32(gpa, out, s);
                try disk_store.put_u32(gpa, out, @intCast(self.step_act.items.len));
                for (self.step_act.items) |sa| try disk_store.put_u32(gpa, out, sa);
            } else {
                for (self.level.items) |l| try disk_store.put_u32(gpa, out, l);
                for (self.act.items) |a| try disk_store.put_i32(gpa, out, a);
            }
        }
        try disk_store.put_u32(gpa, out, @intCast(self.state_perm.items.len));
        for (self.state_perm.items) |sp| try disk_store.put_u32(gpa, out, sp);
        try disk_store.put_u32(gpa, out, @intCast(self.outdeg.items.len));
        for (self.outdeg.items) |od| try disk_store.put_u32(gpa, out, od);
        assert(out.items.len > 0);
    }

    fn encode_ckpt_fps(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        const gpa = self.gpa;
        const has_ids = self.fps.ids.len != 0;
        try disk_store.put_u32(gpa, out, @intCast(self.fps.size));
        try disk_store.put_u8(gpa, out, @intFromBool(has_ids));
        var written: usize = 0;
        for (self.fps.groups, 0..) |*grp, g| {
            for (0..group_width) |lane| {
                if (grp.ctrl[lane] == 0) continue;
                try disk_store.put_u64(gpa, out, grp.fps[lane].lo);
                try disk_store.put_u64(gpa, out, grp.fps[lane].hi);
                if (has_ids) {
                    const sid = self.fps.ids[g * group_width + lane];
                    try disk_store.put_u32(gpa, out, sid);
                }
                written += 1;
            }
        }
        assert(written == self.fps.size);
    }

    fn encode_ckpt_states(self: *Checker, out: *std.ArrayList(u8)) disk_store.StoreError!void {
        assert(self.metadata_valid());
        const n = self.n;
        const gpa = self.gpa;
        // Initial states (always permanent in self.states).
        var i: usize = 0;
        while (i < self.init_distinct) : (i += 1) {
            const r = self.states.items[i * n .. (i + 1) * n];
            try disk_store.encode_row(gpa, &self.env.pool, r, out);
        }
        if (self.frontier) |*front| {
            if (front.level <= 1 or self.head >= front.end) return;
            const want_rows = front.end - self.head;
            if (self.disk_reader != null) {
                var tmp_rd = try disk_store.DiskLevelReader.init(
                    gpa,
                    self.env.ctx.io,
                    self.opts.store_dir.?,
                    front.level,
                );
                defer tmp_rd.deinit(gpa);
                var dec_arena: ValueArena = .{};
                std.mem.swap(ValueArena, &dec_arena, &self.env.pool.arenas[1]);
                defer {
                    Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
                    self.direct_sym.begin_level();
                    std.mem.swap(ValueArena, &dec_arena, &self.env.pool.arenas[1]);
                }
                const row_buf = try gpa.alloc(ValueId, n);
                defer gpa.free(row_buf);
                var idx: u32 = front.first;
                while (idx < front.end) : (idx += 1) {
                    const ok = try tmp_rd.next_row(gpa, &self.env.pool, n, row_buf);
                    if (!ok) return error.TruncatedStream;
                    if (idx >= self.head) {
                        try disk_store.encode_row(gpa, &self.env.pool, row_buf, out);
                    }
                    Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
                    self.direct_sym.begin_level();
                }
            } else {
                var k: usize = 0;
                while (k < want_rows) : (k += 1) {
                    const r = front.curr_rows.items[(self.head - front.first + k) * n ..][0..n];
                    try disk_store.encode_row(gpa, &self.env.pool, r, out);
                }
            }
        } else {
            var sid: usize = @intCast(self.init_distinct);
            while (sid < self.count()) : (sid += 1) {
                const r = self.states.items[sid * n .. (sid + 1) * n];
                try disk_store.encode_row(gpa, &self.env.pool, r, out);
            }
        }
    }

    fn reset_partial_ckpt(self: *Checker) void {
        assert(self.n == self.env.var_count());
        self.generated = 0;
        self.init_generated = 0;
        self.depth = 0;
        self.head = 0;
        self.cached_level = 0;
        self.cached_level_end = 0;
        self.total_distinct = 0;
        self.init_distinct = 0;
        self.outdeg_count = 0;
        self.outdeg_sum = 0;
        self.parent.clearRetainingCapacity();
        self.step.clearRetainingCapacity();
        self.step_act.clearRetainingCapacity();
        self.level.clearRetainingCapacity();
        self.act.clearRetainingCapacity();
        self.states.clearRetainingCapacity();
        self.state_perm.clearRetainingCapacity();
        self.outdeg.clearRetainingCapacity();
        self.fps.clear();
        if (self.frontier) |*front| {
            if (front.curr_entries != 0) {
                Frontier.release_arena(&self.env.pool.arenas[1], self.env.gpa);
            }
            front.first = 0;
            front.end = 0;
            front.level = 1;
            front.curr_rows.clearRetainingCapacity();
            front.curr_entries = 0;
            front.curr_ids = 0;
            front.shallow.clearRetainingCapacity();
            front.curr_remap.clear();
            front.temp_remap.clear();
            front.index.clearRetainingCapacity();
        }
        if (self.disk_reader) |*dr| {
            dr.deinit(self.gpa);
            self.disk_reader = null;
        }
        self.disk_batch_first = 0;
        self.disk_batch_end = 0;
        self.disk_reading_lvl = 0;
        if (self.trace_log) |*tl| {
            tl.deinit(self.gpa);
            self.trace_log = null;
        }
        if (self.disk_fp) |*dfp| {
            dfp.deinit(self.gpa);
            self.disk_fp = null;
        }
        assert(self.metadata_valid());
    }

    fn load_checkpoint(self: *Checker, dir: []const u8) BfsError!?Failure {
        assert(dir.len > 0);
        assert(self.count() == 0);
        const payload = disk_store.read_verified_file(
            self.gpa,
            self.env.ctx.io,
            dir,
            "checkpoint.tgrd",
            .checkpoint,
        ) catch |err| return try self.store_failure("Checkpoint recovery failed", err);
        defer self.gpa.free(payload);
        var cur: disk_store.Cursor = .{ .data = payload };
        self.decode_ckpt_all(dir, &cur) catch |err| {
            self.reset_partial_ckpt();
            return try self.store_failure("Checkpoint recovery failed", err);
        };
        if (cur.pos != payload.len) {
            self.reset_partial_ckpt();
            return try self.store_failure("Checkpoint recovery failed", error.CorruptData);
        }
        self.cached_level = 0;
        self.cached_level_end = 0;
        assert(self.metadata_valid());
        return null;
    }

    fn read_ckpt_header(cur: *disk_store.Cursor) disk_store.StoreError!CkptHeader {
        assert(cur.data.len > 0);
        assert(cur.pos <= cur.data.len);
        return .{
            .version = try cur.read_u32(),
            .sig = try cur.read_u64(),
            .n_vars = try cur.read_u32(),
            .flags = try cur.read_u8(),
            .generated = try cur.read_u64(),
            .init_generated = try cur.read_u64(),
            .init_distinct = try cur.read_u64(),
            .depth = try cur.read_u32(),
            .head = try cur.read_u32(),
            .total = try cur.read_u32(),
            .outdeg_count = try cur.read_u32(),
            .outdeg_sum = try cur.read_u64(),
            .fl = try cur.read_u32(),
            .ff = try cur.read_u32(),
            .fe = try cur.read_u32(),
        };
    }

    fn validate_ckpt_header(self: *const Checker, hdr: CkptHeader) disk_store.StoreError!void {
        assert(self.count() == 0);
        assert(self.n == self.env.var_count());
        if (hdr.version != ckpt_format_version) return error.SignatureMismatch;
        const valid_mask = ckpt_flag_frontier | ckpt_flag_disk_fp | ckpt_flag_trace_log;
        if ((hdr.flags & ~valid_mask) != 0) return error.CorruptData;
        const is_front = (hdr.flags & ckpt_flag_frontier) != 0;
        const has_disk_fp = (hdr.flags & ckpt_flag_disk_fp) != 0;
        const has_trace_log = (hdr.flags & ckpt_flag_trace_log) != 0;
        if (hdr.sig != self.model_signature() or hdr.n_vars != self.n or
            is_front != (self.frontier != null)) return error.SignatureMismatch;
        if ((has_disk_fp or has_trace_log) and !is_front) return error.CorruptData;
        if (hdr.total > disk_seen_id or hdr.head > hdr.total or
            hdr.init_distinct > hdr.total) return error.CorruptData;
        if (hdr.total > 0 and hdr.init_distinct == 0) return error.CorruptData;
        if (hdr.init_generated < hdr.init_distinct or
            hdr.generated < hdr.total) return error.CorruptData;
        if (hdr.outdeg_count > hdr.head) return error.CorruptData;
        if (is_front) {
            if (hdr.fl < 1 or hdr.ff > hdr.head or hdr.head > hdr.fe or
                hdr.fe > hdr.total) return error.CorruptData;
            if (hdr.fl == 1 and
                (hdr.fe != hdr.init_distinct or hdr.total != hdr.init_distinct))
            {
                return error.CorruptData;
            }
        } else if (hdr.fl != 0 or hdr.ff != 0 or hdr.fe != 0) {
            return error.CorruptData;
        }
    }

    fn decode_ckpt_all(
        self: *Checker,
        dir: []const u8,
        cur: *disk_store.Cursor,
    ) disk_store.StoreError!void {
        assert(self.count() == 0 and dir.len > 0);
        assert(!self.checkpoint_blocked_for_graph());
        const hdr = try read_ckpt_header(cur);
        try self.validate_ckpt_header(hdr);
        const has_disk_fp = (hdr.flags & ckpt_flag_disk_fp) != 0;
        const has_trace_log = (hdr.flags & ckpt_flag_trace_log) != 0;
        self.generated = hdr.generated;
        self.init_generated = hdr.init_generated;
        self.init_distinct = hdr.init_distinct;
        self.depth = hdr.depth;
        self.head = hdr.head;
        self.outdeg_count = hdr.outdeg_count;
        self.outdeg_sum = hdr.outdeg_sum;
        try self.decode_ckpt_meta(dir, cur, hdr, has_trace_log);
        self.total_distinct = hdr.total;
        try self.decode_ckpt_fps(cur, hdr);
        if (has_disk_fp) {
            try self.decode_ckpt_disk_fp(dir);
            const sum_fps = std.math.add(u64, self.fps.size, self.disk_fp.?.on_disk_count) catch
                return error.CorruptData;
            if (sum_fps != hdr.total) return error.CorruptData;
        }
        try self.decode_ckpt_states(cur, hdr.total, hdr.fl, hdr.ff, hdr.fe);
        assert(self.count() == hdr.total);
    }

    fn decode_ckpt_disk_fp(self: *Checker, dir: []const u8) disk_store.StoreError!void {
        assert(dir.len > 0 and self.disk_fp == null);
        const work_dir = self.opts.store_dir orelse dir;
        const budget = self.fp_budget orelse disk_store.compute_fp_budget(
            if (self.opts.fp_mem_mib > 0) self.opts.fp_mem_mib else 64,
            self.opts.fp_spill_threshold,
        );
        const same_dir = std.mem.eql(u8, dir, work_dir);
        self.disk_fp = try disk_store.DiskFpStore.open_from_manifest(
            self.gpa,
            self.env.ctx.io,
            dir,
            "ckpt_fp_manifest.tgrd",
            work_dir,
            budget,
            same_dir,
        );
        self.fp_budget = budget;
        self.fp_spill_limit = budget.hot_limit;
        self.disk_fp_dir = work_dir;
        assert(self.disk_fp.?.on_disk_count > 0);
    }

    fn decode_ckpt_meta(
        self: *Checker,
        dir: []const u8,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
        has_trace_log: bool,
    ) disk_store.StoreError!void {
        assert(self.parent.items.len == 0 and dir.len > 0);
        assert(hdr.init_distinct <= hdr.total);
        const gpa = self.gpa;
        if (has_trace_log) {
            if (self.trace_log) |*old| {
                old.deinit(gpa);
                self.trace_log = null;
                const work_dir = self.opts.store_dir orelse dir;
                self.trace_log = try disk_store.DiskTraceLog.load_from_checkpoint(
                    gpa,
                    self.env.ctx.io,
                    dir,
                    "ckpt_trace.tgrd",
                    work_dir,
                    "trace.tgrd",
                    hdr.total,
                );
                if (self.trace_log.?.total_count != hdr.total) return error.CorruptData;
            } else {
                try disk_store.DiskTraceLog.load_checkpoint_into_ram(
                    gpa,
                    self.env.ctx.io,
                    dir,
                    "ckpt_trace.tgrd",
                    hdr.total,
                    hdr.init_distinct,
                    self.por_plan.active(),
                    &self.parent,
                    &self.step,
                    &self.step_act,
                );
            }
        } else {
            try self.decode_ckpt_ram_trace(cur, hdr);
        }
        try self.decode_ckpt_perm_outdeg(cur, hdr);
    }

    fn decode_ckpt_perm_outdeg(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.state_perm.items.len == 0 and self.outdeg.items.len == 0);
        assert(cur.pos <= cur.data.len);
        const gpa = self.gpa;
        const splen = try cur.read_u32();
        const expect_sp: u32 = if (self.perms.items.len > 0) hdr.total else 0;
        if (splen != expect_sp) return error.CorruptData;
        if (cur.data.len - cur.pos < @as(u64, splen) * 4) return error.TruncatedStream;
        try self.state_perm.resize(gpa, splen);
        for (self.state_perm.items) |*sp| {
            const p = try cur.read_u32();
            if (p >= self.perms.items.len) return error.CorruptData;
            sp.* = p;
        }
        const odlen = try cur.read_u32();
        if (cur.data.len - cur.pos < @as(u64, odlen) * 4) return error.TruncatedStream;
        try self.outdeg.resize(gpa, odlen);
        var sum_cnt: u64 = 0;
        var sum_val: u64 = 0;
        for (self.outdeg.items, 0..) |*od, deg| {
            const c = try cur.read_u32();
            od.* = c;
            sum_cnt = std.math.add(u64, sum_cnt, c) catch return error.CorruptData;
            const term = std.math.mul(u64, deg, c) catch return error.CorruptData;
            sum_val = std.math.add(u64, sum_val, term) catch return error.CorruptData;
        }
        if (sum_cnt != hdr.outdeg_count or sum_val != hdr.outdeg_sum) return error.CorruptData;
    }

    fn decode_ckpt_ram_trace(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.parent.items.len == 0);
        assert(hdr.init_distinct <= hdr.total);
        const gpa = self.gpa;
        if (self.trace_log) |*old| {
            old.deinit(gpa);
            self.trace_log = null;
        }
        if (cur.data.len - cur.pos < @as(u64, hdr.total) * 4) return error.TruncatedStream;
        try self.parent.resize(gpa, hdr.total);
        for (self.parent.items, 0..) |*p, sid| {
            const pv = try cur.read_u32();
            if (sid < hdr.init_distinct) {
                if (pv != no_parent) return error.CorruptData;
            } else if (pv >= sid) {
                return error.CorruptData;
            }
            p.* = pv;
        }
        if (self.frontier != null) {
            try self.decode_ckpt_frontier_trace(cur, hdr);
        } else {
            try self.decode_ckpt_full_trace(cur, hdr);
        }
        assert(self.parent.items.len == hdr.total);
    }

    fn decode_ckpt_frontier_trace(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.frontier != null);
        assert(self.step.items.len == 0 and self.step_act.items.len == 0);
        const gpa = self.gpa;
        const slen = try cur.read_u32();
        if (@as(u64, slen) + hdr.init_distinct != hdr.total) return error.CorruptData;
        if (cur.data.len - cur.pos < @as(u64, slen) * 4) return error.TruncatedStream;
        try self.step.resize(gpa, slen);
        for (self.step.items) |*s| s.* = try cur.read_u32();
        const salen = try cur.read_u32();
        const expect_sa: u32 = if (self.por_plan.active()) slen else 0;
        if (salen != expect_sa) return error.CorruptData;
        if (cur.data.len - cur.pos < @as(u64, salen) * 4) return error.TruncatedStream;
        try self.step_act.resize(gpa, salen);
        for (self.step_act.items) |*sa| {
            const v = try cur.read_u32();
            if (v > std.math.maxInt(u16) or v >= self.env.actions.items.len) {
                return error.CorruptData;
            }
            sa.* = @intCast(v);
        }
    }

    fn decode_ckpt_full_trace(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.frontier == null);
        assert(self.level.items.len == 0 and self.act.items.len == 0);
        const gpa = self.gpa;
        if (cur.data.len - cur.pos < @as(u64, hdr.total) * 8) return error.TruncatedStream;
        try self.level.resize(gpa, hdr.total);
        var prev_lvl: u32 = 1;
        for (self.level.items, 0..) |*l, sid| {
            const lv = try cur.read_u32();
            if (sid < hdr.init_distinct) {
                if (lv != 1) return error.CorruptData;
            } else {
                if (lv < 2 or lv < prev_lvl) return error.CorruptData;
                prev_lvl = lv;
            }
            l.* = lv;
        }
        try self.act.resize(gpa, hdr.total);
        for (self.act.items, 0..) |*a, sid| {
            const av = try cur.read_i32();
            if (sid < hdr.init_distinct) {
                if (av != -1) return error.CorruptData;
            } else if (av < 0 or @as(usize, @intCast(av)) >= self.env.actions.items.len) {
                return error.CorruptData;
            }
            a.* = av;
        }
    }

    fn decode_ckpt_fps(
        self: *Checker,
        cur: *disk_store.Cursor,
        hdr: CkptHeader,
    ) disk_store.StoreError!void {
        assert(self.fps.size == 0);
        assert(cur.pos <= cur.data.len);
        const n_fps = try cur.read_u32();
        const has_ids = try cur.read_u8();
        if (has_ids > 1 or (has_ids != 0) != (self.fps.ids.len != 0)) return error.CorruptData;
        const has_disk_fp = (hdr.flags & ckpt_flag_disk_fp) != 0;
        if ((!has_disk_fp and n_fps != hdr.total) or n_fps > hdr.total) return error.CorruptData;
        const rec_bytes: u64 = if (has_ids != 0) 20 else 16;
        if (cur.data.len - cur.pos < @as(u64, n_fps) * rec_bytes) return error.TruncatedStream;
        var i: u32 = 0;
        while (i < n_fps) : (i += 1) {
            const lo = try cur.read_u64();
            const hi = try cur.read_u64();
            const sid: u32 = if (has_ids != 0) try cur.read_u32() else 0;
            if (has_ids != 0 and sid >= hdr.total) return error.CorruptData;
            if ((try self.fps.put(self.gpa, .{ .lo = lo, .hi = hi }, sid)) != null) {
                return error.CorruptData;
            }
        }
        assert(self.fps.size == n_fps);
    }

    fn decode_ckpt_states(
        self: *Checker,
        cur: *disk_store.Cursor,
        total: u32,
        fl: u32,
        ff: u32,
        fe: u32,
    ) disk_store.StoreError!void {
        assert(self.states.items.len == 0);
        const n = self.n;
        const gpa = self.gpa;
        const row_buf = try gpa.alloc(ValueId, n);
        defer gpa.free(row_buf);
        const perm_rows: usize = if (self.frontier != null) @intCast(self.init_distinct) else total;
        var i: usize = 0;
        while (i < perm_rows) : (i += 1) {
            try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
            self.store_permanent_row(row_buf) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else error.CorruptData;
            };
            self.env.reset_scratch();
        }
        if (self.frontier) |*front| {
            front.level = fl;
            front.first = ff;
            front.end = fe;
            if (fl <= 1 or self.head >= fe) return;
            const rem = fe - self.head;
            if (self.disk_frontier_active()) {
                const sdir = self.opts.store_dir.?;
                var dw = try disk_store.DiskLevelWriter.init(gpa, self.env.ctx.io, sdir, fl);
                errdefer dw.deinit(gpa);
                var k: u32 = 0;
                while (k < rem) : (k += 1) {
                    try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
                    try dw.append_row(gpa, &self.env.pool, row_buf);
                    self.env.reset_scratch();
                }
                try dw.finish();
                dw.deinit(gpa);
                front.first = self.head;
                self.disk_reader = try disk_store.DiskLevelReader.init(
                    gpa,
                    self.env.ctx.io,
                    sdir,
                    fl,
                );
                self.disk_reading_lvl = fl;
                try self.disk_refill_batch(front);
            } else {
                front.first = self.head;
                var k: u32 = 0;
                while (k < rem) : (k += 1) {
                    try disk_store.decode_row(gpa, &self.env.pool, cur, n, row_buf);
                    try front.curr_rows.appendSlice(gpa, row_buf);
                }
                try self.index_frontier_arena(front);
            }
        }
    }

    fn current_level_end(self: *Checker, lvl: u32) u32 {
        assert(self.head < self.count());
        assert(lvl >= 1);
        if (self.frontier) |*front| return front.end;
        const total = self.count();
        if (self.cached_level == lvl and self.cached_level_end > self.head and
            self.cached_level_end <= total and
            (self.cached_level_end == total or self.level.items[self.cached_level_end] != lvl))
        {
            return self.cached_level_end;
        }
        var end = self.head + 1;
        while (end < total and self.level.items[end] == lvl) : (end += 1) {}
        self.cached_level = lvl;
        self.cached_level_end = end;
        assert(end > self.head and end <= total);
        return end;
    }

    fn can_parallel_base(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(self.n == self.env.var_count());
        if (comptime builtin.target.os.tag == .freestanding) return false;
        if (self.parallel_disabled) return false;
        if (!self.env.compiled.parallel_safe) return false;
        if (self.hooks) |h| {
            if (h.on_step_fn != null) return false;
        }
        if (self.env.possible.items.len > 0) return false;
        if (self.opts.continue_on_error) return false;
        return true;
    }

    fn parallel_work_ready(self: *const Checker, frontier_len: u32) bool {
        assert(self.metadata_valid());
        assert(self.opts.workers >= 1);
        const spilled_disk = self.disk_frontier_active() and self.has_spilled_fps();
        if (self.parallel_min_frontier != parallel_frontier_min_default or spilled_disk) {
            return frontier_len >= self.parallel_min_frontier;
        }
        if (!self.packed_active or self.has_symmetry()) {
            return frontier_len >= parallel_frontier_min_default;
        }
        const spawned = self.worker_pool != null;
        const packed_jit = self.packed_code.jit.buf.code_ptr != null;
        if (self.record or !packed_jit or self.eval_fallbacks >= 64) {
            const min_lvl: u32 = if (spawned)
                parallel_packed_level_min
            else
                parallel_packed_level_min * 2;
            return frontier_len >= min_lvl;
        }
        const min_f: u32 = if (spawned) parallel_packed_level_min else parallel_packed_spawn_min;
        if (frontier_len < min_f) return false;
        const large_f: u32 = if (spawned)
            parallel_packed_large_level
        else
            parallel_packed_large_frontier;
        if (frontier_len >= large_f) return true;
        const avg_gen: u64 = if (self.head >= 16)
            @max(self.generated / self.head, 1)
        else
            @max(@as(u64, @intCast(self.env.actions.items.len)), 4);
        const work_est: u64 = @as(u64, frontier_len) * avg_gen;
        const w_eff: u64 = @min(@as(u64, self.opts.workers), 8);
        const work_min: u64 = if (spawned) 8_192 * w_eff else 65_536 + 8_192 * w_eff;
        return work_est >= work_min;
    }

    fn can_parallel_level(self: *const Checker, frontier_len: u32) bool {
        assert(self.metadata_valid());
        assert(self.opts.workers >= 1);
        if (comptime !build_options.enable_threads) return false;
        if (!self.can_parallel_base() or self.env.loaded_trace_len > 0) return false;
        const spilled_disk = self.disk_frontier_active() and self.has_spilled_fps();
        if (self.opts.workers <= 1 and !spilled_disk) return false;
        return self.parallel_work_ready(frontier_len);
    }

    inline fn read_packed_row(
        self: *const Checker,
        sid: u32,
        buf: *[packed_row.max_flat_slots]packed_row.LeafId,
    ) []const packed_row.LeafId {
        assert(self.packed_active);
        const stride: usize = self.packed_schema.total_slots;
        if (self.frontier) |*front| {
            assert(sid >= front.first);
            return front.curr_packed.items[(sid - front.first) * stride ..][0..stride];
        }
        return self.packed_all.read_row(sid, buf);
    }

    fn advance_record_accs(self: *Checker, next_first: u32) void {
        assert(self.packed_active and self.frontier == null);
        value.truncate_list(&self.record_curr_accs, 0);
        std.mem.swap(std.ArrayList(value.Fp128), &self.record_curr_accs, &self.record_next_accs);
        self.record_accs_first = next_first;
        assert(self.record_curr_accs.items.len == self.count() - next_first);
    }

    const ViewHead = struct { nid: ast.NodeId, env_id: u32, var_idx: ?u6 = null };

    /// Peels labels and zero-arity definitions off a VIEW expression: stops at a state variable
    /// (`var_idx` set) or at the first other node, which the caller classifies.
    fn peel_view_node(
        self: *const Checker,
        nid0: ast.NodeId,
        env0: u32,
    ) ?ViewHead {
        assert(nid0 != intern.invalid_id and env0 < self.env.cells.items.len);
        assert(self.n <= 64);
        var nid = nid0;
        var env_id = env0;
        var hops: u8 = 0;
        while (hops < 8) : (hops += 1) {
            switch (self.env.node(nid)) {
                .label => |lb| nid = lb.body,
                .ident => |id| {
                    const res = self.env.resolve_ref(
                        id.name,
                        id.module_alias,
                        env_id,
                        &.{},
                    ) catch return null;
                    if (res.kind != .sym) return null;
                    if (res.sym.kind == .variable) {
                        const vi = self.env.var_index.get(res.name) orelse return null;
                        if (vi >= self.n) return null;
                        return .{ .nid = nid, .env_id = env_id, .var_idx = @intCast(vi) };
                    }
                    if (res.sym.kind != .def) return null;
                    var d = res.sym.id;
                    var sc = res.scope;
                    var oh: u8 = 0;
                    while (oh < 8) : (oh += 1) {
                        if (self.env.def_impure.items[d]) return null;
                        const ov = self.env.def_over.get(d) orelse break;
                        if (ov.val != none or ov.def == intern.invalid_id or ov.table_len > 0 or
                            ov.builtin != intern.invalid_id) return null;
                        d = ov.def;
                        sc = self.env.over_scope(ov);
                    } else return null;
                    const def = self.env.def_of(d);
                    if (def.body == intern.invalid_id or def.is_recursive or
                        self.env.def_params(d).len != 0) return null;
                    nid = def.body;
                    env_id = self.env.scopes.items[sc].root;
                },
                else => return .{ .nid = nid, .env_id = env_id },
            }
        }
        return null;
    }

    fn resolve_single_view_var(
        self: *const Checker,
        nid0: ast.NodeId,
        env0: u32,
    ) ?u6 {
        assert(nid0 != intern.invalid_id and env0 < self.env.cells.items.len);
        assert(self.n <= 64);
        const head = self.peel_view_node(nid0, env0) orelse return null;
        return head.var_idx;
    }

    fn resolve_view_var_mask(self: *const Checker) ?u64 {
        assert(self.env.frozen);
        assert(self.n == self.env.var_count());
        const v = self.env.view orelse return std.math.maxInt(u64);
        if (self.n == 0 or self.n > 64) return null;
        const head = self.peel_view_node(v.node, v.env) orelse return null;
        if (head.var_idx) |vi| return @as(u64, 1) << vi;
        const o = switch (self.env.node(head.nid)) {
            .op => |o| o,
            else => return null,
        };
        if (o.kind != .tuple) return null;
        const args = self.env.node_ids(o.args);
        if (args.len == 0) return null;
        var mask: u64 = 0;
        for (args) |arg| {
            const vi = self.resolve_single_view_var(arg, head.env_id) orelse return null;
            mask |= @as(u64, 1) << vi;
        }
        return if (mask != 0) mask else null;
    }

    fn can_init_packed(self: *const Checker) bool {
        assert(self.metadata_valid());
        assert(!self.packed_active);
        if (self.packed_disabled or self.env.loaded_trace_len > 0) return false;
        if (self.frontier == null and (!self.record or !self.allow_packed_record)) return false;
        if (self.hooks) |h| {
            if (h.on_step_fn != null) return false;
            if (h.periodic_live_fn != null and h.periodic_live_packed_fn == null) return false;
        }
        const bad_view = self.resolve_view_var_mask() == null or
            (self.env.view != null and (self.has_symmetry() or self.record));
        const bad_sym = self.has_symmetry() and (self.direct_sym.small_m < 2 or self.record);
        return !(self.disk_frontier_active() or self.opts.store_dir != null or
            self.fp_spill_limit > 0 or self.opts.checkpoint_mins > 0 or
            self.opts.checkpoint_levels > 0 or bad_view or
            bad_sym or self.por_plan.active() or
            self.opts.continue_on_error or self.opts.wants_exact_graph() or
            self.exact_keys_active() or self.opts.force_zero_fp or
            !self.env.compiled.parallel_safe);
    }

    fn try_init_packed(self: *Checker) BfsError!void {
        assert(self.metadata_valid());
        assert(!self.packed_active);
        if (!self.can_init_packed()) return;
        const n_inits = self.count();
        if (self.n == 0 or self.n > packed_row.max_vars or n_inits == 0) return;
        var schema = packed_row.PackedSchema.infer_from_inits_ext(
            self.gpa,
            &self.env.pool,
            self.states.items[0 .. n_inits * self.n],
            self.n,
            &self.env.compiled.var_subset_univ,
            &self.packed_var_max_depth,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return,
        };
        if (!schema.active) {
            if (self.packed_restarts > 0) self.packed_disabled = true;
            return;
        }
        errdefer schema.deinit(self.gpa);
        schema.view_var_mask = self.resolve_view_var_mask().?;
        var leaves: packed_row.PackedLeafPool = .empty;
        errdefer leaves.deinit(self.gpa);
        const dst_list = if (self.frontier) |*front| &front.curr_packed else &self.packed_rows;
        if (!try self.pack_init_rows(&schema, &leaves, dst_list, n_inits)) {
            dst_list.clearRetainingCapacity();
            leaves.deinit(self.gpa);
            schema.deinit(self.gpa);
            return;
        }
        var sym_plan: PackedSymPlan = .{};
        errdefer sym_plan.deinit(self.gpa);
        if (self.has_symmetry()) {
            const sym_ok = try self.init_packed_sym_plan(&schema, &leaves, &sym_plan);
            if (!sym_ok) {
                sym_plan.deinit(self.gpa);
                dst_list.clearRetainingCapacity();
                leaves.deinit(self.gpa);
                schema.deinit(self.gpa);
                return;
            }
        }
        try self.rehash_inits_packed(&schema, &leaves, &sym_plan, dst_list.items, n_inits);
        if (self.frontier == null) {
            var store = packed_row.PackedRowStore.init(schema.total_slots, schema.has_raw_slots);
            errdefer store.deinit(self.gpa);
            const stride: usize = schema.total_slots;
            var i: u32 = 0;
            while (i < n_inits) : (i += 1) {
                try store.append_row(self.gpa, dst_list.items[i * stride ..][0..stride]);
            }
            dst_list.clearRetainingCapacity();
            self.packed_all = store;
            self.states.clearAndFree(self.gpa);
        }
        self.packed_schema = schema;
        schema = .empty;
        self.packed_leaves = leaves;
        leaves = .empty;
        self.packed_sym = sym_plan;
        sym_plan = .{};
        self.packed_active = true;
        if (self.env.view != null) self.view_keys.clearAndFree(self.gpa);
        self.pure_state_constraints_only = self.compute_pure_state_constraints_only();
        try self.init_packed_tables();
        self.packed_inv_read_mask = self.compute_packed_inv_read_mask();
        try self.try_init_dense_bitmap(n_inits);
    }

    fn compute_packed_inv_read_mask(self: *const Checker) u64 {
        assert(self.packed_active);
        assert(self.env.frozen);
        if (self.env.invariants.items.len == 0) return 0;
        const compiled = self.env.compiled.invariants;
        if (compiled.len < self.env.invariants.items.len) return std.math.maxInt(u64);
        var mask: u64 = 0;
        for (self.env.invariants.items, 0..) |inv, i| {
            const ci = compiled[i];
            if (ci.source_node != inv.node or !ci.masks_closed or !ci.is_pure_total) {
                return std.math.maxInt(u64);
            }
            if (ci.all_covered) continue;
            if (ci.clause_len == 0) {
                mask |= ci.read_cur_mask;
                continue;
            }
            const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
            for (clauses) |cl| {
                if (cl.kind == .subset_univ) {
                    if (self.packed_schema.bitset_univ_of_var(cl.target_var)) |univ| {
                        if (univ.univ_set == cl.range_set) continue;
                    }
                }
                mask |= cl.read_cur_mask;
            }
        }
        return mask;
    }

    fn find_var_dense_rc(self: *const Checker, vi: usize) ?u16 {
        assert(self.packed_active and vi < self.packed_schema.n_vars);
        assert(self.env.frozen);
        const compiled = self.env.compiled.invariants;
        const root_idx = self.packed_schema.var_roots[vi];
        const nd = self.packed_schema.nodes[root_idx];
        for (self.env.invariants.items, 0..) |inv, i| {
            if (i >= compiled.len) break;
            const ci = compiled[i];
            if (ci.source_node != inv.node or !ci.masks_closed or !ci.is_pure_total) continue;
            if (ci.clause_len == 0) continue;
            const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
            for (clauses) |cl| {
                if (cl.target_var != vi or cl.range_cache_idx >= self.env.compiled.range_sets.len) {
                    continue;
                }
                if (cl.kind == .fcn_set1 and nd.kind != .leaf and nd.kind != .bitset_set and
                    node_all_direct_leaves(&self.packed_schema, root_idx))
                {
                    return cl.range_cache_idx;
                }
                if (cl.kind == .fcn_set2 and nd.kind != .leaf and nd.kind != .bitset_set and
                    nd.uniform and nd.child_node < self.packed_schema.nodes.len and
                    node_all_direct_leaves(&self.packed_schema, nd.child_node))
                {
                    return cl.range_cache_idx;
                }
            }
        }
        return null;
    }

    fn sync_dense_ords(self: *Checker) BfsError!void {
        assert(self.packed_active and self.dense_active);
        const n_leaves: usize = self.packed_leaves.count();
        assert(n_leaves <= std.math.maxInt(u32));
        const pool = &self.env.pool;
        for (0..self.dense_rc_elems.len) |ri| {
            const elems = self.dense_rc_elems[ri];
            if (elems.len == 0) continue;
            const ord_row = &self.dense_ord_rows[ri];
            if (ord_row.items.len >= n_leaves) continue;
            const start = ord_row.items.len;
            try ord_row.ensureTotalCapacity(self.gpa, n_leaves);
            for (start..n_leaves) |lid| {
                const lvid = self.packed_leaves.val_of(@intCast(lid));
                var found: u16 = general_ir.invalid_u16;
                for (elems, 0..) |ev, j| {
                    if (lvid == ev or (pool.value_eq(lvid, ev) catch false)) {
                        found = @intCast(j);
                        break;
                    }
                }
                ord_row.appendAssumeCapacity(found);
            }
        }
        if (self.dense_flat_table.len > 0) self.rebuild_dense_flat_table();
    }

    fn rebuild_dense_flat_table(self: *Checker) void {
        assert(self.packed_active and self.dense_active);
        const n_slots: usize = self.packed_schema.total_slots;
        assert(self.dense_flat_table.len == n_slots * 256);
        const invalid_w: u32 = 0x8000_0000;
        for (0..n_slots) |si| {
            const slot_tbl = self.dense_flat_table[si * 256 ..][0..256];
            @memset(slot_tbl, invalid_w);
            const w = self.dense_slot_weight[si];
            const rc = self.dense_slot_rc[si];
            if (rc == general_ir.invalid_u16) {
                const lim: usize = @min(@as(usize, self.dense_slot_radix[si]), 256);
                for (0..lim) |v| slot_tbl[v] = @as(u32, @intCast(v)) * w;
            } else {
                const ords = self.dense_ord_rows[rc].items;
                const lim: usize = @min(ords.len, 256);
                for (0..lim) |lid| {
                    const o = ords[lid];
                    if (o != general_ir.invalid_u16) slot_tbl[lid] = @as(u32, o) * w;
                }
            }
        }
    }

    inline fn encode_dense_state(
        self: *const Checker,
        t_slots: []const packed_row.LeafId,
    ) ?u32 {
        assert(self.dense_active);
        assert(t_slots.len == self.packed_schema.total_slots and t_slots.len <= 64);
        if (self.dense_flat_table.len > 0) {
            var acc: u32 = 0;
            var err_bits: u32 = 0;
            for (t_slots, 0..) |lid, si| {
                if (lid >= 256) return null;
                const v = self.dense_flat_table[si * 256 + lid];
                err_bits |= v;
                acc +%= v;
            }
            if ((err_bits & 0x8000_0000) != 0) return null;
            return acc;
        }
        var idx: u64 = 0;
        for (t_slots, 0..) |lid, si| {
            const rad = self.dense_slot_radix[si];
            const rc = self.dense_slot_rc[si];
            const ord: u32 = if (rc == general_ir.invalid_u16) blk: {
                if (lid >= rad) return null;
                break :blk lid;
            } else blk: {
                const ord_row = self.dense_ord_rows[rc].items;
                if (lid >= ord_row.len) return null;
                const o = ord_row[lid];
                if (o == general_ir.invalid_u16) return null;
                break :blk o;
            };
            idx = idx * rad + ord;
        }
        return @intCast(idx);
    }

    fn init_dense_rc_elems(self: *Checker, rc: u16) BfsError!?u16 {
        assert(rc < self.env.compiled.range_sets.len);
        assert(rc < packed_row.max_range_caches);
        if (self.dense_rc_elems[rc].len > 0) return @intCast(self.dense_rc_elems[rc].len);
        const rset = self.env.compiled.range_sets[rc];
        const pool = &self.env.pool;
        if (!pool.is_set(rset)) return null;
        const saved_err = pool.err_msg.items.len;
        defer pool.restore_err_len(saved_err);
        const sz = pool.known_size(rset);
        if (sz == 0 or sz > 256) return null;
        if (sz < 0) {
            const en_chk = pool.elems(rset) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return null,
            };
            if (pool.elem_count(en_chk) == 0 or pool.elem_count(en_chk) > 256) return null;
        }
        const en = pool.elems(rset) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
        const kids = pool.kids_slice(en);
        if (kids.len == 0 or kids.len > 256) return null;
        const copy = try self.gpa.alloc(ValueId, kids.len);
        errdefer self.gpa.free(copy);
        for (kids, 0..) |k, j| {
            copy[j] = pool.promote(k) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => {
                    self.gpa.free(copy);
                    return null;
                },
            };
        }
        self.dense_rc_elems[rc] = copy;
        return @intCast(copy.len);
    }

    fn clear_dense_plan(self: *Checker) void {
        assert(!self.dense_active);
        assert(self.dense_bits.len == 0);
        for (&self.dense_rc_elems) |*sl| {
            if (sl.len > 0) {
                self.gpa.free(sl.*);
                sl.* = &.{};
            }
        }
        for (&self.dense_ord_rows) |*r| r.clearRetainingCapacity();
    }

    fn try_init_dense_bitmap(self: *Checker, n_inits: u32) BfsError!void {
        assert(self.packed_active and !self.dense_active);
        assert(self.env.frozen);
        if (self.opts.workers > 1 or self.record or self.packed_sym.active or
            self.env.view != null or self.fp_spill_limit > 0 or self.frontier == null or
            self.env.constraints.items.len > 0 or self.env.action_constraints.items.len > 0 or
            self.env.implied_actions.items.len > 0 or self.packed_schema.total_slots > 64)
        {
            return;
        }
        var total: u64 = 1;
        for (0..self.packed_schema.n_vars) |vi| {
            const st = self.packed_schema.var_slot_start[vi];
            const cnt = self.packed_schema.var_slot_count[vi];
            var rad: u16 = 0;
            var rc: u16 = general_ir.invalid_u16;
            if (self.packed_schema.bitset_univ_of_var(@intCast(vi))) |univ| {
                if (cnt != 1 or univ.elems.len > 15) {
                    self.clear_dense_plan();
                    return;
                }
                rad = @as(u16, 1) << @intCast(univ.elems.len);
            } else {
                const found_rc = self.find_var_dense_rc(vi) orelse {
                    self.clear_dense_plan();
                    return;
                };
                const r_opt = try self.init_dense_rc_elems(found_rc);
                rad = r_opt orelse {
                    self.clear_dense_plan();
                    return;
                };
                rc = found_rc;
            }
            for (st..st + cnt) |si| {
                self.dense_slot_radix[si] = rad;
                self.dense_slot_rc[si] = rc;
                const mul = @mulWithOverflow(total, @as(u64, rad));
                if (mul[1] != 0 or mul[0] > dense_max_states) {
                    self.clear_dense_plan();
                    return;
                }
                total = mul[0];
            }
        }
        if (total < dense_min_states) {
            self.clear_dense_plan();
            return;
        }
        try self.activate_dense_bitmap(total, n_inits);
    }

    fn activate_dense_bitmap(self: *Checker, total: u64, n_inits: u32) BfsError!void {
        assert(total >= dense_min_states and total <= dense_max_states);
        assert(self.packed_active and !self.dense_active);
        const n_words: usize = @intCast((total + 63) / 64);
        const bits = try self.gpa.alloc(u64, n_words);
        errdefer self.gpa.free(bits);
        @memset(bits, 0);
        const stride: usize = self.packed_schema.total_slots;
        var flat_ok = stride > 0 and stride <= 64;
        var w_acc: u32 = 1;
        var si_r: usize = stride;
        while (si_r > 0) {
            si_r -= 1;
            self.dense_slot_weight[si_r] = w_acc;
            const rad = self.dense_slot_radix[si_r];
            if (rad > 256) flat_ok = false;
            w_acc *%= @as(u32, rad);
        }
        if (flat_ok) {
            const tbl = try self.gpa.alloc(u32, stride * 256);
            @memset(tbl, 0x8000_0000);
            self.dense_flat_table = tbl;
        }
        self.dense_bits = bits;
        self.dense_active = true;
        try self.sync_dense_ords();
        const front = &self.frontier.?;
        for (0..n_inits) |i| {
            const init_row = front.curr_packed.items[i * stride ..][0..stride];
            const idx = self.encode_dense_state(init_row) orelse {
                self.dense_active = false;
                self.gpa.free(self.dense_bits);
                self.dense_bits = &.{};
                if (self.dense_flat_table.len > 0) {
                    self.gpa.free(self.dense_flat_table);
                    self.dense_flat_table = &.{};
                }
                self.clear_dense_plan();
                return;
            };
            self.dense_bits[idx >> 6] |= @as(u64, 1) << @intCast(idx & 63);
        }
    }

    fn compute_pure_state_constraints_only(self: *const Checker) bool {
        assert(self.packed_active);
        assert(self.env.frozen);
        if (self.exact_keys_active()) return false;
        if (self.env.action_constraints.items.len > 0) return false;
        if (self.env.implied_actions.items.len > 0) return false;
        if (self.env.constraints.items.len == 0) return true;
        if (self.env.compiled.constraints.len < self.env.constraints.items.len) return false;
        for (self.env.constraints.items, 0..) |c, i| {
            const ci = self.env.compiled.constraints[i];
            if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) return false;
        }
        return true;
    }

    fn init_packed_sym_plan(
        self: *Checker,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        out: *PackedSymPlan,
    ) BfsError!bool {
        assert(self.has_symmetry() and self.direct_sym.small_m >= 2);
        assert(!self.record and self.frontier != null);
        defer self.env.reset_scratch();
        var plan = PackedSymPlan.init(
            self.gpa,
            schema,
            &self.direct_sym,
            &self.env.pool,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        errdefer plan.deinit(self.gpa);
        if (!plan.active) return false;
        const ok = plan.sync_global_leaves(
            self.gpa,
            leaves,
            &self.direct_sym,
            &self.env.pool,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        if (!ok) {
            plan.deinit(self.gpa);
            return false;
        }
        out.* = plan;
        return true;
    }

    fn pack_init_rows(
        self: *Checker,
        schema: *const packed_row.PackedSchema,
        leaves: *packed_row.PackedLeafPool,
        dst_list: *std.ArrayList(packed_row.LeafId),
        n_inits: u32,
    ) BfsError!bool {
        assert(schema.active and n_inits > 0);
        const stride: usize = schema.total_slots;
        assert(stride > 0);
        try dst_list.resize(self.gpa, n_inits * stride);
        var i: u32 = 0;
        while (i < n_inits) : (i += 1) {
            const dst = dst_list.items[i * stride ..][0..stride];
            const src = self.states.items[i * self.n ..][0..self.n];
            var vi: u16 = 0;
            while (vi < self.n) : (vi += 1) {
                const st = schema.var_slot_start[vi];
                const cnt = schema.var_slot_count[vi];
                packed_row.pack_node_master(
                    schema,
                    leaves,
                    self.gpa,
                    &self.env.pool,
                    schema.var_roots[vi],
                    src[vi],
                    dst[st..][0..cnt],
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => return false,
                };
                var s: usize = st;
                while (s < st + cnt) : (s += 1) {
                    if (!schema.slot_is_raw[s]) leaves.mark_var(dst[s], vi);
                }
            }
        }
        return true;
    }

    fn init_packed_tables(self: *Checker) BfsError!void {
        assert(self.packed_active);
        assert(self.packed_schema.active);
        try self.packed_dispatch.init_slots(
            self.gpa,
            &self.packed_schema,
            &self.env.pool,
            self.env.compiled.actions,
        );
        self.packed_code = try general_ir.PackedCode.build(
            self.gpa,
            &self.env.compiled,
            &self.packed_schema,
            &self.env.pool,
            &self.env.def_cache,
        );
        try self.leaf_pred_cache.init_clauses(
            self.gpa,
            &self.packed_schema,
            &self.env.pool,
            self.env.compiled.inv_clauses,
            &self.packed_code,
        );
        try self.build_fast_con_slots();
        const synced = try self.sync_leaf_range_cache();
        assert(synced);
    }

    fn build_fast_con_slots(self: *Checker) error{OutOfMemory}!void {
        assert(self.packed_active);
        assert(self.env.frozen);
        self.fast_constraints_only = false;
        self.fast_con_mask = packed_row.slot_mask_empty;
        if (self.fast_con_slots.len > 0) {
            self.gpa.free(self.fast_con_slots);
            self.fast_con_slots = &.{};
        }
        if (!self.pure_state_constraints_only or self.env.constraints.items.len == 0 or
            self.env.action_constraints.items.len > 0) return;
        var list: std.ArrayList(FastConSlot) = .empty;
        defer list.deinit(self.gpa);
        var mask = packed_row.slot_mask_empty;
        for (self.env.constraints.items, 0..) |c, i| {
            const ci = self.env.compiled.constraints[i];
            if (ci.source_node != c.node or !ci.masks_closed or !ci.is_pure_total) return;
            if (ci.all_covered) continue;
            if (ci.clause_len == 0) return;
            const clauses = self.env.compiled.inv_clauses[ci.clause_start..][0..ci.clause_len];
            for (clauses, 0..) |_, off| {
                const cid = ci.clause_start + @as(u32, @intCast(off));
                if (cid >= self.leaf_pred_cache.clause_to_row.len) return;
                const row_idx = self.leaf_pred_cache.clause_to_row[cid];
                if (row_idx == general_ir.invalid_u16) return;
                const ent = self.leaf_pred_cache.entries[row_idx];
                if (ent.single_slot != general_ir.invalid_u16) {
                    try list.append(self.gpa, .{ .slot = ent.single_slot, .pred_row = row_idx });
                    packed_row.slot_mask_set(&mask, ent.single_slot);
                } else {
                    const st = self.packed_schema.var_slot_start[ent.var_idx];
                    const cnt = self.packed_schema.var_slot_count[ent.var_idx];
                    var k: u16 = 0;
                    while (k < cnt) : (k += 1) {
                        const s = st + k;
                        try list.append(self.gpa, .{ .slot = s, .pred_row = row_idx });
                        packed_row.slot_mask_set(&mask, s);
                    }
                }
            }
        }
        if (list.items.len == 0) return;
        self.fast_con_slots = try list.toOwnedSlice(self.gpa);
        self.fast_con_mask = mask;
        self.fast_constraints_only = true;
    }

    fn rehash_inits_packed(
        self: *Checker,
        schema: *const packed_row.PackedSchema,
        leaves: *const packed_row.PackedLeafPool,
        sym_plan: *const PackedSymPlan,
        init_packed: []const packed_row.LeafId,
        n_inits: u32,
    ) BfsError!void {
        assert(schema.active and n_inits > 0);
        const stride: usize = schema.total_slots;
        assert(init_packed.len == @as(usize, n_inits) * stride);
        const min_cap: u64 = @max(@as(u64, n_inits) * 2, 1024);
        const cap: u64 = std.math.ceilPowerOfTwo(u64, min_cap) catch return error.OutOfMemory;
        assert(std.math.isPowerOfTwo(cap) and cap >= min_cap);
        var fresh = try FpSet128.init_mode(self.gpa, cap, self.record);
        errdefer fresh.deinit(self.gpa);
        if (self.frontier == null) {
            assert(!sym_plan.active);
            try self.record_curr_accs.resize(self.gpa, n_inits);
            self.record_accs_first = 0;
        } else if (!sym_plan.active) {
            try self.state_accs.resize(self.gpa, n_inits);
        }
        var i: u32 = 0;
        while (i < n_inits) : (i += 1) {
            const prow = init_packed[i * stride ..][0..stride];
            if (sym_plan.active) {
                const fp = try self.direct_sym.packed_orbit_full_fp(
                    self.gpa,
                    schema,
                    sym_plan,
                    prow,
                );
                _ = try fresh.put(self.gpa, fp, i);
            } else {
                const acc = packed_row.slot_fp_full(schema, leaves, prow);
                const fp = mix128(acc);
                _ = try fresh.put(self.gpa, fp, i);
                if (self.frontier == null) {
                    self.record_curr_accs.items[i] = acc;
                } else {
                    self.state_accs.items[i] = acc;
                }
            }
        }
        if (self.frontier == null) self.state_accs.clearAndFree(self.gpa);
        self.fps.deinit(self.gpa);
        self.fps = fresh;
    }

    fn make_pred_pctx(
        self: *const Checker,
        cur_slots: []const packed_row.LeafId,
        nxt_slots: ?[]const packed_row.LeafId,
        wbuf: ?*const packed_row.WorkerLeafBuf,
        op_cache: ?*packed_row.WorkerOpCache,
    ) general_ir.PackedExecCtx {
        assert(self.packed_active);
        assert(cur_slots.len == self.packed_schema.total_slots);
        const has_pc = self.packed_code.code.len > 0;
        return .{
            .schema = &self.packed_schema,
            .leaves = &self.packed_leaves,
            .wbuf = wbuf,
            .op_cache = op_cache,
            .cur_slots = cur_slots,
            .nxt_slots = nxt_slots,
            .code = if (has_pc) self.packed_code.code else null,
            .spans = if (has_pc) self.packed_code.spans else null,
            .rec_entries = self.packed_code.rec_entries,
            .bitset_descs = self.packed_code.bitset_descs,
            .bitset_masks = self.packed_code.bitset_masks,
            .pcode = if (has_pc) &self.packed_code else null,
            .type_cache = if (self.packed_code.type_sets.len > 0) &self.packed_type_cache else null,
        };
    }

    fn sync_leaf_range_cache(self: *Checker) BfsError!bool {
        assert(self.packed_active);
        const cur = self.packed_leaves.count();
        assert(self.leaf_range_synced <= cur);
        if (cur == self.leaf_range_synced) return true;
        if (self.packed_sym.active) {
            const ok = self.packed_sym.sync_global_leaves(
                self.gpa,
                &self.packed_leaves,
                &self.direct_sym,
                &self.env.pool,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
            if (!ok) return false;
        }
        if (self.env.compiled.range_sets.len > 0) {
            try self.leaf_range_cache.sync(
                self.gpa,
                &self.env.pool,
                &self.packed_leaves,
                self.env.compiled.range_sets,
                &self.env.compiled.range_var_masks,
            );
        }
        if (self.packed_code.type_sets.len > 0) {
            try self.packed_type_cache.sync(
                self.gpa,
                &self.env.pool,
                &self.packed_leaves,
                self.packed_code.type_sets,
                &self.packed_code.type_var_masks,
            );
        }
        try self.packed_dispatch.sync(
            self.gpa,
            &self.env.pool,
            &self.packed_schema,
            &self.packed_leaves,
            self.env.compiled.actions,
        );
        try self.leaf_pred_cache.sync(
            self.gpa,
            &self.vm,
            self.env,
            &self.packed_schema,
            &self.packed_leaves,
            &self.packed_code,
            &self.packed_type_cache,
        );
        if (self.dense_active) try self.sync_dense_ords();
        self.leaf_range_synced = cur;
        return true;
    }

    const PackedExpandResult = union(enum) {
        ok,
        failure: Failure,
        fallback_unpacked,
    };

    const MasterInternCtx = struct {
        ck: *Checker,
    };

    fn intern_leaf_master_cb(
        ctx_ptr: *anyopaque,
        pool: *value.ValuePool,
        vid: ValueId,
    ) packed_row.PackError!packed_row.LeafId {
        const ctx: *MasterInternCtx = @ptrCast(@alignCast(ctx_ptr));
        assert(vid != none);
        assert(ctx.ck.packed_active);
        return ctx.ck.packed_leaves.intern_master(ctx.ck.gpa, pool, vid);
    }

    inline fn maybe_reset_packed_scratch(self: *Checker) void {
        assert(self.packed_active);
        assert(self.env.frozen);
        maybe_reset_packed_scratch_env(self.env);
    }

    fn expand_packed(
        self: *Checker,
        sid: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!PackedExpandResult {
        assert(self.packed_active);
        assert(sid < self.total_distinct);
        self.maybe_reset_packed_scratch();
        const raw_cur = self.read_packed_row(sid, &self.packed_cur_buf);
        if (raw_cur.ptr != &self.packed_cur_buf) {
            @memcpy(self.packed_cur_buf[0..raw_cur.len], raw_cur);
        }
        const cur_slots = self.packed_cur_buf[0..raw_cur.len];
        value.truncate_list(&self.packed_rows, 0);
        value.truncate_list(&self.acts, 0);
        if (!try self.sync_leaf_range_cache()) {
            self.need_restart_unpacked = true;
            return .fallback_unpacked;
        }
        var mctx: MasterInternCtx = .{ .ck = self };
        const interner: packed_row.LeafInterner = .{
            .ctx = @ptrCast(&mctx),
            .leaves = &self.packed_leaves,
            .intern_fn = intern_leaf_master_cb,
        };
        var stutter_count: u32 = 0;
        const exp_res = try self.expand_actions_packed_master(
            sid,
            cur_slots,
            interner,
            &stutter_count,
        );
        switch (exp_res) {
            .ok => {},
            .shape_mismatch => {
                self.env.reset_scratch();
                self.need_restart_unpacked = true;
                return .fallback_unpacked;
            },
            .eval_err => |f| {
                const res = self.finish_packed_eval_err(sid, lvl, cur_slots, f);
                self.env.reset_scratch();
                return res;
            },
        }
        if (self.acts.items.len + stutter_count == 0 and deadlock) {
            self.env.reset_scratch();
            return .{ .failure = .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = sid,
            } };
        }
        self.generated += stutter_count;
        const cres = try self.commit_serial_packed_succs(sid, lvl, cur_slots);
        if (cres != .ok) self.env.reset_scratch();
        return cres;
    }

    inline fn can_fast_stutter(self: *const Checker) bool {
        assert(self.packed_active);
        assert(self.n <= general_ir.max_mask_vars);
        return !self.record and self.trace_log == null and self.opts.capture_graph_max == 0 and
            (self.hooks == null or self.hooks.?.on_step_fn == null) and
            self.env.constraints.items.len == 0 and
            self.env.action_constraints.items.len == 0 and
            self.env.implied_actions.items.len == 0;
    }

    const MasterExpRes = union(enum) { ok, shape_mismatch, eval_err: Failure };

    fn finish_packed_eval_err(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        f: Failure,
    ) BfsError!PackedExpandResult {
        assert(self.packed_active);
        assert(sid < self.total_distinct);
        if (self.acts.items.len > 0 and !self.opts.continue_on_error) {
            const partial = try self.commit_serial_packed_succs(sid, lvl, cur_slots);
            switch (partial) {
                .ok => {},
                .failure => |vf| {
                    if (f.message) |m| self.gpa.free(m);
                    return .{ .failure = vf };
                },
                .fallback_unpacked => {
                    if (f.message) |m| self.gpa.free(m);
                    return .fallback_unpacked;
                },
            }
        }
        return .{ .failure = f };
    }

    fn expand_actions_packed_master(
        self: *Checker,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        stutter_out: *u32,
    ) BfsError!MasterExpRes {
        assert(self.packed_active);
        assert(cur_slots.len == self.packed_schema.total_slots);
        const env = self.env;
        const cm = &env.compiled;
        var pctx: general_ir.PackedExecCtx = .{
            .schema = &self.packed_schema,
            .leaves = &self.packed_leaves,
            .interner = interner,
            .op_cache = &self.packed_op_cache,
            .cur_slots = cur_slots,
            .out_packed_rows = &self.packed_rows,
            .out_packed_gpa = self.gpa,
            .code = if (self.packed_code.code.len > 0) self.packed_code.code else null,
            .spans = if (self.packed_code.spans.len > 0) self.packed_code.spans else null,
            .rec_entries = self.packed_code.rec_entries,
            .bitset_descs = self.packed_code.bitset_descs,
            .bitset_masks = self.packed_code.bitset_masks,
            .pcode = if (self.packed_code.code.len > 0) &self.packed_code else null,
            .type_cache = if (self.packed_code.type_sets.len > 0) &self.packed_type_cache else null,
            .dense_bits_ptr = if (self.dense_active and self.dense_flat_table.len > 0 and
                self.can_fast_stutter()) @intFromPtr(self.dense_bits.ptr) else 0,
            .dense_table_ptr = if (self.dense_active and self.dense_flat_table.len > 0 and
                self.can_fast_stutter()) @intFromPtr(self.dense_flat_table.ptr) else 0,
        };
        return self.expand_actions_packed_master_dispatch(
            cm,
            sid,
            cur_slots,
            interner,
            &pctx,
            stutter_out,
        );
    }

    fn expand_actions_packed_master_dispatch(
        self: *Checker,
        cm: *const general_ir.CompiledModel,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        stutter_out: *u32,
    ) BfsError!MasterExpRes {
        assert(self.packed_active and cur_slots.len == self.packed_schema.total_slots);
        const n_acts = self.env.actions.items.len;
        const p_entries = self.packed_code.action_entries;
        var batch_opt = self.vm.prepare_action_batch(
            cm,
            self.env,
            pctx,
            self.n,
            &self.acts,
            self.can_fast_stutter(),
        );
        const bp: ?*general_ir.VmExec.PackedActionBatch = if (batch_opt != null)
            &batch_opt.?
        else
            null;
        if (n_acts <= 64) {
            var active = self.packed_dispatch.compute_active_mask(cur_slots, n_acts);
            if (bp) |b| if (general_ir.VmExec.batch_has_native_loop(b) and p_entries.len > 0) {
                return self.run_native_action_batch_master(
                    cm,
                    p_entries,
                    sid,
                    cur_slots,
                    interner,
                    pctx,
                    b,
                    &active,
                    stutter_out,
                );
            };
            while (active != 0) {
                const ai: usize = @intCast(@ctz(active));
                active &= active - 1;
                const r = try self.run_one_action_packed_master(
                    cm,
                    p_entries,
                    sid,
                    ai,
                    cur_slots,
                    interner,
                    pctx,
                    bp,
                    stutter_out,
                );
                if (r != .ok) return r;
            }
            return .ok;
        }
        return self.expand_actions_packed_master_wide(
            cm,
            p_entries,
            sid,
            n_acts,
            cur_slots,
            interner,
            pctx,
            bp,
            stutter_out,
        );
    }

    fn expand_actions_packed_master_wide(
        self: *Checker,
        cm: *const general_ir.CompiledModel,
        p_entries: []const u32,
        sid: u32,
        n_acts: usize,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        bp: ?*general_ir.VmExec.PackedActionBatch,
        stutter_out: *u32,
    ) BfsError!MasterExpRes {
        assert(self.packed_active and n_acts > 64);
        for (0..n_acts) |ai| {
            if (self.packed_dispatch.should_skip(ai, cur_slots)) continue;
            const r = try self.run_one_action_packed_master(
                cm,
                p_entries,
                sid,
                ai,
                cur_slots,
                interner,
                pctx,
                bp,
                stutter_out,
            );
            if (r != .ok) return r;
        }
        return .ok;
    }

    fn run_native_action_batch_master(
        self: *Checker,
        cm: *const general_ir.CompiledModel,
        p_entries: []const u32,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        bp: *general_ir.VmExec.PackedActionBatch,
        active: *u64,
        stutter_out: *u32,
    ) BfsError!MasterExpRes {
        assert(self.packed_active and p_entries.len > 0);
        while (active.* != 0) {
            const res = try general_ir.VmExec.exec_action_batch_mask(
                bp,
                p_entries,
                active,
                stutter_out,
            );
            switch (res) {
                .done => return .ok,
                .uncompiled_ai => |ai| {
                    const r = try self.run_one_action_packed_master(
                        cm,
                        p_entries,
                        sid,
                        ai,
                        cur_slots,
                        interner,
                        pctx,
                        bp,
                        stutter_out,
                    );
                    if (r != .ok) return r;
                },
                .fallback_ai => |ai| {
                    if (pctx.shape_mismatch) {
                        self.packed_mismatch_mask |= pctx.mismatch_var_mask;
                        return .shape_mismatch;
                    }
                    const r = try self.expand_action_packed_master_fb(
                        sid,
                        ai,
                        cur_slots,
                        interner,
                    );
                    if (r != .ok) return r;
                },
                .eval_failed => {
                    const ai = bp.vm.jit_ctx.action_id;
                    const r = try self.expand_action_packed_master_fb(
                        sid,
                        ai,
                        cur_slots,
                        interner,
                    );
                    if (r != .ok) return r;
                },
            }
        }
        return .ok;
    }

    inline fn run_one_action_packed_master(
        self: *Checker,
        cm: *const general_ir.CompiledModel,
        p_entries: []const u32,
        sid: u32,
        ai: usize,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        batch_ptr: ?*general_ir.VmExec.PackedActionBatch,
        stutter_out: *u32,
    ) BfsError!MasterExpRes {
        assert(ai < cm.actions.len);
        assert(self.packed_active);
        const entry = if (ai < p_entries.len) p_entries[ai] else cm.actions[ai].fast_body_entry;
        if (entry != general_ir.invalid_pc) {
            const ar = if (batch_ptr) |bp|
                try general_ir.VmExec.exec_action_batch_one(
                    bp,
                    entry,
                    @intCast(ai),
                    stutter_out,
                )
            else
                try self.vm.exec_action_packed(
                    cm,
                    entry,
                    self.env,
                    pctx,
                    self.n,
                    &self.acts,
                    @intCast(ai),
                );
            if (pctx.shape_mismatch) {
                self.packed_mismatch_mask |= pctx.mismatch_var_mask;
                return .shape_mismatch;
            }
            if (ar == .done) return .ok;
        }
        return self.expand_action_packed_master_fb(sid, @intCast(ai), cur_slots, interner);
    }

    noinline fn expand_action_packed_master_fb(
        self: *Checker,
        sid: u32,
        ai: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
    ) BfsError!MasterExpRes {
        assert(self.packed_active);
        assert(ai < self.env.actions.items.len);
        var cur_buf: [packed_row.max_vars]ValueId = undefined;
        const cur_row = materialize_row_buf(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            &self.env.pool,
            cur_slots,
            &cur_buf,
        ) catch return error.OutOfMemory;
        value.truncate_list(&self.rows, 0);
        const acts_before = self.acts.items.len;
        var deferred_err: ?Failure = null;
        errdefer if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
        self.eval_fallbacks += 1;
        self.env.eval_next_one(ai, cur_row, &self.rows, &self.acts) catch |err| {
            deferred_err = try self.spec_eval_failure(err, "", sid, null, -1);
        };
        const pack_res = try self.pack_fb_rows(sid, acts_before, interner);
        if (pack_res != .ok) {
            if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
            value.truncate_list(&self.acts, acts_before);
            value.truncate_list(
                &self.packed_rows,
                acts_before * @as(usize, self.packed_schema.total_slots),
            );
            return pack_res;
        }
        if (deferred_err) |df| return .{ .eval_err = df };
        return .ok;
    }

    fn pack_fb_rows(
        self: *Checker,
        sid: u32,
        acts_before: usize,
        interner: packed_row.LeafInterner,
    ) BfsError!MasterExpRes {
        assert(self.packed_active);
        assert(self.acts.items.len >= acts_before);
        const added = self.acts.items.len - acts_before;
        const stride: usize = self.packed_schema.total_slots;
        const n = self.n;
        var k: usize = 0;
        while (k < added) : (k += 1) {
            const dst_start = self.packed_rows.items.len;
            try self.packed_rows.resize(self.gpa, dst_start + stride);
            const dst = self.packed_rows.items[dst_start..][0..stride];
            const r = self.rows.items[k * n .. (k + 1) * n];
            var vi: u16 = 0;
            while (vi < n) : (vi += 1) {
                const st = self.packed_schema.var_slot_start[vi];
                const cnt = self.packed_schema.var_slot_count[vi];
                packed_row.pack_node(
                    &self.packed_schema,
                    interner,
                    &self.env.pool,
                    self.packed_schema.var_roots[vi],
                    r[vi],
                    dst[st..][0..cnt],
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ShapeMismatch => {
                        self.packed_mismatch_mask |= (@as(u64, 1) << @intCast(vi));
                        return .shape_mismatch;
                    },
                    error.LeafTableFull => return .shape_mismatch,
                    error.EvalFailed => {
                        return .{
                            .eval_err = try self.spec_eval_failure(
                                error.EvalFailed,
                                "",
                                sid,
                                null,
                                -1,
                            ),
                        };
                    },
                };
            }
        }
        return .ok;
    }

    fn ensure_recent_fps(self: *Checker) BfsError!void {
        assert(!self.record);
        assert(self.packed_active);
        if (self.recent_fps.len > 0 or self.total_distinct < recent_fp_min_states) return;
        const buf = try self.gpa.alloc(value.Fp128, recent_fp_len);
        @memset(buf, value.Fp128.zero);
        self.recent_fps = buf;
    }

    inline fn recent_fp_hit(self: *const Checker, fp: value.Fp128) bool {
        assert(self.recent_fps.len == 0 or self.recent_fps.len == recent_fp_len);
        assert(!self.record);
        if (self.recent_fps.len == 0 or fp.eql(.zero)) return false;
        const idx: usize = @intCast((fp.hi ^ (fp.lo >> 17)) & recent_fp_mask);
        return self.recent_fps[idx].eql(fp);
    }

    inline fn recent_fp_insert(self: *Checker, fp: value.Fp128) void {
        assert(self.recent_fps.len == 0 or self.recent_fps.len == recent_fp_len);
        assert(!self.record);
        if (self.recent_fps.len == 0 or fp.eql(.zero)) return;
        const idx: usize = @intCast((fp.hi ^ (fp.lo >> 17)) & recent_fp_mask);
        self.recent_fps[idx] = fp;
    }

    fn ensure_fast_fps(self: *Checker) BfsError!void {
        assert(self.packed_active and !self.record and !self.dense_active);
        assert(self.n == self.env.var_count());
        if (self.fast_fps_active or self.total_distinct < fast_fp_min_states) return;
        if (self.worker_pool != null or self.fast_fps_blocked or self.fp_spill_limit > 0 or
            self.opts.force_zero_fp or self.exact_keys_active() or self.opts.checkpoint_mins > 0 or
            self.opts.checkpoint_levels > 0 or self.opts.store_dir != null) return;
        const cap: u64 = @max(@as(u64, self.fps.capacity()), 8192);
        var fset = try FastFpSet128.init(self.gpa, cap);
        errdefer fset.deinit(self.gpa);
        for (self.fps.groups) |*grp| {
            for (0..group_width) |lane| {
                if (grp.ctrl[lane] >= 0x80) fset.place_empty(grp.fps[lane]);
            }
        }
        assert(fset.count() == self.fps.size);
        self.fps.deinit(self.gpa);
        self.fast_fps = fset;
        self.fast_fps_active = true;
    }

    fn migrate_fast_fps_to_fps(self: *Checker) BfsError!void {
        assert(self.fast_fps_active and !self.record);
        assert(self.fps.groups.len == 0);
        const total: u64 = self.fast_fps.count();
        var cap: u64 = @max(@as(u64, self.fast_fps.buckets.len) * 4, 8192);
        while ((cap / 4) * 3 <= total) {
            if (cap > std.math.maxInt(u64) / 2) return error.OutOfMemory;
            cap *= 2;
        }
        var next = try FpSet128.init_mode(self.gpa, cap, false);
        errdefer next.deinit(self.gpa);
        if (self.fast_fps.has_zero) next.place_empty(.zero, 0);
        for (self.fast_fps.buckets) |*bkt| {
            for (bkt.fps) |fp| {
                if (fp.lo != 0 or fp.hi != 0) next.place_empty(fp, 0);
            }
        }
        assert(next.size == total);
        next.table_grows = self.fps.table_grows + self.fast_fps.table_grows;
        self.fast_fps.deinit(self.gpa);
        self.fps = next;
        self.fast_fps_active = false;
        self.fast_fps_blocked = true;
    }

    fn sync_packed_batch_leaves(self: *Checker, n_succ: usize) BfsError!bool {
        assert(self.packed_active);
        assert(self.packed_rows.items.len >= n_succ * self.packed_schema.total_slots);
        if (self.leaf_range_synced >= self.packed_leaves.val_ids.items.len) return true;
        const stride: usize = self.packed_schema.total_slots;
        const raw = &self.packed_schema.slot_is_raw;
        const vidx = &self.packed_schema.slot_var_idx;
        for (0..n_succ) |k| {
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            for (t_slots, 0..) |lid, si| {
                if (!raw[si] and lid >= self.leaf_range_synced) {
                    self.packed_leaves.mark_var(lid, vidx[si]);
                }
            }
        }
        return self.sync_leaf_range_cache();
    }

    fn collect_fast_packed_cands(
        self: *Checker,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        base: usize,
        end: usize,
    ) BfsError!usize {
        assert(self.packed_active and !self.record);
        assert(base <= end and end - base <= self.fast_cands.len);
        const stride: usize = self.packed_schema.total_slots;
        var n_cands: usize = 0;
        for (base..end) |k| {
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            var changed_mask: u64 = 0;
            const key = try self.serial_packed_fp(sid, cur_slots, t_slots, cur_acc, &changed_mask);
            if (self.recent_fp_hit(key.fp)) continue;
            if (self.fast_fps_active) {
                self.fast_fps.prefetch(key.fp);
            } else {
                const g: usize = @intCast(key.fp.lo & self.fps.group_mask);
                @prefetch(&self.fps.groups[g], .{ .rw = .read, .locality = 0 });
            }
            self.fast_cands[n_cands] = .{
                .k = k,
                .fp = key.fp,
                .acc = key.acc,
                .changed_mask = changed_mask,
            };
            n_cands += 1;
        }
        return n_cands;
    }

    fn prefetch_fp_lanes(self: *const Checker, n_cands: usize) void {
        assert(n_cands <= self.fast_cands.len);
        assert(!self.fast_fps_active and self.fps.groups.len == self.fps.group_mask + 1);
        for (self.fast_cands[0..n_cands]) |c| {
            const g: usize = @intCast(c.fp.lo & self.fps.group_mask);
            const grp = &self.fps.groups[g];
            const hits = match_byte(&grp.ctrl, tag_byte(c.fp));
            if (hits != 0) {
                const lane: usize = @intCast(@ctz(hits));
                @prefetch(&grp.fps[lane], .{ .rw = .read, .locality = 1 });
            }
        }
    }

    fn commit_serial_packed_fast(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(self.packed_active and !self.record and !self.dense_active);
        assert(self.env.implied_actions.items.len == 0);
        const n_succ = self.acts.items.len;
        if (!try self.sync_packed_batch_leaves(n_succ)) {
            self.need_restart_unpacked = true;
            return null;
        }
        try self.ensure_recent_fps();
        try self.ensure_fast_fps();
        const stride: usize = self.packed_schema.total_slots;
        const inv_mask = self.packed_inv_read_mask;
        var base: usize = 0;
        while (base < n_succ) {
            const end = @min(n_succ, base + self.fast_cands.len);
            const n_cands = try self.collect_fast_packed_cands(sid, cur_slots, cur_acc, base, end);
            if (!self.fast_fps_active and n_cands >= 2) self.prefetch_fp_lanes(n_cands);
            for (self.fast_cands[0..n_cands]) |c| {
                const is_hit = if (self.fast_fps_active)
                    try self.fast_fps.put(self.gpa, c.fp)
                else
                    (try self.fps.put(self.gpa, c.fp, self.total_distinct)) != null;
                self.recent_fp_insert(c.fp);
                if (is_hit) continue;
                fresh.* += 1;
                const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
                const ai: i32 = @intCast(self.acts.items[c.k]);
                _ = try self.store_serial_packed_state(
                    sid,
                    lvl,
                    t_slots,
                    c.acc,
                    ai,
                    @intCast(c.k),
                );
                if ((c.changed_mask & inv_mask) != 0) {
                    if (try self.check_serial_packed_preds(
                        sid,
                        lvl,
                        cur_slots,
                        t_slots,
                        c.changed_mask,
                        ai,
                        true,
                        true,
                    )) |f| {
                        self.generated += c.k + 1;
                        return f;
                    }
                }
            }
            base = end;
        }
        self.generated += n_succ;
        return null;
    }

    inline fn can_fast_serial_batch(self: *const Checker, level_end: u32) bool {
        assert(self.head <= level_end);
        assert(self.metadata_valid());
        return self.packed_active and !self.dense_active and !self.record and
            self.frontier != null and self.trace_log == null and
            self.opts.capture_graph_max == 0 and self.hooks == null and
            self.max_distinct_cap == 0 and self.opts.cancel_flag == null and
            self.env.constraints.items.len == 0 and self.env.action_constraints.items.len == 0 and
            self.env.implied_actions.items.len == 0 and level_end - self.head >= 2;
    }

    fn collect_batch_packed_cands(
        self: *Checker,
        front_first: u32,
        n_states: usize,
        p_cur: *usize,
        base: usize,
        end: usize,
    ) BfsError!usize {
        assert(self.packed_active and self.frontier != null);
        assert(base <= end and end - base <= self.fast_cands.len);
        const stride: usize = self.packed_schema.total_slots;
        const curr_packed = self.frontier.?.curr_packed.items;
        var n_cands: usize = 0;
        var p = p_cur.*;
        for (base..end) |k| {
            while (p + 1 < n_states and k >= self.batch_succ_end[p]) : (p += 1) {}
            const psid = self.batch_sids[p];
            const cur_slots = curr_packed[(psid - front_first) * stride ..][0..stride];
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            var changed_mask: u64 = 0;
            const key = try self.serial_packed_fp(
                psid,
                cur_slots,
                t_slots,
                self.batch_accs[p],
                &changed_mask,
            );
            if (self.recent_fp_hit(key.fp)) continue;
            if (self.fast_fps_active) {
                self.fast_fps.prefetch(key.fp);
            } else {
                const g: usize = @intCast(key.fp.lo & self.fps.group_mask);
                @prefetch(&self.fps.groups[g], .{ .rw = .read, .locality = 0 });
            }
            self.fast_cands[n_cands] = .{
                .k = k,
                .fp = key.fp,
                .acc = key.acc,
                .changed_mask = changed_mask,
                .parent_idx = @intCast(p),
            };
            n_cands += 1;
        }
        p_cur.* = p;
        return n_cands;
    }

    fn check_batch_cand_preds(
        self: *Checker,
        front_first: u32,
        lvl: u32,
        stride: usize,
        psid: u32,
        t_slots: []const packed_row.LeafId,
        c: FastPackedCand,
        ai: i32,
    ) BfsError!?Failure {
        assert(self.packed_active and self.frontier != null);
        assert(t_slots.len == stride);
        const c_off = (psid - front_first) * stride;
        const cur_slots = self.frontier.?.curr_packed.items[c_off..][0..stride];
        const f = (try self.check_serial_packed_preds(
            psid,
            lvl,
            cur_slots,
            t_slots,
            c.changed_mask,
            ai,
            true,
            true,
        )) orelse return null;
        const pi: usize = c.parent_idx;
        self.head += @intCast(pi + 1);
        for (0..pi + 1) |j| self.generated += self.batch_stutters[j];
        self.generated += c.k + 1;
        return f;
    }

    fn commit_batch_packed(
        self: *Checker,
        lvl: u32,
        front_first: u32,
        n_states: usize,
    ) BfsError!?Failure {
        assert(self.packed_active and self.frontier != null and n_states > 0 and n_states <= 16);
        const n_succ = self.acts.items.len;
        if (!try self.sync_packed_batch_leaves(n_succ)) {
            self.need_restart_unpacked = true;
            return null;
        }
        try self.ensure_recent_fps();
        try self.ensure_fast_fps();
        const stride: usize = self.packed_schema.total_slots;
        const inv_mask = self.packed_inv_read_mask;
        var p_cur: usize = 0;
        var base: usize = 0;
        while (base < n_succ) {
            const end = @min(n_succ, base + self.fast_cands.len);
            const n_cands = try self.collect_batch_packed_cands(
                front_first,
                n_states,
                &p_cur,
                base,
                end,
            );
            if (!self.fast_fps_active and n_cands >= 2) self.prefetch_fp_lanes(n_cands);
            for (self.fast_cands[0..n_cands]) |c| {
                const is_hit = if (self.fast_fps_active)
                    try self.fast_fps.put(self.gpa, c.fp)
                else
                    (try self.fps.put(self.gpa, c.fp, self.total_distinct)) != null;
                self.recent_fp_insert(c.fp);
                if (is_hit) continue;
                self.batch_fresh[c.parent_idx] += 1;
                const psid = self.batch_sids[c.parent_idx];
                const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
                const ai: i32 = @intCast(self.acts.items[c.k]);
                const ord: u32 = @intCast(c.k - self.batch_succ_start[c.parent_idx]);
                _ = try self.store_serial_packed_state(psid, lvl, t_slots, c.acc, ai, ord);
                if ((c.changed_mask & inv_mask) != 0) {
                    const f_opt = try self.check_batch_cand_preds(
                        front_first,
                        lvl,
                        stride,
                        psid,
                        t_slots,
                        c,
                        ai,
                    );
                    if (f_opt) |f| return f;
                }
            }
            base = end;
        }
        self.head += @intCast(n_states);
        for (0..n_states) |p| self.generated += self.batch_stutters[p];
        self.generated += n_succ;
        for (0..n_states) |p| try self.record_outdegree(self.batch_fresh[p]);
        return null;
    }

    fn init_batch_pctx(
        self: *Checker,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
    ) general_ir.PackedExecCtx {
        assert(self.packed_active);
        assert(cur_slots.len == self.packed_schema.total_slots);
        return .{
            .schema = &self.packed_schema,
            .leaves = &self.packed_leaves,
            .interner = interner,
            .op_cache = &self.packed_op_cache,
            .cur_slots = cur_slots,
            .out_packed_rows = &self.packed_rows,
            .out_packed_gpa = self.gpa,
            .code = if (self.packed_code.code.len > 0) self.packed_code.code else null,
            .spans = if (self.packed_code.spans.len > 0) self.packed_code.spans else null,
            .rec_entries = self.packed_code.rec_entries,
            .bitset_descs = self.packed_code.bitset_descs,
            .bitset_masks = self.packed_code.bitset_masks,
            .pcode = if (self.packed_code.code.len > 0) &self.packed_code else null,
            .type_cache = if (self.packed_code.type_sets.len > 0) &self.packed_type_cache else null,
        };
    }

    inline fn expand_one_in_batch(
        self: *Checker,
        cm: *const general_ir.CompiledModel,
        n_acts: usize,
        p_entries: []const u32,
        sid: u32,
        cur_slots: []const packed_row.LeafId,
        interner: packed_row.LeafInterner,
        pctx: *general_ir.PackedExecCtx,
        bp_opt: ?*general_ir.VmExec.PackedActionBatch,
        stutters: *u32,
    ) BfsError!MasterExpRes {
        assert(self.packed_active and cur_slots.len == self.packed_schema.total_slots);
        const bp = bp_opt orelse {
            return self.expand_actions_packed_master(sid, cur_slots, interner, stutters);
        };
        pctx.cur_slots = cur_slots;
        bp.orig_cur_slots = cur_slots;
        bp.vm.jit_ctx.cur_ptr = @intFromPtr(cur_slots.ptr);
        var active = self.packed_dispatch.compute_active_mask(cur_slots, n_acts);
        return self.run_native_action_batch_master(
            cm,
            p_entries,
            sid,
            cur_slots,
            interner,
            pctx,
            bp,
            &active,
            stutters,
        );
    }

    inline fn record_batch_slot(
        self: *Checker,
        idx: usize,
        sid: u32,
        s_start: u32,
        s_end: u32,
        stutters: u32,
    ) void {
        assert(idx < 16 and s_start <= s_end);
        assert(sid < self.total_distinct);
        self.batch_sids[idx] = sid;
        self.batch_accs[idx] = if (self.packed_sym.active) .zero else self.state_acc(sid);
        self.batch_succ_start[idx] = s_start;
        self.batch_succ_end[idx] = s_end;
        self.batch_fresh[idx] = 0;
        self.batch_stutters[idx] = stutters;
    }

    fn expand_batch_packed_loop(
        self: *Checker,
        front_first: u32,
        level_end: u32,
        deadlock: bool,
        interner: packed_row.LeafInterner,
        deferred_fail: *?Failure,
    ) BfsError!usize {
        assert(self.packed_active and self.frontier != null and self.head < level_end);
        const stride: usize = self.packed_schema.total_slots;
        const cm = &self.env.compiled;
        const n_acts = self.env.actions.items.len;
        const p_entries = self.packed_code.action_entries;
        const first_off = (self.head - front_first) * stride;
        var pctx = self.init_batch_pctx(
            self.frontier.?.curr_packed.items[first_off..][0..stride],
            interner,
        );
        const ok = self.can_fast_stutter();
        var batch_opt = self.vm.prepare_action_batch(cm, self.env, &pctx, self.n, &self.acts, ok);
        const fast_native = n_acts <= 64 and p_entries.len > 0 and batch_opt != null and
            general_ir.VmExec.batch_has_native_loop(&batch_opt.?);
        var n_states: usize = 0;
        var cur_sid = self.head;
        while (n_states < 16 and cur_sid < level_end and self.acts.items.len < 64) {
            const sid = cur_sid;
            const c_off = (sid - front_first) * stride;
            const cur_slots = self.frontier.?.curr_packed.items[c_off..][0..stride];
            const s_start: u32 = @intCast(self.acts.items.len);
            var stutters: u32 = 0;
            self.env.cdot_extra_generated = 0;
            const bp_opt = if (fast_native) &batch_opt.? else null;
            const exp_res = try self.expand_one_in_batch(
                cm,
                n_acts,
                p_entries,
                sid,
                cur_slots,
                interner,
                &pctx,
                bp_opt,
                &stutters,
            );
            const extra_gen: u32 = @intCast(self.env.cdot_extra_generated);
            self.env.cdot_extra_generated = 0;
            self.env.reset_scratch();
            const step = try self.handle_batch_step_res(
                exp_res,
                n_states,
                sid,
                s_start,
                stride,
                stutters,
                extra_gen,
                deadlock,
                deferred_fail,
            );
            if (!step.keep_going) return step.n_states;
            cur_sid += 1;
            n_states = step.n_states;
        }
        return n_states;
    }

    const BatchStepOut = struct { n_states: usize, keep_going: bool };

    fn handle_batch_step_res(
        self: *Checker,
        exp_res: MasterExpRes,
        n_states: usize,
        sid: u32,
        s_start: u32,
        stride: usize,
        stutters: u32,
        extra_gen: u32,
        deadlock: bool,
        deferred_fail: *?Failure,
    ) BfsError!BatchStepOut {
        assert(self.packed_active and stride > 0);
        if (exp_res == .shape_mismatch) {
            value.truncate_list(&self.acts, s_start);
            value.truncate_list(&self.packed_rows, @as(usize, s_start) * stride);
            self.need_restart_unpacked = true;
            return .{ .n_states = n_states, .keep_going = false };
        }
        const s_end: u32 = @intCast(self.acts.items.len);
        if (exp_res == .eval_err) {
            deferred_fail.* = exp_res.eval_err;
            if (s_end > s_start and !self.opts.continue_on_error) {
                self.record_batch_slot(n_states, sid, s_start, s_end, stutters + extra_gen);
                return .{ .n_states = n_states + 1, .keep_going = false };
            }
            value.truncate_list(&self.acts, s_start);
            value.truncate_list(&self.packed_rows, @as(usize, s_start) * stride);
            return .{ .n_states = n_states, .keep_going = false };
        }
        if ((s_end - s_start) + stutters == 0 and deadlock) {
            deferred_fail.* = .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = sid,
            };
            return .{ .n_states = n_states, .keep_going = false };
        }
        self.record_batch_slot(n_states, sid, s_start, s_end, stutters + extra_gen);
        return .{ .n_states = n_states + 1, .keep_going = true };
    }

    fn step_serial_packed_batch(
        self: *Checker,
        lvl: u32,
        level_end: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.packed_active and self.frontier != null and self.head < level_end);
        const front_first = self.frontier.?.first;
        value.truncate_list(&self.packed_rows, 0);
        value.truncate_list(&self.acts, 0);
        if (!try self.sync_leaf_range_cache()) {
            self.need_restart_unpacked = true;
            return null;
        }
        var mctx: MasterInternCtx = .{ .ck = self };
        const interner: packed_row.LeafInterner = .{
            .ctx = @ptrCast(&mctx),
            .leaves = &self.packed_leaves,
            .intern_fn = intern_leaf_master_cb,
        };
        var deferred_fail: ?Failure = null;
        const n_states = try self.expand_batch_packed_loop(
            front_first,
            level_end,
            deadlock,
            interner,
            &deferred_fail,
        );
        errdefer if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
        if (self.need_restart_unpacked) {
            if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
            return null;
        }
        if (n_states > 0) {
            if (try self.commit_batch_packed(lvl, front_first, n_states)) |f| {
                if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
                return f;
            }
            if (self.need_restart_unpacked) {
                if (deferred_fail) |df| if (df.message) |m| self.gpa.free(m);
                return null;
            }
        }
        if (deferred_fail) |f| return f;
        if (self.head == level_end) {
            self.env.reset_scratch();
            self.frontier.?.advance_packed(self.gpa, self.count());
            self.direct_sym.begin_level();
        }
        self.sync_stats(lvl);
        return self.maybe_periodic_live();
    }

    inline fn changed_var_mask_fast(
        self: *const Checker,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
    ) u64 {
        assert(s_slots.len == t_slots.len and s_slots.len == self.packed_schema.total_slots);
        assert(self.packed_active);
        const sv = &self.packed_schema.slot_var_idx;
        var m: u64 = 0;
        for (s_slots, t_slots, 0..) |a, b, si| {
            if (a != b) m |= @as(u64, 1) << @intCast(sv[si]);
        }
        return m;
    }

    fn collect_dense_cands(self: *Checker, base: usize, end: usize) usize {
        assert(self.packed_active and self.dense_active);
        assert(base <= end and end - base <= self.dense_cands.len);
        const stride: usize = self.packed_schema.total_slots;
        var n_cands: usize = 0;
        for (base..end) |k| {
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            const idx = self.encode_dense_state(t_slots) orelse std.math.maxInt(u32);
            if (idx != std.math.maxInt(u32)) {
                @prefetch(&self.dense_bits[idx >> 6], .{ .rw = .write, .locality = 1 });
            }
            self.dense_cands[n_cands] = .{ .k = k, .idx = idx };
            n_cands += 1;
        }
        return n_cands;
    }

    fn check_dense_cand_preds(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        ai: i32,
        k: usize,
        force: bool,
    ) BfsError!?Failure {
        assert(self.packed_active and self.dense_active);
        assert(cur_slots.len == t_slots.len);
        const cm = self.changed_var_mask_fast(cur_slots, t_slots);
        if (!force and (cm & self.packed_inv_read_mask) == 0) return null;
        const res = try self.check_serial_packed_preds(
            sid,
            lvl,
            cur_slots,
            t_slots,
            cm,
            ai,
            true,
            true,
        );
        if (res) |f| {
            self.generated += k + 1;
            return f;
        }
        return null;
    }

    fn commit_serial_packed_dense(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(self.packed_active and self.dense_active);
        assert(self.env.implied_actions.items.len == 0);
        const n_succ = self.acts.items.len;
        if (!try self.sync_packed_batch_leaves(n_succ)) {
            self.need_restart_unpacked = true;
            return null;
        }
        const stride: usize = self.packed_schema.total_slots;
        var base: usize = 0;
        while (base < n_succ) {
            const end = @min(n_succ, base + self.dense_cands.len);
            const n_cands = self.collect_dense_cands(base, end);
            for (self.dense_cands[0..n_cands]) |c| {
                const t_slots = self.packed_rows.items[c.k * stride ..][0..stride];
                const ai: i32 = @intCast(self.acts.items[c.k]);
                if (c.idx == std.math.maxInt(u32)) {
                    if (try self.check_dense_cand_preds(
                        sid,
                        lvl,
                        cur_slots,
                        t_slots,
                        ai,
                        c.k,
                        true,
                    )) |f| return f;
                    self.need_restart_unpacked = true;
                    return null;
                }
                const w = &self.dense_bits[c.idx >> 6];
                const bit = @as(u64, 1) << @intCast(c.idx & 63);
                if ((w.* & bit) != 0) continue;
                w.* |= bit;
                fresh.* += 1;
                _ = try self.store_serial_packed_state(sid, lvl, t_slots, .zero, ai, @intCast(c.k));
                if (try self.check_dense_cand_preds(
                    sid,
                    lvl,
                    cur_slots,
                    t_slots,
                    ai,
                    c.k,
                    false,
                )) |f| return f;
            }
            base = end;
        }
        self.generated += n_succ;
        return null;
    }

    fn commit_serial_packed_succs(
        self: *Checker,
        sid: u32,
        lvl: u32,
        cur_slots: []const packed_row.LeafId,
    ) BfsError!PackedExpandResult {
        assert(self.packed_active);
        assert(sid < self.total_distinct);
        const stride: usize = self.packed_schema.total_slots;
        const cur_acc: value.Fp128 = if (self.packed_sym.active or self.dense_active)
            .zero
        else
            self.state_acc(sid);
        self.generated += self.env.cdot_extra_generated;
        var fresh: u32 = 0;
        const env = self.env;
        if (self.dense_active) {
            if (try self.commit_serial_packed_dense(sid, lvl, cur_slots, &fresh)) |f| {
                return .{ .failure = f };
            }
            if (self.need_restart_unpacked) return .fallback_unpacked;
            try self.record_outdegree(fresh);
            return .ok;
        }
        if (!self.record and
            env.constraints.items.len == 0 and env.action_constraints.items.len == 0 and
            env.implied_actions.items.len == 0)
        {
            if (try self.commit_serial_packed_fast(sid, lvl, cur_slots, cur_acc, &fresh)) |f| {
                return .{ .failure = f };
            }
            if (self.need_restart_unpacked) return .fallback_unpacked;
            try self.record_outdegree(fresh);
            return .ok;
        }
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            self.generated += 1;
            const t_slots = self.packed_rows.items[k * stride ..][0..stride];
            const ai: i32 = @intCast(self.acts.items[k]);
            if (try self.process_serial_packed_one(
                sid,
                lvl,
                cur_slots,
                t_slots,
                cur_acc,
                ai,
                @intCast(k),
                &fresh,
            )) |f| return .{ .failure = f };
            if (self.need_restart_unpacked) return .fallback_unpacked;
        }
        try self.record_outdegree(fresh);
        return .ok;
    }

    fn check_serial_packed_constraints(
        self: *Checker,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        ai: i32,
        in_model: *bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        const env = self.env;
        if (env.constraints.items.len > 0) {
            var cctx = self.make_pred_pctx(t_slots, null, null, &self.packed_op_cache);
            in_model.* = self.all_hold_packed_master(
                env.constraints.items,
                env.compiled.constraints,
                self.packed_code.con_entries,
                &cctx,
                s_slots,
                changed_mask,
            ) catch |err| return try self.packed_eval_err(
                err,
                "Evaluating state constraint failed.\n",
                sid,
                t_slots,
                ai,
            );
        }
        if (in_model.* and env.action_constraints.items.len > 0) {
            var actx = self.make_pred_pctx(s_slots, t_slots, null, &self.packed_op_cache);
            in_model.* = self.all_hold_packed_master(
                env.action_constraints.items,
                env.compiled.action_constraints,
                self.packed_code.acon_entries,
                &actx,
                null,
                std.math.maxInt(u64),
            ) catch |err| return try self.packed_eval_err(
                err,
                "Evaluating action constraint failed.\n",
                sid,
                t_slots,
                ai,
            );
        }
        return null;
    }

    fn store_serial_packed_state(
        self: *Checker,
        sid: u32,
        lvl: u32,
        t_slots: []const packed_row.LeafId,
        acc: value.Fp128,
        ai: i32,
        ordinal: u32,
    ) BfsError!u32 {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        const id = self.total_distinct;
        if (self.frontier) |*front| {
            const need_acc = !self.packed_sym.active and !self.dense_active;
            try front.next_packed.ensureUnusedCapacity(self.gpa, t_slots.len);
            if (need_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.parent.ensureUnusedCapacity(self.gpa, 1);
            try self.step.ensureUnusedCapacity(self.gpa, 1);
            front.next_packed.appendSliceAssumeCapacity(t_slots);
            if (need_acc) front.next_accs.appendAssumeCapacity(acc);
            self.parent.appendAssumeCapacity(sid);
            self.step.appendAssumeCapacity(ordinal);
        } else {
            try self.record_next_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.parent.ensureUnusedCapacity(self.gpa, 1);
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            try self.packed_all.append_row(self.gpa, t_slots);
            self.record_next_accs.appendAssumeCapacity(acc);
            self.parent.appendAssumeCapacity(sid);
            self.level.appendAssumeCapacity(lvl + 1);
            self.act.appendAssumeCapacity(ai);
        }
        self.total_distinct += 1;
        self.depth = @max(self.depth, lvl + 1);
        return id;
    }

    fn serial_packed_fp(
        self: *Checker,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        changed_mask: *u64,
    ) BfsError!PackedFpKey {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        if (self.packed_sym.active) {
            const od = try self.direct_sym.packed_orbit_delta_fp(
                self.gpa,
                &self.packed_schema,
                &self.packed_sym,
                null,
                sid,
                s_slots,
                t_slots,
            );
            changed_mask.* = od.changed_mask;
            return .{ .fp = od.fp, .acc = .zero };
        }
        const sf = packed_row.slot_fp_delta(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            s_slots,
            t_slots,
            cur_acc,
        );
        changed_mask.* = sf.changed_mask;
        return .{ .fp = mix128(sf.acc), .acc = sf.acc };
    }

    fn sync_packed_one_leaves(self: *Checker, t_slots: []const packed_row.LeafId) BfsError!bool {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        if (self.leaf_range_synced >= self.packed_leaves.val_ids.items.len) return true;
        for (t_slots, 0..) |lid, si| {
            if (!self.packed_schema.slot_is_raw[si] and lid >= self.leaf_range_synced) {
                self.packed_leaves.mark_var(lid, self.packed_schema.slot_var_idx[si]);
            }
        }
        return self.sync_leaf_range_cache();
    }

    fn process_serial_packed_one(
        self: *Checker,
        sid: u32,
        lvl: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        cur_acc: value.Fp128,
        ai: i32,
        ordinal: u32,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        if (!try self.sync_packed_one_leaves(t_slots)) {
            self.need_restart_unpacked = true;
            return null;
        }
        var changed_mask: u64 = 0;
        const key = try self.serial_packed_fp(sid, s_slots, t_slots, cur_acc, &changed_mask);
        var in_model = true;
        if (try self.check_serial_packed_constraints(
            sid,
            s_slots,
            t_slots,
            changed_mask,
            ai,
            &in_model,
        )) |f| {
            return f;
        }
        var unseen = true;
        if (in_model) {
            if (!self.record) try self.ensure_recent_fps();
            if (!self.record and self.recent_fp_hit(key.fp)) {
                unseen = false;
            } else {
                const hit_id: ?u32 = if (self.fast_fps_active)
                    (if (try self.fast_fps.put(self.gpa, key.fp)) 0 else null)
                else
                    try self.fps.put(self.gpa, key.fp, self.total_distinct);
                if (!self.record) self.recent_fp_insert(key.fp);
                unseen = hit_id == null;
                const dst_id = if (unseen) blk: {
                    fresh.* += 1;
                    break :blk try self.store_serial_packed_state(
                        sid,
                        lvl,
                        t_slots,
                        key.acc,
                        ai,
                        ordinal,
                    );
                } else hit_id.?;
                if (self.record) _ = try self.append_edge_meta(sid, dst_id, ai);
            }
        }
        return self.check_serial_packed_preds(
            sid,
            lvl,
            s_slots,
            t_slots,
            changed_mask,
            ai,
            unseen,
            in_model,
        );
    }

    fn check_serial_packed_implied(
        self: *Checker,
        sid: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        ai: i32,
        unseen: bool,
        in_model: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(self.env.implied_actions.items.len > 0);
        var actx = self.make_pred_pctx(s_slots, t_slots, null, &self.packed_op_cache);
        var which: usize = 0;
        const bad = self.first_false_packed_master(
            self.env.implied_actions.items,
            self.env.compiled.implied_actions,
            self.packed_code.imp_entries,
            &actx,
            null,
            std.math.maxInt(u64),
            &which,
        ) catch |err| return try self.packed_eval_err(
            err,
            "Evaluating action property failed.\n",
            sid,
            t_slots,
            ai,
        );
        if (bad) |p| {
            return try self.packed_violation(
                .action_property,
                p,
                sid,
                t_slots,
                ai,
                unseen,
                in_model,
            );
        }
        return null;
    }

    fn check_serial_packed_preds(
        self: *Checker,
        sid: u32,
        lvl: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        changed_mask: u64,
        ai: i32,
        unseen: bool,
        in_model: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        const env = self.env;
        if (unseen and env.invariants.items.len > 0) {
            self.sync_stats(lvl + 1);
            var ictx = self.make_pred_pctx(t_slots, null, null, &self.packed_op_cache);
            var which: usize = 0;
            const bad = self.first_false_packed_master(
                env.invariants.items,
                env.compiled.invariants,
                self.packed_code.inv_entries,
                &ictx,
                s_slots,
                changed_mask,
                &which,
            ) catch |err| return try self.packed_inv_err(
                err,
                sid,
                lvl,
                s_slots,
                t_slots,
                ai,
                in_model,
            );
            if (bad) |p| {
                var f = try self.packed_violation(
                    .invariant,
                    p,
                    sid,
                    t_slots,
                    ai,
                    unseen,
                    in_model,
                );
                f.violated_inv_idx = @intCast(which);
                return f;
            }
        }
        if (env.implied_actions.items.len == 0) return null;
        self.sync_stats(lvl);
        return self.check_serial_packed_implied(sid, s_slots, t_slots, ai, unseen, in_model);
    }

    fn eval_pred_packed_master(
        self: *Checker,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pctx: *general_ir.PackedExecCtx,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(pctx.schema.active);
        if (try self.eval_packed_compiled(p, cp, packed_entry, pctx)) |b| return b;
        var cur_buf: [packed_row.max_vars]ValueId = undefined;
        var nxt_buf: [packed_row.max_vars]ValueId = undefined;
        const cur_row = try materialize_row_buf(
            pctx.schema,
            pctx.leaves,
            null,
            &self.env.pool,
            pctx.cur_slots,
            &cur_buf,
        );
        const nxt_row: ?[]const ValueId = if (pctx.nxt_slots) |ns|
            try materialize_row_buf(pctx.schema, pctx.leaves, null, &self.env.pool, ns, &nxt_buf)
        else
            null;
        self.eval_fallbacks += 1;
        return self.env.eval_pred(p, cur_row, nxt_row);
    }

    fn eval_pred_packed_master_inc(
        self: *Checker,
        p: Pred,
        cp: ?general_ir.CompiledPred,
        packed_entry: u32,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        changed_mask: u64,
    ) value.Error!bool {
        assert(p.node != invalid);
        assert(pctx.schema.active);
        if (s_slots) |ss| {
            if (cp) |ci| {
                if (ci.source_node == p.node and ci.masks_closed and ci.is_pure_total) {
                    if (ci.all_covered) return true;
                    if ((changed_mask & ci.read_cur_mask) == 0) return true;
                    if (ci.clause_len > 0) {
                        const r = try eval_clauses_packed(
                            &self.vm,
                            self.env,
                            ci,
                            pctx,
                            ss,
                            &self.leaf_range_cache,
                            &self.leaf_pred_cache,
                            changed_mask,
                            packed_row.slot_mask_all,
                        );
                        if (r == .hold) return true;
                        if (r == .violated) return false;
                    }
                }
            }
        }
        return self.eval_pred_packed_master(p, cp, packed_entry, pctx);
    }

    fn all_hold_packed_master(
        self: *Checker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        packed_entries: []const u32,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        changed_mask: u64,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(pctx.schema.active);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            const pe = if (k < packed_entries.len) packed_entries[k] else general_ir.invalid_pc;
            if (!try self.eval_pred_packed_master_inc(p, cp, pe, pctx, s_slots, changed_mask)) {
                return false;
            }
        }
        return true;
    }

    fn first_false_packed_master(
        self: *Checker,
        preds: []const Pred,
        compiled: []const general_ir.CompiledPred,
        packed_entries: []const u32,
        pctx: *general_ir.PackedExecCtx,
        s_slots: ?[]const packed_row.LeafId,
        changed_mask: u64,
        which: *usize,
    ) value.Error!?Pred {
        assert(preds.len <= std.math.maxInt(u32));
        assert(pctx.schema.active);
        for (preds, 0..) |p, k| {
            const cp: ?general_ir.CompiledPred = if (k < compiled.len) compiled[k] else null;
            const pe = if (k < packed_entries.len) packed_entries[k] else general_ir.invalid_pc;
            if (!try self.eval_pred_packed_master_inc(p, cp, pe, pctx, s_slots, changed_mask)) {
                which.* = k;
                return p;
            }
        }
        return null;
    }

    noinline fn materialize_extra_row(
        self: *Checker,
        t_slots: []const packed_row.LeafId,
    ) BfsError![]const ValueId {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        try self.expand_row.resize(self.gpa, self.n);
        var tmp: [packed_row.max_vars]ValueId = undefined;
        const raw = materialize_row_buf(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            &self.env.pool,
            t_slots,
            &tmp,
        ) catch return error.OutOfMemory;
        for (raw, 0..) |v, i| {
            self.expand_row.items[i] = self.env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
        }
        return self.expand_row.items;
    }

    noinline fn packed_eval_err(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        sid: u32,
        t_slots: []const packed_row.LeafId,
        ai: i32,
    ) BfsError!Failure {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        const t_row = try self.materialize_extra_row(t_slots);
        return self.spec_eval_failure(err, prefix, sid, t_row, ai);
    }

    noinline fn packed_inv_err(
        self: *Checker,
        err: value.Error,
        sid: u32,
        lvl: u32,
        s_slots: []const packed_row.LeafId,
        t_slots: []const packed_row.LeafId,
        ai: i32,
        in_model: bool,
    ) BfsError!Failure {
        assert(self.packed_active);
        assert(s_slots.len == t_slots.len);
        var s_buf: [packed_row.max_vars]ValueId = undefined;
        const s_row = materialize_row_buf(
            &self.packed_schema,
            &self.packed_leaves,
            null,
            &self.env.pool,
            s_slots,
            &s_buf,
        ) catch return error.OutOfMemory;
        const t_row = try self.materialize_extra_row(t_slots);
        var failing = self.env.invariants.items[0];
        for (self.env.invariants.items) |p| {
            _ = self.env.eval_pred(p, t_row, null) catch {
                failing = p;
                break;
            };
        }
        return self.invariant_failure(
            err,
            failing,
            .{ .sid = sid, .lvl = lvl, .s = s_row, .t = t_row, .ai = ai },
            in_model,
        );
    }

    noinline fn packed_violation(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        sid: u32,
        t_slots: []const packed_row.LeafId,
        ai: i32,
        unseen: bool,
        in_model: bool,
    ) BfsError!Failure {
        assert(self.packed_active);
        assert(t_slots.len == self.packed_schema.total_slots);
        const t_row = try self.materialize_extra_row(t_slots);
        const new_id: u32 = if (in_model and unseen) self.count() - 1 else no_parent;
        return self.violation_at(status, p, sid, new_id, t_row, ai, in_model and unseen);
    }

    inline fn can_use_atomic_record(self: *const Checker) bool {
        assert(self.packed_active);
        assert(self.metadata_valid());
        return self.record and !self.packed_sym.active and
            !self.has_symmetry() and !self.opts.wants_exact_graph() and
            self.opts.capture_graph_max == 0 and self.trace_log == null and
            (self.hooks == null or self.hooks.?.on_step_fn == null);
    }

    fn prepare_parallel_packed_pool(
        self: *Checker,
        batch_end: u32,
        level_end: u32,
        deadlock: bool,
    ) BfsError!*GeneralWorkerPool {
        assert(self.packed_active and !self.fast_fps_active);
        assert(batch_end > self.head and batch_end <= level_end);
        const wcount: u32 = @min(self.opts.workers, max_general_workers);
        if (self.worker_pool == null) {
            self.worker_pool = try GeneralWorkerPool.create(self.gpa, self, wcount);
        }
        const pool = self.worker_pool.?;
        const batch_len = batch_end - self.head;
        const per_w: usize = (batch_len + wcount - 1) / wcount;
        for (pool.workers) |*w| {
            w.reset_level();
            try w.reserve_packed_level(per_w, self.packed_schema.total_slots);
            try w.env.sync_worker(self.env, null);
        }
        if (!self.record or self.can_use_atomic_record()) {
            try self.fps.prepare_atomic(self.gpa, batch_len);
            pool.atomic_fps = &self.fps;
            try pool.level_set.prepare(self.gpa, batch_len, false);
        } else {
            pool.atomic_fps = null;
            try pool.level_set.prepare(self.gpa, batch_len, true);
        }
        const target_chunks = wcount * 8;
        const per_chunk = (batch_len + target_chunks - 1) / target_chunks;
        const min_chunk: u32 = if (batch_len >= wcount * 64) 32 else 8;
        const chunk_size: u32 = @intCast(@max(min_chunk, @min(256, per_chunk)));
        const num_chunks: u32 = (batch_len + chunk_size - 1) / chunk_size;
        try pool.chunks.resize(self.gpa, num_chunks);
        @memset(pool.chunks.items, .{});
        pool.checker = self;
        pool.packed_mode = true;
        pool.level_start = self.head;
        pool.level_end = batch_end;
        pool.full_level_end = level_end;
        pool.chunk_size = chunk_size;
        pool.num_chunks = num_chunks;
        pool.deadlock = deadlock;
        pool.next_chunk.store(0, .monotonic);
        pool.min_fail_parent.store(no_parent, .monotonic);
        pool.need_serial_flag.store(false, .monotonic);
        pool.shape_mismatch_flag.store(false, .monotonic);
        pool.mismatch_var_lo.store(0, .monotonic);
        pool.mismatch_var_hi.store(0, .monotonic);
        pool.oom_flag.store(false, .monotonic);
        return pool;
    }

    fn run_parallel_level_packed(
        self: *Checker,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(batch_end > self.head and batch_end <= level_end);
        if (!try self.sync_leaf_range_cache()) {
            self.need_restart_unpacked = true;
            return null;
        }
        if (self.fast_fps_active) try self.migrate_fast_fps_to_fps();
        const pool = try self.prepare_parallel_packed_pool(batch_end, level_end, deadlock);
        try pool.ensure_threads();
        pool.dispatch(.expand);
        pool.packed_mode = false;
        self.fold_worker_interp_steps(pool);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        if (pool.shape_mismatch_flag.load(.acquire) or pool.need_serial_flag.load(.acquire)) {
            if (pool.shape_mismatch_flag.load(.acquire) and !pool.need_serial_flag.load(.acquire)) {
                const lo: u64 = pool.mismatch_var_lo.load(.acquire);
                const hi: u64 = pool.mismatch_var_hi.load(.acquire);
                self.packed_mismatch_mask |= lo | (hi << 32);
            }
            self.need_restart_unpacked = true;
            return null;
        }
        return self.commit_parallel_packed_level(pool, batch_end, level_end, lvl, deadlock);
    }

    fn mark_used_worker_leaves(self: *const Checker, w: *GeneralWorker) BfsError!bool {
        assert(self.packed_active);
        const n_new = w.leaf_buf.vals.items.len;
        assert(n_new > 0);
        try w.leaf_buf.remap.resize(self.gpa, n_new);
        @memset(w.leaf_buf.remap.items, packed_row.leaf_none);
        try w.leaf_buf.var_masks.resize(self.gpa, n_new);
        @memset(w.leaf_buf.var_masks.items, 0);
        const stride: usize = self.packed_schema.total_slots;
        const raw = &self.packed_schema.slot_is_raw;
        const vidx = &self.packed_schema.slot_var_idx;
        var any_used = false;
        for (w.packed_succs.items) |ps| {
            if (!ps.has_local_leaf or ps.row_start == invalid) continue;
            const src = w.staged_packed.items[ps.row_start..][0..stride];
            for (src, 0..) |lid, si| {
                if (!raw[si] and (lid & packed_row.local_leaf_bit) != 0) {
                    const li = lid & ~packed_row.local_leaf_bit;
                    w.leaf_buf.remap.items[li] = 1;
                    w.leaf_buf.var_masks.items[li] |= (@as(u64, 1) << @intCast(vidx[si]));
                    any_used = true;
                }
            }
        }
        return any_used;
    }

    fn merge_worker_leaves(self: *Checker, pool: *GeneralWorkerPool) BfsError!bool {
        assert(self.packed_active);
        assert(pool.workers.len <= max_general_workers);
        for (pool.workers) |*w| {
            if (w.leaf_buf.vals.items.len == 0) continue;
            if (!try self.mark_used_worker_leaves(w)) continue;
            self.env.pool.pro_map.clear();
            std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
            w.env.pool.shared_curr = null;
            w.env.pool.curr_entries = 0;
            defer {
                std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                self.env.pool.pro_map.clear();
            }
            for (w.leaf_buf.vals.items, 0..) |sv, li| {
                if (w.leaf_buf.remap.items[li] == packed_row.leaf_none) continue;
                const vfp = w.leaf_buf.fps.items[li];
                const hit = self.packed_leaves.lookup_frozen_fp(
                    &w.env.pool,
                    sv,
                    vfp,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                };
                if (hit) |existing| {
                    self.packed_leaves.mark_var_mask(existing, w.leaf_buf.var_masks.items[li]);
                    w.leaf_buf.remap.items[li] = existing;
                    continue;
                }
                const pvid = self.env.pool.promote_from(
                    &w.env.pool,
                    sv,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return false,
                };
                const glid = self.packed_leaves.intern_perm(
                    self.gpa,
                    &self.env.pool,
                    pvid,
                ) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ShapeMismatch, error.LeafTableFull, error.EvalFailed => return false,
                };
                assert(self.packed_leaves.fp_of(glid).eql(vfp));
                if (self.packed_sym.active and glid == self.packed_sym.synced_leaves) {
                    try self.packed_sym.copy_from_worker(self.gpa, &w.local_sym, li);
                }
                self.packed_leaves.mark_var_mask(glid, w.leaf_buf.var_masks.items[li]);
                w.leaf_buf.remap.items[li] = glid;
            }
        }
        return true;
    }

    fn commit_parallel_packed_level(
        self: *Checker,
        pool: *GeneralWorkerPool,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(batch_end > self.head and batch_end <= level_end);
        const fail_sid = pool.min_fail_parent.load(.acquire);
        const merged = try self.merge_worker_leaves(pool);
        if (!merged) {
            self.need_restart_unpacked = true;
            return null;
        }
        if (self.record) {
            if (fail_sid == no_parent and pool.workers.len > 1 and
                self.can_parallel_commit_packed_record(pool))
            {
                try self.commit_chunks_packed_record_parallel(pool, lvl);
            } else {
                if (pool.atomic_fps != null) try self.fps.strip_uncommitted(self.gpa);
                try self.commit_chunks_packed_record(pool, fail_sid, lvl);
            }
        } else if (fail_sid == no_parent and pool.workers.len > 1 and
            self.can_parallel_commit_packed(pool))
        {
            try self.commit_chunks_packed_parallel(pool, lvl);
        } else {
            try self.commit_chunks_packed(pool, fail_sid, lvl);
        }
        var any_full = false;
        for (pool.workers) |*w| {
            if (w.had_table_full) any_full = true;
            w.reset_level();
        }
        if (fail_sid != no_parent or any_full) {
            for (pool.workers) |*w| w.invalidate_seen_cache();
        }
        if (fail_sid != no_parent) {
            if (!self.record) try self.fps.strip_uncommitted(self.gpa);
            return self.finish_parallel_fail_sid_packed(fail_sid, level_end, lvl, deadlock);
        }
        assert(self.head == batch_end);
        if (self.head == level_end) {
            if (self.frontier) |*front| {
                front.advance_packed(self.gpa, self.count());
                self.direct_sym.begin_level();
            } else {
                self.advance_record_accs(level_end);
            }
        }
        return null;
    }

    fn finish_parallel_fail_sid_packed(
        self: *Checker,
        fail_sid: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.packed_active);
        assert(fail_sid < level_end and self.head <= fail_sid);
        defer self.env.reset_scratch();
        self.direct_sym.orbit_parent_sid = no_parent;
        while (self.head <= fail_sid) {
            const sid = self.head;
            self.head += 1;
            self.sync_stats(lvl);
            switch (try self.expand_packed(sid, lvl, deadlock)) {
                .ok => {
                    if (self.head == level_end) {
                        self.env.reset_scratch();
                        if (self.frontier) |*front| {
                            front.advance_packed(self.gpa, self.count());
                            self.direct_sym.begin_level();
                        } else {
                            self.advance_record_accs(level_end);
                        }
                    }
                },
                .failure => |f| return f,
                .fallback_unpacked => {
                    self.need_restart_unpacked = true;
                    return null;
                },
            }
        }
        return null;
    }

    inline fn prefetch_packed_slot(self: *const Checker, pf_slot: u32) void {
        assert(self.packed_active);
        assert(self.fps.owner_sids.len == self.fps.capacity());
        if (pf_slot == no_parent) return;
        @prefetch(&self.fps.owner_sids[pf_slot], .{ .rw = .read, .locality = 1, .cache = .data });
        @prefetch(&self.fps.groups[pf_slot / group_width], .{
            .rw = .write,
            .locality = 1,
            .cache = .data,
        });
    }

    inline fn commit_one_packed_succ(
        self: *Checker,
        front: *Frontier,
        w: *const GeneralWorker,
        sid: u32,
        ps: PackedPendingSucc,
        stride: usize,
        lvl: u32,
        atomic_grew: *bool,
    ) BfsError!bool {
        assert(self.packed_active);
        assert(sid < self.head);
        const won = if (ps.fp_slot != no_parent)
            (if (atomic_grew.*)
                self.fps.commit_by_fp(ps.fp, sid)
            else
                self.fps.commit_slot(ps.fp_slot, sid))
        else
            try self.fps.commit_or_put(self.gpa, ps.fp, sid, atomic_grew);
        if (!won) return false;
        const src = w.staged_packed.items[ps.row_start..][0..stride];
        if (!ps.has_local_leaf) {
            front.next_packed.appendSliceAssumeCapacity(src);
        } else {
            for (src, 0..) |lid, si| {
                const glid = if (!self.packed_schema.slot_is_raw[si] and
                    (lid & packed_row.local_leaf_bit) != 0)
                blk: {
                    const g = w.leaf_buf.remap.items[lid & ~packed_row.local_leaf_bit];
                    self.packed_leaves.mark_var(g, self.packed_schema.slot_var_idx[si]);
                    break :blk g;
                } else lid;
                front.next_packed.appendAssumeCapacity(glid);
            }
        }
        if (!self.packed_sym.active) front.next_accs.appendAssumeCapacity(ps.acc);
        self.parent.appendAssumeCapacity(sid);
        self.step.appendAssumeCapacity(ps.ordinal);
        self.total_distinct += 1;
        self.depth = @max(self.depth, lvl + 1);
        return true;
    }

    fn can_parallel_commit_packed(self: *const Checker, pool: *const GeneralWorkerPool) bool {
        assert(self.packed_active);
        assert(!self.record);
        if (self.trace_log != null or pool.num_chunks < 2) return false;
        var staged_total: usize = 0;
        for (pool.workers) |*w| {
            if (w.had_table_full) return false;
            staged_total += w.packed_succs.items.len;
        }
        const min_staged: usize = if (self.parallel_min_frontier == parallel_frontier_min_default)
            parallel_commit_min_staged
        else
            256;
        return staged_total >= min_staged;
    }

    fn can_parallel_commit_packed_record(
        self: *const Checker,
        pool: *const GeneralWorkerPool,
    ) bool {
        assert(self.packed_active and self.record);
        assert(pool.workers.len >= 1);
        if (pool.atomic_fps == null or pool.num_chunks < 2) return false;
        if (self.trace_log != null or
            (self.hooks != null and self.hooks.?.on_step_fn != null) or
            self.opts.capture_graph_max > 0)
        {
            return false;
        }
        var total_work: usize = 0;
        for (pool.workers) |*w| {
            if (w.had_table_full or w.had_high_deg) return false;
            total_work += w.packed_succs.items.len + w.packed_old_edges.items.len;
        }
        const min_work: usize = if (self.parallel_min_frontier == parallel_frontier_min_default)
            parallel_commit_min_staged
        else
            256;
        return total_work >= min_work;
    }

    fn scatter_packed_record_states(
        self: *Checker,
        pool: *GeneralWorkerPool,
        total_won: u32,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active and self.record and total_won > 0);
        assert(self.packed_all.count == self.count());
        if (self.packed_leaves.count() > 0) {
            try self.packed_all.ensure_width(self.gpa, @intCast(self.packed_leaves.count() - 1));
        }
        const old_states = self.count();
        const old_accs = self.record_next_accs.items.len;
        const old_parent = self.parent.items.len;
        const old_level = self.level.items.len;
        const old_act = self.act.items.len;
        try self.packed_all.reserve_rows(self.gpa, total_won);
        try self.record_next_accs.resize(self.gpa, old_accs + total_won);
        try self.parent.resize(self.gpa, old_parent + total_won);
        try self.level.resize(self.gpa, old_level + total_won);
        try self.act.resize(self.gpa, old_act + total_won);
        pool.commit_packed_all = &self.packed_all;
        pool.commit_state_base = old_states;
        pool.commit_lvl = lvl + 1;
        pool.commit_next_accs = self.record_next_accs.items[old_accs..];
        pool.commit_parent = self.parent.items[old_parent..];
        pool.commit_level = self.level.items[old_level..];
        pool.commit_act = self.act.items[old_act..];
        self.fps.size += total_won;
        self.total_distinct += total_won;
        self.depth = @max(self.depth, lvl + 1);
        pool.dispatch(.commit_scatter_record_states);
    }

    fn commit_chunks_packed_record_parallel(
        self: *Checker,
        pool: *GeneralWorkerPool,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active and self.record and pool.atomic_fps != null);
        assert(pool.num_chunks == pool.chunks.items.len);
        pool.oom_flag.store(false, .monotonic);
        pool.dispatch(.commit_count_packed_record);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        var total_won: u32 = 0;
        var total_edges: usize = 0;
        var total_gen: u64 = 0;
        var total_parents: u32 = 0;
        for (pool.chunks.items) |*cm| {
            cm.dst_offset = total_won;
            cm.edge_offset = total_edges;
            total_won += cm.won_count;
            total_edges += cm.edge_count;
            total_gen += cm.gen_count;
            total_parents += cm.parent_count;
        }
        self.head += total_parents;
        self.generated += total_gen;
        try self.merge_worker_outdegrees(pool);
        pool.commit_state_base = self.count();
        if (total_won > 0) try self.scatter_packed_record_states(pool, total_won, lvl);
        if (self.head > self.edge_deg.items.len) {
            try self.edge_deg.appendNTimes(self.gpa, 0, self.head - self.edge_deg.items.len);
        }
        if (total_edges > 0) {
            const old_edges = self.edge_to.items.len;
            try self.edge_to.resize(self.gpa, old_edges + total_edges);
            try self.edge_act.resize(self.gpa, old_edges + total_edges);
            pool.commit_edge_to = self.edge_to.items[old_edges..];
            pool.commit_edge_act = self.edge_act.items[old_edges..];
            pool.commit_edge_deg = self.edge_deg.items;
            pool.dispatch(.commit_scatter_record_edges);
        }
        if (self.head > 0) {
            self.last_edge_from = self.head - 1;
            self.last_edge_start = self.edge_to.items.len;
        }
    }

    fn merge_worker_outdegrees(self: *Checker, pool: *const GeneralWorkerPool) BfsError!void {
        assert(pool.workers.len <= max_general_workers);
        var max_len = self.outdeg.items.len;
        for (pool.workers) |*w| {
            var hi = w.outdeg.items.len;
            while (hi > 0 and w.outdeg.items[hi - 1] == 0) hi -= 1;
            if (hi > max_len) max_len = hi;
        }
        if (max_len > self.outdeg.items.len) {
            const old = self.outdeg.items.len;
            try self.outdeg.resize(self.gpa, max_len);
            @memset(self.outdeg.items[old..], 0);
        }
        for (pool.workers) |*w| {
            self.outdeg_count += w.outdeg_count;
            self.outdeg_sum += w.outdeg_sum;
            for (w.outdeg.items, 0..) |cnt, deg| {
                if (cnt > 0) self.outdeg.items[deg] += cnt;
            }
        }
        assert(self.outdeg_count <= self.head);
    }

    fn commit_chunks_packed_parallel(
        self: *Checker,
        pool: *GeneralWorkerPool,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active and !self.record);
        assert(pool.num_chunks == pool.chunks.items.len);
        pool.oom_flag.store(false, .monotonic);
        pool.dispatch(.commit_count_packed);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        var total_won: u32 = 0;
        var total_gen: u64 = 0;
        var total_parents: u32 = 0;
        for (pool.chunks.items) |*cm| {
            cm.dst_offset = total_won;
            total_won += cm.won_count;
            total_gen += cm.gen_count;
            total_parents += cm.parent_count;
        }
        self.head += total_parents;
        self.generated += total_gen;
        try self.merge_worker_outdegrees(pool);
        if (total_won == 0) return;
        const front = &(self.frontier.?);
        const stride: usize = self.packed_schema.total_slots;
        const old_next = front.next_packed.items.len / stride;
        const old_parent = self.parent.items.len;
        const old_step = self.step.items.len;
        try front.next_packed.resize(self.gpa, (old_next + total_won) * stride);
        if (!self.packed_sym.active) {
            try front.next_accs.resize(self.gpa, old_next + total_won);
            pool.commit_next_accs = front.next_accs.items[old_next..];
        } else {
            pool.commit_next_accs = &.{};
        }
        try self.parent.resize(self.gpa, old_parent + total_won);
        try self.step.resize(self.gpa, old_step + total_won);
        pool.commit_next_packed = front.next_packed.items[old_next * stride ..];
        pool.commit_parent = self.parent.items[old_parent..];
        pool.commit_step = self.step.items[old_step..];
        self.fps.size += total_won;
        self.total_distinct += total_won;
        self.depth = @max(self.depth, lvl + 1);
        pool.dispatch(.commit_scatter_packed);
    }

    fn commit_chunks_packed(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active);
        assert(pool.num_chunks == pool.chunks.items.len);
        const front = &(self.frontier.?);
        const stride: usize = self.packed_schema.total_slots;
        var atomic_grew = false;
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &pool.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const first_s = ps_slice[0].succ_start;
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            const chunk_succs = end_s - first_s;
            if (chunk_succs > 0) {
                try self.parent.ensureUnusedCapacity(self.gpa, chunk_succs);
                try self.step.ensureUnusedCapacity(self.gpa, chunk_succs);
                if (!self.packed_sym.active) {
                    try front.next_accs.ensureUnusedCapacity(self.gpa, chunk_succs);
                }
                try front.next_packed.ensureUnusedCapacity(self.gpa, chunk_succs * stride);
            }
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) return;
                assert(pp.sid == self.head);
                self.head += 1;
                self.generated += pp.gen_count;
                var fresh: u32 = 0;
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 24;
                    if (pf_idx < end_s and !atomic_grew) {
                        self.prefetch_packed_slot(w.packed_succs.items[pf_idx].fp_slot);
                    }
                    if (try self.commit_one_packed_succ(
                        front,
                        w,
                        pp.sid,
                        ps,
                        stride,
                        lvl,
                        &atomic_grew,
                    )) fresh += 1;
                }
                try self.record_outdegree(fresh);
            }
        }
    }

    inline fn remap_packed_row(
        self: *Checker,
        w: *const GeneralWorker,
        ps: PackedPendingSucc,
        stride: usize,
        buf: *[packed_row.max_flat_slots]packed_row.LeafId,
    ) []const packed_row.LeafId {
        assert(self.packed_active);
        assert(ps.row_start + stride <= w.staged_packed.items.len);
        const src = w.staged_packed.items[ps.row_start..][0..stride];
        if (!ps.has_local_leaf) return src;
        for (src, 0..) |lid, si| {
            buf[si] = if (!self.packed_schema.slot_is_raw[si] and
                (lid & packed_row.local_leaf_bit) != 0)
            blk: {
                const g = w.leaf_buf.remap.items[lid & ~packed_row.local_leaf_bit];
                self.packed_leaves.mark_var(g, self.packed_schema.slot_var_idx[si]);
                break :blk g;
            } else lid;
        }
        return buf[0..stride];
    }

    inline fn append_edge_fast(
        self: *Checker,
        sid: u32,
        dst: u32,
        ai: i32,
        fast: bool,
    ) BfsError!void {
        assert(sid < self.count() and dst < self.count());
        if (fast) {
            self.edge_to.appendAssumeCapacity(dst);
            self.edge_act.appendAssumeCapacity(ai);
            self.edge_deg.items[sid] += 1;
            return;
        }
        _ = try self.append_edge_meta(sid, dst, ai);
    }

    fn commit_one_packed_succ_record(
        self: *Checker,
        w: *const GeneralWorker,
        sid: u32,
        ps: PackedPendingSucc,
        stride: usize,
        lvl: u32,
        fast_edges: bool,
    ) BfsError!bool {
        assert(self.packed_active and self.record);
        assert(sid < self.head);
        if (ps.row_start == invalid) {
            const eid = self.fps.get(ps.fp).?;
            try self.append_edge_fast(sid, eid, ps.ai, fast_edges);
            return false;
        }
        const existing = try self.fps.put(self.gpa, ps.fp, self.count());
        if (existing) |eid| {
            try self.append_edge_fast(sid, eid, ps.ai, fast_edges);
            return false;
        }
        const id = self.count();
        var tmp: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        const row_slots = self.remap_packed_row(w, ps, stride, &tmp);
        try self.packed_all.append_row(self.gpa, row_slots);
        try self.record_next_accs.append(self.gpa, ps.acc);
        try self.parent.append(self.gpa, sid);
        try self.level.append(self.gpa, lvl + 1);
        try self.act.append(self.gpa, ps.ai);
        self.total_distinct += 1;
        self.depth = @max(self.depth, lvl + 1);
        try self.append_edge_fast(sid, id, ps.ai, fast_edges);
        return true;
    }

    fn commit_chunks_packed_record(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
    ) BfsError!void {
        assert(self.packed_active and self.record);
        assert(pool.num_chunks == pool.chunks.items.len);
        const stride: usize = self.packed_schema.total_slots;
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &pool.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const first_p = ps_slice[0];
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            const chunk_edges = (end_s - first_p.succ_start) +
                ((last_p.old_start + last_p.old_len) - first_p.old_start);
            if (chunk_edges > 0) {
                try self.edge_to.ensureUnusedCapacity(self.gpa, chunk_edges);
                try self.edge_act.ensureUnusedCapacity(self.gpa, chunk_edges);
            }
            const want_deg = @as(usize, last_p.sid) + 1;
            if (want_deg > self.edge_deg.items.len) {
                try self.edge_deg.appendNTimes(self.gpa, 0, want_deg - self.edge_deg.items.len);
            }
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) return;
                assert(pp.sid == self.head);
                self.head += 1;
                self.generated += pp.gen_count;
                const fast_edges = pp.old_len <= 64 and pp.succ_len <= 64;
                const olds = w.packed_old_edges.items[pp.old_start..][0..pp.old_len];
                if (fast_edges) {
                    self.last_edge_from = pp.sid;
                    self.last_edge_start = self.edge_to.items.len;
                    for (olds) |oe| {
                        self.edge_to.appendAssumeCapacity(oe.to);
                        self.edge_act.appendAssumeCapacity(oe.ai);
                    }
                    self.edge_deg.items[pp.sid] += pp.old_len;
                } else {
                    for (olds) |oe| _ = try self.append_edge_meta(pp.sid, oe.to, oe.ai);
                }
                var fresh: u32 = 0;
                const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 16;
                    if (pf_idx < end_s) {
                        const gi: usize = @intCast(
                            w.packed_succs.items[pf_idx].fp.lo & self.fps.group_mask,
                        );
                        @prefetch(&self.fps.groups[gi], .{ .rw = .write, .locality = 1 });
                    }
                    const add = try self.commit_one_packed_succ_record(
                        w,
                        pp.sid,
                        ps,
                        stride,
                        lvl,
                        fast_edges,
                    );
                    fresh += @intFromBool(add);
                }
                try self.record_outdegree(fresh);
            }
        }
    }

    fn run_parallel_level(
        self: *Checker,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(batch_end > self.head and batch_end <= level_end);
        assert(self.can_parallel_level(batch_end - self.head));
        if (self.fast_fps_active) try self.migrate_fast_fps_to_fps();
        const wcount: u32 = @min(self.opts.workers, max_general_workers);
        if (self.worker_pool == null) {
            self.worker_pool = try GeneralWorkerPool.create(self.gpa, self, wcount);
        }
        const pool = self.worker_pool.?;
        if (self.frontier) |*front| try front.prepare_parallel(self.env);
        const curr_arena: ?*const ValueArena = if (self.frontier) |*front|
            (if (front.level > 1) &self.env.pool.arenas[1] else null)
        else
            null;
        for (pool.workers) |*w| {
            w.reset_level();
            try w.env.sync_worker(self.env, curr_arena);
            w.curr_stage_flat = w.env.pool.curr_entries <= max_flat_curr_stage;
        }
        const batch_len = batch_end - self.head;
        const use_atomic_fp = !disk_store.is_wasm and self.env.view == null and
            (!self.has_symmetry() or self.direct_sym.active()) and
            !self.exact_keys_active() and !self.record and !self.por_plan.active() and
            self.fp_spill_limit == 0 and !self.has_spilled_fps() and self.hooks == null;
        if (use_atomic_fp) try self.fps.prepare_atomic(self.gpa, batch_len);
        const use_lset = !use_atomic_fp and self.env.view == null and
            (!self.has_symmetry() or (self.direct_sym.active() and !self.record)) and
            !self.exact_keys_active() and !self.por_plan.active();
        try pool.level_set.prepare(self.gpa, batch_len, use_lset);
        const target_chunks = wcount * 8;
        const per_chunk = (batch_len + target_chunks - 1) / target_chunks;
        const chunk_size: u32 = @intCast(@max(8, @min(64, per_chunk)));
        const num_chunks: u32 = (batch_len + chunk_size - 1) / chunk_size;
        try pool.chunks.resize(self.gpa, num_chunks);
        @memset(pool.chunks.items, .{});
        pool.checker = self;
        pool.atomic_fps = if (use_atomic_fp) &self.fps else null;
        pool.level_start = self.head;
        pool.level_end = batch_end;
        pool.full_level_end = level_end;
        pool.chunk_size = chunk_size;
        pool.num_chunks = num_chunks;
        pool.deadlock = deadlock;
        pool.next_chunk.store(0, .monotonic);
        pool.min_fail_parent.store(no_parent, .monotonic);
        pool.need_serial_flag.store(false, .monotonic);
        pool.oom_flag.store(false, .monotonic);
        try pool.ensure_threads();
        pool.dispatch(.expand);
        self.fold_worker_interp_steps(pool);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        if (pool.need_serial_flag.load(.acquire)) {
            if (use_atomic_fp) try self.fps.strip_uncommitted(self.gpa);
            self.parallel_disabled = true;
            return null;
        }
        return self.commit_parallel_level(pool, batch_end, level_end, lvl, deadlock);
    }

    fn dedup_parallel_batch_on_disk(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
    ) disk_store.StoreError!void {
        assert(self.has_spilled_fps());
        assert(pool.num_chunks == pool.chunks.items.len);
        const dfp = &(self.disk_fp.?);
        self.dedup_queries.clearRetainingCapacity();
        self.dedup_refs.clearRetainingCapacity();
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            const w = &pool.workers[cm.worker_id];
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) break;
                var si: u32 = 0;
                while (si < pp.succ_len) : (si += 1) {
                    const sidx = pp.succ_start + si;
                    const ps = w.succs.items[sidx];
                    if (ps.old_id != no_parent or ps.row_start == invalid) continue;
                    if (!dfp.bloom_may_contain(ps.fp)) continue;
                    if (self.fps.get(ps.fp) != null) continue;
                    const qi: u32 = @intCast(self.dedup_queries.items.len);
                    try self.dedup_queries.append(self.gpa, .{ .fp = ps.fp, .out_idx = qi });
                    try self.dedup_refs.append(self.gpa, .{
                        .worker_id = cm.worker_id,
                        .succ_idx = sidx,
                    });
                }
            }
        }
        const nq = self.dedup_queries.items.len;
        if (nq == 0) return;
        try self.dedup_hits.resize(self.gpa, nq);
        @memset(self.dedup_hits.items, false);
        disk_store.sort_and_bucket_queries(self.dedup_queries.items, &pool.dedup_starts);
        pool.dedup_store = dfp;
        pool.dedup_queries = self.dedup_queries.items;
        pool.dedup_hits = self.dedup_hits.items;
        pool.next_part.store(0, .monotonic);
        pool.dedup_err.store(0, .monotonic);
        pool.oom_flag.store(false, .monotonic);
        pool.dispatch(.dedup_disk);
        if (pool.oom_flag.load(.acquire)) return error.OutOfMemory;
        const err_code = pool.dedup_err.load(.acquire);
        if (err_code != 0) return decode_store_err(err_code);
        for (self.dedup_hits.items, 0..) |hit, qi| {
            if (!hit) continue;
            const ref = self.dedup_refs.items[qi];
            pool.workers[ref.worker_id].succs.items[ref.succ_idx].old_id = disk_seen_id;
        }
    }

    fn commit_parallel_level(
        self: *Checker,
        pool: *GeneralWorkerPool,
        batch_end: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(batch_end > self.head and batch_end <= level_end);
        assert(pool.num_chunks == pool.chunks.items.len);
        const fail_sid = pool.min_fail_parent.load(.acquire);
        if (self.has_spilled_fps()) {
            self.dedup_parallel_batch_on_disk(pool, fail_sid) catch |err| {
                return try self.store_failure("Disk fingerprint read failed", err);
            };
        }
        if (try self.commit_parallel_chunks_phase(pool, fail_sid, lvl)) |f| return f;
        if (fail_sid != no_parent) {
            if (pool.atomic_fps != null) try self.fps.strip_uncommitted(self.gpa);
            return self.finish_parallel_fail_sid(fail_sid, level_end, lvl, deadlock);
        }
        assert(self.head == batch_end);
        return self.finish_parallel_batch_end(level_end);
    }

    fn commit_parallel_chunks_phase(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
    ) BfsError!?Failure {
        assert(pool.num_chunks == pool.chunks.items.len);
        if (self.frontier) |*front| {
            var entry_bases: [max_general_workers]u32 = @splat(0);
            defer {
                for (pool.workers) |*w| w.reset_level();
                self.env.pool.pro_map.clear();
                front.temp_remap.clear();
            }
            try self.bulk_merge_worker_arenas(front, pool, &entry_bases);
            self.commit_chunks(pool, fail_sid, lvl, &entry_bases) catch |err| {
                return try self.store_failure("Disk store write failed", err);
            };
        } else {
            for (pool.workers) |*w| {
                std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                w.env.pool.shared_curr = null;
                w.env.pool.curr_entries = 0;
            }
            defer {
                for (pool.workers) |*w| {
                    std.mem.swap(ValueArena, &w.env.pool.arenas[1], &w.kept_arena);
                    w.reset_level();
                }
                self.env.pool.pro_map.clear();
            }
            self.commit_chunks(pool, fail_sid, lvl, null) catch |err| {
                return try self.store_failure("Disk store write failed", err);
            };
        }
        assert(self.metadata_valid());
        return null;
    }

    fn finish_parallel_fail_sid(
        self: *Checker,
        fail_sid: u32,
        level_end: u32,
        lvl: u32,
        deadlock: bool,
    ) BfsError!?Failure {
        assert(self.head == fail_sid and fail_sid < level_end);
        self.head += 1;
        self.sync_stats(lvl);
        if (try self.expand(fail_sid, lvl, level_end)) |f| return f;
        if (self.acts.items.len == 0 and deadlock) {
            return .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = fail_sid,
            };
        }
        self.perm_memo.clear();
        if (self.frontier) |*front| {
            front.reset_expansion(self.env);
            if (self.disk_frontier_active()) {
                if (self.head == level_end) {
                    self.disk_advance(front, self.count()) catch |err| {
                        return try self.store_failure("Disk frontier advance failed", err);
                    };
                } else {
                    self.disk_flush_next(front) catch |err| {
                        return try self.store_failure("Disk frontier spill failed", err);
                    };
                }
            } else if (self.head == front.end) {
                try front.advance(self.env, self.gpa, self.count());
                self.direct_sym.begin_level();
            }
        } else {
            self.env.reset_scratch();
        }
        return null;
    }

    fn finish_parallel_batch_end(self: *Checker, level_end: u32) BfsError!?Failure {
        assert(self.head <= level_end and level_end <= self.count());
        if (self.frontier) |*front| {
            if (self.disk_frontier_active()) {
                if (self.head == level_end) {
                    self.disk_advance(front, self.count()) catch |err| {
                        return try self.store_failure("Disk frontier advance failed", err);
                    };
                } else {
                    self.disk_flush_next(front) catch |err| {
                        return try self.store_failure("Disk frontier spill failed", err);
                    };
                }
            } else if (self.head == level_end) {
                try front.advance(self.env, self.gpa, self.count());
                self.direct_sym.begin_level();
            }
        }
        assert(self.metadata_valid());
        return null;
    }

    fn bulk_merge_worker_arenas(
        self: *Checker,
        front: *Frontier,
        pool: *GeneralWorkerPool,
        entry_bases: *[max_general_workers]u32,
    ) BfsError!void {
        assert(!self.exact_keys_active() and !self.record);
        assert(pool.workers.len <= max_general_workers);
        const next = &front.next_level_arena;
        var total_entries: usize = next.entries.items.len;
        var total_ids: usize = next.ids.items.len;
        for (pool.workers) |*w| {
            total_entries += w.kept_arena.entries.items.len;
            total_ids += w.kept_arena.ids.items.len;
        }
        if (total_entries >= value.arena_entries_max or total_ids > std.math.maxInt(u32)) {
            return error.OutOfMemory;
        }
        const alloc = self.env.gpa;
        try next.entries.ensureTotalCapacity(alloc, total_entries);
        try next.fps.ensureTotalCapacity(alloc, total_entries);
        try next.enums.ensureTotalCapacity(alloc, total_entries);
        try next.ids.ensureTotalCapacity(alloc, total_ids);
        for (pool.workers, 0..) |*w, wi| {
            const eb: u32 = @intCast(next.entries.items.len);
            const kb: u32 = @intCast(next.ids.items.len);
            entry_bases[wi] = eb;
            const src = &w.kept_arena;
            if (src.entries.items.len == 0) continue;
            if (w.has_shallow) front.next_has_shallow = true;
            next.entries.appendSliceAssumeCapacity(src.entries.items);
            next.fps.appendSliceAssumeCapacity(src.fps.items);
            next.enums.appendSliceAssumeCapacity(src.enums.items);
            next.ids.appendSliceAssumeCapacity(src.ids.items);
            if (eb != 0 or kb != 0) rebase_merged_entries(next, eb, kb);
        }
    }

    fn rebase_merged_entries(next: *ValueArena, eb: u32, kb: u32) void {
        assert(eb <= next.entries.items.len);
        assert(kb <= next.ids.items.len);
        for (next.entries.items[eb..]) |*e| {
            if (value.ValuePool.has_kids(e.tag)) {
                e.a += kb;
                if (eb != 0) {
                    const kcount = StoredValue.kid_count(e.*);
                    const first = if (e.tag == .record or e.tag == .rec_set) e.n else 0;
                    for (next.ids.items[e.a + first .. e.a + kcount]) |*kid| {
                        if (value.ValuePool.is_scratch(kid.*)) kid.* += eb;
                    }
                }
            } else if (eb != 0) {
                switch (e.tag) {
                    .subset, .seq_set, .k_subset => {
                        if (value.ValuePool.is_scratch(e.a)) e.a += eb;
                    },
                    .fcn_set, .cup, .cap, .diff => {
                        if (value.ValuePool.is_scratch(e.a)) e.a += eb;
                        if (value.ValuePool.is_scratch(e.b)) e.b += eb;
                    },
                    else => {},
                }
            }
        }
    }

    fn commit_chunks(
        self: *Checker,
        pool: *GeneralWorkerPool,
        fail_sid: u32,
        lvl: u32,
        bulk_bases: ?*const [max_general_workers]u32,
    ) disk_store.StoreError!void {
        assert(pool.num_chunks == pool.chunks.items.len);
        assert((bulk_bases != null) == (self.frontier != null));
        var last_worker: u16 = std.math.maxInt(u16);
        var spilled_mid_batch = false;
        const atomic_fp = pool.atomic_fps != null;
        var atomic_grew = false;
        for (pool.chunks.items) |cm| {
            if (cm.parent_count == 0) continue;
            if (bulk_bases == null and cm.worker_id != last_worker) {
                self.env.pool.pro_map.clear();
                last_worker = cm.worker_id;
            }
            const w = &pool.workers[cm.worker_id];
            const bulk_base: ?u32 = if (bulk_bases) |bb| bb[cm.worker_id] else null;
            const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
            const first_s = ps_slice[0].succ_start;
            const last_p = ps_slice[ps_slice.len - 1];
            const end_s = last_p.succ_start + last_p.succ_len;
            assert(end_s <= w.succs.items.len and first_s <= end_s);
            const chunk_succs = end_s - first_s;
            if (chunk_succs > 0) try self.reserve_chunk_storage(chunk_succs);
            for (ps_slice) |pp| {
                if (pp.sid >= fail_sid) return;
                assert(pp.sid == self.head);
                self.head += 1;
                self.generated += pp.gen_count;
                if (pp.por_ample) self.por_ample_commits += 1;
                var fresh: u32 = 0;
                const ss = w.succs.items[pp.succ_start..][0..pp.succ_len];
                for (ss, 0..) |ps, s_idx| {
                    const pf_idx = pp.succ_start + s_idx + 12;
                    if (pf_idx < end_s) {
                        self.prefetch_commit_succ(w.succs.items[pf_idx], atomic_fp, atomic_grew);
                    }
                    try self.commit_one_succ(
                        w,
                        pp.sid,
                        ps,
                        lvl,
                        bulk_base,
                        &fresh,
                        &spilled_mid_batch,
                        atomic_fp,
                        &atomic_grew,
                    );
                }
                try self.record_outdegree(fresh);
            }
        }
    }

    inline fn prefetch_commit_succ(
        self: *const Checker,
        pf_s: PendingSucc,
        atomic_fp: bool,
        atomic_grew: bool,
    ) void {
        assert(self.fps.groups.len == self.fps.group_mask + 1);
        assert(!atomic_fp or self.fps.owner_sids.len == self.fps.capacity());
        if (atomic_fp and !atomic_grew and pf_s.fp_slot != no_parent) {
            @prefetch(&self.fps.owner_sids[pf_s.fp_slot], .{
                .rw = .write,
                .locality = 1,
                .cache = .data,
            });
            @prefetch(&self.fps.groups[pf_s.fp_slot / group_width], .{
                .rw = .write,
                .locality = 1,
                .cache = .data,
            });
            return;
        }
        if (!atomic_fp) {
            const gi: usize = @intCast(pf_s.fp.lo & self.fps.group_mask);
            @prefetch(&self.fps.groups[gi], .{ .rw = .write, .locality = 1, .cache = .data });
        }
    }

    fn reserve_chunk_storage(self: *Checker, chunk_succs: u32) BfsError!void {
        assert(chunk_succs > 0);
        assert(self.n == self.env.var_count());
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, chunk_succs);
        if (self.perms.items.len > 0) {
            try self.state_perm.ensureUnusedCapacity(self.gpa, chunk_succs);
        }
        if (self.frontier) |*front| {
            if (self.trace_log == null) {
                try self.step.ensureUnusedCapacity(self.gpa, chunk_succs);
                if (self.por_plan.active()) {
                    try self.step_act.ensureUnusedCapacity(self.gpa, chunk_succs);
                }
            }
            if (self.can_delta_fp()) {
                try front.next_accs.ensureUnusedCapacity(self.gpa, chunk_succs);
            }
            try front.next_rows.ensureUnusedCapacity(self.gpa, @as(usize, chunk_succs) * self.n);
        }
    }

    fn commit_one_succ(
        self: *Checker,
        w: *GeneralWorker,
        sid: u32,
        ps: PendingSucc,
        lvl: u32,
        bulk_base: ?u32,
        fresh: *u32,
        spilled_mid_batch: *bool,
        atomic_fp: bool,
        atomic_grew: *bool,
    ) disk_store.StoreError!void {
        assert(sid < self.head);
        assert(lvl >= 1);
        if (atomic_fp) {
            assert(!self.record and !self.exact_keys_active());
            const won = if (ps.fp_slot != no_parent)
                (if (atomic_grew.*)
                    self.fps.commit_by_fp(ps.fp, sid)
                else
                    self.fps.commit_slot(ps.fp_slot, sid))
            else
                try self.fps.commit_or_put(self.gpa, ps.fp, sid, atomic_grew);
            if (!won) return;
            const cand = w.staged_rows.items[ps.row_start..][0..self.n];
            _ = try self.store_state_from_worker(w, cand, sid, lvl + 1, ps, bulk_base);
            fresh.* += 1;
            return;
        }
        if (ps.old_id != no_parent) {
            assert(!self.record or ps.old_id != disk_seen_id);
            if (self.record) try self.add_edge_from_worker(sid, ps.old_id, ps.ai, w, ps.row_start);
            return;
        }
        if (ps.row_start == invalid) {
            assert(self.record and !self.has_symmetry() and !self.exact_keys_active());
            const eid = self.fps.get(ps.fp).?;
            try self.add_edge_from_worker(sid, eid, ps.ai, w, 0);
            return;
        }
        const cand = w.staged_rows.items[ps.row_start..][0..self.n];
        const prev_spills: u64 = if (self.disk_fp) |*dfp| dfp.spill_count else 0;
        const existing = if (self.exact_keys_active())
            try self.find_existing_exact_worker(w, cand, ps)
        else
            try self.put_fp(ps.fp, self.count(), spilled_mid_batch.*);
        if (self.disk_fp) |*dfp| {
            if (dfp.spill_count > prev_spills) spilled_mid_batch.* = true;
        }
        var id: u32 = undefined;
        if (existing) |eid| {
            id = eid;
        } else {
            id = try self.store_state_from_worker(w, cand, sid, lvl + 1, ps, bulk_base);
            if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, ps.fp, id);
            fresh.* += 1;
        }
        if (self.record) try self.add_edge_from_worker(sid, id, ps.ai, w, ps.row_start);
    }

    fn find_existing_exact_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
        ps: PendingSucc,
    ) BfsError!?u32 {
        assert(self.exact_keys_active());
        assert(cand.len == self.n);
        var it = self.fps.probe(ps.fp);
        while (it.next()) |stored_id| {
            const matched = (if (self.env.view != null)
                w.env.pool.value_eq(ps.view_val, self.view_keys.items[stored_id])
            else if (self.has_symmetry())
                rows_equal(
                    &w.env.pool,
                    w.staged_rows.items[ps.canon_start..][0..self.n],
                    self.canon_keys.items[@as(usize, stored_id) * self.n ..][0..self.n],
                )
            else
                rows_equal(&w.env.pool, cand, self.row(stored_id))) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            if (matched) return stored_id;
        }
        return null;
    }

    fn store_state_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
        parent: u32,
        lvl: u32,
        ps: PendingSucc,
        bulk_base: ?u32,
    ) disk_store.StoreError!u32 {
        const id = self.count();
        assert(cand.len == self.n);
        assert(parent < id);
        const save_acc = self.can_delta_fp();
        if (self.trace_log == null) try self.parent.ensureUnusedCapacity(self.gpa, 1);
        if (self.perms.items.len > 0) try self.state_perm.ensureUnusedCapacity(self.gpa, 1);
        if (self.exact_keys_active()) try self.store_exact_key_from_worker(w, ps);
        if (self.frontier) |*front| {
            const eb = bulk_base.?;
            if (self.trace_log == null) {
                try self.step.ensureUnusedCapacity(self.gpa, 1);
                if (self.por_plan.active()) try self.step_act.ensureUnusedCapacity(self.gpa, 1);
            }
            if (save_acc) try front.next_accs.ensureUnusedCapacity(self.gpa, 1);
            try front.next_rows.ensureUnusedCapacity(self.gpa, cand.len);
            for (cand) |vid| {
                front.next_rows.appendAssumeCapacity(
                    if (value.ValuePool.is_scratch(vid)) vid + eb else vid,
                );
            }
            if (save_acc) front.next_accs.appendAssumeCapacity(ps.acc);
        } else {
            try self.level.ensureUnusedCapacity(self.gpa, 1);
            try self.act.ensureUnusedCapacity(self.gpa, 1);
            if (save_acc) try self.state_accs.ensureUnusedCapacity(self.gpa, 1);
            try self.store_permanent_row_from_worker(w, cand);
            self.level.appendAssumeCapacity(lvl);
            self.act.appendAssumeCapacity(ps.ai);
            if (save_acc) self.state_accs.appendAssumeCapacity(ps.acc);
        }
        try self.append_trace_rec(parent, ps.ordinal, ps.ai);
        if (self.perms.items.len > 0) self.state_perm.appendAssumeCapacity(ps.best_perm);
        self.depth = @max(self.depth, lvl);
        assert(self.count() == id + 1);
        return id;
    }

    fn store_exact_key_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        ps: PendingSucc,
    ) BfsError!void {
        assert(self.exact_keys_active());
        if (self.env.view != null) {
            try self.view_keys.ensureUnusedCapacity(self.gpa, 1);
            const pv = self.env.pool.promote_from(
                &w.env.pool,
                ps.view_val,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            self.view_keys.appendAssumeCapacity(pv);
            return;
        }
        if (self.has_symmetry()) {
            const canon = w.staged_rows.items[ps.canon_start..][0..self.n];
            try self.canon_keys.ensureUnusedCapacity(self.gpa, self.n);
            for (canon) |v| {
                const pv = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                self.canon_keys.appendAssumeCapacity(pv);
            }
        }
    }

    fn store_permanent_row_from_worker(
        self: *Checker,
        w: *GeneralWorker,
        cand: []const ValueId,
    ) BfsError!void {
        assert(cand.len == self.n);
        const before = self.states.items.len;
        errdefer self.states.shrinkRetainingCapacity(before);
        try self.states.ensureUnusedCapacity(self.gpa, cand.len);
        for (cand) |v| {
            const pv = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            self.states.appendAssumeCapacity(pv);
        }
    }

    fn append_edge_meta(self: *Checker, from: u32, to: u32, ai: i32) BfsError!bool {
        assert(from < self.count());
        assert(to < self.count());
        if (self.opts.capture_graph_max > 0 and self.opts.dump_path == null and
            self.env.live_props.items.len == 0 and self.count() > self.opts.capture_graph_max)
        {
            if (self.edge_to.items.len > 0) {
                self.edge_to.clearAndFree(self.gpa);
                self.edge_act.clearAndFree(self.gpa);
                self.edge_deg.clearAndFree(self.gpa);
                self.edge_raw_rows.clearAndFree(self.gpa);
            }
            return false;
        }
        if (from != self.last_edge_from) {
            assert(self.last_edge_from == no_parent or from > self.last_edge_from);
            self.last_edge_from = from;
            self.last_edge_start = self.edge_to.items.len;
        }
        if (!self.has_symmetry() and !self.opts.wants_exact_graph()) {
            const existing = self.edge_to.items[self.last_edge_start..];
            if (existing.len <= 64) {
                for (existing) |prev_to| {
                    if (prev_to == to) return false;
                }
            }
        }
        if (from >= self.edge_deg.items.len) {
            try self.edge_deg.appendNTimes(self.gpa, 0, from + 1 - self.edge_deg.items.len);
        }
        try self.edge_to.append(self.gpa, to);
        try self.edge_act.append(self.gpa, ai);
        self.edge_deg.items[from] += 1;
        return true;
    }

    fn add_edge_from_worker(
        self: *Checker,
        from: u32,
        to: u32,
        ai: i32,
        w: *GeneralWorker,
        row_start: u32,
    ) BfsError!void {
        assert(from < self.count());
        assert(to < self.count());
        if (!try self.append_edge_meta(from, to, ai)) return;
        if (self.has_symmetry()) {
            const raw_t = w.staged_rows.items[row_start..][0..self.n];
            for (raw_t) |v| {
                const kept = self.env.pool.promote_from(&w.env.pool, v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                try self.edge_raw_rows.append(self.gpa, kept);
            }
        }
    }

    fn maybe_periodic_live(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        assert(self.live_interval_ms >= 5_000);
        const h = self.hooks orelse return null;
        const cb = h.periodic_live_fn orelse return null;
        const hit_distinct = self.count() >= self.next_live_check;
        const hit_gen = self.count() >= 1024 and self.generated >= self.next_live_gen;
        if (!hit_distinct and !hit_gen) return null;
        const gate_time = h.on_step_fn == null and !(comptime disk_store.is_wasm) and
            self.env.ctx.io != null;
        if (gate_time) {
            const now = self.now_ms();
            if (now >= self.last_live_ms and now - self.last_live_ms < self.live_interval_ms) {
                return null;
            }
        }
        if (hit_distinct) {
            self.next_live_check = @max(self.next_live_check * 4, @as(u64, self.count()) * 2);
        }
        if (hit_gen) {
            self.next_live_gen = @max(self.next_live_gen * 4, self.generated * 2);
        }
        var graph = types.CsrGraph.init_empty();
        defer graph.deinit(self.gpa);
        try self.build_graph(&graph);
        var res: types.CheckResult = .{
            .status = .ok,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = self.count() - @min(self.head, self.count()),
            .completed_expands = self.outdeg_count,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree(),
        };
        errdefer res.deinit(self.gpa);
        const tripped = if (self.packed_active) blk: {
            const pcb = h.periodic_live_packed_fn orelse break :blk false;
            const pg: PackedGraph = .{
                .schema = self.packed_schema,
                .leaves = self.packed_leaves,
                .store = self.packed_all,
            };
            break :blk try pcb(h.ctx, &graph, &pg, &res);
        } else try cb(h.ctx, &graph, self.states.items, &res);
        if (tripped) {
            return .{ .status = res.status, .periodic_result = res };
        }
        res.deinit(self.gpa);
        if (gate_time) {
            self.last_live_ms = self.now_ms();
            self.live_interval_ms = @min(self.live_interval_ms * 2, 30_000);
        }
        return null;
    }

    fn finish_ok(self: *Checker) BfsError!Failure {
        assert(self.metadata_valid());
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        if (self.env.possible.items.len > 0) try self.publish_possible();
        if (self.env.live_props.items.len == 0) {
            if (try self.check_postconditions()) |f| return f;
        }
        for (self.env.possible.items, self.possible_hits.items) |p, hits| {
            if (hits > 0) continue;
            const msg = try std.fmt.allocPrint(
                self.gpa,
                "The _POSSIBLE predicate {s} was never satisfied.",
                .{self.env.name_text(p.name)},
            );
            return .{ .status = .assumption, .message = msg };
        }
        return .{ .status = .ok };
    }

    fn publish_possible(self: *Checker) BfsError!void {
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        assert(self.env.possible.items.len > 0);
        const env = self.env;
        const p = &env.pool;
        var names: std.ArrayList(intern.StrId) = .empty;
        defer names.deinit(self.gpa);
        var vals: std.ArrayList(ValueId) = .empty;
        defer vals.deinit(self.gpa);
        for (env.possible.items, self.possible_hits.items) |pred, hits| {
            try names.append(self.gpa, pred.name);
            const iv = p.mk_int(@intCast(@min(hits, std.math.maxInt(i64)))) catch {
                return error.OutOfMemory;
            };
            try vals.append(self.gpa, iv);
        }
        const rec = p.mk_record(names.items, vals.items) catch return error.OutOfMemory;
        const kept = p.promote(rec) catch return error.OutOfMemory;
        const key = p.mk_str_text("s:_possible") catch return error.OutOfMemory;
        const kept_key = p.promote(key) catch return error.OutOfMemory;
        const ctx = &env.ctx;
        for (ctx.reg_keys.items, 0..) |rk, i| {
            if (rk == kept_key) {
                ctx.reg_vals.items[i] = kept;
                return;
            }
        }
        try ctx.reg_keys.append(ctx.gpa, kept_key);
        try ctx.reg_vals.append(ctx.gpa, kept);
    }

    fn check_postconditions(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const env = self.env;
        for (env.postconditions.items) |p| {
            const ok = env.eval_pred(p, null, null) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                const status: types.CheckStatus = if (env.ctx.assert_failed)
                    .assertion
                else
                    .assumption;
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Evaluating postcondition {s} failed.\n{s}",
                    .{ env.name_text(p.name), env.error_text() },
                );
                return .{ .status = status, .message = msg };
            };
            if (!ok) {
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Postcondition {s} is false.",
                    .{env.name_text(p.name)},
                );
                return .{ .status = .assumption, .message = msg };
            }
        }
        return null;
    }

    fn check_possible(
        self: *Checker,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        sid: u32,
        ai: i32,
    ) BfsError!?Failure {
        assert(self.env.possible.items.len == self.possible_hits.items.len);
        const env = self.env;
        if (env.possible.items.len == 0) return null;
        for (env.possible.items, env.possible_is_action.items, 0..) |p, is_act, i| {
            if (is_act and nxt == null) continue;
            const ok = if (is_act)
                env.eval_pred(p, cur, nxt)
            else
                env.eval_pred(p, nxt orelse cur, null);
            const hit = ok catch |err| {
                const target = nxt orelse cur;
                return try self.spec_eval_failure(err, "", sid, target, ai);
            };
            if (hit) self.possible_hits.items[i] += 1;
        }
        return null;
    }

    fn assumptions(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        const r = self.env.check_assumptions() catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        const fa = r orelse return null;
        var at: std.ArrayList(u8) = .empty;
        defer at.deinit(self.gpa);
        try self.location_text(fa.node, &at);
        if (fa.errored) {
            const prefix = try std.fmt.allocPrint(
                self.gpa,
                "Evaluating assumption {s} failed.\n",
                .{at.items},
            );
            defer self.gpa.free(prefix);
            var f = try self.eval_failure(error.EvalFailed, prefix, no_parent, null, -1);
            if (f.status == .runtime_error) f.status = .assumption;
            return f;
        }
        assert(!fa.errored);
        const msg = try std.fmt.allocPrint(self.gpa, "Assumption {s} is false.", .{at.items});
        return .{ .status = .assumption, .message = msg };
    }

    fn spec_eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        var f = try self.eval_failure(err, prefix, trace_to, extra, extra_act);
        if (f.status == .runtime_error) {
            const txt = self.env.error_text();
            const keep_255 = std.mem.startsWith(u8, txt, "Stack overflow") or
                std.mem.startsWith(u8, txt, "Attempted to compare the differently-typed model ") or
                std.mem.startsWith(u8, txt, "current state is not a legal state");
            if (!keep_255) {
                f.eval_code = types.eval_code_spec;
            }
        }
        return f;
    }

    /// A failure for an evaluation error (TLC's Assert reports as an assertion failure).
    fn eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const env = self.env;
        var msg: std.ArrayList(u8) = .empty;
        errdefer msg.deinit(self.gpa);
        try msg.appendSlice(self.gpa, prefix);
        try msg.appendSlice(self.gpa, env.error_text());
        if (env.err_node != intern.invalid_id) {
            try msg.appendSlice(self.gpa, "\n(evaluating the expression at ");
            try self.location_text(env.err_node, &msg);
            try msg.append(self.gpa, ')');
        }
        const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .runtime_error;
        assert(msg.items.len >= prefix.len);
        return .{
            .status = status,
            .message = try msg.toOwnedSlice(self.gpa),
            .trace_to = trace_to,
            .extra_row = extra,
            .extra_act = extra_act,
        };
    }

    /// TLC's EC 2111 for an invariant whose evaluation failed on state `at.t`: exit 76, or 75
    /// (with the nested expressions) when the state is outside the model.
    fn invariant_failure(
        self: *Checker,
        err: value.Error,
        p: Pred,
        at: Succ,
        in_model: bool,
    ) BfsError!Failure {
        assert(p.node != invalid);
        assert(at.t.len == self.n);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const prefix = try std.fmt.allocPrint(
            self.gpa,
            "Evaluating invariant {s} failed.\n",
            .{self.env.name_text(p.name)},
        );
        defer self.gpa.free(prefix);
        var f = try self.eval_failure(err, prefix, at.sid, at.t, at.ai);
        if (f.status != .runtime_error) return f;
        f.eval_code = types.eval_code_invariant;
        const err_txt = self.env.error_text();
        const is_cmp_or_eq = std.mem.startsWith(u8, err_txt, "Attempted to compare ") or
            std.mem.startsWith(u8, err_txt, "Attempted to check equality of ");
        const is_override = std.mem.startsWith(
            u8,
            err_txt,
            "Attempted to apply the operator overridden ",
        );
        f.eval_nested = !in_model or (at.sid == no_parent and !is_override) or is_cmp_or_eq;
        // A successor in the model was stored but is not on the queue yet.
        f.queue_adjust = @intFromBool(in_model and at.ai >= 0);
        return f;
    }

    fn initial(self: *Checker) BfsError!?Failure {
        assert(self.metadata_valid());
        self.rows.clearRetainingCapacity();
        if (self.seed_rows) |sr| {
            assert(sr.len % @max(self.n, 1) == 0);
            try self.rows.appendSlice(self.gpa, sr);
        } else {
            self.env.eval_init(&self.rows) catch |err| {
                var f = try self.spec_eval_failure(err, "", no_parent, null, -1);
                if (f.status == .runtime_error and
                    std.mem.startsWith(u8, self.env.error_text(), "Stack overflow"))
                {
                    f.eval_code = types.eval_code_spec;
                }
                return f;
            };
        }
        const n = self.n;
        assert(self.rows.items.len % @max(n, 1) == 0);
        const total = if (n == 0) 0 else self.rows.items.len / n;
        var k: usize = 0;
        while (k < total) : (k += 1) {
            if (self.env.ctx.stop_requested) break;
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            self.init_generated += 1;
            if (self.depth == 0) self.depth = 1;
            self.sync_stats(1);
            if (try self.initial_one(r)) |f| return f;
        }
        self.perm_memo.clear();
        self.env.reset_scratch();
        return null;
    }

    fn initial_one(self: *Checker, r: []const ValueId) BfsError!?Failure {
        assert(r.len <= std.math.maxInt(u32));
        assert(self.metadata_valid());
        const env = self.env;
        var unseen = true;
        var id: u32 = no_parent;
        var in_model = self.all_hold_compiled(
            env.constraints.items,
            env.compiled.constraints,
            r,
            null,
            null,
        ) catch |err| return try self.spec_eval_failure(err, "", no_parent, r, -1);
        if (in_model and env.loaded_trace_len > 0) {
            in_model = env.loaded_trace_matches(1, r) catch |err| {
                return try self.spec_eval_failure(err, "", no_parent, r, -1);
            };
        }
        if (in_model) {
            const key = self.fingerprint_full(r, 0) catch |err| {
                return try self.spec_eval_failure(err, "", no_parent, r, -1);
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(r, key) catch |err| {
                    return try self.spec_eval_failure(err, "", no_parent, r, -1);
                }
            else
                self.put_fp(key.fp, self.count(), true) catch |err| {
                    return try self.store_failure("Disk fingerprint store failed", err);
                };
            if (existing) |eid| {
                unseen = false;
                id = eid;
            } else {
                id = self.store_state(r, no_parent, 1, -1, 0, key) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        no_parent,
                        r,
                        -1,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                if (self.record) try self.inits.append(self.gpa, id);
            }
            if (try self.check_possible(r, null, no_parent, -1)) |f| return f;
        }
        if (!unseen) return null;
        return self.initial_checks(id, r);
    }

    fn initial_checks(self: *Checker, id: u32, r: []const ValueId) BfsError!?Failure {
        assert(r.len == self.n);
        assert(self.metadata_valid());
        const env = self.env;
        self.sync_stats(1);
        if (self.hooks) |h| {
            if (h.on_init_fn) |cb| {
                if (try cb(h.ctx, id, r, self.states.items, self.n)) |hit| {
                    return try self.temporal_hit_failure(hit, r, -1, true);
                }
            }
        }
        var which: usize = 0;
        const bad = self.first_false_compiled(
            env.invariants.items,
            env.compiled.invariants,
            r,
            null,
            &which,
            null,
            null,
        ) catch |err| {
            const p = env.invariants.items[which];
            const at: Succ = .{ .sid = no_parent, .lvl = 1, .s = r, .t = r, .ai = -1 };
            return try self.invariant_failure(err, p, at, true);
        };
        if (bad and !self.opts.continue_on_error) {
            var f = try self.violation(.invariant, env.invariants.items[which], id, r, -1, 0);
            f.initial_violation = true;
            f.violated_inv_idx = @intCast(which);
            return f;
        }
        const bad_p = self.first_false(env.implied_inits.items, r, null, &which) catch |err| {
            return try self.spec_eval_failure(
                err,
                "Evaluating a property failed.\n",
                no_parent,
                r,
                -1,
            );
        };
        if (bad_p and !self.opts.continue_on_error) {
            var f = try self.violation(.property, env.implied_inits.items[which], id, r, -1, 0);
            f.initial_violation = true;
            return f;
        }
        return null;
    }

    fn temporal_hit_failure(
        self: *Checker,
        hit: TemporalHit,
        extra_row: []const ValueId,
        extra_act: i32,
        is_init: bool,
    ) BfsError!Failure {
        assert(extra_row.len == self.n);
        switch (hit) {
            .eval_error => |msg| {
                const is_undef = std.mem.indexOf(
                    u8,
                    msg,
                    "is either undefined or not an operator.",
                ) != null;
                return .{
                    .status = if (is_undef) .config_error else .runtime_error,
                    .message = msg,
                    .eval_code = if (is_undef) 0 else types.eval_code_spec,
                };
            },
            .violated => |v| {
                defer self.gpa.free(v.states);
                defer self.gpa.free(v.actions);
                var out: std.ArrayList(u8) = .empty;
                errdefer out.deinit(self.gpa);
                for (v.states, v.actions, 0..) |st, act, i| {
                    const cur = if (st == no_parent) extra_row else self.row(st);
                    const nxt: ?[]const ValueId = if (i + 1 < v.states.len) blk: {
                        const ns = v.states[i + 1];
                        break :blk if (ns == no_parent) extra_row else self.row(ns);
                    } else null;
                    const step_act = if (st == no_parent) extra_act else act;
                    const prev: ?[]const ValueId = if (self.opts.diff_trace and i > 0) blk: {
                        const ps = v.states[i - 1];
                        break :blk if (ps == no_parent) extra_row else self.row(ps);
                    } else null;
                    try self.trace_state(&out, i + 1, step_act, cur, nxt, prev);
                }
                const msg = try std.fmt.allocPrint(
                    self.gpa,
                    "Temporal property {s} was violated.",
                    .{v.prop_name},
                );
                errdefer self.gpa.free(msg);
                const trace = try out.toOwnedSlice(self.gpa);
                return .{
                    .status = .invariant,
                    .name = v.prop_name,
                    .message = msg,
                    .initial_violation = is_init and v.states.len == 1,
                    .safety_temporal = true,
                    .custom_trace = trace,
                };
            },
        }
    }

    fn violation(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        id: u32,
        r: []const ValueId,
        act: i32,
        adjust: u64,
    ) BfsError!Failure {
        assert(p.node != invalid);
        const name = try self.gpa.dupe(u8, self.env.name_text(p.name));
        errdefer self.gpa.free(name);
        const what: []const u8 = switch (status) {
            .invariant => "Invariant",
            .action_property => "Action property",
            else => "Property",
        };
        const msg = try std.fmt.allocPrint(self.gpa, "{s} {s} is violated.", .{ what, name });
        assert(msg.len > 0);
        if (id != no_parent) return .{
            .status = status,
            .name = name,
            .message = msg,
            .trace_to = id,
            .queue_adjust = adjust,
        };
        return .{
            .status = status,
            .name = name,
            .message = msg,
            .extra_row = r,
            .extra_act = act,
            .queue_adjust = adjust,
        };
    }

    /// Generates and checks the successors of state `sid` (at level `lvl`).
    fn expand(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(sid < self.count());
        assert(sid < level_end and level_end <= self.count());
        if (self.por_plan.active()) return self.expand_por(sid, lvl, level_end);
        const n = self.n;
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        var cur = self.row(sid);
        if (self.frontier == null) {
            try self.expand_row.resize(self.gpa, n);
            @memcpy(self.expand_row.items, cur);
            cur = self.expand_row.items;
        }
        var deferred_err: ?Failure = null;
        errdefer if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
        self.expand_actions(cur) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            deferred_err = try self.spec_eval_failure(err, "", sid, null, -1);
        };
        if (deferred_err != null and self.opts.continue_on_error) return deferred_err.?;
        self.generated += self.env.cdot_extra_generated;
        self.skip_step_hooks = deferred_err != null;
        defer self.skip_step_hooks = false;
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            self.generated += 1;
            const step: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor(step, @intCast(k), &fresh)) |f| {
                if (deferred_err) |df| if (df.message) |m| self.gpa.free(m);
                return f;
            }
        }
        if (deferred_err) |df| return df;
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    const PorC3Result = union(enum) { pass, fail_c3, failure: Failure };

    fn check_por_c3(
        self: *Checker,
        sid: u32,
        lvl: u32,
        level_end: u32,
        cur: []const ValueId,
    ) BfsError!PorC3Result {
        assert(self.por_plan.active());
        assert(self.acts.items.len > 0);
        const n = self.n;
        self.por_keys.clearRetainingCapacity();
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            const key = self.fingerprint_succ(x) catch |err| {
                return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(t, key) catch |err| {
                    return .{ .failure = try self.spec_eval_failure(err, "", sid, t, ai) };
                }
            else
                self.fps.get(key.fp);
            if (existing != null and existing.? < level_end) return .fail_c3;
            try self.por_keys.append(self.gpa, key);
        }
        return .pass;
    }

    fn commit_por_ample(
        self: *Checker,
        sid: u32,
        lvl: u32,
        level_end: u32,
        cur: []const ValueId,
    ) BfsError!?Failure {
        assert(self.por_plan.active());
        assert(self.por_keys.items.len == self.acts.items.len);
        const n = self.n;
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            const key = self.por_keys.items[k];
            self.generated += 1;
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(t, key) catch |err| {
                    return try self.spec_eval_failure(err, "", sid, t, ai);
                }
            else
                try self.fps.put(self.gpa, key.fp, self.count());
            var unseen = true;
            var id: u32 = no_parent;
            if (existing) |eid| {
                assert(eid >= level_end);
                unseen = false;
                id = eid;
            } else {
                const ord = self.por_ords.items[k];
                id = self.store_state(t, sid, lvl + 1, ai, ord, key) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        sid,
                        t,
                        ai,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                fresh += 1;
            }
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor_checks(x, id, true, unseen)) |f| return f;
        }
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    fn expand_por(self: *Checker, sid: u32, lvl: u32, level_end: u32) BfsError!?Failure {
        assert(self.por_plan.active());
        assert(sid < level_end and level_end <= self.count());
        const n = self.n;
        var cur = self.row(sid);
        if (self.frontier == null) {
            try self.expand_row.resize(self.gpa, n);
            @memcpy(self.expand_row.items, cur);
            cur = self.expand_row.items;
        }
        for (self.por_plan.ample_order) |comp_idx| {
            self.rows.clearRetainingCapacity();
            self.acts.clearRetainingCapacity();
            self.por_ords.clearRetainingCapacity();
            for (self.por_plan.component_actions(comp_idx)) |ai| {
                self.expand_one_action(ai, cur, true) catch |err| {
                    return try self.spec_eval_failure(err, "", sid, null, -1);
                };
            }
            if (self.acts.items.len == 0) continue;
            switch (try self.check_por_c3(sid, lvl, level_end, cur)) {
                .pass => {
                    self.por_ample_commits += 1;
                    return self.commit_por_ample(sid, lvl, level_end, cur);
                },
                .fail_c3 => {},
                .failure => |f| return f,
            }
        }
        value.truncate_list(&self.rows, 0);
        value.truncate_list(&self.acts, 0);
        value.truncate_list(&self.por_ords, 0);
        for (self.env.actions.items, 0..) |_, ai| {
            self.expand_one_action(@intCast(ai), cur, true) catch |err| {
                return try self.spec_eval_failure(err, "", sid, null, -1);
            };
        }
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            self.generated += 1;
            const x: Succ = .{ .sid = sid, .lvl = lvl, .s = cur, .t = t, .ai = ai };
            if (try self.successor(x, self.por_ords.items[k], &fresh)) |f| return f;
        }
        try self.record_outdegree(fresh);
        assert(self.outdeg_count == self.head);
        return null;
    }

    /// One generated successor `t` (by action `ai`) of state `sid` (`s`, at level `lvl`).
    const Succ = struct {
        sid: u32,
        lvl: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    };

    fn successor_constraints(self: *Checker, x: Succ) value.Error!bool {
        assert(x.sid < self.count());
        assert(x.lvl >= 1);
        const env = self.env;
        self.sync_stats(x.lvl + 1);
        var ok = try self.all_hold_compiled(
            env.constraints.items,
            env.compiled.constraints,
            x.t,
            null,
            x.s,
        );
        if (ok and env.loaded_trace_len > 0) {
            ok = try env.loaded_trace_matches(x.lvl + 1, x.t);
        }
        self.sync_stats(x.lvl);
        if (ok) ok = try self.all_hold_compiled(
            env.action_constraints.items,
            env.compiled.action_constraints,
            x.s,
            x.t,
            null,
        );
        self.sync_stats(x.lvl + 1);
        return ok;
    }

    fn successor(
        self: *Checker,
        x: Succ,
        ordinal: u32,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(x.lvl >= 1);
        const in_model = self.successor_constraints(x) catch |err| {
            return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
        };
        var unseen = true;
        var id: u32 = no_parent;
        if (in_model) {
            const key = self.fingerprint_succ(x) catch |err| {
                return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
            };
            const existing = if (self.exact_keys_active())
                self.find_existing_exact(x.t, key) catch |err| {
                    return try self.spec_eval_failure(err, "", x.sid, x.t, x.ai);
                }
            else
                self.put_fp(key.fp, self.count(), true) catch |err| {
                    return try self.store_failure("Disk fingerprint store failed", err);
                };
            if (existing) |eid| {
                unseen = false;
                id = eid;
            } else {
                const stored = self.store_state(x.t, x.sid, x.lvl + 1, x.ai, ordinal, key);
                id = stored catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => return try self.spec_eval_failure(
                        error.EvalFailed,
                        "",
                        x.sid,
                        x.t,
                        x.ai,
                    ),
                    else => |se| return try self.store_failure("Disk store write failed", se),
                };
                if (self.exact_keys_active()) try self.fps.insert_new(self.gpa, key.fp, id);
                fresh.* += 1;
            }
            if (self.record) try self.add_edge(x.sid, id, x.ai, x.t);
            self.sync_stats(x.lvl + 1);
            if (try self.check_possible(x.s, x.t, x.sid, x.ai)) |f| return f;
        }
        return self.successor_checks(x, id, in_model, unseen);
    }

    /// Invariants on a successor not seen before (also outside the constraint), then the
    /// action properties on the step, then on-the-fly safety temporal monitors.
    fn successor_checks(
        self: *Checker,
        x: Succ,
        id: u32,
        in_model: bool,
        unseen: bool,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(id == no_parent or id < self.count());
        const env = self.env;
        var which: usize = 0;
        if (unseen) {
            self.sync_stats(x.lvl + 1);
            const pins_act: ?general_ir.CompiledAction = if (!self.opts.continue_on_error and
                x.ai >= 0 and @as(usize, @intCast(x.ai)) < env.compiled.actions.len)
                env.compiled.actions[@intCast(x.ai)]
            else
                null;
            const bad = self.first_false_compiled(
                env.invariants.items,
                env.compiled.invariants,
                x.t,
                null,
                &which,
                x.s,
                pins_act,
            ) catch |err| {
                const p = env.invariants.items[which];
                return try self.invariant_failure(err, p, x, in_model);
            };
            if (bad and !self.opts.continue_on_error) {
                const p = env.invariants.items[which];
                var f = try self.violation_at(.invariant, p, x.sid, id, x.t, x.ai, in_model);
                f.violated_inv_idx = @intCast(which);
                return f;
            }
        }
        self.sync_stats(x.lvl);
        const bad = self.first_false_compiled(
            env.implied_actions.items,
            env.compiled.implied_actions,
            x.s,
            x.t,
            &which,
            null,
            null,
        ) catch |err| {
            const what = "Evaluating an action property failed.\n";
            return try self.spec_eval_failure(err, what, x.sid, x.t, x.ai);
        };
        if (bad and !self.opts.continue_on_error) {
            const p = env.implied_actions.items[which];
            return try self.violation_at(
                .action_property,
                p,
                x.sid,
                id,
                x.t,
                x.ai,
                in_model and unseen,
            );
        }
        return self.check_step_hooks(x, id);
    }

    fn check_step_hooks(self: *Checker, x: Succ, id: u32) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(id == no_parent or id < self.count());
        if (self.skip_step_hooks) return null;
        const h = self.hooks orelse return null;
        const cb = h.on_step_fn orelse return null;
        if (try cb(h.ctx, x.sid, id, x.t, x.ai, self.states.items, self.n)) |hit| {
            if (!self.opts.continue_on_error) {
                return try self.temporal_hit_failure(hit, x.t, x.ai, false);
            }
            switch (hit) {
                .violated => |v| {
                    self.gpa.free(v.prop_name);
                    self.gpa.free(v.states);
                    self.gpa.free(v.actions);
                },
                .eval_error => |m| self.gpa.free(m),
            }
        }
        return null;
    }

    /// A violation found on successor `t` of `sid`: the trace ends with `t`.
    fn violation_at(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        sid: u32,
        id: u32,
        t: []const ValueId,
        ai: i32,
        adjust: bool,
    ) BfsError!Failure {
        var f = try self.violation(status, p, no_parent, t, ai, @intFromBool(adjust));
        f.trace_to = sid;
        f.extra_row = t;
        f.extra_act = ai;
        assert(f.extra_row != null);
        assert(id == no_parent or id < self.count());
        return f;
    }

    fn add_edge(self: *Checker, from: u32, to: u32, ai: i32, raw_t: []const ValueId) BfsError!void {
        assert(from < self.count());
        assert(to < self.count());
        if (!try self.append_edge_meta(from, to, ai)) return;
        if (self.has_symmetry()) {
            assert(raw_t.len == self.n);
            const allow_lazy = self.env.view != null;
            for (raw_t) |v| {
                const kept = (if (allow_lazy)
                    self.env.pool.promote_keep_lazy(v)
                else
                    self.env.pool.promote(v)) catch return error.OutOfMemory;
                try self.edge_raw_rows.append(self.gpa, kept);
            }
        }
    }

    // ---------------------------------------------------------------- results

    fn record_outdegree(self: *Checker, fresh: u32) BfsError!void {
        assert(self.outdeg_count < self.head);
        assert(fresh <= self.count());
        if (fresh >= self.outdeg.items.len) {
            const old = self.outdeg.items.len;
            try self.outdeg.resize(self.gpa, @as(usize, fresh) + 1);
            @memset(self.outdeg.items[old..], 0);
        }
        self.outdeg.items[fresh] += 1;
        self.outdeg_count += 1;
        self.outdeg_sum += fresh;
    }

    fn outdegree(self: *const Checker) types.OutdegreeStats {
        assert(self.outdeg_count <= self.head);
        if (self.outdeg_count == 0) return .{};
        const counts = self.outdeg.items;
        assert(counts[counts.len - 1] > 0);
        const expanded: u64 = self.outdeg_count;
        const rank = (expanded * 95 + 99) / 100;
        var min: ?u32 = null;
        var scanned: u64 = 0;
        for (counts, 0..) |frequency, degree| {
            if (frequency == 0) continue;
            if (min == null) min = @intCast(degree);
            scanned += frequency;
            if (scanned >= rank) return .{
                .min = min.?,
                .avg = @intCast((self.outdeg_sum * 2 + expanded) / (2 * expanded)),
                .p95 = @intCast(degree),
                .max = @intCast(counts.len - 1),
            };
        }
        unreachable;
    }

    fn result(self: *Checker, f: Failure) BfsError!types.CheckResult {
        assert(self.metadata_valid());
        if (f.periodic_result) |pr| return pr;
        const queue: u64 = self.count() - @min(self.head, self.count());
        var r: types.CheckResult = .{
            .status = f.status,
            .violated_name = f.name,
            .message = f.message,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = queue -| f.queue_adjust,
            .completed_expands = self.outdeg_count,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = self.outdegree(),
            .eval_code = f.eval_code,
            .eval_nested = f.eval_nested,
            .initial_violation = f.initial_violation,
            .safety_temporal = f.safety_temporal,
            .trace_text = f.custom_trace,
            .por_active = self.por_plan.active(),
            .por_fallback_reason = if (!self.por_plan.active() and self.opts.por)
                self.por_plan.fallback_reason
            else
                null,
            .por_components = if (self.por_plan.active())
                @intCast(self.por_plan.components.len)
            else
                0,
            .por_invisible = if (self.por_plan.active())
                @intCast(self.por_plan.ample_order.len)
            else
                0,
            .por_ample_commits = self.por_ample_commits,
            .perf = self.collect_perf_stats(),
        };
        errdefer r.deinit(self.gpa);
        if (r.trace_text == null and (f.trace_to != no_parent or f.extra_row != null)) {
            r.trace_text = self.trace_text(f) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                if (r.violated_name) |s| self.gpa.free(s);
                if (r.message) |s| self.gpa.free(s);
                r.violated_name = null;
                r.status = .runtime_error;
                r.message = try std.fmt.allocPrint(
                    self.gpa,
                    "Disk trace read failed: {s}.",
                    .{@errorName(err)},
                );
                return r;
            };
        }
        assert(r.distinct == self.count());
        return r;
    }

    fn collect_perf_stats(self: *const Checker) types.PerfStats {
        assert(self.metadata_valid());
        const sum = self.env.compiled.perf_summary();
        const packed_jit = self.packed_code.jit.buf.code_ptr != null or sum.packed_jit_active;
        var fallbacks = self.eval_fallbacks;
        var steps = self.vm.interp_steps;
        if (self.worker_pool) |pool| {
            for (pool.workers) |*w| {
                fallbacks += w.eval_fallbacks;
                steps += w.vm.interp_steps;
            }
        }
        const sym_mode: types.DirectSymMode = if (self.direct_sym.active())
            (if (self.direct_sym.small_m > 0) .direct_small else .direct_general)
        else if (self.perms.items.len > 0)
            .perm_list
        else
            .none;
        const has_vm = sum.ir_actions_compiled > 0 or sum.ir_preds_compiled > 0 or
            sum.ir_guards_compiled > 0 or sum.ir_view_compiled;
        const subtier: types.SubTier = if (self.packed_active and packed_jit)
            .general_packed_jit
        else if (self.packed_active)
            .general_packed_vm
        else if (has_vm)
            .general_unpacked_vm
        else
            .general_ast;
        const dense_bytes = @as(u64, self.dense_bits.len) * @sizeOf(u64) +
            @as(u64, self.dense_flat_table.len) * @sizeOf(u32);
        const table_bytes = self.fps.allocated_bytes() + self.fast_fps.allocated_bytes() +
            dense_bytes;
        assert(sum.ir_actions_compiled <= sum.ir_actions_total);
        return .{
            .subtier = subtier,
            .ir_actions_compiled = sum.ir_actions_compiled,
            .ir_actions_total = sum.ir_actions_total,
            .ir_guards_compiled = sum.ir_guards_compiled,
            .ir_preds_compiled = sum.ir_preds_compiled,
            .ir_preds_total = sum.ir_preds_total,
            .ir_view_compiled = sum.ir_view_compiled,
            .packed_jit_active = packed_jit,
            .parallel_safe = sum.parallel_safe,
            .direct_sym_mode = sym_mode,
            .eval_fallbacks = fallbacks,
            .vm_interp_steps = steps,
            .table_grows = self.fps.table_grows + self.fast_fps.table_grows,
            .peak_table_bytes = table_bytes,
        };
    }

    const TraceStep = struct {
        sid: u32,
        ordinal: u32,
        step_act: u16,
    };

    fn trace_text(self: *Checker, f: Failure) disk_store.StoreError![]const u8 {
        assert(self.metadata_valid());
        var steps: std.ArrayList(TraceStep) = .empty;
        defer steps.deinit(self.gpa);
        var i = f.trace_to;
        while (i != no_parent) {
            const rec = try self.get_trace_rec(i);
            try steps.append(self.gpa, .{
                .sid = i,
                .ordinal = rec.ordinal,
                .step_act = rec.step_act,
            });
            i = rec.parent;
        }
        std.mem.reverse(TraceStep, steps.items);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        const total = steps.items.len + @intFromBool(f.extra_row != null);
        assert(steps.items.len <= self.depth);
        if (self.frontier != null and steps.items.len > 0) {
            try self.trace_replay(&out, steps.items, f);
        } else if (self.packed_active and steps.items.len > 0) {
            try self.trace_packed_recorded(&out, steps.items, f);
        } else {
            var ids: std.ArrayList(u32) = .empty;
            defer ids.deinit(self.gpa);
            try ids.ensureTotalCapacity(self.gpa, steps.items.len);
            for (steps.items) |st| ids.appendAssumeCapacity(st.sid);
            if (self.por_plan.active() and (f.status == .invariant or f.status == .deadlock)) {
                try self.verify_retained_por_trace(ids.items, f);
            }
            for (ids.items, 0..) |sid, k| {
                const prev_row: ?[]const ValueId = if (self.opts.diff_trace and k > 0)
                    self.row(ids.items[k - 1])
                else
                    null;
                const next_row: ?[]const ValueId = if (k + 1 < ids.items.len)
                    self.row(ids.items[k + 1])
                else
                    f.extra_row;
                try self.trace_state(
                    &out,
                    k + 1,
                    self.act.items[sid],
                    self.row(sid),
                    next_row,
                    prev_row,
                );
            }
            if (f.extra_row) |t| {
                const prev_extra: ?[]const ValueId = if (self.opts.diff_trace and ids.items.len > 0)
                    self.row(ids.items[ids.items.len - 1])
                else
                    null;
                try self.trace_state(&out, total, f.extra_act, t, null, prev_extra);
            }
        }
        assert(total >= 1);
        return out.toOwnedSlice(self.gpa);
    }

    fn trace_packed_recorded(
        self: *Checker,
        out: *std.ArrayList(u8),
        steps: []const TraceStep,
        f: Failure,
    ) BfsError!void {
        assert(self.packed_active and self.frontier == null);
        assert(steps.len > 0);
        const total_vals = std.math.mul(usize, steps.len, self.n) catch
            return error.OutOfMemory;
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        try path.ensureTotalCapacity(self.gpa, total_vals);
        var actions: std.ArrayList(i32) = .empty;
        defer actions.deinit(self.gpa);
        try actions.ensureTotalCapacity(self.gpa, steps.len);
        var mat_buf: [packed_row.max_vars]ValueId = undefined;
        var slot_buf: [packed_row.max_flat_slots]packed_row.LeafId = undefined;
        for (steps) |st| {
            const row_vals = materialize_row_buf(
                &self.packed_schema,
                &self.packed_leaves,
                null,
                &self.env.pool,
                self.read_packed_row(st.sid, &slot_buf),
                &mat_buf,
            ) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => unreachable,
            };
            path.appendSliceAssumeCapacity(row_vals);
            actions.appendAssumeCapacity(self.act.items[st.sid]);
        }
        try self.emit_replayed_trace(out, steps.len, path.items, actions.items, f);
    }

    fn verify_retained_por_trace(self: *Checker, ids: []const u32, f: Failure) BfsError!void {
        assert(self.por_plan.active());
        assert(f.status == .invariant or f.status == .deadlock);
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        const total = ids.len + @intFromBool(f.extra_row != null);
        try path.ensureTotalCapacity(self.gpa, total * self.n);
        for (ids) |sid| path.appendSliceAssumeCapacity(self.row(sid));
        if (f.extra_row) |extra| {
            for (extra) |v| {
                const pv = self.env.pool.promote(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                path.appendAssumeCapacity(pv);
            }
        }
        try por.verify_counterexample_trace(self.env, path.items, f.status, f.violated_inv_idx);
    }

    fn trace_replay(
        self: *Checker,
        out: *std.ArrayList(u8),
        steps: []const TraceStep,
        f: Failure,
    ) BfsError!void {
        assert(steps[0].sid < self.init_distinct);
        assert(self.frontier != null);
        const env = self.env;
        const extra = f.extra_row;
        const start = @as(usize, steps[0].sid) * self.n;
        var path: std.ArrayList(ValueId) = .empty;
        defer path.deinit(self.gpa);
        const extra_cnt: usize = @intFromBool(extra != null);
        const total_vals = std.math.mul(usize, steps.len + extra_cnt, self.n) catch
            return error.OutOfMemory;
        try path.ensureTotalCapacity(self.gpa, total_vals);
        path.appendSliceAssumeCapacity(self.states.items[start..][0..self.n]);
        var extra_perm: std.ArrayList(ValueId) = .empty;
        defer extra_perm.deinit(self.gpa);
        const want_verify = self.por_plan.active() and
            (f.status == .invariant or f.status == .deadlock);
        if (want_verify and extra != null) {
            try extra_perm.ensureTotalCapacity(self.gpa, self.n);
            for (extra.?) |v| {
                const pv = env.pool.promote(v) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => unreachable,
                };
                extra_perm.appendAssumeCapacity(pv);
            }
        }
        var actions: std.ArrayList(i32) = .empty;
        defer actions.deinit(self.gpa);
        try actions.ensureTotalCapacity(self.gpa, steps.len);
        actions.appendAssumeCapacity(-1);
        // Keep the original expansion alive for a failing successor outside the stored path.
        var bindings: ReplayBindings = .{};
        defer bindings.deinit(self.gpa);
        if (env.alias != null and extra != null) try bindings.save(self.gpa, env);
        var replay_arena: ValueArena = .{};
        std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
        {
            defer {
                env.reset_scratch();
                std.mem.swap(ValueArena, &replay_arena, &env.pool.arenas[1]);
                bindings.restore(env);
                Frontier.release_arena(&replay_arena, env.gpa);
            }
            env.reset_scratch();
            try self.trace_replay_steps(steps, &path, &actions);
        }
        try self.emit_replayed_trace(out, steps.len, path.items, actions.items, f);
        if (want_verify) {
            path.appendSliceAssumeCapacity(extra_perm.items);
            try por.verify_counterexample_trace(env, path.items, f.status, f.violated_inv_idx);
        }
    }

    fn emit_replayed_trace(
        self: *Checker,
        out: *std.ArrayList(u8),
        step_len: usize,
        path_items: []const ValueId,
        action_items: []const i32,
        f: Failure,
    ) BfsError!void {
        assert(step_len == action_items.len and step_len > 0);
        assert(path_items.len >= step_len * self.n);
        for (action_items, 0..) |action, k| {
            const cur = path_items[k * self.n ..][0..self.n];
            const prev: ?[]const ValueId = if (self.opts.diff_trace and k > 0)
                path_items[(k - 1) * self.n ..][0..self.n]
            else
                null;
            const next = if (k + 1 < step_len)
                path_items[(k + 1) * self.n ..][0..self.n]
            else
                f.extra_row;
            try self.trace_state(out, k + 1, action, cur, next, prev);
        }
        if (f.extra_row) |t| {
            const prev_extra: ?[]const ValueId = if (self.opts.diff_trace)
                path_items[(step_len - 1) * self.n ..][0..self.n]
            else
                null;
            try self.trace_state(out, step_len + 1, f.extra_act, t, null, prev_extra);
        }
    }

    fn expand_replay_action(
        self: *Checker,
        ai: u32,
        cur: []const ValueId,
        rows: *std.ArrayList(ValueId),
        acts: *std.ArrayList(u32),
    ) value.Error!void {
        assert(cur.len == self.n);
        assert(ai < self.env.actions.items.len);
        const env = self.env;
        const cm = &env.compiled;
        const ca = cm.actions[ai];
        if (ca.index_var != general_ir.invalid_u16) {
            if (try general_ir.VmExec.dispatch_skip(ca, &env.pool, cur)) return;
        }
        var handled = false;
        if (ca.fast_body_entry != general_ir.invalid_pc) {
            const ar = try self.vm.exec_action(
                cm,
                ca.fast_body_entry,
                env,
                cur,
                self.n,
                rows,
                acts,
                ai,
            );
            handled = ar == .done;
        } else if (ca.guard_entry != general_ir.invalid_pc) {
            const gr = try self.vm.eval_bool(cm, ca.guard_entry, env, cur, null);
            if (gr == .ok and !gr.ok) return;
        }
        if (!handled) try env.eval_next_one(ai, cur, rows, acts);
    }

    fn trace_replay_steps(
        self: *Checker,
        steps: []const TraceStep,
        path: *std.ArrayList(ValueId),
        actions: *std.ArrayList(i32),
    ) BfsError!void {
        assert(steps.len > 0);
        assert(path.items.len == self.n);
        const env = self.env;
        var rows: std.ArrayList(ValueId) = .empty;
        var acts: std.ArrayList(u32) = .empty;
        defer rows.deinit(env.gpa);
        defer acts.deinit(env.gpa);
        for (steps[1..], 0..) |st, k| {
            const cur = path.items[k * self.n ..][0..self.n];
            rows.clearRetainingCapacity();
            acts.clearRetainingCapacity();
            if (self.por_plan.active()) {
                self.expand_replay_action(st.step_act, cur, &rows, &acts) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.EvalFailed => @panic("Next failed while replaying a counterexample"),
                };
            } else {
                for (0..env.actions.items.len) |ai| {
                    const idx: u32 = @intCast(ai);
                    self.expand_replay_action(idx, cur, &rows, &acts) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.EvalFailed => @panic("Next failed while replaying a counterexample"),
                    };
                }
            }
            const ordinal = st.ordinal;
            if (ordinal >= acts.items.len) @panic("Missing successor while replaying a trace");
            const next = rows.items[@as(usize, ordinal) * self.n ..][0..self.n];
            for (next) |v| path.appendAssumeCapacity(env.pool.promote(v) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => @panic("Could not store a replayed counterexample state"),
            });
            actions.appendAssumeCapacity(@intCast(acts.items[ordinal]));
            env.reset_scratch();
        }
    }

    fn trace_state(
        self: *Checker,
        out: *std.ArrayList(u8),
        num: usize,
        act: i32,
        r: []const ValueId,
        nxt: ?[]const ValueId,
        prev: ?[]const ValueId,
    ) BfsError!void {
        assert(num >= 1);
        assert(r.len == self.n);
        const env = self.env;
        if (num == 1) env.ce_clear();
        try env.ce_push(act, r);
        if (num > 1) try out.append(self.gpa, '\n');
        try out.print(self.gpa, "State {d}: ", .{num});
        if (act < 0) {
            try out.appendSlice(self.gpa, "<Initial predicate>\n");
        } else {
            const a = env.actions.items[@intCast(act)];
            try out.print(self.gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
            try self.location_text(a.node, out);
            try out.appendSlice(self.gpa, ">\n");
        }
        if (env.alias) |al| {
            if (self.alias_text(out, al, r, nxt)) {
                return;
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
        }
        if (prev) |pr| return self.trace_diff_vars(out, r, pr);
        for (env.vars.items, 0..) |v, k| {
            if (self.n > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(v)});
            try self.format_trace_value(r[k], out);
            try out.append(self.gpa, '\n');
        }
        assert(out.items.len > 0);
    }

    fn trace_diff_vars(
        self: *Checker,
        out: *std.ArrayList(u8),
        r: []const ValueId,
        pr: []const ValueId,
    ) BfsError!void {
        assert(r.len == self.n and pr.len == self.n);
        const env = self.env;
        var changed: usize = 0;
        for (r, pr) |rv, pv| {
            const same = rv == pv or (env.pool.value_eq(rv, pv) catch false);
            if (!same) changed += 1;
        }
        if (changed == 0) {
            try out.appendSlice(self.gpa, "(unchanged)\n");
            return;
        }
        for (env.vars.items, 0..) |v, k| {
            const same = r[k] == pr[k] or (env.pool.value_eq(r[k], pr[k]) catch false);
            if (same) continue;
            if (changed > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(v)});
            try self.format_trace_value(r[k], out);
            try out.append(self.gpa, '\n');
        }
        assert(out.items.len > 0);
    }

    fn location_text(self: *Checker, node: ast.NodeId, out: *std.ArrayList(u8)) BfsError!void {
        const env = self.env;
        assert(env.frozen);
        assert(env.store.locs.items.len == env.store.nodes.items.len);
        if (node == invalid or node >= env.store.locs.items.len) return;
        const start = out.items.len;
        if (std.meta.eql(self.gpa, env.gpa)) {
            env.loc_text(node, out) catch return error.OutOfMemory;
        } else {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(env.gpa);
            env.loc_text(node, &text) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, text.items);
        }
        assert(out.items.len > start);
    }

    fn format_trace_value(self: *Checker, id: ValueId, out: *std.ArrayList(u8)) BfsError!void {
        const env = self.env;
        assert(id != none);
        const start = out.items.len;
        if (std.meta.eql(self.gpa, env.gpa)) {
            env.pool.format_value(id, out) catch return error.OutOfMemory;
        } else {
            var text: std.ArrayList(u8) = .empty;
            defer text.deinit(env.gpa);
            env.pool.format_value(id, &text) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, text.items);
        }
        assert(out.items.len > start);
    }

    /// With an ALIAS, a trace state prints the fields of the alias record instead.
    fn alias_text(
        self: *Checker,
        out: *std.ArrayList(u8),
        al: Pred,
        r: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!void {
        assert(r.len == self.n);
        const env = self.env;
        const rec = try env.eval_value(al, r, nxt orelse r);
        const p = &env.pool;
        if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
        var k: u32 = 0;
        while (k < p.fcn_len(rec)) : (k += 1) {
            if (p.fcn_len(rec) > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
            try self.format_trace_value(p.fcn_val_at(rec, k), out);
            try out.append(self.gpa, '\n');
        }
        assert(k == p.fcn_len(rec));
    }

    fn fill_offsets(self: *const Checker, n: u32, e: u32, offsets: []u32) void {
        assert(offsets.len == @as(usize, n) + 1);
        assert(self.edge_deg.items.len <= n);
        offsets[0] = 0;
        var k: u32 = 0;
        while (k < n) : (k += 1) {
            const deg = if (k < self.edge_deg.items.len) self.edge_deg.items[k] else 0;
            offsets[k + 1] = offsets[k] + deg;
        }
        assert(offsets[n] == e);
    }

    fn build_graph(self: *Checker, g: *types.CsrGraph) BfsError!void {
        assert(self.record);
        assert(self.frontier == null);
        const n = self.count();
        if (n == 0) {
            g.* = types.CsrGraph.init_empty();
            return;
        }
        const e: u32 = @intCast(self.edge_to.items.len);
        const init_indices = try self.gpa.dupe(u32, self.inits.items);
        errdefer self.gpa.free(init_indices);
        const offsets = try self.gpa.alloc(u32, n + 1);
        errdefer self.gpa.free(offsets);
        const edges = try self.gpa.dupe(u32, self.edge_to.items);
        errdefer self.gpa.free(edges);
        const edge_acts = try self.gpa.dupe(i32, self.edge_act.items);
        errdefer self.gpa.free(edge_acts);
        const parent = try self.gpa.dupe(u32, self.parent.items);
        errdefer self.gpa.free(parent);
        const level = try self.gpa.dupe(u32, self.level.items);
        errdefer self.gpa.free(level);
        const in_act = try self.gpa.dupe(i32, self.act.items);
        errdefer self.gpa.free(in_act);
        const empty_u32: []u32 = &.{};
        const sym_rows = if (self.edge_raw_rows.items.len > 0)
            try self.gpa.dupe(u32, self.edge_raw_rows.items)
        else
            empty_u32;
        self.fill_offsets(n, e, offsets);
        const graph: types.CsrGraph = .{
            .state_count = n,
            .init_indices = init_indices,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .sym_succ_rows = sym_rows,
        };
        graph.validate();
        g.* = graph;
    }

    fn release_search_scratch(self: *Checker) void {
        assert(self.metadata_valid());
        assert(self.head <= self.count());
        if (self.worker_pool) |pool| {
            pool.deinit();
            self.worker_pool = null;
        }
        self.fps.deinit(self.gpa);
        self.outdeg.clearAndFree(self.gpa);
        self.state_accs.clearAndFree(self.gpa);
        self.record_curr_accs.clearAndFree(self.gpa);
        self.record_next_accs.clearAndFree(self.gpa);
        self.expand_row.clearAndFree(self.gpa);
        self.leaf_pred_cache.deinit(self.gpa);
        if (self.fast_con_slots.len > 0) {
            self.gpa.free(self.fast_con_slots);
            self.fast_con_slots = &.{};
        }
        self.fast_con_mask = packed_row.slot_mask_empty;
        self.fast_constraints_only = false;
        self.packed_code.deinit(self.gpa);
        self.packed_dispatch.deinit(self.gpa);
        self.packed_type_cache.deinit(self.gpa);
        self.leaf_range_cache.deinit(self.gpa);
        self.vm.inv_memo_model = null;
        self.packed_rows.clearAndFree(self.gpa);
    }

    fn take_packed_graph(self: *Checker, n: u32, out: *PackedGraph) BfsError!void {
        assert(self.packed_active and self.record);
        assert(self.packed_all.count == n);
        out.* = .{
            .schema = self.packed_schema,
            .leaves = self.packed_leaves,
            .store = self.packed_all,
        };
        self.packed_schema = .empty;
        self.packed_leaves = .empty;
        self.packed_all = .empty;
        self.packed_active = false;
    }

    fn take_graph(self: *Checker, n: u32, g: *types.CsrGraph) BfsError!void {
        assert(self.record);
        assert(self.frontier == null);
        if (n == 0) {
            g.* = types.CsrGraph.init_empty();
            return;
        }
        assert(self.parent.items.len == n);
        assert(self.level.items.len == n and self.act.items.len == n);
        const e: u32 = @intCast(self.edge_to.items.len);
        const offsets = try self.gpa.alloc(u32, n + 1);
        errdefer self.gpa.free(offsets);
        self.fill_offsets(n, e, offsets);
        self.edge_deg.clearAndFree(self.gpa);
        const init_indices = try self.inits.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(init_indices);
        const edges = try self.edge_to.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(edges);
        const edge_acts = try self.edge_act.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(edge_acts);
        const parent = try self.parent.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(parent);
        const level = try self.level.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(level);
        const in_act = try self.act.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(in_act);
        const empty_u32: []u32 = &.{};
        const sym_rows = if (self.edge_raw_rows.items.len > 0)
            try self.edge_raw_rows.toOwnedSlice(self.gpa)
        else
            empty_u32;
        const graph: types.CsrGraph = .{
            .state_count = n,
            .init_indices = init_indices,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
            .sym_succ_rows = sym_rows,
        };
        graph.validate();
        g.* = graph;
    }
};

/// Runs the general breadth-first search. Evaluation errors are reported in the result (status
/// `runtime_error` or `assertion`); only running out of memory is returned as an error.
/// With `graph`, the reachable state graph is also returned (in-model edges, in generation order).
pub fn run_general_bfs(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    return run_general_bfs_with_rows(gpa, env, opts, graph, null);
}

/// `run_general_bfs`, and with `out_rows` the stored state rows (`var_count` permanent values
/// per state, state `k` at `k * var_count`; the states of `graph`) are appended to it, so the
/// temporal check needs no second expansion.
pub fn run_general_bfs_with_rows(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
) BfsError!types.CheckResult {
    return run_general_bfs_ext(gpa, env, opts, graph, out_rows, null);
}

pub fn run_general_bfs_ext(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    hooks: ?TemporalHooks,
) BfsError!types.CheckResult {
    return run_general_bfs_packed(gpa, env, opts, graph, out_rows, null, hooks);
}

pub fn run_general_bfs_packed(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    hooks: ?TemporalHooks,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    var dummy_cap = false;
    return run_general_bfs_impl(
        gpa,
        env,
        opts,
        graph,
        out_rows,
        out_packed,
        hooks,
        null,
        0,
        &dummy_cap,
    );
}

/// Runs a general BFS seeded from explicit promoted rows `seed_rows` instead of `Init`.
/// Stops early and sets `hit_cap_out.* = true` if `max_distinct_cap > 0` is exceeded.
pub fn run_general_bfs_seeds(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    seed_rows: []const ValueId,
    max_distinct_cap: u32,
    hit_cap_out: *bool,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(seed_rows.len > 0);
    return run_general_bfs_impl(
        gpa,
        env,
        opts,
        graph,
        out_rows,
        out_packed,
        null,
        seed_rows,
        max_distinct_cap,
        hit_cap_out,
    );
}

fn run_general_bfs_impl(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
    out_packed: ?*PackedGraph,
    hooks: ?TemporalHooks,
    seed_rows: ?[]const ValueId,
    max_distinct_cap: u32,
    hit_cap_out: *bool,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    if (out_rows) |rows| assert(rows.items.len == 0);
    if (out_packed) |pg| assert(!pg.active());
    hit_cap_out.* = false;
    const record = opts.record_graph or graph != null;
    const ck = try Checker.create(gpa, env, opts, record, record or out_rows != null, hooks);
    defer {
        ck.deinit();
        gpa.destroy(ck);
    }
    ck.allow_packed_record = out_packed != null;
    ck.seed_rows = seed_rows;
    ck.max_distinct_cap = if (max_distinct_cap > 0) max_distinct_cap else opts.max_states;
    defer if (env.drivers.items.len == 0) env.reset_scratch();
    const f = try ck.run();
    hit_cap_out.* = ck.hit_distinct_cap;
    var r = try ck.result(f);
    errdefer r.deinit(gpa);
    r.used_bitpack = false;
    r.hit_state_limit = ck.hit_distinct_cap;
    r.cancelled = ck.cancelled;
    if (out_rows != null or graph != null or out_packed != null) {
        const n_states = ck.count();
        ck.release_search_scratch();
        if (graph) |g| try ck.take_graph(n_states, g);
        if (ck.packed_active) {
            if (out_packed) |pg| try ck.take_packed_graph(n_states, pg);
        } else if (out_rows) |rows| {
            // Stored rows are promoted (permanent), so they outlive the scratch resets below.
            rows.* = ck.states;
            ck.states = .empty;
            assert(rows.items.len == @as(usize, n_states) * ck.n);
        }
        ck.total_distinct = 0;
        ck.init_distinct = 0;
        ck.head = 0;
        ck.states.clearAndFree(gpa);
        ck.packed_all.deinit(gpa);
        ck.parent.clearAndFree(gpa);
        ck.level.clearAndFree(gpa);
        ck.act.clearAndFree(gpa);
    }
    assert(r.generated >= r.distinct or r.status != .ok);
    return r;
}

// ==================================================================== tests

const testing = std.testing;
const TestBuilder = eval.TestBuilder;
const invalid = intern.invalid_id;

const Model = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    started: bool,

    fn init(self: *Model) !TestBuilder {
        try self.strings.init_in_place(testing.allocator);
        ast.AstStore.init_in_place(&self.store);
        ast.CfgSpec.init_in_place(&self.cfg);
        self.started = false;
        assert(!self.strings.read_only);
        assert(self.store.nodes.items.len == 0);
        return .{ .gpa = testing.allocator, .strings = &self.strings, .store = &self.store };
    }

    fn start(self: *Model, root: ast.ModuleId) !void {
        assert(root < self.store.modules.items.len);
        assert(!self.started);
        self.env.init_in_place(
            testing.allocator,
            &self.strings,
            &self.store,
            root,
            &self.cfg,
        ) catch |err| {
            std.debug.print("setup failed: {s}\n", .{self.env.pool.error_text()});
            return err;
        };
        self.started = true;
    }

    fn deinit(self: *Model) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.started) {
            assert(self.env.frozen);
            self.env.deinit();
        }
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
    }

    fn check(self: *Model, opts: types.CheckOptions) !types.CheckResult {
        assert(self.started);
        assert(self.env.frozen);
        return run_general_bfs(testing.allocator, &self.env, opts, null);
    }
};

fn fcn_apply(b: TestBuilder, f: ast.NodeId, arg: ast.NodeId) ast.NodeId {
    assert(f != invalid);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    return b.n(.{ .fcn_apply = .{ .fcn = f, .args = b.nodes(&.{arg}) } });
}

/// Load(c) and Save(c) of the Store model.
fn store_actions(b: TestBuilder) [2]ast.DefId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(b.store.defs.items.len < invalid);
    const load = b.def("Load", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("load") }),
        b.op(.eq, &.{ b.primed("read"), b.except1(b.id("read"), &.{b.id("c")}, b.id("memory")) }),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("save")) }),
            b.op(.unchanged, &.{b.id("memory")}),
        }),
    }));
    const save = b.def("Save", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("save") }),
        b.op(
            .eq,
            &.{
                b.primed("memory"),
                b.op(.add, &.{ fcn_apply(b, b.id("read"), b.id("c")), b.int(1) }),
            },
        ),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("done")) }),
            b.op(.unchanged, &.{b.id("read")}),
        }),
    }));
    return .{ load, save };
}

/// fasttlc's examples/Store.tla: two concurrent load/save calls lose an update.
fn build_store(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(m.cfg.invariants.items.len == 0);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    const calls = b.def("Calls", &.{}, b.op(.set_enum, &.{ b.str("a"), b.str("b") }));
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.eq, &.{ b.id("memory"), b.int(0) }),
        b.op(.eq, &.{ b.id("read"), b.fcn("c", b.id("Calls"), b.int(0)) }),
        b.op(.eq, &.{ b.id("pc"), b.fcn("c", b.id("Calls"), b.str("load")) }),
    }));
    const load, const save = store_actions(b);
    const next = b.def("Next", &.{}, b.quant(false, "c", b.id("Calls"), b.op(.or_op, &.{
        b.app("Load", &.{b.id("c")}),
        b.app("Save", &.{b.id("c")}),
    })));
    const all_done = b.quant(
        true,
        "c",
        b.id("Calls"),
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("done") }),
    );
    const inv = b.def(
        "NoLostUpdates",
        &.{},
        b.op(.imp, &.{ all_done, b.op(.eq, &.{ b.id("memory"), b.int(2) }) }),
    );
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.invariants.append(testing.allocator, b.s("NoLostUpdates"));
    m.cfg.check_deadlock = false;
    return b.module(
        "Store",
        &.{"Naturals"},
        &.{ "memory", "read", "pc" },
        &.{},
        &.{ calls, init, load, save, next, inv },
    );
}

test "FpSet128 stores, finds, grows and handles zero fingerprints without remapping" {
    var s = try FpSet128.init(testing.allocator, 16);
    defer s.deinit(testing.allocator);
    var k: u32 = 0;
    while (k < 1000) : (k += 1) {
        const fp: value.Fp128 = .{ .lo = mix64(k + 1), .hi = mix64_b(k + 1) };
        try testing.expectEqual(@as(?u32, null), try s.put(testing.allocator, fp, k));
    }
    const fp8: value.Fp128 = .{ .lo = mix64(8), .hi = mix64_b(8) };
    const fp1000: value.Fp128 = .{ .lo = mix64(1000), .hi = mix64_b(1000) };
    const fp5000: value.Fp128 = .{ .lo = mix64(5000), .hi = mix64_b(5000) };
    try testing.expectEqual(@as(?u32, 7), try s.put(testing.allocator, fp8, 99));
    try testing.expectEqual(@as(?u32, 999), s.get(fp1000));
    try testing.expectEqual(@as(?u32, null), s.get(fp5000));
    try testing.expectEqual(@as(?u32, null), try s.put(testing.allocator, .zero, 1));
    try testing.expectEqual(@as(?u32, 1), s.get(.zero));
    // Verify insert_new + ProbeIter returns all colliding entries.
    try s.insert_new(testing.allocator, .zero, 42);
    try s.insert_new(testing.allocator, .zero, 99);
    var seen_zero: u32 = 0;
    var it = s.probe(.zero);
    while (it.next()) |id| {
        if (id == 1 or id == 42 or id == 99) seen_zero += 1;
    }
    try testing.expectEqual(@as(u32, 3), seen_zero);
}

test "Store: lost update found with 13 generated, 12 distinct, depth 5" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_store(b, &m);
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqualStrings("NoLostUpdates", r.violated_name.?);
    try testing.expectEqual(@as(u64, 13), r.generated);
    try testing.expectEqual(@as(u64, 12), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 3), r.queue);
    try testing.expectEqual(@as(u64, 1), r.init_generated);
    const want =
        \\State 1: <Initial predicate>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "load", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 2: <Load("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 3: <Load("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "save"]
        \\/\ memory = 0
        \\
        \\State 4: <Save("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "save"]
        \\/\ memory = 1
        \\
        \\State 5: <Save("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "done"]
        \\/\ memory = 1
        \\
    ;
    try testing.expectEqualStrings(want, r.trace_text.?);
}

test "Store without the invariant: full state space, deadlock, outdegree, graph" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_store(b, &m);
    m.cfg.invariants.clearRetainingCapacity();
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // fasttlc: 15 generated, 13 distinct, depth 5, outdegree avg 1 (min 0, max 2, p95 2)
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 15), r.generated);
    try testing.expectEqual(@as(u64, 13), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 0), r.queue);
    try testing.expectEqual(
        types.OutdegreeStats{ .min = 0, .avg = 1, .p95 = 2, .max = 2 },
        r.outdegree,
    );
    m.env.check_deadlock = true;
    var g = types.CsrGraph.init_empty();
    defer g.deinit(testing.allocator);
    var r2 = try run_general_bfs(testing.allocator, &m.env, .{}, &g);
    defer r2.deinit(testing.allocator);
    // fasttlc: deadlock after Load("a"), Save("a"), Load("b"), Save("b"); 15 / 13, 2 on queue
    try testing.expectEqual(types.CheckStatus.deadlock, r2.status);
    try testing.expectEqual(@as(u64, 15), r2.generated);
    try testing.expectEqual(@as(u64, 13), r2.distinct);
    try testing.expectEqual(@as(u64, 2), r2.queue);
    try testing.expectEqual(r2.distinct, g.state_count);
    const tr = r2.trace_text.?;
    const order = [_][]const u8{ "<Load(\"a\")", "<Save(\"a\")", "<Load(\"b\")", "<Save(\"b\")" };
    var at: usize = 0;
    for (order) |needle| {
        const i = std.mem.indexOfPos(u8, tr, at, needle) orelse return error.TestUnexpectedResult;
        at = i + needle.len;
    }
}

test "CONSTRAINT bounds the search but invariants still see rejected states" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(.eq, &.{ b.primed("x"), b.op(.add, &.{ b.id("x"), b.int(1) }) }),
    );
    const cons = b.def("Small", &.{}, b.op(.lt, &.{ b.id("x"), b.int(3) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(4) }));
    const root = b.module("C", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next, cons, inv });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.constraints.append(testing.allocator, b.s("Small"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored; x = 3 is generated from 2 but outside the constraint
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    try testing.expectEqual(@as(u64, 4), r.generated);
    m.cfg.invariants.clearRetainingCapacity();
    m.env.invariants.items[0].node = b.op(.lt, &.{ b.id("x"), b.int(3) });
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.generated);
}

test "runtime errors and assertion failures carry a trace" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(1) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(
            .eq,
            &.{
                b.primed("x"),
                b.op(.div_floor, &.{ b.int(1), b.op(.sub, &.{ b.id("x"), b.int(1) }) }),
            },
        ),
    );
    const root = b.module("E", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    try testing.expect(
        std.mem.indexOf(u8, r.message.?, "The second argument of \\div is 0.") != null,
    );
    try testing.expect(
        std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\nx = 1\n"),
    );
}

/// s grows by one model value of P per step (SPECIFICATION, CONSTANT P = {p1, p2, p3}).
fn build_sym(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(m.cfg.constants.items.len == 0);
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("s"), b.op(.set_enum, &.{}) }));
    const grow = b.op(.and_op, &.{
        b.op(.not_in_set, &.{ b.id("p"), b.id("s") }),
        b.op(.eq, &.{ b.primed("s"), b.op(.cup, &.{ b.id("s"), b.op(.set_enum, &.{b.id("p")}) }) }),
    });
    const next = b.def("Next", &.{}, b.quant(false, "p", b.id("P"), grow));
    const spec = b.def("Spec", &.{}, b.op(.and_op, &.{
        b.id("Init"),
        b.op(.always, &.{b.op(.box_act, &.{ b.id("Next"), b.id("s") })}),
    }));
    const perms = b.def("Perms", &.{}, b.app("Permutations", &.{b.id("P")}));
    const view = b.def("View", &.{}, b.app("Cardinality", &.{b.id("s")}));
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for ([_][]const u8{ "p1", "p2", "p3" }) |name| {
        try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(name) });
    }
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s("P"),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = 3 },
    });
    m.cfg.spec_name = b.s("Spec");
    m.cfg.check_deadlock = false;
    const ds = &.{ init, next, spec, perms, view };
    return b.module("Sym", &.{ "Naturals", "FiniteSets", "TLC" }, &.{"s"}, &.{"P"}, ds);
}

const SymVariant = enum { plain, symmetry, view };

fn expect_sym(variant: SymVariant, generated: u64, distinct: u64) !void {
    assert(generated >= distinct);
    assert(distinct > 0);
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_sym(b, &m);
    if (variant == .symmetry) m.cfg.symmetry = b.s("Perms");
    if (variant == .view) m.cfg.view = b.s("View");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(generated, r.generated);
    try testing.expectEqual(distinct, r.distinct);
    try testing.expectEqual(@as(u32, 4), r.depth);
    try testing.expectEqual(@as(u64, 1), r.init_distinct);
}

test "SPECIFICATION, model-value constants, SYMMETRY and VIEW match fasttlc" {
    // fasttlc: 13 generated / 8 distinct / depth 4; with SYMMETRY or VIEW: 7 / 4 / 4
    try expect_sym(.plain, 13, 8);
    try expect_sym(.symmetry, 7, 4);
    try expect_sym(.view, 7, 4);
}

test "ACTION_CONSTRAINT prunes steps and ALIAS rewrites the trace" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const step = b.op(.add, &.{ b.id("x"), b.int(1) });
    const next = b.def("Next", &.{}, b.op(.eq, &.{ b.primed("x"), step }));
    const small = b.def("SmallStep", &.{}, b.op(.lt, &.{ b.primed("x"), b.int(4) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(2) }));
    const field_list = [_]ast.FieldNode{
        .{ .name = b.s("x"), .node = b.id("x") },
        .{ .name = b.s("nx"), .node = b.primed("x") },
    };
    const nodes = &m.store.field_nodes;
    const fields = try ast.AstStore.add_slice(ast.FieldNode, nodes, testing.allocator, &field_list);
    const alias = b.def("Alias", &.{}, b.n(.{ .record = fields }));
    const ds = &.{ init, next, small, inv, alias };
    const root = b.module("A", &.{"Naturals"}, &.{"x"}, &.{}, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.action_constraints.append(testing.allocator, b.s("SmallStep"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    m.cfg.alias = b.s("Alias");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored before Inv fails on x = 2 (generated 3)
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u64, 3), r.generated);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    const want_tail = "State 3: <Next line 0, col 0 to line 0, col 0 of module A>\n" ++
        "/\\ x = 2\n/\\ nx = 2\n";
    try testing.expect(std.mem.endsWith(u8, r.trace_text.?, want_tail));
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "/\\ x = 0\n/\\ nx = 1\n") != null);
    m.env.invariants.clearRetainingCapacity();
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    // 0 -> 1 -> 2 -> 3 stored; the step 3 -> 4 is generated but cut by the action constraint
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.distinct);
    try testing.expectEqual(@as(u64, 5), r2.generated);
}

fn add_model_set(b: TestBuilder, m: *Model, cname: []const u8, vals: []const []const u8) !void {
    assert(cname.len > 0);
    assert(vals.len > 0);
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for (vals) |v| try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(v) });
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s(cname),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = @intCast(vals.len) },
    });
}

test "SYMMETRY closes Permutations(N) \\cup Permutations(D) under composition" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    try add_model_set(b, &m, "N", &.{ "n1", "n2" });
    try add_model_set(b, &m, "D", &.{ "d1", "d2" });
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.in_set, &.{ b.id("x"), b.id("N") }),
        b.op(.in_set, &.{ b.id("y"), b.id("D") }),
    }));
    const unch = b.op(.tuple, &.{ b.id("x"), b.id("y") });
    const next = b.def("Next", &.{}, b.op(.unchanged, &.{unch}));
    const sym = b.def("Sym", &.{}, b.op(.cup, &.{
        b.app("Permutations", &.{b.id("N")}),
        b.app("Permutations", &.{b.id("D")}),
    }));
    const ds = &.{ init, next, sym };
    const root = b.module("SymUnion", &.{"TLC"}, &.{ "x", "y" }, &.{ "N", "D" }, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    m.cfg.symmetry = b.s("Sym");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 1), r.distinct);
    try testing.expectEqual(@as(u64, 5), r.generated);
}

const replay_model =
    \\---- MODULE Replay ----
    \\EXTENDS Naturals
    \\CONSTANT Limit
    \\VARIABLES x, payload
    \\vars == <<x, payload>>
    \\Init == x = 0 /\ payload = <<"root">>
    \\Step == /\ x < Limit
    \\        /\ x' = x + 1
    \\        /\ payload' = [value |-> x', previous |-> payload]
    \\Next == Step
    \\Inv == x < Limit
    \\SafeStep == [][x' # Limit]_vars
    \\====
;

fn parse_test_model(model: *Model, source: []const u8, cfg: []const u8) !void {
    assert(!model.started);
    assert(model.store.nodes.items.len == 0);
    const gpa = testing.allocator;
    const root = try @import("parser.zig").parse_module(gpa, &model.strings, &model.store, source);
    try @import("cfg_parser.zig").parse(gpa, &model.strings, cfg, &model.cfg);
    try model.start(root);
}

fn expect_replayed_trace(
    model: *Model,
    status: types.CheckStatus,
    steps: u32,
) !void {
    assert(model.started);
    assert(steps < no_parent);
    var replayed = try model.check(.{});
    defer replayed.deinit(testing.allocator);
    var retained = try model.check(.{ .record_graph = true });
    defer retained.deinit(testing.allocator);
    try testing.expectEqual(status, replayed.status);
    try testing.expectEqual(steps, std.mem.count(u8, replayed.trace_text.?, "\nState "));
    try testing.expectEqualStrings(retained.trace_text.?, replayed.trace_text.?);
    try testing.expectEqualStrings(retained.message.?, replayed.message.?);
    try testing.expectEqual(retained.generated, replayed.generated);
    try testing.expectEqual(retained.distinct, replayed.distinct);
    try testing.expectEqual(retained.depth, replayed.depth);
    try testing.expectEqual(retained.queue, replayed.queue);
    try testing.expectEqual(retained.outdegree, replayed.outdegree);
}

test "frontier traces match retained traces at depths zero, one, five, and twenty" {
    for ([_]u32{ 0, 1, 5, 20 }) |steps| {
        var model: Model = undefined;
        _ = try model.init();
        defer model.deinit();
        var cfg_buffer: [128]u8 = undefined;
        const cfg = try std.fmt.bufPrint(
            &cfg_buffer,
            "INIT Init\nNEXT Next\nCONSTANT Limit = {d}\nINVARIANT Inv\n",
            .{steps},
        );
        try parse_test_model(&model, replay_model, cfg);
        try expect_replayed_trace(&model, .invariant, steps);
    }
}

test "frontier traces replay deadlocks and failing action properties" {
    const options = [_]struct { suffix: []const u8, status: types.CheckStatus }{
        .{ .suffix = "", .status = .deadlock },
        .{ .suffix = "PROPERTY SafeStep\n", .status = .action_property },
    };
    for (options) |option| {
        var model: Model = undefined;
        _ = try model.init();
        defer model.deinit();
        const cfg = try std.fmt.allocPrint(
            testing.allocator,
            "INIT Init\nNEXT Next\nCONSTANT Limit = 5\n{s}",
            .{option.suffix},
        );
        defer testing.allocator.free(cfg);
        try parse_test_model(&model, replay_model, cfg);
        try expect_replayed_trace(&model, option.status, 5);
    }
}

const view_model =
    \\---- MODULE ReplayView ----
    \\EXTENDS Naturals, FiniteSets
    \\VARIABLES x, choice, hidden
    \\Init == x = 0 /\ choice = 0 /\ hidden = SUBSET (1..3)
    \\Next == /\ \E y \in hidden : y = {1, 2}
    \\        /\ x' \in {x + 1, x + 2}
    \\        /\ choice' \in {1, 2}
    \\        /\ hidden' = SUBSET (1..3)
    \\View == x
    \\Keep == x < 6
    \\Inv == x < 6
    \\Alias == [x |-> x, nextX |-> x', choice |-> choice]
    \\====
;

test "VIEW replay follows the first concrete state and includes a rejected state" {
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    const cfg = "INIT Init\nNEXT Next\nVIEW View\nCONSTRAINT Keep\nINVARIANT Inv\nALIAS Alias\n";
    try parse_test_model(&model, view_model, cfg);
    try expect_replayed_trace(&model, .invariant, 3);

    var r = try model.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(@as(u64, 6), r.distinct);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "choice = 2") == null);
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "nextX = 6") != null);
}

test "frontier releases expanded values without promoting them" {
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Limit = 40\nCHECK_DEADLOCK FALSE\n";
    try parse_test_model(&model, replay_model, cfg);

    const gpa = testing.allocator;
    const permanent_count = model.env.pool.perm_count();
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    const result = try checker.run();
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u32, 41), checker.count());
    try testing.expectEqual(@as(usize, 2), checker.states.items.len);
    try testing.expectEqual(@as(u32, 0), model.env.pool.scratch_count());
    // The string atom and the single initial tuple are permanent.
    try testing.expectEqual(permanent_count + 2, model.env.pool.perm_count());
    const frontier = checker.frontier.?;
    try testing.expectEqual(checker.count(), frontier.first);
    try testing.expectEqual(@as(usize, 0), frontier.curr_rows.capacity);
    try testing.expectEqual(@as(usize, 0), frontier.next_level_arena.entries.capacity);
}

fn replay_with_allocator(
    gpa: std.mem.Allocator,
    source: []const u8,
    config: []const u8,
    distinct: u64,
) !void {
    assert(config.len > 0);
    assert(distinct > 0);
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, config);
    var result = try run_general_bfs(gpa, &model.env, .{}, null);
    defer result.deinit(gpa);
    assert(result.status == .invariant);
    try testing.expectEqual(distinct, result.distinct);
}

test "frontier and replay handle all checker allocation failures" {
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Limit = 5\nINVARIANT Inv\n";
    try testing.checkAllAllocationFailures(
        testing.allocator,
        replay_with_allocator,
        .{ replay_model, cfg, 6 },
    );
}

test "function set membership keeps singleton unions symbolic" {
    const source =
        \\---- MODULE Symbolic ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = [f |-> [i \in 1..10 |-> 0]]
        \\Next == UNCHANGED x
        \\TypeOk == x \in [f: UNION { [1..10 -> 0..10] }]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nINVARIANT TypeOk\n");
    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 1), result.distinct);
}

test "SYMMETRY replay preserves the concrete first-discovered representative" {
    const source =
        \\---- MODULE ReplaySymmetry ----
        \\EXTENDS Naturals, FiniteSets, TLC
        \\CONSTANT Nodes
        \\VARIABLE picked
        \\Init == picked = {}
        \\Next == \E n \in Nodes \ picked : picked' = picked \cup {n}
        \\Sym == Permutations(Nodes)
        \\Inv == Cardinality(picked) < 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCONSTANT Nodes = {a, b, c}\nSYMMETRY Sym\nINVARIANT Inv\n";
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, cfg);
    try expect_replayed_trace(&model, .invariant, 3);
    try testing.checkAllAllocationFailures(
        testing.allocator,
        replay_with_allocator,
        .{ source, cfg, 4 },
    );
}

test "effectful transitions retain states for tracing and execute once per expansion" {
    const source =
        \\---- MODULE ReplayEffects ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == PrintT(x) /\ x' = x + 1
        \\Inv == x < 3
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nINVARIANT Inv\n");

    const gpa = testing.allocator;
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    try testing.expect(checker.frontier == null);
    var result = try checker.result(try checker.run());
    defer result.deinit(gpa);
    try testing.expectEqualStrings("0\n1\n2\n", model.env.ctx.print_log.items);
    try testing.expectEqual(types.CheckStatus.invariant, result.status);
    try testing.expectEqual(@as(usize, 3), std.mem.count(u8, result.trace_text.?, "\nState "));
}

test "replay preserves lazy bindings of a failing successor for ALIAS" {
    const source =
        \\---- MODULE ReplayAliasFailure ----
        \\EXTENDS Naturals
        \\VARIABLES x, s
        \\Init == x = 0 /\ s = {0}
        \\Next == /\ x' = x + 1
        \\        /\ s' = IF x' = 3 THEN {n \in Nat : n < x} ELSE {x'}
        \\Alias == [x |-> x, includesZero |-> 0 \in s]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\nALIAS Alias\n");
    try expect_replayed_trace(&model, .runtime_error, 3);

    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    const trace = result.trace_text.?;
    try testing.expect(std.mem.endsWith(u8, trace, "/\\ x = 3\n/\\ includesZero = TRUE\n"));
}

test "action-position lazy function applications enumerate branches and primed assignments" {
    const source =
        \\---- MODULE ActionFcnApply ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Safe(b) == LET SA[bb \in 0..2] ==
        \\               \/ bb = 0
        \\               \/ bb > 0 /\ \E q \in {1, 2} : SA[bb - 1]
        \\           IN SA[b]
        \\Next == /\ Safe(2)
        \\        /\ ([k \in {0, 1} |-> k = 1 /\ x' = (x + 1) % 2])[1]
        \\====
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, source, "INIT Init\nNEXT Next\n");
    var result = try model.check(.{});
    defer result.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, result.status);
    try testing.expectEqual(@as(u64, 2), result.distinct);
    // TLC 1.8.0 (350f5ea6): state-level `SA[b]` evaluates as a single boolean value (no duplicate
    // disjunction successors), while action-level `[k |-> ... x' = ...][1]` assigns `x'`:
    // 1 init + 2*1 = 3 generated.
    try testing.expectEqual(@as(u64, 3), result.generated);
}

test "zero-arity constant def caching: TLCGet is not cached, RandomElement is cached" {
    const tlc_get_spec =
        \\---- MODULE NoCacheTlcGet ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\L == TLCGet("level")
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Inv == L < 2
        \\====
    ;
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, tlc_get_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    var r1 = try m1.check(.{});
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r1.status);
    try testing.expectEqual(@as(u64, 2), r1.distinct);

    const rand_spec =
        \\---- MODULE CacheRandConst ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\R == RandomElement(1..10000)
        \\S == {R}
        \\Init == x = R
        \\Next == \E v \in S : x' = v
        \\Inv == x = R
        \\====
    ;
    var m2: Model = undefined;
    _ = try m2.init();
    defer m2.deinit();
    try parse_test_model(&m2, rand_spec, "INIT Init\nNEXT Next\nINVARIANT Inv\n");
    var r2 = try m2.check(.{});
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 1), r2.distinct);
}

fn brute_canonical_direct(
    checker: *Checker,
    base: []const ValueId,
    ds: *DirectSym,
    out: []ValueId,
) !void {
    assert(base.len == out.len and base.len == checker.n);
    assert(ds.block_count == 2);
    const n0 = ds.block_len[0];
    const n1 = ds.block_len[1];
    assert(n0 == 4 and n1 == 3);
    @memcpy(out, base);
    try checker.perm_order.resize(checker.gpa, base.len);
    for (checker.perm_order.items, 0..) |*slot, i| slot.* = @intCast(i);
    if (checker.env.view == null) checker.canonical_order(base);
    var p0 = [4]u8{ 0, 1, 2, 3 };
    var cand: [8]ValueId = undefined;
    var first0 = true;
    while (first0 or next_perm_u8(&p0)) {
        first0 = false;
        var p1 = [3]u8{ 0, 1, 2 };
        var first1 = true;
        while (first1 or next_perm_u8(&p1)) {
            first1 = false;
            var fwd: [max_sym_elems]u8 = @splat(0);
            for (p0, 0..) |t, u| fwd[ds.block_off[0] + u] = t;
            for (p1, 0..) |t, u| fwd[ds.block_off[1] + u] = t;
            for (base, 0..) |v, i| cand[i] = try ds.permute_fwd(checker, v, &fwd);
            for (checker.perm_order.items) |slot| {
                const cmp = try checker.env.pool.value_cmp(cand[slot], out[slot]);
                if (cmp == .lt) {
                    @memcpy(out, cand[0..base.len]);
                    break;
                }
                if (cmp == .gt) break;
            }
        }
    }
}

fn next_perm_u8(a: []u8) bool {
    assert(a.len >= 2 and a.len <= 16);
    var i: usize = a.len - 1;
    while (i > 0 and a[i - 1] >= a[i]) i -= 1;
    if (i == 0) return false;
    var j: usize = a.len - 1;
    while (a[j] <= a[i - 1]) j -= 1;
    std.mem.swap(u8, &a[i - 1], &a[j]);
    std.mem.reverse(u8, a[i..]);
    assert(i > 0);
    return true;
}

fn make_rand_sym_state(
    pool: *value.ValuePool,
    rnd: std.Random,
    a_mvs: [4]ValueId,
    b_mvs: [3]ValueId,
    fixed_mv: ValueId,
    f_names: [3]intern.StrId,
    out: *[6]ValueId,
) !void {
    assert(a_mvs[0] != none and b_mvs[0] != none);
    assert(fixed_mv != none);
    // Var 0: scalar model value from A or integer
    out[0] = if (rnd.boolean())
        a_mvs[rnd.uintLessThan(usize, 4)]
    else
        try pool.mk_int(rnd.intRangeAtMost(i64, 0, 2));
    // Var 1: subset of A union B
    var sbuf: [7]ValueId = undefined;
    var sn: usize = 0;
    for (a_mvs) |mv| if (rnd.boolean()) {
        sbuf[sn] = mv;
        sn += 1;
    };
    for (b_mvs) |mv| if (rnd.boolean()) {
        sbuf[sn] = mv;
        sn += 1;
    };
    out[1] = try pool.mk_set(sbuf[0..sn]);
    // Var 2: function [A \cup {fixed} -> 0..2] (Fast Case 4)
    var k2 = [5]ValueId{ a_mvs[0], a_mvs[1], a_mvs[2], a_mvs[3], fixed_mv };
    var v2: [5]ValueId = undefined;
    for (&v2) |*slot| slot.* = try pool.mk_int(rnd.intRangeAtMost(i64, 0, 2));
    out[2] = try pool.mk_fcn_pairs(&k2, &v2);
    // Var 3: function [B -> A] (cross-block function!)
    var v3: [3]ValueId = undefined;
    for (&v3) |*slot| slot.* = a_mvs[rnd.uintLessThan(usize, 4)];
    out[3] = try pool.mk_fcn_pairs(&b_mvs, &v3);
    // Var 4: set of records {[a |-> a_mv, b |-> b_mv, k |-> int]}
    var rbuf: [3]ValueId = undefined;
    const rn = rnd.intRangeAtMost(usize, 0, 3);
    for (0..rn) |i| {
        const rv = [3]ValueId{
            a_mvs[rnd.uintLessThan(usize, 4)],
            b_mvs[rnd.uintLessThan(usize, 3)],
            try pool.mk_int(rnd.intRangeAtMost(i64, 0, 1)),
        };
        rbuf[i] = try pool.mk_record(&f_names, &rv);
    }
    out[4] = try pool.mk_set(rbuf[0..rn]);
    // Var 5: nested function [B -> [A -> 0..1]]
    var v5: [3]ValueId = undefined;
    for (&v5) |*outer| {
        var inner_v: [4]ValueId = undefined;
        for (&inner_v) |*iv| iv.* = try pool.mk_int(rnd.intRangeAtMost(i64, 0, 1));
        outer.* = try pool.mk_fcn_pairs(&a_mvs, &inner_v);
    }
    out[5] = try pool.mk_fcn_pairs(&b_mvs, &v5);
}

test "DirectSym exactness oracle matches brute-force over all 144 perms of Sym(4) x Sym(3)" {
    const src =
        \\---- MODULE DirectSymOracle ----
        \\EXTENDS TLC
        \\CONSTANTS A, B, Fix
        \\VARIABLES v0, v1, v2, v3, v4, v5
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == v0 = 0 /\ v1 = {} /\ v2 = [x \in A |-> 0] /\ v3 = [x \in B |-> Fix]
        \\        /\ v4 = [ka |-> 0, kb |-> 0, kn |-> 0] /\ v5 = 0
        \\Next == UNCHANGED <<v0, v1, v2, v3, v4, v5>>
        \\====
    ;
    const cfg =
        \\CONSTANTS
        \\  A = {a1, a2, a3, a4}
        \\  B = {b1, b2, b3}
        \\  Fix = fix0
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, src, cfg);
    const gpa = testing.allocator;
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    try checker.load_symmetry();
    try testing.expect(checker.direct_sym.active());
    try testing.expectEqual(@as(usize, 0), checker.perms.items.len);
    const pool = &model.env.pool;
    const a_names = [4][]const u8{ "a1", "a2", "a3", "a4" };
    const b_names = [3][]const u8{ "b1", "b2", "b3" };
    var a_mvs: [4]ValueId = undefined;
    var b_mvs: [3]ValueId = undefined;
    for (a_names, 0..) |nm, i| a_mvs[i] = try pool.mk_model(model.env.strings.lookup(nm).?);
    for (b_names, 0..) |nm, i| b_mvs[i] = try pool.mk_model(model.env.strings.lookup(nm).?);
    const fixed_mv = try pool.mk_model(model.env.strings.lookup("fix0").?);
    const f_names = [3]intern.StrId{
        model.env.strings.lookup("ka").?,
        model.env.strings.lookup("kb").?,
        model.env.strings.lookup("kn").?,
    };
    var prng = std.Random.DefaultPrng.init(0x51AA_04AC1E);
    const rnd = prng.random();
    var trial: u32 = 0;
    while (trial < 200) : (trial += 1) {
        var st: [6]ValueId = undefined;
        try make_rand_sym_state(pool, rnd, a_mvs, b_mvs, fixed_mv, f_names, &st);
        const fast_res = try checker.direct_sym.canonicalize(&checker, &st);
        var fast_copy: [6]ValueId = undefined;
        @memcpy(&fast_copy, fast_res);
        var brute_res: [6]ValueId = undefined;
        try brute_canonical_direct(&checker, &st, &checker.direct_sym, &brute_res);
        for (0..6) |i| {
            try testing.expectEqual(
                std.math.Order.eq,
                try pool.value_cmp(fast_copy[i], brute_res[i]),
            );
        }
        model.env.reset_scratch();
    }
}

test "DirectSym handles Sym(9) (362,880 > sym_group_max) without truncation" {
    const src =
        \\---- MODULE Sym9Large ----
        \\EXTENDS TLC, Naturals, FiniteSets
        \\CONSTANT Nodes
        \\VARIABLES active, leader
        \\Sym == Permutations(Nodes)
        \\Init == active = {} /\ leader \in Nodes
        \\Next == /\ Cardinality(active) < 3
        \\        /\ \E n \in Nodes \ active : active' = active \cup {n} /\ UNCHANGED leader
        \\====
    ;
    const cfg =
        \\CONSTANT Nodes = {n1, n2, n3, n4, n5, n6, n7, n8, n9}
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, src, cfg);
    var res = try model.check(.{ .check_deadlock = false });
    defer res.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, res.status);
    // Up to symmetry of 9 nodes:
    // |active|=0: 1 (leader outside)
    // |active|=1: 2 (leader in active, or outside)
    // |active|=2: 2 (leader in active, or outside)
    // |active|=3: 2 (leader in active, or outside)
    // Total distinct states = 1 + 2 + 2 + 2 = 7!
    try testing.expectEqual(@as(u64, 7), res.distinct);
}

test "DirectSym.canonical_fp full 144-perm orbit invariance and ties (Sym(4) x Sym(3))" {
    const src =
        \\---- MODULE DirectSymCanonFpOrbit ----
        \\EXTENDS TLC
        \\CONSTANTS A, B, Fix
        \\VARIABLES v0, v1, v2, v3, v4, v5
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init == v0 = 0 /\ v1 = {} /\ v2 = [x \in A |-> 0] /\ v3 = [x \in B |-> Fix]
        \\        /\ v4 = [ka |-> 0, kb |-> 0, kn |-> 0] /\ v5 = 0
        \\Next == UNCHANGED <<v0, v1, v2, v3, v4, v5>>
        \\====
    ;
    const cfg =
        \\CONSTANTS
        \\  A = {a1, a2, a3, a4}
        \\  B = {b1, b2, b3}
        \\  Fix = fix0
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, src, cfg);
    const gpa = testing.allocator;
    var checker = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer checker.deinit();
    try checker.load_symmetry();
    try testing.expect(checker.direct_sym.active());
    const pool = &model.env.pool;
    const a_names = [4][]const u8{ "a1", "a2", "a3", "a4" };
    const b_names = [3][]const u8{ "b1", "b2", "b3" };
    var a_mvs: [4]ValueId = undefined;
    var b_mvs: [3]ValueId = undefined;
    for (a_names, 0..) |nm, i| a_mvs[i] = try pool.mk_model(model.env.strings.lookup(nm).?);
    for (b_names, 0..) |nm, i| b_mvs[i] = try pool.mk_model(model.env.strings.lookup(nm).?);
    const fixed_mv = try pool.mk_model(model.env.strings.lookup("fix0").?);
    const f_names = [3]intern.StrId{
        model.env.strings.lookup("ka").?,
        model.env.strings.lookup("kb").?,
        model.env.strings.lookup("kn").?,
    };
    const r0 = try pool.mk_record(&f_names, &.{ a_mvs[0], b_mvs[0], try pool.mk_int(1) });
    const r1 = try pool.mk_record(&f_names, &.{ a_mvs[1], b_mvs[0], try pool.mk_int(1) });
    const tied_st = [6]ValueId{
        a_mvs[2],
        try pool.mk_set(&.{ a_mvs[0], a_mvs[1] }),
        try pool.mk_fcn_pairs(&a_mvs, &.{
            try pool.mk_int(1),
            try pool.mk_int(1),
            try pool.mk_int(2),
            try pool.mk_int(0),
        }),
        try pool.mk_fcn_pairs(&b_mvs, &.{ a_mvs[0], a_mvs[1], a_mvs[0] }),
        try pool.mk_set(&.{ r0, r1 }),
        try pool.mk_int(7),
    };
    const tied_diff = [6]ValueId{
        a_mvs[0],
        tied_st[1],
        tied_st[2],
        tied_st[3],
        tied_st[4],
        tied_st[5],
    };
    const fp_a = (try checker.direct_sym.canonical_fp(&checker, &tied_st)).?;
    const fp_diff = (try checker.direct_sym.canonical_fp(&checker, &tied_diff)).?;
    try testing.expect(!value.Fp128.eql(fp_a, fp_diff));
    var prng = std.Random.DefaultPrng.init(0xD1AE_C704);
    const rnd = prng.random();
    var trial: u32 = 0;
    while (trial < 16) : (trial += 1) {
        var st: [6]ValueId = undefined;
        if (trial == 0) {
            st = tied_st;
        } else {
            try make_rand_sym_state(pool, rnd, a_mvs, b_mvs, fixed_mv, f_names, &st);
        }
        const ref_fp = (try checker.direct_sym.canonical_fp(&checker, &st)).?;
        var pa = [4]u8{ 0, 1, 2, 3 };
        var cont_a = true;
        while (cont_a) : (cont_a = next_perm_u8(&pa)) {
            var pb = [3]u8{ 0, 1, 2 };
            var cont_b = true;
            while (cont_b) : (cont_b = next_perm_u8(&pb)) {
                var fwd: [max_sym_elems]u8 = @splat(0);
                const off0 = checker.direct_sym.block_off[0];
                const off1 = checker.direct_sym.block_off[1];
                for (pa, 0..) |pv, idx| fwd[off0 + idx] = pv;
                for (pb, 0..) |pv, idx| fwd[off1 + idx] = pv;
                var pst: [6]ValueId = undefined;
                for (0..6) |vi| {
                    pst[vi] = try checker.direct_sym.permute_fwd(&checker, st[vi], &fwd);
                }
                const perm_fp = (try checker.direct_sym.canonical_fp(&checker, &pst)).?;
                try testing.expect(value.Fp128.eql(ref_fp, perm_fp));
            }
        }
        model.env.reset_scratch();
    }
}

test "DirectSym.canonical_fp {1,2} vs 1..2 parity and multi-block state count parity" {
    const src =
        \\---- MODULE DirectSymParity ----
        \\EXTENDS TLC, Integers, FiniteSets
        \\CONSTANTS Replicas, Values, NoneVal
        \\VARIABLES msgs, dec, last, domv
        \\Sym == Permutations(Replicas) \cup Permutations(Values)
        \\Init ==
        \\  /\ msgs = {}
        \\  /\ dec = NoneVal
        \\  /\ last = [r \in Replicas |-> 0]
        \\  /\ domv = 1..2
        \\Next ==
        \\  \E r \in Replicas, v \in Values :
        \\    /\ last[r] < 1
        \\    /\ Cardinality(msgs) < 3
        \\    /\ msgs' = msgs \cup {[acc |-> r, val |-> v, b |-> last[r] + 1]}
        \\    /\ last' = [last EXCEPT ![r] = @ + 1]
        \\    /\ dec' = IF dec = NoneVal THEN v ELSE dec
        \\    /\ domv' = IF msgs = {} THEN {1, 2} ELSE 1..2
        \\====
    ;
    const cfg =
        \\CONSTANTS
        \\  Replicas = {r1, r2, r3, r4}
        \\  Values = {v1, v2, v3}
        \\  NoneVal = none0
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var model: Model = undefined;
    _ = try model.init();
    defer model.deinit();
    try parse_test_model(&model, src, cfg);
    const gpa = testing.allocator;
    var res_fast = try model.check(.{ .check_deadlock = false });
    defer res_fast.deinit(gpa);
    var res_exact = try model.check(.{ .check_deadlock = false, .exact_keys = true });
    defer res_exact.deinit(gpa);
    try expect_results_exact(&res_fast, &res_exact);
    var ck = try Checker.init(gpa, &model.env, .{}, false, false, null);
    defer ck.deinit();
    try ck.load_symmetry();
    const pool = &model.env.pool;
    const r1 = try pool.mk_model(model.env.strings.lookup("r1").?);
    const r2 = try pool.mk_model(model.env.strings.lookup("r2").?);
    const iv = try pool.mk_interval(1, 2);
    const sv = try pool.mk_set(&.{ try pool.mk_int(1), try pool.mk_int(2) });
    const k_none = try pool.mk_model(model.env.strings.lookup("none0").?);
    const z0 = try pool.mk_int(0);
    const fn_zero = try pool.mk_fcn_pairs(&.{ r1, r2 }, &.{ z0, z0 });
    const row_iv = [4]ValueId{ try pool.mk_tuple(&.{ iv, r1 }), k_none, fn_zero, iv };
    const row_sv = [4]ValueId{ try pool.mk_tuple(&.{ sv, r2 }), k_none, fn_zero, sv };
    const fp_iv = (try ck.direct_sym.canonical_fp(&ck, &row_iv)).?;
    const fp_sv = (try ck.direct_sym.canonical_fp(&ck, &row_sv)).?;
    try testing.expect(value.Fp128.eql(fp_iv, fp_sv));
}

fn expect_results_exact(a: *const types.CheckResult, b: *const types.CheckResult) !void {
    assert(a.distinct <= a.generated or a.status != .ok);
    assert(b.distinct <= b.generated or b.status != .ok);
    try testing.expectEqual(a.status, b.status);
    try testing.expectEqual(a.generated, b.generated);
    try testing.expectEqual(a.distinct, b.distinct);
    try testing.expectEqual(a.depth, b.depth);
    try testing.expectEqual(a.queue, b.queue);
    try testing.expectEqual(a.outdegree, b.outdegree);
    if (a.trace_text) |ta| {
        try testing.expectEqualStrings(ta, b.trace_text.?);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), b.trace_text);
    }
    if (a.message) |ma| {
        try testing.expectEqualStrings(ma, b.message.?);
    } else {
        try testing.expectEqual(@as(?[]const u8, null), b.message);
    }
}

test "forced fp=0 collisions with --exact-keys produce zero false merges (plain, VIEW, SYMMETRY)" {
    // 1. Plain model (Store without invariant)
    {
        var m: Model = undefined;
        const b = try m.init();
        defer m.deinit();
        const root = try build_store(b, &m);
        m.cfg.invariants.clearRetainingCapacity();
        try m.start(root);
        var ref = try m.check(.{ .check_deadlock = false });
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{
            .check_deadlock = false,
            .exact_keys = true,
            .force_zero_fp = true,
        });
        defer zero_fp.deinit(testing.allocator);
        try expect_results_exact(&ref, &zero_fp);
        try testing.expectEqual(@as(u64, 13), zero_fp.distinct);
    }
    // 2. VIEW model with forced fp=0
    {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nVIEW View\nCONSTRAINT Keep\nINVARIANT Inv\n";
        try parse_test_model(&m, view_model, cfg);
        var ref = try m.check(.{});
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{ .exact_keys = true, .force_zero_fp = true });
        defer zero_fp.deinit(testing.allocator);
        try expect_results_exact(&ref, &zero_fp);
    }
    // 3. SYMMETRY model with forced fp=0
    {
        var m: Model = undefined;
        const b = try m.init();
        defer m.deinit();
        const root = try build_sym(b, &m);
        m.cfg.symmetry = b.s("Perms");
        try m.start(root);
        var ref = try m.check(.{});
        defer ref.deinit(testing.allocator);
        var zero_fp = try m.check(.{ .exact_keys = true, .force_zero_fp = true });
        defer zero_fp.deinit(testing.allocator);
        try expect_results_exact(&ref, &zero_fp);
        try testing.expectEqual(@as(u64, 4), zero_fp.distinct);
    }
}

const parallel_wide_spec =
    \\---- MODULE ParallelWide ----
    \\EXTENDS Naturals
    \\VARIABLES a, b, c, d, e, f
    \\Init == a \in 0..2 /\ b \in 0..2 /\ c \in 0..2 /\ d = 0 /\ e = 0 /\ f = 0
    \\StepA == a < 4 /\ a' = a + 1 /\ UNCHANGED <<b, c, d, e, f>>
    \\StepB == b < 4 /\ b' = b + 1 /\ UNCHANGED <<a, c, d, e, f>>
    \\StepC == c < 4 /\ c' = c + 1 /\ UNCHANGED <<a, b, d, e, f>>
    \\StepD == d < 2 /\ d' = d + 1 /\ UNCHANGED <<a, b, c, e, f>>
    \\Next == StepA \/ StepB \/ StepC \/ StepD
    \\InvOk == a + b + c + d < 20
    \\InvBad == a + b + c + d < 7
    \\ActBad == [][a' + b' + c' + d' < 6]_<<a, b, c, d, e, f>>
    \\====
;

test "ordered parallel general BFS matches w=1 across w=2,4,8 (ok, inv, deadlock, act)" {
    const cases = [_]struct { cfg: []const u8, want: types.CheckStatus }{
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n", .want = .ok },
        .{
            .cfg = "INIT Init\nNEXT Next\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n",
            .want = .invariant,
        },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\n", .want = .deadlock },
        .{
            .cfg = "INIT Init\nNEXT Next\nPROPERTY ActBad\nCHECK_DEADLOCK FALSE\n",
            .want = .action_property,
        },
    };
    for (cases) |tc| {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, parallel_wide_spec, tc.cfg);
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(tc.want, r1.status);
        for ([_]u32{ 2, 4, 8 }) |w| {
            var ck = try Checker.init(
                testing.allocator,
                &m.env,
                .{ .workers = w },
                false,
                false,
                null,
            );
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var rw = try ck.result(try ck.run());
            defer rw.deinit(testing.allocator);
            try expect_results_exact(&r1, &rw);
        }
    }
}

test "ordered parallel BFS matches w=1 with graph, exact_keys, force_zero_fp, SYMMETRY" {
    // 1. Graph recording + exact_keys + forced fp=0 on wide frontier (>=256 states on a level!)
    {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n";
        try parse_test_model(&m, parallel_wide_spec, cfg);
        var g1 = types.CsrGraph.init_empty();
        defer g1.deinit(testing.allocator);
        var r1 = try run_general_bfs(testing.allocator, &m.env, .{ .workers = 1 }, &g1);
        defer r1.deinit(testing.allocator);
        var g4 = types.CsrGraph.init_empty();
        defer g4.deinit(testing.allocator);
        var r4 = try run_general_bfs(
            testing.allocator,
            &m.env,
            .{ .workers = 4, .exact_keys = true, .force_zero_fp = true },
            &g4,
        );
        defer r4.deinit(testing.allocator);
        try expect_results_exact(&r1, &r4);
        try testing.expectEqual(g1.state_count, g4.state_count);
        try testing.expectEqualSlices(u32, g1.offsets, g4.offsets);
        try testing.expectEqualSlices(u32, g1.edges, g4.edges);
        try testing.expectEqualSlices(i32, g1.edge_acts, g4.edge_acts);
    }
    // 2. SYMMETRY (explicit perms) + DirectSym + VIEW under parallel workers
    {
        const sym_src =
            \\---- MODULE ParSym ----
            \\EXTENDS TLC, Naturals, FiniteSets
            \\CONSTANT N
            \\VARIABLES s, k
            \\Sym == Permutations(N)
            \\Init == s = {} /\ k = 0
            \\Next == \/ (\E x \in N \ s : s' = s \cup {x} /\ k' = k)
            \\        \/ (k < 3 /\ k' = k + 1 /\ UNCHANGED s)
            \\====
        ;
        const cfg =
            "CONSTANT N = {n1, n2, n3, n4, n5}\n" ++
            "INIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, sym_src, cfg);
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        var r4 = try ck.result(try ck.run());
        defer r4.deinit(testing.allocator);
        try expect_results_exact(&r1, &r4);
        try testing.expectEqual(@as(u64, 24), r4.distinct);
    }
}

fn sym_order_weight(p: *const value.ValuePool, v: ValueId) u64 {
    assert(v != none);
    const e = p.get(v);
    assert(e.tag != .undef);
    return switch (e.tag) {
        .bool_v, .int_v, .str_v, .model_v => 0,
        .tuple, .record, .fcn => blk: {
            if (e.n == 0) break :blk 0;
            const start: u32 = if (e.tag == .tuple) 0 else e.n;
            const vals = p.kids_slice(v)[start .. start + e.n];
            for (vals) |kv| {
                const kt = p.tag(kv);
                if (kt != .bool_v and kt != .int_v and kt != .str_v and kt != .model_v) {
                    break :blk 2;
                }
            }
            break :blk 1;
        },
        .lazy_fcn => 2,
        else => if (value.ValuePool.is_set_tag(e.tag)) 3 else 4,
    };
}

test "parallel BFS safely materializes permanent lazy sets without mutating shared_perm" {
    const src =
        \\---- MODULE ParLazyPerm ----
        \\EXTENDS Naturals, FiniteSets
        \\S1 == 1..4
        \\S2 == SUBSET {1, 2}
        \\S3 == [1..2 -> 0..1]
        \\VARIABLES x, s
        \\Init == x \in 1..4 /\ s = {}
        \\Next ==
        \\  \/ (x < 4 /\ x' = x + 1 /\
        \\      s' = s \cup {Cardinality(S1), Cardinality(S2), Cardinality(S3)})
        \\  \/ (x = 4 /\ x' = 1 /\ s' = IF s = {} THEN S1 ELSE {})
        \\Inv == \A e \in s : e \in 1..4
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, src, cfg);
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    for ([_]bool{ false, true }) |exact| {
        var ck = try Checker.init(
            testing.allocator,
            &m.env,
            .{ .workers = 4, .exact_keys = exact },
            false,
            false,
            null,
        );
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        var r4 = try ck.result(try ck.run());
        defer r4.deinit(testing.allocator);
        try expect_results_exact(&r1, &r4);
    }
}

test "symmetry canonical_order is invariant across set representations" {
    const src =
        \\---- MODULE SymSetRep ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS P, p1, p2, p3
        \\VARIABLES a, b
        \\Sym == Permutations(P)
        \\Init == a = {p1} /\ b = {p2, p3}
        \\Next ==
        \\  \/ (a' = a \cup {p1} /\ b' = b)
        \\  \/ (a' = {p2} /\ b' = {p1, p3})
        \\====
    ;
    // Small group (|S3| = 6, explicit perms) and large group (|S6| = 720, DirectSym).
    const cfgs = [_][]const u8{
        "CONSTANT P = {p1, p2, p3}\nCONSTANT p1 = p1\nCONSTANT p2 = p2\nCONSTANT p3 = p3\n" ++
            "INIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n",
        "CONSTANT P = {p1, p2, p3, p4, p5, p6}\nCONSTANT p1 = p1\nCONSTANT p2 = p2\n" ++
            "CONSTANT p3 = p3\nINIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n",
    };
    for (cfgs) |cfg| {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, src, cfg);
        var r1 = try m.check(.{ .workers = 1 });
        defer r1.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, r1.status);
        try testing.expectEqual(@as(u64, 1), r1.distinct);
    }
}

test "parallel bulk arena merge, AtomicLevelSet, and compiled box_act match w=1" {
    const src =
        \\---- MODULE BulkMergeBoxAct ----
        \\EXTENDS Naturals, Sequences
        \\P == {"a", "b"}
        \\SortedPairs == {s \in (1..3) \X (1..3) : s[1] <= s[2]}
        \\VARIABLES f, log
        \\Init == f = [p \in P |-> [x |-> 0, y |-> 0]] /\ log \in SortedPairs
        \\Step(p) ==
        \\  /\ f[p].x < 2
        \\  /\ f' = [f EXCEPT ![p] = [@ EXCEPT !.x = @ + 1, !.y = @ + log[1]]]
        \\  /\ log' = IF log[1] < log[2] THEN <<log[1] + 1, log[2]>> ELSE log
        \\Next == (\E p \in P : Step(p)) \/ UNCHANGED <<f, log>>
        \\Inv == \A p \in P : f[p].x <= 2 /\ f[p].y <= 6
        \\StepProp == [][Next]_<<f, log>>
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Inv
        \\PROPERTY StepProp
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, src, cfg);
    try testing.expectEqual(@as(usize, 1), m.env.compiled.implied_actions.len);
    try testing.expect(m.env.compiled.implied_actions[0].entry != general_ir.invalid_pc);
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
    defer ck.deinit();
    ck.parallel_min_frontier = 2;
    var r4 = try ck.result(try ck.run());
    defer r4.deinit(testing.allocator);
    try expect_results_exact(&r1, &r4);
}

test "VIEW + SYMMETRY with multi-tier sym_order_weight matches w=1 and w=4" {
    const src =
        \\---- MODULE ViewSymWeight ----
        \\EXTENDS TLC, Naturals
        \\CONSTANTS S, s1, s2, s3
        \\VARIABLES msgs, term, leader, ctr
        \\Sym == Permutations(S)
        \\View == <<msgs, term, leader>>
        \\Init ==
        \\  /\ msgs = {}
        \\  /\ term = [s \in S |-> 0]
        \\  /\ leader = s1
        \\  /\ ctr = 0
        \\Next ==
        \\  \/ \E a, b \in S :
        \\       /\ ctr < 2
        \\       /\ msgs' = msgs \cup {[src |-> a, dst |-> b]}
        \\       /\ term' = [term EXCEPT ![a] = (@ + 1) % 2]
        \\       /\ leader' = b
        \\       /\ ctr' = ctr + 1
        \\====
    ;
    const cfg =
        \\CONSTANTS S = {s1, s2, s3}
        \\          s1 = s1
        \\          s2 = s2
        \\          s3 = s3
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\VIEW View
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, src, cfg);
    var r1 = try m.check(.{ .workers = 1 });
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    var ck = try Checker.init(testing.allocator, &m.env, .{ .workers = 4 }, false, false, null);
    defer ck.deinit();
    ck.parallel_min_frontier = 2;
    var r4 = try ck.result(try ck.run());
    defer r4.deinit(testing.allocator);
    try expect_results_exact(&r1, &r4);
}

test "issues #3/#4: parallel -store & forced-spill FpSet128 match in-memory w=1 exactly" {
    if (comptime disk_store.is_wasm) return;
    const cases = [_]struct { cfg: []const u8, want: types.CheckStatus }{
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n", .want = .ok },
        .{
            .cfg = "INIT Init\nNEXT Next\nINVARIANT InvBad\nCHECK_DEADLOCK FALSE\n",
            .want = .invariant,
        },
        .{ .cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\n", .want = .deadlock },
        .{
            .cfg = "INIT Init\nNEXT Next\nPROPERTY ActBad\nCHECK_DEADLOCK FALSE\n",
            .want = .action_property,
        },
    };
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fs.path.join(
        testing.allocator,
        &.{ ".zig-cache", "tmp", &tmp.sub_path },
    );
    defer testing.allocator.free(root_dir);
    var threaded = std.Io.Threaded.init(testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    for (cases, 0..) |tc, ci| {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, parallel_wide_spec, tc.cfg);
        m.env.ctx.io = io;
        var ref = try m.check(.{ .workers = 1 });
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(tc.want, ref.status);

        const configs = [_]struct { workers: u32, spill: u32 }{
            .{ .workers = 1, .spill = 0 },
            .{ .workers = 4, .spill = 0 },
            .{ .workers = 1, .spill = 16 },
            .{ .workers = 4, .spill = 16 },
            .{ .workers = 8, .spill = 16 },
        };
        for (configs, 0..) |cfg_run, ri| {
            const sdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/c{d}_r{d}",
                .{ root_dir, ci, ri },
            );
            defer testing.allocator.free(sdir);
            var ck = try Checker.init(
                testing.allocator,
                &m.env,
                .{
                    .workers = cfg_run.workers,
                    .store_dir = sdir,
                    .fp_spill_threshold = cfg_run.spill,
                },
                false,
                false,
                null,
            );
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var res = try ck.result(try ck.run());
            defer res.deinit(testing.allocator);
            try expect_results_exact(&ref, &res);
            if (cfg_run.spill > 0 and ref.distinct >= cfg_run.spill) {
                try testing.expect(ck.disk_fp != null and ck.disk_fp.?.spill_count > 0);
            }
        }
    }
}

test "issue #3/#4: forced fp=0 spill and parallel checkpoint/recover with spilled FpSet128" {
    if (comptime disk_store.is_wasm) return;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_dir = try std.fs.path.join(
        testing.allocator,
        &.{ ".zig-cache", "tmp", &tmp.sub_path },
    );
    defer testing.allocator.free(root_dir);
    var threaded = std.Io.Threaded.init(testing.allocator, .{});
    defer threaded.deinit();
    const io = threaded.io();

    // 1. Single-state fp==0 spill does not lose or confuse Fp128.zero.
    {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvOk\nCHECK_DEADLOCK FALSE\n";
        try parse_test_model(&m, parallel_wide_spec, cfg);
        m.env.ctx.io = io;
        const sdir = try std.fmt.allocPrint(testing.allocator, "{s}/zero_fp", .{root_dir});
        defer testing.allocator.free(sdir);
        var ck = try Checker.init(
            testing.allocator,
            &m.env,
            .{
                .workers = 1,
                .store_dir = sdir,
                .fp_spill_threshold = 1,
                .force_zero_fp = true,
            },
            false,
            false,
            null,
        );
        defer ck.deinit();
        var res = try ck.result(try ck.run());
        defer res.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.ok, res.status);
        try testing.expectEqual(@as(u64, 1), res.distinct);
        try testing.expect(ck.disk_fp != null);
        try testing.expect(try ck.disk_fp.?.contains(testing.allocator, .zero));
    }

    // 2. Parallel -store + forced spill + checkpoint at depth 3, then recover with w=1 and w=4.
    {
        const deep_spec =
            \\---- MODULE DeepSpillCkpt ----
            \\EXTENDS Naturals
            \\VARIABLES a, b, c
            \\Init == a \in 0..2 /\ b \in 0..2 /\ c \in 0..2
            \\Next ==
            \\  \/ (a < 5 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
            \\  \/ (b < 5 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
            \\  \/ (c < 5 /\ c' = c + 1 /\ UNCHANGED <<a, b>>)
            \\InvDeep == a + b + c < 10
            \\====
        ;
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const cfg = "INIT Init\nNEXT Next\nINVARIANT InvDeep\nCHECK_DEADLOCK FALSE\n";
        try parse_test_model(&m, deep_spec, cfg);
        m.env.ctx.io = io;
        var ref = try m.check(.{ .workers = 1 });
        defer ref.deinit(testing.allocator);
        try testing.expectEqual(types.CheckStatus.invariant, ref.status);
        try testing.expect(ref.depth >= 4);

        const ckpt_dir = try std.fmt.allocPrint(testing.allocator, "{s}/ckpt_spill", .{root_dir});
        defer testing.allocator.free(ckpt_dir);
        {
            var ck = try Checker.init(
                testing.allocator,
                &m.env,
                .{
                    .workers = 4,
                    .store_dir = ckpt_dir,
                    .checkpoint_dir = ckpt_dir,
                    .checkpoint_levels = 1,
                    .dfid_depth = 3,
                    .fp_spill_threshold = 16,
                },
                false,
                false,
                null,
            );
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var part = try ck.result(try ck.run());
            defer part.deinit(testing.allocator);
            try testing.expectEqual(types.CheckStatus.ok, part.status);
            try testing.expect(ck.disk_fp != null and ck.disk_fp.?.spill_count > 0);
        }

        for ([_]u32{ 1, 4 }) |w| {
            const wdir = try std.fmt.allocPrint(
                testing.allocator,
                "{s}/rec_w{d}",
                .{ root_dir, w },
            );
            defer testing.allocator.free(wdir);
            var ck = try Checker.init(
                testing.allocator,
                &m.env,
                .{
                    .workers = w,
                    .store_dir = wdir,
                    .recover_dir = ckpt_dir,
                    .fp_spill_threshold = 16,
                },
                false,
                false,
                null,
            );
            defer ck.deinit();
            ck.parallel_min_frontier = 4;
            var res = try ck.result(try ck.run());
            defer res.deinit(testing.allocator);
            try expect_results_exact(&ref, &res);
        }
    }
}

const ckpt_id_lib = "---- MODULE CkptLib ----\nEXTENDS Naturals\nBound == 4\n====\n";
const ckpt_id_main =
    \\---- MODULE CkptMain ----
    \\EXTENDS Naturals, CkptLib
    \\CONSTANT K
    \\VARIABLE x
    \\Init == x = 0
    \\Next == x < Bound + K /\ x' = x + 1
    \\Inv == x >= 0
    \\====
    \\
;
const ckpt_id_cfg = "CONSTANT K = 1\nINIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";

/// Writes `CkptMain.tla`, `CkptLib.tla` and `CkptMain.cfg` into `dir` and loads them from disk
/// exactly like the CLI (module loader + config parser), so EXTENDS resolution is real.
fn load_ckpt_id_model(
    m: *Model,
    io: std.Io,
    dir: []const u8,
    files: [3][]const u8,
) !void {
    assert(!m.started);
    assert(dir.len > 0);
    const gpa = testing.allocator;
    var cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, dir);
    const names = [3][]const u8{ "CkptMain.tla", "CkptLib.tla", "CkptMain.cfg" };
    for (names, files) |name, text| {
        const path = try std.fs.path.join(gpa, &.{ dir, name });
        defer gpa.free(path);
        try cwd.writeFile(io, .{ .sub_path = path, .data = text });
    }
    const main_path = try std.fs.path.join(gpa, &.{ dir, names[0] });
    defer gpa.free(main_path);
    var loaded: @import("module_loader.zig").Loaded = .{};
    defer loaded.deinit(gpa);
    var diag: @import("module_loader.zig").LoadDiagnostic = .{};
    defer diag.deinit(gpa);
    try @import("module_loader.zig").load_diag_opts(
        gpa,
        io,
        &m.strings,
        &m.store,
        main_path,
        &loaded,
        &diag,
        .{},
    );
    try @import("cfg_parser.zig").parse(gpa, &m.strings, files[2], &m.cfg);
    try m.start(loaded.root);
    m.env.ctx.io = io;
}

fn run_ckpt_id_checker(m: *Model, opts: types.CheckOptions) !types.CheckResult {
    assert(m.started);
    assert(opts.workers >= 1);
    var ck = try Checker.init(testing.allocator, &m.env, opts, false, false, null);
    defer ck.deinit();
    return ck.result(try ck.run());
}

test "checkpoint identity: edited invariant, constant, or imported operator rejects recovery" {
    if (comptime disk_store.is_wasm) return;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const gpa = testing.allocator;
    const root = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path });
    defer gpa.free(root);
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();
    const base_files = [3][]const u8{ ckpt_id_main, ckpt_id_lib, ckpt_id_cfg };
    const ckpt_dir = try std.fs.path.join(gpa, &.{ root, "ckpt" });
    defer gpa.free(ckpt_dir);
    var full_distinct: u64 = 0;
    {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const dir = try std.fs.path.join(gpa, &.{ root, "base" });
        defer gpa.free(dir);
        try load_ckpt_id_model(&m, io, dir, base_files);
        var full = try m.check(.{});
        defer full.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, full.status);
        full_distinct = full.distinct;
        var part = try run_ckpt_id_checker(&m, .{
            .workers = 1,
            .checkpoint_dir = ckpt_dir,
            .checkpoint_levels = 1,
            .dfid_depth = 3,
        });
        defer part.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, part.status);
        try testing.expect(part.distinct < full.distinct);
    }
    // (b) The identical model (freshly loaded) resumes with a different worker count.
    for ([_]u32{ 1, 4 }) |w| {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const dir = try std.fmt.allocPrint(gpa, "{s}/same_w{d}", .{ root, w });
        defer gpa.free(dir);
        try load_ckpt_id_model(&m, io, dir, base_files);
        var res = try run_ckpt_id_checker(&m, .{ .workers = w, .recover_dir = ckpt_dir });
        defer res.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.ok, res.status);
        try testing.expectEqual(full_distinct, res.distinct);
    }
    try expect_ckpt_id_variants_rejected(io, root, ckpt_dir);
}

/// (a) Each edit changes only text the old 4-field signature ignored (same variables and
/// predicate counts), so a stale checkpoint used to be accepted.
fn expect_ckpt_id_variants_rejected(io: std.Io, root: []const u8, ckpt_dir: []const u8) !void {
    assert(root.len > 0);
    assert(ckpt_dir.len > 0);
    const gpa = testing.allocator;
    const inv_main = try std.mem.replaceOwned(u8, gpa, ckpt_id_main, "x >= 0", "x > 0");
    defer gpa.free(inv_main);
    const lib_edit = try std.mem.replaceOwned(u8, gpa, ckpt_id_lib, "Bound == 4", "Bound == 9");
    defer gpa.free(lib_edit);
    const cfg_edit = try std.mem.replaceOwned(u8, gpa, ckpt_id_cfg, "K = 1", "K = 2");
    defer gpa.free(cfg_edit);
    const variants = [_][3][]const u8{
        .{ inv_main, ckpt_id_lib, ckpt_id_cfg },
        .{ ckpt_id_main, lib_edit, ckpt_id_cfg },
        .{ ckpt_id_main, ckpt_id_lib, cfg_edit },
    };
    for (variants, 0..) |files, vi| {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        const dir = try std.fmt.allocPrint(gpa, "{s}/variant{d}", .{ root, vi });
        defer gpa.free(dir);
        try load_ckpt_id_model(&m, io, dir, files);
        var res = try run_ckpt_id_checker(&m, .{ .workers = 2, .recover_dir = ckpt_dir });
        defer res.deinit(gpa);
        try testing.expectEqual(types.CheckStatus.runtime_error, res.status);
        try testing.expect(std.mem.indexOf(u8, res.message.?, "SignatureMismatch") != null);
    }
    // Sanity: the edited invariant really is violated in state 1 on a fresh run.
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    const dir = try std.fmt.allocPrint(gpa, "{s}/variant_fresh", .{root});
    defer gpa.free(dir);
    try load_ckpt_id_model(&m, io, dir, .{ inv_main, ckpt_id_lib, ckpt_id_cfg });
    var fresh = try m.check(.{});
    defer fresh.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, fresh.status);
    try testing.expectEqual(@as(u32, 1), fresh.depth);
}

const wave_e_packed_spec =
    \\---- MODULE WaveEPacked ----
    \\EXTENDS Naturals, Sequences
    \\VARIABLES grid, clk, msg, done
    \\Proc == {1, 2}
    \\Init ==
    \\    /\ grid = [p \in Proc |-> [q \in Proc |-> 0]]
    \\    /\ clk = [p \in Proc |-> 0]
    \\    /\ msg = [p \in Proc |-> <<>>]
    \\    /\ done = {}
    \\Send(p, q) ==
    \\    /\ clk[p] < 3
    \\    /\ grid[p][q] < 2
    \\    /\ grid' = [grid EXCEPT ![p][q] = @ + 1]
    \\    /\ clk' = [clk EXCEPT ![p] = @ + 1]
    \\    /\ msg' = [msg EXCEPT ![q] = Append(@, p)]
    \\    /\ UNCHANGED done
    \\Recv(p) ==
    \\    /\ msg[p] # <<>>
    \\    /\ msg' = [msg EXCEPT ![p] = Tail(@)]
    \\    /\ done' = done \union {Head(msg[p])}
    \\    /\ UNCHANGED <<grid, clk>>
    \\Next ==
    \\    \/ \E p \in Proc : \E q \in Proc : Send(p, q)
    \\    \/ \E p \in Proc : Recv(p)
    \\Cap == \A p \in Proc : clk[p] <= 3
    \\TypeOK ==
    \\    /\ grid \in [Proc -> [Proc -> 0..2]]
    \\    /\ clk \in [Proc -> 0..3]
    \\    /\ \A p \in Proc : Len(msg[p]) <= 6
    \\    /\ done \subseteq Proc
    \\BadInv == \A p \in Proc : clk[p] < 3
    \\====
;

fn run_packed_check(
    m: *Model,
    workers: u32,
    exact_keys: bool,
    expect_packed: bool,
    expect_masks: bool,
) !types.CheckResult {
    assert(workers >= 1);
    assert(m.started);
    var ck = try Checker.init(
        testing.allocator,
        &m.env,
        .{ .workers = workers, .exact_keys = exact_keys },
        false,
        false,
        null,
    );
    defer ck.deinit();
    ck.parallel_min_frontier = 4;
    const f = try ck.run();
    var r = try ck.result(f);
    errdefer r.deinit(testing.allocator);
    if (expect_packed) {
        try testing.expect(ck.packed_active);
        try testing.expect(ck.packed_code.code.len > 0);
    }
    if (expect_masks) try testing.expect(ck.packed_dispatch.use_masks);
    return r;
}

test "waveE: packed BFS w=1 vs w=4 parity, lock-free FpSet128, and fail_sid rollback" {
    const ok_cfg =
        "INIT Init\nNEXT Next\nCONSTRAINT Cap\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    var m_ok: Model = undefined;
    _ = try m_ok.init();
    defer m_ok.deinit();
    try parse_test_model(&m_ok, wave_e_packed_spec, ok_cfg);
    var ref_ok = try run_packed_check(&m_ok, 1, true, false, false);
    defer ref_ok.deinit(testing.allocator);
    var p1_ok = try run_packed_check(&m_ok, 1, false, true, true);
    defer p1_ok.deinit(testing.allocator);
    var p4_ok = try run_packed_check(&m_ok, 4, false, true, true);
    defer p4_ok.deinit(testing.allocator);
    try expect_results_exact(&ref_ok, &p1_ok);
    try expect_results_exact(&ref_ok, &p4_ok);
    try testing.expectEqual(types.CheckStatus.ok, p4_ok.status);

    const bad_cfg =
        "INIT Init\nNEXT Next\nCONSTRAINT Cap\nINVARIANT TypeOK\n" ++
        "INVARIANT BadInv\nCHECK_DEADLOCK FALSE\n";
    var m_bad: Model = undefined;
    _ = try m_bad.init();
    defer m_bad.deinit();
    try parse_test_model(&m_bad, wave_e_packed_spec, bad_cfg);
    var ref_bad = try run_packed_check(&m_bad, 1, true, false, false);
    defer ref_bad.deinit(testing.allocator);
    var p1_bad = try run_packed_check(&m_bad, 1, false, true, true);
    defer p1_bad.deinit(testing.allocator);
    var p4_bad = try run_packed_check(&m_bad, 4, false, true, true);
    defer p4_bad.deinit(testing.allocator);
    try expect_results_exact(&ref_bad, &p1_bad);
    try expect_results_exact(&ref_bad, &p4_bad);
    try testing.expectEqual(types.CheckStatus.invariant, p4_bad.status);
}

test "waveE: packed dynamic shape change restarts unpacked cleanly (w=1 vs w=4)" {
    const dyn_spec =
        \\---- MODULE WaveEDyn ----
        \\EXTENDS Naturals
        \\VARIABLES step, box
        \\Init == step = 0 /\ box = [i \in {1, 2} |-> i]
        \\Grow ==
        \\    /\ step < 6
        \\    /\ step' = step + 1
        \\    /\ box' = IF step < 2 THEN [box EXCEPT ![1] = @ + 1]
        \\               ELSE IF step = 2 THEN [a |-> step, b |-> 9]
        \\               ELSE [a |-> box.a + 1, b |-> box.b]
        \\Branch ==
        \\    /\ step < 4
        \\    /\ step' = step + 1
        \\    /\ box' = box
        \\Next == Grow \/ Branch
        \\Inv == step < 6
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, dyn_spec, cfg);
    var ref = try run_packed_check(&m, 1, true, false, false);
    defer ref.deinit(testing.allocator);
    for ([_]u32{ 1, 4 }) |w| {
        var ck = try Checker.init(
            testing.allocator,
            &m.env,
            .{ .workers = w },
            false,
            false,
            null,
        );
        defer ck.deinit();
        ck.parallel_min_frontier = 2;
        const f = try ck.run();
        try testing.expect(ck.packed_disabled and !ck.packed_active);
        var res = try ck.result(f);
        defer res.deinit(testing.allocator);
        try expect_results_exact(&ref, &res);
    }
}

test "waveE: incremental EXCEPT invariants, constraints, aliasing and fallback parity" {
    const inc_spec =
        \\---- MODULE WaveEInc ----
        \\EXTENDS Naturals
        \\VARIABLES f, lim, step
        \\Dom == {1, 2, 3}
        \\Init == f = [p \in Dom |-> 0] /\ lim = 2 /\ step = 0
        \\Bump(p) ==
        \\    /\ step < 4
        \\    /\ f' = [f EXCEPT ![p] = @ + 1]
        \\    /\ lim' = lim
        \\    /\ step' = step + 1
        \\Tighten ==
        \\    /\ step < 4
        \\    /\ lim > 1
        \\    /\ lim' = lim - 1
        \\    /\ UNCHANGED <<f, step>>
        \\Next == (\E p \in Dom : Bump(p)) \/ Tighten
        \\Keep == \A p \in Dom : f[p] <= 1
        \\InvAlias == \A p \in Dom : f[p] <= lim
        \\InvMix == (\A p \in Dom : f[p] <= 1) /\ (f \in [Dom -> 0..1])
        \\====
    ;
    const cfg =
        "INIT Init\nNEXT Next\nCONSTRAINT Keep\n" ++
        "INVARIANT InvAlias\nINVARIANT InvMix\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, inc_spec, cfg);
    var ref = try run_packed_check(&m, 1, true, false, false);
    defer ref.deinit(testing.allocator);
    var p1 = try run_packed_check(&m, 1, false, true, false);
    defer p1.deinit(testing.allocator);
    var p4 = try run_packed_check(&m, 4, false, true, false);
    defer p4.deinit(testing.allocator);
    try expect_results_exact(&ref, &p1);
    try expect_results_exact(&ref, &p4);
    try testing.expectEqual(types.CheckStatus.invariant, p4.status);
}

test "waveE: FpSet128 atomic_insert_level, strip_uncommitted, and mid-commit grow" {
    const gpa = testing.allocator;
    var fps = try FpSet128.init_mode(gpa, 64, false);
    defer fps.deinit(gpa);
    var i: u64 = 1;
    while (i <= 20) : (i += 1) {
        const fp: value.Fp128 = .{
            .lo = i *% 0x9e3779b97f4a7c15,
            .hi = i *% 0xbf58476d1ce4e5b9,
        };
        try testing.expect(try fps.put(gpa, fp, @intCast(i - 1)) == null);
    }
    try fps.prepare_atomic(gpa, 16);
    var local_ins: u32 = 0;
    const fp_new: value.Fp128 = .{ .lo = 0x1111222233334444, .hi = 0x5555666677778888 };
    const r1 = fps.atomic_insert_level(fp_new, 10, &local_ins);
    try testing.expect(r1 == .inserted);
    const r2 = fps.atomic_insert_level(fp_new, 5, &local_ins);
    try testing.expect(r2 == .cur_level and r2.cur_level.need_stage);
    const r3 = fps.atomic_insert_level(fp_new, 12, &local_ins);
    try testing.expect(r3 == .cur_level and !r3.cur_level.need_stage);
    try fps.strip_uncommitted(gpa);
    try testing.expectEqual(@as(u32, 20), fps.size);
    try fps.prepare_atomic(gpa, 16);
    try testing.expect(fps.atomic_lookup(fp_new, 1) == .miss);
    var grew = false;
    try testing.expect(try fps.commit_or_put(gpa, fp_new, 5, &grew));
    try testing.expect(!try fps.commit_or_put(gpa, fp_new, 10, &grew));
    try testing.expectEqual(@as(u32, 21), fps.size);
}

test "waveG: rehash_inits_packed handles non-power-of-two n_inits > 512" {
    const spec =
        \\---- MODULE RehashNonPow2 ----
        \\EXTENDS Integers
        \\VARIABLES x, f
        \\Init == x \in 1..600 /\ f = [i \in {1, 2} |-> 0]
        \\Next == x < 600 /\ x' = x + 1 /\ f' = [f EXCEPT ![1] = (@ + 1) % 2]
        \\Inv == x >= 1 /\ f[1] \in 0..1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, spec, cfg);
    var ref = try run_packed_check(&m, 1, true, false, false);
    defer ref.deinit(testing.allocator);
    var p1 = try run_packed_check(&m, 1, false, true, false);
    defer p1.deinit(testing.allocator);
    var p4 = try run_packed_check(&m, 4, false, true, false);
    defer p4.deinit(testing.allocator);
    try expect_results_exact(&ref, &p1);
    try expect_results_exact(&ref, &p4);
    try testing.expectEqual(@as(u64, 1199), p1.distinct);
    try testing.expectEqual(types.CheckStatus.ok, p1.status);
}

test "waveG: bitset_set packed BFS parity (bit-15, masked loops, idx2_field, Maximum, fallback)" {
    const spec =
        \\---- MODULE BitsetParity ----
        \\EXTENDS Integers
        \\VARIABLES msgs, a
        \\Univ == [type : {"a", "b"}, v : 0..9]
        \\Maximum(S) ==
        \\  LET Max[T \in SUBSET S] ==
        \\    IF T = {} THEN -1
        \\    ELSE LET n == CHOOSE x \in T : TRUE
        \\             r == Max[T \ {n}]
        \\         IN IF n >= r THEN n ELSE r
        \\  IN Max[S]
        \\Init == msgs = {[type |-> "a", v |-> 0]}
        \\     /\ a = [i \in {1, 2} |-> [j \in {1, 2} |-> [bal |-> 0]]]
        \\AddA == msgs' = msgs \union {[type |-> "a", v |-> 8]} /\ UNCHANGED a
        \\Step ==
        \\  /\ ~\E m \in msgs : m.type = "b" /\ m.v = 9
        \\  /\ \E m \in msgs :
        \\       /\ m.type = "a"
        \\       /\ a[1][2].bal <= m.v
        \\       /\ LET s == {k \in msgs : k.type = "a"}
        \\              mx == Maximum({k.v : k \in s})
        \\          IN /\ msgs' = msgs \union {[type |-> "b", v |-> mx]}
        \\             /\ a' = [a EXCEPT ![1][2].bal = mx + 1]
        \\Next == AddA \/ Step
        \\Inv == msgs \subseteq Univ /\ a[1][2].bal \in 0..9
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, spec, cfg);
    var ref = try run_packed_check(&m, 1, true, false, false);
    defer ref.deinit(testing.allocator);
    var p1 = try run_packed_check(&m, 1, false, true, false);
    defer p1.deinit(testing.allocator);
    var p4 = try run_packed_check(&m, 4, false, true, false);
    defer p4.deinit(testing.allocator);
    try expect_results_exact(&ref, &p1);
    try expect_results_exact(&ref, &p4);
    try testing.expectEqual(types.CheckStatus.ok, p1.status);
    try testing.expect(p1.distinct >= 6);

    const spec_bad =
        \\---- MODULE BitsetBad ----
        \\EXTENDS Integers
        \\VARIABLES msgs
        \\Univ == 0..17
        \\Init == msgs = {0, 15}
        \\Next == msgs' = msgs \union {99}
        \\Inv == msgs \subseteq Univ
        \\====
    ;
    var mb: Model = undefined;
    _ = try mb.init();
    defer mb.deinit();
    try parse_test_model(&mb, spec_bad, cfg);
    var b_ref = try run_packed_check(&mb, 1, true, false, false);
    defer b_ref.deinit(testing.allocator);
    var b_p1 = try run_packed_check(&mb, 1, false, false, false);
    defer b_p1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, b_ref.status);
    try testing.expectEqual(types.CheckStatus.invariant, b_p1.status);
}

test "waveG: action composition (cdot), lazy filter_set, and UNION monotonic pruning" {
    const spec_cdot =
        \\---- MODULE CdotTest ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Inc == x < 3 /\ x' = x + 1
        \\Next == (Inc \cdot Inc) \/ (x = 2 /\ x' = 3)
        \\Inv == x \in {0, 2, 3}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, spec_cdot, cfg);
    var r1 = try run_packed_check(&m1, 1, false, false, false);
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(@as(u64, 3), r1.distinct);

    const spec_filter =
        \\---- MODULE LazyFilterMemo ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES x
        \\F[p \in {1, 2}] == {k \in {p, p + 1} : k > 0}
        \\Init == x \in F[1] /\ 2 \in F[1]
        \\Next == x' \in F[2]
        \\Inv == x \in 1..3
        \\====
    ;
    var m2: Model = undefined;
    _ = try m2.init();
    defer m2.deinit();
    try parse_test_model(&m2, spec_filter, cfg);
    var r2 = try run_packed_check(&m2, 1, false, false, false);
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 3), r2.distinct);

    const spec_union =
        \\---- MODULE UnionPrune ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES s
        \\S == {ss \in UNION {[1..n -> 1..4] : n \in 0..5} :
        \\        \A i, j \in 1..Len(ss) : (i < j) => (ss[i] =< ss[j])}
        \\Init == s \in S
        \\Next == UNCHANGED s
        \\Inv == Len(s) <= 5
        \\====
    ;
    var m3: Model = undefined;
    _ = try m3.init();
    defer m3.deinit();
    try parse_test_model(&m3, spec_union, cfg);
    var r3 = try run_packed_check(&m3, 1, false, false, false);
    defer r3.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r3.status);
    try testing.expectEqual(@as(u64, 126), r3.distinct);
}

test "waveG: repeated ENABLED releases driver goals and unenumerable set still fails" {
    const spec_en =
        \\---- MODULE RepeatedEnabled ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x \in 1..50
        \\Step == x > 0 /\ x' = x - 1
        \\Next == Step
        \\Prop == <>[](~ENABLED Step)
        \\====
    ;
    const cfg_en = "INIT Init\nNEXT Next\nPROPERTY Prop\nCHECK_DEADLOCK FALSE\n";
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, spec_en, cfg_en);
    var r1 = try run_packed_check(&m1, 1, false, false, false);
    defer r1.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r1.status);
    try testing.expectEqual(@as(u64, 51), r1.distinct);

    const spec_unenum =
        \\---- MODULE UnenumFilter ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Bad == {n \in Nat : n < 2}
        \\Init == x \in Bad
        \\Next == UNCHANGED x
        \\====
    ;
    const cfg_unenum = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var m2: Model = undefined;
    _ = try m2.init();
    defer m2.deinit();
    try parse_test_model(&m2, spec_unenum, cfg_unenum);
    var r2 = try run_packed_check(&m2, 1, false, false, false);
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r2.status);
}

test "waveG: FoldFunctionOnSet and FoldSet bare-operator lambda compile parallel-safe" {
    const stub_fse =
        \\---- MODULE FiniteSetsExt ----
        \\FoldSet(op(_, _), base, S) == base
        \\====
    ;
    const stub_fn =
        \\---- MODULE Functions ----
        \\FoldFunctionOnSet(op(_, _), base, f, S) == base
        \\====
    ;
    const spec =
        \\---- MODULE WaveGFold ----
        \\EXTENDS Integers, FiniteSetsExt, Functions
        \\VARIABLES f, x
        \\Dom == 1..3
        \\Init == f = [i \in Dom |-> 0] /\ x = 0
        \\Next == \E i \in Dom :
        \\  /\ f[i] < 2
        \\  /\ f' = [f EXCEPT ![i] = @ + 1]
        \\  /\ x' = FoldFunctionOnSet(+, 0, f, Dom) + FoldSet(+, 0, {k \in Dom : f[k] > 0})
        \\Inv == FoldFunctionOnSet(+, 0, f, Dom) <= 6 /\ x >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    const pmod = @import("parser.zig");
    _ = try pmod.parse_module(testing.allocator, &m.strings, &m.store, stub_fse);
    _ = try pmod.parse_module(testing.allocator, &m.strings, &m.store, stub_fn);
    const root = try pmod.parse_module(testing.allocator, &m.strings, &m.store, spec);
    try @import("cfg_parser.zig").parse(testing.allocator, &m.strings, cfg, &m.cfg);
    try m.start(root);
    try testing.expect(m.env.compiled.parallel_safe);
    var ref = try run_packed_check(&m, 1, true, false, false);
    defer ref.deinit(testing.allocator);
    var p1 = try run_packed_check(&m, 1, false, true, false);
    defer p1.deinit(testing.allocator);
    var p4 = try run_packed_check(&m, 4, false, true, false);
    defer p4.deinit(testing.allocator);
    try expect_results_exact(&ref, &p1);
    try expect_results_exact(&ref, &p4);
    try testing.expectEqual(types.CheckStatus.ok, p1.status);
    try testing.expect(p1.distinct > 20);
}

test "wave14: forall_set_grow packed, DirectSym moving nodes, and worker self-loop dedup" {
    // 1. Packed forall_set_grow catches violation on newly added element AND shrinking mono var.
    const spec_grow =
        \\---- MODULE Wave14Grow ----
        \\EXTENDS Integers
        \\VARIABLES vs, es
        \\Init == vs = {1, 2} /\ es = {<<1, 2>>}
        \\Next ==
        \\  \/ (es' = es \cup {<<2, 3>>} /\ vs' = vs)
        \\  \/ (vs' = vs \cup {3} /\ es' = es)
        \\Inv == \A e \in es : {e[1], e[2]} \subseteq vs
        \\====
    ;
    const cfg_grow = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var mg: Model = undefined;
    _ = try mg.init();
    defer mg.deinit();
    try parse_test_model(&mg, spec_grow, cfg_grow);
    var rg_ref = try run_packed_check(&mg, 1, true, false, false);
    defer rg_ref.deinit(testing.allocator);
    var rg_p4 = try run_packed_check(&mg, 4, false, true, false);
    defer rg_p4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, rg_ref.status);
    try testing.expectEqual(types.CheckStatus.invariant, rg_p4.status);

    // 2. DirectSym moving-node subset hashing matches serial oracle on mixed fixed/moving vars.
    const spec_sym =
        \\---- MODULE Wave14Sym ----
        \\EXTENDS Integers, TLC
        \\CONSTANTS A
        \\VARIABLES fixed, moving
        \\Sym == Permutations(A)
        \\Init == fixed = 0 /\ moving = [a \in A |-> 0]
        \\Next ==
        \\  \E a \in A :
        \\    /\ moving[a] < 2
        \\    /\ moving' = [moving EXCEPT ![a] = @ + 1]
        \\    /\ fixed' = (fixed + 1) % 3
        \\====
    ;
    const cfg_sym =
        "CONSTANTS A = {a1, a2, a3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var ms: Model = undefined;
    _ = try ms.init();
    defer ms.deinit();
    try parse_test_model(&ms, spec_sym, cfg_sym);
    var rs1 = try run_packed_check(&ms, 1, false, false, false);
    defer rs1.deinit(testing.allocator);
    var rs4 = try run_packed_check(&ms, 4, false, false, false);
    defer rs4.deinit(testing.allocator);
    try expect_results_exact(&rs1, &rs4);
    try testing.expectEqual(types.CheckStatus.ok, rs1.status);

    // 3. Record-mode worker self-loop + duplicate-edge dedup preserves exact generated & distinct.
    const spec_rec =
        \\---- MODULE Wave14SelfDedup ----
        \\EXTENDS Integers
        \\VARIABLES x
        \\Init == x = 0
        \\Next == \E i \in 1..4 :
        \\  \/ (x < 5 /\ x' = x + 1)
        \\  \/ UNCHANGED x
        \\====
    ;
    const cfg_rec = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var mr: Model = undefined;
    _ = try mr.init();
    defer mr.deinit();
    try parse_test_model(&mr, spec_rec, cfg_rec);
    var g1 = types.CsrGraph.init_empty();
    defer g1.deinit(testing.allocator);
    var rr1 = try run_general_bfs(
        testing.allocator,
        &mr.env,
        .{ .workers = 1, .check_deadlock = false },
        &g1,
    );
    defer rr1.deinit(testing.allocator);
    var g4 = types.CsrGraph.init_empty();
    defer g4.deinit(testing.allocator);
    var rr4 = try run_general_bfs(
        testing.allocator,
        &mr.env,
        .{ .workers = 4, .check_deadlock = false },
        &g4,
    );
    defer rr4.deinit(testing.allocator);
    try expect_results_exact(&rr1, &rr4);
    try testing.expectEqual(@as(u64, 6), rr4.distinct);
    try testing.expectEqual(@as(u64, 45), rr4.generated);
}

test "wave15: const record folding, bitset quant unrolling, and field-in-set mask parity" {
    const spec =
        \\---- MODULE Wave15BitsetUnroll ----
        \\EXTENDS Integers, FiniteSets
        \\VARIABLES msgs, dec
        \\Acc == {1, 2, 3}
        \\Bal == {0, 1}
        \\Maj == {S \in SUBSET Acc : Cardinality(S) = 2}
        \\Msg == [type : {"p1b", "p2a"}, acc : Acc, bal : Bal]
        \\Init == msgs = {[type |-> "p1b", acc |-> 1, bal |-> 0]} /\ dec = FALSE
        \\Send1b(a, b) ==
        \\  /\ msgs' = msgs \cup {[type |-> "p1b", acc |-> a, bal |-> b]}
        \\  /\ UNCHANGED dec
        \\Phase2a(b) ==
        \\  /\ ~\E m \in msgs : m.type = "p2a" /\ m.bal = b
        \\  /\ \E MS \in Maj :
        \\       /\ \A ac \in MS : [type |-> "p1b", acc |-> ac, bal |-> b] \in msgs
        \\       /\ \E m \in msgs : m.type = "p1b" /\ m.acc \in MS /\ m.bal = b
        \\  /\ msgs' = msgs \cup {[type |-> "p2a", acc |-> 1, bal |-> b]}
        \\  /\ dec' = TRUE
        \\Next == (\E a \in Acc, b \in Bal : Send1b(a, b)) \/ (\E b \in Bal : Phase2a(b))
        \\Inv == msgs \subseteq Msg /\ (dec => \E m \in msgs : m.type = "p2a")
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, spec, cfg);
    var ref = try run_packed_check(&m, 1, true, false, false);
    defer ref.deinit(testing.allocator);
    var p1 = try run_packed_check(&m, 1, false, true, false);
    defer p1.deinit(testing.allocator);
    var p4 = try run_packed_check(&m, 4, false, true, false);
    defer p4.deinit(testing.allocator);
    try expect_results_exact(&ref, &p1);
    try expect_results_exact(&ref, &p4);
    try testing.expectEqual(types.CheckStatus.ok, p1.status);
    try testing.expect(p1.distinct >= 30);
}

test "wave16: DirectSym fp_flat_unordered distinguishes singletons and small groups" {
    const spec =
        \\---- MODULE Wave16DirectSymSingleton ----
        \\EXTENDS Integers, TLC
        \\CONSTANT Nodes
        \\VARIABLES net, fcn
        \\Sym == IF Nodes /= {} THEN Permutations(Nodes) ELSE {}
        \\Init ==
        \\  /\ net = [n \in Nodes |-> {}]
        \\  /\ fcn = [n \in Nodes |-> [k \in {n} |-> [v |-> 0]]]
        \\Next ==
        \\  \E a \in Nodes, b \in Nodes, t \in 1..3 :
        \\    \/ /\ net' = [net EXCEPT ![a] = {[from |-> b, now |-> t]}]
        \\       /\ UNCHANGED fcn
        \\    \/ /\ fcn' = [fcn EXCEPT ![a] = [k \in {b} |-> [v |-> t]]]
        \\       /\ UNCHANGED net
        \\====
    ;
    const cfg =
        "CONSTANT Nodes = {n1, n2}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, spec, cfg);

    var r_ex = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
        .exact_keys = true,
    }, null);
    defer r_ex.deinit(testing.allocator);
    var r_fp1 = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
        .exact_keys = false,
    }, null);
    defer r_fp1.deinit(testing.allocator);
    var r_fp4 = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 4,
        .exact_keys = false,
    }, null);
    defer r_fp4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r_ex.status);
    try testing.expectEqual(r_ex.distinct, r_fp1.distinct);
    try testing.expectEqual(r_ex.distinct, r_fp4.distinct);
    try testing.expect(r_ex.distinct >= 40);
}

test "wave16: Assert and pure LAMBDA stay parallel-safe; failing Assert reports rc=14" {
    const ok_spec =
        \\---- MODULE Wave16ParAssertLambda ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLE s
        \\Init == s = <<1, 2, 3>>
        \\Next ==
        \\  /\ Assert(Len(s) >= 1, "non-empty")
        \\  /\ \E v \in 1..3 :
        \\       LET f == SelectSeq(Append(s, v), LAMBDA x : x <= 3) IN
        \\       Len(f) <= 4 /\ s' = f
        \\====
    ;
    var m_ok: Model = undefined;
    _ = try m_ok.init();
    defer m_ok.deinit();
    try parse_test_model(&m_ok, ok_spec, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    try testing.expect(m_ok.env.compiled.parallel_safe);
    var r1 = try run_general_bfs(
        testing.allocator,
        &m_ok.env,
        .{ .check_deadlock = false, .workers = 1 },
        null,
    );
    defer r1.deinit(testing.allocator);
    var r4 = try run_general_bfs(
        testing.allocator,
        &m_ok.env,
        .{ .check_deadlock = false, .workers = 4 },
        null,
    );
    defer r4.deinit(testing.allocator);
    try expect_results_exact(&r1, &r4);
    try testing.expectEqual(types.CheckStatus.ok, r4.status);

    const fail_spec =
        \\---- MODULE Wave16FailAssert ----
        \\EXTENDS Integers, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 3 /\ Assert(x < 2, "boom") /\ x' = x + 1
        \\====
    ;
    var m_fail: Model = undefined;
    _ = try m_fail.init();
    defer m_fail.deinit();
    try parse_test_model(&m_fail, fail_spec, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    try testing.expect(m_fail.env.compiled.parallel_safe);
    var rf4 = try run_general_bfs(
        testing.allocator,
        &m_fail.env,
        .{ .check_deadlock = false, .workers = 4 },
        null,
    );
    defer rf4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.assertion, rf4.status);
    try testing.expect(rf4.trace_text != null and rf4.trace_text.?.len > 0);

    const impure_spec =
        \\---- MODULE Wave16ImpureLambda ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLE s
        \\Init == s = <<1, 2>>
        \\Next == s' = SelectSeq(s, LAMBDA x : TLCSet(1, x) /\ x > 0)
        \\====
    ;
    var m_imp: Model = undefined;
    _ = try m_imp.init();
    defer m_imp.deinit();
    try parse_test_model(&m_imp, impure_spec, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    try testing.expect(!m_imp.env.compiled.parallel_safe);
}

test "wave17: Orbit-Delta DirectSym parity (S2xS3, exact_keys, atomic FP, sym+record)" {
    const spec =
        \\---- MODULE Wave17OrbitDeltaSym ----
        \\EXTENDS Integers, TLC
        \\CONSTANTS A, B
        \\VARIABLES f, s, r, x
        \\vars == <<f, s, r, x>>
        \\Sym == Permutations(A) \cup Permutations(B)
        \\Init ==
        \\  /\ f = [a \in A |-> [k |-> a, vals |-> {}]]
        \\  /\ s = {}
        \\  /\ r = [b \in B |-> 0]
        \\  /\ x = 0
        \\Next ==
        \\  \/ \E a \in A, b \in B :
        \\       /\ f' = [f EXCEPT ![a].vals = @ \cup {b}]
        \\       /\ s' = s \cup {<<a, b>>}
        \\       /\ r' = [r EXCEPT ![b] = (@ + 1) % 2]
        \\       /\ x' = (x + 1) % 3
        \\  \/ \E a \in A :
        \\       /\ f' = [f EXCEPT ![a].vals = {}]
        \\       /\ UNCHANGED <<s, r, x>>
        \\Spec == Init /\ [][Next]_vars
        \\AlwaysOk == [](x \in 0..2)
        \\====
    ;
    const cfg =
        \\CONSTANT A = {a1, a2}
        \\CONSTANT B = {b1, b2, b3}
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Sym
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, spec, cfg);

    var r_ex = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
        .exact_keys = true,
    }, null);
    defer r_ex.deinit(testing.allocator);
    var r_fp1 = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
        .exact_keys = false,
    }, null);
    defer r_fp1.deinit(testing.allocator);
    var r_fp4 = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 4,
        .exact_keys = false,
    }, null);
    defer r_fp4.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r_ex.status);
    try testing.expectEqual(r_ex.distinct, r_fp1.distinct);
    try testing.expectEqual(r_ex.distinct, r_fp4.distinct);
    try testing.expect(r_ex.distinct >= 20);

    // Also exercise record_graph=true under DirectSym (regression for Ex_BRAF w=8).
    var r_rec1 = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
        .record_graph = true,
    }, null);
    defer r_rec1.deinit(testing.allocator);
    var r_rec4 = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 4,
        .record_graph = true,
    }, null);
    defer r_rec4.deinit(testing.allocator);
    try testing.expectEqual(r_ex.distinct, r_rec1.distinct);
    try testing.expectEqual(r_ex.distinct, r_rec4.distinct);

    // Direct bit-for-bit parity check:
    // 1) canonical_fp_small_delta == canonical_fp_small on every successor
    // 2) canonical_fp_small is bit-for-bit invariant under every permutation in S2 x S3.
    var ck = try Checker.init(
        testing.allocator,
        &m.env,
        .{ .check_deadlock = false, .workers = 1 },
        false,
        false,
        null,
    );
    defer ck.deinit();
    try ck.load_symmetry();
    try testing.expectEqual(@as(u8, 12), ck.direct_sym.small_m);
    var inits: std.ArrayList(ValueId) = .empty;
    defer inits.deinit(testing.allocator);
    try m.env.eval_init(&inits);
    const nv = m.env.var_count();
    const cur = inits.items[0..nv];
    var succs: std.ArrayList(ValueId) = .empty;
    defer succs.deinit(testing.allocator);
    var acts: std.ArrayList(u32) = .empty;
    defer acts.deinit(testing.allocator);
    try m.env.eval_next(cur, &succs, &acts);
    try testing.expect(acts.items.len > 0);
    const b_perms = [6][3]u8{
        .{ 0, 1, 2 }, .{ 0, 2, 1 }, .{ 1, 0, 2 },
        .{ 1, 2, 0 }, .{ 2, 0, 1 }, .{ 2, 1, 0 },
    };
    var perm_buf: [8]ValueId = undefined;
    var fwd: [max_sym_elems]u8 = @splat(0);
    for (0..acts.items.len) |i| {
        const nxt = succs.items[i * nv ..][0..nv];
        const fp_delta = (try ck.direct_sym.canonical_fp_small_delta(&ck, 0, cur, nxt)).?;
        const fp_full = (try ck.direct_sym.canonical_fp_small(&ck, nxt)).?;
        try testing.expectEqual(fp_full, fp_delta);
        for (0..2) |sw| {
            for (b_perms) |bp| {
                fwd[0] = @intCast(sw);
                fwd[1] = @intCast(1 - sw);
                fwd[2] = bp[0];
                fwd[3] = bp[1];
                fwd[4] = bp[2];
                for (0..nv) |v_idx| {
                    perm_buf[v_idx] = try ck.direct_sym.permute_fwd(&ck, nxt[v_idx], &fwd);
                }
                const fp_perm = (try ck.direct_sym.canonical_fp_small(&ck, perm_buf[0..nv])).?;
                try testing.expectEqual(fp_full, fp_perm);
            }
        }
    }
}

test "wave19: FlatSlotSym SIMD parent delta parity and parallel batch prefetch" {
    const tla =
        \\---- MODULE Wave19SymFlat ----
        \\EXTENDS Integers, TLC
        \\CONSTANT N
        \\VARIABLES pc, box, active
        \\Init ==
        \\  /\ pc = [n \in N |-> 0]
        \\  /\ box = [n \in N |-> n]
        \\  /\ active = {}
        \\Step(n) ==
        \\  /\ pc[n] < 2
        \\  /\ pc' = [pc EXCEPT ![n] = @ + 1]
        \\  /\ \E m \in N : box' = [box EXCEPT ![n] = m]
        \\  /\ active' = IF pc[n] = 0 THEN active \cup {n} ELSE active \ {n}
        \\Next == \E n \in N : Step(n)
        \\Sym == Permutations(N)
        \\====
    ;
    const cfg = "CONSTANT N = {n1, n2, n3}\nSYMMETRY Sym\nINIT Init\nNEXT Next\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, tla, cfg);
    var r_exact = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
        .exact_keys = true,
    }, null);
    defer r_exact.deinit(testing.allocator);
    var r_1w = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
    }, null);
    defer r_1w.deinit(testing.allocator);
    var r_4w = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 4,
    }, null);
    defer r_4w.deinit(testing.allocator);
    var r_rec4 = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 4,
        .record_graph = true,
    }, null);
    defer r_rec4.deinit(testing.allocator);
    try testing.expect(r_exact.distinct > 50);
    try testing.expectEqual(r_exact.distinct, r_1w.distinct);
    try testing.expectEqual(r_exact.distinct, r_4w.distinct);
    try testing.expectEqual(r_exact.distinct, r_rec4.distinct);
}

test "wave21 r3 unpacked parallel shared_curr jit" {
    const tla =
        \\---- MODULE W21R3Unpacked ----
        \\EXTENDS Integers, Sequences, FiniteSets
        \\VARIABLES nodes, active, dyn
        \\Init ==
        \\  /\ nodes = [i \in {1, 2, 3} |-> [term |-> 0, log |-> <<1>>]]
        \\  /\ active = {}
        \\  /\ dyn = [k |-> 0]
        \\Next ==
        \\  \E i \in {1, 2, 3} :
        \\    \/ /\ Len(nodes[i].log) < 3
        \\       /\ nodes' = [nodes EXCEPT ![i].term = nodes[i].term + 1,
        \\                                 ![i].log = Append(nodes[i].log, Head(nodes[i].log) + 1)]
        \\       /\ active' = active \cup {i}
        \\       /\ dyn' = IF i = 1 THEN [k |-> nodes[i].term]
        \\                        ELSE [a |-> i, b |-> Len(nodes[i].log)]
        \\    \/ /\ i \in active
        \\       /\ nodes' = nodes
        \\       /\ active' = active \ {i}
        \\       /\ dyn' = [k |-> Cardinality(active)]
        \\Inv == \A i \in {1, 2, 3} :
        \\  /\ nodes[i].term <= 4
        \\  /\ Len(nodes[i].log) <= 3
        \\  /\ Head(nodes[i].log) = 1
        \\  /\ Cardinality(active) <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, tla, cfg);
    var r1 = try run_general_bfs(testing.allocator, &m1.env, .{
        .check_deadlock = false,
        .workers = 1,
        .exact_keys = true,
    }, null);
    defer r1.deinit(testing.allocator);

    var m4: Model = undefined;
    _ = try m4.init();
    defer m4.deinit();
    try parse_test_model(&m4, tla, cfg);
    try m4.env.compiled.ensure_jit(testing.allocator, &m4.env.pool);
    var r4 = try run_general_bfs(testing.allocator, &m4.env, .{
        .check_deadlock = false,
        .workers = 4,
    }, null);
    defer r4.deinit(testing.allocator);
    try testing.expect(r1.distinct > 50);
    try testing.expectEqual(r1.distinct, r4.distinct);
    try testing.expectEqual(r1.generated, r4.generated);
}

test "wave22: higher-order action op_def/op_lambda purity does not panic" {
    const tla =
        \\---- MODULE W22HoPurity ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES q, n
        \\MapSeq(s, Op(_)) == [i \in DOMAIN s |-> Op(s[i])]
        \\Inc(x) == x + 1
        \\NextInc(x) == x + n'
        \\Doubled == MapSeq(q, LAMBDA x : 2 * x)
        \\Bumped == MapSeq(q, Inc)
        \\Shifted == MapSeq(q, LAMBDA x : x + n')
        \\Pushed == MapSeq(q, NextInc)
        \\Init == q = <<1, 2>> /\ n = 0
        \\Next == /\ n < 3
        \\        /\ n' = n + 1
        \\        /\ q' = IF Len(Shifted) = Len(Pushed) /\ Shifted = Pushed
        \\                THEN Append(Doubled, n + 1)
        \\                ELSE q
        \\Inv == \A i \in DOMAIN q : Doubled[i] = 2 * q[i] /\ Bumped[i] = q[i] + 1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, tla, cfg);
    var r = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
    }, null);
    defer r.deinit(testing.allocator);
    try testing.expect(r.status == .ok);
    try testing.expectEqual(@as(u64, 4), r.distinct);
    try testing.expectEqual(@as(u64, 4), r.generated);
}

test "wave22: DyadicRationals Reduce(0, 0) fails cleanly without gcd panic" {
    const tla =
        \\---- MODULE W22DyrReduceZero ----
        \\EXTENDS DyadicRationals, Integers
        \\VARIABLE x
        \\Init == x = 2
        \\Next == x > 0 /\ x' = x - 1
        \\Inv == x > 0 \/ Half([num |-> 0, den |-> x]) = Zero
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, tla, cfg);
    var r = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
    }, null);
    defer r.deinit(testing.allocator);
    try testing.expect(r.status == .runtime_error);
    try testing.expectEqual(@as(u64, 3), r.distinct);
}

test "wave22: nested parameterized INSTANCE ENABLED guards scratch env cells" {
    const tla =
        \\---- MODULE W22InstNested ----
        \\EXTENDS Naturals
        \\---- MODULE Level2 ----
        \\EXTENDS Naturals
        \\CONSTANT c2
        \\VARIABLE v2
        \\Step2 == v2' = v2 + c2
        \\CanStep2 == ENABLED Step2
        \\====
        \\---- MODULE Level1 ----
        \\EXTENDS Naturals
        \\CONSTANT c1
        \\VARIABLE v1
        \\J(p2) == INSTANCE Level2 WITH c2 <- c1 * 10 + p2, v2 <- v1 + 1
        \\====
        \\VARIABLE x
        \\I(p1) == INSTANCE Level1 WITH c1 <- p1, v1 <- x
        \\Init == x = 0
        \\Next == x < 3 /\ x' = x + 1
        \\Inv == I(1)!J(2)!CanStep2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, tla, cfg);
    var r = try run_general_bfs(testing.allocator, &m.env, .{
        .check_deadlock = false,
        .workers = 1,
    }, null);
    defer r.deinit(testing.allocator);
    try testing.expect(r.status == .ok);
    try testing.expectEqual(@as(u64, 4), r.distinct);
}

test "wave22: trace replay matches compiled streaming SUBSET successor order" {
    const tla =
        \\---- MODULE W22SubsetReplay ----
        \\EXTENDS FiniteSets
        \\VARIABLES east, west, boat
        \\People == {"m1", "m2", "c1", "c2"}
        \\Init == east = People /\ west = {} /\ boat = "E"
        \\Next ==
        \\  IF boat = "E"
        \\  THEN \E g \in SUBSET east :
        \\         /\ Cardinality(g) \in {1, 2}
        \\         /\ east' = east \ g
        \\         /\ west' = west \cup g
        \\         /\ boat' = "W"
        \\  ELSE \E g \in SUBSET west :
        \\         /\ Cardinality(g) \in {1, 2}
        \\         /\ west' = west \ g
        \\         /\ east' = east \cup g
        \\         /\ boat' = "E"
        \\Inv == west /= People
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, tla, cfg);
    var r1 = try run_general_bfs(testing.allocator, &m1.env, .{
        .check_deadlock = false,
        .workers = 1,
    }, null);
    defer r1.deinit(testing.allocator);
    try testing.expect(r1.status == .invariant);
    try testing.expect(r1.trace_text != null);
    try testing.expect(r1.trace_text.?.len > 0);

    var m4: Model = undefined;
    _ = try m4.init();
    defer m4.deinit();
    try parse_test_model(&m4, tla, cfg);
    var r4 = try run_general_bfs(testing.allocator, &m4.env, .{
        .check_deadlock = false,
        .workers = 4,
    }, null);
    defer r4.deinit(testing.allocator);
    try testing.expect(r4.status == .invariant);
    try testing.expect(r4.trace_text != null);
    try testing.expectEqual(r1.depth, r4.depth);
}

test "wave22: parallel packed record commit matches 1w exact states, edges, and strip_uncommitted" {
    const gpa = testing.allocator;
    // 1. FpSet128.strip_uncommitted preserves saved IDs when save_ids == true.
    var fps = try FpSet128.init_mode(gpa, 64, true);
    defer fps.deinit(gpa);
    const fp1: value.Fp128 = .{ .lo = 0x101, .hi = 0x202 };
    const fp2: value.Fp128 = .{ .lo = 0x303, .hi = 0x404 };
    try testing.expect(try fps.put(gpa, fp1, 7) == null);
    try fps.prepare_atomic(gpa, 8);
    var local_ins: u32 = 0;
    try testing.expectEqual(
        AtomicInsertResult{ .old_level = 7 },
        fps.atomic_insert_level(fp1, 1, &local_ins),
    );
    try testing.expect(fps.atomic_insert_level(fp2, 1, &local_ins) == .inserted);
    try fps.strip_uncommitted(gpa);
    try testing.expectEqual(@as(?u32, 7), fps.get(fp1));
    try testing.expectEqual(@as(?u32, null), fps.get(fp2));

    // 2. Parallel packed record BFS (> 256 succs/level) matches 1w exact state & edge counts.
    const tla =
        \\---- MODULE W22ParRecord ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x \in 0..19 /\ y = 0
        \\Next ==
        \\  \/ /\ x < 19 /\ x' = x + 1 /\ y' = (y + 1) % 25
        \\  \/ /\ x > 0 /\ x' = x - 1 /\ y' = y
        \\  \/ /\ y < 24 /\ x' = x /\ y' = y + 1
        \\Inv == x \in 0..19 /\ y \in 0..24
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, tla, cfg);
    var c1 = try Checker.init(
        gpa,
        &m1.env,
        .{ .check_deadlock = false, .workers = 1 },
        true,
        true,
        null,
    );
    defer c1.deinit();
    c1.allow_packed_record = true;
    const f1 = try c1.run();
    try testing.expect(f1.status == .ok);
    try testing.expect(c1.packed_active);

    var m4: Model = undefined;
    _ = try m4.init();
    defer m4.deinit();
    try parse_test_model(&m4, tla, cfg);
    var c4 = try Checker.init(
        gpa,
        &m4.env,
        .{ .check_deadlock = false, .workers = 4 },
        true,
        true,
        null,
    );
    defer c4.deinit();
    c4.allow_packed_record = true;
    c4.parallel_min_frontier = 16;
    const f4 = try c4.run();
    try testing.expect(f4.status == .ok);
    try testing.expect(c4.packed_active);
    try testing.expectEqual(c1.count(), c4.count());
    try testing.expectEqual(c1.generated, c4.generated);
    try testing.expectEqual(c1.edge_to.items.len, c4.edge_to.items.len);
    try testing.expectEqualSlices(u32, c1.edge_deg.items, c4.edge_deg.items);
}

test "wave22: PackedCode remaps SortSeq and SelectSeq jump targets" {
    const tla =
        \\---- MODULE W22PackedHoSeq ----
        \\EXTENDS Integers, Sequences, TLC
        \\VARIABLES x, inbox
        \\Init == x = 0 /\ inbox = [i \in {0, 1} |-> <<1, 2>>]
        \\Next == x < 2 /\ x' = x + 1 /\ inbox' = inbox
        \\Inv ==
        \\  /\ x \in Any
        \\  /\ SortSeq(<<x, 1>>, <) \in {<<0, 1>>, <<1, 1>>, <<1, 2>>}
        \\  /\ Len(SelectSeq(inbox[0], LAMBDA v : v > 1)) = 1
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, tla, cfg);
    var c = try Checker.init(
        testing.allocator,
        &m.env,
        .{ .check_deadlock = false, .workers = 2 },
        false,
        false,
        null,
    );
    defer c.deinit();
    const f = try c.run();
    try testing.expect(f.status == .ok);
    try testing.expect(c.packed_active);
    try testing.expectEqual(@as(u32, 3), c.count());
}

fn expect_setup_parse_failed(tla: []const u8, cfg_src: []const u8) !void {
    assert(tla.len > 0);
    assert(cfg_src.len > 0);
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    var cfg: ast.CfgSpec = undefined;
    ast.CfgSpec.init_in_place(&cfg);
    defer cfg.deinit(gpa);
    const root = try @import("parser.zig").parse_module(gpa, &strings, &store, tla);
    try @import("cfg_parser.zig").parse(gpa, &strings, cfg_src, &cfg);
    var env: eval.ModelEnv = undefined;
    const res = eval.ModelEnv.init_in_place(&env, gpa, &strings, &store, root, &cfg);
    if (res) |_| {
        env.deinit();
        return error.TestUnexpectedResult;
    } else |err| {
        try testing.expectEqual(error.ParseFailed, err);
    }
}

test "wave30: x86_64 JIT batch resets st_inited between Tier A load_var and Tier B loop" {
    const tla =
        \\---- MODULE W30BatchStInited ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES node, pending
        \\Init ==
        \\    /\ node = [r \in {1, 2} |-> [flag |-> (r = 2), val |-> 0, sub |-> <<0>>]]
        \\    /\ pending = <<1, 2>>
        \\Act(self) ==
        \\    /\ node[self].sub[1] = 0
        \\    /\ node[self].val = 0
        \\    /\ node[self].flag
        \\    /\ Len(SelectSeq(pending, LAMBDA c : c > 0)) > 0
        \\    /\ node' = [node EXCEPT ![self].val = self]
        \\    /\ pending' = pending
        \\Next == \E self \in {1, 2} : Act(self)
        \\TypeOK == \A r \in {1, 2} : node[r].val \in {0, r}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, tla, cfg);
    var c = try Checker.init(
        testing.allocator,
        &m.env,
        .{ .check_deadlock = false, .workers = 1 },
        false,
        false,
        null,
    );
    defer c.deinit();
    c.vm.interp_steps = 300_000;
    const f = try c.run();
    try testing.expect(f.status == .ok);
    try testing.expect(c.packed_active);
    try testing.expect(c.packed_code.jit_tried);
    try testing.expectEqual(@as(u32, 2), c.count());
}

test "wave30: bound variable or param before VARIABLE decl is allowed, after is rejected" {
    const ok_tla =
        \\---- MODULE W30DeclOrderOk ----
        \\EXTENDS Integers, Sequences
        \\SeqToSet(seq) == {seq[i] : i \in 1..Len(seq)}
        \\Inc(i) == i + 1
        \\VARIABLES i, s
        \\Init == i = 1 /\ s = SeqToSet(<<10, 20>>)
        \\Next == i < 2 /\ i' = Inc(i) /\ s' = s
        \\Inv == s = {10, 20} /\ i \in {1, 2}
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\nCHECK_DEADLOCK FALSE\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, ok_tla, cfg);
    var c = try Checker.init(
        testing.allocator,
        &m.env,
        .{ .check_deadlock = false, .workers = 1 },
        false,
        false,
        null,
    );
    defer c.deinit();
    const f = try c.run();
    try testing.expect(f.status == .ok);
    try testing.expectEqual(@as(u32, 2), c.count());

    const bad_bound =
        \\---- MODULE W30DeclOrderBadBound ----
        \\VARIABLES i
        \\Init == i = 1 /\ (\E i \in {1, 2} : i = 1)
        \\Next == i' = i
        \\====
    ;
    try expect_setup_parse_failed(bad_bound, "INIT Init\nNEXT Next\n");

    const bad_param =
        \\---- MODULE W30DeclOrderBadParam ----
        \\VARIABLES i
        \\Op(i) == i
        \\Init == i = Op(1)
        \\Next == i' = i
        \\====
    ;
    try expect_setup_parse_failed(bad_param, "INIT Init\nNEXT Next\n");
}

test "wave30: eval_const_node with RECURSIVE op preserves active eval frames and vstack" {
    const tla =
        \\---- MODULE W30ConstRecAssume ----
        \\EXTENDS Integers, FiniteSets
        \\RECURSIVE Sum(_, _)
        \\Sum(f, S) ==
        \\    IF S = {} THEN 0
        \\    ELSE LET x == CHOOSE y \in S : TRUE IN f[x] + Sum(f, S \ {x})
        \\Break == {B \in [1..3 -> 1..4] :
        \\    Sum(B, 1..3) = 4 /\ \A a \in 1..3 : \A b \in (a + 1)..3 : B[a] =< B[b]}
        \\ASSUME <<"tag", Cardinality(Break)>> = <<"tag", 1>>
        \\====
    ;
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, tla, "");
    const fail = try m.env.check_assumptions();
    try testing.expect(fail == null);
}

test "FastFpSet128 tracks (0, 0) via has_zero without aliasing (1, 0) across growth" {
    var set = try FastFpSet128.init(testing.allocator, 16);
    defer set.deinit(testing.allocator);

    const zero = value.Fp128.zero;
    const one: value.Fp128 = .{ .lo = 1, .hi = 0 };
    try testing.expect(!set.contains(zero));
    try testing.expect(!set.contains(one));
    try testing.expectEqual(@as(u32, 0), set.count());

    try testing.expect(try set.insert(testing.allocator, zero));
    try testing.expect(set.contains(zero));
    try testing.expect(!set.contains(one));
    try testing.expectEqual(@as(u32, 1), set.count());

    try testing.expect(try set.insert(testing.allocator, one));
    try testing.expect(set.contains(zero));
    try testing.expect(set.contains(one));
    try testing.expectEqual(@as(u32, 2), set.count());

    try testing.expect(!(try set.insert(testing.allocator, zero)));
    try testing.expect(!(try set.insert(testing.allocator, one)));
    try testing.expect(try set.put(testing.allocator, zero));
    try testing.expect(try set.put(testing.allocator, one));
    try testing.expectEqual(@as(u32, 2), set.count());

    var i: u64 = 2;
    while (i < 96) : (i += 1) {
        const k: value.Fp128 = .{ .lo = i, .hi = i * 17 };
        try testing.expect(try set.insert(testing.allocator, k));
    }
    try testing.expectEqual(@as(u32, 96), set.count());
    try testing.expect(set.contains(zero));
    try testing.expect(set.contains(one));
    try testing.expect(!(try set.insert(testing.allocator, zero)));
    try testing.expect(!(try set.insert(testing.allocator, one)));

    try set.ensureTotalCapacity(testing.allocator, 256);
    try testing.expect(set.contains(zero));
    try testing.expect(set.contains(one));
    try testing.expectEqual(@as(u32, 96), set.count());

    set.clear();
    try testing.expectEqual(@as(u32, 0), set.count());
    try testing.expect(!set.contains(zero));
    try testing.expect(!set.contains(one));
    try testing.expect(try set.insert(testing.allocator, zero));
    try testing.expect(try set.insert(testing.allocator, one));
    try testing.expectEqual(@as(u32, 2), set.count());
}

test "checkpoint rejects liveness/graph runs with config_error" {
    if (comptime disk_store.is_wasm) return;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const ckpt_dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "ckpt" });
    defer gpa.free(ckpt_dir);
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const live_spec =
        \\---- MODULE LiveCkpt ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Prop == <>(x = 2)
        \\====
    ;
    var lm: Model = undefined;
    _ = try lm.init();
    defer lm.deinit();
    try parse_test_model(&lm, live_spec, "INIT Init\nNEXT Next\nPROPERTY Prop\n");
    lm.env.ctx.io = io;

    var rec_res = try lm.check(.{ .recover_dir = ckpt_dir });
    defer rec_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, rec_res.status);
    try testing.expect(rec_res.message != null);

    var save_res = try lm.check(.{ .checkpoint_dir = ckpt_dir, .checkpoint_levels = 1 });
    defer save_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, save_res.status);
    try testing.expect(save_res.message != null);

    // Passing only checkpoint_dir (-metadir without checkpoint_mins/levels) stays allowed.
    var metadir_res = try lm.check(.{ .checkpoint_dir = ckpt_dir, .check_deadlock = false });
    defer metadir_res.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, metadir_res.status);

    var sm: Model = undefined;
    _ = try sm.init();
    defer sm.deinit();
    const safe_spec =
        \\---- MODULE GraphCkpt ----
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1
        \\====
    ;
    try parse_test_model(&sm, safe_spec, "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n");
    sm.env.ctx.io = io;

    var grec = try sm.check(.{ .record_graph = true, .recover_dir = ckpt_dir });
    defer grec.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.config_error, grec.status);
}

test "checkpoint signature enforces continue_on_error, options, and valid header counts" {
    if (comptime disk_store.is_wasm) return;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const ckpt_dir = try std.fs.path.join(gpa, &.{ ".zig-cache", "tmp", &tmp.sub_path, "ckpt" });
    defer gpa.free(ckpt_dir);
    var threaded = std.Io.Threaded.init(gpa, .{});
    defer threaded.deinit();
    const io = threaded.io();

    const spec =
        \\---- MODULE CkptContinue ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x < 2 /\ x' = x + 1
        \\Inv == x <= 2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, spec, cfg);
    m.env.ctx.io = io;

    // A deadlock exists on x = 2 when not running with -continue.
    var no_cont = try m.check(.{});
    defer no_cont.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.deadlock, no_cont.status);

    // Save completed checkpoint with -continue (which disables deadlock checking).
    var cont_save = try run_ckpt_id_checker(&m, .{
        .checkpoint_dir = ckpt_dir,
        .checkpoint_levels = 1,
        .continue_on_error = true,
    });
    defer cont_save.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, cont_save.status);

    // Recovering that checkpoint without -continue must reject the incompatible signature.
    var bad_cont = try run_ckpt_id_checker(&m, .{ .recover_dir = ckpt_dir });
    defer bad_cont.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_cont.status);
    try testing.expect(std.mem.indexOf(u8, bad_cont.message.?, "SignatureMismatch") != null);

    // Mismatched fp_index or simulation seed/aril must also be rejected.
    var bad_fp = try run_ckpt_id_checker(&m, .{
        .recover_dir = ckpt_dir,
        .continue_on_error = true,
        .fp_index = 1,
    });
    defer bad_fp.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_fp.status);
    try testing.expect(std.mem.indexOf(u8, bad_fp.message.?, "SignatureMismatch") != null);

    var bad_seed = try run_ckpt_id_checker(&m, .{
        .recover_dir = ckpt_dir,
        .continue_on_error = true,
        .sim_seed_set = true,
        .sim_seed = 42,
        .sim_aril = 7,
    });
    defer bad_seed.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_seed.status);
    try testing.expect(std.mem.indexOf(u8, bad_seed.message.?, "SignatureMismatch") != null);

    // Matching options succeed, whereas corrupt header counts (head > total) fail cleanly.
    var good = try run_ckpt_id_checker(&m, .{
        .recover_dir = ckpt_dir,
        .continue_on_error = true,
    });
    defer good.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, good.status);

    const payload = try disk_store.read_verified_file(
        gpa,
        io,
        ckpt_dir,
        "checkpoint.tgrd",
        .checkpoint,
    );
    defer gpa.free(payload);
    const total = std.mem.readInt(u32, payload[49..53], .little);
    std.mem.writeInt(u32, payload[45..49], total + 1, .little);
    try disk_store.write_atomic_file(gpa, io, ckpt_dir, "checkpoint.tgrd", .checkpoint, payload);

    var bad_hdr = try run_ckpt_id_checker(&m, .{
        .recover_dir = ckpt_dir,
        .continue_on_error = true,
    });
    defer bad_hdr.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, bad_hdr.status);
    try testing.expect(std.mem.indexOf(u8, bad_hdr.message.?, "CorruptData") != null);
}

test {
    _ = packed_row;
}

test "general_bfs: mix128 Feistel step has no 2-bit alternating kernel" {
    const pats = [_]u64{
        0x0000_0000_0000_0000,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0xFFFF_FFFF_FFFF_FFFF,
    };
    var outs: [4]value.Fp128 = undefined;
    for (pats, 0..) |pat, i| {
        outs[i] = mix128(.{ .lo = pat, .hi = pat });
    }
    for (0..4) |i| {
        for (i + 1..4) |j| {
            try testing.expect(!outs[i].eql(outs[j]));
        }
    }
}

test "DirectSym: flat_term and flat_premix are bijective with no 2-bit kernel collision" {
    const basis: value.Fp128 = .{ .lo = 0x9e3779b97f4a7c15, .hi = 0xbf58476d1ce4e5b9 };
    const kernel_pats = [_]value.Fp128{
        .{ .lo = 0x0000_0000_0000_0000, .hi = 0x0000_0000_0000_0000 },
        .{ .lo = 0x5555_5555_5555_5555, .hi = 0xAAAA_AAAA_AAAA_AAAA },
        .{ .lo = 0xAAAA_AAAA_AAAA_AAAA, .hi = 0x5555_5555_5555_5555 },
        .{ .lo = 0xFFFF_FFFF_FFFF_FFFF, .hi = 0xFFFF_FFFF_FFFF_FFFF },
        .{ .lo = 0x5555_5555_5555_5555, .hi = 0x5555_5555_5555_5555 },
        .{ .lo = 0xAAAA_AAAA_AAAA_AAAA, .hi = 0xAAAA_AAAA_AAAA_AAAA },
    };
    var premixed: [kernel_pats.len]value.Fp128 = undefined;
    var terms: [kernel_pats.len]value.Fp128 = undefined;
    for (kernel_pats, 0..) |fp, i| {
        premixed[i] = DirectSym.flat_premix(fp);
        terms[i] = DirectSym.flat_term(basis, fp);
    }
    for (0..kernel_pats.len) |i| {
        for (i + 1..kernel_pats.len) |j| {
            try testing.expect(!premixed[i].eql(premixed[j]));
            try testing.expect(!terms[i].eql(terms[j]));
        }
    }
    // Verify exact 2-round Feistel invertibility on 1024 pseudo-random 128-bit inputs.
    var prng = std.Random.DefaultPrng.init(0xF1A7_7E21);
    const rnd = prng.random();
    for (0..1024) |_| {
        const fp: value.Fp128 = .{ .lo = rnd.int(u64), .hi = rnd.int(u64) };
        const pm = DirectSym.flat_premix(fp);
        const inv_hi = pm.hi ^ std.math.rotl(u64, pm.lo, DirectSym.flat_rot_b);
        const inv_lo = pm.lo ^ std.math.rotl(u64, inv_hi, DirectSym.flat_rot_a);
        try testing.expectEqual(fp.lo, inv_lo);
        try testing.expectEqual(fp.hi, inv_hi);
    }
    // Verify SIMD hi-min + exact 128-bit lo tie-break across all group sizes including tails.
    const sizes = [_]usize{ 2, 3, 4, 6, 12, 24, 36, 48 };
    const add_fp: value.Fp128 = .{ .lo = 0x1357_9bdf_2468_ace0, .hi = 0xfedc_ba98_7654_3210 };
    for (sizes) |m| {
        var acc: DirectSym.FlatAcc = .{ .lo = @splat(0), .hi = @splat(0) };
        const tie_hi: u64 = 0x0000_0000_0000_0042 -% add_fp.hi;
        for (0..m) |p| {
            acc.lo[p] = if (p == 0) 0xffff_ffff_ffff_ffff else rnd.int(u64);
            const carry: u64 = @intFromBool((acc.lo[p] +% add_fp.lo) < acc.lo[p]);
            acc.hi[p] = if (p == 0 or p == m - 1 or (p & 3) == 2)
                tie_hi -% carry
            else
                rnd.int(u64);
        }
        var best = fp128_add(.{ .lo = acc.lo[0], .hi = acc.hi[0] }, add_fp);
        for (1..m) |p| {
            const cand = fp128_add(.{ .lo = acc.lo[p], .hi = acc.hi[p] }, add_fp);
            if (cand.hi < best.hi or (cand.hi == best.hi and cand.lo < best.lo)) best = cand;
        }
        const got = DirectSym.min_orbit_acc_flat_add(&acc, m, add_fp);
        try testing.expect(got.eql(mix128(best)));
    }
}

test "DirectSym: cached and factored packed orbit delta matches brute-force canon" {
    const gpa = testing.allocator;
    const src =
        \\---- MODULE DirectSymFlatDelta ----
        \\EXTENDS TLC, Integers, FiniteSets
        \\CONSTANTS P, Q, NoneQ
        \\VARIABLES step, own, msgs
        \\Perm == Permutations(P) \cup Permutations(Q)
        \\Init == step = 0 /\ own = [p \in P |-> NoneQ] /\ msgs = {}
        \\Assign ==
        \\  \E p \in P, q \in Q :
        \\    /\ step < 3
        \\    /\ own[p] = NoneQ
        \\    /\ step' = step + 1
        \\    /\ own' = [own EXCEPT ![p] = q]
        \\    /\ msgs' = msgs \cup {[p |-> p, q |-> q]}
        \\Tick ==
        \\  /\ step < 3
        \\  /\ step' = step + 1
        \\  /\ UNCHANGED <<own, msgs>>
        \\Next == Assign \/ Tick
        \\====
    ;
    const cfg =
        \\CONSTANTS
        \\  P = {p1, p2, p3}
        \\  Q = {q1, q2, q3}
        \\  NoneQ = noneq
        \\INIT Init
        \\NEXT Next
        \\SYMMETRY Perm
        \\CHECK_DEADLOCK FALSE
        \\
    ;
    var m_ref: Model = undefined;
    _ = try m_ref.init();
    defer m_ref.deinit();
    try parse_test_model(&m_ref, src, cfg);
    var res_exact = try m_ref.check(.{ .check_deadlock = false, .exact_keys = true });
    defer res_exact.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, res_exact.status);
    try testing.expect(res_exact.distinct > 5);

    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, src, cfg);
    const opts1: types.CheckOptions = .{ .check_deadlock = false, .workers = 1 };
    const opts4: types.CheckOptions = .{ .check_deadlock = false, .workers = 4 };
    var c1 = try Checker.init(gpa, &m1.env, opts1, false, false, null);
    defer c1.deinit();
    const f1 = try c1.run();
    try testing.expectEqual(types.CheckStatus.ok, f1.status);
    try testing.expect(c1.packed_active and c1.packed_sym.flat_active);
    try testing.expectEqual(@as(u32, 36), c1.direct_sym.small_m);
    try testing.expectEqual(res_exact.distinct, @as(u64, c1.count()));

    // Verify delta canonicalization matches full recomputation on cache miss, hit, fixed-only,
    // and adjacent-parent stepping using live depth-1 packed rows.
    {
        var md: Model = undefined;
        _ = try md.init();
        defer md.deinit();
        try parse_test_model(&md, src, cfg);
        var cd = try Checker.init(
            gpa,
            &md.env,
            .{ .check_deadlock = false, .workers = 1, .dfid_depth = 2 },
            false,
            false,
            null,
        );
        defer cd.deinit();
        const fd = try cd.run();
        try testing.expectEqual(types.CheckStatus.ok, fd.status);
        try testing.expect(cd.packed_active and cd.packed_sym.flat_active);
        const stride: usize = cd.packed_schema.total_slots;
        const curr = cd.frontier.?.curr_packed.items;
        try testing.expect(curr.len >= 2 * stride);
        const row_a = curr[0..stride];
        const row_b = curr[stride..][0..stride];
        const full_b = try cd.direct_sym.packed_orbit_full_fp(
            gpa,
            &cd.packed_schema,
            &cd.packed_sym,
            row_b,
        );
        const full_a = try cd.direct_sym.packed_orbit_full_fp(
            gpa,
            &cd.packed_schema,
            &cd.packed_sym,
            row_a,
        );
        cd.direct_sym.orbit_parent_sid = no_parent;
        const d_miss = try cd.direct_sym.packed_orbit_delta_fp(
            gpa,
            &cd.packed_schema,
            &cd.packed_sym,
            null,
            0,
            row_a,
            row_b,
        );
        const d_hit = try cd.direct_sym.packed_orbit_delta_fp(
            gpa,
            &cd.packed_schema,
            &cd.packed_sym,
            null,
            0,
            row_a,
            row_b,
        );
        // Adjacent-parent stepping (sid 0 -> sid 1) and reverse delta back to row_a.
        const d_step = try cd.direct_sym.packed_orbit_delta_fp(
            gpa,
            &cd.packed_schema,
            &cd.packed_sym,
            null,
            1,
            row_b,
            row_a,
        );
        try testing.expect(d_miss.fp.eql(full_b));
        try testing.expect(d_hit.fp.eql(full_b));
        try testing.expect(d_step.fp.eql(full_a));
    }

    var m4: Model = undefined;
    _ = try m4.init();
    defer m4.deinit();
    try parse_test_model(&m4, src, cfg);
    var c4 = try Checker.init(gpa, &m4.env, opts4, false, false, null);
    defer c4.deinit();
    c4.parallel_min_frontier = 4;
    const f4 = try c4.run();
    try testing.expectEqual(types.CheckStatus.ok, f4.status);
    try testing.expect(c4.packed_active and c4.packed_sym.flat_active);
    try testing.expectEqual(res_exact.distinct, @as(u64, c4.count()));
    try testing.expectEqual(c1.generated, c4.generated);
}

test "GeneralWorkerPool: lazy thread spawn and work-aware parallel frontier threshold" {
    if (comptime disk_store.is_wasm) return;
    const gpa = testing.allocator;
    const src =
        \\---- MODULE LazyPoolThresh ----
        \\EXTENDS Integers
        \\VARIABLES a, b, c
        \\Init == a = 0 /\ b = 0 /\ c = 0
        \\Next ==
        \\  \/ (a < 5 /\ a' = a + 1 /\ UNCHANGED <<b, c>>)
        \\  \/ (b < 5 /\ b' = b + 1 /\ UNCHANGED <<a, c>>)
        \\  \/ (c < 5 /\ c' = c + 1 /\ UNCHANGED <<a, b>>)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";

    const opts1: types.CheckOptions = .{ .check_deadlock = false, .workers = 1 };
    const opts4: types.CheckOptions = .{ .check_deadlock = false, .workers = 4 };

    // 1. GeneralWorkerPool.create does not eagerly spawn OS threads; ensure_threads spawns once.
    {
        var m: Model = undefined;
        _ = try m.init();
        defer m.deinit();
        try parse_test_model(&m, src, cfg);
        var ck = try Checker.init(gpa, &m.env, opts4, false, false, null);
        defer ck.deinit();
        const pool = try GeneralWorkerPool.create(gpa, &ck, 4);
        defer pool.deinit();
        try testing.expectEqual(@as(u32, 0), pool.thread_count);
        try pool.ensure_threads();
        if (comptime builtin.target.os.tag != .freestanding) {
            try testing.expectEqual(@as(u32, 3), pool.thread_count);
        }
        try pool.ensure_threads();
        if (comptime builtin.target.os.tag != .freestanding) {
            try testing.expectEqual(@as(u32, 3), pool.thread_count);
        }
    }

    // 2. Small/medium packed spec with workers=4 stays serial (no pool spawn) and matches 1w.
    var m1: Model = undefined;
    _ = try m1.init();
    defer m1.deinit();
    try parse_test_model(&m1, src, cfg);
    var c1 = try Checker.init(gpa, &m1.env, opts1, false, false, null);
    defer c1.deinit();
    const f1 = try c1.run();
    try testing.expectEqual(types.CheckStatus.ok, f1.status);
    try testing.expectEqual(@as(u32, 216), c1.count());

    var m4d: Model = undefined;
    _ = try m4d.init();
    defer m4d.deinit();
    try parse_test_model(&m4d, src, cfg);
    var c4d = try Checker.init(gpa, &m4d.env, opts4, false, false, null);
    defer c4d.deinit();
    const f4d = try c4d.run();
    try testing.expectEqual(types.CheckStatus.ok, f4d.status);
    try testing.expect(c4d.worker_pool == null);
    try testing.expectEqual(c1.count(), c4d.count());
    try testing.expectEqual(c1.generated, c4d.generated);

    // 3. Explicit low parallel_min_frontier activates pool + threads and matches 1w identically.
    var m4p: Model = undefined;
    _ = try m4p.init();
    defer m4p.deinit();
    try parse_test_model(&m4p, src, cfg);
    var c4p = try Checker.init(gpa, &m4p.env, opts4, false, false, null);
    defer c4p.deinit();
    c4p.parallel_min_frontier = 4;
    const f4p = try c4p.run();
    try testing.expectEqual(types.CheckStatus.ok, f4p.status);
    try testing.expect(c4p.worker_pool != null);
    if (comptime builtin.target.os.tag != .freestanding) {
        try testing.expectEqual(@as(u32, 3), c4p.worker_pool.?.thread_count);
    }
    try testing.expectEqual(c1.count(), c4p.count());
    try testing.expectEqual(c1.generated, c4p.generated);

    // 4. migrate_fast_fps_to_fps preserves zero and non-zero fingerprints and blocks re-entry.
    {
        var mf: Model = undefined;
        _ = try mf.init();
        defer mf.deinit();
        try parse_test_model(&mf, src, cfg);
        var ck = try Checker.init(gpa, &mf.env, opts4, false, false, null);
        defer ck.deinit();
        ck.fps.deinit(gpa);
        ck.fast_fps = try FastFpSet128.init(gpa, 16);
        ck.fast_fps_active = true;
        try testing.expect(try ck.fast_fps.insert(gpa, .zero));
        for (1..12) |i| {
            const k: value.Fp128 = .{ .lo = @as(u64, i) * 31, .hi = @as(u64, i) * 97 };
            try testing.expect(try ck.fast_fps.insert(gpa, k));
        }
        try ck.migrate_fast_fps_to_fps();
        try testing.expect(!ck.fast_fps_active and ck.fast_fps_blocked);
        try testing.expectEqual(@as(u32, 12), ck.fps.size);
        try testing.expect(ck.fps.get(.zero) != null);
        for (1..12) |i| {
            const k: value.Fp128 = .{ .lo = @as(u64, i) * 31, .hi = @as(u64, i) * 97 };
            try testing.expect(ck.fps.get(k) != null);
        }
    }
}

test "v014: 64-ternary-var GF(2) XOR collision pair gets distinct u128 fps and exact delta" {
    const gpa = testing.allocator;
    const n_vars: usize = 64;
    var tla_buf: std.ArrayList(u8) = .empty;
    defer tla_buf.deinit(gpa);
    try tla_buf.appendSlice(gpa, "---- MODULE Gf2Xor64 ----\nVARIABLES ");
    for (0..n_vars) |i| {
        if (i > 0) try tla_buf.appendSlice(gpa, ", ");
        var tmp: [16]u8 = undefined;
        try tla_buf.appendSlice(gpa, std.fmt.bufPrint(&tmp, "v{d}", .{i}) catch unreachable);
    }
    try tla_buf.appendSlice(gpa, "\nInit == ");
    for (0..n_vars) |i| {
        if (i > 0) try tla_buf.appendSlice(gpa, " /\\ ");
        var tmp: [24]u8 = undefined;
        try tla_buf.appendSlice(gpa, std.fmt.bufPrint(&tmp, "v{d} = 0", .{i}) catch unreachable);
    }
    try tla_buf.appendSlice(gpa, "\nNext == ");
    for (0..n_vars) |i| {
        if (i > 0) try tla_buf.appendSlice(gpa, " /\\ ");
        var tmp: [32]u8 = undefined;
        try tla_buf.appendSlice(
            gpa,
            std.fmt.bufPrint(&tmp, "v{d}' = v{d}", .{ i, i }) catch unreachable,
        );
    }
    try tla_buf.appendSlice(gpa, "\n====\n");

    var m: Model = undefined;
    _ = try m.init();
    defer m.deinit();
    try parse_test_model(&m, tla_buf.items, "INIT Init\nNEXT Next\n");
    var ck = try Checker.init(
        gpa,
        &m.env,
        .{ .check_deadlock = false, .workers = 1 },
        false,
        false,
        null,
    );
    defer ck.deinit();
    const pool = &m.env.pool;

    // Find a ternary value set {0, 1, k} whose 128 GF(2) delta vectors are linearly dependent.
    const v0 = try pool.mk_int(0);
    const v1 = try pool.mk_int(1);
    const fp0 = try Checker.fingerprint_value(pool, v0);
    const fp1 = try Checker.fingerprint_value(pool, v1);
    var v2: ValueId = none;
    var kernel: u128 = 0;
    var cand_k: i64 = 2;
    while (cand_k < 64 and kernel == 0) : (cand_k += 1) {
        v2 = try pool.mk_int(cand_k);
        const fp2 = try Checker.fingerprint_value(pool, v2);
        var basis_vec: [128]u128 = @splat(0);
        var basis_comb: [128]u128 = @splat(0);
        var i: usize = 0;
        while (i < n_vars and kernel == 0) : (i += 1) {
            const t0 = fp128_to_u128(var_term128(@intCast(i), fp0));
            const deltas = [_]u128{
                fp128_to_u128(var_term128(@intCast(i), fp1)) ^ t0,
                fp128_to_u128(var_term128(@intCast(i), fp2)) ^ t0,
            };
            for (deltas, 0..) |d0, sub| {
                var v = d0;
                var comb: u128 = @as(u128, 1) << @intCast(i * 2 + sub);
                while (v != 0) {
                    const bit: usize = @intCast(@ctz(v));
                    if (basis_vec[bit] == 0) {
                        basis_vec[bit] = v;
                        basis_comb[bit] = comb;
                        break;
                    }
                    v ^= basis_vec[bit];
                    comb ^= basis_comb[bit];
                }
                if (v == 0) {
                    kernel = comb;
                    break;
                }
            }
        }
    }
    try testing.expect(kernel != 0);

    var s0: [n_vars]ValueId = undefined;
    var s1: [n_vars]ValueId = undefined;
    var diffs: usize = 0;
    var xor0: u128 = 0;
    var xor1: u128 = 0;
    for (0..n_vars) |i| {
        const b0 = ((kernel >> @intCast(i * 2)) & 1) != 0;
        const b1 = ((kernel >> @intCast(i * 2 + 1)) & 1) != 0;
        if (!b0 and !b1) {
            s0[i] = v0;
            s1[i] = v0;
        } else if (b0 and !b1) {
            s0[i] = v0;
            s1[i] = v1;
        } else if (!b0 and b1) {
            s0[i] = v0;
            s1[i] = v2;
        } else {
            s0[i] = v1;
            s1[i] = v2;
        }
        if (s0[i] != s1[i]) diffs += 1;
        xor0 ^= fp128_to_u128(
            var_term128(@intCast(i), try Checker.fingerprint_value(pool, s0[i])),
        );
        xor1 ^= fp128_to_u128(
            var_term128(@intCast(i), try Checker.fingerprint_value(pool, s1[i])),
        );
    }
    // Confirm the pair is a genuine 128-bit GF(2) XOR collision, yet distinct under u128 +%!
    try testing.expect(diffs > 0);
    try testing.expectEqual(xor0, xor1);

    const k0 = try ck.fingerprint_full(&s0, 0);
    const k1 = try ck.fingerprint_full(&s1, 0);
    try testing.expect(!k0.acc.eql(k1.acc));
    try testing.expect(!k0.fp.eql(k1.fp));

    // Seed sid=0 with s0 and confirm incremental fingerprint_succ matches fingerprint_full.
    try ck.state_accs.append(gpa, k0.acc);
    try ck.states.appendSlice(gpa, &s0);
    try ck.parent.append(gpa, no_parent);
    try ck.level.append(gpa, 0);
    try ck.act.append(gpa, 0);
    ck.total_distinct = 1;
    ck.init_distinct = 1;
    var t_row = s0;
    t_row[0] = v2;
    t_row[17] = v1;
    t_row[63] = v2;
    const kd = try ck.fingerprint_succ(.{ .sid = 0, .lvl = 0, .s = &s0, .t = &t_row, .ai = 0 });
    const kf = try ck.fingerprint_full(&t_row, 0);
    try testing.expectEqual(kf.acc, kd.acc);
    try testing.expectEqual(kf.fp, kd.fp);
}
