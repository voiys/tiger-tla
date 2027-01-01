//! Sharded immutable slabs and lock-free visited index for relaxed-level parallel BFS.
//! Zero mutexes, zero `@import("ast.zig")`.
const std = @import("std");
const assert = std.debug.assert;
const chase_lev = @import("chase_lev_deque.zig");
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const packed_row = @import("packed_row.zig");
const pr_shard = @import("packed_row_leaf_shard.zig");
const spin_barrier = @import("spin_barrier.zig");
const value = @import("value.zig");
const worker_pool_mod = @import("worker_pool.zig");
const Fp128 = value.Fp128;
const LeafId = packed_row.LeafId;
const no_parent = fpset_mod.no_parent;
const max_general_workers = fpset_mod.max_general_workers;
const SlabList = pr_shard.SlabList;

const gb_checker = @import("general_bfs_checker.zig");
const gb_pool = @import("general_bfs_pool.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;

pub const can_atomic64: bool = pr_shard.can_atomic64;
pub const slot_empty: u64 = pr_shard.slot_empty;
pub const slot_claiming: u64 = pr_shard.slot_claiming;
pub const atomic_batch_sz: u32 = pr_shard.atomic_batch_sz;
pub const depth_mask: u32 = 0x3FFF_FFFF;
pub const flag_prev_expanded: u32 = 1 << 30;
pub const flag_expanded: u32 = 1 << 31;
pub const max_canon_slabs: usize = 4096;
pub const total_canon_cap: u32 = 3584 + (max_canon_slabs - 3) * 4096;

pub inline fn make_id(wid: u6, local_idx: u24) u32 {
    return (@as(u32, wid) << 24) | @as(u32, local_idx);
}
pub inline fn id_wid(id: u32) u6 {
    return @intCast((id >> 24) & 0x3F);
}
pub inline fn id_slot(id: u32) u24 {
    return @intCast(id & 0x00FF_FFFF);
}
pub const ld_acq = pr_shard.ld_acq;
pub const st_rel = pr_shard.st_rel;
pub const ld_mono = pr_shard.ld_mono;
pub const st_mono = pr_shard.st_mono;
const cas_claim = pr_shard.cas_claim;

pub const CanonState = struct {
    fp_lo: u64,
    parent_cid: u32,
    parent_act: i32,
    depth_flags: std.atomic.Value(u32),
    out_deg: std.atomic.Value(u32),
    last_gen: std.atomic.Value(u32),
    fp_hi_lo: u32,

    pub inline fn depth(self: *const CanonState) u32 {
        return ld_mono(u32, &self.depth_flags) & depth_mask;
    }

    pub inline fn flags_raw(self: *const CanonState) u32 {
        return self.depth_flags.raw & ~depth_mask;
    }
};

comptime {
    assert(@sizeOf(CanonState) == 32);
    assert(total_canon_cap <= 0x00FF_FFFF);
    assert(make_id(63, 0x00FF_FFFF) == 0x3FFF_FFFF);
    assert(make_id(63, 0x00FF_FFFF) <= pr_shard.max_slot_id);
}

const CanonLoc = struct { slab: u16, inner: usize };

inline fn canon_slab_cap(slab: u16) usize {
    return switch (slab) {
        0 => 512,
        1 => 1024,
        2 => 2048,
        else => 4096,
    };
}

inline fn canon_slab_loc(idx: u32) CanonLoc {
    assert(idx < total_canon_cap);
    if (idx < 512) return .{ .slab = 0, .inner = idx };
    if (idx < 1536) return .{ .slab = 1, .inner = idx - 512 };
    if (idx < 3584) return .{ .slab = 2, .inner = idx - 1536 };
    const off = idx - 3584;
    return .{ .slab = @intCast(3 + (off >> 12)), .inner = off & 4095 };
}

pub const CanonSlabList = struct {
    slabs: [max_canon_slabs]std.atomic.Value(?[*]CanonState) = @splat(.init(null)),

    pub fn deinit(self: *CanonSlabList, gpa: std.mem.Allocator, len: u32) void {
        if (len == 0) return;
        const last = canon_slab_loc(len - 1).slab;
        for (self.slabs[0 .. last + 1], 0..) |*sl, k| {
            if (sl.raw) |ptr| gpa.free(ptr[0..canon_slab_cap(@intCast(k))]);
            sl.raw = null;
        }
    }

    pub fn ensure_slot(
        self: *CanonSlabList,
        gpa: std.mem.Allocator,
        idx: u32,
        rss: *std.atomic.Value(usize),
    ) (error{ OutOfMemory, LeafTableFull })!*CanonState {
        const loc = canon_slab_loc(idx);
        const ptr = self.slabs[loc.slab].raw orelse blk: {
            const cap = canon_slab_cap(loc.slab);
            const bytes = cap * @sizeOf(CanonState);
            const prev = rss.fetchAdd(bytes, .monotonic);
            if (prev > pr_shard.pool_rss_limit_bytes or
                bytes > pr_shard.pool_rss_limit_bytes - prev)
            {
                _ = rss.fetchSub(bytes, .monotonic);
                return error.LeafTableFull;
            }
            const buf = gpa.alloc(CanonState, cap) catch |err| {
                _ = rss.fetchSub(bytes, .monotonic);
                return err;
            };
            st_rel(?[*]CanonState, &self.slabs[loc.slab], buf.ptr);
            break :blk buf.ptr;
        };
        return &ptr[loc.inner];
    }

    pub inline fn get_acq(self: *const CanonSlabList, idx: u32) *const CanonState {
        const loc = canon_slab_loc(idx);
        return &ld_acq(?[*]CanonState, &self.slabs[loc.slab]).?[loc.inner];
    }

    pub inline fn get_var_acq(self: *const CanonSlabList, idx: u32) *CanonState {
        const loc = canon_slab_loc(idx);
        return &ld_acq(?[*]CanonState, &self.slabs[loc.slab]).?[loc.inner];
    }
};

fn free_slab_list(
    T: type,
    list: *SlabList(T),
    gpa: std.mem.Allocator,
    rss: *std.atomic.Value(usize),
) void {
    for (&list.slabs, 0..) |*sl, k| {
        if (sl.raw) |ptr| {
            const cap = pr_shard.slab_cap(@intCast(k));
            gpa.free(ptr[0..cap]);
            _ = rss.fetchSub(cap * @sizeOf(T), .monotonic);
        }
        sl.raw = null;
    }
}

pub const RowSlab = struct {
    slabs: [pr_shard.max_shard_slabs]std.atomic.Value(?[*]LeafId) = @splat(.init(null)),

    pub fn deinit(
        self: *RowSlab,
        gpa: std.mem.Allocator,
        stride: usize,
        rss: *std.atomic.Value(usize),
    ) void {
        for (&self.slabs, 0..) |*sl, k| {
            if (sl.raw) |ptr| {
                const cap = pr_shard.slab_cap(@intCast(k)) * stride;
                gpa.free(ptr[0..cap]);
                _ = rss.fetchSub(cap * @sizeOf(LeafId), .monotonic);
            }
            sl.raw = null;
        }
    }

    pub fn ensure_row(
        self: *RowSlab,
        gpa: std.mem.Allocator,
        idx: u32,
        stride: usize,
        rss: *std.atomic.Value(usize),
    ) (error{ OutOfMemory, LeafTableFull })![]LeafId {
        const loc = pr_shard.slab_loc(idx);
        const ptr = self.slabs[loc.slab].raw orelse blk: {
            const bytes = pr_shard.slab_cap(loc.slab) * stride * @sizeOf(LeafId);
            const prev = rss.fetchAdd(bytes, .monotonic);
            if (prev > pr_shard.pool_rss_limit_bytes or
                bytes > pr_shard.pool_rss_limit_bytes - prev)
            {
                _ = rss.fetchSub(bytes, .monotonic);
                return error.LeafTableFull;
            }
            const buf = gpa.alloc(LeafId, pr_shard.slab_cap(loc.slab) * stride) catch |err| {
                _ = rss.fetchSub(bytes, .monotonic);
                return err;
            };
            st_rel(?[*]LeafId, &self.slabs[loc.slab], buf.ptr);
            break :blk buf.ptr;
        };
        return ptr[loc.inner * stride ..][0..stride];
    }

    pub fn get_row_acq(self: *const RowSlab, idx: u32, stride: usize) []const LeafId {
        const loc = pr_shard.slab_loc(idx);
        return ld_acq(?[*]LeafId, &self.slabs[loc.slab]).?[loc.inner * stride ..][0..stride];
    }
};

pub const CanonShard = struct {
    len: std.atomic.Value(u32) = .init(0),
    items: CanonSlabList = .{},

    pub fn deinit(self: *CanonShard, gpa: std.mem.Allocator) void {
        self.items.deinit(gpa, self.len.raw);
        self.* = .{};
    }

    pub fn append(
        self: *CanonShard,
        gpa: std.mem.Allocator,
        wid: u6,
        st: CanonState,
        rss: *std.atomic.Value(usize),
    ) (error{ OutOfMemory, LeafTableFull })!u32 {
        const idx = self.len.raw;
        if (idx >= total_canon_cap) return error.LeafTableFull;
        const dst = try self.items.ensure_slot(gpa, idx, rss);
        dst.* = st;
        st_rel(u32, &self.len, idx + 1);
        return make_id(wid, @intCast(idx));
    }
};

pub const RowBank = struct {
    len: std.atomic.Value(u32) = .init(0),
    rows: RowSlab = .{},
    accs: SlabList(Fp128) = .{},

    pub fn deinit(
        self: *RowBank,
        gpa: std.mem.Allocator,
        stride: usize,
        rss: *std.atomic.Value(usize),
    ) void {
        self.rows.deinit(gpa, stride, rss);
        free_slab_list(Fp128, &self.accs, gpa, rss);
        self.* = .{};
    }

    pub fn append(
        self: *RowBank,
        gpa: std.mem.Allocator,
        row_slots: []const LeafId,
        acc: Fp128,
        rss: *std.atomic.Value(usize),
    ) (error{ OutOfMemory, LeafTableFull })!u32 {
        const idx = self.len.raw;
        if (idx >= pr_shard.total_slab_cap) return error.LeafTableFull;
        const dst_row = try self.rows.ensure_row(gpa, idx, row_slots.len, rss);
        const dst_acc = try self.accs.ensure_slot(gpa, idx, rss);
        @memcpy(dst_row, row_slots);
        dst_acc.* = acc;
        st_rel(u32, &self.len, idx + 1);
        return idx;
    }
};

pub const RelaxedFpSlot = pr_shard.LeafIdxSlot;
pub const RelaxedFpBucket = pr_shard.LeafIdxBucket;
pub const InsertRes = struct { cid: u32, is_new: bool };

pub const RelaxedFpIndex = struct {
    idx: pr_shard.ShardedLeafIndex = .{},
    table_grows: u32 = 0,

    pub fn alloc(gpa: std.mem.Allocator, min_keys: u64) error{OutOfMemory}!RelaxedFpIndex {
        assert(pr_shard.bucket_ways == 8);
        const cap = try pr_shard.cap_for_min_keys(min_keys, 1024);
        assert(std.math.isPowerOfTwo(cap));
        return .{ .idx = try pr_shard.ShardedLeafIndex.alloc_buckets(cap, gpa) };
    }

    pub fn deinit(self: *RelaxedFpIndex, gpa: std.mem.Allocator) void {
        self.idx.deinit(gpa);
        self.* = .{};
    }

    pub inline fn max_load(self: *const RelaxedFpIndex) u32 {
        return self.idx.max_load();
    }

    pub fn place_empty(self: *RelaxedFpIndex, fp: Fp128, cidx: u32) void {
        self.idx.place_empty(fp, cidx);
    }

    pub fn lookup(self: *const RelaxedFpIndex, fp: Fp128, shards: []const CanonShard) ?u32 {
        assert(self.idx.buckets.len > 0);
        assert(shards.len > 0);
        const want_tag = pr_shard.fp_tag(fp.hi);
        const want_hi_lo: u32 = @truncate(fp.hi);
        var b: usize = @intCast(fp.lo & self.idx.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.idx.buckets[b];
            inline for (0..pr_shard.bucket_ways) |lane| {
                var cur = ld_acq(u64, &bkt.slots[lane].meta);
                while (cur == slot_claiming) {
                    std.atomic.spinLoopHint();
                    cur = ld_acq(u64, &bkt.slots[lane].meta);
                }
                if (cur == slot_empty) return null;
                if (pr_shard.slot_tag(cur) == want_tag) {
                    const cid = pr_shard.slot_id(cur);
                    const cs = shards[id_wid(cid)].items.get_acq(id_slot(cid));
                    if (cs.fp_lo == fp.lo and cs.fp_hi_lo == want_hi_lo) return cid;
                }
            }
            step += 1;
            if (step > self.idx.mask) return null;
            b = (b + step) & self.idx.mask;
        }
    }

    pub fn flush_local_ins(self: *RelaxedFpIndex, local_ins: *u32) void {
        self.idx.flush_local_ins(local_ins);
    }

    fn probe_lane(
        self: *RelaxedFpIndex,
        sl: *RelaxedFpSlot,
        gpa: std.mem.Allocator,
        fp: Fp128,
        depth: u32,
        parent_cid: u32,
        parent_act: i32,
        wid: u6,
        limit: usize,
        guard: usize,
        local_ins: *u32,
        shards: []CanonShard,
        rss: *std.atomic.Value(usize),
    ) (error{ OutOfMemory, IndexFull, LeafTableFull })!?InsertRes {
        assert(depth <= depth_mask);
        assert(wid < shards.len);
        const want_tag = pr_shard.fp_tag(fp.hi);
        const want_hi_lo: u32 = @truncate(fp.hi);
        while (true) {
            var cur = ld_acq(u64, &sl.meta);
            while (cur == slot_claiming) {
                std.atomic.spinLoopHint();
                cur = ld_acq(u64, &sl.meta);
            }
            if (cur >= 2) {
                if (pr_shard.slot_tag(cur) == want_tag) {
                    const cid = pr_shard.slot_id(cur);
                    const cs = shards[id_wid(cid)].items.get_acq(id_slot(cid));
                    if (cs.fp_lo == fp.lo and cs.fp_hi_lo == want_hi_lo) {
                        return .{ .cid = cid, .is_new = false };
                    }
                }
                return null;
            }
            const sz: usize = self.idx.atomic_size.load(.monotonic);
            if (limit <= guard or sz >= limit - guard) return error.IndexFull;
            if (!cas_claim(&sl.meta)) continue;
            errdefer st_rel(u64, &sl.meta, slot_empty);
            const cid = try shards[wid].append(gpa, wid, .{
                .fp_lo = fp.lo,
                .parent_cid = parent_cid,
                .parent_act = parent_act,
                .depth_flags = .init(depth),
                .out_deg = .init(0),
                .last_gen = .init(0),
                .fp_hi_lo = want_hi_lo,
            }, rss);
            st_rel(u64, &sl.meta, pr_shard.encode_slot(cid, fp.hi));
            self.idx.bump_local_ins(local_ins);
            return .{ .cid = cid, .is_new = true };
        }
    }

    pub fn get_or_insert(
        self: *RelaxedFpIndex,
        gpa: std.mem.Allocator,
        fp: Fp128,
        depth: u32,
        parent_cid: u32,
        parent_act: i32,
        wid: u6,
        wcount: u32,
        local_ins: *u32,
        shards: []CanonShard,
        rss: *std.atomic.Value(usize),
    ) (error{ OutOfMemory, IndexFull, LeafTableFull })!InsertRes {
        assert(self.idx.buckets.len > 0);
        assert(wcount >= 1);
        const limit: usize = self.max_load();
        const guard: usize = @as(usize, wcount) * (atomic_batch_sz + 1);
        var b: usize = @intCast(fp.lo & self.idx.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.idx.buckets[b];
            inline for (0..pr_shard.bucket_ways) |lane| {
                const hit = try self.probe_lane(
                    &bkt.slots[lane],
                    gpa,
                    fp,
                    depth,
                    parent_cid,
                    parent_act,
                    wid,
                    limit,
                    guard,
                    local_ins,
                    shards,
                    rss,
                );
                if (hit) |res| return res;
            }
            step += 1;
            if (step > self.idx.mask) return error.IndexFull;
            b = (b + step) & self.idx.mask;
        }
    }

    pub fn grow_from_buckets(
        self: *RelaxedFpIndex,
        gpa: std.mem.Allocator,
        shards: []const CanonShard,
        wcount: u32,
    ) error{OutOfMemory}!bool {
        assert(wcount >= 1);
        assert(self.idx.buckets.len > 0);
        const cur_cap = self.idx.capacity();
        if (cur_cap > std.math.maxInt(u32) / 2) return false;
        const guard: u64 = @as(u64, wcount) * (atomic_batch_sz + 1);
        const min_keys = @max(@as(u64, self.max_load()) * 2, self.idx.size + guard * 2 + 256);
        var next = try RelaxedFpIndex.alloc(gpa, min_keys);
        next.table_grows = self.table_grows + 1;
        for (self.idx.buckets) |*bkt| {
            inline for (0..pr_shard.bucket_ways) |lane| {
                const cur = bkt.slots[lane].meta.raw;
                if (cur >= 2) {
                    const cid = pr_shard.slot_id(cur);
                    const cs = shards[id_wid(cid)].items.get_acq(id_slot(cid));
                    const fp: Fp128 = .{
                        .lo = cs.fp_lo,
                        .hi = (@as(u64, pr_shard.slot_tag(cur)) << 32) | @as(u64, cs.fp_hi_lo),
                    };
                    next.place_empty(fp, cid);
                }
            }
        }
        assert(next.idx.size == self.idx.size);
        next.idx.atomic_size.store(next.idx.size, .monotonic);
        self.idx.discard_old_chunked(gpa);
        self.* = next;
        return true;
    }
};

pub const FailKind = enum(u8) { deadlock = 0, next_err = 1, constraint_err = 2, inv_or_act = 3 };
pub const RelaxedFail = struct {
    d_v: u32,
    kind: FailKind,
    sid: u32,
    ai: i32,
    child_visited: bool = false,
    in_model: bool = true,
    child_slots: []LeafId = &.{},

    pub fn report_depth(self: RelaxedFail) u32 {
        assert(!self.child_visited or self.d_v >= 2);
        return if (self.child_visited) self.d_v - 1 else self.d_v;
    }
};
pub const ExpandOutcome = enum(u8) { done, paused, aborted };

pub fn fail_better(a: RelaxedFail, b: RelaxedFail) bool {
    if (a.d_v != b.d_v) return a.d_v < b.d_v;
    const pa = @backingInt(a.kind);
    const pb = @backingInt(b.kind);
    if (pa != pb) return pa < pb;
    return a.sid < b.sid;
}

fn alloc_deques(gpa: std.mem.Allocator, wcount: u32) BfsError![]chase_lev.ChaseLevDeque {
    assert(wcount >= 1);
    const deques = try gpa.alloc(chase_lev.ChaseLevDeque, wcount);
    var inited: usize = 0;
    errdefer {
        for (deques[0..inited]) |*dq| dq.deinit();
        gpa.free(deques);
    }
    while (inited < wcount) : (inited += 1) {
        deques[inited] = try chase_lev.ChaseLevDeque.init(gpa, 128);
    }
    return deques;
}

fn free_deques(gpa: std.mem.Allocator, deques: []chase_lev.ChaseLevDeque) void {
    assert(deques.len >= 1);
    for (deques) |*dq| dq.deinit();
    gpa.free(deques);
}

pub const RelaxedCtx = struct {
    ck: *Checker,
    pool: *GeneralWorkerPool,
    wcount: u32,
    stride: usize,
    deadlock: bool,
    prev_distinct: u32,
    cur_bank: u1 = 0,
    cur_depth: u32 = 0,
    visited: RelaxedFpIndex,
    canon_shards: []CanonShard,
    seed_orig: std.AutoHashMapUnmanaged(u32, u32) = .empty,
    banks: [2][max_general_workers]RowBank = @splat(@splat(.{})),
    deques: [2][]chase_lev.ChaseLevDeque,
    pending_items: []?chase_lev.Item,
    best_fails: []?RelaxedFail,
    barrier: spin_barrier.SpinBarrier,
    in_flight: std.atomic.Value(u64) align(64) = .init(0),
    next_count: std.atomic.Value(u64) align(64) = .init(0),
    level_done_flag: std.atomic.Value(bool) align(64) = .init(false),
    min_fail_depth: std.atomic.Value(u32) align(64) = .init(no_parent),
    slab_rss: std.atomic.Value(usize) align(64) = .init(0),
    pause_flag: std.atomic.Value(bool) align(64) = .init(false),
    table_grow_flag: std.atomic.Value(bool) = .init(false),
    leaf_grow_flag: std.atomic.Value(bool) = .init(false),
    abort_flag: std.atomic.Value(bool) align(64) = .init(false),
    stop_flag: std.atomic.Value(bool) align(64) = .init(false),
    oom_flag: std.atomic.Value(bool) = .init(false),
    shape_mismatch_flag: std.atomic.Value(bool) = .init(false),
    need_serial_flag: std.atomic.Value(bool) = .init(false),
    leaf_full_flag: std.atomic.Value(bool) = .init(false),
    mismatch_var_lo: std.atomic.Value(u32) = .init(0),
    mismatch_var_hi: std.atomic.Value(u32) = .init(0),

    pub fn create(
        ck: *Checker,
        pool: *GeneralWorkerPool,
        wcount: u32,
        dl: bool,
        min_keys_override: ?u64,
    ) BfsError!*RelaxedCtx {
        assert(wcount >= 1);
        assert(wcount <= max_general_workers);
        const gpa = ck.gpa;
        const guard: u64 = @as(u64, wcount) * (atomic_batch_sz + 1);
        const default_min = @max(@as(u64, ck.total_distinct) + guard * 2 + 1024, 4096);
        const min_keys = @max(
            min_keys_override orelse default_min,
            @as(u64, ck.total_distinct) + guard + 64,
        );
        var visited = try RelaxedFpIndex.alloc(gpa, min_keys);
        errdefer visited.deinit(gpa);
        const canon_shards = try gpa.alloc(CanonShard, wcount);
        errdefer gpa.free(canon_shards);
        @memset(canon_shards, .{});
        const dq0 = try alloc_deques(gpa, wcount);
        errdefer free_deques(gpa, dq0);
        const dq1 = try alloc_deques(gpa, wcount);
        errdefer free_deques(gpa, dq1);
        const pending = try gpa.alloc(?chase_lev.Item, wcount);
        errdefer gpa.free(pending);
        @memset(pending, null);
        const fails = try gpa.alloc(?RelaxedFail, wcount);
        errdefer gpa.free(fails);
        @memset(fails, null);
        const io_opt: ?std.Io = if (comptime !worker_pool_mod.is_single_thread_target)
            pool.team.start.io
        else
            null;
        var barrier = spin_barrier.SpinBarrier.init(wcount, io_opt);
        barrier.spin_limit = 512;
        const ctx = try gpa.create(RelaxedCtx);
        ctx.* = .{
            .ck = ck,
            .pool = pool,
            .wcount = wcount,
            .stride = ck.packed_schema.total_slots,
            .deadlock = dl,
            .prev_distinct = ck.total_distinct,
            .visited = visited,
            .canon_shards = canon_shards,
            .deques = .{ dq0, dq1 },
            .pending_items = pending,
            .best_fails = fails,
            .barrier = barrier,
        };
        return ctx;
    }

    pub fn deinit(self: *RelaxedCtx) void {
        const gpa = self.ck.gpa;
        free_deques(gpa, self.deques[0]);
        free_deques(gpa, self.deques[1]);
        gpa.free(self.pending_items);
        for (self.best_fails) |f_opt| {
            if (f_opt) |f| if (f.child_slots.len > 0) gpa.free(f.child_slots);
        }
        gpa.free(self.best_fails);
        for (self.canon_shards) |*sh| sh.deinit(gpa);
        gpa.free(self.canon_shards);
        self.seed_orig.deinit(gpa);
        for (&self.banks) |*bank| {
            for (bank[0..self.wcount]) |*b| b.deinit(gpa, self.stride, &self.slab_rss);
        }
        self.visited.deinit(gpa);
        gpa.destroy(self);
    }
    pub inline fn get_canon(self: *const RelaxedCtx, cid: u32) *CanonState {
        return self.canon_shards[id_wid(cid)].items.get_var_acq(id_slot(cid));
    }
    pub inline fn get_row(self: *const RelaxedCtx, row_id: u32) []const LeafId {
        return self.banks[self.cur_bank][id_wid(row_id)].rows.get_row_acq(
            id_slot(row_id),
            self.stride,
        );
    }
    pub inline fn get_acc(self: *const RelaxedCtx, row_id: u32) Fp128 {
        return self.banks[self.cur_bank][id_wid(row_id)].accs.get_acq(id_slot(row_id)).*;
    }
    fn seed_prev_fp(
        self: *RelaxedCtx,
        fp: Fp128,
        idx: *usize,
    ) (error{ OutOfMemory, LeafTableFull })!void {
        assert(self.wcount >= 1);
        assert(self.canon_shards.len == self.wcount);
        const wid: u6 = @intCast(idx.* % self.wcount);
        idx.* += 1;
        const cid = try self.canon_shards[wid].append(self.ck.gpa, wid, .{
            .fp_lo = fp.lo,
            .parent_cid = no_parent,
            .parent_act = -1,
            .depth_flags = .init(flag_prev_expanded),
            .out_deg = .init(0),
            .last_gen = .init(0),
            .fp_hi_lo = @truncate(fp.hi),
        }, &self.slab_rss);
        self.visited.place_empty(fp, cid);
    }

    pub fn seed_from_checker(self: *RelaxedCtx, level_end: u32, lvl: u32) !void {
        const ck = self.ck;
        assert(level_end > ck.head);
        assert(ck.frontier != null);
        assert(ck.head == ck.frontier.?.first);
        assert(ck.frontier.?.next_packed.items.len == 0);
        assert(!ck.frontier.?.next_narrow.is_active());
        assert(lvl <= depth_mask);
        self.cur_bank = 0;
        self.cur_depth = lvl;
        self.next_count.store(0, .monotonic);
        self.level_done_flag.store(false, .monotonic);
        var idx: usize = 0;
        if (ck.fast_fps_active) {
            for (ck.fast_fps.special) |*sl| {
                if (sl.tag.raw >= 2) {
                    try self.seed_prev_fp(.{ .lo = sl.tag.raw - 2, .hi = sl.hi }, &idx);
                }
            }
            for (ck.fast_fps.buckets) |*bkt| {
                for (bkt.fps) |fp| if (fp.lo >= 2) try self.seed_prev_fp(fp, &idx);
            }
        } else {
            for (ck.fps.groups) |*grp| {
                for (0..fpset_mod.group_width) |lane| {
                    if (grp.ctrl[lane] >= fpset_mod.ctrl_present_bit) {
                        try self.seed_prev_fp(grp.fps[lane], &idx);
                    }
                }
            }
        }
        self.visited.idx.atomic_size.store(self.visited.idx.size, .monotonic);
        var slot_buf: [packed_row.max_flat_slots]LeafId = undefined;
        var sid = ck.head;
        while (sid < level_end) : (sid += 1) {
            const cur = ck.read_packed_row(sid, &slot_buf);
            const acc = packed_row.slot_fp_full(&ck.packed_schema, &ck.packed_leaves, cur);
            const fp = fast_fpset_mod.mix128(acc);
            const cid = self.visited.lookup(fp, self.canon_shards).?;
            const cs = self.get_canon(cid);
            cs.parent_cid = no_parent;
            cs.parent_act = -1;
            cs.depth_flags.raw = lvl;
            cs.out_deg.raw = 0;
            try self.seed_orig.put(ck.gpa, cid, sid);
            const wid: u6 = @intCast((sid - ck.head) % self.wcount);
            const ridx = try self.banks[0][wid].append(ck.gpa, cur, acc, &self.slab_rss);
            try self.deques[0][wid].push(.{ .sid = cid, .depth = make_id(wid, @intCast(ridx)) });
        }
        self.in_flight.store(level_end - ck.head, .release);
    }

    pub fn record_fail(
        self: *RelaxedCtx,
        wid: u6,
        d_v: u32,
        kind: FailKind,
        sid: u32,
        ai: i32,
        child: ?[]const LeafId,
        child_visited: bool,
        in_model: bool,
    ) void {
        var copy: []LeafId = &.{};
        if (child) |c| {
            copy = self.ck.gpa.dupe(LeafId, c) catch {
                self.oom_flag.store(true, .release);
                self.abort_flag.store(true, .release);
                return;
            };
        }
        const cand: RelaxedFail = .{
            .d_v = d_v,
            .kind = kind,
            .sid = sid,
            .ai = ai,
            .child_visited = child_visited,
            .in_model = in_model,
            .child_slots = copy,
        };
        if (self.best_fails[wid]) |prev| {
            if (!fail_better(cand, prev)) {
                if (copy.len > 0) self.ck.gpa.free(copy);
                return;
            }
            if (prev.child_slots.len > 0) self.ck.gpa.free(prev.child_slots);
        }
        self.best_fails[wid] = cand;
        _ = self.min_fail_depth.fetchMin(d_v, .acq_rel);
    }
};

test "relaxed_store: 8B RelaxedFpIndex full 128-bit collision, zero tag, and growth" {
    const t = std.testing;
    const gpa = t.allocator;
    try t.expectEqual(@as(usize, 32), @sizeOf(CanonState));
    try t.expectEqual(@as(usize, 8), @sizeOf(RelaxedFpSlot));
    try t.expectEqual(@as(usize, 64), @sizeOf(RelaxedFpBucket));
    var shards = [_]CanonShard{.{}};
    defer shards[0].deinit(gpa);
    var rss: std.atomic.Value(usize) = .init(0);
    var idx = try RelaxedFpIndex.alloc(gpa, 16);
    defer idx.deinit(gpa);
    var local_ins: u32 = 0;
    const fps = [_]Fp128{
        .{ .lo = 0x100, .hi = 0x0000_0000_0000_0001 },
        .{ .lo = 0x100, .hi = 0x0000_0000_0000_0002 },
        .{ .lo = 0x100, .hi = 0xDEAD_BEEF_1111_1111 },
        .{ .lo = 0x100, .hi = 0xDEAD_BEEF_2222_2222 },
        .{ .lo = 0x200, .hi = 0xFFFF_FFFF_FFFF_FFFF },
    };
    var cids: [fps.len]u32 = undefined;
    for (fps, 0..) |fp, i| {
        const res = try idx.get_or_insert(
            gpa,
            fp,
            1,
            no_parent,
            -1,
            0,
            1,
            &local_ins,
            &shards,
            &rss,
        );
        try t.expect(res.is_new);
        cids[i] = res.cid;
    }
    idx.flush_local_ins(&local_ins);
    idx.idx.size = idx.idx.atomic_size.load(.acquire);
    for (fps, cids) |fp, cid| {
        try t.expectEqual(@as(?u32, cid), idx.lookup(fp, &shards));
    }
    try t.expect(idx.lookup(.{ .lo = 0x100, .hi = 0xDEAD_BEEF_3333_3333 }, &shards) == null);
    try t.expect(try idx.grow_from_buckets(gpa, &shards, 1));
    for (fps, cids) |fp, cid| {
        try t.expectEqual(@as(?u32, cid), idx.lookup(fp, &shards));
        const res = try idx.get_or_insert(
            gpa,
            fp,
            1,
            no_parent,
            -1,
            0,
            1,
            &local_ins,
            &shards,
            &rss,
        );
        try t.expect(!res.is_new);
        try t.expectEqual(cid, res.cid);
    }
    try t.expect(idx.lookup(.{ .lo = 0x100, .hi = 0x0000_0000_0000_0003 }, &shards) == null);
}
