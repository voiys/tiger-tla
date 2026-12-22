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
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const Failure = gb_sym_util.Failure;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const ValueId = value.ValueId;

pub const can_atomic64: bool = pr_shard.can_atomic64;
pub const slot_empty: u64 = pr_shard.slot_empty;
pub const slot_claiming: u64 = pr_shard.slot_claiming;
pub const atomic_batch_sz: u32 = pr_shard.atomic_batch_sz;
pub const flag_prev_expanded: u32 = 1;
pub const flag_expanded: u32 = 2;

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
    fp: Fp128,
    acc: Fp128,
    depth: u32,
    parent_cid: u32,
    last_gen: std.atomic.Value(u32),
    flags: std.atomic.Value(u32),
};

pub const TraceNode = struct {
    parent_sid: u32,
    orig_sid: u32,
    parent_act: i32,
    depth: u32,
    cidx: u32,
};

pub const RowSlab = struct {
    slabs: [pr_shard.max_shard_slabs]std.atomic.Value(?[*]LeafId) = @splat(.init(null)),

    pub fn deinit(self: *RowSlab, gpa: std.mem.Allocator, stride: usize) void {
        for (&self.slabs, 0..) |*sl, k| {
            if (sl.raw) |ptr| gpa.free(ptr[0 .. pr_shard.slab_cap(@intCast(k)) * stride]);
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
    items: SlabList(CanonState) = .{},

    pub fn deinit(self: *CanonShard, gpa: std.mem.Allocator) void {
        self.items.deinit(gpa);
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
        if (idx >= pr_shard.total_slab_cap) return error.LeafTableFull;
        const dst = try self.items.ensure_slot(gpa, idx, rss);
        dst.* = st;
        st_rel(u32, &self.len, idx + 1);
        return make_id(wid, @intCast(idx));
    }
};

pub const TraceShard = struct {
    len: std.atomic.Value(u32) = .init(0),
    nodes: SlabList(TraceNode) = .{},
    rows: RowSlab = .{},

    pub fn deinit(self: *TraceShard, gpa: std.mem.Allocator, stride: usize) void {
        self.nodes.deinit(gpa);
        self.rows.deinit(gpa, stride);
        self.* = .{};
    }

    pub fn append(
        self: *TraceShard,
        gpa: std.mem.Allocator,
        wid: u6,
        node: TraceNode,
        row_slots: []const LeafId,
        rss: *std.atomic.Value(usize),
    ) (error{ OutOfMemory, LeafTableFull })!u32 {
        const idx = self.len.raw;
        if (idx >= pr_shard.total_slab_cap) return error.LeafTableFull;
        const dst_row = try self.rows.ensure_row(gpa, idx, row_slots.len, rss);
        const dst_node = try self.nodes.ensure_slot(gpa, idx, rss);
        @memcpy(dst_row, row_slots);
        dst_node.* = node;
        st_rel(u32, &self.len, idx + 1);
        return make_id(wid, @intCast(idx));
    }
};

pub const RelaxedFpSlot = pr_shard.LeafIdxSlot;
pub const RelaxedFpBucket = pr_shard.LeafIdxBucket;
pub const InsertRes = struct { cid: u32, is_new: bool };

pub const RelaxedFpIndex = struct {
    idx: pr_shard.ShardedLeafIndex = .{},
    table_grows: u32 = 0,

    pub fn alloc(gpa: std.mem.Allocator, min_keys: u64) error{OutOfMemory}!RelaxedFpIndex {
        var cap: u64 = 1024;
        while ((cap / 4) * 3 < min_keys) {
            if (cap > std.math.maxInt(u32) / 2) return error.OutOfMemory;
            cap *= 2;
        }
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
        var b: usize = @intCast(fp.lo & self.idx.mask);
        var step: usize = 0;
        while (true) {
            const bkt = &self.idx.buckets[b];
            inline for (0..4) |lane| {
                var cur = ld_acq(u64, &bkt.slots[lane].meta);
                while (cur == slot_claiming) {
                    std.atomic.spinLoopHint();
                    cur = ld_acq(u64, &bkt.slots[lane].meta);
                }
                if (cur == slot_empty) return null;
                if (ld_mono(u64, &bkt.slots[lane].fp_hi) == fp.hi) {
                    const cid: u32 = @intCast(cur - 2);
                    if (shards[id_wid(cid)].items.get_acq(id_slot(cid)).fp.eql(fp)) return cid;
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
        acc: Fp128,
        depth: u32,
        parent_cid: u32,
        wid: u6,
        limit: usize,
        guard: usize,
        local_ins: *u32,
        shards: []CanonShard,
        rss: *std.atomic.Value(usize),
    ) (error{ OutOfMemory, IndexFull, LeafTableFull })!?InsertRes {
        while (true) {
            var cur = ld_acq(u64, &sl.meta);
            while (cur == slot_claiming) {
                std.atomic.spinLoopHint();
                cur = ld_acq(u64, &sl.meta);
            }
            if (cur >= 2) {
                if (ld_mono(u64, &sl.fp_hi) == fp.hi) {
                    const cid: u32 = @intCast(cur - 2);
                    if (shards[id_wid(cid)].items.get_acq(id_slot(cid)).fp.eql(fp)) {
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
                .fp = fp,
                .acc = acc,
                .depth = depth,
                .parent_cid = parent_cid,
                .last_gen = .init(0),
                .flags = .init(0),
            }, rss);
            st_mono(u64, &sl.fp_hi, fp.hi);
            st_rel(u64, &sl.meta, @as(u64, cid) + 2);
            self.idx.bump_local_ins(local_ins);
            return .{ .cid = cid, .is_new = true };
        }
    }

    pub fn get_or_insert(
        self: *RelaxedFpIndex,
        gpa: std.mem.Allocator,
        fp: Fp128,
        acc: Fp128,
        depth: u32,
        parent_cid: u32,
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
            inline for (0..4) |lane| {
                const hit = try self.probe_lane(
                    &bkt.slots[lane],
                    gpa,
                    fp,
                    acc,
                    depth,
                    parent_cid,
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

    pub fn grow_from_shards(
        self: *RelaxedFpIndex,
        gpa: std.mem.Allocator,
        shards: []const CanonShard,
        wcount: u32,
    ) error{OutOfMemory}!bool {
        const cur_cap: u64 = @as(u64, self.idx.buckets.len) * 4;
        if (cur_cap > std.math.maxInt(u32) / 2) return false;
        const guard: u64 = @as(u64, wcount) * (atomic_batch_sz + 1);
        const min_keys = @max(@as(u64, self.max_load()) * 2, self.idx.size + guard * 2 + 256);
        var next = try RelaxedFpIndex.alloc(gpa, min_keys);
        next.table_grows = self.table_grows + 1;
        for (shards[0..wcount], 0..) |*sh, wid| {
            for (0..sh.len.raw) |i| {
                const e = sh.items.get_acq(@intCast(i));
                next.place_empty(e.fp, make_id(@intCast(wid), @intCast(i)));
            }
        }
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

fn check_constraint_err_meta(
    ck: *Checker,
    last_row: []const ValueId,
    ch: []const ValueId,
    ai: i32,
) BfsError!?Failure {
    assert(last_row.len == ck.n);
    assert(ch.len == ck.n);
    const env = ck.env;
    _ = ck.all_hold_compiled(
        env.constraints.items,
        env.compiled.constraints,
        ch,
        null,
        last_row,
    ) catch |err| {
        const pfx = "Evaluating state constraint failed.\n";
        return try ck.spec_eval_failure(err, pfx, no_parent, ch, ai);
    };
    _ = ck.all_hold_compiled(
        env.action_constraints.items,
        env.compiled.action_constraints,
        last_row,
        ch,
        null,
    ) catch |err| {
        const pfx = "Evaluating action constraint failed.\n";
        return try ck.spec_eval_failure(err, pfx, no_parent, ch, ai);
    };
    return null;
}

fn check_inv_and_act_meta(
    ck: *Checker,
    bf: RelaxedFail,
    last_row: []const ValueId,
    ch: []const ValueId,
) BfsError!Failure {
    assert(last_row.len == ck.n);
    assert(ch.len == ck.n);
    const env = ck.env;
    var which: usize = 0;
    const bad_inv = ck.first_false_compiled(
        env.invariants.items,
        env.compiled.invariants,
        ch,
        null,
        &which,
        null,
        null,
    ) catch |err| {
        const at: Checker.Succ = .{
            .sid = bf.sid,
            .lvl = bf.d_v,
            .s = last_row,
            .t = ch,
            .ai = bf.ai,
        };
        var f = try ck.invariant_failure(err, env.invariants.items[which], at, bf.in_model);
        f.queue_adjust = 0;
        return f;
    };
    if (bad_inv) {
        var f = try ck.violation(
            .invariant,
            env.invariants.items[which],
            no_parent,
            ch,
            bf.ai,
            0,
        );
        f.violated_inv_idx = @intCast(which);
        return f;
    }
    const bad_act = ck.first_false_compiled(
        env.implied_actions.items,
        env.compiled.implied_actions,
        last_row,
        ch,
        &which,
        null,
        null,
    ) catch |err| {
        const pfx = "Evaluating action property failed.\n";
        return ck.spec_eval_failure(err, pfx, no_parent, ch, bf.ai);
    };
    if (bad_act) {
        return ck.violation(
            .action_property,
            env.implied_actions.items[which],
            no_parent,
            ch,
            bf.ai,
            0,
        );
    }
    return .{ .status = .runtime_error, .message = try ck.gpa.dupe(u8, "Unknown failure.") };
}

pub fn build_failure_meta(
    ck: *Checker,
    bf: RelaxedFail,
    last_row: []const ValueId,
    extra: ?[]const ValueId,
) BfsError!Failure {
    assert(last_row.len == ck.n);
    const env = ck.env;
    if (bf.kind == .deadlock) {
        return .{ .status = .deadlock, .message = try ck.gpa.dupe(u8, "Deadlock reached.") };
    }
    if (bf.kind == .next_err) {
        var rows: std.ArrayList(ValueId) = .empty;
        var acts: std.ArrayList(u32) = .empty;
        defer rows.deinit(env.gpa);
        defer acts.deinit(env.gpa);
        for (0..env.actions.items.len) |ai| {
            ck.expand_replay_action(@intCast(ai), last_row, &rows, &acts) catch |err| {
                return ck.spec_eval_failure(err, "", no_parent, null, -1);
            };
        }
        return .{ .status = .runtime_error, .message = try ck.gpa.dupe(u8, "Next err.") };
    }
    const ch = extra.?;
    if (bf.kind == .constraint_err) {
        if (try check_constraint_err_meta(ck, last_row, ch, bf.ai)) |f| return f;
    }
    return check_inv_and_act_meta(ck, bf, last_row, ch);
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
    canon_shards: [max_general_workers]CanonShard = @splat(.{}),
    trace_shards: [max_general_workers]TraceShard = @splat(.{}),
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
        for (self.canon_shards[0..self.wcount]) |*sh| sh.deinit(gpa);
        for (self.trace_shards[0..self.wcount]) |*sh| sh.deinit(gpa, self.stride);
        self.visited.deinit(gpa);
        gpa.destroy(self);
    }

    pub inline fn get_canon(self: *const RelaxedCtx, cid: u32) *CanonState {
        return self.canon_shards[id_wid(cid)].items.get_var_acq(id_slot(cid));
    }
    pub inline fn get_trace(self: *const RelaxedCtx, sid: u32) *const TraceNode {
        return self.trace_shards[id_wid(sid)].nodes.get_acq(id_slot(sid));
    }
    pub inline fn get_row(self: *const RelaxedCtx, sid: u32) []const LeafId {
        return self.trace_shards[id_wid(sid)].rows.get_row_acq(id_slot(sid), self.stride);
    }

    fn seed_prev_fp(
        self: *RelaxedCtx,
        fp: Fp128,
        idx: *usize,
    ) (error{ OutOfMemory, LeafTableFull })!void {
        const wid: u6 = @intCast(idx.* % self.wcount);
        idx.* += 1;
        const cid = try self.canon_shards[wid].append(self.ck.gpa, wid, .{
            .fp = fp,
            .acc = .zero,
            .depth = 0,
            .parent_cid = no_parent,
            .last_gen = .init(0),
            .flags = .init(flag_prev_expanded),
        }, &self.slab_rss);
        self.visited.place_empty(fp, cid);
    }

    pub fn seed_from_checker(self: *RelaxedCtx, level_end: u32, lvl: u32) !void {
        const ck = self.ck;
        assert(level_end > ck.head);
        assert(ck.frontier != null);
        assert(ck.head == ck.frontier.?.first);
        assert(ck.frontier.?.next_packed.items.len == 0);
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
            const cid = self.visited.lookup(fp, self.canon_shards[0..self.wcount]).?;
            const cs = self.get_canon(cid);
            cs.acc = acc;
            cs.depth = lvl;
            cs.parent_cid = no_parent;
            cs.flags.raw = 0;
            const wid: u6 = @intCast((sid - ck.head) % self.wcount);
            const rsid = try self.trace_shards[wid].append(ck.gpa, wid, .{
                .parent_sid = no_parent,
                .orig_sid = sid,
                .parent_act = -1,
                .depth = lvl,
                .cidx = cid,
            }, cur, &self.slab_rss);
            try self.deques[0][wid].push(.{ .sid = rsid, .depth = lvl });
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

pub fn mat_promote(ck: *Checker, slots: []const LeafId, out: *std.ArrayList(ValueId)) !void {
    assert(slots.len == ck.packed_schema.total_slots);
    var mat_buf: [packed_row.max_vars]ValueId = undefined;
    const rv = @import("general_bfs_dispatch.zig").materialize_row_buf(
        &ck.packed_schema,
        &ck.packed_leaves,
        null,
        &ck.env.pool,
        slots,
        &mat_buf,
    ) catch return error.OutOfMemory;
    try out.ensureUnusedCapacity(ck.gpa, rv.len);
    for (rv) |v| out.appendAssumeCapacity(ck.env.pool.promote(v) catch return error.OutOfMemory);
}
