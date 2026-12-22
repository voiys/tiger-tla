//! Parallel init-state checking and packed init-row packing via `GeneralWorkerPool`.
//! Zero mutexes, zero `@import("ast.zig")`. Preserves exact `1w == Nw` determinism via dynamic
//! morsels and `min_fail_idx` (`fetchMin` `.acq_rel`/`.acquire`).
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const packed_row = @import("packed_row.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const no_parent = fpset_mod.no_parent;
const max_general_workers = fpset_mod.max_general_workers;

const gb_checker = @import("general_bfs_checker.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const gb_worker = @import("general_bfs_worker.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const Failure = gb_sym_util.Failure;
const GeneralWorker = gb_worker.GeneralWorker;

pub const parallel_init_min_rows: usize = 4096;
const check_chunk_sz: usize = 128;
const pack_chunk_sz: u32 = 256;

pub fn can_parallel_init(self: *const Checker, total: usize) bool {
    assert(self.metadata_valid());
    assert(self.n == self.env.var_count());
    if (comptime !build_options.enable_threads) return false;
    if (self.opts.workers <= 1 or total < parallel_init_min_rows) return false;
    if (!self.can_parallel_base() or self.has_symmetry() or self.env.view != null) return false;
    if (self.opts.continue_on_error or self.hooks != null) return false;
    if (self.disk_frontier_active() or self.fp_spill_limit > 0) return false;
    if (self.opts.exact_keys or self.env.loaded_trace_len > 0) return false;
    return true;
}

fn ensure_init_pool(
    self: *Checker,
    curr_arena: ?*const value.Arena,
) BfsError!*GeneralWorkerPool {
    assert(self.env.frozen);
    assert(self.opts.workers > 1);
    const wcount: u32 = @min(self.opts.workers, max_general_workers);
    if (self.worker_pool == null) {
        self.worker_pool = try GeneralWorkerPool.create(self.gpa, self, wcount);
    }
    const pool = self.worker_pool.?;
    try pool.ensure_threads();
    for (pool.workers) |*w| {
        try w.env.sync_worker(self.env, curr_arena);
        w.env.reset_scratch();
    }
    return pool;
}

fn job_cb(J: type) fn (*anyopaque, u32) void {
    return struct {
        fn call(ctx: *anyopaque, id: u32) void {
            const job: *J = @ptrCast(@alignCast(ctx));
            assert(id < job.pool.workers.len);
            const w = &job.pool.workers[id];
            defer {
                w.env.pool.need_serial = false;
                w.env.reset_scratch();
            }
            job.run_worker(w, id);
        }
    }.call;
}

const ParInitCheckJob = struct {
    ck: *const Checker,
    pool: *GeneralWorkerPool,
    rows: []const ValueId,
    total: usize,
    save_acc: bool,
    in_model: []bool,
    fps: []value.Fp128,
    accs: []value.Fp128,
    next_idx: std.atomic.Value(usize) align(64) = .init(0),
    min_fail_idx: std.atomic.Value(usize) align(64),
    oom_flag: std.atomic.Value(bool) align(64) = .init(false),

    fn run_worker(self: *ParInitCheckJob, w: *GeneralWorker, id: u32) void {
        _ = id;
        const n = self.ck.n;
        while (true) {
            if (self.oom_flag.load(.acquire)) return;
            const start = self.next_idx.fetchAdd(check_chunk_sz, .monotonic);
            if (start >= self.total or start >= self.min_fail_idx.load(.acquire)) return;
            const end = @min(self.total, start + check_chunk_sz);
            var k = start;
            while (k < end) : (k += 1) {
                if (k >= self.min_fail_idx.load(.acquire)) return;
                const r = self.rows[k * n ..][0..n];
                const ok = self.check_one(w, r, k) catch {
                    self.oom_flag.store(true, .release);
                    return;
                };
                w.env.reset_scratch();
                if (!ok) {
                    _ = self.min_fail_idx.fetchMin(k, .acq_rel);
                    return;
                }
            }
        }
    }

    fn check_one(
        self: *ParInitCheckJob,
        w: *GeneralWorker,
        r: []const ValueId,
        k: usize,
    ) error{OutOfMemory}!bool {
        assert(r.len == self.ck.n);
        assert(k < self.total);
        const env = w.env;
        const in_m = w.all_hold_compiled(
            env.constraints.items,
            env.compiled.constraints,
            r,
            null,
            null,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        if (env.pool.need_serial) return false;
        self.in_model[k] = in_m;
        if (in_m) {
            const key = w.fingerprint_full(self.ck, r, 0) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            if (env.pool.need_serial) return false;
            self.fps[k] = key.fp;
            if (self.save_acc) self.accs[k] = key.acc;
        }
        const bad_inv = w.any_false_compiled(
            env.invariants.items,
            env.compiled.invariants,
            r,
            null,
            null,
            null,
        ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else false;
        if (env.pool.need_serial or bad_inv) return false;
        for (env.implied_inits.items) |p| {
            const ok_p = env.eval_pred(p, r, null) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            if (env.pool.need_serial or !ok_p) return false;
        }
        return true;
    }
};

fn commit_checked_inits(
    self: *Checker,
    fail_idx: usize,
    save_acc: bool,
    in_model: []const bool,
    fps: []const value.Fp128,
    accs: []const value.Fp128,
) BfsError!?Failure {
    assert(fail_idx <= in_model.len);
    assert(fps.len == in_model.len);
    const n = self.n;
    var k: usize = 0;
    while (k < fail_idx) : (k += 1) {
        const r = self.rows.items[k * n ..][0..n];
        self.generated += 1;
        self.init_generated += 1;
        if (self.depth == 0) self.depth = 1;
        if (!in_model[k]) continue;
        const key: Checker.StateKey = .{
            .fp = fps[k],
            .acc = if (save_acc) accs[k] else .zero,
        };
        if ((try self.fps.put(self.gpa, key.fp, self.count())) != null) continue;
        const id = self.store_state(r, no_parent, 1, -1, 0, key) catch |err| switch (err) {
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
        if (self.record) try self.inits.append(self.gpa, id);
    }
    return null;
}

pub fn parallel_initial(self: *Checker, total: usize) BfsError!?Failure {
    assert(can_parallel_init(self, total));
    assert(total > 0);
    const gpa = self.gpa;
    const pool = try ensure_init_pool(self, &self.env.pool.arenas[1]);
    defer for (pool.workers) |*w| {
        w.env.pool.shared_curr = null;
        w.env.pool.curr_entries = 0;
    };
    const save_acc = self.can_delta_fp();
    const in_model = try gpa.alloc(bool, total);
    defer gpa.free(in_model);
    const fps = try gpa.alloc(value.Fp128, total);
    defer gpa.free(fps);
    const accs: []value.Fp128 = if (save_acc) try gpa.alloc(value.Fp128, total) else &.{};
    defer if (save_acc) gpa.free(accs);
    var job: ParInitCheckJob = .{
        .ck = self,
        .pool = pool,
        .rows = self.rows.items[0 .. total * self.n],
        .total = total,
        .save_acc = save_acc,
        .in_model = in_model,
        .fps = fps,
        .accs = accs,
        .min_fail_idx = .init(total),
    };
    pool.team.dispatch(@ptrCast(&job), job_cb(ParInitCheckJob));
    self.fold_worker_interp_steps(pool);
    if (job.oom_flag.load(.acquire)) return error.OutOfMemory;
    const fail_idx = job.min_fail_idx.load(.acquire);
    if (try commit_checked_inits(self, fail_idx, save_acc, in_model, fps, accs)) |f| return f;
    const n = self.n;
    var k = fail_idx;
    while (k < total) : (k += 1) {
        const r = self.rows.items[k * n ..][0..n];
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

const PackInternCtx = struct {
    w: *GeneralWorker,
    gpa: std.mem.Allocator,
};

fn pack_init_intern_cb(
    ctx_ptr: *anyopaque,
    pool: *value.ValuePool,
    vid: ValueId,
) packed_row.PackError!packed_row.LeafId {
    const ctx: *PackInternCtx = @ptrCast(@alignCast(ctx_ptr));
    assert(vid != value.none);
    assert(!value.ValuePool.is_scratch(vid));
    const vfp = pool.value_fp(vid) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.EvalFailed,
    };
    if (try ctx.w.leaf_buf.find_local(pool, &ctx.w.kept_arena, vid, vfp)) |lid| return lid;
    const lid = try ctx.w.leaf_buf.append_local(ctx.gpa, vid, vid, vfp);
    try ctx.w.leaf_buf.var_masks.append(ctx.gpa, 0);
    return lid;
}

const ParPackJob = struct {
    ck: *const Checker,
    pool: *GeneralWorkerPool,
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    dst: []packed_row.LeafId,
    n_inits: u32,
    num_chunks: u32,
    owners: []u16,
    next_chunk: std.atomic.Value(u32) align(64) = .init(0),
    fail_flag: std.atomic.Value(bool) align(64) = .init(false),
    oom_flag: std.atomic.Value(bool) align(64) = .init(false),

    fn run_worker(self: *ParPackJob, w: *GeneralWorker, id: u32) void {
        var ictx: PackInternCtx = .{ .w = w, .gpa = w.gpa };
        const interner: packed_row.LeafInterner = .{
            .ctx = @ptrCast(&ictx),
            .leaves = self.leaves,
            .intern_fn = pack_init_intern_cb,
        };
        while (true) {
            if (self.oom_flag.load(.acquire) or self.fail_flag.load(.acquire)) return;
            const cid = self.next_chunk.fetchAdd(1, .monotonic);
            if (cid >= self.num_chunks) return;
            self.owners[cid] = @intCast(id);
            const start: u32 = cid * pack_chunk_sz;
            const end: u32 = @min(self.n_inits, start + pack_chunk_sz);
            if (!self.pack_range(w, interner, start, end)) return;
        }
    }

    fn pack_range(
        self: *ParPackJob,
        w: *GeneralWorker,
        interner: packed_row.LeafInterner,
        start: u32,
        end: u32,
    ) bool {
        const schema = self.schema;
        const stride: usize = schema.total_slots;
        const n = self.ck.n;
        var i: u32 = start;
        while (i < end) : (i += 1) {
            const dst = self.dst[@as(usize, i) * stride ..][0..stride];
            const src = self.ck.states.items[@as(usize, i) * n ..][0..n];
            var vi: u16 = 0;
            while (vi < n) : (vi += 1) {
                const st = schema.var_slot_start[vi];
                const cnt = schema.var_slot_count[vi];
                packed_row.pack_node(
                    schema,
                    interner,
                    &w.env.pool,
                    schema.var_roots[vi],
                    src[vi],
                    dst[st..][0..cnt],
                ) catch |err| {
                    if (err == error.OutOfMemory) {
                        self.oom_flag.store(true, .release);
                    } else {
                        self.fail_flag.store(true, .release);
                    }
                    return false;
                };
                const vbit = @as(u64, 1) << @intCast(vi);
                var s: usize = st;
                while (s < st + cnt) : (s += 1) {
                    if (!schema.slot_is_raw[s]) {
                        const li = dst[s] & ~packed_row.local_leaf_bit;
                        w.leaf_buf.var_masks.items[li] |= vbit;
                    }
                }
            }
        }
        return true;
    }
};

fn merge_and_remap_init_leaves(
    self: *Checker,
    pool: *GeneralWorkerPool,
    schema: *const packed_row.PackedSchema,
    leaves: *packed_row.PackedLeafPool,
    dst: []packed_row.LeafId,
    owners: []const u16,
    n_inits: u32,
) BfsError!bool {
    const stride: usize = schema.total_slots;
    for (pool.workers) |*w| {
        const n_new = w.leaf_buf.vals.items.len;
        if (n_new == 0) continue;
        try w.leaf_buf.remap.resize(self.gpa, n_new);
        for (w.leaf_buf.vals.items, 0..) |pvid, li| {
            const glid = leaves.intern_perm(self.gpa, &self.env.pool, pvid) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else false;
            };
            leaves.mark_var_mask(glid, w.leaf_buf.var_masks.items[li]);
            w.leaf_buf.remap.items[li] = glid;
        }
    }
    const raw = &schema.slot_is_raw;
    for (owners, 0..) |wid, cid| {
        const remap = pool.workers[wid].leaf_buf.remap.items;
        const start: usize = cid * pack_chunk_sz;
        const end: usize = @min(n_inits, start + pack_chunk_sz);
        var i = start;
        while (i < end) : (i += 1) {
            const row = dst[i * stride ..][0..stride];
            for (row, 0..) |*lid, s| {
                if (!raw[s]) lid.* = remap[lid.* & ~packed_row.local_leaf_bit];
            }
        }
    }
    return true;
}

pub fn parallel_pack_init_rows(
    self: *Checker,
    schema: *const packed_row.PackedSchema,
    leaves: *packed_row.PackedLeafPool,
    dst_list: *std.ArrayList(packed_row.LeafId),
    n_inits: u32,
) BfsError!bool {
    assert(schema.active);
    assert(leaves.count() == 0);
    assert(can_parallel_init(self, n_inits));
    const stride: usize = schema.total_slots;
    try dst_list.resize(self.gpa, @as(usize, n_inits) * stride);
    const pool = try ensure_init_pool(self, &self.env.pool.arenas[1]);
    defer for (pool.workers) |*w| {
        w.env.pool.shared_curr = null;
        w.env.pool.curr_entries = 0;
    };
    for (pool.workers) |*w| w.leaf_buf.reset();
    defer for (pool.workers) |*w| w.leaf_buf.reset();
    const num_chunks: u32 = (n_inits + pack_chunk_sz - 1) / pack_chunk_sz;
    const owners = try self.gpa.alloc(u16, num_chunks);
    defer self.gpa.free(owners);
    @memset(owners, 0);
    var job: ParPackJob = .{
        .ck = self,
        .pool = pool,
        .schema = schema,
        .leaves = leaves,
        .dst = dst_list.items,
        .n_inits = n_inits,
        .num_chunks = num_chunks,
        .owners = owners,
    };
    pool.team.dispatch(@ptrCast(&job), job_cb(ParPackJob));
    if (job.oom_flag.load(.acquire)) return error.OutOfMemory;
    if (job.fail_flag.load(.acquire)) return false;
    return merge_and_remap_init_leaves(
        self,
        pool,
        schema,
        leaves,
        dst_list.items,
        owners,
        n_inits,
    );
}
