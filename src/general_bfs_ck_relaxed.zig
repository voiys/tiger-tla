//! Auto relaxed-level BFS (in-pool level-stepped Chase-Lev), barrier growth, shortest-CE replay.
//! Zero mutexes, zero `@import("ast.zig")`.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const chase_lev = @import("chase_lev_deque.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const grc = @import("general_bfs_ck_relaxed_ce.zig");
const packed_row = @import("packed_row.zig");
const pr_shard = @import("packed_row_leaf_shard.zig");
const value = @import("value.zig");
const Fp128 = value.Fp128;
const LeafId = packed_row.LeafId;
const no_parent = fpset_mod.no_parent;
const max_general_workers = fpset_mod.max_general_workers;
const grs = @import("general_bfs_ck_relaxed_store.zig");
const gb_common = @import("general_bfs_common.zig");
const Checker = @import("general_bfs_checker.zig").Checker;
const GeneralWorkerPool = @import("general_bfs_pool.zig").GeneralWorkerPool;
const Failure = @import("general_bfs_sym_util.zig").Failure;
const GeneralWorker = @import("general_bfs_worker.zig").GeneralWorker;
const BfsError = @import("general_bfs.zig").BfsError;
const Ctx = grs.RelaxedCtx;

const ExpState = struct {
    ctx: *Ctx,
    w: *GeneralWorker,
    wid: u6,
    item: chase_lev.Item,
    cur_slots: []const LeafId,
    cur_acc: Fp128,
    local_fp_ins: *u32,
};

inline fn signal(
    flag: *std.atomic.Value(bool),
    stop: *std.atomic.Value(bool),
    out: grs.ExpandOutcome,
) grs.ExpandOutcome {
    flag.store(true, .release);
    stop.store(true, .release);
    return out;
}

inline fn fail_oom(ctx: *Ctx) grs.ExpandOutcome {
    return signal(&ctx.oom_flag, &ctx.abort_flag, .aborted);
}

inline fn clear_leaf_full(w: *GeneralWorker) void {
    w.had_leaf_index_full = false;
    if (w.packed_mismatch_mask == 0) w.packed_shape_mismatch = false;
}

inline fn check_need_serial(ctx: *Ctx, w: *GeneralWorker) ?grs.ExpandOutcome {
    if (!w.env.pool.need_serial) return null;
    return signal(&ctx.need_serial_flag, &ctx.abort_flag, .aborted);
}

inline fn publish_partial_gen(cs: *grs.CanonState, processed_gen: u32) void {
    grs.st_mono(u32, &cs.last_gen, @max(cs.last_gen.raw, processed_gen));
}

fn promote_row(
    ctx: *Ctx,
    w: *GeneralWorker,
    src: []const LeafId,
    dst: []LeafId,
) grs.ExpandOutcome {
    assert(src.len == dst.len);
    const ck = ctx.ck;
    const raw = &ck.packed_schema.slot_is_raw;
    for (src, 0..) |lid, si| {
        if (raw[si] or packed_row.is_base_leaf(lid)) {
            dst[si] = lid;
            continue;
        }
        const glid = if (packed_row.is_ephem_leaf(lid))
            (w.promote_ephem_leaf(ck, lid) catch return fail_oom(ctx)) orelse {
                if (w.had_leaf_index_full) {
                    clear_leaf_full(w);
                    return signal(&ctx.leaf_grow_flag, &ctx.pause_flag, .paused);
                }
                return signal(&ctx.need_serial_flag, &ctx.abort_flag, .aborted);
            }
        else
            lid;
        dst[si] = glid;
        if (packed_row.is_shard_leaf(glid)) {
            ck.packed_leaves.mark_var_atomic(glid, ck.packed_schema.slot_var_idx[si]);
        }
    }
    return .done;
}

fn record_child_fail(
    es: ExpState,
    kind: grs.FailKind,
    ai: i32,
    t_slots: []const LeafId,
    prom_buf: []LeafId,
    visited: bool,
    in_model: bool,
) grs.ExpandOutcome {
    assert(es.wid < es.ctx.wcount);
    const pr = promote_row(es.ctx, es.w, t_slots, prom_buf);
    if (pr != .done) return pr;
    const d_v = es.ctx.cur_depth + 1;
    es.ctx.record_fail(es.wid, d_v, kind, es.item.sid, ai, prom_buf, visited, in_model);
    return .done;
}

fn enqueue_new_child(
    ctx: *Ctx,
    wid: u6,
    cid: u32,
    prom: []const LeafId,
    acc: Fp128,
) grs.ExpandOutcome {
    assert(wid < ctx.wcount);
    const ridx = ctx.banks[1 - ctx.cur_bank][wid].append(
        ctx.ck.gpa,
        prom,
        acc,
        &ctx.slab_rss,
    ) catch |e| return if (e == error.LeafTableFull)
        signal(&ctx.leaf_full_flag, &ctx.abort_flag, .aborted)
    else
        fail_oom(ctx);
    const row_id = grs.make_id(wid, @intCast(ridx));
    ctx.deques[1 - ctx.cur_bank][wid].push(.{ .sid = cid, .depth = row_id }) catch
        return fail_oom(ctx);
    _ = ctx.next_count.fetchAdd(1, .monotonic);
    return .done;
}

fn insert_new_child(
    es: ExpState,
    sk: GeneralWorker.PackedBatchItem,
    t_slots: []const LeafId,
    ai: i32,
    prom: []LeafId,
    child_failed: *bool,
) grs.ExpandOutcome {
    const ctx = es.ctx;
    const d_new = ctx.cur_depth + 1;
    if (d_new >= ctx.min_fail_depth.load(.acquire)) {
        child_failed.* = true;
        return .done;
    }
    const pr = promote_row(ctx, es.w, t_slots, prom);
    if (pr != .done) return pr;
    const ins = ctx.visited.get_or_insert(
        ctx.ck.gpa,
        sk.key.fp,
        d_new,
        es.item.sid,
        ai,
        es.wid,
        ctx.wcount,
        es.local_fp_ins,
        ctx.canon_shards,
        &ctx.slab_rss,
    ) catch |err| return switch (err) {
        error.IndexFull => signal(&ctx.table_grow_flag, &ctx.pause_flag, .paused),
        error.LeafTableFull => signal(&ctx.leaf_full_flag, &ctx.abort_flag, .aborted),
        error.OutOfMemory => fail_oom(ctx),
    };
    if (!ins.is_new) return .done;
    _ = ctx.get_canon(es.item.sid).out_deg.fetchAdd(1, .monotonic);
    return enqueue_new_child(ctx, es.wid, ins.cid, prom, sk.key.acc);
}

fn handle_child(
    es: ExpState,
    t_slots: []const LeafId,
    ai: i32,
    child_failed: *bool,
) grs.ExpandOutcome {
    const ctx = es.ctx;
    const ck = ctx.ck;
    const w = es.w;
    assert(ctx.get_canon(es.item.sid).depth() == ctx.cur_depth);
    assert(es.cur_slots.len == ctx.stride);
    assert(t_slots.len == ctx.stride);
    var prom_arr: [packed_row.max_flat_slots]LeafId = undefined;
    const prom = prom_arr[0..ctx.stride];
    const sk = w.compute_packed_succ_key(ck, 0, es.cur_slots, t_slots, es.cur_acc) catch
        return fail_oom(ctx);
    if (check_need_serial(ctx, w)) |o| return o;
    const in_m_opt = w.check_constraints_packed(ck, es.cur_slots, t_slots, sk.cm, sk.dmask) catch
        return fail_oom(ctx);
    if (check_need_serial(ctx, w)) |o| return o;
    const in_m = in_m_opt orelse {
        child_failed.* = true;
        return record_child_fail(es, .constraint_err, ai, t_slots, prom, false, true);
    };
    const seen = if (in_m) ctx.visited.lookup(sk.key.fp, ctx.canon_shards) else null;
    if (seen != null and ck.env.implied_actions.items.len == 0) return .done;
    const ok = w.check_succ_preds_packed(
        ck,
        es.cur_slots,
        t_slots,
        sk.cm,
        sk.dmask,
        seen == null,
    ) catch return fail_oom(ctx);
    if (check_need_serial(ctx, w)) |o| return o;
    if (!ok) {
        const prior = seen != null and ctx.get_canon(seen.?).depth() <= ctx.cur_depth;
        child_failed.* = true;
        return record_child_fail(es, .inv_or_act, ai, t_slots, prom, prior, in_m);
    }
    if (!in_m or seen != null) return .done;
    return insert_new_child(es, sk, t_slots, ai, prom, child_failed);
}

fn hydrate_cur_shard_leaves(
    ck: *const Checker,
    w: *GeneralWorker,
    cur_slots: []const LeafId,
) error{OutOfMemory}!void {
    const sh = ck.packed_leaves.sharded orelse return;
    const raw = &ck.packed_schema.slot_is_raw;
    for (cur_slots, 0..) |lid, si| {
        if (raw[si] or !packed_row.is_shard_leaf(lid)) continue;
        if (ck.packed_leaves.shard_val_or_none(lid) != value.none) continue;
        if (w.leaf_buf.find_live_shard(lid) != null) continue;
        const shard = &sh.shards[packed_row.leaf_shard_id(lid)];
        const e = shard.get_acq(packed_row.leaf_shard_slot(lid));
        const vid = pr_shard.materialize_shard_to_scratch(
            w.gpa,
            &w.env.pool,
            &shard.nodes,
            e.node_root,
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        try w.leaf_buf.record_live_shard(w.gpa, lid, vid);
    }
}

fn expand_item(ctx: *Ctx, wid: u6, item: chase_lev.Item, local_fp_ins: *u32) grs.ExpandOutcome {
    assert(wid < ctx.wcount);
    const ck = ctx.ck;
    const w = &ctx.pool.workers[wid];
    w.leaf_buf.next_parent();
    var clean_ok = false;
    defer {
        w.leaf_buf.clear_ephem();
        if (clean_ok) gb_common.maybe_reset_packed_scratch_env(w.env) else w.env.reset_scratch();
    }
    @memcpy(w.cur_slots_buf[0..ctx.stride], ctx.get_row(item.depth));
    const cur_slots = w.cur_slots_buf[0..ctx.stride];
    hydrate_cur_shard_leaves(ck, w, cur_slots) catch return fail_oom(ctx);
    const cur_acc = ctx.get_acc(item.depth);
    value.truncate_list(&w.packed_rows, 0);
    value.truncate_list(&w.acts, 0);
    w.stutter_count = 0;
    const exp_ok = w.expand_actions_packed(ck, cur_slots) catch |err| blk: {
        if (err == error.OutOfMemory) return fail_oom(ctx);
        break :blk false;
    };
    if (w.had_leaf_index_full) {
        clear_leaf_full(w);
        return signal(&ctx.leaf_grow_flag, &ctx.pause_flag, .paused);
    }
    if (w.packed_shape_mismatch) {
        _ = ctx.mismatch_var_lo.fetchOr(@truncate(w.packed_mismatch_mask), .acq_rel);
        _ = ctx.mismatch_var_hi.fetchOr(@truncate(w.packed_mismatch_mask >> 32), .acq_rel);
        return signal(&ctx.shape_mismatch_flag, &ctx.abort_flag, .aborted);
    }
    if (check_need_serial(ctx, w)) |o| return o;
    if (!exp_ok) {
        ctx.record_fail(wid, ctx.cur_depth, .next_err, item.sid, -1, null, false, true);
        return .done;
    }
    if (w.acts.items.len + w.stutter_count == 0 and ctx.deadlock) {
        ctx.record_fail(wid, ctx.cur_depth, .deadlock, item.sid, -1, null, false, true);
        clean_ok = true;
        return .done;
    }
    if (ctx.cur_depth + 1 >= ctx.min_fail_depth.load(.acquire)) {
        clean_ok = true;
        return .done;
    }
    const res = expand_children(.{
        .ctx = ctx,
        .w = w,
        .wid = wid,
        .item = item,
        .cur_slots = cur_slots,
        .cur_acc = cur_acc,
        .local_fp_ins = local_fp_ins,
    });
    if (res == .done) clean_ok = true;
    return res;
}

fn early_child_exit(ctx: *Ctx) ?grs.ExpandOutcome {
    if (ctx.abort_flag.load(.acquire)) return .aborted;
    if (ctx.pause_flag.load(.acquire)) return .paused;
    if (ctx.stop_flag.load(.acquire)) return .done;
    if (ctx.cur_depth + 1 >= ctx.min_fail_depth.load(.acquire)) return .done;
    return null;
}

fn expand_children(es: ExpState) grs.ExpandOutcome {
    const ctx = es.ctx;
    const cs = ctx.get_canon(es.item.sid);
    var processed_gen: u32 = 0;
    var parent_failed = false;
    for (es.w.acts.items, 0..) |ai_u, k| {
        if (early_child_exit(ctx)) |o| {
            publish_partial_gen(cs, processed_gen);
            return o;
        }
        const t_slots = es.w.packed_rows.items[k * ctx.stride ..][0..ctx.stride];
        var child_failed = false;
        const res = handle_child(es, t_slots, @intCast(ai_u), &child_failed);
        if (res != .done) {
            publish_partial_gen(cs, processed_gen);
            return res;
        }
        processed_gen += 1;
        if (child_failed) parent_failed = true;
    }
    if (parent_failed) {
        publish_partial_gen(cs, processed_gen);
        return .done;
    }
    const w = es.w;
    const gen = @as(u32, @intCast(w.acts.items.len)) + w.stutter_count + w.env.cdot_extra_generated;
    grs.st_mono(u32, &cs.last_gen, gen);
    const prev_flags = cs.depth_flags.fetchOr(grs.flag_expanded, .release);
    assert((prev_flags & grs.flag_expanded) == 0);
    return .done;
}

fn pop_or_steal(ctx: *grs.RelaxedCtx, wid: u32, saw_abort: *bool) ?chase_lev.Item {
    assert(wid < ctx.wcount);
    const cur_dqs = ctx.deques[ctx.cur_bank];
    saw_abort.* = false;
    if (cur_dqs[wid].pop()) |it| return it;
    var off: u32 = 1;
    while (off < ctx.wcount) : (off += 1) {
        const victim = (wid + off) % ctx.wcount;
        switch (cur_dqs[victim].steal()) {
            .item => |it| return it,
            .abort => saw_abort.* = true,
            .empty => {},
        }
    }
    return null;
}

fn run_cb(ptr: *anyopaque, id: u32) void {
    const ctx: *grs.RelaxedCtx = @ptrCast(@alignCast(ptr));
    run_worker(ctx, id);
}

inline fn check_stop_req(ctx: *grs.RelaxedCtx) bool {
    if (ctx.stop_flag.load(.acquire)) return true;
    if (!@atomicLoad(bool, &ctx.ck.env.ctx.stop_requested, .acquire)) return false;
    ctx.stop_flag.store(true, .release);
    return true;
}

fn drain_level_worker(ctx: *grs.RelaxedCtx, wid: u6, id: u32, local_fp_ins: *u32) void {
    assert(id < ctx.wcount);
    if (ctx.abort_flag.load(.acquire) or ctx.pause_flag.load(.acquire)) return;
    if (check_stop_req(ctx)) return;
    if (ctx.pending_items[id]) |pitem| {
        ctx.pending_items[id] = null;
        if (ctx.cur_depth >= ctx.min_fail_depth.load(.acquire)) {
            _ = ctx.in_flight.fetchSub(1, .acq_rel);
        } else if (!dispatch_item(ctx, wid, id, pitem, local_fp_ins)) {
            return;
        }
    }
    var idle_spins: u32 = 0;
    while (true) {
        if (ctx.abort_flag.load(.acquire) or ctx.pause_flag.load(.acquire)) return;
        if (check_stop_req(ctx) or ctx.in_flight.load(.acquire) == 0) return;
        var saw_abort = false;
        const item = pop_or_steal(ctx, id, &saw_abort) orelse {
            if (saw_abort) {
                idle_spins = 0;
            } else if (idle_spins < 64) {
                std.atomic.spinLoopHint();
                idle_spins += 1;
            } else {
                std.Thread.yield() catch std.atomic.spinLoopHint();
            }
            continue;
        };
        idle_spins = 0;
        if (ctx.pause_flag.load(.acquire) or ctx.stop_flag.load(.acquire)) {
            ctx.pending_items[id] = item;
            return;
        }
        assert(ctx.get_canon(item.sid).depth() == ctx.cur_depth);
        if (ctx.cur_depth >= ctx.min_fail_depth.load(.acquire)) {
            _ = ctx.in_flight.fetchSub(1, .acq_rel);
            continue;
        }
        if (!dispatch_item(ctx, wid, id, item, local_fp_ins)) return;
    }
}

fn promote_and_sync_workers(ctx: *grs.RelaxedCtx) bool {
    assert(ctx.pool.workers.len == ctx.wcount);
    if (!ctx.ck.packed_leaves.has_unpromoted_shards()) return true;
    ctx.ck.packed_leaves.promote_new_shard_leaves(ctx.ck.gpa, &ctx.ck.env.pool) catch |err| {
        if (err == error.OutOfMemory) {
            ctx.oom_flag.store(true, .release);
        } else {
            ctx.need_serial_flag.store(true, .release);
        }
        ctx.abort_flag.store(true, .release);
        ctx.level_done_flag.store(true, .monotonic);
        return false;
    };
    for (ctx.pool.workers[0..ctx.wcount]) |*w| {
        w.env.pool.sync_worker(&ctx.ck.env.pool, null) catch {
            ctx.oom_flag.store(true, .release);
            ctx.abort_flag.store(true, .release);
            ctx.level_done_flag.store(true, .monotonic);
            return false;
        };
    }
    return true;
}

fn finish_level_barrier(ctx: *grs.RelaxedCtx) void {
    assert(ctx.wcount >= 1);
    if (@atomicLoad(bool, &ctx.ck.env.ctx.stop_requested, .acquire)) {
        ctx.stop_flag.store(true, .release);
    }
    if (ctx.abort_flag.load(.monotonic) or ctx.pause_flag.load(.monotonic) or
        ctx.stop_flag.load(.monotonic))
    {
        ctx.level_done_flag.store(true, .monotonic);
        return;
    }
    assert(ctx.in_flight.load(.monotonic) == 0);
    const nxt = ctx.next_count.load(.monotonic);
    const mfd = ctx.min_fail_depth.load(.monotonic);
    if (nxt == 0 or mfd <= ctx.cur_depth + 1) {
        ctx.level_done_flag.store(true, .monotonic);
        return;
    }
    if (!promote_and_sync_workers(ctx)) return;
    const old_bank = ctx.cur_bank;
    ctx.cur_bank = 1 - old_bank;
    ctx.cur_depth += 1;
    for (ctx.banks[old_bank][0..ctx.wcount]) |*b| {
        b.deinit(ctx.ck.gpa, ctx.stride, &ctx.slab_rss);
    }
    ctx.in_flight.store(nxt, .monotonic);
    ctx.next_count.store(0, .monotonic);
    ctx.level_done_flag.store(false, .monotonic);
}

fn run_worker(ctx: *grs.RelaxedCtx, id: u32) void {
    assert(id < ctx.wcount);
    const wid: u6 = @intCast(id);
    const w = &ctx.pool.workers[id];
    var local_fp_ins: u32 = 0;
    defer {
        ctx.visited.flush_local_ins(&local_fp_ins);
        ctx.ck.packed_leaves.flush_worker_leaf_ins(&w.local_leaf_ins);
        w.env.reset_scratch();
    }
    while (true) {
        drain_level_worker(ctx, wid, id, &local_fp_ins);
        ctx.visited.flush_local_ins(&local_fp_ins);
        ctx.ck.packed_leaves.flush_worker_leaf_ins(&w.local_leaf_ins);
        w.env.reset_scratch();
        ctx.barrier.wait();
        if (id == 0) finish_level_barrier(ctx);
        ctx.barrier.wait();
        if (ctx.level_done_flag.load(.monotonic)) return;
    }
}

inline fn dispatch_item(
    ctx: *grs.RelaxedCtx,
    wid: u6,
    id: u32,
    item: chase_lev.Item,
    local_fp_ins: *u32,
) bool {
    return switch (expand_item(ctx, wid, item, local_fp_ins)) {
        .done => blk: {
            _ = ctx.in_flight.fetchSub(1, .acq_rel);
            break :blk true;
        },
        .paused => blk: {
            ctx.pending_items[id] = item;
            break :blk false;
        },
        .aborted => false,
    };
}

fn sync_relaxed_stats(
    ck: *Checker,
    ctx: *const Ctx,
    has_fail: bool,
    fail_depth: u32,
) BfsError!u32 {
    const gpa = ck.gpa;
    var total_canon: u32 = 0;
    var max_depth: u32 = ck.depth;
    for (ctx.canon_shards) |*sh| {
        total_canon += sh.len.raw;
        for (0..sh.len.raw) |i| {
            const e = sh.items.get_acq(@intCast(i));
            const flags = e.flags_raw();
            if ((flags & grs.flag_prev_expanded) != 0) continue;
            const d = e.depth();
            if (d != no_parent and d > max_depth) max_depth = d;
            ck.generated += e.last_gen.raw;
            if ((flags & grs.flag_expanded) == 0) continue;
            try dispatch_mod.tally_outdegree(
                gpa,
                &ck.outdeg,
                &ck.outdeg_count,
                &ck.outdeg_sum,
                e.out_deg.raw,
            );
        }
    }
    assert(total_canon >= ctx.prev_distinct);
    ck.total_distinct = total_canon;
    assert(ck.total_distinct <= ck.generated or ck.generated == 0);
    ck.head = if (has_fail) ck.outdeg_count else total_canon;
    ck.depth = if (has_fail) fail_depth else max_depth;
    ck.fps.table_grows += ctx.visited.table_grows;
    ck.fps.compact_bytes = @as(u64, ctx.visited.idx.buckets.len) * @sizeOf(grs.RelaxedFpBucket);
    return total_canon - ctx.prev_distinct;
}

fn finish_relaxed_run(
    self: *Checker,
    ctx: *Ctx,
    ctx_alive: *bool,
) BfsError!?Failure {
    const stopped = ctx.stop_flag.load(.acquire);
    var best: ?grs.RelaxedFail = null;
    if (!stopped) for (ctx.best_fails) |f_opt| {
        if (f_opt) |f| if (best == null or grs.fail_better(f, best.?)) {
            best = f;
        };
    };
    const fail_depth: u32 = if (best) |bf| bf.report_depth() else 0;
    var out_fail: ?Failure = if (best) |bf| try grc.reconstruct_failure(self, ctx, bf) else null;
    errdefer if (out_fail) |*f| grc.free_failure(self.gpa, f);
    const added = try sync_relaxed_stats(self, ctx, best != null, fail_depth);
    ctx.deinit();
    ctx_alive.* = false;
    if (added > 0) {
        try self.parent.appendNTimes(self.gpa, no_parent, added);
        try self.step.appendNTimes(self.gpa, 0, added);
    }
    return out_fail;
}

fn handle_pause(ck: *Checker, ctx: *grs.RelaxedCtx, wcount: u32) BfsError!bool {
    assert(wcount >= 1);
    if (ctx.leaf_grow_flag.load(.acquire)) {
        ck.packed_leaves.promote_new_shard_leaves(ck.gpa, &ck.env.pool) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        };
        if (!try ck.packed_leaves.grow_sharded_index(ck.gpa, wcount)) return false;
        for (ctx.pool.workers) |*w| {
            clear_leaf_full(w);
            try w.env.pool.sync_worker(&ck.env.pool, null);
        }
        ctx.leaf_grow_flag.store(false, .monotonic);
    }
    if (ctx.table_grow_flag.load(.acquire)) {
        if (!try ctx.visited.grow_from_buckets(ck.gpa, ctx.canon_shards, wcount)) return false;
        ctx.table_grow_flag.store(false, .monotonic);
    }
    ctx.pause_flag.store(false, .monotonic);
    ctx.level_done_flag.store(false, .monotonic);
    return true;
}

fn drain_relaxed_pool(self: *Checker, pool: *GeneralWorkerPool, ctx: *Ctx, wcount: u32) !bool {
    var grow_retries: u32 = 0;
    while (true) {
        pool.team.dispatch(@ptrCast(ctx), run_cb);
        self.packed_leaves.finish_sharded_parallel();
        ctx.visited.idx.size = ctx.visited.idx.atomic_size.load(.acquire);
        if (ctx.oom_flag.load(.acquire)) return error.OutOfMemory;
        if (ctx.abort_flag.load(.acquire)) {
            if (ctx.shape_mismatch_flag.load(.acquire)) {
                self.packed_mismatch_mask |= @as(u64, ctx.mismatch_var_lo.load(.acquire)) |
                    (@as(u64, ctx.mismatch_var_hi.load(.acquire)) << 32);
            }
            self.fold_worker_interp_steps(pool);
            self.need_restart_unpacked = true;
            return false;
        }
        if (ctx.stop_flag.load(.acquire) or !ctx.pause_flag.load(.acquire)) return true;
        grow_retries += 1;
        if (grow_retries > 24 or !try handle_pause(self, ctx, wcount)) {
            self.need_restart_unpacked = true;
            return false;
        }
    }
}

pub fn run_relaxed_bfs(
    self: *Checker,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?Failure {
    return run_relaxed_bfs_opts(self, level_end, lvl, deadlock, null);
}

fn prepare_relaxed_pool(self: *Checker, wcount: u32, level_end: u32) BfsError!?*GeneralWorkerPool {
    if (self.worker_pool == null) {
        self.worker_pool = try GeneralWorkerPool.create(self.gpa, self, wcount);
    }
    const pool = self.worker_pool.?;
    try pool.ensure_threads();
    assert(pool.team.worker_count == wcount);
    if (!try self.sync_leaf_range_cache()) return null;
    const exp_new = @max(@as(u64, level_end - self.head) * 4, 4096);
    try self.packed_leaves.ensure_sharded(self.gpa, wcount, exp_new);
    for (pool.workers, 0..) |*w, wi| {
        w.reset_level();
        w.shard_id = @intCast(wi);
        w.worker_count = wcount;
        try w.env.sync_worker(self.env, null);
    }
    return pool;
}

pub fn run_relaxed_bfs_opts(
    self: *Checker,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
    min_keys_override: ?u64,
) BfsError!?Failure {
    if (comptime !grs.can_atomic64) {
        self.need_restart_unpacked = true;
        return null;
    }
    assert(self.packed_active);
    assert(!self.record);
    assert(!self.dense_active);
    assert(level_end > self.head);
    const wcount: u32 = @min(self.opts.workers, max_general_workers);
    if (comptime build_options.enable_jit) {
        if (self.live_obs == null and !self.active_jit_tried() and
            (self.count() >= gb_common.relaxed_min_states or
                self.vm.interp_steps >= gb_common.relaxed_min_vm_steps))
        {
            const pc = &self.packed_code;
            try pc.ensure_jit(self.gpa, &self.env.compiled, &self.env.pool, &self.packed_schema);
        }
    }
    const pool = (try prepare_relaxed_pool(self, wcount, level_end)) orelse {
        self.need_restart_unpacked = true;
        return null;
    };
    const ctx = try grs.RelaxedCtx.create(self, pool, wcount, deadlock, min_keys_override);
    var ctx_alive = true;
    defer if (ctx_alive) ctx.deinit();
    ctx.seed_from_checker(level_end, lvl) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.need_restart_unpacked = true;
        return null;
    };
    const old_grows = self.fps.table_grows + self.fast_fps.table_grows;
    if (self.fast_fps_active) {
        self.fast_fps.deinit(self.gpa);
        self.fast_fps_active = false;
    }
    self.fps.deinit(self.gpa);
    self.fps.table_grows = old_grows;
    self.mem.set_usage(.seen, 0);
    if (!try drain_relaxed_pool(self, pool, ctx, wcount)) return null;
    self.fold_worker_interp_steps(pool);
    self.packed_leaves.promote_new_shard_leaves(self.gpa, &self.env.pool) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        self.need_restart_unpacked = true;
        return null;
    };
    return finish_relaxed_run(self, ctx, &ctx_alive);
}
