//! Auto relaxed-level BFS (in-pool level-stepped Chase-Lev), barrier growth, shortest-CE replay.
//! Zero mutexes, zero `@import("ast.zig")`.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const chase_lev = @import("chase_lev_deque.zig");
const dispatch_mod = @import("general_bfs_dispatch.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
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
    tn: *const grs.TraceNode,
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
    parent_sid: u32,
    ai: i32,
    d_new: u32,
    cid: u32,
    prom: []const LeafId,
) grs.ExpandOutcome {
    assert(wid < ctx.wcount);
    assert(d_new == ctx.cur_depth + 1);
    const node: grs.TraceNode = .{
        .parent_sid = parent_sid,
        .orig_sid = no_parent,
        .parent_act = ai,
        .depth = d_new,
        .cidx = cid,
    };
    const rsid = ctx.trace_shards[wid].append(ctx.ck.gpa, wid, node, prom, &ctx.slab_rss) catch |e|
        return if (e == error.LeafTableFull)
            signal(&ctx.leaf_full_flag, &ctx.abort_flag, .aborted)
        else
            fail_oom(ctx);
    ctx.deques[1 - ctx.cur_bank][wid].push(.{ .sid = rsid, .depth = d_new }) catch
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
    const d_new = es.item.depth + 1;
    assert(d_new == ctx.cur_depth + 1);
    if (d_new >= ctx.min_fail_depth.load(.acquire)) {
        child_failed.* = true;
        return .done;
    }
    const pr = promote_row(ctx, es.w, t_slots, prom);
    if (pr != .done) return pr;
    const sh = ctx.canon_shards[0..ctx.wcount];
    const ins = ctx.visited.get_or_insert(
        ctx.ck.gpa,
        sk.key.fp,
        sk.key.acc,
        d_new,
        es.tn.cidx,
        es.wid,
        ctx.wcount,
        es.local_fp_ins,
        sh,
        &ctx.slab_rss,
    ) catch |err| return switch (err) {
        error.IndexFull => signal(&ctx.table_grow_flag, &ctx.pause_flag, .paused),
        error.LeafTableFull => signal(&ctx.leaf_full_flag, &ctx.abort_flag, .aborted),
        error.OutOfMemory => fail_oom(ctx),
    };
    if (!ins.is_new) return .done;
    return enqueue_new_child(ctx, es.wid, es.item.sid, ai, d_new, ins.cid, prom);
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
    assert(es.item.depth + 1 == ctx.cur_depth + 1);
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
    const seen = if (in_m) ctx.visited.lookup(sk.key.fp, ctx.canon_shards[0..ctx.wcount]) else null;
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
        const prior = seen != null and ctx.get_canon(seen.?).depth <= ctx.cur_depth;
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
    const tn = ctx.get_trace(item.sid);
    @memcpy(w.cur_slots_buf[0..ctx.stride], ctx.get_row(item.sid));
    const cur_slots = w.cur_slots_buf[0..ctx.stride];
    hydrate_cur_shard_leaves(ck, w, cur_slots) catch return fail_oom(ctx);
    const cur_acc = ctx.get_canon(tn.cidx).acc;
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
        ctx.record_fail(wid, item.depth, .next_err, item.sid, -1, null, false, true);
        return .done;
    }
    if (w.acts.items.len + w.stutter_count == 0 and ctx.deadlock) {
        ctx.record_fail(wid, item.depth, .deadlock, item.sid, -1, null, false, true);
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
        .tn = tn,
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
    const cs = ctx.get_canon(es.tn.cidx);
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
    const prev_flags = cs.flags.fetchOr(grs.flag_expanded, .release);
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
        assert(item.depth == ctx.cur_depth);
        if (ctx.cur_depth >= ctx.min_fail_depth.load(.acquire)) {
            _ = ctx.in_flight.fetchSub(1, .acq_rel);
            continue;
        }
        if (!dispatch_item(ctx, wid, id, item, local_fp_ins)) return;
    }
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
    ctx.cur_bank = 1 - ctx.cur_bank;
    ctx.cur_depth += 1;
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
) BfsError!void {
    const gpa = ck.gpa;
    var outdeg_map: std.AutoHashMapUnmanaged(u32, u32) = .empty;
    defer outdeg_map.deinit(gpa);
    var total_canon: u32 = 0;
    var max_depth: u32 = ck.depth;
    for (ctx.canon_shards[0..ctx.wcount]) |*sh| {
        total_canon += sh.len.raw;
        for (0..sh.len.raw) |i| {
            const e = sh.items.get_acq(@intCast(i));
            if ((e.flags.raw & grs.flag_prev_expanded) != 0) continue;
            if (e.depth != no_parent and e.depth > max_depth) max_depth = e.depth;
            ck.generated += e.last_gen.raw;
            if (e.parent_cid != no_parent) {
                const gop = try outdeg_map.getOrPut(gpa, e.parent_cid);
                gop.value_ptr.* = if (gop.found_existing) gop.value_ptr.* + 1 else 1;
            }
        }
    }
    for (ctx.canon_shards[0..ctx.wcount], 0..) |*sh, wid| {
        for (0..sh.len.raw) |i| {
            const e = sh.items.get_acq(@intCast(i));
            if ((e.flags.raw & grs.flag_prev_expanded) != 0) continue;
            if ((e.flags.raw & grs.flag_expanded) == 0) continue;
            const deg = outdeg_map.get(grs.make_id(@intCast(wid), @intCast(i))) orelse 0;
            try dispatch_mod.tally_outdegree(
                gpa,
                &ck.outdeg,
                &ck.outdeg_count,
                &ck.outdeg_sum,
                deg,
            );
        }
    }
    assert(total_canon >= ctx.prev_distinct);
    const added = total_canon - ctx.prev_distinct;
    if (added > 0) {
        try ck.parent.appendNTimes(gpa, no_parent, added);
        try ck.step.appendNTimes(gpa, 0, added);
    }
    ck.total_distinct = total_canon;
    assert(ck.total_distinct <= ck.generated or ck.generated == 0);
    ck.head = if (has_fail) ck.outdeg_count else total_canon;
    ck.depth = if (has_fail) fail_depth else max_depth;
    ck.fps.table_grows += ctx.visited.table_grows;
    ck.fps.compact_bytes = @as(u64, ctx.visited.idx.buckets.len) * @sizeOf(grs.RelaxedFpBucket);
}

fn reconstruct_failure(ck: *Checker, ctx: *const Ctx, bf: grs.RelaxedFail) !Failure {
    const gpa = ck.gpa;
    const n = ck.n;
    var suffix: std.ArrayList(grs.TraceNode) = .empty;
    defer suffix.deinit(gpa);
    var cur_r_sids: std.ArrayList(u32) = .empty;
    defer cur_r_sids.deinit(gpa);
    var cur_sid = bf.sid;
    while (true) {
        const tn = ctx.get_trace(cur_sid);
        try suffix.append(gpa, tn.*);
        try cur_r_sids.append(gpa, cur_sid);
        if (tn.parent_sid == no_parent) break;
        cur_sid = tn.parent_sid;
    }
    std.mem.reverse(grs.TraceNode, suffix.items);
    std.mem.reverse(u32, cur_r_sids.items);
    var prefix: std.ArrayList(Checker.TraceStep) = .empty;
    defer prefix.deinit(gpa);
    var psid = suffix.items[0].orig_sid;
    while (psid != no_parent) {
        const rec = ck.get_trace_rec(psid) catch unreachable;
        try prefix.append(gpa, .{ .sid = psid, .ordinal = rec.ordinal, .step_act = rec.step_act });
        psid = rec.parent;
    }
    std.mem.reverse(Checker.TraceStep, prefix.items);
    var path: std.ArrayList(value.ValueId) = .empty;
    defer path.deinit(gpa);
    try path.ensureTotalCapacity(gpa, @as(usize, bf.d_v) * n);
    var actions: std.ArrayList(i32) = .empty;
    defer actions.deinit(gpa);
    try actions.ensureTotalCapacity(gpa, prefix.items.len + suffix.items.len);
    path.appendSliceAssumeCapacity(ck.states.items[@as(usize, prefix.items[0].sid) * n ..][0..n]);
    actions.appendAssumeCapacity(-1);
    var replay_arena: frontier_mod.ValueArena = .{};
    std.mem.swap(frontier_mod.ValueArena, &replay_arena, &ck.env.pool.arenas[1]);
    defer {
        ck.env.reset_scratch();
        std.mem.swap(frontier_mod.ValueArena, &replay_arena, &ck.env.pool.arenas[1]);
        frontier_mod.Frontier.release_arena(&replay_arena, ck.env.gpa);
    }
    ck.env.reset_scratch();
    try ck.trace_replay_steps(prefix.items, &path, &actions);
    for (suffix.items[1..], cur_r_sids.items[1..]) |tn, rsid| {
        try grs.mat_promote(ck, ctx.get_row(rsid), &path);
        actions.appendAssumeCapacity(tn.parent_act);
    }
    var extra_vals: std.ArrayList(value.ValueId) = .empty;
    defer extra_vals.deinit(gpa);
    if (bf.child_slots.len > 0) try grs.mat_promote(ck, bf.child_slots, &extra_vals);
    const last_row = path.items[path.items.len - n ..][0..n];
    const extra_opt: ?[]const value.ValueId =
        if (extra_vals.items.len > 0) extra_vals.items else null;
    var f = try grs.build_failure_meta(ck, bf, last_row, extra_opt);
    errdefer if (f.message) |m| gpa.free(m);
    errdefer if (f.name) |nm| gpa.free(nm);
    f.extra_row = extra_opt;
    f.extra_act = bf.ai;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try ck.emit_replayed_trace(&out, actions.items.len, path.items, actions.items, f);
    f.custom_trace = try out.toOwnedSlice(gpa);
    f.extra_row = null;
    f.trace_to = no_parent;
    return f;
}

fn handle_pause(ck: *Checker, ctx: *grs.RelaxedCtx, wcount: u32) BfsError!bool {
    assert(wcount >= 1);
    if (ctx.leaf_grow_flag.load(.acquire)) {
        ck.packed_leaves.promote_new_shard_leaves(ck.gpa, &ck.env.pool) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else false;
        };
        if (!try ck.packed_leaves.grow_sharded_index(ck.gpa, wcount)) return false;
        for (ctx.pool.workers) |*w| clear_leaf_full(w);
        ctx.leaf_grow_flag.store(false, .monotonic);
    }
    if (ctx.table_grow_flag.load(.acquire)) {
        const sh = ctx.canon_shards[0..wcount];
        if (!try ctx.visited.grow_from_shards(ck.gpa, sh, wcount)) return false;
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
    defer ctx.deinit();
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
    if (ctx.stop_flag.load(.acquire)) {
        try sync_relaxed_stats(self, ctx, false, 0);
        return null;
    }
    var best: ?grs.RelaxedFail = null;
    for (ctx.best_fails) |f_opt| {
        if (f_opt) |f| if (best == null or grs.fail_better(f, best.?)) {
            best = f;
        };
    }
    const fail_depth: u32 = if (best) |bf| bf.report_depth() else 0;
    try sync_relaxed_stats(self, ctx, best != null, fail_depth);
    if (best) |bf| return try reconstruct_failure(self, ctx, bf);
    return null;
}
