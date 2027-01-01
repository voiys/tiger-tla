//! Compact packed record-mode BFS: serial BFS loop and fallback/migration entry.
//!
//! Avoids promoting initial compound values into `arenas[0]`, reclaims `arenas[1]` immediately
//! after Init, and replaces `FpSet128` + `record_curr_accs` with a compact exact ID table.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const general_ir = @import("general_ir.zig");
const packed_row = @import("packed_row.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_ck_packed_serial = @import("general_bfs_ck_packed_serial.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_compact_fps_init = @import("general_bfs_compact_fps_init.zig");
const gb_compact_init = @import("general_bfs_compact_init.zig");
const gb_compact_par = @import("general_bfs_compact_par.zig");
const gb_compact_tbl = @import("general_bfs_compact_tbl.zig");
const gb_imp_eval = @import("general_bfs_imp_eval.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");

const BfsError = general_bfs.BfsError;
const Checker = gb_checker.Checker;
const CompactIdTable = gb_compact_tbl.CompactIdTable;
const CompactParRunner = gb_compact_par.CompactParRunner;
const Failure = gb_sym_util.Failure;
const LeafId = packed_row.LeafId;
const SharedEval = gb_shared_eval.SharedEval;
const maybe_reset_packed_scratch_env = gb_common.maybe_reset_packed_scratch_env;

pub const release_scratch_arena = gb_compact_init.release_scratch_arena;

pub const CompactRunOutcome = union(enum) {
    not_applicable,
    finished: Failure,
    delegated,
};

const SerialLevelOutcome = union(enum) {
    ok,
    finished: Failure,
    delegated,
};

pub fn can_try_compact_record(ck: *const Checker) BfsError!bool {
    assert(ck.metadata_valid());
    assert(ck.head == 0);
    // A monitor may require ordered expansion after seeing the initial tableau.
    if (ck.hooks) |h| if (h.on_init_done_fn != null) return false;
    if (ck.frontier != null or !ck.record or !ck.allow_packed_record) return false;
    if (ck.seed_rows != null or ck.env.init_preds.items.len == 0) return false;
    if (ck.env.actions.items.len == 0 or ck.env.loaded_trace_len > 0) return false;
    if (ck.env.constraints.items.len > 0 or ck.env.action_constraints.items.len > 0) return false;
    if (ck.env.possible.items.len > 0 or ck.env.view != null or ck.has_symmetry()) return false;
    if (ck.opts.dfid_depth > 0 or ck.opts.recover_dir != null) return false;
    if (ck.opts.capture_graph_max > 0 or ck.trace_log != null) return false;
    // Only a pure generator can be probed for the packed graph layout. Any
    // generator error is deferred behind the checks on its completed prefix.
    const or_oom = @import("eval_cold.zig").or_oom;
    if (!(try or_oom(ck.env.init_probe_safe()) orelse false)) return false;
    return ck.can_init_packed();
}

pub fn try_run_compact_record(ck: *Checker) BfsError!CompactRunOutcome {
    assert(ck.metadata_valid());
    assert(!ck.packed_active);
    if (!try can_try_compact_record(ck)) return .not_applicable;
    ck.rows.clearRetainingCapacity();
    ck.env.eval_init(&ck.rows) catch |err| {
        const checks = @import("general_bfs_ck_checks.zig");
        const f = try checks.init_failure(ck, err);
        // Preserve the completed prefix and the generator diagnostic on failure.
        errdefer ck.gpa.free(f.message.?);
        const total = ck.rows.items.len / @max(ck.n, 1);
        if (try commit_prefix(ck, total)) |early| {
            ck.gpa.free(f.message.?);
            return .{ .finished = early };
        }
        return .{ .finished = f };
    };
    const total: usize = if (ck.n == 0) 0 else ck.rows.items.len / ck.n;
    if (total == 0 or ck.n == 0 or ck.n > packed_row.max_vars) {
        return finish_fallback_from_rows(ck, total);
    }
    var tbl: CompactIdTable = undefined;
    switch (try gb_compact_init.try_init_compact_table(ck, total, &tbl)) {
        .fallback => return finish_fallback_from_rows(ck, total),
        .finished => |f| return .{ .finished = f },
        .ready => {},
    }
    defer tbl.deinit(ck.gpa);
    return run_compact_bfs(ck, &tbl);
}

fn commit_prefix(ck: *Checker, total: usize) BfsError!?Failure {
    assert(ck.metadata_valid());
    assert(!ck.packed_active);
    const n = ck.n;
    var k: usize = 0;
    while (k < total) : (k += 1) {
        if (ck.env.ctx.stop_requested) break;
        const r = ck.rows.items[k * n .. (k + 1) * n];
        ck.generated += 1;
        ck.init_generated += 1;
        if (ck.depth == 0) ck.depth = 1;
        ck.sync_stats(1);
        if (try ck.initial_one(r)) |f| return f;
    }
    return null;
}

fn finish_fallback_from_rows(ck: *Checker, total: usize) BfsError!CompactRunOutcome {
    assert(ck.head == 0);
    assert(!ck.packed_active);
    if (total >= gb_compact_fps_init.min_packed_fps_inits) {
        switch (try gb_compact_fps_init.try_init_packed_fps_inits(ck, total)) {
            .ready => return .delegated,
            .finished => |f| return .{ .finished = f },
            .fallback => {},
        }
    }
    if (try commit_prefix(ck, total)) |f| return .{ .finished = f };
    ck.perm_memo.clear();
    ck.env.reset_scratch();
    if (ck.env.init_preds.items.len == 0) return .{ .finished = try ck.finish_ok() };
    try ck.try_init_packed();
    if (ck.packed_active and ck.frontier == null) release_scratch_arena(ck);
    return .delegated;
}

fn run_compact_bfs(ck: *Checker, tbl: *CompactIdTable) BfsError!CompactRunOutcome {
    assert(ck.packed_active);
    assert(ck.head == 0);
    ck.last_ckpt_ms = ck.now_ms();
    ck.last_live_ms = ck.last_ckpt_ms;
    const deadlock = ck.effective_deadlock_check();
    var par_runner: ?*CompactParRunner = null;
    defer if (par_runner) |pr| pr.deinit();
    while (ck.head < ck.count()) {
        if (ck.should_stop_search()) return .{ .finished = try ck.finish_ok() };
        const lvl = ck.level.items[ck.head];
        const level_start = ck.head;
        const level_end = ck.current_level_end(lvl);
        if (ck.evidence) |e| try e.reserve(ck.gpa, level_end);
        if (compact_jit_ready(ck, level_end - level_start)) {
            try ck.maybe_compile_jit(level_end - level_start);
        }
        ck.fps.table_grows = tbl.table_grows;
        ck.fps.compact_bytes = tbl.allocated_bytes();
        if (ck.can_parallel_level(level_end - level_start)) {
            if (par_runner == null) par_runner = try CompactParRunner.create(ck, tbl);
            const pr_out = try par_runner.?.run_level(ck, level_start, level_end, lvl, deadlock);
            ck.fps.table_grows = tbl.table_grows;
            ck.fps.compact_bytes = tbl.allocated_bytes();
            if (try handle_par_outcome(ck, tbl, pr_out, level_start, level_end, lvl, deadlock)) |r|
                return r;
        } else {
            switch (try run_serial_level(ck, tbl, level_start, level_end, lvl, deadlock)) {
                .ok => {},
                .finished => |f| return .{ .finished = f },
                .delegated => return .delegated,
            }
        }
        ck.fps.table_grows = tbl.table_grows;
        ck.fps.compact_bytes = tbl.allocated_bytes();
        if (try ck.maybe_level_commit_hook(lvl, level_end)) |f| return .{ .finished = f };
        if (try ck.maybe_periodic_live()) |f| return .{ .finished = f };
    }
    return .delegated;
}

fn handle_par_outcome(
    ck: *Checker,
    tbl: *CompactIdTable,
    out: gb_compact_par.LevelOutcome,
    level_start: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!?CompactRunOutcome {
    assert(ck.packed_active);
    assert(level_start < level_end);
    switch (out) {
        .ok => return null,
        .cancelled => {
            ck.cancelled = true;
            return .{ .finished = try ck.finish_ok() };
        },
        .mismatch => {
            ck.need_restart_unpacked = true;
            return .delegated;
        },
        .overflow => {
            try tbl.migrate_to_fps(ck, level_start, level_end);
            return .delegated;
        },
        .high_deg, .fail_sid => {
            tbl.strip_or_rebuild(ck);
            return switch (try run_serial_level(ck, tbl, level_start, level_end, lvl, deadlock)) {
                .ok => null,
                .finished => |f| .{ .finished = f },
                .delegated => .delegated,
            };
        },
    }
}

fn init_level_imp_batch(
    ck: *Checker,
    lvl: u32,
    stride: usize,
    dst: *gb_imp_eval.PreparedImpBatch,
) ?*gb_imp_eval.PreparedImpBatch {
    assert(ck.packed_active);
    assert(stride == ck.packed_schema.total_slots);
    if (ck.env.implied_actions.items.len == 0) return null;
    ck.sync_stats(lvl);
    dst.* = gb_imp_eval.PreparedImpBatch.init(
        &ck.vm,
        ck.env,
        ck,
        ck.packed_cur_buf[0..stride],
        null,
        &ck.packed_op_cache,
    );
    dst.detach_jit();
    return dst;
}

fn compact_jit_ready(ck: *const Checker, rem: u32) bool {
    assert(ck.packed_active);
    assert(rem > 0);
    if (ck.env.invariants.items.len == 0) return true;
    if (rem >= plan.GeneralThresholds.jit_frontier_thresh) return true;
    // Let clause inv_memo warm past its initial probe window before JIT raises the hit-rate gate.
    return ck.count() >= 512 or ck.head >= 64;
}

const SerialLevelState = struct {
    pctx: general_ir.PackedExecCtx,
    batch_opt: ?general_ir.VmExec.PackedActionBatch,
    bp_opt: ?*general_ir.VmExec.PackedActionBatch = null,
    imp_buf: gb_imp_eval.PreparedImpBatch = undefined,
    imp_opt: ?*gb_imp_eval.PreparedImpBatch = null,
};

fn maybe_midlevel_jit(ck: *Checker, lvl: u32, rem: u32, st: *SerialLevelState) BfsError!void {
    assert(ck.packed_active);
    assert(rem > 0);
    if (comptime !build_options.enable_jit) return;
    if (st.bp_opt != null or ck.active_jit_tried()) return;
    if (!compact_jit_ready(ck, rem)) return;
    if (ck.vm.interp_steps < plan.GeneralThresholds.jit_step_thresh) return;
    try ck.maybe_compile_jit(rem);
    st.batch_opt = ck.vm.prepare_action_batch(
        &ck.env.compiled,
        ck.env,
        &st.pctx,
        ck.n,
        &ck.acts,
        false,
    );
    st.bp_opt = if (st.batch_opt != null) &st.batch_opt.? else null;
    st.imp_opt = init_level_imp_batch(ck, lvl, ck.packed_schema.total_slots, &st.imp_buf);
}

fn run_serial_level(
    ck: *Checker,
    tbl: *CompactIdTable,
    level_start: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
) BfsError!SerialLevelOutcome {
    assert(ck.packed_active);
    assert(level_start < level_end);
    if (!try ck.sync_leaf_range_cache()) {
        ck.need_restart_unpacked = true;
        return .delegated;
    }
    if (level_end > ck.edge_deg.items.len) {
        try ck.edge_deg.appendNTimes(ck.gpa, 0, level_end - ck.edge_deg.items.len);
    }
    var mctx: Checker.MasterInternCtx = .{ .ck = ck };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&mctx),
        .leaves = &ck.packed_leaves,
        .intern_fn = Checker.intern_leaf_master_cb,
    };
    const stride: usize = ck.packed_schema.total_slots;
    var st: SerialLevelState = .{
        .pctx = ck.init_batch_pctx(ck.packed_cur_buf[0..stride], interner),
        .batch_opt = null,
    };
    st.batch_opt = ck.vm.prepare_action_batch(
        &ck.env.compiled,
        ck.env,
        &st.pctx,
        ck.n,
        &ck.acts,
        false,
    );
    st.bp_opt = if (st.batch_opt != null) &st.batch_opt.? else null;
    st.imp_opt = init_level_imp_batch(ck, lvl, stride, &st.imp_buf);
    while (ck.head < level_end) {
        if ((ck.head & 4095) == 0 and ck.should_stop_search()) {
            return .{ .finished = try ck.finish_ok() };
        }
        try maybe_midlevel_jit(ck, lvl, level_end - ck.head, &st);
        const out = try process_serial_parent(
            ck,
            tbl,
            ck.head,
            level_start,
            level_end,
            lvl,
            deadlock,
            interner,
            &st.pctx,
            st.bp_opt,
            st.imp_opt,
        );
        switch (out) {
            .ok => {},
            .finished => |f| return .{ .finished = f },
            .delegated => return .delegated,
        }
    }
    ck.env.reset_scratch();
    return .ok;
}

fn bind_serial_parent(
    ck: *Checker,
    sid: u32,
    pctx: *general_ir.PackedExecCtx,
    bp_opt: ?*general_ir.VmExec.PackedActionBatch,
) []const LeafId {
    assert(ck.packed_active);
    assert(sid < ck.packed_all.count);
    ck.fail_sid_passed_step = false;
    ck.fail_sid_passed_edges = 0;
    maybe_reset_packed_scratch_env(ck.env);
    const raw_cur = ck.packed_all.read_row(sid, &ck.packed_cur_buf);
    if (raw_cur.ptr != &ck.packed_cur_buf) @memcpy(ck.packed_cur_buf[0..raw_cur.len], raw_cur);
    const cur_slots = ck.packed_cur_buf[0..raw_cur.len];
    value.truncate_list(&ck.packed_rows, 0);
    value.truncate_list(&ck.acts, 0);
    pctx.cur_slots = cur_slots;
    pctx.state_fp_len = 0;
    if (bp_opt) |bp| {
        bp.orig_cur_slots = cur_slots;
        bp.vm.jit_ctx.cur_ptr = @intFromPtr(cur_slots.ptr);
    }
    return cur_slots;
}

fn process_serial_parent(
    ck: *Checker,
    tbl: *CompactIdTable,
    sid: u32,
    level_start: u32,
    level_end: u32,
    lvl: u32,
    deadlock: bool,
    interner: packed_row.LeafInterner,
    pctx: *general_ir.PackedExecCtx,
    bp_opt: ?*general_ir.VmExec.PackedActionBatch,
    imp_opt: ?*gb_imp_eval.PreparedImpBatch,
) BfsError!SerialLevelOutcome {
    assert(ck.packed_active);
    assert(sid < level_end);
    const cur_slots = bind_serial_parent(ck, sid, pctx, bp_opt);
    var stutters: u32 = 0;
    const ex: SharedEval.PackedExpCtx = .{
        .ck = ck,
        .cm = &ck.env.compiled,
        .sid = sid,
        .cur_slots = cur_slots,
        .interner = interner,
        .pctx = pctx,
        .stutter_out = &stutters,
    };
    const exp_res = try SharedEval.run_actions_packed_loop(
        ck,
        ex,
        ck.packed_code.action_entries,
        ck.env.actions.items.len,
        bp_opt,
    );
    if (try handle_serial_exp_res(
        ck,
        tbl,
        sid,
        level_start,
        level_end,
        lvl,
        cur_slots,
        exp_res,
    )) |out| return out;
    if (ck.acts.items.len == 0 and deadlock) {
        ck.head = sid + 1;
        ck.env.reset_scratch();
        return .{ .finished = .{
            .status = .deadlock,
            .message = try ck.gpa.dupe(u8, "Deadlock reached."),
            .trace_to = sid,
        } };
    }
    return commit_serial_parent_succs(
        ck,
        tbl,
        sid,
        level_start,
        level_end,
        lvl,
        cur_slots,
        imp_opt,
    );
}

fn handle_serial_exp_res(
    ck: *Checker,
    tbl: *CompactIdTable,
    sid: u32,
    level_start: u32,
    level_end: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    exp_res: Checker.MasterExpRes,
) BfsError!?SerialLevelOutcome {
    assert(ck.packed_active);
    assert(sid < level_end);
    return switch (exp_res) {
        .ok => null,
        .shape_mismatch => blk: {
            ck.env.reset_scratch();
            ck.need_restart_unpacked = true;
            break :blk .delegated;
        },
        .eval_err => |f| try finish_serial_eval_err(
            ck,
            tbl,
            sid,
            level_start,
            level_end,
            lvl,
            cur_slots,
            f,
        ),
        .stream_fail, .defer_single => unreachable,
    };
}

fn finish_serial_eval_err(
    ck: *Checker,
    tbl: *CompactIdTable,
    sid: u32,
    level_start: u32,
    level_end: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    f: Failure,
) BfsError!SerialLevelOutcome {
    assert(ck.packed_active);
    assert(sid < level_end);
    if (ck.acts.items.len > 0) {
        ck.skip_step_hooks = true;
        defer ck.skip_step_hooks = false;
        const res = commit_serial_parent_succs(
            ck,
            tbl,
            sid,
            level_start,
            level_end,
            lvl,
            cur_slots,
            null,
        ) catch |err| {
            if (f.message) |m| ck.gpa.free(m);
            return err;
        };
        switch (res) {
            .ok => {},
            .finished => |vf| {
                if (f.message) |m| ck.gpa.free(m);
                return .{ .finished = vf };
            },
            .delegated => {
                if (ck.need_restart_unpacked) {
                    if (f.message) |m| ck.gpa.free(m);
                    return .delegated;
                }
            },
        }
    }
    ck.head = sid + 1;
    ck.env.reset_scratch();
    return .{ .finished = f };
}

fn append_dedup_edge(ck: *Checker, sid: u32, edge_start: usize, dst_id: u32, ai: i32) void {
    assert(sid < ck.edge_deg.items.len);
    assert(edge_start <= ck.edge_to.items.len);
    const existing = ck.edge_to.items[edge_start..];
    if (existing.len <= 64) {
        for (existing) |prev_to| {
            if (prev_to == dst_id) return;
        }
    }
    ck.edge_to.appendAssumeCapacity(dst_id);
    ck.edge_act.appendAssumeCapacity(ai);
    ck.edge_deg.items[sid] += 1;
}

inline fn mark_serial_passed(ck: *Checker, sid: u32) void {
    assert(ck.packed_active);
    assert(ck.record);
    if (ck.skip_step_hooks) return;
    ck.fail_sid_passed_step = true;
    if (sid < ck.edge_deg.items.len) ck.fail_sid_passed_edges = ck.edge_deg.items[sid];
}

fn check_serial_cand_preds(
    ck: *Checker,
    sid: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    t_slots: []const LeafId,
    ai: i32,
    unseen: bool,
    has_invs: bool,
    has_imp: bool,
    imp_batch: ?*gb_imp_eval.PreparedImpBatch,
) BfsError!?Failure {
    assert(ck.packed_active);
    assert(cur_slots.len == t_slots.len);
    if ((!unseen or !has_invs) and !has_imp) {
        mark_serial_passed(ck, sid);
        return null;
    }
    const changes = ck.changed_masks_fast(cur_slots, t_slots);
    const n_invs = ck.env.invariants.items.len;
    const need_inv = unseen and has_invs and (if (!ck.opts.continue_on_error)
        ck.leaf_pred_cache.any_inv_may_fail(changes.cm, ck.packed_inv_read_mask, t_slots, n_invs)
    else
        (changes.cm & ck.packed_inv_read_mask) != 0);
    if (!need_inv and !has_imp) {
        mark_serial_passed(ck, sid);
        return null;
    }
    if (!need_inv and imp_batch != null) {
        if (try gb_imp_eval.check_serial_packed_implied_with(
            ck,
            sid,
            cur_slots,
            t_slots,
            changes.cm,
            ai,
            unseen,
            true,
            null,
            imp_batch,
        )) |f| return f;
        mark_serial_passed(ck, sid);
        return null;
    }
    return gb_ck_packed_serial.check_serial_packed_preds_with(
        ck,
        sid,
        lvl,
        cur_slots,
        t_slots,
        &changes,
        ai,
        unseen,
        true,
        imp_batch,
    );
}

const SerialSuccCtx = struct {
    ck: *Checker,
    tbl: *CompactIdTable,
    sid: u32,
    level_start: u32,
    level_end: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    edge_start: usize,
    use_dedup: bool,
    dedup: *gb_imp_eval.ParentRawDedup,
    imp_batch: ?*gb_imp_eval.PreparedImpBatch,
    fresh: *u32,
};

fn commit_one_serial_succ(
    sc: SerialSuccCtx,
    k: usize,
) BfsError!?SerialLevelOutcome {
    const ck = sc.ck;
    assert(ck.packed_active);
    assert(sc.sid < sc.level_end);
    const stride: usize = ck.packed_schema.total_slots;
    const t_slots = ck.packed_rows.items[k * stride ..][0..stride];
    var raw_hash: u32 = 0;
    const dedup_ok = sc.use_dedup and (ck.edge_to.items.len - sc.edge_start) <= 64;
    if (dedup_ok) {
        raw_hash = gb_imp_eval.hash_raw_row(t_slots);
        if (sc.dedup.contains(ck.packed_rows.items, stride, t_slots, raw_hash)) return null;
    }
    const ai: i32 = @intCast(ck.acts.items[k]);
    if (ck.evidence) |e| e.observe_packed(ck, &ck.env.pool, null, sc.sid, sc.cur_slots, t_slots);
    const key_opt = if (ck.total_distinct < gb_compact_tbl.max_state_id)
        sc.tbl.encode_key(t_slots)
    else
        null;
    const key = key_opt orelse return try finish_serial_overflow(
        ck,
        sc.tbl,
        sc.sid,
        sc.level_start,
        sc.level_end,
        sc.lvl,
        sc.cur_slots,
        k,
        sc.edge_start,
        sc.fresh,
    );
    const ins = try sc.tbl.put_serial(ck.gpa, key, ck.total_distinct);
    const unseen = ins == .inserted;
    const dst_id = if (unseen) ck.total_distinct else ins.hit;
    if (unseen) {
        sc.fresh.* += 1;
        try store_compact_state(ck, sc.sid, sc.lvl, t_slots, ai);
    }
    append_dedup_edge(ck, sc.sid, sc.edge_start, dst_id, ai);
    if (try check_serial_cand_preds(
        ck,
        sc.sid,
        sc.lvl,
        sc.cur_slots,
        t_slots,
        ai,
        unseen,
        ck.env.invariants.items.len > 0,
        ck.env.implied_actions.items.len > 0,
        sc.imp_batch,
    )) |f| {
        ck.generated += k + 1;
        ck.head = sc.sid + 1;
        ck.env.reset_scratch();
        return .{ .finished = f };
    }
    if (dedup_ok) sc.dedup.insert(@intCast(k), raw_hash);
    return null;
}

fn commit_serial_parent_succs(
    ck: *Checker,
    tbl: *CompactIdTable,
    sid: u32,
    level_start: u32,
    level_end: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    imp_opt: ?*gb_imp_eval.PreparedImpBatch,
) BfsError!SerialLevelOutcome {
    assert(ck.packed_active);
    assert(sid < level_end);
    const n_succ = ck.acts.items.len;
    if (!try ck.sync_packed_batch_leaves(n_succ)) {
        ck.need_restart_unpacked = true;
        return .delegated;
    }
    const edge_start = ck.edge_to.items.len;
    try ck.edge_to.ensureUnusedCapacity(ck.gpa, n_succ);
    try ck.edge_act.ensureUnusedCapacity(ck.gpa, n_succ);
    const use_batch = imp_opt != null and n_succ > 0;
    if (use_batch) imp_opt.?.rebind_parent(cur_slots);
    defer if (use_batch) imp_opt.?.detach_jit();
    const use_dedup = n_succ >= 2 and gb_imp_eval.can_dedup_raw_parent(ck) and
        !ck.opts.wants_exact_graph() and ck.opts.capture_graph_max == 0 and
        ck.trace_log == null and (ck.hooks == null or ck.hooks.?.on_step_fn == null);
    var dedup: gb_imp_eval.ParentRawDedup = .{};
    var fresh: u32 = 0;
    const sc: SerialSuccCtx = .{
        .ck = ck,
        .tbl = tbl,
        .sid = sid,
        .level_start = level_start,
        .level_end = level_end,
        .lvl = lvl,
        .cur_slots = cur_slots,
        .edge_start = edge_start,
        .use_dedup = use_dedup,
        .dedup = &dedup,
        .imp_batch = if (use_batch) imp_opt else null,
        .fresh = &fresh,
    };
    var k: usize = 0;
    while (k < n_succ) : (k += 1) {
        if (try commit_one_serial_succ(sc, k)) |out| return out;
    }
    ck.generated += n_succ + ck.env.cdot_extra_generated;
    ck.env.cdot_extra_generated = 0;
    ck.last_edge_from = sid;
    ck.last_edge_start = edge_start;
    ck.head = sid + 1;
    if (!ck.skip_step_hooks) try ck.record_outdegree(fresh);
    return .ok;
}

fn store_compact_state(
    ck: *Checker,
    sid: u32,
    lvl: u32,
    t_slots: []const LeafId,
    ai: i32,
) BfsError!void {
    assert(ck.packed_active);
    assert(t_slots.len == ck.packed_schema.total_slots);
    try ck.parent.ensureUnusedCapacity(ck.gpa, 1);
    try ck.level.ensureUnusedCapacity(ck.gpa, 1);
    try ck.act.ensureUnusedCapacity(ck.gpa, 1);
    try ck.packed_all.append_row(ck.gpa, t_slots);
    ck.parent.appendAssumeCapacity(sid);
    ck.level.appendAssumeCapacity(lvl + 1);
    ck.act.appendAssumeCapacity(ai);
    ck.total_distinct += 1;
    ck.depth = @max(ck.depth, lvl + 1);
}

fn finish_serial_overflow(
    ck: *Checker,
    tbl: *CompactIdTable,
    sid: u32,
    level_start: u32,
    level_end: u32,
    lvl: u32,
    cur_slots: []const LeafId,
    start_k: usize,
    edge_start: usize,
    fresh: *u32,
) BfsError!SerialLevelOutcome {
    assert(ck.packed_active);
    assert(start_k < ck.acts.items.len);
    ck.generated += start_k;
    ck.last_edge_from = sid;
    ck.last_edge_start = edge_start;
    try tbl.migrate_to_fps(ck, level_start, level_end);
    const cur_acc = ck.state_acc(sid);
    const stride: usize = ck.packed_schema.total_slots;
    var k: usize = start_k;
    while (k < ck.acts.items.len) : (k += 1) {
        ck.generated += 1;
        const t_slots = ck.packed_rows.items[k * stride ..][0..stride];
        const ai: i32 = @intCast(ck.acts.items[k]);
        if (try ck.process_serial_packed_one(
            sid,
            lvl,
            cur_slots,
            t_slots,
            cur_acc,
            ai,
            fresh,
        )) |f| {
            ck.head = sid + 1;
            ck.env.reset_scratch();
            return .{ .finished = f };
        }
        if (ck.need_restart_unpacked) {
            ck.env.reset_scratch();
            return .delegated;
        }
    }
    ck.generated += ck.env.cdot_extra_generated;
    ck.env.cdot_extra_generated = 0;
    ck.head = sid + 1;
    if (!ck.skip_step_hooks) {
        try ck.record_outdegree(fresh.*);
        if (ck.head == level_end) {
            ck.advance_record_accs(level_end);
            if (try ck.maybe_level_commit_hook(lvl, level_end)) |f| return .{ .finished = f };
        }
    }
    ck.env.reset_scratch();
    return .delegated;
}
