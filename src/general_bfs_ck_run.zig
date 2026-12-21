//! Checker main loop, disk frontier batching and checkpoint encoding.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const live_obs_mod = @import("live_dom_obs.zig");
const packed_row = @import("packed_row.zig");
const types = @import("types.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const no_parent = fpset_mod.no_parent;
const ValueArena = frontier_mod.ValueArena;
const Frontier = frontier_mod.Frontier;
const max_general_workers = fpset_mod.max_general_workers;

const gb_checker = @import("general_bfs_checker.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const Failure = gb_sym_util.Failure;

const ckpt_format_version = Checker.ckpt_format_version;
const ckpt_flag_frontier = Checker.ckpt_flag_frontier;
const ckpt_flag_disk_fp = Checker.ckpt_flag_disk_fp;
const ckpt_flag_trace_log = Checker.ckpt_flag_trace_log;
const disk_batch_max = Checker.disk_batch_max;
const disk_parallel_batch_max = Checker.disk_parallel_batch_max;
const disk_parallel_batch_tight = Checker.disk_parallel_batch_tight;
const disk_batch_arena_cap = Checker.disk_batch_arena_cap;

pub fn run_once(self: *Checker) BfsError!Failure {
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
    if (self.live_obs) |obs| {
        if (obs.disabled and obs.promoted_declined == null) {
            self.live_obs = null;
        } else {
            obs.record_work(self.vm.interp_steps, self.eval_fallbacks, self.init_generated);
        }
    }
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
        if (self.live_obs == null) try self.maybe_compile_jit(batch_end - self.head);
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
        if (try run_serial_step(self, lvl, level_end, deadlock)) |f| return f;
        if (self.need_restart_unpacked) return self.finish_ok();
        if (self.live_obs) |obs| {
            if (obs.disabled and obs.promoted_declined == null) {
                self.live_obs = null;
            } else if (try self.maybe_handoff_live_obs(obs, level_end)) {
                return .{ .status = .ok };
            }
        }
    }
    if (self.packed_active) self.env.reset_scratch();
    self.sync_stats(self.depth);
    return self.finish_ok();
}

fn run_serial_step(
    self: *Checker,
    lvl: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!?Failure {
    const raw = if (self.can_fast_serial_batch(level_end))
        try self.step_serial_packed_batch(lvl, level_end, deadlock)
    else
        try self.step_serial_state(lvl, level_end, deadlock);
    const f = raw orelse return null;
    return scan_level_for_shorter_failure(self, f, lvl, level_end, deadlock);
}

pub fn active_jit_tried(self: *const Checker) bool {
    assert(self.metadata_valid());
    assert(self.n == self.env.var_count());
    return if (self.packed_active)
        self.packed_code.jit_tried
    else
        self.env.compiled.jit_tried;
}

pub fn fold_worker_interp_steps(self: *Checker, pool: *GeneralWorkerPool) void {
    assert(self.metadata_valid());
    assert(pool.workers.len <= max_general_workers);
    if (self.active_jit_tried()) return;
    for (pool.workers) |*w| {
        self.vm.interp_steps += w.vm.interp_steps;
        w.vm.interp_steps = 0;
    }
}

pub fn maybe_compile_jit(self: *Checker, frontier_len: u32) BfsError!void {
    assert(self.metadata_valid());
    if (comptime !build_options.enable_jit) return;
    if (self.live_obs != null) return;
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

pub fn maybe_handoff_live_obs(
    self: *Checker,
    obs: *live_obs_mod.LiveObs,
    level_end: u32,
) BfsError!bool {
    assert(self.metadata_valid());
    assert(!self.need_restart_unpacked);
    if (obs.disabled and obs.promoted_declined == null) {
        self.live_obs = null;
        return false;
    }
    if (self.head != level_end) return false;
    const front_first: u32 = if (self.frontier) |*fr| fr.first else self.head;
    const front_end: u32 = if (self.frontier) |*fr| fr.end else self.count();
    assert(front_end == self.count());
    if (front_first >= front_end) return false;
    if (!obs.ready_to_promote(self.count())) return false;
    const need_rows: usize = @as(usize, front_end) * self.n;
    if (obs.obs_visited_rows.items.len < need_rows) {
        obs.disable();
        self.live_obs = null;
        return false;
    }
    assert(obs.obs_visited_rows.items.len == need_rows);
    const hs: live_obs_mod.HandoffState = .{
        .obs = obs.obs,
        .seq_lens = obs.seq_lens,
        .visited_rows = obs.obs_visited_rows.items[0..need_rows],
        .front_first = front_first,
        .front_end = front_end,
        .generated = self.generated,
        .init_generated = self.init_generated,
        .init_distinct = self.init_distinct,
        .depth = self.depth,
        .outdeg = self.outdeg.items,
        .outdeg_count = self.outdeg_count,
        .outdeg_sum = self.outdeg_sum,
    };
    const act = try obs.promote_fn.?(obs.promote_ctx, obs, hs);
    if (act == .fallback) {
        obs.disable();
        self.live_obs = null;
        return false;
    }
    self.promoted_to_jit = true;
    return true;
}

pub inline fn advance_packed_level_if_done(self: *Checker, level_end: u32) void {
    if (self.head != level_end) return;
    self.env.reset_scratch();
    if (self.frontier) |*front| {
        front.advance_packed(self.gpa, self.count());
        self.direct_sym.begin_level();
    } else {
        self.advance_record_accs(level_end);
    }
}

fn record_obs_delta(self: *Checker, vm0: u64, fb0: u64, gen0: u64) void {
    const obs = self.live_obs orelse return;
    if (obs.disabled and obs.promoted_declined == null) {
        self.live_obs = null;
        return;
    }
    obs.record_work(
        self.vm.interp_steps -| vm0,
        self.eval_fallbacks -| fb0,
        self.generated -| gen0,
    );
}

fn free_failure_owned(gpa: std.mem.Allocator, f: Failure) void {
    if (f.name) |nm| gpa.free(nm);
    if (f.message) |m| gpa.free(m);
    if (f.custom_trace) |ct| gpa.free(ct);
}

fn probe_sid_level_fail(
    self: *Checker,
    sid: u32,
    interner: packed_row.LeafInterner,
    deadlock: bool,
) BfsError!union(enum) { none, fail: Failure, restart } {
    self.maybe_reset_packed_scratch();
    const raw_cur = self.read_packed_row(sid, &self.packed_cur_buf);
    if (raw_cur.ptr != &self.packed_cur_buf) {
        @memcpy(self.packed_cur_buf[0..raw_cur.len], raw_cur);
    }
    const cur_slots = self.packed_cur_buf[0..raw_cur.len];
    value.truncate_list(&self.packed_rows, 0);
    value.truncate_list(&self.acts, 0);
    if (!try self.sync_leaf_range_cache()) return .restart;
    var stutter_count: u32 = 0;
    const exp_res = try self.expand_actions_packed_master(
        sid,
        cur_slots,
        interner,
        &stutter_count,
        null,
        false,
    );
    return switch (exp_res) {
        .ok => if (self.acts.items.len + stutter_count == 0 and deadlock)
            .{ .fail = .{
                .status = .deadlock,
                .message = try self.gpa.dupe(u8, "Deadlock reached."),
                .trace_to = sid,
            } }
        else
            .none,
        .eval_err => |ef| .{ .fail = ef },
        .shape_mismatch => .restart,
        .stream_fail, .defer_single => unreachable,
    };
}

fn scan_level_for_shorter_failure(
    self: *Checker,
    f: Failure,
    lvl: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!?Failure {
    const is_next_lvl_fail = f.status == .invariant or
        f.status == .action_property or
        f.eval_code == types.eval_code_invariant or
        f.extra_row != null;
    if (!is_next_lvl_fail or !self.fast_fps_reordered or
        self.opts.continue_on_error or self.head >= level_end)
    {
        return f;
    }
    errdefer free_failure_owned(self.gpa, f);
    assert(self.packed_active);
    const saved_head = self.head;
    const saved_fb = self.eval_fallbacks;
    defer self.env.reset_scratch();
    var mctx: Checker.MasterInternCtx = .{ .ck = self };
    const interner: packed_row.LeafInterner = .{
        .ctx = @ptrCast(&mctx),
        .leaves = &self.packed_leaves,
        .intern_fn = Checker.intern_leaf_master_cb,
    };
    var sid = saved_head;
    while (sid < level_end) : (sid += 1) {
        switch (try probe_sid_level_fail(self, sid, interner, deadlock)) {
            .none => {},
            .fail => |sf| {
                free_failure_owned(self.gpa, f);
                if (self.total_distinct <= @as(u64, level_end) + @intFromBool(f.stored_extra)) {
                    self.depth = lvl;
                }
                self.head = sid + 1;
                self.sync_stats(lvl);
                return sf;
            },
            .restart => {
                free_failure_owned(self.gpa, f);
                self.need_restart_unpacked = true;
                return null;
            },
        }
    }
    self.head = saved_head;
    self.eval_fallbacks = saved_fb;
    return f;
}

pub fn step_serial_state(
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
    const obs_vm0 = self.vm.interp_steps;
    const obs_fb0 = self.eval_fallbacks;
    const obs_gen0 = self.generated;
    if (self.packed_active) {
        switch (try self.expand_packed(sid, lvl, deadlock)) {
            .ok => {
                record_obs_delta(self, obs_vm0, obs_fb0, obs_gen0);
                self.advance_packed_level_if_done(level_end);
                return self.maybe_periodic_live();
            },
            .failure => |f| return f,
            .fallback_unpacked => return null,
        }
    }
    if (try self.expand(sid, lvl, level_end)) |f| return f;
    record_obs_delta(self, obs_vm0, obs_fb0, obs_gen0);
    if (self.acts.items.len == 0 and self.stream_emitted == 0 and deadlock) {
        return .{
            .status = .deadlock,
            .message = try self.gpa.dupe(u8, "Deadlock reached."),
            .trace_to = sid,
        };
    }
    if (try self.post_expand_step(lvl, level_end)) |f| return f;
    return self.maybe_periodic_live();
}

pub fn post_expand_step(self: *Checker, lvl: u32, level_end: u32) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(self.head <= self.count());
    self.perm_memo.clear();
    const at_level_end = self.head == level_end;
    if (self.frontier) |*front| {
        front.reset_expansion(self.env);
        if (try self.advance_or_flush_frontier(front, level_end, level_end, false)) |f| {
            return f;
        }
    } else {
        self.env.reset_scratch();
    }
    if (at_level_end) {
        if (try self.maybe_save_checkpoint(lvl)) |f| return f;
    }
    return null;
}

pub fn disk_frontier_active(self: *const Checker) bool {
    assert(self.metadata_valid());
    assert(self.n == self.env.var_count());
    return !disk_store.is_wasm and self.opts.store_dir != null and
        self.frontier != null and self.env.ctx.io != null;
}

pub fn now_ms(self: *const Checker) i64 {
    assert(self.metadata_valid());
    if (comptime disk_store.is_wasm) return 0;
    const io = self.env.ctx.io orelse return 0;
    const ns = std.Io.Timestamp.now(io, .awake).nanoseconds;
    assert(ns >= 0);
    return @intCast(@divTrunc(ns, std.time.ns_per_ms));
}

pub fn store_failure(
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

pub fn prepare_disk_state(self: *Checker) BfsError!?Failure {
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

pub fn disk_flush_next(self: *Checker, front: *Frontier) disk_store.StoreError!void {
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

pub fn disk_advance(self: *Checker, front: *Frontier, end: u32) disk_store.StoreError!void {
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

pub fn disk_batch_cap(self: *const Checker) u32 {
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

pub fn current_batch_end(self: *const Checker, level_end: u32) u32 {
    assert(self.head < level_end);
    assert(level_end <= self.count());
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
        assert(self.head >= self.disk_batch_first);
        assert(self.head < self.disk_batch_end);
        return @min(level_end, self.disk_batch_end);
    }
    return @min(level_end, self.head + self.disk_batch_cap());
}

pub fn disk_refill_batch(self: *Checker, front: *Frontier) disk_store.StoreError!void {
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
    assert(loaded > 0);
    assert(loaded <= limit);
}

pub fn index_frontier_arena(self: *Checker, front: *Frontier) error{OutOfMemory}!void {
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

pub fn model_signature(self: *const Checker) u64 {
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

pub fn maybe_save_checkpoint(self: *Checker, completed_lvl: u32) BfsError!?Failure {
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

pub fn save_checkpoint(self: *Checker, dir: []const u8) disk_store.StoreError!void {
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

pub fn encode_ckpt_header(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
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

pub inline fn put_u32_slice(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    items: anytype,
) error{OutOfMemory}!void {
    try disk_store.put_u32(gpa, out, @intCast(items.len));
    for (items) |v| try disk_store.put_u32(gpa, out, v);
}

pub fn encode_ckpt_meta(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
    assert(self.metadata_valid());
    const gpa = self.gpa;
    if (self.trace_log == null) {
        for (self.parent.items) |p| try disk_store.put_u32(gpa, out, p);
        if (self.frontier != null) {
            try put_u32_slice(gpa, out, self.step.items);
            try put_u32_slice(gpa, out, self.step_act.items);
        } else {
            for (self.level.items) |l| try disk_store.put_u32(gpa, out, l);
            for (self.act.items) |a| try disk_store.put_i32(gpa, out, a);
        }
    }
    try put_u32_slice(gpa, out, self.state_perm.items);
    try put_u32_slice(gpa, out, self.outdeg.items);
    assert(out.items.len > 0);
}

pub fn encode_ckpt_fps(self: *const Checker, out: *std.ArrayList(u8)) error{OutOfMemory}!void {
    assert(self.fps.groups.len == self.fps.group_mask + 1);
    const gpa = self.gpa;
    const has_ids = self.fps.ids.len != 0;
    try disk_store.put_u32(gpa, out, @intCast(self.fps.size));
    try disk_store.put_u8(gpa, out, @intFromBool(has_ids));
    var written: usize = 0;
    for (self.fps.groups, 0..) |*grp, g| {
        for (0..fpset_mod.group_width) |lane| {
            if (grp.ctrl[lane] == 0) continue;
            try disk_store.put_u64(gpa, out, grp.fps[lane].lo);
            try disk_store.put_u64(gpa, out, grp.fps[lane].hi);
            if (has_ids) {
                const sid = self.fps.ids[g * fpset_mod.group_width + lane];
                try disk_store.put_u32(gpa, out, sid);
            }
            written += 1;
        }
    }
    assert(written == self.fps.size);
}

pub fn encode_ckpt_states(self: *Checker, out: *std.ArrayList(u8)) disk_store.StoreError!void {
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
