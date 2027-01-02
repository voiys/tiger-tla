//! Checker main loop, disk frontier batching and checkpoint encoding.
const build_options = @import("build_options");
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const frontier_batch = @import("general_bfs_frontier_batch.zig");
const packed_rec_serial = @import("general_bfs_packed_rec_serial.zig");
const live_obs_mod = @import("live_dom_obs.zig");
const plan = @import("plan.zig");
const no_parent = fpset_mod.no_parent;
const ValueArena = frontier_mod.ValueArena;
const Frontier = frontier_mod.Frontier;
const max_general_workers = fpset_mod.max_general_workers;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const BfsError = general_bfs.BfsError;
const GeneralWorkerPool = gb_pool.GeneralWorkerPool;
const Failure = gb_sym_util.Failure;

const disk_batch_max = Checker.disk_batch_max;
const disk_parallel_batch_max = Checker.disk_parallel_batch_max;
const disk_parallel_batch_tight = Checker.disk_parallel_batch_tight;
const disk_batch_arena_cap = Checker.disk_batch_arena_cap;

fn prepare_symmetry(self: *Checker) BfsError!?Failure {
    assert(self.metadata_valid());
    assert(self.head == 0);
    self.load_symmetry() catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.InvalidSymmetryValue, error.InvalidSymmetryPair => return .{
            .status = .runtime_error,
            .message = try self.gpa.dupe(u8, if (err == error.InvalidSymmetryValue)
                "The symmetry values must be function records."
            else
                "Symmetry function must have model values as domain and range."),
        },
        else => |e| return try self.spec_eval_failure(
            e,
            "Evaluating the symmetry set failed.\n",
            no_parent,
            null,
            -1,
        ),
    };
    return null;
}

const ParStepOutcome = union(enum) { not_taken, done, stop: Failure };

fn try_parallel_step(
    self: *Checker,
    lvl: u32,
    batch_end: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!ParStepOutcome {
    assert(batch_end <= level_end);
    assert(self.head < batch_end);
    if (comptime !build_options.enable_threads) return .not_taken;
    if (self.opts.workers > 1) try prepare_narrow_search(self, level_end);
    if (!self.can_parallel_level(batch_end - self.head)) return .not_taken;
    if (comptime build_options.enable_jit) {
        const gt = plan.GeneralThresholds;
        if (self.packed_active and self.live_obs == null and !self.active_jit_tried() and
            (batch_end - self.head) >= gt.par_jit_frontier_min and
            self.vm.interp_steps >= gt.jit_step_thresh / 2)
        {
            self.leaf_pred_cache.note_jit_compile(self.vm.interp_steps, self.head);
            try self.packed_code.ensure_jit(
                self.gpa,
                &self.env.compiled,
                &self.env.pool,
                &self.packed_schema,
            );
        }
    }
    if (self.packed_active) {
        if (self.frontier) |*front| {
            if (front.next_narrow.is_active()) try front.materialize_next_to_wide(self.gpa);
        }
    }
    const par_f = if (self.packed_active)
        try self.run_parallel_level_packed(batch_end, level_end, lvl, deadlock)
    else
        try self.run_parallel_level(batch_end, level_end, lvl, deadlock);
    if (par_f) |f| return .{ .stop = f };
    if (self.need_restart_unpacked) return .{ .stop = try self.finish_ok() };
    if (self.head == level_end) {
        if (try self.maybe_level_commit_hook(lvl, level_end)) |f| return .{ .stop = f };
        if (comptime !disk_store.is_wasm) {
            if (try self.maybe_save_checkpoint(lvl)) |f| return .{ .stop = f };
        }
    }
    if (try self.maybe_periodic_live()) |f| return .{ .stop = f };
    return .done;
}

pub fn run_once(self: *Checker) BfsError!Failure {
    assert(self.metadata_valid());
    assert(self.head == 0);
    if (try self.validate_checkpoint_config()) |f| return f;
    if (try self.assumptions()) |f| return f;
    if (self.env.possible.items.len > 0) try self.publish_possible();
    if (try prepare_symmetry(self)) |f| return f;
    if (try self.run_initial_phase()) |r| return r;
    self.leaf_pred_cache.init_vm_steps = self.vm.interp_steps;
    if (!self.record and self.hooks == null and self.opts.iterate_depths()) {
        return run_depth_iterations(self);
    }
    if (comptime build_options.enable_jit) {
        if (self.live_obs) |obs| {
            if (obs.disabled and obs.promoted_declined == null) {
                self.live_obs = null;
            } else {
                obs.record_init_work(
                    self.vm.interp_steps,
                    self.eval_fallbacks,
                    self.init_generated,
                    self.init_distinct,
                );
            }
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
        if (self.evidence) |e| try e.reserve(self.gpa, level_end);
        if (comptime !disk_store.is_wasm) {
            if (try self.prepare_disk_state()) |f| return f;
        }
        const batch_end = self.current_batch_end(level_end);
        if (comptime build_options.enable_jit) try self.maybe_compile_jit(batch_end - self.head);
        switch (try try_parallel_step(self, lvl, batch_end, level_end, deadlock)) {
            .not_taken => {},
            .done => continue,
            .stop => |f| return f,
        }
        if (try run_serial_step(self, lvl, level_end, deadlock)) |f| return f;
        if (self.need_restart_unpacked) return self.finish_ok();
        if (self.head == level_end) {
            if (try self.maybe_level_commit_hook(lvl, level_end)) |f| return f;
        }
        if (comptime build_options.enable_jit) {
            if (self.live_obs) |obs| {
                if (obs.disabled and obs.promoted_declined == null) {
                    self.live_obs = null;
                } else if (try self.maybe_handoff_live_obs(obs, level_end)) {
                    return .{ .status = .ok };
                }
            }
        }
    }
    if (self.packed_active) self.env.reset_scratch();
    self.sync_stats(self.depth);
    return self.finish_ok();
}

// The FP set and generated count span iterations. Re-expand retained rows, including
// the initial states, once per increasing bound. Within a level take the last child
// first, preserving the original state IDs and predecessor chains for replay.
fn run_depth_iterations(self: *Checker) BfsError!Failure {
    assert(self.frontier == null);
    assert(!self.packed_active);
    assert(!self.por_plan.active());
    const deadlock = self.effective_deadlock_check();
    var bound: u32 = 2;
    while (true) : (bound += 1) {
        self.head = 0;
        self.outdeg.clearRetainingCapacity();
        self.outdeg_count = 0;
        self.outdeg_sum = 0;
        while (self.head < self.count()) {
            const lvl = self.level.items[self.head];
            if (lvl >= bound) break;
            const end = self.current_level_end(lvl);
            var sid = end;
            while (self.head < end) {
                if (self.should_stop_search()) return self.finish_ok();
                sid -= 1;
                if (try step_serial_at(self, sid, lvl, end, deadlock)) |f| return f;
            }
        }
        if (bound == self.opts.dfid_depth or self.head == self.count()) break;
    }
    self.sync_stats(self.depth);
    return self.finish_ok();
}

// Separate narrow JIT eligibility from dispatch width (T1629): trigger early JIT on long
// corridors without overwriting `parallel_min_frontier`, and decay `narrow_streak` with
// hysteresis when levels re-widen. Production always uses ordered FIFO commit.
fn prepare_narrow_search(self: *Checker, level_end: u32) BfsError!void {
    assert(self.head < level_end);
    assert(self.opts.workers > 1);
    if (self.parallel_min_frontier != gb_common.parallel_frontier_min_default) return;
    const front = if (self.frontier) |*f| f else return;
    if (front.first != self.head) return;
    const width = level_end - self.head;
    const wide_cut = gb_common.relaxed_narrow_per_worker * self.opts.workers;
    if (width >= wide_cut) {
        self.narrow_streak = if (width >= wide_cut * 2) 0 else self.narrow_streak / 2;
        return;
    }
    self.narrow_streak +|= 1;
    if (!self.can_relaxed_level(width)) return;
    assert(self.packed_active);
    if (comptime build_options.enable_jit) {
        if (!self.active_jit_tried()) {
            self.leaf_pred_cache.note_jit_compile(self.vm.interp_steps, self.head);
            try self.packed_code.ensure_jit(
                self.gpa,
                &self.env.compiled,
                &self.env.pool,
                &self.packed_schema,
            );
        }
    }
}

fn run_serial_step(
    self: *Checker,
    lvl: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(self.head < level_end);
    assert(lvl > 0);
    if (frontier_batch.can_narrow_serial_batch(self, level_end)) {
        return frontier_batch.step_serial_packed_narrow(self, lvl, level_end, deadlock);
    }
    if (packed_rec_serial.can_fast_record_serial(self, level_end)) {
        return packed_rec_serial.step_serial_packed_record(self, lvl, level_end, deadlock);
    }
    if (self.frontier) |*front| {
        if (front.curr_narrow.is_active()) {
            return self.step_serial_state(lvl, level_end, deadlock);
        }
    }
    const gt = plan.GeneralThresholds;
    const heavy_step = self.head > 0 and self.vm.interp_steps >= @as(u64, self.head) * 2_000;
    const near_jit = (comptime build_options.enable_jit) and self.live_obs == null and
        !self.active_jit_tried() and
        (self.vm.interp_steps >= gt.jit_step_thresh / 2 or heavy_step);
    return if (!near_jit and self.can_fast_serial_batch(level_end))
        self.step_serial_packed_batch(lvl, level_end, deadlock)
    else
        self.step_serial_state(lvl, level_end, deadlock);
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
    if (self.live_obs) |obs| {
        if (!obs.plan.auto_mode or obs.steps < obs.upgrade_at_steps) return;
    }
    if (self.active_jit_tried()) return;
    const gt = plan.GeneralThresholds;
    if (self.vm.interp_steps < gt.jit_step_thresh and
        self.count() < gt.jit_state_thresh and
        frontier_len < gt.jit_frontier_thresh)
    {
        return;
    }
    assert(self.env.frozen);
    self.leaf_pred_cache.note_jit_compile(self.vm.interp_steps, self.head);
    if (self.packed_active) {
        try self.packed_code.ensure_jit(
            self.gpa,
            &self.env.compiled,
            &self.env.pool,
            &self.packed_schema,
        );
    } else {
        try self.env.compiled.ensure_jit(self.env.gpa, &self.env.pool);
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
    if (!obs.should_promote_level(self.count(), front_end - front_first)) {
        if (obs.disabled and obs.promoted_declined == null) self.live_obs = null;
        return false;
    }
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
    } else if (self.packed_sym.active) {
        self.direct_sym.begin_level();
    } else {
        self.advance_record_accs(level_end);
    }
}

fn record_obs_delta(self: *Checker, vm0: u64, fb0: u64, gen0: u64) void {
    if (comptime !build_options.enable_jit) return;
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

pub fn step_serial_state(
    self: *Checker,
    lvl: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(self.head < level_end);
    assert(self.metadata_valid());
    return step_serial_at(self, self.head, lvl, level_end, deadlock);
}

fn step_serial_at(
    self: *Checker,
    sid: u32,
    lvl: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!?Failure {
    assert(sid < level_end);
    assert(self.head < level_end);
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
        if (comptime disk_store.is_wasm) {
            if (at_level_end) {
                try front.advance(self.env, self.gpa, self.count());
                self.direct_sym.begin_level();
            }
        } else {
            if (try self.advance_or_flush_frontier(front, level_end, level_end, false)) |f| {
                return f;
            }
        }
    } else {
        self.env.reset_scratch();
    }
    if (comptime !disk_store.is_wasm) {
        if (at_level_end) {
            if (try self.maybe_save_checkpoint(lvl)) |f| return f;
        }
    }
    return null;
}

pub inline fn disk_frontier_active(self: *const Checker) bool {
    assert(self.metadata_valid());
    assert(self.n == self.env.var_count());
    if (comptime disk_store.is_wasm) return false;
    return self.opts.store_dir != null and
        self.frontier != null and self.env.ctx.io != null;
}

pub inline fn now_ms(self: *const Checker) i64 {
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

pub inline fn prepare_disk_state(self: *Checker) BfsError!?Failure {
    assert(self.head < self.count());
    if (comptime disk_store.is_wasm) return null;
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
    if (comptime disk_store.is_wasm) return;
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
    if (comptime disk_store.is_wasm) return;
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
    if (self.opts.fp_mem_mib > 0 and
        self.opts.fp_mem_mib <= plan.GeneralThresholds.tight_batch_fp_mem_mib)
    {
        return disk_parallel_batch_tight;
    }
    if (self.mem.pressure() != .ok) return disk_parallel_batch_tight;
    return disk_parallel_batch_max;
}

pub fn current_batch_end(self: *const Checker, level_end: u32) u32 {
    assert(self.head < level_end);
    assert(level_end <= self.count());
    if (!self.disk_frontier_active()) {
        if (self.record and self.opts.workers > 1) {
            return @min(level_end, self.head + 16_384);
        }
        if (self.opts.workers > 1) {
            return @min(level_end, self.head +| 65_536);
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
    if (comptime disk_store.is_wasm) return;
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
