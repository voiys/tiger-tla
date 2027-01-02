//! Checker checkpoint decoding and parallel-level readiness.
const build_options = @import("build_options");
const builtin = @import("builtin");
const std = @import("std");
const assert = std.debug.assert;
const disk_store = @import("disk_store.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const packed_row = @import("packed_row.zig");
const plan = @import("plan.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const no_parent = fpset_mod.no_parent;
const disk_seen_id = fpset_mod.disk_seen_id;
const Frontier = frontier_mod.Frontier;

const gb_checker = @import("general_bfs_checker.zig");
const gb_common = @import("general_bfs_common.zig");
const gb_pool = @import("general_bfs_pool.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const parallel_frontier_min_default = gb_common.parallel_frontier_min_default;
const BfsError = general_bfs.BfsError;
const Failure = gb_sym_util.Failure;

const ckpt_format_version = Checker.ckpt_format_version;
const ckpt_flag_frontier = Checker.ckpt_flag_frontier;
const ckpt_flag_disk_fp = Checker.ckpt_flag_disk_fp;
const ckpt_flag_trace_log = Checker.ckpt_flag_trace_log;
const CkptHeader = Checker.CkptHeader;

pub fn reset_partial_ckpt(self: *Checker) void {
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

pub fn load_checkpoint(self: *Checker, dir: []const u8) BfsError!?Failure {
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

pub fn read_ckpt_header(cur: *disk_store.Cursor) disk_store.StoreError!CkptHeader {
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

pub fn validate_ckpt_header(self: *const Checker, hdr: CkptHeader) disk_store.StoreError!void {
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

pub fn decode_ckpt_all(
    self: *Checker,
    dir: []const u8,
    cur: *disk_store.Cursor,
) disk_store.StoreError!void {
    assert(self.count() == 0);
    assert(dir.len > 0);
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

pub fn decode_ckpt_disk_fp(self: *Checker, dir: []const u8) disk_store.StoreError!void {
    assert(dir.len > 0);
    assert(self.disk_fp == null);
    const work_dir = self.opts.store_dir orelse dir;
    const budget = self.fp_budget orelse disk_store.compute_fp_budget(
        if (self.opts.fp_mem_mib > 0)
            self.opts.fp_mem_mib
        else
            plan.GeneralThresholds.default_fp_mem_mib,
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

pub fn decode_ckpt_meta(
    self: *Checker,
    dir: []const u8,
    cur: *disk_store.Cursor,
    hdr: CkptHeader,
    has_trace_log: bool,
) disk_store.StoreError!void {
    assert(self.parent.items.len == 0);
    assert(dir.len > 0);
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

pub fn decode_ckpt_perm_outdeg(
    self: *Checker,
    cur: *disk_store.Cursor,
    hdr: CkptHeader,
) disk_store.StoreError!void {
    assert(self.state_perm.items.len == 0);
    assert(self.outdeg.items.len == 0);
    assert(cur.pos <= cur.data.len);
    const gpa = self.gpa;
    const splen = try cur.read_u32();
    const expect_sp: u32 = if (self.perms.items.len > 0) hdr.total else 0;
    if (splen != expect_sp) return error.CorruptData;
    if (cur.data.len - cur.pos < @as(u64, splen) * 4) return error.TruncatedStream;
    try self.state_perm.resize(gpa, splen);
    for (self.state_perm.items) |*sp| {
        const p = try cur.read_u32();
        if (p > self.perms.items.len) return error.CorruptData;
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

pub fn decode_ckpt_ram_trace(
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

pub fn decode_ckpt_frontier_trace(
    self: *Checker,
    cur: *disk_store.Cursor,
    hdr: CkptHeader,
) disk_store.StoreError!void {
    assert(self.frontier != null);
    assert(self.step.items.len == 0);
    assert(self.step_act.items.len == 0);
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

pub fn decode_ckpt_full_trace(
    self: *Checker,
    cur: *disk_store.Cursor,
    hdr: CkptHeader,
) disk_store.StoreError!void {
    assert(self.frontier == null);
    assert(self.level.items.len == 0);
    assert(self.act.items.len == 0);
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

pub fn decode_ckpt_fps(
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

fn rebuild_ckpt_exact_keys(self: *Checker, perm_rows: usize) disk_store.StoreError!void {
    assert(self.exact_keys_active());
    assert(perm_rows <= self.count());
    var j: usize = 0;
    while (j < perm_rows) : (j += 1) {
        const seed: u32 = if (self.perms.items.len > 0) self.state_perm.items[j] else 0;
        const key = self.fingerprint_full(self.row(@intCast(j)), seed) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else error.CorruptData;
        };
        self.store_exact_key(key) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else error.CorruptData;
        };
        self.env.reset_scratch();
    }
}

pub fn decode_ckpt_states(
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
    if (self.exact_keys_active() and (self.env.view != null or self.has_symmetry())) {
        try rebuild_ckpt_exact_keys(self, perm_rows);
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

pub fn current_level_end(self: *Checker, lvl: u32) u32 {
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
    assert(end > self.head);
    assert(end <= total);
    return end;
}

pub fn can_parallel_base(self: *const Checker) bool {
    assert(self.metadata_valid());
    assert(self.n == self.env.var_count());
    if (comptime builtin.target.os.tag == .freestanding) return false;
    if (self.parallel_disabled) return false;
    if (self.live_obs != null) return false;
    if (!self.env.compiled.parallel_safe) return false;
    if (self.hooks) |h| {
        if (h.on_step_fn != null) return false;
    }
    if (self.env.possible.items.len > 0) return false;
    if (self.opts.continue_on_error) return false;
    return true;
}

pub fn setup_unpacked_pool(
    self: *Checker,
    pool: *gb_pool.GeneralWorkerPool,
    wcount: u32,
    batch_len: u32,
    batch_end: u32,
    level_end: u32,
    deadlock: bool,
) BfsError!void {
    const fine: u32 = @max(@as(u32, 1), @min(@as(u32, 8), batch_len / (wcount * 4)));
    const narrow = batch_len < parallel_frontier_min_default;
    const min_c: u32 = if (narrow) fine else 8;
    const max_c: u32 = if (narrow) fine else 64;
    try self.setup_pool_batch(
        pool,
        wcount,
        batch_len,
        batch_end,
        level_end,
        deadlock,
        min_c,
        max_c,
        false,
    );
}

pub fn parallel_work_ready(self: *const Checker, frontier_len: u32) bool {
    assert(self.metadata_valid());
    assert(self.opts.workers >= 1);
    const narrow_eligible = self.packed_active and !self.record and !self.dense_active and
        !self.has_symmetry() and !self.packed_sym.active and self.frontier != null and
        self.narrow_streak >= gb_common.relaxed_narrow_streak_min and
        (self.count() >= gb_common.relaxed_min_states or
            self.vm.interp_steps >= gb_common.relaxed_min_vm_steps);
    return plan.parallel_work_ready(.{
        .spawned = self.worker_pool != null,
        .packed_active = self.packed_active,
        .packed_jit = self.packed_code.jit.buf.code_ptr != null,
        .record = self.record,
        .has_sym = self.has_symmetry(),
        .spilled_disk = self.disk_frontier_active() and self.has_spilled_fps(),
        .has_implied_actions = self.env.implied_actions.items.len > 0,
        .parallel_min_frontier = self.parallel_min_frontier,
        .frontier_len = frontier_len,
        .head = self.head,
        .generated = self.generated -| self.init_generated,
        .n_actions = self.env.actions.items.len,
        .eval_fallbacks = self.eval_fallbacks,
        .workers = self.opts.workers,
        .narrow_eligible = narrow_eligible,
        .steps_per_parent = self.leaf_pred_cache.steps_per_parent(
            self.vm.interp_steps,
            self.head,
        ),
    });
}

pub fn can_parallel_level(self: *const Checker, frontier_len: u32) bool {
    assert(self.metadata_valid());
    assert(self.opts.workers >= 1);
    if (comptime !build_options.enable_threads) return false;
    if (!self.can_parallel_base() or self.env.loaded_trace_len > 0) return false;
    const spilled_disk = self.disk_frontier_active() and self.has_spilled_fps();
    if (self.opts.workers <= 1 and !spilled_disk) return false;
    return self.parallel_work_ready(frontier_len);
}

pub fn can_relaxed_level(self: *const Checker, frontier_len: u32) bool {
    assert(self.metadata_valid());
    assert(self.opts.workers >= 1);
    if (comptime !build_options.enable_threads) return false;
    if (!self.can_parallel_base() or self.opts.workers <= 1) return false;
    if (!self.can_delta_fp()) return false;
    if (!self.packed_active or self.record or self.env.view != null) return false;
    if (self.has_symmetry() or self.packed_sym.active) return false;
    if (self.env.live_props.items.len > 0 or self.hooks != null) return false;
    if (self.por_plan.active() or self.disk_frontier_active()) return false;
    if (self.fp_spill_limit > 0 or self.opts.exact_keys) return false;
    if (self.opts.continue_on_error or self.env.loaded_trace_len > 0) return false;
    if (self.opts.dfid_depth > 0 or self.opts.max_states > 0) return false;
    if (self.opts.cancel_flag != null) return false;
    if (self.max_distinct_cap > 0 or self.frontier == null or self.dense_active) return false;
    const front = &self.frontier.?;
    if (self.head != front.first or front.next_packed.items.len != 0 or
        front.next_narrow.is_active()) return false;
    if (self.narrow_streak < gb_common.relaxed_narrow_streak_min) return false;
    if (frontier_len >= gb_common.relaxed_narrow_per_worker * self.opts.workers) return false;
    if (self.count() > gb_common.relaxed_max_entry_states) return false;
    return self.count() >= gb_common.relaxed_min_states or
        self.vm.interp_steps >= gb_common.relaxed_min_vm_steps;
}

pub inline fn read_packed_row(
    self: *const Checker,
    sid: u32,
    buf: *[packed_row.max_flat_slots]packed_row.LeafId,
) []const packed_row.LeafId {
    assert(self.packed_active);
    const stride: usize = self.packed_schema.total_slots;
    if (self.frontier) |*front| {
        assert(sid >= front.first);
        if (front.curr_narrow.is_active()) {
            return front.curr_narrow.read_row(sid - front.first, buf);
        }
        return front.curr_packed.items[(sid - front.first) * stride ..][0..stride];
    }
    return self.packed_all.read_row(sid, buf);
}

pub fn advance_record_accs(self: *Checker, next_first: u32) void {
    assert(self.packed_active);
    assert(self.frontier == null);
    value.truncate_list(&self.record_curr_accs, 0);
    std.mem.swap(std.ArrayList(value.Fp128), &self.record_curr_accs, &self.record_next_accs);
    self.record_accs_first = next_first;
    assert(self.record_curr_accs.items.len == self.count() - next_first);
}
