//! Level-synchronous parallel online safety monitor (`on_level_commit_fn`).
//!
//! Reuses `pipeline_live_morsels`'s L0 `WorkerPool` morsel runner for newly committed
//! states and advances safety tableaux level-synchronously over committed `Checker` edges
//! directly (zero duplicate `edge_head`/`edge_nodes` copy, zero mutexes, zero `ast.zig`).
//! No function here calls itself.
const std = @import("std");
const assert = std.debug.assert;
const fpset_mod = @import("general_bfs_fpset.zig");
const general_bfs = @import("general_bfs.zig");
const intern = @import("intern.zig");
const liveness = @import("liveness.zig");
const pipe_base = @import("pipeline_base.zig");
const pipe_live_morsels = @import("pipeline_live_morsels.zig");
const pipe_live_report = @import("pipeline_live_report.zig");
const pipe_lowered = @import("pipeline_lowered.zig");
const worker_pool_mod = @import("worker_pool.zig");

const Allocator = std.mem.Allocator;
const WorkerPool = worker_pool_mod.WorkerPool;
const max_w = fpset_mod.max_general_workers;
const invalid = intern.invalid_id;
const OomError = pipe_base.OomError;
const Run = pipe_lowered.Run;
const Lowered = pipe_lowered.Lowered;
const LevelView = general_bfs.LevelView;
const LevelCommitOutcome = general_bfs.LevelCommitOutcome;
const cache_line = std.atomic.cache_line;
const par_wave_min: usize = 256;

const ParentLink = struct { prev_state: u32, prev_part: u32, act: i32 };
const WaveItem = struct { tr_idx: u32, state: u32, part: u32 };
const Disc = struct { tr_idx: u32, dst: u32, q: u32, src: u32, p: u32, act: i32 };
const ChunkSpan = struct { wid: u16 = 0, start: u32 = 0, end: u32 = 0 };
const ParTracker = struct {
    prop_idx: u32,
    tab: *const liveness.Tableau,
    parents: std.AutoHashMapUnmanaged(u64, ParentLink) = .empty,
};

const HitKey = struct {
    dst: u32 = invalid,
    prop_idx: u32 = invalid,
    src: u32 = invalid,
    edge_ord: u32 = invalid,
    src_part: u32 = invalid,
    act: i32 = -1,
    tr_idx: u32 = invalid,

    fn lt(a: HitKey, b: HitKey) bool {
        assert((a.dst == invalid) == (a.tr_idx == invalid));
        assert((b.dst == invalid) == (b.tr_idx == invalid));
        const ka = [5]u32{ a.src, a.edge_ord, a.prop_idx, a.dst, a.src_part };
        const kb = [5]u32{ b.src, b.edge_ord, b.prop_idx, b.dst, b.src_part };
        for (ka, kb) |x, y| if (x != y) return x < y;
        return false;
    }
};

inline fn pair_key(s: u32, p: u32) u64 {
    assert(s != invalid);
    assert(p != invalid);
    return (@as(u64, s) << 32) | p;
}

const BitEvalCtx = struct {
    atom_slot: []const u32,
    atom_bits: []const std.ArrayList(u64),

    fn ev(self: *const BitEvalCtx) liveness.SafetyEval {
        assert(self.atom_bits.len <= self.atom_slot.len);
        assert(self.atom_slot.len <= invalid);
        return .{ .ctx = self, .eval_atom_fn = eval_atom };
    }

    fn eval_atom(raw: *const anyopaque, s: u32, aid: u32) liveness.EvalError!bool {
        const self: *const BitEvalCtx = @ptrCast(@alignCast(raw));
        assert(aid < self.atom_slot.len);
        const slot = self.atom_slot[aid];
        assert(slot != invalid);
        return (self.atom_bits[slot].items[s >> 6] & (@as(u64, 1) << @intCast(s & 63))) != 0;
    }
};

pub fn can_use(run: Run, low: *const Lowered) bool {
    assert(run.env.frozen);
    assert(run.opts.workers >= 1);
    if (comptime pipe_live_morsels.is_wasm_target) return false;
    if (run.opts.workers <= 1 or !run.opts.record_graph or run.opts.continue_on_error) return false;
    if (run.opts.store_dir != null and
        (run.opts.fp_mem_mib > 0 or run.opts.fp_spill_threshold > 0)) return false;
    if (run.env.is_worker or !run.env.compiled.parallel_safe) return false;
    const mon = low.safety_mon orelse return false;
    return mon.trackers.items.len > 0;
}

fn tab_particle_holds(
    pool: *const liveness.TempExprPool,
    tab: *const liveness.Tableau,
    p: u32,
    s: u32,
    ev: liveness.SafetyEval,
) liveness.Error!bool {
    assert(p < tab.particles.items.len);
    assert(s != invalid);
    for (tab.preds_of(p)) |pred| {
        if (!try liveness.eval_state_temp(pool, pred, s, ev)) return false;
    }
    return true;
}

const WaveJob = struct {
    mon: *const ParSafetyMonitor,
    view: LevelView,
    bit_ev: liveness.SafetyEval,
    chunk_size: u32,
    num_chunks: u32,
    n_threads: u32,
    chunk_meta: []ChunkSpan,
    worker_disc: []std.ArrayList(Disc),
    worker_hits: []HitKey,
    next_chunk: std.atomic.Value(u32) align(cache_line) = .init(0),
    aborted: std.atomic.Value(bool) align(cache_line) = .init(false),
    oom: std.atomic.Value(bool) align(cache_line) = .init(false),
    step_fail: std.atomic.Value(bool) align(cache_line) = .init(false),
};

fn expand_wave_item(
    job: *WaveJob,
    item: WaveItem,
    disc: *std.ArrayList(Disc),
    best: *HitKey,
) liveness.Error!void {
    assert(item.state < job.view.lvl_end);
    assert(item.tr_idx < job.mon.trackers.len);
    const mon = job.mon;
    const tr = &mon.trackers[item.tr_idx];
    const es = mon.edge_offsets.items[item.state];
    const ee = mon.edge_offsets.items[item.state + 1];
    const succs = tr.tab.succ_of(item.part);
    var stutter = false;
    for (es..@as(usize, ee) + 1) |e| {
        if (e == ee and stutter) break;
        const dst = if (e == ee) item.state else job.view.edge_to[e];
        const act = if (e == ee) -1 else job.view.edge_act[e];
        if (dst == item.state) stutter = true;
        for (succs) |q| {
            if (tr.parents.contains(pair_key(dst, q))) continue;
            if (!try tab_particle_holds(&mon.low.pool, tr.tab, q, dst, job.bit_ev)) continue;
            if (tr.tab.particles.items[q].next.len == 0) {
                const hk: HitKey = .{
                    .dst = dst,
                    .prop_idx = tr.prop_idx,
                    .src = item.state,
                    .edge_ord = @intCast(e - es),
                    .src_part = item.part,
                    .act = act,
                    .tr_idx = item.tr_idx,
                };
                if (hk.lt(best.*)) best.* = hk;
            } else try disc.append(mon.gpa, .{
                .tr_idx = item.tr_idx,
                .dst = dst,
                .q = q,
                .src = item.state,
                .p = item.part,
                .act = act,
            });
        }
    }
}

fn wave_worker_cb(ctx_ptr: *anyopaque, tid: u32) void {
    const job: *WaveJob = @ptrCast(@alignCast(ctx_ptr));
    if (tid >= job.n_threads or job.aborted.load(.acquire)) return;
    assert(tid < job.worker_disc.len);
    assert(tid < job.worker_hits.len);
    const disc = &job.worker_disc[tid];
    const best = &job.worker_hits[tid];
    const wave = job.mon.curr_wave.items;
    const total: u32 = @intCast(wave.len);
    while (!job.aborted.load(.acquire)) {
        const cid = job.next_chunk.fetchAdd(1, .monotonic);
        if (cid >= job.num_chunks) return;
        const st: u32 = cid * job.chunk_size;
        const en: u32 = @min(st + job.chunk_size, total);
        const ds: u32 = @intCast(disc.items.len);
        for (wave[st..en]) |item| {
            expand_wave_item(job, item, disc, best) catch |err| {
                const flag = if (err == error.OutOfMemory) &job.oom else &job.step_fail;
                flag.store(true, .release);
                job.aborted.store(true, .release);
                return;
            };
        }
        const span: ChunkSpan = .{
            .wid = @intCast(tid),
            .start = ds,
            .end = @intCast(disc.items.len),
        };
        job.chunk_meta[cid] = span;
    }
}

pub const ParSafetyMonitor = struct {
    gpa: Allocator,
    run: Run,
    low: *Lowered,
    atom_ids: []u32,
    atom_slot: []u32,
    atom_bits: []std.ArrayList(u64),
    slices: [][]u64,
    edge_offsets: std.ArrayList(u32) = .empty,
    init_count: u32 = 0,
    prev_states: u32 = 0,
    prev_lvl_end: u32 = 0,
    cur_dist: u32 = 0,
    trackers: []ParTracker,
    curr_wave: std.ArrayList(WaveItem) = .empty,
    next_wave: std.ArrayList(WaveItem) = .empty,
    pool: ?WorkerPool = null,
    pending_hit: ?liveness.SafetyHit = null,
    pending_state: u32 = invalid,
    done: bool = false,
    fallback: bool = false,

    pub fn init(run: Run, low: *Lowered) OomError!?ParSafetyMonitor {
        assert(run.env.frozen);
        assert(run.opts.workers > 0);
        if (!can_use(run, low)) return null;
        const gpa = run.gpa;
        const mon = &low.safety_mon.?;
        const n_atoms = low.lw.atoms.items.len;
        const slot = try gpa.alloc(u32, n_atoms);
        errdefer gpa.free(slot);
        @memset(slot, invalid);
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(gpa);
        for (mon.trackers.items) |*tr| {
            try pipe_live_morsels.collect_safety_atoms(gpa, &low.pool, &tr.tab, slot, &ids);
        }
        if (!pipe_live_morsels.safety_atoms_parallel_safe(run, low, ids.items)) {
            ids.deinit(gpa);
            gpa.free(slot);
            return null;
        }
        const atom_ids = try ids.toOwnedSlice(gpa);
        errdefer gpa.free(atom_ids);
        const atom_bits = try gpa.alloc(std.ArrayList(u64), atom_ids.len);
        @memset(atom_bits, .empty);
        errdefer gpa.free(atom_bits);
        const slices = try gpa.alloc([]u64, n_atoms);
        @memset(slices, &.{});
        errdefer gpa.free(slices);
        const trackers = try gpa.alloc(ParTracker, mon.trackers.items.len);
        for (mon.trackers.items, 0..) |*tr, i| {
            trackers[i] = .{ .prop_idx = tr.prop_idx, .tab = &tr.tab };
        }
        return .{
            .gpa = gpa,
            .run = run,
            .low = low,
            .atom_ids = atom_ids,
            .atom_slot = slot,
            .atom_bits = atom_bits,
            .slices = slices,
            .trackers = trackers,
        };
    }

    pub fn deinit(self: *ParSafetyMonitor) void {
        assert(self.trackers.len > 0);
        assert(self.atom_bits.len == self.atom_ids.len);
        if (self.pending_hit) |*h| h.deinit(self.gpa);
        self.pending_hit = null;
        if (self.pool) |*p| p.deinit();
        for (self.trackers) |*tr| tr.parents.deinit(self.gpa);
        for (self.atom_bits) |*b| b.deinit(self.gpa);
        self.gpa.free(self.trackers);
        self.gpa.free(self.atom_bits);
        self.gpa.free(self.slices);
        self.gpa.free(self.atom_ids);
        self.gpa.free(self.atom_slot);
        self.edge_offsets.deinit(self.gpa);
        self.curr_wave.deinit(self.gpa);
        self.next_wave.deinit(self.gpa);
    }

    pub fn reset(self: *ParSafetyMonitor) void {
        assert(self.trackers.len > 0);
        assert(self.atom_bits.len == self.atom_ids.len);
        if (self.pending_hit) |*h| h.deinit(self.gpa);
        self.pending_hit = null;
        self.pending_state = invalid;
        self.low.live_ir.invalidate_packed(self.gpa);
        for (self.atom_bits) |*b| b.clearRetainingCapacity();
        for (self.trackers) |*tr| tr.parents.clearRetainingCapacity();
        self.edge_offsets.clearRetainingCapacity();
        self.curr_wave.clearRetainingCapacity();
        self.next_wave.clearRetainingCapacity();
        self.init_count = 0;
        self.prev_states = 0;
        self.prev_lvl_end = 0;
        self.cur_dist = 0;
        self.done = false;
    }

    pub fn record_pending(
        self: *ParSafetyMonitor,
        hit: liveness.SafetyHit,
        state_id: u32,
    ) void {
        assert(hit.states.len > 0);
        assert(state_id != invalid);
        if (self.pending_hit == null) {
            self.pending_hit = hit;
            self.pending_state = state_id;
        } else {
            var hm = hit;
            hm.deinit(self.gpa);
        }
    }

    pub fn take_pending_raw(self: *ParSafetyMonitor) ?liveness.SafetyHit {
        assert(self.trackers.len > 0);
        assert((self.pending_hit == null) == (self.pending_state == invalid));
        const hit = self.pending_hit orelse return null;
        self.pending_hit = null;
        self.pending_state = invalid;
        return hit;
    }

    pub fn on_level_commit(
        self: *ParSafetyMonitor,
        view: LevelView,
        hooks: general_bfs.TemporalHooks,
    ) OomError!LevelCommitOutcome {
        assert(view.lvl_start < view.lvl_end);
        assert(hooks.on_source_done_fn != null);
        if (self.fallback) return .fallback;
        if (view.lvl == 1 and view.lvl_start == 0 and self.prev_lvl_end != 0) self.reset();
        if (view.lvl == 1) self.init_count = view.lvl_end;
        const eval_res = try self.eval_level_atoms(view);
        try self.extend_edge_offsets(view);
        switch (eval_res) {
            .ok => {},
            .pool_failed => return self.mark_fallback(),
            .eval_failed => {
                const outcome = try self.replay_prefix_eval_error(view);
                if (outcome != .ok) return outcome;
                return self.complete_sources(view, hooks);
            },
        }
        if (self.cur_dist == 0) {
            const sr = try self.seed_inits(view);
            if (sr != .ok) return if (sr == .fallback) self.mark_fallback() else sr;
        }
        const final_lvl = view.lvl_end == view.state_count;
        while (self.curr_wave.items.len > 0 and
            (final_lvl or self.cur_dist <= view.lvl))
        {
            const wr = try self.step_wave(view);
            if (wr != .ok) return if (wr == .fallback) self.mark_fallback() else wr;
        }
        if (final_lvl and self.pending_hit == null) self.done = true;
        return self.complete_sources(view, hooks);
    }

    fn complete_sources(
        self: *ParSafetyMonitor,
        view: LevelView,
        hooks: general_bfs.TemporalHooks,
    ) OomError!LevelCommitOutcome {
        assert(view.lvl_end <= view.state_count);
        assert(self.prev_lvl_end == view.lvl_end);
        const done = hooks.on_source_done_fn.?;
        for (view.lvl_start..view.lvl_end) |src| {
            if (try done(hooks.ctx, @intCast(src), view.lvl_end, view.state_count)) |hit| {
                return .{ .hit = hit };
            }
        }
        return .ok;
    }

    fn replay_prefix_eval_error(
        self: *ParSafetyMonitor,
        view: LevelView,
    ) OomError!LevelCommitOutcome {
        assert(view.lvl_end <= view.state_count);
        assert(self.init_count > 0);
        switch (try pipe_live_report.replay_safety_prefix_eval_err(
            self.run,
            self.low,
            view,
            self.edge_offsets.items,
            self.init_count,
        )) {
            .eval_error => |msg| {
                if (self.pending_hit) |*h| h.deinit(self.gpa);
                self.pending_hit = null;
                self.pending_state = invalid;
                return .{ .hit = .{ .eval_error = .{
                    .message = msg,
                    .fault = self.run.env.pool.fault(.succ_monitor),
                } } };
            },
            .violated => |hit| {
                self.record_pending(hit, hit.states[hit.states.len - 1]);
                return .ok;
            },
            .none => {
                self.fallback = true;
                return .ok;
            },
        }
    }

    fn mark_fallback(self: *ParSafetyMonitor) LevelCommitOutcome {
        assert(!self.fallback);
        assert(self.trackers.len > 0);
        self.fallback = true;
        return .fallback;
    }

    fn push_pair(
        self: *ParSafetyMonitor,
        ti: u32,
        dst: u32,
        q: u32,
        link: ParentLink,
        out: *std.ArrayList(WaveItem),
    ) OomError!void {
        assert(ti < self.trackers.len);
        assert(q < self.trackers[ti].tab.particles.items.len);
        const gop = try self.trackers[ti].parents.getOrPut(self.gpa, pair_key(dst, q));
        if (!gop.found_existing) {
            gop.value_ptr.* = link;
            try out.append(self.gpa, .{ .tr_idx = ti, .state = dst, .part = q });
        }
    }

    fn eval_level_atoms(
        self: *ParSafetyMonitor,
        view: LevelView,
    ) OomError!pipe_live_morsels.FillSafetyOutcome {
        assert(view.lvl_end <= view.state_count);
        assert(self.atom_ids.len == self.atom_bits.len);
        if (view.state_count <= self.prev_states or self.atom_ids.len == 0) {
            self.prev_states = view.state_count;
            return .ok;
        }
        try self.low.live_ir.ensure_jit(
            self.gpa,
            &self.run.env.pool,
            if (view.packed_graph) |pg| if (pg.has_packed()) &pg.schema else null else null,
        );
        const words: u32 = @intCast((@as(u64, view.state_count) + 63) / 64);
        for (self.atom_ids, 0..) |aid, si| {
            const b = &self.atom_bits[si];
            if (words > b.items.len) {
                const old = b.items.len;
                try b.resize(self.gpa, words);
                @memset(b.items[old..], 0);
            }
            self.slices[aid] = b.items;
        }
        const res = try pipe_live_morsels.fill_safety_atom_bits(
            self.run,
            self.low,
            view.all_rows,
            view.packed_graph,
            &self.pool,
            self.atom_ids,
            self.slices,
            self.prev_states,
            view.state_count,
        );
        if (res == .ok) self.prev_states = view.state_count;
        return res;
    }

    fn extend_edge_offsets(self: *ParSafetyMonitor, view: LevelView) OomError!void {
        assert(view.lvl_end <= view.state_count);
        if (view.lvl_end <= self.prev_lvl_end) return;
        try self.edge_offsets.resize(self.gpa, @as(usize, view.lvl_end) + 1);
        if (self.prev_lvl_end == 0) self.edge_offsets.items[0] = 0;
        var s: u32 = self.prev_lvl_end;
        while (s < view.lvl_end) : (s += 1) {
            const deg: u32 = if (s < view.edge_deg.len) view.edge_deg[s] else 0;
            self.edge_offsets.items[s + 1] = self.edge_offsets.items[s] + deg;
        }
        assert(self.edge_offsets.items[view.lvl_end] == view.edge_count);
        self.prev_lvl_end = view.lvl_end;
    }

    fn seed_inits(self: *ParSafetyMonitor, view: LevelView) OomError!LevelCommitOutcome {
        assert(self.cur_dist == 0);
        assert(view.lvl_end <= view.state_count);
        const bctx: BitEvalCtx = .{ .atom_slot = self.atom_slot, .atom_bits = self.atom_bits };
        const ev = bctx.ev();
        const root_link: ParentLink = .{ .prev_state = invalid, .prev_part = invalid, .act = -1 };
        for (0..view.lvl_end) |su| {
            const s: u32 = @intCast(su);
            for (self.trackers, 0..) |*tr, ti| {
                for (tr.tab.init.items) |p| {
                    const ok = tab_particle_holds(&self.low.pool, tr.tab, p, s, ev) catch |e| {
                        return if (e == error.OutOfMemory) error.OutOfMemory else .fallback;
                    };
                    if (!ok) continue;
                    if (tr.tab.particles.items[p].next.len == 0) {
                        const ti_u: u32 = @intCast(ti);
                        const hk: HitKey = .{ .dst = s, .prop_idx = tr.prop_idx, .tr_idx = ti_u };
                        self.record_pending(try self.reconstruct_hit(hk), s);
                        continue;
                    }
                    try self.push_pair(@intCast(ti), s, p, root_link, &self.curr_wave);
                }
            }
        }
        self.cur_dist = 1;
        return .ok;
    }

    fn step_wave(self: *ParSafetyMonitor, view: LevelView) OomError!LevelCommitOutcome {
        assert(self.curr_wave.items.len > 0);
        assert(self.cur_dist > 0);
        const n_items: u32 = @intCast(self.curr_wave.items.len);
        const want_nt: u32 = @intCast(@min(self.run.opts.workers, max_w));
        const io = self.run.env.ctx.io;
        const use_par = n_items >= par_wave_min and want_nt > 1 and
            try pipe_live_morsels.ensure_live_pool(self.gpa, io, &self.pool, want_nt);
        const nt: u32 = if (use_par) @min(want_nt, self.pool.?.worker_count) else 1;
        const clamped_cs = @max(@as(u32, 16), @min(@as(u32, 256), n_items / (nt * 4)));
        const cs: u32 = if (use_par) clamped_cs else n_items;
        const nc: u32 = (n_items + cs - 1) / cs;
        const cmeta = try self.gpa.alloc(ChunkSpan, nc);
        defer self.gpa.free(cmeta);
        const wdisc = try self.gpa.alloc(std.ArrayList(Disc), nt);
        @memset(wdisc, .empty);
        defer {
            for (wdisc) |*d| d.deinit(self.gpa);
            self.gpa.free(wdisc);
        }
        const whits = try self.gpa.alloc(HitKey, nt);
        defer self.gpa.free(whits);
        @memset(whits, .{});
        const bctx: BitEvalCtx = .{ .atom_slot = self.atom_slot, .atom_bits = self.atom_bits };
        var job: WaveJob = .{
            .mon = self,
            .view = view,
            .bit_ev = bctx.ev(),
            .chunk_size = cs,
            .num_chunks = nc,
            .n_threads = nt,
            .chunk_meta = cmeta,
            .worker_disc = wdisc,
            .worker_hits = whits,
        };
        if (use_par)
            self.pool.?.dispatch(@ptrCast(&job), wave_worker_cb)
        else
            wave_worker_cb(@ptrCast(&job), 0);
        if (job.oom.load(.acquire)) return error.OutOfMemory;
        if (job.step_fail.load(.acquire)) return .fallback;
        var win: HitKey = .{};
        for (whits) |hk| if (hk.lt(win)) {
            win = hk;
        };
        if (win.dst != invalid) {
            self.record_pending(try self.reconstruct_hit(win), win.dst);
        }
        self.next_wave.clearRetainingCapacity();
        for (cmeta) |cm| for (wdisc[cm.wid].items[cm.start..cm.end]) |d| {
            const lk: ParentLink = .{ .prev_state = d.src, .prev_part = d.p, .act = d.act };
            try self.push_pair(d.tr_idx, d.dst, d.q, lk, &self.next_wave);
        };
        std.mem.swap(std.ArrayList(WaveItem), &self.curr_wave, &self.next_wave);
        self.cur_dist += 1;
        return .ok;
    }

    fn reconstruct_hit(self: *const ParSafetyMonitor, win: HitKey) OomError!liveness.SafetyHit {
        assert(win.tr_idx < self.trackers.len);
        assert(win.dst != invalid);
        const tr = &self.trackers[win.tr_idx];
        var states: std.ArrayList(u32) = .empty;
        errdefer states.deinit(self.gpa);
        var actions: std.ArrayList(i32) = .empty;
        errdefer actions.deinit(self.gpa);
        try states.append(self.gpa, win.dst);
        try actions.append(self.gpa, win.act);
        var cs = win.src;
        var cp = win.src_part;
        while (cs != invalid) {
            const link = tr.parents.get(pair_key(cs, cp)).?;
            try states.append(self.gpa, cs);
            try actions.append(self.gpa, link.act);
            cs = link.prev_state;
            cp = link.prev_part;
        }
        std.mem.reverse(u32, states.items);
        std.mem.reverse(i32, actions.items);
        const st_sl = try states.toOwnedSlice(self.gpa);
        errdefer self.gpa.free(st_sl);
        const ac_sl = try actions.toOwnedSlice(self.gpa);
        return .{ .prop_idx = win.prop_idx, .states = st_sl, .actions = ac_sl };
    }
};
