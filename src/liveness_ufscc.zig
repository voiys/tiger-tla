//! Concurrent Bloemen-Laarman-van de Pol UFSCC (PPoPP 2016) over a read-only `Product`.
//! Delegates shared union-find / claim-bit ring / `ea` mask primitives to
//! `liveness_ufscc_shared.zig`. Checks acceptance under the root claim and uses local
//! Streett (`SF`) SCC pruning. Zero mutexes.
const std = @import("std");
const assert = std.debug.assert;
const dst_yield = @import("dst_yield.zig");
const liveness = @import("liveness.zig");
const liveness_checker = @import("liveness_checker.zig");
const liveness_normalize = @import("liveness_normalize.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_search = @import("liveness_search.zig");
const ufscc_sh = @import("liveness_ufscc_shared.zig");
const types = @import("types.zig");
const worker_pool_mod = @import("worker_pool.zig");

pub const WorkerEnvHandle = ufscc_sh.WorkerEnvHandle;
pub const WorkerFactory = ufscc_sh.WorkerFactory;
pub const UfsccShared = ufscc_sh.UfsccShared;

const Allocator = std.mem.Allocator;
const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const Error = liveness_pool.Error;
const Checker = liveness_checker.Checker;
const Search = liveness_search.Search;
const WorkerPool = worker_pool_mod.WorkerPool;

const Visitor = @import("liveness_ufscc_accept.zig").Visitor;
const discovery_limit = 1 << 30;
const Local = packed struct(u32) {
    disc: u30 = 0,
    on_local_s: bool = false,
    local_done: bool = false,
};
const list_next_mask = ufscc_sh.list_next_mask;
const state_unvisited = ufscc_sh.state_unvisited;
const state_dead = ufscc_sh.state_dead;

const DfsFrame = struct { node: u32, begin: u32, deg: u32, start: u32, step: u32 };
const PickAction = union(enum) {
    dead,
    pick: u32,
    collapse: struct { root: u32, target_disc: u32 },
};

const JobCtx = struct {
    gpa: Allocator,
    shared: *UfsccShared,
    pool: *const liveness_pool.TempExprPool,
    csr: *const types.CsrGraph,
    live: *const liveness.LiveGraph,
    norm: *const liveness_normalize.Normalized,
    tab: *const liveness_normalize.Tableau,
    prod: *const liveness.Product,
    ea: []const TempId,
    class: []const u32,
    masks: ufscc_sh.EaMasks,
    n_threads: u32,
    chunk_size: u32,
    num_chunks: u32,
    exhaustive: bool = false,
    factory: ?WorkerFactory,
    base_eval: liveness.GraphEvaluator,
};

const UfsccWorker = struct {
    job: *const JobCtx,
    tid: u32,
    chk: Checker,
    err_text: ?*const std.ArrayList(u8) = null,
    visitor: Visitor = .{},
    next_disc: u32 = 1,
    state: []Local,
    s_stack: std.ArrayList(DfsFrame) = .empty,
    r_stack: std.ArrayList(u32) = .empty,
    members: std.ArrayList(u32) = .empty,

    fn init(
        job: *const JobCtx,
        tid: u32,
        ev: liveness.GraphEvaluator,
        err_text: ?*const std.ArrayList(u8),
    ) Error!UfsccWorker {
        const gpa = job.gpa;
        const n = job.shared.n;
        assert(n == job.prod.node_count());
        assert(tid < job.n_threads);
        assert(n < discovery_limit);
        const state = try gpa.alloc(Local, n);
        errdefer gpa.free(state);
        @memset(state, .{});
        const chk = try Checker.init(gpa, job.pool, job.csr, job.live, ev);
        return .{
            .job = job,
            .tid = tid,
            .chk = chk,
            .err_text = err_text,
            .state = state,
        };
    }

    fn deinit(self: *UfsccWorker) void {
        const gpa = self.job.gpa;
        assert(self.state.len == self.job.shared.n);
        assert(self.next_disc <= self.state.len + 1);
        self.visitor.deinit(gpa);
        self.chk.deinit();
        gpa.free(self.state);
        self.s_stack.deinit(gpa);
        self.r_stack.deinit(gpa);
        self.members.deinit(gpa);
    }

    fn push_s(self: *UfsccWorker, u: u32, push_r: bool) Error!void {
        assert(u < self.job.shared.n);
        assert(!self.state[u].on_local_s);
        const begin = self.job.prod.adj_begin(u);
        const deg = self.job.prod.adj_begin(u + 1) - begin;
        const start: u32 = if (deg == 0)
            0
        else
            @intCast((@as(u64, self.tid) * 2654435761) % deg);
        assert(self.state[u].disc == 0);
        assert(self.next_disc <= self.state.len);
        self.state[u].disc = @intCast(self.next_disc);
        self.next_disc += 1;
        self.state[u].on_local_s = true;
        const fr: DfsFrame = .{ .node = u, .begin = begin, .deg = deg, .start = start, .step = 0 };
        try self.s_stack.append(self.job.gpa, fr);
        if (push_r) try self.r_stack.append(self.job.gpa, u);
    }

    fn trim_r_to_max(self: *UfsccWorker, max_disc: u32) void {
        const sh = self.job.shared;
        assert(self.r_stack.items.len <= sh.n);
        while (self.r_stack.items.len > 0) {
            const rt = self.r_stack.items[self.r_stack.items.len - 1];
            if (self.state[rt].disc <= max_disc and !sh.is_dead(sh.find(rt))) break;
            _ = self.r_stack.pop();
        }
    }

    fn unwind_dead(self: *UfsccWorker) void {
        const sh = self.job.shared;
        assert(self.s_stack.items.len <= sh.n);
        assert(self.r_stack.items.len <= sh.n);
        while (self.s_stack.items.len > 0) {
            const top = self.s_stack.items[self.s_stack.items.len - 1].node;
            if (!sh.is_dead(sh.find(top))) break;
            _ = self.s_stack.pop();
            self.state[top].on_local_s = false;
            self.state[top].local_done = true;
        }
        const max_disc: u32 = if (self.s_stack.items.len > 0)
            self.state[self.s_stack.items[self.s_stack.items.len - 1].node].disc
        else
            0;
        self.trim_r_to_max(max_disc);
    }

    fn collapse_r_to(self: *UfsccWorker, target_disc: u32, r_anchor: u32) void {
        assert(target_disc > 0);
        assert(r_anchor < self.job.shared.n);
        while (self.r_stack.items.len > 0) {
            const top = self.r_stack.items[self.r_stack.items.len - 1];
            if (self.state[top].disc <= target_disc) break;
            _ = self.r_stack.pop();
            if (self.job.shared.unite(top, r_anchor) == null) return self.unwind_dead();
        }
    }

    fn note_member(self: *const UfsccWorker, m: u32, unexp: *?u32, min_d: *u32) void {
        assert(m < self.job.shared.n);
        if (self.state[m].on_local_s) {
            min_d.* = @min(min_d.*, self.state[m].disc);
        } else if (!self.state[m].local_done and unexp.* == null) unexp.* = m;
    }

    fn min_stack_disc_in_ring(self: *const UfsccWorker, r_in: u32) u32 {
        const sh = self.job.shared;
        assert(r_in < sh.n);
        while (true) {
            const r = sh.find(r_in);
            if (sh.is_dead(r)) return invalid_id;
            const r_next = sh.try_claim_root(r) orelse {
                std.atomic.spinLoopHint();
                continue;
            };
            defer sh.release_list(r, r_next);
            if (sh.find(r) != r or sh.is_dead(r)) continue;
            var min_d: u32 = if (self.state[r].on_local_s) self.state[r].disc else invalid_id;
            var cur = r_next;
            var steps: u32 = 0;
            while (cur != r) : (steps += 1) {
                assert(steps < sh.n);
                if (self.state[cur].on_local_s) min_d = @min(min_d, self.state[cur].disc);
                cur = sh.list_next[cur].load(.acquire) & list_next_mask;
            }
            return min_d;
        }
    }

    fn close_or_pick(self: *UfsccWorker, r: u32, r_next: u32) Error!PickAction {
        const sh = self.job.shared;
        assert(r < sh.n);
        dst_yield.yield_point(.ufscc_pick_before_walk);
        self.members.clearRetainingCapacity();
        var unexp: ?u32 = null;
        var min_d: u32 = invalid_id;
        try self.members.append(self.job.gpa, r);
        self.note_member(r, &unexp, &min_d);
        var cur = r_next;
        var steps: u32 = 0;
        while (cur != r) : (steps += 1) {
            assert(steps < sh.n);
            if (min_d == invalid_id and unexp == null) try self.members.append(self.job.gpa, cur);
            self.note_member(cur, &unexp, &min_d);
            cur = sh.list_next[cur].load(.acquire) & list_next_mask;
        }
        if (min_d != invalid_id) return .{ .collapse = .{ .root = r, .target_disc = min_d } };
        if (unexp) |m| return .{ .pick = m };
        const non_trivial = self.members.items.len > 1 or sh.has_edge[r].load(.acquire) != 0;
        if (non_trivial and !sh.found_flag.load(.acquire)) {
            const acc = self.visitor.accepts(
                self.job,
                &self.chk,
                self.members.items,
            ) catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
                const msg = if (self.err_text) |et| et.items else "";
                sh.record_eval_err(self.job.gpa, msg);
                return .dead;
            };
            if (acc) sh.found_flag.store(true, .release);
        }
        dst_yield.yield_point(.ufscc_mark_dead_before_commit);
        for (self.members.items) |m| sh.node_state[m].store(state_dead, .release);
        return .dead;
    }

    fn pick_from_list(self: *UfsccWorker, u: u32) Error!PickAction {
        const sh = self.job.shared;
        assert(u < sh.n);
        while (true) {
            if (sh.found_flag.load(.acquire)) return .dead;
            const r = sh.find(u);
            if (sh.is_dead(r)) return .dead;
            const r_next = sh.try_claim_root(r) orelse {
                std.atomic.spinLoopHint();
                continue;
            };
            defer sh.release_list(r, r_next);
            if (sh.find(r) != r or sh.is_dead(r)) continue;
            return self.close_or_pick(r, r_next);
        }
    }

    fn handle_edge(self: *UfsccWorker, u: u32, j: u32) Error!bool {
        const sh = self.job.shared;
        const w = self.job.prod.adj_to_of(u, j);
        assert(u < sh.n);
        assert(w < sh.n);
        if (!self.job.prod.is_active(w)) return false;
        if (!self.job.masks.edge_ok_at(j) or !self.job.masks.node_ok_at(w)) return false;
        const rw = sh.find(w);
        if (sh.is_dead(rw)) return false;
        if (w == u) {
            sh.mark_has_edge(rw);
            return false;
        }
        const ru = sh.find(u);
        if (self.state[w].on_local_s) {
            if (rw != ru and sh.unite(u, w) == null) {
                self.unwind_dead();
                return true;
            }
            if (rw == ru) sh.mark_has_edge(ru);
            self.collapse_r_to(self.state[w].disc, w);
            return false;
        }
        if (self.state[w].local_done) {
            if (rw == ru) {
                sh.mark_has_edge(ru);
                return false;
            }
            const merged = sh.unite(u, w) orelse {
                self.unwind_dead();
                return true;
            };
            const td = self.min_stack_disc_in_ring(merged);
            if (td == invalid_id) {
                self.unwind_dead();
                return true;
            }
            self.collapse_r_to(td, merged);
            return false;
        }
        return self.descend_edge(u, w);
    }

    fn descend_edge(self: *UfsccWorker, u: u32, w: u32) Error!bool {
        const sh = self.job.shared;
        assert(!self.state[w].on_local_s);
        assert(!self.state[w].local_done);
        if (!sh.try_mark_live(w)) return false;
        const ru = sh.find(u);
        const rw = sh.find(w);
        if (sh.is_dead(ru)) {
            self.unwind_dead();
            return true;
        }
        if (sh.is_dead(rw)) return false;
        if (rw == ru) sh.mark_has_edge(ru);
        try self.push_s(w, rw != ru);
        return true;
    }

    fn finish_frame(self: *UfsccWorker, u: u32) Error!void {
        const sh = self.job.shared;
        assert(self.state[u].on_local_s);
        _ = self.s_stack.pop();
        self.state[u].on_local_s = false;
        self.state[u].local_done = true;
        const ru = sh.find(u);
        if (sh.is_dead(ru)) return self.unwind_dead();
        self.trim_r_to_max(self.state[u].disc);
        if (self.s_stack.items.len > 0) {
            const s_prev = self.s_stack.items[self.s_stack.items.len - 1].node;
            if (sh.find(s_prev) == ru) {
                self.trim_r_to_max(self.state[s_prev].disc);
                return;
            }
        }
        if (self.r_stack.items.len == 0) return;
        const r_top = self.r_stack.items[self.r_stack.items.len - 1];
        const max_disc: u32 = if (self.s_stack.items.len > 0)
            self.state[self.s_stack.items[self.s_stack.items.len - 1].node].disc
        else
            0;
        const rt_root = sh.find(r_top);
        if (sh.is_dead(rt_root)) return self.unwind_dead();
        if (self.s_stack.items.len > 0) {
            const s_prev = self.s_stack.items[self.s_stack.items.len - 1].node;
            if (sh.find(s_prev) == rt_root) {
                self.trim_r_to_max(self.state[s_prev].disc);
                return;
            }
        }
        if (self.state[r_top].disc <= max_disc and sh.find(u) != rt_root) return;
        switch (try self.pick_from_list(r_top)) {
            .dead => self.unwind_dead(),
            .pick => |m| if (!sh.is_dead(sh.find(m))) {
                try self.push_s(m, false);
            } else self.unwind_dead(),
            .collapse => |c| {
                self.collapse_r_to(c.target_disc, c.root);
                self.unwind_dead();
            },
        }
    }

    fn dfs_walk(self: *UfsccWorker, root: u32) Error!void {
        const sh = self.job.shared;
        assert(root < sh.n);
        if (self.state[root].local_done or sh.is_dead(sh.find(root))) return;
        if (!sh.try_mark_live(root)) return;
        try self.push_s(root, true);
        while (self.s_stack.items.len > 0) {
            if (sh.found_flag.load(.acquire)) return;
            const fr = &self.s_stack.items[self.s_stack.items.len - 1];
            const u = fr.node;
            if (sh.is_dead(sh.find(u))) {
                self.unwind_dead();
                continue;
            }
            if (fr.step >= fr.deg) {
                try self.finish_frame(u);
                continue;
            }
            const j = fr.begin + @as(u32, @intCast((@as(u64, fr.start) + fr.step) % fr.deg));
            fr.step += 1;
            _ = try self.handle_edge(u, j);
        }
        if (!sh.found_flag.load(.acquire)) {
            assert(self.s_stack.items.len == 0);
            assert(self.r_stack.items.len == 0);
        }
    }

    fn run_distributed(self: *UfsccWorker) Error!void {
        const sh = self.job.shared;
        const n = sh.n;
        assert(n > 0);
        assert(self.job.chunk_size > 0);
        while (true) {
            if (sh.found_flag.load(.acquire)) return;
            const ticket = sh.next_chunk.fetchAdd(1, .monotonic);
            if (ticket >= self.job.num_chunks) return;
            const cid = chunk_for_ticket(ticket, self.job.num_chunks, self.job.n_threads);
            const start = cid * self.job.chunk_size;
            const end = @min(start + self.job.chunk_size, n);
            var root = start;
            while (root < end) : (root += 1) {
                if (sh.found_flag.load(.acquire)) return;
                if (!self.job.prod.is_active(root) or !self.job.masks.node_ok_at(root)) continue;
                if (sh.node_state[root].load(.acquire) != state_unvisited) continue;
                try self.dfs_walk(root);
            }
        }
    }

    fn run_exhaustive(self: *UfsccWorker) Error!void {
        const n = self.job.shared.n;
        assert(n > 0);
        assert(self.job.n_threads >= 1);
        const offset: u32 = @intCast((@as(u64, self.tid) * n) / self.job.n_threads);
        var pass: u8 = 0;
        while (pass < 2) : (pass += 1) {
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                if (self.job.shared.found_flag.load(.acquire)) return;
                const root = (offset + i) % n;
                if (!self.job.prod.is_active(root) or !self.job.masks.node_ok_at(root)) continue;
                const st = self.job.shared.node_state[root].load(.acquire);
                if (st == state_dead or (pass == 0 and st != state_unvisited)) continue;
                try self.dfs_walk(root);
            }
        }
    }

    fn run(self: *UfsccWorker) Error!void {
        assert(self.job.shared.n > 0);
        assert(self.job.n_threads >= 1);
        if (self.job.exhaustive) return self.run_exhaustive();
        return self.run_distributed();
    }
};

pub fn chunk_size_for(n: u32, n_threads: u32) u32 {
    assert(n > 0);
    assert(n_threads >= 1);
    const target = n / @max(@as(u32, 1), n_threads * 16);
    const clamped = @min(@as(u32, 4096), @max(@as(u32, 64), target));
    assert(clamped >= 64);
    assert(clamped <= 4096);
    return clamped;
}

/// Bijection mapping ticket `0..num_chunks` to chunk IDs striped across `n_threads`,
/// spreading workers evenly across `0..n` on their first chunks while visiting every chunk once.
pub fn chunk_for_ticket(ticket: u32, num_chunks: u32, n_threads: u32) u32 {
    assert(ticket < num_chunks);
    assert(n_threads >= 1);
    const w = @min(n_threads, num_chunks);
    const base = num_chunks / w;
    const rem = num_chunks % w;
    const col = ticket / w;
    const row = ticket % w;
    const start = if (row < rem) row * (base + 1) else rem * (base + 1) + (row - rem) * base;
    const cid = start + col;
    assert(cid < num_chunks);
    return cid;
}

fn has_live_survivor(
    prod: *const liveness.Product,
    masks: ufscc_sh.EaMasks,
    shared: *UfsccShared,
    n: u32,
) bool {
    assert(n == shared.n);
    assert(n == prod.node_count());
    for (0..n) |i| {
        const u: u32 = @intCast(i);
        if (prod.is_active(u) and masks.node_ok_at(u) and !shared.is_dead(u)) return true;
    }
    return false;
}

fn finish_ufscc_dispatch(
    gpa: Allocator,
    shared: *UfsccShared,
    err_out: ?*std.ArrayList(u8),
) Error!bool {
    assert(shared.n > 0);
    assert(shared.uf_parent.len == shared.n);
    if (shared.oom_flag.load(.acquire)) return error.OutOfMemory;
    if (shared.eval_err_flag.load(.acquire)) {
        if (err_out) |eo| {
            eo.clearRetainingCapacity();
            if (shared.err_msg.len > 0) try eo.appendSlice(gpa, shared.err_msg);
        }
        return error.EvalFailed;
    }
    return shared.found_flag.load(.acquire);
}

fn ufscc_worker_cb(ctx_ptr: *anyopaque, tid: u32) void {
    const job: *const JobCtx = @ptrCast(@alignCast(ctx_ptr));
    if (tid >= job.n_threads) return;
    if (comptime dst_yield.enabled) dst_yield.init_thread(tid + 1);
    const sh = job.shared;
    if (sh.found_flag.load(.acquire)) return;
    var env_handle: ?WorkerEnvHandle = null;
    const ev = if (job.factory) |f| blk: {
        const h = f.open_fn(f.ctx, tid) catch |err| {
            if (err == error.OutOfMemory) return sh.record_stop(false, true);
            return sh.record_eval_err(job.gpa, "");
        };
        env_handle = h;
        break :blk h.evaluator;
    } else job.base_eval;
    defer if (env_handle) |h| job.factory.?.close_fn(job.factory.?.ctx, h);
    const err_p: ?*const std.ArrayList(u8) = if (env_handle) |h| h.err_text else null;
    var worker = UfsccWorker.init(job, tid, ev, err_p) catch return sh.record_stop(false, true);
    defer worker.deinit();
    worker.run() catch |err| {
        if (err == error.OutOfMemory) return sh.record_stop(false, true);
        const msg = if (worker.err_text) |et| et.items else "";
        sh.record_eval_err(job.gpa, msg);
    };
}

/// Runs concurrent UFSCC directly on `prod` for one `ea` equivalence class (capturing `err_out`).
pub fn check_product_ufscc_err(
    gpa: Allocator,
    main_chk: *Checker,
    norm: *const liveness_normalize.Normalized,
    tab: *const liveness_normalize.Tableau,
    prod: *const liveness.Product,
    ea: []const TempId,
    class: []const u32,
    pool: *WorkerPool,
    n_threads: u32,
    factory: ?WorkerFactory,
    err_out: ?*std.ArrayList(u8),
) Error!bool {
    assert(prod.has_inits);
    assert(class.len > 0);
    const n = prod.node_count();
    if (n == 0) return false;
    if (n >= discovery_limit) {
        var serial = try Search.init(main_chk, norm, tab, prod);
        defer serial.deinit();
        try serial.reset(ea, class);
        var witness = try serial.run() orelse return false;
        witness.deinit(gpa);
        return true;
    }
    var masks = try ufscc_sh.build_ea_masks(gpa, main_chk, prod, ea);
    defer masks.deinit(gpa);
    var shared = try UfsccShared.init(gpa, n);
    defer shared.deinit(gpa);
    const nt = @max(@as(u32, 1), @min(n_threads, pool.worker_count));
    const chunk = chunk_size_for(n, nt);
    const num_chunks = (n + chunk - 1) / chunk;
    var job: JobCtx = .{
        .gpa = gpa,
        .shared = &shared,
        .pool = main_chk.pool,
        .csr = main_chk.csr,
        .live = main_chk.live,
        .norm = norm,
        .tab = tab,
        .prod = prod,
        .ea = ea,
        .class = class,
        .masks = masks,
        .n_threads = nt,
        .chunk_size = chunk,
        .num_chunks = num_chunks,
        .factory = factory,
        .base_eval = main_chk.evaluator,
    };
    pool.dispatch(@ptrCast(&job), ufscc_worker_cb);
    if (try finish_ufscc_dispatch(gpa, &shared, err_out)) return true;
    if (has_live_survivor(prod, masks, &shared, n)) {
        job.exhaustive = true;
        pool.dispatch(@ptrCast(&job), ufscc_worker_cb);
        if (try finish_ufscc_dispatch(gpa, &shared, err_out)) return true;
        assert(!has_live_survivor(prod, masks, &shared, n));
    }
    return false;
}

/// Runs concurrent UFSCC directly on `prod` for one `ea` equivalence class (no serial fallback).
pub fn check_product_ufscc(
    gpa: Allocator,
    main_chk: *Checker,
    norm: *const liveness_normalize.Normalized,
    tab: *const liveness_normalize.Tableau,
    prod: *const liveness.Product,
    ea: []const TempId,
    class: []const u32,
    pool: *WorkerPool,
    n_threads: u32,
    factory: ?WorkerFactory,
) Error!bool {
    return check_product_ufscc_err(
        gpa,
        main_chk,
        norm,
        tab,
        prod,
        ea,
        class,
        pool,
        n_threads,
        factory,
        null,
    );
}

/// Checks `group` with concurrent UFSCC; on violation runs deterministic `Search` on that class.
pub fn check_group_ufscc(
    gpa: Allocator,
    main_chk: *Checker,
    norm: *const liveness_normalize.Normalized,
    group: u32,
    pool: *WorkerPool,
    n_threads: u32,
    factory: WorkerFactory,
) Error!?liveness.Counterexample {
    assert(group < norm.groups.items.len);
    assert(n_threads >= 1);
    const tab = &norm.groups.items[group].tableau;
    var prod = try liveness.build_product(main_chk, tab);
    defer prod.deinit(gpa);
    if (!prod.has_inits) return null;
    var class: std.ArrayList(u32) = .empty;
    defer class.deinit(gpa);
    for (norm.pems.items, 0..) |leader, li| {
        if (leader.group != group) continue;
        const ea = norm.range_lits(leader.ea);
        if (liveness.ea_seen_before(norm, group, @intCast(li))) continue;
        class.clearRetainingCapacity();
        for (norm.pems.items[li..], li..) |pem, pi| {
            if (pem.group != group or !std.mem.eql(TempId, norm.range_lits(pem.ea), ea)) continue;
            try class.append(gpa, @intCast(pi));
        }
        var eval_failed = false;
        const hit = check_product_ufscc(
            gpa,
            main_chk,
            norm,
            tab,
            &prod,
            ea,
            class.items,
            pool,
            n_threads,
            factory,
        ) catch |err| switch (err) {
            error.EvalFailed => blk: {
                eval_failed = true;
                break :blk true;
            },
            else => return err,
        };
        if (!hit) continue;
        var search = try Search.init(main_chk, norm, tab, &prod);
        defer search.deinit();
        try search.reset(ea, class.items);
        if (try search.run()) |cx| return cx;
        if (eval_failed) continue;
        return error.InternalNoPath;
    }
    return null;
}

test "T1621: chunk_for_ticket is an exact bijection across thread and chunk counts" {
    const testing = std.testing;
    var seen: [65]bool = undefined;
    var nt: u32 = 1;
    while (nt <= 12) : (nt += 1) {
        var nc: u32 = 1;
        while (nc <= 65) : (nc += 1) {
            @memset(seen[0..nc], false);
            var t: u32 = 0;
            while (t < nc) : (t += 1) {
                const cid = chunk_for_ticket(t, nc, nt);
                try testing.expect(!seen[cid]);
                seen[cid] = true;
            }
            for (seen[0..nc]) |s| try testing.expect(s);
        }
    }
}

fn expect_ufscc_workers(
    gpa: Allocator,
    pool: *const liveness_pool.TempExprPool,
    norm: *const liveness_normalize.Normalized,
    graph: *const types.CsrGraph,
    ev: liveness.GraphEvaluator,
    want_viol: bool,
) !void {
    const testing = std.testing;
    assert(norm.groups.items.len == 1);
    assert(norm.pems.items.len > 0);
    var live = try liveness.LiveGraph.build(gpa, graph);
    defer live.deinit(gpa);
    var chk = try Checker.init(gpa, pool, graph, &live, ev);
    defer chk.deinit();
    const tab = &norm.groups.items[0].tableau;
    const pem = norm.pems.items[0];
    var prod = try liveness.build_product(&chk, tab);
    defer prod.deinit(gpa);
    for ([_]u32{ 1, 2, 4, 8 }) |w| {
        var wp = try WorkerPool.init(gpa, w, null, worker_pool_mod.default_stack_size);
        defer wp.deinit();
        try wp.ensure_threads();
        const got = try check_product_ufscc(
            gpa,
            &chk,
            norm,
            tab,
            &prod,
            norm.range_lits(pem.ea),
            &.{0},
            &wp,
            w,
            null,
        );
        try testing.expectEqual(want_viol, got);
    }
}

test "T1621: distributed UFSCC matches serial Tarjan on giant SCC, DAG, and sparse EA at 1/2/4/8w" {
    const core = @import("liveness_tests_core.zig");
    const gpa = std.testing.allocator;
    const n_nodes: u32 = 320;
    var edges: std.ArrayList(core.TestEdge) = .empty;
    defer edges.deinit(gpa);
    for (0..n_nodes) |i| {
        const u: u32 = @intCast(i);
        try edges.append(gpa, .{ .src = u, .dst = (u + 1) % n_nodes, .act = 0 });
        if (u % 17 == 0) {
            try edges.append(gpa, .{ .src = u, .dst = (u + 13) % n_nodes, .act = 1 });
        }
    }
    var graph = try core.test_graph(gpa, n_nodes, &.{0}, edges.items);
    defer graph.deinit(gpa);
    var pool = try liveness_pool.TempExprPool.init(gpa);
    defer pool.deinit(gpa);
    const p = try pool.add_atom(gpa, .state_pred, 0);
    const prop = try pool.always(gpa, try pool.eventually(gpa, p));
    var norm = try liveness_normalize.normalize_temporal(gpa, &pool, &.{}, &.{prop});
    defer norm.deinit(gpa);
    const Ctx = struct {
        hit_at: u32,
        fn state_cb(raw: *const anyopaque, s: u32, _: u32) liveness.EvalError!bool {
            const self: *const @This() = @ptrCast(@alignCast(raw));
            return s == self.hit_at;
        }
        fn act_cb(
            _: *const anyopaque,
            _: u32,
            _: u32,
            _: i32,
            _: u32,
            _: u32,
        ) liveness.EvalError!bool {
            return true;
        }
    };
    for ([_]u32{ 250, 999 }) |hit| {
        const ctx: Ctx = .{ .hit_at = hit };
        const ev: liveness.GraphEvaluator = .{
            .ctx = &ctx,
            .state_atom_fn = Ctx.state_cb,
            .action_atom_fn = Ctx.act_cb,
            .enabled_angle_fn = Ctx.state_cb,
        };
        try expect_ufscc_workers(gpa, &pool, &norm, &graph, ev, true);
    }

    // Satisfied ring (0..159) + singleton DAG (160..319) with sparse EA (~p omits states 7, 319).
    edges.clearRetainingCapacity();
    for (0..160) |i| {
        const u: u32 = @intCast(i);
        try edges.append(gpa, .{ .src = u, .dst = (u + 1) % 160, .act = 0 });
    }
    try edges.append(gpa, .{ .src = 159, .dst = 160, .act = 0 });
    for (160..n_nodes - 1) |i| {
        const u: u32 = @intCast(i);
        try edges.append(gpa, .{ .src = u, .dst = u + 1, .act = 0 });
    }
    var g2 = try core.test_graph(gpa, n_nodes, &.{0}, edges.items);
    defer g2.deinit(gpa);
    const en = try pool.add_atom(gpa, .enabled_angle, 0);
    const act = try pool.add_atom(gpa, .action_pred, 0);
    const wf = try pool.weak_fair(gpa, en, act);
    var norm2 = try liveness_normalize.normalize_temporal(gpa, &pool, &.{wf}, &.{prop});
    defer norm2.deinit(gpa);
    const SatCtx = struct {
        fn state_cb(_: *const anyopaque, s: u32, _: u32) liveness.EvalError!bool {
            return s == 7 or s == 319;
        }
        fn en_cb(_: *const anyopaque, s: u32, _: u32) liveness.EvalError!bool {
            return s != 319;
        }
        fn act_cb(
            _: *const anyopaque,
            src: u32,
            dst: u32,
            act_id: i32,
            _: u32,
            _: u32,
        ) liveness.EvalError!bool {
            return act_id == 0 and src != dst;
        }
    };
    const ev2: liveness.GraphEvaluator = .{
        .ctx = &g2,
        .state_atom_fn = SatCtx.state_cb,
        .action_atom_fn = SatCtx.act_cb,
        .enabled_angle_fn = SatCtx.en_cb,
    };
    try expect_ufscc_workers(gpa, &pool, &norm2, &g2, ev2, false);

    // T1620: 2-node SCC filtered by viol_s to a singleton self-loop must stay accepting.
    const sf = try pool.strong_fair(gpa, en, act);
    var norm_sf = try liveness_normalize.normalize_temporal(gpa, &pool, &.{sf}, &.{prop});
    defer norm_sf.deinit(gpa);
    var g3 = try core.test_graph(gpa, 2, &.{0}, &.{
        .{ .src = 0, .dst = 1, .act = 1 },
        .{ .src = 1, .dst = 0, .act = 1 },
        .{ .src = 0, .dst = 0, .act = 2 },
    });
    defer g3.deinit(gpa);
    const sf_model: core.TestModel = .{
        .state_truth = &.{0},
        .enabled_truth = &.{0b10},
        .angle_act = &.{0},
    };
    const ev3 = sf_model.evaluator();
    const serial = try liveness.check_liveness(gpa, &pool, &norm_sf, &g3, ev3);
    switch (serial) {
        .satisfied => return error.TestUnexpectedResult,
        .violated => |cx_in| {
            var cx = cx_in;
            defer cx.deinit(gpa);
        },
    }
    try expect_ufscc_workers(gpa, &pool, &norm_sf, &g3, ev3, true);
}
