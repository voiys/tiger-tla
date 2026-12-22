//! Concurrent Bloemen-Laarman-van de Pol UFSCC (PPoPP 2016) over a read-only `Product`.
//! Delegates shared union-find / claim-bit ring / `ea` mask primitives to
//! `liveness_ufscc_shared.zig`. Uses worker-local `Search` and lazy `SubTarjan` for exact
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

const list_claim_bit = ufscc_sh.list_claim_bit;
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
    factory: ?WorkerFactory,
    base_eval: liveness.GraphEvaluator,
};

const UfsccWorker = struct {
    job: *const JobCtx,
    tid: u32,
    chk: Checker,
    err_text: ?*const std.ArrayList(u8) = null,
    search: ?Search = null,
    scc_gen: u32 = 0,
    next_disc: u32 = 1,
    on_local_s: []bool,
    local_done: []bool,
    disc: []u32,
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
        const on_local_s = try gpa.alloc(bool, n);
        errdefer gpa.free(on_local_s);
        const local_done = try gpa.alloc(bool, n);
        errdefer gpa.free(local_done);
        const disc = try gpa.alloc(u32, n);
        errdefer gpa.free(disc);
        @memset(on_local_s, false);
        @memset(local_done, false);
        @memset(disc, 0);
        const chk = try Checker.init(gpa, job.pool, job.csr, job.live, ev);
        return .{
            .job = job,
            .tid = tid,
            .chk = chk,
            .err_text = err_text,
            .on_local_s = on_local_s,
            .local_done = local_done,
            .disc = disc,
        };
    }

    fn deinit(self: *UfsccWorker) void {
        const gpa = self.job.gpa;
        assert(self.on_local_s.len == self.job.shared.n);
        assert(self.local_done.len == self.job.shared.n);
        if (self.search) |*s| s.deinit();
        self.chk.deinit();
        gpa.free(self.on_local_s);
        gpa.free(self.local_done);
        gpa.free(self.disc);
        self.s_stack.deinit(gpa);
        self.r_stack.deinit(gpa);
        self.members.deinit(gpa);
    }

    fn push_s(self: *UfsccWorker, u: u32, push_r: bool) Error!void {
        assert(u < self.job.shared.n);
        assert(!self.on_local_s[u]);
        const begin = self.job.prod.adj_begin(u);
        const deg = self.job.prod.adj_begin(u + 1) - begin;
        const start: u32 = if (deg == 0)
            0
        else
            @intCast((@as(u64, self.tid) * 2654435761) % deg);
        self.disc[u] = self.next_disc;
        self.next_disc += 1;
        self.on_local_s[u] = true;
        const fr: DfsFrame = .{ .node = u, .begin = begin, .deg = deg, .start = start, .step = 0 };
        try self.s_stack.append(self.job.gpa, fr);
        if (push_r) try self.r_stack.append(self.job.gpa, u);
    }

    fn trim_r_to_max(self: *UfsccWorker, max_disc: u32) void {
        const sh = self.job.shared;
        assert(self.r_stack.items.len <= sh.n);
        while (self.r_stack.items.len > 0) {
            const rt = self.r_stack.items[self.r_stack.items.len - 1];
            if (self.disc[rt] <= max_disc and !sh.is_dead(sh.find(rt))) break;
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
            self.on_local_s[top] = false;
            self.local_done[top] = true;
        }
        const max_disc: u32 = if (self.s_stack.items.len > 0)
            self.disc[self.s_stack.items[self.s_stack.items.len - 1].node]
        else
            0;
        self.trim_r_to_max(max_disc);
    }

    fn collapse_r_to(self: *UfsccWorker, target_disc: u32, r_anchor: u32) void {
        assert(target_disc > 0);
        assert(r_anchor < self.job.shared.n);
        while (self.r_stack.items.len > 0) {
            const top = self.r_stack.items[self.r_stack.items.len - 1];
            if (self.disc[top] <= target_disc) break;
            _ = self.r_stack.pop();
            if (self.job.shared.unite(top, r_anchor) == null) return self.unwind_dead();
        }
    }

    fn note_member(self: *const UfsccWorker, m: u32, unexp: *?u32, min_d: *u32) void {
        assert(m < self.job.shared.n);
        if (self.on_local_s[m]) {
            min_d.* = @min(min_d.*, self.disc[m]);
        } else if (!self.local_done[m] and unexp.* == null) unexp.* = m;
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
            var min_d: u32 = if (self.on_local_s[r]) self.disc[r] else invalid_id;
            var cur = r_next;
            var steps: u32 = 0;
            while (cur != r) : (steps += 1) {
                assert(steps < sh.n);
                if (self.on_local_s[cur]) min_d = @min(min_d, self.disc[cur]);
                cur = sh.list_next[cur].load(.acquire) & list_next_mask;
            }
            return min_d;
        }
    }

    fn eval_closed_scc(self: *UfsccWorker, members: []const u32) Error!bool {
        assert(members.len > 0);
        assert(self.job.class.len > 0);
        if (self.search == null) {
            var s = try Search.init(&self.chk, self.job.norm, self.job.tab, self.job.prod);
            errdefer s.deinit();
            try s.reset(self.job.ea, self.job.class);
            self.search = s;
            self.scc_gen = 0;
        }
        const search = &(self.search.?);
        if (self.scc_gen >= invalid_id - 1) {
            @memset(search.comp, invalid_id);
            self.scc_gen = 0;
        }
        const cid = self.scc_gen;
        self.scc_gen += 1;
        search.active_comp = search.comp;
        for (members) |m| search.comp[m] = cid;
        return check_scc_accepting(search, members, cid);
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
            const acc = self.eval_closed_scc(self.members.items) catch |err| {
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
        const w = self.job.prod.adj_to_of(j);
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
        if (self.on_local_s[w]) {
            if (rw != ru and sh.unite(u, w) == null) {
                self.unwind_dead();
                return true;
            }
            if (rw == ru) sh.mark_has_edge(ru);
            self.collapse_r_to(self.disc[w], w);
            return false;
        }
        if (self.local_done[w]) {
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
        assert(!self.on_local_s[w]);
        assert(!self.local_done[w]);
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
        assert(self.on_local_s[u]);
        _ = self.s_stack.pop();
        self.on_local_s[u] = false;
        self.local_done[u] = true;
        const ru = sh.find(u);
        if (sh.is_dead(ru)) return self.unwind_dead();
        self.trim_r_to_max(self.disc[u]);
        if (self.s_stack.items.len > 0) {
            const s_prev = self.s_stack.items[self.s_stack.items.len - 1].node;
            if (sh.find(s_prev) == ru) {
                self.trim_r_to_max(self.disc[s_prev]);
                return;
            }
        }
        if (self.r_stack.items.len == 0) return;
        const r_top = self.r_stack.items[self.r_stack.items.len - 1];
        const max_disc: u32 = if (self.s_stack.items.len > 0)
            self.disc[self.s_stack.items[self.s_stack.items.len - 1].node]
        else
            0;
        const rt_root = sh.find(r_top);
        if (sh.is_dead(rt_root)) return self.unwind_dead();
        if (self.s_stack.items.len > 0) {
            const s_prev = self.s_stack.items[self.s_stack.items.len - 1].node;
            if (sh.find(s_prev) == rt_root) {
                self.trim_r_to_max(self.disc[s_prev]);
                return;
            }
        }
        if (self.disc[r_top] <= max_disc and sh.find(u) != rt_root) return;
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
        if (self.local_done[root] or sh.is_dead(sh.find(root))) return;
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

    fn run(self: *UfsccWorker) Error!void {
        const n = self.job.shared.n;
        assert(n > 0);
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
};

fn check_scc_accepting(search: *Search, members: []const u32, cid: u32) Error!bool {
    assert(members.len > 0);
    assert(search.comp[members[0]] == cid);
    if (members.len == 1 and try search.find_edge(members, cid, null) == null) return false;
    if (!try search.fill_promises(members)) return false;
    const base = search.targets.items.len;
    search.masks.reset_scc();
    for (search.class, 0..) |pi, ci| {
        const pem = search.norm.pems.items[pi];
        search.targets.shrinkRetainingCapacity(base);
        if (!try search.collect_class_pem_targets(members, cid, ci)) continue;
        if (pem.streett.len == 0) return true;
        if (try search.check_streett_pairs(members, cid, pem)) return true;
        if (try search.refine_streett(members, pem)) |cx_in| {
            var cx = cx_in;
            cx.deinit(search.chk.gpa);
            return true;
        }
        if (search.class.len > 1) _ = try search.fill_promises(members);
    }
    return false;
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
    if (n >= list_claim_bit) return error.ProductTooLarge;
    var masks = try ufscc_sh.build_ea_masks(gpa, main_chk, prod, ea);
    defer masks.deinit(gpa);
    var shared = try UfsccShared.init(gpa, n);
    defer shared.deinit(gpa);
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
        .n_threads = @max(@as(u32, 1), @min(n_threads, pool.worker_count)),
        .factory = factory,
        .base_eval = main_chk.evaluator,
    };
    pool.dispatch(@ptrCast(&job), ufscc_worker_cb);
    if (shared.oom_flag.load(.acquire)) return error.OutOfMemory;
    if (shared.eval_err_flag.load(.acquire)) {
        if (err_out) |eo| {
            eo.clearRetainingCapacity();
            if (shared.err_msg.len > 0) try eo.appendSlice(gpa, shared.err_msg);
        }
        return error.EvalFailed;
    }
    const found = shared.found_flag.load(.acquire);
    if (!found) {
        for (0..n) |i| {
            const u: u32 = @intCast(i);
            if (prod.is_active(u) and masks.node_ok_at(u)) assert(shared.is_dead(u));
        }
    }
    return found;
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
