//! Shared atomic union-find, cyclic `list_next` claim-bit rings, and read-only `ea` bitmasks
//! for concurrent UFSCC (`liveness_ufscc.zig`). Zero mutexes.
const std = @import("std");
const assert = std.debug.assert;
const dst_yield = @import("dst_yield.zig");
const liveness = @import("liveness.zig");
const liveness_checker = @import("liveness_checker.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_scc = @import("liveness_scc.zig");

const Allocator = std.mem.Allocator;
const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const Error = liveness_pool.Error;
const Checker = liveness_checker.Checker;

pub const list_claim_bit: u32 = 0x8000_0000;
pub const list_next_mask: u32 = 0x7FFF_FFFF;
pub const state_unvisited: u8 = 0;
pub const state_live: u8 = 1;
pub const state_dead: u8 = 2;

comptime {
    assert(list_claim_bit == ~list_next_mask);
}

pub const WorkerEnvHandle = struct {
    state: *anyopaque,
    evaluator: liveness.GraphEvaluator,
    err_text: *const std.ArrayList(u8),
};

pub const WorkerFactory = struct {
    ctx: *anyopaque,
    open_fn: *const fn (ctx: *anyopaque, tid: u32) Error!WorkerEnvHandle,
    close_fn: *const fn (ctx: *anyopaque, handle: WorkerEnvHandle) void,
};

pub const EaMasks = struct {
    node_ok: []u64 = &.{},
    edge_ok: []u64 = &.{},

    pub fn deinit(self: *EaMasks, gpa: Allocator) void {
        assert(self.node_ok.len < invalid_id);
        assert(self.edge_ok.len < invalid_id);
        if (self.node_ok.len > 0) gpa.free(self.node_ok);
        if (self.edge_ok.len > 0) gpa.free(self.edge_ok);
        self.* = .{};
    }

    pub inline fn node_ok_at(self: EaMasks, n: u32) bool {
        if (self.node_ok.len == 0) return true;
        assert((n >> 6) < self.node_ok.len);
        return liveness_scc.mask_test(self.node_ok, n);
    }

    pub inline fn edge_ok_at(self: EaMasks, j: u32) bool {
        if (self.edge_ok.len == 0) return true;
        assert((j >> 6) < self.edge_ok.len);
        return liveness_scc.mask_test(self.edge_ok, j);
    }
};

pub fn build_ea_masks(
    gpa: Allocator,
    chk: *Checker,
    p: *const liveness.Product,
    ea: []const TempId,
) Error!EaMasks {
    assert(p.node_count() < list_claim_bit);
    assert(ea.len <= chk.pool.nodes.items.len);
    var ea_s: std.ArrayList(TempId) = .empty;
    defer ea_s.deinit(gpa);
    var ea_a: std.ArrayList(TempId) = .empty;
    defer ea_a.deinit(gpa);
    for (ea) |x| {
        if (chk.pool.level(x) <= liveness_pool.level_state) {
            try ea_s.append(gpa, x);
        } else try ea_a.append(gpa, x);
    }
    var out: EaMasks = .{};
    errdefer out.deinit(gpa);
    const n = p.node_count();
    if (ea_s.items.len > 0) {
        out.node_ok = try gpa.alloc(u64, liveness_scc.mask_words_len(n));
        @memset(out.node_ok, 0);
        for (0..n) |i| {
            const u: u32 = @intCast(i);
            if (!p.is_active(u)) continue;
            if (try chk.eval_all(ea_s.items, p.state_of(u), null)) {
                liveness_scc.mask_set(out.node_ok, u);
            }
        }
    }
    if (ea_a.items.len > 0) try fill_ea_edges(gpa, chk, p, ea_a.items, &out);
    return out;
}

fn fill_ea_edges(
    gpa: Allocator,
    chk: *Checker,
    p: *const liveness.Product,
    ea_a: []const TempId,
    out: *EaMasks,
) Error!void {
    assert(ea_a.len > 0);
    assert(p.node_count() < list_claim_bit);
    out.edge_ok = try gpa.alloc(u64, liveness_scc.mask_words_len(p.edge_count()));
    @memset(out.edge_ok, 0);
    const n = p.node_count();
    for (0..n) |i| {
        const u: u32 = @intCast(i);
        if (!p.is_active(u) or !out.node_ok_at(u)) continue;
        const s = p.state_of(u);
        var j = p.adj_begin(u);
        const end = p.adj_begin(u + 1);
        while (j < end) : (j += 1) {
            const w = p.adj_to_of(u, j);
            if (!p.is_active(w)) continue;
            if (try chk.eval_all(ea_a, s, p.adj_edge_of(j))) {
                liveness_scc.mask_set(out.edge_ok, j);
            }
        }
    }
}

pub const UfsccShared = struct {
    n: u32,
    uf_parent: []std.atomic.Value(u32),
    list_next: []std.atomic.Value(u32),
    node_state: []std.atomic.Value(u8),
    has_edge: []std.atomic.Value(u8),
    next_chunk: std.atomic.Value(u32) align(std.atomic.cache_line) = .init(0),
    found_flag: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    eval_err_flag: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    oom_flag: std.atomic.Value(bool) align(std.atomic.cache_line) = .init(false),
    err_claim: std.atomic.Value(u8) align(std.atomic.cache_line) = .init(0),
    err_msg: []u8 = &.{},

    pub fn init(gpa: Allocator, n: u32) Error!UfsccShared {
        assert(n > 0);
        assert(n < list_claim_bit);
        const uf_parent = try gpa.alloc(std.atomic.Value(u32), n);
        errdefer gpa.free(uf_parent);
        const list_next = try gpa.alloc(std.atomic.Value(u32), n);
        errdefer gpa.free(list_next);
        const node_state = try gpa.alloc(std.atomic.Value(u8), n);
        errdefer gpa.free(node_state);
        const has_edge = try gpa.alloc(std.atomic.Value(u8), n);
        for (0..n) |i| {
            const u: u32 = @intCast(i);
            uf_parent[i] = .init(u);
            list_next[i] = .init(u);
            node_state[i] = .init(state_unvisited);
            has_edge[i] = .init(0);
        }
        return .{
            .n = n,
            .uf_parent = uf_parent,
            .list_next = list_next,
            .node_state = node_state,
            .has_edge = has_edge,
        };
    }

    pub fn deinit(self: *UfsccShared, gpa: Allocator) void {
        assert(self.uf_parent.len == self.n);
        assert(self.list_next.len == self.n);
        gpa.free(self.uf_parent);
        gpa.free(self.list_next);
        gpa.free(self.node_state);
        gpa.free(self.has_edge);
        if (self.err_msg.len > 0) gpa.free(self.err_msg);
        self.* = undefined;
    }

    pub inline fn find(self: *UfsccShared, x_in: u32) u32 {
        assert(x_in < self.n);
        var x = x_in;
        var p = self.uf_parent[x].load(.acquire);
        assert(p <= x);
        while (p != x) {
            const gp = self.uf_parent[p].load(.acquire);
            if (gp == p) return p;
            _ = self.uf_parent[x].cmpxchgWeak(p, gp, .release, .acquire);
            x = gp;
            p = self.uf_parent[x].load(.acquire);
        }
        return x;
    }

    pub inline fn is_dead(self: *UfsccShared, u: u32) bool {
        assert(u < self.n);
        const st = self.node_state[u].load(.acquire);
        assert(st <= state_dead);
        return st == state_dead;
    }

    pub fn try_mark_live(self: *UfsccShared, u: u32) bool {
        assert(u < self.n);
        const prev = self.node_state[u].cmpxchgStrong(
            state_unvisited,
            state_live,
            .acq_rel,
            .acquire,
        ) orelse return true;
        assert(prev == state_live or prev == state_dead);
        return prev != state_dead;
    }

    pub fn try_claim_root(self: *UfsccShared, r: u32) ?u32 {
        assert(r < self.n);
        const cur = self.list_next[r].load(.acquire);
        if ((cur & list_claim_bit) != 0) return null;
        const swapped = self.list_next[r].cmpxchgStrong(
            cur,
            cur | list_claim_bit,
            .acq_rel,
            .acquire,
        );
        if (swapped != null) return null;
        assert((cur & list_next_mask) < self.n);
        return cur;
    }

    pub inline fn release_list(self: *UfsccShared, r: u32, next_val: u32) void {
        assert(r < self.n);
        assert((next_val & list_claim_bit) == 0);
        self.list_next[r].store(next_val, .release);
    }

    pub fn record_stop(self: *UfsccShared, err_flag: bool, oom: bool) void {
        assert(err_flag or oom);
        if (oom) self.oom_flag.store(true, .release);
        if (err_flag) self.eval_err_flag.store(true, .release);
        self.found_flag.store(true, .release);
        assert(self.found_flag.load(.acquire));
    }

    pub fn record_eval_err(self: *UfsccShared, gpa: Allocator, msg: []const u8) void {
        assert(self.n > 0);
        if (msg.len > 0 and self.err_claim.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
            self.err_msg = gpa.dupe(u8, msg) catch blk: {
                self.oom_flag.store(true, .release);
                break :blk &.{};
            };
        }
        self.record_stop(true, false);
    }

    pub inline fn mark_has_edge(self: *UfsccShared, r: u32) void {
        assert(r < self.n);
        if (self.has_edge[r].load(.acquire) == 0) self.has_edge[r].store(1, .release);
    }

    pub fn unite(self: *UfsccShared, a: u32, b: u32) ?u32 {
        assert(a < self.n);
        assert(b < self.n);
        while (true) {
            const ra = self.find(a);
            const rb = self.find(b);
            if (ra == rb) {
                if (self.is_dead(ra)) return null;
                if (a != b) self.mark_has_edge(ra);
                return ra;
            }
            const lo = @min(ra, rb);
            const hi = @max(ra, rb);
            if (self.is_dead(lo) or self.is_dead(hi)) return null;
            const lo_next = self.try_claim_root(lo) orelse {
                std.atomic.spinLoopHint();
                continue;
            };
            if (self.find(lo) != lo or self.is_dead(lo)) {
                self.release_list(lo, lo_next);
                continue;
            }
            dst_yield.yield_point(.ufscc_unite_before_hi);
            const hi_next = self.try_claim_root(hi) orelse {
                self.release_list(lo, lo_next);
                std.atomic.spinLoopHint();
                continue;
            };
            if (self.find(hi) != hi or self.is_dead(hi)) {
                self.release_list(hi, hi_next);
                self.release_list(lo, lo_next);
                continue;
            }
            self.splice_claimed(lo, hi, lo_next, hi_next);
            return lo;
        }
    }

    fn splice_claimed(self: *UfsccShared, lo: u32, hi: u32, lo_next: u32, hi_next: u32) void {
        assert(lo < hi);
        assert((lo_next & list_claim_bit) == 0);
        assert((hi_next & list_claim_bit) == 0);
        self.mark_has_edge(lo);
        self.list_next[hi].store(lo_next | list_claim_bit, .release);
        self.list_next[lo].store(hi_next | list_claim_bit, .release);
        dst_yield.yield_point(.ufscc_unite_before_parent);
        self.uf_parent[hi].store(lo, .release);
        self.release_list(hi, lo_next);
        self.release_list(lo, hi_next);
    }
};
