//! Liveness product search: iterative Tarjan over the product graph (`Search`).
//! Streett refinement lives in `liveness_streett.zig`, lasso reconstruction in
//! `liveness_lasso.zig`.

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");

const liveness = @import("liveness.zig");
const liveness_checker = @import("liveness_checker.zig");
const liveness_lasso = @import("liveness_lasso.zig");
const liveness_normalize = @import("liveness_normalize.zig");
const liveness_pool = @import("liveness_pool.zig");
const liveness_scc = @import("liveness_scc.zig");
const liveness_streett = @import("liveness_streett.zig");

const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const level_state = liveness_pool.level_state;
const Error = liveness_pool.Error;
const Tableau = liveness_normalize.Tableau;
const Normalized = liveness_normalize.Normalized;
const Counterexample = liveness.Counterexample;
const Checker = liveness_checker.Checker;
const Product = liveness.Product;
const Target = liveness_scc.Target;
const SubTarjan = liveness_scc.SubTarjan;
const mask_words_len = liveness_scc.mask_words_len;
const mask_clear = liveness_scc.mask_clear;
const MaskIter = liveness_scc.MaskIter;
const fill_mask_bits = liveness_scc.fill_mask_bits;
const SccMasks = liveness_scc.SccMasks;

/// Iterative Tarjan SCC over the product graph restricted to edges satisfying the `ea` class,
/// fair-component filtering, and lasso reconstruction.
pub const Search = struct {
    chk: *Checker,
    norm: *const Normalized,
    tab: *const Tableau,
    prod: *const Product,
    ea: []const TempId = &.{},
    class: []const u32 = &.{},
    ea_state: std.ArrayList(TempId) = .empty,
    ea_action: std.ArrayList(TempId) = .empty,
    node_ok_cache: []u8 = &.{},
    ok_cache: []u8 = &.{},
    index: []u32,
    low: []u32,
    comp: []u32,
    active_comp: []const u32,
    active_ea_a: []const TempId = &.{},
    sub: SubTarjan = .{},
    masks: SccMasks = .{},
    on_stack: []bool,
    prev: []i64 = &.{},
    prev_e: []u32 = &.{},
    next_index: u32 = 0,
    comp_count: u32 = 0,
    stack: std.ArrayList(u32) = .empty,
    call_n: std.ArrayList(u32) = .empty,
    call_j: std.ArrayList(u32) = .empty,
    queue: std.ArrayList(u32) = .empty,
    targets: std.ArrayList(Target) = .empty,
    path_nodes: std.ArrayList(u32) = .empty,
    path_edges: std.ArrayList(u32) = .empty,
    pre_nodes: std.ArrayList(u32) = .empty,
    pre_edges: std.ArrayList(u32) = .empty,
    cyc_nodes: std.ArrayList(u32) = .empty,
    cyc_edges: std.ArrayList(u32) = .empty,

    pub const eval_class_ae_state = liveness_streett.eval_class_ae_state;
    pub const eval_class_ae_action = liveness_streett.eval_class_ae_action;
    pub const collect_class_pem_targets = liveness_streett.collect_class_pem_targets;
    pub const streett_node_pass = liveness_streett.streett_node_pass;
    pub const streett_edge_pass = liveness_streett.streett_edge_pass;
    pub const check_streett_pairs = liveness_streett.check_streett_pairs;
    pub const push_streett_frame = liveness_streett.push_streett_frame;
    pub const refine_streett = liveness_streett.refine_streett;
    pub const run_sub_tarjan = liveness_streett.run_sub_tarjan;
    pub const sub_advance = liveness_streett.sub_advance;
    pub const sub_close_comp = liveness_streett.sub_close_comp;
    pub const find_edge = liveness_lasso.find_edge;
    pub const scan_pem_lits = liveness_lasso.scan_pem_lits;
    pub const collect_pem_ae_state = liveness_lasso.collect_pem_ae_state;
    pub const collect_pem_ae_action = liveness_lasso.collect_pem_ae_action;
    pub const collect_pem_targets = liveness_lasso.collect_pem_targets;
    pub const goal_reached = liveness_lasso.goal_reached;
    pub const ensure_bfs_bufs = liveness_lasso.ensure_bfs_bufs;
    pub const bfs_from_inits = liveness_lasso.bfs_from_inits;
    pub const bfs = liveness_lasso.bfs;
    pub const bfs_drain = liveness_lasso.bfs_drain;
    pub const bfs_expand = liveness_lasso.bfs_expand;
    pub const bfs_path = liveness_lasso.bfs_path;
    pub const append_path = liveness_lasso.append_path;
    pub const counterexample = liveness_lasso.counterexample;
    pub const is_nonstutter_self_loop = liveness_lasso.is_nonstutter_self_loop;
    pub const project = liveness_lasso.project;

    pub fn init(
        chk: *Checker,
        norm: *const Normalized,
        tab: *const Tableau,
        prod: *const Product,
    ) Error!Search {
        assert(prod.has_inits);
        assert(tab.form_ids.items.len > 0);
        const gpa = chk.gpa;
        const n = prod.node_count();
        const index = try gpa.alloc(u32, n);
        errdefer gpa.free(index);
        const low = try gpa.alloc(u32, n);
        errdefer gpa.free(low);
        const comp = try gpa.alloc(u32, n);
        errdefer gpa.free(comp);
        const on_stack = try gpa.alloc(bool, n);
        return .{
            .chk = chk,
            .norm = norm,
            .tab = tab,
            .prod = prod,
            .index = index,
            .low = low,
            .comp = comp,
            .active_comp = comp,
            .on_stack = on_stack,
        };
    }

    pub fn reset(self: *Search, ea: []const TempId, class: []const u32) Error!void {
        assert(class.len > 0);
        assert(self.index.len == self.prod.node_count());
        const gpa = self.chk.gpa;
        self.ea = ea;
        self.class = class;
        self.active_comp = self.comp;
        self.active_ea_a = &.{};
        self.ea_state.clearRetainingCapacity();
        self.ea_action.clearRetainingCapacity();
        for (ea) |x| {
            if (self.chk.pool.level(x) <= level_state) {
                try self.ea_state.append(gpa, x);
            } else {
                try self.ea_action.append(gpa, x);
            }
        }
        if (self.ea_state.items.len > 0) {
            if (self.node_ok_cache.len == 0) {
                const nc = self.prod.node_count();
                self.node_ok_cache = try gpa.alloc(u8, Checker.packed_bytes(nc));
            }
            @memset(self.node_ok_cache, 0);
        }
        if (self.ea_action.items.len > 0) {
            if (self.ok_cache.len == 0) {
                const ec: u32 = @intCast(self.prod.edge_count());
                self.ok_cache = try gpa.alloc(u8, Checker.packed_bytes(ec));
            }
            @memset(self.ok_cache, 0);
        }
        @memset(self.index, invalid_id);
        @memset(self.comp, invalid_id);
        @memset(self.on_stack, false);
        self.next_index = 0;
        self.comp_count = 0;
        self.stack.clearRetainingCapacity();
        self.call_n.clearRetainingCapacity();
        self.call_j.clearRetainingCapacity();
        self.targets.clearRetainingCapacity();
        try self.masks.build_class_tables(gpa, self.norm, class);
    }

    pub fn deinit(self: *Search) void {
        const gpa = self.chk.gpa;
        assert(self.index.len == self.low.len);
        assert(self.prev.len == self.prev_e.len);
        if (self.node_ok_cache.len > 0) gpa.free(self.node_ok_cache);
        if (self.ok_cache.len > 0) gpa.free(self.ok_cache);
        gpa.free(self.index);
        gpa.free(self.low);
        gpa.free(self.comp);
        gpa.free(self.on_stack);
        if (self.prev.len > 0) gpa.free(self.prev);
        if (self.prev_e.len > 0) gpa.free(self.prev_e);
        self.sub.deinit(gpa);
        self.masks.deinit(gpa);
        mem_util.deinit_fields(self, gpa);
    }

    /// Whether product node `n` satisfies every state-level `<>[]` constraint (cached).
    fn node_ea_ok(self: *Search, n: u32) Error!bool {
        assert(n < self.prod.node_count());
        assert(self.index.len == self.prod.node_count());
        if (self.ea_state.items.len == 0) return true;
        const cached = Checker.get_2bit(self.node_ok_cache, n);
        if (cached != 0) return cached == 2;
        const ok = try self.chk.eval_all(self.ea_state.items, self.prod.state_of(n), null);
        Checker.set_2bit(self.node_ok_cache, n, if (ok) 2 else 1);
        return ok;
    }

    /// Whether product edge `j` (leaving node `n`) satisfies every `<>[]` constraint (cached).
    pub fn edge_ok(self: *Search, n: u32, j: u32) Error!bool {
        assert(j >= self.prod.adj_begin(n));
        assert(j < self.prod.adj_begin(n + 1));
        if (!try self.node_ea_ok(n)) return false;
        if (self.ea_action.items.len == 0) return true;
        const cached = Checker.get_2bit(self.ok_cache, j);
        if (cached != 0) return cached == 2;
        const s = self.prod.state_of(n);
        const ok = try self.chk.eval_all(self.ea_action.items, s, self.prod.adj_edge_of(j));
        Checker.set_2bit(self.ok_cache, j, if (ok) 2 else 1);
        return ok;
    }

    pub fn internal(self: *Search, n: u32, j: u32, cid: u32) Error!bool {
        assert(self.active_comp.len == self.index.len);
        assert(j < self.prod.edge_count());
        if (self.active_comp[self.prod.adj_to_of(j)] != cid) return false;
        if (!try self.edge_ok(n, j)) return false;
        if (self.active_ea_a.len == 0) return true;
        const s = self.prod.state_of(n);
        return self.chk.eval_all(self.active_ea_a, s, self.prod.adj_edge_of(j));
    }

    pub fn run(self: *Search) Error!?Counterexample {
        const n = self.prod.node_count();
        assert(self.index.len == n);
        assert(self.stack.items.len == 0);
        var root: u32 = 0;
        while (root < n) : (root += 1) {
            if (!self.prod.is_active(root)) continue;
            if (self.index[root] != invalid_id) continue;
            if (!try self.node_ea_ok(root)) {
                self.index[root] = self.next_index;
                self.next_index += 1;
                continue;
            }
            if (try self.tarjan_visit(MainTarjan, root, 0)) |cx| return cx;
        }
        return null;
    }

    const MainTarjan = struct {
        const Result = ?Counterexample;
        const empty: Result = null;
        const check_active = true;
        inline fn state(self: *Search) *Search {
            assert(self.index.len == self.low.len);
            assert(self.prod.node_count() == self.index.len);
            return self;
        }
        pub inline fn step(self: *Search, n: u32, _: u32) Error!?u32 {
            assert(n < self.prod.node_count());
            assert(self.call_n.items.len > 0);
            return Search.advance(self, n);
        }
        inline fn finish(self: *Search, n: u32) Error!?Result {
            assert(self.on_stack[n]);
            assert(self.low[n] == self.index[n]);
            if (try Search.close_component(self, n)) |cx| return @as(Result, cx);
            return null;
        }
    };

    pub const SubTarjanAdapter = struct {
        const Result = void;
        const empty: Result = {};
        const check_active = false;
        inline fn state(self: *Search) *SubTarjan {
            assert(self.sub.index.len == self.sub.low.len);
            assert(self.sub.index.len == self.prod.node_count());
            return &self.sub;
        }
        pub inline fn step(self: *Search, n: u32, gen: u32) Error!?u32 {
            assert(n < self.prod.node_count());
            assert(self.sub.member_gen[n] == gen);
            return Search.sub_advance(self, n, gen);
        }
        inline fn finish(self: *Search, n: u32) Error!?Result {
            assert(self.sub.on_stack[n]);
            assert(self.sub.low[n] == self.sub.index[n]);
            try Search.sub_close_comp(self, n);
            return null;
        }
    };

    inline fn tarjan_open(
        self: *Search,
        comptime Adapter: type,
        n: u32,
    ) Error!void {
        const st = Adapter.state(self);
        assert(st.index[n] == invalid_id);
        assert(!st.on_stack[n]);
        if (comptime Adapter.check_active) assert(self.prod.is_active(n));
        st.index[n] = st.next_index;
        st.low[n] = st.next_index;
        st.next_index += 1;
        try st.stack.append(self.chk.gpa, n);
        st.on_stack[n] = true;
        try st.call_n.append(self.chk.gpa, n);
        try st.call_j.append(self.chk.gpa, self.prod.adj_begin(n));
    }

    pub fn tarjan_visit(
        self: *Search,
        comptime Adapter: type,
        root: u32,
        gen: u32,
    ) Error!Adapter.Result {
        const st = Adapter.state(self);
        assert(st.call_n.items.len == 0);
        if (comptime !Adapter.check_active) assert(st.member_gen[root] == gen);
        try self.tarjan_open(Adapter, root);
        const max_steps: u64 = @as(u64, self.prod.node_count()) * 2 + 1;
        var steps: u64 = 0;
        while (st.call_n.items.len > 0) : (steps += 1) {
            if (steps >= max_steps) return error.StepLimitExceeded;
            const n = st.call_n.items[st.call_n.items.len - 1];
            if (try Adapter.step(self, n, gen)) |w| {
                try self.tarjan_open(Adapter, w);
                continue;
            }
            _ = st.call_n.pop();
            _ = st.call_j.pop();
            if (st.call_n.items.len > 0) {
                const parent = st.call_n.items[st.call_n.items.len - 1];
                st.low[parent] = @min(st.low[parent], st.low[n]);
            }
            if (st.low[n] == st.index[n]) {
                if (try Adapter.finish(self, n)) |res| return res;
            }
        }
        assert(st.call_j.items.len == 0);
        return Adapter.empty;
    }

    inline fn advance_scan(
        self: *Search,
        comptime check_ea: bool,
        n: u32,
        frame: usize,
        j_start: u32,
        end: u32,
    ) Error!?u32 {
        assert(self.call_n.items[frame] == n);
        assert(j_start <= end);
        const adj_to: []const u32 = if (comptime !check_ea)
            (if (self.prod.live_view) self.prod.live.?.edge_to else self.prod.adj_to.items)
        else
            &.{};
        var j = j_start;
        while (j < end) : (j += 1) {
            const w = if (comptime !check_ea) adj_to[j] else self.prod.adj_to_of(j);
            if (!self.prod.is_active(w)) continue;
            if (comptime check_ea) {
                if (!try self.edge_ok(n, j)) continue;
                if (!try self.node_ea_ok(w)) continue;
            }
            if (self.index[w] == invalid_id) {
                self.call_j.items[frame] = j + 1;
                return w;
            }
            if (self.on_stack[w]) self.low[n] = @min(self.low[n], self.index[w]);
        }
        self.call_j.items[frame] = end;
        return null;
    }

    /// Scans the remaining edges of the top frame; returns an unvisited successor to descend into.
    fn advance(self: *Search, n: u32) Error!?u32 {
        const frame = self.call_j.items.len - 1;
        assert(self.call_n.items[frame] == n);
        const end = self.prod.adj_begin(n + 1);
        const j = self.call_j.items[frame];
        assert(j <= end);
        const has_ea = self.ea_state.items.len > 0 or self.ea_action.items.len > 0;
        return if (!has_ea)
            self.advance_scan(false, n, frame, j, end)
        else
            self.advance_scan(true, n, frame, j, end);
    }

    fn close_component(self: *Search, n: u32) Error!?Counterexample {
        assert(self.on_stack[n]);
        var start: usize = self.stack.items.len;
        while (start > 0) {
            start -= 1;
            if (self.stack.items[start] == n) break;
        }
        assert(self.stack.items[start] == n);
        const cid = self.comp_count;
        for (self.stack.items[start..]) |w| {
            self.on_stack[w] = false;
            self.comp[w] = cid;
        }
        self.comp_count += 1;
        const cx = try self.check_component(self.stack.items[start..], cid);
        self.stack.shrinkRetainingCapacity(start);
        return cx;
    }

    pub fn fill_promises(self: *Search, members: []const u32) Error!bool {
        assert(members.len > 0);
        assert(self.tab.form_ids.items.len > 0);
        self.targets.clearRetainingCapacity();
        const promises = self.tab.promises.items;
        if (promises.len == 0) return true;
        if (self.prod.live_view) {
            const p = self.prod.loop_part;
            for (promises) |promise| {
                if (self.tab.has_form(p, promise[0]) and !self.tab.has_form(p, promise[1])) {
                    return false;
                }
                try self.targets.append(self.chk.gpa, .{ .node = members[0], .adj = invalid_id });
            }
            return true;
        }
        const gpa = self.chk.gpa;
        const n_words = mask_words_len(promises.len);
        try self.masks.prom_rem.resize(gpa, n_words);
        try self.masks.prom_wit.resize(gpa, promises.len);
        const rem = self.masks.prom_rem.items;
        fill_mask_bits(rem, promises.len);
        var left = promises.len;
        for (members) |m| {
            const p = self.prod.part_of(m);
            var it_rem = MaskIter.init(rem);
            while (it_rem.next()) |k| {
                const pr = promises[k];
                if (!self.tab.has_form(p, pr[0]) or self.tab.has_form(p, pr[1])) {
                    self.masks.prom_wit.items[k] = m;
                    mask_clear(rem, k);
                    left -= 1;
                }
            }
            if (left == 0) break;
        }
        if (left != 0) return false;
        for (self.masks.prom_wit.items) |m| {
            try self.targets.append(gpa, .{ .node = m, .adj = invalid_id });
        }
        return true;
    }

    fn check_component(self: *Search, members: []const u32, cid: u32) Error!?Counterexample {
        assert(members.len > 0);
        assert(self.comp[members[0]] == cid);
        if (members.len == 1 and try self.find_edge(members, cid, null) == null) return null;
        if (!try self.fill_promises(members)) return null;
        const base = self.targets.items.len;
        self.masks.reset_scc();
        for (self.class, 0..) |pi, ci| {
            const pem = self.norm.pems.items[pi];
            self.targets.shrinkRetainingCapacity(base);
            if (!try self.collect_class_pem_targets(members, cid, ci)) continue;
            if (pem.streett.len == 0) return try self.counterexample(cid);
            if (try self.check_streett_pairs(members, cid, pem)) {
                return try self.counterexample(cid);
            }
            if (try self.refine_streett(members, pem)) |cx| return cx;
            if (self.class.len > 1) _ = try self.fill_promises(members);
        }
        return null;
    }
};
