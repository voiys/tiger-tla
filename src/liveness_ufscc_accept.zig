//! Boolean acceptance while the union-find root is claimed. No lasso or outer DFS arrays.
const std = @import("std");
const assert = std.debug.assert;
const live = @import("liveness.zig");
const Checker = @import("liveness_checker.zig").Checker;
const norm_mod = @import("liveness_normalize.zig");
const Error = @import("liveness_pool.zig").Error;
const scc = @import("liveness_scc.zig");
const Search = @import("liveness_search.zig").Search;
const streett = @import("liveness_streett.zig");
const shared = @import("liveness_ufscc_shared.zig");

pub const Visitor = struct {
    chk: *Checker = undefined,
    norm: *const norm_mod.Normalized = undefined,
    prod: *const live.Product = undefined,
    sets: *shared.UfsccShared = undefined,
    filter: shared.EaMasks = .{},
    singleton_first: ?u32 = null,
    masks: scc.SccMasks = .{},
    sub: scc.SubTarjan = .{},
    ready: bool = false,

    pub const streett_node_pass = streett.streett_node_pass;
    pub const streett_edge_pass = streett.streett_edge_pass;

    pub fn deinit(self: *Visitor, gpa: std.mem.Allocator) void {
        assert(self.sub.index.len == 0);
        self.masks.deinit(gpa);
        self.sub.deinit(gpa);
    }

    pub fn internal(self: *Visitor, m: u32, j: u32, root: u32) Error!bool {
        assert(self.sets.find(m) == root);
        assert(self.filter.node_ok_at(m));
        const dst = self.prod.adj_to_of(m, j);
        return self.filter.edge_ok_at(j) and self.sets.find(dst) == root;
    }

    pub fn accepts(
        self: *Visitor,
        job: anytype,
        chk: *Checker,
        members: []const u32,
    ) Error!bool {
        assert(members.len > 0);
        const root = members[0];
        assert(job.shared.find(root) == root);
        if (!self.ready) {
            self.chk = chk;
            self.norm = job.norm;
            self.prod = job.prod;
            self.sets = job.shared;
            self.filter = job.masks;
            try self.masks.build_class_tables(chk.gpa, job.norm, job.class);
            self.ready = true;
        }
        self.singleton_first = null;
        if (members.len == 1) {
            var j = self.prod.adj_begin(root);
            const end = self.prod.adj_begin(root + 1);
            while (j < end and !try self.internal(root, j, root)) j += 1;
            if (j == end) return false;
            self.singleton_first = j;
        }
        for (job.tab.promises.items) |pr| {
            for (members) |m| {
                const part = self.prod.part_of(m);
                if (!job.tab.has_form(part, pr[0]) or job.tab.has_form(part, pr[1])) break;
            } else return false;
        }
        self.masks.reset_scc();
        for (job.class, 0..) |pi, ci| {
            const pem = job.norm.pems.items[pi];
            if (!try streett.eval_class_ae_state(self, members, ci)) continue;
            if (!try streett.eval_class_ae_action(self, members, root, ci)) continue;
            if (pem.streett.len == 0) return true;
            if (try streett.check_streett_pairs(self, members, root, pem)) return true;
            if (try self.refine(job.tab, members, pem)) return true;
        }
        return false;
    }

    /// Keep original state, tableau and live edge IDs. Only the induced product is renumbered.
    /// A violating action pair can still permit a strict subset of a singleton's self edges.
    fn refine(
        self: *Visitor,
        tab: *const norm_mod.Tableau,
        members: []const u32,
        pem: norm_mod.Pem,
    ) Error!bool {
        assert(pem.streett.len > 0);
        assert(members.len > 0);
        if (members.len == 1 and self.sub.viol_s.items.len > 0) return false;
        const gpa = self.chk.gpa;
        const kept = try self.filter_members(members);
        if (kept.len == 0) return false;
        var local: live.Product = .{ .p_count = self.prod.p_count };
        defer local.deinit(gpa);
        const nodes = try self.build_induced(kept, &local);
        defer gpa.free(nodes);
        var sub: Search = .{
            .chk = self.chk,
            .norm = self.norm,
            .tab = tab,
            .prod = &local,
            .index = &.{},
            .low = &.{},
            .on_stack = &.{},
            .comp = &.{},
            .active_comp = &.{},
        };
        defer sub.deinit();
        try sub.sub.viol_s.appendSlice(gpa, self.sub.viol_s.items);
        try sub.sub.viol_a.appendSlice(gpa, self.sub.viol_a.items);
        return streett.refine(&sub, nodes, pem, null);
    }

    fn filter_members(self: *Visitor, members: []const u32) Error![]const u32 {
        assert(members.len > 0);
        assert(self.sub.viol_s.items.len > 0 or self.sub.viol_a.items.len > 0);
        if (self.sub.viol_s.items.len == 0) return members;
        const gpa = self.chk.gpa;
        self.sub.work_nodes.clearRetainingCapacity();
        for (members) |m| {
            var keep = true;
            for (self.sub.viol_s.items) |x| {
                if (!try self.chk.eval_pred(x, self.prod.state_of(m), null)) {
                    keep = false;
                    break;
                }
            }
            if (keep) try self.sub.work_nodes.append(gpa, m);
        }
        return self.sub.work_nodes.items;
    }

    fn build_induced(
        self: *const Visitor,
        kept: []const u32,
        local: *live.Product,
    ) Error![]u32 {
        assert(kept.len > 0);
        assert(local.n_state.items.len == 0);
        const gpa = self.chk.gpa;
        var ids: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        defer ids.deinit(gpa);
        const nodes = try gpa.alloc(u32, kept.len);
        errdefer gpa.free(nodes);
        try local.n_state.ensureTotalCapacity(gpa, kept.len);
        try local.n_part.ensureTotalCapacity(gpa, kept.len);
        for (kept, nodes, 0..) |m, *id, i| {
            id.* = @intCast(i);
            try ids.put(gpa, m, id.*);
            local.n_state.appendAssumeCapacity(self.prod.state_of(m));
            local.n_part.appendAssumeCapacity(self.prod.part_of(m));
        }
        try local.adj_start.append(gpa, 0);
        for (kept) |m| {
            var j = self.prod.adj_begin(m);
            while (j < self.prod.adj_begin(m + 1)) : (j += 1) {
                if (!self.filter.edge_ok_at(j)) continue;
                const to = ids.get(self.prod.adj_to_of(m, j)) orelse continue;
                try local.adj_to.ensureUnusedCapacity(gpa, 1);
                try local.adj_edge.append(gpa, self.prod.adj_edge_of(j));
                local.adj_to.appendAssumeCapacity(to);
            }
            try local.adj_start.append(gpa, @intCast(local.adj_to.items.len));
        }
        return nodes;
    }
};
