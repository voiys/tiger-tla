//! Parallel commit helpers for `CompactParRunner` (`general_bfs_compact_par.zig`).
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const packed_row = @import("packed_row.zig");
const gb_checker = @import("general_bfs_checker.zig");
const gb_ck_par_packed = @import("general_bfs_ck_par_packed.zig");
const gb_compact_par = @import("general_bfs_compact_par.zig");
const gb_compact_tbl = @import("general_bfs_compact_tbl.zig");
const general_bfs = @import("general_bfs.zig");

const BfsError = general_bfs.BfsError;
const Checker = gb_checker.Checker;
const CompactParRunner = gb_compact_par.CompactParRunner;
const LeafId = packed_row.LeafId;
const invalid = intern.invalid_id;

pub fn commit_par_level(self: *CompactParRunner, ck: *Checker, lvl: u32) BfsError!bool {
    assert(ck.packed_active);
    assert(self.chunks.items.len == self.num_chunks);
    self.oom_flag.store(false, .monotonic);
    self.dispatch(.commit_count);
    if (self.oom_flag.load(.acquire)) return error.OutOfMemory;
    var won: u64 = 0;
    var edges: usize = 0;
    var gen: u64 = 0;
    var parents: u32 = 0;
    for (self.chunks.items) |*cm| {
        if (@as(u64, ck.count()) + won + cm.won_count > gb_compact_tbl.max_state_id) {
            return false;
        }
        cm.dst_offset = @intCast(won);
        cm.edge_offset = edges;
        won += cm.won_count;
        edges += cm.edge_count;
        gen += cm.gen_count;
        parents += cm.parent_count;
    }
    ck.head += parents;
    ck.generated += gen;
    try ck.merge_worker_outdegrees(self.pool);
    self.commit_state_base = ck.count();
    if (won > 0) try scatter_states(self, ck, @intCast(won), lvl);
    if (ck.head > ck.edge_deg.items.len) {
        try ck.edge_deg.appendNTimes(ck.gpa, 0, ck.head - ck.edge_deg.items.len);
    }
    if (edges > 0) {
        const old_edges = ck.edge_to.items.len;
        try ck.edge_to.resize(ck.gpa, old_edges + edges);
        try ck.edge_act.resize(ck.gpa, old_edges + edges);
        self.commit_edge_to = ck.edge_to.items[old_edges..];
        self.commit_edge_act = ck.edge_act.items[old_edges..];
        self.commit_edge_deg = ck.edge_deg.items;
        self.dispatch(.commit_scatter_edges);
    }
    if (ck.head > 0) {
        ck.last_edge_from = ck.head - 1;
        ck.last_edge_start = ck.edge_to.items.len;
    }
    return true;
}

fn scatter_states(self: *CompactParRunner, ck: *Checker, won: u32, lvl: u32) BfsError!void {
    assert(won > 0);
    assert(ck.packed_all.count == ck.count());
    const dst = try gb_ck_par_packed.reserve_record_state_scatter(ck, won, lvl);
    self.commit_packed_all = &ck.packed_all;
    self.commit_lvl = dst.commit_lvl;
    self.commit_parent = dst.parent;
    self.commit_level = dst.level;
    self.commit_act = dst.act;
    self.tbl.size += won;
    self.dispatch(.commit_scatter_states);
}

fn chunk_range(self: *const CompactParRunner, id: u32) struct { s: usize, e: usize } {
    const wcount: usize = self.pool.workers.len;
    const nc: usize = self.chunks.items.len;
    assert(wcount > 0);
    assert(id < wcount);
    return .{ .s = (nc * id) / wcount, .e = (nc * (id + 1)) / wcount };
}

pub fn run_commit_count(self: *CompactParRunner, id: u32) void {
    assert(id < self.pool.workers.len);
    assert(self.chunks.items.len == self.num_chunks);
    const rng = chunk_range(self, id);
    const my_w = &self.pool.workers[id];
    for (self.chunks.items[rng.s..rng.e]) |*cm| {
        if (cm.parent_count == 0) continue;
        const w = &self.pool.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        var chunk_won: u32 = 0;
        var chunk_gen: u64 = 0;
        var chunk_edges: u32 = 0;
        for (ps_slice) |pp| {
            chunk_gen += pp.gen_count;
            chunk_edges += pp.old_len + pp.succ_len;
            var fresh: u32 = 0;
            const ss = w.packed_succs.items[pp.succ_start..][0..pp.succ_len];
            for (ss) |*ps| {
                const won = ps.row_start != invalid and
                    self.tbl.commit_slot_parallel(@intCast(ps.fp.lo), ps.fp_slot, pp.sid);
                if (won) {
                    ps.old_id = 1;
                    fresh += 1;
                }
            }
            chunk_won += fresh;
            my_w.record_outdeg_local(fresh) catch {
                self.oom_flag.store(true, .release);
                return;
            };
        }
        cm.won_count = chunk_won;
        cm.gen_count = chunk_gen;
        cm.edge_count = chunk_edges;
    }
}

pub fn run_commit_scatter_states(self: *CompactParRunner, id: u32) void {
    assert(id < self.pool.workers.len);
    assert(self.commit_packed_all != null);
    const store = self.commit_packed_all.?;
    const stride: usize = self.ck.packed_schema.total_slots;
    const rng = chunk_range(self, id);
    for (self.chunks.items[rng.s..rng.e]) |cm| {
        if (cm.won_count == 0) continue;
        const w = &self.pool.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        var out_idx: u32 = cm.dst_offset;
        for (ps_slice) |pp| {
            for (w.packed_succs.items[pp.succ_start..][0..pp.succ_len]) |ps| {
                if (ps.old_id != 1) continue;
                const new_id = self.commit_state_base + out_idx;
                store.write_row(new_id, w.staged_packed.items[ps.row_start..][0..stride]);
                self.commit_parent[out_idx] = pp.sid;
                self.commit_level[out_idx] = self.commit_lvl;
                self.commit_act[out_idx] = ps.ai;
                self.tbl.write_committed_slot(@intCast(ps.fp.lo), ps.fp_slot, new_id);
                out_idx += 1;
            }
        }
        assert(out_idx == cm.dst_offset + cm.won_count);
    }
}

pub fn run_commit_scatter_edges(self: *CompactParRunner, id: u32) void {
    assert(id < self.pool.workers.len);
    assert(self.chunks.items.len == self.num_chunks);
    const rng = chunk_range(self, id);
    for (self.chunks.items[rng.s..rng.e]) |cm| {
        if (cm.parent_count == 0) continue;
        const w = &self.pool.workers[cm.worker_id];
        const ps_slice = w.parents.items[cm.parent_start..][0..cm.parent_count];
        var e_idx: usize = cm.edge_offset;
        for (ps_slice) |pp| {
            for (w.packed_old_edges.items[pp.old_start..][0..pp.old_len]) |oe| {
                self.commit_edge_to[e_idx] = oe.to;
                self.commit_edge_act[e_idx] = oe.ai;
                e_idx += 1;
            }
            for (w.packed_succs.items[pp.succ_start..][0..pp.succ_len]) |ps| {
                const dst_id = self.tbl.get_committed(@intCast(ps.fp.lo), ps.fp_slot);
                assert(dst_id >= self.commit_state_base);
                self.commit_edge_to[e_idx] = dst_id;
                self.commit_edge_act[e_idx] = ps.ai;
                e_idx += 1;
            }
            self.commit_edge_deg[pp.sid] = pp.old_len + pp.succ_len;
        }
        assert(e_idx == cm.edge_offset + cm.edge_count);
    }
}

pub inline fn diff_masks(
    ck: *const Checker,
    s_slots: []const LeafId,
    t_slots: []const LeafId,
    dmask: *packed_row.SlotMask,
) u64 {
    assert(s_slots.len == t_slots.len);
    assert(ck.packed_active);
    const sv = &ck.packed_schema.slot_var_idx;
    var cm: u64 = 0;
    for (s_slots, t_slots, 0..) |a, b, si| {
        if (a == b) continue;
        cm |= @as(u64, 1) << @intCast(sv[si]);
        packed_row.slot_mask_set(dmask, si);
    }
    return cm;
}
