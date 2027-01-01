//! Direct symmetry value refinement, canonical search and value flattening.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const mix64 = fast_fpset_mod.mix64;
const StoredValue = frontier_mod.StoredValue;

const gb_checker = @import("general_bfs_checker.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const Checker = gb_checker.Checker;
const DirectSym = gb_dsym.DirectSym;
const BfsError = general_bfs.BfsError;
const max_sym_elems = general_bfs.max_sym_elems;
const BuildFrame = gb_sym_util.BuildFrame;
const FlatKind = gb_sym_util.FlatKind;
const FlatNode = gb_sym_util.FlatNode;
const RefineResult = gb_sym_util.RefineResult;
const SymBranch = gb_sym_util.SymBranch;
const block_full_mask = gb_sym_util.block_full_mask;
const max_flat_nodes = gb_sym_util.max_flat_nodes;

const full_fcn = @import("general_bfs_dsym_full.zig");
const gb_dsym_cert = @import("general_bfs_dsym_cert.zig");
const norm_value = DirectSym.norm_value;

pub fn refine_fcn_step(
    self: *DirectSym,
    checker: anytype,
    f: ValueId,
    walk: *[64]ValueId,
    wp: *usize,
    saw_sym: *bool,
) value.Error!?SymBranch {
    const pool = &checker.env.pool;
    const e = pool.get(f);
    assert(e.tag == .fcn);
    assert(e.n > 0);
    assert(wp.* <= walk.len);
    if (full_fcn.block(self, pool, f)) |b| {
        saw_sym.* = true;
        return refine_full(self, checker, f, b, walk, wp, saw_sym);
    }
    var dom_sym = false;
    var dom_hit: ?SymBranch = null;
    var best_sz: u32 = std.math.maxInt(u32);
    for (0..e.n) |i| {
        if (try self.scan_sym(checker, &.{pool.kid(f, @intCast(i))}, &dom_sym, true)) |h| {
            const sz = @popCount(self.cells[h.ci].src);
            if (sz < best_sz) {
                dom_hit = h;
                best_sz = sz;
            }
        }
    }
    if (dom_sym) saw_sym.* = true;
    if (dom_hit) |dh| {
        if (try self.try_refine_fcn_fast4(checker, f, saw_sym)) return null;
        return dh;
    }
    return self.push_fixed_dom_fcn_vals(checker, f, dom_sym, walk, wp, saw_sym);
}

fn refine_full(
    self: *DirectSym,
    checker: anytype,
    f: ValueId,
    b: u8,
    walk: *[64]ValueId,
    wp: *usize,
    saw_sym: *bool,
) value.Error!?SymBranch {
    assert(b < self.block_count);
    assert(saw_sym.*);
    const pool = &checker.env.pool;
    const n = self.block_len[b];
    var hit: ?SymBranch = null;
    var size: u32 = std.math.maxInt(u32);
    // Match the generic scan's first sorted key among minimum-size cells.
    for (self.cells[0..self.cell_count], 0..) |cell, ci| {
        if (cell.block != b) continue;
        const count = @popCount(cell.src);
        if (count <= 1 or count > size) continue;
        const u: u8 = @intCast(@ctz(cell.src));
        if (count == size and hit.?.u < u) continue;
        hit = .{ .ci = @intCast(ci), .u = u };
        size = count;
    }
    if (hit) |branch| {
        const off = self.block_off[b];
        var vals: [max_sym_elems]ValueId = undefined;
        for (0..n) |i| {
            const v = pool.kid(f, @intCast(n + i));
            var moving = false;
            _ = try self.scan_sym(checker, &.{v}, &moving, false);
            if (moving) return branch;
            vals[off + i] = v;
        }
        try self.refine_block_by_values(checker, b, &vals);
    } else {
        if (wp.* + n > walk.len) return self.scan_sym(checker, &.{f}, saw_sym, true);
        for (self.cells[0..self.cell_count]) |cell| {
            if (cell.block != b) continue;
            const dst = wp.* + n - 1 - @ctz(cell.dst);
            walk[dst] = pool.kid(f, n + @as(u32, @ctz(cell.src)));
        }
        wp.* += n;
    }
    return null;
}

pub fn push_fixed_dom_fcn_vals(
    self: *DirectSym,
    checker: anytype,
    f: ValueId,
    dom_sym: bool,
    walk: *[64]ValueId,
    wp: *usize,
    saw_sym: *bool,
) value.Error!?SymBranch {
    const pool = &checker.env.pool;
    const e = pool.get(f);
    assert(e.tag == .fcn);
    assert(e.n > 0);
    assert(wp.* <= walk.len);
    if (e.n > 32 or wp.* + e.n > walk.len) {
        return self.scan_sym(checker, &.{f}, saw_sym, true);
    }
    var order: [32]u32 = undefined;
    for (0..e.n) |i| order[i] = @intCast(i);
    if (dom_sym) {
        var fwd: [max_sym_elems]u8 = @splat(0);
        self.fill_completion(&fwd);
        var imgs: [32]ValueId = undefined;
        for (0..e.n) |i| {
            imgs[i] = try self.permute_fwd(checker, pool.kid(f, @intCast(i)), &fwd);
        }
        var i: usize = 1;
        while (i < e.n) : (i += 1) {
            const cur = order[i];
            var j = i;
            while (j > 0 and
                try pool.value_cmp(imgs[order[j - 1]], imgs[cur]) == .gt) : (j -= 1)
            {
                order[j] = order[j - 1];
            }
            order[j] = cur;
        }
    }
    var k: usize = e.n;
    while (k > 0) {
        k -= 1;
        walk[wp.*] = pool.kid(f, e.n + order[k]);
        wp.* += 1;
    }
    return null;
}

pub fn refine_value(self: *DirectSym, checker: anytype, root: ValueId) value.Error!RefineResult {
    assert(root != none);
    assert(self.block_count > 0);
    const pool = &checker.env.pool;
    var walk: [64]ValueId = undefined;
    var wp: usize = 1;
    walk[0] = root;
    var saw_sym = false;
    while (wp > 0) {
        wp -= 1;
        const v = try norm_value(pool, walk[wp]);
        const e = pool.get(v);
        switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => {},
            .model_v => if (self.lookup_ref(e.a)) |ref| {
                saw_sym = true;
                const ci = self.find_cell(ref.block, ref.idx);
                if (@popCount(self.cells[ci].src) > 1) {
                    const t: u8 = @intCast(@ctz(self.cells[ci].dst));
                    try self.split_singleton(checker.gpa, ci, ref.idx, t);
                }
            },
            .tuple, .record => {
                if (wp + e.n <= walk.len) {
                    const base_k = if (e.tag == .record) e.n else 0;
                    var k: usize = e.n;
                    while (k > 0) {
                        k -= 1;
                        walk[wp] = pool.kid(v, base_k + @as(u32, @intCast(k)));
                        wp += 1;
                    }
                } else if (try self.scan_sym(checker, &.{v}, &saw_sym, true)) |br| {
                    return .{ .need_branch = br };
                }
            },
            .set_enum => {
                if (e.n == 0) continue;
                if (e.n == 1 and wp < walk.len) {
                    walk[wp] = pool.kid(v, 0);
                    wp += 1;
                    continue;
                }
                if (try self.refine_set_fast3(checker, v, &saw_sym)) continue;
                if (try self.scan_sym(checker, &.{v}, &saw_sym, true)) |br| {
                    return .{ .need_branch = br };
                }
            },
            .fcn => {
                if (e.n == 0) continue;
                if (try self.refine_fcn_step(checker, v, &walk, &wp, &saw_sym)) |br| {
                    return .{ .need_branch = br };
                }
            },
            else => unreachable,
        }
    }
    return if (saw_sym) .resolved else .invariant;
}

pub fn seed_from_last_win(
    self: *DirectSym,
    checker: anytype,
    base: []const ValueId,
) value.Error!void {
    assert(base.len == checker.n);
    assert(self.has_last_win);
    const order = checker.perm_order.items;
    for (order, 0..) |slot, k| {
        const cmp = try full_fcn.candidate(
            self,
            checker,
            base[slot],
            checker.perm_best.items[slot],
            &self.last_win_fwd,
            &checker.perm_candidate.items[slot],
        );
        if (cmp == .gt) return;
        if (cmp == .lt) {
            for (order[k + 1 ..]) |rem| {
                checker.perm_candidate.items[rem] = try self.permute_fwd(
                    checker,
                    base[rem],
                    &self.last_win_fwd,
                );
            }
            std.mem.swap(std.ArrayList(ValueId), &checker.perm_best, &checker.perm_candidate);
            return;
        }
    }
}

pub fn canonicalize(
    self: *DirectSym,
    checker: anytype,
    base: []const ValueId,
) value.Error![]const ValueId {
    assert(base.len == checker.n);
    assert(self.block_count > 0);
    try checker.perm_best.resize(checker.gpa, base.len);
    @memcpy(checker.perm_best.items, base);
    try checker.perm_candidate.resize(checker.gpa, base.len);
    try checker.perm_order.resize(checker.gpa, base.len);
    for (checker.perm_order.items, 0..) |*slot, i| slot.* = @intCast(i);
    checker.canonical_order(base);
    for (0..self.block_count) |b| {
        const full = block_full_mask(self.block_len[b]);
        self.cells[b] = .{ .block = @intCast(b), .src = full, .dst = full };
    }
    self.cell_count = self.block_count;
    self.undo.clearRetainingCapacity();
    self.frames.clearRetainingCapacity();
    if (self.small_m > 0 and self.small_m <= self.small.forward.len) {
        return self.small.canonical(self, checker, base);
    }
    if (self.has_last_win) try self.seed_from_last_win(checker, base);
    try self.frames.append(checker.gpa, .{
        .k = 0,
        .rel = .eq,
        .branch_ci = 0xFF,
        .branch_u = 0,
        .rem_dst = 0,
        .undo_base = 0,
        .cell_count_base = self.cell_count,
        .child_undo_base = 0,
        .child_cell_count = self.cell_count,
    });
    while (self.frames.items.len > 0) try self.step_search(checker, base);
    return checker.perm_best.items;
}

pub fn step_search(self: *DirectSym, checker: anytype, base: []const ValueId) value.Error!void {
    assert(self.frames.items.len > 0);
    assert(base.len == checker.n);
    const top = &self.frames.items[self.frames.items.len - 1];
    if (top.branch_ci != 0xFF) {
        self.restore(top.child_undo_base, top.child_cell_count);
        if (top.rem_dst == 0) {
            self.restore(top.undo_base, top.cell_count_base);
            _ = self.frames.pop();
            return;
        }
        const t: u8 = @intCast(@ctz(top.rem_dst));
        top.rem_dst &= top.rem_dst - 1;
        const k = top.k;
        const rel = top.rel;
        try self.split_singleton(checker.gpa, top.branch_ci, top.branch_u, t);
        try self.frames.append(checker.gpa, .{
            .k = k,
            .rel = rel,
            .branch_ci = 0xFF,
            .branch_u = 0,
            .rem_dst = 0,
            .undo_base = @intCast(self.undo.items.len),
            .cell_count_base = self.cell_count,
            .child_undo_base = @intCast(self.undo.items.len),
            .child_cell_count = self.cell_count,
        });
        return;
    }
    if (top.k == base.len) {
        if (top.rel == .lt) {
            @memcpy(checker.perm_best.items, checker.perm_candidate.items);
            self.fill_completion(&self.last_win_fwd);
            self.has_last_win = true;
            for (self.frames.items) |*fr| fr.rel = .eq;
        }
        self.restore(top.undo_base, top.cell_count_base);
        _ = self.frames.pop();
        return;
    }
    try self.step_slot(checker, base);
}

pub fn step_slot(self: *DirectSym, checker: anytype, base: []const ValueId) value.Error!void {
    assert(self.frames.items.len > 0);
    const top = &self.frames.items[self.frames.items.len - 1];
    const slot = checker.perm_order.items[top.k];
    assert(slot < base.len);
    const v = base[slot];
    // A partition of singletons already determines the entire permutation.
    const ref_res: RefineResult = if (self.cell_count == self.elem_count and
        checker.env.pool.get(v).deep)
        .resolved
    else
        try self.refine_value(checker, v);
    switch (ref_res) {
        .need_branch => |br| {
            top.branch_ci = br.ci;
            top.branch_u = br.u;
            top.rem_dst = self.cells[br.ci].dst;
            top.child_undo_base = @intCast(self.undo.items.len);
            top.child_cell_count = self.cell_count;
            return;
        },
        .invariant, .resolved => {},
    }
    const out = &checker.perm_candidate.items[slot];
    const best = checker.perm_best.items[slot];
    var cmp: std.math.Order = .eq;
    if (ref_res == .invariant) {
        out.* = v;
        if (top.rel == .eq) cmp = try checker.env.pool.value_cmp(v, best);
    } else {
        var fwd: [max_sym_elems]u8 = undefined;
        self.fill_completion(&fwd);
        if (top.rel == .eq) {
            cmp = try full_fcn.candidate(self, checker, v, best, &fwd, out);
        } else {
            out.* = try self.permute_fwd(checker, v, &fwd);
        }
    }
    if (cmp == .gt) {
        self.restore(top.undo_base, top.cell_count_base);
        _ = self.frames.pop();
        return;
    }
    if (cmp == .lt) top.rel = .lt;
    top.k += 1;
}

pub inline fn emit_flat_node(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    node: FlatNode,
) BfsError!u32 {
    assert(self.flat_nodes.items.len <= max_flat_nodes);
    assert(self.block_count > 0);
    const idx: u32 = @intCast(self.flat_nodes.items.len);
    try self.flat_nodes.append(gpa, node);
    return idx;
}

inline fn flat_const_slot_idx(id: ValueId) usize {
    assert(id != none);
    comptime assert(std.math.isPowerOfTwo(DirectSym.flat_const_cache_size));
    return @as(usize, (id *% 0x9E37_79B1) ^ (id >> 13)) & DirectSym.flat_const_cache_mask;
}

pub fn ensure_flat_const_cache(self: *DirectSym, gpa: std.mem.Allocator) BfsError!void {
    assert(self.block_count > 0);
    assert(self.elem_count <= max_sym_elems);
    if (self.flat_const_cache.items.len == DirectSym.flat_const_cache_size) return;
    try self.flat_const_cache.resize(gpa, DirectSym.flat_const_cache_size);
    @memset(self.flat_const_cache.items, .{});
}

pub inline fn flatten_leaf_pool(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    pool: *value.ValuePool,
    id: ValueId,
    used_mask: *u64,
) value.Error!bool {
    const e = pool.get(id);
    assert(self.block_count > 0);
    assert(id != none);
    if (e.tag == .model_v) {
        if (self.lookup_sym(e.a)) |idx| {
            assert(idx < self.elem_count);
            used_mask.* |= @as(u64, 1) << @intCast(idx);
            const nid = try emit_flat_node(self, gpa, .{
                .kind = .sym_elem,
                .elem_idx = idx,
            });
            try self.build_out.append(gpa, nid);
            try self.build_has_sym.append(gpa, true);
            return true;
        }
    }
    const nid = try emit_flat_node(self, gpa, .{
        .kind = .const_val,
        .child_start = id,
        .meta_start = gb_dsym_cert.const_key_vid,
        .fp = try Checker.fingerprint_value(pool, id),
    });
    try self.build_out.append(gpa, nid);
    try self.build_has_sym.append(gpa, false);
    return true;
}

pub inline fn flatten_leaf(
    self: *DirectSym,
    checker: anytype,
    id: ValueId,
    used_mask: *u64,
) value.Error!bool {
    return flatten_leaf_pool(self, checker.gpa, &checker.env.pool, id, used_mask);
}

pub fn flatten_push_children_pool(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    pool: *const value.ValuePool,
    id: ValueId,
) BfsError!void {
    const e = pool.get(id);
    const child_count: u32 = if (e.tag == .fcn) e.n * 2 else e.n;
    const start: u32 = if (e.tag == .record) e.n else 0;
    assert(child_count > 0);
    assert(child_count <= StoredValue.kid_count(e) - start);
    const top = &self.build_stack.items[self.build_stack.items.len - 1];
    top.id = id;
    top.expanded = true;
    top.node_base = @intCast(self.flat_nodes.items.len);
    top.child_base = @intCast(self.flat_children.items.len);
    top.meta_base = @intCast(self.flat_meta.items.len);
    top.out_base = @intCast(self.build_out.items.len);
    top.child_count = child_count;
    const kids = pool.kids_slice(id)[start .. start + child_count];
    try self.build_stack.ensureUnusedCapacity(gpa, kids.len);
    var k: usize = kids.len;
    while (k > 0) {
        k -= 1;
        self.build_stack.appendAssumeCapacity(.{ .id = kids[k], .orig_id = kids[k] });
    }
}

pub fn flatten_push_children(self: *DirectSym, checker: anytype, id: ValueId) BfsError!void {
    return flatten_push_children_pool(self, checker.gpa, &checker.env.pool, id);
}

pub fn flatten_pop_compound_pool(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    pool: *value.ValuePool,
    fr: BuildFrame,
) value.Error!bool {
    const e = pool.get(fr.id);
    assert(self.build_out.items.len == fr.out_base + fr.child_count);
    assert(self.build_has_sym.items.len == fr.out_base + fr.child_count);
    var any_sym = false;
    for (self.build_has_sym.items[fr.out_base..]) |hs| if (hs) {
        any_sym = true;
        break;
    };
    if (!any_sym) {
        value.truncate_list(&self.flat_nodes, fr.node_base);
        value.truncate_list(&self.flat_children, fr.child_base);
        value.truncate_list(&self.flat_meta, fr.meta_base);
        const fp = try Checker.fingerprint_value(pool, fr.id);
        if (self.flat_const_cache.items.len == DirectSym.flat_const_cache_size) {
            const key_id = if (fr.orig_id != none) fr.orig_id else fr.id;
            self.flat_const_cache.items[flat_const_slot_idx(key_id)] = .{
                .vid = key_id,
                .epoch = self.orbit_epoch(pool, key_id),
                .fp = fp,
            };
        }
        const nid = try emit_flat_node(self, gpa, .{
            .kind = .const_val,
            .child_start = fr.id,
            .meta_start = gb_dsym_cert.const_key_vid,
            .fp = fp,
        });
        value.truncate_list(&self.build_out, fr.out_base);
        value.truncate_list(&self.build_has_sym, fr.out_base);
        try self.build_out.append(gpa, nid);
        try self.build_has_sym.append(gpa, false);
        return self.flat_nodes.items.len <= max_flat_nodes;
    }
    const cstart: u32 = @intCast(self.flat_children.items.len);
    try self.flat_children.appendSlice(gpa, self.build_out.items[fr.out_base..]);
    const mstart: u32 = @intCast(self.flat_meta.items.len);
    if (e.tag == .record) {
        try self.flat_meta.appendSlice(gpa, pool.kids_slice(fr.id)[0..e.n]);
    }
    const kind: FlatKind = switch (e.tag) {
        .tuple => .tuple,
        .record => .record,
        .set_enum => .set_enum,
        .fcn => .fcn,
        else => unreachable,
    };
    const nid = try emit_flat_node(self, gpa, .{
        .kind = kind,
        .child_start = cstart,
        .child_len = fr.child_count,
        .meta_start = mstart,
    });
    value.truncate_list(&self.build_out, fr.out_base);
    value.truncate_list(&self.build_has_sym, fr.out_base);
    try self.build_out.append(gpa, nid);
    try self.build_has_sym.append(gpa, true);
    return self.flat_nodes.items.len <= max_flat_nodes;
}

pub fn flatten_pop_compound(self: *DirectSym, checker: anytype, fr: BuildFrame) value.Error!bool {
    return flatten_pop_compound_pool(self, checker.gpa, &checker.env.pool, fr);
}

fn try_flat_const_hit(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    pool: *const value.ValuePool,
    id: ValueId,
) BfsError!bool {
    assert(id != none);
    assert(self.block_count > 0);
    if (self.flat_const_cache.items.len != DirectSym.flat_const_cache_size) return false;
    const slot = self.flat_const_cache.items[flat_const_slot_idx(id)];
    if (slot.vid != id or slot.epoch != self.orbit_epoch(pool, id)) return false;
    const nid = try emit_flat_node(self, gpa, .{
        .kind = .const_val,
        .child_start = id,
        .meta_start = gb_dsym_cert.const_key_vid,
        .fp = slot.fp,
    });
    try self.build_out.append(gpa, nid);
    try self.build_has_sym.append(gpa, false);
    return true;
}

pub fn flatten_value_pool(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    pool: *value.ValuePool,
    root_id: ValueId,
    used_mask: *u64,
) value.Error!bool {
    assert(root_id != none);
    assert(self.block_count > 0);
    try self.build_stack.append(gpa, .{ .id = root_id, .orig_id = root_id });
    while (self.build_stack.items.len > 0) {
        const fr = self.build_stack.items[self.build_stack.items.len - 1];
        if (fr.expanded) {
            _ = self.build_stack.pop();
            if (!(try flatten_pop_compound_pool(self, gpa, pool, fr))) return false;
            continue;
        }
        const e0 = pool.get(fr.id);
        if (e0.tag == .bool_v or e0.tag == .int_v or e0.tag == .str_v or
            e0.tag == .model_v or e0.tag == .interval)
        {
            _ = self.build_stack.pop();
            _ = try flatten_leaf_pool(self, gpa, pool, fr.id, used_mask);
            if (self.flat_nodes.items.len > max_flat_nodes) return false;
            continue;
        }
        if (try try_flat_const_hit(self, gpa, pool, fr.id)) {
            _ = self.build_stack.pop();
            if (self.flat_nodes.items.len > max_flat_nodes) return false;
            continue;
        }
        if (e0.tag == .undef or e0.tag == .lazy_fcn or e0.tag == .filter_set or !e0.fin) {
            return false;
        }
        const id = if (e0.tag == .tuple or e0.tag == .record or e0.tag == .fcn or
            (e0.tag == .set_enum and e0.b == 0))
            fr.id
        else blk: {
            if (value.ValuePool.is_set_tag(e0.tag) and e0.tag != .set_enum and
                pool.known_size(fr.id) > @as(i64, @intCast(max_flat_nodes)))
            {
                return false;
            }
            break :blk try pool.elems(fr.id);
        };
        const e = pool.get(id);
        if (e.n == 0) {
            _ = self.build_stack.pop();
            _ = try flatten_leaf_pool(self, gpa, pool, id, used_mask);
            if (self.flat_nodes.items.len > max_flat_nodes) return false;
            continue;
        }
        const cc: usize = if (e.tag == .fcn) e.n * 2 else e.n;
        if (self.flat_nodes.items.len + cc + 1 > max_flat_nodes) return false;
        try flatten_push_children_pool(self, gpa, pool, id);
    }
    assert(self.build_out.items.len == 1);
    return true;
}

pub fn flatten_value(
    self: *DirectSym,
    checker: anytype,
    root_id: ValueId,
    used_mask: *u64,
) value.Error!bool {
    return flatten_value_pool(self, checker.gpa, &checker.env.pool, root_id, used_mask);
}

pub fn flatten_row(self: *DirectSym, checker: anytype, r: []const ValueId) value.Error!?u64 {
    assert(r.len == checker.n);
    assert(self.block_count > 0);
    self.clear_flat_bufs();
    try ensure_flat_const_cache(self, checker.gpa);
    try self.flat_roots.ensureTotalCapacity(checker.gpa, r.len);
    var used_mask: u64 = 0;
    for (r) |root_id| {
        value.truncate_list(&self.build_stack, 0);
        value.truncate_list(&self.build_out, 0);
        value.truncate_list(&self.build_has_sym, 0);
        if (!(try flatten_value_pool(
            self,
            checker.gpa,
            &checker.env.pool,
            root_id,
            &used_mask,
        ))) return null;
        self.flat_roots.appendAssumeCapacity(self.build_out.items[0]);
    }
    assert(self.flat_roots.items.len == r.len);
    return used_mask;
}

pub fn refine_bottom_up(
    self: *DirectSym,
    color: *const [max_sym_elems]u16,
    first_round: bool,
) void {
    const nodes = self.flat_nodes.items;
    const nh = self.node_h.items;
    const chs = self.flat_children.items;
    const fds = self.flat_meta.items;
    assert(nh.len == nodes.len);
    assert(nodes.len > 0);
    for (nodes, 0..) |nd, i| {
        if (!first_round and nd.kind == .const_val) continue;
        nh[i] = switch (nd.kind) {
            .const_val => mix64(nd.fp.lo ^ std.math.rotl(u64, nd.fp.hi, 17)),
            .sym_elem => mix64(0x5359_4D00 ^ @as(u64, color[nd.elem_idx])),
            .tuple => blk: {
                var h = mix64(0x5455_5000 ^ nd.child_len);
                for (chs[nd.child_start .. nd.child_start + nd.child_len], 0..) |c, k| {
                    h = mix64(h ^ nh[c] ^ (@as(u64, k) *% 0x9E37_79B9_7F4A_7C15));
                }
                break :blk h;
            },
            .record => blk: {
                var h = mix64(0x5245_4300 ^ nd.child_len);
                const rc = chs[nd.child_start .. nd.child_start + nd.child_len];
                const rf = fds[nd.meta_start .. nd.meta_start + nd.child_len];
                for (rc, rf) |c, fd| {
                    h = mix64(h ^ nh[c] ^ (@as(u64, fd) *% 0x9E37_79B9_7F4A_7C15));
                }
                break :blk h;
            },
            .set_enum => blk: {
                var sum: u64 = 0;
                var xacc: u64 = 0;
                for (chs[nd.child_start .. nd.child_start + nd.child_len]) |c| {
                    const m = mix64(nh[c] ^ 0x5345_5400);
                    sum +%= m;
                    xacc ^= m;
                }
                break :blk mix64(sum ^ std.math.rotl(u64, xacc, 19) ^ nd.child_len);
            },
            .fcn => blk: {
                const half = nd.child_len / 2;
                const ks = chs[nd.child_start .. nd.child_start + half];
                const vs = chs[nd.child_start + half .. nd.child_start + nd.child_len];
                var sum: u64 = 0;
                var xacc: u64 = 0;
                for (ks, vs) |kc, vc| {
                    const p = mix64(nh[kc] ^ std.math.rotl(u64, nh[vc], 23) ^ 0x4643_4E00);
                    sum +%= p;
                    xacc ^= p;
                }
                break :blk mix64(sum ^ std.math.rotl(u64, xacc, 29) ^ half);
            },
        };
    }
}
