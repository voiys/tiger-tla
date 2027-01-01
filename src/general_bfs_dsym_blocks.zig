//! Direct symmetry setup, block bookkeeping, forward permutation and fast refinement.
const std = @import("std");
const assert = std.debug.assert;
const fast_fpset_mod = @import("general_bfs_fast_fpset.zig");
const fpset_mod = @import("general_bfs_fpset.zig");
const frontier_mod = @import("general_bfs_frontier.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const none = value.none;
const no_parent = fpset_mod.no_parent;
const mix128 = fast_fpset_mod.mix128;
const StoredValue = frontier_mod.StoredValue;

const full = @import("general_bfs_dsym_full.zig");
const gb_dsym = @import("general_bfs_dsym.zig");
const gb_shared_eval = @import("general_bfs_shared_eval.zig");
const gb_sym_util = @import("general_bfs_sym_util.zig");
const general_bfs = @import("general_bfs.zig");
const DirectSym = gb_dsym.DirectSym;
const BfsError = general_bfs.BfsError;
const max_sym_elems = general_bfs.max_sym_elems;
const SharedEval = gb_shared_eval.SharedEval;
const SymBranch = gb_sym_util.SymBranch;
const SymCell = gb_sym_util.SymCell;
const SymElemRef = gb_sym_util.SymElemRef;
const block_full_mask = gb_sym_util.block_full_mask;
const low_bits = gb_sym_util.low_bits;
const max_small_elems = gb_sym_util.max_small_elems;
const max_small_group = gb_sym_util.max_small_group;
const max_sym_blocks = gb_sym_util.max_sym_blocks;
const pad_group_m = gb_sym_util.pad_group_m;
const sat_factorial = gb_sym_util.sat_factorial;

const apply_cell_perm = DirectSym.apply_cell_perm;
const flat_premix = DirectSym.flat_premix;

pub fn active(self: *const DirectSym) bool {
    assert(self.block_count <= max_sym_blocks);
    assert(self.elem_count <= max_sym_elems);
    return self.block_count > 0;
}

pub inline fn lookup_sym(self: *const DirectSym, s: intern.StrId) ?u8 {
    assert(self.elem_count <= max_sym_elems);
    assert(self.block_count <= max_sym_blocks);
    if (s >= self.model_lut.items.len) return null;
    const idx = self.model_lut.items[s];
    return if (idx == 0xFF) null else idx;
}

pub inline fn lookup_ref(self: *const DirectSym, s: intern.StrId) ?SymElemRef {
    assert(self.elem_count <= max_sym_elems);
    assert(self.block_count <= max_sym_blocks);
    const idx = self.lookup_sym(s) orelse return null;
    return .{ .block = self.elem_block[idx], .idx = self.elem_local[idx] };
}

pub fn clone_config(src: *const DirectSym, gpa: std.mem.Allocator) BfsError!DirectSym {
    assert(src.block_count <= max_sym_blocks);
    assert(src.elem_count <= max_sym_elems);
    var out: DirectSym = .{
        .block_count = src.block_count,
        .block_off = src.block_off,
        .block_len = src.block_len,
        .elem_count = src.elem_count,
        .elem_strs = src.elem_strs,
        .elem_block = src.elem_block,
        .elem_local = src.elem_local,
        .elem_fps = src.elem_fps,
    };
    if (out.block_count > 0) out.rebuild_small_group();
    errdefer out.deinit(gpa);
    try out.model_lut.appendSlice(gpa, src.model_lut.items);
    return out;
}

pub fn deinit(self: *DirectSym, gpa: std.mem.Allocator) void {
    assert(self.block_count <= max_sym_blocks);
    assert(self.elem_count <= max_sym_elems);
    self.lazy.deinit(gpa);
    self.memo.deinit(gpa);
    self.support.deinit(gpa);
    mem_util.deinit_fields(self, gpa);
    if (self.orbit_slots.len > 0) gpa.free(self.orbit_slots);
    if (self.orbit_fps.len > 0) gpa.free(self.orbit_fps);
    if (self.term_cache_keys.len > 0) gpa.free(self.term_cache_keys);
    if (self.term_cache_lo.len > 0) gpa.free(self.term_cache_lo);
    if (self.term_cache_hi.len > 0) gpa.free(self.term_cache_hi);
    self.* = .{};
}

pub fn begin_level(self: *DirectSym) void {
    assert(self.block_count <= max_sym_blocks);
    assert(self.elem_count <= max_sym_elems);
    self.orbit_parent_sid = no_parent;
    self.orbit_parent_slots_len = 0;
    self.view_prefix_cache.valid_vars = 0;
    value.truncate_list(&self.orbit_parent_vids, 0);
    self.lazy.prefixes.clearRetainingCapacity();
    self.orbit_level_epoch +%= 1;
    if (self.orbit_level_epoch == 0) {
        self.lazy.reset();
        self.orbit_level_epoch = 1;
        if (self.orbit_slots.len > 0) @memset(self.orbit_slots, .{});
        if (self.flat_const_cache.items.len > 0) @memset(self.flat_const_cache.items, .{});
    }
    self.term_local_epoch +%= 1;
    if (self.term_local_epoch == 0) {
        self.term_local_epoch = 1;
        if (self.term_cache_keys.len > 0) @memset(self.term_cache_keys, .{});
    }
}

pub fn reset(self: *DirectSym) void {
    assert(self.block_count <= max_sym_blocks);
    assert(self.elem_count <= max_sym_elems);
    self.lazy.reset();
    self.support.clear();
    self.block_count = 0;
    self.elem_count = 0;
    self.small_m = 0;
    self.cell_count = 0;
    self.has_last_win = false;
    self.orbit_parent_sid = no_parent;
    self.orbit_parent_slots_len = 0;
    self.view_prefix_cache.valid_vars = 0;
    value.truncate_list(&self.orbit_parent_vids, 0);
    self.orbit_level_epoch = 1;
    self.term_local_epoch = 1;
    if (self.orbit_slots.len > 0) @memset(self.orbit_slots, .{});
    if (self.term_cache_keys.len > 0) @memset(self.term_cache_keys, .{});
    if (self.flat_const_cache.items.len > 0) @memset(self.flat_const_cache.items, .{});
    self.model_lut.clearRetainingCapacity();
    self.undo.clearRetainingCapacity();
    self.frames.clearRetainingCapacity();
    self.memo.clear();
    self.scan_work.clearRetainingCapacity();
    self.clear_flat_bufs();
}

pub fn clear_flat_bufs(self: *DirectSym) void {
    assert(self.block_count <= max_sym_blocks);
    assert(self.elem_count <= max_sym_elems);
    value.truncate_list(&self.flat_nodes, 0);
    value.truncate_list(&self.flat_children, 0);
    value.truncate_list(&self.flat_meta, 0);
    value.truncate_list(&self.flat_roots, 0);
    value.truncate_list(&self.build_stack, 0);
    value.truncate_list(&self.build_out, 0);
    value.truncate_list(&self.build_has_sym, 0);
}

pub fn rebuild_small_group(self: *DirectSym) void {
    assert(self.block_count <= max_sym_blocks);
    assert(self.elem_count <= max_sym_elems);
    var order: u64 = 1;
    for (0..self.block_count) |b| order = order *| sat_factorial(self.block_len[b]);
    if (order < 2 or order > max_small_group or self.elem_count > max_small_elems) {
        self.small_m = 0;
        return;
    }
    self.small_m = @intCast(order);
    const m_pad = pad_group_m(@intCast(order));
    var p: u32 = 0;
    while (p < order) : (p += 1) {
        var rem = p;
        var fwd: [max_sym_elems]u8 = @splat(0);
        for (0..self.block_count) |b| {
            const off = self.block_off[b];
            const len = self.block_len[b];
            const fac: u32 = @intCast(sat_factorial(len));
            var src: [5]u8 = undefined;
            for (0..len) |j| src[j] = @intCast(off + j);
            apply_cell_perm(len, rem % fac, src[0..len], 0, &fwd);
            rem /= fac;
        }
        for (0..self.elem_count) |e| {
            const target = self.block_off[self.elem_block[e]] + fwd[e];
            const fp = self.elem_fps[target];
            const pm = flat_premix(fp);
            self.small_elem_fps[e][p] = fp;
            self.small_elem_img[e][p] = fwd[e];
            self.small_elem_pm_lo[e][p] = pm.lo;
            self.small_elem_pm_hi[e][p] = pm.hi;
        }
    }
    for (0..self.elem_count) |e| {
        for (@intCast(order)..m_pad) |q| {
            self.small_elem_img[e][q] = 0;
            self.small_elem_pm_lo[e][q] = 0;
            self.small_elem_pm_hi[e][q] = 0;
        }
    }
    if (self.small_m <= self.small.forward.len) self.small.init(self);
}

pub fn add_block(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    input: []const intern.StrId,
) BfsError!void {
    // Compatible model values compare by StrId. Normalize once so every cell bit
    // and local index is also the sorted domain position, even for unordered input.
    assert(input.len >= 2);
    var sorted: [max_sym_elems]intern.StrId = undefined;
    const strs = sorted[0..input.len];
    @memcpy(strs, input);
    std.mem.sort(intern.StrId, strs, {}, std.sort.asc(intern.StrId));
    assert(strs.len <= max_sym_elems);
    assert(self.block_count < max_sym_blocks);
    self.memo.clear();
    self.support.clear();
    self.memo_fwd[0] = 0xff; // Force recomputation after a configuration change.
    const b = self.block_count;
    const off = self.elem_count;
    assert(@as(usize, off) + strs.len <= max_sym_elems);
    self.block_off[b] = off;
    self.block_len[b] = @intCast(strs.len);
    const max_s = strs[strs.len - 1];
    if (@as(usize, max_s) + 1 > self.model_lut.items.len) {
        const old = self.model_lut.items.len;
        try self.model_lut.resize(gpa, @as(usize, max_s) + 1);
        @memset(self.model_lut.items[old..], 0xFF);
    }
    for (strs, 0..) |s, i| {
        assert(i == 0 or strs[i - 1] < s);
        const idx: u8 = @intCast(off + i);
        self.elem_strs[idx] = s;
        self.elem_block[idx] = b;
        self.elem_local[idx] = @intCast(i);
        const ef = mix128(.{
            .lo = 0x5359_4D45_4C45_4D00 ^ @as(u64, idx),
            .hi = (@as(u64, s) *% 0x9E37_79B9_7F4A_7C15) | 1,
        });
        self.elem_fps[idx] = .{ .lo = ef.lo | 1, .hi = ef.hi | 1 };
        self.model_lut.items[s] = idx;
    }
    self.elem_count += @intCast(strs.len);
    self.block_count += 1;
    self.rebuild_small_group();
}

pub fn find_cell(self: *const DirectSym, block: u8, u: u8) u8 {
    assert(block < self.block_count);
    assert(u < self.block_len[block]);
    const bit = @as(u64, 1) << @intCast(u);
    for (self.cells[0..self.cell_count], 0..) |c, ci| {
        if (c.block == block and (c.src & bit) != 0) return @intCast(ci);
    }
    unreachable;
}

pub fn split_singleton(
    self: *DirectSym,
    gpa: std.mem.Allocator,
    ci: u8,
    u: u8,
    t: u8,
) BfsError!void {
    assert(ci < self.cell_count);
    const prev = self.cells[ci];
    const ubit = @as(u64, 1) << @intCast(u);
    const tbit = @as(u64, 1) << @intCast(t);
    assert((prev.src & ubit) != 0);
    assert((prev.dst & tbit) != 0);
    if (prev.src == ubit) return;
    assert(self.cell_count < max_sym_elems);
    try self.undo.append(gpa, .{ .ci = ci, .prev = prev });
    self.cells[ci] = .{ .block = prev.block, .src = ubit, .dst = tbit };
    self.cells[self.cell_count] = .{
        .block = prev.block,
        .src = prev.src ^ ubit,
        .dst = prev.dst ^ tbit,
    };
    self.cell_count += 1;
}

pub fn restore(self: *DirectSym, undo_base: u32, cell_count_base: u8) void {
    assert(undo_base <= self.undo.items.len);
    assert(cell_count_base <= self.cell_count);
    while (self.undo.items.len > undo_base) {
        const e = self.undo.pop().?;
        self.cells[e.ci] = e.prev;
    }
    self.cell_count = cell_count_base;
}

pub fn fill_completion(self: *const DirectSym, fwd: *[max_sym_elems]u8) void {
    assert(self.block_count > 0);
    assert(self.cell_count <= self.elem_count);
    for (self.cells[0..self.cell_count]) |c| {
        assert(@popCount(c.src) == @popCount(c.dst));
        const off = self.block_off[c.block];
        var sm = c.src;
        var dm = c.dst;
        while (sm != 0) {
            const u: u8 = @intCast(@ctz(sm));
            const t: u8 = @intCast(@ctz(dm));
            fwd[off + u] = t;
            sm &= sm - 1;
            dm &= dm - 1;
        }
    }
}

// Both the inputs and the images can be scratch IDs, even for permanent roots.
// Reset, rewind and worker arena rebinding all advance this pool-local epoch.
fn sync_epoch(self: *DirectSym, pool: *const value.ValuePool) void {
    assert(self.block_count > 0);
    assert(self.elem_count >= 2);
    if (self.memo_epoch == pool.scratch_epoch) return;
    self.memo.clear();
    self.support.clear();
    self.memo_epoch = pool.scratch_epoch;
}

// Small permutations fit losslessly beside a ValueId. Larger groups keep only
// the current completion. Evict between roots so pending children stay available.
pub fn begin_fwd(
    self: *DirectSym,
    pool: *const value.ValuePool,
    fwd: *const [max_sym_elems]u8,
) void {
    const n = self.elem_count;
    assert(n >= 2);
    assert(n <= max_sym_elems);
    sync_epoch(self, pool);
    if (self.memo.count() >= 4096) self.memo.clear();
    if (std.mem.eql(u8, self.memo_fwd[0..n], fwd[0..n])) return;
    @memcpy(self.memo_fwd[0..n], fwd[0..n]);
    self.moved = 0;
    self.memo_prefix = 0;
    if (n > 8) self.memo.clear();
    for (fwd[0..n], 0..) |t, i| {
        self.inv_fwd[self.block_off[self.elem_block[i]] + t] = self.elem_local[i];
        if (t != self.elem_local[i]) self.moved |= @as(u64, 1) << @intCast(i);
        if (n <= 8) self.memo_prefix = (self.memo_prefix << 4) | t;
    }
    self.memo_prefix <<= 32;
}

pub fn permuted_fwd(
    self: *const DirectSym,
    pool: *value.ValuePool,
    id: ValueId,
    fwd: *const [max_sym_elems]u8,
) value.Error!?ValueId {
    assert(id != none);
    assert(self.block_count > 0);
    assert(self.memo_epoch == pool.scratch_epoch);
    assert(std.mem.eql(u8, self.memo_fwd[0..self.elem_count], fwd[0..self.elem_count]));
    return switch (pool.tag(id)) {
        .bool_v, .int_v, .str_v, .interval => id,
        .model_v => blk: {
            const ref = self.lookup_ref(pool.str_of(id)) orelse break :blk id;
            const off = self.block_off[ref.block];
            const t = fwd[off + ref.idx];
            if (t == ref.idx) break :blk id;
            break :blk try pool.mk_model(self.elem_strs[off + t]);
        },
        else => self.memo.get(self.memo_prefix | id),
    };
}

pub fn permute_fwd(
    self: *DirectSym,
    checker: anytype,
    root: ValueId,
    fwd: *const [max_sym_elems]u8,
) value.Error!ValueId {
    assert(root != none);
    assert(self.block_count > 0);
    const pool = &checker.env.pool;
    begin_fwd(self, pool, fwd);
    if (pool.get(root).deep) {
        if (self.moved == 0) return root;
        if (self.support.get(root)) |mask| {
            if (mask & self.moved == 0) return root;
        }
    }
    if (try self.permuted_fwd(pool, root, fwd)) |hit| return hit;
    assert(checker.perm_work.items.len == 0);
    try checker.perm_work.append(checker.gpa, .{ .id = root });
    defer value.truncate_list(&checker.perm_work, 0);
    while (checker.perm_work.items.len > 0) {
        const top = checker.perm_work.items.len - 1;
        const fr = checker.perm_work.items[top];
        if (!fr.expanded) {
            if (try self.permuted_fwd(pool, fr.id, fwd) != null) {
                value.truncate_list(&checker.perm_work, top);
                continue;
            }
            const src = if (pool.is_fcn_like(fr.id)) fr.id else try pool.elems(fr.id);
            checker.perm_work.items[top].src = src;
            checker.perm_work.items[top].expanded = true;
            if (try self.permute_fwd_push(checker, src, fwd)) continue;
        }
        const cur = checker.perm_work.items[top];
        const img = try self.permute_fwd_build(checker, cur.src, fwd);
        try self.memo.put(checker.gpa, self.memo_prefix | cur.id, img);
        value.truncate_list(&checker.perm_work, top);
    }
    return (try self.permuted_fwd(pool, root, fwd)).?;
}

pub inline fn fwd_lookup(
    self: *const DirectSym,
    pool: *value.ValuePool,
    id: ValueId,
    fwd: *const [max_sym_elems]u8,
) value.Error!?ValueId {
    return self.permuted_fwd(pool, id, fwd);
}

pub fn permute_fwd_push(
    self: *const DirectSym,
    checker: anytype,
    src: ValueId,
    fwd: *const [max_sym_elems]u8,
) value.Error!bool {
    return SharedEval.permute_push_kids(checker, src, self, fwd, fwd_lookup);
}

pub fn permute_fwd_build(
    self: *const DirectSym,
    checker: anytype,
    src: ValueId,
    fwd: *const [max_sym_elems]u8,
) value.Error!ValueId {
    assert(self.block_count > 0);
    const pool = &checker.env.pool;
    if (full.block(self, pool, src)) |b| {
        return full.scatter(self, pool, src, b, fwd);
    }
    return SharedEval.permute_build_with(checker, src, self, fwd, true, fwd_lookup);
}

pub fn norm_value(pool: *value.ValuePool, id: ValueId) value.Error!ValueId {
    assert(id != none);
    assert(pool.empty_set != none);
    const e = pool.get(id);
    return switch (e.tag) {
        .bool_v, .int_v, .str_v, .interval, .model_v, .tuple, .record, .fcn => id,
        .set_enum => if (e.b == 0) id else pool.elems(id),
        else => pool.elems(id),
    };
}

fn scan_leaf(
    self: *const DirectSym,
    e: value.Entry,
    saw_sym: *bool,
    need_branch: bool,
) ?SymBranch {
    assert(self.block_count > 0);
    assert(e.tag != .undef);
    if (e.tag != .model_v) return null;
    const ref = self.lookup_ref(e.a) orelse return null;
    saw_sym.* = true;
    if (!need_branch) return null;
    const ci = self.find_cell(ref.block, ref.idx);
    if (@popCount(self.cells[ci].src) <= 1) return null;
    return .{ .ci = ci, .u = ref.idx };
}

pub fn scan_sym(
    self: *DirectSym,
    checker: anytype,
    roots: []const ValueId,
    saw_sym: *bool,
    need_branch: bool,
) value.Error!?SymBranch {
    assert(self.block_count > 0);
    assert(self.scan_work.items.len == 0);
    const pool = &checker.env.pool;
    if (roots.len != 1) return scan_tree(self, checker, roots, saw_sym, need_branch);
    const root = roots[0];
    const entry = pool.get(root);
    switch (entry.tag) {
        .bool_v, .int_v, .str_v, .interval, .model_v => {
            return scan_leaf(self, entry, saw_sym, need_branch);
        },
        else => {},
    }
    sync_epoch(self, pool);
    if (self.support.get(root)) |mask| {
        if (mask == 0) return null;
        saw_sym.* = true;
        if (!need_branch) return null;
        // Preserve the original DFS tie order whenever branching is possible.
        for (self.cells[0..self.cell_count]) |cell| {
            if (@popCount(cell.src) <= 1) continue;
            const off = self.block_off[cell.block];
            if (mask & (cell.src << @intCast(off)) != 0) break;
        } else return null;
    }
    return scan_tree(self, checker, roots, saw_sym, need_branch);
}

fn scan_tree(
    self: *DirectSym,
    checker: anytype,
    roots: []const ValueId,
    saw_sym: *bool,
    need_branch: bool,
) value.Error!?SymBranch {
    assert(self.scan_work.items.len == 0);
    assert(self.block_count > 0);
    const pool = &checker.env.pool;
    var support: u64 = 0;
    try self.scan_work.appendSlice(checker.gpa, roots);
    defer self.scan_work.clearRetainingCapacity();
    var best: ?SymBranch = null;
    var best_sz: u32 = std.math.maxInt(u32);
    while (self.scan_work.pop()) |id0| {
        const id = try norm_value(pool, id0);
        const e = pool.get(id);
        switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => {},
            .model_v => {
                const ref = self.lookup_ref(e.a) orelse continue;
                saw_sym.* = true;
                if (!need_branch) return null;
                const idx = self.block_off[ref.block] + ref.idx;
                support |= @as(u64, 1) << @intCast(idx);
                const ci = self.find_cell(ref.block, ref.idx);
                const sz = @popCount(self.cells[ci].src);
                if (sz > 1 and sz < best_sz) {
                    best = .{ .ci = ci, .u = ref.idx };
                    best_sz = sz;
                    if (best_sz == 2) return best;
                }
            },
            .tuple, .set_enum, .record, .fcn => {
                const kids = StoredValue.kid_count(e);
                const first = if (e.tag == .record) e.n else 0;
                try self.scan_work.appendSlice(checker.gpa, pool.kids_slice(id)[first..kids]);
            },
            else => unreachable,
        }
    }
    // Early exits above only saw a prefix, which cannot prove invariance.
    if (roots.len == 1) {
        if (self.support.count() >= 4096) self.support.clear();
        try self.support.put(checker.gpa, roots[0], support);
    }
    return best;
}

pub fn refine_set_fast3(
    self: *DirectSym,
    checker: anytype,
    s: ValueId,
    saw_sym: *bool,
) value.Error!bool {
    const pool = &checker.env.pool;
    const e = pool.get(s);
    assert(e.tag == .set_enum);
    assert(e.b == 0);
    assert(self.block_count > 0);
    var hit_mask: [max_sym_blocks]u64 = @splat(0);
    var any_hit = false;
    for (0..e.n) |i| {
        const elem = pool.kid(s, @intCast(i));
        switch (pool.tag(elem)) {
            .bool_v, .int_v, .str_v, .interval => {},
            .model_v => if (self.lookup_ref(pool.str_of(elem))) |ref| {
                hit_mask[ref.block] |= @as(u64, 1) << @intCast(ref.idx);
                any_hit = true;
                saw_sym.* = true;
            },
            else => return false,
        }
    }
    if (!any_hit) return true;
    const orig_count = self.cell_count;
    for (0..orig_count) |ci| {
        const prev = self.cells[ci];
        const hit = prev.src & hit_mask[prev.block];
        if (hit == 0 or hit == prev.src) continue;
        assert(self.cell_count < max_sym_elems);
        try self.undo.append(checker.gpa, .{ .ci = @intCast(ci), .prev = prev });
        const low = low_bits(prev.dst, @popCount(hit));
        self.cells[ci] = .{ .block = prev.block, .src = hit, .dst = low };
        self.cells[self.cell_count] = .{
            .block = prev.block,
            .src = prev.src ^ hit,
            .dst = prev.dst ^ low,
        };
        self.cell_count += 1;
    }
    return true;
}

pub fn refine_block_by_values(
    self: *DirectSym,
    checker: anytype,
    block: u8,
    val_of: *const [max_sym_elems]ValueId,
) value.Error!void {
    assert(block < self.block_count);
    const pool = &checker.env.pool;
    const off = self.block_off[block];
    const orig_count = self.cell_count;
    for (0..orig_count) |ci| {
        const prev = self.cells[ci];
        if (prev.block != block or @popCount(prev.src) <= 1) continue;
        var elems: [max_sym_elems]u8 = undefined;
        var r: usize = 0;
        var sm = prev.src;
        while (sm != 0) : (sm &= sm - 1) {
            elems[r] = @intCast(@ctz(sm));
            r += 1;
        }
        assert(r >= 2);
        var i: usize = 1;
        while (i < r) : (i += 1) {
            const cur = elems[i];
            var j = i;
            while (j > 0 and try pool.value_cmp(
                val_of[off + elems[j - 1]],
                val_of[off + cur],
            ) == .gt) : (j -= 1) {
                elems[j] = elems[j - 1];
            }
            elems[j] = cur;
        }
        if (try pool.value_cmp(val_of[off + elems[0]], val_of[off + elems[r - 1]]) == .eq) {
            continue;
        }
        try self.split_cell_runs(checker, @intCast(ci), prev, elems[0..r], off, val_of);
    }
}

pub fn split_cell_runs(
    self: *DirectSym,
    checker: anytype,
    ci: u8,
    prev: SymCell,
    elems: []const u8,
    off: u8,
    val_of: *const [max_sym_elems]ValueId,
) value.Error!void {
    assert(elems.len >= 2);
    assert(ci < self.cell_count);
    const pool = &checker.env.pool;
    try self.undo.append(checker.gpa, .{ .ci = ci, .prev = prev });
    var rem_dst = prev.dst;
    var pos: usize = 0;
    var first = true;
    while (pos < elems.len) {
        const rep = val_of[off + elems[pos]];
        var run_src: u64 = @as(u64, 1) << @intCast(elems[pos]);
        var run_len: u32 = 1;
        pos += 1;
        while (pos < elems.len and
            try pool.value_cmp(val_of[off + elems[pos]], rep) == .eq) : (pos += 1)
        {
            run_src |= @as(u64, 1) << @intCast(elems[pos]);
            run_len += 1;
        }
        const sub_dst = low_bits(rem_dst, run_len);
        rem_dst ^= sub_dst;
        const cell: SymCell = .{ .block = prev.block, .src = run_src, .dst = sub_dst };
        if (first) {
            self.cells[ci] = cell;
            first = false;
        } else {
            assert(self.cell_count < max_sym_elems);
            self.cells[self.cell_count] = cell;
            self.cell_count += 1;
        }
    }
    assert(rem_dst == 0);
}

pub fn try_refine_fcn_fast4(
    self: *DirectSym,
    checker: anytype,
    f: ValueId,
    saw_sym: *bool,
) value.Error!bool {
    const pool = &checker.env.pool;
    const e = pool.get(f);
    assert(e.tag == .fcn);
    assert(self.block_count > 0);
    var seen: [max_sym_blocks]u64 = @splat(0);
    var val_of: [max_sym_elems]ValueId = @splat(none);
    var any_block = false;
    for (0..e.n) |i| {
        const key = pool.kid(f, @intCast(i));
        const val = pool.kid(f, e.n + @as(u32, @intCast(i)));
        if (pool.tag(key) == .model_v) {
            if (self.lookup_ref(pool.str_of(key))) |ref| {
                seen[ref.block] |= @as(u64, 1) << @intCast(ref.idx);
                val_of[self.block_off[ref.block] + ref.idx] = val;
                any_block = true;
                continue;
            }
        }
        var k_sym = false;
        _ = try self.scan_sym(checker, &.{key}, &k_sym, false);
        if (k_sym) return false;
    }
    if (!any_block) return false;
    for (0..self.block_count) |b| {
        if (seen[b] != 0 and seen[b] != block_full_mask(self.block_len[b])) return false;
    }
    for (0..e.n) |i| {
        var v_sym = false;
        const val = pool.kid(f, e.n + @as(u32, @intCast(i)));
        _ = try self.scan_sym(checker, &.{val}, &v_sym, false);
        if (v_sym) return false;
    }
    saw_sym.* = true;
    for (0..self.block_count) |b| {
        if (seen[b] != 0) try self.refine_block_by_values(checker, @intCast(b), &val_of);
    }
    return true;
}
