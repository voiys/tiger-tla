//! Iterative coset search for a certified subgroup. Keep the winning map, not
//! scratch IDs. Only the final materialization escapes the per-candidate mark.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const bfs = @import("general_bfs.zig");
const unpacked = @import("general_bfs_seval_unpacked.zig");
const Group = @import("general_bfs_sym_bsgs.zig").BsgsGroup;
const Id = value.ValueId;

pub const SearchStats = struct {
    nodes_visited: u64 = 0,
    compare_calls: u64 = 0,
    prefix_pruned: u64 = 0,
};

const max_stream_coords: usize = 256;
const max_stack_words: usize = 4096;
const max_stack_depth: usize = 64;

const Images = struct {
    group: *const Group,
    memo: *value.EpochMap(u64, Id),
    lanes: [2][]const u32,

    fn lookup(img: *const Images, pool: *value.ValuePool, id: Id, lane: u32) value.Error!?Id {
        assert(lane < img.lanes.len);
        assert(id != value.none);
        const e = pool.get(id);
        switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => return id,
            .model_v => {
                const i = img.group.index.get(e.a) orelse return id;
                return try pool.mk_model(img.group.names[img.lanes[lane][i]]);
            },
            .tuple, .fcn, .record, .set_enum => if (e.n == 0) return id,
            else => {},
        }
        return img.memo.get((@as(u64, lane) << 32) | id);
    }
};

fn orbits_homogeneous(pool: *const value.ValuePool, group: *const Group) bool {
    assert(group.names.len == group.roots.len);
    assert(group.names.len > 0);
    for (group.names, group.roots) |name, r| {
        if (pool.model_type(name) != pool.model_type(group.names[r])) return false;
    }
    return true;
}

/// Depth `1..k` after which every atom inside `root` is fixed by all suffix stabilizers.
fn var_fixed_depth(
    ck: anytype,
    group: *const Group,
    root: Id,
) value.Error!u32 {
    assert(root != value.none);
    assert(ck.perm_work.items.len == 0);
    const pool = &ck.env.pool;
    const k: u32 = @intCast(group.base.len);
    var bound: u32 = 0;
    defer ck.perm_work.clearRetainingCapacity();
    try ck.perm_work.append(ck.gpa, .{ .id = root });
    while (ck.perm_work.pop()) |f| {
        const e = pool.get(f.id);
        switch (e.tag) {
            .model_v => if (group.index.get(e.a)) |i| {
                bound = @max(bound, group.fixed_after[i]);
            },
            .bool_v, .int_v, .str_v, .interval => {},
            .tuple, .record, .fcn, .set_enum => {
                if (!e.deep) return k;
                const start = if (e.tag == .record) e.n else 0;
                for (pool.kids_slice(f.id)[start..]) |id| {
                    try ck.perm_work.append(ck.gpa, .{ .id = id });
                }
            },
            else => return k,
        }
    }
    return bound;
}

const PrefixPlan = struct {
    coords: [max_stream_coords]u32 = undefined,
    coord_len: usize = 0,
    tail_var_start: usize = 0,
    all_streamed: bool = false,
    state_fixed_after: u32 = 0,
};

fn stream_one_var(
    pool: *const value.ValuePool,
    group: *const Group,
    root: Id,
    plan: *PrefixPlan,
) bool {
    assert(root != value.none);
    assert(plan.coord_len <= max_stream_coords);
    var walk: [128]Id = undefined;
    var wp: usize = 1;
    walk[0] = root;
    while (wp > 0) {
        wp -= 1;
        const id = walk[wp];
        const e = pool.get(id);
        switch (e.tag) {
            .bool_v, .int_v, .str_v, .interval => {},
            .model_v => if (group.index.get(e.a)) |i| {
                if (plan.coord_len >= max_stream_coords) return false;
                plan.coords[plan.coord_len] = i;
                plan.coord_len += 1;
                plan.state_fixed_after = @max(plan.state_fixed_after, group.fixed_after[i]);
            },
            .tuple, .record => {
                if (!e.deep or wp + e.n > walk.len) return false;
                const start: usize = if (e.tag == .record) e.n else 0;
                const kids = pool.kids_slice(id)[start .. start + e.n];
                var j: usize = kids.len;
                while (j > 0) {
                    j -= 1;
                    walk[wp] = kids[j];
                    wp += 1;
                }
            },
            else => return false,
        }
    }
    return true;
}

fn build_prefix_plan(
    ck: anytype,
    group: *const Group,
    base: []const Id,
    bounds: []u32,
) value.Error!PrefixPlan {
    assert(bounds.len == base.len);
    assert(group.base.len > 0);
    const pool = &ck.env.pool;
    var plan: PrefixPlan = .{};
    const can_stream = orbits_homogeneous(pool, group);
    var stopped = !can_stream;
    for (base, 0..) |id, vi| {
        if (!stopped) {
            if (stream_one_var(pool, group, id, &plan)) {
                plan.tail_var_start = vi + 1;
                bounds[vi] = 0;
                continue;
            }
            stopped = true;
        }
        const b = try var_fixed_depth(ck, group, id);
        bounds[vi] = b;
        plan.state_fixed_after = @max(plan.state_fixed_after, b);
    }
    plan.all_streamed = !stopped;
    return plan;
}

fn compare(ck: anytype, img: *const Images, prefix: []const Id) value.Error!std.math.Order {
    assert(prefix.len <= ck.n);
    assert(img.memo == &ck.perm_memo);
    const pool = &ck.env.pool;
    const mark = pool.push_scratch_mark();
    defer {
        img.memo.clear();
        pool.rewind_scratch(mark);
        pool.pop_scratch_mark(mark);
    }
    for (prefix) |id| {
        const a = try unpacked.permute_with(ck, id, 0, img, Images.lookup);
        const b = try unpacked.permute_with(ck, id, 1, img, Images.lookup);
        const cmp = try pool.value_cmp(a, b);
        if (cmp != .eq) return cmp;
    }
    return .eq;
}

const PrefixCmp = enum(u8) { eq, lt, gt, unresolved };

inline fn compare_stream_prefix(
    group: *const Group,
    coords: []const u32,
    child: []const u32,
    best: []const u32,
    next_depth: u32,
) PrefixCmp {
    assert(child.len == group.names.len);
    assert(best.len == group.names.len);
    for (coords) |idx| {
        if (group.fixed_after[idx] > next_depth) return .unresolved;
        const ord = std.math.order(child[idx], best[idx]);
        if (ord == .gt) return .gt;
        if (ord == .lt) return .lt;
    }
    return .eq;
}

const TailAction = enum(u8) { prune, descend };

fn eval_tail_vars(
    ck: anytype,
    base: []const Id,
    plan: *const PrefixPlan,
    bounds: []const u32,
    child: []const u32,
    best: []u32,
    next_depth: u32,
    img: *Images,
    stats: ?*SearchStats,
) value.Error!TailAction {
    assert(bounds.len == base.len);
    assert(plan.tail_var_start <= base.len);
    if (plan.all_streamed) return .prune;
    var end: usize = plan.tail_var_start;
    while (end < bounds.len and bounds[end] <= next_depth) end += 1;
    if (end == plan.tail_var_start) return .descend;
    if (stats) |st| st.compare_calls += 1;
    img.lanes[0] = child;
    const cmp = try compare(ck, img, base[plan.tail_var_start..end]);
    if (cmp == .gt) return .prune;
    if (end == base.len) {
        if (cmp == .lt) @memcpy(best, child);
        return .prune;
    }
    return .descend;
}

const LevelBound = struct {
    coord: u32 = std.math.maxInt(u32),
    min_val: u32 = 0,
};

fn compute_level_bound(
    group: *const Group,
    plan: *const PrefixPlan,
    prefix: []const u32,
    depth: usize,
) LevelBound {
    assert(depth < group.base.len);
    assert(prefix.len == group.names.len);
    const next_depth: u32 = @intCast(depth + 1);
    const coords = plan.coords[0..plan.coord_len];
    var target: u32 = std.math.maxInt(u32);
    for (coords) |idx| {
        if (group.fixed_after[idx] <= depth) continue;
        if (group.fixed_after[idx] == next_depth) target = idx;
        break;
    }
    if (target == std.math.maxInt(u32)) return .{};
    var min_v = prefix[target];
    for (group.levels[group.base[depth]].images.items) |tr| {
        const v = prefix[tr.fwd[target]];
        if (v < min_v) min_v = v;
    }
    return .{ .coord = target, .min_val = min_v };
}

inline fn child_exceeds_bound(
    group: *const Group,
    depth: usize,
    child_idx: usize,
    prefix: []const u32,
    lbounds: *const [max_stack_depth]LevelBound,
) bool {
    assert(depth < group.base.len);
    assert(child_idx < group.children(depth));
    if (depth >= max_stack_depth) return false;
    const lb = lbounds[depth];
    if (lb.coord == std.math.maxInt(u32)) return false;
    const v = if (child_idx == 0)
        prefix[lb.coord]
    else
        prefix[group.levels[group.base[depth]].images.items[child_idx - 1].fwd[lb.coord]];
    return v > lb.min_val;
}

fn evaluate_coset_child(
    ck: anytype,
    group: *const Group,
    base: []const Id,
    plan: *const PrefixPlan,
    bounds: []const u32,
    child: []const u32,
    best: []u32,
    next_depth: u32,
    img: *Images,
    stats: ?*SearchStats,
) value.Error!TailAction {
    assert(next_depth > 0);
    assert(next_depth <= group.base.len);
    const coords = plan.coords[0..plan.coord_len];
    const pcmp = compare_stream_prefix(group, coords, child, best, next_depth);
    if (pcmp == .gt) {
        if (stats) |st| st.prefix_pruned += 1;
        return .prune;
    }
    if (pcmp == .lt and plan.state_fixed_after <= next_depth) {
        @memcpy(best, child);
        return .prune;
    }
    if (pcmp == .eq) {
        return eval_tail_vars(ck, base, plan, bounds, child, best, next_depth, img, stats);
    }
    return .descend;
}

fn search_cosets(
    ck: anytype,
    group: *const Group,
    base: []const Id,
    plan: *const PrefixPlan,
    bounds: []const u32,
    stack: []u32,
    next: []u32,
    best: []u32,
    img: *Images,
    stats: ?*SearchStats,
) value.Error!void {
    const n = group.names.len;
    const k = group.base.len;
    assert(stack.len == (k + 1) * n);
    assert(next.len == k);
    var lbounds: [max_stack_depth]LevelBound = undefined;
    var depth: usize = 0;
    next[0] = 0;
    lbounds[0] = compute_level_bound(group, plan, stack[0..n], 0);
    while (true) {
        if (next[depth] == group.children(depth)) {
            if (depth == 0) break;
            depth -= 1;
            continue;
        }
        const prefix = stack[depth * n ..][0..n];
        const ci = next[depth];
        next[depth] += 1;
        if (child_exceeds_bound(group, depth, ci, prefix, &lbounds)) {
            if (stats) |st| st.prefix_pruned += 1;
            continue;
        }
        const child = stack[(depth + 1) * n ..][0..n];
        group.descend(depth, ci, prefix, child);
        if (stats) |st| st.nodes_visited += 1;
        const act = try evaluate_coset_child(
            ck,
            group,
            base,
            plan,
            bounds,
            child,
            best,
            @intCast(depth + 1),
            img,
            stats,
        );
        if (act == .prune) continue;
        depth += 1;
        assert(depth < k);
        next[depth] = 0;
        if (depth < max_stack_depth) {
            lbounds[depth] = compute_level_bound(group, plan, child, depth);
        }
    }
}

pub fn canonical(ck: anytype, base: []const Id) value.Error![]const Id {
    return canonical_with_stats(ck, base, null);
}

pub fn canonical_with_stats(
    ck: anytype,
    base: []const Id,
    stats: ?*SearchStats,
) value.Error![]const Id {
    const group = if (@TypeOf(ck) == *bfs.Checker) &ck.bsgs.? else ck.bsgs.?;
    assert(ck.n == base.len);
    assert(group.base.len != 0);
    const n = group.names.len;
    const k = group.base.len;
    const gpa = ck.gpa;
    const words = std.math.mul(usize, k + 1, n) catch return error.OutOfMemory;
    var stack_buf: [max_stack_words]u32 = undefined;
    var next_buf: [max_stack_depth]u32 = undefined;
    var bounds_buf: [max_stack_depth]u32 = undefined;
    var best_buf: [max_stack_depth]u32 = undefined;
    const empty_u32: []u32 = &.{};
    const heap_stack: []u32 = if (words > max_stack_words) try gpa.alloc(u32, words) else empty_u32;
    defer if (heap_stack.len > 0) gpa.free(heap_stack);
    const heap_next: []u32 = if (k > max_stack_depth) try gpa.alloc(u32, k) else empty_u32;
    defer if (heap_next.len > 0) gpa.free(heap_next);
    const heap_bounds: []u32 = if (base.len > max_stack_depth)
        try gpa.alloc(u32, base.len)
    else
        empty_u32;
    defer if (heap_bounds.len > 0) gpa.free(heap_bounds);
    const heap_best: []u32 = if (n > max_stack_depth) try gpa.alloc(u32, n) else empty_u32;
    defer if (heap_best.len > 0) gpa.free(heap_best);
    const stack: []u32 = if (heap_stack.len > 0) heap_stack else stack_buf[0..words];
    const next: []u32 = if (heap_next.len > 0) heap_next else next_buf[0..k];
    const bounds: []u32 = if (heap_bounds.len > 0) heap_bounds else bounds_buf[0..base.len];
    const best: []u32 = if (heap_best.len > 0) heap_best else best_buf[0..n];
    const plan = try build_prefix_plan(ck, group, base, bounds);
    for (stack[0..n], 0..) |*x, i| x.* = @intCast(i);
    @memcpy(best, stack[0..n]);
    ck.perm_memo.clear();
    defer ck.perm_memo.clear();
    var img: Images = .{ .group = group, .memo = &ck.perm_memo, .lanes = .{ best, best } };
    try search_cosets(ck, group, base, &plan, bounds, stack, next, best, &img, stats);
    try ck.perm_best.resize(gpa, base.len);
    for (ck.perm_best.items, base) |*dst, id| {
        dst.* = try unpacked.permute_with(ck, id, 1, &img, Images.lookup);
    }
    return ck.perm_best.items;
}
