//! Compile the lexicographic value walk to destination slots. Closed sorted domains
//! compare equal before their ranges, so the first unequal leaf decides the whole row.
//! Only after selection may the projection erase hidden coordinates or reorder leaves.
const std = @import("std");
const assert = std.debug.assert;
const row = @import("packed_row.zig");
const value = @import("value.zig");
const sym = @import("general_bfs_sym_util.zig");
const lazy = @import("general_bfs_psym_lazy.zig");
const hash = @import("general_bfs_fast_fpset.zig");
const Direct = @import("general_bfs_dsym.zig").DirectSym;
const Checker = @import("general_bfs_checker.zig").Checker;
const Packed = @import("general_bfs_psym.zig").PackedSymPlan;
const Schema = row.PackedSchema;
const Id = value.ValueId;
const limit = 24;

pub const Plan = struct {
    inverse: [row.max_flat_slots][limit]u16 = undefined,
    bits: [row.max_bitset_univs][]u16 = @splat(&.{}),
    moving_sets: [row.max_bitset_univs]bool = @splat(false),
    moving: u64 = 0,
    last_visible: u16,
};

pub fn init(
    ck: *Checker,
    schema: *const Schema,
    leaves: *const row.PackedLeafPool,
    out: *Packed,
) error{OutOfMemory}!bool {
    assert(schema.view_var_mask != 0);
    assert(ck.direct_sym.small_m <= limit);
    var plan: Packed = .{ .active = true, .m = ck.direct_sym.small_m };
    defer plan.deinit(ck.gpa);
    plan.view = try ck.gpa.create(Plan);
    plan.view.?.* = .{ .last_visible = 63 - @clz(schema.view_var_mask) };
    prepare(ck, schema, &plan) catch |err| switch (err) {
        error.EvalFailed => return false,
        error.OutOfMemory => return error.OutOfMemory,
    };
    const ok = plan.sync_global_leaves(ck.gpa, leaves, &ck.direct_sym, &ck.env.pool) catch |err|
        switch (err) {
            error.EvalFailed => return false,
            error.OutOfMemory => return error.OutOfMemory,
        };
    if (!ok) return false;
    out.* = plan;
    plan = .{};
    return true;
}

fn prepare(ck: *Checker, schema: *const Schema, plan: *Packed) value.Error!void {
    const view = plan.view.?;
    assert(plan.m >= 2);
    assert(view.last_visible < schema.n_vars);
    for (schema.bitset_univs, 0..) |u, ui| {
        view.bits[ui] = try ck.gpa.alloc(u16, u.elems.len * plan.m);
        for (0..plan.m) |p| {
            for (u.elems, 0..) |_, i| {
                const dst = try destination(ck, u.elems, i, p);
                view.bits[ui][p * u.elems.len + i] = dst;
                if (dst != i) view.moving_sets[ui] = true;
            }
        }
    }
    for (0..schema.n_vars) |vi| {
        for (0..plan.m) |p| try walk(ck, schema, plan, vi, p);
    }
    for (0..schema.total_slots) |si| {
        const lanes = view.inverse[si][0..plan.m];
        assert(lanes[0] == si);
        plan.slot_fixed[si] = std.mem.allEqual(u16, lanes, @intCast(si));
        const moving_set = schema.slot_is_raw[si] and view.moving_sets[plan.raw_slot_ui[si]];
        if (!plan.slot_fixed[si] or moving_set) {
            view.moving |= @as(u64, 1) << @intCast(schema.slot_var_idx[si]);
        }
    }
}

// Prove closure by value comparison, never by equality of domain fingerprints.
fn destination(ck: *Checker, keys: []const Id, i: usize, p: usize) value.Error!u16 {
    assert(i < keys.len);
    assert(p < ck.direct_sym.small_m);
    const pool = &ck.env.pool;
    if (p == 0 and i > 0 and try pool.value_cmp(keys[i - 1], keys[i]) != .lt) {
        return error.EvalFailed;
    }
    const ds = &ck.direct_sym;
    const target = try ds.permute_fwd(ck, keys[i], &ds.small.forward[p]);
    if (target == keys[i]) return @intCast(i);
    for (keys, 0..) |key, k| {
        if (try pool.value_cmp(key, target) == .eq) return @intCast(k);
    }
    return error.EvalFailed;
}

fn walk(ck: *Checker, schema: *const Schema, plan: *Packed, vi: usize, p: usize) value.Error!void {
    assert(vi < schema.n_vars);
    assert(p < plan.m);
    const Frame = struct { node: u16, src: u16, dst: u16 };
    var stack: [row.max_flat_slots]Frame = undefined;
    const start = schema.var_slot_start[vi];
    stack[0] = .{ .node = schema.var_roots[vi], .src = start, .dst = start };
    var len: usize = 1;
    while (len > 0) {
        len -= 1;
        const f = stack[len];
        const node = schema.nodes[f.node];
        if (node.kind == .leaf or node.kind == .bitset_set) {
            for (0..node.slot_count) |w| {
                plan.view.?.inverse[f.dst + w][p] = @intCast(f.src + w);
                if (node.kind == .bitset_set) {
                    plan.raw_slot_ui[f.dst + w] = @intCast(node.key_start);
                    plan.raw_slot_word[f.dst + w] = @intCast(w);
                }
            }
            continue;
        }
        if (len + node.len > stack.len) return error.EvalFailed;
        for (0..node.len) |i| {
            const src = schema.child_at(f.node, @intCast(i));
            var j: u16 = @intCast(i);
            if (node.kind == .fixed_fcn and node.dom_kind == .perm_keys) {
                const keys = schema.dom_keys[node.key_start..][0..node.len];
                j = try destination(ck, keys, i, p);
                if (j != i and !node.uniform) return error.EvalFailed;
            }
            const dst = schema.child_at(f.node, j);
            stack[len] = .{
                .node = src.child_node,
                .src = f.src + src.rel_slot,
                .dst = f.dst + dst.rel_slot,
            };
            len += 1;
        }
    }
}

const Cursor = struct {
    plan: *const Packed,
    schema: *const Schema,
    local: ?*const sym.WorkerLocalSym,
    source: lazy.Source,
    slots: []const row.LeafId,

    fn leaf(c: *const Cursor, lid: row.LeafId) value.Error!Id {
        return row.WorkerLeafBuf.val_of_opt(c.source.leaves, c.source.worker, lid) orelse
            error.EvalFailed;
    }

    fn set(c: *const Cursor, si: usize, p: usize) u32 {
        const view = c.plan.view.?;
        assert(c.schema.slot_is_raw[si]);
        assert(p < c.plan.m);
        const ui = c.plan.raw_slot_ui[si];
        const wi = c.plan.raw_slot_word[si];
        const n = c.schema.bitset_univs[ui].elems.len;
        const map = view.bits[ui][p * n ..][0..n];
        const start = view.inverse[si][p] - wi;
        var out: u32 = 0;
        for (0..(n + 31) / 32) |w| {
            var bits = c.slots[start + w];
            while (bits != 0) : (bits &= bits - 1) {
                const b = map[32 * w + @ctz(bits)];
                if (b / 32 == wi) out |= @as(u32, 1) << @truncate(b);
            }
        }
        return out;
    }

    fn winner(c: *const Cursor, ck: anytype) value.Error!usize {
        const view = c.plan.view.?;
        var mask = (@as(u32, 1) << @intCast(c.plan.m)) - 1;
        assert(c.schema.view_var_mask != 0);
        // Fixed domains alone cannot prove fixed payloads. Accumulate support from
        // this row's validated leaf descriptors, including worker-local leaves.
        var moving = view.moving;
        for (c.slots, 0..) |lid, si| {
            if (!c.plan.slot_fixed[si] or c.schema.slot_is_raw[si]) continue;
            const orb = Direct.packed_leaf_orb(c.plan, c.local, lid);
            if (orb.src != .const_fp) moving |= @as(u64, 1) << @intCast(c.schema.slot_var_idx[si]);
        }
        // Keep comparing a tied hidden tail. Compound values can still raise.
        while (moving != 0) : (moving &= moving - 1) {
            const vi = @ctz(moving);
            const start = c.schema.var_slot_start[vi];
            for (start..start + c.schema.var_slot_count[vi]) |si| {
                mask = try c.filter(ck, si, mask);
                assert(mask != 0);
                if (@popCount(mask) == 1) return @ctz(mask);
            }
        }
        return @ctz(mask);
    }

    fn filter(c: *const Cursor, ck: anytype, si: usize, initial: u32) value.Error!u32 {
        assert(@popCount(initial) >= 2);
        assert(si < c.slots.len);
        if (c.schema.slot_is_raw[si]) return c.filter_set(si, initial);
        const ds = &ck.direct_sym;
        const pool = c.source.pool;
        if (c.plan.slot_fixed[si]) {
            const lid = c.slots[si];
            const orb = Direct.packed_leaf_orb(c.plan, c.local, lid);
            switch (orb.src) {
                .const_fp => return initial,
                .sym_elem => {
                    for (ds.small.sends[orb.off]) |sends| {
                        if (initial & sends != 0) return initial & sends;
                    }
                    unreachable;
                },
                .lazy => {
                    const v = try c.leaf(lid);
                    const mask = ds.small.record_domain(ds, pool, v, initial);
                    if (@popCount(mask) == 1) return mask;
                    var best: Id = undefined;
                    return ds.small.minimize(ds, ck, v, mask, &best);
                },
                else => unreachable,
            }
        }
        const src = &c.plan.view.?.inverse[si];
        const first = try c.leaf(c.slots[src[@ctz(initial)]]);
        if (pool.tag(first) == .set_enum and ds.block_count == 1) {
            if (try c.server_sets(ds, si, initial)) |keep| return keep;
        }
        var keep: u32 = 0;
        var least: Id = undefined;
        var rest = initial;
        while (rest != 0) : (rest &= rest - 1) {
            const p = @ctz(rest);
            const lid = c.slots[src[p]];
            const v = try c.leaf(lid);
            const orb = Direct.packed_leaf_orb(c.plan, c.local, lid);
            const img = if (orb.src == .const_fp) v else try ds.permute_fwd(
                ck,
                v,
                &ds.small.forward[p],
            );
            const cmp = if (keep == 0) std.math.Order.lt else try pool.value_cmp(img, least);
            if (cmp == .gt) continue;
            if (cmp == .lt) {
                least = img;
                keep = 0;
            }
            keep |= @as(u32, 1) << @intCast(p);
        }
        return keep;
    }

    // A nested SUBSET leaf can be stored as an interned set rather than a raw
    // slot. For a single sorted block its image also fits in one register.
    fn server_sets(c: *const Cursor, ds: *Direct, si: usize, mask: u32) value.Error!?u32 {
        assert(ds.block_count == 1);
        assert(ds.elem_count <= 32);
        const pool = c.source.pool;
        var best: u32 = 0;
        var keep: u32 = 0;
        var rest = mask;
        while (rest != 0) : (rest &= rest - 1) {
            const p = @ctz(rest);
            const id = try c.leaf(c.slots[c.plan.view.?.inverse[si][p]]);
            if (!pool.is_sorted_set(id)) return null;
            var bits: u32 = 0;
            for (pool.kids_slice(id)) |x| {
                const e = pool.get(x);
                if (e.tag != .model_v) return null;
                const idx = ds.lookup_sym(e.a) orelse return null;
                bits |= @as(u32, 1) << @intCast(ds.small_elem_img[idx][p]);
            }
            if (keep != 0 and bits != best) {
                if (@popCount(bits) > @popCount(best)) continue;
                if (@popCount(bits) == @popCount(best) and
                    @bitReverse(bits) < @bitReverse(best)) continue;
                keep = 0;
            }
            best = bits;
            keep |= @as(u32, 1) << @intCast(p);
        }
        return keep;
    }

    fn filter_set(c: *const Cursor, si: usize, mask: u32) u32 {
        assert(c.schema.slot_is_raw[si]);
        assert(mask != 0);
        if (c.plan.raw_slot_word[si] != 0) return mask;
        const ui = c.plan.raw_slot_ui[si];
        const words = (c.schema.bitset_univs[ui].elems.len + 31) / 32;
        var best: [row.max_bitset_words]u32 = undefined;
        var least: u32 = 0;
        var keep: u32 = 0;
        var rest = mask;
        while (rest != 0) : (rest &= rest - 1) {
            const p = @ctz(rest);
            var bits: [row.max_bitset_words]u32 = undefined;
            var count: u32 = 0;
            // At equal cardinality the set containing the first difference wins.
            for (0..words) |w| {
                bits[w] = @bitReverse(c.set(si + w, p));
                count += @popCount(bits[w]);
            }
            if (keep != 0 and count > least) continue;
            const cmp = if (keep == 0 or count < least)
                std.math.Order.gt
            else
                std.mem.order(u32, bits[0..words], best[0..words]);
            if (cmp == .lt) continue;
            if (cmp == .gt) {
                @memcpy(best[0..words], bits[0..words]);
                least = count;
                keep = 0;
            }
            keep |= @as(u32, 1) << @intCast(p);
        }
        return keep;
    }

    fn project(c: *const Cursor, ds: *Direct, p: usize) value.Error!value.Fp128 {
        assert(p < c.plan.m);
        assert(ds.lazy.source == null);
        ds.lazy.source = &c.source;
        defer ds.lazy.source = null;
        var acc: value.Fp128 = .zero;
        var visible = c.schema.view_var_mask;
        while (visible != 0) : (visible &= visible - 1) {
            const vi = @ctz(visible);
            const start = c.schema.var_slot_start[vi];
            for (start..start + c.schema.var_slot_count[vi]) |si| {
                const lid = c.slots[c.plan.view.?.inverse[si][p]];
                const pm: value.Fp128 = if (c.schema.slot_is_raw[si]) blk: {
                    const word = c.set(si, p);
                    break :blk row.raw_word_fp(word);
                } else blk: {
                    const orb = Direct.packed_leaf_orb(c.plan, c.local, lid);
                    break :blk switch (orb.src) {
                        .const_fp => Direct.flat_premix(orb.const_fp),
                        .sym_elem => .{
                            .lo = ds.small_elem_pm_lo[orb.off][p],
                            .hi = ds.small_elem_pm_hi[orb.off][p],
                        },
                        .lazy => term: {
                            const terms = try lazy.premix(ds, si, lid);
                            break :term .{ .lo = terms.lo[p], .hi = terms.hi[p] };
                        },
                        else => unreachable,
                    };
                };
                acc = hash.fp128_add(acc, hash.var_term128(@intCast(si), pm));
            }
        }
        return hash.mix128(acc);
    }
};

pub fn fingerprint(
    ck: anytype,
    schema: *const Schema,
    leaves: *const row.PackedLeafPool,
    plan: *const Packed,
    worker: ?*const row.WorkerLeafBuf,
    local: ?*const sym.WorkerLocalSym,
    slots: []const row.LeafId,
) value.Error!value.Fp128 {
    assert(plan.view != null);
    assert(slots.len == schema.total_slots);
    const pool = &ck.env.pool;
    const c: Cursor = .{
        .plan = plan,
        .schema = schema,
        .local = local,
        .source = .{ .pool = pool, .leaves = leaves, .worker = worker, .gpa = ck.gpa },
        .slots = slots,
    };
    const mark = pool.push_scratch_mark();
    defer {
        pool.rewind_scratch(mark);
        pool.pop_scratch_mark(mark);
    }
    return c.project(&ck.direct_sym, try c.winner(ck));
}
