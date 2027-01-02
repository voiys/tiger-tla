//! Compile the lexicographic value walk to destination slots. Closed sorted domains
//! compare equal before their ranges, so the first unequal leaf decides the whole row.
//! Only after selection may the projection erase hidden coordinates or reorder leaves.
const std = @import("std");
const assert = std.debug.assert;
const row = @import("packed_row.zig");
const value = @import("value.zig");
const sym = @import("general_bfs_sym_util.zig");
const lazy = @import("general_bfs_psym_lazy.zig");
const vbits = @import("general_bfs_psym_view_bits.zig");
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

pub const last_word_mask = vbits.last_word_mask;
pub const scatter_bitset = vbits.scatter_bitset;

fn prepare(ck: *Checker, schema: *const Schema, plan: *Packed) value.Error!void {
    const view = plan.view.?;
    assert(plan.m >= 2);
    assert(view.last_visible < schema.n_vars);
    const pool = &ck.env.pool;
    const mark = pool.push_scratch_mark();
    defer {
        pool.rewind_scratch(mark);
        pool.pop_scratch_mark(mark);
    }
    for (schema.bitset_univs, 0..) |u, ui| {
        view.bits[ui] = try ck.gpa.alloc(u16, u.elems.len * plan.m);
        for (0..plan.m) |p| {
            for (u.elems, 0..) |_, i| {
                const dst = try destination(ck, u.elems, i, p);
                if (p == 0) assert(dst == i);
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
    assert(p > 0);
    var lo: usize = 0;
    var hi: usize = keys.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        switch (try pool.value_cmp(keys[mid], target)) {
            .eq => return @intCast(mid),
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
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

    fn map_word1(c: *const Cursor, si: usize, p: usize) u32 {
        const view = c.plan.view.?;
        assert(c.schema.slot_is_raw[si]);
        assert(c.plan.raw_slot_word[si] == 0);
        assert(p < c.plan.m);
        const ui = c.plan.raw_slot_ui[si];
        const n = c.schema.bitset_univs[ui].elems.len;
        const lmask = vbits.last_word_mask(n);
        const src = c.slots[view.inverse[si][p]] & lmask;
        if (!view.moving_sets[ui] or p == 0 or src == 0 or src == lmask) return src;
        return vbits.map_word1(view.bits[ui][p * n ..][0..n], src);
    }

    fn scatter_set(c: *const Cursor, si: usize, p: usize, out: []u32) void {
        const view = c.plan.view.?;
        assert(c.schema.slot_is_raw[si]);
        assert(c.plan.raw_slot_word[si] == 0);
        assert(p < c.plan.m);
        const ui = c.plan.raw_slot_ui[si];
        const n = c.schema.bitset_univs[ui].elems.len;
        const lmask = vbits.last_word_mask(n);
        const src_base: usize = view.inverse[si][p];
        assert(out.len == vbits.word_count(n));
        assert(src_base + out.len <= c.slots.len);
        const src = c.slots[src_base..][0..out.len];
        if (!view.moving_sets[ui] or p == 0) {
            @memcpy(out, src);
            out[out.len - 1] &= lmask;
            return;
        }
        vbits.scatter_bitset(view.bits[ui][p * n ..][0..n], src, lmask, out);
    }

    fn filter_var(c: *const Cursor, ck: anytype, vi: u16, initial: u32) value.Error!u32 {
        assert(vi < c.schema.n_vars);
        assert(@popCount(initial) >= 2);
        var mask = initial;
        const start = c.schema.var_slot_start[vi];
        const end = start + c.schema.var_slot_count[vi];
        var si: usize = start;
        while (si < end) {
            if (c.schema.slot_is_raw[si]) {
                const ui = c.plan.raw_slot_ui[si];
                const words = vbits.word_count(c.schema.bitset_univs[ui].elems.len);
                assert(c.plan.raw_slot_word[si] == 0);
                assert(si + words <= end);
                mask = c.filter_set(si, mask);
                si += words;
            } else {
                mask = try c.filter(ck, si, mask);
                si += 1;
            }
            assert(mask != 0);
            if (@popCount(mask) == 1) return mask;
        }
        return mask;
    }

    fn var_is_moving(c: *const Cursor, vi: u16) bool {
        assert(vi < c.schema.n_vars);
        assert(c.plan.view != null);
        if ((c.plan.view.?.moving & (@as(u64, 1) << @intCast(vi))) != 0) return true;
        const st = c.schema.var_slot_start[vi];
        const cnt = c.schema.var_slot_count[vi];
        for (st..st + cnt) |si| {
            if (!c.plan.slot_fixed[si] or c.schema.slot_is_raw[si]) continue;
            const orb = Direct.packed_leaf_orb(c.plan, c.local, c.slots[si]);
            if (orb.src != .const_fp) return true;
        }
        return false;
    }

    fn var_all_base_leaves(c: *const Cursor, vi: u16) bool {
        assert(vi < c.schema.n_vars);
        assert(c.slots.len == c.schema.total_slots);
        const st = c.schema.var_slot_start[vi];
        const cnt = c.schema.var_slot_count[vi];
        for (st..st + cnt) |si| {
            if (!c.schema.slot_is_raw[si] and !row.is_base_leaf(c.slots[si])) return false;
        }
        return true;
    }

    fn winner(c: *const Cursor, ck: anytype) value.Error!usize {
        var mask = (@as(u32, 1) << @intCast(c.plan.m)) - 1;
        assert(c.schema.view_var_mask != 0);
        assert(c.plan.view != null);
        var vi: u16 = 0;
        while (vi < c.schema.n_vars) : (vi += 1) {
            if (!c.var_is_moving(vi)) continue;
            mask = try c.filter_var(ck, vi, mask);
            if (@popCount(mask) == 1) return @ctz(mask);
        }
        return @ctz(mask);
    }

    fn match_prefix_cache(
        c: *const Cursor,
        cache: *const Direct.ViewPrefixCache,
        sid: u32,
        level_epoch: u64,
    ) struct { same_hdr: bool, matched: u16 } {
        assert(c.plan.view != null);
        assert(c.slots.len == c.schema.total_slots);
        const worker_ptr: usize = if (c.source.worker) |w| @intFromPtr(w) else 0;
        const same_hdr = cache.valid_vars > 0 and cache.sid == sid and
            cache.level_epoch == level_epoch and
            cache.schema_ptr == @intFromPtr(c.schema) and
            cache.plan_ptr == @intFromPtr(c.plan) and
            cache.leaves_ptr == @intFromPtr(c.source.leaves) and
            cache.worker_ptr == worker_ptr and
            cache.slots_len == c.slots.len;
        if (!same_hdr) return .{ .same_hdr = false, .matched = 0 };
        var matched: u16 = 0;
        var vi: u16 = 0;
        while (vi < cache.valid_vars) : (vi += 1) {
            const st = c.schema.var_slot_start[vi];
            const cnt = c.schema.var_slot_count[vi];
            if (!std.mem.eql(
                row.LeafId,
                c.slots[st..][0..cnt],
                cache.trace_slots[st..][0..cnt],
            )) break;
            matched = vi + 1;
        }
        return .{ .same_hdr = true, .matched = matched };
    }

    fn commit_prefix_cache(
        c: *const Cursor,
        cache: *Direct.ViewPrefixCache,
        sid: u32,
        level_epoch: u64,
        same_hdr: bool,
        matched: u16,
        eval_end: u16,
        new_masks: *const [row.max_vars]u32,
    ) void {
        assert(matched <= eval_end);
        assert(eval_end <= c.schema.n_vars);
        var commit_vars: u16 = matched;
        var cv: u16 = matched;
        while (cv < eval_end) : (cv += 1) {
            if (!c.var_all_base_leaves(cv)) break;
            commit_vars = cv + 1;
        }
        if (same_hdr and commit_vars <= matched) return;
        if (commit_vars == 0) {
            cache.valid_vars = 0;
            return;
        }
        const from_v: u16 = if (same_hdr) matched else 0;
        const slot_lo = c.schema.var_slot_start[from_v];
        const last_v = commit_vars - 1;
        const slot_hi = c.schema.var_slot_start[last_v] + c.schema.var_slot_count[last_v];
        assert(slot_lo <= slot_hi);
        assert(slot_hi <= c.slots.len);
        @memcpy(cache.trace_slots[slot_lo..slot_hi], c.slots[slot_lo..slot_hi]);
        @memcpy(cache.mask_after[from_v..commit_vars], new_masks[from_v..commit_vars]);
        cache.sid = sid;
        cache.level_epoch = level_epoch;
        cache.schema_ptr = @intFromPtr(c.schema);
        cache.plan_ptr = @intFromPtr(c.plan);
        cache.leaves_ptr = @intFromPtr(c.source.leaves);
        cache.worker_ptr = if (c.source.worker) |w| @intFromPtr(w) else 0;
        cache.slots_len = @intCast(c.slots.len);
        cache.valid_vars = commit_vars;
    }

    fn winner_cached(c: *const Cursor, ck: anytype, sid: u32) value.Error!usize {
        assert(c.schema.view_var_mask != 0);
        assert(c.plan.view != null);
        const cache = &ck.direct_sym.view_prefix_cache;
        const level_epoch = ck.direct_sym.orbit_level_epoch;
        const mres = c.match_prefix_cache(cache, sid, level_epoch);
        var mask: u32 = if (mres.matched > 0)
            cache.mask_after[mres.matched - 1]
        else
            (@as(u32, 1) << @intCast(c.plan.m)) - 1;
        if (mres.matched > 0) {
            cache.hits += 1;
            if (@popCount(mask) == 1) return @ctz(mask);
        } else {
            cache.misses += 1;
        }
        var new_masks: [row.max_vars]u32 = undefined;
        var eval_end: u16 = mres.matched;
        var vi: u16 = mres.matched;
        while (vi < c.schema.n_vars) : (vi += 1) {
            if (c.var_is_moving(vi)) {
                mask = try c.filter_var(ck, vi, mask);
            }
            new_masks[vi] = mask;
            eval_end = vi + 1;
            if (@popCount(mask) == 1) break;
        }
        c.commit_prefix_cache(
            cache,
            sid,
            level_epoch,
            mres.same_hdr,
            mres.matched,
            eval_end,
            &new_masks,
        );
        return @ctz(mask);
    }

    fn filter(c: *const Cursor, ck: anytype, si: usize, initial: u32) value.Error!u32 {
        assert(@popCount(initial) >= 2);
        assert(si < c.slots.len);
        assert(!c.schema.slot_is_raw[si]);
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
        if (c.plan.slot_fixed[si] and !c.plan.view.?.moving_sets[ui]) return mask;
        if (c.schema.bitset_univs[ui].elems.len <= 32) return c.filter_set_word1(si, mask);
        return c.filter_set_multi(si, mask);
    }

    fn filter_set_word1(c: *const Cursor, si: usize, mask: u32) u32 {
        const view = c.plan.view.?;
        const ui = c.plan.raw_slot_ui[si];
        const n = c.schema.bitset_univs[ui].elems.len;
        assert(n >= 1);
        assert(n <= 32);
        const lmask = vbits.last_word_mask(n);
        const fixed = c.plan.slot_fixed[si];
        if (fixed) {
            const src0 = c.slots[si] & lmask;
            if (src0 == 0 or src0 == lmask) return mask;
        }
        var best: u32 = 0;
        var least: u32 = 0;
        var keep: u32 = 0;
        var rest = mask;
        while (rest != 0) : (rest &= rest - 1) {
            const p = @ctz(rest);
            const src = c.slots[view.inverse[si][p]] & lmask;
            const count: u32 = @popCount(src);
            if (!fixed and keep != 0 and count > least) continue;
            const img = if (!view.moving_sets[ui] or p == 0 or src == 0 or src == lmask)
                src
            else
                vbits.map_word1(view.bits[ui][p * n ..][0..n], src);
            const rev = @bitReverse(img);
            if (keep != 0 and count == least) {
                if (rev < best) continue;
                if (rev > best) {
                    best = rev;
                    keep = 0;
                }
            } else {
                best = rev;
                least = count;
                keep = 0;
            }
            keep |= @as(u32, 1) << @intCast(p);
        }
        return keep;
    }

    fn filter_set_multi(c: *const Cursor, si: usize, mask: u32) u32 {
        const view = c.plan.view.?;
        const ui = c.plan.raw_slot_ui[si];
        const n = c.schema.bitset_univs[ui].elems.len;
        const words = vbits.word_count(n);
        assert(words >= 2);
        assert(words <= row.max_bitset_words);
        const lmask = vbits.last_word_mask(n);
        const fixed = c.plan.slot_fixed[si];
        const fixed_count: u32 = if (fixed)
            vbits.count_words(c.slots[si..][0..words], lmask)
        else
            0;
        if (fixed and (fixed_count == 0 or fixed_count == n)) return mask;
        var best: [row.max_bitset_words]u32 = undefined;
        var bits: [row.max_bitset_words]u32 = undefined;
        var least: u32 = 0;
        var keep: u32 = 0;
        var rest = mask;
        while (rest != 0) : (rest &= rest - 1) {
            const p = @ctz(rest);
            const src_base: usize = view.inverse[si][p];
            const count: u32 = if (fixed)
                fixed_count
            else
                vbits.count_words(c.slots[src_base..][0..words], lmask);
            if (!fixed and keep != 0 and count > least) continue;
            if (count == 0) {
                @memset(bits[0..words], 0);
            } else if (count == n) {
                @memset(bits[0 .. words - 1], ~@as(u32, 0));
                bits[words - 1] = lmask;
            } else {
                c.scatter_set(si, p, bits[0..words]);
            }
            if (keep != 0 and count == least) {
                switch (vbits.cmp_eq_card(bits[0..words], best[0..words])) {
                    .gt => continue,
                    .lt => {
                        @memcpy(best[0..words], bits[0..words]);
                        keep = 0;
                    },
                    .eq => {},
                }
            } else {
                @memcpy(best[0..words], bits[0..words]);
                least = count;
                keep = 0;
            }
            keep |= @as(u32, 1) << @intCast(p);
        }
        return keep;
    }

    fn project_raw(
        c: *const Cursor,
        si: usize,
        words: usize,
        p: usize,
        acc: value.Fp128,
    ) value.Fp128 {
        assert(c.schema.slot_is_raw[si]);
        assert(c.plan.raw_slot_word[si] == 0);
        if (words == 1) {
            const pm = row.raw_word_fp(c.map_word1(si, p));
            return hash.fp128_add(acc, hash.var_term128(@intCast(si), pm));
        }
        var img: [row.max_bitset_words]u32 = undefined;
        c.scatter_set(si, p, img[0..words]);
        var out = acc;
        for (0..words) |w| {
            const pm = row.raw_word_fp(img[w]);
            out = hash.fp128_add(out, hash.var_term128(@intCast(si + w), pm));
        }
        return out;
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
            const end = start + c.schema.var_slot_count[vi];
            var si: usize = start;
            while (si < end) {
                if (c.schema.slot_is_raw[si]) {
                    const ui = c.plan.raw_slot_ui[si];
                    const words = vbits.word_count(c.schema.bitset_univs[ui].elems.len);
                    assert(si + words <= end);
                    acc = c.project_raw(si, words, p, acc);
                    si += words;
                    continue;
                }
                const lid = c.slots[c.plan.view.?.inverse[si][p]];
                const orb = Direct.packed_leaf_orb(c.plan, c.local, lid);
                const pm: value.Fp128 = switch (orb.src) {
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
                acc = hash.fp128_add(acc, hash.var_term128(@intCast(si), pm));
                si += 1;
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

pub fn fingerprint_delta(
    ck: anytype,
    schema: *const Schema,
    leaves: *const row.PackedLeafPool,
    plan: *const Packed,
    worker: ?*const row.WorkerLeafBuf,
    local: ?*const sym.WorkerLocalSym,
    sid: u32,
    s_slots: []const row.LeafId,
    t_slots: []const row.LeafId,
) value.Error!sym.PackedOrbitDelta {
    assert(plan.view != null);
    assert(s_slots.len == schema.total_slots);
    assert(t_slots.len == s_slots.len);
    var cm: u64 = 0;
    var dirty = row.slot_mask_empty;
    for (s_slots, t_slots, 0..) |s, t, i| {
        if (s == t) continue;
        cm |= @as(u64, 1) << @intCast(schema.slot_var_idx[i]);
        row.slot_mask_set(&dirty, i);
    }
    const pool = &ck.env.pool;
    const c: Cursor = .{
        .plan = plan,
        .schema = schema,
        .local = local,
        .source = .{ .pool = pool, .leaves = leaves, .worker = worker, .gpa = ck.gpa },
        .slots = t_slots,
    };
    const mark = pool.push_scratch_mark();
    defer {
        pool.rewind_scratch(mark);
        pool.pop_scratch_mark(mark);
    }
    const fp = try c.project(&ck.direct_sym, try c.winner_cached(ck, sid));
    return .{ .fp = fp, .changed_mask = cm, .dirty_mask = dirty };
}
