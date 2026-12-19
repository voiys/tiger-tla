//! Interval and lazy-set constructors plus lazy unranking and sampling.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const StrId = value.StrId;
const ValueId = value.ValueId;
const none = value.none;
const arena_entries_max = value.arena_entries_max;
const tlc_int_max = value.tlc_int_max;
const Error = value.Error;
const Tag = value.Tag;
const Entry = value.Entry;
const Where = value.Where;
const sat_mul = value.sat_mul;
const sat_pow = value.sat_pow;
const binomial = value.binomial;
const is_scratch = ValuePool.is_scratch;
const is_set_tag = ValuePool.is_set_tag;

// ---------------------------------------------------------------- lazy sets

pub fn mk_interval(self: *ValuePool, lo: i64, hi: i64) Error!ValueId {
    assert(self.empty_set != none);
    assert(self.arenas[1].entries.items.len <= arena_entries_max);
    return mk_interval_in(self, .scratch, lo, hi);
}

fn mk_interval_in(self: *ValuePool, where: Where, lo: i64, hi: i64) Error!ValueId {
    assert(self.empty_set != none);
    const hb: u64 = @bitCast(hi);
    const e: Entry = .{
        .tag = .interval,
        .i = lo,
        .a = @truncate(hb),
        .b = @truncate(hb >> 32),
        .deep = false,
        .prep = true,
    };
    const id = try self.alloc(where, e, &.{});
    assert(self.interval_hi(id) == hi);
    return id;
}

pub fn interval_hi(self: *const ValuePool, id: ValueId) i64 {
    assert(id != none);
    const e = self.get(id);
    assert(e.tag == .interval);
    const hb: u64 = @as(u64, e.a) | (@as(u64, e.b) << 32);
    return @bitCast(hb);
}

pub fn known_size(self: *const ValuePool, s: ValueId) i64 {
    assert(s != none);
    const e = self.get(s);
    assert(is_set_tag(e.tag));
    return switch (e.tag) {
        .set_enum => if (e.b == 0) e.n else blk: {
            const c = self.enum_slot(s);
            break :blk if (c == none) -1 else self.get(c).n;
        },
        .interval => blk: {
            const hi = self.interval_hi(s);
            if (hi < e.i) break :blk 0;
            const sz = hi - e.i + 1;
            break :blk if (sz > tlc_int_max) -1 else sz;
        },
        .subset, .fcn_set, .rec_set, .cross, .k_subset, .seq_set => e.i,
        else => blk: {
            const c = self.enum_slot(s);
            break :blk if (c == none) -1 else self.get(c).n;
        },
    };
}

/// Iterative sufficient check that a set value is guaranteed non-empty without enumeration.
pub fn is_definitely_nonempty(self: *const ValuePool, root: ValueId) bool {
    assert(root != none);
    assert(self.consistent());
    var stack: [64]ValueId = undefined;
    var sp: usize = 0;
    stack[sp] = root;
    sp += 1;
    var steps: u32 = 0;
    while (sp > 0 and steps < 256) : (steps += 1) {
        sp -= 1;
        const cur = stack[sp];
        const e = self.get(cur);
        if (!is_set_tag(e.tag)) return false;
        if (self.known_size(cur) > 0) continue;
        switch (e.tag) {
            .inf_nat, .inf_int, .inf_real, .inf_string, .any_set, .seq_set, .subset => {},
            .k_subset => if (e.b != 0) return false,
            .fcn_set => {
                if (self.known_size(e.a) == 0) continue;
                if (sp >= stack.len) return false;
                stack[sp] = e.b;
                sp += 1;
            },
            .cross, .rec_set => {
                const off: u32 = if (e.tag == .rec_set) e.n else 0;
                if (sp + e.n > stack.len) return false;
                var k: u32 = 0;
                while (k < e.n) : (k += 1) {
                    stack[sp] = self.kid(cur, off + k);
                    sp += 1;
                }
            },
            else => return false,
        }
    }
    return sp == 0;
}

pub fn mk_subset(self: *ValuePool, base: ValueId) Error!ValueId {
    const b = self.get(base);
    assert(is_set_tag(b.tag));
    const n = self.known_size(base);
    const size: i64 = if (n < 0)
        -1
    else if (n >= 62)
        std.math.maxInt(i64)
    else
        @as(i64, 1) << @intCast(n);
    const id = try self.alloc(
        .scratch,
        .{ .tag = .subset, .a = base, .fin = b.fin, .i = size },
        &.{},
    );
    assert(self.get(id).a == base);
    return id;
}

pub fn mk_fcn_set(self: *ValuePool, dom: ValueId, rng: ValueId) Error!ValueId {
    const d = self.get(dom);
    const r = self.get(rng);
    assert(is_set_tag(d.tag));
    assert(is_set_tag(r.tag));
    const dn = self.known_size(dom);
    const rn = self.known_size(rng);
    const empty_rng = rn == 0 and (dn > 0 or self.is_definitely_nonempty(dom));
    var size: i64 = -1;
    if (dn == 0) {
        size = 1;
    } else if (empty_rng) {
        size = 0;
    } else if (rn == 1) {
        size = 1;
    } else if (dn >= 0 and rn >= 0) {
        size = sat_pow(rn, dn);
    }
    const e: Entry = .{
        .tag = .fcn_set,
        .a = dom,
        .b = rng,
        .fin = (dn == 0) or empty_rng or (d.fin and r.fin),
        .i = size,
    };
    return self.alloc(.scratch, e, &.{});
}

/// A record set from names sorted by string id and their component values.
/// Non-set components are accepted lazily (matching TLC's `SetOfRcdsValue`) and rejected on
/// enumeration or membership so `IsInjective([a: 1, b: 2])` can inspect the field values.
pub fn mk_rec_set(self: *ValuePool, names: []const StrId, sets: []const ValueId) Error!ValueId {
    assert(names.len == sets.len);
    assert(names.len > 0);
    var fin = true;
    var has_empty = false;
    var all_sets = true;
    var size: i64 = 1;
    for (sets) |s| {
        const es = self.get(s);
        if (!is_set_tag(es.tag)) {
            all_sets = false;
            fin = false;
            size = -1;
            continue;
        }
        const k = self.known_size(s);
        if (k == 0) has_empty = true;
        fin = fin and es.fin;
        size = if (k < 0 or size < 0) -1 else sat_mul(size, k);
    }
    if (all_sets and has_empty) {
        fin = true;
        size = 0;
    }
    truncate_list(&self.kid_buf, 0);
    try self.kid_buf.ensureTotalCapacity(self.gpa, names.len * 2);
    self.kid_buf.appendSliceAssumeCapacity(names);
    self.kid_buf.appendSliceAssumeCapacity(sets);
    const e: Entry = .{ .tag = .rec_set, .n = @intCast(names.len), .fin = fin, .i = size };
    return self.alloc_from_kid_buf(.scratch, e);
}

pub fn mk_cross(self: *ValuePool, sets: []const ValueId) Error!ValueId {
    assert(sets.len > 0);
    assert(!self.aliases_pool(sets));
    var fin = true;
    var has_empty = false;
    var size: i64 = 1;
    for (sets) |s| {
        assert(is_set_tag(self.get(s).tag));
        const k = self.known_size(s);
        if (k == 0) has_empty = true;
        fin = fin and self.get(s).fin;
        size = if (k < 0 or size < 0) -1 else sat_mul(size, k);
    }
    if (has_empty) {
        fin = true;
        size = 0;
    }
    const e: Entry = .{ .tag = .cross, .n = @intCast(sets.len), .fin = fin, .i = size };
    return self.alloc(.scratch, e, sets);
}

pub fn mk_seq_set(self: *ValuePool, base: ValueId) Error!ValueId {
    assert(is_set_tag(self.get(base).tag));
    const empty = self.known_size(base) == 0;
    const e: Entry = .{
        .tag = .seq_set,
        .a = base,
        .fin = empty,
        .i = -1,
    };
    const id = try self.alloc(.scratch, e, &.{});
    assert(self.get(id).fin == empty);
    return id;
}

/// kSubset(k, S). Lazy above TLC's 50-element print cutoff; enumerable while within budget.
pub fn mk_k_subset(self: *ValuePool, k: u32, base: ValueId) Error!ValueId {
    assert(base != none);
    assert(is_set_tag(self.get(base).tag));
    const n = self.known_size(base);
    const size: i64 = if (n < 0) -1 else binomial(n, k);
    const within = size >= 0 and size <= 4_000_000 and sat_mul(size, k) <= 4_000_000;
    const fin = k == 0 or (self.get(base).fin and n >= 0 and (k > n or within));
    const e: Entry = .{ .tag = .k_subset, .a = base, .b = k, .fin = fin, .i = size };
    return self.alloc(.scratch, e, &.{});
}

pub fn mk_binary_set(self: *ValuePool, t: Tag, x: ValueId, y: ValueId) Error!ValueId {
    assert(x != none);
    assert(y != none);
    assert(t == .cup or t == .cap or t == .diff);
    const fx = self.get(x).fin;
    const fy = self.get(y).fin;
    const fin = switch (t) {
        .cup => fx and fy,
        .cap => fx or fy,
        else => fx,
    };
    return self.alloc(.scratch, .{ .tag = t, .a = x, .b = y, .fin = fin, .i = -1 }, &.{});
}

pub fn mk_union_set(self: *ValuePool, sets: []const ValueId) Error!ValueId {
    assert(!self.aliases_pool(sets));
    assert(sets.len <= std.math.maxInt(u32));
    var fin = true;
    for (sets) |s| fin = fin and self.get(s).fin;
    const e: Entry = .{ .tag = .union_set, .n = @intCast(sets.len), .fin = fin, .i = -1 };
    return self.alloc(.scratch, e, sets);
}

/// {x \in base : P} kept lazy because `base` cannot be enumerated; `handle` names the
/// predicate and its context in the evaluator.
pub fn mk_filter_set(self: *ValuePool, base: ValueId, handle: u32) Error!ValueId {
    assert(is_set_tag(self.get(base).tag));
    assert(handle != none);
    const e: Entry = .{
        .tag = .filter_set,
        .a = base,
        .b = handle,
        .fin = false,
        .deep = true,
    };
    if (handle + 1 > self.scratch_lazy_end) self.scratch_lazy_end = handle + 1;
    return self.alloc(.scratch, e, &.{});
}

/// Lazy function with an optional evaluated domain value stored in `e.i`.
pub fn mk_lazy_fcn_dom(
    self: *ValuePool,
    handle: u32,
    dom: ValueId,
    keys: []const ValueId,
    vals: []const ValueId,
) Error!ValueId {
    assert(keys.len == vals.len);
    assert(handle != none);
    truncate_list(&self.kid_buf, 0);
    try self.kid_buf.ensureTotalCapacity(self.gpa, keys.len * 2);
    self.kid_buf.appendSliceAssumeCapacity(keys);
    self.kid_buf.appendSliceAssumeCapacity(vals);
    const e: Entry = .{
        .tag = .lazy_fcn,
        .n = @intCast(keys.len),
        .b = handle,
        .i = @intCast(dom),
        .deep = true,
        .prep = true,
    };
    if (handle + 1 > self.scratch_lazy_end) self.scratch_lazy_end = handle + 1;
    return self.alloc_from_kid_buf(.scratch, e);
}

const UnrankFrame = struct {
    set: ValueId,
    idx: u64,
    rand: bool,
    next: u32 = 0,
    count: u32 = 0,
    vbase: u32,
    ibase: u32,
    dom: ValueId = none,
};

/// The `idx`-th element of enumerable set `s` without materializing huge lazy sets.
pub fn lazy_index_at(self: *ValuePool, s: ValueId, idx: u64) Error!ValueId {
    assert(s != none);
    assert(self.is_set(s));
    return lazy_pick(self, s, idx, null);
}

/// A uniformly random element of enumerable set `s` (even when `|s| >= 2^63`).
pub fn lazy_sample(self: *ValuePool, s: ValueId, rng: *u64) Error!ValueId {
    assert(s != none);
    assert(self.is_set(s));
    return lazy_pick(self, s, 0, rng);
}

fn next_rand(rng: *u64) u64 {
    assert(rng.* != 0);
    var x = rng.*;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng.* = x;
    assert(rng.* != 0);
    return x *% 0x2545_F491_4F6C_DD1D;
}

fn lazy_pick(self: *ValuePool, s0: ValueId, idx0: u64, rng: ?*u64) Error!ValueId {
    assert(s0 != none);
    assert(self.is_set(s0));
    var frames: std.ArrayList(UnrankFrame) = .empty;
    defer frames.deinit(self.gpa);
    var vals: std.ArrayList(ValueId) = .empty;
    defer vals.deinit(self.gpa);
    var sub_idxs: std.ArrayList(u64) = .empty;
    defer sub_idxs.deinit(self.gpa);
    try frames.append(self.gpa, .{
        .set = s0,
        .idx = idx0,
        .rand = rng != null,
        .vbase = 0,
        .ibase = 0,
    });
    var steps: u64 = 0;
    while (frames.items.len > 0) : (steps += 1) {
        assert(steps < 1 << 36);
        try lazy_pick_step(self, &frames, &vals, &sub_idxs, rng);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

fn lazy_pick_step(
    self: *ValuePool,
    frames: *std.ArrayList(UnrankFrame),
    vals: *std.ArrayList(ValueId),
    sub_idxs: *std.ArrayList(u64),
    rng: ?*u64,
) Error!void {
    assert(frames.items.len > 0);
    const f = &frames.items[frames.items.len - 1];
    const e = self.get(f.set);
    assert(is_set_tag(e.tag));
    if (f.rand and f.next == 0 and f.count == 0) {
        const sz = try self.set_size(f.set);
        if (sz <= 0) return self.fail("Attempted to sample from the empty set.", .{});
        if (sz < std.math.maxInt(i64)) {
            f.idx = next_rand(rng.?) % @as(u64, @intCast(sz));
            f.rand = false;
        }
    }
    if (f.count == 0 and f.next == 0) {
        if (try lazy_pick_leaf(self, f, vals)) {
            _ = frames.pop();
            return;
        }
        try lazy_pick_expand(self, f, sub_idxs, rng);
    }
    const cur = frames.items[frames.items.len - 1];
    if (cur.next < cur.count) {
        const k = cur.next;
        frames.items[frames.items.len - 1].next = k + 1;
        const child_set = lazy_child_set(self, cur.set, k);
        const child_idx = sub_idxs.items[cur.ibase + k];
        try frames.append(self.gpa, .{
            .set = child_set,
            .idx = child_idx,
            .rand = cur.rand and (e.tag == .cross or e.tag == .rec_set or e.tag == .fcn_set),
            .vbase = @intCast(vals.items.len),
            .ibase = @intCast(sub_idxs.items.len),
        });
        return;
    }
    const out = try lazy_pick_finish(self, cur, vals.items[cur.vbase..]);
    truncate_list(vals, cur.vbase);
    truncate_list(sub_idxs, cur.ibase);
    _ = frames.pop();
    try vals.append(self.gpa, out);
}

fn lazy_pick_leaf(
    self: *ValuePool,
    f: *UnrankFrame,
    vals: *std.ArrayList(ValueId),
) Error!bool {
    assert(f.set != none);
    const e = self.get(f.set);
    assert(is_set_tag(e.tag));
    switch (e.tag) {
        .interval => {
            try vals.append(self.gpa, try self.mk_int(e.i + @as(i64, @intCast(f.idx))));
            return true;
        },
        .cross, .rec_set, .fcn_set, .subset, .k_subset => return false,
        else => {
            const c = try self.elems(f.set);
            try vals.append(self.gpa, self.elem_at(c, @intCast(f.idx)));
            return true;
        },
    }
}

fn lazy_child_set(self: *const ValuePool, s: ValueId, k: u32) ValueId {
    const e = self.get(s);
    assert(is_set_tag(e.tag));
    assert(s != none);
    return switch (e.tag) {
        .cross => self.kid(s, k),
        .rec_set => self.kid(s, e.n + k),
        .fcn_set => e.b,
        .subset, .k_subset => e.a,
        else => unreachable,
    };
}

fn lazy_pick_expand(
    self: *ValuePool,
    f: *UnrankFrame,
    sub_idxs: *std.ArrayList(u64),
    rng: ?*u64,
) Error!void {
    const e = self.get(f.set);
    assert(f.ibase == sub_idxs.items.len);
    assert(is_set_tag(e.tag));
    switch (e.tag) {
        .cross, .rec_set => {
            const off: u32 = if (e.tag == .rec_set) e.n else 0;
            try sub_idxs.resize(self.gpa, f.ibase + e.n);
            var rem = f.idx;
            var k: u32 = e.n;
            while (k > 0) {
                k -= 1;
                if (f.rand) {
                    sub_idxs.items[f.ibase + k] = 0;
                } else {
                    const sz: u64 = @intCast(try self.set_size(self.kid(f.set, off + k)));
                    sub_idxs.items[f.ibase + k] = rem % sz;
                    rem /= sz;
                }
            }
            f.count = e.n;
        },
        .fcn_set => {
            const dom = try self.elems(e.a);
            const n = self.elem_count(dom);
            f.dom = dom;
            try sub_idxs.resize(self.gpa, f.ibase + n);
            const rsz: u64 = if (f.rand) 1 else @intCast(try self.set_size(e.b));
            var rem = f.idx;
            var k: u32 = n;
            while (k > 0) {
                k -= 1;
                if (f.rand) {
                    sub_idxs.items[f.ibase + k] = 0;
                } else {
                    sub_idxs.items[f.ibase + k] = rem % rsz;
                    rem /= rsz;
                }
            }
            f.count = n;
        },
        .subset => try expand_subset_pick(self, f, e.a, sub_idxs, rng),
        .k_subset => try expand_k_subset_pick(self, f, e.a, e.b, sub_idxs, rng),
        else => unreachable,
    }
}

fn expand_subset_pick(
    self: *ValuePool,
    f: *UnrankFrame,
    base: ValueId,
    sub_idxs: *std.ArrayList(u64),
    rng: ?*u64,
) Error!void {
    const n_i = try self.set_size(base);
    assert(n_i >= 0);
    assert(f.ibase == sub_idxs.items.len);
    const n: u64 = @intCast(n_i);
    var j: u64 = 0;
    while (j < n) : (j += 1) {
        const bit: u6 = @intCast(j);
        const take = if (f.rand) (next_rand(rng.?) & 1) == 1 else ((f.idx >> bit) & 1) == 1;
        if (take) try sub_idxs.append(self.gpa, j);
    }
    f.rand = false;
    f.count = @intCast(sub_idxs.items.len - f.ibase);
}

fn expand_k_subset_pick(
    self: *ValuePool,
    f: *UnrankFrame,
    base: ValueId,
    k_want: u32,
    sub_idxs: *std.ArrayList(u64),
    rng: ?*u64,
) Error!void {
    const n_i = try self.set_size(base);
    assert(n_i >= k_want);
    assert(f.ibase == sub_idxs.items.len);
    if (f.rand) {
        var picked: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer picked.deinit(self.gpa);
        const n: u64 = @intCast(n_i);
        var j: u64 = n - k_want;
        while (j < n) : (j += 1) {
            const t = next_rand(rng.?) % (j + 1);
            const chosen = if (picked.contains(t)) j else t;
            try picked.put(self.gpa, chosen, {});
            try sub_idxs.append(self.gpa, chosen);
        }
        f.rand = false;
        f.count = k_want;
        return;
    }
    var rem = f.idx;
    var pos: i64 = 0;
    var left: u32 = k_want;
    while (left > 0) : (pos += 1) {
        const c: u64 = @intCast(binomial(n_i - pos - 1, left - 1));
        if (rem < c) {
            try sub_idxs.append(self.gpa, @intCast(pos));
            left -= 1;
        } else rem -= c;
    }
    f.count = k_want;
}

fn lazy_pick_finish(
    self: *ValuePool,
    f: UnrankFrame,
    kids: []const ValueId,
) Error!ValueId {
    const e = self.get(f.set);
    assert(kids.len == f.count);
    assert(is_set_tag(e.tag));
    switch (e.tag) {
        .cross => return self.mk_tuple(kids),
        .rec_set => {
            var names: std.ArrayList(StrId) = .empty;
            defer names.deinit(self.gpa);
            var k: u32 = 0;
            while (k < e.n) : (k += 1) try names.append(self.gpa, self.kid(f.set, k));
            return self.mk_record_sorted(.scratch, names.items, kids);
        },
        .fcn_set => {
            var dom: std.ArrayList(ValueId) = .empty;
            defer dom.deinit(self.gpa);
            var k: u32 = 0;
            while (k < f.count) : (k += 1) try dom.append(self.gpa, self.elem_at(f.dom, k));
            return self.mk_fcn_sorted(.scratch, dom.items, kids);
        },
        .subset, .k_subset => return self.mk_set(kids),
        else => unreachable,
    }
}

// ---------------------------------------------------------------- materialization

pub fn where_of(self: *const ValuePool, id: ValueId) Where {
    comptime assert(@backingInt(Where.scratch) == 1);
    assert(id != none);
    if (self.shared_perm != null) return .scratch;
    return if (is_scratch(id)) .scratch else .perm;
}

pub fn enum_limit(self: *const ValuePool, default_max: u64) u64 {
    assert(default_max > 0);
    assert(self.empty_set != none);
    return if (self.enum_cap != 0) @min(default_max, self.enum_cap) else default_max;
}
