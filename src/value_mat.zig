//! Lazy-set materialization (SUBSET, products, function sets) and sort/dedup.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const ValueId = value.ValueId;
const none = value.none;
const subset_enum_max = value.subset_enum_max;
const fcn_set_enum_max = value.fcn_set_enum_max;
const product_enum_max = value.product_enum_max;
const interval_enum_max = value.interval_enum_max;
const Error = value.Error;
const Tag = value.Tag;
const Where = value.Where;
const sat_pow = value.sat_pow;
const is_set_tag = ValuePool.is_set_tag;

/// Most nested SUBSET / k-subset levels `enum_chain` builds in one go.
const enum_chain_max: u32 = 32;

pub fn materialize(self: *ValuePool, x: ValueId) Error!ValueId {
    const e = self.get(x);
    assert(e.fin);
    assert(is_set_tag(e.tag));
    return switch (e.tag) {
        .set_enum => mat_set_enum(self, x),
        .interval => mat_interval(self, x),
        .subset, .k_subset => self.enum_chain(x),
        .fcn_set => mat_fcn_set(self, x),
        .rec_set, .cross => mat_product(self, x),
        .seq_set => self.not_enumerable(x),
        .cup, .union_set => mat_union(self, x),
        .cap, .diff => mat_filter_binary(self, x),
        else => self.not_enumerable(x),
    };
}

fn mat_set_enum(self: *ValuePool, x: ValueId) Error!ValueId {
    const e = self.get(x);
    assert(e.tag == .set_enum);
    assert(e.b != 0);
    const where = self.where_of(x);
    if (e.n == 2) {
        const a = self.kid(x, 0);
        const b = self.kid(x, 1);
        if (a == b) return self.mk_set_sorted(where, &.{a});
        return switch (try self.core_cmp(a, b)) {
            .eq => self.mk_set_sorted(where, &.{a}),
            .lt => self.mk_set_sorted(where, &.{ a, b }),
            .gt => self.mk_set_sorted(where, &.{ b, a }),
        };
    }
    if (e.n <= 32) {
        var buf: [32]ValueId = undefined;
        @memcpy(buf[0..e.n], self.kids_slice(x)[0..e.n]);
        const w = try self.sort_dedup_slice(buf[0..e.n]);
        assert(w <= e.n);
        return self.mk_set_sorted(where, buf[0..w]);
    }
    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(self.gpa);
    try list.ensureTotalCapacity(self.gpa, e.n);
    list.appendSliceAssumeCapacity(self.kids_slice(x)[0..e.n]);
    try self.sort_dedup(&list);
    assert(list.items.len <= e.n);
    return self.mk_set_sorted(where, list.items);
}

fn mat_interval(self: *ValuePool, x: ValueId) Error!ValueId {
    assert(x != none);
    assert(self.get(x).tag == .interval);
    const lo = self.get(x).i;
    const hi = self.interval_hi(x);
    const cap = self.enum_limit(interval_enum_max);
    if (hi >= lo and @as(u64, @intCast(hi - lo)) >= cap) {
        return self.fail(
            "Attempted to enumerate the interval {d}..{d}; this is too large.",
            .{ lo, hi },
        );
    }
    const where = self.where_of(x);
    truncate_list(&self.mat_out, 0);
    errdefer truncate_list(&self.mat_out, 0);
    var v = lo;
    while (v <= hi) : (v += 1) try self.mat_out.append(
        self.gpa,
        try self.mk_int_in(where, v),
    );
    return set_from_mat_out(self, where);
}

fn set_from_mat_out(self: *ValuePool, where: Where) Error!ValueId {
    assert(self.empty_set != none);
    assert(self.mat_out.items.len <= std.math.maxInt(u32));
    assert(!self.aliases_pool(self.mat_out.items));
    defer truncate_list(&self.mat_out, 0);
    return self.mk_set_sorted(where, self.mat_out.items);
}

/// The enumeration of a SUBSET or k-subset set `s`. `finish_task` leaves large ones (and
/// those over them) unmaterialized, so this walks down to the first base with a cached
/// enumeration (at most `enum_chain_max` levels), then builds each level from the one below.
/// It never re-enters `ensure`, `elems` or `materialize`.
pub fn enum_chain(self: *ValuePool, s: ValueId) Error!ValueId {
    assert(s != none);
    assert(is_set_tag(self.get(s).tag));
    var chain: [enum_chain_max]ValueId = undefined;
    var len: u32 = 0;
    var cur = s;
    var c: ValueId = none;
    while (true) {
        const e = self.get(cur);
        if (!is_set_tag(e.tag)) return enum_chain_base(self, cur);
        c = self.cached_enum(cur);
        if (c != none) break;
        if (e.tag != .subset and e.tag != .k_subset) return enum_chain_base(self, cur);
        if (len == enum_chain_max) return self.fail(
            "Attempted to enumerate SUBSET or k-subsets nested over {d} deep.",
            .{enum_chain_max},
        );
        chain[len] = cur;
        len += 1;
        if (e.tag == .k_subset and e.b == 0) break;
        cur = e.a;
    }
    while (len > 0) {
        len -= 1;
        const x = chain[len];
        c = if (self.get(x).tag == .subset)
            try mat_subset(self, x, c)
        else
            try mat_k_subset(self, x, c);
    }
    assert(self.get(c).tag == .set_enum);
    return c;
}

/// Why `b` under a SUBSET / k-subset chain has no enumeration: TLC's error for a non-set
/// or non-enumerable base, a demand when it is not deep yet, else an internal error.
fn enum_chain_base(self: *ValuePool, b: ValueId) Error {
    assert(b != none);
    assert(self.empty_set != none);
    const e = self.get(b);
    if (!is_set_tag(e.tag)) {
        return self.fail_value("Attempted to enumerate the non-set value\n", b, "");
    }
    if (!self.enumerable(b)) return self.not_enumerable(b);
    if (!self.task_done(.deep, b)) return self.need_deep(b);
    return self.fail("Internal error: a lazy set was used before it was enumerated.", .{});
}

/// SUBSET B in TLC's normalized order: by size, then lexicographically (`b` enumerates B).
fn mat_subset(self: *ValuePool, x: ValueId, b: ValueId) Error!ValueId {
    assert(self.get(x).tag == .subset);
    assert(b != none);
    const n = self.get(b).n;
    const sub_cap = self.enum_limit(std.math.maxInt(u64));
    if (n > subset_enum_max or (@as(u64, 1) << @intCast(n)) > sub_cap) {
        return self.fail(
            "Attempted to enumerate SUBSET of a set with {d} elements; this is too large.",
            .{n},
        );
    }
    const where = self.where_of(x);
    truncate_list(&self.mat_out, 0);
    errdefer truncate_list(&self.mat_out, 0);
    var k: u32 = 0;
    while (k <= n) : (k += 1) try mat_combinations(self, where, b, n, k);
    assert(self.mat_out.items.len == @as(usize, 1) << @intCast(n));
    return set_from_mat_out(self, where);
}

/// The k-subsets of B (`b` enumerates B; unused, and maybe `none`, when k = 0).
fn mat_k_subset(self: *ValuePool, x: ValueId, b: ValueId) Error!ValueId {
    assert(x != none);
    const e = self.get(x);
    assert(e.tag == .k_subset);
    const where = self.where_of(x);
    if (e.b == 0) return self.mk_set_sorted(where, &.{self.empty_set});
    assert(b != none);
    assert(self.get(b).tag == .set_enum);
    const n = self.get(b).n;
    if (e.b > n) return self.empty_set;
    truncate_list(&self.mat_out, 0);
    errdefer truncate_list(&self.mat_out, 0);
    try mat_combinations(self, where, b, n, e.b);
    return set_from_mat_out(self, where);
}

/// Direct lexicographic k-subset enumeration without materializing `SUBSET s`.
pub fn mk_k_subset_enum(self: *ValuePool, s: ValueId, k: u32) Error!ValueId {
    assert(s != none);
    const c = try self.elems(s);
    const n = self.get(c).n;
    assert(k <= n);
    truncate_list(&self.mat_out, 0);
    errdefer truncate_list(&self.mat_out, 0);
    try mat_combinations(self, .scratch, c, n, k);
    return set_from_mat_out(self, .scratch);
}

fn mat_combinations(self: *ValuePool, where: Where, b: ValueId, n: u32, k: u32) Error!void {
    assert(k <= n);
    assert(b != none);
    try self.gen_idx.resize(self.gpa, k);
    try self.gen_kids.ensureTotalCapacity(self.gpa, k);
    var j: u32 = 0;
    while (j < k) : (j += 1) self.gen_idx.items[j] = j;
    var guard: u64 = 0;
    while (true) : (guard += 1) {
        assert(guard <= 4_000_000);
        truncate_list(&self.gen_kids, 0);
        for (self.gen_idx.items) |ix| self.gen_kids.appendAssumeCapacity(self.kid(b, ix));
        try self.mat_out.append(self.gpa, try set_from_gen_kids(self, where));
        var i: u32 = k;
        while (i > 0) {
            i -= 1;
            if (self.gen_idx.items[i] < n - k + i) break;
        } else return;
        if (self.gen_idx.items[i] >= n - k + i) return;
        self.gen_idx.items[i] += 1;
        var m = i + 1;
        while (m < k) : (m += 1) self.gen_idx.items[m] = self.gen_idx.items[m - 1] + 1;
    }
}

fn set_from_gen_kids(self: *ValuePool, where: Where) Error!ValueId {
    assert(self.empty_set != none);
    assert(self.gen_kids.items.len <= std.math.maxInt(u32));
    assert(!self.aliases_pool(self.gen_kids.items));
    defer truncate_list(&self.gen_kids, 0);
    if (self.gen_kids.items.len == 0) return self.empty_set;
    return self.mk_set_sorted(where, self.gen_kids.items);
}

/// [D -> R] by an odometer over the range (last domain point fastest): normalized order.
fn mat_fcn_set(self: *ValuePool, x: ValueId) Error!ValueId {
    const e = self.get(x);
    const where = self.where_of(x);
    if (e.i == 0) return self.empty_set;
    if (self.known_size(e.a) == 0) return self.mk_set_sorted(where, &.{self.empty_tuple});
    const d = self.cached_enum(e.a);
    const r = self.cached_enum(e.b);
    assert(d != none);
    assert(r != none);
    const n = self.get(d).n;
    const m = self.get(r).n;
    if (m == 0) {
        if (n == 0) return self.mk_set_sorted(where, &.{self.empty_tuple});
        return self.empty_set;
    }
    const total = sat_pow(m, n);
    if (total < 0 or @as(u64, @intCast(total)) > self.enum_limit(fcn_set_enum_max)) {
        return self.fail(
            "Attempted to enumerate a set of functions with {d}^{d} elements; thi" ++
                "s is too large.",
            .{ m, n },
        );
    }
    var dom: std.ArrayList(u32) = .empty;
    defer dom.deinit(self.gpa);
    var k: u32 = 0;
    while (k < n) : (k += 1) try dom.append(self.gpa, self.kid(d, k));
    truncate_list(&self.mat_out, 0);
    errdefer truncate_list(&self.mat_out, 0);
    try self.gen_idx.resize(self.gpa, n);
    @memset(self.gen_idx.items, 0);
    var vals: std.ArrayList(u32) = .empty;
    defer vals.deinit(self.gpa);
    while (true) {
        truncate_list(&vals, 0);
        for (self.gen_idx.items) |ix| try vals.append(self.gpa, self.kid(r, ix));
        try self.mat_out.append(self.gpa, try self.mk_fcn_sorted(where, dom.items, vals.items));
        if (!odometer_step(self.gen_idx.items, m)) break;
    }
    return set_from_mat_out(self, where);
}

pub fn odometer_step(idx: []u32, m: u32) bool {
    assert(idx.len <= std.math.maxInt(u32));
    assert(m > 0);
    var k: usize = idx.len;
    while (k > 0) {
        k -= 1;
        idx[k] += 1;
        if (idx[k] < m) return true;
        idx[k] = 0;
    }
    return false;
}

pub fn odometer_step_sizes(idx: []u32, sizes: []const u32) bool {
    assert(idx.len <= std.math.maxInt(u32));
    assert(idx.len == sizes.len);
    var k: usize = idx.len;
    while (k > 0) {
        k -= 1;
        idx[k] += 1;
        if (idx[k] < sizes[k]) return true;
        idx[k] = 0;
    }
    return false;
}

/// Record sets and cartesian products by an odometer (last component fastest).
fn mat_product(self: *ValuePool, x: ValueId) Error!ValueId {
    assert(x != none);
    const e = self.get(x);
    if (e.i == 0) return self.empty_set;
    const where = self.where_of(x);
    const comps = e.n;
    const off: u32 = if (e.tag == .rec_set) e.n else 0;
    var sets: std.ArrayList(u32) = .empty;
    defer sets.deinit(self.gpa);
    var sizes: std.ArrayList(u32) = .empty;
    defer sizes.deinit(self.gpa);
    var total: u64 = 1;
    var k: u32 = 0;
    while (k < comps) : (k += 1) {
        const c = self.cached_enum(self.kid(x, off + k));
        assert(c != none);
        try sets.append(self.gpa, c);
        try sizes.append(self.gpa, self.get(c).n);
        total = std.math.mul(u64, total, self.get(c).n) catch std.math.maxInt(u64);
    }
    if (total == 0) return self.empty_set;
    if (total > self.enum_limit(product_enum_max)) {
        return self.fail(
            "Attempted to enumerate a product set with {d} elements; this is too large.",
            .{total},
        );
    }
    truncate_list(&self.mat_out, 0);
    errdefer truncate_list(&self.mat_out, 0);
    try self.gen_idx.resize(self.gpa, comps);
    @memset(self.gen_idx.items, 0);
    var names: std.ArrayList(u32) = .empty;
    defer names.deinit(self.gpa);
    if (e.tag == .rec_set) {
        k = 0;
        while (k < e.n) : (k += 1) try names.append(self.gpa, self.kid(x, k));
    }
    try product_loop(self, where, e.tag, sets.items, sizes.items, names.items);
    return set_from_mat_out(self, where);
}

fn product_loop(
    self: *ValuePool,
    where: Where,
    t: Tag,
    sets: []const u32,
    sizes: []const u32,
    names: []const u32,
) Error!void {
    assert(sets.len == sizes.len);
    assert(t == .rec_set or t == .cross);
    var row: std.ArrayList(u32) = .empty;
    defer row.deinit(self.gpa);
    while (true) {
        truncate_list(&row, 0);
        for (self.gen_idx.items, 0..) |ix, c| try row.append(self.gpa, self.kid(sets[c], ix));
        const v = if (t == .rec_set)
            try self.mk_record_sorted(where, names, row.items)
        else
            try self.mk_tuple_in(where, row.items);
        try self.mat_out.append(self.gpa, v);
        if (!odometer_step_sizes(self.gen_idx.items, sizes)) break;
    }
}

fn mat_union(self: *ValuePool, x: ValueId) Error!ValueId {
    assert(x != none);
    const e = self.get(x);
    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(self.gpa);
    if (e.tag == .cup) {
        try append_enum(self, &list, e.a);
        try append_enum(self, &list, e.b);
    } else {
        var k: u32 = 0;
        while (k < e.n) : (k += 1) try append_enum(self, &list, self.kid(x, k));
    }
    try self.sort_dedup(&list);
    assert(list.items.len <= std.math.maxInt(u32));
    return self.mk_set_sorted(self.where_of(x), list.items);
}

fn append_enum(self: *ValuePool, list: *std.ArrayList(u32), s: ValueId) Error!void {
    assert(s != none);
    const c = self.cached_enum(s);
    if (c == none) return self.not_enumerable(s);
    assert(self.get(c).tag == .set_enum);
    var k: u32 = 0;
    while (k < self.get(c).n) : (k += 1) try list.append(self.gpa, self.kid(c, k));
}

fn mat_filter_binary(self: *ValuePool, x: ValueId) Error!ValueId {
    assert(x != none);
    const e = self.get(x);
    var src = e.a;
    var other = e.b;
    if (e.tag == .cap and !self.enumerable(e.a)) {
        src = e.b;
        other = e.a;
    }
    const c = self.cached_enum(src);
    assert(c != none);
    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(self.gpa);
    var k: u32 = 0;
    while (k < self.get(c).n) : (k += 1) {
        const v = self.kid(c, k);
        const in = try self.core_contains(other, v);
        if (in == (e.tag == .cap)) try list.append(self.gpa, v);
    }
    return self.mk_set_sorted(self.where_of(x), list.items);
}

// ---------------------------------------------------------------- sorting

inline fn cmp_quick(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
    assert(a != none);
    assert(b != none);
    if (self.try_cmp_shallow(a, b)) |o| return o;
    return self.core_cmp(a, b);
}

/// Sorts deep values under TLC's order and drops duplicates (keeps the first).
pub fn sort_dedup_slice(self: *ValuePool, items: []u32) Error!usize {
    assert(self.empty_set != none);
    assert(items.len <= std.math.maxInt(u32));
    if (items.len < 2) return items.len;
    if (try strictly_sorted(self, items)) return items.len;
    try self.merge_sort(items, null);
    var w: usize = 1;
    var r: usize = 1;
    while (r < items.len) : (r += 1) {
        if (items[w - 1] == items[r]) continue;
        if (try cmp_quick(self, items[w - 1], items[r]) == .eq) continue;
        items[w] = items[r];
        w += 1;
    }
    assert(w >= 1);
    assert(w <= items.len);
    return w;
}

/// Sorts deep values under TLC's order and drops duplicates (keeps the first).
pub fn sort_dedup(self: *ValuePool, list: *std.ArrayList(u32)) Error!void {
    assert(list.items.len <= std.math.maxInt(u32));
    const w = try self.sort_dedup_slice(list.items);
    truncate_list(list, w);
    assert(list.items.len == w);
}

fn strictly_sorted(self: *ValuePool, items: []const u32) Error!bool {
    assert(items.len <= std.math.maxInt(u32));
    assert(items.len >= 2);
    var k: usize = 1;
    while (k < items.len) : (k += 1) {
        if (items[k - 1] == items[k]) return false;
        if (try cmp_quick(self, items[k - 1], items[k]) != .lt) return false;
    }
    return true;
}

fn insertion_sort_range(
    self: *ValuePool,
    items: []u32,
    keys: ?[]const u32,
    lo: usize,
    hi: usize,
) Error!void {
    assert(lo <= hi);
    assert(hi <= items.len);
    var i: usize = lo + 1;
    while (i < hi) : (i += 1) {
        const cur = items[i];
        const kc = if (keys) |ks| ks[cur] else cur;
        var j = i;
        while (j > lo) {
            const prev = items[j - 1];
            const kp = if (keys) |ks| ks[prev] else prev;
            if (try cmp_quick(self, kc, kp) != .lt) break;
            items[j] = prev;
            j -= 1;
        }
        items[j] = cur;
    }
}

/// Stable bottom-up merge sort (with width-16 insertion-sorted runs and ping-pong buffers).
/// With `keys`, `items` are indices into `keys`.
pub fn merge_sort(self: *ValuePool, items: []u32, keys: ?[]const u32) Error!void {
    assert(items.len <= std.math.maxInt(u32));
    assert(self.empty_set != none);
    const n = items.len;
    if (n < 2) return;
    const run_w: usize = 16;
    if (n <= run_w) return insertion_sort_range(self, items, keys, 0, n);
    var rlo: usize = 0;
    while (rlo < n) : (rlo += run_w) {
        try insertion_sort_range(self, items, keys, rlo, @min(rlo + run_w, n));
    }
    try self.sort_tmp.resize(self.gpa, n);
    var src: []u32 = items;
    var dst: []u32 = self.sort_tmp.items[0..n];
    var width: usize = run_w;
    while (width < n) : (width *= 2) {
        var lo: usize = 0;
        while (lo < n) : (lo += 2 * width) {
            const mid = @min(lo + width, n);
            const hi = @min(lo + 2 * width, n);
            try merge_run(self, src, dst, keys, lo, mid, hi);
        }
        const tmp = src;
        src = dst;
        dst = tmp;
    }
    if (src.ptr != items.ptr) @memcpy(items, src);
    assert(width >= n);
}

fn merge_run(
    self: *ValuePool,
    src: []const u32,
    dst: []u32,
    keys: ?[]const u32,
    lo: usize,
    mid: usize,
    hi: usize,
) Error!void {
    assert(lo <= mid);
    assert(mid <= hi);
    if (mid >= hi) {
        @memcpy(dst[lo..hi], src[lo..hi]);
        return;
    }
    const kl = if (keys) |ks| ks[src[mid - 1]] else src[mid - 1];
    const kr = if (keys) |ks| ks[src[mid]] else src[mid];
    if (try cmp_quick(self, kr, kl) != .lt) {
        @memcpy(dst[lo..hi], src[lo..hi]);
        return;
    }
    var i = lo;
    var j = mid;
    var o = lo;
    while (i < mid and j < hi) : (o += 1) {
        const ki = if (keys) |ks| ks[src[i]] else src[i];
        const kj = if (keys) |ks| ks[src[j]] else src[j];
        if (try cmp_quick(self, kj, ki) == .lt) {
            dst[o] = src[j];
            j += 1;
        } else {
            dst[o] = src[i];
            i += 1;
        }
    }
    if (i < mid) @memcpy(dst[o .. o + (mid - i)], src[i..mid]);
    if (j < hi) @memcpy(dst[o .. o + (hi - j)], src[j..hi]);
}

test "T1666: merge_sort stability, sort_dedup_slice, and incomparable cmp parity" {
    const testing = std.testing;
    const TestPools = @import("test_support.zig").TestPools;
    var tp: TestPools = undefined;
    try tp.init();
    defer tp.deinit();
    const p = &tp.pool;
    // Stability across >16 width ping-pong passes: equal keys must keep original indices.
    var keys: [35]ValueId = undefined;
    var idxs: [35]u32 = undefined;
    for (0..35) |i| {
        keys[i] = try p.mk_int(@intCast(7 - @mod(i, 8)));
        idxs[i] = @intCast(i);
    }
    try p.merge_sort(&idxs, &keys);
    for (1..35) |i| {
        const ord = try p.value_cmp(keys[idxs[i - 1]], keys[idxs[i]]);
        try testing.expect(ord != .gt);
        if (ord == .eq) try testing.expect(idxs[i - 1] < idxs[i]);
    }
    // sort_dedup_slice with duplicates + untyped model values (strictly .lt non-models).
    const mv = try p.mk_model(try tp.strings.intern(testing.allocator, "untyped_m"));
    var raw: [40]ValueId = undefined;
    for (0..38) |i| raw[i] = try p.mk_int(@intCast(18 - @mod(i, 19)));
    raw[38] = mv;
    raw[39] = mv;
    const n = try p.sort_dedup_slice(&raw);
    try testing.expectEqual(@as(usize, 20), n);
    try testing.expectEqual(mv, raw[0]);
    try testing.expectEqual(@as(i64, 0), p.int_of(raw[1]));
    try testing.expectEqual(@as(i64, 18), p.int_of(raw[19]));
    // Incomparable types must error cleanly.
    const s = try p.mk_str_text("x");
    const v1 = try p.mk_int(1);
    const t1 = try p.mk_tuple(&.{v1});
    const set1 = try p.mk_set(&.{v1});
    const mt1 = try p.mk_model(try tp.strings.intern(testing.allocator, "A_1"));
    const mt2 = try p.mk_model(try tp.strings.intern(testing.allocator, "B_1"));
    try testing.expectError(error.EvalFailed, p.value_cmp(v1, s));
    try testing.expectError(error.EvalFailed, p.value_cmp(p.mk_bool(true), v1));
    try testing.expectError(error.EvalFailed, p.value_cmp(set1, t1));
    try testing.expectError(error.EvalFailed, p.value_cmp(mt1, mt2));
    try testing.expectError(error.EvalFailed, p.value_cmp(mt1, v1));
}
