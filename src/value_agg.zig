//! Record, function and set constructors (canonical, sorted, deduplicated).
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const v_make = @import("value_make.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const StrId = value.StrId;
const ValueId = value.ValueId;
const none = value.none;
const scratch_bit = value.scratch_bit;
const tlc_int_min = value.tlc_int_min;
const tlc_int_max = value.tlc_int_max;
const Error = value.Error;
const Entry = value.Entry;
const Where = value.Where;
const is_scratch = ValuePool.is_scratch;
const kid_slots = ValuePool.kid_slots;

pub fn sat_mul(a: i64, b: i64) i64 {
    assert(a >= 0);
    assert(b >= 0);
    return std.math.mul(i64, a, b) catch std.math.maxInt(i64);
}

pub fn sat_pow(base: i64, exp: i64) i64 {
    assert(base >= 0);
    assert(exp >= 0);
    var r: i64 = 1;
    var k: i64 = 0;
    while (k < exp) : (k += 1) {
        r = sat_mul(r, base);
        if (r == std.math.maxInt(i64) or r == 0) return r;
    }
    return r;
}

/// n choose k through the short side of Pascal's triangle (saturating).
pub fn binomial(n: i64, k0: u32) i64 {
    assert(n >= 0);
    const k: i64 = @min(@as(i64, k0), n - @as(i64, k0));
    if (k < 0) return 0;
    var c: i128 = 1;
    var i: i64 = 0;
    while (i < k) : (i += 1) {
        c = @divTrunc(c * (n - i), i + 1);
        if (c > std.math.maxInt(i64)) return std.math.maxInt(i64);
    }
    assert(c >= 0);
    return @intCast(c);
}

fn insertion_sort_by_key(order: []u32, keys: []const u32) void {
    assert(order.len <= std.math.maxInt(u32));
    assert(order.len == keys.len);
    var i: usize = 1;
    while (i < order.len) : (i += 1) {
        const x = order[i];
        var j = i;
        while (j > 0 and keys[order[j - 1]] > keys[x]) : (j -= 1) order[j] = order[j - 1];
        order[j] = x;
    }
}

fn alloc_pair(
    self: *ValuePool,
    where: Where,
    e: Entry,
    a_slice: []const u32,
    b_slice: []const u32,
) Error!ValueId {
    assert(self.shared_perm == null or where == .scratch);
    const total = a_slice.len + b_slice.len;
    assert(total == kid_slots(e));
    const ar = &self.arenas[@backingInt(where)];
    if (total > 0 and ar.ids.items.len + total > ar.ids.capacity) {
        assert(!self.aliases_pool(a_slice));
        assert(!self.aliases_pool(b_slice));
    }
    const total_entries = try self.entries_used(where);
    try ar.reserve_one(self.gpa, total);
    assert(ar.ids.items.len + total < std.math.maxInt(u32));
    var entry = e;
    const off = ar.ids.items.len;
    entry.a = @intCast(off);
    if (total <= 8) {
        const dst = ar.ids.items.ptr + off;
        for (a_slice, 0..) |v, k| dst[k] = v;
        for (b_slice, 0..) |v, k| dst[a_slice.len + k] = v;
        ar.ids.items.len = off + total;
    } else {
        ar.ids.appendSliceAssumeCapacity(a_slice);
        ar.ids.appendSliceAssumeCapacity(b_slice);
    }
    const s: u32 = @intCast(total_entries);
    ar.push_entry(entry);
    const id: ValueId = if (where == .scratch) s | scratch_bit else s;
    if (where == .perm) self.assert_perm_kids(id);
    return id;
}

/// A record whose field names are already sorted by string id (and distinct).
pub fn mk_record_sorted(
    self: *ValuePool,
    where: Where,
    names: []const StrId,
    vals: []const ValueId,
) Error!ValueId {
    assert(names.len == vals.len);
    assert(names.len > 0);
    var k: usize = 1;
    while (k < names.len) : (k += 1) assert(names[k - 1] < names[k]);
    const n: u32 = @intCast(names.len);
    const fl = v_make.scan_deep_lazy(self, vals);
    const e: Entry = .{
        .tag = .record,
        .n = n,
        .i = @intFromBool(fl.has_lazy),
        .deep = fl.deep,
        .prep = true,
    };
    return alloc_pair(self, where, e, names, vals);
}

/// Lock-free lookup of a permanent `.tuple`, `.fcn`, or `.record` matching scratch value `v`.
pub fn find_perm_val(self: *const ValuePool, v: ValueId) ?ValueId {
    assert(v != none);
    assert(self.consistent());
    if (!is_scratch(v)) return v;
    const p = self.shared_perm_pool orelse self;
    if (p.buckets.items.len == 0) return null;
    const ev = self.get(v);
    if (ev.tag != .tuple and ev.tag != .fcn and ev.tag != .record) return null;
    if (!ev.deep or ev.i != 0) return null;
    const kids = self.kids_slice(v);
    const r = ValuePool.value_kid_range(ev);
    for (kids[r[0]..r[1]]) |k| {
        if (is_scratch(k)) return null;
    }
    const e: Entry = .{
        .tag = ev.tag,
        .n = ev.n,
        .b = ev.b,
        .i = 0,
        .deep = true,
        .prep = true,
    };
    const h = p.struct_hash(e, kids);
    return p.intern_find(h, e, kids);
}

pub fn alloc_from_kid_buf(self: *ValuePool, where: Where, e: Entry) Error!ValueId {
    assert(self.kid_buf.items.len == kid_slots(e));
    const id = try self.alloc(where, e, self.kid_buf.items);
    truncate_list(&self.kid_buf, 0);
    assert(self.get(id).tag == e.tag);
    return id;
}

/// Lock-free lookup of a 1..8-field permanent record in the master hash-cons table.
pub fn find_perm_record(
    self: *const ValuePool,
    names: []const StrId,
    vals: []const ValueId,
) ?ValueId {
    const n = names.len;
    assert(n == vals.len);
    assert(n >= 1);
    assert(n <= 8);
    const p = self.shared_perm_pool orelse self;
    if (p.buckets.items.len == 0) return null;
    for (vals) |v| {
        assert(v != none);
        if (is_scratch(v)) return null;
        if (!p.get(v).deep) return null;
    }
    var kids: [16]u32 = undefined;
    var sorted = true;
    var i: usize = 1;
    while (i < n) : (i += 1) {
        if (names[i - 1] >= names[i]) {
            sorted = false;
            break;
        }
    }
    if (sorted) {
        for (0..n) |j| {
            kids[j] = names[j];
            kids[n + j] = vals[j];
        }
    } else {
        var k: usize = 0;
        while (k < n) : (k += 1) {
            const nm = names[k];
            const vl = vals[k];
            var j = k;
            while (j > 0 and kids[j - 1] > nm) : (j -= 1) {
                kids[j] = kids[j - 1];
                kids[n + j] = kids[n + j - 1];
            }
            kids[j] = nm;
            kids[n + j] = vl;
        }
        var c: usize = 1;
        while (c < n) : (c += 1) assert(kids[c - 1] < kids[c]);
    }
    const e: Entry = .{ .tag = .record, .n = @intCast(n), .deep = true, .prep = true };
    const h = p.struct_hash(e, kids[0 .. n * 2]);
    return p.intern_find(h, e, kids[0 .. n * 2]);
}

/// Lock-free lookup of a 2-field permanent record in the master hash-cons table.
pub inline fn find_perm_record2(
    self: *const ValuePool,
    f0: StrId,
    f1: StrId,
    v0: ValueId,
    v1: ValueId,
) ?ValueId {
    assert(f0 != f1);
    assert(!is_scratch(v0));
    assert(!is_scratch(v1));
    return find_perm_record(self, &.{ f0, f1 }, &.{ v0, v1 });
}

/// A record from fields in any order (names must be distinct).
pub fn mk_record(self: *ValuePool, names: []const StrId, vals: []const ValueId) Error!ValueId {
    assert(names.len == vals.len);
    assert(names.len > 0);
    var sorted = true;
    var i: usize = 1;
    while (i < names.len) : (i += 1) {
        if (names[i - 1] >= names[i]) {
            sorted = false;
            break;
        }
    }
    if (sorted) return self.mk_record_sorted(.scratch, names, vals);
    if (names.len == 2) {
        return self.mk_record_sorted(
            .scratch,
            &.{ names[1], names[0] },
            &.{ vals[1], vals[0] },
        );
    }
    if (names.len <= 32) {
        const n = names.len;
        var order: [32]u32 = undefined;
        var k: u32 = 0;
        while (k < n) : (k += 1) order[k] = k;
        insertion_sort_by_key(order[0..n], names);
        var sn: [32]StrId = undefined;
        var sv: [32]ValueId = undefined;
        for (order[0..n], 0..) |o, idx| {
            sn[idx] = names[o];
            sv[idx] = vals[o];
        }
        return self.mk_record_sorted(.scratch, sn[0..n], sv[0..n]);
    }
    return mk_record_large(self, names, vals);
}

fn mk_record_large(
    self: *ValuePool,
    names: []const StrId,
    vals: []const ValueId,
) Error!ValueId {
    assert(names.len == vals.len);
    assert(names.len > 32);
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(self.gpa);
    var k: u32 = 0;
    while (k < names.len) : (k += 1) try order.append(self.gpa, k);
    insertion_sort_by_key(order.items, names);
    var sn: std.ArrayList(StrId) = .empty;
    defer sn.deinit(self.gpa);
    var sv: std.ArrayList(ValueId) = .empty;
    defer sv.deinit(self.gpa);
    for (order.items) |o| {
        try sn.append(self.gpa, names[o]);
        try sv.append(self.gpa, vals[o]);
    }
    return self.mk_record_sorted(.scratch, sn.items, sv.items);
}

/// A function from a sorted, duplicate-free domain, in canonical form.
pub fn mk_fcn_sorted(
    self: *ValuePool,
    where: Where,
    dom: []const ValueId,
    vals: []const ValueId,
) Error!ValueId {
    assert(dom.len == vals.len);
    assert(dom.len <= std.math.maxInt(u32));
    if (dom.len == 0) return self.empty_tuple;
    if (self.is_one_to_n(dom)) return self.mk_tuple_flags(where, vals, 1);
    if (all_strings(self, dom)) {
        if (dom.len <= 32) {
            var names: [32]StrId = undefined;
            for (dom, 0..) |d, idx| names[idx] = self.get(d).a;
            return self.mk_record_sorted(where, names[0..dom.len], vals);
        }
        var names: std.ArrayList(StrId) = .empty;
        defer names.deinit(self.gpa);
        for (dom) |d| try names.append(self.gpa, self.get(d).a);
        return self.mk_record_sorted(where, names.items, vals);
    }
    const fl = v_make.scan_deep_lazy(self, vals);
    const hl: i64 = @intFromBool(fl.has_lazy);
    const deep = !fl.has_lazy and fl.deep and self.all_deep(dom);
    const e: Entry = .{
        .tag = .fcn,
        .n = @intCast(dom.len),
        .i = hl,
        .deep = deep,
        .prep = true,
    };
    return alloc_pair(self, where, e, dom, vals);
}

pub fn is_one_to_n(self: *const ValuePool, dom: []const ValueId) bool {
    assert(dom.len <= std.math.maxInt(u32));
    assert(dom.len > 0);
    for (dom, 0..) |d, k| {
        const want: i64 = @as(i64, @intCast(k)) + 1;
        if (ValuePool.is_small_int(d)) {
            if (ValuePool.small_int_of(d) != want) return false;
            continue;
        }
        const e = self.get(d);
        if (e.tag != .int_v or e.i != want) return false;
    }
    return true;
}

fn all_strings(self: *const ValuePool, dom: []const ValueId) bool {
    assert(dom.len <= std.math.maxInt(u32));
    assert(dom.len > 0);
    for (dom) |d| {
        if (self.get(d).tag != .str_v) return false;
    }
    return true;
}

/// A function from unsorted (key, value) pairs; of equal keys the first one wins.
pub fn mk_fcn_pairs(
    self: *ValuePool,
    keys: []const ValueId,
    vals: []const ValueId,
) Error!ValueId {
    assert(keys.len == vals.len);
    assert(!self.aliases_pool(keys));
    if (keys.len == 0) return self.empty_tuple;
    for (keys) |k| {
        if (!self.get(k).deep) try self.ensure(.deep, k);
    }
    if (keys.len == 1) return self.mk_fcn_sorted(.scratch, keys, vals);
    if (keys.len == 2) {
        return switch (try self.core_cmp(keys[0], keys[1])) {
            .eq => self.mk_fcn_sorted(.scratch, keys[0..1], vals[0..1]),
            .lt => self.mk_fcn_sorted(.scratch, keys, vals),
            .gt => self.mk_fcn_sorted(
                .scratch,
                &.{ keys[1], keys[0] },
                &.{ vals[1], vals[0] },
            ),
        };
    }
    if (keys.len <= 32) {
        const n = keys.len;
        var order: [32]u32 = undefined;
        var k: u32 = 0;
        while (k < n) : (k += 1) order[k] = k;
        try self.merge_sort(order[0..n], keys);
        var dom: [32]ValueId = undefined;
        var out: [32]ValueId = undefined;
        var w: usize = 0;
        for (order[0..n]) |o| {
            if (w > 0 and try self.core_cmp(dom[w - 1], keys[o]) == .eq) continue;
            dom[w] = keys[o];
            out[w] = vals[o];
            w += 1;
        }
        return self.mk_fcn_sorted(.scratch, dom[0..w], out[0..w]);
    }
    return mk_fcn_pairs_large(self, keys, vals);
}

fn mk_fcn_pairs_large(
    self: *ValuePool,
    keys: []const ValueId,
    vals: []const ValueId,
) Error!ValueId {
    assert(keys.len == vals.len);
    assert(keys.len > 32);
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(self.gpa);
    var k: u32 = 0;
    while (k < keys.len) : (k += 1) try order.append(self.gpa, k);
    try self.merge_sort(order.items, keys);
    var dom: std.ArrayList(ValueId) = .empty;
    defer dom.deinit(self.gpa);
    var out: std.ArrayList(ValueId) = .empty;
    defer out.deinit(self.gpa);
    for (order.items) |o| {
        if (dom.items.len > 0) {
            const last = dom.items[dom.items.len - 1];
            if (try self.core_cmp(last, keys[o]) == .eq) continue;
        }
        try dom.append(self.gpa, keys[o]);
        try out.append(self.gpa, vals[o]);
    }
    return self.mk_fcn_sorted(.scratch, dom.items, out.items);
}

/// A set from elements in any order: sorted and deduplicated under TLC's order.
pub fn mk_set(self: *ValuePool, items: []const ValueId) Error!ValueId {
    assert(!self.aliases_pool(items));
    assert(items.len <= std.math.maxInt(u32));
    if (items.len == 0) return self.empty_set;
    for (items) |x| {
        if (!self.is_deep(x)) try self.ensure(.deep, x);
    }
    if (items.len == 1) return self.mk_set_sorted(.scratch, items);
    if (items.len == 2) {
        const a = items[0];
        const b = items[1];
        if (a == b) return self.mk_set_sorted(.scratch, &.{a});
        return switch (try self.core_cmp(a, b)) {
            .eq => self.mk_set_sorted(.scratch, &.{a}),
            .lt => self.mk_set_sorted(.scratch, &.{ a, b }),
            .gt => self.mk_set_sorted(.scratch, &.{ b, a }),
        };
    }
    if (items.len <= 32) {
        var buf: [32]ValueId = undefined;
        @memcpy(buf[0..items.len], items);
        const w = try self.sort_dedup_slice(buf[0..items.len]);
        return self.mk_set_sorted(.scratch, buf[0..w]);
    }
    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(self.gpa);
    try list.appendSlice(self.gpa, items);
    try self.sort_dedup(&list);
    return self.mk_set_sorted(.scratch, list.items);
}

/// A set enumeration kept unnormalized until comparison, enumeration, or fingerprinting.
/// Matches TLC's `SetEnumValue`: `1 \in {1, "a"}` and `IsFiniteSet({1, "a"})` succeed.
pub fn mk_set_raw(self: *ValuePool, items: []const ValueId) Error!ValueId {
    assert(!self.aliases_pool(items));
    assert(items.len <= std.math.maxInt(u32));
    if (items.len == 0) return self.empty_set;
    const raw: u32 = if (items.len > 1) 1 else 0;
    const hl: i64 = @intFromBool(self.any_has_lazy(items));
    const deep = raw == 0 and hl == 0 and self.all_deep(items);
    const e: Entry = .{
        .tag = .set_enum,
        .i = hl,
        .n = @intCast(items.len),
        .b = raw,
        .deep = deep,
        .prep = true,
    };
    const id = try self.alloc(.scratch, e, items);
    assert(self.get(id).n == items.len);
    return id;
}

/// True when `s` is an unmaterialized structured finite set that `ProductCursor` can stream.
/// Returns contiguous integer range bounds `lo..hi` for an `.interval` or sorted contiguous
/// integer `.set_enum` within TLC int limits, else `null`.
pub fn int_range_bounds(
    self: *const ValuePool,
    s: ValueId,
) ?struct { lo: i64, hi: i64 } {
    assert(s != none);
    assert(self.consistent());
    const e = self.get(s);
    if (e.tag == .interval) {
        const lo = e.i;
        const hi = self.interval_hi(s);
        if (hi < lo or lo < tlc_int_min or hi > tlc_int_max) return null;
        return .{ .lo = lo, .hi = hi };
    }
    if (e.tag == .set_enum and e.n >= 1) {
        const ks = self.set_kids_slice(s);
        if (self.get(ks[0]).tag != .int_v) return null;
        const lo = self.get(ks[0]).i;
        if (lo < tlc_int_min) return null;
        for (ks, 0..) |kid_id, idx| {
            const ke = self.get(kid_id);
            if (ke.tag != .int_v or ke.i != lo + @as(i64, @intCast(idx))) return null;
        }
        const hi = lo + @as(i64, @intCast(e.n - 1));
        if (hi > tlc_int_max) return null;
        return .{ .lo = lo, .hi = hi };
    }
    return null;
}

pub fn should_stream(self: *const ValuePool, s: ValueId) bool {
    assert(s != none);
    assert(self.consistent());
    if (!self.enumerable(s)) return false;
    if (self.cached_enum(s) != none) return false;
    return switch (self.get(s).tag) {
        .interval, .subset, .k_subset, .cross, .rec_set, .fcn_set => true,
        else => false,
    };
}

pub inline fn is_raw_set(self: *const ValuePool, id: ValueId) bool {
    assert(id != none);
    assert(self.empty_set != none);
    const e = self.get(id);
    return e.tag == .set_enum and e.b != 0;
}

/// True iff `id` is a normalized, strictly-sorted, deep enumerated set.
pub inline fn is_sorted_set(self: *const ValuePool, id: ValueId) bool {
    assert(id != none);
    assert(self.empty_set != none);
    const e = self.get(id);
    return e.tag == .set_enum and e.b == 0 and self.task_done(.deep, id);
}

/// Raw slice of element ids for a normalized `.set_enum` (valid until next arena alloc).
pub inline fn set_kids_slice(self: *const ValuePool, id: ValueId) []const ValueId {
    assert(id != none);
    const r = self.read_arena(id);
    const e = r.ar.entries.items[r.idx];
    assert(e.tag == .set_enum);
    return r.ar.ids.items[e.a .. e.a + e.n];
}

/// Binary search `v` in sorted deep set `s`, returning insertion index and exact-match flag.
pub fn set_lower_bound(
    self: *ValuePool,
    s: ValueId,
    v: ValueId,
) Error!struct { pos: u32, found: bool } {
    assert(self.is_sorted_set(s));
    assert(self.task_done(.deep, v));
    const kids = self.set_kids_slice(s);
    const r = try self.bsearch_slice_pos(kids, (s & scratch_bit) == 0, v);
    return .{ .pos = r.pos, .found = r.found };
}

/// Compares two already-deep values without re-running `ensure(.deep)`.
pub fn core_cmp_deep(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
    assert(a != none);
    assert(self.task_done(.deep, a));
    assert(b != none);
    assert(self.task_done(.deep, b));
    if (a == b) return .eq;
    return self.core_cmp(a, b);
}

/// A set from elements that are already sorted, distinct and deep.
pub fn mk_set_sorted(self: *ValuePool, where: Where, items: []const ValueId) Error!ValueId {
    assert(items.len <= std.math.maxInt(u32));
    if (items.len == 0) return self.empty_set;
    assert(self.task_done(.deep, items[0]));
    assert(self.task_done(.deep, items[items.len - 1]));
    const e: Entry = .{
        .tag = .set_enum,
        .n = @intCast(items.len),
        .deep = true,
        .prep = true,
    };
    const id = try self.alloc(where, e, items);
    assert(self.get(id).n == items.len);
    return id;
}

/// A set from elements already in distinct order; stays raw when any element is unnormalized.
pub fn mk_set_filtered(self: *ValuePool, items: []const ValueId) Error!ValueId {
    assert(!self.aliases_pool(items));
    assert(items.len <= std.math.maxInt(u32));
    if (items.len == 0) return self.empty_set;
    if (self.all_deep(items)) return self.mk_set_sorted(.scratch, items);
    return self.mk_set_raw(items);
}
