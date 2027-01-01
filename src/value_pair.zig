//! Pair-set range search and membership over sorted tuple2 sets.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const none = value.none;
const scratch_bit = value.scratch_bit;
const Error = value.Error;
const Tag = value.Tag;
const Entry = value.Entry;
const is_shallow_compound = ValuePool.is_shallow_compound;
const is_small_int = ValuePool.is_small_int;
const kid_slots = ValuePool.kid_slots;

pub const PairRange = struct {
    set: ValueId,
    lo: u32,
    hi: u32,
};

inline fn try_cmp_shallow_rhs(
    self: *const ValuePool,
    a: ValueId,
    b: ValueId,
    eb: Entry,
    bk: []const u32,
) ?std.math.Order {
    assert(a != none);
    assert(b != none);
    if (a == b) return .eq;
    const ea = self.get(a);
    assert(ea.tag != .undef);
    assert(eb.tag != .undef);
    if (ea.tag != eb.tag) return null;
    if (is_scalar_tag(ea.tag)) return cmp_scalar_entries(ea, eb);
    if (!is_shallow_compound(ea.tag)) return null;
    const rec_bk = if (ea.tag == .record) self.kids_slice(b) else bk;
    return self.cmp_shallow_kids(ea, eb, self.kids_slice(a), rec_bk);
}

const PairScalarKey = struct {
    k0: ValueId,
    k1: ValueId,
    e0: Entry,
    e1: Entry,
};

pub inline fn is_scalar_tag(t: Tag) bool {
    return t == .int_v or t == .bool_v or t == .str_v or t == .model_v;
}

pub inline fn cmp_scalar_entries(ea: Entry, eb: Entry) ?std.math.Order {
    assert(ea.tag != .undef);
    assert(eb.tag != .undef);
    if (ea.tag != eb.tag) {
        if (ea.tag == .model_v and ea.b == 0) return .lt;
        if (eb.tag == .model_v and eb.b == 0) return .gt;
        return null;
    }
    return switch (ea.tag) {
        .int_v, .bool_v => std.math.order(ea.i, eb.i),
        .str_v => std.math.order(ea.a, eb.a),
        .model_v => if (ea.b == eb.b) std.math.order(ea.a, eb.a) else null,
        else => null,
    };
}

inline fn make_pair_scalar_key(
    self: *const ValuePool,
    ek: Entry,
    kk: []const u32,
) ?PairScalarKey {
    assert(ek.tag != .undef);
    assert(self.empty_set != none);
    if (ek.tag != .tuple or ek.n != 2 or kk.len != 2) return null;
    const e0 = self.get(kk[0]);
    const e1 = self.get(kk[1]);
    if (!is_scalar_tag(e0.tag) or !is_scalar_tag(e1.tag)) return null;
    return .{ .k0 = kk[0], .k1 = kk[1], .e0 = e0, .e1 = e1 };
}

inline fn cmp_perm_tuple2_key(
    pe: []const Entry,
    pi: []const u32,
    a: ValueId,
    key: ValueId,
    pk: PairScalarKey,
) ?std.math.Order {
    assert((a & scratch_bit) == 0);
    assert(pk.k0 != none);
    assert(pk.k1 != none);
    if (a == key) return .eq;
    const ea = pe[a];
    if (ea.tag != .tuple) return null;
    if (ea.n != 2) return std.math.order(ea.n, @as(u32, 2));
    const a0 = pi[ea.a];
    if (a0 != pk.k0) {
        const o0 = if (is_small_int(a0) and is_small_int(pk.k0))
            std.math.order(a0, pk.k0)
        else
            cmp_scalar_entries(pe[a0], pk.e0) orelse return null;
        if (o0 != .eq) return o0;
    }
    const a1 = pi[ea.a + 1];
    if (a1 == pk.k1) return .eq;
    if (is_small_int(a1) and is_small_int(pk.k1)) return std.math.order(a1, pk.k1);
    return cmp_scalar_entries(pe[a1], pk.e1);
}

inline fn scan_kids_eq_simd(kids: []const u32, v: ValueId) ?u32 {
    assert(v != none);
    assert(kids.len <= 32);
    const needle: @Vector(4, u32) = @splat(v);
    var idx: u32 = 0;
    const n: u32 = @intCast(kids.len);
    while (idx + 4 <= n) : (idx += 4) {
        const chunk: @Vector(4, u32) = kids[idx..][0..4].*;
        const eq = chunk == needle;
        if (@reduce(.Or, eq)) {
            inline for (0..4) |lane| {
                if (eq[lane]) return idx + @as(u32, lane);
            }
        }
    }
    while (idx < n) : (idx += 1) {
        if (kids[idx] == v) return idx;
    }
    return null;
}

const BsearchPos = struct { pos: u32, found: bool };

fn bsearch_tuple2_pos(
    comptime is_perm: bool,
    self: *ValuePool,
    kids: []const u32,
    v: ValueId,
    ev: Entry,
    vk: []const u32,
    pk: PairScalarKey,
) Error!BsearchPos {
    assert(v != none);
    assert(pk.k0 != none);
    assert(pk.k1 != none);
    const perm_ar = self.shared_perm orelse &self.arenas[0];
    const pe = perm_ar.entries.items;
    const pi = perm_ar.ids.items;
    var lo: u32 = 0;
    var hi: u32 = @intCast(kids.len);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const kv = kids[mid];
        if (!is_perm and kv == v) return .{ .pos = mid, .found = true };
        const c = if (is_perm or (kv & scratch_bit) == 0)
            cmp_perm_tuple2_key(pe, pi, kv, v, pk) orelse try self.core_cmp(kv, v)
        else
            try_cmp_shallow_rhs(self, kv, v, ev, vk) orelse try self.core_cmp(kv, v);
        switch (c) {
            .eq => return .{ .pos = mid, .found = true },
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    assert(lo <= kids.len);
    return .{ .pos = lo, .found = false };
}

fn bsearch_scalar_pos(
    comptime is_perm: bool,
    self: *ValuePool,
    kids: []const u32,
    v: ValueId,
    ev: Entry,
) Error!BsearchPos {
    assert(v != none);
    assert(is_scalar_tag(ev.tag));
    const perm_ar = self.shared_perm orelse &self.arenas[0];
    const pe = perm_ar.entries.items;
    const se = self.arenas[1].entries.items;
    var lo: u32 = 0;
    var hi: u32 = @intCast(kids.len);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const kv = kids[mid];
        if (kv == v) return .{ .pos = mid, .found = true };
        const ekv = if (is_perm or (kv & scratch_bit) == 0) pe[kv] else se[kv & ~scratch_bit];
        const c = if (is_small_int(kv) and is_small_int(v))
            std.math.order(kv, v)
        else
            cmp_scalar_entries(ekv, ev) orelse try self.core_cmp(kv, v);
        switch (c) {
            .eq => return .{ .pos = mid, .found = true },
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    assert(lo <= kids.len);
    return .{ .pos = lo, .found = false };
}

pub fn bsearch_slice_pos(
    self: *ValuePool,
    kids: []const u32,
    is_perm_set: bool,
    v: ValueId,
) Error!BsearchPos {
    assert(v != none);
    assert(self.empty_set != none);
    if (kids.len == 0) return .{ .pos = 0, .found = false };
    const ev = self.get(v);
    const vk: []const u32 = if ((ev.tag == .tuple and ev.n <= 4) or
        (ev.tag == .set_enum and ev.b == 0 and ev.n <= 8))
        self.kids_slice(v)[0..ev.n]
    else
        &.{};
    if (make_pair_scalar_key(self, ev, vk)) |pk| {
        return if (is_perm_set)
            bsearch_tuple2_pos(true, self, kids, v, ev, vk, pk)
        else
            bsearch_tuple2_pos(false, self, kids, v, ev, vk, pk);
    }
    if (is_scalar_tag(ev.tag)) {
        return if (is_perm_set)
            bsearch_scalar_pos(true, self, kids, v, ev)
        else
            bsearch_scalar_pos(false, self, kids, v, ev);
    }
    var lo: u32 = 0;
    var hi: u32 = @intCast(kids.len);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const kv = kids[mid];
        if (kv == v) return .{ .pos = mid, .found = true };
        const c: std.math.Order = try_cmp_shallow_rhs(self, kv, v, ev, vk) orelse
            try self.core_cmp(kv, v);
        switch (c) {
            .eq => return .{ .pos = mid, .found = true },
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return .{ .pos = lo, .found = false };
}

/// Fast membership check `v \in s` for already-deep normalized `.set_enum` `s` and deep `v`.
pub fn bsearch_set_enum_deep(
    self: *ValuePool,
    s: ValueId,
    count: u32,
    v: ValueId,
) Error!bool {
    assert(s != none);
    assert(v != none);
    assert(self.get(s).tag == .set_enum);
    assert(self.get(s).b == 0);
    assert(self.get(s).deep);
    if (count == 0) return false;
    const kids = self.kids_slice(s)[0..count];
    const is_perm = (s & scratch_bit) == 0;
    if (count <= 24 and (!is_perm or (v & scratch_bit) == 0)) {
        if (scan_kids_eq_simd(kids, v) != null) return true;
    }
    return (try self.bsearch_slice_pos(kids, is_perm, v)).found;
}

pub fn bsearch_kids(
    self: *ValuePool,
    owner: ValueId,
    start: u32,
    count: u32,
    v: ValueId,
) Error!?u32 {
    assert(start <= kid_slots(self.get(owner)));
    assert(start + count <= kid_slots(self.get(owner)));
    if (count == 0) return null;
    if (!self.task_done(.deep, v)) return self.need_deep(v);
    const kids = self.kids_slice(owner)[start..][0..count];
    const is_perm = (owner & scratch_bit) == 0;
    if (count <= 24 and (!is_perm or (v & scratch_bit) == 0)) {
        if (scan_kids_eq_simd(kids, v)) |idx| return idx;
    }
    const res = try self.bsearch_slice_pos(kids, is_perm, v);
    return if (res.found) res.pos else null;
}

/// Returns the half-open slice `[lo, hi)` of 2-tuples `<<key, c>>` in a sorted 2-tuple set,
/// or `null` if `set_v` is not a fast sorted 2-tuple set or `key` is incomparable with it.
pub fn pair_prefix_range(
    self: *ValuePool,
    set_v: ValueId,
    key: ValueId,
) Error!?PairRange {
    assert(set_v != none);
    assert(key != none);
    assert(self.consistent());
    if (!self.is_set(set_v)) return null;
    const c = try pair_set_enum(self, set_v) orelse return null;
    const ec = self.get(c);
    assert(ec.tag == .set_enum);
    assert(ec.b == 0);
    if (ec.n == 0) return .{ .set = c, .lo = 0, .hi = 0 };
    {
        const chk = self.kids_slice(c)[0..ec.n];
        const first = self.get(chk[0]);
        const last = self.get(chk[ec.n - 1]);
        if (first.tag != .tuple or first.n != 2 or last.tag != .tuple or last.n != 2) {
            return null;
        }
    }
    if (!self.get(key).deep) try self.ensure(.deep, key);
    const kids = self.kids_slice(c)[0..ec.n];
    const ek = self.get(key);
    const kk: []const u32 = if ((ek.tag == .tuple and ek.n <= 4) or
        (ek.tag == .set_enum and ek.b == 0 and ek.n <= 8))
        self.kids_slice(key)[0..ek.n]
    else
        &.{};
    const is_perm_set = (c & scratch_bit) == 0;
    const pk = make_pair_scalar_key(self, ek, kk);
    const err_len = self.err_msg.items.len;
    const lo = pair_lower_bound(self, kids, is_perm_set, key, ek, kk, pk, err_len) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
    if (lo >= ec.n) return .{ .set = c, .lo = 0, .hi = 0 };
    const lo_k = self.kid(kids[lo], 0);
    const lo_ord = cmp_pair_key_fast(self, lo_k, key, ek, kk, pk, err_len) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
    if (lo_ord != .eq) return .{ .set = c, .lo = 0, .hi = 0 };
    const hi = pair_upper_bound(
        self,
        kids,
        is_perm_set,
        lo + 1,
        key,
        ek,
        kk,
        pk,
        err_len,
    ) catch |err|
        switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return null,
        };
    return .{ .set = c, .lo = lo, .hi = hi };
}

inline fn cmp_pair_key_fast(
    self: *ValuePool,
    lhs: ValueId,
    key: ValueId,
    ek: Entry,
    kk: []const u32,
    pk: ?PairScalarKey,
    err_len: usize,
) Error!std.math.Order {
    assert(lhs != none);
    assert(key != none);
    if (pk) |p| {
        if ((lhs & scratch_bit) == 0) {
            const perm_ar = self.shared_perm orelse &self.arenas[0];
            if (cmp_perm_tuple2_key(
                perm_ar.entries.items,
                perm_ar.ids.items,
                lhs,
                key,
                p,
            )) |o| return o;
        }
    }
    return cmp_pair_key(self, lhs, key, ek, kk, err_len);
}

inline fn pair_elem_first(
    pe: []const Entry,
    pi: []const u32,
    se: []const Entry,
    si: []const u32,
    elem: ValueId,
) ValueId {
    assert(elem != none);
    const is_p = (elem & scratch_bit) == 0;
    const e = if (is_p) pe[elem] else se[elem & ~scratch_bit];
    assert(e.tag == .tuple);
    assert(e.n == 2);
    return if (is_p) pi[e.a] else si[e.a];
}

/// Zero-allocation test `<<a, b>> \in set_v` for sorted 2-tuple sets (even mixed with `<<>>`).
/// Returns `null` when `set_v` is non-enum/non-tuple or elements are incomparable.
pub fn pair_contains_fast(
    self: *ValuePool,
    set_v: ValueId,
    a: ValueId,
    b: ValueId,
) Error!?bool {
    assert(set_v != none);
    assert(a != none);
    assert(b != none);
    assert(self.consistent());
    if (!self.is_set(set_v)) return null;
    const c = (try pair_set_enum(self, set_v)) orelse return null;
    const ec = self.get(c);
    assert(ec.tag == .set_enum);
    assert(ec.b == 0);
    if (ec.n == 0) return false;
    if (!self.get(a).deep) try self.ensure(.deep, a);
    if (!self.get(b).deep) try self.ensure(.deep, b);
    const kids = self.kids_slice(c)[0..ec.n];
    const ea = self.get(a);
    const eb = self.get(b);
    const ak: []const u32 = if (ea.tag == .tuple and ea.n <= 4)
        self.kids_slice(a)[0..ea.n]
    else
        &.{};
    const bk: []const u32 = if (eb.tag == .tuple and eb.n <= 4)
        self.kids_slice(b)[0..eb.n]
    else
        &.{};
    const pka = make_pair_scalar_key(self, ea, ak);
    const pkb = make_pair_scalar_key(self, eb, bk);
    const perm_ar = self.shared_perm orelse &self.arenas[0];
    const pe = perm_ar.entries.items;
    const pi = perm_ar.ids.items;
    const se = self.arenas[1].entries.items;
    const si = self.arenas[1].ids.items;
    const err_len = self.err_msg.items.len;
    var lo: usize = 0;
    var hi: usize = ec.n;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const el = kids[mid];
        const is_p = (el & scratch_bit) == 0;
        const eel = if (is_p) pe[el] else se[el & ~scratch_bit];
        if (eel.tag != .tuple) return null;
        const ord: std.math.Order = if (eel.n != 2)
            std.math.order(eel.n, @as(u32, 2))
        else blk: {
            const k0 = if (is_p) pi[eel.a] else si[eel.a];
            const o0 = cmp_pair_key_fast(self, k0, a, ea, ak, pka, err_len) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else null;
            };
            if (o0 != .eq) break :blk o0;
            const k1 = if (is_p) pi[eel.a + 1] else si[eel.a + 1];
            break :blk cmp_pair_key_fast(self, k1, b, eb, bk, pkb, err_len) catch |err| {
                return if (err == error.OutOfMemory) error.OutOfMemory else null;
            };
        };
        switch (ord) {
            .lt => lo = mid + 1,
            .gt => hi = mid,
            .eq => return true,
        }
    }
    return false;
}

fn pair_set_enum(self: *ValuePool, set_v: ValueId) Error!?ValueId {
    assert(set_v != none);
    assert(self.is_set(set_v));
    const es = self.get(set_v);
    if (es.tag == .set_enum and es.b == 0 and es.deep) return set_v;
    const cached = self.enum_slot(set_v);
    if (cached != none and self.get(cached).deep) return cached;
    if (es.fin and (es.tag == .cup or es.tag == .cap or es.tag == .diff or
        (es.tag == .set_enum and es.b != 0)))
    {
        const c = try self.elems(set_v);
        if (!self.get(c).deep) try self.ensure(.deep, c);
        return c;
    }
    return null;
}

inline fn cmp_pair_key(
    self: *ValuePool,
    lhs: ValueId,
    key: ValueId,
    ek: Entry,
    kk: []const u32,
    err_len: usize,
) Error!std.math.Order {
    assert(lhs != none);
    assert(key != none);
    if (try_cmp_shallow_rhs(self, lhs, key, ek, kk)) |o| return o;
    return self.core_cmp(lhs, key) catch |err| {
        if (err == error.EvalFailed) self.restore_err_len(err_len);
        return err;
    };
}

fn pair_lower_bound(
    self: *ValuePool,
    kids: []const u32,
    is_perm_set: bool,
    key: ValueId,
    ek: Entry,
    kk: []const u32,
    pk: ?PairScalarKey,
    err_len: usize,
) Error!u32 {
    assert(kids.len > 0);
    assert(key != none);
    const perm_ar = self.shared_perm orelse &self.arenas[0];
    const pe = perm_ar.entries.items;
    const pi = perm_ar.ids.items;
    if (pk) |p| {
        return if (is_perm_set)
            pair_lower_bound_tuple2(true, self, kids, pe, pi, key, ek, kk, p, err_len)
        else
            pair_lower_bound_tuple2(false, self, kids, pe, pi, key, ek, kk, p, err_len);
    }
    var lo: u32 = 0;
    var hi: u32 = @intCast(kids.len);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const elem = kids[mid];
        const k0 = if (is_perm_set) pi[pe[elem].a] else self.kid(elem, 0);
        const o = try cmp_pair_key(self, k0, key, ek, kk, err_len);
        if (o == .lt) lo = mid + 1 else hi = mid;
    }
    assert(lo <= kids.len);
    return lo;
}

inline fn pair_cmp_elem_tuple2(
    comptime is_perm: bool,
    self: *ValuePool,
    pe: []const Entry,
    pi: []const u32,
    se: []const Entry,
    si: []const u32,
    elem: ValueId,
    key: ValueId,
    ek: Entry,
    kk: []const u32,
    pk: PairScalarKey,
    err_len: usize,
) Error!std.math.Order {
    assert(elem != none);
    assert(pk.k0 != none);
    const k0 = if (is_perm) pi[pe[elem].a] else pair_elem_first(pe, pi, se, si, elem);
    if (is_perm or (k0 & scratch_bit) == 0) {
        if (cmp_perm_tuple2_key(pe, pi, k0, key, pk)) |o| return o;
    }
    return cmp_pair_key(self, k0, key, ek, kk, err_len);
}

fn pair_lower_bound_tuple2(
    comptime is_perm: bool,
    self: *ValuePool,
    kids: []const u32,
    pe: []const Entry,
    pi: []const u32,
    key: ValueId,
    ek: Entry,
    kk: []const u32,
    pk: PairScalarKey,
    err_len: usize,
) Error!u32 {
    assert(kids.len > 0);
    assert(pk.k0 != none);
    assert(pk.k1 != none);
    const se = self.arenas[1].entries.items;
    const si = self.arenas[1].ids.items;
    var lo: u32 = 0;
    var hi: u32 = @intCast(kids.len);
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const o = try pair_cmp_elem_tuple2(
            is_perm,
            self,
            pe,
            pi,
            se,
            si,
            kids[mid],
            key,
            ek,
            kk,
            pk,
            err_len,
        );
        if (o == .lt) lo = mid + 1 else hi = mid;
    }
    assert(lo <= kids.len);
    return lo;
}

fn pair_upper_bound(
    self: *ValuePool,
    kids: []const u32,
    is_perm_set: bool,
    start: u32,
    key: ValueId,
    ek: Entry,
    kk: []const u32,
    pk: ?PairScalarKey,
    err_len: usize,
) Error!u32 {
    assert(start <= kids.len);
    assert(key != none);
    const perm_ar = self.shared_perm orelse &self.arenas[0];
    const pe = perm_ar.entries.items;
    const pi = perm_ar.ids.items;
    const n: u32 = @intCast(kids.len);
    if (pk) |p| {
        return if (is_perm_set)
            pair_upper_bound_tuple2(true, self, kids, pe, pi, start, key, ek, kk, p, err_len)
        else
            pair_upper_bound_tuple2(false, self, kids, pe, pi, start, key, ek, kk, p, err_len);
    }
    const scan_end = @min(n, start + 4);
    var cur = start;
    while (cur < scan_end) : (cur += 1) {
        const elem = kids[cur];
        const k0 = if (is_perm_set) pi[pe[elem].a] else self.kid(elem, 0);
        const o = try cmp_pair_key(self, k0, key, ek, kk, err_len);
        if (o != .eq) return cur;
    }
    var lo = cur;
    var hi = n;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const elem = kids[mid];
        const k0 = if (is_perm_set) pi[pe[elem].a] else self.kid(elem, 0);
        const o = try cmp_pair_key(self, k0, key, ek, kk, err_len);
        if (o == .eq) lo = mid + 1 else hi = mid;
    }
    assert(lo >= start);
    assert(lo <= n);
    return lo;
}

fn pair_upper_bound_tuple2(
    comptime is_perm: bool,
    self: *ValuePool,
    kids: []const u32,
    pe: []const Entry,
    pi: []const u32,
    start: u32,
    key: ValueId,
    ek: Entry,
    kk: []const u32,
    pk: PairScalarKey,
    err_len: usize,
) Error!u32 {
    assert(start <= kids.len);
    assert(pk.k0 != none);
    assert(pk.k1 != none);
    const se = self.arenas[1].entries.items;
    const si = self.arenas[1].ids.items;
    const n: u32 = @intCast(kids.len);
    const scan_end = @min(n, start + 4);
    var cur = start;
    while (cur < scan_end) : (cur += 1) {
        const o = try pair_cmp_elem_tuple2(
            is_perm,
            self,
            pe,
            pi,
            se,
            si,
            kids[cur],
            key,
            ek,
            kk,
            pk,
            err_len,
        );
        if (o != .eq) return cur;
    }
    var lo = cur;
    var hi = n;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const o = try pair_cmp_elem_tuple2(
            is_perm,
            self,
            pe,
            pi,
            se,
            si,
            kids[mid],
            key,
            ek,
            kk,
            pk,
            err_len,
        );
        if (o == .eq) lo = mid + 1 else hi = mid;
    }
    assert(lo >= start);
    assert(lo <= n);
    return lo;
}
