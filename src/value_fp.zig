//! 128-bit value fingerprints: mixers, cached lookups and the iterative `fp_compute`.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const StrId = value.StrId;
const ValueId = value.ValueId;
const none = value.none;
const scratch_bit = value.scratch_bit;
const interval_enum_max = value.interval_enum_max;
const Error = value.Error;
const Entry = value.Entry;
const Fp128 = value.Fp128;
const Arena = value.Arena;
const has_kids = ValuePool.has_kids;
const is_set_tag = ValuePool.is_set_tag;
const kid_slots = ValuePool.kid_slots;
const value_kid_range = ValuePool.value_kid_range;

// ---------------------------------------------------------------- fingerprints

const K1: u64 = 0x9E37_79B9_7F4A_7C15;

const K2: u64 = 0xD6E8_FEB8_6659_FD93;

const K3: u64 = 0x517C_C1B7_2722_0A95;

const K4: u64 = 0xA076_1D64_78BD_642F;

pub const hash_seed: u64 = 0x243F_6A88_85A3_08D3;

pub const hash_seed2: u64 = 0x1319_8A2E_0370_7344;

pub fn mix_add(h: u64, x: u64) u64 {
    comptime {
        assert(K1 != K2);
        assert(K2 & 1 == 1);
    }
    const m: u128 = @as(u128, h ^ x) *% @as(u128, K2);
    const lo: u64 = @truncate(m);
    const hi: u64 = @truncate(m >> 64);
    return (lo ^ hi) +% K1;
}

pub fn mix_add2(h: u64, x: u64) u64 {
    comptime {
        assert(K3 != K4);
        assert(K4 & 1 == 1);
    }
    const m: u128 = @as(u128, h ^ x) *% @as(u128, K4);
    const lo: u64 = @truncate(m);
    const hi: u64 = @truncate(m >> 64);
    return (lo ^ hi) +% K3;
}

pub fn mix_finish(h0: u64) u64 {
    comptime {
        assert(K2 & 1 == 1);
        assert(hash_seed != 0);
    }
    var h = h0;
    h ^= h >> 32;
    h *%= K2;
    h ^= h >> 32;
    h *%= K2;
    h ^= h >> 32;
    return h;
}

pub fn mix_finish2(h0: u64) u64 {
    comptime {
        assert(K4 & 1 == 1);
        assert(hash_seed2 != 0);
    }
    var h = h0;
    h ^= h >> 30;
    h *%= K4;
    h ^= h >> 27;
    h *%= K3;
    h ^= h >> 31;
    return h;
}

/// Running two-lane fingerprint: `init` seeds with the node tag and arity, `add` folds one
/// child fingerprint into both lanes, `finish` yields a nonzero `Fp128`.
const FpAcc = struct {
    lo: u64,
    hi: u64,

    inline fn init(tag_word: u64, n: u64) FpAcc {
        comptime assert(hash_seed != hash_seed2);
        assert(tag_word != 0);
        return .{
            .lo = mix_add(hash_seed, tag_word ^ (n << 4)),
            .hi = mix_add2(hash_seed2, (tag_word +% 17) ^ (n << 5)),
        };
    }

    inline fn add(self: *FpAcc, f: Fp128) void {
        self.lo = mix_add(self.lo, f.lo);
        self.hi = mix_add2(self.hi, f.hi);
    }

    inline fn finish(self: FpAcc) Fp128 {
        return .{ .lo = mix_finish(self.lo) | 1, .hi = mix_finish2(self.hi) | 1 };
    }
};

pub fn int_fp(v: i64) Fp128 {
    comptime {
        assert(hash_seed != hash_seed2);
        assert(K3 & 1 == 1);
    }
    const u: u64 = @bitCast(v);
    const lo = 1 ^ (u << 4);
    const hi = mix_finish2(hash_seed2 ^ u) | 1;
    assert(lo & 1 == 1);
    assert(hi & 1 == 1);
    return .{ .lo = lo, .hi = hi };
}

pub inline fn str_hash(self: *ValuePool, s: StrId) Error!Fp128 {
    assert(s != intern.invalid_id);
    assert(s < self.strings.count());
    if (s < self.str_hashes.items.len) {
        const h = self.str_hashes.items[s];
        if (!h.is_zero()) return h;
    }
    return str_hash_slow(self, s);
}

noinline fn str_hash_slow(self: *ValuePool, s: StrId) Error!Fp128 {
    assert(s != intern.invalid_id);
    assert(s < self.strings.count());
    if (self.str_hashes.items.len <= s) {
        const old = self.str_hashes.items.len;
        try self.str_hashes.resize(self.gpa, @as(usize, s) + 1);
        @memset(self.str_hashes.items[old..], .zero);
    }
    if (self.str_hashes.items[s].is_zero()) {
        const bytes = self.strings.get(s);
        var h: u64 = 0xCBF2_9CE4_8422_2325;
        for (bytes) |c| {
            h ^= c;
            h *%= 0x0100_0000_01B3;
        }
        const h2 = std.hash.Wyhash.hash(hash_seed2, bytes);
        self.str_hashes.items[s] = .{
            .lo = mix_finish(h) | 1,
            .hi = mix_finish2(h2) | 1,
        };
    }
    return self.str_hashes.items[s];
}

inline fn cache_fp(self: *ValuePool, x: ValueId, w: Fp128) Error!void {
    assert(x != none);
    assert(!w.is_zero());
    if (self.is_readonly_id(x)) {
        try self.worker_fps.put(self.gpa, x, w);
    } else {
        self.arena_of(x).fps.items[self.local_slot(x)] = w;
    }
}

const DirectFpRes = union(enum) {
    ok: Fp128,
    need: ValueId,
    fallback,
};

pub inline fn fp_cached_opt(self: *ValuePool, k: ValueId) Error!?Fp128 {
    assert(k != none);
    assert(self.empty_set != none);
    const kf = self.fp_cached(k);
    return if (kf.is_zero()) null else kf;
}

inline fn try_fp_tuple_with(
    self: *ValuePool,
    comptime check_cached: bool,
    comptime kid_fn: anytype,
    c: ValueId,
) Error!?Fp128 {
    assert(c != none);
    assert(self.empty_set != none);
    if (check_cached) {
        const fast = self.fp_cached(c);
        if (!fast.is_zero()) return fast;
    }
    const r = self.read_arena(c);
    const e = r.ar.entries.items[r.idx];
    if (!e.deep) return null;
    if (e.tag == .int_v) {
        const w = int_fp(e.i);
        try cache_fp(self, c, w);
        return w;
    }
    if (e.tag != .tuple or e.n > 4) return null;
    var acc = FpAcc.init(5, e.n);
    for (r.ar.ids.items[e.a .. e.a + e.n]) |k| {
        acc.add((try kid_fn(self, k)) orelse return null);
    }
    const w = acc.finish();
    try cache_fp(self, c, w);
    return w;
}

pub inline fn try_fp_tuple_leaf(self: *ValuePool, c: ValueId) Error!?Fp128 {
    assert(c != none);
    assert(self.empty_set != none);
    return try_fp_tuple_with(self, true, ValuePool.fp_cached_opt, c);
}

inline fn try_fp_elem_inline(self: *ValuePool, c: ValueId) Error!?Fp128 {
    assert(c != none);
    assert(self.empty_set != none);
    return try_fp_tuple_with(self, false, ValuePool.try_fp_tuple_leaf, c);
}

pub fn try_fp_direct(self: *ValuePool, v: ValueId) Error!DirectFpRes {
    assert(v != none);
    assert(self.empty_set != none);
    const r = self.read_arena(v);
    const e = r.ar.entries.items[r.idx];
    if (!e.deep) return .fallback;
    switch (e.tag) {
        .int_v => {
            const w = int_fp(e.i);
            try cache_fp(self, v, w);
            return .{ .ok = w };
        },
        .tuple, .set_enum => {
            if (e.tag == .set_enum and e.b != 0) return .fallback;
            const tag_word: u64 = if (e.tag == .tuple) 5 else 7;
            var acc = FpAcc.init(tag_word, e.n);
            const perm_fps = (self.shared_perm orelse &self.arenas[0]).fps.items;
            for (r.ar.ids.items[e.a .. e.a + e.n]) |c| {
                var kf = if ((c & scratch_bit) == 0) perm_fps[c] else self.fp_cached(c);
                if (kf.is_zero()) {
                    kf = self.fp_cached(c);
                    if (kf.is_zero()) {
                        kf = (try try_fp_elem_inline(self, c)) orelse return .{ .need = c };
                    }
                }
                acc.add(kf);
            }
            const w = acc.finish();
            try cache_fp(self, v, w);
            return .{ .ok = w };
        },
        .fcn => {
            var acc = FpAcc.init(8, e.n);
            const kids = r.ar.ids.items[e.a .. e.a + e.n * 2];
            for (kids[0..e.n], kids[e.n..]) |kc, vc| {
                const kf = self.fp_cached(kc);
                if (kf.is_zero()) return .{ .need = kc };
                const vf = self.fp_cached(vc);
                if (vf.is_zero()) return .{ .need = vc };
                acc.add(kf);
                acc.add(vf);
            }
            const w = acc.finish();
            try cache_fp(self, v, w);
            return .{ .ok = w };
        },
        .record => {
            var acc = FpAcc.init(6, e.n);
            const kids = r.ar.ids.items[e.a .. e.a + e.n * 2];
            for (kids[0..e.n], kids[e.n..]) |nm, vc| {
                const vf = self.fp_cached(vc);
                if (vf.is_zero()) return .{ .need = vc };
                acc.add(try self.str_hash(nm));
                acc.add(vf);
            }
            const w = acc.finish();
            try cache_fp(self, v, w);
            return .{ .ok = w };
        },
        else => return .fallback,
    }
}

const NestedFpRes = enum(u8) { computed, pushed, fallback };

fn try_fp_step_or_push(
    self: *ValuePool,
    v: ValueId,
    stack: *[64]ValueId,
    sp: *usize,
) Error!NestedFpRes {
    assert(v != none);
    assert(sp.* <= stack.len);
    const r = self.read_arena(v);
    const e = r.ar.entries.items[r.idx];
    if (!e.deep) return .fallback;
    switch (e.tag) {
        .int_v => {
            try cache_fp(self, v, int_fp(e.i));
            return .computed;
        },
        .tuple, .set_enum => {
            if (e.tag == .set_enum and e.b != 0) return .fallback;
            const tag_word: u64 = if (e.tag == .tuple) 5 else 7;
            var acc = FpAcc.init(tag_word, e.n);
            const kids = r.ar.ids.items[e.a .. e.a + e.n];
            for (kids, 0..) |c, idx| {
                const kf = self.fp_cached(c);
                if (kf.is_zero()) {
                    return push_uncached_kids(self, kids[idx..], stack, sp);
                }
                acc.add(kf);
            }
            const w = acc.finish();
            try cache_fp(self, v, w);
            return .computed;
        },
        .fcn => return try_fp_fcn_or_push(self, v, r.ar, e, stack, sp),
        .record => return try_fp_record_or_push(self, v, r.ar, e, stack, sp),
        else => return .fallback,
    }
}

inline fn push_uncached_kids(
    self: *const ValuePool,
    kids: []const ValueId,
    stack: *[64]ValueId,
    sp: *usize,
) NestedFpRes {
    assert(kids.len > 0);
    assert(sp.* <= stack.len);
    for (kids) |c| {
        if (self.fp_cached(c).is_zero()) {
            if (sp.* >= stack.len) return .fallback;
            stack[sp.*] = c;
            sp.* += 1;
        }
    }
    return .pushed;
}

fn try_fp_fcn_or_push(
    self: *ValuePool,
    v: ValueId,
    ar: *const Arena,
    e: Entry,
    stack: *[64]ValueId,
    sp: *usize,
) Error!NestedFpRes {
    assert(e.tag == .fcn);
    assert(sp.* <= stack.len);
    var acc = FpAcc.init(8, e.n);
    const kids = ar.ids.items[e.a .. e.a + e.n * 2];
    for (kids[0..e.n], kids[e.n..], 0..) |kc, vc, idx| {
        const kf = self.fp_cached(kc);
        const vf = self.fp_cached(vc);
        if (kf.is_zero() or vf.is_zero()) {
            if (push_uncached_kids(self, kids[idx..e.n], stack, sp) == .fallback) {
                return .fallback;
            }
            return push_uncached_kids(self, kids[e.n + idx ..], stack, sp);
        }
        acc.add(kf);
        acc.add(vf);
    }
    const w = acc.finish();
    try cache_fp(self, v, w);
    return .computed;
}

fn try_fp_record_or_push(
    self: *ValuePool,
    v: ValueId,
    ar: *const Arena,
    e: Entry,
    stack: *[64]ValueId,
    sp: *usize,
) Error!NestedFpRes {
    assert(e.tag == .record);
    assert(sp.* <= stack.len);
    var acc = FpAcc.init(6, e.n);
    const kids = ar.ids.items[e.a .. e.a + e.n * 2];
    for (kids[0..e.n], kids[e.n..], 0..) |nm, vc, idx| {
        const vf = self.fp_cached(vc);
        if (vf.is_zero()) {
            return push_uncached_kids(self, kids[e.n + idx ..], stack, sp);
        }
        acc.add(try self.str_hash(nm));
        acc.add(vf);
    }
    const w = acc.finish();
    try cache_fp(self, v, w);
    return .computed;
}

noinline fn try_fp_nested(self: *ValuePool, v: ValueId, first_need: ValueId) Error!?Fp128 {
    assert(v != none);
    assert(first_need != none);
    assert(self.empty_set != none);
    var stack: [64]ValueId = undefined;
    var sp: usize = 2;
    stack[0] = v;
    stack[1] = first_need;
    while (sp > 0) {
        const x = stack[sp - 1];
        if (!self.fp_cached(x).is_zero()) {
            sp -= 1;
            continue;
        }
        switch (try try_fp_step_or_push(self, x, &stack, &sp)) {
            .computed => sp -= 1,
            .pushed => {},
            .fallback => return null,
        }
    }
    const w = self.fp_cached(v);
    assert(!w.is_zero());
    return w;
}

/// The 128-bit content fingerprint of a value: equal values (`value_eq`) have equal `Fp128`.
pub fn value_fp(self: *ValuePool, v: ValueId) Error!Fp128 {
    assert(v != none);
    const fast = self.fp_cached(v);
    if (!fast.is_zero()) return fast;
    switch (try self.try_fp_direct(v)) {
        .ok => |w| return w,
        .need => |c| if (try try_fp_nested(self, v, c)) |w| return w,
        .fallback => {},
    }
    return value_fp_slow(self, v);
}

noinline fn value_fp_slow(self: *ValuePool, v: ValueId) Error!Fp128 {
    assert(v != none);
    if (!self.get(v).deep) try self.ensure(.deep, v);
    const base = self.fp_stack.items.len;
    defer truncate_list(&self.fp_stack, base);
    try self.fp_stack.append(self.gpa, v);
    while (self.fp_stack.items.len > base) {
        const x = self.fp_stack.items[self.fp_stack.items.len - 1];
        if (!self.fp_cached(x).is_zero()) {
            _ = self.fp_stack.pop();
            continue;
        }
        const pushed = try fp_push_kids(self, x);
        if (pushed) continue;
        const w = try self.fp_compute(x);
        try cache_fp(self, x, w);
        _ = self.fp_stack.pop();
    }
    const w = self.fp_cached(v);
    assert(!w.is_zero());
    return w;
}

pub inline fn fp_cached(self: *const ValuePool, x: ValueId) Fp128 {
    assert(x != none);
    const r = self.read_arena(x);
    assert(r.idx < r.ar.fps.items.len);
    const fp = r.ar.fps.items[r.idx];
    if (!fp.is_zero() or !self.is_readonly_id(x)) return fp;
    return self.worker_fps.get(x) orelse .zero;
}

fn fp_target(self: *ValuePool, x: ValueId) Error!ValueId {
    assert(x != none);
    assert(self.empty_set != none);
    const e = self.get(x);
    if (e.tag == .set_enum and e.b != 0) return self.enum_for_core(x);
    if (!is_set_tag(e.tag) or e.tag == .set_enum or e.tag == .interval) return x;
    if (!e.fin) {
        return self.fail_value(
            "Attempted to compute the fingerprint of the non-enumerable set ",
            x,
            ".",
        );
    }
    return self.enum_for_core(x);
}

fn fp_push_kids(self: *ValuePool, x: ValueId) Error!bool {
    assert(x != none);
    assert(self.fp_stack.items.len > 0);
    const t = try fp_target(self, x);
    const e = self.get(t);
    if (t != x) {
        if (!self.fp_cached(t).is_zero()) return false;
        try self.fp_stack.append(self.gpa, t);
        return true;
    }
    if (e.tag == .lazy_fcn or e.tag == .filter_set) return false;
    if (!has_kids(e.tag)) return false;
    const r = value_kid_range(e);
    const kids = self.kids_slice(t)[r[0]..r[1]];
    var pushed = false;
    for (kids) |c| {
        if (self.fp_cached(c).is_zero()) {
            try self.fp_stack.append(self.gpa, c);
            pushed = true;
        }
    }
    return pushed;
}

pub fn fp_compute(self: *ValuePool, x: ValueId) Error!Fp128 {
    assert(x != none);
    assert(self.empty_set != none);
    const t = try fp_target(self, x);
    if (t != x) return self.fp_cached(t);
    const e = self.get(x);
    return switch (e.tag) {
        .int_v => int_fp(e.i),
        .bool_v => if (e.i != 0)
            .{ .lo = 3, .hi = 0xB7E1_5162_8AED_2A6B }
        else
            .{ .lo = 2, .hi = 0x9E37_79B9_7F4A_7C15 },
        .str_v => blk: {
            const sh = try self.str_hash(e.a);
            break :blk .{
                .lo = (std.math.rotl(u64, sh.lo, 5) ^ 4) | 1,
                .hi = (std.math.rotl(u64, sh.hi, 7) ^ 0x24) | 1,
            };
        },
        .model_v => blk: {
            const sh = try self.str_hash(e.a);
            break :blk .{
                .lo = (std.math.rotl(u64, sh.lo, 11) ^ 9) | 1,
                .hi = (std.math.rotl(u64, sh.hi, 13) ^ 0x59) | 1,
            };
        },
        .tuple => fp_seq(self, x, 5, 0, e.n),
        .set_enum => fp_seq(self, x, 7, 0, e.n),
        .fcn => fp_seq(self, x, 8, 0, e.n * 2),
        .record => fp_record(self, x),
        .interval => fp_interval(self, x),
        .undef => self.fail("Attempted to compute the fingerprint of an undefined value.", .{}),
        else => self.fail(
            "Attempted to fingerprint a non-value (operator or lazy function).",
            .{},
        ),
    };
}

fn fp_seq(self: *ValuePool, x: ValueId, tag_word: u64, start: u32, count: u32) Error!Fp128 {
    assert(x != none);
    const e = self.get(x);
    assert(start + count <= kid_slots(e));
    var acc = FpAcc.init(tag_word, e.n);
    const kids = self.kids_slice(x);
    if (e.tag == .fcn) {
        for (kids[0..e.n], kids[e.n .. e.n * 2]) |kc, vc| {
            acc.add(self.fp_cached(kc));
            acc.add(self.fp_cached(vc));
        }
    } else {
        for (kids[start .. start + count]) |c| acc.add(self.fp_cached(c));
    }
    return acc.finish();
}

fn fp_record(self: *ValuePool, x: ValueId) Error!Fp128 {
    assert(x != none);
    const e = self.get(x);
    assert(e.tag == .record);
    var acc = FpAcc.init(6, e.n);
    const kids = self.kids_slice(x);
    for (kids[0..e.n], kids[e.n .. e.n * 2]) |nm, vc| {
        acc.add(try self.str_hash(nm));
        acc.add(self.fp_cached(vc));
    }
    return acc.finish();
}

fn fp_interval(self: *ValuePool, x: ValueId) Error!Fp128 {
    assert(x != none);
    assert(self.get(x).tag == .interval);
    const lo_v = self.get(x).i;
    const hi_v = self.interval_hi(x);
    const n: i64 = @max(0, hi_v - lo_v + 1);
    if (@as(u64, @intCast(n)) > interval_enum_max) {
        return self.fail(
            "Attempted to fingerprint the interval {d}..{d}; this is too large.",
            .{ lo_v, hi_v },
        );
    }
    var acc = FpAcc.init(7, @intCast(n));
    var v = lo_v;
    while (v <= hi_v) : (v += 1) acc.add(int_fp(v));
    return acc.finish();
}
