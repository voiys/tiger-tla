//! Flat value arenas for the general TLA+ engine.
//!
//! Every value lives in one of two append-only arenas and is named by a 32-bit `ValueId`:
//! - the permanent arena (bit 31 clear) holds constants, stored states and their parts.
//!   Values copied in through `promote` are hash-consed, so stored states share their
//!   unchanged parts.
//! - the scratch arena (bit 31 set) holds everything built while one state is expanded. It is reset
//!   as a whole (`reset_scratch`), so evaluation never frees individual values.
//! A permanent value never refers to a scratch value.
//!
//! Functions are kept canonical (domain 1..n is a tuple, a non-empty all-string domain is a record,
//! anything else a sorted `fcn`). Enumerated sets are sorted and duplicate-free under TLC's total
//! order (`value_cmp`). Lazy sets keep their structure and are enumerated on demand by the
//! iterative `ensure` driver, which caches the enumeration next to the lazy entry.
//!
//! No function in this file recurses: every walk over a value uses an explicit stack.
const std = @import("std");
const builtin = @import("builtin");
const assert = std.debug.assert;
const intern = @import("intern.zig");

/// Truncates `list` to `new_len` without ReleaseSafe dead-tail `0xAA` poison memsets.
pub inline fn truncate_list(list: anytype, new_len: usize) void {
    assert(new_len <= list.items.len);
    assert(list.items.len <= list.capacity);
    if (builtin.mode == .Debug) {
        list.shrinkRetainingCapacity(new_len);
    } else {
        list.items.len = new_len;
    }
}

pub const StrId = intern.StrId;
pub const ValueId = u32;
pub const none: ValueId = intern.invalid_id;
pub const scratch_bit: u32 = 1 << 31;
pub const arena_entries_max: u32 = scratch_bit - 2;
pub const tlc_int_min: i64 = -2147483648;
pub const tlc_int_max: i64 = 2147483647;
pub const small_int_min: i64 = -1024;
pub const small_int_max: i64 = 1024;
pub const subset_enum_max: u32 = 26;
pub const fcn_set_enum_max: u64 = 50_000_000;
pub const product_enum_max: u64 = 50_000_000;
pub const interval_enum_max: u64 = 50_000_000;

const small_int_count: u32 = @intCast(small_int_max - small_int_min + 1);

comptime {
    assert(small_int_min < 0);
    assert(small_int_max > 0);
    assert(scratch_bit == 0x8000_0000);
    assert(@sizeOf(Entry) <= 24);
}

pub const Error = error{ EvalFailed, OutOfMemory };

pub const Tag = enum(u8) {
    undef,
    bool_v,
    int_v,
    str_v,
    model_v,
    tuple,
    record,
    fcn,
    set_enum,
    interval,
    subset,
    fcn_set,
    rec_set,
    cross,
    seq_set,
    k_subset,
    cup,
    cap,
    diff,
    union_set,
    filter_set,
    inf_nat,
    inf_int,
    inf_real,
    inf_string,
    any_set,
    lazy_fcn,
};

/// One arena slot. Field meaning depends on the tag:
/// bool/int: `i`. str/model: `a` = StrId. tuple/set_enum/cross/union_set: `n` kids at `a`.
/// record: `n` names then `n` values at `a`. fcn: `n` domain values then `n` values at `a`.
/// rec_set: `n` names then `n` sets at `a`. interval: `i` = lo, `a`/`b` = hi (low/high halves).
/// subset/seq_set: `a` = base. fcn_set: `a` = domain, `b` = range. k_subset: `a` = base, `b` = k.
/// cup/cap/diff: `a`, `b`. filter_set: `a` = base, `b` = evaluator handle.
/// lazy_fcn: `n` override keys then `n` values at `a`, `b` = evaluator handle.
/// Structured lazy sets keep their known size in `i` (-1 when unknown).
pub const Entry = struct {
    tag: Tag,
    /// Every enumerable lazy set reachable from this value has a cached enumeration.
    deep: bool = false,
    /// Membership tests against this set need no further preparation.
    prep: bool = false,
    /// The set is enumerable (always true for non-sets).
    fin: bool = true,
    n: u32 = 0,
    a: u32 = 0,
    b: u32 = 0,
    i: i64 = 0,
};

pub const Where = enum(u1) { perm = 0, scratch = 1 };

pub const Fp128 = struct {
    lo: u64 = 0,
    hi: u64 = 0,

    pub const zero: Fp128 = .{ .lo = 0, .hi = 0 };

    pub fn is_zero(self: Fp128) bool {
        const res = (self.lo | self.hi) == 0;
        assert(res == (self.lo == 0 and self.hi == 0));
        return res;
    }

    pub fn eql(a: Fp128, b: Fp128) bool {
        const eq = a.lo == b.lo and a.hi == b.hi;
        assert(eq == (((a.lo ^ b.lo) | (a.hi ^ b.hi)) == 0));
        return eq;
    }

    pub fn fold64(self: Fp128) u64 {
        assert(@bitSizeOf(u64) == 64);
        assert(@sizeOf(Fp128) == 16);
        return self.lo ^ std.math.rotl(u64, self.hi, 31);
    }
};

pub const Arena = struct {
    entries: std.ArrayList(Entry) = .empty,
    ids: std.ArrayList(u32) = .empty,
    fps: std.ArrayList(Fp128) = .empty,
    enums: std.ArrayList(ValueId) = .empty,

    pub fn deinit(self: *Arena, gpa: std.mem.Allocator) void {
        assert(self.entries.items.len == self.fps.items.len);
        assert(self.entries.items.len == self.enums.items.len);
        self.entries.deinit(gpa);
        self.ids.deinit(gpa);
        self.fps.deinit(gpa);
        self.enums.deinit(gpa);
    }

    pub fn reset(self: *Arena) void {
        assert(self.entries.items.len == self.fps.items.len);
        assert(self.entries.items.len == self.enums.items.len);
        truncate_list(&self.entries, 0);
        truncate_list(&self.ids, 0);
        truncate_list(&self.fps, 0);
        truncate_list(&self.enums, 0);
    }
};

pub const Task = enum(u32) { deep, prep };

const Tok = enum(u32) {
    lbrace,
    rbrace,
    comma,
    ltup,
    rtup,
    lbrack,
    rbrack,
    maps,
    lparen,
    rparen,
    atat,
    colon_gt,
    arrow,
    subset_kw,
    seq_kw,
    times,
    colon,
    ksubset_kw,
    ksubset_mid,
    cup_kw,
    cap_kw,
    diff_kw,
    union_kw,
    filter_kw,
    lazy_kw,
};

const tok_text = [_][]const u8{
    "{",
    "}",
    ", ",
    "<<",
    ">>",
    "[",
    "]",
    " |-> ",
    "(",
    ")",
    " @@ ",
    " :> ",
    " -> ",
    "SUBSET ",
    "Seq(",
    " \\X ",
    ": ",
    "{s \\in SUBSET (",
    ") : Cardinality(s) = ",
    " \\cup ",
    " \\cap ",
    " \\ ",
    "UNION ",
    "{x \\in ",
    "<lazy function>",
};

comptime {
    assert(tok_text.len == @typeInfo(Tok).@"enum".fields.len);
}

const FmtKind = enum(u32) { val, tok, field, int };

/// Flat open-addressed hash map with O(1) epoch-stamped reset (zero `@memset` on clear).
pub noinline fn EpochMap(comptime K: type, comptime V: type) type {
    return struct {
        const Self = @This();
        const Slot = struct {
            key: K = undefined,
            val: V = undefined,
            epoch: u32 = 0,
        };

        pub const EntryItem = struct {
            key: K,
            val: V,
        };

        pub const Iterator = struct {
            slots: []const Slot,
            epoch: u32,
            idx: usize = 0,

            pub fn next(self: *Iterator) ?EntryItem {
                assert(self.epoch != 0);
                assert(self.idx <= self.slots.len);
                while (self.idx < self.slots.len) {
                    const s = self.slots[self.idx];
                    self.idx += 1;
                    if (s.epoch == self.epoch) return .{ .key = s.key, .val = s.val };
                }
                return null;
            }
        };

        slots: []Slot = &.{},
        epoch: u32 = 1,
        len: u32 = 0,

        pub const empty: Self = .{};

        pub fn deinit(self: *Self, gpa: std.mem.Allocator) void {
            assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
            assert(self.len <= self.slots.len);
            if (self.slots.len > 0) gpa.free(self.slots);
            self.* = .empty;
        }

        pub fn clear(self: *Self) void {
            assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
            assert(self.len <= self.slots.len);
            if (self.len == 0) return;
            self.len = 0;
            if (self.epoch == std.math.maxInt(u32)) {
                for (self.slots) |*s| s.epoch = 0;
                self.epoch = 1;
            } else {
                self.epoch += 1;
            }
        }

        pub fn count(self: *const Self) u32 {
            assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
            assert(self.len <= self.slots.len);
            return self.len;
        }

        pub fn iterator(self: *const Self) Iterator {
            assert(self.epoch != 0);
            assert(self.len <= self.slots.len);
            return .{ .slots = self.slots, .epoch = self.epoch };
        }

        fn slot_index(key: K, mask: usize) usize {
            assert(mask >= 15);
            assert((mask & (mask + 1)) == 0);
            var h: u64 = 0x9E37_79B9_7F4A_7C15;
            switch (@typeInfo(K)) {
                .int => h = @as(u64, @intCast(key)),
                .@"struct" => |st| {
                    inline for (st.fields) |fld| {
                        const fv: u64 = @intCast(@field(key, fld.name));
                        h = (h ^ fv) *% 0xBF58_476D_1CE4_E5B9;
                        h ^= h >> 27;
                    }
                },
                else => @compileError("EpochMap requires integer or integer-field struct key"),
            }
            h ^= h >> 30;
            h *%= 0xBF58_476D_1CE4_E5B9;
            h ^= h >> 27;
            return @intCast(h & mask);
        }

        pub fn get(self: *const Self, key: K) ?V {
            assert(self.epoch != 0);
            assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
            if (self.len == 0) return null;
            const mask = self.slots.len - 1;
            var i = slot_index(key, mask);
            var probes: usize = 0;
            while (probes < self.slots.len) : (probes += 1) {
                const s = self.slots[i];
                if (s.epoch != self.epoch) return null;
                if (std.meta.eql(s.key, key)) return s.val;
                i = (i + 1) & mask;
            }
            return null;
        }

        pub fn contains(self: *const Self, key: K) bool {
            assert(self.epoch != 0);
            assert(self.len <= self.slots.len);
            return self.get(key) != null;
        }

        pub fn put(self: *Self, gpa: std.mem.Allocator, key: K, val: V) error{OutOfMemory}!void {
            assert(self.epoch != 0);
            assert(self.len <= self.slots.len);
            if (self.slots.len == 0 or (@as(usize, self.len) + 1) * 5 > self.slots.len * 3) {
                try self.grow(gpa);
            }
            const mask = self.slots.len - 1;
            var i = slot_index(key, mask);
            var probes: usize = 0;
            while (probes < self.slots.len) : (probes += 1) {
                const s = &self.slots[i];
                if (s.epoch != self.epoch) {
                    s.* = .{ .key = key, .val = val, .epoch = self.epoch };
                    self.len += 1;
                    return;
                }
                if (std.meta.eql(s.key, key)) {
                    s.val = val;
                    return;
                }
                i = (i + 1) & mask;
            }
            unreachable;
        }

        fn grow(self: *Self, gpa: std.mem.Allocator) error{OutOfMemory}!void {
            assert(self.slots.len == 0 or std.math.isPowerOfTwo(self.slots.len));
            assert(self.len <= self.slots.len);
            const new_cap: usize = if (self.slots.len == 0) 16 else self.slots.len * 2;
            const new_slots = try gpa.alloc(Slot, new_cap);
            for (new_slots) |*s| s.epoch = 0;
            const mask = new_cap - 1;
            var copied: u32 = 0;
            for (self.slots) |old| {
                if (old.epoch != self.epoch) continue;
                var i = slot_index(old.key, mask);
                while (new_slots[i].epoch != 0) i = (i + 1) & mask;
                new_slots[i] = .{ .key = old.key, .val = old.val, .epoch = 1 };
                copied += 1;
            }
            assert(copied == self.len);
            if (self.slots.len > 0) gpa.free(self.slots);
            self.slots = new_slots;
            self.epoch = 1;
        }
    };
}

pub const MonoKind = enum(u8) { none, le, lt, ge, gt };

pub const IntPrune = struct {
    active: bool = false,
    mono: MonoKind = .none,
    has_sum: bool = false,
    sum_lo: i64 = std.math.minInt(i64),
    sum_hi: i64 = std.math.maxInt(i64),
};

/// Explicit-stack streaming cursor emitting elements of lazy structured sets in exact TLC
/// canonical order without materializing the full product/powerset/function-set.
pub const ProductCursor = struct {
    pub const Kind = enum(u8) {
        empty,
        single_empty_tuple,
        interval,
        subset,
        cross,
        rec_set,
        fcn_set,
        int_pruned,
    };

    kind: Kind = .empty,
    done: bool = true,
    a: ValueId = none,
    b: ValueId = none,
    lo: i64 = 0,
    hi: i64 = 0,
    cur: i64 = 0,
    n: u32 = 0,
    k: u32 = 0,
    max_k: u32 = 0,
    range_is_intv: bool = false,
    range_lo: i64 = 0,
    range_n: u32 = 0,
    prune: IntPrune = .{},
    comps: std.ArrayList(ValueId) = .empty,
    comp_is_intv: std.ArrayList(bool) = .empty,
    comp_lo: std.ArrayList(i64) = .empty,
    sizes: std.ArrayList(u32) = .empty,
    names: std.ArrayList(StrId) = .empty,
    idx: std.ArrayList(u32) = .empty,
    vals: std.ArrayList(ValueId) = .empty,
    iv: std.ArrayList(i64) = .empty,
    ihi: std.ArrayList(i64) = .empty,
    ipsum: std.ArrayList(i64) = .empty,

    pub fn deinit(self: *ProductCursor, gpa: std.mem.Allocator) void {
        assert(self.iv.items.len == self.ihi.items.len);
        assert(self.iv.items.len == self.ipsum.items.len);
        inline for (.{
            &self.comps, &self.comp_is_intv, &self.comp_lo, &self.sizes,
            &self.names, &self.idx,          &self.vals,    &self.iv,
            &self.ihi,   &self.ipsum,
        }) |list| list.deinit(gpa);
        self.* = .{};
    }

    pub fn init(
        p: *ValuePool,
        s: ValueId,
        range_override: ValueId,
        prune: IntPrune,
    ) Error!ProductCursor {
        assert(s != none);
        assert(p.is_set(s));
        var c: ProductCursor = .{};
        errdefer c.deinit(p.gpa);
        const e = p.get(s);
        switch (e.tag) {
            .interval => try c.init_interval(p, s),
            .subset => try c.init_subset(p, e.a, 0, null),
            .k_subset => try c.init_subset(p, e.a, e.b, e.b),
            .cross, .rec_set => try c.init_product(p, s, prune),
            .fcn_set => try c.init_fcn_set(p, s, range_override, prune),
            else => return p.fail("Internal error: non-streamable set tag.", .{}),
        }
        return c;
    }

    fn init_interval(self: *ProductCursor, p: *const ValuePool, s: ValueId) Error!void {
        assert(p.get(s).tag == .interval);
        assert(self.done);
        const lo = p.get(s).i;
        const hi = p.interval_hi(s);
        if (hi < lo) return;
        self.kind = .interval;
        self.lo = lo;
        self.hi = hi;
        self.cur = lo;
        self.done = false;
    }

    fn init_subset(
        self: *ProductCursor,
        p: *ValuePool,
        base: ValueId,
        min_k: u32,
        max_k_opt: ?u32,
    ) Error!void {
        assert(base != none);
        assert(self.done);
        const c = try p.elems(base);
        const n = p.get(c).n;
        const max_k = max_k_opt orelse n;
        if (min_k > n or min_k > max_k) return;
        self.kind = .subset;
        self.a = c;
        self.n = n;
        self.k = min_k;
        self.max_k = @min(max_k, n);
        try self.idx.resize(p.gpa, min_k);
        try self.vals.ensureTotalCapacity(p.gpa, self.max_k);
        var j: u32 = 0;
        while (j < min_k) : (j += 1) self.idx.items[j] = j;
        self.done = false;
    }

    fn init_product(
        self: *ProductCursor,
        p: *ValuePool,
        s: ValueId,
        prune: IntPrune,
    ) Error!void {
        const e = p.get(s);
        assert(e.tag == .cross or e.tag == .rec_set);
        assert(self.done);
        if (e.i == 0) return;
        const comps = e.n;
        const off: u32 = if (e.tag == .rec_set) e.n else 0;
        if (e.tag == .cross and prune.active and comps >= 1 and comps <= 64) {
            if (try self.try_init_pruned_cross(p, s, comps, prune)) return;
        }
        try self.comps.ensureTotalCapacity(p.gpa, comps);
        try self.comp_is_intv.ensureTotalCapacity(p.gpa, comps);
        try self.comp_lo.ensureTotalCapacity(p.gpa, comps);
        try self.sizes.ensureTotalCapacity(p.gpa, comps);
        var k: u32 = 0;
        while (k < comps) : (k += 1) {
            const fac = p.kid(s, off + k);
            if (p.get(fac).tag == .interval) {
                const lo = p.get(fac).i;
                const hi = p.interval_hi(fac);
                if (hi < lo) return;
                const span = @as(u64, @intCast(hi - lo)) + 1;
                if (span > std.math.maxInt(u32)) return p.fail(
                    "Attempted to enumerate the interval {d}..{d}; this is too large.",
                    .{ lo, hi },
                );
                self.comps.appendAssumeCapacity(fac);
                self.comp_is_intv.appendAssumeCapacity(true);
                self.comp_lo.appendAssumeCapacity(lo);
                self.sizes.appendAssumeCapacity(@intCast(span));
            } else {
                const ce = try p.elems(fac);
                const sz = p.get(ce).n;
                if (sz == 0) return;
                self.comps.appendAssumeCapacity(ce);
                self.comp_is_intv.appendAssumeCapacity(false);
                self.comp_lo.appendAssumeCapacity(0);
                self.sizes.appendAssumeCapacity(sz);
            }
        }
        if (e.tag == .rec_set) {
            try self.names.ensureTotalCapacity(p.gpa, comps);
            k = 0;
            while (k < comps) : (k += 1) self.names.appendAssumeCapacity(p.kid(s, k));
        }
        try self.idx.resize(p.gpa, comps);
        @memset(self.idx.items, 0);
        try self.vals.ensureTotalCapacity(p.gpa, comps);
        self.kind = if (e.tag == .rec_set) .rec_set else .cross;
        self.n = comps;
        self.done = false;
    }

    fn try_init_pruned_cross(
        self: *ProductCursor,
        p: *const ValuePool,
        s: ValueId,
        comps: u32,
        prune: IntPrune,
    ) Error!bool {
        assert(comps >= 1 and comps <= 64);
        assert(prune.active);
        const first = p.kid(s, 0);
        if (p.get(first).tag != .interval) return false;
        const lo = p.get(first).i;
        const hi = p.interval_hi(first);
        if (hi < lo or lo < tlc_int_min or hi > tlc_int_max) return false;
        var k: u32 = 1;
        while (k < comps) : (k += 1) {
            const fac = p.kid(s, k);
            if (p.get(fac).tag != .interval) return false;
            if (p.get(fac).i != lo or p.interval_hi(fac) != hi) return false;
        }
        try self.init_int_pruned(p.gpa, comps, lo, hi, prune);
        return true;
    }

    fn init_fcn_set(
        self: *ProductCursor,
        p: *ValuePool,
        s: ValueId,
        range_override: ValueId,
        prune: IntPrune,
    ) Error!void {
        const e = p.get(s);
        assert(e.tag == .fcn_set);
        assert(self.done);
        if (e.i == 0) return;
        const dom = try p.elems(e.a);
        const n = p.get(dom).n;
        if (n == 0) {
            self.kind = .single_empty_tuple;
            self.done = false;
            return;
        }
        const rng = if (range_override != none) range_override else e.b;
        if (prune.active and n <= 64 and p.get(rng).tag == .interval and
            p.is_one_to_n(p.set_kids_slice(dom)))
        {
            const lo = p.get(rng).i;
            const hi = p.interval_hi(rng);
            if (hi < lo) return;
            if (lo >= tlc_int_min and hi <= tlc_int_max) {
                try self.init_int_pruned(p.gpa, n, lo, hi, prune);
                return;
            }
        }
        if (p.get(rng).tag == .interval) {
            const lo = p.get(rng).i;
            const hi = p.interval_hi(rng);
            if (hi < lo) return;
            const span = @as(u64, @intCast(hi - lo)) + 1;
            if (span > std.math.maxInt(u32)) return p.fail(
                "Attempted to enumerate the interval {d}..{d}; this is too large.",
                .{ lo, hi },
            );
            self.range_is_intv = true;
            self.range_lo = lo;
            self.range_n = @intCast(span);
        } else {
            const re = try p.elems(rng);
            const m = p.get(re).n;
            if (m == 0) return;
            self.b = re;
            self.range_n = m;
        }
        try self.comps.ensureTotalCapacity(p.gpa, n);
        var k: u32 = 0;
        while (k < n) : (k += 1) self.comps.appendAssumeCapacity(p.kid(dom, k));
        try self.idx.resize(p.gpa, n);
        @memset(self.idx.items, 0);
        try self.vals.ensureTotalCapacity(p.gpa, n);
        self.kind = .fcn_set;
        self.n = n;
        self.done = false;
    }

    fn init_int_pruned(
        self: *ProductCursor,
        gpa: std.mem.Allocator,
        n: u32,
        lo: i64,
        hi: i64,
        prune: IntPrune,
    ) Error!void {
        assert(n >= 1 and n <= 64);
        assert(lo <= hi);
        try self.iv.resize(gpa, n);
        try self.ihi.resize(gpa, n);
        try self.ipsum.resize(gpa, n);
        try self.vals.ensureTotalCapacity(gpa, n);
        self.kind = .int_pruned;
        self.n = n;
        self.lo = lo;
        self.hi = hi;
        self.prune = prune;
        self.done = false;
        _ = self.int_pruned_descend(0);
    }

    pub fn next(self: *ProductCursor, p: *ValuePool) Error!?ValueId {
        assert(p.consistent());
        assert(self.iv.items.len == self.ihi.items.len);
        if (self.done) return null;
        return switch (self.kind) {
            .empty => null,
            .single_empty_tuple => blk: {
                self.done = true;
                break :blk p.empty_tuple;
            },
            .interval => try self.next_interval(p),
            .subset => try self.next_subset(p),
            .cross, .rec_set => try self.next_product(p),
            .fcn_set => try self.next_fcn(p),
            .int_pruned => try self.next_int_pruned(p),
        };
    }

    fn next_interval(self: *ProductCursor, p: *ValuePool) Error!ValueId {
        assert(self.kind == .interval);
        assert(self.cur <= self.hi);
        const v = try p.mk_int(self.cur);
        if (self.cur == self.hi) {
            self.done = true;
        } else {
            self.cur += 1;
        }
        return v;
    }

    fn next_subset(self: *ProductCursor, p: *ValuePool) Error!ValueId {
        assert(self.kind == .subset);
        assert(self.idx.items.len == self.k);
        self.vals.clearRetainingCapacity();
        for (self.idx.items) |ix| self.vals.appendAssumeCapacity(p.kid(self.a, ix));
        const v = if (self.k == 0)
            p.empty_set
        else
            try p.mk_set_filtered(self.vals.items);
        var i: u32 = self.k;
        var advanced = false;
        while (i > 0) {
            i -= 1;
            if (self.idx.items[i] < self.n - self.k + i) {
                self.idx.items[i] += 1;
                var m = i + 1;
                while (m < self.k) : (m += 1) {
                    self.idx.items[m] = self.idx.items[m - 1] + 1;
                }
                advanced = true;
                break;
            }
        }
        if (!advanced) {
            if (self.k < self.max_k) {
                self.k += 1;
                try self.idx.resize(p.gpa, self.k);
                var j: u32 = 0;
                while (j < self.k) : (j += 1) self.idx.items[j] = j;
            } else {
                self.done = true;
            }
        }
        return v;
    }

    fn next_product(self: *ProductCursor, p: *ValuePool) Error!ValueId {
        assert(self.kind == .cross or self.kind == .rec_set);
        assert(self.idx.items.len == self.n);
        self.vals.clearRetainingCapacity();
        var j: u32 = 0;
        while (j < self.n) : (j += 1) {
            const ix = self.idx.items[j];
            const elem = if (self.comp_is_intv.items[j])
                try p.mk_int(self.comp_lo.items[j] + @as(i64, ix))
            else
                p.kid(self.comps.items[j], ix);
            self.vals.appendAssumeCapacity(elem);
        }
        const v = if (self.kind == .rec_set)
            try p.mk_record_sorted(.scratch, self.names.items, self.vals.items)
        else
            try p.mk_tuple(self.vals.items);
        if (!ValuePool.odometer_step_sizes(self.idx.items, self.sizes.items)) {
            self.done = true;
        }
        return v;
    }

    fn next_fcn(self: *ProductCursor, p: *ValuePool) Error!ValueId {
        assert(self.kind == .fcn_set);
        assert(self.idx.items.len == self.n);
        self.vals.clearRetainingCapacity();
        for (self.idx.items) |ix| {
            const elem = if (self.range_is_intv)
                try p.mk_int(self.range_lo + @as(i64, ix))
            else
                p.kid(self.b, ix);
            self.vals.appendAssumeCapacity(elem);
        }
        const v = try p.mk_fcn_sorted(.scratch, self.comps.items, self.vals.items);
        if (!ValuePool.odometer_step(self.idx.items, self.range_n)) {
            self.done = true;
        }
        return v;
    }

    fn next_int_pruned(self: *ProductCursor, p: *ValuePool) Error!ValueId {
        assert(self.kind == .int_pruned);
        assert(self.iv.items.len == self.n);
        self.vals.clearRetainingCapacity();
        for (self.iv.items) |x| self.vals.appendAssumeCapacity(try p.mk_int(x));
        const v = try p.mk_tuple(self.vals.items);
        self.int_pruned_advance();
        return v;
    }

    fn int_bounds(self: *const ProductCursor, pos: u32, psum: i64) struct { lo: i64, hi: i64 } {
        assert(pos < self.n);
        assert(self.lo <= self.hi);
        var a: i128 = self.lo;
        var b: i128 = self.hi;
        if (pos > 0) {
            const prev: i128 = self.iv.items[pos - 1];
            switch (self.prune.mono) {
                .none => {},
                .le => a = @max(a, prev),
                .lt => a = @max(a, prev + 1),
                .ge => b = @min(b, prev),
                .gt => b = @min(b, prev - 1),
            }
        }
        if (self.prune.has_sum and a <= b) {
            const r: i128 = @intCast(self.n - 1 - pos);
            const s_lo: i128 = @as(i128, self.prune.sum_lo) - psum;
            const s_hi: i128 = @as(i128, self.prune.sum_hi) - psum;
            const lo128: i128 = self.lo;
            const hi128: i128 = self.hi;
            const tri = @divExact(r * (r + 1), 2);
            const tri_m = @divExact(r * (r - 1), 2);
            switch (self.prune.mono) {
                .none => {
                    a = @max(a, s_lo - r * hi128);
                    b = @min(b, s_hi - r * lo128);
                },
                .le => {
                    a = @max(a, s_lo - r * hi128);
                    b = @min(b, @divFloor(s_hi, r + 1));
                },
                .lt => {
                    a = @max(a, s_lo - (r * hi128 - tri_m));
                    b = @min(b, @divFloor(s_hi - tri, r + 1));
                },
                .ge => {
                    a = @max(a, -@divFloor(-s_lo, r + 1));
                    b = @min(b, s_hi - r * lo128);
                },
                .gt => {
                    a = @max(a, -@divFloor(-(s_lo + tri), r + 1));
                    b = @min(b, s_hi - (r * lo128 + tri_m));
                },
            }
        }
        if (a > b) return .{ .lo = 1, .hi = 0 };
        return .{ .lo = @intCast(a), .hi = @intCast(b) };
    }

    fn int_pruned_descend(self: *ProductCursor, start_pos: u32) bool {
        assert(start_pos < self.n);
        assert(self.iv.items.len == self.n);
        var pos: usize = start_pos;
        var steps: u64 = 0;
        while (steps < 1 << 40) : (steps += 1) {
            const psum: i64 = if (pos == 0) 0 else self.ipsum.items[pos - 1];
            const bnd = self.int_bounds(@intCast(pos), psum);
            if (bnd.lo <= bnd.hi) {
                self.iv.items[pos] = bnd.lo;
                self.ihi.items[pos] = bnd.hi;
                self.ipsum.items[pos] = psum + bnd.lo;
                if (pos + 1 == self.n) return true;
                pos += 1;
                continue;
            }
            var found = false;
            while (pos > 0) {
                pos -= 1;
                if (self.iv.items[pos] < self.ihi.items[pos]) {
                    self.iv.items[pos] += 1;
                    const prev_sum: i64 = if (pos == 0) 0 else self.ipsum.items[pos - 1];
                    self.ipsum.items[pos] = prev_sum + self.iv.items[pos];
                    pos += 1;
                    found = true;
                    break;
                }
            }
            if (!found) {
                self.done = true;
                return false;
            }
        }
        unreachable;
    }

    fn int_pruned_advance(self: *ProductCursor) void {
        assert(self.n >= 1);
        assert(self.iv.items.len == self.n);
        var pos: usize = self.n;
        while (pos > 0) {
            pos -= 1;
            if (self.iv.items[pos] < self.ihi.items[pos]) {
                self.iv.items[pos] += 1;
                const prev_sum: i64 = if (pos == 0) 0 else self.ipsum.items[pos - 1];
                self.ipsum.items[pos] = prev_sum + self.iv.items[pos];
                if (pos + 1 == self.n) return;
                _ = self.int_pruned_descend(@intCast(pos + 1));
                return;
            }
        }
        self.done = true;
    }
};

pub const ValuePool = struct {
    gpa: std.mem.Allocator,
    strings: *intern.StringPool,
    arenas: [2]Arena,
    buckets: std.ArrayList(u32),
    bucket_used: u32,
    small_ints: std.ArrayList(ValueId),
    str_vals: std.ArrayList(ValueId),
    model_vals: std.ArrayList(ValueId),
    str_hashes: std.ArrayList(Fp128),
    bool_ids: [2]ValueId,
    inf_ids: [5]ValueId,
    empty_tuple: ValueId,
    empty_set: ValueId,
    err_msg: std.ArrayList(u8),
    cmp_stack: std.ArrayList(u32),
    eq_stack: std.ArrayList(u32),
    mem_stack: std.ArrayList(u32),
    ens_stack: std.ArrayList(u32),
    fp_stack: std.ArrayList(u32),
    fmt_stack: std.ArrayList(u32),
    pro_stack: std.ArrayList(u32),
    pro_map: EpochMap(u32, u32),
    sort_tmp: std.ArrayList(u32),
    sort_buf: std.ArrayList(u32),
    gen_idx: std.ArrayList(u32),
    gen_kids: std.ArrayList(u32),
    mat_out: std.ArrayList(u32),
    kid_buf: std.ArrayList(u32),
    set_scratch: std.ArrayList(ValueId),
    /// Non-null only on parallel worker clones; points read-only to the master permanent arena.
    shared_perm: ?*const Arena = null,
    /// Optional read-only current-level frontier arena shared by parallel workers.
    shared_curr: ?*const Arena = null,
    /// Number of entries in `shared_curr` (0 when no shared frontier arena is bound).
    curr_entries: u32 = 0,
    /// Read-only view of master's `small_ints` for worker pools.
    small_ints_ro: []const ValueId = &.{},
    /// Worker-local caches avoiding any writes into read-only `shared_perm` / `shared_curr`.
    worker_enums: EpochMap(ValueId, ValueId) = .empty,
    worker_fps: EpochMap(ValueId, Fp128) = .empty,
    worker_flags: EpochMap(ValueId, u8) = .empty,
    /// Set if a parallel worker needs to intern a new string (triggers serial level fallback).
    need_serial: bool = false,
    /// Optional cap on set materialization size during speculative compilation (0 = unlimited).
    enum_cap: u32 = 0,

    pub fn init_in_place(
        target: *ValuePool,
        gpa: std.mem.Allocator,
        strings: *intern.StringPool,
    ) !void {
        assert(strings.buckets.items.len == @as(usize, strings.mask) + 1);
        target.* = .{
            .gpa = gpa,
            .strings = strings,
            .arenas = .{ .{}, .{} },
            .buckets = .empty,
            .bucket_used = 0,
            .small_ints = .empty,
            .str_vals = .empty,
            .model_vals = .empty,
            .str_hashes = .empty,
            .bool_ids = .{ none, none },
            .inf_ids = .{ none, none, none, none, none },
            .empty_tuple = none,
            .empty_set = none,
            .err_msg = .empty,
            .cmp_stack = .empty,
            .eq_stack = .empty,
            .mem_stack = .empty,
            .ens_stack = .empty,
            .fp_stack = .empty,
            .fmt_stack = .empty,
            .pro_stack = .empty,
            .pro_map = .empty,
            .sort_tmp = .empty,
            .sort_buf = .empty,
            .gen_idx = .empty,
            .gen_kids = .empty,
            .mat_out = .empty,
            .kid_buf = .empty,
            .set_scratch = .empty,
        };
        errdefer target.deinit();
        try target.buckets.resize(gpa, 1024);
        @memset(target.buckets.items, none);
        try target.init_constants();
        assert(target.empty_set != none);
        assert(target.consistent());
    }

    fn init_constants(self: *ValuePool) Error!void {
        assert(self.arenas[0].entries.items.len == 0);
        const t: Entry = .{ .tag = .bool_v, .deep = true, .prep = true };
        self.bool_ids[0] = try self.alloc(.perm, t, &.{});
        self.bool_ids[1] = try self.alloc(
            .perm,
            .{ .tag = .bool_v, .i = 1, .deep = true, .prep = true },
            &.{},
        );
        self.empty_tuple = try self.alloc(
            .perm,
            .{ .tag = .tuple, .deep = true, .prep = true },
            &.{},
        );
        self.empty_set = try self.alloc(
            .perm,
            .{ .tag = .set_enum, .deep = true, .prep = true },
            &.{},
        );
        for (&self.inf_ids, 0..) |*slot_id, k| {
            const tags = [_]Tag{ .inf_nat, .inf_int, .inf_real, .inf_string, .any_set };
            slot_id.* = try self.alloc(
                .perm,
                .{ .tag = tags[k], .fin = false, .deep = true, .prep = true },
                &.{},
            );
        }
        try self.small_ints.resize(self.gpa, small_int_count);
        var k: u32 = 0;
        while (k < small_int_count) : (k += 1) {
            const v: i64 = small_int_min + @as(i64, k);
            const e: Entry = .{ .tag = .int_v, .i = v, .deep = true, .prep = true };
            self.small_ints.items[k] = try self.alloc(.perm, e, &.{});
        }
        assert(self.small_ints.items.len == small_int_count);
    }

    pub fn deinit(self: *ValuePool) void {
        assert(self.consistent());
        assert(self.buckets.items.len == 0 or std.math.isPowerOfTwo(self.buckets.items.len));
        const gpa = self.gpa;
        self.arenas[0].deinit(gpa);
        self.arenas[1].deinit(gpa);
        self.buckets.deinit(gpa);
        self.small_ints.deinit(gpa);
        self.str_vals.deinit(gpa);
        self.model_vals.deinit(gpa);
        self.str_hashes.deinit(gpa);
        self.err_msg.deinit(gpa);
        self.cmp_stack.deinit(gpa);
        self.eq_stack.deinit(gpa);
        self.mem_stack.deinit(gpa);
        self.ens_stack.deinit(gpa);
        self.fp_stack.deinit(gpa);
        self.fmt_stack.deinit(gpa);
        self.pro_stack.deinit(gpa);
        self.pro_map.deinit(gpa);
        self.sort_tmp.deinit(gpa);
        self.sort_buf.deinit(gpa);
        self.gen_idx.deinit(gpa);
        self.gen_kids.deinit(gpa);
        self.mat_out.deinit(gpa);
        self.kid_buf.deinit(gpa);
        self.set_scratch.deinit(gpa);
        self.worker_enums.deinit(gpa);
        self.worker_fps.deinit(gpa);
        self.worker_flags.deinit(gpa);
    }

    /// Initializes a thread-local worker `ValuePool` sharing `master`'s permanent arena read-only.
    pub fn init_worker(
        target: *ValuePool,
        gpa: std.mem.Allocator,
        master: *const ValuePool,
    ) error{OutOfMemory}!void {
        assert(master.consistent());
        assert(master.shared_perm == null);
        target.* = .{
            .gpa = gpa,
            .strings = master.strings,
            .arenas = .{ .{}, .{} },
            .buckets = .empty,
            .bucket_used = 0,
            .small_ints = .empty,
            .str_vals = .empty,
            .model_vals = .empty,
            .str_hashes = .empty,
            .bool_ids = master.bool_ids,
            .inf_ids = master.inf_ids,
            .empty_tuple = master.empty_tuple,
            .empty_set = master.empty_set,
            .err_msg = .empty,
            .cmp_stack = .empty,
            .eq_stack = .empty,
            .mem_stack = .empty,
            .ens_stack = .empty,
            .fp_stack = .empty,
            .fmt_stack = .empty,
            .pro_stack = .empty,
            .pro_map = .empty,
            .sort_tmp = .empty,
            .sort_buf = .empty,
            .gen_idx = .empty,
            .gen_kids = .empty,
            .mat_out = .empty,
            .kid_buf = .empty,
            .set_scratch = .empty,
            .shared_perm = &master.arenas[0],
            .small_ints_ro = master.small_ints.items,
        };
        errdefer target.deinit_worker();
        try target.str_vals.appendSlice(gpa, master.str_vals.items);
        try target.model_vals.appendSlice(gpa, master.model_vals.items);
        try target.str_hashes.appendSlice(gpa, master.str_hashes.items);
        assert(target.consistent());
    }

    pub fn deinit_worker(self: *ValuePool) void {
        assert(self.shared_perm != null);
        assert(self.arenas[0].entries.items.len == 0);
        const gpa = self.gpa;
        self.arenas[1].deinit(gpa);
        self.str_vals.deinit(gpa);
        self.model_vals.deinit(gpa);
        self.str_hashes.deinit(gpa);
        self.err_msg.deinit(gpa);
        self.cmp_stack.deinit(gpa);
        self.eq_stack.deinit(gpa);
        self.mem_stack.deinit(gpa);
        self.ens_stack.deinit(gpa);
        self.fp_stack.deinit(gpa);
        self.fmt_stack.deinit(gpa);
        self.pro_stack.deinit(gpa);
        self.pro_map.deinit(gpa);
        self.sort_tmp.deinit(gpa);
        self.sort_buf.deinit(gpa);
        self.gen_idx.deinit(gpa);
        self.gen_kids.deinit(gpa);
        self.mat_out.deinit(gpa);
        self.kid_buf.deinit(gpa);
        self.set_scratch.deinit(gpa);
        self.worker_enums.deinit(gpa);
        self.worker_fps.deinit(gpa);
        self.worker_flags.deinit(gpa);
    }

    /// Re-binds read-only arenas before a parallel BFS level.
    pub fn sync_worker(
        self: *ValuePool,
        master: *const ValuePool,
        curr: ?*const Arena,
    ) error{OutOfMemory}!void {
        assert(self.shared_perm != null);
        assert(master.shared_perm == null);
        self.shared_perm = &master.arenas[0];
        self.shared_curr = curr;
        self.curr_entries = if (curr) |c| @intCast(c.entries.items.len) else 0;
        self.need_serial = false;
        if (master.str_vals.items.len > self.str_vals.items.len) {
            self.str_vals.clearRetainingCapacity();
            try self.str_vals.appendSlice(self.gpa, master.str_vals.items);
        }
        if (master.model_vals.items.len > self.model_vals.items.len) {
            self.model_vals.clearRetainingCapacity();
            try self.model_vals.appendSlice(self.gpa, master.model_vals.items);
        }
        if (master.str_hashes.items.len > self.str_hashes.items.len) {
            self.str_hashes.clearRetainingCapacity();
            try self.str_hashes.appendSlice(self.gpa, master.str_hashes.items);
        }
    }

    /// The parallel arrays of both arenas agree (checked at every function boundary).
    pub fn consistent(self: *const ValuePool) bool {
        comptime assert(@typeInfo(@TypeOf(self.arenas)).array.len == 2);
        assert(self.arenas[0].entries.items.len <= arena_entries_max);
        assert(self.arenas[1].entries.items.len <= arena_entries_max);
        for (self.arenas) |ar| {
            if (ar.entries.items.len != ar.fps.items.len) return false;
            if (ar.entries.items.len != ar.enums.items.len) return false;
        }
        return self.err_msg.items.len <= std.math.maxInt(u32);
    }

    /// Forgets every scratch value. Ids of scratch values become invalid.
    pub fn reset_scratch(self: *ValuePool) void {
        assert(self.cmp_stack.items.len == 0);
        assert(self.ens_stack.items.len == 0);
        assert(self.mem_stack.items.len == 0);
        self.arenas[1].reset();
        self.worker_enums.clear();
        self.worker_fps.clear();
        self.worker_flags.clear();
    }

    pub fn scratch_count(self: *const ValuePool) u32 {
        assert(self.arenas[1].entries.items.len <= arena_entries_max);
        assert(self.arenas[1].entries.items.len == self.arenas[1].fps.items.len);
        return @intCast(self.arenas[1].entries.items.len);
    }

    pub fn perm_count(self: *const ValuePool) u32 {
        assert(self.arenas[0].entries.items.len <= arena_entries_max);
        assert(self.arenas[0].entries.items.len >= 4);
        return @intCast(self.arenas[0].entries.items.len);
    }

    // ---------------------------------------------------------------- raw access

    pub inline fn is_scratch(id: ValueId) bool {
        comptime assert(scratch_bit == 1 << 31);
        assert(id != none);
        return id & scratch_bit != 0;
    }

    pub inline fn is_readonly_id(self: *const ValuePool, id: ValueId) bool {
        assert(id != none);
        if (self.shared_perm == null) return false;
        if (!is_scratch(id)) return true;
        assert(self.shared_curr != null or self.curr_entries == 0);
        return slot(id) < self.curr_entries;
    }

    const ArenaRef = struct {
        ar: *const Arena,
        idx: u32,
    };

    inline fn read_arena(self: *const ValuePool, id: ValueId) ArenaRef {
        assert(id != none);
        if (self.shared_perm == null) {
            const k: u32 = id >> 31;
            const idx = id & ~scratch_bit;
            assert(idx < self.arenas[k].entries.items.len);
            return .{ .ar = &self.arenas[k], .idx = idx };
        }
        if (!is_scratch(id)) {
            const ar = self.shared_perm.?;
            assert(id < ar.entries.items.len);
            return .{ .ar = ar, .idx = id };
        }
        const s = slot(id);
        if (self.shared_curr) |sc| {
            if (s < self.curr_entries) {
                assert(s < sc.entries.items.len);
                return .{ .ar = sc, .idx = s };
            }
        }
        assert(s >= self.curr_entries);
        const idx = s - self.curr_entries;
        assert(idx < self.arenas[1].entries.items.len);
        return .{ .ar = &self.arenas[1], .idx = idx };
    }

    inline fn local_slot(self: *const ValuePool, id: ValueId) u32 {
        assert(id != none);
        assert(!self.is_readonly_id(id));
        if (self.shared_perm == null) return slot(id);
        if (!is_scratch(id)) return id;
        const s = slot(id);
        assert(s >= self.curr_entries);
        return s - self.curr_entries;
    }

    fn arena_of(self: *ValuePool, id: ValueId) *Arena {
        assert(id != none);
        assert(!self.is_readonly_id(id));
        const k: u32 = id >> 31;
        assert(self.local_slot(id) < self.arenas[k].entries.items.len);
        return &self.arenas[k];
    }

    inline fn slot(id: ValueId) u32 {
        comptime assert(scratch_bit != 0);
        assert(id != none);
        return id & ~scratch_bit;
    }

    pub inline fn get(self: *const ValuePool, id: ValueId) Entry {
        assert(id != none);
        const r = self.read_arena(id);
        assert(r.idx < r.ar.entries.items.len);
        return r.ar.entries.items[r.idx];
    }

    fn entry_ptr(self: *ValuePool, id: ValueId) *Entry {
        assert(id != none);
        const ar = self.arena_of(id);
        const s = self.local_slot(id);
        assert(s < ar.entries.items.len);
        return &ar.entries.items[s];
    }

    fn enum_slot(self: *const ValuePool, id: ValueId) ValueId {
        assert(id != none);
        const r = self.read_arena(id);
        assert(r.idx < r.ar.enums.items.len);
        const c = r.ar.enums.items[r.idx];
        if (c != none or !self.is_readonly_id(id)) return c;
        return self.worker_enums.get(id) orelse none;
    }

    pub inline fn tag(self: *const ValuePool, id: ValueId) Tag {
        assert(id != none);
        return self.get(id).tag;
    }

    /// The k-th id stored for an entry (kids, names, or override pairs).
    pub inline fn kid(self: *const ValuePool, id: ValueId, k: u32) u32 {
        const r = self.read_arena(id);
        const e = r.ar.entries.items[r.idx];
        assert(has_kids(e.tag));
        assert(k < kid_slots(e));
        return r.ar.ids.items[e.a + k];
    }

    /// Raw slice of kid slots for an entry with kids (valid until the next arena allocation).
    pub inline fn kids_slice(self: *const ValuePool, id: ValueId) []const u32 {
        const r = self.read_arena(id);
        const e = r.ar.entries.items[r.idx];
        assert(has_kids(e.tag));
        const n = kid_slots(e);
        assert(e.a + n <= r.ar.ids.items.len);
        return r.ar.ids.items[e.a .. e.a + n];
    }

    pub inline fn has_kids(t: Tag) bool {
        return switch (t) {
            .tuple, .record, .fcn, .set_enum, .rec_set, .cross, .union_set, .lazy_fcn => true,
            else => false,
        };
    }

    inline fn kid_slots(e: Entry) u32 {
        assert(has_kids(e.tag));
        assert(e.n <= std.math.maxInt(u32) / 2);
        return switch (e.tag) {
            .record, .fcn, .rec_set, .lazy_fcn => e.n * 2,
            else => e.n,
        };
    }

    /// The range of kid slots that hold value ids (records keep names in the first half).
    inline fn value_kid_range(e: Entry) [2]u32 {
        assert(has_kids(e.tag));
        const r: [2]u32 = switch (e.tag) {
            .record, .rec_set => .{ e.n, e.n * 2 },
            .fcn, .lazy_fcn => .{ 0, e.n * 2 },
            else => .{ 0, e.n },
        };
        assert(r[0] <= r[1] and r[1] == kid_slots(e));
        return r;
    }

    fn aliases_arena(ar: *const Arena, p: usize) bool {
        assert(ar.entries.items.len == ar.fps.items.len);
        assert(ar.entries.items.len == ar.enums.items.len);
        const lo = @intFromPtr(ar.ids.items.ptr);
        const hi = lo + ar.ids.items.len * @sizeOf(u32);
        return p >= lo and p < hi;
    }

    fn aliases_pool(self: *const ValuePool, items: []const u32) bool {
        assert(items.len <= std.math.maxInt(u32));
        assert(self.consistent());
        if (items.len == 0) return false;
        const p = @intFromPtr(items.ptr);
        for (&self.arenas) |*ar| if (aliases_arena(ar, p)) return true;
        if (self.shared_perm) |sp| if (aliases_arena(sp, p)) return true;
        if (self.shared_curr) |sc| if (aliases_arena(sc, p)) return true;
        return false;
    }

    fn alloc(self: *ValuePool, where: Where, e: Entry, kids: []const u32) Error!ValueId {
        assert(!self.aliases_pool(kids));
        assert(self.shared_perm == null or where == .scratch);
        const ar = &self.arenas[@intFromEnum(where)];
        const base: usize = if (where == .scratch) self.curr_entries else 0;
        const total_entries = base + ar.entries.items.len;
        if (total_entries >= arena_entries_max) {
            return self.fail("The value arena is full ({d} values).", .{total_entries});
        }
        var entry = e;
        // reserve everything first: the parallel arrays never disagree, even on OutOfMemory
        try ar.ids.ensureUnusedCapacity(self.gpa, kids.len);
        try ar.entries.ensureUnusedCapacity(self.gpa, 1);
        try ar.fps.ensureUnusedCapacity(self.gpa, 1);
        try ar.enums.ensureUnusedCapacity(self.gpa, 1);
        if (has_kids(e.tag)) {
            assert(kids.len == kid_slots(e));
            assert(ar.ids.items.len + kids.len < std.math.maxInt(u32));
            entry.a = @intCast(ar.ids.items.len);
            ar.ids.appendSliceAssumeCapacity(kids);
        } else {
            assert(kids.len == 0);
        }
        const s: u32 = @intCast(base + ar.entries.items.len);
        ar.entries.appendAssumeCapacity(entry);
        ar.fps.appendAssumeCapacity(.zero);
        ar.enums.appendAssumeCapacity(none);
        const id: ValueId = if (where == .scratch) s | scratch_bit else s;
        if (where == .perm) self.assert_perm_kids(id);
        return id;
    }

    fn assert_perm_kids(self: *const ValuePool, id: ValueId) void {
        const e = self.get(id);
        assert(!is_scratch(id));
        if (has_kids(e.tag)) {
            const r = value_kid_range(e);
            var k = r[0];
            while (k < r[1]) : (k += 1) assert(!is_scratch(self.kid(id, k)));
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset, .filter_set => assert(!is_scratch(e.a)),
            .fcn_set, .cup, .cap, .diff => {
                assert(!is_scratch(e.a));
                assert(!is_scratch(e.b));
            },
            else => {},
        }
    }

    pub fn fail(self: *ValuePool, comptime fmt: []const u8, args: anytype) Error {
        assert(fmt.len > 0);
        self.err_msg.clearRetainingCapacity();
        try self.err_msg.print(self.gpa, fmt, args);
        assert(self.err_msg.items.len > 0);
        return error.EvalFailed;
    }

    /// `prefix`, the value printed in TLC format, then `suffix`, as the current error.
    pub fn fail_value(self: *ValuePool, prefix: []const u8, v: ValueId, suffix: []const u8) Error {
        assert(v != none);
        self.msg_reset();
        try self.msg_text(prefix);
        try self.msg_val(v);
        try self.msg_text(suffix);
        assert(self.err_msg.items.len >= prefix.len);
        return error.EvalFailed;
    }

    pub fn msg_reset(self: *ValuePool) void {
        assert(self.consistent());
        assert(self.err_msg.items.len <= std.math.maxInt(u32));
        self.err_msg.clearRetainingCapacity();
    }

    pub fn msg_text(self: *ValuePool, text: []const u8) Error!void {
        assert(self.consistent());
        assert(text.len <= std.math.maxInt(u32));
        try self.err_msg.appendSlice(self.gpa, text);
    }

    pub fn msg_print(self: *ValuePool, comptime fmt: []const u8, args: anytype) Error!void {
        assert(fmt.len <= std.math.maxInt(u32));
        assert(fmt.len > 0);
        try self.err_msg.print(self.gpa, fmt, args);
    }

    pub fn msg_val(self: *ValuePool, v: ValueId) Error!void {
        assert(self.consistent());
        assert(v != none);
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(self.gpa);
        try self.format_value(v, &tmp);
        try self.err_msg.appendSlice(self.gpa, tmp.items);
    }

    pub fn error_text(self: *const ValuePool) []const u8 {
        assert(self.consistent());
        assert(self.err_msg.items.len <= std.math.maxInt(u32));
        return self.err_msg.items;
    }

    // ---------------------------------------------------------------- scalars

    pub fn mk_bool(self: *const ValuePool, b: bool) ValueId {
        assert(self.bool_ids[0] != none);
        assert(self.bool_ids[1] != none);
        return self.bool_ids[@intFromBool(b)];
    }

    fn small_int_slice(self: *const ValuePool) []const ValueId {
        const s = if (self.shared_perm != null) self.small_ints_ro else self.small_ints.items;
        assert(s.len == small_int_count);
        assert(self.consistent());
        return s;
    }

    pub fn mk_int(self: *ValuePool, v: i64) Error!ValueId {
        assert(self.consistent());
        assert(self.small_int_slice().len == small_int_count);
        return self.mk_int_in(.scratch, v);
    }

    pub fn mk_int_in(self: *ValuePool, where: Where, v: i64) Error!ValueId {
        const small = self.small_int_slice();
        assert(small.len == small_int_count);
        if (v >= small_int_min and v <= small_int_max) {
            const k: u32 = @intCast(v - small_int_min);
            return small[k];
        }
        const id = try self.alloc(
            where,
            .{ .tag = .int_v, .i = v, .deep = true, .prep = true },
            &.{},
        );
        assert(self.get(id).i == v);
        return id;
    }

    /// TLC integers are 32-bit: a result outside that range is an overflow error.
    pub fn check_int(
        self: *ValuePool,
        v: i64,
        comptime what: []const u8,
        args: anytype,
    ) Error!ValueId {
        assert(what.len > 0);
        if (v > tlc_int_max or v < tlc_int_min) {
            return self.fail("Overflow when computing " ++ what, args);
        }
        assert(v >= tlc_int_min);
        return self.mk_int(v);
    }

    pub fn mk_str(self: *ValuePool, s: StrId) Error!ValueId {
        assert(s != intern.invalid_id);
        assert(self.consistent());
        return self.mk_named(&self.str_vals, .str_v, s);
    }

    pub fn mk_model(self: *ValuePool, s: StrId) Error!ValueId {
        assert(s != intern.invalid_id);
        assert(self.consistent());
        return self.mk_named(&self.model_vals, .model_v, s);
    }

    fn mk_named(self: *ValuePool, cache: *std.ArrayList(ValueId), t: Tag, s: StrId) Error!ValueId {
        assert(s != intern.invalid_id);
        assert(t == .str_v or t == .model_v);
        const mt: u32 = if (t == .model_v) (self.model_type(s) orelse 0) else 0;
        if (self.shared_perm != null) {
            if (s < cache.items.len and cache.items[s] != none) return cache.items[s];
            const e: Entry = .{ .tag = t, .a = s, .b = mt, .deep = true, .prep = true };
            return self.alloc(.scratch, e, &.{});
        }
        if (cache.items.len <= s) {
            const old = cache.items.len;
            try cache.resize(self.gpa, @as(usize, s) + 1);
            @memset(cache.items[old..], none);
        }
        if (cache.items[s] == none) {
            const e: Entry = .{ .tag = t, .a = s, .b = mt, .deep = true, .prep = true };
            cache.items[s] = try self.alloc(.perm, e, &.{});
        }
        return cache.items[s];
    }

    pub fn mk_str_text(self: *ValuePool, text: []const u8) Error!ValueId {
        assert(self.consistent());
        assert(text.len <= std.math.maxInt(u32));
        const sid = self.strings.lookup(text) orelse blk: {
            if (self.shared_perm != null) {
                self.need_serial = true;
                return error.EvalFailed;
            }
            if (self.strings.read_only) {
                return self.fail(
                    "Cannot create the new string \"{s}\": the string pool is frozen.",
                    .{text},
                );
            }
            break :blk try self.strings.intern(self.gpa, text);
        };
        return self.mk_str(sid);
    }

    pub fn mk_inf(self: *ValuePool, t: Tag) Error!ValueId {
        assert(self.consistent());
        const k: u32 = switch (t) {
            .inf_nat => 0,
            .inf_int => 1,
            .inf_real => 2,
            .inf_string => 3,
            .any_set => 4,
            else => unreachable,
        };
        const id = self.inf_ids[k];
        assert(!self.get(id).fin);
        return id;
    }

    pub fn int_of(self: *const ValuePool, id: ValueId) i64 {
        assert(id != none);
        const e = self.get(id);
        assert(e.tag == .int_v);
        return e.i;
    }

    pub fn bool_of(self: *const ValuePool, id: ValueId) bool {
        assert(id != none);
        const e = self.get(id);
        assert(e.tag == .bool_v);
        return e.i != 0;
    }

    pub fn str_of(self: *const ValuePool, id: ValueId) StrId {
        assert(id != none);
        const e = self.get(id);
        assert(e.tag == .str_v or e.tag == .model_v);
        return e.a;
    }

    pub fn text_of(self: *const ValuePool, id: ValueId) []const u8 {
        assert(id != none);
        const s = self.str_of(id);
        assert(s < self.strings.count());
        return self.strings.get(s);
    }

    // ---------------------------------------------------------------- composites

    /// True iff `id` is deep-normalized in this pool (including worker-local flags for perm ids).
    pub inline fn is_deep(self: *const ValuePool, id: ValueId) bool {
        assert(self.consistent());
        assert(id != none);
        return self.task_done(.deep, id);
    }

    fn all_deep(self: *const ValuePool, items: []const u32) bool {
        assert(self.consistent());
        assert(items.len <= std.math.maxInt(u32));
        for (items) |x| {
            if (!self.task_done(.deep, x)) return false;
        }
        return true;
    }

    pub fn mk_tuple(self: *ValuePool, items: []const ValueId) Error!ValueId {
        assert(items.len <= std.math.maxInt(u32));
        assert(self.consistent());
        return self.mk_tuple_in(.scratch, items);
    }

    pub fn mk_tuple_in(self: *ValuePool, where: Where, items: []const ValueId) Error!ValueId {
        assert(items.len <= std.math.maxInt(u32));
        return self.mk_tuple_flags(where, items, 0);
    }

    fn mk_tuple_flags(
        self: *ValuePool,
        where: Where,
        items: []const ValueId,
        from_fcn: u32,
    ) Error!ValueId {
        assert(items.len <= std.math.maxInt(u32));
        assert(from_fcn <= 1);
        if (items.len == 0) return self.empty_tuple;
        const deep = self.all_deep(items);
        const e: Entry = .{
            .tag = .tuple,
            .n = @intCast(items.len),
            .b = from_fcn,
            .deep = deep,
            .prep = true,
        };
        const id = try self.alloc(where, e, items);
        assert(self.get(id).n == items.len);
        return id;
    }

    pub fn is_fcn_tuple(self: *const ValuePool, id: ValueId) bool {
        assert(id != none);
        const e = self.get(id);
        assert(e.tag == .tuple);
        return e.b != 0;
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
        truncate_list(&self.kid_buf, 0);
        try self.kid_buf.ensureTotalCapacity(self.gpa, names.len * 2);
        self.kid_buf.appendSliceAssumeCapacity(names);
        self.kid_buf.appendSliceAssumeCapacity(vals);
        const deep = self.all_deep(vals);
        const e: Entry = .{ .tag = .record, .n = n, .deep = deep, .prep = true };
        return self.alloc_from_kid_buf(where, e);
    }

    fn alloc_from_kid_buf(self: *ValuePool, where: Where, e: Entry) Error!ValueId {
        assert(self.kid_buf.items.len == kid_slots(e));
        const id = try self.alloc(where, e, self.kid_buf.items);
        truncate_list(&self.kid_buf, 0);
        assert(self.get(id).tag == e.tag);
        return id;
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
        return self.mk_record_large(names, vals);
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
        if (self.all_strings(dom)) {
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
        truncate_list(&self.kid_buf, 0);
        try self.kid_buf.ensureTotalCapacity(self.gpa, dom.len * 2);
        self.kid_buf.appendSliceAssumeCapacity(dom);
        self.kid_buf.appendSliceAssumeCapacity(vals);
        const deep = self.all_deep(dom) and self.all_deep(vals);
        const e: Entry = .{ .tag = .fcn, .n = @intCast(dom.len), .deep = deep, .prep = true };
        return self.alloc_from_kid_buf(where, e);
    }

    pub fn is_one_to_n(self: *const ValuePool, dom: []const ValueId) bool {
        assert(dom.len <= std.math.maxInt(u32));
        assert(dom.len > 0);
        for (dom, 0..) |d, k| {
            const e = self.get(d);
            if (e.tag != .int_v) return false;
            if (e.i != @as(i64, @intCast(k)) + 1) return false;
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
        return self.mk_fcn_pairs_large(keys, vals);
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
        const deep = raw == 0 and self.all_deep(items);
        const e: Entry = .{
            .tag = .set_enum,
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
        const e = self.get(id);
        assert(self.consistent());
        return e.tag == .set_enum and e.b != 0;
    }

    /// True iff `id` is a normalized, strictly-sorted, deep enumerated set.
    pub inline fn is_sorted_set(self: *const ValuePool, id: ValueId) bool {
        assert(id != none);
        assert(self.consistent());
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
        var lo: u32 = 0;
        var hi: u32 = self.get(s).n;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const elem = self.kid(s, mid);
            if (elem == v) return .{ .pos = mid, .found = true };
            switch (try self.core_cmp(elem, v)) {
                .eq => return .{ .pos = mid, .found = true },
                .lt => lo = mid + 1,
                .gt => hi = mid,
            }
        }
        return .{ .pos = lo, .found = false };
    }

    /// Compares two already-deep values without re-running `ensure(.deep)`.
    pub fn core_cmp_deep(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
        assert(a != none and self.task_done(.deep, a));
        assert(b != none and self.task_done(.deep, b));
        if (a == b) return .eq;
        return self.core_cmp(a, b);
    }

    /// A set from elements that are already sorted, distinct and deep.
    pub fn mk_set_sorted(self: *ValuePool, where: Where, items: []const ValueId) Error!ValueId {
        assert(items.len <= std.math.maxInt(u32));
        if (items.len == 0) return self.empty_set;
        assert(self.all_deep(items));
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

    // ---------------------------------------------------------------- lazy sets

    pub fn mk_interval(self: *ValuePool, lo: i64, hi: i64) Error!ValueId {
        assert(self.consistent());
        return self.mk_interval_in(.scratch, lo, hi);
    }

    fn mk_interval_in(self: *ValuePool, where: Where, lo: i64, hi: i64) Error!ValueId {
        assert(self.consistent());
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
            .interval => @max(0, self.interval_hi(s) - e.i + 1),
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
        try self.kid_buf.resize(self.gpa, 0);
        try self.kid_buf.appendSlice(self.gpa, names);
        try self.kid_buf.appendSlice(self.gpa, sets);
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
            .i = if (empty) 1 else -1,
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
        assert(x != none and y != none);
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
        return self.alloc(.scratch, e, &.{});
    }

    /// A lazily evaluated function (recursive or over a non-enumerable domain), with overrides
    /// from EXCEPT (later pairs win).
    pub fn mk_lazy_fcn(
        self: *ValuePool,
        handle: u32,
        keys: []const ValueId,
        vals: []const ValueId,
    ) Error!ValueId {
        assert(keys.len == vals.len);
        assert(handle != none);
        return self.mk_lazy_fcn_dom(handle, none, keys, vals);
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
        try self.kid_buf.resize(self.gpa, 0);
        try self.kid_buf.appendSlice(self.gpa, keys);
        try self.kid_buf.appendSlice(self.gpa, vals);
        const e: Entry = .{
            .tag = .lazy_fcn,
            .n = @intCast(keys.len),
            .b = handle,
            .i = @intCast(dom),
            .deep = true,
            .prep = true,
        };
        return self.alloc_from_kid_buf(.scratch, e);
    }

    pub fn is_set_tag(t: Tag) bool {
        return switch (t) {
            .set_enum, .interval, .subset, .fcn_set, .rec_set, .cross, .seq_set, .k_subset => true,
            .cup, .cap, .diff, .union_set, .filter_set => true,
            .inf_nat, .inf_int, .inf_real, .inf_string, .any_set => true,
            else => false,
        };
    }

    pub fn is_set(self: *const ValuePool, id: ValueId) bool {
        assert(self.consistent());
        assert(id != none);
        return is_set_tag(self.get(id).tag);
    }

    pub fn is_fcn_like(self: *const ValuePool, id: ValueId) bool {
        assert(self.consistent());
        assert(id != none);
        const t = self.get(id).tag;
        return t == .tuple or t == .record or t == .fcn;
    }

    pub fn enumerable(self: *const ValuePool, id: ValueId) bool {
        assert(id != none);
        const e = self.get(id);
        assert(is_set_tag(e.tag));
        return e.fin;
    }

    fn is_derived(t: Tag) bool {
        return t == .cup or t == .cap or t == .diff or t == .union_set or t == .filter_set;
    }

    // ---------------------------------------------------------------- function access

    /// Number of points of a tuple, record or function.
    pub inline fn fcn_len(self: *const ValuePool, f: ValueId) u32 {
        assert(f != none);
        const e = self.get(f);
        assert(e.tag == .tuple or e.tag == .record or e.tag == .fcn);
        return e.n;
    }

    /// The k-th domain element (0-based, sorted order) of a tuple, record or function.
    pub fn fcn_dom_at(self: *ValuePool, f: ValueId, k: u32) Error!ValueId {
        assert(f != none);
        const e = self.get(f);
        assert(k < e.n);
        return switch (e.tag) {
            .tuple => self.mk_int(@as(i64, k) + 1),
            .record => self.mk_str(self.kid(f, k)),
            .fcn => self.kid(f, k),
            else => unreachable,
        };
    }

    /// The k-th value (0-based, domain order) of a tuple, record or function.
    pub inline fn fcn_val_at(self: *const ValuePool, f: ValueId, k: u32) ValueId {
        assert(f != none);
        const e = self.get(f);
        assert(k < e.n);
        return switch (e.tag) {
            .tuple => self.kid(f, k),
            .record, .fcn => self.kid(f, e.n + k),
            else => unreachable,
        };
    }

    /// The position of `arg` in the domain of `f`, or null.
    pub fn fcn_find(self: *ValuePool, f: ValueId, arg: ValueId) Error!?u32 {
        assert(f != none);
        assert(arg != none);
        const e = self.get(f);
        const ea = self.get(arg);
        switch (e.tag) {
            .tuple => {
                if (ea.tag != .int_v) return null;
                if (ea.i < 1 or ea.i > e.n) return null;
                return @intCast(ea.i - 1);
            },
            .record => {
                if (ea.tag != .str_v) return null;
                const names = self.kids_slice(f)[0..e.n];
                if (names.len <= 8) {
                    for (names, 0..) |nm, k| {
                        if (nm == ea.a) return @intCast(k);
                    }
                    return null;
                }
                var lo: usize = 0;
                var hi: usize = names.len;
                while (lo < hi) {
                    const mid = lo + (hi - lo) / 2;
                    if (names[mid] == ea.a) return @intCast(mid);
                    if (names[mid] < ea.a) lo = mid + 1 else hi = mid;
                }
                return null;
            },
            .fcn => return self.bsearch_kids(f, 0, e.n, arg),
            else => unreachable,
        }
    }

    /// Applies a tuple, record or function, with TLC's error messages.
    pub fn fcn_apply(self: *ValuePool, f: ValueId, arg: ValueId) Error!ValueId {
        assert(f != none);
        assert(arg != none);
        const e = self.get(f);
        if (e.tag != .tuple and e.tag != .record and e.tag != .fcn) {
            return self.fail_value("A non-function (", f, ") was applied as a function.");
        }
        if (try self.fcn_find(f, arg)) |k| return self.fcn_val_at(f, k);
        self.msg_reset();
        if (e.tag == .tuple) {
            try self.msg_text("Attempted to apply tuple\n");
            try self.msg_val(f);
            if (self.get(arg).tag == .int_v) {
                try self.msg_text("\nto integer ");
                try self.msg_val(arg);
                try self.msg_text(" which is out of domain.");
            } else {
                try self.msg_text("\nto non-integer argument ");
                try self.msg_val(arg);
            }
            return error.EvalFailed;
        }
        try self.msg_text("Attempted to apply function:\n");
        try self.msg_val(f);
        try self.msg_text("\nto argument ");
        try self.msg_val(arg);
        try self.msg_text(", which is not in the domain of the function.");
        return error.EvalFailed;
    }

    /// A copy of the tuple, record or function `f` whose k-th value (domain order) is `v`.
    pub fn fcn_replace(self: *ValuePool, f: ValueId, k: u32, v: ValueId) Error!ValueId {
        const e = self.get(f);
        assert(e.tag == .tuple or e.tag == .record or e.tag == .fcn);
        assert(k < e.n);
        if (self.fcn_val_at(f, k) == v) return f;
        const total = kid_slots(e);
        const at: u32 = if (e.tag == .tuple) k else e.n + k;
        const r = value_kid_range(e);
        var copy = e;
        copy.prep = true;
        if (total <= 64) {
            var buf: [64]u32 = undefined;
            @memcpy(buf[0..total], self.kids_slice(f));
            buf[at] = v;
            copy.deep = if (e.deep and self.get(v).deep) true else self.all_deep(buf[r[0]..r[1]]);
            const id = try self.alloc(.scratch, copy, buf[0..total]);
            assert(self.fcn_val_at(id, k) == v);
            return id;
        }
        truncate_list(&self.kid_buf, 0);
        try self.kid_buf.ensureTotalCapacity(self.gpa, total);
        self.kid_buf.appendSliceAssumeCapacity(self.kids_slice(f));
        self.kid_buf.items[at] = v;
        copy.deep = if (e.deep and self.get(v).deep)
            true
        else
            self.all_deep(self.kid_buf.items[r[0]..r[1]]);
        const id = try self.alloc_from_kid_buf(.scratch, copy);
        assert(self.fcn_val_at(id, k) == v);
        return id;
    }

    /// DOMAIN of a tuple, record or function as a set value.
    pub fn domain(self: *ValuePool, f: ValueId) Error!ValueId {
        assert(f != none);
        assert(self.consistent());
        const e = self.get(f);
        switch (e.tag) {
            .tuple => return self.mk_interval(1, e.n),
            .record, .fcn => {
                if (e.n <= 32) {
                    var out: [32]ValueId = undefined;
                    var k: u32 = 0;
                    while (k < e.n) : (k += 1) out[k] = try self.fcn_dom_at(f, k);
                    if (!e.deep) {
                        for (out[0..e.n]) |x| {
                            if (!self.get(x).deep) try self.ensure(.deep, x);
                        }
                    }
                    return self.mk_set_sorted(.scratch, out[0..e.n]);
                }
                var out: std.ArrayList(u32) = .empty;
                defer out.deinit(self.gpa);
                var k: u32 = 0;
                while (k < e.n) : (k += 1) try out.append(self.gpa, try self.fcn_dom_at(f, k));
                if (!e.deep) {
                    for (out.items) |x| {
                        if (!self.get(x).deep) try self.ensure(.deep, x);
                    }
                }
                return self.mk_set_sorted(.scratch, out.items);
            },
            else => return self.fail_value(
                "Attempted to apply the operator DOMAIN to the non-function value\n",
                f,
                "",
            ),
        }
    }

    fn bsearch_kids(
        self: *ValuePool,
        owner: ValueId,
        start: u32,
        count: u32,
        v: ValueId,
    ) Error!?u32 {
        assert(start <= kid_slots(self.get(owner)));
        assert(start + count <= kid_slots(self.get(owner)));
        const kids = self.kids_slice(owner)[start..][0..count];
        if (count <= 8) {
            for (kids, 0..) |kv, idx| {
                if (kv == v) return @intCast(idx);
            }
        }
        const ev = self.get(v);
        var lo: u32 = 0;
        var hi: u32 = count;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const kv = kids[mid];
            if (kv == v) return mid;
            const ek = self.get(kv);
            const c: std.math.Order = if (ek.tag == ev.tag and
                (ek.tag == .int_v or ek.tag == .bool_v))
                std.math.order(ek.i, ev.i)
            else if (ek.tag == ev.tag and
                (ek.tag == .str_v or (ek.tag == .model_v and ek.b == ev.b)))
                std.math.order(ek.a, ev.a)
            else
                try self.core_cmp(kv, v);
            switch (c) {
                .eq => return mid,
                .lt => lo = mid + 1,
                .gt => hi = mid,
            }
        }
        return null;
    }

    // ---------------------------------------------------------------- the ensure driver

    /// Makes `id` deep (every reachable enumerable lazy set enumerated and cached) or prepared for
    /// membership tests. Works bottom-up with an explicit stack of (task, id) pairs.
    pub fn ensure(self: *ValuePool, task: Task, id: ValueId) Error!void {
        assert(id != none);
        if (self.task_done(task, id)) return;
        const base = self.ens_stack.items.len;
        defer truncate_list(&self.ens_stack, base);
        try self.ens_stack.append(self.gpa, @intFromEnum(task));
        try self.ens_stack.append(self.gpa, id);
        var steps: u64 = 0;
        while (self.ens_stack.items.len > base) : (steps += 1) {
            assert(steps < std.math.maxInt(u64));
            const len = self.ens_stack.items.len;
            const t: Task = @enumFromInt(self.ens_stack.items[len - 2]);
            const x = self.ens_stack.items[len - 1];
            if (self.task_done(t, x)) {
                truncate_list(&self.ens_stack, len - 2);
                continue;
            }
            const pushed = try self.push_deps(t, x);
            if (pushed > 0) continue;
            try self.finish_task(t, x);
            assert(self.task_done(t, x));
            truncate_list(&self.ens_stack, len - 2);
        }
        assert(self.task_done(task, id));
    }

    inline fn task_done(self: *const ValuePool, t: Task, id: ValueId) bool {
        assert(self.consistent());
        assert(id != none);
        const e = self.get(id);
        const done = if (t == .deep) e.deep else e.prep;
        if (done or !self.is_readonly_id(id)) return done;
        const fl = self.worker_flags.get(id) orelse 0;
        const bit: u8 = if (t == .deep) 1 else 2;
        return (fl & bit) != 0;
    }

    fn push_dep(self: *ValuePool, t: Task, id: ValueId, count: *u32) Error!void {
        assert(self.consistent());
        assert(id != none);
        if (self.task_done(t, id)) return;
        try self.ens_stack.append(self.gpa, @intFromEnum(t));
        try self.ens_stack.append(self.gpa, id);
        count.* += 1;
    }

    fn push_deps(self: *ValuePool, t: Task, x: ValueId) Error!u32 {
        assert(x != none);
        const e = self.get(x);
        var count: u32 = 0;
        if (t == .prep) {
            try self.push_prep_deps(x, e, &count);
            return count;
        }
        if ((has_kids(e.tag) and !is_set_tag(e.tag)) or e.tag == .set_enum) {
            if (e.tag == .lazy_fcn) return 0;
            const r = value_kid_range(e);
            var k = r[0];
            while (k < r[1]) : (k += 1) try self.push_dep(.deep, self.kid(x, k), &count);
            return count;
        }
        if (!is_set_tag(e.tag)) return 0;
        try self.push_lazy_deep_deps(x, e, &count);
        assert(self.ens_stack.items.len % 2 == 0);
        return count;
    }

    fn push_lazy_deep_deps(self: *ValuePool, x: ValueId, e: Entry, count: *u32) Error!void {
        assert(x != none);
        assert(is_set_tag(e.tag));
        switch (e.tag) {
            .subset => try self.push_dep(.deep, e.a, count),
            .seq_set => if (!e.fin) try self.push_dep(.deep, e.a, count),
            .k_subset => if (e.b > 0) try self.push_dep(.deep, e.a, count),
            .fcn_set => {
                if (e.i == 0) return;
                if (self.known_size(e.a) == 0) return;
                try self.push_dep(.deep, e.a, count);
                try self.push_dep(.deep, e.b, count);
            },
            .rec_set, .cross => {
                if (e.i == 0) return;
                const r = value_kid_range(e);
                var k = r[0];
                while (k < r[1]) : (k += 1) try self.push_dep(.deep, self.kid(x, k), count);
            },
            .union_set => {
                const r = value_kid_range(e);
                var k = r[0];
                while (k < r[1]) : (k += 1) try self.push_dep(.deep, self.kid(x, k), count);
            },
            .cup => {
                try self.push_dep(.deep, e.a, count);
                try self.push_dep(.deep, e.b, count);
            },
            .cap, .diff => {
                const fa = self.get(e.a).fin;
                if (e.tag == .cap and !fa) {
                    try self.push_dep(.deep, e.b, count);
                    try self.push_dep(.prep, e.a, count);
                } else {
                    try self.push_dep(.deep, e.a, count);
                    try self.push_dep(.prep, e.b, count);
                }
            },
            else => {},
        }
    }

    fn push_prep_deps(self: *ValuePool, x: ValueId, e: Entry, count: *u32) Error!void {
        assert(x != none);
        assert(self.consistent());
        if (!is_set_tag(e.tag)) return;
        if (is_derived(e.tag) and self.enum_slot(x) != none) return;
        switch (e.tag) {
            .subset, .seq_set, .k_subset, .filter_set => try self.push_dep(.prep, e.a, count),
            .fcn_set => {
                try self.push_dep(.deep, e.a, count);
                try self.push_dep(.prep, e.b, count);
            },
            .rec_set, .cross, .union_set => {
                const r = value_kid_range(e);
                var k = r[0];
                while (k < r[1]) : (k += 1) try self.push_dep(.prep, self.kid(x, k), count);
            },
            .cup, .cap, .diff => {
                try self.push_dep(.prep, e.a, count);
                try self.push_dep(.prep, e.b, count);
            },
            else => {},
        }
    }

    fn finish_task(self: *ValuePool, t: Task, x: ValueId) Error!void {
        assert(x != none);
        const e = self.get(x);
        if (self.is_readonly_id(x)) {
            const cur = self.worker_flags.get(x) orelse 0;
            if (t == .prep) {
                try self.worker_flags.put(self.gpa, x, cur | 2);
                return;
            }
            const skip_mat = (e.tag == .subset and self.known_size(e.a) > subset_enum_max) or
                (e.tag == .k_subset and e.b > 0 and e.i > 50);
            if (is_set_tag(e.tag) and e.fin and !skip_mat and (e.tag != .set_enum or e.b != 0)) {
                const c = try self.materialize(x);
                assert(self.get(c).tag == .set_enum);
                try self.worker_enums.put(self.gpa, x, c);
            }
            const add: u8 = if (!is_set_tag(e.tag) or e.tag == .set_enum) 3 else 1;
            try self.worker_flags.put(self.gpa, x, cur | add);
            return;
        }
        if (t == .prep) {
            self.entry_ptr(x).prep = true;
            return;
        }
        const skip_mat = (e.tag == .subset and self.known_size(e.a) > subset_enum_max) or
            (e.tag == .k_subset and e.b > 0 and e.i > 50);
        if (is_set_tag(e.tag) and e.fin and !skip_mat and (e.tag != .set_enum or e.b != 0)) {
            const c = try self.materialize(x);
            assert(self.get(c).tag == .set_enum);
            self.arena_of(x).enums.items[self.local_slot(x)] = c;
        }
        const p = self.entry_ptr(x);
        p.deep = true;
        if (!is_set_tag(e.tag) or e.tag == .set_enum) p.prep = true;
    }

    /// The enumeration of a set as a `set_enum` id (fails for non-enumerable sets).
    pub fn elems(self: *ValuePool, s: ValueId) Error!ValueId {
        const e = self.get(s);
        if (!is_set_tag(e.tag)) return self.fail_value(
            "Attempted to enumerate the non-set value\n",
            s,
            "",
        );
        if (e.tag == .set_enum and e.b == 0) return s;
        if (!e.fin) return self.not_enumerable(s);
        try self.ensure(.deep, s);
        const c = self.enum_slot(s);
        if (c == none) return self.materialize(s);
        assert(self.get(c).tag == .set_enum);
        return c;
    }

    fn not_enumerable(self: *ValuePool, s: ValueId) Error {
        assert(s != none);
        const e = self.get(s);
        assert(is_set_tag(e.tag));
        if (e.tag == .seq_set) {
            return self.fail_value("Attempted to enumerate the non-enumerable set Seq(", e.a, ").");
        }
        return self.fail_value("Attempted to enumerate a non-enumerable set (", s, ").");
    }

    /// The enumeration if one is cached (or the set is enumerated already), else `none`.
    fn cached_enum(self: *const ValuePool, s: ValueId) ValueId {
        assert(s != none);
        const e = self.get(s);
        assert(is_set_tag(e.tag));
        if (e.tag == .set_enum and e.b == 0) return s;
        return self.enum_slot(s);
    }

    pub fn elem_count(self: *const ValuePool, enum_set: ValueId) u32 {
        assert(enum_set != none);
        const e = self.get(enum_set);
        assert(e.tag == .set_enum);
        return e.n;
    }

    pub fn elem_at(self: *const ValuePool, enum_set: ValueId, k: u32) ValueId {
        assert(enum_set != none);
        const e = self.get(enum_set);
        assert(e.tag == .set_enum);
        return self.kid(enum_set, k);
    }

    const SizeFrame = struct {
        s: ValueId,
        next: u32 = 0,
        acc: i64 = 1,
        has_zero: bool = false,
        has_inf: bool = false,
    };

    /// Exact cardinality of a finite set (null if infinite/unknown; saturates at maxInt(i64)).
    pub fn finite_size(self: *ValuePool, root: ValueId) Error!?i64 {
        assert(root != none);
        assert(self.is_set(root));
        return self.set_size_work(root);
    }

    /// Number of elements of an enumerable set (saturates at maxInt(i64)).
    pub fn set_size(self: *ValuePool, s: ValueId) Error!i64 {
        assert(s != none);
        const e = self.get(s);
        assert(is_set_tag(e.tag));
        if (!e.fin) return self.not_enumerable(s);
        return (try self.set_size_work(s)) orelse self.not_enumerable(s);
    }

    fn set_size_work(self: *ValuePool, root: ValueId) Error!?i64 {
        assert(root != none);
        assert(self.is_set(root));
        var frames: std.ArrayList(SizeFrame) = .empty;
        defer frames.deinit(self.gpa);
        var vals: std.ArrayList(?i64) = .empty;
        defer vals.deinit(self.gpa);
        try frames.append(self.gpa, .{ .s = root });
        var steps: u32 = 0;
        while (frames.items.len > 0) : (steps += 1) {
            if (steps >= 1 << 20) return null;
            try self.set_size_step(&frames, &vals);
        }
        assert(vals.items.len == 1);
        return vals.items[0];
    }

    fn set_size_step(
        self: *ValuePool,
        frames: *std.ArrayList(SizeFrame),
        vals: *std.ArrayList(?i64),
    ) Error!void {
        assert(frames.items.len > 0);
        const f = &frames.items[frames.items.len - 1];
        const e = self.get(f.s);
        assert(is_set_tag(e.tag));
        if (f.next == 0) {
            const ks = self.known_size(f.s);
            if (ks >= 0) {
                _ = frames.pop();
                return vals.append(self.gpa, ks);
            }
        }
        switch (e.tag) {
            .set_enum => {
                const c = try self.elems(f.s);
                _ = frames.pop();
                return vals.append(self.gpa, self.get(c).n);
            },
            .interval => {
                _ = frames.pop();
                return vals.append(self.gpa, @max(0, self.interval_hi(f.s) - e.i + 1));
            },
            .seq_set => {
                _ = frames.pop();
                return vals.append(self.gpa, if (e.fin) 1 else null);
            },
            .subset, .k_subset => return self.set_size_unary(frames, vals, e),
            .fcn_set => return self.set_size_fcn(frames, vals, e),
            .cross, .rec_set => return self.set_size_prod(frames, vals, e),
            else => {
                const out: ?i64 = if (e.fin) self.get(try self.elems(f.s)).n else null;
                _ = frames.pop();
                return vals.append(self.gpa, out);
            },
        }
    }

    fn set_size_unary(
        self: *ValuePool,
        frames: *std.ArrayList(SizeFrame),
        vals: *std.ArrayList(?i64),
        e: Entry,
    ) Error!void {
        assert(e.tag == .subset or e.tag == .k_subset);
        const f = &frames.items[frames.items.len - 1];
        if (f.next == 0) {
            if (e.tag == .k_subset and e.b == 0) {
                _ = frames.pop();
                return vals.append(self.gpa, 1);
            }
            f.next = 1;
            return frames.append(self.gpa, .{ .s = e.a });
        }
        const sub = vals.pop().?;
        _ = frames.pop();
        const out: ?i64 = if (sub) |n| blk: {
            if (e.tag == .k_subset) break :blk binomial(n, e.b);
            break :blk if (n >= 62) std.math.maxInt(i64) else (@as(i64, 1) << @intCast(n));
        } else null;
        return vals.append(self.gpa, out);
    }

    fn set_size_fcn(
        self: *ValuePool,
        frames: *std.ArrayList(SizeFrame),
        vals: *std.ArrayList(?i64),
        e: Entry,
    ) Error!void {
        assert(e.tag == .fcn_set);
        const f = &frames.items[frames.items.len - 1];
        if (f.next == 0) {
            f.next = 1;
            return frames.append(self.gpa, .{ .s = e.b });
        }
        if (f.next == 1) {
            const rv = vals.pop().?;
            if (rv != null and rv.? == 1) {
                _ = frames.pop();
                return vals.append(self.gpa, 1);
            }
            if (rv != null and rv.? == 0 and self.is_definitely_nonempty(e.a)) {
                _ = frames.pop();
                return vals.append(self.gpa, 0);
            }
            f.acc = rv orelse -1;
            f.next = 2;
            return frames.append(self.gpa, .{ .s = e.a });
        }
        const dv = vals.pop().?;
        const rv = f.acc;
        _ = frames.pop();
        if (dv != null and dv.? == 0) return vals.append(self.gpa, 1);
        if (rv == 0) return vals.append(self.gpa, if (dv != null) 0 else null);
        if (dv == null or rv < 0) return vals.append(self.gpa, null);
        return vals.append(self.gpa, sat_pow(rv, dv.?));
    }

    fn set_size_prod(
        self: *ValuePool,
        frames: *std.ArrayList(SizeFrame),
        vals: *std.ArrayList(?i64),
        e: Entry,
    ) Error!void {
        assert(e.tag == .cross or e.tag == .rec_set);
        const f = &frames.items[frames.items.len - 1];
        if (f.next > 0) {
            if (vals.pop().?) |cv| {
                if (cv == 0) f.has_zero = true else f.acc = sat_mul(f.acc, cv);
            } else {
                f.has_inf = true;
            }
        }
        const off: u32 = if (e.tag == .rec_set) e.n else 0;
        if (f.next < e.n) {
            const child = self.kid(f.s, off + f.next);
            if (!is_set_tag(self.get(child).tag)) {
                _ = frames.pop();
                return vals.append(self.gpa, null);
            }
            f.next += 1;
            return frames.append(self.gpa, .{ .s = child });
        }
        const out: ?i64 = if (f.has_zero) 0 else if (f.has_inf) null else f.acc;
        _ = frames.pop();
        return vals.append(self.gpa, out);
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
        return self.lazy_pick(s, idx, null);
    }

    /// A uniformly random element of enumerable set `s` (even when `|s| >= 2^63`).
    pub fn lazy_sample(self: *ValuePool, s: ValueId, rng: *u64) Error!ValueId {
        assert(s != none);
        assert(self.is_set(s));
        return self.lazy_pick(s, 0, rng);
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
            try self.lazy_pick_step(&frames, &vals, &sub_idxs, rng);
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
            if (try self.lazy_pick_leaf(f, vals)) {
                _ = frames.pop();
                return;
            }
            try self.lazy_pick_expand(f, sub_idxs, rng);
        }
        const cur = frames.items[frames.items.len - 1];
        if (cur.next < cur.count) {
            const k = cur.next;
            frames.items[frames.items.len - 1].next = k + 1;
            const child_set = self.lazy_child_set(cur.set, k);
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
        const out = try self.lazy_pick_finish(cur, vals.items[cur.vbase..]);
        vals.shrinkRetainingCapacity(cur.vbase);
        sub_idxs.shrinkRetainingCapacity(cur.ibase);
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
            .subset => try self.expand_subset_pick(f, e.a, sub_idxs, rng),
            .k_subset => try self.expand_k_subset_pick(f, e.a, e.b, sub_idxs, rng),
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

    fn where_of(self: *const ValuePool, id: ValueId) Where {
        comptime assert(@intFromEnum(Where.scratch) == 1);
        assert(id != none);
        if (self.shared_perm != null) return .scratch;
        return if (is_scratch(id)) .scratch else .perm;
    }

    fn enum_limit(self: *const ValuePool, default_max: u64) u64 {
        assert(default_max > 0);
        assert(self.consistent());
        return if (self.enum_cap != 0) @min(default_max, self.enum_cap) else default_max;
    }

    fn materialize(self: *ValuePool, x: ValueId) Error!ValueId {
        const e = self.get(x);
        assert(e.fin);
        assert(is_set_tag(e.tag));
        return switch (e.tag) {
            .set_enum => self.mat_set_enum(x),
            .interval => self.mat_interval(x),
            .subset => self.mat_subset(x),
            .fcn_set => self.mat_fcn_set(x),
            .rec_set, .cross => self.mat_product(x),
            .seq_set => self.mk_set_sorted(self.where_of(x), &.{self.empty_tuple}),
            .k_subset => self.mat_k_subset(x),
            .cup, .union_set => self.mat_union(x),
            .cap, .diff => self.mat_filter_binary(x),
            else => self.not_enumerable(x),
        };
    }

    fn mat_set_enum(self: *ValuePool, x: ValueId) Error!ValueId {
        const e = self.get(x);
        assert(e.tag == .set_enum and e.b != 0);
        var list: std.ArrayList(u32) = .empty;
        defer list.deinit(self.gpa);
        var k: u32 = 0;
        while (k < e.n) : (k += 1) try list.append(self.gpa, self.kid(x, k));
        try self.sort_dedup(&list);
        assert(list.items.len <= e.n);
        return self.mk_set_sorted(self.where_of(x), list.items);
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
        self.mat_out.clearRetainingCapacity();
        var v = lo;
        while (v <= hi) : (v += 1) try self.mat_out.append(
            self.gpa,
            try self.mk_int_in(where, v),
        );
        return self.set_from_mat_out(where);
    }

    fn set_from_mat_out(self: *ValuePool, where: Where) Error!ValueId {
        assert(self.consistent());
        assert(self.mat_out.items.len <= std.math.maxInt(u32));
        var copy: std.ArrayList(u32) = .empty;
        defer copy.deinit(self.gpa);
        try copy.appendSlice(self.gpa, self.mat_out.items);
        self.mat_out.clearRetainingCapacity();
        return self.mk_set_sorted(where, copy.items);
    }

    /// SUBSET B in TLC's normalized order: by size, then lexicographically.
    fn mat_subset(self: *ValuePool, x: ValueId) Error!ValueId {
        const b = self.cached_enum(self.get(x).a);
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
        self.mat_out.clearRetainingCapacity();
        var k: u32 = 0;
        while (k <= n) : (k += 1) try self.mat_combinations(where, b, n, k);
        assert(self.mat_out.items.len == @as(usize, 1) << @intCast(n));
        return self.set_from_mat_out(where);
    }

    fn mat_k_subset(self: *ValuePool, x: ValueId) Error!ValueId {
        assert(x != none);
        const e = self.get(x);
        assert(e.tag == .k_subset);
        const where = self.where_of(x);
        if (e.b == 0) return self.mk_set_sorted(where, &.{self.empty_set});
        const b = try self.elems(e.a);
        const n = self.get(b).n;
        if (e.b > n) return self.empty_set;
        self.mat_out.clearRetainingCapacity();
        try self.mat_combinations(where, b, n, e.b);
        return self.set_from_mat_out(where);
    }

    /// Direct lexicographic k-subset enumeration without materializing `SUBSET s`.
    pub fn mk_k_subset_enum(self: *ValuePool, s: ValueId, k: u32) Error!ValueId {
        assert(s != none);
        const c = try self.elems(s);
        const n = self.get(c).n;
        assert(k <= n);
        self.mat_out.clearRetainingCapacity();
        try self.mat_combinations(.scratch, c, n, k);
        return self.set_from_mat_out(.scratch);
    }

    fn mat_combinations(self: *ValuePool, where: Where, b: ValueId, n: u32, k: u32) Error!void {
        assert(k <= n);
        try self.gen_idx.resize(self.gpa, k);
        var j: u32 = 0;
        while (j < k) : (j += 1) self.gen_idx.items[j] = j;
        var guard: u64 = 0;
        while (true) : (guard += 1) {
            assert(guard <= 4_000_000);
            self.gen_kids.clearRetainingCapacity();
            for (self.gen_idx.items) |ix| try self.gen_kids.append(self.gpa, self.kid(b, ix));
            try self.mat_out.append(self.gpa, try self.set_from_gen_kids(where));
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
        assert(self.consistent());
        assert(self.gen_kids.items.len <= std.math.maxInt(u32));
        if (self.gen_kids.items.len == 0) return self.empty_set;
        var copy: std.ArrayList(u32) = .empty;
        defer copy.deinit(self.gpa);
        try copy.appendSlice(self.gpa, self.gen_kids.items);
        return self.mk_set_sorted(where, copy.items);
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
        self.mat_out.clearRetainingCapacity();
        try self.gen_idx.resize(self.gpa, n);
        @memset(self.gen_idx.items, 0);
        var vals: std.ArrayList(u32) = .empty;
        defer vals.deinit(self.gpa);
        while (true) {
            vals.clearRetainingCapacity();
            for (self.gen_idx.items) |ix| try vals.append(self.gpa, self.kid(r, ix));
            try self.mat_out.append(self.gpa, try self.mk_fcn_sorted(where, dom.items, vals.items));
            if (!odometer_step(self.gen_idx.items, m)) break;
        }
        return self.set_from_mat_out(where);
    }

    fn odometer_step(idx: []u32, m: u32) bool {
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

    fn odometer_step_sizes(idx: []u32, sizes: []const u32) bool {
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
        self.mat_out.clearRetainingCapacity();
        try self.gen_idx.resize(self.gpa, comps);
        @memset(self.gen_idx.items, 0);
        var names: std.ArrayList(u32) = .empty;
        defer names.deinit(self.gpa);
        if (e.tag == .rec_set) {
            k = 0;
            while (k < e.n) : (k += 1) try names.append(self.gpa, self.kid(x, k));
        }
        try self.product_loop(where, e.tag, sets.items, sizes.items, names.items);
        return self.set_from_mat_out(where);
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
            row.clearRetainingCapacity();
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
            try self.append_enum(&list, e.a);
            try self.append_enum(&list, e.b);
        } else {
            var k: u32 = 0;
            while (k < e.n) : (k += 1) try self.append_enum(&list, self.kid(x, k));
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
        if (e.tag == .cap and !self.get(e.a).fin) {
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

    /// Sorts deep values under TLC's order and drops duplicates (keeps the first).
    pub fn sort_dedup_slice(self: *ValuePool, items: []u32) Error!usize {
        assert(self.consistent());
        assert(items.len <= std.math.maxInt(u32));
        if (items.len < 2) return items.len;
        if (try self.strictly_sorted(items)) return items.len;
        try self.merge_sort(items, null);
        var w: usize = 1;
        var r: usize = 1;
        while (r < items.len) : (r += 1) {
            if (try self.core_cmp(items[w - 1], items[r]) == .eq) continue;
            items[w] = items[r];
            w += 1;
        }
        assert(w >= 1);
        return w;
    }

    /// Sorts deep values under TLC's order and drops duplicates (keeps the first).
    pub fn sort_dedup(self: *ValuePool, list: *std.ArrayList(u32)) Error!void {
        assert(self.consistent());
        const w = try self.sort_dedup_slice(list.items);
        truncate_list(list, w);
        assert(list.items.len == w);
    }

    fn strictly_sorted(self: *ValuePool, items: []const u32) Error!bool {
        assert(items.len <= std.math.maxInt(u32));
        assert(items.len >= 2);
        var k: usize = 1;
        while (k < items.len) : (k += 1) {
            if (try self.core_cmp(items[k - 1], items[k]) != .lt) return false;
        }
        return true;
    }

    /// Stable bottom-up merge sort (with insertion sort for tiny slices).
    /// With `keys`, `items` are indices into `keys`.
    fn merge_sort(self: *ValuePool, items: []u32, keys: ?[]const u32) Error!void {
        assert(items.len <= std.math.maxInt(u32));
        const n = items.len;
        if (n < 2) return;
        if (n <= 12) {
            var i: usize = 1;
            while (i < n) : (i += 1) {
                const cur = items[i];
                const kc = if (keys) |ks| ks[cur] else cur;
                var j = i;
                while (j > 0) {
                    const prev = items[j - 1];
                    const kp = if (keys) |ks| ks[prev] else prev;
                    if (try self.core_cmp(kc, kp) != .lt) break;
                    items[j] = prev;
                    j -= 1;
                }
                items[j] = cur;
            }
            return;
        }
        try self.sort_tmp.resize(self.gpa, n);
        var width: usize = 1;
        while (width < n) : (width *= 2) {
            var lo: usize = 0;
            while (lo < n) : (lo += 2 * width) {
                const mid = @min(lo + width, n);
                const hi = @min(lo + 2 * width, n);
                try self.merge_run(items, keys, lo, mid, hi);
            }
            @memcpy(items, self.sort_tmp.items[0..n]);
        }
        assert(width >= n);
    }

    fn merge_run(
        self: *ValuePool,
        items: []u32,
        keys: ?[]const u32,
        lo: usize,
        mid: usize,
        hi: usize,
    ) Error!void {
        assert(lo <= mid);
        assert(mid <= hi);
        var i = lo;
        var j = mid;
        var o = lo;
        while (i < mid and j < hi) : (o += 1) {
            const ki = if (keys) |ks| ks[items[i]] else items[i];
            const kj = if (keys) |ks| ks[items[j]] else items[j];
            if (try self.core_cmp(kj, ki) == .lt) {
                self.sort_tmp.items[o] = items[j];
                j += 1;
            } else {
                self.sort_tmp.items[o] = items[i];
                i += 1;
            }
        }
        while (i < mid) : (i += 1) {
            self.sort_tmp.items[o] = items[i];
            o += 1;
        }
        while (j < hi) : (j += 1) {
            self.sort_tmp.items[o] = items[j];
            o += 1;
        }
    }

    // ---------------------------------------------------------------- comparison

    /// TLC's total order (used for set normalization). Fails for incomparable values.
    pub fn value_cmp(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
        assert(a != none);
        assert(b != none);
        try self.ensure(.deep, a);
        try self.ensure(.deep, b);
        return self.core_cmp(a, b);
    }

    fn kind_name(t: Tag) []const u8 {
        const name: []const u8 = switch (t) {
            .bool_v => "boolean",
            .int_v => "integer",
            .str_v => "string",
            .model_v => "model value",
            .tuple => "tuple",
            .record => "record",
            .fcn => "function",
            .undef => "undefined value",
            .lazy_fcn => "function",
            else => "set",
        };
        assert(name.len > 0);
        return name;
    }

    fn cmp_fail(self: *ValuePool, a: ValueId, b: ValueId) Error {
        assert(a != none);
        assert(b != none);
        const ta = self.get(a).tag;
        self.msg_reset();
        try self.msg_print("Attempted to compare {s} ", .{kind_name(ta)});
        try self.msg_val(a);
        try self.msg_print(" with non-{s}:\n", .{kind_name(ta)});
        try self.msg_val(b);
        return error.EvalFailed;
    }

    /// Order on deep values; pairs still to compare live on `cmp_stack` (lexicographic: the first
    /// unequal pair decides).
    fn core_cmp(self: *ValuePool, a0: ValueId, b0: ValueId) Error!std.math.Order {
        assert(a0 != none);
        assert(b0 != none);
        if (a0 == b0) return .eq;
        const ea = self.get(a0);
        const eb = self.get(b0);
        if (ea.tag == eb.tag) {
            switch (ea.tag) {
                .int_v, .bool_v => return std.math.order(ea.i, eb.i),
                .str_v => return std.math.order(ea.a, eb.a),
                .model_v => {
                    if (ea.b != eb.b) try self.check_model_compat(ea.a, eb.a);
                    return std.math.order(ea.a, eb.a);
                },
                .record => if (ea.n == eb.n) {
                    if (try self.try_cmp_record_inline(a0, b0, ea.n)) |ord| return ord;
                },
                else => {},
            }
        }
        const base = self.cmp_stack.items.len;
        defer truncate_list(&self.cmp_stack, base);
        try self.cmp_stack.ensureUnusedCapacity(self.gpa, 2);
        self.cmp_stack.appendAssumeCapacity(a0);
        self.cmp_stack.appendAssumeCapacity(b0);
        while (self.cmp_stack.items.len > base) {
            const len = self.cmp_stack.items.len;
            const a = self.cmp_stack.items[len - 2];
            const b = self.cmp_stack.items[len - 1];
            truncate_list(&self.cmp_stack, len - 2);
            if (a == b) continue;
            const o = try self.cmp_step(a, b);
            if (o != .eq) return o;
        }
        return .eq;
    }

    fn model_type(self: *const ValuePool, s: StrId) ?u8 {
        assert(s != intern.invalid_id);
        assert(s < self.strings.count());
        const t = self.strings.get(s);
        return if (t.len > 2 and t[1] == '_') t[0] else null;
    }

    fn check_model_compat(self: *ValuePool, a: StrId, b: StrId) Error!void {
        assert(a != intern.invalid_id);
        assert(b != intern.invalid_id);
        if (a == b) return;
        if (self.model_type(a) != self.model_type(b)) {
            return self.fail(
                "Attempted to compare the differently-typed model values {s} and {s}",
                .{ self.strings.get(a), self.strings.get(b) },
            );
        }
    }

    inline fn try_cmp_scalar(self: *const ValuePool, a: ValueId, b: ValueId) ?std.math.Order {
        assert(a != none and b != none);
        if (a == b) return .eq;
        const ea = self.get(a);
        const eb = self.get(b);
        if (ea.tag != eb.tag) return null;
        return switch (ea.tag) {
            .int_v, .bool_v => std.math.order(ea.i, eb.i),
            .str_v => std.math.order(ea.a, eb.a),
            .model_v => if (ea.b == eb.b) std.math.order(ea.a, eb.a) else null,
            else => null,
        };
    }

    fn try_cmp_record_inline(
        self: *const ValuePool,
        a: ValueId,
        b: ValueId,
        n: u32,
    ) Error!?std.math.Order {
        assert(a != none and b != none);
        const ak = self.kids_slice(a);
        const bk = self.kids_slice(b);
        assert(ak.len == n * 2 and bk.len == n * 2);
        for (ak[0..n], bk[0..n]) |ka, kb| {
            const o = std.math.order(ka, kb);
            if (o != .eq) return o;
        }
        for (ak[n..], bk[n..]) |va, vb| {
            const o = self.try_cmp_scalar(va, vb) orelse return null;
            if (o != .eq) return o;
        }
        return .eq;
    }

    fn cmp_slice_fast(
        self: *ValuePool,
        a: ValueId,
        a_off: u32,
        b: ValueId,
        b_off: u32,
        count: u32,
    ) Error!std.math.Order {
        assert(a != none and b != none);
        const ak = self.kids_slice(a)[a_off..][0..count];
        const bk = self.kids_slice(b)[b_off..][0..count];
        for (ak, bk, 0..) |va, vb, k| {
            if (self.try_cmp_scalar(va, vb)) |o| {
                if (o != .eq) return o;
                continue;
            }
            const rem: u32 = count - @as(u32, @intCast(k));
            try self.push_pairs_rev(
                &self.cmp_stack,
                a,
                a_off + @as(u32, @intCast(k)),
                b,
                b_off + @as(u32, @intCast(k)),
                rem,
            );
            return .eq;
        }
        return .eq;
    }

    fn cmp_step(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
        assert(a != none);
        assert(b != none);
        const ea = self.get(a);
        const eb = self.get(b);
        if (ea.tag == eb.tag) {
            switch (ea.tag) {
                .int_v, .bool_v => return std.math.order(ea.i, eb.i),
                .str_v => return std.math.order(ea.a, eb.a),
                .model_v => {
                    if (ea.b != eb.b) try self.check_model_compat(ea.a, eb.a);
                    return std.math.order(ea.a, eb.a);
                },
                else => {},
            }
        }
        if (ea.tag == .model_v) {
            if (ea.b != 0) return self.cmp_fail(a, b);
            return .lt;
        }
        if (eb.tag == .model_v) {
            if (eb.b != 0) return self.cmp_fail(a, b);
            return .gt;
        }
        if (is_scalar(ea.tag) or is_scalar(eb.tag)) return self.cmp_fail(a, b);
        const sa = is_set_tag(ea.tag);
        const sb = is_set_tag(eb.tag);
        if (sa and sb) return self.cmp_sets(a, b);
        if (sa or sb) return self.cmp_fail(a, b);
        if (!self.is_fcn_like(a) or !self.is_fcn_like(b)) return self.cmp_fail(a, b);
        return self.cmp_fcns(a, b);
    }

    fn is_scalar(t: Tag) bool {
        return t == .int_v or t == .bool_v or t == .str_v or t == .undef;
    }

    fn is_inf(t: Tag) bool {
        return t == .inf_nat or t == .inf_int or t == .inf_real or t == .inf_string;
    }

    fn cmp_sets(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
        assert(a != none);
        assert(b != none);
        const ea = self.get(a);
        const eb = self.get(b);
        if (is_inf(ea.tag) and is_inf(eb.tag)) return std.math.order(
            @intFromEnum(ea.tag),
            @intFromEnum(eb.tag),
        );
        if (is_inf(ea.tag) or is_inf(eb.tag)) {
            const u = if (is_inf(ea.tag)) a else b;
            const o = if (is_inf(ea.tag)) b else a;
            self.msg_reset();
            try self.msg_text("Attempted to compare overridden value ");
            try self.msg_val(u);
            try self.msg_text(" with non-overridden value:\n");
            try self.msg_val(o);
            return error.EvalFailed;
        }
        if (ea.tag == .k_subset and eb.tag == .k_subset) {
            if (!ea.fin and !eb.fin) {
                if (ea.b != eb.b) return std.math.order(ea.b, eb.b);
                try self.cmp_stack.append(self.gpa, ea.a);
                try self.cmp_stack.append(self.gpa, eb.a);
                return .eq;
            }
            if (ea.b == eb.b and (ea.i > 50 or eb.i > 50)) {
                try self.cmp_stack.append(self.gpa, ea.a);
                try self.cmp_stack.append(self.gpa, eb.a);
                return .eq;
            }
            const ia = self.get(ea.a).tag;
            const same_base = is_inf(ia) and ia == self.get(eb.a).tag;
            if (same_base and ea.b != eb.b) return std.math.order(ea.b, eb.b);
        }
        const ka = self.known_size(a);
        const kb = self.known_size(b);
        if (ka >= 0 and kb >= 0 and ka != kb) return std.math.order(ka, kb);
        if (ea.tag == .k_subset and eb.tag == .subset and ea.b > 0) return .lt;
        if (ea.tag == .subset and eb.tag == .k_subset and eb.b > 0) return .gt;
        if (ea.tag == .subset and eb.tag == .subset and
            (self.known_size(ea.a) > subset_enum_max or self.known_size(eb.a) > subset_enum_max))
        {
            try self.cmp_stack.append(self.gpa, ea.a);
            try self.cmp_stack.append(self.gpa, eb.a);
            return .eq;
        }
        const ca = try self.enum_for_core(a);
        const cb = try self.enum_for_core(b);
        const na = self.get(ca).n;
        const nb = self.get(cb).n;
        if (na != nb) return std.math.order(na, nb);
        try self.push_pairs_rev(&self.cmp_stack, ca, 0, cb, 0, na);
        return .eq;
    }

    fn enum_for_core(self: *ValuePool, s: ValueId) Error!ValueId {
        assert(s != none);
        const e = self.get(s);
        assert(is_set_tag(e.tag));
        if (!e.fin) return self.not_enumerable(s);
        const c = self.cached_enum(s);
        if (c != none) return c;
        if (e.tag == .k_subset) {
            const mat = try self.materialize(s);
            if (self.is_readonly_id(s)) {
                try self.worker_enums.put(self.gpa, s, mat);
            } else {
                self.arena_of(s).enums.items[self.local_slot(s)] = mat;
            }
            return mat;
        }
        return self.fail(
            "Internal error: a lazy set was used before it was enumerated.",
            .{},
        );
    }

    /// Pushes (x[xs+k], y[ys+k]) for k = count-1 .. 0, so that pair 0 is popped first.
    fn push_pairs_rev(
        self: *ValuePool,
        stack: *std.ArrayList(u32),
        x: ValueId,
        xs: u32,
        y: ValueId,
        ys: u32,
        count: u32,
    ) Error!void {
        assert(x != none and y != none);
        assert(xs + count <= kid_slots(self.get(x)));
        assert(ys + count <= kid_slots(self.get(y)));
        const xk = self.kids_slice(x)[xs .. xs + count];
        const yk = self.kids_slice(y)[ys .. ys + count];
        try stack.ensureUnusedCapacity(self.gpa, @as(usize, count) * 2);
        var k: u32 = count;
        while (k > 0) {
            k -= 1;
            stack.appendAssumeCapacity(xk[k]);
            stack.appendAssumeCapacity(yk[k]);
        }
    }

    fn cmp_fcns(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
        assert(a != none);
        assert(b != none);
        const ea = self.get(a);
        const eb = self.get(b);
        if (ea.n != eb.n) return std.math.order(ea.n, eb.n);
        if (ea.tag == .tuple and eb.tag == .tuple) {
            return self.cmp_slice_fast(a, 0, b, 0, ea.n);
        }
        if (ea.tag == .record and eb.tag == .record) {
            const an = self.kids_slice(a)[0..ea.n];
            const bn = self.kids_slice(b)[0..eb.n];
            for (an, bn) |ka, kb| {
                const o = std.math.order(ka, kb);
                if (o != .eq) return o;
            }
            return self.cmp_slice_fast(a, ea.n, b, eb.n, ea.n);
        }
        if (ea.tag == .fcn and eb.tag == .fcn) {
            const ad = self.kids_slice(a)[0..ea.n];
            const bd = self.kids_slice(b)[0..eb.n];
            if (std.mem.eql(u32, ad, bd)) {
                return self.cmp_slice_fast(a, ea.n, b, eb.n, ea.n);
            }
        }
        var k: u32 = ea.n;
        while (k > 0) {
            k -= 1;
            try self.cmp_stack.append(self.gpa, self.fcn_val_at(a, k));
            try self.cmp_stack.append(self.gpa, self.fcn_val_at(b, k));
        }
        k = ea.n;
        while (k > 0) {
            k -= 1;
            try self.cmp_stack.append(self.gpa, try self.fcn_dom_at(a, k));
            try self.cmp_stack.append(self.gpa, try self.fcn_dom_at(b, k));
        }
        return .eq;
    }

    // ---------------------------------------------------------------- equality

    /// TLA+ equality with TLC's errors for values of different kinds.
    pub fn value_eq(self: *ValuePool, a: ValueId, b: ValueId) Error!bool {
        assert(a != none);
        assert(b != none);
        if (a == b) return true;
        const ea = self.get(a);
        const eb = self.get(b);
        if (ea.tag == eb.tag) {
            switch (ea.tag) {
                .int_v, .bool_v => return ea.i == eb.i,
                .str_v => return ea.a == eb.a,
                .model_v => {
                    if (ea.b != eb.b) try self.check_model_compat(ea.a, eb.a);
                    return ea.a == eb.a;
                },
                else => {},
            }
        }
        if (ea.tag == .set_enum and eb.tag == .set_enum and
            ea.b == 0 and eb.b == 0 and ea.n != eb.n) return false;
        if ((ea.tag == .k_subset and ea.b > 0 and eb.tag == .subset) or
            (eb.tag == .k_subset and eb.b > 0 and ea.tag == .subset)) return false;
        if (!self.is_deep(a)) try self.ensure(.deep, a);
        if (!self.is_deep(b)) try self.ensure(.deep, b);
        return self.core_eq(a, b);
    }

    fn eq_fail(self: *ValuePool, a: ValueId, b: ValueId) Error {
        assert(a != none);
        assert(b != none);
        const ta = self.get(a).tag;
        self.msg_reset();
        try self.msg_print("Attempted to check equality of {s} ", .{kind_name(ta)});
        try self.msg_val(a);
        try self.msg_print(" with non-{s}:\n", .{kind_name(ta)});
        try self.msg_val(b);
        return error.EvalFailed;
    }

    fn core_eq(self: *ValuePool, a0: ValueId, b0: ValueId) Error!bool {
        assert(a0 != none);
        assert(b0 != none);
        if (a0 == b0) return true;
        const ea = self.get(a0);
        const eb = self.get(b0);
        if (ea.tag == eb.tag) {
            switch (ea.tag) {
                .int_v, .bool_v => return ea.i == eb.i,
                .str_v => return ea.a == eb.a,
                .model_v => {
                    if (ea.b != eb.b) try self.check_model_compat(ea.a, eb.a);
                    return ea.a == eb.a;
                },
                else => {},
            }
        }
        const base = self.eq_stack.items.len;
        defer truncate_list(&self.eq_stack, base);
        try self.eq_stack.ensureUnusedCapacity(self.gpa, 2);
        self.eq_stack.appendAssumeCapacity(a0);
        self.eq_stack.appendAssumeCapacity(b0);
        while (self.eq_stack.items.len > base) {
            const len = self.eq_stack.items.len;
            const a = self.eq_stack.items[len - 2];
            const b = self.eq_stack.items[len - 1];
            truncate_list(&self.eq_stack, len - 2);
            if (a == b) continue;
            if (!try self.eq_step(a, b)) return false;
        }
        return true;
    }

    fn eq_slice_fast(
        self: *ValuePool,
        a: ValueId,
        a_off: u32,
        b: ValueId,
        b_off: u32,
        count: u32,
    ) Error!bool {
        assert(a != none and b != none);
        const ak = self.kids_slice(a)[a_off..][0..count];
        const bk = self.kids_slice(b)[b_off..][0..count];
        for (ak, bk, 0..) |va, vb, k| {
            if (self.try_cmp_scalar(va, vb)) |o| {
                if (o != .eq) return false;
                continue;
            }
            const rem: u32 = count - @as(u32, @intCast(k));
            try self.push_pairs_rev(
                &self.eq_stack,
                a,
                a_off + @as(u32, @intCast(k)),
                b,
                b_off + @as(u32, @intCast(k)),
                rem,
            );
            return true;
        }
        return true;
    }

    fn eq_step(self: *ValuePool, a: ValueId, b: ValueId) Error!bool {
        assert(a != none);
        assert(b != none);
        const ea = self.get(a);
        const eb = self.get(b);
        if (ea.tag == eb.tag) {
            switch (ea.tag) {
                .int_v, .bool_v => return ea.i == eb.i,
                .str_v => return ea.a == eb.a,
                .model_v => {
                    if (ea.b != eb.b) try self.check_model_compat(ea.a, eb.a);
                    return ea.a == eb.a;
                },
                else => {},
            }
        }
        if (ea.tag == .model_v) {
            if (ea.b != 0) return self.eq_fail(a, b);
            return false;
        }
        if (eb.tag == .model_v) {
            if (eb.b != 0) return self.eq_fail(a, b);
            return false;
        }
        if (is_scalar(ea.tag) or is_scalar(eb.tag)) return self.eq_fail(a, b);
        const sa = is_set_tag(ea.tag);
        const sb = is_set_tag(eb.tag);
        if (sa and sb) return self.eq_sets(a, b);
        if (sa or sb) return self.eq_fail(a, b);
        if (!self.is_fcn_like(a) or !self.is_fcn_like(b)) {
            const both_lazy = ea.tag == .lazy_fcn and eb.tag == .lazy_fcn;
            if (both_lazy and ea.b == eb.b and ea.n == 0 and eb.n == 0) return true;
            return self.eq_fail(a, b);
        }
        if (ea.tag != eb.tag or ea.n != eb.n) return false;
        if (ea.tag == .record) {
            const an = self.kids_slice(a)[0..ea.n];
            const bn = self.kids_slice(b)[0..eb.n];
            if (!std.mem.eql(u32, an, bn)) return false;
            return self.eq_slice_fast(a, ea.n, b, eb.n, ea.n);
        }
        if (ea.tag == .tuple) return self.eq_slice_fast(a, 0, b, 0, ea.n);
        const ad = self.kids_slice(a)[0..ea.n];
        const bd = self.kids_slice(b)[0..eb.n];
        if (std.mem.eql(u32, ad, bd)) return self.eq_slice_fast(a, ea.n, b, eb.n, ea.n);
        try self.push_pairs_rev(&self.eq_stack, a, 0, b, 0, kid_slots(ea));
        return true;
    }

    fn eq_sets(self: *ValuePool, a: ValueId, b: ValueId) Error!bool {
        assert(a != none);
        assert(b != none);
        const ea = self.get(a);
        const eb = self.get(b);
        if (ea.tag == .interval and eb.tag == .interval) {
            const s1 = @max(0, self.interval_hi(a) - ea.i + 1);
            const s2 = @max(0, self.interval_hi(b) - eb.i + 1);
            return s1 == s2 and (s1 == 0 or ea.i == eb.i);
        }
        const ka = self.known_size(a);
        const kb = self.known_size(b);
        if (ka >= 0 and kb >= 0 and ka != kb) return false;
        if ((ea.tag == .k_subset and ea.b > 0 and eb.tag == .subset) or
            (eb.tag == .k_subset and eb.b > 0 and ea.tag == .subset)) return false;
        if (ea.tag == .k_subset and eb.tag == .k_subset and ea.b > 0 and eb.b > 0) {
            if (ea.b != eb.b and ka > 0 and kb > 0) return false;
            if (ea.b == eb.b) {
                try self.eq_stack.append(self.gpa, ea.a);
                try self.eq_stack.append(self.gpa, eb.a);
                return true;
            }
        }
        if (ea.tag == .subset and eb.tag == .subset) {
            try self.eq_stack.append(self.gpa, ea.a);
            try self.eq_stack.append(self.gpa, eb.a);
            return true;
        }
        if (!ea.fin or !eb.fin) return self.eq_lazy_sets(a, b);
        const ca = try self.enum_for_core(a);
        const cb = try self.enum_for_core(b);
        if (self.get(ca).n != self.get(cb).n) return false;
        try self.push_pairs_rev(&self.eq_stack, ca, 0, cb, 0, self.get(ca).n);
        return true;
    }

    fn eq_lazy_sets(self: *ValuePool, a: ValueId, b: ValueId) Error!bool {
        assert(a != none);
        const ea = self.get(a);
        const eb = self.get(b);
        assert(!ea.fin or !eb.fin);
        if (is_inf(ea.tag) and is_inf(eb.tag)) return ea.tag == eb.tag;
        if (ea.tag == .any_set and eb.tag == .any_set) return true;
        if (ea.tag == .k_subset and eb.tag == .k_subset and ea.b > 0 and eb.b > 0) {
            if (ea.b != eb.b) return false;
            try self.eq_stack.append(self.gpa, ea.a);
            try self.eq_stack.append(self.gpa, eb.a);
            return true;
        }
        if ((ea.tag == .k_subset and ea.b > 0 and eb.tag == .subset) or
            (eb.tag == .k_subset and eb.b > 0 and ea.tag == .subset))
        {
            return false;
        }
        if (ea.tag == eb.tag and (ea.tag == .seq_set or ea.tag == .subset)) {
            try self.eq_stack.append(self.gpa, ea.a);
            try self.eq_stack.append(self.gpa, eb.a);
            return true;
        }
        if (ea.tag == .rec_set and eb.tag == .rec_set and ea.n == eb.n) {
            var k: u32 = 0;
            while (k < ea.n) : (k += 1) {
                if (self.kid(a, k) != self.kid(b, k)) return false;
            }
            try self.push_pairs_rev(&self.eq_stack, a, ea.n, b, eb.n, ea.n);
            return true;
        }
        if (ea.tag == .fcn_set and eb.tag == .fcn_set) {
            if (self.known_size(ea.a) == 0 and self.known_size(eb.a) == 0) return true;
            try self.eq_stack.append(self.gpa, ea.b);
            try self.eq_stack.append(self.gpa, eb.b);
            try self.eq_stack.append(self.gpa, ea.a);
            try self.eq_stack.append(self.gpa, eb.a);
            return true;
        }
        if (ea.tag == .cross and eb.tag == .cross and ea.n == eb.n) {
            try self.push_pairs_rev(&self.eq_stack, a, 0, b, 0, ea.n);
            return true;
        }
        if (ea.fin != eb.fin) return false;
        return self.fail("Attempted to check equality of two non-enumerable sets.", .{});
    }

    // ---------------------------------------------------------------- membership

    /// Step result for resumable membership checking (`mem_begin` / `mem_step`).
    pub const MemStep = union(enum) {
        done: bool,
        /// `val` passed the base set of a lazy `filter_set`; caller evaluates predicate `handle`.
        filter: struct { handle: u32, val: ValueId },
    };

    /// Fast membership path for `.interval` and sorted `.set_enum`; returns null for other sets.
    pub fn try_fast_contains(self: *ValuePool, s: ValueId, v: ValueId) Error!?bool {
        assert(s != none);
        assert(v != none);
        const es = self.get(s);
        if (es.tag == .interval) {
            const ev = self.get(v);
            if (ev.tag == .int_v) {
                const hi = self.interval_hi(s);
                return ev.i >= es.i and ev.i <= hi;
            }
            if (!ev.deep) try self.ensure(.deep, v);
            return try self.mem_interval(s, v);
        }
        if (es.tag == .set_enum and es.b == 0 and es.deep) {
            if (!self.get(v).deep) try self.ensure(.deep, v);
            return (try self.bsearch_kids(s, 0, es.n, v)) != null;
        }
        return null;
    }

    /// v \in s. Membership goals live on `mem_stack` as (kind, set, value, extra) quadruples;
    /// `or_alt` and `not_mark` entries implement \cup, UNION and \ by backtracking.
    pub fn contains(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        assert(v != none);
        if (try self.try_fast_contains(s, v)) |yes| return yes;
        if (!self.is_set(s)) return self.fail_value(
            "Attempted to check membership in the non-set value\n",
            s,
            "",
        );
        if (!self.get(v).deep) try self.ensure(.deep, v);
        try self.ensure(.prep, s);
        return self.core_contains(s, v);
    }

    /// Starts a resumable membership check `v \in s` on `mem_stack`, returning its base index.
    pub fn mem_begin(self: *ValuePool, s: ValueId, v: ValueId) Error!usize {
        assert(s != none);
        assert(v != none);
        if (!self.is_set(s)) return self.fail_value(
            "Attempted to check membership in the non-set value\n",
            s,
            "",
        );
        if (!self.get(v).deep) try self.ensure(.deep, v);
        try self.ensure(.prep, s);
        const base = self.mem_stack.items.len;
        try self.mem_push(.goal, s, v, 0);
        return base;
    }

    /// Advances the membership check anchored at `base`; pass `filter_ok` when resuming from a
    /// `.filter` yield (null on the initial call). On `.done` or error, restores `mem_stack` to
    /// `base`.
    pub fn mem_step(self: *ValuePool, base: usize, filter_ok: ?bool) Error!MemStep {
        assert(self.consistent());
        assert(self.mem_stack.items.len >= base);
        errdefer truncate_list(&self.mem_stack, base);
        if (filter_ok) |ok| {
            if (!ok and !try self.mem_backtrack(base)) {
                truncate_list(&self.mem_stack, base);
                return .{ .done = false };
            }
        }
        while (self.mem_stack.items.len > base) {
            const len = self.mem_stack.items.len;
            const kind: Mem = @enumFromInt(self.mem_stack.items[len - 4]);
            const s = self.mem_stack.items[len - 3];
            const v = self.mem_stack.items[len - 2];
            truncate_list(&self.mem_stack, len - 4);
            if (kind == .filter_pred) return .{ .filter = .{ .handle = s, .val = v } };
            const ok = switch (kind) {
                .goal => try self.mem_goal(s, v),
                .or_alt, .union_alt => true,
                .not_mark => false,
                .filter_pred => unreachable,
            };
            if (ok) continue;
            if (!try self.mem_backtrack(base)) {
                truncate_list(&self.mem_stack, base);
                return .{ .done = false };
            }
        }
        assert(self.mem_stack.items.len == base);
        return .{ .done = true };
    }

    const Mem = enum(u32) { goal, or_alt, union_alt, not_mark, filter_pred };

    fn mem_push(self: *ValuePool, kind: Mem, s: u32, v: u32, extra: u32) Error!void {
        assert(self.mem_stack.items.len % 4 == 0);
        try self.mem_stack.appendSlice(self.gpa, &.{ @intFromEnum(kind), s, v, extra });
        assert(self.mem_stack.items.len % 4 == 0);
    }

    fn core_contains(self: *ValuePool, s0: ValueId, v0: ValueId) Error!bool {
        assert(s0 != none);
        assert(v0 != none);
        const base = self.mem_stack.items.len;
        defer truncate_list(&self.mem_stack, base);
        try self.mem_push(.goal, s0, v0, 0);
        return switch (try self.mem_step(base, null)) {
            .done => |yes| yes,
            .filter => self.fail(
                "TLC cannot check membership in a lazily filtered set nested inside a" ++
                    "nother set here.",
                .{},
            ),
        };
    }

    /// After a failed goal: resume at the nearest alternative. Returns false when none is left.
    fn mem_backtrack(self: *ValuePool, base: usize) Error!bool {
        assert(self.consistent());
        assert(self.mem_stack.items.len >= base);
        while (self.mem_stack.items.len > base) {
            const len = self.mem_stack.items.len;
            const kind: Mem = @enumFromInt(self.mem_stack.items[len - 4]);
            const s = self.mem_stack.items[len - 3];
            const v = self.mem_stack.items[len - 2];
            const extra = self.mem_stack.items[len - 1];
            truncate_list(&self.mem_stack, len - 4);
            switch (kind) {
                .goal, .filter_pred => {},
                .or_alt => {
                    try self.mem_push(.goal, s, v, 0);
                    return true;
                },
                .union_alt => {
                    const n = self.get(s).n;
                    if (extra + 1 < n) try self.mem_push(.union_alt, s, v, extra + 1);
                    try self.mem_push(.goal, self.kid(s, extra), v, 0);
                    return true;
                },
                .not_mark => return true,
            }
        }
        return false;
    }

    /// Checks one goal, pushing sub-goals (all of which must hold). Returns false on failure.
    fn mem_goal(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        assert(v != none);
        const e = self.get(s);
        const c = if (is_derived(e.tag)) self.cached_enum(s) else none;
        if (c != none) return (try self.bsearch_kids(c, 0, self.get(c).n, v)) != null;
        return switch (e.tag) {
            .set_enum => self.mem_set_enum(s, e, v),
            .interval => self.mem_interval(s, v),
            .subset, .k_subset => self.mem_subset(s, v),
            .fcn_set => self.mem_fcn_set(s, v),
            .rec_set => self.mem_rec_set(s, v),
            .cross => self.mem_cross(s, v),
            .seq_set => self.mem_seq(s, v),
            .inf_nat, .inf_int, .inf_real, .inf_string => self.mem_inf(s, v),
            .any_set => true,
            .cup => blk: {
                try self.mem_push(.or_alt, e.b, v, 0);
                try self.mem_push(.goal, e.a, v, 0);
                break :blk true;
            },
            .cap => blk: {
                try self.mem_push(.goal, e.b, v, 0);
                try self.mem_push(.goal, e.a, v, 0);
                break :blk true;
            },
            .diff => self.mem_diff(s, v),
            .union_set => self.mem_union(s, v),
            .filter_set => blk: {
                try self.mem_push(.filter_pred, e.b, v, 0);
                try self.mem_push(.goal, e.a, v, 0);
                break :blk true;
            },
            else => self.fail_value("Attempted to check membership in the non-set value\n", s, ""),
        };
    }

    fn mem_set_enum(self: *ValuePool, s: ValueId, e: Entry, v: ValueId) Error!bool {
        assert(e.tag == .set_enum);
        assert(v != none);
        if (e.b == 0) return (try self.bsearch_kids(s, 0, e.n, v)) != null;
        if (self.cached_enum(s) != none) {
            const c = self.cached_enum(s);
            return (try self.bsearch_kids(c, 0, self.get(c).n, v)) != null;
        }
        var k: u32 = 0;
        while (k < e.n) : (k += 1) {
            if (try self.value_eq(self.kid(s, k), v)) return true;
        }
        return false;
    }

    fn mem_diff(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        const e = self.get(s);
        assert(e.tag == .diff);
        // v \in a, then NOT (v \in b): the goal on b runs above a not_mark. If it succeeds the
        // mark turns that into a failure; if it fails, backtracking stops at the mark and resumes.
        try self.mem_push(.goal, e.a, v, 0);
        try self.mem_push(.not_mark, 0, 0, 0);
        try self.mem_push(.goal, e.b, v, 0);
        return true;
    }

    fn mem_union(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        const e = self.get(s);
        assert(e.tag == .union_set);
        if (e.n == 0) return false;
        if (e.n > 1) try self.mem_push(.union_alt, s, v, 1);
        try self.mem_push(.goal, self.kid(s, 0), v, 0);
        return true;
    }

    fn mem_interval(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        assert(v != none);
        const e = self.get(s);
        const ev = self.get(v);
        const hi = self.interval_hi(s);
        if (ev.tag == .int_v) return ev.i >= e.i and ev.i <= hi;
        if (hi < e.i or (ev.tag == .model_v and ev.b == 0)) return false;
        self.msg_reset();
        try self.msg_text("Attempted to check if the value:\n");
        try self.msg_val(v);
        try self.msg_text("\nis in the integer interval ");
        try self.msg_val(s);
        return error.EvalFailed;
    }

    fn mem_check_slice_simple(self: *const ValuePool, s: ValueId, vals: []const ValueId) ?bool {
        assert(s != none);
        assert(self.consistent());
        const es = self.get(s);
        switch (es.tag) {
            .interval => {
                const lo = es.i;
                const hi = self.interval_hi(s);
                for (vals) |v| {
                    const ev = self.get(v);
                    if (ev.tag != .int_v) return null;
                    if (ev.i < lo or ev.i > hi) return false;
                }
                return true;
            },
            .inf_nat => {
                for (vals) |v| {
                    const ev = self.get(v);
                    if (ev.tag != .int_v) return null;
                    if (ev.i < 0) return false;
                }
                return true;
            },
            .inf_int => {
                for (vals) |v| {
                    if (self.get(v).tag != .int_v) return null;
                }
                return true;
            },
            .set_enum => if (es.b == 0 and es.n == 2) {
                if (self.get(self.kid(s, 0)).tag == .bool_v and
                    self.get(self.kid(s, 1)).tag == .bool_v)
                {
                    for (vals) |v| {
                        if (self.get(v).tag != .bool_v) return null;
                    }
                    return true;
                }
            },
            else => {},
        }
        return null;
    }

    fn mem_subset(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        assert(v != none);
        const e = self.get(s);
        const ev = self.get(v);
        if (!is_set_tag(ev.tag)) {
            self.msg_reset();
            try self.msg_text("Attempted to check if the non-set value:\n");
            try self.msg_val(v);
            try self.msg_text("\nis in ");
            try self.msg_val(s);
            return error.EvalFailed;
        }
        if (!ev.fin) {
            if (e.tag == .k_subset) return false;
            return self.fail(
                "Attempted to check if a non-enumerable set is an element of SUBSET",
                .{},
            );
        }
        const c = try self.enum_for_core(v);
        const n = self.get(c).n;
        if (e.tag == .k_subset and n != e.b) return false;
        if (self.mem_check_slice_simple(e.a, self.kids_slice(c)[0..n])) |res| return res;
        var k: u32 = n;
        while (k > 0) {
            k -= 1;
            try self.mem_push(.goal, e.a, self.kid(c, k), 0);
        }
        return true;
    }

    fn mem_fcn_set(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        assert(v != none);
        const e = self.get(s);
        const ev = self.get(v);
        if (!self.is_fcn_like(v)) {
            if (ev.tag == .model_v or ev.tag == .lazy_fcn) return false;
            self.msg_reset();
            try self.msg_text("Attempted to check if \n");
            try self.msg_val(v);
            try self.msg_text("\nwhich is not a TLC function value, is in the set of functions:\n");
            try self.msg_val(s);
            return error.EvalFailed;
        }
        if (!try self.same_domain(v, e.a)) return false;
        const vals = if (ev.tag == .tuple)
            self.kids_slice(v)[0..ev.n]
        else
            self.kids_slice(v)[ev.n .. ev.n * 2];
        if (self.mem_check_slice_simple(e.b, vals)) |res| return res;
        var k: u32 = ev.n;
        while (k > 0) {
            k -= 1;
            try self.mem_push(.goal, e.b, vals[k], 0);
        }
        return true;
    }

    fn same_domain(self: *ValuePool, f: ValueId, dom: ValueId) Error!bool {
        assert(f != none);
        const ef = self.get(f);
        const ed = self.get(dom);
        assert(self.is_fcn_like(f));
        if (ed.tag == .interval) {
            const lo = ed.i;
            const hi = self.interval_hi(dom);
            const size: i64 = @max(0, hi - lo + 1);
            if (size != ef.n) return false;
            if (size == 0) return true;
            if (ef.tag == .tuple) return lo == 1;
            if (ef.tag != .fcn) return false;
            // A function over lo..hi (lo /= 1) keeps its sorted integer domain explicitly.
            var j: u32 = 0;
            while (j < ef.n) : (j += 1) {
                const d = self.get(self.kid(f, j));
                if (d.tag != .int_v or d.i != lo + j) return false;
            }
            return true;
        }
        const c = try self.enum_for_core(dom);
        if (self.get(c).n != ef.n) return false;
        var k: u32 = 0;
        while (k < ef.n) : (k += 1) {
            if (!try self.core_eq(try self.fcn_dom_at(f, k), self.kid(c, k))) return false;
        }
        return true;
    }

    fn mem_rec_set(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        assert(v != none);
        const e = self.get(s);
        const ev = self.get(v);
        if (ev.tag != .record or ev.n != e.n) return false;
        var k: u32 = 0;
        while (k < e.n) : (k += 1) {
            if (self.kid(s, k) != self.kid(v, k)) return false;
        }
        k = e.n;
        while (k > 0) {
            k -= 1;
            try self.mem_push(.goal, self.kid(s, e.n + k), self.kid(v, e.n + k), 0);
        }
        return true;
    }

    fn mem_cross(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        const e = self.get(s);
        const ev = self.get(v);
        if (ev.tag != .tuple or ev.n != e.n) return false;
        assert(e.n > 0);
        var k: u32 = e.n;
        while (k > 0) {
            k -= 1;
            try self.mem_push(.goal, self.kid(s, k), self.kid(v, k), 0);
        }
        return true;
    }

    fn mem_seq(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        const e = self.get(s);
        const ev = self.get(v);
        assert(e.tag == .seq_set);
        if (ev.tag != .tuple) return false;
        const vals = self.kids_slice(v)[0..ev.n];
        if (self.mem_check_slice_simple(e.a, vals)) |res| return res;
        var k: u32 = ev.n;
        while (k > 0) {
            k -= 1;
            try self.mem_push(.goal, e.a, vals[k], 0);
        }
        return true;
    }

    fn mem_inf(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
        assert(s != none);
        const t = self.get(s).tag;
        const ev = self.get(v);
        assert(is_inf(t));
        switch (t) {
            .inf_nat => if (ev.tag == .int_v) return ev.i >= 0,
            .inf_int, .inf_real => if (ev.tag == .int_v) return true,
            .inf_string => if (ev.tag == .str_v) return true,
            else => unreachable,
        }
        if (ev.tag == .model_v and ev.b == 0) return false;
        self.msg_reset();
        try self.msg_text("Attempted to check if the value:\n");
        try self.msg_val(v);
        try self.msg_text("\nis in ");
        try self.msg_val(s);
        try self.msg_text(".");
        return error.EvalFailed;
    }

    // ---------------------------------------------------------------- fingerprints

    const K1: u64 = 0x9E37_79B9_7F4A_7C15;
    const K2: u64 = 0xD6E8_FEB8_6659_FD93;
    const K3: u64 = 0x517C_C1B7_2722_0A95;
    const K4: u64 = 0xA076_1D64_78BD_642F;
    const hash_seed: u64 = 0x243F_6A88_85A3_08D3;
    const hash_seed2: u64 = 0x1319_8A2E_0370_7344;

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

    fn int_fp(v: i64) Fp128 {
        comptime {
            assert(hash_seed != hash_seed2);
            assert(K3 & 1 == 1);
        }
        const u: u64 = @bitCast(v);
        const lo = 1 ^ (u << 4);
        const hi = mix_finish2(hash_seed2 ^ u) | 1;
        assert(lo & 1 == 1 and hi & 1 == 1);
        return .{ .lo = lo, .hi = hi };
    }

    fn str_hash(self: *ValuePool, s: StrId) Error!Fp128 {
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

    /// The 128-bit content fingerprint of a value: equal values (`value_eq`) have equal `Fp128`.
    pub fn value_fp(self: *ValuePool, v: ValueId) Error!Fp128 {
        assert(v != none);
        const fast = self.fp_cached(v);
        if (!fast.is_zero()) return fast;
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
            const pushed = try self.fp_push_kids(x);
            if (pushed) continue;
            const w = try self.fp_compute(x);
            assert(!w.is_zero());
            if (self.is_readonly_id(x)) {
                try self.worker_fps.put(self.gpa, x, w);
            } else {
                self.arena_of(x).fps.items[self.local_slot(x)] = w;
            }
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
        assert(self.consistent());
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
        assert(self.consistent());
        const t = try self.fp_target(x);
        const e = self.get(t);
        if (t != x) {
            if (!self.fp_cached(t).is_zero()) return false;
            try self.fp_stack.append(self.gpa, t);
            return true;
        }
        if (e.tag == .lazy_fcn or e.tag == .filter_set) return false;
        if (!has_kids(e.tag)) return false;
        const r = value_kid_range(e);
        var pushed = false;
        var k = r[0];
        while (k < r[1]) : (k += 1) {
            const c = self.kid(t, k);
            if (self.fp_cached(c).is_zero()) {
                try self.fp_stack.append(self.gpa, c);
                pushed = true;
            }
        }
        return pushed;
    }

    fn fp_compute(self: *ValuePool, x: ValueId) Error!Fp128 {
        assert(x != none);
        assert(self.consistent());
        const t = try self.fp_target(x);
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
            .tuple => self.fp_seq(x, 5, 0, e.n),
            .set_enum => self.fp_seq(x, 7, 0, e.n),
            .fcn => self.fp_seq(x, 8, 0, e.n * 2),
            .record => self.fp_record(x),
            .interval => self.fp_interval(x),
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
        var lo = mix_add(hash_seed, tag_word ^ (@as(u64, e.n) << 4));
        var hi = mix_add2(hash_seed2, (tag_word +% 17) ^ (@as(u64, e.n) << 5));
        if (e.tag == .fcn) {
            var k: u32 = 0;
            while (k < e.n) : (k += 1) {
                const kf = self.fp_cached(self.kid(x, k));
                const vf = self.fp_cached(self.kid(x, e.n + k));
                lo = mix_add(mix_add(lo, kf.lo), vf.lo);
                hi = mix_add2(mix_add2(hi, kf.hi), vf.hi);
            }
        } else {
            var k: u32 = start;
            while (k < start + count) : (k += 1) {
                const kf = self.fp_cached(self.kid(x, k));
                lo = mix_add(lo, kf.lo);
                hi = mix_add2(hi, kf.hi);
            }
        }
        return .{ .lo = mix_finish(lo) | 1, .hi = mix_finish2(hi) | 1 };
    }

    fn fp_record(self: *ValuePool, x: ValueId) Error!Fp128 {
        assert(x != none);
        const e = self.get(x);
        assert(e.tag == .record);
        var lo = mix_add(hash_seed, 6 ^ (@as(u64, e.n) << 4));
        var hi = mix_add2(hash_seed2, (6 +% 17) ^ (@as(u64, e.n) << 5));
        var k: u32 = 0;
        while (k < e.n) : (k += 1) {
            const sh = try self.str_hash(self.kid(x, k));
            const vf = self.fp_cached(self.kid(x, e.n + k));
            lo = mix_add(mix_add(lo, sh.lo), vf.lo);
            hi = mix_add2(mix_add2(hi, sh.hi), vf.hi);
        }
        return .{ .lo = mix_finish(lo) | 1, .hi = mix_finish2(hi) | 1 };
    }

    fn fp_interval(self: *ValuePool, x: ValueId) Error!Fp128 {
        assert(x != none);
        assert(self.consistent());
        const lo_v = self.get(x).i;
        const hi_v = self.interval_hi(x);
        const n: i64 = @max(0, hi_v - lo_v + 1);
        if (@as(u64, @intCast(n)) > interval_enum_max) {
            return self.fail(
                "Attempted to fingerprint the interval {d}..{d}; this is too large.",
                .{ lo_v, hi_v },
            );
        }
        var lo = mix_add(hash_seed, 7 ^ (@as(u64, @intCast(n)) << 4));
        var hi = mix_add2(hash_seed2, (7 +% 17) ^ (@as(u64, @intCast(n)) << 5));
        var v = lo_v;
        while (v <= hi_v) : (v += 1) {
            const ef = int_fp(v);
            lo = mix_add(lo, ef.lo);
            hi = mix_add2(hi, ef.hi);
        }
        return .{ .lo = mix_finish(lo) | 1, .hi = mix_finish2(hi) | 1 };
    }

    // ---------------------------------------------------------------- printing

    fn fmt_push(self: *ValuePool, kind: FmtKind, payload: u32) Error!void {
        assert(self.consistent());
        assert(self.fmt_stack.items.len % 2 == 0);
        try self.fmt_stack.append(self.gpa, @intFromEnum(kind));
        try self.fmt_stack.append(self.gpa, payload);
    }

    fn fmt_tok(self: *ValuePool, t: Tok) Error!void {
        comptime assert(@typeInfo(Tok).@"enum".fields.len == tok_text.len);
        assert(self.consistent());
        return self.fmt_push(.tok, @intFromEnum(t));
    }

    /// Appends `v` in TLC's print format. Lazy sets print in their lazy form; a derived set
    /// (\cup, \cap, \, UNION) prints its elements when they have been enumerated already.
    pub fn format_value(self: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
        assert(v != none);
        const base = self.fmt_stack.items.len;
        defer self.fmt_stack.shrinkRetainingCapacity(base);
        try self.fmt_push(.val, v);
        while (self.fmt_stack.items.len > base) {
            const len = self.fmt_stack.items.len;
            const kind: FmtKind = @enumFromInt(self.fmt_stack.items[len - 2]);
            const p = self.fmt_stack.items[len - 1];
            self.fmt_stack.shrinkRetainingCapacity(len - 2);
            switch (kind) {
                .tok => try out.appendSlice(self.gpa, tok_text[p]),
                .field => try self.fmt_field(p, out),
                .int => try out.print(self.gpa, "{d}", .{p}),
                .val => try self.fmt_value_step(p, out),
            }
        }
        assert(self.fmt_stack.items.len == base);
    }

    fn fmt_field(self: *ValuePool, s: StrId, out: *std.ArrayList(u8)) Error!void {
        assert(s != intern.invalid_id);
        const text = self.strings.get(s);
        assert(text.len <= std.math.maxInt(u32));
        if (is_ident(text)) return out.appendSlice(self.gpa, text);
        try fmt_string(self.gpa, text, out);
    }

    pub fn is_ident(s: []const u8) bool {
        assert(s.len <= std.math.maxInt(u32));
        var alpha = false;
        for (s) |c| {
            if (!std.ascii.isAlphanumeric(c) and c != '_') return false;
            if (std.ascii.isAlphabetic(c)) alpha = true;
        }
        return alpha;
    }

    pub fn fmt_string(gpa: std.mem.Allocator, s: []const u8, out: *std.ArrayList(u8)) Error!void {
        assert(s.len <= std.math.maxInt(u32));
        const start = out.items.len;
        try out.append(gpa, '"');
        for (s) |c| {
            switch (c) {
                '\\' => try out.appendSlice(gpa, "\\\\"),
                '"' => try out.appendSlice(gpa, "\\\""),
                '\n' => try out.appendSlice(gpa, "\\n"),
                '\t' => try out.appendSlice(gpa, "\\t"),
                '\r' => try out.appendSlice(gpa, "\\r"),
                0x0c => try out.appendSlice(gpa, "\\f"),
                else => try out.append(gpa, c),
            }
        }
        try out.append(gpa, '"');
        assert(out.items.len >= start + s.len + 2);
    }

    /// Pushes the kids of `x` from `start` (count of them) separated by `sep`, last first.
    fn fmt_push_list(self: *ValuePool, x: ValueId, start: u32, count: u32, sep: Tok) Error!void {
        assert(x != none);
        assert(start + count <= kid_slots(self.get(x)));
        var k: u32 = count;
        while (k > 0) {
            k -= 1;
            try self.fmt_push(.val, self.kid(x, start + k));
            if (k > 0) try self.fmt_tok(sep);
        }
    }

    fn fmt_value_step(self: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
        assert(v != none);
        assert(self.consistent());
        const e = self.get(v);
        const gpa = self.gpa;
        switch (e.tag) {
            .undef => try out.appendSlice(gpa, "<undefined>"),
            .int_v => try out.print(gpa, "{d}", .{e.i}),
            .bool_v => try out.appendSlice(gpa, if (e.i != 0) "TRUE" else "FALSE"),
            .str_v => try fmt_string(gpa, self.strings.get(e.a), out),
            .model_v => try out.appendSlice(gpa, self.strings.get(e.a)),
            .tuple => {
                try self.fmt_tok(.rtup);
                try self.fmt_push_list(v, 0, e.n, .comma);
                try self.fmt_tok(.ltup);
            },
            .record => try self.fmt_record(v),
            .fcn => try self.fmt_fcn(v),
            .lazy_fcn => try out.appendSlice(gpa, "<lazy function>"),
            else => try self.fmt_set(v, out),
        }
    }

    fn fmt_record(self: *ValuePool, v: ValueId) Error!void {
        assert(v != none);
        const e = self.get(v);
        assert(e.tag == .record);
        try self.fmt_tok(.rbrack);
        var k: u32 = e.n;
        while (k > 0) {
            k -= 1;
            try self.fmt_push(.val, self.kid(v, e.n + k));
            try self.fmt_tok(.maps);
            try self.fmt_push(.field, self.kid(v, k));
            if (k > 0) try self.fmt_tok(.comma);
        }
        try self.fmt_tok(.lbrack);
    }

    fn fmt_fcn(self: *ValuePool, v: ValueId) Error!void {
        assert(v != none);
        const e = self.get(v);
        assert(e.tag == .fcn);
        try self.fmt_tok(.rparen);
        var k: u32 = e.n;
        while (k > 0) {
            k -= 1;
            try self.fmt_push(.val, self.kid(v, e.n + k));
            try self.fmt_tok(.colon_gt);
            try self.fmt_push(.val, self.kid(v, k));
            if (k > 0) try self.fmt_tok(.atat);
        }
        try self.fmt_tok(.lparen);
    }

    fn fmt_set(self: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
        assert(v != none);
        const e = self.get(v);
        assert(is_set_tag(e.tag));
        const gpa = self.gpa;
        switch (e.tag) {
            .set_enum => try self.fmt_enum(v),
            .interval => try out.print(gpa, "{d}..{d}", .{ e.i, self.interval_hi(v) }),
            .subset => {
                try self.fmt_push(.val, e.a);
                try self.fmt_tok(.subset_kw);
            },
            .fcn_set => {
                if (self.known_size(e.a) == 0) return out.appendSlice(gpa, "{<<>>}");
                if (self.known_size(v) == 0) return out.appendSlice(gpa, "{}");
                try self.fmt_tok(.rbrack);
                try self.fmt_push(.val, e.b);
                try self.fmt_tok(.arrow);
                try self.fmt_push(.val, e.a);
                try self.fmt_tok(.lbrack);
            },
            .rec_set => {
                if (self.known_size(v) == 0) return out.appendSlice(gpa, "{}");
                try self.fmt_rec_set(v);
            },
            .cross => {
                if (self.known_size(v) == 0) return out.appendSlice(gpa, "{}");
                try self.fmt_tok(.rparen);
                try self.fmt_push_list(v, 0, e.n, .times);
                try self.fmt_tok(.lparen);
            },
            .seq_set => {
                try self.fmt_tok(.rparen);
                try self.fmt_push(.val, e.a);
                try self.fmt_tok(.seq_kw);
            },
            .k_subset => try self.fmt_k_subset(v, out),
            .inf_nat => try out.appendSlice(gpa, "Nat"),
            .inf_int => try out.appendSlice(gpa, "Int"),
            .inf_real => try out.appendSlice(gpa, "Real"),
            .inf_string => try out.appendSlice(gpa, "STRING"),
            .any_set => try out.appendSlice(gpa, "Any"),
            else => try self.fmt_derived(v),
        }
    }

    fn fmt_enum(self: *ValuePool, v: ValueId) Error!void {
        assert(v != none);
        const e = self.get(v);
        assert(e.tag == .set_enum);
        const target = if (e.b != 0 and self.cached_enum(v) != none) self.cached_enum(v) else v;
        try self.fmt_tok(.rbrace);
        try self.fmt_push_list(target, 0, self.get(target).n, .comma);
        try self.fmt_tok(.lbrace);
    }

    fn fmt_rec_set(self: *ValuePool, v: ValueId) Error!void {
        assert(v != none);
        const e = self.get(v);
        assert(e.tag == .rec_set);
        try self.fmt_tok(.rbrack);
        var k: u32 = e.n;
        while (k > 0) {
            k -= 1;
            try self.fmt_push(.val, self.kid(v, e.n + k));
            try self.fmt_tok(.colon);
            try self.fmt_push(.field, self.kid(v, k));
            if (k > 0) try self.fmt_tok(.comma);
        }
        try self.fmt_tok(.lbrack);
    }

    fn fmt_k_subset(self: *ValuePool, v: ValueId, out: *std.ArrayList(u8)) Error!void {
        assert(v != none);
        const e = self.get(v);
        assert(e.tag == .k_subset);
        if (e.b == 0) return out.appendSlice(self.gpa, "{{}}");
        if (self.known_size(v) == 0) return out.appendSlice(self.gpa, "{}");
        try self.fmt_tok(.rbrace);
        try self.fmt_push(.int, e.b);
        try self.fmt_tok(.ksubset_mid);
        try self.fmt_push(.val, e.a);
        try self.fmt_tok(.ksubset_kw);
    }

    fn fmt_derived(self: *ValuePool, v: ValueId) Error!void {
        assert(v != none);
        const e = self.get(v);
        assert(is_derived(e.tag));
        const c = self.cached_enum(v);
        if (c != none) return self.fmt_enum(c);
        switch (e.tag) {
            .cup, .cap, .diff => {
                const t: Tok = switch (e.tag) {
                    .cup => .cup_kw,
                    .cap => .cap_kw,
                    else => .diff_kw,
                };
                try self.fmt_push(.val, e.b);
                try self.fmt_tok(t);
                try self.fmt_push(.val, e.a);
            },
            .union_set => {
                try self.fmt_tok(.rbrace);
                try self.fmt_push_list(v, 0, e.n, .comma);
                try self.fmt_tok(.lbrace);
                try self.fmt_tok(.union_kw);
            },
            else => {
                try self.fmt_tok(.rbrace);
                try self.fmt_push(.val, e.a);
                try self.fmt_tok(.filter_kw);
            },
        }
    }

    // ---------------------------------------------------------------- promotion

    /// Copies a scratch value (and everything it refers to) into the permanent arena, sharing
    /// structurally equal permanent values. Derived lazy sets are stored as their enumeration.
    /// Lazy functions and filtered sets cannot be stored.
    pub fn promote(self: *ValuePool, v: ValueId) Error!ValueId {
        return self.promote_impl(v, false);
    }

    /// Promotes `v` to the permanent arena while retaining `.lazy_fcn` and `.filter_set` nodes
    /// (used only for persistent evaluator environments whose `lazy_fns` are frozen; never for
    /// state rows or fingerprints).
    pub fn promote_keep_lazy(self: *ValuePool, v: ValueId) Error!ValueId {
        return self.promote_impl(v, true);
    }

    fn promote_impl(self: *ValuePool, v: ValueId, allow_lazy: bool) Error!ValueId {
        assert(v != none);
        if (!is_scratch(v)) return v;
        self.pro_map.clear();
        const base = self.pro_stack.items.len;
        defer truncate_list(&self.pro_stack, base);
        try self.pro_stack.append(self.gpa, v);
        while (self.pro_stack.items.len > base) {
            const x = self.pro_stack.items[self.pro_stack.items.len - 1];
            if (!is_scratch(x) or self.pro_map.contains(x)) {
                _ = self.pro_stack.pop();
                continue;
            }
            const src = try self.promote_source(x, allow_lazy);
            if (try self.promote_push_kids(src)) continue;
            const p = try self.promote_build(x, src);
            assert(!is_scratch(p));
            try self.pro_map.put(self.gpa, x, p);
            _ = self.pro_stack.pop();
        }
        return self.promoted(v);
    }

    fn promoted(self: *const ValuePool, x: ValueId) ValueId {
        assert(x != none);
        if (!is_scratch(x)) return x;
        const p = self.pro_map.get(x) orelse unreachable;
        assert(!is_scratch(p));
        return p;
    }

    fn promote_source(self: *ValuePool, x: ValueId, allow_lazy: bool) Error!ValueId {
        assert(x != none);
        assert(self.consistent());
        const e = self.get(x);
        if (e.tag == .lazy_fcn or e.tag == .filter_set) {
            if (allow_lazy) return x;
            return self.fail(
                "Attempted to fingerprint a non-value (operator or lazy function).",
                .{},
            );
        }
        if (e.tag == .set_enum and e.b != 0) return if (allow_lazy) x else self.elems(x);
        if (is_derived(e.tag) and e.fin) return self.elems(x);
        return x;
    }

    fn promote_children(self: *ValuePool, src: ValueId, list: *std.ArrayList(u32)) Error!void {
        assert(src != none);
        const e = self.get(src);
        list.clearRetainingCapacity();
        if (has_kids(e.tag)) {
            const r = value_kid_range(e);
            var k = r[0];
            while (k < r[1]) : (k += 1) try list.append(self.gpa, self.kid(src, k));
            if (e.tag == .lazy_fcn and e.i != none) try list.append(self.gpa, @intCast(e.i));
            return;
        }
        switch (e.tag) {
            .subset, .seq_set, .k_subset, .filter_set => try list.append(self.gpa, e.a),
            .fcn_set, .cup, .cap, .diff => try list.appendSlice(self.gpa, &.{ e.a, e.b }),
            else => {},
        }
        assert(list.items.len <= 2);
    }

    fn promote_push_kids(self: *ValuePool, src: ValueId) Error!bool {
        assert(src != none);
        assert(self.consistent());
        var kids: std.ArrayList(u32) = .empty;
        defer kids.deinit(self.gpa);
        try self.promote_children(src, &kids);
        var pushed = false;
        for (kids.items) |c| {
            if (is_scratch(c) and !self.pro_map.contains(c)) {
                try self.pro_stack.append(self.gpa, c);
                pushed = true;
            }
        }
        return pushed;
    }

    fn promote_build(self: *ValuePool, x: ValueId, src: ValueId) Error!ValueId {
        assert(x != none);
        assert(src != none);
        if (!is_scratch(src)) return src;
        var e = self.get(src);
        var kids: std.ArrayList(u32) = .empty;
        defer kids.deinit(self.gpa);
        if (has_kids(e.tag)) {
            var k: u32 = 0;
            while (k < kid_slots(e)) : (k += 1) try kids.append(self.gpa, self.kid(src, k));
            const r = value_kid_range(e);
            k = r[0];
            while (k < r[1]) : (k += 1) kids.items[k] = self.promoted(kids.items[k]);
            if (e.tag == .lazy_fcn and e.i != none) {
                e.i = @intCast(self.promoted(@intCast(e.i)));
            }
        } else switch (e.tag) {
            .subset, .seq_set, .k_subset, .filter_set => e.a = self.promoted(e.a),
            .fcn_set, .cup, .cap, .diff => {
                e.a = self.promoted(e.a);
                e.b = self.promoted(e.b);
            },
            else => {},
        }
        self.promoted_flags(&e, kids.items);
        const h = self.struct_hash(e, kids.items);
        if (self.intern_find(h, e, kids.items)) |found| return found;
        const src_fp = self.fp_cached(src);
        const fp = if (!src_fp.is_zero()) src_fp else self.fp_cached(x);
        const id = try self.alloc(.perm, e, kids.items);
        self.arenas[0].fps.items[slot(id)] = fp;
        try self.intern_insert(h, id);
        return id;
    }

    /// Promotes a value residing in a worker `src_pool` (sharing `&self.arenas[0]`) into `self`'s
    /// permanent arena, reusing `self.pro_map` (caller clears `pro_map` when switching workers).
    pub fn promote_from(self: *ValuePool, src_pool: *ValuePool, v: ValueId) Error!ValueId {
        assert(self.shared_perm == null);
        assert(src_pool.shared_perm == &self.arenas[0]);
        if (!is_scratch(v)) return v;
        if (self.pro_map.get(v)) |p| return p;
        const base = self.pro_stack.items.len;
        defer truncate_list(&self.pro_stack, base);
        try self.pro_stack.append(self.gpa, v);
        while (self.pro_stack.items.len > base) {
            const x = self.pro_stack.items[self.pro_stack.items.len - 1];
            if (!is_scratch(x) or self.pro_map.contains(x)) {
                _ = self.pro_stack.pop();
                continue;
            }
            const src = try src_pool.promote_source(x, false);
            if (try self.promote_from_push_kids(src_pool, src)) continue;
            const id = try self.promote_from_build(src_pool, x, src);
            try self.pro_map.put(self.gpa, x, id);
            _ = self.pro_stack.pop();
        }
        return self.promoted(v);
    }

    fn promote_from_push_kids(
        self: *ValuePool,
        src_pool: *const ValuePool,
        src: ValueId,
    ) Error!bool {
        assert(src != none);
        assert(self.shared_perm == null);
        var kids: std.ArrayList(u32) = .empty;
        defer kids.deinit(self.gpa);
        const e = src_pool.get(src);
        if (has_kids(e.tag)) {
            const r = value_kid_range(e);
            var k = r[0];
            while (k < r[1]) : (k += 1) try kids.append(self.gpa, src_pool.kid(src, k));
        } else switch (e.tag) {
            .subset, .seq_set, .k_subset, .filter_set => try kids.append(self.gpa, e.a),
            .fcn_set, .cup, .cap, .diff => try kids.appendSlice(self.gpa, &.{ e.a, e.b }),
            else => {},
        }
        var pushed = false;
        for (kids.items) |c| {
            if (is_scratch(c) and !self.pro_map.contains(c)) {
                try self.pro_stack.append(self.gpa, c);
                pushed = true;
            }
        }
        return pushed;
    }

    fn promote_from_build(
        self: *ValuePool,
        src_pool: *const ValuePool,
        x: ValueId,
        src: ValueId,
    ) Error!ValueId {
        assert(x != none and src != none);
        assert(self.shared_perm == null);
        if (!is_scratch(src)) return src;
        var e = src_pool.get(src);
        var kids: std.ArrayList(u32) = .empty;
        defer kids.deinit(self.gpa);
        if (has_kids(e.tag)) {
            var k: u32 = 0;
            while (k < kid_slots(e)) : (k += 1) try kids.append(self.gpa, src_pool.kid(src, k));
            const r = value_kid_range(e);
            k = r[0];
            while (k < r[1]) : (k += 1) kids.items[k] = self.promoted(kids.items[k]);
        } else switch (e.tag) {
            .subset, .seq_set, .k_subset, .filter_set => e.a = self.promoted(e.a),
            .fcn_set, .cup, .cap, .diff => {
                e.a = self.promoted(e.a);
                e.b = self.promoted(e.b);
            },
            else => {},
        }
        self.promoted_flags(&e, kids.items);
        const h = self.struct_hash(e, kids.items);
        if (self.intern_find(h, e, kids.items)) |found| return found;
        const src_fp = src_pool.fp_cached(src);
        const fp = if (!src_fp.is_zero()) src_fp else src_pool.fp_cached(x);
        const id = try self.alloc(.perm, e, kids.items);
        self.arenas[0].fps.items[slot(id)] = fp;
        try self.intern_insert(h, id);
        return id;
    }

    /// A permanent copy has no cached enumerations: lazy sets start shallow again.
    fn promoted_flags(self: *const ValuePool, e: *Entry, kids: []const u32) void {
        assert(kids.len <= std.math.maxInt(u32));
        assert(self.consistent());
        if (is_set_tag(e.tag) and e.tag != .set_enum) {
            e.deep = !e.fin and (e.tag == .inf_nat or e.tag == .any_set);
            e.prep = false;
            return;
        }
        if (e.tag == .set_enum and e.b != 0) {
            e.deep = false;
            e.prep = true;
            return;
        }
        if (has_kids(e.tag)) {
            const r = value_kid_range(e.*);
            e.deep = self.all_deep(kids[r[0]..r[1]]);
            e.prep = true;
        }
    }

    fn struct_hash(self: *const ValuePool, e: Entry, kids: []const u32) u64 {
        assert(self.consistent());
        assert(self.buckets.items.len > 0);
        var h = mix_add(hash_seed, @intFromEnum(e.tag));
        h = mix_add(h, e.n);
        if (!has_kids(e.tag)) h = mix_add(h, e.a);
        h = mix_add(h, e.b);
        h = mix_add(h, @bitCast(e.i));
        for (kids) |k| h = mix_add(h, k);
        return mix_finish(h);
    }

    fn same_struct(self: *const ValuePool, id: ValueId, e: Entry, kids: []const u32) bool {
        assert(id != none);
        const f = self.get(id);
        if (f.tag != e.tag or f.n != e.n or f.b != e.b or f.i != e.i) return false;
        if (!has_kids(e.tag)) return f.a == e.a;
        assert(kids.len == kid_slots(f));
        var k: u32 = 0;
        while (k < kids.len) : (k += 1) {
            if (self.kid(id, k) != kids[k]) return false;
        }
        return true;
    }

    fn intern_find(self: *const ValuePool, h: u64, e: Entry, kids: []const u32) ?ValueId {
        assert(std.math.isPowerOfTwo(self.buckets.items.len));
        assert(kids.len <= std.math.maxInt(u32));
        const mask: u64 = self.buckets.items.len - 1;
        var i: u64 = h & mask;
        var probes: u64 = 0;
        while (probes <= mask) : (probes += 1) {
            const c = self.buckets.items[@intCast(i)];
            if (c == none) return null;
            if (self.same_struct(c, e, kids)) return c;
            i = (i + 1) & mask;
        }
        return null;
    }

    fn intern_insert(self: *ValuePool, h: u64, id: ValueId) Error!void {
        assert(id != none);
        assert(!is_scratch(id));
        if ((self.bucket_used + 1) * 2 >= self.buckets.items.len) try self.intern_grow();
        const mask: u64 = self.buckets.items.len - 1;
        var i: u64 = h & mask;
        while (self.buckets.items[@intCast(i)] != none) i = (i + 1) & mask;
        self.buckets.items[@intCast(i)] = id;
        self.bucket_used += 1;
    }

    fn intern_grow(self: *ValuePool) Error!void {
        assert(self.consistent());
        var old: std.ArrayList(u32) = .empty;
        defer old.deinit(self.gpa);
        try old.appendSlice(self.gpa, self.buckets.items);
        const cap = self.buckets.items.len * 2;
        assert(std.math.isPowerOfTwo(cap));
        try self.buckets.resize(self.gpa, cap);
        @memset(self.buckets.items, none);
        const mask: u64 = cap - 1;
        for (old.items) |id| {
            if (id == none) continue;
            const e = self.get(id);
            var kids: std.ArrayList(u32) = .empty;
            defer kids.deinit(self.gpa);
            if (has_kids(e.tag)) {
                var k: u32 = 0;
                while (k < kid_slots(e)) : (k += 1) try kids.append(self.gpa, self.kid(id, k));
            }
            var i: u64 = self.struct_hash(e, kids.items) & mask;
            while (self.buckets.items[@intCast(i)] != none) i = (i + 1) & mask;
            self.buckets.items[@intCast(i)] = id;
        }
    }
};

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

// ==================================================================== tests

const testing = std.testing;

const TestPools = struct {
    strings: intern.StringPool,
    pool: ValuePool,

    fn init(self: *TestPools) !void {
        try self.strings.init_in_place(testing.allocator);
        try self.pool.init_in_place(testing.allocator, &self.strings);
        assert(self.pool.consistent());
        assert(self.pool.strings == &self.strings);
    }

    fn deinit(self: *TestPools) void {
        assert(self.pool.consistent());
        assert(self.pool.strings == &self.strings);
        self.pool.deinit();
        self.strings.deinit(testing.allocator);
    }

    fn str(self: *TestPools, s: []const u8) !ValueId {
        assert(self.pool.consistent());
        assert(s.len <= std.math.maxInt(u32));
        return self.pool.mk_str_text(s);
    }

    fn text(self: *TestPools, v: ValueId) ![]u8 {
        assert(self.pool.consistent());
        assert(v != none);
        var out: std.ArrayList(u8) = .empty;
        try self.pool.format_value(v, &out);
        return out.toOwnedSlice(testing.allocator);
    }

    fn expect_text(self: *TestPools, v: ValueId, want: []const u8) !void {
        assert(v != none);
        assert(want.len <= std.math.maxInt(u32));
        const got = try self.text(v);
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(want, got);
    }
};

fn ints(p: *ValuePool, xs: []const i64, buf: []ValueId) ![]ValueId {
    assert(p.consistent());
    assert(xs.len <= std.math.maxInt(u32));
    for (xs, 0..) |x, k| buf[k] = try p.mk_int(x);
    return buf[0..xs.len];
}

test "sets are sorted and deduplicated; functions canonicalize" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var buf: [8]ValueId = undefined;
    const s = try p.mk_set(try ints(p, &.{ 3, 1, 2, 3, 1 }, &buf));
    try t.expect_text(s, "{1, 2, 3}");
    var dom: [3]ValueId = undefined;
    var vals: [3]ValueId = undefined;
    _ = try ints(p, &.{ 1, 2, 3 }, &dom);
    _ = try ints(p, &.{ 7, 8, 9 }, &vals);
    const f = try p.mk_fcn_sorted(.scratch, &dom, &vals);
    try testing.expectEqual(Tag.tuple, p.tag(f));
    try t.expect_text(f, "<<7, 8, 9>>");
    const a = try t.str("a");
    const b = try t.str("b");
    const r = try p.mk_fcn_pairs(&.{ b, a }, &.{ vals[0], vals[1] });
    try testing.expectEqual(Tag.record, p.tag(r));
    try t.expect_text(r, "[a |-> 8, b |-> 7]");
    const g = try p.mk_fcn_pairs(
        &.{ try p.mk_int(5), dom[1], dom[1] },
        &.{ vals[0], vals[1], vals[2] },
    );
    try testing.expectEqual(Tag.fcn, p.tag(g));
    try t.expect_text(g, "(2 :> 8 @@ 5 :> 7)");
    try testing.expectError(
        error.EvalFailed,
        p.mk_fcn_pairs(&.{ dom[1], a }, &.{ vals[0], vals[1] }),
    );
    const empty = try p.mk_fcn_sorted(.scratch, &.{}, &.{});
    try testing.expectEqual(p.empty_tuple, empty);
}

test "TLC order: sizes first, model values smallest, incomparable kinds fail" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var buf: [4]ValueId = undefined;
    const one = try p.mk_set(try ints(p, &.{5}, &buf));
    const two = try p.mk_set(try ints(p, &.{ 1, 2 }, &buf));
    try testing.expectEqual(std.math.Order.lt, try p.value_cmp(one, two));
    const m = try p.mk_model(try t.strings.intern(testing.allocator, "m1"));
    try testing.expectEqual(std.math.Order.lt, try p.value_cmp(m, try p.mk_int(0)));
    const x = try p.mk_int(1);
    const s = try t.str("s");
    try testing.expectError(error.EvalFailed, p.value_cmp(x, s));
    try testing.expect(
        std.mem.indexOf(u8, p.error_text(), "Attempted to compare integer 1 with non-integer") !=
            null,
    );
    try testing.expectError(error.EvalFailed, p.value_eq(x, s));
    try testing.expect(!try p.value_eq(m, x));
    const big = try p.check_int(tlc_int_max, "{d}+1", .{tlc_int_max});
    try testing.expectEqual(tlc_int_max, p.int_of(big));
    try testing.expectError(error.EvalFailed, p.check_int(tlc_int_max + 1, "x", .{}));
}

test "lazy sets: intervals, SUBSET, function sets, products, membership" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var buf: [4]ValueId = undefined;
    const iv = try p.mk_interval(1, 3);
    const en = try p.mk_set(try ints(p, &.{ 3, 2, 1 }, &buf));
    try testing.expect(try p.value_eq(iv, en));
    try testing.expectEqual(try p.value_fp(iv), try p.value_fp(en));
    try t.expect_text(iv, "1..3");
    const ps = try p.mk_subset(try p.mk_interval(1, 2));
    try testing.expectEqual(@as(i64, 4), try p.set_size(ps));
    try t.expect_text(try p.elems(ps), "{{}, {1}, {2}, {1, 2}}");
    const bools = try p.mk_set(&.{ p.mk_bool(true), p.mk_bool(false) });
    const fs = try p.mk_fcn_set(try p.mk_interval(1, 2), bools);
    try t.expect_text(
        try p.elems(fs),
        "{<<FALSE, FALSE>>, <<FALSE, TRUE>>, <<TRUE, FALSE>>, <<TRUE, TRUE>>}",
    );
    const pair = try p.mk_tuple(&.{ p.mk_bool(true), p.mk_bool(false) });
    try testing.expect(try p.contains(fs, pair));
    try testing.expect(!try p.contains(fs, try p.mk_tuple(&.{p.mk_bool(true)})));
    const cr = try p.mk_cross(&.{ try p.mk_interval(1, 2), bools });
    try testing.expectEqual(@as(i64, 4), try p.set_size(cr));
    try testing.expect(try p.contains(cr, try p.mk_tuple(&.{ try p.mk_int(1), p.mk_bool(false) })));
    const nat = try p.mk_inf(.inf_nat);
    try testing.expect(try p.contains(nat, try p.mk_int(7)));
    try testing.expect(!try p.contains(nat, try p.mk_int(-7)));
    try testing.expectError(error.EvalFailed, p.elems(nat));
    const seq = try p.mk_seq_set(nat);
    try testing.expectError(error.EvalFailed, p.contains(seq, pair));
    try testing.expect(!try p.contains(seq, try p.mk_tuple(&.{try p.mk_int(-2)})));
    try testing.expect(try p.contains(seq, try p.mk_tuple(&.{buf[0]})));
}

test "derived sets: cup, cap, diff, UNION stay lazy over infinite operands" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var buf: [4]ValueId = undefined;
    const nat = try p.mk_inf(.inf_nat);
    const small = try p.mk_set(try ints(p, &.{ -1, 2 }, &buf));
    const cup = try p.mk_binary_set(.cup, nat, small);
    try testing.expect(!p.enumerable(cup));
    try testing.expect(try p.contains(cup, try p.mk_int(-1)));
    try testing.expect(try p.contains(cup, try p.mk_int(9)));
    try testing.expect(!try p.contains(cup, try p.mk_int(-5)));
    const cap = try p.mk_binary_set(.cap, nat, small);
    try t.expect_text(try p.elems(cap), "{2}");
    const diff = try p.mk_binary_set(.diff, small, nat);
    try testing.expect(try p.contains(diff, try p.mk_int(-1)));
    try testing.expect(!try p.contains(diff, try p.mk_int(2)));
    try t.expect_text(try p.elems(diff), "{-1}");
    const u = try p.mk_union_set(&.{ small, try p.mk_interval(2, 3) });
    try t.expect_text(try p.elems(u), "{-1, 2, 3}");
    const ksub = try p.mk_k_subset(0, nat);
    try t.expect_text(try p.elems(ksub), "{{}}");
}

test "promotion hash-conses and survives a scratch reset" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const a = try t.str("a");
    const big = try p.mk_int(5000);
    const r1 = try p.mk_record(&.{p.str_of(a)}, &.{big});
    const tup = try p.mk_tuple(&.{ r1, try p.mk_set(&.{big}) });
    const fp = try p.value_fp(tup);
    const k1 = try p.promote(tup);
    const k2 = try p.promote(try p.mk_tuple(&.{ r1, try p.mk_set(&.{big}) }));
    try testing.expectEqual(k1, k2);
    try testing.expect(!ValuePool.is_scratch(k1));
    p.reset_scratch();
    try testing.expectEqual(@as(u32, 0), p.scratch_count());
    try testing.expectEqual(fp, try p.value_fp(k1));
    try t.expect_text(k1, "<<[a |-> 5000], {5000}>>");
    const ksub = try p.mk_k_subset(2, try p.mk_inf(.inf_nat));
    try testing.expect(!p.enumerable(ksub));
}

test "deep nesting is handled without recursion" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    var v = try p.mk_int(0);
    var w = try p.mk_int(0);
    var k: u32 = 0;
    while (k < 20_000) : (k += 1) {
        v = try p.mk_tuple(&.{v});
        w = try p.mk_tuple(&.{w});
    }
    try testing.expect(try p.value_eq(v, w));
    try testing.expectEqual(std.math.Order.eq, try p.value_cmp(v, w));
    try testing.expectEqual(try p.value_fp(v), try p.value_fp(w));
    const kept = try p.promote(v);
    try testing.expectEqual(try p.value_fp(v), try p.value_fp(kept));
}

test "EpochMap O(1) clear, growth, iteration, and epoch wraparound" {
    const gpa = testing.allocator;
    var m: EpochMap(u64, u32) = .empty;
    defer m.deinit(gpa);
    try testing.expectEqual(@as(u32, 0), m.count());
    try testing.expect(m.get(1) == null);
    var k: u64 = 0;
    while (k < 200) : (k += 1) {
        try m.put(gpa, k * 7 + 3, @intCast(k));
    }
    try testing.expectEqual(@as(u32, 200), m.count());
    k = 0;
    while (k < 200) : (k += 1) {
        try testing.expectEqual(@as(?u32, @intCast(k)), m.get(k * 7 + 3));
    }
    try m.put(gpa, 3, 999);
    try testing.expectEqual(@as(u32, 200), m.count());
    try testing.expectEqual(@as(?u32, 999), m.get(3));

    var seen: u32 = 0;
    var it = m.iterator();
    while (it.next()) |_| seen += 1;
    try testing.expectEqual(@as(u32, 200), seen);

    m.clear();
    try testing.expectEqual(@as(u32, 0), m.count());
    try testing.expect(m.get(3) == null);
    try testing.expect(m.get(10) == null);

    // Force wraparound at maxInt(u32).
    m.epoch = std.math.maxInt(u32);
    try m.put(gpa, 42, 77);
    try testing.expectEqual(@as(?u32, 77), m.get(42));
    m.clear();
    try testing.expectEqual(@as(u32, 1), m.epoch);
    try testing.expect(m.get(42) == null);
    try m.put(gpa, 42, 88);
    try testing.expectEqual(@as(?u32, 88), m.get(42));
}

test "ProductCursor matches materialized elems in exact TLC canonical order" {
    var t: TestPools = undefined;
    try t.init();
    defer t.deinit();
    const p = &t.pool;
    const gpa = testing.allocator;

    const r13 = try p.mk_interval(1, 3);
    const r24 = try p.mk_interval(2, 4);
    const sub = try p.mk_subset(r13);
    const ksub = try p.mk_k_subset(0, r13);
    const cross = try p.mk_cross(&.{ r13, try p.mk_set(&.{ p.mk_bool(false), p.mk_bool(true) }) });
    const fa = (try t.str("a"));
    const fb = (try t.str("b"));
    const rset = try p.mk_rec_set(&.{ p.str_of(fa), p.str_of(fb) }, &.{ r13, r24 });
    const fset = try p.mk_fcn_set(try p.mk_interval(1, 2), r13);
    const sets = [_]ValueId{ r13, sub, ksub, cross, rset, fset };

    for (sets) |s| {
        var cur = try ProductCursor.init(p, s, none, .{});
        defer cur.deinit(gpa);
        var streamed: std.ArrayList(ValueId) = .empty;
        defer streamed.deinit(gpa);
        while (try cur.next(p)) |v| try streamed.append(gpa, v);
        const mat = try p.elems(s);
        try testing.expectEqual(@as(usize, p.elem_count(mat)), streamed.items.len);
        for (streamed.items, 0..) |sv, idx| {
            try testing.expect(try p.value_eq(sv, p.elem_at(mat, @intCast(idx))));
        }
    }

    // IntPrune: monotonic non-decreasing 4-tuples summing to 10 in 1..10.
    const big_fset = try p.mk_fcn_set(try p.mk_interval(1, 4), try p.mk_interval(1, 10));
    var pcur = try ProductCursor.init(p, big_fset, none, .{
        .active = true,
        .mono = .le,
        .has_sum = true,
        .sum_lo = 10,
        .sum_hi = 10,
    });
    defer pcur.deinit(gpa);
    var count: u32 = 0;
    var prev: ValueId = none;
    while (try pcur.next(p)) |v| {
        const s0 = p.int_of(p.kid(v, 0));
        const s1 = p.int_of(p.kid(v, 1));
        const s2 = p.int_of(p.kid(v, 2));
        const s3 = p.int_of(p.kid(v, 3));
        try testing.expect(s0 <= s1 and s1 <= s2 and s2 <= s3);
        try testing.expectEqual(@as(i64, 10), s0 + s1 + s2 + s3);
        if (prev != none) try testing.expectEqual(std.math.Order.lt, try p.value_cmp(prev, v));
        prev = v;
        count += 1;
    }
    // Partitions of 10 into 4 positive parts: (1,1,1,7),(1,1,2,6),(1,1,3,5),(1,1,4,4),
    // (1,2,2,5),(1,2,3,4),(1,3,3,3),(2,2,2,4),(2,2,3,3) = 9.
    try testing.expectEqual(@as(u32, 9), count);
}
