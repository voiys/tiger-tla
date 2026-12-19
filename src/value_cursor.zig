//! Explicit-stack streaming cursor over lazy structured sets in TLC canonical order.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const StrId = value.StrId;
const ValueId = value.ValueId;
const none = value.none;
const tlc_int_min = value.tlc_int_min;
const tlc_int_max = value.tlc_int_max;
const Error = value.Error;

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

    fn init_interval(self: *ProductCursor, p: *ValuePool, s: ValueId) Error!void {
        assert(p.get(s).tag == .interval);
        assert(self.done);
        const lo = p.get(s).i;
        const hi = p.interval_hi(s);
        if (hi < lo) return;
        if (hi - lo >= tlc_int_max) {
            return p.fail(
                "Size of interval value exceeds the maximum representable " ++
                    "size (32bits): {d}..{d}.",
                .{ lo, hi },
            );
        }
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
        assert(comps >= 1);
        assert(comps <= 64);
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
        if (prune.active and n <= 64 and p.is_one_to_n(p.set_kids_slice(dom))) {
            if (p.int_range_bounds(rng)) |rb| {
                try self.init_int_pruned(p.gpa, n, rb.lo, rb.hi, prune);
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
        assert(n >= 1);
        assert(n <= 64);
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
