//! Membership slice checks and subset/function-set/record-set/cross/seq membership.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const ValueId = value.ValueId;
const none = value.none;
const interval_enum_max = value.interval_enum_max;
const Error = value.Error;
const Tag = value.Tag;
const Entry = value.Entry;
const is_derived = ValuePool.is_derived;
const is_inf = ValuePool.is_inf;
const is_scratch = ValuePool.is_scratch;
const is_set_tag = ValuePool.is_set_tag;

fn bsearch_enum_fast(self: *const ValuePool, kids: []const ValueId, v: ValueId) ?bool {
    assert(v != none);
    assert(self.empty_set != none);
    if (kids.len == 0) return false;
    if (kids.len <= 8 and (!is_scratch(v) or is_scratch(kids[0]))) {
        for (kids) |kv| {
            if (kv == v) return true;
        }
    }
    const rv = self.read_arena(v);
    const ev = rv.ar.entries.items[rv.idx];
    if (!ev.deep) return null;
    const vkids = if (ev.tag == .record) rv.ar.ids.items[ev.a .. ev.a + ev.n * 2] else &.{};
    var lo: usize = 0;
    var hi: usize = kids.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const kv = kids[mid];
        if (kv == v) return true;
        const ord = self.try_cmp_scalar(kv, v) orelse blk: {
            const rk = self.read_arena(kv);
            const ek = rk.ar.entries.items[rk.idx];
            if (ek.tag == .record and ev.tag == .record) {
                if (ek.n != ev.n) break :blk std.math.order(ek.n, ev.n);
                const kkids = rk.ar.ids.items[ek.a .. ek.a + ek.n * 2];
                break :blk self.cmp_record_slices(kkids, vkids, ek.n) orelse return null;
            }
            return null;
        };
        switch (ord) {
            .eq => return true,
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return false;
}

pub inline fn cmp_record_slices(
    self: *const ValuePool,
    ak: []const ValueId,
    bk: []const ValueId,
    n: u32,
) ?std.math.Order {
    assert(ak.len == n * 2);
    assert(bk.len == n * 2);
    assert(self.empty_set != none);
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

pub fn same_domain_fast(self: *const ValuePool, f: ValueId, dom: ValueId) ?bool {
    assert(f != none);
    assert(dom != none);
    const ef = self.get(f);
    assert(ef.tag == .tuple or ef.tag == .record or ef.tag == .fcn);
    const ed = self.get(dom);
    if (ed.tag == .interval) {
        const lo = ed.i;
        const hi = self.interval_hi(dom);
        if (hi >= lo and @as(u64, @intCast(hi - lo)) >= interval_enum_max) return null;
        const size: i64 = @max(0, hi - lo + 1);
        if (size != ef.n) return false;
        if (size == 0) return true;
        if (ef.tag == .tuple) return lo == 1;
        if (ef.tag != .fcn) return null;
        for (self.kids_slice(f)[0..ef.n], 0..) |d, j| {
            const e = self.get(d);
            if (e.tag != .int_v) return null;
            if (e.i != lo + @as(i64, @intCast(j))) return false;
        }
        return true;
    }
    if (ed.tag == .set_enum and ed.b == 0 and ed.deep) {
        if (ed.n != ef.n) return false;
        if (ed.n == 0) return true;
        const dk = self.kids_slice(dom)[0..ed.n];
        if (ef.tag == .fcn) {
            return if (std.mem.eql(u32, self.kids_slice(f)[0..ef.n], dk)) true else null;
        }
        if (ef.tag == .record) {
            for (dk, self.kids_slice(f)[0..ef.n]) |d, nm| {
                const e = self.get(d);
                if (e.tag != .str_v or e.a != nm) return null;
            }
            return true;
        }
        for (dk, 0..) |d, j| {
            const e = self.get(d);
            if (e.tag != .int_v or e.i != @as(i64, @intCast(j)) + 1) return null;
        }
        return true;
    }
    return null;
}

pub fn mem_check_slice_scalar(self: *const ValuePool, s: ValueId, vals: []const ValueId) ?bool {
    assert(s != none);
    assert(self.empty_set != none);
    const es0 = self.get(s);
    if (es0.tag == .cup and self.enum_slot(s) == none) {
        return mem_check_slice_cup_scalar(self, s, es0, vals);
    }
    return mem_check_slice_scalar_leaf(self, s, vals);
}

fn mem_check_slice_cup_scalar(
    self: *const ValuePool,
    s: ValueId,
    es0: Entry,
    vals: []const ValueId,
) ?bool {
    assert(s != none);
    assert(es0.tag == .cup);
    assert(self.empty_set != none);
    for (vals) |v| {
        var stk: [8]ValueId = undefined;
        var sp: usize = 2;
        stk[0] = es0.b;
        stk[1] = es0.a;
        var found = false;
        while (sp > 0) {
            sp -= 1;
            const cur = stk[sp];
            const ec = self.get(cur);
            if (ec.tag == .cup and self.enum_slot(cur) == none) {
                if (sp + 2 > stk.len) return null;
                stk[sp] = ec.b;
                stk[sp + 1] = ec.a;
                sp += 2;
                continue;
            }
            const hit = mem_check_slice_scalar_leaf(self, cur, &.{v}) orelse return null;
            if (hit) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

fn mem_check_slice_set_enum(
    self: *const ValuePool,
    set_id: ValueId,
    es: Entry,
    vals: []const ValueId,
) ?bool {
    assert(es.tag == .set_enum);
    assert(self.empty_set != none);
    const kids = self.kids_slice(set_id)[0..es.n];
    if (es.b == 0 and es.deep) {
        if (es.n == 2 and self.get(kids[0]).tag == .bool_v and
            self.get(kids[1]).tag == .bool_v)
        {
            for (vals) |v| {
                if (self.get(v).tag != .bool_v) return null;
            }
            return true;
        }
        for (vals) |v| {
            const ok = bsearch_enum_fast(self, kids, v) orelse return null;
            if (!ok) return false;
        }
        return true;
    }
    if (es.n <= 8) {
        for (vals) |v| {
            var hit = false;
            for (kids) |k| {
                if (k == v or self.try_cmp_scalar(k, v) == .eq) {
                    hit = true;
                    break;
                }
            }
            if (!hit) return null;
        }
        return true;
    }
    return null;
}

fn mem_check_slice_scalar_leaf(
    self: *const ValuePool,
    s: ValueId,
    vals: []const ValueId,
) ?bool {
    assert(s != none);
    assert(self.empty_set != none);
    const es0 = self.get(s);
    const set_id = if (is_derived(es0.tag)) blk: {
        const c = self.enum_slot(s);
        if (c == none) return null;
        break :blk c;
    } else if (es0.tag == .set_enum and es0.b != 0) blk: {
        const c = self.enum_slot(s);
        break :blk if (c != none) c else s;
    } else s;
    const es = self.get(set_id);
    switch (es.tag) {
        .interval => {
            const lo = es.i;
            const hi = self.interval_hi(set_id);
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
        .inf_int, .inf_real => {
            for (vals) |v| if (self.get(v).tag != .int_v) return null;
            return true;
        },
        .inf_string => {
            for (vals) |v| if (self.get(v).tag != .str_v) return null;
            return true;
        },
        .any_set => return true,
        .set_enum => return mem_check_slice_set_enum(self, set_id, es, vals),
        else => {},
    }
    return null;
}

inline fn mem_check_nested_elems(
    self: *const ValuePool,
    comptime expect_set: bool,
    elem_set: ValueId,
    vals: []const ValueId,
) ?bool {
    assert(elem_set != none);
    assert(self.empty_set != none);
    const want_tag: Tag = if (expect_set) .set_enum else .tuple;
    for (vals) |v| {
        const ev = self.get(v);
        if (ev.tag != want_tag or !ev.deep) return null;
        if (expect_set and ev.b != 0) return null;
        const ok = self.mem_check_slice_scalar(
            elem_set,
            self.kids_slice(v)[0..ev.n],
        ) orelse return null;
        if (!ok) return false;
    }
    return true;
}

pub fn mem_check_slice_mid(self: *const ValuePool, s: ValueId, vals: []const ValueId) ?bool {
    assert(s != none);
    const es = self.get(s);
    assert(is_set_tag(es.tag));
    switch (es.tag) {
        .subset => return mem_check_nested_elems(self, true, es.a, vals),
        .seq_set => return mem_check_nested_elems(self, false, es.a, vals),
        .rec_set, .cross => return self.check_prod_membership(
            ValuePool.mem_check_slice_scalar,
            s,
            es,
            vals,
        ),
        .fcn_set => {
            const erb = self.get(es.b);
            for (vals) |v| {
                const ev = self.get(v);
                if (!ev.deep or !self.is_fcn_like(v)) return null;
                const dom_ok = self.same_domain_fast(v, es.a) orelse return null;
                if (!dom_ok) return false;
                const fvals = if (ev.tag == .tuple)
                    self.kids_slice(v)[0..ev.n]
                else
                    self.kids_slice(v)[ev.n .. ev.n * 2];
                if (erb.tag == .seq_set) {
                    const ok = mem_check_nested_elems(self, false, erb.a, fvals) orelse
                        return null;
                    if (!ok) return false;
                } else if (erb.tag == .rec_set or erb.tag == .cross) {
                    const ok = self.check_prod_membership(
                        ValuePool.mem_check_slice_scalar,
                        es.b,
                        erb,
                        fvals,
                    ) orelse return null;
                    if (!ok) return false;
                } else {
                    const ok = self.mem_check_slice_scalar(es.b, fvals) orelse return null;
                    if (!ok) return false;
                }
            }
            return true;
        },
        else => return self.mem_check_slice_scalar(s, vals),
    }
}

fn mem_check_slice_simple(self: *const ValuePool, s: ValueId, vals: []const ValueId) ?bool {
    assert(s != none);
    assert(is_set_tag(self.get(s).tag));
    return self.mem_check_slice_mid(s, vals);
}

pub fn mem_subset(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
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
    if (e.tag == .subset) {
        if (v == e.a and self.enumerable(v)) return true;
        const ea = self.get(e.a);
        if (ev.tag == .interval and ea.tag == .interval) {
            const hi1 = self.interval_hi(v);
            const hi2 = self.interval_hi(e.a);
            return hi1 < ev.i or (ev.i >= ea.i and hi1 <= hi2);
        }
        if (ev.tag == .subset and ea.tag == .subset) {
            try self.mem_push(.goal, e.a, ev.a, 0);
            return true;
        }
    }
    const c = try self.enum_for_core(v);
    const n = self.get(c).n;
    if (e.tag == .k_subset and n != e.b) return false;
    if (mem_check_slice_simple(self, e.a, self.kids_slice(c)[0..n])) |res| return res;
    var k: u32 = n;
    while (k > 0) {
        k -= 1;
        try self.mem_push(.goal, e.a, self.kid(c, k), 0);
    }
    return true;
}

pub fn mem_fcn_set(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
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
    if (!try same_domain(self, v, e.a)) return false;
    const vals = if (ev.tag == .tuple)
        self.kids_slice(v)[0..ev.n]
    else
        self.kids_slice(v)[ev.n .. ev.n * 2];
    if (mem_check_slice_simple(self, e.b, vals)) |res| return res;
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
        if (ef.tag == .fcn) {
            // A function over lo..hi (lo /= 1) keeps its sorted integer domain explicitly.
            // Non-integer keys fall back to core_eq so TLC raises TypeError (except untyped MV).
            var j: u32 = 0;
            while (j < ef.n) : (j += 1) {
                const kid_id = self.kid(f, j);
                const d = self.get(kid_id);
                if (d.tag != .int_v) {
                    const expected = try self.mk_int(lo + j);
                    if (!try self.core_eq(kid_id, expected)) return false;
                    continue;
                }
                if (d.i != lo + j) return false;
            }
            return true;
        }
        const expected = try self.mk_int(lo);
        return self.core_eq(try self.fcn_dom_at(f, 0), expected);
    }
    const c = try self.enum_for_core(dom);
    if (self.get(c).n != ef.n) return false;
    var k: u32 = 0;
    while (k < ef.n) : (k += 1) {
        if (!try self.core_eq(try self.fcn_dom_at(f, k), self.kid(c, k))) return false;
    }
    return true;
}

pub fn mem_rec_set(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
    assert(s != none);
    assert(v != none);
    const e = self.get(s);
    const ev = self.get(v);
    if (ev.tag != .record) {
        if (ev.tag == .model_v and ev.b == 0) return false;
        if (ev.tag == .tuple and ev.n == 0) return false;
        self.msg_reset();
        try self.msg_text("Attempted to check if non-record\n");
        try self.msg_val(v);
        try self.msg_text("\nis in the set of records:\n");
        try self.msg_val(s);
        return error.EvalFailed;
    }
    if (ev.n != e.n) return false;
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

pub fn mem_cross(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
    assert(s != none);
    const e = self.get(s);
    const ev = self.get(v);
    if (ev.tag != .tuple) {
        if (ev.tag == .model_v and ev.b == 0) return false;
        self.msg_reset();
        try self.msg_text("Attempted to check if non-tuple\n");
        try self.msg_val(v);
        try self.msg_text("\nis in the set of tuples:\n");
        try self.msg_val(s);
        return error.EvalFailed;
    }
    if (ev.n != e.n) return false;
    assert(e.n > 0);
    var k: u32 = e.n;
    while (k > 0) {
        k -= 1;
        try self.mem_push(.goal, self.kid(s, k), self.kid(v, k), 0);
    }
    return true;
}

pub fn mem_seq(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
    assert(s != none);
    const e = self.get(s);
    const ev = self.get(v);
    assert(e.tag == .seq_set);
    if (ev.tag != .tuple) {
        if (ev.tag == .model_v and ev.b == 0) return false;
        self.msg_reset();
        try self.msg_text("Attempted to check if the value:\n");
        try self.msg_val(v);
        try self.msg_text("\nis an element of ");
        try self.msg_val(s);
        try self.msg_text(".");
        return error.EvalFailed;
    }
    const vals = self.kids_slice(v)[0..ev.n];
    if (mem_check_slice_simple(self, e.a, vals)) |res| return res;
    var k: u32 = ev.n;
    while (k > 0) {
        k -= 1;
        try self.mem_push(.goal, e.a, vals[k], 0);
    }
    return true;
}

pub fn mem_inf(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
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
