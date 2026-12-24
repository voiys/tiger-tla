//! Structural equality: `value_eq` core, fast paths, lazy set equality, failures.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const ValueId = value.ValueId;
const none = value.none;
const Error = value.Error;
const Entry = value.Entry;
const ArenaRef = ValuePool.ArenaRef;
const is_bool = ValuePool.is_bool;
const is_inf = ValuePool.is_inf;
const is_scalar = ValuePool.is_scalar;
const is_set_tag = ValuePool.is_set_tag;
const is_small_int = ValuePool.is_small_int;
const is_user_set = ValuePool.is_user_set;
const kid_slots = ValuePool.kid_slots;
const kind_name = ValuePool.kind_name;

// ---------------------------------------------------------------- equality

/// TLA+ equality with TLC's errors for values of different kinds.
inline fn eq_kids_with(
    self: *const ValuePool,
    comptime cmp_fn: anytype,
    ak: []const ValueId,
    bk: []const ValueId,
) ?bool {
    assert(ak.len == bk.len);
    assert(self.empty_set != none);
    for (ak, bk) |va, vb| {
        const o = cmp_fn(self, va, vb) orelse return null;
        if (o != .eq) return false;
    }
    return true;
}

inline fn try_eq_deep_same(
    self: *const ValuePool,
    ra: ArenaRef,
    ea: Entry,
    rb: ArenaRef,
    eb: Entry,
) ?bool {
    assert(ea.tag == eb.tag);
    assert(ea.deep);
    assert(eb.deep);
    assert(ra.idx < ra.ar.entries.items.len);
    assert(rb.idx < rb.ar.entries.items.len);
    switch (ea.tag) {
        .tuple => {
            if (ea.n != eb.n) return false;
            const ak = ra.ar.ids.items[ea.a..][0..ea.n];
            const bk = rb.ar.ids.items[eb.a..][0..eb.n];
            return eq_kids_with(self, ValuePool.try_cmp_shallow, ak, bk);
        },
        .record => {
            if (ea.n != eb.n) return false;
            const ak = ra.ar.ids.items[ea.a..][0 .. ea.n * 2];
            const bk = rb.ar.ids.items[eb.a..][0 .. eb.n * 2];
            if (!std.mem.eql(u32, ak[0..ea.n], bk[0..eb.n])) return false;
            return eq_kids_with(self, ValuePool.try_cmp_scalar_tuple, ak[ea.n..], bk[eb.n..]);
        },
        .fcn => {
            if (ea.n != eb.n) return false;
            const ak = ra.ar.ids.items[ea.a..][0 .. ea.n * 2];
            const bk = rb.ar.ids.items[eb.a..][0 .. eb.n * 2];
            if (!std.mem.eql(u32, ak[0..ea.n], bk[0..eb.n])) return null;
            return eq_kids_with(self, ValuePool.try_cmp_shallow, ak[ea.n..], bk[eb.n..]);
        },
        .set_enum => if (ea.b == 0 and eb.b == 0) {
            if (ea.n != eb.n) return false;
            const ak = ra.ar.ids.items[ea.a..][0..ea.n];
            const bk = rb.ar.ids.items[eb.a..][0..eb.n];
            return eq_kids_with(self, ValuePool.try_cmp_shallow, ak, bk);
        },
        else => {},
    }
    return null;
}

inline fn eq_same_scalar_entry(self: *ValuePool, ea: Entry, eb: Entry) Error!?bool {
    assert(ea.tag == eb.tag);
    assert(ea.tag != .undef);
    return switch (ea.tag) {
        .int_v, .bool_v => ea.i == eb.i,
        .str_v => ea.a == eb.a,
        .model_v => blk: {
            if (ea.b != eb.b) try self.check_model_compat(ea.a, eb.a);
            break :blk ea.a == eb.a;
        },
        else => null,
    };
}

pub fn value_eq(self: *ValuePool, a: ValueId, b: ValueId) Error!bool {
    assert(a != none);
    assert(b != none);
    if (try eq_shallow(self, a, b)) |eq| return eq;
    if (!self.get(a).deep) try self.ensure(.deep, a);
    if (!self.get(b).deep) try self.ensure(.deep, b);
    return self.core_eq(a, b);
}

/// `value_eq` for the membership core: a side that is not deep yet becomes a demand on
/// the enclosing driver instead of a nested `ensure`.
pub fn mem_eq(self: *ValuePool, a: ValueId, b: ValueId) Error!bool {
    assert(a != none);
    assert(b != none);
    if (try eq_shallow(self, a, b)) |eq| return eq;
    if (!self.task_done(.deep, a)) return self.need_deep(a);
    if (!self.task_done(.deep, b)) return self.need_deep(b);
    return self.core_eq(a, b);
}

/// The equality answers that need neither side deep, else null.
inline fn eq_shallow(self: *ValuePool, a: ValueId, b: ValueId) Error!?bool {
    assert(a != none);
    assert(b != none);
    if (a == b) return true;
    if ((is_small_int(a) and is_small_int(b)) or (is_bool(a) and is_bool(b))) return false;
    const ra = self.read_arena(a);
    const rb = self.read_arena(b);
    const ea = ra.ar.entries.items[ra.idx];
    const eb = rb.ar.entries.items[rb.idx];
    if (ea.tag == eb.tag) {
        if (try eq_same_scalar_entry(self, ea, eb)) |eq| return eq;
        if (ea.deep and eb.deep) {
            if (try_eq_deep_same(self, ra, ea, rb, eb)) |eq| return eq;
        }
    }
    if (ea.tag == .set_enum and eb.tag == .set_enum and
        ea.b == 0 and eb.b == 0 and ea.n != eb.n) return false;
    if ((ea.tag == .k_subset and ea.b > 0 and eb.tag == .subset) or
        (eb.tag == .k_subset and eb.b > 0 and ea.tag == .subset)) return false;
    return null;
}

fn eq_fail(self: *ValuePool, a: ValueId, b: ValueId) Error {
    assert(a != none);
    assert(b != none);
    const ea = self.get(a);
    const eb = self.get(b);
    if (ea.tag == .lazy_fcn and ea.i > 0 and ea.i != none) {
        const dom: ValueId = @intCast(ea.i);
        if (is_user_set(self.get(dom).tag)) return self.fail_value(
            "Attempted to compute the number of elements in the overridden value ",
            dom,
            ".",
        );
    }
    if (eb.tag == .lazy_fcn and eb.i > 0 and eb.i != none) {
        const dom: ValueId = @intCast(eb.i);
        if (is_user_set(self.get(dom).tag)) return self.fail_value(
            "Attempted to compute the number of elements in the overridden value ",
            dom,
            ".",
        );
    }
    const ta = ea.tag;
    self.msg_reset();
    try self.msg_print("Attempted to check equality of {s} ", .{kind_name(ta)});
    try self.msg_val(a);
    try self.msg_print(" with non-{s}:\n", .{kind_name(ta)});
    try self.msg_val(b);
    return error.EvalFailed;
}

pub fn core_eq(self: *ValuePool, a0: ValueId, b0: ValueId) Error!bool {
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
            .tuple => {
                if (ea.n != eb.n) return false;
                if (self.try_cmp_slice_inline(a0, 0, b0, 0, ea.n)) |ord| return ord == .eq;
            },
            .record => {
                if (ea.n != eb.n) return false;
                if (self.try_cmp_record_inline(a0, b0, ea.n)) |ord| return ord == .eq;
            },
            .fcn => {
                if (ea.n != eb.n) return false;
                const ak = self.kids_slice(a0);
                const bk = self.kids_slice(b0);
                if (std.mem.eql(u32, ak[0..ea.n], bk[0..eb.n])) {
                    if (self.try_cmp_slice_inline(a0, ea.n, b0, eb.n, ea.n)) |ord| {
                        return ord == .eq;
                    }
                }
            },
            .set_enum => if (ea.b == 0 and eb.b == 0) {
                if (ea.n != eb.n) return false;
                if (self.try_cmp_slice_inline(a0, 0, b0, 0, ea.n)) |ord| return ord == .eq;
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
        if (!try eq_step(self, a, b)) return false;
    }
    return true;
}

inline fn eq_slice_fast(
    self: *ValuePool,
    a: ValueId,
    a_off: u32,
    b: ValueId,
    b_off: u32,
    count: u32,
) Error!bool {
    assert(a != none);
    assert(b != none);
    assert(@as(u64, a_off) + count <= std.math.maxInt(u32));
    return self.slice_fast(true, a, a_off, b, b_off, count);
}

fn eq_step(self: *ValuePool, a: ValueId, b: ValueId) Error!bool {
    assert(a != none);
    assert(b != none);
    const ea = self.get(a);
    const eb = self.get(b);
    if (ea.tag == eb.tag) {
        if (try eq_same_scalar_entry(self, ea, eb)) |eq| return eq;
    }
    if (ea.tag == .model_v) {
        if (ea.b != 0) return eq_fail(self, a, b);
        return false;
    }
    if (eb.tag == .model_v) {
        if (eb.b != 0) return eq_fail(self, a, b);
        return false;
    }
    if (is_scalar(ea.tag) or is_scalar(eb.tag)) return eq_fail(self, a, b);
    const sa = is_set_tag(ea.tag);
    const sb = is_set_tag(eb.tag);
    if (sa and sb) return eq_sets(self, a, b);
    if (sa or sb) return eq_fail(self, a, b);
    if (!self.is_fcn_like(a) or !self.is_fcn_like(b)) {
        const both_lazy = ea.tag == .lazy_fcn and eb.tag == .lazy_fcn;
        if (both_lazy and ea.b == eb.b and ea.n == 0 and eb.n == 0) return true;
        return eq_fail(self, a, b);
    }
    if (ea.n != eb.n) return false;
    if (ea.tag != eb.tag) return eq_fcns_cross(self, a, b, ea.n);
    if (ea.tag == .record) {
        const an = self.kids_slice(a)[0..ea.n];
        const bn = self.kids_slice(b)[0..eb.n];
        if (!std.mem.eql(u32, an, bn)) return false;
        return eq_slice_fast(self, a, ea.n, b, eb.n, ea.n);
    }
    if (ea.tag == .tuple) return eq_slice_fast(self, a, 0, b, 0, ea.n);
    const ad = self.kids_slice(a)[0..ea.n];
    const bd = self.kids_slice(b)[0..eb.n];
    if (std.mem.eql(u32, ad, bd)) return eq_slice_fast(self, a, ea.n, b, eb.n, ea.n);
    try self.push_pairs_rev(&self.eq_stack, a, 0, b, 0, kid_slots(ea));
    return true;
}

/// Cross-representation function equality (tuple/record/fcn): compare domains first so
/// incomparable keys (e.g. `<<1>>` vs `[a |-> 1]`) fail like TLC's `FcnRcdValue.equals`.
fn eq_fcns_cross(self: *ValuePool, a: ValueId, b: ValueId, n: u32) Error!bool {
    assert(a != none);
    assert(b != none);
    assert(self.is_fcn_like(a));
    assert(self.is_fcn_like(b));
    if (n == 0) return true;
    try self.eq_stack.ensureUnusedCapacity(self.gpa, @as(usize, n) * 4);
    var k: u32 = n;
    while (k > 0) {
        k -= 1;
        self.eq_stack.appendAssumeCapacity(self.fcn_val_at(a, k));
        self.eq_stack.appendAssumeCapacity(self.fcn_val_at(b, k));
    }
    k = n;
    while (k > 0) {
        k -= 1;
        const da = try self.fcn_dom_at(a, k);
        const db = try self.fcn_dom_at(b, k);
        self.eq_stack.appendAssumeCapacity(da);
        self.eq_stack.appendAssumeCapacity(db);
    }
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
    if (ka == 0 and kb == 0) return true;
    if ((ea.tag == .k_subset and ea.b > 0 and eb.tag == .subset) or
        (eb.tag == .k_subset and eb.b > 0 and ea.tag == .subset)) return false;
    if (ea.tag == .k_subset and eb.tag == .k_subset and ea.b > 0 and eb.b > 0) {
        if (ea.b != eb.b and ka > 0 and kb > 0) return false;
        if (ea.b == eb.b and ka > 0 and kb > 0) {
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
    if (!self.enumerable(a) or !self.enumerable(b)) {
        return eq_lazy_sets(self, a, b);
    }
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
    assert(!self.enumerable(a) or !self.enumerable(b));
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
    return eq_lazy_mismatch(self, a, b, ea, eb);
}

fn eq_lazy_mismatch(self: *ValuePool, a: ValueId, b: ValueId, ea: Entry, eb: Entry) Error!bool {
    assert(a != none);
    assert(b != none);
    if (ea.tag == .cup or eb.tag == .cup) {
        const c = if (ea.tag == .cup) ea else eb;
        return self.fail_enum_cup(c.a, c.b);
    }
    if (ea.tag == .cap or eb.tag == .cap) {
        const c = if (ea.tag == .cap) ea else eb;
        return self.fail_enum_cap(c.a, c.b);
    }
    if (ea.tag == .diff or eb.tag == .diff) {
        const d = if (ea.tag == .diff) ea else eb;
        return self.fail_value(
            "Attempted to enumerate S \\ T when S:\n",
            d.a,
            "\nis not enumerable.",
        );
    }
    if (ea.tag == .filter_set or eb.tag == .filter_set) {
        const fl = if (ea.tag == .filter_set) ea else eb;
        return self.fail_enum_filter(fl.a);
    }
    if (ea.tag == .union_set or eb.tag == .union_set) {
        return self.fail(
            "Attempted to enumerate UNION(s), but some element of s is nonenumerable.",
            .{},
        );
    }
    if (is_user_set(ea.tag) and !is_user_set(eb.tag)) {
        return self.fail_overridden_cmp(a, b);
    }
    if (is_user_set(eb.tag) and !is_user_set(ea.tag)) {
        if (ea.tag == .set_enum) return fail_set_eq_val(self, a, b);
        return self.fail_overridden_cmp(b, a);
    }
    if (ea.fin != eb.fin) return false;
    return self.fail("Attempted to check equality of two non-enumerable sets.", .{});
}

pub fn fail_overridden_cmp(self: *ValuePool, u: ValueId, o: ValueId) Error {
    assert(u != none);
    assert(o != none);
    self.msg_reset();
    try self.msg_text("Attempted to compare overridden value ");
    try self.msg_val(u);
    try self.msg_text(" with non-overridden value:\n");
    try self.msg_val(o);
    return error.EvalFailed;
}

fn fail_set_eq_val(self: *ValuePool, s: ValueId, v: ValueId) Error {
    assert(s != none);
    assert(v != none);
    self.msg_reset();
    try self.msg_text("Attempted to check equality of the set ");
    try self.msg_val(s);
    try self.msg_text(" with the value:\n");
    try self.msg_val(v);
    return error.EvalFailed;
}

pub fn fail_enum_cup(self: *ValuePool, a: ValueId, b: ValueId) Error {
    assert(a != none);
    assert(b != none);
    const s1 = if (!self.enumerable(a) and self.enumerable(b)) b else a;
    const s2 = if (!self.enumerable(a) and self.enumerable(b)) a else b;
    self.msg_reset();
    try self.msg_text("Attempted to enumerate S \\cup T when S:\n");
    try self.msg_val(s1);
    try self.msg_text("\nand T:\n");
    try self.msg_val(s2);
    try self.msg_text("\nare not both enumerable");
    return error.EvalFailed;
}

pub fn fail_enum_cap(self: *ValuePool, a: ValueId, b: ValueId) Error {
    assert(a != none);
    assert(b != none);
    self.msg_reset();
    try self.msg_text("Attempted to enumerate S \\cap T when neither S:\n");
    try self.msg_val(a);
    try self.msg_text("\nnor T:\n");
    try self.msg_val(b);
    try self.msg_text("\nis enumerable");
    return error.EvalFailed;
}

pub fn fail_enum_filter(self: *ValuePool, base: ValueId) Error {
    assert(base != none);
    assert(self.consistent());
    return self.fail_value(
        "Attempted to enumerate { x \\in S : p(x) } when S:\n",
        base,
        "\nis not enumerable",
    );
}
