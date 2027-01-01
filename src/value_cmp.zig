//! TLC total-order comparison: `value_cmp` core, fast paths, set and function order.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const StrId = value.StrId;
const ValueId = value.ValueId;
const none = value.none;
const subset_enum_max = value.subset_enum_max;
const Error = value.Error;
const Tag = value.Tag;
const Entry = value.Entry;
const cmp_scalar_entries = ValuePool.cmp_scalar_entries;
const is_bool = ValuePool.is_bool;
const is_scalar_tag = ValuePool.is_scalar_tag;
const is_set_tag = ValuePool.is_set_tag;
const is_small_int = ValuePool.is_small_int;
const kid_slots = ValuePool.kid_slots;

// ---------------------------------------------------------------- comparison

/// TLC's total order (used for set normalization). Fails for incomparable values.
pub fn value_cmp(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
    assert(a != none);
    assert(b != none);
    try self.ensure(.deep, a);
    try self.ensure(.deep, b);
    return self.core_cmp(a, b);
}

pub fn kind_name(t: Tag) []const u8 {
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
pub fn core_cmp(self: *ValuePool, a0: ValueId, b0: ValueId) Error!std.math.Order {
    assert(a0 != none);
    assert(b0 != none);
    if (a0 == b0) return .eq;
    if ((is_small_int(a0) and is_small_int(b0)) or (is_bool(a0) and is_bool(b0))) {
        return std.math.order(a0, b0);
    }
    const ra = self.read_arena(a0);
    const rb = self.read_arena(b0);
    const ea = ra.ar.entries.items[ra.idx];
    const eb = rb.ar.entries.items[rb.idx];
    if (ea.tag == eb.tag) {
        switch (ea.tag) {
            .int_v, .bool_v => return std.math.order(ea.i, eb.i),
            .str_v => return std.math.order(ea.a, eb.a),
            .model_v => if (ea.b == eb.b) return std.math.order(ea.a, eb.a),
            .record => {
                if (ea.n != eb.n) return std.math.order(ea.n, eb.n);
                const ak = ra.ar.ids.items[ea.a .. ea.a + ea.n * 2];
                const bk = rb.ar.ids.items[eb.a .. eb.a + eb.n * 2];
                if (try_cmp_record_slices(self, ak, bk, ea.n)) |ord| return ord;
            },
            .tuple => {
                if (ea.n != eb.n) return std.math.order(ea.n, eb.n);
                const ak = ra.ar.ids.items[ea.a .. ea.a + ea.n];
                const bk = rb.ar.ids.items[eb.a .. eb.a + eb.n];
                if (try_cmp_kids_shallow(self, ak, bk)) |ord| return ord;
            },
            .fcn => {
                if (ea.n != eb.n) return std.math.order(ea.n, eb.n);
                const ak = ra.ar.ids.items[ea.a .. ea.a + ea.n * 2];
                const bk = rb.ar.ids.items[eb.a .. eb.a + eb.n * 2];
                if (std.mem.eql(u32, ak[0..ea.n], bk[0..eb.n])) {
                    if (try_cmp_kids_shallow(self, ak[ea.n..], bk[eb.n..])) |ord| return ord;
                }
            },
            .set_enum => if (ea.b == 0 and eb.b == 0) {
                if (ea.n != eb.n) return std.math.order(ea.n, eb.n);
                const ak = ra.ar.ids.items[ea.a .. ea.a + ea.n];
                const bk = rb.ar.ids.items[eb.a .. eb.a + eb.n];
                if (try_cmp_kids_shallow(self, ak, bk)) |ord| return ord;
            },
            else => {},
        }
    }
    return core_cmp_slow(self, a0, b0);
}

noinline fn core_cmp_slow(self: *ValuePool, a0: ValueId, b0: ValueId) Error!std.math.Order {
    assert(a0 != none);
    assert(b0 != none);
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
        const o = try cmp_step(self, a, b);
        if (o != .eq) return o;
    }
    return .eq;
}

/// Order of two same-tag scalar entries (model values must be type-compatible).
inline fn same_tag_leaf_order(self: *ValuePool, ea: Entry, eb: Entry) Error!?std.math.Order {
    assert(ea.tag == eb.tag);
    assert(ea.tag != .undef);
    switch (ea.tag) {
        .int_v, .bool_v => return std.math.order(ea.i, eb.i),
        .str_v => return std.math.order(ea.a, eb.a),
        .model_v => {
            if (ea.b != eb.b) try self.check_model_compat(ea.a, eb.a);
            return std.math.order(ea.a, eb.a);
        },
        else => return null,
    }
}

pub fn model_type(self: *const ValuePool, s: StrId) ?u8 {
    assert(s != intern.invalid_id);
    assert(s < self.strings.count());
    const t = self.strings.get(s);
    return if (t.len > 2 and t[1] == '_') t[0] else null;
}

pub fn check_model_compat(self: *ValuePool, a: StrId, b: StrId) Error!void {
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

pub inline fn try_cmp_scalar(self: *const ValuePool, a: ValueId, b: ValueId) ?std.math.Order {
    assert(a != none);
    assert(b != none);
    if (a == b) return .eq;
    if ((is_small_int(a) and is_small_int(b)) or (is_bool(a) and is_bool(b))) {
        return std.math.order(a, b);
    }
    return cmp_scalar_entries(self.get(a), self.get(b));
}

const FastCmpKind = enum { scalar_tuple, shallow };

const FastCmpPrep = union(enum) {
    done: ?std.math.Order,
    compound: struct {
        ea: Entry,
        eb: Entry,
        ak: []const ValueId,
        bk: []const ValueId,
    },
};

/// Shared scalar/header fast path for `try_cmp_scalar_tuple` and `try_cmp_shallow`;
/// returns `.compound` without dispatching into kid helpers so the call graph stays acyclic.
inline fn try_cmp_fast(
    self: *const ValuePool,
    comptime kind: FastCmpKind,
    a: ValueId,
    b: ValueId,
) FastCmpPrep {
    assert(a != none);
    assert(b != none);
    if (a == b) return .{ .done = .eq };
    if ((is_small_int(a) and is_small_int(b)) or (is_bool(a) and is_bool(b))) {
        return .{ .done = std.math.order(a, b) };
    }
    const ra = self.read_arena(a);
    const rb = self.read_arena(b);
    const ea = ra.ar.entries.items[ra.idx];
    const eb = rb.ar.entries.items[rb.idx];
    assert(ea.tag != .undef);
    assert(eb.tag != .undef);
    if (ea.tag != eb.tag or is_scalar_tag(ea.tag)) {
        return .{ .done = cmp_scalar_entries(ea, eb) };
    }
    const ok_tag = switch (kind) {
        .scalar_tuple => ea.tag == .tuple or ea.tag == .record,
        .shallow => is_shallow_compound(ea.tag),
    };
    if (!ok_tag) return .{ .done = null };
    return .{ .compound = .{
        .ea = ea,
        .eb = eb,
        .ak = ra.ar.ids.items[ea.a..],
        .bk = rb.ar.ids.items[eb.a..],
    } };
}

pub inline fn try_cmp_scalar_tuple(
    self: *const ValuePool,
    a: ValueId,
    b: ValueId,
) ?std.math.Order {
    assert(a != none);
    assert(b != none);
    return switch (try_cmp_fast(self, .scalar_tuple, a, b)) {
        .done => |o| o,
        .compound => |c| cmp_scalar_tuple_kids(self, c.ea, c.eb, c.ak, c.bk),
    };
}

pub inline fn is_shallow_compound(t: Tag) bool {
    return t == .tuple or t == .record or t == .set_enum;
}

/// Order of two same-tag tuple/record entries whose kids are scalars; `null` when any kid
/// is compound or arity exceeds 4. Kept separate from `cmp_shallow_kids` so the call graph
/// is strictly acyclic (no `tiger_no_recursion` cycle).
inline fn cmp_scalar_tuple_kids(
    self: *const ValuePool,
    ea: Entry,
    eb: Entry,
    ak: []const ValueId,
    bk: []const ValueId,
) ?std.math.Order {
    assert(ea.tag == eb.tag);
    assert(ea.tag == .tuple or ea.tag == .record);
    if (ea.n != eb.n) return std.math.order(ea.n, eb.n);
    if (ea.n > 4) return null;
    if (ea.tag == .record) {
        return self.cmp_record_slices(ak[0 .. ea.n * 2], bk[0 .. ea.n * 2], ea.n);
    }
    for (ak[0..ea.n], bk[0..ea.n]) |va, vb| {
        const o = self.try_cmp_scalar(va, vb) orelse return null;
        if (o != .eq) return o;
    }
    return .eq;
}

/// Order of two same-tag shallow compound entries whose kids start at `ak`/`bk`; `null` when
/// a kid pair is not cheaply decidable or arity exceeds the inline limit.
pub inline fn cmp_shallow_kids(
    self: *const ValuePool,
    ea: Entry,
    eb: Entry,
    ak: []const ValueId,
    bk: []const ValueId,
) ?std.math.Order {
    assert(ea.tag == eb.tag);
    assert(self.empty_set != none);
    switch (ea.tag) {
        .tuple, .set_enum => {
            if (ea.tag == .set_enum and (ea.b != 0 or eb.b != 0)) return null;
            if (ea.n != eb.n) return std.math.order(ea.n, eb.n);
            if (ea.n > (if (ea.tag == .tuple) @as(u32, 4) else 8)) return null;
            for (ak[0..ea.n], bk[0..ea.n]) |va, vb| {
                const o = self.try_cmp_scalar_tuple(va, vb) orelse return null;
                if (o != .eq) return o;
            }
            return .eq;
        },
        .record => {
            if (ea.n != eb.n) return std.math.order(ea.n, eb.n);
            if (ea.n > 8) return null;
            return try_cmp_record_slices(self, ak[0 .. ea.n * 2], bk[0 .. ea.n * 2], ea.n);
        },
        else => return null,
    }
}

inline fn try_cmp_kids_shallow(
    self: *const ValuePool,
    ak: []const ValueId,
    bk: []const ValueId,
) ?std.math.Order {
    assert(ak.len == bk.len);
    assert(self.empty_set != none);
    for (ak, bk) |va, vb| {
        const o = self.try_cmp_shallow(va, vb) orelse return null;
        if (o != .eq) return o;
    }
    return .eq;
}

pub inline fn try_cmp_slice_inline(
    self: *const ValuePool,
    a: ValueId,
    a_off: u32,
    b: ValueId,
    b_off: u32,
    count: u32,
) ?std.math.Order {
    assert(a != none);
    assert(b != none);
    const ak = self.kids_slice(a)[a_off..][0..count];
    const bk = self.kids_slice(b)[b_off..][0..count];
    return try_cmp_kids_shallow(self, ak, bk);
}

pub inline fn try_cmp_record_inline(
    self: *const ValuePool,
    a: ValueId,
    b: ValueId,
    n: u32,
) ?std.math.Order {
    assert(a != none);
    assert(b != none);
    const ak = self.kids_slice(a);
    const bk = self.kids_slice(b);
    assert(ak.len == n * 2);
    assert(bk.len == n * 2);
    return try_cmp_record_slices(self, ak, bk, n);
}

inline fn try_cmp_record_slices(
    self: *const ValuePool,
    ak: []const ValueId,
    bk: []const ValueId,
    n: u32,
) ?std.math.Order {
    assert(ak.len == n * 2);
    assert(bk.len == n * 2);
    assert(n > 0 or ak.len == 0);
    if (!std.mem.eql(u32, ak[0..n], bk[0..n])) {
        for (ak[0..n], bk[0..n]) |ka, kb| {
            const o = std.math.order(ka, kb);
            if (o != .eq) return o;
        }
    }
    for (ak[n..], bk[n..]) |va, vb| {
        const o = self.try_cmp_scalar_tuple(va, vb) orelse return null;
        if (o != .eq) return o;
    }
    return .eq;
}

pub inline fn try_cmp_shallow(self: *const ValuePool, a: ValueId, b: ValueId) ?std.math.Order {
    assert(a != none);
    assert(b != none);
    return switch (try_cmp_fast(self, .shallow, a, b)) {
        .done => |o| o,
        .compound => |c| self.cmp_shallow_kids(c.ea, c.eb, c.ak, c.bk),
    };
}

inline fn cmp_slice_fast(
    self: *ValuePool,
    a: ValueId,
    a_off: u32,
    b: ValueId,
    b_off: u32,
    count: u32,
) Error!std.math.Order {
    assert(a != none);
    assert(b != none);
    assert(@as(u64, a_off) + count <= std.math.maxInt(u32));
    return self.slice_fast(false, a, a_off, b, b_off, count);
}

/// Compares `count` kids of `a` and `b` pairwise until the first difference. Kids that
/// are not cheaply decidable are deferred onto the explicit stack (and `.eq`/`true`
/// is returned for the remainder). `eq_only` selects equality over ordering.
pub fn slice_fast(
    self: *ValuePool,
    comptime eq_only: bool,
    a: ValueId,
    a_off: u32,
    b: ValueId,
    b_off: u32,
    count: u32,
) Error!if (eq_only) bool else std.math.Order {
    assert(a != none);
    assert(b != none);
    assert(@as(u64, a_off) + count <= std.math.maxInt(u32));
    const done = if (eq_only) true else std.math.Order.eq;
    const ak = self.kids_slice(a)[a_off..][0..count];
    const bk = self.kids_slice(b)[b_off..][0..count];
    for (ak, bk, 0..) |va, vb, k| {
        const quick = if (eq_only)
            self.try_cmp_scalar(va, vb)
        else
            self.try_cmp_shallow(va, vb);
        if (quick) |o| {
            if (o == .eq) continue;
            return if (eq_only) false else o;
        }
        const rem: u32 = count - @as(u32, @intCast(k));
        try self.push_pairs_rev(
            if (eq_only) &self.eq_stack else &self.cmp_stack,
            a,
            a_off + @as(u32, @intCast(k)),
            b,
            b_off + @as(u32, @intCast(k)),
            rem,
        );
        return done;
    }
    return done;
}

fn cmp_step(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
    assert(a != none);
    assert(b != none);
    const ea = self.get(a);
    const eb = self.get(b);
    if (ea.tag == eb.tag) {
        if (try same_tag_leaf_order(self, ea, eb)) |o| return o;
    }
    if (ea.tag == .model_v) {
        if (ea.b != 0) return cmp_fail(self, a, b);
        return .lt;
    }
    if (eb.tag == .model_v) {
        if (eb.b != 0) return cmp_fail(self, a, b);
        return .gt;
    }
    if (is_scalar(ea.tag) or is_scalar(eb.tag)) return cmp_fail(self, a, b);
    const sa = is_set_tag(ea.tag);
    const sb = is_set_tag(eb.tag);
    if (sa and sb) return cmp_sets(self, a, b);
    if (sa or sb) return cmp_fail(self, a, b);
    if (!self.is_fcn_like(a) or !self.is_fcn_like(b)) return cmp_fail(self, a, b);
    return cmp_fcns(self, a, b);
}

pub inline fn is_scalar(t: Tag) bool {
    return t == .int_v or t == .bool_v or t == .str_v or t == .undef;
}

pub inline fn is_inf(t: Tag) bool {
    return t == .inf_nat or t == .inf_int or t == .inf_real or t == .inf_string;
}

pub inline fn is_user_set(t: Tag) bool {
    return is_inf(t) or t == .seq_set;
}

/// True when `v` is a lazy `.filter_set` whose underlying base set is enumerable.
pub fn is_enumerable_filter_set(self: *const ValuePool, v: ValueId) bool {
    assert(v != none);
    assert(self.empty_set != none);
    var cur = v;
    var depth: u32 = 0;
    while (depth < 64) : (depth += 1) {
        const e = self.get(cur);
        if (e.tag != .filter_set) return depth > 0 and self.enumerable(cur);
        cur = e.a;
    }
    return false;
}

pub inline fn has_lazy_one(self: *const ValuePool, v: ValueId) bool {
    assert(v != none);
    assert(self.empty_set != none);
    if (self.perm_lazy_end == 0 and self.scratch_lazy_end == 0) return false;
    if (v < value.small_int_end) return false;
    const e = self.get(v);
    return e.tag == .lazy_fcn or
        (e.tag == .filter_set and self.is_enumerable_filter_set(v)) or
        ((e.tag == .tuple or e.tag == .record or e.tag == .fcn or e.tag == .set_enum) and
            e.i != 0);
}

pub inline fn any_has_lazy(self: *const ValuePool, items: []const ValueId) bool {
    assert(self.empty_set != none);
    assert(items.len <= std.math.maxInt(u32));
    if (self.perm_lazy_end == 0 and self.scratch_lazy_end == 0) return false;
    for (items) |v| {
        if (self.has_lazy_one(v)) return true;
    }
    return false;
}

pub fn has_lazy(self: *const ValuePool, root: ValueId) bool {
    assert(root != none);
    assert(self.consistent());
    return self.has_lazy_one(root);
}

fn cmp_sets(self: *ValuePool, a: ValueId, b: ValueId) Error!std.math.Order {
    assert(a != none);
    assert(b != none);
    const ea = self.get(a);
    const eb = self.get(b);
    if (is_inf(ea.tag) and is_inf(eb.tag)) return std.math.order(
        @backingInt(ea.tag),
        @backingInt(eb.tag),
    );
    if (ea.tag == .seq_set and eb.tag == .seq_set) {
        try self.cmp_stack.append(self.gpa, ea.a);
        try self.cmp_stack.append(self.gpa, eb.a);
        return .eq;
    }
    if (!self.enumerable(a) and !is_user_set(ea.tag)) return self.not_enumerable(a);
    if (!self.enumerable(b) and !is_user_set(eb.tag)) return self.not_enumerable(b);
    if (is_user_set(ea.tag) or is_user_set(eb.tag)) {
        if (is_user_set(ea.tag) and is_user_set(eb.tag)) return std.math.order(
            @backingInt(ea.tag),
            @backingInt(eb.tag),
        );
        const u = if (is_user_set(ea.tag)) a else b;
        const o = if (is_user_set(ea.tag)) b else a;
        return self.fail_overridden_cmp(u, o);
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

pub fn enum_for_core(self: *ValuePool, s: ValueId) Error!ValueId {
    assert(s != none);
    const e = self.get(s);
    assert(is_set_tag(e.tag));
    if (!e.fin or e.tag == .seq_set) return self.not_enumerable(s);
    const c = self.cached_enum(s);
    if (c != none) return c;
    if (e.tag == .k_subset) {
        const mat = try self.enum_chain(s);
        if (self.is_readonly_id(s)) {
            try self.worker_enums.put(self.gpa, s, mat);
        } else {
            try self.note_scratch_dirty(s);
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
pub fn push_pairs_rev(
    self: *ValuePool,
    stack: *std.ArrayList(u32),
    x: ValueId,
    xs: u32,
    y: ValueId,
    ys: u32,
    count: u32,
) Error!void {
    assert(x != none);
    assert(y != none);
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
        return cmp_slice_fast(self, a, 0, b, 0, ea.n);
    }
    if (ea.tag == .record and eb.tag == .record) {
        const an = self.kids_slice(a)[0..ea.n];
        const bn = self.kids_slice(b)[0..eb.n];
        if (!std.mem.eql(u32, an, bn)) {
            for (an, bn) |ka, kb| {
                const o = std.math.order(ka, kb);
                if (o != .eq) return o;
            }
        }
        return cmp_slice_fast(self, a, ea.n, b, eb.n, ea.n);
    }
    if (ea.tag == .fcn and eb.tag == .fcn) {
        const ad = self.kids_slice(a)[0..ea.n];
        const bd = self.kids_slice(b)[0..eb.n];
        if (std.mem.eql(u32, ad, bd)) {
            return cmp_slice_fast(self, a, ea.n, b, eb.n, ea.n);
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
