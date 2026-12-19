//! Set/function predicates, enumerability, function lookup/apply/replace/domain.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const StrId = value.StrId;
const ValueId = value.ValueId;
const none = value.none;
const scratch_bit = value.scratch_bit;
const Error = value.Error;
const Tag = value.Tag;
const Entry = value.Entry;
const is_small_int = ValuePool.is_small_int;
const kid_slots = ValuePool.kid_slots;
const small_int_of = ValuePool.small_int_of;
const value_kid_range = ValuePool.value_kid_range;

pub inline fn is_set_tag(t: Tag) bool {
    return switch (t) {
        .set_enum, .interval, .subset, .fcn_set, .rec_set, .cross, .seq_set, .k_subset => true,
        .cup, .cap, .diff, .union_set, .filter_set => true,
        .inf_nat, .inf_int, .inf_real, .inf_string, .any_set => true,
        else => false,
    };
}

pub inline fn is_set(self: *const ValuePool, id: ValueId) bool {
    assert(id != none);
    assert(self.empty_set != none);
    return is_set_tag(self.get(id).tag);
}

pub inline fn is_fcn_like(self: *const ValuePool, id: ValueId) bool {
    assert(id != none);
    assert(self.empty_tuple != none);
    const t = self.get(id).tag;
    return t == .tuple or t == .record or t == .fcn;
}

pub inline fn enumerable(self: *const ValuePool, id: ValueId) bool {
    assert(id != none);
    const e = self.get(id);
    assert(is_set_tag(e.tag));
    if (e.tag == .set_enum or e.tag == .interval) return true;
    if (!e.fin or e.tag == .seq_set) return false;
    return enumerable_compound(self, id);
}

fn enumerable_compound(self: *const ValuePool, root: ValueId) bool {
    assert(root != none);
    assert(self.consistent());
    var stack: [64]ValueId = undefined;
    var sp: usize = 0;
    stack[sp] = root;
    sp += 1;
    while (sp > 0) {
        sp -= 1;
        const s = stack[sp];
        const e = self.get(s);
        if (!is_set_tag(e.tag) or !e.fin) return false;
        switch (e.tag) {
            .set_enum, .interval => {},
            .seq_set, .inf_nat, .inf_int, .inf_real, .inf_string, .any_set, .filter_set => {
                return false;
            },
            .subset, .diff => if (sp < stack.len) {
                stack[sp] = e.a;
                sp += 1;
            },
            .k_subset => if (e.b > 0 and sp < stack.len) {
                stack[sp] = e.a;
                sp += 1;
            },
            .fcn_set => {
                if (self.known_size(e.a) == 0) continue;
                if (self.known_size(e.b) == 0 and self.is_definitely_nonempty(e.a)) continue;
                if (sp + 1 < stack.len) {
                    stack[sp] = e.a;
                    stack[sp + 1] = e.b;
                    sp += 2;
                }
            },
            .cup => if (sp + 1 < stack.len) {
                stack[sp] = e.a;
                stack[sp + 1] = e.b;
                sp += 2;
            },
            .cap => if (!enumerable_leaf(self, e.a) and !enumerable_leaf(self, e.b)) return false,
            .cross, .rec_set => if (!push_prod_enum(self, &stack, &sp, s, e)) continue,
            .union_set => for (0..e.n) |k| {
                if (sp < stack.len) {
                    stack[sp] = self.kid(s, @intCast(k));
                    sp += 1;
                }
            },
            else => return false,
        }
    }
    return true;
}

fn push_prod_enum(
    self: *const ValuePool,
    stack: *[64]ValueId,
    sp: *usize,
    s: ValueId,
    e: Entry,
) bool {
    assert(e.tag == .cross or e.tag == .rec_set);
    assert(sp.* <= stack.len);
    const base: u32 = if (e.tag == .rec_set) e.n else 0;
    for (0..e.n) |k| {
        if (self.known_size(self.kid(s, base + @as(u32, @intCast(k)))) == 0) return false;
    }
    for (0..e.n) |k| {
        if (sp.* < stack.len) {
            stack[sp.*] = self.kid(s, base + @as(u32, @intCast(k)));
            sp.* += 1;
        }
    }
    return true;
}

fn enumerable_leaf(self: *const ValuePool, s: ValueId) bool {
    assert(s != none);
    const e = self.get(s);
    if (!is_set_tag(e.tag) or !e.fin) return false;
    return switch (e.tag) {
        .set_enum, .interval => true,
        .seq_set, .inf_nat, .inf_int, .inf_real, .inf_string, .any_set, .filter_set => false,
        else => true,
    };
}

pub inline fn is_derived(t: Tag) bool {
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

const FcnLookupMode = enum { pos, val };

inline fn fcn_lookup_fast(
    self: *const ValuePool,
    comptime mode: FcnLookupMode,
    f: ValueId,
    arg: ValueId,
) ?(if (mode == .pos) u32 else ValueId) {
    assert(f != none);
    assert(arg != none);
    const rf = self.read_arena(f);
    const ef = rf.ar.entries.items[rf.idx];
    switch (ef.tag) {
        .tuple => {
            const iv = if (is_small_int(arg)) small_int_of(arg) else blk: {
                const ea = self.get(arg);
                if (ea.tag != .int_v) return null;
                break :blk ea.i;
            };
            if (iv < 1 or iv > ef.n) return null;
            const idx: u32 = @intCast(iv - 1);
            return if (mode == .pos) idx else rf.ar.ids.items[ef.a + idx];
        },
        .record => {
            const ea = self.get(arg);
            if (ea.tag != .str_v) return null;
            const span: u32 = if (mode == .pos) ef.n else ef.n * 2;
            const kids = rf.ar.ids.items[ef.a .. ef.a + span];
            return if (mode == .pos)
                find_name_pos(kids, ea.a)
            else
                record_field_in_kids(kids, ef.n, ea.a);
        },
        .fcn => {
            const span: u32 = if (mode == .pos) ef.n else ef.n * 2;
            const kids = rf.ar.ids.items[ef.a .. ef.a + span];
            return switch (probe_scalar_keys(self, kids[0..ef.n], arg)) {
                .hit => |k| if (mode == .pos) k else kids[ef.n + k],
                .miss, .unknown => null,
            };
        },
        else => return null,
    }
}

/// Fast position lookup for tuples, records, and scalar-keyed functions; null on fallback/miss.
pub inline fn fcn_find_fast(self: *const ValuePool, f: ValueId, arg: ValueId) ?u32 {
    assert(f != none);
    assert(arg != none);
    return fcn_lookup_fast(self, .pos, f, arg);
}

const KeyProbe = union(enum) { hit: u32, miss, unknown };

/// Position of `arg` among the sorted domain `dom`: linear scan for tiny domains, then a
/// binary search by scalar order; `.unknown` when a key pair needs the full comparison.
inline fn probe_scalar_keys(
    self: *const ValuePool,
    dom: []const ValueId,
    arg: ValueId,
) KeyProbe {
    assert(arg != none);
    assert(dom.len <= std.math.maxInt(u32));
    if (dom.len <= 8) {
        for (dom, 0..) |kv, k| {
            if (kv == arg) return .{ .hit = @intCast(k) };
        }
    }
    var lo: usize = 0;
    var hi: usize = dom.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const kv = dom[mid];
        if (kv == arg) return .{ .hit = @intCast(mid) };
        const c = self.try_cmp_scalar_tuple(kv, arg) orelse return .unknown;
        switch (c) {
            .eq => return .{ .hit = @intCast(mid) },
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return .miss;
}

/// Position of `field` in the sorted record name list `names` (linear when tiny).
inline fn find_name_pos(names: []const ValueId, field: StrId) ?u32 {
    assert(field != intern.invalid_id);
    assert(names.len <= std.math.maxInt(u32));
    if (names.len <= 8) {
        for (names, 0..) |nm, k| {
            if (nm == field) return @intCast(k);
        }
        return null;
    }
    var lo: usize = 0;
    var hi: usize = names.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (names[mid] == field) return @intCast(mid);
        if (names[mid] < field) lo = mid + 1 else hi = mid;
    }
    return null;
}

/// Fast membership test in the domain of a deep `.fcn`. Returns `true`/`false` when
/// resolved via scalar order, or `null` when non-scalar / tag-mismatch fallback is needed.
pub inline fn fcn_dom_contains_fast(
    self: *const ValuePool,
    obj: ValueId,
    arg: ValueId,
) ?bool {
    assert(obj != none);
    assert(arg != none);
    const ro = self.read_arena(obj);
    const ef = ro.ar.entries.items[ro.idx];
    assert(ef.tag == .fcn);
    assert(ef.deep);
    if (ef.n == 0) return if (self.get(arg).deep) false else null;
    const dom = ro.ar.ids.items[ef.a .. ef.a + ef.n];
    return switch (probe_scalar_keys(self, dom, arg)) {
        .hit => true,
        .miss => false,
        .unknown => null,
    };
}

/// The position of `arg` in the domain of `f`, or null.
pub fn fcn_find(self: *ValuePool, f: ValueId, arg: ValueId) Error!?u32 {
    assert(f != none);
    assert(arg != none);
    if (self.fcn_find_fast(f, arg)) |pos| return pos;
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
            return find_name_pos(self.kids_slice(f)[0..e.n], ea.a);
        },
        .fcn => {
            if (!self.task_done(.deep, arg)) try self.ensure(.deep, arg);
            const n = e.n;
            if (!self.task_done(.deep, f)) {
                var k: u32 = 0;
                while (k < n) : (k += 1) {
                    const dk = self.kid(f, k);
                    if (!self.task_done(.deep, dk)) try self.ensure(.deep, dk);
                }
            }
            return self.bsearch_kids(f, 0, n, arg);
        },
        else => unreachable,
    }
}

/// Single-arena read returning record `names ++ vals` slice, or null if not a `.record`.
pub inline fn record_kids(self: *const ValuePool, rec: ValueId) ?[]const ValueId {
    assert(rec != none);
    const r = self.read_arena(rec);
    const e = r.ar.entries.items[r.idx];
    assert(e.tag != .undef);
    if (e.tag != .record) return null;
    return r.ar.ids.items[e.a .. e.a + e.n * 2];
}

/// Single-arena read returning tuple element slice, or null if not a `.tuple`.
pub inline fn tuple_kids(self: *const ValuePool, tup: ValueId) ?[]const ValueId {
    assert(tup != none);
    const r = self.read_arena(tup);
    const e = r.ar.entries.items[r.idx];
    assert(e.tag != .undef);
    if (e.tag != .tuple) return null;
    return r.ar.ids.items[e.a .. e.a + e.n];
}

inline fn record_field_in_kids(kids: []const ValueId, n: u32, field: StrId) ?ValueId {
    assert(kids.len == n * 2);
    assert(field != intern.invalid_id);
    const k = find_name_pos(kids[0..n], field) orelse return null;
    return kids[n + k];
}

/// Fast record field lookup by `StrId` (single arena read; null on non-record or missing).
pub inline fn record_field_fast(self: *const ValuePool, rec: ValueId, field: StrId) ?ValueId {
    assert(rec != none);
    assert(field != intern.invalid_id);
    const r = self.read_arena(rec);
    const e = r.ar.entries.items[r.idx];
    if (e.tag != .record) return null;
    const kids = r.ar.ids.items[e.a .. e.a + e.n * 2];
    return record_field_in_kids(kids, e.n, field);
}

/// Fast function application for tuples, records, and scalar-keyed functions; returns null
/// on miss, error, or non-scalar key so the caller falls back to `fcn_apply`.
pub inline fn fcn_apply_fast(self: *const ValuePool, f: ValueId, arg: ValueId) ?ValueId {
    assert(f != none);
    assert(arg != none);
    return fcn_lookup_fast(self, .val, f, arg);
}

/// Zero-allocation 2-arg function application `f[k1, k2]` for `.fcn` with 2-tuple keys.
pub inline fn fcn_apply_pair_fast(
    self: *const ValuePool,
    f: ValueId,
    k1: ValueId,
    k2: ValueId,
) ?ValueId {
    assert(f != none);
    assert(k1 != none);
    assert(k2 != none);
    const rf = self.read_arena(f);
    const ef = rf.ar.entries.items[rf.idx];
    if (ef.tag != .fcn or ef.n == 0) return null;
    const kids = rf.ar.ids.items[ef.a .. ef.a + ef.n * 2];
    const dom = kids[0..ef.n];
    var lo: usize = 0;
    var hi: usize = ef.n;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const kv = dom[mid];
        const rk = self.read_arena(kv);
        const ek = rk.ar.entries.items[rk.idx];
        if (ek.tag != .tuple or ek.n != 2) return null;
        const kk = rk.ar.ids.items[ek.a .. ek.a + 2];
        const c1 = self.try_cmp_scalar(kk[0], k1) orelse return null;
        const c = if (c1 != .eq) c1 else (self.try_cmp_scalar(kk[1], k2) orelse return null);
        switch (c) {
            .eq => return kids[ef.n + mid],
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return null;
}

/// Applies a tuple, record or function, with TLC's error messages.
pub fn fcn_apply(self: *ValuePool, f: ValueId, arg: ValueId) Error!ValueId {
    assert(f != none);
    assert(arg != none);
    if (self.fcn_apply_fast(f, arg)) |val| return val;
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
    const ar = &self.arenas[1];
    const total_entries = try self.entries_used(.scratch);
    try ar.reserve_one(self.gpa, total);
    assert(ar.ids.items.len + total < std.math.maxInt(u32));
    const dst_start: u32 = @intCast(ar.ids.items.len);
    const dst = ar.ids.allocatedSlice()[dst_start..][0..total];
    @memcpy(dst, self.kids_slice(f));
    dst[at] = v;
    ar.ids.items.len = dst_start + total;
    const r = value_kid_range(e);
    const hl = self.has_lazy_one(v) or (e.i != 0 and self.any_has_lazy(dst[r[0]..r[1]]));
    var copy = e;
    copy.a = dst_start;
    copy.i = @intFromBool(hl);
    copy.prep = true;
    const kids_deep = if (e.deep and self.get(v).deep) true else self.all_deep(dst[r[0]..r[1]]);
    copy.deep = !hl and kids_deep;
    const slot_idx: u32 = @intCast(total_entries);
    ar.push_entry(copy);
    const id: ValueId = slot_idx | scratch_bit;
    assert(self.fcn_val_at(id, k) == v);
    return id;
}

fn fcn_lower_bound(self: *ValuePool, base: ValueId, n: u32, key: ValueId) Error!struct {
    pos: u32,
    found: bool,
} {
    assert(base != none);
    assert(key != none);
    assert(self.get(base).tag == .fcn);
    assert(self.get(base).n == n);
    var lo: u32 = 0;
    var hi: u32 = n;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const kv = self.kids_slice(base)[mid];
        if (kv == key) return .{ .pos = mid, .found = true };
        const ord = self.try_cmp_scalar_tuple(kv, key) orelse try self.core_cmp(kv, key);
        switch (ord) {
            .eq => return .{ .pos = mid, .found = true },
            .lt => lo = mid + 1,
            .gt => hi = mid,
        }
    }
    return .{ .pos = lo, .found = false };
}

/// Fast `base @@ (k :> v)` (`override == false`) or `(k :> v) @@ base` (`override == true`)
/// for a `.fcn` `base`, avoiding full O(N log N) sorting.
pub fn fcn_at_at_singleton(
    self: *ValuePool,
    base: ValueId,
    key: ValueId,
    val: ValueId,
    override: bool,
) Error!ValueId {
    assert(base != none);
    assert(key != none);
    assert(val != none);
    assert(self.get(base).tag == .fcn);
    if (!self.get(base).deep) try self.ensure(.deep, base);
    if (!self.get(key).deep) try self.ensure(.deep, key);
    const n = self.get(base).n;
    const lb = try fcn_lower_bound(self, base, n, key);
    if (lb.found) {
        if (!override) return base;
        return self.fcn_replace(base, lb.pos, val);
    }
    const total: usize = @as(usize, n) + 1;
    const kids = self.kids_slice(base);
    const dom = kids[0..n];
    const vals = kids[n .. n * 2];
    if (total <= 32) {
        var ndom: [32]ValueId = undefined;
        var nval: [32]ValueId = undefined;
        @memcpy(ndom[0..lb.pos], dom[0..lb.pos]);
        ndom[lb.pos] = key;
        @memcpy(ndom[lb.pos + 1 .. total], dom[lb.pos..n]);
        @memcpy(nval[0..lb.pos], vals[0..lb.pos]);
        nval[lb.pos] = val;
        @memcpy(nval[lb.pos + 1 .. total], vals[lb.pos..n]);
        return self.mk_fcn_sorted(.scratch, ndom[0..total], nval[0..total]);
    }
    var ndom: std.ArrayList(ValueId) = .empty;
    defer ndom.deinit(self.gpa);
    var nval: std.ArrayList(ValueId) = .empty;
    defer nval.deinit(self.gpa);
    try ndom.ensureTotalCapacity(self.gpa, total);
    try nval.ensureTotalCapacity(self.gpa, total);
    ndom.appendSliceAssumeCapacity(dom[0..lb.pos]);
    ndom.appendAssumeCapacity(key);
    ndom.appendSliceAssumeCapacity(dom[lb.pos..n]);
    nval.appendSliceAssumeCapacity(vals[0..lb.pos]);
    nval.appendAssumeCapacity(val);
    nval.appendSliceAssumeCapacity(vals[lb.pos..n]);
    return self.mk_fcn_sorted(.scratch, ndom.items, nval.items);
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
                if (e.tag == .fcn) {
                    @memcpy(out[0..e.n], self.kids_slice(f)[0..e.n]);
                } else {
                    var k: u32 = 0;
                    while (k < e.n) : (k += 1) out[k] = try self.fcn_dom_at(f, k);
                }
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
