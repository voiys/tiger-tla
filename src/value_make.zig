//! Pool accessors, arena allocation, scalar and tuple constructors.
const std = @import("std");
const assert = std.debug.assert;
const intern = @import("intern.zig");
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const StrId = value.StrId;
const ValueId = value.ValueId;
const none = value.none;
const scratch_bit = value.scratch_bit;
const arena_entries_max = value.arena_entries_max;
const tlc_int_min = value.tlc_int_min;
const tlc_int_max = value.tlc_int_max;
const small_int_min = value.small_int_min;
const small_int_max = value.small_int_max;
const small_int_count = value.small_int_count;
const false_id = value.false_id;
const true_id = value.true_id;
const small_int_base = value.small_int_base;
const small_int_end = value.small_int_end;
const Error = value.Error;
const Tag = value.Tag;
const Entry = value.Entry;
const Where = value.Where;
const Arena = value.Arena;

// ---------------------------------------------------------------- raw access

pub inline fn is_scratch(id: ValueId) bool {
    comptime assert(scratch_bit == 1 << 31);
    assert(id != none);
    return id & scratch_bit != 0;
}

pub inline fn is_readonly_id(self: *const ValuePool, id: ValueId) bool {
    assert(id != none);
    if (self.shared_perm == null) return false;
    if (id & scratch_bit == 0) return true;
    assert(self.shared_curr != null or self.curr_entries == 0);
    return (id & ~scratch_bit) < self.curr_entries;
}

pub const ArenaRef = struct {
    ar: *const Arena,
    idx: u32,
};

pub inline fn read_arena(self: *const ValuePool, id: ValueId) ArenaRef {
    assert(id != none);
    if (id & scratch_bit == 0) {
        const ar = self.shared_perm orelse &self.arenas[0];
        assert(id < ar.entries.items.len);
        return .{ .ar = ar, .idx = id };
    }
    const s = id & ~scratch_bit;
    if (s < self.curr_entries) {
        const sc = self.shared_curr.?;
        assert(s < sc.entries.items.len);
        return .{ .ar = sc, .idx = s };
    }
    const idx = s - self.curr_entries;
    assert(idx < self.arenas[1].entries.items.len);
    return .{ .ar = &self.arenas[1], .idx = idx };
}

pub inline fn local_slot(self: *const ValuePool, id: ValueId) u32 {
    assert(id != none);
    assert(!self.is_readonly_id(id));
    if (id & scratch_bit == 0) return id;
    const s = id & ~scratch_bit;
    assert(s >= self.curr_entries);
    return s - self.curr_entries;
}

pub fn arena_of(self: *ValuePool, id: ValueId) *Arena {
    assert(id != none);
    assert(!self.is_readonly_id(id));
    const k: u32 = id >> 31;
    assert(self.local_slot(id) < self.arenas[k].entries.items.len);
    return &self.arenas[k];
}

pub inline fn slot(id: ValueId) u32 {
    comptime assert(scratch_bit != 0);
    assert(id != none);
    return id & ~scratch_bit;
}

pub inline fn get(self: *const ValuePool, id: ValueId) Entry {
    comptime assert(@sizeOf(Entry) <= 24);
    const r = self.read_arena(id);
    return r.ar.entries.items[r.idx];
}

pub fn entry_ptr(self: *ValuePool, id: ValueId) *Entry {
    assert(id != none);
    const ar = self.arena_of(id);
    const s = self.local_slot(id);
    assert(s < ar.entries.items.len);
    return &ar.entries.items[s];
}

pub inline fn enum_slot(self: *const ValuePool, id: ValueId) ValueId {
    const r = self.read_arena(id);
    assert(r.idx < r.ar.enums.items.len);
    const c = r.ar.enums.items[r.idx];
    if (c != none or self.shared_perm == null or !self.is_readonly_id(id)) return c;
    return self.worker_enums.get(id) orelse none;
}

pub inline fn tag(self: *const ValuePool, id: ValueId) Tag {
    comptime assert(@sizeOf(Tag) == 1);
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

pub inline fn kid_slots(e: Entry) u32 {
    assert(e.n <= std.math.maxInt(u32) / 2);
    return switch (e.tag) {
        .record, .fcn, .rec_set, .lazy_fcn => e.n * 2,
        else => e.n,
    };
}

/// The range of kid slots that hold value ids (records keep names in the first half).
pub inline fn value_kid_range(e: Entry) [2]u32 {
    assert(has_kids(e.tag));
    const r: [2]u32 = switch (e.tag) {
        .record, .rec_set => .{ e.n, e.n * 2 },
        .fcn, .lazy_fcn => .{ 0, e.n * 2 },
        else => .{ 0, e.n },
    };
    assert(r[0] <= r[1]);
    assert(r[1] == kid_slots(e));
    return r;
}

fn aliases_arena(ar: *const Arena, p: usize) bool {
    assert(ar.entries.items.len == ar.fps.items.len);
    assert(ar.entries.items.len == ar.enums.items.len);
    const lo = @intFromPtr(ar.ids.items.ptr);
    const hi = lo + ar.ids.items.len * @sizeOf(u32);
    return p >= lo and p < hi;
}

pub fn aliases_pool(self: *const ValuePool, items: []const u32) bool {
    assert(items.len <= std.math.maxInt(u32));
    assert(self.consistent());
    if (items.len == 0) return false;
    const p = @intFromPtr(items.ptr);
    for (&self.arenas) |*ar| if (aliases_arena(ar, p)) return true;
    if (self.shared_perm) |sp| if (aliases_arena(sp, p)) return true;
    if (self.shared_curr) |sc| if (aliases_arena(sc, p)) return true;
    return false;
}

fn entries_cap(self: *const ValuePool, where: Where) u32 {
    assert(self.scratch_entries_max <= arena_entries_max);
    assert(self.scratch_entries_max > 0);
    return if (where == .scratch) self.scratch_entries_max else arena_entries_max;
}

/// Entries already in arena `where` (scratch counts the frozen level too); fails when full.
pub inline fn entries_used(self: *ValuePool, where: Where) Error!usize {
    assert(self.shared_perm == null or where == .scratch);
    const base: usize = if (where == .scratch) self.curr_entries else 0;
    const used = base + self.arenas[@backingInt(where)].entries.items.len;
    if (used >= entries_cap(self, where)) {
        return self.fail("The value arena is full ({d} values).", .{used});
    }
    return used;
}

pub inline fn ids_cap_check(self: *ValuePool, where: Where, kids_len: usize) Error!void {
    assert(self.shared_perm == null or where == .scratch);
    const ar = &self.arenas[@backingInt(where)];
    const cap: usize = if (where == .scratch)
        self.scratch_ids_max
    else
        std.math.maxInt(u32) - 1;
    if (kids_len >= cap or ar.ids.items.len >= cap - kids_len) {
        return self.fail("The value arena child buffer is full ({d} slots).", .{ar.ids.items.len});
    }
}

pub fn alloc(self: *ValuePool, where: Where, e: Entry, kids: []const u32) Error!ValueId {
    assert(self.shared_perm == null or where == .scratch);
    const ar = &self.arenas[@backingInt(where)];
    if (kids.len > 0 and ar.ids.items.len + kids.len > ar.ids.capacity) {
        assert(!self.aliases_pool(kids));
    }
    assert(ar.entries.items.len == ar.fps.items.len);
    const total_entries = try self.entries_used(where);
    if (kids.len > 0) try ids_cap_check(self, where, kids.len);
    var entry = e;
    // reserve everything first: the parallel arrays never disagree, even on OutOfMemory
    try ar.reserve_one(self.gpa, kids.len);
    if (has_kids(e.tag)) {
        assert(kids.len == kid_slots(e));
        assert(ar.ids.items.len + kids.len < std.math.maxInt(u32));
        const off = ar.ids.items.len;
        entry.a = @intCast(off);
        if (kids.len <= 8) {
            const dst = ar.ids.items.ptr + off;
            for (kids, 0..) |v, k| dst[k] = v;
            ar.ids.items.len = off + kids.len;
        } else {
            ar.ids.appendSliceAssumeCapacity(kids);
        }
    } else {
        assert(kids.len == 0);
    }
    const s: u32 = @intCast(total_entries);
    ar.push_entry(entry);
    const id: ValueId = if (where == .scratch) s | scratch_bit else s;
    if (where == .perm) self.assert_perm_kids(id);
    return id;
}

pub fn assert_perm_kids(self: *const ValuePool, id: ValueId) void {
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

// ---------------------------------------------------------------- scalars

pub inline fn is_bool(id: ValueId) bool {
    assert(id != none);
    comptime assert(false_id == 0);
    comptime assert(true_id == 1);
    return id <= true_id;
}

pub inline fn is_small_int(id: ValueId) bool {
    assert(id != none);
    comptime assert(small_int_base < small_int_end);
    return id >= small_int_base and id < small_int_end;
}

pub inline fn small_int_of(id: ValueId) i64 {
    assert(id >= small_int_base);
    assert(id < small_int_end);
    comptime assert(small_int_min < 0);
    return small_int_min + @as(i64, id - small_int_base);
}

pub inline fn mk_small_int(v: i64) ValueId {
    assert(v >= small_int_min);
    assert(v <= small_int_max);
    comptime assert(small_int_base < small_int_end);
    return small_int_base + @as(u32, @intCast(v - small_int_min));
}

pub inline fn mk_bool(self: *const ValuePool, b: bool) ValueId {
    assert(self.bool_ids[0] == false_id);
    assert(self.bool_ids[1] == true_id);
    return @intFromBool(b);
}

pub inline fn mk_int(self: *ValuePool, v: i64) Error!ValueId {
    comptime assert(small_int_max - small_int_min + 1 == small_int_count);
    if (v >= small_int_min and v <= small_int_max) return mk_small_int(v);
    return mk_int_slow(self, .scratch, v);
}

pub inline fn mk_int_in(self: *ValuePool, where: Where, v: i64) Error!ValueId {
    comptime assert(small_int_max - small_int_min + 1 == small_int_count);
    if (v >= small_int_min and v <= small_int_max) return mk_small_int(v);
    return mk_int_slow(self, where, v);
}

noinline fn mk_int_slow(self: *ValuePool, where: Where, v: i64) Error!ValueId {
    assert(v < small_int_min or v > small_int_max);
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

pub inline fn mk_str(self: *ValuePool, s: StrId) Error!ValueId {
    assert(s != intern.invalid_id);
    if (s < self.str_vals.items.len) {
        const cached = self.str_vals.items[s];
        if (cached != none) return cached;
    }
    return mk_named(self, &self.str_vals, .str_v, s);
}

pub inline fn mk_model(self: *ValuePool, s: StrId) Error!ValueId {
    assert(s != intern.invalid_id);
    if (s < self.model_vals.items.len) {
        const cached = self.model_vals.items[s];
        if (cached != none) return cached;
    }
    return mk_named(self, &self.model_vals, .model_v, s);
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
        const id = try self.alloc(.perm, e, &.{});
        cache.items[s] = id;
        self.arenas[0].fps.items[id] = try self.fp_compute(id);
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

pub inline fn int_of(self: *const ValuePool, id: ValueId) i64 {
    assert(id != none);
    if (id >= small_int_base and id < small_int_end) return small_int_of(id);
    const e = self.get(id);
    assert(e.tag == .int_v);
    return e.i;
}

pub inline fn bool_of(self: *const ValuePool, id: ValueId) bool {
    assert(id <= true_id);
    assert(self.bool_ids[1] == true_id);
    return id == true_id;
}

pub inline fn str_of(self: *const ValuePool, id: ValueId) StrId {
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
    assert(id != none);
    return self.task_done(.deep, id);
}

pub inline fn all_deep(self: *const ValuePool, items: []const u32) bool {
    assert(items.len <= std.math.maxInt(u32));
    assert(self.empty_set != none);
    for (items) |x| {
        if (x < small_int_end) continue;
        if (self.get(x).deep) continue;
        if (!self.is_readonly_id(x)) return false;
        const fl = self.worker_flags.get(x) orelse 0;
        if ((fl & 1) == 0) return false;
    }
    return true;
}

pub const DeepLazyFlags = struct { deep: bool, has_lazy: bool };

/// Single-pass fused `all_deep` + `any_has_lazy` scan; short-circuits small-int/bool/const IDs.
pub inline fn scan_deep_lazy(self: *const ValuePool, items: []const u32) DeepLazyFlags {
    assert(items.len <= std.math.maxInt(u32));
    assert(self.empty_set != none);
    if (self.perm_lazy_end == 0 and self.scratch_lazy_end == 0) {
        return .{ .deep = self.all_deep(items), .has_lazy = false };
    }
    var deep = true;
    var lazy = false;
    for (items) |x| {
        if (x < small_int_end) continue;
        const e = self.get(x);
        if (deep and !e.deep) {
            if (!self.is_readonly_id(x) or ((self.worker_flags.get(x) orelse 0) & 1) == 0) {
                deep = false;
            }
        }
        if (!lazy) {
            lazy = e.tag == .lazy_fcn or
                (e.tag == .filter_set and self.is_enumerable_filter_set(x)) or
                ((e.tag == .tuple or e.tag == .record or e.tag == .fcn or
                    e.tag == .set_enum) and e.i != 0);
        }
        if (!deep and lazy) break;
    }
    return .{ .deep = deep, .has_lazy = lazy };
}

pub fn mk_tuple(self: *ValuePool, items: []const ValueId) Error!ValueId {
    assert(items.len <= std.math.maxInt(u32));
    return self.mk_tuple_in(.scratch, items);
}

/// Appends `x` to tuple `s` directly into the scratch arena with zero intermediate copies.
pub fn mk_tuple_append(self: *ValuePool, s: ValueId, x: ValueId) Error!ValueId {
    const es = self.get(s);
    assert(es.tag == .tuple);
    assert(x != none);
    const n = es.n;
    const total = @as(usize, n) + 1;
    const ar = &self.arenas[1];
    const total_entries = try self.entries_used(.scratch);
    try ids_cap_check(self, .scratch, total);
    try ar.reserve_one(self.gpa, total);
    assert(ar.ids.items.len + total < std.math.maxInt(u32));
    const dst_start: u32 = @intCast(ar.ids.items.len);
    const dst = ar.ids.allocatedSlice()[dst_start..][0..total];
    if (n > 0) @memcpy(dst[0..n], self.kids_slice(s));
    dst[n] = x;
    ar.ids.items.len = dst_start + total;
    const deep = if (es.deep and self.get(x).deep) true else self.all_deep(dst);
    const slot_idx: u32 = @intCast(total_entries);
    const hl: i64 = @intFromBool(es.i != 0 or self.has_lazy_one(x));
    ar.push_entry(.{
        .tag = .tuple,
        .n = @intCast(total),
        .a = dst_start,
        .i = hl,
        .deep = deep,
        .prep = true,
    });
    return slot_idx | scratch_bit;
}

/// Returns `Tail(s)` for non-empty tuple `s` directly into scratch with zero temp copies.
pub fn mk_tuple_tail(self: *ValuePool, s: ValueId) Error!ValueId {
    const es = self.get(s);
    assert(es.tag == .tuple);
    assert(es.n > 0);
    return self.mk_sub_tuple(s, 1, es.n);
}

const ScratchTupleBuf = struct {
    total_entries: usize,
    dst_start: u32,
    dst: []u32,
};

fn reserve_scratch_tuple(self: *ValuePool, rem: usize) Error!ScratchTupleBuf {
    assert(rem > 0);
    assert(rem <= std.math.maxInt(u32));
    const ar = &self.arenas[1];
    const total_entries = try self.entries_used(.scratch);
    try ids_cap_check(self, .scratch, rem);
    try ar.reserve_one(self.gpa, rem);
    assert(ar.ids.items.len + rem < std.math.maxInt(u32));
    const dst_start: u32 = @intCast(ar.ids.items.len);
    const dst = ar.ids.allocatedSlice()[dst_start..][0..rem];
    return .{ .total_entries = total_entries, .dst_start = dst_start, .dst = dst };
}

fn finish_scratch_tuple(self: *ValuePool, es: Entry, buf: ScratchTupleBuf) ValueId {
    assert(buf.dst.len > 0);
    assert(es.tag == .tuple);
    const ar = &self.arenas[1];
    ar.ids.items.len = buf.dst_start + buf.dst.len;
    const deep = if (es.deep) true else self.all_deep(buf.dst);
    const slot_idx: u32 = @intCast(buf.total_entries);
    const hl: i64 = @intFromBool(es.i != 0 and self.any_has_lazy(buf.dst));
    ar.push_entry(.{
        .tag = .tuple,
        .n = @intCast(buf.dst.len),
        .a = buf.dst_start,
        .i = hl,
        .deep = deep,
        .prep = true,
    });
    return slot_idx | scratch_bit;
}

pub fn mk_sub_tuple(self: *ValuePool, s: ValueId, lo: usize, hi: usize) Error!ValueId {
    const es = self.get(s);
    assert(es.tag == .tuple);
    assert(lo <= hi);
    assert(hi <= es.n);
    if (lo == hi) return self.empty_tuple;
    if (lo == 0 and hi == es.n) return s;
    const buf = try reserve_scratch_tuple(self, hi - lo);
    @memcpy(buf.dst, self.kids_slice(s)[lo..hi]);
    return finish_scratch_tuple(self, es, buf);
}

/// Returns `RemoveAt(s, at + 1)` for a tuple directly into scratch with zero temp copies.
pub fn mk_tuple_remove_at(self: *ValuePool, s: ValueId, at: usize) Error!ValueId {
    const es = self.get(s);
    assert(es.tag == .tuple);
    assert(at < es.n);
    const n: usize = es.n;
    if (n == 1) return self.empty_tuple;
    if (at == 0) return self.mk_sub_tuple(s, 1, n);
    if (at + 1 == n) return self.mk_sub_tuple(s, 0, n - 1);
    const rem: usize = n - 1;
    const buf = try reserve_scratch_tuple(self, rem);
    const src = self.kids_slice(s);
    @memcpy(buf.dst[0..at], src[0..at]);
    @memcpy(buf.dst[at..rem], src[at + 1 .. n]);
    return finish_scratch_tuple(self, es, buf);
}

pub fn mk_tuple_in(self: *ValuePool, where: Where, items: []const ValueId) Error!ValueId {
    assert(items.len <= std.math.maxInt(u32));
    return self.mk_tuple_flags(where, items, 0);
}

/// Fast direct scratch allocation for a 2-tuple `<<a, b>>`.
pub fn mk_tuple2_scratch(self: *ValuePool, a: ValueId, b: ValueId) Error!ValueId {
    assert(a != none);
    assert(b != none);
    const ar = &self.arenas[1];
    assert(ar.entries.items.len == ar.fps.items.len);
    const total = try self.entries_used(.scratch);
    try ids_cap_check(self, .scratch, 2);
    try ar.reserve_one(self.gpa, 2);
    assert(ar.ids.items.len + 2 < std.math.maxInt(u32));
    const off: u32 = @intCast(ar.ids.items.len);
    ar.ids.appendAssumeCapacity(a);
    ar.ids.appendAssumeCapacity(b);
    const da = a < small_int_end or self.get(a).deep;
    const db = b < small_int_end or self.get(b).deep;
    const deep = da and db;
    const s: u32 = @intCast(total);
    const hl: i64 = @intFromBool(self.has_lazy_one(a) or self.has_lazy_one(b));
    ar.push_entry(.{
        .tag = .tuple,
        .n = 2,
        .a = off,
        .i = hl,
        .deep = deep,
        .prep = true,
    });
    return s | scratch_bit;
}

pub fn mk_tuple_flags(
    self: *ValuePool,
    where: Where,
    items: []const ValueId,
    from_fcn: u32,
) Error!ValueId {
    assert(items.len <= std.math.maxInt(u32));
    assert(from_fcn <= 1);
    if (items.len == 0) return self.empty_tuple;
    const fl = scan_deep_lazy(self, items);
    const e: Entry = .{
        .tag = .tuple,
        .n = @intCast(items.len),
        .b = from_fcn,
        .i = @intFromBool(fl.has_lazy),
        .deep = fl.deep,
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
