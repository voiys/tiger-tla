//! Promotion of scratch values into the permanent arena and cross-pool cloning.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const ValueId = value.ValueId;
const none = value.none;
const Error = value.Error;
const Entry = value.Entry;
const has_kids = ValuePool.has_kids;
const hash_seed = ValuePool.hash_seed;
const is_derived = ValuePool.is_derived;
const is_scratch = ValuePool.is_scratch;
const is_set_tag = ValuePool.is_set_tag;
const kid_slots = ValuePool.kid_slots;
const mix_add = ValuePool.mix_add;
const mix_finish = ValuePool.mix_finish;
const slot = ValuePool.slot;
const value_kid_range = ValuePool.value_kid_range;

// ---------------------------------------------------------------- promotion

/// Copies a scratch value (and everything it refers to) into the permanent arena, sharing
/// structurally equal permanent values. Derived lazy sets are stored as their enumeration.
/// Lazy functions and filtered sets cannot be stored.
pub fn promote(self: *ValuePool, v: ValueId) Error!ValueId {
    assert(v != none);
    return promote_impl(self, v, false, true);
}

/// Promotes `v` to the permanent arena while retaining `.lazy_fcn` and `.filter_set` nodes
/// (used only for persistent evaluator environments whose `lazy_fns` are frozen; never for
/// state rows or fingerprints).
pub fn promote_keep_lazy(self: *ValuePool, v: ValueId) Error!ValueId {
    assert(v != none);
    return promote_impl(self, v, true, true);
}

/// Promotes `v` to the permanent arena while keeping lazy nodes and derived set expressions
/// (e.g., `UNION`, `SUBSET`, `fcn_set`) structural rather than enumerating them.
pub fn promote_preserve_derived(self: *ValuePool, v: ValueId) Error!ValueId {
    assert(v != none);
    return promote_impl(self, v, true, false);
}

const LazyCursor = struct {
    id: ValueId,
    next: u32,
    end: u32,
    extra1: ValueId,
    extra2: ValueId,
};

/// Returns true if `root` or any reachable child is a `.filter_set` or `.lazy_fcn`
/// whose evaluator handle `e.b >= min_handle` (or if the nesting stack overflows).
pub fn has_lazy_above(self: *const ValuePool, root: ValueId, min_handle: u32) bool {
    assert(root != none);
    assert(self.consistent());
    if (self.perm_lazy_end <= min_handle) {
        if (self.scratch_lazy_end <= min_handle) return false;
        if (!is_scratch(root)) return false;
    }
    const root_e = self.get(root);
    if ((root_e.tag == .filter_set or root_e.tag == .lazy_fcn) and
        root_e.b >= min_handle)
    {
        return true;
    }
    const first = lazy_cursor_for(self, root, root_e) orelse return false;
    return has_lazy_above_walk(self, first, min_handle);
}

fn next_lazy_child(self: *const ValuePool, top: *LazyCursor) ?ValueId {
    assert(top.id != none);
    assert(top.next <= top.end);
    if (top.next < top.end) {
        const k = top.next;
        top.next += 1;
        return self.kid(top.id, k);
    }
    if (top.extra1 != none) {
        const c = top.extra1;
        top.extra1 = none;
        return c;
    }
    if (top.extra2 != none) {
        const c = top.extra2;
        top.extra2 = none;
        return c;
    }
    return null;
}

const LazyWalkRes = union(enum) { found, absent, overflow: LazyCursor };

inline fn has_lazy_above_stk(
    self: *const ValuePool,
    comptime cap: usize,
    stk: *[cap]LazyCursor,
    init_sp: usize,
    min_handle: u32,
) LazyWalkRes {
    assert(init_sp > 0);
    assert(init_sp <= cap);
    const skip_perm = self.perm_lazy_end <= min_handle;
    var sp: usize = init_sp;
    while (sp > 0) {
        const child = next_lazy_child(self, &stk[sp - 1]) orelse {
            sp -= 1;
            continue;
        };
        if (skip_perm and !is_scratch(child)) continue;
        const ce = self.get(child);
        if ((ce.tag == .filter_set or ce.tag == .lazy_fcn) and ce.b >= min_handle) {
            return .found;
        }
        if (lazy_cursor_for(self, child, ce)) |cur| {
            if (sp >= cap) return .{ .overflow = cur };
            stk[sp] = cur;
            sp += 1;
        }
    }
    return .absent;
}

noinline fn has_lazy_above_walk(
    self: *const ValuePool,
    first: LazyCursor,
    min_handle: u32,
) bool {
    assert(first.id != none);
    assert(self.consistent());
    var stk: [8]LazyCursor = undefined;
    stk[0] = first;
    return switch (has_lazy_above_stk(self, 8, &stk, 1, min_handle)) {
        .found => true,
        .absent => false,
        .overflow => |cur| has_lazy_above_deep(self, &stk, cur, min_handle),
    };
}

noinline fn has_lazy_above_deep(
    self: *const ValuePool,
    head: []const LazyCursor,
    next_cur: LazyCursor,
    min_handle: u32,
) bool {
    assert(head.len > 0);
    assert(head.len < 256);
    assert(self.consistent());
    var stk: [256]LazyCursor = undefined;
    @memcpy(stk[0..head.len], head);
    stk[head.len] = next_cur;
    return switch (has_lazy_above_stk(self, 256, &stk, head.len + 1, min_handle)) {
        .found, .overflow => true,
        .absent => false,
    };
}

fn lazy_cursor_for(self: *const ValuePool, id: ValueId, e: Entry) ?LazyCursor {
    assert(id != none);
    assert(self.consistent());
    if (has_kids(e.tag)) {
        const r = value_kid_range(e);
        const extra1: ValueId = if (e.tag == .lazy_fcn and e.i != none)
            @intCast(e.i)
        else
            none;
        if (r[0] == r[1] and extra1 == none) return null;
        return .{
            .id = id,
            .next = r[0],
            .end = r[1],
            .extra1 = extra1,
            .extra2 = none,
        };
    }
    switch (e.tag) {
        .subset, .seq_set, .k_subset, .filter_set => {
            assert(e.a != none);
            return .{ .id = id, .next = 0, .end = 0, .extra1 = e.a, .extra2 = none };
        },
        .fcn_set, .cup, .cap, .diff => {
            assert(e.a != none);
            assert(e.b != none);
            return .{ .id = id, .next = 0, .end = 0, .extra1 = e.a, .extra2 = e.b };
        },
        else => return null,
    }
}

const ProMode = enum { promote_self, promote_from, clone };

/// Drives the explicit worklist that copies the scratch graph under `v` out of `src_pool`
/// (`self` for in-place promotion), recording every result in `pro_map`.
inline fn pro_worklist(
    self: *ValuePool,
    comptime mode: ProMode,
    src_pool: anytype,
    v: ValueId,
    allow_lazy: bool,
    enum_derived: bool,
) Error!void {
    assert(v != none);
    assert(is_scratch(v));
    assert(mode == .promote_self or !allow_lazy);
    const base = self.pro_stack.items.len;
    defer truncate_list(&self.pro_stack, base);
    try self.pro_stack.append(self.gpa, v);
    while (self.pro_stack.items.len > base) {
        const x = self.pro_stack.items[self.pro_stack.items.len - 1];
        if (!is_scratch(x) or self.pro_map.contains(x)) {
            _ = self.pro_stack.pop();
            continue;
        }
        const src = if (mode == .clone)
            clone_src(src_pool, x)
        else
            try promote_source(src_pool, x, allow_lazy, enum_derived);
        if (mode == .clone and !is_scratch(src)) {
            try self.pro_map.put(self.gpa, x, src);
            _ = self.pro_stack.pop();
            continue;
        }
        if (try push_scratch_kids(self, src_pool, src, mode == .promote_self)) continue;
        const id = switch (mode) {
            .promote_self => try promote_build(self, x, src),
            .promote_from => try promote_from_build(self, src_pool, x, src),
            .clone => try clone_build_node(self, src_pool, x, src),
        };
        assert(mode != .promote_self or !is_scratch(id));
        try self.pro_map.put(self.gpa, x, id);
        _ = self.pro_stack.pop();
    }
}

fn promote_impl(
    self: *ValuePool,
    v: ValueId,
    allow_lazy: bool,
    enum_derived: bool,
) Error!ValueId {
    assert(v != none);
    if (!is_scratch(v)) return v;
    self.pro_map.clear();
    try pro_worklist(self, .promote_self, self, v, allow_lazy, enum_derived);
    return promoted(self, v);
}

fn promoted(self: *const ValuePool, x: ValueId) ValueId {
    assert(x != none);
    if (!is_scratch(x)) return x;
    const p = self.pro_map.get(x) orelse unreachable;
    assert(!is_scratch(p));
    return p;
}

fn promote_source(
    self: *ValuePool,
    x: ValueId,
    allow_lazy: bool,
    enum_derived: bool,
) Error!ValueId {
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
    if (enum_derived and is_derived(e.tag) and e.fin) return self.elems(x);
    return x;
}

/// Pushes onto `pro_stack` every scratch child of `src` (a node of `src_pool`) not yet mapped.
/// `lazy_i` also follows a `lazy_fcn`'s domain id stored in `e.i` (only same-pool promotion
/// can reach lazy functions). Returns whether anything was pushed.
fn push_scratch_kids(
    self: *ValuePool,
    src_pool: *const ValuePool,
    src: ValueId,
    comptime lazy_i: bool,
) Error!bool {
    assert(src != none);
    assert(self.consistent());
    const e = src_pool.get(src);
    var pushed = false;
    if (has_kids(e.tag)) {
        const r = value_kid_range(e);
        for (src_pool.kids_slice(src)[r[0]..r[1]]) |c| {
            pushed = (try push_pending(self, c)) or pushed;
        }
        if (lazy_i and e.tag == .lazy_fcn and e.i != none) {
            pushed = (try push_pending(self, @intCast(e.i))) or pushed;
        }
        return pushed;
    }
    switch (e.tag) {
        .subset, .seq_set, .k_subset, .filter_set => pushed = try push_pending(self, e.a),
        .fcn_set, .cup, .cap, .diff => {
            pushed = try push_pending(self, e.a);
            pushed = (try push_pending(self, e.b)) or pushed;
        },
        else => {},
    }
    return pushed;
}

inline fn push_pending(self: *ValuePool, c: ValueId) Error!bool {
    assert(self.consistent());
    if (!is_scratch(c) or self.pro_map.contains(c)) return false;
    try self.pro_stack.append(self.gpa, c);
    return true;
}

inline fn promote_copy_kids_and_refs(
    self: *ValuePool,
    src_pool: *const ValuePool,
    src: ValueId,
    e: *Entry,
    kbase: usize,
    comptime remap_lazy_extra: bool,
) Error![]const u32 {
    assert(src != none);
    assert(kbase == self.kid_buf.items.len);
    if (has_kids(e.tag)) {
        const sk = src_pool.kids_slice(src);
        try self.kid_buf.appendSlice(self.gpa, sk);
        const dst_kids = self.kid_buf.items[kbase..];
        const r = value_kid_range(e.*);
        for (dst_kids[r[0]..r[1]]) |*c| c.* = promoted(self, c.*);
        if (remap_lazy_extra and e.tag == .lazy_fcn and e.i != none) {
            e.i = @intCast(promoted(self, @intCast(e.i)));
        }
    } else switch (e.tag) {
        .subset, .seq_set, .k_subset, .filter_set => e.a = promoted(self, e.a),
        .fcn_set, .cup, .cap, .diff => {
            e.a = promoted(self, e.a);
            e.b = promoted(self, e.b);
        },
        else => {},
    }
    return self.kid_buf.items[kbase..];
}

fn promote_build(self: *ValuePool, x: ValueId, src: ValueId) Error!ValueId {
    assert(x != none);
    assert(src != none);
    if (!is_scratch(src)) return src;
    var e = self.get(src);
    if (self.shared_perm == null) {
        if (e.tag == .str_v) return self.mk_str(e.a);
        if (e.tag == .model_v) return self.mk_model(e.a);
    }
    const kbase = self.kid_buf.items.len;
    defer truncate_list(&self.kid_buf, kbase);
    const kids = try promote_copy_kids_and_refs(self, self, src, &e, kbase, true);
    if (e.tag == .tuple or e.tag == .record or e.tag == .fcn or e.tag == .set_enum) {
        const r = value_kid_range(e);
        e.i = @intFromBool(self.any_has_lazy(kids[r[0]..r[1]]));
    }
    promoted_flags(self, &e, kids);
    return intern_promoted(self, self, x, src, e, kids);
}

/// Hash-conses the promoted entry `e` into the permanent arena, carrying over the cached
/// fingerprint of `src` (or `x`) from `src_pool`.
fn intern_promoted(
    self: *ValuePool,
    src_pool: *const ValuePool,
    x: ValueId,
    src: ValueId,
    e: Entry,
    kids: []const u32,
) Error!ValueId {
    assert(x != none);
    assert(src != none);
    assert(self.consistent());
    const h = self.struct_hash(e, kids);
    if (self.intern_find(h, e, kids)) |found| return found;
    const src_fp = src_pool.fp_cached(src);
    const fp = if (!src_fp.is_zero()) src_fp else src_pool.fp_cached(x);
    const id = try self.alloc(.perm, e, kids);
    if ((e.tag == .filter_set or e.tag == .lazy_fcn) and e.b + 1 > self.perm_lazy_end) {
        self.perm_lazy_end = e.b + 1;
    }
    if (!fp.is_zero()) {
        self.arenas[0].fps.items[slot(id)] = fp;
    } else if (e.deep) {
        _ = try self.try_fp_direct(id);
    }
    try intern_insert(self, h, id);
    return id;
}

/// Promotes a value residing in a worker `src_pool` (sharing `&self.arenas[0]`) into `self`'s
/// permanent arena, reusing `self.pro_map` (caller clears `pro_map` when switching workers).
pub fn promote_from(self: *ValuePool, src_pool: *ValuePool, v: ValueId) Error!ValueId {
    assert(self.shared_perm == null);
    assert(src_pool.shared_perm == &self.arenas[0]);
    if (!is_scratch(v)) return v;
    if (self.pro_map.get(v)) |p| return p;
    try pro_worklist(self, .promote_from, src_pool, v, false, true);
    return promoted(self, v);
}

fn promote_from_build(
    self: *ValuePool,
    src_pool: *const ValuePool,
    x: ValueId,
    src: ValueId,
) Error!ValueId {
    assert(x != none);
    assert(src != none);
    assert(self.shared_perm == null);
    if (!is_scratch(src)) return src;
    var e = src_pool.get(src);
    const kbase = self.kid_buf.items.len;
    defer truncate_list(&self.kid_buf, kbase);
    const kids = try promote_copy_kids_and_refs(self, src_pool, src, &e, kbase, false);
    promoted_flags(self, &e, kids);
    return intern_promoted(self, src_pool, x, src, e, kids);
}

/// Copies a value from `src_pool` (sharing the same permanent arena) into `self`'s scratch
/// arena. Permanent values are returned unchanged; caller ensures no lazy nodes (`min=0`).
fn try_clone_flat(self: *ValuePool, src_pool: *const ValuePool, v: ValueId) Error!?ValueId {
    assert(is_scratch(v));
    assert(self.consistent());
    const e = src_pool.get(v);
    if (e.tag != .record and e.tag != .fcn and e.tag != .tuple) return null;
    const kids = src_pool.kids_slice(v);
    if (kids.len > 16) return null;
    const r = value_kid_range(e);
    for (kids[r[0]..r[1]]) |k| if (is_scratch(k)) return null;
    var buf: [16]ValueId = undefined;
    @memcpy(buf[0..kids.len], kids);
    return try self.alloc(.scratch, e, buf[0..kids.len]);
}

pub fn clone_to_scratch_from(
    self: *ValuePool,
    src_pool: *const ValuePool,
    v: ValueId,
) Error!ValueId {
    assert(v != none);
    assert(self.consistent());
    assert(src_pool.consistent());
    assert((self.shared_perm orelse &self.arenas[0]) ==
        (src_pool.shared_perm orelse &src_pool.arenas[0]));
    if (!is_scratch(v)) return v;
    if (try try_clone_flat(self, src_pool, v)) |flat| return flat;
    self.pro_map.clear();
    try pro_worklist(self, .clone, src_pool, v, false, true);
    return cloned_id(self, v);
}

fn cloned_id(self: *const ValuePool, x: ValueId) ValueId {
    assert(x != none);
    if (!is_scratch(x)) return x;
    const p = self.pro_map.get(x) orelse unreachable;
    assert(p != none);
    return p;
}

fn clone_src(src_pool: *const ValuePool, x: ValueId) ValueId {
    assert(x != none);
    assert(src_pool.consistent());
    const e = src_pool.get(x);
    if ((is_set_tag(e.tag) and e.tag != .set_enum and e.tag != .interval) or
        (e.tag == .set_enum and e.b != 0))
    {
        const c = src_pool.enum_slot(x);
        if (c != none) return c;
    }
    return x;
}

fn clone_build_node(
    self: *ValuePool,
    src_pool: *const ValuePool,
    x: ValueId,
    src: ValueId,
) Error!ValueId {
    assert(x != none);
    assert(src != none);
    assert(is_scratch(src));
    var e = src_pool.get(src);
    assert(e.tag != .filter_set);
    assert(e.tag != .lazy_fcn);
    const kbase = self.kid_buf.items.len;
    defer truncate_list(&self.kid_buf, kbase);
    if (has_kids(e.tag)) {
        const src_kids = src_pool.kids_slice(src);
        try self.kid_buf.appendSlice(self.gpa, src_kids);
        const dst_kids = self.kid_buf.items[kbase..];
        const r = value_kid_range(e);
        for (dst_kids[r[0]..r[1]]) |*c| c.* = cloned_id(self, c.*);
    } else switch (e.tag) {
        .subset, .seq_set, .k_subset => e.a = cloned_id(self, e.a),
        .fcn_set, .cup, .cap, .diff => {
            e.a = cloned_id(self, e.a);
            e.b = cloned_id(self, e.b);
        },
        else => {},
    }
    const dst_kids = self.kid_buf.items[kbase..];
    promoted_flags(self, &e, dst_kids);
    const id = try self.alloc(.scratch, e, dst_kids);
    const src_fp = src_pool.fp_cached(src);
    const fp = if (!src_fp.is_zero()) src_fp else src_pool.fp_cached(x);
    if (!fp.is_zero()) self.arenas[1].fps.items[self.local_slot(id)] = fp;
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

pub fn struct_hash(self: *const ValuePool, e: Entry, kids: []const u32) u64 {
    assert(self.consistent());
    assert(self.buckets.items.len > 0);
    var h = mix_add(hash_seed, @backingInt(e.tag));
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

pub fn intern_find(self: *const ValuePool, h: u64, e: Entry, kids: []const u32) ?ValueId {
    assert(std.math.isPowerOfTwo(self.buckets.items.len));
    assert(kids.len <= std.math.maxInt(u32));
    const mask: u64 = self.buckets.items.len - 1;
    var i: u64 = h & mask;
    var probes: u64 = 0;
    while (probes <= mask) : (probes += 1) {
        const c = self.buckets.items[@intCast(i)];
        if (c == none) return null;
        if (same_struct(self, c, e, kids)) return c;
        i = (i + 1) & mask;
    }
    return null;
}

fn intern_insert(self: *ValuePool, h: u64, id: ValueId) Error!void {
    assert(id != none);
    assert(!is_scratch(id));
    if ((self.bucket_used + 1) * 2 >= self.buckets.items.len) try intern_grow(self);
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
