//! Shared iterative JSON-to-TLA+ value matcher core and row-key lookup helpers used by
//! `conform.zig` and `trace.zig`.
//!
//! Matching runs bottom-up on an explicit stack with a memo table; set matching uses iterative
//! BFS augmenting paths. No function in this file recurses.
const std = @import("std");
const assert = std.debug.assert;
const json_doc = @import("json_doc.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const JsonDoc = json_doc.JsonDoc;
const none_u32: u32 = std.math.maxInt(u32);

pub const Error = error{OutOfMemory};

/// Key of a JSON object meaning "the record or function may have further keys".
pub const rest_key = "...";

/// Shared state for iterative JSON-to-Value matching. Callers supply an object-matching
/// context with `fn step_obj(ctx, core: *Core, j: u32, v: ValueId) value.Error!?bool`.
pub const Core = struct {
    gpa: Allocator,
    doc: *const JsonDoc,
    pool: *ValuePool,
    memo: std.AutoHashMapUnmanaged(u64, bool) = .empty,
    stack: std.ArrayList(u64) = .empty,
    adj: std.ArrayList(bool) = .empty,
    match_r: std.ArrayList(u32) = .empty,
    visited: std.ArrayList(bool) = .empty,
    bfs_q: std.ArrayList(u32) = .empty,
    parent_l: std.ArrayList(u32) = .empty,
    parent_r: std.ArrayList(u32) = .empty,
    missing: bool = false,
    inline_scalars: bool = false,

    pub fn init(gpa: Allocator, doc: *const JsonDoc, pool: *ValuePool) Core {
        assert(pool.consistent());
        assert(doc.nodes.items.len < none_u32);
        return .{ .gpa = gpa, .doc = doc, .pool = pool };
    }

    pub fn deinit(self: *Core) void {
        assert(self.stack.items.len == 0);
        assert(self.pool.consistent());
        mem_util.deinit_fields(self, self.gpa);
    }

    pub fn pair(j: u32, v: ValueId) u64 {
        assert(j != none_u32);
        assert(v != value.none);
        return (@as(u64, j) << 32) | v;
    }

    /// Zero-allocation fast path for primitive JSON nodes (`bool`, `int`, `str`, `null`, `num`).
    /// Returns `null` for compound containers (`arr`, `obj`) that need structural matching.
    pub inline fn matches_scalar(
        doc: *const JsonDoc,
        pool: *const ValuePool,
        j: u32,
        v: ValueId,
    ) ?bool {
        assert(j < doc.nodes.items.len);
        assert(v != value.none);
        const jn = doc.node(j);
        const t = pool.tag(v);
        assert(t != .undef);
        return switch (jn.kind) {
            .bool => t == .bool_v and pool.bool_of(v) == (jn.int != 0),
            .int => t == .int_v and pool.int_of(v) == jn.int,
            .str => (t == .str_v or t == .model_v) and
                std.mem.eql(u8, pool.text_of(v), doc.str(j)),
            .null, .num => false,
            .arr, .obj => null,
        };
    }

    /// Decides whether JSON node `j` denotes value `v`. The memo is cleared per call because
    /// value ids may live in scratch storage between calls.
    pub fn matches(
        self: *Core,
        j: u32,
        v: ValueId,
        obj_ctx: anytype,
    ) value.Error!bool {
        assert(self.stack.items.len == 0);
        assert(j < self.doc.nodes.items.len);
        if (matches_scalar(self.doc, self.pool, j, v)) |b| return b;
        if (self.memo.count() > 0) self.memo.clearRetainingCapacity();
        try self.stack.append(self.gpa, pair(j, v));
        return self.run_match_loop(j, v, obj_ctx);
    }

    /// Fast matching entry point for callers whose `obj_ctx` never reads `core.memo` for
    /// primitive children (`trace_matcher.Matcher`, `FastConformObj`). Avoids touching `memo`
    /// completely for both primitives and flat containers of primitives.
    pub fn matches_inline(
        self: *Core,
        j: u32,
        v: ValueId,
        obj_ctx: anytype,
    ) value.Error!bool {
        assert(self.stack.items.len == 0);
        assert(j < self.doc.nodes.items.len);
        if (matches_scalar(self.doc, self.pool, j, v)) |b| return b;
        const prev_inline = self.inline_scalars;
        self.inline_scalars = true;
        defer self.inline_scalars = prev_inline;
        try self.stack.append(self.gpa, pair(j, v));
        self.missing = false;
        const fast = self.step(j, v, obj_ctx) catch |err| {
            self.stack.clearRetainingCapacity();
            return err;
        };
        if (fast) |b| {
            self.stack.clearRetainingCapacity();
            return b;
        }
        assert(self.stack.items.len > 1);
        defer if (self.memo.count() > 0) self.memo.clearRetainingCapacity();
        return self.run_match_loop(j, v, obj_ctx);
    }

    fn run_match_loop(
        self: *Core,
        j: u32,
        v: ValueId,
        obj_ctx: anytype,
    ) value.Error!bool {
        assert(self.stack.items.len >= 1);
        assert(j < self.doc.nodes.items.len);
        var guard: u64 = 0;
        while (self.stack.items.len > 0) : (guard += 1) {
            assert(guard < 1 << 40);
            const len = self.stack.items.len;
            const top = self.stack.items[len - 1];
            if (self.memo.contains(top)) {
                _ = self.stack.pop();
                continue;
            }
            self.missing = false;
            const got = self.step(@intCast(top >> 32), @truncate(top), obj_ctx) catch |err| {
                self.stack.clearRetainingCapacity();
                return err;
            };
            if (got) |b| {
                try self.memo.put(self.gpa, top, b);
                self.stack.shrinkRetainingCapacity(len - 1);
            } else {
                assert(self.stack.items.len > len);
            }
        }
        return self.memo.get(pair(j, v)).?;
    }

    /// Returns the decided result of a child pair, or null after scheduling it.
    pub fn child(self: *Core, j: u32, v: ValueId) Error!?bool {
        assert(j < self.doc.nodes.items.len);
        assert(v != value.none);
        if (self.inline_scalars) {
            if (matches_scalar(self.doc, self.pool, j, v)) |b| return b;
        }
        if (self.memo.get(pair(j, v))) |b| return b;
        try self.stack.append(self.gpa, pair(j, v));
        self.missing = true;
        return null;
    }

    fn step(
        self: *Core,
        j: u32,
        v: ValueId,
        obj_ctx: anytype,
    ) value.Error!?bool {
        const jn = self.doc.node(j);
        const p = self.pool;
        const t = p.tag(v);
        assert(t != .undef);
        assert(jn.end >= jn.start);
        return switch (jn.kind) {
            .bool => t == .bool_v and p.bool_of(v) == (jn.int != 0),
            .int => t == .int_v and p.int_of(v) == jn.int,
            .str => (t == .str_v or t == .model_v) and
                std.mem.eql(u8, p.text_of(v), self.doc.str(j)),
            .null, .num => false,
            .arr => if (t == .tuple)
                self.tuple_step(j, v)
            else if (p.is_set(v))
                self.set_items_step(self.doc.items(j), v)
            else
                false,
            .obj => obj_ctx.step_obj(self, j, v),
        };
    }

    /// Matches a JSON array node against a tuple/sequence value element by element.
    pub fn tuple_step(self: *Core, arr_id: u32, v: ValueId) value.Error!?bool {
        const xs = self.doc.items(arr_id);
        assert(self.pool.tag(v) == .tuple);
        if (xs.len != self.pool.fcn_len(v)) return false;
        for (xs, 0..) |x, k| {
            const got = try self.child(x, self.pool.fcn_val_at(v, @intCast(k)));
            if (got == false) return false;
        }
        assert(self.missing or xs.len == self.pool.fcn_len(v));
        return if (self.missing) null else true;
    }

    fn try_scalar_set_match(self: *const Core, xs: []const u32, es: ValueId, n: usize) ?bool {
        assert(n >= 1);
        assert(xs.len == n);
        if (n > 64) return null;
        for (xs) |x| {
            const k = self.doc.node(x).kind;
            if (k != .int and k != .bool and k != .str) return null;
        }
        var used: u64 = 0;
        for (xs) |x| {
            var hit = false;
            var col: usize = 0;
            while (col < n) : (col += 1) {
                const bit = @as(u64, 1) << @intCast(col);
                if ((used & bit) != 0) continue;
                const elem = self.pool.elem_at(es, @intCast(col));
                if (matches_scalar(self.doc, self.pool, x, elem) == true) {
                    used |= bit;
                    hit = true;
                    break;
                }
            }
            if (!hit) return false;
        }
        return true;
    }

    /// Matches a slice of JSON node ids against a finite enumerable set value (bijection).
    pub fn set_items_step(self: *Core, xs: []const u32, v: ValueId) value.Error!?bool {
        assert(self.pool.is_set(v));
        if (!self.pool.enumerable(v)) return false;
        const es = try self.pool.elems(v);
        const n = self.pool.elem_count(es);
        if (xs.len != n) return false;
        if (n == 0) return true;
        if (n == 1) return self.child(xs[0], self.pool.elem_at(es, 0));
        if (self.try_scalar_set_match(xs, es, n)) |b| return b;
        const area = std.math.mul(usize, n, n) catch return error.OutOfMemory;
        self.adj.clearRetainingCapacity();
        try self.adj.appendNTimes(self.gpa, false, area);
        var i: usize = 0;
        while (i < n) : (i += 1) {
            var row_possible = false;
            var col: usize = 0;
            while (col < n) : (col += 1) {
                const elem = self.pool.elem_at(es, @intCast(col));
                const got = try self.child(xs[i], elem);
                if (got == null or got == true) row_possible = true;
                if (got == true) self.adj.items[i * n + col] = true;
            }
            if (!row_possible) return false;
        }
        if (self.missing) return null;
        assert(self.adj.items.len == area);
        return try self.has_perfect_matching(n);
    }

    /// Checks whether the `n` x `n` boolean adjacency matrix in `adj` has a perfect matching
    /// using iterative BFS augmenting paths.
    pub fn has_perfect_matching(self: *Core, n: usize) Error!bool {
        assert(n > 0);
        assert(self.adj.items.len == n * n);
        self.match_r.clearRetainingCapacity();
        try self.match_r.appendNTimes(self.gpa, none_u32, n);
        var u: usize = 0;
        while (u < n) : (u += 1) {
            if (!try self.augment_bfs(@intCast(u), n)) return false;
        }
        return true;
    }

    fn augment_bfs(self: *Core, start_u: u32, n: usize) Error!bool {
        assert(start_u < n);
        assert(self.adj.items.len == n * n);
        self.visited.clearRetainingCapacity();
        try self.visited.appendNTimes(self.gpa, false, n);
        self.parent_l.clearRetainingCapacity();
        try self.parent_l.appendNTimes(self.gpa, none_u32, n);
        self.parent_r.clearRetainingCapacity();
        try self.parent_r.appendNTimes(self.gpa, none_u32, n);
        self.bfs_q.clearRetainingCapacity();
        try self.bfs_q.append(self.gpa, start_u);
        var head: usize = 0;
        var found_r: u32 = none_u32;
        while (head < self.bfs_q.items.len and found_r == none_u32) : (head += 1) {
            const u = self.bfs_q.items[head];
            var v: usize = 0;
            while (v < n) : (v += 1) {
                if (self.visited.items[v] or !self.adj.items[@as(usize, u) * n + v]) continue;
                self.visited.items[v] = true;
                self.parent_l.items[v] = u;
                const owner = self.match_r.items[v];
                if (owner == none_u32) {
                    found_r = @intCast(v);
                    break;
                }
                self.parent_r.items[owner] = @intCast(v);
                try self.bfs_q.append(self.gpa, owner);
            }
        }
        if (found_r == none_u32) return false;
        var cur_r = found_r;
        var guard: usize = 0;
        while (cur_r != none_u32) : (guard += 1) {
            assert(guard <= n);
            const u = self.parent_l.items[cur_r];
            const prev_r = self.parent_r.items[u];
            self.match_r.items[cur_r] = u;
            cur_r = prev_r;
        }
        return true;
    }

    /// Validates an object's entry count against `total`, allowing extra keys when `"..."`
    /// is present. Returns the raw entry count if compatible, or null on mismatch.
    pub fn step_kv_open(self: *const Core, j: u32, total: u32) ?u32 {
        assert(self.doc.node(j).kind == .obj);
        assert(j < self.doc.nodes.items.len);
        const open = self.doc.get(j, rest_key) != null;
        const count = self.doc.entry_count(j);
        const eff_count = if (open) count - 1 else count;
        if (!open and eff_count != total) return null;
        if (eff_count > total) return null;
        return count;
    }
};

/// Computes a mixed 64-bit fingerprint for a row of variable values.
pub fn row_fp(pool: *ValuePool, seed: u64, r: []const ValueId) value.Error!u64 {
    assert(r.len <= std.math.maxInt(u16));
    assert(pool.consistent());
    var h: u64 = seed;
    for (r) |v| {
        const fp = (try pool.value_fp(v)).fold64();
        h = ValuePool.mix_add(h, fp);
    }
    return ValuePool.mix_finish(h);
}

/// Checks element-wise equality between two equal-length rows of variable values.
pub fn same_row(pool: *ValuePool, a: []const ValueId, b: []const ValueId) value.Error!bool {
    assert(a.len == b.len);
    assert(pool.consistent());
    for (a, b) |x, y| {
        if (!try pool.value_eq(x, y)) return false;
    }
    return true;
}

/// Finds the probed map key for `t` inside `matched` (whose slots point into `next_ids`),
/// returning either the existing matching key or the first free slot key.
pub fn find_matched_key(
    pool: *ValuePool,
    seed: u64,
    matched: anytype,
    rows: []const ValueId,
    n: u32,
    next_ids: []const u32,
    t: []const ValueId,
) value.Error!u64 {
    assert(t.len == n);
    assert(matched.count() <= next_ids.len);
    var key = try row_fp(pool, seed, t);
    const probes_max: usize = matched.count() + 1;
    var probe: usize = 0;
    while (probe < probes_max) : (probe += 1) {
        const slot = matched.get(key) orelse return key;
        const nid = next_ids[slot.pos];
        const r = rows[@as(usize, nid) * n ..][0..n];
        if (try same_row(pool, r, t)) return key;
        key = ValuePool.mix_finish(key +% 1);
    }
    unreachable;
}

/// Fast object-matching context for `conform` semantics (records, tuples keyed `"1".."n"`,
/// and functions keyed by string/model/integer, with `"..."` open-object support).
/// Avoids `bufPrint` and `O(K*N)` double scans for unique-key objects while falling back
/// cleanly to exact greedy point assignment when a function domain has colliding key strings.
pub const FastConformObj = struct {
    used: std.ArrayList(bool) = .empty,

    pub fn deinit(self: *FastConformObj, gpa: Allocator) void {
        assert(self.used.items.len <= self.used.capacity);
        self.used.deinit(gpa);
        self.* = .{};
        assert(self.used.items.len == 0);
    }

    pub fn step_obj(
        self: *FastConformObj,
        core: *Core,
        j: u32,
        v: ValueId,
    ) value.Error!?bool {
        assert(core.doc.node(j).kind == .obj);
        assert(v != value.none);
        if (!core.pool.is_fcn_like(v)) return false;
        const n = core.pool.fcn_len(v);
        const count = core.doc.entry_count(j);
        var rest_n: u32 = 0;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            if (std.mem.eql(u8, core.doc.entry_key(j, k), rest_key)) rest_n += 1;
        }
        const entries = count - rest_n;
        if (entries > n or (rest_n == 0 and entries != n)) return false;
        return switch (core.pool.tag(v)) {
            .record => step_unique_keys(core, j, v, count, n, .record),
            .tuple => step_unique_keys(core, j, v, count, n, .tuple),
            else => self.step_fcn_obj(core, j, v, count, n),
        };
    }

    const UniqueKind = enum { record, tuple };

    fn step_unique_keys(
        core: *Core,
        j: u32,
        v: ValueId,
        count: u32,
        n: u32,
        kind: UniqueKind,
    ) value.Error!?bool {
        assert(n == core.pool.fcn_len(v));
        assert(count == core.doc.entry_count(j));
        var used_bits: u64 = 0;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = core.doc.entry_key(j, k);
            if (std.mem.eql(u8, key, rest_key)) continue;
            const slot = find_unique_slot(core.pool, v, key, n, kind) orelse return false;
            if (n <= 64) {
                const bit = @as(u64, 1) << @intCast(slot);
                if ((used_bits & bit) != 0) return false;
                used_bits |= bit;
            } else if (has_earlier_key(core.doc, j, k, key)) {
                return false;
            }
            const got = try core.child(core.doc.entry_val(j, k), core.pool.fcn_val_at(v, slot));
            if (got == false) return false;
        }
        return if (core.missing) null else true;
    }

    fn find_unique_slot(
        p: *const ValuePool,
        v: ValueId,
        key: []const u8,
        n: u32,
        kind: UniqueKind,
    ) ?u32 {
        assert(n == p.fcn_len(v));
        assert(key.len < none_u32);
        if (kind == .tuple) {
            const idx1 = parse_canonical_pos(key) orelse return null;
            if (idx1 == 0 or idx1 > n) return null;
            return idx1 - 1;
        }
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (std.mem.eql(u8, p.strings.get(p.kid(v, i)), key)) return i;
        }
        return null;
    }

    fn parse_canonical_pos(key: []const u8) ?u32 {
        assert(key.len < none_u32);
        if (key.len == 0 or key[0] < '1' or key[0] > '9') return null;
        for (key[1..]) |ch| {
            if (ch < '0' or ch > '9') return null;
        }
        const parsed = std.fmt.parseInt(u32, key, 10) catch return null;
        assert(parsed >= 1);
        return parsed;
    }

    fn parse_canonical_i64(key: []const u8) ?i64 {
        assert(key.len < none_u32);
        if (key.len == 0) return null;
        if (key.len == 1 and key[0] == '0') return 0;
        const start: usize = if (key[0] == '-') 1 else 0;
        if (start >= key.len or key[start] < '1' or key[start] > '9') return null;
        for (key[start + 1 ..]) |ch| {
            if (ch < '0' or ch > '9') return null;
        }
        assert(key.len > start);
        return std.fmt.parseInt(i64, key, 10) catch null;
    }

    fn has_earlier_key(doc: *const JsonDoc, j: u32, upto: u32, key: []const u8) bool {
        assert(upto < doc.entry_count(j));
        assert(key.len < none_u32);
        var prev: u32 = 0;
        while (prev < upto) : (prev += 1) {
            if (std.mem.eql(u8, doc.entry_key(j, prev), key)) return true;
        }
        return false;
    }

    fn step_fcn_obj(
        self: *FastConformObj,
        core: *Core,
        j: u32,
        v: ValueId,
        count: u32,
        n: u32,
    ) value.Error!?bool {
        assert(core.pool.tag(v) == .fcn);
        assert(n == core.pool.fcn_len(v));
        var used_bits: u64 = 0;
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = core.doc.entry_key(j, k);
            if (std.mem.eql(u8, key, rest_key)) continue;
            const parsed_int = parse_canonical_i64(key);
            var hit_slot: u32 = none_u32;
            var hits: u32 = 0;
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                const dk = try core.pool.fcn_dom_at(v, i);
                if (!fcn_dom_matches_key(core.pool, dk, key, parsed_int)) continue;
                hit_slot = i;
                hits += 1;
                if (hits > 1) break;
            }
            if (hits == 0) return false;
            if (hits > 1) return self.step_fcn_ambiguous(core, j, v, count, n);
            if (n <= 64) {
                const bit = @as(u64, 1) << @intCast(hit_slot);
                if ((used_bits & bit) != 0) return false;
                used_bits |= bit;
            } else if (has_earlier_key(core.doc, j, k, key)) {
                return false;
            }
            const got = try core.child(
                core.doc.entry_val(j, k),
                core.pool.fcn_val_at(v, hit_slot),
            );
            if (got == false) return false;
        }
        return if (core.missing) null else true;
    }

    fn step_fcn_ambiguous(
        self: *FastConformObj,
        core: *Core,
        j: u32,
        v: ValueId,
        count: u32,
        n: u32,
    ) value.Error!?bool {
        assert(core.pool.tag(v) == .fcn);
        assert(n == core.pool.fcn_len(v));
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            const key = core.doc.entry_key(j, k);
            if (std.mem.eql(u8, key, rest_key)) continue;
            const parsed_int = parse_canonical_i64(key);
            var found = false;
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                const dk = try core.pool.fcn_dom_at(v, i);
                if (!fcn_dom_matches_key(core.pool, dk, key, parsed_int)) continue;
                found = true;
                _ = try core.child(core.doc.entry_val(j, k), core.pool.fcn_val_at(v, i));
            }
            if (!found) return false;
        }
        if (core.missing) return null;
        return try self.greedy_fcn(core, j, v, count, n);
    }

    fn greedy_fcn(
        self: *FastConformObj,
        core: *Core,
        j: u32,
        v: ValueId,
        count: u32,
        n: u32,
    ) value.Error!bool {
        assert(!core.missing);
        assert(n == core.pool.fcn_len(v));
        try self.used.resize(core.gpa, n);
        @memset(self.used.items, false);
        var k: u32 = 0;
        outer: while (k < count) : (k += 1) {
            const key = core.doc.entry_key(j, k);
            if (std.mem.eql(u8, key, rest_key)) continue;
            const parsed_int = parse_canonical_i64(key);
            const vj = core.doc.entry_val(j, k);
            var i: u32 = 0;
            while (i < n) : (i += 1) {
                if (self.used.items[i]) continue;
                const dk = try core.pool.fcn_dom_at(v, i);
                if (!fcn_dom_matches_key(core.pool, dk, key, parsed_int)) continue;
                const val = core.pool.fcn_val_at(v, i);
                const ok = Core.matches_scalar(core.doc, core.pool, vj, val) orelse
                    core.memo.get(Core.pair(vj, val)).?;
                if (ok) {
                    self.used.items[i] = true;
                    continue :outer;
                }
            }
            return false;
        }
        return true;
    }

    fn fcn_dom_matches_key(
        p: *const ValuePool,
        dk: ValueId,
        key: []const u8,
        parsed_int: ?i64,
    ) bool {
        assert(dk != value.none);
        assert(key.len < none_u32);
        return switch (p.tag(dk)) {
            .str_v, .model_v => std.mem.eql(u8, p.text_of(dk), key),
            .int_v => if (parsed_int) |iv| p.int_of(dk) == iv else false,
            else => false,
        };
    }
};

test "json_match: scalar fast path, matches_inline, and FastConformObj parity" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const intern = @import("intern.zig");
    const json_parse = @import("json_parse.zig");
    var strings: intern.StringPool = undefined;
    try strings.init_in_place(gpa);
    defer strings.deinit(gpa);
    var pool: ValuePool = undefined;
    try pool.init_in_place(gpa, &strings);
    defer pool.deinit();

    const k1 = try pool.mk_int(1);
    const km = try pool.mk_model(try strings.intern(gpa, "m1"));
    const ks = try pool.mk_str_text("m1");
    const va = try pool.mk_str_text("a");
    const vb = try pool.mk_str_text("b");
    // Ambiguous function with BOTH model value m1 and string "m1" in its domain!
    const amb_fcn = try pool.mk_fcn_pairs(&.{ km, ks }, &.{ va, vb });
    const tup = try pool.mk_tuple(&.{ va, vb });
    const rec_k = [_]intern.StrId{
        try strings.intern(gpa, "x"),
        try strings.intern(gpa, "y"),
    };
    const rec = try pool.mk_record(&rec_k, &.{ k1, vb });

    var doc: JsonDoc = .{};
    defer doc.deinit(gpa);
    var core = Core.init(gpa, &doc, &pool);
    defer core.deinit();
    var fobj: FastConformObj = .{};
    defer fobj.deinit(gpa);

    const cases = [_]struct { json: []const u8, val: ValueId, want: bool }{
        .{ .json = "1", .val = k1, .want = true },
        .{ .json = "2", .val = k1, .want = false },
        .{ .json = "{\"m1\":\"a\",\"m1\":\"b\"}", .val = amb_fcn, .want = true },
        .{ .json = "{\"m1\":\"b\",\"m1\":\"a\"}", .val = amb_fcn, .want = true },
        .{ .json = "{\"m1\":\"a\",\"m1\":\"a\"}", .val = amb_fcn, .want = false },
        .{ .json = "{\"m1\":\"a\",\"...\":true}", .val = amb_fcn, .want = true },
        .{ .json = "{\"1\":\"a\",\"2\":\"b\"}", .val = tup, .want = true },
        .{ .json = "{\"01\":\"a\",\"2\":\"b\"}", .val = tup, .want = false },
        .{ .json = "{\"+1\":\"a\",\"2\":\"b\"}", .val = tup, .want = false },
        .{ .json = "{\"x\":1,\"y\":\"b\"}", .val = rec, .want = true },
        .{ .json = "{\"x\":1,\"...\":true}", .val = rec, .want = true },
        .{ .json = "{\"x\":1,\"x\":1}", .val = rec, .want = false },
    };
    for (cases) |c| {
        const root = try json_parse.parse(gpa, &doc, c.json, .{}, null);
        const got = try core.matches_inline(root, c.val, &fobj);
        try testing.expectEqual(c.want, got);
    }
}
