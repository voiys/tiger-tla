//! Shared iterative JSON-to-TLA+ value matcher core and row-key lookup helpers used by
//! `conform.zig` and `trace.zig`.
//!
//! Matching runs bottom-up on an explicit stack with a memo table; set matching uses iterative
//! BFS augmenting paths. No function in this file recurses.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const json_doc = @import("json_doc.zig");
const mem_util = @import("mem_util.zig");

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
        self.memo.clearRetainingCapacity();
        try self.stack.append(self.gpa, pair(j, v));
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

    /// Matches a slice of JSON node ids against a finite enumerable set value (bijection).
    pub fn set_items_step(self: *Core, xs: []const u32, v: ValueId) value.Error!?bool {
        assert(self.pool.is_set(v));
        if (!self.pool.enumerable(v)) return false;
        const es = try self.pool.elems(v);
        const n = self.pool.elem_count(es);
        if (xs.len != n) return false;
        if (n == 0) return true;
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
