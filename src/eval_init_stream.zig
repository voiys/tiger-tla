//! Streaming Init membership choices (`x \in S`, `x \subseteq B`) over uncached structured sets
//! and certified leading per-key pruning for function sets `[D -> R] /\ \A k \in D : P(x[k], k)`.
const std = @import("std");
const assert = std.debug.assert;
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const intern = @import("intern.zig");
const key_filter = @import("eval_key_filter.zig");
const value = @import("value.zig");

const Cp = et.Cp;
const Error = value.Error;
const ModelEnv = ev_core.ModelEnv;
const ProductCursor = value.ProductCursor;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid = intern.invalid_id;
const none = value.none;

fn validate_interval_size(pool: *ValuePool, s: ValueId) Error!u32 {
    assert(s != none);
    const e = pool.get(s);
    assert(e.tag == .interval);
    const lo = e.i;
    const hi = pool.interval_hi(s);
    if (hi < lo) return 0;
    const cap = pool.enum_limit(value.interval_enum_max);
    if (@as(u64, @intCast(hi - lo)) >= cap) {
        return pool.fail(
            "Attempted to enumerate the interval {d}..{d}; this is too large.",
            .{ lo, hi },
        );
    }
    return @intCast(@as(u64, @intCast(hi - lo)) + 1);
}

fn validate_factor_size(pool: *ValuePool, fac: ValueId) Error!u32 {
    assert(fac != none);
    assert(pool.consistent());
    if (pool.get(fac).tag == .interval) return validate_interval_size(pool, fac);
    const c = try pool.elems(fac);
    return pool.get(c).n;
}

/// Validates every factor/domain/range and existing enumeration limit before first yield,
/// matching `ValuePool.elems` errors without materializing the outer structured set.
pub fn validate_stream_bound(pool: *ValuePool, s: ValueId) Error!void {
    assert(s != none);
    assert(pool.should_stream(s));
    const e = pool.get(s);
    switch (e.tag) {
        .interval => _ = try validate_interval_size(pool, s),
        .subset => {
            const b = try pool.elems(e.a);
            const n = pool.get(b).n;
            const sub_cap = pool.enum_limit(std.math.maxInt(u64));
            if (n > value.subset_enum_max or (@as(u64, 1) << @intCast(n)) > sub_cap) {
                return pool.fail(
                    "Attempted to enumerate SUBSET of a set with {d} elements; this is too large.",
                    .{n},
                );
            }
        },
        .k_subset => if (e.b > 0) {
            _ = try pool.elems(e.a);
            if (pool.enum_cap != 0) {
                if (try pool.finite_size(s)) |sz| {
                    if (sz > pool.enum_cap) return pool.fail(
                        "Attempted to enumerate k-subsets with {d} elements; this is too large.",
                        .{sz},
                    );
                }
            }
        },
        .fcn_set => {
            if (e.i == 0 or pool.known_size(e.a) == 0) return;
            const d = try pool.elems(e.a);
            const n = pool.get(d).n;
            const m = try validate_factor_size(pool, e.b);
            if (n > 0 and m > 0) {
                const total = value.sat_pow(m, n);
                const lim = pool.enum_limit(value.fcn_set_enum_max);
                if (total < 0 or @as(u64, @intCast(total)) > lim) {
                    return pool.fail(
                        "Attempted to enumerate a set of functions with {d}^{d} elements; thi" ++
                            "s is too large.",
                        .{ m, n },
                    );
                }
            }
        },
        .cross, .rec_set => {
            if (e.i == 0) return;
            const comps = e.n;
            const off: u32 = if (e.tag == .rec_set) e.n else 0;
            var total: u64 = 1;
            var k: u32 = 0;
            while (k < comps) : (k += 1) {
                const sz = try validate_factor_size(pool, pool.kid(s, off + k));
                total = std.math.mul(u64, total, sz) catch std.math.maxInt(u64);
            }
            if (total > pool.enum_limit(value.product_enum_max)) {
                return pool.fail(
                    "Attempted to enumerate a product set with {d} elements; this is too large.",
                    .{total},
                );
            }
        },
        else => unreachable,
    }
}

fn try_select_leading_key_guard(
    self: *ModelEnv,
    di: u32,
    var_idx: u32,
    s: ValueId,
    cur: *ProductCursor,
) Error!void {
    assert(di < self.drivers.items.len);
    assert(cur.kind == .fcn_set);
    const d = self.drv(di);
    if (d.mode != .init or d.goals == invalid) return;
    const g = self.goals.items[d.goals];
    if (g.kind != .expr or g.env != d.pg_env or g.env >= self.cells_frozen) return;
    const var_name = self.vars.items[var_idx];
    const res = try self.resolve_ref(var_name, invalid, g.env, &.{});
    if (res.kind != .sym or res.sym.kind != .variable or res.name != var_name) return;
    const str_pos = std.mem.indexOfScalar(intern.StrId, self.store.str_ids.items, var_name) orelse
        return;
    const bound: et.Bound = .{
        .names = .{ .start = @intCast(str_pos), .len = 1 },
        .set_node = invalid,
        .is_tuple = false,
    };
    try key_filter.select(self, cur, s, bound, g.node, g.env);
    if (!cur.selected) return;
    if (cur.certified) {
        self.drv(di).goals = g.next;
        return;
    }
    var parts: [32]et.NodeId = undefined;
    const count = self.flatten_conjs(g.node, &parts);
    if (count > 1 and count < parts.len) {
        self.drv(di).goals = g.next;
        try self.drv_prepend_all(di, parts[1..count], g.env);
    }
}

/// Streams an uncached structured Init membership bound via an `.elems_cursor` choice point.
pub fn choose_elem_cursor(self: *ModelEnv, di: u32, var_idx: u32, s: ValueId) Error!void {
    assert(di < self.drivers.items.len);
    assert(self.drv(di).mode == .init);
    assert(self.pool.should_stream(s));
    const e = self.pool.get(s);
    if (e.tag == .k_subset and e.b == 0) {
        return self.drv_assign(di, var_idx, self.pool.empty_set);
    }
    try validate_stream_bound(&self.pool, s);
    var first: ValueId = none;
    var only_one = false;
    const cidx: u32 = cidx: {
        var cur = try ProductCursor.init(&self.pool, s, none, .{});
        errdefer cur.deinit(self.gpa);
        if (cur.kind == .fcn_set and !cur.done and cur.n > 0 and cur.range_n > 0) {
            try try_select_leading_key_guard(self, di, var_idx, s, &cur);
        }
        first = (try cur.next(&self.pool)) orelse {
            cur.deinit(self.gpa);
            return self.drv_fail(di);
        };
        if (cur.done) {
            cur.deinit(self.gpa);
            only_one = true;
            break :cidx invalid;
        }
        break :cidx try self.push_cursor(cur);
    };
    if (only_one) return self.drv_assign(di, var_idx, first);
    var cp = self.cp_here(di, .elems_cursor);
    cp.var_idx = var_idx;
    cp.cursor = cidx;
    {
        errdefer self.pop_cursor(cidx);
        try self.new_cp(di, cp);
    }
    try self.drv_assign(di, var_idx, first);
}

/// Resumes an `.elems_cursor` choice point after ordinary trail undo; false when exhausted.
pub fn resume_elems_cursor(self: *ModelEnv, di: u32, cp: Cp) Error!bool {
    assert(cp.kind == .elems_cursor);
    assert(cp.cursor + 1 == self.cursors.items.len);
    value.truncate_list(&self.aux, cp.aux_base);
    const next_v = (try self.cursors.items[cp.cursor].next(&self.pool)) orelse {
        self.pop_cp();
        return false;
    };
    if (self.cursors.items[cp.cursor].done) self.pop_cp();
    try self.drv_assign(di, cp.var_idx, next_v);
    return true;
}
