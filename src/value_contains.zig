//! Set membership: `contains` driver, explicit-stack goals and fast checks.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const ValueId = value.ValueId;
const none = value.none;
const arena_entries_max = value.arena_entries_max;
const Error = value.Error;
const Tag = value.Tag;
const Entry = value.Entry;
const is_derived = ValuePool.is_derived;
const is_set_tag = ValuePool.is_set_tag;

// ---------------------------------------------------------------- membership

/// Step result for resumable membership checking (`mem_begin` / `mem_step`).
pub const MemStep = union(enum) {
    done: bool,
    /// `val` passed the base set `dom` of a lazy `filter_set`; caller evaluates predicate
    /// `handle`.
    filter: struct { handle: u32, val: ValueId, dom: ValueId },
};

/// Fast membership path avoiding `mem_stack` for common sets; returns null on fallback.
pub fn try_fast_contains(self: *ValuePool, s: ValueId, v: ValueId) Error!?bool {
    assert(s != none);
    assert(v != none);
    const es = self.get(s);
    if (es.tag == .cup) {
        var stk: [16]ValueId = undefined;
        var sp: usize = 2;
        stk[0] = es.b;
        stk[1] = es.a;
        while (sp > 0) {
            sp -= 1;
            const cur = stk[sp];
            const ec = self.get(cur);
            if (ec.tag == .cup) {
                if (sp + 2 > stk.len) return null;
                stk[sp] = ec.b;
                stk[sp + 1] = ec.a;
                sp += 2;
                continue;
            }
            const hit = (try try_fast_contains_single(self, cur, v)) orelse return null;
            if (hit) return true;
        }
        return false;
    }
    return try_fast_contains_single(self, s, v);
}

fn try_fast_contains_leaf(self: *ValuePool, s: ValueId, v: ValueId) Error!?bool {
    assert(s != none);
    assert(v != none);
    const es = self.get(s);
    switch (es.tag) {
        .interval => {
            const ev = self.get(v);
            if (ev.tag == .int_v) return ev.i >= es.i and ev.i <= self.interval_hi(s);
            if (!ev.deep) try self.ensure(.deep, v);
            return try mem_interval(self, s, v);
        },
        .inf_nat => {
            const ev = self.get(v);
            if (ev.tag == .int_v) return ev.i >= 0;
            if (ev.tag == .model_v and ev.b == 0) return false;
        },
        .inf_int, .inf_real => {
            const ev = self.get(v);
            if (ev.tag == .int_v) return true;
            if (ev.tag == .model_v and ev.b == 0) return false;
        },
        .inf_string => {
            const ev = self.get(v);
            if (ev.tag == .str_v) return true;
            if (ev.tag == .model_v and ev.b == 0) return false;
        },
        .any_set => return true,
        .set_enum => {
            const norm = if (es.b == 0) s else self.enum_slot(s);
            if (norm != none) {
                const en = self.get(norm);
                if (en.deep) {
                    if (!self.get(v).deep) try self.ensure(.deep, v);
                    return try self.bsearch_set_enum_deep(norm, en.n, v);
                }
            }
        },
        else => {},
    }
    return null;
}

fn try_fast_contains_single(self: *ValuePool, s: ValueId, v: ValueId) Error!?bool {
    assert(s != none);
    assert(v != none);
    const es = self.get(s);
    switch (es.tag) {
        .interval, .inf_nat, .inf_int, .inf_real, .inf_string, .any_set, .set_enum => {
            return try_fast_contains_leaf(self, s, v);
        },
        .diff => {
            const in_b = (try try_fast_contains_leaf(self, es.b, v)) orelse return null;
            if (in_b) return false;
            return try_fast_contains_leaf(self, es.a, v);
        },
        .cap => {
            const in_a = (try try_fast_contains_leaf(self, es.a, v)) orelse return null;
            if (!in_a) return false;
            return try_fast_contains_leaf(self, es.b, v);
        },
        .subset => return try_fast_contains_subset(self, es.a, v),
        .seq_set => {
            const ev = self.get(v);
            if (ev.tag == .tuple and ev.deep) {
                return self.mem_check_slice_scalar(es.a, self.kids_slice(v)[0..ev.n]);
            }
        },
        .fcn_set => {
            const ev = self.get(v);
            if (ev.deep and self.is_fcn_like(v)) {
                const dom_ok = self.same_domain_fast(v, es.a) orelse return null;
                if (!dom_ok) return false;
                const vals = if (ev.tag == .tuple)
                    self.kids_slice(v)[0..ev.n]
                else
                    self.kids_slice(v)[ev.n .. ev.n * 2];
                return self.mem_check_slice_mid(es.b, vals);
            }
        },
        .rec_set, .cross => return self.check_prod_membership(
            ValuePool.mem_check_slice_mid,
            s,
            es,
            &.{v},
        ),
        else => {},
    }
    return null;
}

fn try_fast_contains_subset(self: *const ValuePool, base: ValueId, v: ValueId) ?bool {
    assert(base != none);
    assert(v != none);
    assert(self.empty_set != none);
    var cur_base = base;
    var cur_v = v;
    var depth: u8 = 0;
    while (depth < 16) : (depth += 1) {
        const ev = self.get(cur_v);
        if (!is_set_tag(ev.tag) or !ev.fin) return null;
        if (cur_v == cur_base and self.enumerable(cur_v)) return true;
        const eb = self.get(cur_base);
        if (ev.tag == .interval and eb.tag == .interval) {
            const hi1 = self.interval_hi(cur_v);
            const hi2 = self.interval_hi(cur_base);
            return hi1 < ev.i or (ev.i >= eb.i and hi1 <= hi2);
        }
        if (ev.tag == .set_enum and ev.b == 0 and ev.deep) {
            return self.mem_check_slice_scalar(cur_base, self.kids_slice(cur_v)[0..ev.n]);
        }
        if (ev.tag == .subset and eb.tag == .subset) {
            cur_base = eb.a;
            cur_v = ev.a;
            continue;
        }
        return null;
    }
    return null;
}

pub inline fn check_prod_membership(
    self: *const ValuePool,
    comptime leaf_fn: anytype,
    s: ValueId,
    es: Entry,
    vals: []const ValueId,
) ?bool {
    assert(es.tag == .rec_set or es.tag == .cross);
    assert(self.empty_set != none);
    const sk = self.kids_slice(s);
    const is_rec = es.tag == .rec_set;
    const want_tag: Tag = if (is_rec) .record else .tuple;
    const s_dom = if (is_rec) sk[es.n .. es.n * 2] else sk[0..es.n];
    for (vals) |v| {
        const ev = self.get(v);
        if (ev.tag != want_tag) {
            if (ev.tag == .model_v and ev.b == 0) return false;
            if (is_rec and ev.tag == .tuple and ev.n == 0) return false;
            return null;
        }
        if (ev.n != es.n) return false;
        const vk = self.kids_slice(v);
        if (is_rec and !std.mem.eql(u32, sk[0..es.n], vk[0..ev.n])) return false;
        const v_dom = if (is_rec) vk[ev.n .. ev.n * 2] else vk[0..ev.n];
        for (s_dom, v_dom) |cs, cv| {
            const ok = leaf_fn(self, cs, &.{cv}) orelse return null;
            if (!ok) return false;
        }
    }
    return true;
}

/// v \in s. Membership goals live on `mem_stack` as (kind, set, value, extra) quadruples;
/// `or_alt` and `not_mark` entries implement \cup, UNION and \ by backtracking.
pub fn contains(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
    assert(s != none);
    assert(v != none);
    if (try self.try_fast_contains(s, v)) |yes| return yes;
    if (!self.is_set(s)) return self.fail_value(
        "Attempted to check membership in the non-set value\n",
        s,
        "",
    );
    if (!self.get(v).deep) try self.ensure(.deep, v);
    try self.ensure(.prep, s);
    var demands: u32 = 0;
    while (true) : (demands += 1) {
        assert(demands < arena_entries_max);
        self.demand = none;
        return self.core_contains(s, v) catch |err| {
            try self.meet_demand(self.take_demand(err) orelse return err);
            continue;
        };
    }
}

/// Starts a resumable membership check `v \in s` on `mem_stack`, returning its base index.
pub fn mem_begin(self: *ValuePool, s: ValueId, v: ValueId) Error!usize {
    assert(s != none);
    assert(v != none);
    if (!self.is_set(s)) return self.fail_value(
        "Attempted to check membership in the non-set value\n",
        s,
        "",
    );
    if (!self.get(v).deep) try self.ensure(.deep, v);
    try self.ensure(.prep, s);
    const base = self.mem_stack.items.len;
    try self.mem_push(.goal, s, v, 0);
    return base;
}

/// Advances the membership check anchored at `base`; pass `filter_ok` when resuming from a
/// `.filter` yield (null on the initial call). On `.done` or error, restores `mem_stack` to
/// `base`. A goal that needs a value made deep first is re-pushed, the value made deep
/// (each demand deepens one more value, so the retries are bounded) and the check resumed.
pub fn mem_step(self: *ValuePool, base: usize, filter_ok: ?bool) Error!MemStep {
    assert(self.mem_stack.items.len >= base);
    assert((self.mem_stack.items.len - base) % 4 == 0);
    errdefer truncate_list(&self.mem_stack, base);
    var resume_ok = filter_ok;
    var demands: u32 = 0;
    while (true) : (demands += 1) {
        assert(demands < arena_entries_max);
        self.demand = none;
        return mem_run(self, base, resume_ok) catch |err| {
            try self.meet_demand(self.take_demand(err) orelse return err);
            resume_ok = null;
            continue;
        };
    }
}

/// The membership core behind `mem_step` and `core_contains`: never re-enters `ensure`.
fn mem_run(self: *ValuePool, base: usize, filter_ok: ?bool) Error!MemStep {
    assert(self.mem_stack.items.len >= base);
    assert((self.mem_stack.items.len - base) % 4 == 0);
    if (filter_ok) |ok| {
        if (!ok and !try mem_backtrack(self, base)) {
            truncate_list(&self.mem_stack, base);
            return .{ .done = false };
        }
    }
    while (self.mem_stack.items.len > base) {
        const len = self.mem_stack.items.len;
        const kind: Mem = @fromBackingInt(@intCast(self.mem_stack.items[len - 4]));
        const s = self.mem_stack.items[len - 3];
        const v = self.mem_stack.items[len - 2];
        const extra = self.mem_stack.items[len - 1];
        truncate_list(&self.mem_stack, len - 4);
        if (kind == .filter_pred) {
            return .{ .filter = .{ .handle = s, .val = v, .dom = extra } };
        }
        const ok = switch (kind) {
            .goal => mem_goal(self, s, v) catch |err| {
                if (self.demand != none) try self.mem_push(.goal, s, v, extra);
                return err;
            },
            .or_alt, .union_alt => true,
            .not_mark => false,
            .filter_pred => unreachable,
        };
        if (ok) continue;
        if (!try mem_backtrack(self, base)) {
            truncate_list(&self.mem_stack, base);
            return .{ .done = false };
        }
    }
    assert(self.mem_stack.items.len == base);
    return .{ .done = true };
}

const Mem = enum(u32) { goal, or_alt, union_alt, not_mark, filter_pred };

pub fn mem_push(self: *ValuePool, kind: Mem, s: u32, v: u32, extra: u32) Error!void {
    assert(self.mem_stack.items.len % 4 == 0);
    try self.mem_stack.appendSlice(self.gpa, &.{ @backingInt(kind), s, v, extra });
    assert(self.mem_stack.items.len % 4 == 0);
}

pub fn core_contains(self: *ValuePool, s0: ValueId, v0: ValueId) Error!bool {
    assert(s0 != none);
    assert(v0 != none);
    const base = self.mem_stack.items.len;
    defer truncate_list(&self.mem_stack, base);
    try self.mem_push(.goal, s0, v0, 0);
    return switch (try mem_run(self, base, null)) {
        .done => |yes| yes,
        .filter => self.fail(
            "TLC cannot check membership in a lazily filtered set nested inside a" ++
                "nother set here.",
            .{},
        ),
    };
}

/// After a failed goal: resume at the nearest alternative. Returns false when none is left.
fn mem_backtrack(self: *ValuePool, base: usize) Error!bool {
    assert(self.mem_stack.items.len >= base);
    assert((self.mem_stack.items.len - base) % 4 == 0);
    while (self.mem_stack.items.len > base) {
        const len = self.mem_stack.items.len;
        const kind: Mem = @fromBackingInt(@intCast(self.mem_stack.items[len - 4]));
        const s = self.mem_stack.items[len - 3];
        const v = self.mem_stack.items[len - 2];
        const extra = self.mem_stack.items[len - 1];
        truncate_list(&self.mem_stack, len - 4);
        switch (kind) {
            .goal, .filter_pred => {},
            .or_alt => {
                try self.mem_push(.goal, s, v, 0);
                return true;
            },
            .union_alt => {
                const n = self.get(s).n;
                if (extra + 1 < n) try self.mem_push(.union_alt, s, v, extra + 1);
                try self.mem_push(.goal, self.kid(s, extra), v, 0);
                return true;
            },
            .not_mark => return true,
        }
    }
    return false;
}

/// Checks one goal, pushing sub-goals (all of which must hold). Returns false on failure.
fn mem_goal(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
    assert(s != none);
    assert(v != none);
    const e = self.get(s);
    const c = if (is_derived(e.tag)) self.cached_enum(s) else none;
    if (c != none) return (try self.bsearch_kids(c, 0, self.get(c).n, v)) != null;
    return switch (e.tag) {
        .set_enum => mem_set_enum(self, s, e, v),
        .interval => mem_interval(self, s, v),
        .subset, .k_subset => self.mem_subset(s, v),
        .fcn_set => self.mem_fcn_set(s, v),
        .rec_set => self.mem_rec_set(s, v),
        .cross => self.mem_cross(s, v),
        .seq_set => self.mem_seq(s, v),
        .inf_nat, .inf_int, .inf_real, .inf_string => self.mem_inf(s, v),
        .any_set => true,
        .cup => blk: {
            try self.mem_push(.or_alt, e.b, v, 0);
            try self.mem_push(.goal, e.a, v, 0);
            break :blk true;
        },
        .cap => blk: {
            try self.mem_push(.goal, e.b, v, 0);
            try self.mem_push(.goal, e.a, v, 0);
            break :blk true;
        },
        .diff => mem_diff(self, s, v),
        .union_set => mem_union(self, s, v),
        .filter_set => blk: {
            try self.mem_push(.filter_pred, e.b, v, e.a);
            try self.mem_push(.goal, e.a, v, 0);
            break :blk true;
        },
        else => self.fail_value("Attempted to check membership in the non-set value\n", s, ""),
    };
}

fn mem_set_enum(self: *ValuePool, s: ValueId, e: Entry, v: ValueId) Error!bool {
    assert(e.tag == .set_enum);
    assert(v != none);
    if (e.b == 0) {
        if (e.deep or self.task_done(.deep, s)) {
            return (try self.bsearch_kids(s, 0, e.n, v)) != null;
        }
    } else if (self.enum_slot(s) != none) {
        const c = self.enum_slot(s);
        return (try self.bsearch_kids(c, 0, self.get(c).n, v)) != null;
    }
    var k: u32 = 0;
    while (k < e.n) : (k += 1) {
        if (try self.mem_eq(self.kid(s, k), v)) return true;
    }
    return false;
}

fn mem_diff(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
    assert(s != none);
    const e = self.get(s);
    assert(e.tag == .diff);
    // v \in a, then NOT (v \in b): the goal on b runs above a not_mark. If it succeeds the
    // mark turns that into a failure; if it fails, backtracking stops at the mark and resumes.
    try self.mem_push(.goal, e.a, v, 0);
    try self.mem_push(.not_mark, 0, 0, 0);
    try self.mem_push(.goal, e.b, v, 0);
    return true;
}

fn mem_union(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
    assert(s != none);
    assert(v != none);
    const e = self.get(s);
    assert(e.tag == .union_set);
    var user_v: ValueId = none;
    var other_v: ValueId = none;
    for (0..e.n) |k| {
        const x = self.kid(s, @intCast(k));
        if (ValuePool.is_user_set(self.tag(x))) {
            if (user_v == none) user_v = x;
        } else if (other_v == none) {
            other_v = x;
        }
    }
    if (user_v != none and other_v != none) return self.fail_overridden_cmp(user_v, other_v);
    if (e.n == 0) return false;
    if (e.n > 1) try self.mem_push(.union_alt, s, v, 1);
    try self.mem_push(.goal, self.kid(s, 0), v, 0);
    return true;
}

fn mem_interval(self: *ValuePool, s: ValueId, v: ValueId) Error!bool {
    assert(s != none);
    assert(v != none);
    const e = self.get(s);
    const ev = self.get(v);
    const hi = self.interval_hi(s);
    if (ev.tag == .int_v) return ev.i >= e.i and ev.i <= hi;
    if (hi < e.i or (ev.tag == .model_v and ev.b == 0)) return false;
    self.msg_reset();
    try self.msg_text("Attempted to check if the value:\n");
    try self.msg_val(v);
    try self.msg_text("\nis in the integer interval ");
    try self.msg_val(s);
    return error.EvalFailed;
}
