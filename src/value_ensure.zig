//! Iterative `ensure` driver, demand tracking, enumeration cache and set sizes.
const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");

const ValuePool = value.ValuePool;
const truncate_list = value.truncate_list;
const ValueId = value.ValueId;
const none = value.none;
const tlc_int_max = value.tlc_int_max;
const subset_enum_max = value.subset_enum_max;
const Error = value.Error;
const Entry = value.Entry;
const Task = value.Task;
const sat_mul = value.sat_mul;
const sat_pow = value.sat_pow;
const binomial = value.binomial;
const has_kids = ValuePool.has_kids;
const is_derived = ValuePool.is_derived;
const is_set_tag = ValuePool.is_set_tag;
const is_user_set = ValuePool.is_user_set;
const value_kid_range = ValuePool.value_kid_range;

// ---------------------------------------------------------------- the ensure driver

/// Makes `id` deep (every reachable enumerable lazy set enumerated and cached) or prepared for
/// membership tests. Works bottom-up with an explicit stack of (task, id) pairs. The only
/// re-entry is a core demand (`need_deep`) raised while materializing: it is pushed as one
/// more (deep, value) pair and the task is retried once that value is deep.
pub fn ensure(self: *ValuePool, task: Task, id: ValueId) Error!void {
    assert(id != none);
    if (self.task_done(task, id)) return;
    const base = self.ens_stack.items.len;
    defer truncate_list(&self.ens_stack, base);
    try self.ens_stack.append(self.gpa, @backingInt(task));
    try self.ens_stack.append(self.gpa, id);
    var steps: u64 = 0;
    while (self.ens_stack.items.len > base) : (steps += 1) {
        assert(steps < std.math.maxInt(u64));
        const len = self.ens_stack.items.len;
        const t: Task = @fromBackingInt(@intCast(self.ens_stack.items[len - 2]));
        const x = self.ens_stack.items[len - 1];
        if (self.task_done(t, x)) {
            truncate_list(&self.ens_stack, len - 2);
            continue;
        }
        const pushed = try push_deps(self, t, x);
        if (pushed > 0) continue;
        self.demand = none;
        finish_task(self, t, x) catch |err| {
            try push_demand(self, base, self.take_demand(err) orelse return err);
            continue;
        };
        assert(self.task_done(t, x));
        truncate_list(&self.ens_stack, len - 2);
    }
    assert(self.task_done(task, id));
}

/// Pushes demand `d` above the task that raised it, to be made deep before the retry. `d`
/// is a part of that task's value (values form a DAG), so it never waits on the task; and
/// each demand deepens one more value, so a task is retried finitely often.
fn push_demand(self: *ValuePool, base: usize, d: ValueId) Error!void {
    assert(d != none);
    assert(self.ens_stack.items.len >= base + 2);
    try check_demand_progress(self, d);
    try self.ens_stack.append(self.gpa, @backingInt(Task.deep));
    try self.ens_stack.append(self.gpa, d);
}

/// Makes demand `d` deep for a driver about to retry the core (`contains`, `mem_step`).
pub fn meet_demand(self: *ValuePool, d: ValueId) Error!void {
    assert(d != none);
    try check_demand_progress(self, d);
    try self.ensure(.deep, d);
    assert(self.task_done(.deep, d));
}

/// A demand for a value that is deep already would be retried forever: fail loud.
fn check_demand_progress(self: *ValuePool, d: ValueId) Error!void {
    assert(d != none);
    assert(self.empty_set != none);
    if (!self.task_done(.deep, d)) return;
    return self.fail("Internal error: a deep value was demanded again.", .{});
}

/// Records that the core needs `x` deep and fails; the enclosing driver (`ensure`,
/// `contains`, `mem_step`) makes `x` deep and retries instead of the core re-entering.
pub fn need_deep(self: *ValuePool, x: ValueId) Error {
    assert(x != none);
    assert(!self.task_done(.deep, x));
    const err = self.fail("Internal error: a value was used before it was made deep.", .{});
    if (err == error.EvalFailed) self.demand = x;
    return err;
}

/// The pending demand when `err` is the `EvalFailed` that `need_deep` raised, else null.
/// Drivers clear `demand` before entering the core (whose code never catches), so a demand
/// taken here is fresh; a stale one left by a caller that swallowed the error is ignored.
pub fn take_demand(self: *ValuePool, err: Error) ?ValueId {
    assert(self.empty_set != none);
    const d = self.demand;
    self.demand = none;
    if (err != error.EvalFailed or d == none) return null;
    assert(self.err_msg.items.len > 0);
    return d;
}

pub inline fn task_done(self: *const ValuePool, t: Task, id: ValueId) bool {
    assert(id != none);
    assert(self.empty_set != none);
    const e = self.get(id);
    const done = if (t == .deep) e.deep else e.prep;
    if (done or !self.is_readonly_id(id)) return done;
    const fl = self.worker_flags.get(id) orelse 0;
    const bit: u8 = if (t == .deep) 1 else 2;
    return (fl & bit) != 0;
}

fn push_dep(self: *ValuePool, t: Task, id: ValueId, count: *u32) Error!void {
    assert(id != none);
    assert(self.ens_stack.items.len % 2 == 0);
    if (self.task_done(t, id)) return;
    try self.ens_stack.append(self.gpa, @backingInt(t));
    try self.ens_stack.append(self.gpa, id);
    count.* += 1;
}

fn push_deps(self: *ValuePool, t: Task, x: ValueId) Error!u32 {
    assert(x != none);
    const e = self.get(x);
    var count: u32 = 0;
    if (t == .prep) {
        try push_prep_deps(self, x, e, &count);
        return count;
    }
    if ((has_kids(e.tag) and !is_set_tag(e.tag)) or e.tag == .set_enum) {
        if (e.tag == .lazy_fcn) return 0;
        const r = value_kid_range(e);
        var k = r[0];
        while (k < r[1]) : (k += 1) try push_dep(self, .deep, self.kid(x, k), &count);
        return count;
    }
    if (!is_set_tag(e.tag)) return 0;
    try push_lazy_deep_deps(self, x, e, &count);
    assert(self.ens_stack.items.len % 2 == 0);
    return count;
}

fn push_lazy_deep_deps(self: *ValuePool, x: ValueId, e: Entry, count: *u32) Error!void {
    assert(x != none);
    assert(is_set_tag(e.tag));
    switch (e.tag) {
        .subset => try push_dep(self, .deep, e.a, count),
        .seq_set => if (!e.fin) try push_dep(self, .deep, e.a, count),
        .k_subset => if (e.b > 0) try push_dep(self, .deep, e.a, count),
        .fcn_set => {
            if (e.i == 0) return;
            if (self.known_size(e.a) == 0) return;
            try push_dep(self, .deep, e.a, count);
            try push_dep(self, .deep, e.b, count);
        },
        .rec_set, .cross => {
            if (e.i == 0) return;
            const r = value_kid_range(e);
            var k = r[0];
            while (k < r[1]) : (k += 1) try push_dep(self, .deep, self.kid(x, k), count);
        },
        .union_set => {
            const r = value_kid_range(e);
            var k = r[0];
            while (k < r[1]) : (k += 1) try push_dep(self, .deep, self.kid(x, k), count);
        },
        .cup => {
            try push_dep(self, .deep, e.a, count);
            try push_dep(self, .deep, e.b, count);
        },
        .cap, .diff => {
            const fa = self.get(e.a).fin;
            if (e.tag == .cap and !fa) {
                try push_dep(self, .deep, e.b, count);
                try push_dep(self, .prep, e.a, count);
            } else {
                try push_dep(self, .deep, e.a, count);
                try push_dep(self, .prep, e.b, count);
            }
        },
        else => {},
    }
}

fn push_prep_deps(self: *ValuePool, x: ValueId, e: Entry, count: *u32) Error!void {
    assert(x != none);
    assert(self.ens_stack.items.len % 2 == 0);
    if (!is_set_tag(e.tag)) return;
    if (is_derived(e.tag) and self.enum_slot(x) != none) return;
    switch (e.tag) {
        .subset, .seq_set, .k_subset, .filter_set => try push_dep(self, .prep, e.a, count),
        .fcn_set => {
            try push_dep(self, .deep, e.a, count);
            try push_dep(self, .prep, e.b, count);
        },
        .rec_set, .cross, .union_set => {
            const r = value_kid_range(e);
            var k = r[0];
            while (k < r[1]) : (k += 1) try push_dep(self, .prep, self.kid(x, k), count);
        },
        .cup, .cap, .diff => {
            try push_dep(self, .prep, e.a, count);
            try push_dep(self, .prep, e.b, count);
        },
        else => {},
    }
}

fn finish_task(self: *ValuePool, t: Task, x: ValueId) Error!void {
    assert(x != none);
    const e = self.get(x);
    if (self.is_readonly_id(x)) {
        const cur = self.worker_flags.get(x) orelse 0;
        if (t == .prep) {
            try self.worker_flags.put(self.gpa, x, cur | 2);
            return;
        }
        const skip_mat = e.tag == .seq_set or
            (e.tag == .subset and self.known_size(e.a) > subset_enum_max) or
            (e.tag == .k_subset and e.b > 0 and e.i > 50);
        if (is_set_tag(e.tag) and self.enumerable(x) and
            !skip_mat and (e.tag != .set_enum or e.b != 0))
        {
            const c = try self.materialize(x);
            assert(self.get(c).tag == .set_enum);
            try self.worker_enums.put(self.gpa, x, c);
        }
        const add: u8 = if (!is_set_tag(e.tag) or e.tag == .set_enum) 3 else 1;
        try self.worker_flags.put(self.gpa, x, cur | add);
        return;
    }
    if (t == .prep) {
        try self.note_scratch_dirty(x);
        self.entry_ptr(x).prep = true;
        return;
    }
    const skip_mat = e.tag == .seq_set or
        (e.tag == .subset and self.known_size(e.a) > subset_enum_max) or
        (e.tag == .k_subset and e.b > 0 and e.i > 50);
    try self.note_scratch_dirty(x);
    if (is_set_tag(e.tag) and self.enumerable(x) and
        !skip_mat and (e.tag != .set_enum or e.b != 0))
    {
        const c = try self.materialize(x);
        assert(self.get(c).tag == .set_enum);
        self.arena_of(x).enums.items[self.local_slot(x)] = c;
    }
    const p = self.entry_ptr(x);
    p.deep = true;
    if (!is_set_tag(e.tag) or e.tag == .set_enum) p.prep = true;
}

/// The enumeration of a set as a `set_enum` id (fails for non-enumerable sets).
pub fn elems(self: *ValuePool, s: ValueId) Error!ValueId {
    assert(s != none);
    const e = self.get(s);
    if (!is_set_tag(e.tag)) return self.fail_value(
        "Attempted to enumerate the non-set value\n",
        s,
        "",
    );
    if (e.tag == .set_enum and e.b == 0) {
        if (!self.task_done(.deep, s)) try self.ensure(.deep, s);
        assert(self.task_done(.deep, s));
        return s;
    }
    if (!self.enumerable(s)) return self.not_enumerable(s);
    try self.ensure(.deep, s);
    assert(self.task_done(.deep, s));
    const c = self.enum_slot(s);
    if (c == none) return self.materialize(s);
    assert(self.get(c).tag == .set_enum);
    return c;
}

pub fn not_enumerable(self: *ValuePool, s: ValueId) Error {
    assert(s != none);
    const e = self.get(s);
    assert(is_set_tag(e.tag));
    return switch (e.tag) {
        .seq_set => self.fail_value(
            "TLC encountered the non-enumerable quantifier bound\n",
            s,
            "",
        ),
        .cup => self.fail_enum_cup(e.a, e.b),
        .cap => self.fail_enum_cap(e.a, e.b),
        .diff => self.fail_value(
            "Attempted to enumerate S \\ T when S:\n",
            e.a,
            "\nis not enumerable.",
        ),
        .filter_set => self.fail_enum_filter(e.a),
        .union_set => self.fail(
            "Attempted to enumerate UNION(s), but some element of s is nonenumerable.",
            .{},
        ),
        .fcn_set => self.fail_value(
            "Attempted to enumerate a set of the form [D -> R],but the domain D:\n",
            e.a,
            "\ncannot be enumerated.",
        ),
        else => self.fail_value("Attempted to enumerate a non-enumerable set (", s, ")."),
    };
}

/// The enumeration if one is cached (or the set is enumerated already), else `none`.
pub fn cached_enum(self: *const ValuePool, s: ValueId) ValueId {
    assert(s != none);
    const e = self.get(s);
    assert(is_set_tag(e.tag));
    if (e.tag == .set_enum and e.b == 0) {
        return if (self.task_done(.deep, s)) s else none;
    }
    return self.enum_slot(s);
}

pub inline fn elem_count(self: *const ValuePool, enum_set: ValueId) u32 {
    assert(enum_set != none);
    const e = self.get(enum_set);
    assert(e.tag == .set_enum);
    return e.n;
}

pub inline fn elem_at(self: *const ValuePool, enum_set: ValueId, k: u32) ValueId {
    assert(enum_set != none);
    const e = self.get(enum_set);
    assert(e.tag == .set_enum);
    return self.kid(enum_set, k);
}

const SizeFrame = struct {
    s: ValueId,
    next: u32 = 0,
    acc: i64 = 1,
    has_zero: bool = false,
    has_inf: bool = false,
};

/// Exact cardinality of a finite set (null if infinite/unknown; saturates at maxInt(i64)).
pub fn finite_size(self: *ValuePool, root: ValueId) Error!?i64 {
    assert(root != none);
    assert(self.is_set(root));
    return set_size_work(self, root, false);
}

/// Number of elements of an enumerable set (saturates at maxInt(i64)).
pub fn set_size(self: *ValuePool, s: ValueId) Error!i64 {
    assert(s != none);
    const e = self.get(s);
    assert(is_set_tag(e.tag));
    if (is_user_set(e.tag)) {
        return self.fail_value(
            "Attempted to compute the number of elements in the overridden value ",
            s,
            ".",
        );
    }
    return (try set_size_work(self, s, true)) orelse self.not_enumerable(s);
}

fn set_size_work(self: *ValuePool, root: ValueId, strict_user_set: bool) Error!?i64 {
    assert(root != none);
    assert(self.is_set(root));
    var frames: std.ArrayList(SizeFrame) = .empty;
    defer frames.deinit(self.gpa);
    var vals: std.ArrayList(?i64) = .empty;
    defer vals.deinit(self.gpa);
    try frames.append(self.gpa, .{ .s = root });
    var steps: u32 = 0;
    while (frames.items.len > 0) : (steps += 1) {
        if (steps >= 1 << 20) return null;
        try set_size_step(self, &frames, &vals, strict_user_set);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

fn set_size_step(
    self: *ValuePool,
    frames: *std.ArrayList(SizeFrame),
    vals: *std.ArrayList(?i64),
    strict_user_set: bool,
) Error!void {
    assert(frames.items.len > 0);
    const f = &frames.items[frames.items.len - 1];
    const e = self.get(f.s);
    assert(is_set_tag(e.tag));
    if (f.next == 0) {
        const ks = self.known_size(f.s);
        if (ks >= 0) {
            _ = frames.pop();
            return vals.append(self.gpa, ks);
        }
    }
    switch (e.tag) {
        .set_enum => {
            const c = try self.elems(f.s);
            _ = frames.pop();
            return vals.append(self.gpa, self.get(c).n);
        },
        .interval => {
            const hi = self.interval_hi(f.s);
            if (hi >= e.i and hi - e.i >= tlc_int_max) {
                return self.fail(
                    "Size of interval value exceeds the maximum representable " ++
                        "size (32bits): {d}..{d}.",
                    .{ e.i, hi },
                );
            }
            _ = frames.pop();
            return vals.append(self.gpa, @max(0, hi - e.i + 1));
        },
        .seq_set => return set_size_seq(self, frames, vals, e, strict_user_set),
        .inf_nat, .inf_int, .inf_real, .inf_string => {
            if (strict_user_set) {
                return self.fail_value(
                    "Attempted to compute the number of elements in the overridden value ",
                    f.s,
                    ".",
                );
            }
            _ = frames.pop();
            return vals.append(self.gpa, null);
        },
        .subset, .k_subset => return set_size_unary(self, frames, vals, e),
        .fcn_set => return set_size_fcn(self, frames, vals, e),
        .cross, .rec_set => return set_size_prod(self, frames, vals, e),
        else => {
            const out: ?i64 = if (e.fin) self.get(try self.elems(f.s)).n else null;
            _ = frames.pop();
            return vals.append(self.gpa, out);
        },
    }
}

fn set_size_seq(
    self: *ValuePool,
    frames: *std.ArrayList(SizeFrame),
    vals: *std.ArrayList(?i64),
    e: Entry,
    strict_user_set: bool,
) Error!void {
    assert(e.tag == .seq_set);
    assert(frames.items.len > 0);
    const f = &frames.items[frames.items.len - 1];
    if (strict_user_set) {
        return self.fail_value(
            "Attempted to compute the number of elements in the overridden value ",
            f.s,
            ".",
        );
    }
    if (e.fin) {
        _ = frames.pop();
        return vals.append(self.gpa, 1);
    }
    if (f.next == 0) {
        f.next = 1;
        return frames.append(self.gpa, .{ .s = e.a });
    }
    const sub = vals.pop().?;
    _ = frames.pop();
    const out: ?i64 = if (sub != null and sub.? == 0) 1 else null;
    return vals.append(self.gpa, out);
}

fn set_size_unary(
    self: *ValuePool,
    frames: *std.ArrayList(SizeFrame),
    vals: *std.ArrayList(?i64),
    e: Entry,
) Error!void {
    assert(e.tag == .subset or e.tag == .k_subset);
    assert(frames.items.len > 0);
    const f = &frames.items[frames.items.len - 1];
    if (f.next == 0) {
        if (e.tag == .k_subset and e.b == 0) {
            _ = frames.pop();
            return vals.append(self.gpa, 1);
        }
        f.next = 1;
        return frames.append(self.gpa, .{ .s = e.a });
    }
    const sub = vals.pop().?;
    _ = frames.pop();
    const out: ?i64 = if (sub) |n| blk: {
        if (e.tag == .k_subset) break :blk binomial(n, e.b);
        break :blk if (n >= 62) std.math.maxInt(i64) else (@as(i64, 1) << @intCast(n));
    } else null;
    return vals.append(self.gpa, out);
}

fn set_size_fcn(
    self: *ValuePool,
    frames: *std.ArrayList(SizeFrame),
    vals: *std.ArrayList(?i64),
    e: Entry,
) Error!void {
    assert(e.tag == .fcn_set);
    const f = &frames.items[frames.items.len - 1];
    if (f.next == 0) {
        f.next = 1;
        return frames.append(self.gpa, .{ .s = e.b });
    }
    if (f.next == 1) {
        const rv = vals.pop().?;
        if (rv != null and rv.? == 1) {
            _ = frames.pop();
            return vals.append(self.gpa, 1);
        }
        if (rv != null and rv.? == 0 and self.is_definitely_nonempty(e.a)) {
            _ = frames.pop();
            return vals.append(self.gpa, 0);
        }
        f.acc = rv orelse -1;
        f.next = 2;
        return frames.append(self.gpa, .{ .s = e.a });
    }
    const dv = vals.pop().?;
    const rv = f.acc;
    _ = frames.pop();
    if (dv != null and dv.? == 0) return vals.append(self.gpa, 1);
    if (rv == 0) return vals.append(self.gpa, if (dv != null) 0 else null);
    if (dv == null or rv < 0) return vals.append(self.gpa, null);
    return vals.append(self.gpa, sat_pow(rv, dv.?));
}

fn set_size_prod(
    self: *ValuePool,
    frames: *std.ArrayList(SizeFrame),
    vals: *std.ArrayList(?i64),
    e: Entry,
) Error!void {
    assert(e.tag == .cross or e.tag == .rec_set);
    const f = &frames.items[frames.items.len - 1];
    if (f.next > 0) {
        if (vals.pop().?) |cv| {
            if (cv == 0) f.has_zero = true else f.acc = sat_mul(f.acc, cv);
        } else {
            f.has_inf = true;
        }
    }
    const off: u32 = if (e.tag == .rec_set) e.n else 0;
    if (f.next < e.n) {
        const child = self.kid(f.s, off + f.next);
        if (!is_set_tag(self.get(child).tag)) {
            _ = frames.pop();
            return vals.append(self.gpa, null);
        }
        f.next += 1;
        return frames.append(self.gpa, .{ .s = child });
    }
    const out: ?i64 = if (f.has_zero) 0 else if (f.has_inf) null else f.acc;
    _ = frames.pop();
    return vals.append(self.gpa, out);
}
