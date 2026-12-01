//! Tier-2 breadth-first model checker over the general evaluator (`eval.ModelEnv`).
//!
//! Semantics follow TLC (and fasttlc's checker): initial states are counted as generated, a
//! state outside the CONSTRAINT is not stored but its invariants are still checked, invariants
//! are checked on every initial state and on every new successor in generation order, and a
//! violation reports the shortest trace (BFS parents) up to the offending state.
//!
//! Stored states are rows of permanent values; everything built while one state is expanded
//! lives in the scratch arena and is dropped before the next one. The search runs on one worker:
//! the evaluator and the value arenas are single-threaded, so `CheckOptions.workers` is accepted
//! but the search does not split across threads.
const std = @import("std");
const assert = std.debug.assert;
const types = @import("types.zig");
const value = @import("value.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");

const ValueId = value.ValueId;
const ModelEnv = eval.ModelEnv;
const Pred = eval.Pred;
const none = value.none;
const no_parent: u32 = std.math.maxInt(u32);

pub const BfsError = error{OutOfMemory};

// ==================================================================== fingerprint set

/// Open-addressing set of 64-bit state fingerprints mapping to state ids (0 marks an empty slot).
pub const FpSet = struct {
    keys: []u64,
    ids: []u32,
    size: u32,
    mask: u64,

    const zero_fp: u64 = 0x9E37_79B9_7F4A_7C15;

    pub fn init(gpa: std.mem.Allocator, cap: u64) BfsError!FpSet {
        assert(std.math.isPowerOfTwo(cap));
        assert(cap >= 16);
        const keys = try gpa.alloc(u64, @intCast(cap));
        errdefer gpa.free(keys);
        const ids = try gpa.alloc(u32, @intCast(cap));
        @memset(keys, 0);
        @memset(ids, 0);
        return .{ .keys = keys, .ids = ids, .size = 0, .mask = cap - 1 };
    }

    pub fn deinit(self: *FpSet, gpa: std.mem.Allocator) void {
        assert(self.size <= self.mask);
        assert(self.keys.len == self.ids.len);
        gpa.free(self.keys);
        gpa.free(self.ids);
        self.* = undefined;
    }

    fn norm(fp: u64) u64 {
        assert(zero_fp != 0);
        const r = if (fp == 0) zero_fp else fp;
        assert(r != 0);
        return r;
    }

    pub fn get(self: *const FpSet, fp0: u64) ?u32 {
        assert(self.keys.len == self.ids.len);
        assert(self.size <= self.mask);
        const fp = norm(fp0);
        var i = fp & self.mask;
        var probes: u64 = 0;
        while (probes <= self.mask) : (probes += 1) {
            const k = self.keys[@intCast(i)];
            if (k == 0) return null;
            if (k == fp) return self.ids[@intCast(i)];
            i = (i + 1) & self.mask;
        }
        unreachable;
    }

    /// The id already stored for `fp`, or null after storing `id`.
    pub fn put(self: *FpSet, gpa: std.mem.Allocator, fp0: u64, id: u32) BfsError!?u32 {
        assert(self.keys.len == self.ids.len);
        assert(self.size <= self.mask);
        if ((@as(u64, self.size) + 1) * 2 >= self.keys.len) try self.grow(gpa);
        const fp = norm(fp0);
        var i = fp & self.mask;
        var probes: u64 = 0;
        while (probes <= self.mask) : (probes += 1) {
            const k = self.keys[@intCast(i)];
            if (k == 0) {
                self.keys[@intCast(i)] = fp;
                self.ids[@intCast(i)] = id;
                self.size += 1;
                return null;
            }
            if (k == fp) return self.ids[@intCast(i)];
            i = (i + 1) & self.mask;
        }
        unreachable;
    }

    fn grow(self: *FpSet, gpa: std.mem.Allocator) BfsError!void {
        assert(self.keys.len == self.ids.len);
        const cap: u64 = @as(u64, self.keys.len) * 2;
        var bigger = try FpSet.init(gpa, cap);
        for (self.keys, self.ids) |k, id| {
            if (k == 0) continue;
            var i = k & bigger.mask;
            while (bigger.keys[@intCast(i)] != 0) i = (i + 1) & bigger.mask;
            bigger.keys[@intCast(i)] = k;
            bigger.ids[@intCast(i)] = id;
        }
        bigger.size = self.size;
        self.deinit(gpa);
        self.* = bigger;
        assert(self.keys.len == cap);
    }
};

// ==================================================================== state fingerprints

fn mix64(x0: u64) u64 {
    const mult_a: u64 = 0xBF58_476D_1CE4_E5B9;
    const mult_b: u64 = 0x94D0_49BB_1331_11EB;
    comptime {
        assert(mult_a & 1 == 1);
        assert(mult_b & 1 == 1);
    }
    var x = x0;
    x ^= x >> 30;
    x *%= mult_a;
    x ^= x >> 27;
    x *%= mult_b;
    return x ^ (x >> 31);
}

fn var_term(i: u32, word: u64) u64 {
    assert(i < std.math.maxInt(u32));
    assert(word != 0);
    return mix64(word ^ ((@as(u64, i) + 1) *% 0x9E37_79B9_7F4A_7C15));
}

fn fp_finish(sum: u64) u64 {
    const salt: u64 = 0x243F_6A88_85A3_08D3;
    comptime assert(salt != 0);
    return mix64(sum ^ salt);
}

// ==================================================================== the checker

const Failure = struct {
    status: types.CheckStatus,
    name: ?[]const u8 = null,
    message: ?[]const u8 = null,
    /// state ids of the trace (the last one may be `trace_extra` instead)
    trace_to: u32 = no_parent,
    /// a successor that is not (or not yet) stored, appended after `trace_to`
    extra_row: ?[]const ValueId = null,
    extra_act: i32 = -1,
    queue_adjust: u64 = 0,
    /// TLC's error code for an evaluation error (`types.eval_code_invariant`), or 0
    eval_code: u16 = 0,
    /// the evaluation error happened on a state outside the model
    eval_nested: bool = false,
};

const PermMap = std.AutoHashMapUnmanaged(u32, u32);
const sym_group_max: usize = 1 << 16;

const Checker = struct {
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    n: u32,
    states: std.ArrayList(ValueId),
    parent: std.ArrayList(u32),
    level: std.ArrayList(u32),
    act: std.ArrayList(i32),
    inits: std.ArrayList(u32),
    fps: FpSet,
    generated: u64,
    init_generated: u64,
    init_distinct: u64,
    depth: u32,
    head: u32,
    outdeg: std.ArrayList(u32),
    record: bool,
    edge_from: std.ArrayList(u32),
    edge_to: std.ArrayList(u32),
    edge_act: std.ArrayList(i32),
    perms: std.ArrayList(PermMap),
    rows: std.ArrayList(ValueId),
    acts: std.ArrayList(u32),
    canon: std.ArrayList(ValueId),

    fn init(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        opts: types.CheckOptions,
        record: bool,
    ) BfsError!Checker {
        assert(env.frozen);
        assert(env.var_count() <= std.math.maxInt(u16));
        return .{
            .gpa = gpa,
            .env = env,
            .opts = opts,
            .n = env.var_count(),
            .states = .empty,
            .parent = .empty,
            .level = .empty,
            .act = .empty,
            .inits = .empty,
            .fps = try FpSet.init(gpa, 1 << 12),
            .generated = 0,
            .init_generated = 0,
            .init_distinct = 0,
            .depth = 0,
            .head = 0,
            .outdeg = .empty,
            .record = record,
            .edge_from = .empty,
            .edge_to = .empty,
            .edge_act = .empty,
            .perms = .empty,
            .rows = .empty,
            .acts = .empty,
            .canon = .empty,
        };
    }

    fn deinit(self: *Checker) void {
        assert(self.parent.items.len == self.act.items.len);
        const gpa = self.gpa;
        assert(self.parent.items.len == self.level.items.len);
        inline for (.{
            &self.states, &self.parent,    &self.level,   &self.act,      &self.inits,
            &self.outdeg, &self.edge_from, &self.edge_to, &self.edge_act, &self.rows,
            &self.acts,   &self.canon,
        }) |list| list.deinit(gpa);
        for (self.perms.items) |*m| m.deinit(gpa);
        self.perms.deinit(gpa);
        self.fps.deinit(gpa);
    }

    fn count(self: *const Checker) u32 {
        assert(self.parent.items.len <= std.math.maxInt(u32));
        assert(self.states.items.len == self.parent.items.len * self.n);
        return @intCast(self.parent.items.len);
    }

    fn row(self: *const Checker, id: u32) []const ValueId {
        assert(self.parent.items.len == self.level.items.len);
        assert(id < self.count());
        const start = @as(usize, id) * self.n;
        return self.states.items[start .. start + self.n];
    }

    fn sync_stats(self: *Checker, lvl: u32) void {
        assert(self.parent.items.len == self.level.items.len);
        const total = self.count();
        assert(self.head <= total);
        const st = &self.env.ctx.stats;
        st.level = lvl;
        st.distinct = total;
        st.generated = @intCast(self.generated);
        st.queue = total - self.head;
        st.diameter = self.depth;
    }

    // ---------------------------------------------------------------- symmetry

    fn perm_key(gpa: std.mem.Allocator, m: *const PermMap) error{OutOfMemory}![]u8 {
        assert(m.count() > 0);
        assert(m.count() < invalid);
        var pairs: std.ArrayList(u64) = .empty;
        defer pairs.deinit(gpa);
        try pairs.ensureTotalCapacity(gpa, m.count());
        var it = m.iterator();
        while (it.next()) |e| {
            const k = e.key_ptr.*;
            const v = e.value_ptr.*;
            assert(k != v);
            pairs.appendAssumeCapacity((@as(u64, k) << 32) | v);
        }
        assert(pairs.items.len == m.count());
        std.mem.sort(u64, pairs.items, {}, std.sort.asc(u64));
        const bytes = try gpa.alloc(u8, pairs.items.len * 8);
        for (pairs.items, 0..) |pair, i| {
            std.mem.writeInt(u64, bytes[i * 8 ..][0..8], pair, .little);
        }
        return bytes;
    }

    fn compose_perm(
        gpa: std.mem.Allocator,
        p: *const PermMap,
        g: *const PermMap,
    ) error{OutOfMemory}!PermMap {
        assert(p.count() > 0);
        assert(g.count() > 0);
        var out: PermMap = .empty;
        errdefer out.deinit(gpa);
        var it_p = p.iterator();
        while (it_p.next()) |e| {
            const a = e.key_ptr.*;
            const b = e.value_ptr.*;
            const t = g.get(b) orelse b;
            if (a != t) try out.put(gpa, a, t);
        }
        var it_g = g.iterator();
        while (it_g.next()) |e| {
            const a = e.key_ptr.*;
            const b = e.value_ptr.*;
            if (!p.contains(a) and a != b) try out.put(gpa, a, b);
        }
        return out;
    }

    fn load_perm(gpa: std.mem.Allocator, env: *ModelEnv, f: ValueId) value.Error!PermMap {
        assert(f != none);
        if (!env.pool.is_fcn_like(f)) return env.pool.fail_value(
            "A symmetry permutation is not a function: ",
            f,
            "",
        );
        var m: PermMap = .empty;
        errdefer m.deinit(gpa);
        var j: u32 = 0;
        while (j < env.pool.fcn_len(f)) : (j += 1) {
            const from = try env.pool.fcn_dom_at(f, j);
            const to = env.pool.fcn_val_at(f, j);
            if (env.pool.tag(from) != .model_v or env.pool.tag(to) != .model_v) continue;
            const a = env.pool.str_of(from);
            const b = env.pool.str_of(to);
            if (a != b) try m.put(gpa, a, b);
        }
        assert(m.count() <= env.pool.fcn_len(f));
        return m;
    }

    fn add_unique_perm(
        self: *Checker,
        seen: *std.StringHashMapUnmanaged(void),
        m0: PermMap,
    ) error{OutOfMemory}!void {
        var m = m0;
        assert(self.perms.items.len <= sym_group_max);
        if (m.count() == 0 or self.perms.items.len >= sym_group_max) {
            m.deinit(self.gpa);
            return;
        }
        assert(m.count() > 0);
        errdefer m.deinit(self.gpa);
        const key = try perm_key(self.gpa, &m);
        errdefer self.gpa.free(key);
        const gop = try seen.getOrPut(self.gpa, key);
        if (gop.found_existing) {
            self.gpa.free(key);
            m.deinit(self.gpa);
            return;
        }
        try self.perms.append(self.gpa, m);
    }

    /// SYMMETRY: closes the generator permutations under composition into the symmetry group.
    fn load_symmetry(self: *Checker) value.Error!void {
        assert(self.parent.items.len == self.level.items.len);
        const p = self.env.symmetry orelse return;
        const env = self.env;
        const set = try env.eval_value(p, null, null);
        const c = try env.pool.elems(set);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer {
            var it = seen.keyIterator();
            while (it.next()) |kp| self.gpa.free(kp.*);
            seen.deinit(self.gpa);
        }
        var k: u32 = 0;
        while (k < env.pool.elem_count(c)) : (k += 1) {
            const m = try load_perm(self.gpa, env, env.pool.elem_at(c, k));
            try self.add_unique_perm(&seen, m);
        }
        const gen_count = self.perms.items.len;
        var i: usize = 0;
        while (i < self.perms.items.len and self.perms.items.len < sym_group_max) : (i += 1) {
            for (0..gen_count) |j| {
                const comp = try compose_perm(
                    self.gpa,
                    &self.perms.items[i],
                    &self.perms.items[j],
                );
                try self.add_unique_perm(&seen, comp);
                if (self.perms.items.len >= sym_group_max) break;
            }
        }
        assert(self.perms.items.len <= sym_group_max);
    }

    /// Applies a model-value permutation to a value (bottom-up with an explicit stack).
    fn permute(
        self: *Checker,
        v0: ValueId,
        perm: *const std.AutoHashMapUnmanaged(u32, u32),
    ) value.Error!ValueId {
        assert(v0 != none);
        var done: std.AutoHashMapUnmanaged(ValueId, ValueId) = .empty;
        defer done.deinit(self.gpa);
        var stack: std.ArrayList(ValueId) = .empty;
        defer stack.deinit(self.gpa);
        try stack.append(self.gpa, v0);
        var guard: u64 = 0;
        while (stack.items.len > 0) : (guard += 1) {
            assert(guard < 1 << 40);
            const x = stack.items[stack.items.len - 1];
            if (done.contains(x)) {
                _ = stack.pop();
                continue;
            }
            const kids = try self.permute_kids(x);
            var pending = false;
            for (kids) |kd| {
                if (!done.contains(kd)) {
                    try stack.append(self.gpa, kd);
                    pending = true;
                }
            }
            if (pending) continue;
            try done.put(self.gpa, x, try self.permute_one(x, perm, &done));
            _ = stack.pop();
        }
        assert(done.contains(v0));
        return done.get(v0).?;
    }

    /// The values `x` is built from, in `canon` (reused buffer).
    fn permute_kids(self: *Checker, x: ValueId) value.Error![]const ValueId {
        assert(x != none);
        const p = &self.env.pool;
        self.canon.clearRetainingCapacity();
        switch (p.tag(x)) {
            .tuple, .record, .fcn => {
                var k: u32 = 0;
                while (k < p.fcn_len(x)) : (k += 1) {
                    if (p.tag(x) == .fcn) try self.canon.append(self.gpa, p.kid(x, k));
                    try self.canon.append(self.gpa, p.fcn_val_at(x, k));
                }
            },
            .bool_v, .int_v, .str_v, .model_v, .interval => {},
            else => if (p.is_set(x)) {
                const c = try p.elems(x);
                var k: u32 = 0;
                while (k < p.elem_count(c)) : (k += 1) try self.canon.append(
                    self.gpa,
                    p.elem_at(c, k),
                );
            },
        }
        assert(self.canon.items.len <= std.math.maxInt(u32));
        return self.canon.items;
    }

    fn permute_one(
        self: *Checker,
        x: ValueId,
        perm: *const std.AutoHashMapUnmanaged(u32, u32),
        done: *std.AutoHashMapUnmanaged(ValueId, ValueId),
    ) value.Error!ValueId {
        assert(x != none);
        assert(self.parent.items.len == self.level.items.len);
        const p = &self.env.pool;
        var a: std.ArrayList(ValueId) = .empty;
        defer a.deinit(self.gpa);
        var b: std.ArrayList(ValueId) = .empty;
        defer b.deinit(self.gpa);
        switch (p.tag(x)) {
            .model_v => return if (perm.get(p.str_of(x))) |to| p.mk_model(to) else x,
            .bool_v, .int_v, .str_v, .interval => return x,
            .tuple, .record, .fcn => {
                var k: u32 = 0;
                while (k < p.fcn_len(x)) : (k += 1) {
                    try a.append(
                        self.gpa,
                        done.get(try p.fcn_dom_at(x, k)) orelse try p.fcn_dom_at(x, k),
                    );
                    try b.append(self.gpa, done.get(p.fcn_val_at(x, k)).?);
                }
                return p.mk_fcn_pairs(a.items, b.items);
            },
            else => {
                const c = try p.elems(x);
                var k: u32 = 0;
                while (k < p.elem_count(c)) : (k += 1) try a.append(
                    self.gpa,
                    done.get(p.elem_at(c, k)).?,
                );
                return p.mk_set(a.items);
            },
        }
    }

    fn weight(self: *const Checker, v: ValueId) u64 {
        assert(self.parent.items.len == self.level.items.len);
        const p = &self.env.pool;
        assert(v != none);
        return switch (p.tag(v)) {
            .tuple, .record, .fcn => p.fcn_len(v),
            .set_enum => p.elem_count(v),
            .bool_v, .int_v, .str_v, .model_v => 0,
            else => std.math.maxInt(u64),
        };
    }

    /// The smallest image of the state under the symmetry permutations (TLC compares variables
    /// cheapest first when there is no VIEW).
    fn canonical(
        self: *Checker,
        base: []const ValueId,
        out: *std.ArrayList(ValueId),
    ) value.Error!void {
        assert(base.len <= std.math.maxInt(u32));
        out.clearRetainingCapacity();
        try out.appendSlice(self.gpa, base);
        var order: std.ArrayList(u32) = .empty;
        defer order.deinit(self.gpa);
        var k: u32 = 0;
        while (k < self.n) : (k += 1) try order.append(self.gpa, k);
        if (self.env.view == null) {
            var i: usize = 1;
            while (i < order.items.len) : (i += 1) {
                const x = order.items[i];
                var j = i;
                while (j > 0 and self.weight(
                    base[order.items[j - 1]],
                ) > self.weight(base[x])) : (j -= 1) order.items[j] = order.items[j - 1];
                order.items[j] = x;
            }
        }
        var cand: std.ArrayList(ValueId) = .empty;
        defer cand.deinit(self.gpa);
        for (self.perms.items) |*perm| {
            cand.clearRetainingCapacity();
            for (base) |v| try cand.append(self.gpa, try self.permute(v, perm));
            if (try self.lex_less(cand.items, out.items, order.items)) {
                out.clearRetainingCapacity();
                try out.appendSlice(self.gpa, cand.items);
            }
        }
        assert(out.items.len == base.len);
    }

    fn lex_less(
        self: *Checker,
        a: []const ValueId,
        b: []const ValueId,
        order: []const u32,
    ) value.Error!bool {
        assert(a.len == b.len);
        for (order) |i| {
            const o = try self.env.pool.value_cmp(a[i], b[i]);
            if (o != .eq) return o == .lt;
        }
        assert(order.len == a.len);
        return false;
    }

    /// The fingerprint of a state: VIEW and SYMMETRY applied, then a sum of one term per variable.
    fn fingerprint(self: *Checker, r: []const ValueId) value.Error!u64 {
        assert(r.len <= std.math.maxInt(u32));
        var input = r;
        var canon: std.ArrayList(ValueId) = .empty;
        defer canon.deinit(self.gpa);
        if (self.perms.items.len > 0) {
            try self.canonical(r, &canon);
            input = canon.items;
        }
        var sum: u64 = 0;
        if (self.env.view) |v| {
            const vv = try self.env.eval_value(v, input, null);
            sum = var_term(0, try self.env.pool.value_fp(vv));
        } else {
            for (input, 0..) |x, i| sum +%= var_term(@intCast(i), try self.env.pool.value_fp(x));
        }
        assert(input.len == self.n);
        return fp_finish(sum);
    }

    // ---------------------------------------------------------------- predicates

    fn all_hold(
        self: *Checker,
        preds: []const Pred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds) |p| {
            if (!try self.env.eval_pred(p, cur, nxt)) return false;
        }
        return true;
    }

    /// The first violated predicate (index), or null.
    fn first_false(
        self: *Checker,
        preds: []const Pred,
        cur: []const ValueId,
        nxt: ?[]const ValueId,
        which: *usize,
    ) value.Error!bool {
        assert(preds.len <= std.math.maxInt(u32));
        assert(cur.len == self.n);
        for (preds, 0..) |p, k| {
            which.* = k;
            if (!try self.env.eval_pred(p, cur, nxt)) return true;
        }
        return false;
    }

    fn store_state(
        self: *Checker,
        r: []const ValueId,
        parent: u32,
        lvl: u32,
        act: i32,
    ) value.Error!u32 {
        assert(r.len <= std.math.maxInt(u32));
        const id = self.count();
        for (r) |v| try self.states.append(self.gpa, try self.env.pool.promote(v));
        try self.parent.append(self.gpa, parent);
        try self.level.append(self.gpa, lvl);
        try self.act.append(self.gpa, act);
        self.depth = @max(self.depth, lvl);
        assert(self.count() == id + 1);
        return id;
    }

    fn promote_row(self: *Checker, r: []const ValueId) value.Error!void {
        assert(r.len <= std.math.maxInt(u32));
        for (r) |v| _ = try self.env.pool.promote(v);
        assert(r.len == self.n);
    }

    // ---------------------------------------------------------------- the search

    fn run(self: *Checker) BfsError!Failure {
        assert(self.parent.items.len == self.level.items.len);
        assert(self.parent.items.len == self.act.items.len);
        if (try self.assumptions()) |f| return f;
        self.load_symmetry() catch |err| return self.eval_failure(
            err,
            "Evaluating the symmetry set failed.\n",
            no_parent,
            null,
            -1,
        );
        if (try self.initial()) |f| return f;
        if (self.env.init_preds.items.len == 0) return .{ .status = .ok };
        if (self.env.actions.items.len == 0) {
            return .{
                .status = .runtime_error,
                .message = try self.gpa.dupe(
                    u8,
                    "No next state actions defined to generate successor states from.",
                ),
            };
        }
        const deadlock = self.opts.check_deadlock and self.env.check_deadlock;
        while (self.head < self.count()) {
            if (self.env.ctx.stop_requested) break;
            const sid = self.head;
            self.head += 1;
            const lvl = self.level.items[sid];
            self.sync_stats(lvl);
            if (try self.expand(sid, lvl)) |f| return f;
            if (self.acts.items.len == 0 and deadlock) {
                return .{
                    .status = .deadlock,
                    .message = try self.gpa.dupe(u8, "Deadlock reached."),
                    .trace_to = sid,
                };
            }
            self.env.reset_scratch();
        }
        self.sync_stats(self.depth);
        return .{ .status = .ok };
    }

    fn assumptions(self: *Checker) BfsError!?Failure {
        assert(self.parent.items.len == self.level.items.len);
        const r = self.env.check_assumptions() catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => unreachable,
        };
        const fa = r orelse return null;
        var at: std.ArrayList(u8) = .empty;
        defer at.deinit(self.gpa);
        self.env.loc_text(fa.node, &at) catch return error.OutOfMemory;
        if (fa.errored) {
            const prefix = try std.fmt.allocPrint(
                self.gpa,
                "Evaluating assumption {s} failed.\n",
                .{at.items},
            );
            defer self.gpa.free(prefix);
            return try self.eval_failure(error.EvalFailed, prefix, no_parent, null, -1);
        }
        assert(!fa.errored);
        const msg = try std.fmt.allocPrint(self.gpa, "Assumption {s} is false.", .{at.items});
        return .{ .status = .assumption, .message = msg };
    }

    /// A failure for an evaluation error (TLC's Assert reports as an assertion failure).
    fn eval_failure(
        self: *Checker,
        err: value.Error,
        prefix: []const u8,
        trace_to: u32,
        extra: ?[]const ValueId,
        extra_act: i32,
    ) BfsError!Failure {
        assert(prefix.len <= std.math.maxInt(u32));
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const env = self.env;
        var msg: std.ArrayList(u8) = .empty;
        errdefer msg.deinit(self.gpa);
        try msg.appendSlice(self.gpa, prefix);
        try msg.appendSlice(self.gpa, env.error_text());
        if (env.err_node != intern.invalid_id) {
            try msg.appendSlice(self.gpa, "\n(evaluating the expression at ");
            env.loc_text(env.err_node, &msg) catch return error.OutOfMemory;
            try msg.append(self.gpa, ')');
        }
        const status: types.CheckStatus = if (env.ctx.assert_failed) .assertion else .runtime_error;
        assert(msg.items.len >= prefix.len);
        return .{
            .status = status,
            .message = try msg.toOwnedSlice(self.gpa),
            .trace_to = trace_to,
            .extra_row = extra,
            .extra_act = extra_act,
        };
    }

    /// TLC's EC 2111 for an invariant whose evaluation failed on state `at.t`: exit 76, or 75
    /// (with the nested expressions) when the state is outside the model.
    fn invariant_failure(
        self: *Checker,
        err: value.Error,
        p: Pred,
        at: Succ,
        in_model: bool,
    ) BfsError!Failure {
        assert(p.node != invalid);
        assert(at.t.len == self.n);
        if (err == error.OutOfMemory) return error.OutOfMemory;
        const prefix = try std.fmt.allocPrint(
            self.gpa,
            "Evaluating invariant {s} failed.\n",
            .{self.env.name_text(p.name)},
        );
        defer self.gpa.free(prefix);
        var f = try self.eval_failure(err, prefix, at.sid, at.t, at.ai);
        if (f.status != .runtime_error) return f;
        f.eval_code = types.eval_code_invariant;
        f.eval_nested = !in_model;
        // A successor in the model was stored but is not on the queue yet.
        f.queue_adjust = @intFromBool(in_model and at.ai >= 0);
        return f;
    }

    fn initial(self: *Checker) BfsError!?Failure {
        assert(self.parent.items.len == self.level.items.len);
        self.rows.clearRetainingCapacity();
        self.env.eval_init(&self.rows) catch |err| return try self.eval_failure(
            err,
            "",
            no_parent,
            null,
            -1,
        );
        const n = self.n;
        assert(self.rows.items.len % @max(n, 1) == 0);
        const total = if (n == 0) 0 else self.rows.items.len / n;
        var k: usize = 0;
        while (k < total) : (k += 1) {
            const r = self.rows.items[k * n .. (k + 1) * n];
            self.generated += 1;
            self.init_generated += 1;
            if (self.depth == 0) self.depth = 1;
            self.sync_stats(1);
            if (try self.initial_one(r)) |f| return f;
        }
        self.env.reset_scratch();
        return null;
    }

    fn initial_one(self: *Checker, r: []const ValueId) BfsError!?Failure {
        assert(r.len <= std.math.maxInt(u32));
        assert(self.parent.items.len == self.level.items.len);
        const env = self.env;
        var unseen = true;
        var id: u32 = no_parent;
        const in_model = self.all_hold(
            env.constraints.items,
            r,
            null,
        ) catch |err| return try self.eval_failure(err, "", no_parent, r, -1);
        if (in_model) {
            const fp = self.fingerprint(r) catch |err| return try self.eval_failure(
                err,
                "",
                no_parent,
                r,
                -1,
            );
            if (try self.fps.put(self.gpa, fp, self.count())) |existing| {
                unseen = false;
                id = existing;
            } else {
                id = self.store_state(r, no_parent, 1, -1) catch |err| {
                    return try self.eval_failure(err, "", no_parent, r, -1);
                };
                try self.inits.append(self.gpa, id);
                self.init_distinct += 1;
            }
        }
        if (!unseen) return null;
        var which: usize = 0;
        const bad = self.first_false(env.invariants.items, r, null, &which) catch |err| {
            const p = env.invariants.items[which];
            const at: Succ = .{ .sid = no_parent, .lvl = 1, .s = r, .t = r, .ai = -1 };
            // TLC reports an initial state without the nested expressions (exit 76).
            return try self.invariant_failure(err, p, at, true);
        };
        if (bad) return try self.violation(.invariant, env.invariants.items[which], id, r, -1, 0);
        const bad_p = self.first_false(env.implied_inits.items, r, null, &which) catch |err| {
            return try self.eval_failure(err, "Evaluating a property failed.\n", no_parent, r, -1);
        };
        if (bad_p) return try self.violation(
            .property,
            env.implied_inits.items[which],
            id,
            r,
            -1,
            0,
        );
        return null;
    }

    fn violation(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        id: u32,
        r: []const ValueId,
        act: i32,
        adjust: u64,
    ) BfsError!Failure {
        assert(p.node != invalid);
        const name = try self.gpa.dupe(u8, self.env.name_text(p.name));
        errdefer self.gpa.free(name);
        const what: []const u8 = switch (status) {
            .invariant => "Invariant",
            .action_property => "Action property",
            else => "Property",
        };
        const msg = try std.fmt.allocPrint(self.gpa, "{s} {s} is violated.", .{ what, name });
        assert(msg.len > 0);
        if (id != no_parent) return .{
            .status = status,
            .name = name,
            .message = msg,
            .trace_to = id,
            .queue_adjust = adjust,
        };
        return .{
            .status = status,
            .name = name,
            .message = msg,
            .extra_row = r,
            .extra_act = act,
            .queue_adjust = adjust,
        };
    }

    /// Generates and checks the successors of state `sid` (at level `lvl`).
    fn expand(self: *Checker, sid: u32, lvl: u32) BfsError!?Failure {
        assert(sid < self.count());
        const n = self.n;
        self.rows.clearRetainingCapacity();
        self.acts.clearRetainingCapacity();
        const cur = try self.gpa.dupe(ValueId, self.row(sid));
        defer self.gpa.free(cur);
        self.env.eval_next(
            cur,
            &self.rows,
            &self.acts,
        ) catch |err| return try self.eval_failure(err, "", sid, null, -1);
        var fresh: u32 = 0;
        var k: usize = 0;
        while (k < self.acts.items.len) : (k += 1) {
            const t = self.rows.items[k * n .. (k + 1) * n];
            const ai: i32 = @intCast(self.acts.items[k]);
            self.generated += 1;
            if (try self.successor(sid, lvl, cur, t, ai, &fresh)) |f| return f;
        }
        try self.outdeg.append(self.gpa, fresh);
        assert(self.outdeg.items.len == self.head);
        return null;
    }

    /// One generated successor `t` (by action `ai`) of state `sid` (`s`, at level `lvl`).
    const Succ = struct {
        sid: u32,
        lvl: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
    };

    fn successor(
        self: *Checker,
        sid: u32,
        lvl: u32,
        s: []const ValueId,
        t: []const ValueId,
        ai: i32,
        fresh: *u32,
    ) BfsError!?Failure {
        assert(sid < self.count());
        assert(lvl >= 1);
        const x: Succ = .{ .sid = sid, .lvl = lvl, .s = s, .t = t, .ai = ai };
        const env = self.env;
        self.sync_stats(lvl + 1);
        var in_model = self.all_hold(env.constraints.items, t, null) catch |err| {
            return try self.eval_failure(err, "", sid, t, ai);
        };
        self.sync_stats(lvl);
        if (in_model) in_model = self.all_hold(env.action_constraints.items, s, t) catch |err| {
            return try self.eval_failure(err, "", sid, t, ai);
        };
        self.sync_stats(lvl + 1);
        var unseen = true;
        var id: u32 = no_parent;
        if (in_model) {
            const fp = self.fingerprint(t) catch |err| return try self.eval_failure(
                err,
                "",
                sid,
                t,
                ai,
            );
            if (try self.fps.put(self.gpa, fp, self.count())) |existing| {
                unseen = false;
                id = existing;
            } else {
                id = self.store_state(t, sid, lvl + 1, ai) catch |err| {
                    return try self.eval_failure(err, "", sid, t, ai);
                };
                fresh.* += 1;
            }
            if (self.record) try self.add_edge(sid, id, ai);
        }
        return self.successor_checks(x, id, in_model, unseen);
    }

    /// Invariants on a successor not seen before (also outside the constraint), then the
    /// action properties on the step.
    fn successor_checks(
        self: *Checker,
        x: Succ,
        id: u32,
        in_model: bool,
        unseen: bool,
    ) BfsError!?Failure {
        assert(x.sid < self.count());
        assert(id == no_parent or id < self.count());
        const env = self.env;
        var which: usize = 0;
        if (unseen) {
            const bad = self.first_false(env.invariants.items, x.t, null, &which) catch |err| {
                const p = env.invariants.items[which];
                return try self.invariant_failure(err, p, x, in_model);
            };
            const inv = env.invariants.items;
            if (bad) return try self.violation_at(
                .invariant,
                inv[which],
                x.sid,
                id,
                x.t,
                x.ai,
                in_model,
            );
        }
        self.sync_stats(x.lvl);
        const bad = self.first_false(env.implied_actions.items, x.s, x.t, &which) catch |err| {
            const what = "Evaluating an action property failed.\n";
            return try self.eval_failure(err, what, x.sid, x.t, x.ai);
        };
        if (!bad) return null;
        const p = env.implied_actions.items[which];
        return try self.violation_at(
            .action_property,
            p,
            x.sid,
            id,
            x.t,
            x.ai,
            in_model and unseen,
        );
    }

    /// A violation found on successor `t` of `sid`: the trace ends with `t`.
    fn violation_at(
        self: *Checker,
        status: types.CheckStatus,
        p: Pred,
        sid: u32,
        id: u32,
        t: []const ValueId,
        ai: i32,
        adjust: bool,
    ) BfsError!Failure {
        var f = try self.violation(status, p, no_parent, t, ai, @intFromBool(adjust));
        f.trace_to = sid;
        f.extra_row = t;
        f.extra_act = ai;
        assert(f.extra_row != null);
        assert(id == no_parent or id < self.count());
        return f;
    }

    fn add_edge(self: *Checker, from: u32, to: u32, ai: i32) BfsError!void {
        assert(from < self.count());
        assert(to < self.count());
        try self.edge_from.append(self.gpa, from);
        try self.edge_to.append(self.gpa, to);
        try self.edge_act.append(self.gpa, ai);
    }

    // ---------------------------------------------------------------- results

    fn outdegree(self: *Checker) BfsError!types.OutdegreeStats {
        assert(self.parent.items.len == self.level.items.len);
        if (self.outdeg.items.len == 0) return .{};
        const d = try self.gpa.dupe(u32, self.outdeg.items);
        defer self.gpa.free(d);
        std.mem.sort(u32, d, {}, std.sort.asc(u32));
        var sum: u64 = 0;
        for (d) |x| sum += x;
        const len: u64 = d.len;
        const avg: u32 = @intCast((sum * 2 + len) / (2 * len));
        const p_idx = @min((len * 95 + 99) / 100, len) - 1;
        assert(p_idx < len);
        return .{ .min = d[0], .avg = avg, .p95 = d[@intCast(p_idx)], .max = d[d.len - 1] };
    }

    fn result(self: *Checker, f: Failure) BfsError!types.CheckResult {
        assert(self.parent.items.len == self.level.items.len);
        const queue: u64 = self.count() - @min(self.head, self.count());
        var r: types.CheckResult = .{
            .status = f.status,
            .violated_name = f.name,
            .message = f.message,
            .generated = self.generated,
            .distinct = self.count(),
            .queue = queue -| f.queue_adjust,
            .depth = self.depth,
            .init_generated = self.init_generated,
            .init_distinct = self.init_distinct,
            .outdegree = try self.outdegree(),
            .eval_code = f.eval_code,
            .eval_nested = f.eval_nested,
        };
        if (f.trace_to != no_parent or f.extra_row != null) r.trace_text = try self.trace_text(f);
        assert(r.distinct == self.count());
        return r;
    }

    fn trace_text(self: *Checker, f: Failure) BfsError![]const u8 {
        assert(self.parent.items.len == self.level.items.len);
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(self.gpa);
        var i = f.trace_to;
        while (i != no_parent) : (i = self.parent.items[i]) try ids.append(self.gpa, i);
        std.mem.reverse(u32, ids.items);
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        const total = ids.items.len + @intFromBool(f.extra_row != null);
        for (ids.items, 0..) |sid, k| {
            const next_row: ?[]const ValueId = if (k + 1 < ids.items.len)
                self.row(ids.items[k + 1])
            else
                f.extra_row;
            try self.trace_state(&out, k + 1, self.act.items[sid], self.row(sid), next_row);
        }
        if (f.extra_row) |t| try self.trace_state(&out, total, f.extra_act, t, null);
        assert(total >= 1);
        return out.toOwnedSlice(self.gpa);
    }

    fn trace_state(
        self: *Checker,
        out: *std.ArrayList(u8),
        num: usize,
        act: i32,
        r: []const ValueId,
        nxt: ?[]const ValueId,
    ) BfsError!void {
        assert(num >= 1);
        assert(r.len == self.n);
        const env = self.env;
        if (num > 1) try out.append(self.gpa, '\n');
        try out.print(self.gpa, "State {d}: ", .{num});
        if (act < 0) {
            try out.appendSlice(self.gpa, "<Initial predicate>\n");
        } else {
            const a = env.actions.items[@intCast(act)];
            try out.print(self.gpa, "<{s}{s} ", .{ env.name_text(a.name), env.action_params(a) });
            env.loc_text(a.node, out) catch return error.OutOfMemory;
            try out.appendSlice(self.gpa, ">\n");
        }
        if (env.alias) |al| {
            if (self.alias_text(out, al, r, nxt)) {
                return;
            } else |err| if (err == error.OutOfMemory) return error.OutOfMemory;
        }
        for (env.vars.items, 0..) |v, k| {
            if (self.n > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(v)});
            env.pool.format_value(r[k], out) catch return error.OutOfMemory;
            try out.append(self.gpa, '\n');
        }
        assert(out.items.len > 0);
    }

    /// With an ALIAS, a trace state prints the fields of the alias record instead.
    fn alias_text(
        self: *Checker,
        out: *std.ArrayList(u8),
        al: Pred,
        r: []const ValueId,
        nxt: ?[]const ValueId,
    ) value.Error!void {
        assert(r.len == self.n);
        const env = self.env;
        const rec = try env.eval_value(al, r, nxt orelse r);
        const p = &env.pool;
        if (p.tag(rec) != .record) return p.fail_value("The ALIAS is not a record: ", rec, "");
        var k: u32 = 0;
        while (k < p.fcn_len(rec)) : (k += 1) {
            if (p.fcn_len(rec) > 1) try out.appendSlice(self.gpa, "/\\ ");
            try out.print(self.gpa, "{s} = ", .{env.name_text(p.kid(rec, k))});
            try p.format_value(p.fcn_val_at(rec, k), out);
            try out.append(self.gpa, '\n');
        }
        assert(k == p.fcn_len(rec));
    }

    fn build_graph(self: *Checker, g: *types.CsrGraph) BfsError!void {
        assert(self.parent.items.len == self.level.items.len);
        const n = self.count();
        if (n == 0) {
            g.* = types.CsrGraph.init_empty();
            return;
        }
        const e: u32 = @intCast(self.edge_to.items.len);
        const init_indices = try self.gpa.dupe(u32, self.inits.items);
        errdefer self.gpa.free(init_indices);
        const offsets = try self.gpa.alloc(u32, n + 1);
        errdefer self.gpa.free(offsets);
        const edges = try self.gpa.dupe(u32, self.edge_to.items);
        errdefer self.gpa.free(edges);
        const edge_acts = try self.gpa.dupe(i32, self.edge_act.items);
        errdefer self.gpa.free(edge_acts);
        const parent = try self.gpa.dupe(u32, self.parent.items);
        errdefer self.gpa.free(parent);
        const level = try self.gpa.dupe(u32, self.level.items);
        errdefer self.gpa.free(level);
        const in_act = try self.gpa.dupe(i32, self.act.items);
        var graph: types.CsrGraph = .{
            .state_count = n,
            .init_indices = init_indices,
            .offsets = offsets,
            .edges = edges,
            .edge_acts = edge_acts,
            .parent = parent,
            .level = level,
            .in_act = in_act,
        };
        @memset(graph.offsets, 0);
        for (self.edge_from.items) |from| graph.offsets[from + 1] += 1;
        var k: u32 = 0;
        while (k < n) : (k += 1) graph.offsets[k + 1] += graph.offsets[k];
        assert(graph.offsets[n] == e);
        graph.validate();
        g.* = graph;
    }
};

/// Runs the general breadth-first search. Evaluation errors are reported in the result (status
/// `runtime_error` or `assertion`); only running out of memory is returned as an error.
/// With `graph`, the reachable state graph is also returned (in-model edges, in generation order).
pub fn run_general_bfs(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
) BfsError!types.CheckResult {
    assert(env.frozen);
    assert(opts.workers >= 1);
    return run_general_bfs_with_rows(gpa, env, opts, graph, null);
}

/// `run_general_bfs`, and with `out_rows` the stored state rows (`var_count` permanent values
/// per state, state `k` at `k * var_count`; the states of `graph`) are appended to it, so the
/// temporal check needs no second expansion.
pub fn run_general_bfs_with_rows(
    gpa: std.mem.Allocator,
    env: *ModelEnv,
    opts: types.CheckOptions,
    graph: ?*types.CsrGraph,
    out_rows: ?*std.ArrayList(ValueId),
) BfsError!types.CheckResult {
    assert(env.frozen);
    if (out_rows) |rows| assert(rows.items.len == 0);
    var ck = try Checker.init(gpa, env, opts, opts.record_graph or graph != null);
    defer ck.deinit();
    const f = try ck.run();
    var r = try ck.result(f);
    errdefer r.deinit(gpa);
    r.used_bitpack = false;
    if (graph) |g| try ck.build_graph(g);
    if (out_rows) |rows| {
        // Stored rows are promoted (permanent), so they outlive the scratch resets below.
        try rows.appendSlice(gpa, ck.states.items);
        assert(rows.items.len == @as(usize, ck.count()) * ck.n);
    }
    if (env.frozen and env.drivers.items.len == 0) env.reset_scratch();
    assert(r.generated >= r.distinct or r.status != .ok);
    return r;
}

// ==================================================================== tests

const testing = std.testing;
const ast = @import("ast.zig");
const TestBuilder = eval.TestBuilder;
const invalid = intern.invalid_id;

const Model = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: ModelEnv,
    started: bool,

    fn init(self: *Model) !TestBuilder {
        try self.strings.init_in_place(testing.allocator);
        ast.AstStore.init_in_place(&self.store);
        ast.CfgSpec.init_in_place(&self.cfg);
        self.started = false;
        assert(!self.strings.read_only);
        assert(self.store.nodes.items.len == 0);
        return .{ .gpa = testing.allocator, .strings = &self.strings, .store = &self.store };
    }

    fn start(self: *Model, root: ast.ModuleId) !void {
        assert(root < self.store.modules.items.len);
        assert(!self.started);
        self.env.init_in_place(
            testing.allocator,
            &self.strings,
            &self.store,
            root,
            &self.cfg,
        ) catch |err| {
            std.debug.print("setup failed: {s}\n", .{self.env.pool.error_text()});
            return err;
        };
        self.started = true;
    }

    fn deinit(self: *Model) void {
        assert(self.store.nodes.items.len == self.store.locs.items.len);
        if (self.started) {
            assert(self.env.frozen);
            self.env.deinit();
        }
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
    }

    fn check(self: *Model, opts: types.CheckOptions) !types.CheckResult {
        assert(self.started);
        assert(self.env.frozen);
        return run_general_bfs(testing.allocator, &self.env, opts, null);
    }
};

fn fcn_apply(b: TestBuilder, f: ast.NodeId, arg: ast.NodeId) ast.NodeId {
    assert(f != invalid);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    return b.n(.{ .fcn_apply = .{ .fcn = f, .args = b.nodes(&.{arg}) } });
}

/// Load(c) and Save(c) of the Store model.
fn store_actions(b: TestBuilder) [2]ast.DefId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(b.store.defs.items.len < invalid);
    const load = b.def("Load", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("load") }),
        b.op(.eq, &.{ b.primed("read"), b.except1(b.id("read"), &.{b.id("c")}, b.id("memory")) }),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("save")) }),
            b.op(.unchanged, &.{b.id("memory")}),
        }),
    }));
    const save = b.def("Save", &.{"c"}, b.op(.conj_list, &.{
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("save") }),
        b.op(
            .eq,
            &.{
                b.primed("memory"),
                b.op(.add, &.{ fcn_apply(b, b.id("read"), b.id("c")), b.int(1) }),
            },
        ),
        b.op(.and_op, &.{
            b.op(.eq, &.{ b.primed("pc"), b.except1(b.id("pc"), &.{b.id("c")}, b.str("done")) }),
            b.op(.unchanged, &.{b.id("read")}),
        }),
    }));
    return .{ load, save };
}

/// fasttlc's examples/Store.tla: two concurrent load/save calls lose an update.
fn build_store(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(m.cfg.invariants.items.len == 0);
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    const calls = b.def("Calls", &.{}, b.op(.set_enum, &.{ b.str("a"), b.str("b") }));
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.eq, &.{ b.id("memory"), b.int(0) }),
        b.op(.eq, &.{ b.id("read"), b.fcn("c", b.id("Calls"), b.int(0)) }),
        b.op(.eq, &.{ b.id("pc"), b.fcn("c", b.id("Calls"), b.str("load")) }),
    }));
    const load, const save = store_actions(b);
    const next = b.def("Next", &.{}, b.quant(false, "c", b.id("Calls"), b.op(.or_op, &.{
        b.app("Load", &.{b.id("c")}),
        b.app("Save", &.{b.id("c")}),
    })));
    const all_done = b.quant(
        true,
        "c",
        b.id("Calls"),
        b.op(.eq, &.{ fcn_apply(b, b.id("pc"), b.id("c")), b.str("done") }),
    );
    const inv = b.def(
        "NoLostUpdates",
        &.{},
        b.op(.imp, &.{ all_done, b.op(.eq, &.{ b.id("memory"), b.int(2) }) }),
    );
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.invariants.append(testing.allocator, b.s("NoLostUpdates"));
    m.cfg.check_deadlock = false;
    return b.module(
        "Store",
        &.{"Naturals"},
        &.{ "memory", "read", "pc" },
        &.{},
        &.{ calls, init, load, save, next, inv },
    );
}

test "FpSet stores, finds and grows" {
    var s = try FpSet.init(testing.allocator, 16);
    defer s.deinit(testing.allocator);
    var k: u32 = 0;
    while (k < 1000) : (k += 1) try testing.expectEqual(
        @as(?u32, null),
        try s.put(testing.allocator, mix64(k + 1), k),
    );
    try testing.expectEqual(@as(?u32, 7), try s.put(testing.allocator, mix64(8), 99));
    try testing.expectEqual(@as(?u32, 999), s.get(mix64(1000)));
    try testing.expectEqual(@as(?u32, null), s.get(mix64(5000)));
    try testing.expectEqual(@as(?u32, null), try s.put(testing.allocator, 0, 1));
    try testing.expectEqual(@as(?u32, 1), s.get(0));
}

test "Store: lost update found with 13 generated, 12 distinct, depth 5" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_store(b, &m);
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqualStrings("NoLostUpdates", r.violated_name.?);
    try testing.expectEqual(@as(u64, 13), r.generated);
    try testing.expectEqual(@as(u64, 12), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 3), r.queue);
    try testing.expectEqual(@as(u64, 1), r.init_generated);
    const want =
        \\State 1: <Initial predicate>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "load", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 2: <Load("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "load"]
        \\/\ memory = 0
        \\
        \\State 3: <Load("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "save", b |-> "save"]
        \\/\ memory = 0
        \\
        \\State 4: <Save("a") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "save"]
        \\/\ memory = 1
        \\
        \\State 5: <Save("b") line 0, col 0 to line 0, col 0 of module Store>
        \\/\ read = [a |-> 0, b |-> 0]
        \\/\ pc = [a |-> "done", b |-> "done"]
        \\/\ memory = 1
        \\
    ;
    try testing.expectEqualStrings(want, r.trace_text.?);
}

test "Store without the invariant: full state space, deadlock, outdegree, graph" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_store(b, &m);
    m.cfg.invariants.clearRetainingCapacity();
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // fasttlc: 15 generated, 13 distinct, depth 5, outdegree avg 1 (min 0, max 2, p95 2)
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 15), r.generated);
    try testing.expectEqual(@as(u64, 13), r.distinct);
    try testing.expectEqual(@as(u32, 5), r.depth);
    try testing.expectEqual(@as(u64, 0), r.queue);
    try testing.expectEqual(
        types.OutdegreeStats{ .min = 0, .avg = 1, .p95 = 2, .max = 2 },
        r.outdegree,
    );
    m.env.check_deadlock = true;
    var g = types.CsrGraph.init_empty();
    defer g.deinit(testing.allocator);
    var r2 = try run_general_bfs(testing.allocator, &m.env, .{}, &g);
    defer r2.deinit(testing.allocator);
    // fasttlc: deadlock after Load("a"), Save("a"), Load("b"), Save("b"); 15 / 13, 2 on queue
    try testing.expectEqual(types.CheckStatus.deadlock, r2.status);
    try testing.expectEqual(@as(u64, 15), r2.generated);
    try testing.expectEqual(@as(u64, 13), r2.distinct);
    try testing.expectEqual(@as(u64, 2), r2.queue);
    try testing.expectEqual(r2.distinct, g.state_count);
    const tr = r2.trace_text.?;
    const order = [_][]const u8{ "<Load(\"a\")", "<Save(\"a\")", "<Load(\"b\")", "<Save(\"b\")" };
    var at: usize = 0;
    for (order) |needle| {
        const i = std.mem.indexOfPos(u8, tr, at, needle) orelse return error.TestUnexpectedResult;
        at = i + needle.len;
    }
}

test "CONSTRAINT bounds the search but invariants still see rejected states" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(.eq, &.{ b.primed("x"), b.op(.add, &.{ b.id("x"), b.int(1) }) }),
    );
    const cons = b.def("Small", &.{}, b.op(.lt, &.{ b.id("x"), b.int(3) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(4) }));
    const root = b.module("C", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next, cons, inv });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.constraints.append(testing.allocator, b.s("Small"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored; x = 3 is generated from 2 but outside the constraint
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    try testing.expectEqual(@as(u64, 4), r.generated);
    m.cfg.invariants.clearRetainingCapacity();
    m.env.invariants.items[0].node = b.op(.lt, &.{ b.id("x"), b.int(3) });
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.invariant, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.generated);
}

test "runtime errors and assertion failures carry a trace" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(1) }));
    const next = b.def(
        "Next",
        &.{},
        b.op(
            .eq,
            &.{
                b.primed("x"),
                b.op(.div_floor, &.{ b.int(1), b.op(.sub, &.{ b.id("x"), b.int(1) }) }),
            },
        ),
    );
    const root = b.module("E", &.{"Naturals"}, &.{"x"}, &.{}, &.{ init, next });
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.runtime_error, r.status);
    try testing.expect(
        std.mem.indexOf(u8, r.message.?, "The second argument of \\div is 0.") != null,
    );
    try testing.expect(
        std.mem.startsWith(u8, r.trace_text.?, "State 1: <Initial predicate>\nx = 1\n"),
    );
}

/// s grows by one model value of P per step (SPECIFICATION, CONSTANT P = {p1, p2, p3}).
fn build_sym(b: TestBuilder, m: *Model) !ast.ModuleId {
    assert(b.store.nodes.items.len == b.store.locs.items.len);
    assert(m.cfg.constants.items.len == 0);
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("s"), b.op(.set_enum, &.{}) }));
    const grow = b.op(.and_op, &.{
        b.op(.not_in_set, &.{ b.id("p"), b.id("s") }),
        b.op(.eq, &.{ b.primed("s"), b.op(.cup, &.{ b.id("s"), b.op(.set_enum, &.{b.id("p")}) }) }),
    });
    const next = b.def("Next", &.{}, b.quant(false, "p", b.id("P"), grow));
    const spec = b.def("Spec", &.{}, b.op(.and_op, &.{
        b.id("Init"),
        b.op(.always, &.{b.op(.box_act, &.{ b.id("Next"), b.id("s") })}),
    }));
    const perms = b.def("Perms", &.{}, b.app("Permutations", &.{b.id("P")}));
    const view = b.def("View", &.{}, b.app("Cardinality", &.{b.id("s")}));
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for ([_][]const u8{ "p1", "p2", "p3" }) |name| {
        try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(name) });
    }
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s("P"),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = 3 },
    });
    m.cfg.spec_name = b.s("Spec");
    m.cfg.check_deadlock = false;
    const ds = &.{ init, next, spec, perms, view };
    return b.module("Sym", &.{ "Naturals", "FiniteSets", "TLC" }, &.{"s"}, &.{"P"}, ds);
}

const SymVariant = enum { plain, symmetry, view };

fn expect_sym(variant: SymVariant, generated: u64, distinct: u64) !void {
    assert(generated >= distinct);
    assert(distinct > 0);
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const root = try build_sym(b, &m);
    if (variant == .symmetry) m.cfg.symmetry = b.s("Perms");
    if (variant == .view) m.cfg.view = b.s("View");
    try m.start(root);
    var r = try m.check(.{});
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(generated, r.generated);
    try testing.expectEqual(distinct, r.distinct);
    try testing.expectEqual(@as(u32, 4), r.depth);
    try testing.expectEqual(@as(u64, 1), r.init_distinct);
}

test "SPECIFICATION, model-value constants, SYMMETRY and VIEW match fasttlc" {
    // fasttlc: 13 generated / 8 distinct / depth 4; with SYMMETRY or VIEW: 7 / 4 / 4
    try expect_sym(.plain, 13, 8);
    try expect_sym(.symmetry, 7, 4);
    try expect_sym(.view, 7, 4);
}

test "ACTION_CONSTRAINT prunes steps and ALIAS rewrites the trace" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    const init = b.def("Init", &.{}, b.op(.eq, &.{ b.id("x"), b.int(0) }));
    const step = b.op(.add, &.{ b.id("x"), b.int(1) });
    const next = b.def("Next", &.{}, b.op(.eq, &.{ b.primed("x"), step }));
    const small = b.def("SmallStep", &.{}, b.op(.lt, &.{ b.primed("x"), b.int(4) }));
    const inv = b.def("Inv", &.{}, b.op(.lt, &.{ b.id("x"), b.int(2) }));
    const field_list = [_]ast.FieldNode{
        .{ .name = b.s("x"), .node = b.id("x") },
        .{ .name = b.s("nx"), .node = b.primed("x") },
    };
    const nodes = &m.store.field_nodes;
    const fields = try ast.AstStore.add_slice(ast.FieldNode, nodes, testing.allocator, &field_list);
    const alias = b.def("Alias", &.{}, b.n(.{ .record = fields }));
    const ds = &.{ init, next, small, inv, alias };
    const root = b.module("A", &.{"Naturals"}, &.{"x"}, &.{}, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    try m.cfg.action_constraints.append(testing.allocator, b.s("SmallStep"));
    try m.cfg.invariants.append(testing.allocator, b.s("Inv"));
    m.cfg.alias = b.s("Alias");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    // x = 0, 1, 2 are stored before Inv fails on x = 2 (generated 3)
    try testing.expectEqual(types.CheckStatus.invariant, r.status);
    try testing.expectEqual(@as(u64, 3), r.generated);
    try testing.expectEqual(@as(u64, 3), r.distinct);
    const want_tail = "State 3: <Next line 0, col 0 to line 0, col 0 of module A>\n" ++
        "/\\ x = 2\n/\\ nx = 2\n";
    try testing.expect(std.mem.endsWith(u8, r.trace_text.?, want_tail));
    try testing.expect(std.mem.indexOf(u8, r.trace_text.?, "/\\ x = 0\n/\\ nx = 1\n") != null);
    m.env.invariants.clearRetainingCapacity();
    var r2 = try m.check(.{ .check_deadlock = false });
    defer r2.deinit(testing.allocator);
    // 0 -> 1 -> 2 -> 3 stored; the step 3 -> 4 is generated but cut by the action constraint
    try testing.expectEqual(types.CheckStatus.ok, r2.status);
    try testing.expectEqual(@as(u64, 4), r2.distinct);
    try testing.expectEqual(@as(u64, 5), r2.generated);
}

fn add_model_set(b: TestBuilder, m: *Model, cname: []const u8, vals: []const []const u8) !void {
    assert(cname.len > 0);
    assert(vals.len > 0);
    const start: u32 = @intCast(m.cfg.const_items.items.len);
    for (vals) |v| try m.cfg.const_items.append(testing.allocator, .{ .model_val = b.s(v) });
    try m.cfg.constants.append(testing.allocator, .{
        .name = b.s(cname),
        .module_name = invalid,
        .kind = .set_vals,
        .items = .{ .start = start, .len = @intCast(vals.len) },
    });
}

test "SYMMETRY closes Permutations(N) \\cup Permutations(D) under composition" {
    var m: Model = undefined;
    const b = try m.init();
    defer m.deinit();
    try add_model_set(b, &m, "N", &.{ "n1", "n2" });
    try add_model_set(b, &m, "D", &.{ "d1", "d2" });
    const init = b.def("Init", &.{}, b.op(.and_op, &.{
        b.op(.in_set, &.{ b.id("x"), b.id("N") }),
        b.op(.in_set, &.{ b.id("y"), b.id("D") }),
    }));
    const unch = b.op(.tuple, &.{ b.id("x"), b.id("y") });
    const next = b.def("Next", &.{}, b.op(.unchanged, &.{unch}));
    const sym = b.def("Sym", &.{}, b.op(.cup, &.{
        b.app("Permutations", &.{b.id("N")}),
        b.app("Permutations", &.{b.id("D")}),
    }));
    const ds = &.{ init, next, sym };
    const root = b.module("SymUnion", &.{"TLC"}, &.{ "x", "y" }, &.{ "N", "D" }, ds);
    m.cfg.init_name = b.s("Init");
    m.cfg.next_name = b.s("Next");
    m.cfg.symmetry = b.s("Sym");
    try m.start(root);
    var r = try m.check(.{ .check_deadlock = false });
    defer r.deinit(testing.allocator);
    try testing.expectEqual(types.CheckStatus.ok, r.status);
    try testing.expectEqual(@as(u64, 1), r.distinct);
    try testing.expectEqual(@as(u64, 5), r.generated);
}
