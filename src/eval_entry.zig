//! Driver solutions and the public entry points (init / next / assumptions).
//! Part of `ModelEnv` (`eval.zig`), bound back as methods. No function in this file calls
//! itself, directly or through another.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const et = @import("eval_types.zig");
const ev_core = @import("eval.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const value = @import("value.zig");
const ValueId = value.ValueId;
const Error = value.Error;
const NodeId = ast.NodeId;
const ModuleId = ast.ModuleId;
const AstStore = ast.AstStore;
const invalid = intern.invalid_id;
const none = value.none;
const binder_width: u32 = et.binder_width;
const assume_vm_scratch_max: u32 = et.assume_vm_scratch_max;
const Pred = et.Pred;
const AssumeFailure = et.AssumeFailure;
const Cp = et.Cp;
const Driver = et.Driver;
const ModelEnv = ev_core.ModelEnv;

pub fn drv_solution(self: *ModelEnv, di: u32) Error!void {
    assert(di < self.drivers.items.len);
    const d = self.drv(di).*;
    if (d.mode == .enabled) {
        self.drv_cleanup(di);
        return self.finish(self.pool.mk_bool(true));
    }
    if (d.n_assigned != self.var_count()) return self.incomplete(d);
    if (d.mode == .cdot_lhs) {
        assert(d.cdot_out < self.cdot_bufs.items.len);
        const n = self.var_count();
        if (n > 0) {
            try self.cdot_bufs.items[d.cdot_out].appendSlice(
                self.gpa,
                self.state_mem.items[d.target .. d.target + n],
            );
        } else {
            try self.cdot_bufs.items[d.cdot_out].append(self.gpa, none);
        }
        self.drv(di).backtrack = true;
        return;
    }
    assert(d.mode == .init or d.mode == .next);
    self.drv(di).backtrack = true;
    self.yielded = true;
}

pub fn incomplete(self: *ModelEnv, d: Driver) Error {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.scopes.items.len >= self.scopes_frozen);
    var missing: std.ArrayList([]const u8) = .empty;
    defer missing.deinit(self.gpa);
    for (self.vars.items, 0..) |v, k| {
        if (self.state_mem.items[d.target + k] == none) try missing.append(
            self.gpa,
            self.name_text(v),
        );
    }
    std.mem.sort([]const u8, missing.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    const p = &self.pool;
    p.msg_reset();
    const many = missing.items.len > 1;
    if (d.mode == .init) {
        try p.msg_print(
            "current state is not a legal state\nWhile working on the initial sta" ++
                "te:\nThe variable{s} ",
            .{if (many) "s" else ""},
        );
    } else if (self.actions.items.len == 1 or d.action == invalid) {
        try p.msg_text(
            "Successor state is not completely specified by the next-state action. ",
        );
    } else {
        const a = self.actions.items[d.action];
        try p.msg_print(
            "Successor state is not completely specified by action {s} of the nex" ++
                "t-state relation. ",
            .{self.name_text(a.name)},
        );
    }
    if (d.mode != .init) try p.msg_print(
        "The following variable{s} not defined: ",
        .{if (many) "s are" else " is"},
    );
    for (missing.items, 0..) |m, k| {
        if (k > 0) try p.msg_text(", ");
        try p.msg_text(m);
    }
    if (d.mode != .init) {
        try p.msg_text(".");
    } else {
        try p.msg_text(if (many) " are" else " is");
        try p.msg_text(" not assigned a value by the initial predicate.");
    }
    return error.EvalFailed;
}

pub fn undo_trail(self: *ModelEnv, d: *Driver, to: u32) void {
    assert(self.cells.items.len >= self.cells_frozen);
    if (d.mode == .enabled) {
        assert(to <= self.enabled_binds.items.len);
        const dropped: u32 = @intCast(self.enabled_binds.items.len - to);
        assert(dropped <= d.n_assigned);
        self.enabled_binds.shrinkRetainingCapacity(to);
        d.n_assigned -= dropped;
        return;
    }
    assert(to <= self.trail.items.len);
    while (self.trail.items.len > to) {
        const v = self.trail.pop().?;
        self.state_mem.items[d.target + v] = none;
        d.n_assigned -= 1;
    }
}

pub fn drv_backtrack(self: *ModelEnv, di: u32) Error!void {
    assert(di < self.drivers.items.len);
    const max_steps = self.cps.items.len + 1;
    var guard: u32 = 0;
    while (true) : (guard += 1) {
        assert(guard <= max_steps);
        const d = self.drv(di);
        d.backtrack = false;
        if (self.cps.items.len == d.cp_base) return self.drv_done(di);
        const ci = self.cps.items.len - 1;
        const cp = self.cps.items[ci];
        self.undo_trail(d, cp.trail);
        if (self.cur != cp.cur) {
            self.cur = cp.cur;
            self.bump_epoch();
        }
        assert(d.n_assigned == cp.n_assigned);
        assert(cp.goals_len <= self.goals.items.len);
        value.truncate_list(&self.goals, cp.goals_len);
        d.goals = cp.goals;
        self.maybe_rewind_cp_mark(cp);
        if (try self.drv_resume_cp(di, ci, cp)) return;
    }
}

/// Takes the next alternative of choice point `ci`; false when it had none left.
pub fn drv_resume_cp(self: *ModelEnv, di: u32, ci: usize, cp: Cp) Error!bool {
    assert(di < self.drivers.items.len);
    assert(cp.goals == invalid or cp.goals < self.goals.items.len);
    const last = cp.idx + 1 >= cp.count;
    switch (cp.kind) {
        .disj => {
            const alt = self.node_ids(self.node(cp.node).op.args)[cp.idx];
            if (last) self.pop_cp() else self.cps.items[ci].idx += 1;
            value.truncate_list(&self.aux, cp.aux_base);
            try self.drv_prepend(di, .expr, alt, cp.env);
        },
        .elems => {
            const x = self.pool.elem_at(cp.set, cp.idx);
            const next = @import("eval_filter_cache.zig").next(
                self,
                cp.selection,
                cp.idx + 1,
                cp.count,
            );
            if (next == cp.count) self.pop_cp() else self.cps.items[ci].idx = next;
            value.truncate_list(&self.aux, cp.aux_base);
            try self.drv_assign(di, cp.var_idx, x);
        },
        .exists => {
            value.truncate_list(&self.aux, cp.aux_base + cp.binders * binder_width);
            if (!self.binders_next(cp.aux_base, cp.binders, true)) {
                self.pop_cp();
                value.truncate_list(&self.aux, cp.aux_base);
                return false;
            }
            try self.drv_prepend(
                di,
                .expr,
                cp.node,
                try self.binders_env(cp.aux_base, cp.binders, cp.env),
            );
        },
        .exists_cursor => return resume_exists_cursor(self, di, cp),
        .elems_cursor => return @import("eval_init_stream.zig").resume_elems_cursor(self, di, cp),
        .alt_goal => {
            self.pop_cp();
            value.truncate_list(&self.aux, cp.aux_base);
            try self.drv_prepend(di, cp.alt_kind, cp.node, cp.env);
        },
        .cdot_rhs => {
            value.truncate_list(&self.aux, cp.aux_base);
            if (cp.idx >= cp.count) {
                self.pop_cp();
                assert(cp.state_mem_len <= self.state_mem.items.len);
                value.truncate_list(&self.state_mem, cp.state_mem_len);
                self.truncate_cdot_bufs(cp.cdot_buf);
                return false;
            }
            const n = self.var_count();
            const u_slot = cp.state_mem_len;
            assert(u_slot + n <= self.state_mem.items.len);
            if (n > 0) {
                const off = @as(usize, cp.idx) * n;
                const src = self.cdot_bufs.items[cp.cdot_buf].items[off..][0..n];
                @memcpy(self.state_mem.items[u_slot .. u_slot + n], src);
            }
            self.cps.items[ci].idx += 1;
            self.cur = u_slot;
            self.bump_epoch();
            try self.drv_prepend(di, .cdot_restore, cp.cur, 0);
            try self.drv_prepend(di, .expr, cp.node, cp.env);
        },
    }
    return true;
}

/// Binds the next subset of an `exists_cursor` choice point; false when it is exhausted.
fn resume_exists_cursor(self: *ModelEnv, di: u32, cp: Cp) Error!bool {
    assert(cp.kind == .exists_cursor);
    assert(cp.cursor + 1 == self.cursors.items.len);
    value.truncate_list(&self.aux, cp.aux_base);
    const next_v = (try self.cursors.items[cp.cursor].next(&self.pool)) orelse {
        self.pop_cp();
        return false;
    };
    const env1 = try self.bind_val(cp.env, cp.bind_name, next_v);
    try self.drv_prepend(di, .expr, cp.node, env1);
    return true;
}

pub fn drv_done(self: *ModelEnv, di: u32) Error!void {
    self.drv_cleanup(di);
    assert(self.drivers.items.len == di);
    assert(self.top().op == .driver);
    try self.finish(self.pool.mk_bool(false));
}

pub fn drv_cleanup(self: *ModelEnv, di: u32) void {
    assert(di < self.drivers.items.len);
    const d = self.drv(di);
    self.undo_trail(d, d.trail_base);
    while (self.cps.items.len > d.cp_base) self.pop_cp();
    assert(d.goals_base <= self.goals.items.len);
    value.truncate_list(&self.goals, d.goals_base);
    assert(d.state_mem_base <= self.state_mem.items.len);
    value.truncate_list(&self.state_mem, d.state_mem_base);
    self.truncate_cdot_bufs(d.cdot_buf_base);
    const dd = d.*;
    if (dd.mode == .enabled or dd.mode == .cdot_lhs) {
        self.cur = dd.saved_cur;
        self.nxt = dd.saved_nxt;
        self.init_mode = dd.saved_init;
        self.prime_depth = dd.saved_prime;
        self.bump_epoch();
    }
    _ = self.drivers.pop();
    assert(self.drivers.items.len == di);
}

// ================================================================ public entry points

pub fn load_state(self: *ModelEnv, offset: u32, vals: ?[]const ValueId) void {
    const n = self.var_count();
    assert(offset + n <= self.state_mem.items.len);
    const dst = self.state_mem.items[offset .. offset + n];
    if (vals) |v| {
        assert(v.len == n);
        @memcpy(dst, v);
    } else @memset(dst, none);
}

pub fn begin_eval(self: *ModelEnv, cur: ?[]const ValueId, nxt: ?[]const ValueId) void {
    assert(self.frames.items.len == 0);
    assert(self.drivers.items.len == 0);
    self.load_state(0, cur);
    self.cur = 0;
    self.has_cur_state = cur != null;
    self.init_row_scr_floor = 0;
    if (nxt) |n| {
        self.load_state(self.var_count(), n);
        self.nxt = self.var_count();
    } else self.nxt = invalid;
    self.init_mode = false;
    self.prime_depth = 0;
    self.ctx.assert_failed = false;
    self.err_node = invalid;
    self.epoch +%= 1;
    if (self.epoch == 0) self.epoch = 1;
}

/// Appends every initial state (in TLC's enumeration order, duplicates included) to `rows`,
/// `var_count()` values per state.
pub fn eval_init(self: *ModelEnv, rows: *std.ArrayList(ValueId)) Error!void {
    const exceeded = try self.eval_init_limit(rows, std.math.maxInt(usize));
    assert(!exceeded);
}

/// Same as `eval_init`, stopping cleanly and returning `true` if more than `max_states`
/// initial states exist. Leaves `self` aborted and reusable for a later `eval_init`.
pub fn eval_init_limit(
    self: *ModelEnv,
    rows: *std.ArrayList(ValueId),
    max_states: usize,
) Error!bool {
    assert(self.frozen);
    assert(self.frames.items.len == 0);
    if (self.init_preds.items.len == 0) return false;
    try start_init(self);
    errdefer self.abort();
    const exceeded = try collect_init_limited(self, 0, rows, max_states);
    if (exceeded) {
        self.abort();
        return true;
    }
    self.init_mode = false;
    assert(self.frames.items.len == 0);
    return false;
}

/// A speculative pass must not consume RNG, print, or observe counters before BFS.
pub fn init_probe_safe(self: *ModelEnv) Error!bool {
    assert(self.frozen);
    assert(self.frames.items.len == 0);
    for (self.init_preds.items) |p| {
        const mod = self.scopes.items[self.scope_of(p.env)].module;
        const info = try self.eval_level(p.node, p.env, mod, &.{});
        if (info.impure) return false;
    }
    return true;
}

/// Start the shared driver. The caller must exhaust it or abort on early exit.
pub fn start_init(self: *ModelEnv) Error!void {
    assert(self.frozen);
    assert(self.init_preds.items.len > 0);
    self.begin_eval(null, null);
    self.init_mode = true;
    errdefer self.abort();
    const goals_base: u32 = @intCast(self.goals.items.len);
    var goals: u32 = invalid;
    var k = self.init_preds.items.len;
    while (k > 0) {
        k -= 1;
        const p = self.init_preds.items[k];
        goals = try self.cons_goal(.expr, p.node, p.env, goals);
    }
    try self.start_driver_goals(.init, goals, goals_base, invalid);
}

/// Copy out of state_mem before reentrant predicate evaluation can move it. The
/// values are borrowed until the next driver step. BFS promotes retained rows.
pub fn next_init(self: *ModelEnv, row: []ValueId) Error!bool {
    assert(self.init_mode);
    assert(row.len == self.var_count());
    if (try self.run(0) == .solution) {
        @memcpy(row, self.state_mem.items[0..row.len]);
        return true;
    }
    _ = self.vstack.pop();
    assert(self.vstack.items.len == 0);
    self.init_mode = false;
    return false;
}

fn collect_init_limited(
    self: *ModelEnv,
    target: u32,
    rows: *std.ArrayList(ValueId),
    max_states: usize,
) Error!bool {
    const n = self.var_count();
    assert(target + n <= self.state_mem.items.len);
    var guard: u64 = 0;
    while (true) : (guard += 1) {
        assert(guard < std.math.maxInt(u64));
        const r = try self.run(0);
        if (r == .done) break;
        if (rows.items.len / n >= max_states) return true;
        const emitted = self.state_mem.items[target .. target + n];
        try keep_solution_row(self, emitted, rows, null, invalid);
    }
    _ = self.vstack.pop();
    assert(self.vstack.items.len == 0);
    return false;
}

/// Appends every successor of `state` to `rows` and its action index to `acts`, in action
/// order and TLC's enumeration order within an action.
pub fn eval_next(
    self: *ModelEnv,
    state: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) Error!void {
    assert(state.len == self.var_count());
    errdefer self.abort();
    for (self.actions.items, 0..) |_, ai| {
        try self.eval_next_one(@intCast(ai), state, rows, acts);
    }
    assert(self.frames.items.len == 0);
}

/// Evaluates one action `ai` on `state`, appending emitted rows and `ai` in TLC order.
pub fn eval_next_one(
    self: *ModelEnv,
    ai: u32,
    state: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
) Error!void {
    assert(ai < self.actions.items.len);
    assert(state.len == self.var_count());
    const stopped = try eval_next_one_stream(self, ai, state, rows, acts, null, null);
    assert(!stopped);
}

/// `eval_next_one`, except that a successor emitted while an `exists_cursor` choice point is
/// live goes to `emit_fn` at once (the driver stays suspended) instead of to `rows`. True when
/// `emit_fn` asked to stop: the machine is then aborted and the action's other successors are
/// dropped.
pub fn eval_next_one_stream(
    self: *ModelEnv,
    ai: u32,
    state: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: *std.ArrayList(u32),
    emit_ctx: ?*anyopaque,
    emit_fn: ?et.EmitFn,
) Error!bool {
    assert(ai < self.actions.items.len);
    assert(state.len == self.var_count());
    assert((emit_ctx == null) == (emit_fn == null));
    errdefer self.abort();
    const a = self.actions.items[ai];
    self.begin_eval(state, null);
    self.nxt = self.var_count();
    self.load_state(self.nxt, null);
    try self.start_driver(.next, a.node, a.env, ai);
    const stopped = try collect_solutions_stream(
        self,
        self.nxt,
        rows,
        acts,
        ai,
        emit_ctx,
        emit_fn,
    );
    assert(self.frames.items.len == 0);
    return stopped;
}

pub fn has_exists_cursor_cp(self: *const ModelEnv) bool {
    assert(self.cps.items.len <= std.math.maxInt(u32));
    for (self.cps.items) |cp| {
        if (cp.kind == .exists_cursor) return true;
    }
    assert(self.cursors.items.len <= std.math.maxInt(u32));
    return false;
}

pub fn collect_solutions(
    self: *ModelEnv,
    target: u32,
    rows: *std.ArrayList(ValueId),
    acts: ?*std.ArrayList(u32),
    ai: u32,
) Error!void {
    assert(target + self.var_count() <= self.state_mem.items.len);
    const stopped = try collect_solutions_stream(self, target, rows, acts, ai, null, null);
    assert(!stopped);
}

/// Runs the top-level driver to exhaustion. A solution found under a live `exists_cursor`
/// choice point goes to `emit_fn` (when given) as a stable copy of the row; every other one
/// is appended to `rows` (and `ai` to `acts`). True when `emit_fn` returned `.stop`.
pub fn collect_solutions_stream(
    self: *ModelEnv,
    target: u32,
    rows: *std.ArrayList(ValueId),
    acts: ?*std.ArrayList(u32),
    ai: u32,
    emit_ctx: ?*anyopaque,
    emit_fn: ?et.EmitFn,
) Error!bool {
    const n = self.var_count();
    assert(target + n <= self.state_mem.items.len);
    assert((emit_ctx == null) == (emit_fn == null));
    // A nested `eval_value` inside `emit_fn` appends to `state_mem` (and may move it), so the
    // emitted row is copied out first.
    var stack_buf: [64]ValueId = undefined;
    const heap_buf: []ValueId = if (emit_fn != null and n > stack_buf.len)
        try self.gpa.alloc(ValueId, n)
    else
        &.{};
    defer if (heap_buf.len > 0) self.gpa.free(heap_buf);
    const buf: []ValueId = if (n <= stack_buf.len) stack_buf[0..n] else heap_buf;
    var guard: u64 = 0;
    while (true) : (guard += 1) {
        assert(guard < std.math.maxInt(u64));
        const r = try self.run(0);
        if (r == .done) break;
        const emitted = self.state_mem.items[target .. target + n];
        if (emit_fn) |f| if (has_exists_cursor_cp(self)) {
            assert(buf.len == n);
            @memcpy(buf, emitted);
            if (try f(emit_ctx.?, buf, ai) == .stop) {
                self.abort();
                return true;
            }
            continue;
        };
        try keep_solution_row(self, emitted, rows, acts, ai);
    }
    _ = self.vstack.pop();
    assert(self.vstack.items.len == 0);
    return false;
}

/// Appends a batched solution row; under rewind marks its scratch values become the floor
/// that `maybe_rewind_cp_mark` may not rewind below.
fn keep_solution_row(
    self: *ModelEnv,
    emitted: []const ValueId,
    rows: *std.ArrayList(ValueId),
    acts: ?*std.ArrayList(u32),
    ai: u32,
) Error!void {
    assert(emitted.len == self.var_count());
    try rows.appendSlice(self.gpa, emitted);
    if (self.init_mode or self.eval_marks.items.len > 0) {
        for (emitted) |v| {
            if (value.ValuePool.is_scratch(v)) {
                const end = self.pool.local_slot(v) + 1;
                if (end > self.init_row_scr_floor) self.init_row_scr_floor = end;
            }
        }
    }
    if (acts) |list| try list.append(self.gpa, ai);
    assert(rows.items.len >= emitted.len);
}

/// A state (or action) predicate on `cur` (and `nxt`).
pub fn eval_pred(
    self: *ModelEnv,
    p: Pred,
    cur: ?[]const ValueId,
    nxt: ?[]const ValueId,
) Error!bool {
    assert(p.node != invalid);
    assert(self.cells.items.len >= self.cells_frozen);
    const v = try self.eval_value(p, cur, nxt);
    return self.want_bool(v, self.name_text(p.name));
}

/// `p` on `cur` (and `nxt`). Re-entrant: called while a driver is suspended (from an
/// `EmitFn`), it evaluates on top of the live machine and leaves it as it found it.
pub fn eval_value(
    self: *ModelEnv,
    p: Pred,
    cur: ?[]const ValueId,
    nxt: ?[]const ValueId,
) Error!ValueId {
    assert(p.node != invalid);
    if (self.frames.items.len > 0) return eval_value_nested(self, p, cur, nxt);
    self.begin_eval(cur, nxt);
    errdefer self.abort();
    const v = try self.eval(p.node, p.env);
    assert(self.frames.items.len == 0);
    assert(v != none);
    return v;
}

/// What `eval_value_nested` saves of the suspended machine.
const NestedSnap = struct {
    cur: u32,
    nxt: u32,
    has_cur_state: bool,
    init_mode: bool,
    prime_depth: u32,
    ctx_prime_depth: u32,
    yielded: bool,
    except_miss: bool,
    assert_failed: bool,
    err_node: NodeId,
    err_nested: bool,
    state_mem: u32,
    frames: u32,
    vstack: u32,
    aux: u32,
    hos: u32,
    cursors: u32,
    drivers: u32,
    cdot_bufs: u32,
    mem_stack: u32,
    op_memo_pending: u32,
};

pub fn eval_value_nested(
    self: *ModelEnv,
    p: Pred,
    cur: ?[]const ValueId,
    nxt: ?[]const ValueId,
) Error!ValueId {
    assert(self.frames.items.len > 0);
    assert(p.node != invalid);
    const snap = nested_snapshot(self);
    defer nested_restore(self, snap);
    errdefer nested_unwind(self, snap);
    try nested_enter(self, cur, nxt);
    const v = try self.eval(p.node, p.env);
    assert(self.frames.items.len == snap.frames);
    assert(v != none);
    self.err_node = snap.err_node;
    self.err_nested = snap.err_nested;
    self.ctx.assert_failed = snap.assert_failed;
    return v;
}

fn nested_snapshot(self: *const ModelEnv) NestedSnap {
    assert(self.frames.items.len > 0);
    assert(self.state_mem.items.len >= 2 * @as(usize, self.var_count()));
    return .{
        .cur = self.cur,
        .nxt = self.nxt,
        .has_cur_state = self.has_cur_state,
        .init_mode = self.init_mode,
        .prime_depth = self.prime_depth,
        .ctx_prime_depth = self.ctx.prime_depth,
        .yielded = self.yielded,
        .except_miss = self.except_miss,
        .assert_failed = self.ctx.assert_failed,
        .err_node = self.err_node,
        .err_nested = self.err_nested,
        .state_mem = @intCast(self.state_mem.items.len),
        .frames = @intCast(self.frames.items.len),
        .vstack = @intCast(self.vstack.items.len),
        .aux = @intCast(self.aux.items.len),
        .hos = @intCast(self.hos.items.len),
        .cursors = @intCast(self.cursors.items.len),
        .drivers = @intCast(self.drivers.items.len),
        .cdot_bufs = @intCast(self.cdot_bufs.items.len),
        .mem_stack = @intCast(self.pool.mem_stack.items.len),
        .op_memo_pending = @intCast(self.op_memo_pending.items.len),
    };
}

/// Loads `cur` / `nxt` into fresh slots past the suspended machine's `state_mem`.
fn nested_enter(self: *ModelEnv, cur: ?[]const ValueId, nxt: ?[]const ValueId) Error!void {
    const n = self.var_count();
    assert(cur == null or cur.?.len == n);
    assert(nxt == null or nxt.?.len == n);
    const base: u32 = @intCast(self.state_mem.items.len);
    // growing `state_mem` would move a row that lives inside it
    assert(!overlaps(self.state_mem.allocatedSlice(), cur));
    assert(!overlaps(self.state_mem.allocatedSlice(), nxt));
    try self.state_mem.ensureUnusedCapacity(self.gpa, 2 * @as(usize, n));
    self.state_mem.items.len += n;
    self.load_state(base, cur);
    self.cur = base;
    self.has_cur_state = cur != null;
    if (nxt) |x| {
        self.state_mem.items.len += n;
        self.load_state(base + n, x);
        self.nxt = base + n;
    } else self.nxt = invalid;
    self.init_mode = false;
    self.prime_depth = 0;
    self.ctx.prime_depth = 0;
    self.ctx.assert_failed = false;
    self.err_node = invalid;
    self.except_miss = false;
    self.bump_epoch();
    assert(self.state_mem.items.len >= base + n);
}

fn overlaps(buf: []const ValueId, row: ?[]const ValueId) bool {
    assert(buf.len <= std.math.maxInt(u32));
    const r = row orelse return false;
    assert(r.len <= std.math.maxInt(u32));
    if (r.len == 0 or buf.len == 0) return false;
    const b0 = @intFromPtr(buf.ptr);
    const r0 = @intFromPtr(r.ptr);
    return r0 < b0 + buf.len * @sizeOf(ValueId) and b0 < r0 + r.len * @sizeOf(ValueId);
}

/// After a failed nested evaluation: drops what it pushed, keeping `err_node` / `err_nested`
/// for the caller's report.
fn nested_unwind(self: *ModelEnv, snap: NestedSnap) void {
    assert(self.frames.items.len >= snap.frames);
    assert(self.drivers.items.len >= snap.drivers);
    while (self.drivers.items.len > snap.drivers) {
        self.drv_cleanup(@intCast(self.drivers.items.len - 1));
    }
    while (self.hos.items.len > snap.hos) {
        var h = self.hos.pop().?;
        h.deinit(self.gpa);
    }
    while (self.cursors.items.len > snap.cursors) {
        var c = self.cursors.pop().?;
        c.deinit(self.gpa);
    }
    self.unwind_eval_marks(snap.frames);
    self.truncate_cdot_bufs(snap.cdot_bufs);
    value.truncate_list(&self.pool.mem_stack, snap.mem_stack);
    value.truncate_list(&self.op_memo_pending, snap.op_memo_pending);
    value.truncate_list(&self.frames, snap.frames);
    value.truncate_list(&self.vstack, snap.vstack);
    value.truncate_list(&self.aux, snap.aux);
}

fn nested_restore(self: *ModelEnv, snap: NestedSnap) void {
    assert(self.state_mem.items.len >= snap.state_mem);
    value.truncate_list(&self.state_mem, snap.state_mem);
    self.cur = snap.cur;
    self.nxt = snap.nxt;
    self.has_cur_state = snap.has_cur_state;
    self.init_mode = snap.init_mode;
    self.prime_depth = snap.prime_depth;
    self.ctx.prime_depth = snap.ctx_prime_depth;
    self.yielded = snap.yielded;
    self.except_miss = snap.except_miss;
    self.bump_epoch();
    assert(self.frames.items.len == snap.frames);
}

pub fn eval_const_bounded(
    self: *ModelEnv,
    n: NodeId,
    env: u32,
    lazy: bool,
    budget: u64,
) Error!ValueId {
    assert(n != invalid);
    assert(budget > 0);
    const prev_budget = self.step_budget;
    self.step_budget = budget;
    defer self.step_budget = prev_budget;
    self.begin_eval(null, null);
    errdefer self.abort();
    const depth = self.frames.items.len;
    const vlen = self.vstack.items.len;
    try self.push_eval(n, env, lazy);
    const r = try self.run(depth);
    assert(r == .done);
    assert(self.vstack.items.len == vlen + 1);
    return self.vstack.pop().?;
}

/// Evaluates the ASSUME declarations of the root module and the modules it extends (those of
/// an extended module first, as SANY orders them). AXIOMs are not checked. `index` counts
/// the checked assumptions in that order.
pub fn check_assumptions(self: *ModelEnv) Error!?AssumeFailure {
    assert(self.cells.items.len >= self.cells_frozen);
    assert(self.frames.items.len == 0);
    if (self.assumptions_checked) return null;
    self.record_filters = !self.is_worker and self.var_count() > 0;
    defer {
        if (self.record_filters and !self.assumptions_checked)
            @import("eval_filter_cache.zig").clear(self);
        self.record_filters = false;
    }
    var order: std.ArrayList(ModuleId) = .empty;
    defer order.deinit(self.gpa);
    try self.assume_modules(&order);
    var index: u32 = 0;
    for (order.items) |m| {
        const env = self.scopes.items[try self.home_scope(m, self.root_scope)].root;
        const assumes = self.store.modules.items[m].assumes;
        for (AstStore.get_slice(ast.AssumeDecl, &self.store.assumes, assumes)) |a| {
            if (a.is_axiom) continue;
            if (try self.check_assumption(a, env, index)) |fa| return fa;
            if (self.frozen) self.reset_scratch();
            index += 1;
        }
    }
    self.assumptions_checked = true;
    assert(self.frames.items.len == 0);
    return null;
}

pub fn check_assumption(
    self: *ModelEnv,
    a: ast.AssumeDecl,
    env: u32,
    index: u32,
) Error!?AssumeFailure {
    assert(a.body != invalid);
    assert(!a.is_axiom);
    const fa: AssumeFailure = .{ .index = index, .node = a.body, .errored = true };
    if (try self.assumption_holds_vm(a, env)) return null;
    const pred: Pred = .{ .name = a.name, .node = a.body, .env = env };
    const v = self.eval_value(pred, null, null) catch |err| switch (err) {
        error.EvalFailed => return fa,
        else => |x| return x,
    };
    if (self.pool.tag(v) != .bool_v) {
        const e = self.fail("The assumption at index {d} was not a boolean.", .{index});
        if (e == error.OutOfMemory) return error.OutOfMemory;
        return fa;
    }
    if (self.pool.bool_of(v)) return null;
    return .{ .index = index, .node = a.body, .errored = false };
}

/// True when the bytecode VM evaluates the ASSUME to TRUE. Only TRUE is final: FALSE, a
/// non-boolean, an evaluation error or a construct the VM declines all go to the
/// interpreter, which owns TLC's failure reporting. `eval_const_node` only runs closed,
/// parallel-safe constant expressions (no Print, TLCSet, RandomElement, ...), so the
/// interpreter never repeats a side effect.
///
/// Quantifier loops rewind scratch per iteration during pure evaluation; `assume_vm_scratch_max`
/// remains as a hard upper bound so non-quantifier constant loops fall back to the interpreter
/// instead of exhausting memory.
pub fn assumption_holds_vm(self: *ModelEnv, a: ast.AssumeDecl, env: u32) Error!bool {
    assert(a.body != invalid);
    assert(env < self.cells.items.len);
    if (!self.assume_vm or !self.frozen or self.is_worker) return false;
    if (self.step_budget != null or self.frames.items.len != 0) return false;
    const p = &self.pool;
    const before = p.scratch_count();
    const saved_max = p.scratch_entries_max;
    p.scratch_entries_max = @min(saved_max, before +| assume_vm_scratch_max);
    const res = general_ir.eval_const_node(self, a.body, env);
    p.scratch_entries_max = saved_max;
    const v = try res;
    const holds = if (v) |x| p.tag(x) == .bool_v and p.bool_of(x) else false;
    if (!holds and p.scratch_count() > before) self.reset_scratch();
    return holds;
}

/// The root module and the user modules it extends, each after the modules it extends
/// (depth first, in EXTENDS order; an explicit stack of (module, next extend) pairs).
pub fn assume_modules(self: *ModelEnv, out: *std.ArrayList(ModuleId)) Error!void {
    assert(out.items.len == 0);
    assert(self.root_module < self.store.modules.items.len);
    var stack: std.ArrayList([2]u32) = .empty;
    defer stack.deinit(self.gpa);
    try stack.append(self.gpa, .{ self.root_module, 0 });
    var visits: u32 = 0;
    while (stack.items.len > 0) : (visits += 1) {
        assert(visits < 1 << 24);
        const top_item = &stack.items[stack.items.len - 1];
        const exts = self.str_ids(self.store.modules.items[top_item[0]].extends);
        if (top_item[1] == exts.len) {
            try out.append(self.gpa, top_item[0]);
            _ = stack.pop();
            continue;
        }
        const ext = exts[top_item[1]];
        top_item[1] += 1;
        const em = self.mod_by_name.get(ext) orelse continue;
        if (std.mem.indexOfScalar(ModuleId, out.items, em) != null) continue;
        var on_stack = false;
        for (stack.items) |e| on_stack = on_stack or e[0] == em;
        if (!on_stack) try stack.append(self.gpa, .{ em, 0 });
    }
    assert(out.items[out.items.len - 1] == self.root_module);
}

/// Evaluate a statically silent expression with a bounded, non-nesting probe.
/// On failure restore the suspended machine and the original diagnostic.
pub fn probe(m: *ModelEnv, node: u32, env: u32) Error!?ValueId {
    assert(m.step_budget == null);
    assert(m.frames.items.len > 0);
    const snap = nested_snapshot(m);
    const origin = m.pool.fault_origin;
    const operator = m.pool.fault_operator;
    const wrapper = m.pool.fault_wrapper;
    const msg = m.pool.err_msg;
    m.pool.err_msg = .empty;
    m.step_budget = 65536;
    defer {
        m.step_budget = null;
        m.err_node = snap.err_node;
        m.err_nested = snap.err_nested;
        m.ctx.assert_failed = snap.assert_failed;
        m.except_miss = snap.except_miss;
        m.pool.err_msg.deinit(m.gpa);
        m.pool.err_msg = msg;
        m.pool.fault_origin = origin;
        m.pool.fault_operator = operator;
        m.pool.fault_wrapper = wrapper;
    }
    return m.eval(node, env) catch |err| {
        nested_unwind(m, snap);
        if (err == error.OutOfMemory) return err;
        return null;
    };
}
