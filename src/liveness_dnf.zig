//! Liveness formula rewriting: iterative negation push-down / simplification (`Rewriter`)
//! and bounded DNF expansion (`Dnf`).

const std = @import("std");
const assert = std.debug.assert;
const mem_util = @import("mem_util.zig");

const liveness_normalize = @import("liveness_normalize.zig");
const liveness_pool = @import("liveness_pool.zig");

const TempId = liveness_pool.TempId;
const invalid_id = liveness_pool.invalid_id;
const level_action = liveness_pool.level_action;
const level_temporal = liveness_pool.level_temporal;
const steps_max = liveness_pool.steps_max;
const dnf_clauses_max = liveness_pool.dnf_clauses_max;
const arena_max = liveness_pool.arena_max;
const Error = liveness_pool.Error;
const Range = liveness_pool.Range;
const TempExprPool = liveness_pool.TempExprPool;
const aliases = liveness_pool.aliases;
const streett_pair = liveness_normalize.streett_pair;

// ---- normalisation: negation normal form and temporal simplification ----

const RewriteOp = enum(u8) {
    /// Negation normal form of the node.
    pos,
    /// Negation normal form of the negated node.
    neg,
    /// Temporal simplification of a node in negation normal form.
    simp,
    /// `simp([]x)` for an already simplified `x`.
    alw,
    /// `simp(<>x)` for an already simplified `x`.
    evt,
};

const Task = struct {
    op: RewriteOp,
    node: TempId,
};

const Step = union(enum) {
    done: TempId,
    need: Task,
};

/// Memoised, dependency-driven rewriting with an explicit task stack instead of recursion.
/// A task either completes from memoised sub-results or names one missing sub-task, which is
/// pushed and solved first; the task is then retried.
pub const Rewriter = struct {
    gpa: std.mem.Allocator,
    pool: *TempExprPool,
    memo: std.AutoHashMapUnmanaged(u64, TempId),
    stack: std.ArrayList(Task),
    items: std.ArrayList(TempId),

    pub fn init(gpa: std.mem.Allocator, pool: *TempExprPool) Rewriter {
        assert(pool.nodes.items.len < invalid_id);
        assert(pool.buckets.items.len == @as(usize, pool.mask) + 1);
        return .{ .gpa = gpa, .pool = pool, .memo = .empty, .stack = .empty, .items = .empty };
    }

    pub fn deinit(self: *Rewriter) void {
        assert(self.pool.nodes.items.len < invalid_id);
        assert(self.pool.buckets.items.len == @as(usize, self.pool.mask) + 1);
        mem_util.deinit_fields(self, self.gpa);
    }

    fn key(self: *const Rewriter, op: RewriteOp, node: TempId) u64 {
        assert(node < self.pool.nodes.items.len);
        assert(self.pool.nodes.items.len < invalid_id);
        return (@as(u64, @backingInt(op)) << 32) | node;
    }

    pub fn get(self: *const Rewriter, op: RewriteOp, node: TempId) ?TempId {
        assert(node < self.pool.nodes.items.len);
        const result = self.memo.get(self.key(op, node)) orelse return null;
        assert(result < self.pool.nodes.items.len);
        return result;
    }

    pub fn run(self: *Rewriter, op: RewriteOp, root: TempId) Error!TempId {
        assert(self.stack.items.len == 0);
        try self.stack.append(self.gpa, .{ .op = op, .node = root });
        var steps: u32 = 0;
        while (self.stack.items.len > 0) : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            const top = self.stack.items[self.stack.items.len - 1];
            if (self.memo.contains(self.key(top.op, top.node))) {
                _ = self.stack.pop();
                continue;
            }
            switch (try self.step(top)) {
                .done => |result| {
                    try self.memo.put(self.gpa, self.key(top.op, top.node), result);
                    _ = self.stack.pop();
                },
                .need => |sub| try self.stack.append(self.gpa, sub),
            }
        }
        assert(self.stack.items.len == 0);
        return self.get(op, root).?;
    }

    pub fn step(self: *Rewriter, t: Task) Error!Step {
        assert(t.node < self.pool.nodes.items.len);
        assert(self.stack.items.len > 0);
        return switch (t.op) {
            .pos, .neg => self.step_negation(t),
            .simp => self.step_simp(t.node),
            .alw => self.step_always(t.node),
            .evt => self.step_eventually(t.node),
        };
    }

    /// Maps the kids of `x` through `first` (then `second`, when given) into `items`;
    /// returns the first missing sub-task instead when a result is not memoised yet.
    fn map_kids(self: *Rewriter, x: TempId, first: RewriteOp, second: ?RewriteOp) Error!?Task {
        assert(x < self.pool.nodes.items.len);
        assert(self.pool.node(x).kind == .and_op or self.pool.node(x).kind == .or_op);
        self.items.clearRetainingCapacity();
        for (self.pool.kids_of(x)) |kid| {
            const mid = self.get(first, kid) orelse return .{ .op = first, .node = kid };
            var result = mid;
            if (second) |op2| {
                result = self.get(op2, mid) orelse return .{ .op = op2, .node = mid };
            }
            try self.items.append(self.gpa, result);
        }
        return null;
    }

    fn step_negation(self: *Rewriter, t: Task) Error!Step {
        const pool = self.pool;
        const neg = t.op == .neg;
        const n = pool.node(t.node);
        assert(t.op == .pos or t.op == .neg);
        if (n.level <= level_action) {
            return .{ .done = if (neg) try pool.negate(self.gpa, t.node) else t.node };
        }
        switch (n.kind) {
            .not_op => {
                const flip: RewriteOp = if (neg) .pos else .neg;
                const r = self.get(flip, n.a) orelse
                    return .{ .need = .{ .op = flip, .node = n.a } };
                return .{ .done = r };
            },
            .and_op, .or_op => {
                if (try self.map_kids(t.node, t.op, null)) |sub| return .{ .need = sub };
                const is_and = (n.kind == .and_op) != neg;
                return .{ .done = try pool.junction(self.gpa, is_and, self.items.items) };
            },
            .always, .eventually => {
                const r = self.get(t.op, n.a) orelse
                    return .{ .need = .{ .op = t.op, .node = n.a } };
                if ((n.kind == .always) != neg) return .{ .done = try pool.always(self.gpa, r) };
                return .{ .done = try pool.eventually(self.gpa, r) };
            },
            .bool_const, .atom => unreachable,
        }
    }

    fn step_simp(self: *Rewriter, x: TempId) Error!Step {
        const n = self.pool.node(x);
        assert(n.kind != .not_op or n.level <= level_action);
        if (n.level <= level_action) return .{ .done = x };
        switch (n.kind) {
            .and_op, .or_op => {
                if (try self.map_kids(x, .simp, null)) |sub| return .{ .need = sub };
                const is_and = n.kind == .and_op;
                return .{ .done = try self.pool.junction(self.gpa, is_and, self.items.items) };
            },
            .always, .eventually => {
                const a = self.get(.simp, n.a) orelse
                    return .{ .need = .{ .op = .simp, .node = n.a } };
                const op: RewriteOp = if (n.kind == .always) .alw else .evt;
                const r = self.get(op, a) orelse return .{ .need = .{ .op = op, .node = a } };
                return .{ .done = r };
            },
            .bool_const, .atom, .not_op => return .{ .done = x },
        }
    }

    /// `simp([]a)`: collapses `[][]p = []p` (matching TLC `LNAll.simplify`).
    fn step_always(self: *Rewriter, a: TempId) Error!Step {
        const pool = self.pool;
        const n = pool.node(a);
        assert(n.kind != .not_op or n.level <= level_action);
        assert(a < pool.nodes.items.len);
        if (n.kind == .always) return .{ .done = a };
        return .{ .done = try pool.always(self.gpa, a) };
    }

    /// `simp(<>a)`: collapses `<><>p = <>p` (matching TLC `LNEven.simplify`).
    fn step_eventually(self: *Rewriter, a: TempId) Error!Step {
        const pool = self.pool;
        const n = pool.node(a);
        assert(n.kind != .not_op or n.level <= level_action);
        assert(a < pool.nodes.items.len);
        if (n.kind == .eventually) return .{ .done = a };
        return .{ .done = try pool.eventually(self.gpa, a) };
    }
};

// ---- disjunctive normal form ----

const DnfItem = struct {
    start: u32,
    lits: u32,
    pending: u32,
};

/// Iterative DNF expansion over temporal-level junctions. Each work item is a partial clause:
/// settled literals followed by pending formulas; the first pending formula is expanded.
/// LIFO order with reversed disjunct pushes emits clauses in left-to-right lexicographic order.
pub const Dnf = struct {
    arena: std.ArrayList(TempId) = .empty,
    work: std.ArrayList(DnfItem) = .empty,
    clause_lits: std.ArrayList(TempId) = .empty,
    clauses: std.ArrayList(Range) = .empty,

    pub fn deinit(self: *Dnf, gpa: std.mem.Allocator) void {
        assert(self.clauses.items.len <= dnf_clauses_max);
        assert(self.arena.items.len <= arena_max);
        mem_util.deinit_fields(self, gpa);
    }

    pub fn clause(self: *const Dnf, index: u32) []const TempId {
        assert(index < self.clauses.items.len);
        const r = self.clauses.items[index];
        assert(r.start + r.len <= self.clause_lits.items.len);
        return self.clause_lits.items[r.start..][0..r.len];
    }

    pub fn expand(
        self: *Dnf,
        gpa: std.mem.Allocator,
        pool: *const TempExprPool,
        root: TempId,
    ) Error!void {
        assert(root < pool.nodes.items.len);
        assert(self.work.items.len == 0);
        try self.arena.append(gpa, root);
        try self.work.append(gpa, .{ .start = 0, .lits = 0, .pending = 1 });
        var steps: u32 = 0;
        while (self.work.pop()) |item| : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            if (self.arena.items.len >= arena_max) return error.FormulaTooLarge;
            if (item.pending == 0) {
                try self.emit(gpa, item);
            } else {
                try self.expand_first(gpa, pool, item);
            }
        }
        assert(self.work.items.len == 0);
    }

    fn emit(self: *Dnf, gpa: std.mem.Allocator, item: DnfItem) Error!void {
        assert(item.pending == 0);
        assert(item.start + item.lits <= self.arena.items.len);
        if (self.clauses.items.len >= dnf_clauses_max) return error.FormulaTooLarge;
        const start: u32 = @intCast(self.clause_lits.items.len);
        try self.clause_lits.appendSlice(gpa, self.arena.items[item.start..][0..item.lits]);
        try self.clauses.append(gpa, .{ .start = start, .len = item.lits });
    }

    fn expand_first(
        self: *Dnf,
        gpa: std.mem.Allocator,
        pool: *const TempExprPool,
        item: DnfItem,
    ) Error!void {
        assert(item.pending > 0);
        assert(item.start + item.lits + item.pending <= self.arena.items.len);
        const f = self.arena.items[item.start + item.lits];
        const n = pool.node(f);
        if (n.kind == .bool_const) {
            if (n.a == 1) try self.push_replaced(gpa, item, &.{});
            return;
        }
        if (n.level == level_temporal and n.kind == .or_op) {
            if ((item.lits > 0 or item.pending > 1) and streett_pair(pool, f) != null) {
                try self.work.append(gpa, .{
                    .start = item.start,
                    .lits = item.lits + 1,
                    .pending = item.pending - 1,
                });
                return;
            }
            const kids = pool.kids_of(f);
            var k: usize = kids.len;
            while (k > 0) {
                k -= 1;
                try self.push_replaced(gpa, item, kids[k..][0..1]);
            }
            return;
        }
        if (n.level == level_temporal and n.kind == .and_op) {
            try self.push_replaced(gpa, item, pool.kids_of(f));
            return;
        }
        try self.work.append(gpa, .{
            .start = item.start,
            .lits = item.lits + 1,
            .pending = item.pending - 1,
        });
    }

    /// Pushes a copy of `item` with its first pending formula replaced by `repl`.
    /// `repl` must not alias the arena.
    fn push_replaced(
        self: *Dnf,
        gpa: std.mem.Allocator,
        item: DnfItem,
        repl: []const TempId,
    ) Error!void {
        assert(item.pending > 0);
        assert(!aliases(self.arena.items, repl));
        const rest = item.pending - 1;
        const total: u32 = item.lits + @as(u32, @intCast(repl.len)) + rest;
        try self.arena.ensureUnusedCapacity(gpa, total);
        const start: u32 = @intCast(self.arena.items.len);
        const src = self.arena.items;
        self.arena.appendSliceAssumeCapacity(src[item.start..][0..item.lits]);
        self.arena.appendSliceAssumeCapacity(repl);
        self.arena.appendSliceAssumeCapacity(src[item.start + item.lits + 1 ..][0..rest]);
        assert(self.arena.items.len == start + total);
        try self.work.append(gpa, .{
            .start = start,
            .lits = item.lits,
            .pending = total - item.lits,
        });
    }
};
