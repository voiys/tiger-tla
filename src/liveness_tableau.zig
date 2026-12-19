//! Liveness tableau construction: compiles a residual temporal formula into
//! particles (`TableauBuilder`).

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
const particles_max = liveness_pool.particles_max;
const arena_max = liveness_pool.arena_max;
const Error = liveness_pool.Error;
const Range = liveness_pool.Range;
const TempKind = liveness_pool.TempKind;
const TempNode = liveness_pool.TempNode;
const TempExprPool = liveness_pool.TempExprPool;
const FormKind = liveness_normalize.FormKind;
const Tableau = liveness_normalize.Tableau;
const expr_matches = liveness_normalize.expr_matches;

pub fn is_action_node(n: TempNode) bool {
    assert(@backingInt(n.kind) <= @backingInt(TempKind.eventually));
    assert(n.level <= level_temporal);
    return n.kind == .atom and n.level == level_action;
}

pub fn has_action(gpa: std.mem.Allocator, pool: *const TempExprPool, root: TempId) Error!bool {
    assert(root < pool.nodes.items.len);
    assert(pool.atoms.items.len <= pool.nodes.items.len);
    return expr_matches(gpa, pool, root, is_action_node);
}

pub fn build_tableau(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    root: TempId,
) Error!Tableau {
    assert(root < pool.nodes.items.len);
    var tab: Tableau = .{};
    errdefer tab.deinit(gpa);
    try collect_forms(gpa, pool, &tab, root);
    var builder: TableauBuilder = .{ .gpa = gpa, .pool = pool, .tab = &tab };
    defer builder.deinit();
    try builder.cover(&[_]u32{0});
    try tab.init.appendSlice(gpa, builder.out.items);
    var i: u32 = 0;
    while (i < tab.particles.items.len) : (i += 1) {
        const r = tab.particles.items[i].next;
        try builder.cover(tab.next_forms.items[r.start..][0..r.len]);
        const start: u32 = @intCast(tab.succ_ids.items.len);
        try tab.succ_ids.appendSlice(gpa, builder.out.items);
        tab.particles.items[i].succ = .{ .start = start, .len = @intCast(builder.out.items.len) };
    }
    assert(tab.init.items.len > 0 or tab.particles.items.len == 0);
    return tab;
}

/// Collects the temporal closure of `root` in recursive pre-order (with an explicit stack) and
/// records each form's kind, kids and the tableau's promises.
fn collect_forms(
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    tab: *Tableau,
    root: TempId,
) Error!void {
    assert(tab.form_ids.items.len == 0);
    var index_of: std.AutoHashMapUnmanaged(TempId, u32) = .empty;
    defer index_of.deinit(gpa);
    var stack: std.ArrayList(TempId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    while (stack.pop()) |x| {
        if (index_of.contains(x)) continue;
        try index_of.put(gpa, x, @intCast(tab.form_ids.items.len));
        try tab.form_ids.append(gpa, x);
        const n = pool.node(x);
        if (n.level != level_temporal) continue;
        if (n.kind == .always or n.kind == .eventually) try stack.append(gpa, n.a);
        if (n.kind == .and_op or n.kind == .or_op) {
            const kids = pool.kids_of(x);
            var k: usize = kids.len;
            while (k > 0) {
                k -= 1;
                try stack.append(gpa, kids[k]);
            }
        }
    }
    for (tab.form_ids.items, 0..) |x, form| {
        const n = pool.node(x);
        assert(n.kind != .not_op or n.level <= level_action);
        const kind: FormKind = if (n.level != level_temporal) .pred else switch (n.kind) {
            .and_op => .and_op,
            .or_op => .or_op,
            .always => .always,
            .eventually => .eventually,
            .bool_const, .atom, .not_op => .pred,
        };
        try tab.form_kinds.append(gpa, kind);
        const start: u32 = @intCast(tab.form_kids.items.len);
        if (kind == .and_op or kind == .or_op) {
            for (pool.kids_of(x)) |kid| try tab.form_kids.append(gpa, index_of.get(kid).?);
        }
        if (kind == .always or kind == .eventually) {
            const body = index_of.get(n.a).?;
            try tab.form_kids.append(gpa, body);
            if (kind == .eventually) try tab.promises.append(gpa, .{ @intCast(form), body });
        }
        const len: u32 = @intCast(tab.form_kids.items.len - start);
        try tab.form_kid_ranges.append(gpa, .{ .start = start, .len = len });
    }
    tab.words = @intCast((tab.form_ids.items.len + 63) / 64);
}

const CoverItem = struct {
    todo: Range,
    set: Range,
    next: Range,
};

/// Builds particles: closed sets of forms plus the forms required of the next particle.
const TableauBuilder = struct {
    gpa: std.mem.Allocator,
    pool: *const TempExprPool,
    tab: *Tableau,
    work: std.ArrayList(u32) = .empty,
    items: std.ArrayList(CoverItem) = .empty,
    out: std.ArrayList(u32) = .empty,
    key: std.ArrayList(u64) = .empty,
    heads: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    chain: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *TableauBuilder) void {
        assert(self.chain.items.len <= self.tab.particles.items.len);
        assert(self.tab.particles.items.len <= particles_max + 1);
        mem_util.deinit_fields(self, self.gpa);
    }

    fn slice(self: *const TableauBuilder, r: Range) []const u32 {
        assert(r.start + r.len <= self.work.items.len);
        assert(r.len < invalid_id);
        return self.work.items[r.start..][0..r.len];
    }

    /// Expands `start` (consumed from its end) into the particles that satisfy it; their
    /// de-duplicated indices land in `out` in expansion order.
    fn cover(self: *TableauBuilder, start: []const u32) Error!void {
        assert(self.items.items.len == 0);
        assert(start.len < invalid_id);
        self.work.clearRetainingCapacity();
        self.out.clearRetainingCapacity();
        try self.work.appendSlice(self.gpa, start);
        const todo: Range = .{ .start = 0, .len = @intCast(start.len) };
        try self.items.append(self.gpa, .{ .todo = todo, .set = .{}, .next = .{} });
        var steps: u32 = 0;
        while (self.items.pop()) |item| : (steps += 1) {
            if (steps >= steps_max) return error.StepLimitExceeded;
            if (self.work.items.len >= arena_max) return error.TableauTooLarge;
            if (item.todo.len == 0) {
                if (self.is_locally_consistent(item)) {
                    const id = try self.add_particle(item);
                    if (std.mem.indexOfScalar(u32, self.out.items, id) == null) {
                        try self.out.append(self.gpa, id);
                    }
                }
            } else {
                try self.expand(item);
            }
        }
        assert(self.items.items.len == 0);
    }

    fn pick_todo(self: *const TableauBuilder, todo: []const u32) usize {
        assert(todo.len > 0);
        assert(self.tab.form_kinds.items.len == self.tab.form_ids.items.len);
        for (todo, 0..) |f, idx| {
            const k = self.tab.form_kinds.items[f];
            if (k == .pred or k == .and_op or k == .always) return idx;
        }
        return 0;
    }

    fn is_locally_consistent(self: *const TableauBuilder, item: CoverItem) bool {
        assert(item.todo.len == 0);
        const set = self.slice(item.set);
        assert(set.len <= self.tab.form_ids.items.len);
        for (set) |f| {
            if (self.tab.form_kinds.items[f] != .pred) continue;
            const n = self.pool.node(self.tab.form_ids.items[f]);
            if (n.kind != .not_op) continue;
            for (set) |g| {
                if (self.tab.form_ids.items[g] == n.a) return false;
            }
        }
        return true;
    }

    pub fn expand(self: *TableauBuilder, item: CoverItem) Error!void {
        assert(item.todo.len > 0);
        const todo = self.slice(item.todo);
        const pick = self.pick_todo(todo);
        const f = todo[pick];
        const set = self.slice(item.set);
        assert(f < self.tab.form_ids.items.len);
        if (std.mem.indexOfScalar(u32, set, f) != null) {
            return self.push(item, pick, &.{}, null, null);
        }
        const kids = self.tab.kids_of_form(f);
        switch (self.tab.form_kinds.items[f]) {
            .pred => try self.push(item, pick, &.{}, f, null),
            .and_op => try self.push(item, pick, kids, f, null),
            .always => try self.push(item, pick, kids, f, f),
            .or_op => try self.expand_or(item, pick, f, kids, set, todo),
            .eventually => try self.expand_eventually(item, pick, f, kids, set, todo),
        }
    }

    fn expand_or(
        self: *TableauBuilder,
        item: CoverItem,
        pick: usize,
        f: u32,
        kids: []const u32,
        set: []const u32,
        todo: []const u32,
    ) Error!void {
        assert(kids.len > 0);
        assert(self.tab.form_kinds.items[f] == .or_op);
        for (kids) |kid| {
            if (std.mem.indexOfScalar(u32, set, kid) != null or
                std.mem.indexOfScalar(u32, todo, kid) != null)
            {
                return self.push(item, pick, &.{}, f, null);
            }
        }
        var k: usize = kids.len;
        while (k > 0) {
            k -= 1;
            try self.push(item, pick, kids[k..][0..1], f, null);
        }
    }

    fn expand_eventually(
        self: *TableauBuilder,
        item: CoverItem,
        pick: usize,
        f: u32,
        kids: []const u32,
        set: []const u32,
        todo: []const u32,
    ) Error!void {
        assert(kids.len == 1);
        assert(self.tab.form_kinds.items[f] == .eventually);
        if (std.mem.indexOfScalar(u32, set, kids[0]) != null or
            std.mem.indexOfScalar(u32, todo, kids[0]) != null or
            std.mem.indexOfScalar(u32, self.slice(item.next), f) != null)
        {
            return self.push(item, pick, &.{}, f, null);
        }
        try self.push(item, pick, &.{}, f, f);
        try self.push(item, pick, kids, f, null);
    }

    /// Pushes `(todo \ pick ++ extra, set [+ add_f], next [+ promise])`.
    fn push(
        self: *TableauBuilder,
        item: CoverItem,
        pick: usize,
        extra: []const u32,
        add_f: ?u32,
        promise: ?u32,
    ) Error!void {
        assert(pick < item.todo.len);
        const add_len: u32 = if (add_f != null) 1 else 0;
        const extra_len: u32 = @intCast(extra.len);
        const rem_todo: u32 = item.todo.len - 1;
        const total = rem_todo + extra_len + item.set.len + add_len + item.next.len + 1;
        try self.work.ensureUnusedCapacity(self.gpa, total);
        const src = self.work.items;
        const todo_start: u32 = @intCast(self.work.items.len);
        const todo_src = src[item.todo.start..][0..item.todo.len];
        self.work.appendSliceAssumeCapacity(todo_src[0..pick]);
        self.work.appendSliceAssumeCapacity(todo_src[pick + 1 ..]);
        self.work.appendSliceAssumeCapacity(extra);
        const set_start: u32 = @intCast(self.work.items.len);
        self.work.appendSliceAssumeCapacity(src[item.set.start..][0..item.set.len]);
        if (add_f) |f| {
            assert(f < self.tab.form_ids.items.len);
            self.work.appendAssumeCapacity(f);
        }
        const next_start: u32 = @intCast(self.work.items.len);
        const next_src = src[item.next.start..][0..item.next.len];
        self.work.appendSliceAssumeCapacity(next_src);
        var next_len = item.next.len;
        if (promise) |p| {
            if (std.mem.indexOfScalar(u32, next_src, p) == null) {
                self.work.appendAssumeCapacity(p);
                next_len += 1;
            }
        }
        try self.items.append(self.gpa, .{
            .todo = .{ .start = todo_start, .len = rem_todo + extra_len },
            .set = .{ .start = set_start, .len = item.set.len + add_len },
            .next = .{ .start = next_start, .len = next_len },
        });
    }

    fn add_particle(self: *TableauBuilder, item: CoverItem) Error!u32 {
        const tab = self.tab;
        const words = tab.words;
        assert(words > 0);
        assert(item.todo.len == 0);
        try self.key.resize(self.gpa, words * 2);
        @memset(self.key.items, 0);
        const one: u64 = 1;
        for (self.slice(item.set)) |f| self.key.items[f / 64] |= one << @intCast(f % 64);
        for (self.slice(item.next)) |f| {
            self.key.items[words + f / 64] |= one << @intCast(f % 64);
        }
        var h: u64 = 0xCBF2_9CE4_8422_2325;
        for (self.key.items) |w| {
            h = (h ^ w) *% 0x0100_0000_01B3;
            h ^= h >> 31;
        }
        var cand: u32 = self.heads.get(h) orelse invalid_id;
        while (cand != invalid_id) : (cand = self.chain.items[cand]) {
            const base = tab.particles.items[cand].bits;
            const bits = tab.bits.items[base..][0 .. words * 2];
            if (std.mem.eql(u64, bits, self.key.items)) return cand;
        }
        if (tab.particles.items.len >= particles_max) return error.TableauTooLarge;
        return self.append_particle(item, h);
    }

    fn append_particle(self: *TableauBuilder, item: CoverItem, h: u64) Error!u32 {
        const tab = self.tab;
        const gpa = self.gpa;
        const id: u32 = @intCast(tab.particles.items.len);
        assert(self.chain.items.len == id);
        assert(self.key.items.len == tab.words * 2);
        const bits: u32 = @intCast(tab.bits.items.len);
        try tab.bits.appendSlice(gpa, self.key.items);
        const preds_start: u32 = @intCast(tab.pred_ids.items.len);
        for (self.slice(item.set)) |f| {
            if (tab.form_kinds.items[f] != .pred) continue;
            try tab.pred_ids.append(gpa, tab.form_ids.items[f]);
        }
        const next_start: u32 = @intCast(tab.next_forms.items.len);
        try tab.next_forms.appendSlice(gpa, self.slice(item.next));
        const preds_len: u32 = @intCast(tab.pred_ids.items.len - preds_start);
        try tab.particles.append(gpa, .{
            .preds = .{ .start = preds_start, .len = preds_len },
            .next = .{ .start = next_start, .len = item.next.len },
            .succ = .{},
            .bits = bits,
        });
        try self.chain.append(gpa, self.heads.get(h) orelse invalid_id);
        try self.heads.put(gpa, h, id);
        return id;
    }
};
