//! Scoped post-order hash-consed CSE pass for `core_opt.zig`.
//!
//! Uses watermark rollback on branch/binder exit so pure `!may_error` expressions are never
//! reused across unguarded branches or binder scopes. Zero `ast.zig` / `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");

const ExprId = core_ir.ExprId;
const invalid = core_ir.invalid_id;

const CseEntry = struct { hash: u64, expr: ExprId, prev: u32 };

pub const CseTable = struct {
    entries: std.ArrayList(CseEntry) = .empty,
    marks: std.ArrayList(usize) = .empty,
    buckets: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    pub fn deinit(self: *CseTable, gpa: std.mem.Allocator) void {
        assert(self.entries.items.len < invalid);
        assert(self.marks.items.len < invalid);
        self.entries.deinit(gpa);
        self.marks.deinit(gpa);
        self.buckets.deinit(gpa);
    }

    pub fn push(self: *CseTable, gpa: std.mem.Allocator) !void {
        assert(self.entries.items.len < invalid);
        try self.marks.append(gpa, self.entries.items.len);
        assert(self.marks.items.len >= 1);
    }

    pub fn pop(self: *CseTable) void {
        assert(self.marks.items.len >= 1);
        const target = self.marks.pop().?;
        assert(target <= self.entries.items.len);
        while (self.entries.items.len > target) {
            const e = self.entries.pop().?;
            if (e.prev == invalid) {
                _ = self.buckets.remove(e.hash);
            } else {
                self.buckets.putAssumeCapacity(e.hash, e.prev);
            }
        }
    }

    pub fn lookup_or_insert(
        self: *CseTable,
        gpa: std.mem.Allocator,
        ctx: anytype,
        id: ExprId,
    ) !?ExprId {
        assert(id < ctx.tags.items.len);
        if (!cse_eligible(ctx, id)) return null;
        const h = cse_hash(ctx, id);
        var cur = self.buckets.get(h) orelse invalid;
        while (cur != invalid) : (cur = self.entries.items[cur].prev) {
            const cand = self.entries.items[cur].expr;
            if (cse_eql(ctx, cand, id)) return cand;
        }
        const prev = self.buckets.get(h) orelse invalid;
        const idx: u32 = @intCast(self.entries.items.len);
        try self.entries.append(gpa, .{ .hash = h, .expr = id, .prev = prev });
        try self.buckets.put(gpa, h, idx);
        return null;
    }
};

fn is_compound_cse(tag: core_ir.ExprTag) bool {
    return switch (tag) {
        .op, .field_get, .tuple_proj, .fcn_apply => true,
        else => false,
    };
}

fn cse_eligible(ctx: anytype, id: ExprId) bool {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    const fl = ctx.meta.items[id].flags;
    if (fl.may_error or fl.impure) return false;
    return switch (ctx.tags.items[id]) {
        .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .local_ref => true,
        .op, .field_get, .tuple_proj, .fcn_apply => true,
        else => false,
    };
}

fn cse_hash(ctx: anytype, id: ExprId) u64 {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.a.items.len);
    var h = std.hash.Wyhash.init(0xC5E1_0001);
    const tag_b: u8 = @backingInt(ctx.tags.items[id]);
    h.update(&.{tag_b});
    h.update(std.mem.asBytes(&ctx.a.items[id]));
    switch (ctx.tags.items[id]) {
        .int_lit, .field_get, .tuple_proj => {
            h.update(std.mem.asBytes(&ctx.b.items[id]));
        },
        .state_var => {
            h.update(std.mem.asBytes(&ctx.b.items[id]));
            h.update(std.mem.asBytes(&ctx.c.items[id]));
        },
        .op, .fcn_apply => {
            const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
            h.update(std.mem.sliceAsBytes(args));
        },
        else => {},
    }
    return h.final();
}

fn cse_eql(ctx: anytype, x: ExprId, y: ExprId) bool {
    assert(x < ctx.tags.items.len);
    assert(y < ctx.tags.items.len);
    if (ctx.tags.items[x] != ctx.tags.items[y] or ctx.a.items[x] != ctx.a.items[y]) return false;
    return switch (ctx.tags.items[x]) {
        .bool_lit, .str_lit, .const_val, .local_ref => true,
        .int_lit, .field_get, .tuple_proj => ctx.b.items[x] == ctx.b.items[y],
        .state_var => ctx.b.items[x] == ctx.b.items[y] and ctx.c.items[x] == ctx.c.items[y],
        .op, .fcn_apply => std.mem.eql(
            ExprId,
            ctx.ids_slice(ctx.b.items[x], ctx.c.items[x]),
            ctx.ids_slice(ctx.b.items[y], ctx.c.items[y]),
        ),
        else => false,
    };
}

const CseTask = union(enum) { visit: ExprId, check: ExprId, push_scope, pop_scope };

pub fn run_scoped_cse(ctx: anytype, root: ExprId) !void {
    assert(root < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    var tbl: CseTable = .{};
    defer tbl.deinit(ctx.gpa);
    var stack: std.ArrayList(CseTask) = .empty;
    defer stack.deinit(ctx.gpa);
    const repl = try ctx.gpa.alloc(ExprId, ctx.tags.items.len);
    defer ctx.gpa.free(repl);
    for (repl, 0..) |*r, i| r.* = @intCast(i);
    try tbl.push(ctx.gpa);
    try stack.append(ctx.gpa, .pop_scope);
    try stack.append(ctx.gpa, .{ .visit = root });
    while (stack.pop()) |t| {
        if (ctx.over_budget()) break;
        switch (t) {
            .push_scope => try tbl.push(ctx.gpa),
            .pop_scope => tbl.pop(),
            .check => |id| try cse_check_node(ctx, &tbl, repl, id),
            .visit => |id| try cse_visit_node(ctx, &stack, id),
        }
    }
    try ctx.apply_replacements(repl);
}

fn cse_check_node(ctx: anytype, tbl: *CseTable, repl: []ExprId, id: ExprId) !void {
    assert(id < ctx.tags.items.len);
    assert(repl.len == ctx.tags.items.len);
    ctx.steps += 1;
    remap_node_children(ctx, id, repl);
    if (try tbl.lookup_or_insert(ctx.gpa, ctx, id)) |canon| {
        if (canon != id) {
            repl[id] = canon;
            if (is_compound_cse(ctx.tags.items[id])) ctx.stats.cse += 1;
        }
    }
}

fn cse_visit_node(ctx: anytype, stack: *std.ArrayList(CseTask), id: ExprId) !void {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    switch (ctx.tags.items[id]) {
        .op => {
            const op = ctx.op_of(id);
            const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
            const scoped = op == .and_ or op == .or_ or op == .imp;
            if (scoped) try stack.append(ctx.gpa, .pop_scope);
            try stack.append(ctx.gpa, .{ .check = id });
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try stack.append(ctx.gpa, .{ .visit = args[k] });
            }
            if (scoped) try stack.append(ctx.gpa, .push_scope);
        },
        .if_expr => {
            try stack.append(ctx.gpa, .pop_scope);
            try stack.append(ctx.gpa, .{ .visit = ctx.c.items[id] });
            try stack.append(ctx.gpa, .push_scope);
            try stack.append(ctx.gpa, .pop_scope);
            try stack.append(ctx.gpa, .{ .visit = ctx.b.items[id] });
            try stack.append(ctx.gpa, .push_scope);
            try stack.append(ctx.gpa, .{ .visit = ctx.a.items[id] });
        },
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            try stack.append(ctx.gpa, .pop_scope);
            try stack.append(ctx.gpa, .{ .visit = ctx.c.items[id] });
            try stack.append(ctx.gpa, .push_scope);
            try stack.append(ctx.gpa, .{ .visit = ctx.b.items[id] });
        },
        .field_get, .tuple_proj => {
            try stack.append(ctx.gpa, .{ .check = id });
            try stack.append(ctx.gpa, .{ .visit = ctx.a.items[id] });
        },
        .fcn_apply, .apply_expr => {
            const args = ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]);
            try stack.append(ctx.gpa, .{ .check = id });
            var k = args.len;
            while (k > 0) {
                k -= 1;
                try stack.append(ctx.gpa, .{ .visit = args[k] });
            }
            try stack.append(ctx.gpa, .{ .visit = ctx.a.items[id] });
        },
        else => try stack.append(ctx.gpa, .{ .check = id }),
    }
}

fn remap_node_children(ctx: anytype, id: ExprId, repl: []const ExprId) void {
    assert(id < ctx.tags.items.len);
    assert(repl.len == ctx.tags.items.len);
    switch (ctx.tags.items[id]) {
        .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => {
            if (ctx.tags.items[id] == .apply_expr or ctx.tags.items[id] == .fcn_apply) {
                ctx.a.items[id] = repl[ctx.a.items[id]];
            }
            const s = ctx.b.items[id];
            const e = s + ctx.c.items[id];
            for (ctx.extra_ids.items[s..e]) |*cid| cid.* = repl[cid.*];
        },
        .field_get, .tuple_proj => ctx.a.items[id] = repl[ctx.a.items[id]],
        .if_expr => {
            ctx.a.items[id] = repl[ctx.a.items[id]];
            ctx.b.items[id] = repl[ctx.b.items[id]];
            ctx.c.items[id] = repl[ctx.c.items[id]];
        },
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            ctx.b.items[id] = repl[ctx.b.items[id]];
            ctx.c.items[id] = repl[ctx.c.items[id]];
        },
        else => {},
    }
}
