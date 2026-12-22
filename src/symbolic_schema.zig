//! Shared types, iterative stack helpers, finite-enum table, and structural schema pool
//! for the symbolic BMC / k-induction / inductive invariant prover backend.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const intern = @import("intern.zig");
const mem_util = @import("mem_util.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;

pub fn resolve_const_cached(
    gpa: Allocator,
    ir: *const core_ir.CoreIr,
    pool: *ValuePool,
    cache: []ValueId,
    ci: u32,
) SymError!ValueId {
    assert(ci < ir.consts.len);
    assert(pool.consistent());
    if (cache[ci] != none_val) return cache[ci];
    const cp = ir.const_pool orelse return error.Unsupported;
    const raw = core_ir_const.copy_value_into(gpa, pool, cp, ir.consts[ci]) catch |e|
        return switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.Unsupported, error.EvalFailed => error.Unsupported,
        };
    const perm = pool.promote_keep_lazy(raw) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.EvalFailed,
    };
    cache[ci] = perm;
    return perm;
}

pub const CoreRuntime = struct {
    model: core_ir.CoreModel = .{},
    groups: CoreGroups = .{},
    pool: ?*ValuePool = null,
    std_ctx: stdlib.Ctx = undefined,
    ready: bool = false,

    pub fn init_with_model(
        self: *CoreRuntime,
        gpa: Allocator,
        model: core_ir.CoreModel,
        strings: *intern.StringPool,
    ) SymError!void {
        assert(!self.ready);
        assert(strings.buckets.items.len > 0);
        self.model = model;
        var model_owned = true;
        errdefer if (model_owned) self.model.deinit(gpa);
        self.groups = try CoreGroups.from_model(gpa, &self.model);
        var groups_owned = true;
        errdefer if (groups_owned) self.groups.deinit(gpa);
        const pool = core_ir_const.init_const_pool(gpa, strings) catch |err|
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.Unsupported, error.EvalFailed => error.Unsupported,
            };
        self.pool = pool;
        self.std_ctx = stdlib.Ctx.init(gpa, pool);
        model_owned = false;
        groups_owned = false;
        self.ready = true;
    }

    pub fn deinit(self: *CoreRuntime, gpa: Allocator) void {
        assert(self.groups.init.len < invalid);
        assert(self.groups.actions.len < invalid);
        if (!self.ready) return;
        self.std_ctx.deinit();
        if (self.pool) |p| core_ir_const.destroy_const_pool(gpa, p);
        self.groups.deinit(gpa);
        self.model.deinit(gpa);
        self.* = .{};
    }
};

pub const CoreGroups = struct {
    init: []const core_ir.PinsGroup = &.{},
    actions: []const core_ir.PinsGroup = &.{},
    invariants: []const core_ir.PinsGroup = &.{},
    constraints: []const core_ir.PinsGroup = &.{},
    action_constraints: []const core_ir.PinsGroup = &.{},
    assumes: []const core_ir.PinsGroup = &.{},

    pub fn from_model(gpa: Allocator, model: *const core_ir.CoreModel) SymError!CoreGroups {
        assert(model.groups.len < invalid);
        var out: CoreGroups = .{};
        errdefer out.deinit(gpa);
        var lists: [6]std.ArrayList(core_ir.PinsGroup) = @splat(.empty);
        errdefer for (&lists) |*l| l.deinit(gpa);
        for (model.groups) |g| {
            const idx: usize = switch (g.kind) {
                .init => 0,
                .action => 1,
                .invariant => 2,
                .constraint => 3,
                .action_constraint => 4,
                .assume => 5,
                else => continue,
            };
            try lists[idx].append(gpa, g);
        }
        out.init = try lists[0].toOwnedSlice(gpa);
        out.actions = try lists[1].toOwnedSlice(gpa);
        out.invariants = try lists[2].toOwnedSlice(gpa);
        out.constraints = try lists[3].toOwnedSlice(gpa);
        out.action_constraints = try lists[4].toOwnedSlice(gpa);
        out.assumes = try lists[5].toOwnedSlice(gpa);
        return out;
    }

    pub fn deinit(self: *CoreGroups, gpa: Allocator) void {
        assert(self.init.len < invalid);
        assert(self.actions.len < invalid);
        gpa.free(self.init);
        gpa.free(self.actions);
        gpa.free(self.invariants);
        gpa.free(self.constraints);
        gpa.free(self.action_constraints);
        gpa.free(self.assumes);
        self.* = .{};
    }
};

pub const invalid = intern.invalid_id;
pub const none_val = value.none;

pub const max_fcn_dom: u32 = 64;
pub const max_quant_expand: u32 = 64;
pub const max_lower_steps: u32 = 500_000;
pub const max_lower_frames: u32 = 4096;
pub const max_call_depth: u32 = 32;
pub const max_schema_steps: u32 = 65_536;
pub const max_except_path: usize = 16;
pub const const_eval_budget: u64 = 100_000;

comptime {
    assert(max_fcn_dom <= 256);
    assert(max_quant_expand <= 256);
    assert(max_call_depth <= 128);
    assert(max_except_path <= 64);
}

pub const SymError = error{
    OutOfMemory,
    Unsupported,
    ArithmeticOverflow,
    EvalFailed,
};

pub const Polarity = enum(u8) {
    pos,
    neg,
    both,

    pub fn flip(self: Polarity) Polarity {
        comptime assert(@typeInfo(Polarity).@"enum".field_names.len == 3);
        return switch (self) {
            .pos => .neg,
            .neg => .pos,
            .both => .both,
        };
    }
};

/// Fixed-capacity LIFO of `T` for bounded iterative node scans.
pub fn BoundedStack(T: type, comptime cap: usize) type {
    return struct {
        const Self = @This();

        items: [cap]T = undefined,
        len: usize = 0,

        /// False, leaving the stack unchanged, when it is full.
        pub fn push(st: *Self, t: T) bool {
            assert(st.len <= cap);
            if (st.len >= cap) return false;
            st.items[st.len] = t;
            st.len += 1;
            return true;
        }

        pub fn pop(st: *Self) T {
            assert(st.len > 0);
            st.len -= 1;
            return st.items[st.len];
        }
    };
}

/// Explicit task stack plus result stack for an iterative tree walk.
pub fn Walk(Task: type, comptime cap: usize, Res: type) type {
    return struct {
        const Self = @This();

        gpa: Allocator,
        stack: [cap]Task = undefined,
        sp: usize = 0,
        res: std.ArrayList(Res) = .empty,

        pub fn deinit(w: *Self) void {
            assert(w.sp <= w.stack.len);
            assert(w.res.items.len < invalid);
            mem_util.deinit_fields(w, w.gpa);
        }

        pub fn push(w: *Self, t: Task) void {
            assert(w.sp < w.stack.len);
            w.stack[w.sp] = t;
            w.sp += 1;
        }

        /// Moves `top` to its combine stage over the children pushed after the results so far.
        pub fn open_stage(w: *const Self, top: *Task) void {
            assert(top.stage == 0);
            assert(w.sp > 0);
            assert(w.sp <= w.stack.len);
            top.stage = 1;
            top.base = @intCast(w.res.items.len);
        }

        /// Replaces the results from `base` on with their combined `built` value.
        pub fn close_with(w: *Self, base: u32, built: Res) SymError!void {
            assert(w.sp > 0);
            assert(base <= w.res.items.len);
            w.res.items.len = base;
            try w.res.append(w.gpa, built);
            w.sp -= 1;
        }
    };
}

/// Iterative safe upper-bound check for lazy sets whose `known_size` is -1 (never enumerates!).
pub fn is_bounded_small_set(pool: *const value.ValuePool, root: ValueId, limit: u32) bool {
    assert(root != none_val);
    assert(limit <= 256);
    assert(pool.is_set(root));
    var st: BoundedStack(ValueId, 32) = .{};
    _ = st.push(root);
    var steps: u32 = 0;
    while (st.len > 0) : (steps += 1) {
        if (steps >= 64) return false;
        const cur = st.pop();
        if (!pool.is_set(cur)) return false;
        const sz = pool.known_size(cur);
        if (sz >= 0) {
            if (sz > limit) return false;
            continue;
        }
        const e = pool.get(cur);
        switch (e.tag) {
            .set_enum => if (e.n > limit) return false,
            .cup, .cap => if (!(st.push(e.a) and st.push(e.b))) return false,
            .diff => if (!st.push(e.a)) return false,
            .union_set => {
                if (e.n > limit) return false;
                for (0..e.n) |i| {
                    if (!st.push(pool.kid(cur, @intCast(i)))) return false;
                }
            },
            else => return false,
        }
    }
    return true;
}

/// Enumerates a constant finite set `sv` ONLY when size `<= limit` (never `1..10^9`).
pub fn collect_small_set(
    gpa: Allocator,
    pool: *ValuePool,
    sv: ValueId,
    limit: u32,
    out: *std.ArrayList(ValueId),
) SymError!bool {
    assert(sv != none_val);
    assert(limit <= 256);
    if (!pool.is_set(sv)) return false;
    const sz = pool.known_size(sv);
    if (sz > limit) return false;
    if (sz < 0 and !is_bounded_small_set(pool, sv, limit)) return false;
    const c = pool.elems(sv) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return false,
    };
    const n = pool.elem_count(c);
    if (n > limit) return false;
    try out.ensureUnusedCapacity(gpa, n);
    var k: u32 = 0;
    while (k < n) : (k += 1) {
        const perm = pool.promote_keep_lazy(pool.elem_at(c, k)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return false,
        };
        out.appendAssumeCapacity(perm);
    }
    return true;
}

pub const EnumTable = struct {
    vals: std.ArrayList(ValueId) = .empty,
    map: std.AutoHashMapUnmanaged(ValueId, u32) = .empty,
    frozen: bool = false,

    pub fn deinit(self: *EnumTable, gpa: Allocator) void {
        assert(self.vals.items.len == self.map.count());
        assert(self.vals.items.len < invalid);
        mem_util.deinit_fields(self, gpa);
    }

    pub fn freeze(self: *EnumTable) void {
        assert(self.vals.items.len == self.map.count());
        assert(self.vals.items.len < invalid);
        self.frozen = true;
    }

    pub fn intern_val(self: *EnumTable, gpa: Allocator, pool: *ValuePool, v: ValueId) SymError!u32 {
        assert(v != none_val);
        const tag = pool.tag(v);
        assert(tag == .str_v or tag == .model_v);
        const perm = pool.promote(v) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.EvalFailed => return error.EvalFailed,
        };
        if (self.map.get(perm)) |code| return code;
        if (self.frozen) return error.Unsupported;
        const code: u32 = @intCast(self.vals.items.len);
        try self.vals.append(gpa, perm);
        try self.map.put(gpa, perm, code);
        assert(self.vals.items.len == self.map.count());
        return code;
    }

    pub fn decode(self: *const EnumTable, code: i128) ?ValueId {
        assert(self.vals.items.len == self.map.count());
        if (code < 0 or code >= @as(i128, @intCast(self.vals.items.len))) return null;
        return self.vals.items[@intCast(code)];
    }
};

pub const SchemaKind = enum(u8) { int, bool_t, enum_t, record, tuple, fcn, fin_set };

pub const SchemaField = struct {
    name: StrId,
    schema: u32,
};

pub const SchemaNode = struct {
    kind: SchemaKind,
    start: u32 = 0,
    len: u32 = 0,
    elem: u32 = invalid,
};

pub const SchemaPool = struct {
    nodes: std.ArrayList(SchemaNode) = .empty,
    fields: std.ArrayList(SchemaField) = .empty,
    elems: std.ArrayList(u32) = .empty,
    keys: std.ArrayList(ValueId) = .empty,

    pub fn deinit(self: *SchemaPool, gpa: Allocator) void {
        assert(self.nodes.items.len < invalid);
        assert(self.fields.items.len < invalid);
        mem_util.deinit_fields(self, gpa);
    }

    pub fn add(self: *SchemaPool, gpa: Allocator, n: SchemaNode) SymError!u32 {
        assert(self.nodes.items.len < invalid);
        const id: u32 = @intCast(self.nodes.items.len);
        try self.nodes.append(gpa, n);
        assert(self.nodes.items.len == @as(usize, id) + 1);
        return id;
    }

    pub fn add_prim(self: *SchemaPool, gpa: Allocator, k: SchemaKind) SymError!u32 {
        assert(k == .int or k == .bool_t or k == .enum_t);
        return self.add(gpa, .{ .kind = k });
    }

    pub fn add_tuple(self: *SchemaPool, gpa: Allocator, kids: []const u32) SymError!u32 {
        assert(kids.len <= max_fcn_dom);
        const start: u32 = @intCast(self.elems.items.len);
        try self.elems.appendSlice(gpa, kids);
        return self.add(gpa, .{ .kind = .tuple, .start = start, .len = @intCast(kids.len) });
    }

    pub fn add_record(self: *SchemaPool, gpa: Allocator, flds: []const SchemaField) SymError!u32 {
        assert(flds.len > 0);
        assert(flds.len <= max_fcn_dom);
        var sorted: std.ArrayList(SchemaField) = .empty;
        defer sorted.deinit(gpa);
        try sorted.appendSlice(gpa, flds);
        std.mem.sort(SchemaField, sorted.items, {}, struct {
            fn lt(_: void, a: SchemaField, b: SchemaField) bool {
                return a.name < b.name;
            }
        }.lt);
        const start: u32 = @intCast(self.fields.items.len);
        try self.fields.appendSlice(gpa, sorted.items);
        return self.add(gpa, .{ .kind = .record, .start = start, .len = @intCast(flds.len) });
    }

    /// Canonicalizes `1..n` -> `.tuple`, all-strings -> `.record`, general -> `.fcn`.
    pub fn add_fcn_canon(
        self: *SchemaPool,
        gpa: Allocator,
        pool: *const ValuePool,
        dom: []const ValueId,
        elem_schema: u32,
    ) SymError!u32 {
        assert(elem_schema < self.nodes.items.len);
        if (dom.len == 0 or dom.len > max_fcn_dom) return error.Unsupported;
        if (pool.is_one_to_n(dom)) {
            var kids: [max_fcn_dom]u32 = undefined;
            for (0..dom.len) |i| kids[i] = elem_schema;
            return self.add_tuple(gpa, kids[0..dom.len]);
        }
        var all_str = true;
        for (dom) |k| {
            if (pool.tag(k) != .str_v) {
                all_str = false;
                break;
            }
        }
        if (all_str) {
            var flds: [max_fcn_dom]SchemaField = undefined;
            for (dom, 0..) |k, i| {
                flds[i] = .{ .name = pool.str_of(k), .schema = elem_schema };
            }
            return self.add_record(gpa, flds[0..dom.len]);
        }
        const start: u32 = @intCast(self.keys.items.len);
        try self.keys.appendSlice(gpa, dom);
        return self.add(gpa, .{
            .kind = .fcn,
            .start = start,
            .len = @intCast(dom.len),
            .elem = elem_schema,
        });
    }

    pub fn add_fin_set(self: *SchemaPool, gpa: Allocator, dom: []const ValueId) SymError!u32 {
        assert(self.nodes.items.len < invalid);
        assert(self.keys.items.len < invalid);
        if (dom.len > max_fcn_dom) return error.Unsupported;
        const start: u32 = @intCast(self.keys.items.len);
        try self.keys.appendSlice(gpa, dom);
        return self.add(gpa, .{ .kind = .fin_set, .start = start, .len = @intCast(dom.len) });
    }

    pub fn merge_fin_set(
        self: *SchemaPool,
        gpa: Allocator,
        pool: *ValuePool,
        a: u32,
        b: u32,
    ) SymError!u32 {
        assert(a < self.nodes.items.len);
        assert(b < self.nodes.items.len);
        const na = self.nodes.items[a];
        const nb = self.nodes.items[b];
        assert(na.kind == .fin_set);
        assert(nb.kind == .fin_set);
        if (na.len == 0) return b;
        if (nb.len == 0) return a;
        var raw: std.ArrayList(ValueId) = .empty;
        defer raw.deinit(gpa);
        try raw.appendSlice(gpa, self.keys.items[na.start..][0..na.len]);
        try raw.appendSlice(gpa, self.keys.items[nb.start..][0..nb.len]);
        const sv = pool.mk_set(raw.items) catch return error.EvalFailed;
        var merged: std.ArrayList(ValueId) = .empty;
        defer merged.deinit(gpa);
        if (!try collect_small_set(gpa, pool, sv, max_fcn_dom, &merged)) return error.Unsupported;
        return self.add_fin_set(gpa, merged.items);
    }

    const MergeTask = struct { a: u32, b: u32, stage: u8 = 0, base: u32 = 0 };
    const MergeWalk = Walk(MergeTask, 128, u32);

    /// Iterative schema join: merges `.fin_set` element universes and verifies structural match.
    pub fn merge_schemas(
        self: *SchemaPool,
        gpa: Allocator,
        pool: *ValuePool,
        a0: u32,
        b0: u32,
    ) SymError!?u32 {
        assert(a0 < self.nodes.items.len);
        assert(b0 < self.nodes.items.len);
        assert(pool.consistent());
        var w: MergeWalk = .{ .gpa = gpa };
        defer w.deinit();
        w.push(.{ .a = a0, .b = b0 });
        var steps: u32 = 0;
        while (w.sp > 0) : (steps += 1) {
            assert(steps < 2048);
            const top = &w.stack[w.sp - 1];
            if (top.stage == 0) {
                const st = (try self.open_merge_task(pool, top, &w)) orelse return null;
                if (st) w.sp -= 1;
                continue;
            }
            const built = try self.close_merge_task(gpa, top.*, w.res.items[top.base..]);
            try w.close_with(top.base, built);
        }
        assert(w.res.items.len == 1);
        return w.res.items[0];
    }

    fn keys_equal(
        self: *const SchemaPool,
        pool: *ValuePool,
        na: SchemaNode,
        nb: SchemaNode,
    ) error{OutOfMemory}!bool {
        assert(na.kind == nb.kind);
        assert(pool.consistent());
        if (na.len != nb.len) return false;
        const ka = self.keys.items[na.start..][0..na.len];
        const kb = self.keys.items[nb.start..][0..nb.len];
        for (ka, kb) |a, b| {
            const eq = pool.value_eq(a, b) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                else => false,
            };
            if (!eq) return false;
        }
        return true;
    }

    fn open_merge_task(
        self: *SchemaPool,
        pool: *ValuePool,
        top: *MergeTask,
        w: *MergeWalk,
    ) SymError!?bool {
        assert(w.sp > 0);
        assert(w.sp <= w.stack.len);
        assert(top.a < self.nodes.items.len);
        assert(top.b < self.nodes.items.len);
        if (top.a == top.b or try self.eql(pool, top.a, top.b)) {
            try w.res.append(w.gpa, top.a);
            return true;
        }
        const na = self.nodes.items[top.a];
        const nb = self.nodes.items[top.b];
        if (na.kind != nb.kind) return null;
        switch (na.kind) {
            .int, .bool_t, .enum_t => unreachable,
            .fin_set => {
                try w.res.append(w.gpa, try self.merge_fin_set(w.gpa, pool, top.a, top.b));
                return true;
            },
            .tuple, .record, .fcn => return try self.push_merge_kids(na, nb, top, w, pool),
        }
    }

    fn push_merge_kids(
        self: *const SchemaPool,
        na: SchemaNode,
        nb: SchemaNode,
        top: *MergeTask,
        w: *MergeWalk,
        pool: *ValuePool,
    ) error{OutOfMemory}!?bool {
        assert(na.kind == nb.kind);
        assert(w.sp <= w.stack.len);
        assert(na.kind == .tuple or na.kind == .record or na.kind == .fcn);
        if (na.len != nb.len) return null;
        if (na.kind == .fcn) {
            if (!(try self.keys_equal(pool, na, nb)) or w.sp >= w.stack.len) return null;
            w.open_stage(top);
            w.push(.{ .a = na.elem, .b = nb.elem });
            return false;
        }
        if (w.sp + na.len > w.stack.len) return null;
        w.open_stage(top);
        var k: usize = na.len;
        while (k > 0) {
            k -= 1;
            const pair = if (na.kind == .tuple)
                .{ self.elems.items[na.start + k], self.elems.items[nb.start + k] }
            else blk: {
                const fa = self.fields.items[na.start + k];
                const fb = self.fields.items[nb.start + k];
                if (fa.name != fb.name) return null;
                break :blk .{ fa.schema, fb.schema };
            };
            w.push(.{ .a = pair[0], .b = pair[1] });
        }
        return false;
    }

    fn close_merge_task(
        self: *SchemaPool,
        gpa: Allocator,
        top: MergeTask,
        kids: []const u32,
    ) SymError!u32 {
        assert(top.stage == 1);
        assert(top.a < self.nodes.items.len);
        const na = self.nodes.items[top.a];
        assert(na.kind == .tuple or na.kind == .record or na.kind == .fcn);
        return switch (na.kind) {
            .tuple => self.add_tuple(gpa, kids),
            .record => blk: {
                assert(kids.len == na.len);
                assert(na.len <= max_fcn_dom);
                var flds: [max_fcn_dom]SchemaField = undefined;
                for (0..na.len) |i| {
                    flds[i] = .{
                        .name = self.fields.items[na.start + i].name,
                        .schema = kids[i],
                    };
                }
                break :blk self.add_record(gpa, flds[0..na.len]);
            },
            .fcn => self.add(gpa, .{
                .kind = .fcn,
                .start = na.start,
                .len = na.len,
                .elem = kids[0],
            }),
            else => unreachable,
        };
    }

    const PairMode = enum { eql, contained };

    fn pair_check(
        self: *const SchemaPool,
        pool: *ValuePool,
        a0: u32,
        b0: u32,
        mode: PairMode,
    ) error{OutOfMemory}!bool {
        assert(a0 < self.nodes.items.len);
        assert(b0 < self.nodes.items.len);
        assert(pool.consistent());
        var stack: [128][2]u32 = undefined;
        var sp: usize = 1;
        stack[0] = .{ a0, b0 };
        var steps: u32 = 0;
        while (sp > 0) : (steps += 1) {
            assert(steps < 1024);
            sp -= 1;
            const a = stack[sp][0];
            const b = stack[sp][1];
            if (a == b) continue;
            const na = self.nodes.items[a];
            const nb = self.nodes.items[b];
            if (na.kind != nb.kind) return false;
            if (mode == .eql and na.len != nb.len) return false;
            if (!try self.step_pair_check(pool, na, nb, mode, &stack, &sp)) return false;
        }
        return true;
    }

    fn step_pair_check(
        self: *const SchemaPool,
        pool: *ValuePool,
        na: SchemaNode,
        nb: SchemaNode,
        mode: PairMode,
        stack: *[128][2]u32,
        sp: *usize,
    ) error{OutOfMemory}!bool {
        assert(na.kind == nb.kind);
        assert(sp.* <= stack.len);
        switch (na.kind) {
            .int, .bool_t, .enum_t => return true,
            .fin_set => {
                if (mode == .eql) return self.keys_equal(pool, na, nb);
                for (self.keys.items[na.start..][0..na.len]) |ka| {
                    var found = false;
                    for (self.keys.items[nb.start..][0..nb.len]) |kb| {
                        const eq = ka == kb or (pool.value_eq(ka, kb) catch |e| switch (e) {
                            error.OutOfMemory => return error.OutOfMemory,
                            else => false,
                        });
                        if (eq) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) return false;
                }
                return true;
            },
            .tuple, .record => {
                if (na.len != nb.len or sp.* + na.len > stack.len) return false;
                for (0..na.len) |i| {
                    const pair = if (na.kind == .tuple)
                        .{ self.elems.items[na.start + i], self.elems.items[nb.start + i] }
                    else blk: {
                        const fa = self.fields.items[na.start + i];
                        const fb = self.fields.items[nb.start + i];
                        if (fa.name != fb.name) return false;
                        break :blk .{ fa.schema, fb.schema };
                    };
                    stack[sp.*] = pair;
                    sp.* += 1;
                }
                return true;
            },
            .fcn => {
                if (!(try self.keys_equal(pool, na, nb)) or sp.* >= stack.len) return false;
                stack[sp.*] = .{ na.elem, nb.elem };
                sp.* += 1;
                return true;
            },
        }
    }

    /// Iterative containment check: true iff every value matching `sub0` also fits `sup0`.
    pub fn schema_contained_in(
        self: *const SchemaPool,
        pool: *ValuePool,
        sub0: u32,
        sup0: u32,
    ) error{OutOfMemory}!bool {
        return self.pair_check(pool, sub0, sup0, .contained);
    }

    pub fn schema_is_bounded(self: *const SchemaPool, sid: u32) bool {
        assert(sid < self.nodes.items.len);
        assert(self.nodes.items.len < invalid);
        const k = self.nodes.items[sid].kind;
        return k == .fin_set or k == .tuple or k == .record or k == .fcn;
    }

    /// Iterative structural equality check between two schemas.
    pub fn eql(
        self: *const SchemaPool,
        pool: *ValuePool,
        a0: u32,
        b0: u32,
    ) error{OutOfMemory}!bool {
        return self.pair_check(pool, a0, b0, .eql);
    }
};
