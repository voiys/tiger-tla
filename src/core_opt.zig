//! Bounded `< 0.2 ms` directional rewrite pipeline over immutable `core_ir.CoreModel`.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero writes to `ModelEnv.cells`. Zero recursion.
//! Runs up to `OptBudget.max_rounds` of:
//! - Pass 1: recursive `Sum` -> `sum_fold`, `set_filter = {}`, `x \in set_filter`, plugin erasure
//! - Pass 2: hygienic `LET`/lambda/small-op inlining, dead `LET` drop, `tuple_proj(tuple, i)`
//! - Pass 3: bounded constant folding using a dedicated `ValuePool` (zero `ModelEnv` call)
//! - Pass 4: `DomId` forward lattice propagation + `may_error` tightening + PINS recompute
//! - Pass 5: one-point rule, `u64`-mask N-bound pushdown, `tdom` ordering, scoped hash-consed CSE

const std = @import("std");
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const mem_util = @import("mem_util.zig");
const value = @import("value.zig");

const compact_mod = @import("core_opt_compact.zig");
const cse_mod = @import("core_opt_cse.zig");
const dom_mod = @import("core_opt_dom.zig");
const fold_mod = @import("core_opt_fold.zig");
const passes = @import("core_opt_passes.zig");

const assert = std.debug.assert;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const CoreModel = core_ir.CoreModel;
const SrcLoc = core_ir.SrcLoc;
const ValuePool = value.ValuePool;
const invalid = core_ir.invalid_id;

pub const OptError = error{OutOfMemory};

pub const OptBudget = struct {
    max_steps: u32 = 32_768,
    max_nodes: u32 = 65_536,
    max_inline_size: u16 = 24,
    max_rounds: u8 = 2,
    io: ?std.Io = null,
};

pub const OptStats = struct {
    rounds: u8 = 0,
    steps: u32 = 0,
    elapsed_ns: u64 = 0,
    folded: u32 = 0,
    inlined: u32 = 0,
    hoisted: u32 = 0,
    one_point: u32 = 0,
    cse: u32 = 0,
    sum_folds: u32 = 0,
};

pub const OptResult = struct {
    model: CoreModel,
    stats: OptStats,
};

pub const OptCtx = struct {
    gpa: std.mem.Allocator,
    pool: *ValuePool,
    budget: OptBudget,
    stats: OptStats = .{},
    steps: u32 = 0,
    tags: std.ArrayList(core_ir.ExprTag) = .empty,
    a: std.ArrayList(u32) = .empty,
    b: std.ArrayList(u32) = .empty,
    c: std.ArrayList(u32) = .empty,
    locs: std.ArrayList(SrcLoc) = .empty,
    meta: std.ArrayList(core_ir.ExprMeta) = .empty,
    extra_ids: std.ArrayList(ExprId) = .empty,
    extra_syms: std.ArrayList(SymId) = .empty,
    fields: std.ArrayList(core_ir.CoreField) = .empty,
    fcn_defs: std.ArrayList(core_ir.FcnDefInfo) = .empty,
    except_steps: std.ArrayList(core_ir.ExceptStep) = .empty,
    consts: std.ArrayList(value.ValueId) = .empty,
    syms: std.ArrayList(core_ir.SymInfo) = .empty,
    doms: core_ir.DomStore = .{},
    const_pool: ?*ValuePool = null,
    var_names: []core_ir.StrId = &.{},
    var_doms: []core_ir.DomId = &.{},
    groups: []core_ir.PinsGroup = &.{},
    defs: []core_ir.CoreDef = &.{},
    action_dirty_inv: []u64 = &.{},
    any_shadowed_ops: u64 = 0,
    check_deadlock: bool = true,
    has_next: bool = false,
    var_count: u16 = 0,

    fn init_clone(
        gpa: std.mem.Allocator,
        src: *const CoreModel,
        pool: *ValuePool,
        budget: OptBudget,
    ) !OptCtx {
        assert(src.ir.tags.len == src.ir.meta.len);
        assert(src.var_names.len == src.var_count);
        var self: OptCtx = .{
            .gpa = gpa,
            .pool = pool,
            .budget = budget,
            .any_shadowed_ops = src.any_shadowed_ops,
            .check_deadlock = src.check_deadlock,
            .has_next = src.has_next,
            .var_count = src.var_count,
        };
        errdefer self.deinit();
        self.var_names = try gpa.dupe(core_ir.StrId, src.var_names);
        self.var_doms = try gpa.dupe(core_ir.DomId, src.var_doms);
        self.groups = try gpa.dupe(core_ir.PinsGroup, src.groups);
        self.defs = try gpa.dupe(core_ir.CoreDef, src.defs);
        self.action_dirty_inv = try gpa.dupe(u64, src.action_dirty_inv);
        inline for (.{
            "tags",
            "a",
            "b",
            "c",
            "locs",
            "meta",
            "extra_ids",
            "extra_syms",
            "fields",
            "fcn_defs",
            "except_steps",
            "syms",
        }) |nm| {
            try @field(self, nm).appendSlice(gpa, @field(src.ir, nm));
        }
        const cloned = core_ir_const.clone_consts_pool(
            gpa,
            pool.strings,
            src.ir.const_pool,
            src.ir.consts,
        ) catch return error.OutOfMemory;
        self.const_pool = cloned.pool;
        defer gpa.free(cloned.consts);
        try self.consts.appendSlice(gpa, cloned.consts);
        try self.doms.nodes.appendSlice(gpa, src.ir.doms.nodes.items);
        try self.doms.vals.appendSlice(gpa, src.ir.doms.vals.items);
        try self.doms.elems.appendSlice(gpa, src.ir.doms.elems.items);
        try self.doms.fields.appendSlice(gpa, src.ir.doms.fields.items);
        return self;
    }

    fn deinit(self: *OptCtx) void {
        self.doms.deinit(self.gpa);
        if (self.const_pool) |cp| core_ir_const.destroy_const_pool(self.gpa, cp);
        self.gpa.free(self.var_names);
        self.gpa.free(self.var_doms);
        self.gpa.free(self.groups);
        self.gpa.free(self.defs);
        self.gpa.free(self.action_dirty_inv);
        mem_util.deinit_fields_except(self, self.gpa, &.{
            "gpa",
            "pool",
            "budget",
            "stats",
            "steps",
            "doms",
            "const_pool",
            "var_names",
            "var_doms",
            "groups",
            "defs",
            "action_dirty_inv",
            "any_shadowed_ops",
            "check_deadlock",
            "has_next",
            "var_count",
        });
    }

    pub fn over_budget(self: *const OptCtx) bool {
        assert(self.budget.max_steps > 0);
        assert(self.budget.max_nodes > 0);
        return self.steps >= self.budget.max_steps or
            self.tags.items.len >= self.budget.max_nodes;
    }

    pub fn op_of(self: *const OptCtx, id: ExprId) CoreOp {
        assert(id < self.tags.items.len);
        assert(self.tags.items[id] == .op);
        return @fromBackingInt(@intCast(@as(u8, @intCast(self.a.items[id]))));
    }

    pub fn int_lit_val(self: *const OptCtx, id: ExprId) i64 {
        assert(id < self.tags.items.len);
        assert(self.tags.items[id] == .int_lit);
        const bits: u64 = @as(u64, self.a.items[id]) | (@as(u64, self.b.items[id]) << 32);
        return @bitCast(bits);
    }

    pub fn ids_slice(self: *const OptCtx, start: u32, len: u32) []const ExprId {
        const end: usize = @as(usize, start) + len;
        assert(end <= self.extra_ids.items.len);
        assert(start <= end);
        return self.extra_ids.items[start..end];
    }

    pub fn add_sym(self: *OptCtx, info: core_ir.SymInfo) !SymId {
        const id: SymId = @intCast(self.syms.items.len);
        assert(id < invalid);
        try self.syms.append(self.gpa, info);
        return id;
    }

    pub fn emit(
        self: *OptCtx,
        tag: core_ir.ExprTag,
        av: u32,
        bv: u32,
        cv: u32,
        loc: SrcLoc,
    ) !ExprId {
        const id: ExprId = @intCast(self.tags.items.len);
        assert(id < invalid);
        assert(self.tags.items.len == self.meta.items.len);
        try self.tags.append(self.gpa, tag);
        try self.a.append(self.gpa, av);
        try self.b.append(self.gpa, bv);
        try self.c.append(self.gpa, cv);
        try self.locs.append(self.gpa, loc);
        try self.meta.append(self.gpa, .{});
        return id;
    }

    pub fn emit_int(self: *OptCtx, v: i64, loc: SrcLoc) !ExprId {
        assert(self.tags.items.len < invalid);
        assert(self.tags.items.len == self.locs.items.len);
        const bits: u64 = @bitCast(v);
        return self.emit(.int_lit, @truncate(bits), @truncate(bits >> 32), 0, loc);
    }

    pub fn emit_op(self: *OptCtx, kind: CoreOp, args: []const ExprId, loc: SrcLoc) !ExprId {
        const start: u32 = @intCast(self.extra_ids.items.len);
        assert(start < invalid);
        try self.extra_ids.appendSlice(self.gpa, args);
        return self.emit(.op, @backingInt(kind), start, @intCast(args.len), loc);
    }

    pub fn node_size(self: *const OptCtx, root: ExprId) u32 {
        assert(root < self.tags.items.len);
        assert(self.tags.items.len == self.a.items.len);
        var stack: [64]ExprId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        var cnt: u32 = 0;
        while (sp > 0 and cnt < 512) {
            sp -= 1;
            const cur = stack[sp];
            cnt += 1;
            push_children_fixed(self, cur, &stack, &sp);
        }
        return cnt;
    }

    pub fn has_free_sym(self: *const OptCtx, root: ExprId, target: SymId) bool {
        assert(root < self.tags.items.len);
        assert(target < self.syms.items.len);
        var stack: std.ArrayList(ExprId) = .empty;
        defer stack.deinit(self.gpa);
        stack.append(self.gpa, root) catch return true;
        while (stack.pop()) |cur| {
            const tag = self.tags.items[cur];
            if (tag == .local_ref) {
                if (self.a.items[cur] == target) return true;
                continue;
            }
            if ((tag == .let_bind or is_single_binder(tag)) and self.a.items[cur] == target) {
                stack.append(self.gpa, self.b.items[cur]) catch return true;
                continue;
            }
            if (tag == .temporal_quant and self.a.items[cur] == target) continue;
            if (tag == .lambda and lambda_binds_sym(self, cur, target)) continue;
            if (tag == .fcn_def) {
                const fd = self.fcn_defs.items[self.a.items[cur]];
                stack.append(self.gpa, fd.set_expr) catch return true;
                if (fd.sym != target and fd.rec_sym != target) {
                    stack.append(self.gpa, fd.body) catch return true;
                }
                continue;
            }
            if (tag == .except_one) {
                const es = self.except_steps.items[self.a.items[cur]];
                stack.append(self.gpa, es.base) catch return true;
                if (!es.is_field) stack.append(self.gpa, es.key_or_field) catch return true;
                if (es.val_sym != target) stack.append(self.gpa, es.val_expr) catch return true;
                continue;
            }
            compact_mod.push_children_list(self, cur, &stack) catch return true;
        }
        return false;
    }

    pub fn subst_sym_clone(self: *OptCtx, root: ExprId, from_sym: SymId, to_expr: ExprId) !ExprId {
        assert(root < self.tags.items.len);
        assert(from_sym == invalid or from_sym < self.syms.items.len);
        return compact_mod.subst_sym_hygienic(self, root, from_sym, to_expr);
    }

    pub fn apply_replacements(self: *OptCtx, repl: []const ExprId) !void {
        assert(repl.len <= self.tags.items.len);
        assert(self.groups.len < invalid);
        for (0..repl.len) |i| self.remap_node_children(@intCast(i), repl);
        for (self.groups) |*g| g.root = get_repl(repl, g.root);
        for (self.defs) |*d| d.body = get_repl(repl, d.body);
    }

    fn remap_node_children(self: *OptCtx, id: ExprId, repl: []const ExprId) void {
        assert(id < self.tags.items.len);
        assert(repl.len <= self.tags.items.len);
        const i: usize = id;
        switch (self.tags.items[i]) {
            .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => {
                if (self.tags.items[i] == .apply_expr or self.tags.items[i] == .fcn_apply) {
                    self.a.items[i] = get_repl(repl, self.a.items[i]);
                }
                const s = self.b.items[i];
                const e = s + self.c.items[i];
                for (self.extra_ids.items[s..e]) |*cid| cid.* = get_repl(repl, cid.*);
            },
            .field_get, .tuple_proj => self.a.items[i] = get_repl(repl, self.a.items[i]),
            .if_expr => {
                self.a.items[i] = get_repl(repl, self.a.items[i]);
                self.b.items[i] = get_repl(repl, self.b.items[i]);
                self.c.items[i] = get_repl(repl, self.c.items[i]);
            },
            .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
                self.b.items[i] = get_repl(repl, self.b.items[i]);
                self.c.items[i] = get_repl(repl, self.c.items[i]);
            },
            .fcn_def => {
                const fd = &self.fcn_defs.items[self.a.items[i]];
                fd.set_expr = get_repl(repl, fd.set_expr);
                fd.body = get_repl(repl, fd.body);
            },
            .record, .record_set => {
                const s = self.a.items[i];
                const e = s + self.b.items[i];
                for (self.fields.items[s..e]) |*fd| fd.expr = get_repl(repl, fd.expr);
            },
            .except_one => {
                const es = &self.except_steps.items[self.a.items[i]];
                es.base = get_repl(repl, es.base);
                if (!es.is_field) es.key_or_field = get_repl(repl, es.key_or_field);
                es.val_expr = get_repl(repl, es.val_expr);
            },
            .lambda => self.c.items[i] = get_repl(repl, self.c.items[i]),
            .temporal_quant => self.b.items[i] = get_repl(repl, self.b.items[i]),
            else => {},
        }
    }

    fn as_view(self: *OptCtx) CoreModel {
        assert(self.tags.items.len == self.meta.items.len);
        assert(self.var_names.len == self.var_count);
        return .{
            .ir = .{
                .tags = self.tags.items,
                .a = self.a.items,
                .b = self.b.items,
                .c = self.c.items,
                .locs = self.locs.items,
                .meta = self.meta.items,
                .extra_ids = self.extra_ids.items,
                .extra_syms = self.extra_syms.items,
                .fields = self.fields.items,
                .fcn_defs = self.fcn_defs.items,
                .except_steps = self.except_steps.items,
                .consts = self.consts.items,
                .syms = self.syms.items,
                .doms = self.doms,
                .const_pool = self.const_pool,
            },
            .var_names = self.var_names,
            .var_doms = self.var_doms,
            .groups = self.groups,
            .defs = self.defs,
            .action_dirty_inv = self.action_dirty_inv,
            .any_shadowed_ops = self.any_shadowed_ops,
            .check_deadlock = self.check_deadlock,
            .has_next = self.has_next,
            .var_count = self.var_count,
        };
    }

    fn refresh_meta(self: *OptCtx) !void {
        assert(self.tags.items.len == self.meta.items.len);
        assert(self.var_names.len == self.var_count);
        var tmp = self.as_view();
        defer self.doms = tmp.ir.doms;
        try dom_mod.analyze_and_pins(self.gpa, &tmp, self.pool);
    }

    fn finalize_model(self: *OptCtx) !CoreModel {
        assert(self.tags.items.len == self.meta.items.len);
        assert(self.var_names.len == self.var_count);
        var model: CoreModel = .{
            .any_shadowed_ops = self.any_shadowed_ops,
            .check_deadlock = self.check_deadlock,
            .has_next = self.has_next,
            .var_count = self.var_count,
        };
        errdefer model.deinit(self.gpa);
        model.ir.tags = try self.tags.toOwnedSlice(self.gpa);
        model.ir.a = try self.a.toOwnedSlice(self.gpa);
        model.ir.b = try self.b.toOwnedSlice(self.gpa);
        model.ir.c = try self.c.toOwnedSlice(self.gpa);
        model.ir.locs = try self.locs.toOwnedSlice(self.gpa);
        model.ir.meta = try self.meta.toOwnedSlice(self.gpa);
        model.ir.extra_ids = try self.extra_ids.toOwnedSlice(self.gpa);
        model.ir.extra_syms = try self.extra_syms.toOwnedSlice(self.gpa);
        model.ir.fields = try self.fields.toOwnedSlice(self.gpa);
        model.ir.fcn_defs = try self.fcn_defs.toOwnedSlice(self.gpa);
        model.ir.except_steps = try self.except_steps.toOwnedSlice(self.gpa);
        model.ir.consts = try self.consts.toOwnedSlice(self.gpa);
        model.ir.syms = try self.syms.toOwnedSlice(self.gpa);
        model.ir.doms = self.doms;
        self.doms = .{};
        model.ir.const_pool = self.const_pool;
        self.const_pool = null;
        model.var_names = self.var_names;
        self.var_names = &.{};
        model.var_doms = self.var_doms;
        self.var_doms = &.{};
        model.groups = self.groups;
        self.groups = &.{};
        model.defs = self.defs;
        self.defs = &.{};
        model.action_dirty_inv = self.action_dirty_inv;
        self.action_dirty_inv = &.{};
        try dom_mod.analyze_and_pins(self.gpa, &model, self.pool);
        model.verify_invariants();
        return model;
    }
};

fn get_repl(repl: []const ExprId, cid: ExprId) ExprId {
    return if (cid < repl.len) repl[cid] else cid;
}

fn is_single_binder(tag: core_ir.ExprTag) bool {
    return switch (tag) {
        .quant_all, .quant_ex, .choose, .set_filter, .set_map => true,
        else => false,
    };
}

fn lambda_binds_sym(ctx: *const OptCtx, id: ExprId, target: SymId) bool {
    const s = ctx.a.items[id];
    const len = ctx.b.items[id];
    for (ctx.extra_syms.items[s .. s + len]) |ps| {
        if (ps == target) return true;
    }
    return false;
}

fn push_children_fixed(ctx: *const OptCtx, id: ExprId, stack: *[64]ExprId, sp: *usize) void {
    assert(id < ctx.tags.items.len);
    assert(sp.* <= stack.len);
    const push = struct {
        fn one(s: *[64]ExprId, p: *usize, cid: ExprId) void {
            if (p.* < s.len) {
                s[p.*] = cid;
                p.* += 1;
            }
        }
    }.one;
    switch (ctx.tags.items[id]) {
        .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => {
            if (ctx.tags.items[id] == .apply_expr or ctx.tags.items[id] == .fcn_apply) {
                push(stack, sp, ctx.a.items[id]);
            }
            for (ctx.ids_slice(ctx.b.items[id], ctx.c.items[id])) |cid| push(stack, sp, cid);
        },
        .field_get, .tuple_proj => push(stack, sp, ctx.a.items[id]),
        .if_expr => {
            push(stack, sp, ctx.a.items[id]);
            push(stack, sp, ctx.b.items[id]);
            push(stack, sp, ctx.c.items[id]);
        },
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            push(stack, sp, ctx.b.items[id]);
            push(stack, sp, ctx.c.items[id]);
        },
        .fcn_def => {
            const fd = ctx.fcn_defs.items[ctx.a.items[id]];
            push(stack, sp, fd.set_expr);
            push(stack, sp, fd.body);
        },
        .record, .record_set => {
            const s = ctx.a.items[id];
            for (ctx.fields.items[s .. s + ctx.b.items[id]]) |fd| push(stack, sp, fd.expr);
        },
        .except_one => {
            const es = ctx.except_steps.items[ctx.a.items[id]];
            push(stack, sp, es.base);
            if (!es.is_field) push(stack, sp, es.key_or_field);
            push(stack, sp, es.val_expr);
        },
        .lambda => push(stack, sp, ctx.c.items[id]),
        .temporal_quant => push(stack, sp, ctx.b.items[id]),
        else => {},
    }
}

fn count_sym_refs(ctx: *const OptCtx) ![]u32 {
    assert(ctx.syms.items.len < invalid);
    const counts = try ctx.gpa.alloc(u32, ctx.syms.items.len);
    @memset(counts, 0);
    for (ctx.tags.items, 0..) |tag, i| {
        if (tag == .local_ref) counts[ctx.a.items[i]] +|= 1;
    }
    return counts;
}

const PassKind = enum { pass1, pass2, pass3, pass5 };

fn run_pass_loop(
    ctx: *OptCtx,
    kind: PassKind,
    sum_syms: *const std.AutoHashMapUnmanaged(SymId, void),
    refs: []const u32,
) !void {
    const n = ctx.tags.items.len;
    assert(n == ctx.meta.items.len);
    assert(ctx.budget.max_steps > 0);
    const repl = try ctx.gpa.alloc(ExprId, n);
    defer ctx.gpa.free(repl);
    for (repl, 0..) |*r, k| r.* = @intCast(k);
    var i: usize = 0;
    while (i < n and !ctx.over_budget()) : (i += 1) {
        ctx.steps += 1;
        const id: ExprId = @intCast(i);
        ctx.remap_node_children(id, repl);
        repl[i] = switch (kind) {
            .pass1 => try passes.pass1_rewrite_node(ctx, id, sum_syms),
            .pass2 => try fold_mod.pass2_inline_node(ctx, id, refs),
            .pass3 => try fold_mod.pass3_fold_node(ctx, id),
            .pass5 => try passes.pass5_rewrite_node(ctx, id),
        };
    }
    try ctx.apply_replacements(repl);
    try compact_mod.compact_ir(ctx);
    try ctx.refresh_meta();
}

fn run_round(ctx: *OptCtx) !void {
    assert(ctx.tags.items.len == ctx.meta.items.len);
    assert(ctx.budget.max_steps > 0);
    var sum_syms: std.AutoHashMapUnmanaged(SymId, void) = .empty;
    defer sum_syms.deinit(ctx.gpa);
    for (ctx.defs) |d| {
        if (passes.match_recursive_sum(ctx, d)) try sum_syms.put(ctx.gpa, d.sym, {});
    }
    try run_pass_loop(ctx, .pass1, &sum_syms, &.{});
    const refs = try count_sym_refs(ctx);
    defer ctx.gpa.free(refs);
    try run_pass_loop(ctx, .pass2, &sum_syms, refs);
    try run_pass_loop(ctx, .pass3, &sum_syms, &.{});
    try run_pass_loop(ctx, .pass5, &sum_syms, &.{});
    for (ctx.groups) |g| {
        if (!ctx.over_budget()) try cse_mod.run_scoped_cse(ctx, g.root);
    }
    try compact_mod.compact_ir(ctx);
    try ctx.refresh_meta();
}

pub fn optimize(
    gpa: std.mem.Allocator,
    src: *const CoreModel,
    opt_pool: *ValuePool,
    budget: OptBudget,
) OptError!OptResult {
    assert(src.var_names.len == src.var_count);
    assert(opt_pool.consistent());
    const t0: i96 = if (budget.io) |io| std.Io.Timestamp.now(io, .awake).nanoseconds else 0;
    var ctx = try OptCtx.init_clone(gpa, src, opt_pool, budget);
    defer ctx.deinit();
    var r: u8 = 0;
    while (r < budget.max_rounds and !ctx.over_budget()) : (r += 1) {
        const before = ctx.stats.folded + ctx.stats.inlined + ctx.stats.hoisted +
            ctx.stats.one_point + ctx.stats.cse + ctx.stats.sum_folds;
        try run_round(&ctx);
        ctx.stats.rounds += 1;
        const after = ctx.stats.folded + ctx.stats.inlined + ctx.stats.hoisted +
            ctx.stats.one_point + ctx.stats.cse + ctx.stats.sum_folds;
        if (after == before) break;
    }
    const model = try ctx.finalize_model();
    ctx.stats.steps = ctx.steps;
    if (budget.io) |io| {
        const t1 = std.Io.Timestamp.now(io, .awake).nanoseconds;
        ctx.stats.elapsed_ns = if (t1 >= t0) @intCast(t1 - t0) else 0;
    }
    return .{ .model = model, .stats = ctx.stats };
}
