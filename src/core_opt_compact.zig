//! Topological IR compaction and subtree cloning helpers for `core_opt.zig`.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion: explicit heap worklists only.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");

const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const SrcLoc = core_ir.SrcLoc;
const invalid = core_ir.invalid_id;

const SymPair = struct { old: SymId, new: SymId };

const SubstTask = union(enum) {
    visit: ExprId,
    build: ExprId,
    bind_sym: SymId,
    bind_lambda: ExprId,
    bind_fcn: ExprId,
    bind_except: ExprId,
    pop_syms: usize,
    pop_shadow,
};

const SubstState = struct {
    from_sym: SymId,
    to_expr: ExprId,
    strip_field: u32 = invalid,
    shadow_depth: u32 = 0,
    renames: std.ArrayList(SymPair) = .empty,
    vals: std.ArrayList(ExprId) = .empty,
    syms: std.ArrayList(SymId) = .empty,
    work: std.ArrayList(SubstTask) = .empty,

    fn deinit(self: *SubstState, gpa: std.mem.Allocator) void {
        self.renames.deinit(gpa);
        self.vals.deinit(gpa);
        self.syms.deinit(gpa);
        self.work.deinit(gpa);
    }

    fn lookup_rename(self: *const SubstState, sym: SymId) ?SymId {
        var k = self.renames.items.len;
        while (k > 0) {
            k -= 1;
            if (self.renames.items[k].old == sym) return self.renames.items[k].new;
        }
        return null;
    }

    fn fresh_bind(self: *SubstState, ctx: anytype, old: SymId) !void {
        const ns = try ctx.add_sym(ctx.syms.items[old]);
        try self.renames.append(ctx.gpa, .{ .old = old, .new = ns });
        try self.syms.append(ctx.gpa, ns);
        if (old == self.from_sym) {
            self.shadow_depth += 1;
            try self.work.append(ctx.gpa, .pop_shadow);
        }
    }
};

fn subst_push_binder(ctx: anytype, st: *SubstState, id: ExprId) !void {
    const tag = ctx.tags.items[id];
    const av = ctx.a.items[id];
    const bv = ctx.b.items[id];
    const cv = ctx.c.items[id];
    try st.work.append(ctx.gpa, .{ .build = id });
    try st.work.append(ctx.gpa, .{ .pop_syms = st.renames.items.len });
    switch (tag) {
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            try st.work.append(ctx.gpa, .{ .visit = cv });
            try st.work.append(ctx.gpa, .{ .bind_sym = av });
            try st.work.append(ctx.gpa, .{ .visit = bv });
        },
        .fcn_def => {
            const fd = ctx.fcn_defs.items[av];
            try st.work.append(ctx.gpa, .{ .visit = fd.body });
            try st.work.append(ctx.gpa, .{ .bind_fcn = id });
            try st.work.append(ctx.gpa, .{ .visit = fd.set_expr });
        },
        .except_one => {
            const es = ctx.except_steps.items[av];
            try st.work.append(ctx.gpa, .{ .visit = es.val_expr });
            try st.work.append(ctx.gpa, .{ .bind_except = id });
            if (!es.is_field) try st.work.append(ctx.gpa, .{ .visit = es.key_or_field });
            try st.work.append(ctx.gpa, .{ .visit = es.base });
        },
        .lambda => {
            try st.work.append(ctx.gpa, .{ .visit = cv });
            try st.work.append(ctx.gpa, .{ .bind_lambda = id });
        },
        .temporal_quant => {
            try st.work.append(ctx.gpa, .{ .visit = bv });
            try st.work.append(ctx.gpa, .{ .bind_sym = av });
        },
        else => unreachable,
    }
}

fn subst_push_visit(ctx: anytype, st: *SubstState, id: ExprId) !void {
    const tag = ctx.tags.items[id];
    const av = ctx.a.items[id];
    const bv = ctx.b.items[id];
    const cv = ctx.c.items[id];
    switch (tag) {
        .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => {
            try st.work.append(ctx.gpa, .{ .build = id });
            var k: usize = cv;
            while (k > 0) {
                k -= 1;
                try st.work.append(ctx.gpa, .{ .visit = ctx.extra_ids.items[bv + k] });
            }
            if (tag == .apply_expr or tag == .fcn_apply) {
                try st.work.append(ctx.gpa, .{ .visit = av });
            }
        },
        .field_get, .tuple_proj => {
            if (tag == .field_get and st.strip_field != invalid and st.shadow_depth == 0 and
                bv == st.strip_field and ctx.tags.items[av] == .local_ref and
                ctx.a.items[av] == st.from_sym)
            {
                try st.vals.append(ctx.gpa, st.to_expr);
                return;
            }
            try st.work.append(ctx.gpa, .{ .build = id });
            try st.work.append(ctx.gpa, .{ .visit = av });
        },
        .if_expr => {
            try st.work.append(ctx.gpa, .{ .build = id });
            try st.work.append(ctx.gpa, .{ .visit = cv });
            try st.work.append(ctx.gpa, .{ .visit = bv });
            try st.work.append(ctx.gpa, .{ .visit = av });
        },
        .record, .record_set => {
            try st.work.append(ctx.gpa, .{ .build = id });
            var k: usize = bv;
            while (k > 0) {
                k -= 1;
                try st.work.append(ctx.gpa, .{ .visit = ctx.fields.items[av + k].expr });
            }
        },
        .let_bind,
        .quant_all,
        .quant_ex,
        .choose,
        .set_filter,
        .set_map,
        .fcn_def,
        .except_one,
        .lambda,
        .temporal_quant,
        => try subst_push_binder(ctx, st, id),
        .local_ref => {
            const out = if (st.lookup_rename(av)) |ns|
                try ctx.emit(.local_ref, ns, 0, 0, ctx.locs.items[id])
            else if (st.shadow_depth == 0 and av == st.from_sym)
                st.to_expr
            else
                id;
            try st.vals.append(ctx.gpa, out);
        },
        else => try st.vals.append(ctx.gpa, id),
    }
}

fn subst_build_binder(
    ctx: anytype,
    st: *SubstState,
    tag: core_ir.ExprTag,
    av: u32,
    bv: u32,
    cv: u32,
    loc: SrcLoc,
) !ExprId {
    return switch (tag) {
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => blk: {
            const bdy = st.vals.pop().?;
            const val = st.vals.pop().?;
            break :blk ctx.emit(tag, st.syms.pop().?, val, bdy, loc);
        },
        .fcn_def => blk: {
            const fd = ctx.fcn_defs.items[av];
            const bdy = st.vals.pop().?;
            const se = st.vals.pop().?;
            const nrec = if (fd.rec_sym != invalid) st.syms.pop().? else invalid;
            const nsym = st.syms.pop().?;
            const idx: u32 = @intCast(ctx.fcn_defs.items.len);
            try ctx.fcn_defs.append(ctx.gpa, .{
                .sym = nsym,
                .set_expr = se,
                .body = bdy,
                .rec_sym = nrec,
            });
            break :blk ctx.emit(.fcn_def, idx, 0, 0, loc);
        },
        .except_one => blk: {
            const es = ctx.except_steps.items[av];
            const ve = st.vals.pop().?;
            const kf = if (es.is_field) es.key_or_field else st.vals.pop().?;
            const bs = st.vals.pop().?;
            const nvs = st.syms.pop().?;
            const idx: u32 = @intCast(ctx.except_steps.items.len);
            try ctx.except_steps.append(ctx.gpa, .{
                .base = bs,
                .is_field = es.is_field,
                .key_or_field = kf,
                .val_sym = nvs,
                .val_expr = ve,
            });
            break :blk ctx.emit(.except_one, idx, 0, 0, loc);
        },
        .lambda => blk: {
            const bdy = st.vals.pop().?;
            const base = st.syms.items.len - bv;
            const start: u32 = @intCast(ctx.extra_syms.items.len);
            try ctx.extra_syms.appendSlice(ctx.gpa, st.syms.items[base..]);
            st.syms.items.len = base;
            break :blk ctx.emit(.lambda, start, bv, bdy, loc);
        },
        .temporal_quant => blk: {
            const bdy = st.vals.pop().?;
            break :blk ctx.emit(.temporal_quant, st.syms.pop().?, bdy, cv, loc);
        },
        else => unreachable,
    };
}

fn subst_build(ctx: anytype, st: *SubstState, id: ExprId) !ExprId {
    const tag = ctx.tags.items[id];
    const loc = ctx.locs.items[id];
    const av = ctx.a.items[id];
    const bv = ctx.b.items[id];
    const cv = ctx.c.items[id];
    return switch (tag) {
        .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => blk: {
            const has_head = tag == .apply_expr or tag == .fcn_apply;
            const total = cv + @as(u32, @intFromBool(has_head));
            const base = st.vals.items.len - total;
            const head = if (has_head) st.vals.items[base] else av;
            const kids_s = base + @as(usize, @intFromBool(has_head));
            const start: u32 = @intCast(ctx.extra_ids.items.len);
            try ctx.extra_ids.appendSlice(ctx.gpa, st.vals.items[kids_s..]);
            st.vals.items.len = base;
            break :blk ctx.emit(tag, head, start, cv, loc);
        },
        .field_get, .tuple_proj => ctx.emit(tag, st.vals.pop().?, bv, cv, loc),
        .if_expr => blk: {
            const ebr = st.vals.pop().?;
            const tbr = st.vals.pop().?;
            const cnd = st.vals.pop().?;
            break :blk ctx.emit(.if_expr, cnd, tbr, ebr, loc);
        },
        .record, .record_set => blk: {
            const base = st.vals.items.len - bv;
            const start: u32 = @intCast(ctx.fields.items.len);
            try ctx.fields.ensureUnusedCapacity(ctx.gpa, bv);
            for (0..bv) |k| {
                ctx.fields.appendAssumeCapacity(.{
                    .name = ctx.fields.items[av + k].name,
                    .expr = st.vals.items[base + k],
                });
            }
            st.vals.items.len = base;
            break :blk ctx.emit(tag, start, bv, 0, loc);
        },
        else => subst_build_binder(ctx, st, tag, av, bv, cv, loc),
    };
}

pub fn subst_sym_hygienic(
    ctx: anytype,
    root: ExprId,
    from_sym: SymId,
    to_expr: ExprId,
) !ExprId {
    return subst_run(ctx, root, .{ .from_sym = from_sym, .to_expr = to_expr });
}

/// Hygienically clones `root`, replacing every free `field_get(local_ref(from_sym), field_name)`
/// with `to_expr`.
pub fn subst_field_hygienic(
    ctx: anytype,
    root: ExprId,
    from_sym: SymId,
    field_name: u32,
    to_expr: ExprId,
) !ExprId {
    assert(from_sym != invalid);
    assert(field_name != invalid);
    return subst_run(ctx, root, .{
        .from_sym = from_sym,
        .to_expr = to_expr,
        .strip_field = field_name,
    });
}

fn subst_run(ctx: anytype, root: ExprId, init_st: SubstState) !ExprId {
    assert(root < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.meta.items.len);
    var st = init_st;
    defer st.deinit(ctx.gpa);
    try st.work.append(ctx.gpa, .{ .visit = root });
    while (st.work.pop()) |task| {
        switch (task) {
            .visit => |id| try subst_push_visit(ctx, &st, id),
            .build => |id| try st.vals.append(ctx.gpa, try subst_build(ctx, &st, id)),
            .bind_sym => |old| try st.fresh_bind(ctx, old),
            .bind_lambda => |id| {
                const s = ctx.a.items[id];
                const len = ctx.b.items[id];
                for (0..len) |k| try st.fresh_bind(ctx, ctx.extra_syms.items[s + k]);
            },
            .bind_fcn => |id| {
                const fd = ctx.fcn_defs.items[ctx.a.items[id]];
                try st.fresh_bind(ctx, fd.sym);
                if (fd.rec_sym != invalid) try st.fresh_bind(ctx, fd.rec_sym);
            },
            .bind_except => |id| {
                try st.fresh_bind(ctx, ctx.except_steps.items[ctx.a.items[id]].val_sym);
            },
            .pop_syms => |saved| st.renames.items.len = saved,
            .pop_shadow => st.shadow_depth -= 1,
        }
    }
    assert(st.vals.items.len == 1);
    return st.vals.pop().?;
}

pub fn push_children_list(
    ctx: anytype,
    id: ExprId,
    kids: *std.ArrayList(ExprId),
) !void {
    assert(id < ctx.tags.items.len);
    assert(ctx.tags.items.len == ctx.a.items.len);
    switch (ctx.tags.items[id]) {
        .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => {
            if (ctx.tags.items[id] == .apply_expr or ctx.tags.items[id] == .fcn_apply) {
                try kids.append(ctx.gpa, ctx.a.items[id]);
            }
            try kids.appendSlice(ctx.gpa, ctx.ids_slice(ctx.b.items[id], ctx.c.items[id]));
        },
        .field_get, .tuple_proj => try kids.append(ctx.gpa, ctx.a.items[id]),
        .if_expr => {
            try kids.append(ctx.gpa, ctx.a.items[id]);
            try kids.append(ctx.gpa, ctx.b.items[id]);
            try kids.append(ctx.gpa, ctx.c.items[id]);
        },
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            try kids.append(ctx.gpa, ctx.b.items[id]);
            try kids.append(ctx.gpa, ctx.c.items[id]);
        },
        .fcn_def => {
            const fd = ctx.fcn_defs.items[ctx.a.items[id]];
            try kids.append(ctx.gpa, fd.set_expr);
            try kids.append(ctx.gpa, fd.body);
        },
        .record, .record_set => {
            const s = ctx.a.items[id];
            for (ctx.fields.items[s .. s + ctx.b.items[id]]) |fd| {
                try kids.append(ctx.gpa, fd.expr);
            }
        },
        .except_one => {
            const es = ctx.except_steps.items[ctx.a.items[id]];
            try kids.append(ctx.gpa, es.base);
            if (!es.is_field) try kids.append(ctx.gpa, es.key_or_field);
            try kids.append(ctx.gpa, es.val_expr);
        },
        .lambda => try kids.append(ctx.gpa, ctx.c.items[id]),
        .temporal_quant => try kids.append(ctx.gpa, ctx.b.items[id]),
        else => {},
    }
}

pub fn clone_remapped(ctx: anytype, id: ExprId, map: []const ExprId) !ExprId {
    assert(id < map.len);
    assert(id < ctx.tags.items.len);
    const tag = ctx.tags.items[id];
    const loc = ctx.locs.items[id];
    const av = ctx.a.items[id];
    const bv = ctx.b.items[id];
    const cv = ctx.c.items[id];
    const r = struct {
        fn get(m: []const ExprId, cid: ExprId) ExprId {
            return if (cid < m.len and m[cid] != invalid) m[cid] else cid;
        }
    }.get;
    return switch (tag) {
        .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => blk: {
            const start: u32 = @intCast(ctx.extra_ids.items.len);
            try ctx.extra_ids.ensureUnusedCapacity(ctx.gpa, cv);
            for (0..cv) |k| {
                const cid = ctx.extra_ids.items[bv + k];
                ctx.extra_ids.appendAssumeCapacity(r(map, cid));
            }
            const na = if (tag == .apply_expr or tag == .fcn_apply) r(map, av) else av;
            break :blk ctx.emit(tag, na, start, cv, loc);
        },
        .field_get, .tuple_proj => ctx.emit(tag, r(map, av), bv, cv, loc),
        .if_expr => ctx.emit(tag, r(map, av), r(map, bv), r(map, cv), loc),
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => ctx.emit(
            tag,
            av,
            r(map, bv),
            r(map, cv),
            loc,
        ),
        .fcn_def => blk: {
            const fd = ctx.fcn_defs.items[av];
            const idx: u32 = @intCast(ctx.fcn_defs.items.len);
            try ctx.fcn_defs.append(ctx.gpa, .{
                .sym = fd.sym,
                .set_expr = r(map, fd.set_expr),
                .body = r(map, fd.body),
                .rec_sym = fd.rec_sym,
            });
            break :blk ctx.emit(.fcn_def, idx, 0, 0, loc);
        },
        .record, .record_set => blk: {
            const start: u32 = @intCast(ctx.fields.items.len);
            try ctx.fields.ensureUnusedCapacity(ctx.gpa, bv);
            for (0..bv) |k| {
                const f = ctx.fields.items[av + k];
                ctx.fields.appendAssumeCapacity(.{ .name = f.name, .expr = r(map, f.expr) });
            }
            break :blk ctx.emit(tag, start, bv, 0, loc);
        },
        .except_one => blk: {
            const es = ctx.except_steps.items[av];
            const idx: u32 = @intCast(ctx.except_steps.items.len);
            try ctx.except_steps.append(ctx.gpa, .{
                .base = r(map, es.base),
                .is_field = es.is_field,
                .key_or_field = if (es.is_field) es.key_or_field else r(map, es.key_or_field),
                .val_sym = es.val_sym,
                .val_expr = r(map, es.val_expr),
            });
            break :blk ctx.emit(.except_one, idx, 0, 0, loc);
        },
        .lambda => ctx.emit(tag, av, bv, r(map, cv), loc),
        .temporal_quant => ctx.emit(tag, av, r(map, bv), cv, loc),
        else => id,
    };
}

const CompactBuf = struct {
    tags: std.ArrayList(core_ir.ExprTag) = .empty,
    a: std.ArrayList(u32) = .empty,
    b: std.ArrayList(u32) = .empty,
    c: std.ArrayList(u32) = .empty,
    locs: std.ArrayList(SrcLoc) = .empty,
    meta: std.ArrayList(core_ir.ExprMeta) = .empty,
    extra_ids: std.ArrayList(ExprId) = .empty,
    fields: std.ArrayList(core_ir.CoreField) = .empty,
    fcn_defs: std.ArrayList(core_ir.FcnDefInfo) = .empty,
    except_steps: std.ArrayList(core_ir.ExceptStep) = .empty,

    fn deinit(self: *CompactBuf, gpa: std.mem.Allocator) void {
        inline for (.{
            "tags",         "a", "b", "c", "locs", "meta", "extra_ids", "fields", "fcn_defs",
            "except_steps",
        }) |nm| @field(self, nm).deinit(gpa);
    }

    fn emit_node(self: *CompactBuf, ctx: anytype, orig: ExprId, map: []const ExprId) !ExprId {
        assert(orig < ctx.tags.items.len);
        assert(map.len == ctx.tags.items.len);
        const nid: ExprId = @intCast(self.tags.items.len);
        const tag = ctx.tags.items[orig];
        var av = ctx.a.items[orig];
        var bv = ctx.b.items[orig];
        var cv = ctx.c.items[orig];
        switch (tag) {
            .op, .builtin_call, .op_call, .apply_expr, .fcn_apply => {
                if (tag == .apply_expr or tag == .fcn_apply) av = map[av];
                const s: u32 = @intCast(self.extra_ids.items.len);
                for (ctx.ids_slice(bv, cv)) |cid| try self.extra_ids.append(ctx.gpa, map[cid]);
                bv = s;
            },
            .field_get, .tuple_proj => av = map[av],
            .if_expr => {
                av = map[av];
                bv = map[bv];
                cv = map[cv];
            },
            .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
                bv = map[bv];
                cv = map[cv];
            },
            .fcn_def => {
                const fd = ctx.fcn_defs.items[av];
                av = @intCast(self.fcn_defs.items.len);
                try self.fcn_defs.append(ctx.gpa, .{
                    .sym = fd.sym,
                    .set_expr = map[fd.set_expr],
                    .body = map[fd.body],
                    .rec_sym = fd.rec_sym,
                });
            },
            .record, .record_set => {
                const s: u32 = @intCast(self.fields.items.len);
                for (ctx.fields.items[av .. av + bv]) |f| {
                    try self.fields.append(ctx.gpa, .{ .name = f.name, .expr = map[f.expr] });
                }
                av = s;
            },
            .except_one => {
                const es = ctx.except_steps.items[av];
                av = @intCast(self.except_steps.items.len);
                try self.except_steps.append(ctx.gpa, .{
                    .base = map[es.base],
                    .is_field = es.is_field,
                    .key_or_field = if (es.is_field) es.key_or_field else map[es.key_or_field],
                    .val_sym = es.val_sym,
                    .val_expr = map[es.val_expr],
                });
            },
            .lambda => cv = map[cv],
            .temporal_quant => bv = map[bv],
            else => {},
        }
        try self.tags.ensureUnusedCapacity(ctx.gpa, 1);
        try self.a.ensureUnusedCapacity(ctx.gpa, 1);
        try self.b.ensureUnusedCapacity(ctx.gpa, 1);
        try self.c.ensureUnusedCapacity(ctx.gpa, 1);
        try self.locs.ensureUnusedCapacity(ctx.gpa, 1);
        try self.meta.ensureUnusedCapacity(ctx.gpa, 1);
        self.push_row_assume(tag, av, bv, cv, ctx.locs.items[orig], ctx.meta.items[orig]);
        return nid;
    }

    fn push_row_assume(
        self: *CompactBuf,
        tag: core_ir.ExprTag,
        av: u32,
        bv: u32,
        cv: u32,
        loc: core_ir.SrcLoc,
        mt: core_ir.ExprMeta,
    ) void {
        self.tags.appendAssumeCapacity(tag);
        self.a.appendAssumeCapacity(av);
        self.b.appendAssumeCapacity(bv);
        self.c.appendAssumeCapacity(cv);
        self.locs.appendAssumeCapacity(loc);
        self.meta.appendAssumeCapacity(mt);
    }

    fn swap_into(self: *CompactBuf, ctx: anytype) void {
        assert(self.tags.items.len == self.meta.items.len);
        assert(ctx.tags.items.len == ctx.meta.items.len);
        inline for (.{
            "tags",         "a", "b", "c", "locs", "meta", "extra_ids", "fields", "fcn_defs",
            "except_steps",
        }) |nm| {
            @field(ctx, nm).deinit(ctx.gpa);
            @field(ctx, nm) = @field(self, nm);
            @field(self, nm) = .empty;
        }
    }
};

pub fn compact_ir(ctx: anytype) !void {
    const n = ctx.tags.items.len;
    assert(n == ctx.meta.items.len);
    assert(ctx.groups.len < invalid);
    const map = try ctx.gpa.alloc(ExprId, n);
    defer ctx.gpa.free(map);
    @memset(map, invalid);
    const state = try ctx.gpa.alloc(u8, n);
    defer ctx.gpa.free(state);
    @memset(state, 0);
    var out: CompactBuf = .{};
    errdefer out.deinit(ctx.gpa);
    const Frame = struct { id: ExprId, post: bool };
    var stack: std.ArrayList(Frame) = .empty;
    defer stack.deinit(ctx.gpa);
    var kids: std.ArrayList(ExprId) = .empty;
    defer kids.deinit(ctx.gpa);
    for (ctx.groups) |g| try stack.append(ctx.gpa, .{ .id = g.root, .post = false });
    for (ctx.defs) |d| try stack.append(ctx.gpa, .{ .id = d.body, .post = false });
    while (stack.pop()) |fr| {
        if (fr.post) {
            state[fr.id] = 2;
            map[fr.id] = try out.emit_node(ctx, fr.id, map);
            continue;
        }
        if (state[fr.id] != 0) continue;
        state[fr.id] = 1;
        try stack.append(ctx.gpa, .{ .id = fr.id, .post = true });
        kids.clearRetainingCapacity();
        try push_children_list(ctx, fr.id, &kids);
        var k = kids.items.len;
        while (k > 0) {
            k -= 1;
            const c = kids.items[k];
            assert(state[c] != 1);
            if (state[c] == 0) try stack.append(ctx.gpa, .{ .id = c, .post = false });
        }
    }
    for (ctx.groups) |*g| g.root = map[g.root];
    for (ctx.defs) |*d| d.body = map[d.body];
    out.swap_into(ctx);
}
