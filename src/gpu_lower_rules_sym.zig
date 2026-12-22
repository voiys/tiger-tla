//! Flat `SYMMETRY` permutation extraction and `VIEW` mask lowering.

const core_ir = @import("core_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const std = @import("std");
const value = @import("value.zig");

const assert = std.debug.assert;
const Id = value.ValueId;
const none = intern.invalid_id;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const LowerDiag = gpu_ir.LowerDiag;
const Err = lower.Err;
const ExtCtx = lower.ExtCtx;
const DomPool = lower.DomPool;
const DomId = lower.DomId;
const DomKind = lower.DomKind;
const VarLayoutInfo = lower.VarLayoutInfo;
const LayoutTables = lower.LayoutTables;
const max_items = lower.max_items;
const max_work = lower.max_work;
const map_eval_err = lower.map_eval_err;

pub const SymPair = struct { src: Id, dst: Id };
pub const SymPerm = []const SymPair;

fn sym_perm_lookup(ctx: ExtCtx, perm: SymPerm, id: Id) Err!?Id {
    assert(id != none);
    assert(perm.len <= max_items);
    for (perm) |pair| {
        if (try ctx.same(pair.src, id)) return pair.dst;
    }
    return null;
}

fn extract_sym_perm(ctx: ExtCtx, fid: Id) Err!SymPerm {
    assert(fid != none);
    const p = ctx.pool;
    if (!p.is_fcn_like(fid)) return error.Bail;
    const n = p.fcn_len(fid);
    if (n > max_items) return error.Bail;
    var srcs: [max_items]Id = undefined;
    var seen: [max_items]bool = @splat(false);
    for (0..n) |k| {
        const src = p.fcn_dom_at(fid, @intCast(k)) catch |err| return map_eval_err(err);
        if (p.tag(src) != .model_v) return error.Bail;
        srcs[k] = src;
    }
    var out: std.ArrayList(SymPair) = .empty;
    for (0..n) |k| {
        const dst = p.fcn_val_at(fid, @intCast(k));
        if (p.tag(dst) != .model_v) return error.Bail;
        const idx = (try ctx.find_val(srcs[0..n], dst)) orelse return error.Bail;
        if (seen[idx]) return error.Bail;
        seen[idx] = true;
        if (idx != k) try out.append(ctx.gpa, .{ .src = srcs[k], .dst = dst });
    }
    assert(out.items.len <= n);
    return out.items;
}

fn compose_sym_perm(ctx: ExtCtx, a: SymPerm, b: SymPerm) Err!SymPerm {
    assert(a.len <= max_items);
    assert(b.len <= max_items);
    var out: std.ArrayList(SymPair) = .empty;
    for (b) |bp| {
        const img = (try sym_perm_lookup(ctx, a, bp.dst)) orelse bp.dst;
        if (!try ctx.same(bp.src, img)) {
            try out.append(ctx.gpa, .{ .src = bp.src, .dst = img });
        }
    }
    for (a) |ap| {
        if (try sym_perm_lookup(ctx, b, ap.src) != null) continue;
        try out.append(ctx.gpa, ap);
    }
    if (out.items.len > max_items) return error.Bail;
    assert(out.items.len <= a.len + b.len);
    return out.items;
}

fn has_sym_perm(ctx: ExtCtx, list: []const SymPerm, cand: SymPerm) Err!bool {
    assert(cand.len <= max_items);
    assert(list.len <= lower.max_flat_sym_perms);
    for (list) |p| {
        if (p.len != cand.len) continue;
        var match = true;
        for (cand) |cp| {
            const dst = (try sym_perm_lookup(ctx, p, cp.src)) orelse {
                match = false;
                break;
            };
            if (!try ctx.same(dst, cp.dst)) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

pub fn load_sym_perms(
    ctx: ExtCtx,
    sp: core_ir.PinsGroup,
    diag: *LowerDiag,
    limit: u32,
    reason: []const u8,
) Err![]const SymPerm {
    assert(sp.root < ctx.node_count());
    assert(limit > 0);
    assert(limit * 2 <= max_items);
    const set = (try ctx.eval_const(.{ .node = sp.root, .env = 0 })) orelse return error.Bail;
    const gens = ctx.enumerate_set(set, limit * 2) catch |err| {
        if (err == error.Bail) diag.reason = reason;
        return err;
    };
    var perms: std.ArrayList(SymPerm) = .empty;
    for (gens) |fid| {
        const perm = try extract_sym_perm(ctx, fid);
        if (perm.len > 0 and !try has_sym_perm(ctx, perms.items, perm)) {
            if (perms.items.len >= limit) {
                diag.reason = reason;
                return error.Bail;
            }
            try perms.append(ctx.gpa, perm);
        }
    }
    const gen_count = perms.items.len;
    var i: usize = 0;
    while (i < perms.items.len) : (i += 1) {
        for (0..gen_count) |j| {
            const comp = try compose_sym_perm(ctx, perms.items[i], perms.items[j]);
            if (comp.len > 0 and !try has_sym_perm(ctx, perms.items, comp)) {
                if (perms.items.len >= limit) {
                    diag.reason = reason;
                    return error.Bail;
                }
                try perms.append(ctx.gpa, comp);
            }
        }
    }
    assert(perms.items.len <= limit);
    return perms.items;
}

fn rebuild_sym_val(p: *value.ValuePool, id: Id, kids: []const Id) Err!Id {
    const e = p.get(id);
    assert(id != none);
    return switch (e.tag) {
        .tuple => blk: {
            assert(kids.len == e.n);
            break :blk p.mk_tuple(kids) catch |err| return map_eval_err(err);
        },
        .set_enum => blk: {
            assert(kids.len == e.n);
            break :blk p.mk_set(kids) catch |err| return map_eval_err(err);
        },
        .record => blk: {
            assert(kids.len == e.n);
            var names: [max_items]intern.StrId = undefined;
            if (e.n > max_items) return error.Bail;
            for (0..e.n) |k| names[k] = p.kid(id, @intCast(k));
            break :blk p.mk_record(names[0..e.n], kids) catch |err| return map_eval_err(err);
        },
        .fcn => blk: {
            assert(kids.len == @as(usize, e.n) * 2);
            break :blk p.mk_fcn_pairs(kids[0..e.n], kids[e.n..]) catch |err|
                return map_eval_err(err);
        },
        else => unreachable,
    };
}

pub fn permute_sym_value(ctx: ExtCtx, perm: SymPerm, root: Id) Err!Id {
    assert(root != none);
    const p = ctx.pool;
    if (try sym_perm_lookup(ctx, perm, root)) |mapped| return mapped;
    switch (p.get(root).tag) {
        .bool_v, .int_v, .str_v, .model_v, .interval => return root,
        else => {},
    }
    const Step = struct { id: Id, build: bool = false };
    var work: std.ArrayList(Step) = .empty;
    defer work.deinit(ctx.gpa);
    var vals: std.ArrayList(Id) = .empty;
    defer vals.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .id = root });
    var steps: u32 = 0;
    while (work.pop()) |step| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        const id = step.id;
        const e = p.get(id);
        if (!step.build) {
            if (try sym_perm_lookup(ctx, perm, id)) |mapped| {
                try vals.append(ctx.gpa, mapped);
                continue;
            }
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .model_v, .interval => try vals.append(ctx.gpa, id),
                .tuple, .set_enum, .record => {
                    try work.append(ctx.gpa, .{ .id = id, .build = true });
                    const off: u32 = if (e.tag == .record) e.n else 0;
                    var k = e.n;
                    while (k > 0) {
                        k -= 1;
                        try work.append(ctx.gpa, .{ .id = p.kid(id, off + k) });
                    }
                },
                .fcn => {
                    try work.append(ctx.gpa, .{ .id = id, .build = true });
                    const total: u32 = e.n * 2;
                    var k = total;
                    while (k > 0) {
                        k -= 1;
                        try work.append(ctx.gpa, .{ .id = p.kid(id, k) });
                    }
                },
                else => return error.Bail,
            }
            continue;
        }
        const cnt: usize = if (e.tag == .fcn) @as(usize, e.n) * 2 else e.n;
        assert(vals.items.len >= cnt);
        const start = vals.items.len - cnt;
        const built = try rebuild_sym_val(p, id, vals.items[start..]);
        vals.shrinkRetainingCapacity(start);
        try vals.append(ctx.gpa, built);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

const FlatSym = struct {
    ctx: ExtCtx,
    pool: *const DomPool,
    tables: *const LayoutTables,
    perms: []const SymPerm,
    wk: WordKind,
    invariant: WordVal,
    ops: std.ArrayList(ir.SymOp) = .empty,
    maps: std.ArrayList(u16) = .empty,

    /// Symmetric items of a scalar domain; empty for booleans and integers.
    fn scalar_items(self: *const FlatSym, dom: DomId) Err![]const Id {
        assert(dom < self.pool.nodes.items.len);
        assert(self.perms.len > 0);
        switch (self.pool.nodes.items[dom].kind) {
            .boolean, .integer => return &.{},
            .enumeration => |xs| return xs,
            .subset => |xs| {
                if (xs.len > 64) return error.Bail;
                return xs;
            },
            else => return error.Bail,
        }
    }

    fn clear_bits(self: *FlatSym, off: u16, width: u16) void {
        assert(@as(u32, off) + width < gpu_ir.kind_bits(self.wk));
        assert(width <= 512);
        var i: u32 = 0;
        while (i < width) : (i += 1) {
            self.invariant = gpu_ir.word_clear_bit(self.wk, self.invariant, off + i);
        }
    }

    /// Per-permutation image index of every item; null when every permutation fixes them.
    fn elem_map(self: *FlatSym, items: []const Id) Err!?u32 {
        assert(self.perms.len > 0);
        assert(items.len <= max_items);
        const gpa = self.ctx.gpa;
        const start: u32 = @intCast(self.maps.items.len);
        var changed = false;
        for (self.perms) |perm| {
            for (items, 0..) |id, i| {
                const img = try permute_sym_value(self.ctx, perm, id);
                const dst = (try self.ctx.find_val(items, img)) orelse return error.Bail;
                if (dst != i) changed = true;
                try self.maps.append(gpa, @intCast(dst));
            }
        }
        if (changed) return start;
        self.maps.shrinkRetainingCapacity(start);
        return null;
    }

    fn scalar_op(self: *FlatSym, dom: DomId, off: u16) Err!void {
        assert(off < 512);
        assert(self.perms.len > 0);
        const items = try self.scalar_items(dom);
        if (items.len == 0) return;
        const map_start = (try self.elem_map(items)) orelse return;
        const field = self.pool.scalar_field(dom, off, null) orelse return error.Bail;
        self.clear_bits(field.offset, field.width);
        const is_enum = self.pool.nodes.items[dom].kind == .enumeration;
        const op: ir.SymOp = if (is_enum) .{ .enum_field = .{
            .field = field,
            .table_start = map_start,
            .domain_len = @intCast(items.len),
        } } else .{ .subset_field = .{
            .field = field,
            .map_start = map_start,
            .len = @intCast(items.len),
        } };
        try self.ops.append(self.ctx.gpa, op);
    }

    fn fcn_op(self: *FlatSym, v: VarLayoutInfo, f: @FieldType(DomKind, "function")) Err!void {
        assert(f.keys.len > 0);
        assert(f.keys.len <= max_items);
        const kmap_opt = try self.elem_map(f.keys);
        const items = try self.scalar_items(f.elem);
        const emap_opt = if (items.len > 0) try self.elem_map(items) else null;
        if (kmap_opt == null and emap_opt == null) return;
        const first = self.pool.scalar_field(f.elem, v.offset, null) orelse return error.Bail;
        if (first.width == 0) return;
        if (first.width != f.elem_bits) return error.Bail;
        const kmap = kmap_opt orelse try self.identity_key_map(f.keys.len);
        self.clear_bits(v.offset, v.width);
        const is_enum = self.pool.nodes.items[f.elem].kind == .enumeration;
        const ekind: ir.SymElemKind = if (emap_opt == null)
            .identity
        else if (is_enum) .enum_val else .subset_val;
        try self.ops.append(self.ctx.gpa, .{ .fcn_permute = .{
            .first = first,
            .count = @intCast(f.keys.len),
            .key_map_start = kmap,
            .elem_kind = ekind,
            .elem_map_start = emap_opt orelse 0,
            .elem_len = if (emap_opt != null) @intCast(items.len) else 0,
        } });
    }

    fn identity_key_map(self: *FlatSym, count: usize) Err!u32 {
        assert(count > 0);
        assert(count <= max_items);
        const start: u32 = @intCast(self.maps.items.len);
        for (0..self.perms.len) |_| {
            for (0..count) |k| try self.maps.append(self.ctx.gpa, @intCast(k));
        }
        return start;
    }

    fn seq_op(self: *FlatSym, v: VarLayoutInfo, s: @FieldType(DomKind, "sequence")) Err!void {
        assert(s.capacity > 0);
        assert(v.offset < 512);
        const items = try self.scalar_items(s.elem);
        if (items.len == 0) return;
        const emap = (try self.elem_map(items)) orelse return;
        const lid = self.tables.find_seq(v.offset) orelse return error.Bail;
        self.clear_bits(v.offset, v.width);
        const is_enum = self.pool.nodes.items[s.elem].kind == .enumeration;
        try self.ops.append(self.ctx.gpa, .{ .seq_remap = .{
            .seq = self.tables.sequences.items[lid],
            .elem_kind = if (is_enum) .enum_val else .subset_val,
            .elem_map_start = emap,
            .elem_len = @intCast(items.len),
        } });
    }

    fn var_op(self: *FlatSym, v: VarLayoutInfo) Err!void {
        assert(v.dom < self.pool.nodes.items.len);
        assert(v.offset < 512);
        switch (self.pool.nodes.items[v.dom].kind) {
            .boolean, .integer => {},
            .enumeration, .subset => try self.scalar_op(v.dom, v.offset),
            .record => |fields| for (fields) |rf| {
                try self.scalar_op(rf.dom, v.offset + rf.rel_off);
            },
            .function => |f| try self.fcn_op(v, f),
            .sequence => |s| try self.seq_op(v, s),
        }
    }
};

pub fn compile_flat_sym(
    ctx: ExtCtx,
    pool: *const DomPool,
    tables: *const LayoutTables,
    vars: []const VarLayoutInfo,
    wk: WordKind,
    state_mask: WordVal,
    perms: []const SymPerm,
) Err!?gpu_ir.GpuSymmetrySpec {
    assert(perms.len > 0);
    assert(perms.len <= lower.max_flat_sym_perms);
    var fs: FlatSym = .{
        .ctx = ctx,
        .pool = pool,
        .tables = tables,
        .perms = perms,
        .wk = wk,
        .invariant = state_mask,
    };
    for (vars) |v| try fs.var_op(v);
    if (fs.ops.items.len == 0) return null;
    return .{
        .invariant_mask = fs.invariant,
        .perm_count = @intCast(perms.len),
        .ops = fs.ops.items,
        .maps = fs.maps.items,
    };
}

fn var_bits_mask(wk: WordKind, v: VarLayoutInfo) WordVal {
    assert(@as(u32, v.offset) + v.width < gpu_ir.kind_bits(wk));
    var m = gpu_ir.word_zero;
    var i: u32 = 0;
    while (i < v.width) : (i += 1) m = gpu_ir.word_set_bit(wk, m, v.offset + i);
    assert(gpu_ir.word_popcount(wk, m, m) == v.width);
    return m;
}

/// `VIEW` over one state variable or a tuple of distinct state variables becomes a bit mask.
pub fn compile_view(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    wk: WordKind,
    diag: *LowerDiag,
) Err!?gpu_ir.GpuViewSpec {
    var vp: ?core_ir.PinsGroup = null;
    for (ctx.model.groups) |g| if (g.kind == .view) {
        vp = g;
        break;
    };
    const g = vp orelse return null;
    assert(vars.len == ctx.var_count());
    const t = try ctx.expand(.{ .node = g.root, .env = 0 });
    const n = ctx.expr(t);
    const items: []const core_ir.ExprId = if (n == .op and n.op.kind == .tuple)
        n.op.args
    else
        &.{t.node};
    var mask = gpu_ir.word_zero;
    var seen: u64 = 0;
    for (items) |id| {
        const vi = ctx.variable_of(try ctx.expand(t.with(id))) orelse {
            diag.reason = lower.view_sym_reason;
            return error.Bail;
        };
        const bit = @as(u64, 1) << @intCast(vi);
        if (seen & bit != 0) {
            diag.reason = lower.view_sym_reason;
            return error.Bail;
        }
        seen |= bit;
        mask = gpu_ir.word_or(wk, mask, var_bits_mask(wk, vars[vi]));
    }
    if (items.len == 0) {
        diag.reason = lower.view_sym_reason;
        return error.Bail;
    }
    assert(seen != 0);
    assert(vars.len >= @popCount(seen));
    return .{ .mask = mask };
}
