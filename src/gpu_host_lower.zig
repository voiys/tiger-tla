//! Compile-time mixed-mode host-region registration and permanent domain materialization.
//!
//! Snapshots the constant lexical bindings of an un-lowerable pure subexpression, computes the
//! exact bitmask of state variables it reads (`read_vars_mask` and `read_word_mask`), shares
//! `memo_group` across structurally identical calls, and promotes referenced `ValueId`s into the
//! permanent `ValueArena` so per-worker `eval.ModelEnv` clones execute lock-free at runtime.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const eval = @import("eval.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const static_mod = @import("gpu_lower_static.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const none = intern.invalid_id;
const HostRegion = gpu_ir.HostRegion;
const HostBinding = gpu_ir.HostBinding;
const HostDom = gpu_ir.HostDom;
const HostVarDom = gpu_ir.HostVarDom;

const max_regions: usize = 512;
const max_walk_steps: u32 = 8192;

const Analysis = struct {
    read_vars: u64 = 0,
    reads_primed: bool = false,
    impure: bool = false,
};

pub const RegionReq = struct {
    term: lower.Term,
    kind: gpu_ir.HostRegionKind,
    target_dom: lower.DomId,
    target_off: u16 = 0,
    target_bits: u16 = 0,
    target_patch: bool = false,
};

pub fn register_region(
    ctx: lower.ExtCtx,
    vars: []const lower.VarLayoutInfo,
    word_kind: gpu_ir.WordKind,
    regions: *std.ArrayList(HostRegion),
    req: RegionReq,
) lower.Err!u16 {
    assert(vars.len == ctx.var_count());
    assert(req.term.node < ctx.node_count());
    if (regions.items.len >= max_regions) return error.Bail;

    const origin = ctx.origin_of(req.term.node);
    if (origin.node == none or origin.env == none) return error.Bail;

    const info = try analyze_term(ctx, vars, req.term);
    if (info.impure) return error.Bail;
    if (info.reads_primed and req.kind == .eval_scalar) return error.Bail;

    const snap = try snapshot_bindings(ctx, req.term, origin.env);
    const word_mask = build_word_mask(vars, word_kind, info.read_vars);
    var reg: HostRegion = .{
        .node = origin.node,
        .base_env = snap.base_env,
        .bindings = snap.bindings,
        .kind = req.kind,
        .read_vars_mask = info.read_vars,
        .read_word_mask = word_mask,
        .memo_group = 0,
        .reads_primed = info.reads_primed,
        .target_dom = req.target_dom,
        .target_off = req.target_off,
        .target_bits = req.target_bits,
        .target_patch = req.target_patch,
    };
    reg.memo_group = try find_or_assign_group(ctx.pool, regions.items, reg);
    const rid: u16 = @intCast(regions.items.len);
    try regions.append(ctx.gpa, reg);
    assert(regions.items.len == @as(usize, rid) + 1);
    return rid;
}

fn build_word_mask(
    vars: []const lower.VarLayoutInfo,
    kind: gpu_ir.WordKind,
    var_mask: u64,
) gpu_ir.WordVal {
    assert(vars.len <= 64);
    var m = gpu_ir.word_zero;
    var vm = var_mask;
    var has_bits = false;
    while (vm != 0) {
        const vi: u6 = @intCast(@ctz(vm));
        vm &= vm - 1;
        const v = vars[vi];
        var off: u32 = v.offset;
        const end: u32 = v.offset + v.width;
        while (off < end) : (off += 1) {
            m = gpu_ir.word_set_bit(kind, m, off);
            has_bits = true;
        }
    }
    assert(!has_bits or !gpu_ir.word_eql(kind, m, gpu_ir.word_zero));
    return m;
}

fn find_or_assign_group(
    pool: *value.ValuePool,
    existing: []const HostRegion,
    cand: HostRegion,
) lower.Err!u16 {
    assert(existing.len < max_regions);
    assert(cand.bindings.len <= 256);
    var max_g: u16 = 0;
    for (existing) |r| {
        if (r.memo_group >= max_g) max_g = r.memo_group + 1;
        if (r.node == cand.node and r.base_env == cand.base_env and r.kind == cand.kind and
            r.read_vars_mask == cand.read_vars_mask and r.reads_primed == cand.reads_primed and
            r.target_dom == cand.target_dom and
            try bindings_eql(pool, r.bindings, cand.bindings))
        {
            return r.memo_group;
        }
    }
    assert(max_g <= existing.len);
    return max_g;
}

fn bindings_eql(
    pool: *value.ValuePool,
    a: []const HostBinding,
    b: []const HostBinding,
) lower.Err!bool {
    assert(a.len <= 256);
    assert(b.len <= 256);
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x.name != y.name) return false;
        if (x.val == y.val) continue;
        const eq = pool.value_eq(x.val, y.val) catch |err| return lower.map_eval_err(err);
        if (!eq) return false;
    }
    return true;
}

const SnapResult = struct {
    base_env: u32,
    bindings: []const HostBinding,
};

fn snapshot_bindings(ctx: lower.ExtCtx, term: lower.Term, origin_env: u32) lower.Err!SnapResult {
    assert(term.env < ctx.cell_count());
    var needed: std.AutoHashMapUnmanaged(core_ir.SymId, void) = .empty;
    defer needed.deinit(ctx.gpa);
    try collect_free_syms(ctx, term.node, &needed);

    var rev: std.ArrayList(HostBinding) = .empty;
    defer rev.deinit(ctx.gpa);
    var cur = term.env;
    var hops: u32 = 0;
    while (ctx.cells.items[cur].kind != .root) {
        const cell = ctx.cells.items[cur];
        hops += 1;
        if (hops > 256) return error.Bail;
        if (cell.sym != none and needed.contains(cell.sym)) {
            const val = try snapshot_cell_val(ctx, cell);
            try rev.append(ctx.gpa, .{ .name = cell.name, .val = val });
            _ = needed.remove(cell.sym);
        }
        assert(cell.next < cur);
        cur = cell.next;
    }
    const out = try ctx.gpa.alloc(HostBinding, rev.items.len);
    for (rev.items, 0..) |b, i| out[rev.items.len - 1 - i] = b;
    return .{ .base_env = origin_env, .bindings = out };
}

fn snapshot_cell_val(ctx: lower.ExtCtx, cell: anytype) lower.Err!value.ValueId {
    assert(cell.kind != .root);
    return switch (cell.kind) {
        .val => cell.a,
        .thunk => (try ctx.eval_const(.{ .node = cell.a, .env = cell.b })) orelse error.Bail,
        else => error.Bail,
    };
}

fn collect_free_syms(
    ctx: lower.ExtCtx,
    root: core_ir.ExprId,
    out: *std.AutoHashMapUnmanaged(core_ir.SymId, void),
) lower.Err!void {
    assert(root < ctx.node_count());
    var stk: std.ArrayList(core_ir.ExprId) = .empty;
    defer stk.deinit(ctx.gpa);
    try stk.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (stk.pop()) |nid| {
        steps += 1;
        if (steps > max_walk_steps) return error.Bail;
        const n = ctx.expr_id(nid);
        switch (n) {
            .local_ref => |sym| try out.put(ctx.gpa, sym, {}),
            .op_call => |oc| {
                try out.put(ctx.gpa, oc.sym, {});
                for (oc.args) |a| try stk.append(ctx.gpa, a);
            },
            .apply_expr, .lambda, .temporal_quant => return error.Bail,
            else => try static_mod.push_expr_kids(ctx, n, &stk),
        }
    }
    assert(steps > 0);
}

fn analyze_term(
    ctx: lower.ExtCtx,
    vars: []const lower.VarLayoutInfo,
    root: lower.Term,
) lower.Err!Analysis {
    assert(vars.len == ctx.var_count());
    assert(root.node < ctx.node_count());
    var res: Analysis = .{};
    var seen_defs: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer seen_defs.deinit(ctx.gpa);
    var stk: std.ArrayList(lower.Term) = .empty;
    defer stk.deinit(ctx.gpa);
    try stk.append(ctx.gpa, root);

    var steps: u32 = 0;
    while (stk.pop()) |t| {
        steps += 1;
        if (steps > max_walk_steps) return error.Bail;
        try step_analyze(ctx, t, &res, &seen_defs, &stk);
        if (res.impure) return res;
    }
    return res;
}

fn step_analyze(
    ctx: lower.ExtCtx,
    t: lower.Term,
    res: *Analysis,
    seen_defs: *std.AutoHashMapUnmanaged(u32, void),
    stk: *std.ArrayList(lower.Term),
) lower.Err!void {
    assert(t.node < ctx.node_count());
    switch (ctx.expr(t)) {
        .state_var => |sv| {
            res.read_vars |= @as(u64, 1) << @intCast(sv.idx);
            if (sv.primed) res.reads_primed = true;
        },
        .local_ref => |sym| try analyze_sym(ctx, t, sym, res, seen_defs, stk),
        .op_call => |oc| {
            try lower.push_term_kids(ctx, t.node, t.env, stk);
            try analyze_sym(ctx, t, oc.sym, res, seen_defs, stk);
        },
        .builtin_call => |bc| {
            if (bc.bi < stdlib.table.len and stdlib.table[bc.bi].info.kind == .impure) {
                res.impure = true;
                return;
            }
            try lower.push_term_kids(ctx, t.node, t.env, stk);
        },
        .op => |o| {
            if (o.kind == .enabled) res.impure = true;
            try lower.push_term_kids(ctx, t.node, t.env, stk);
        },
        .let_bind => |lb| {
            const le = ctx.emit_cell(t.env, lb.sym, .thunk, lb.val, t.env) catch {
                res.impure = true;
                return;
            };
            try stk.append(ctx.gpa, .{ .node = lb.body, .env = le });
        },
        .apply_expr, .lambda, .temporal_quant => return error.Bail,
        else => try lower.push_term_kids(ctx, t.node, t.env, stk),
    }
    assert(stk.items.len <= max_walk_steps);
}

fn analyze_sym(
    ctx: lower.ExtCtx,
    t: lower.Term,
    sym: core_ir.SymId,
    res: *Analysis,
    seen_defs: *std.AutoHashMapUnmanaged(u32, void),
    stk: *std.ArrayList(lower.Term),
) lower.Err!void {
    assert(sym < ctx.model.ir.syms.len);
    if (ctx.lookup_local(t, sym)) |ci| {
        const c = ctx.cells.items[ci];
        if (c.kind == .thunk) try stk.append(ctx.gpa, .{ .node = c.a, .env = c.b });
        return;
    }
    const si = ctx.sym_info(sym);
    if (si.kind == .user_def and si.def_idx != none) {
        const d = ctx.def_at(si.def_idx);
        if (d.impure) {
            res.impure = true;
            return;
        }
        const gop = try seen_defs.getOrPut(ctx.gpa, si.def_idx);
        if (!gop.found_existing) {
            try stk.append(ctx.gpa, .{ .node = d.body, .env = 0 });
        }
    }
    assert(t.env < ctx.cell_count());
}

pub const BuiltHostDoms = struct {
    doms: []const HostDom = &.{},
    var_doms: []const HostVarDom = &.{},
};

fn canonicalize_host_regions(
    scratch: std.mem.Allocator,
    ctx: lower.ExtCtx,
    env: *eval.ModelEnv,
    regions: []HostRegion,
) lower.Err!void {
    assert(env.frozen);
    assert(regions.len <= max_regions);
    var promoted: std.ArrayList(eval.ModelEnv.HostEnvBinding) = .empty;
    defer promoted.deinit(ctx.gpa);
    var shadowed_buf: [256]intern.StrId = undefined;
    for (regions, 0..) |*r, ri| {
        assert(r.node != none);
        assert(r.base_env < env.cells_frozen);
        assert(r.bindings.len <= shadowed_buf.len);
        for (r.bindings, 0..) |b, bi| shadowed_buf[bi] = b.name;
        promoted.clearRetainingCapacity();
        r.base_env = try env.canonicalize_host_env(
            ctx.gpa,
            r.node,
            r.base_env,
            shadowed_buf[0..r.bindings.len],
            &promoted,
        );
        const total_b = promoted.items.len + r.bindings.len;
        if (total_b > 256) return error.Bail;
        const exp_b = try scratch.alloc(HostBinding, total_b);
        for (promoted.items, 0..) |pb, pi| {
            const pv = if (value.ValuePool.is_scratch(pb.val))
                env.pool.promote(pb.val) catch |err| return lower.map_eval_err(err)
            else
                pb.val;
            exp_b[pi] = .{ .name = pb.name, .val = pv };
        }
        for (r.bindings, 0..) |b, bi| {
            exp_b[promoted.items.len + bi] = .{
                .name = b.name,
                .val = try export_perm(ctx, &env.pool, b.val),
            };
        }
        r.bindings = exp_b;
        r.memo_group = try find_or_assign_group(&env.pool, regions[0..ri], r.*);
    }
}

pub fn build_host_doms(
    scratch: std.mem.Allocator,
    ctx: lower.ExtCtx,
    env: *eval.ModelEnv,
    pool: *const lower.DomPool,
    vars: []const lower.VarLayoutInfo,
    regions: []HostRegion,
) lower.Err!BuiltHostDoms {
    assert(pool.nodes.items.len > 0);
    assert(vars.len == env.var_count());
    try canonicalize_host_regions(scratch, ctx, env, regions);
    const doms = try scratch.alloc(HostDom, pool.nodes.items.len);
    for (pool.nodes.items, doms) |src, *dst| {
        dst.* = .{
            .bits = src.bits,
            .kind = switch (src.kind) {
                .boolean => .boolean,
                .integer => |r| .{ .integer = r },
                .enumeration => |xs| .{
                    .enumeration = try promote_slice(scratch, ctx, &env.pool, xs),
                },
                .subset => |xs| .{ .subset = try promote_slice(scratch, ctx, &env.pool, xs) },
                .record => |fields| blk: {
                    const out_f = try scratch.alloc(gpu_ir.HostRecField, fields.len);
                    for (fields, out_f) |rf, *df| {
                        df.* = .{ .name = rf.name, .dom = rf.dom, .rel_off = rf.rel_off };
                    }
                    break :blk .{ .record = out_f };
                },
                .function => |f| .{ .function = .{
                    .keys = try promote_slice(scratch, ctx, &env.pool, f.keys),
                    .elem = f.elem,
                    .elem_bits = f.elem_bits,
                } },
                .sequence => |s| .{ .sequence = .{
                    .elem = s.elem,
                    .elem_bits = s.elem_bits,
                    .len_bits = s.len_bits,
                    .capacity = s.capacity,
                } },
            },
        };
    }
    const vdoms = try scratch.alloc(HostVarDom, vars.len);
    for (vars, vdoms) |v, *dv| {
        dv.* = .{ .dom = v.dom, .offset = v.offset, .width = v.width };
    }
    return .{ .doms = doms, .var_doms = vdoms };
}

fn export_perm(
    ctx: lower.ExtCtx,
    env_pool: *value.ValuePool,
    id: value.ValueId,
) lower.Err!value.ValueId {
    const exp = try ctx.export_val(env_pool, id);
    if (value.ValuePool.is_scratch(exp)) {
        return env_pool.promote(exp) catch |err| return lower.map_eval_err(err);
    }
    return exp;
}

fn promote_slice(
    scratch: std.mem.Allocator,
    ctx: lower.ExtCtx,
    env_pool: *value.ValuePool,
    xs: []const value.ValueId,
) lower.Err![]const value.ValueId {
    assert(xs.len <= lower.max_items);
    const out = try scratch.alloc(value.ValueId, xs.len);
    for (xs, out) |v, *dv| dv.* = try export_perm(ctx, env_pool, v);
    assert(out.len == xs.len);
    return out;
}
