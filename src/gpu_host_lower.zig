//! Compile-time mixed-mode host-region registration and permanent domain materialization.
//!
//! Snapshots the constant lexical bindings of an un-lowerable pure subexpression, computes the
//! exact bitmask of state variables it reads (`read_vars_mask` and `read_word_mask`), shares
//! `memo_group` across structurally identical calls, and promotes referenced `ValueId`s into the
//! permanent `ValueArena` so per-worker `eval.ModelEnv` clones execute lock-free at runtime.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const value = @import("value.zig");
const gpu_ir = @import("gpu_ir.zig");
const lower = @import("gpu_lower.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const ExtCtx = lower.ExtCtx;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const VarLayoutInfo = lower.VarLayoutInfo;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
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
    term: Term,
    kind: gpu_ir.HostRegionKind,
    target_dom: DomId,
    target_off: u16 = 0,
    target_bits: u16 = 0,
    target_patch: bool = false,
};

pub fn register_region(
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
    word_kind: WordKind,
    regions: *std.ArrayList(HostRegion),
    req: RegionReq,
) Err!u16 {
    assert(vars.len == ctx.env.var_count());
    assert(req.term.node < ctx.store.nodes.items.len);
    if (regions.items.len >= max_regions) return error.Bail;

    const info = try analyze_term(ctx, vars, req.term);
    if (info.impure) return error.Bail;
    if (info.reads_primed and req.kind == .eval_scalar) return error.Bail;

    const snap = try snapshot_bindings(ctx, req.term);
    const word_mask = build_word_mask(vars, word_kind, info.read_vars);
    const group = try find_or_assign_group(
        ctx,
        regions.items,
        req,
        snap.base_env,
        snap.bindings,
        info.read_vars,
        info.reads_primed,
    );
    const rid: u16 = @intCast(regions.items.len);
    try regions.append(ctx.gpa, .{
        .node = req.term.node,
        .base_env = snap.base_env,
        .bindings = snap.bindings,
        .kind = req.kind,
        .read_vars_mask = info.read_vars,
        .read_word_mask = word_mask,
        .memo_group = group,
        .reads_primed = info.reads_primed,
        .target_dom = req.target_dom,
        .target_off = req.target_off,
        .target_bits = req.target_bits,
        .target_patch = req.target_patch,
    });
    assert(regions.items.len == @as(usize, rid) + 1);
    return rid;
}

fn build_word_mask(vars: []const VarLayoutInfo, kind: WordKind, var_mask: u64) WordVal {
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
    ctx: ExtCtx,
    existing: []const HostRegion,
    req: RegionReq,
    base_env: u32,
    bindings: []const HostBinding,
    read_vars: u64,
    reads_primed: bool,
) Err!u16 {
    assert(existing.len < max_regions);
    var max_g: u16 = 0;
    for (existing) |r| {
        if (r.memo_group >= max_g) max_g = r.memo_group + 1;
        if (r.node == req.term.node and r.base_env == base_env and r.kind == req.kind and
            r.read_vars_mask == read_vars and r.reads_primed == reads_primed and
            r.target_dom == req.target_dom and try bindings_eql(ctx, r.bindings, bindings))
        {
            return r.memo_group;
        }
    }
    assert(max_g <= existing.len);
    return max_g;
}

fn bindings_eql(ctx: ExtCtx, a: []const HostBinding, b: []const HostBinding) Err!bool {
    assert(a.len <= 256);
    assert(b.len <= 256);
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x.name != y.name) return false;
        const eq = ctx.env.pool.value_eq(x.val, y.val) catch |err| return lower.map_eval_err(err);
        if (!eq) return false;
    }
    return true;
}

const SnapResult = struct {
    base_env: u32,
    bindings: []const HostBinding,
};

fn snapshot_bindings(ctx: ExtCtx, term: Term) Err!SnapResult {
    assert(term.env < ctx.env.cells.items.len);
    const orig_scope = ctx.env.cells.items[term.env].scope;
    var needed: std.AutoHashMapUnmanaged(ast.StrId, void) = .empty;
    defer needed.deinit(ctx.gpa);
    try collect_free_names(ctx, term.node, &needed);

    var rev: std.ArrayList(HostBinding) = .empty;
    defer rev.deinit(ctx.gpa);
    var cur = term.env;
    var hops: u32 = 0;
    while (true) {
        const cell = ctx.env.cells.items[cur];
        if (cell.kind == .root or cell.scope != orig_scope) break;
        hops += 1;
        if (hops > 256) return error.Bail;
        if (needed.contains(cell.name)) {
            const val = try snapshot_cell_val(ctx, cell);
            const perm = ctx.env.pool.promote(val) catch |err| return lower.map_eval_err(err);
            try rev.append(ctx.gpa, .{ .name = cell.name, .val = perm });
            _ = needed.remove(cell.name);
        }
        assert(cell.next < cur);
        cur = cell.next;
    }
    const out = try ctx.gpa.alloc(HostBinding, rev.items.len);
    for (rev.items, 0..) |b, i| out[rev.items.len - 1 - i] = b;
    assert(cur < ctx.env.cells_frozen);
    return .{ .base_env = cur, .bindings = out };
}

fn snapshot_cell_val(ctx: ExtCtx, cell: anytype) Err!Id {
    assert(cell.kind != .root);
    return switch (cell.kind) {
        .val => cell.a,
        .thunk => (try ctx.eval_const(.{ .node = cell.a, .env = cell.b })) orelse error.Bail,
        .let_val => blk: {
            const d = ctx.store.defs.items[cell.a];
            if (d.body == none) return error.Bail;
            break :blk (try ctx.eval_const(.{ .node = d.body, .env = cell.b })) orelse error.Bail;
        },
        else => error.Bail,
    };
}

fn collect_free_names(
    ctx: ExtCtx,
    root: ast.NodeId,
    out: *std.AutoHashMapUnmanaged(ast.StrId, void),
) Err!void {
    assert(root < ctx.store.nodes.items.len);
    var stk: std.ArrayList(ast.NodeId) = .empty;
    defer stk.deinit(ctx.gpa);
    try stk.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (stk.pop()) |nid| {
        steps += 1;
        if (steps > max_walk_steps) return error.Bail;
        try push_node_names_and_kids(ctx, nid, out, &stk);
    }
    assert(steps > 0);
}

fn push_node_names_and_kids(
    ctx: ExtCtx,
    nid: ast.NodeId,
    out: *std.AutoHashMapUnmanaged(ast.StrId, void),
    stk: *std.ArrayList(ast.NodeId),
) Err!void {
    assert(nid < ctx.store.nodes.items.len);
    const n = ctx.store.node(nid);
    switch (n) {
        .ident => |id| if (id.module_alias == none) try out.put(ctx.gpa, id.name, {}),
        .apply => |a| {
            if (a.module_alias == none) try out.put(ctx.gpa, a.op_name, {});
            try stk.appendSlice(ctx.gpa, ctx.args(a.args));
        },
        .op => |o| try stk.appendSlice(ctx.gpa, ctx.args(o.args)),
        .fcn_apply => |fa| {
            try stk.append(ctx.gpa, fa.fcn);
            try stk.appendSlice(ctx.gpa, ctx.args(fa.args));
        },
        .field_access => |fa| try stk.append(ctx.gpa, fa.rec),
        .if_expr => |ie| try stk.appendSlice(ctx.gpa, &.{ ie.cond, ie.then_br, ie.else_br }),
        .let_in => |li| {
            for (ast.AstStore.get_slice(ast.DefId, &ctx.store.def_ids, li.defs)) |did| {
                const d = ctx.store.defs.items[did];
                if (d.body != none) try stk.append(ctx.gpa, d.body);
            }
            try stk.append(ctx.gpa, li.body);
        },
        .quant => |q| {
            for (ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, q.bounds)) |b| {
                if (b.set_node != none) try stk.append(ctx.gpa, b.set_node);
            }
            try stk.append(ctx.gpa, q.body);
        },
        .set_filter => |sf| {
            if (sf.bound.set_node != none) try stk.append(ctx.gpa, sf.bound.set_node);
            try stk.append(ctx.gpa, sf.pred);
        },
        .set_map => |sm| {
            for (ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, sm.bounds)) |b| {
                if (b.set_node != none) try stk.append(ctx.gpa, b.set_node);
            }
            try stk.append(ctx.gpa, sm.elem);
        },
        .choose => |ch| {
            if (ch.bound.set_node != none) try stk.append(ctx.gpa, ch.bound.set_node);
            try stk.append(ctx.gpa, ch.body);
        },
        else => try push_node_kids_extra(ctx, n, stk),
    }
    assert(stk.items.len <= max_walk_steps);
}

fn push_node_kids_extra(
    ctx: ExtCtx,
    n: ast.Expr,
    stk: *std.ArrayList(ast.NodeId),
) Err!void {
    assert(stk.items.len <= max_walk_steps);
    switch (n) {
        .record, .record_set => |r| {
            for (ast.AstStore.get_slice(ast.FieldNode, &ctx.store.field_nodes, r)) |f| {
                try stk.append(ctx.gpa, f.node);
            }
        },
        .except => |ex| {
            try stk.append(ctx.gpa, ex.base);
            const upds = ast.AstStore.get_slice(
                ast.ExceptUpdate,
                &ctx.store.except_updates,
                ex.updates,
            );
            for (upds) |u| {
                const path = ast.AstStore.get_slice(
                    ast.ExceptPathElem,
                    &ctx.store.except_paths,
                    u.path,
                );
                for (path) |pe| if (!pe.is_field) try stk.append(ctx.gpa, pe.key_node);
                try stk.append(ctx.gpa, u.value);
            }
        },
        .case_expr => |ce| {
            for (ast.AstStore.get_slice(ast.CaseArm, &ctx.store.case_arms, ce.arms)) |arm| {
                try stk.append(ctx.gpa, arm.guard);
                try stk.append(ctx.gpa, arm.body);
            }
            if (ce.other != none) try stk.append(ctx.gpa, ce.other);
        },
        .fcn_def => |fd| {
            for (ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, fd.bounds)) |b| {
                if (b.set_node != none) try stk.append(ctx.gpa, b.set_node);
            }
            try stk.append(ctx.gpa, fd.body);
        },
        .label => |lb| try stk.append(ctx.gpa, lb.body),
        else => {},
    }
    assert(stk.items.len <= max_walk_steps);
}

fn analyze_term(ctx: ExtCtx, vars: []const VarLayoutInfo, root: Term) Err!Analysis {
    assert(vars.len == ctx.env.var_count());
    assert(root.node < ctx.store.nodes.items.len);
    var res: Analysis = .{};
    var seen_defs: std.AutoHashMapUnmanaged(ast.DefId, void) = .empty;
    defer seen_defs.deinit(ctx.gpa);
    var stk: std.ArrayList(Term) = .empty;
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
    ctx: ExtCtx,
    t: Term,
    res: *Analysis,
    seen_defs: *std.AutoHashMapUnmanaged(ast.DefId, void),
    stk: *std.ArrayList(Term),
) Err!void {
    assert(t.node < ctx.store.nodes.items.len);
    const n = ctx.expr(t);
    switch (n) {
        .ident => |id| try analyze_ref(ctx, t, id.name, id.module_alias, .{}, res, seen_defs, stk),
        .apply => |a| {
            for (ctx.args(a.args)) |arg| try stk.append(ctx.gpa, t.with(arg));
            try analyze_ref(ctx, t, a.op_name, a.module_alias, a.args, res, seen_defs, stk);
        },
        .op => |o| {
            if (o.kind == .prime or o.kind == .unchanged) res.reads_primed = true;
            if (o.kind == .enabled) res.impure = true;
            for (ctx.args(o.args)) |a| try stk.append(ctx.gpa, t.with(a));
        },
        .fcn_apply => |fa| {
            try stk.append(ctx.gpa, t.with(fa.fcn));
            for (ctx.args(fa.args)) |a| try stk.append(ctx.gpa, t.with(a));
        },
        .field_access => |fa| try stk.append(ctx.gpa, t.with(fa.rec)),
        .if_expr => |ie| {
            try stk.append(ctx.gpa, t.with(ie.cond));
            try stk.append(ctx.gpa, t.with(ie.then_br));
            try stk.append(ctx.gpa, t.with(ie.else_br));
        },
        .let_in => |li| {
            const le = ctx.let_scope(t.env, li) catch {
                res.impure = true;
                return;
            };
            try stk.append(ctx.gpa, .{ .node = li.body, .env = le });
        },
        .quant => |q| try push_quant_terms(ctx, t, q.bounds, q.body, stk),
        .set_map => |sm| try push_quant_terms(ctx, t, sm.bounds, sm.elem, stk),
        .fcn_def => |fd| try push_quant_terms(ctx, t, fd.bounds, fd.body, stk),
        .set_filter => |sf| {
            if (sf.bound.set_node != none) try stk.append(ctx.gpa, t.with(sf.bound.set_node));
            try stk.append(ctx.gpa, t.with(sf.pred));
        },
        .choose => |ch| {
            if (ch.bound.set_node != none) try stk.append(ctx.gpa, t.with(ch.bound.set_node));
            try stk.append(ctx.gpa, t.with(ch.body));
        },
        else => try step_analyze_extra(ctx, t, n, stk),
    }
    assert(stk.items.len <= max_walk_steps);
}

fn step_analyze_extra(
    ctx: ExtCtx,
    t: Term,
    n: ast.Expr,
    stk: *std.ArrayList(Term),
) Err!void {
    assert(t.node < ctx.store.nodes.items.len);
    switch (n) {
        .record, .record_set => |r| {
            for (ast.AstStore.get_slice(ast.FieldNode, &ctx.store.field_nodes, r)) |f| {
                try stk.append(ctx.gpa, t.with(f.node));
            }
        },
        .except => |ex| {
            try stk.append(ctx.gpa, t.with(ex.base));
            const upds = ast.AstStore.get_slice(
                ast.ExceptUpdate,
                &ctx.store.except_updates,
                ex.updates,
            );
            for (upds) |u| {
                const path = ast.AstStore.get_slice(
                    ast.ExceptPathElem,
                    &ctx.store.except_paths,
                    u.path,
                );
                for (path) |pe| if (!pe.is_field) try stk.append(ctx.gpa, t.with(pe.key_node));
                try stk.append(ctx.gpa, t.with(u.value));
            }
        },
        .case_expr => |ce| {
            for (ast.AstStore.get_slice(ast.CaseArm, &ctx.store.case_arms, ce.arms)) |arm| {
                try stk.append(ctx.gpa, t.with(arm.guard));
                try stk.append(ctx.gpa, t.with(arm.body));
            }
            if (ce.other != none) try stk.append(ctx.gpa, t.with(ce.other));
        },
        .label => |lb| try stk.append(ctx.gpa, t.with(lb.body)),
        else => {},
    }
    assert(stk.items.len <= max_walk_steps);
}

fn push_quant_terms(
    ctx: ExtCtx,
    t: Term,
    bounds_r: ast.RangeSlice,
    body: ast.NodeId,
    stk: *std.ArrayList(Term),
) Err!void {
    assert(body < ctx.store.nodes.items.len);
    for (ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, bounds_r)) |b| {
        if (b.set_node != none) try stk.append(ctx.gpa, t.with(b.set_node));
    }
    try stk.append(ctx.gpa, t.with(body));
    assert(stk.items.len > 0);
}

fn analyze_ref(
    ctx: ExtCtx,
    t: Term,
    name: ast.StrId,
    alias: ast.StrId,
    args_r: ast.RangeSlice,
    res: *Analysis,
    seen_defs: *std.AutoHashMapUnmanaged(ast.DefId, void),
    stk: *std.ArrayList(Term),
) Err!void {
    assert(name < ctx.env.strings.count());
    const r = ctx.env.resolve_ref(name, alias, t.env, ctx.args(args_r)) catch return;
    switch (r.kind) {
        .sym => switch (r.sym.kind) {
            .variable => {
                const vi = ctx.env.var_index.get(name) orelse return;
                res.read_vars |= @as(u64, 1) << @intCast(vi);
            },
            .def => {
                const did = r.sym.id;
                if (did < ctx.env.def_impure.items.len and ctx.env.def_impure.items[did]) {
                    res.impure = true;
                    return;
                }
                const gop = try seen_defs.getOrPut(ctx.gpa, did);
                if (!gop.found_existing) {
                    const d = ctx.store.defs.items[did];
                    if (d.body != none) {
                        const base = ctx.env.scopes.items[r.scope].root;
                        try stk.append(ctx.gpa, .{ .node = d.body, .env = base });
                    }
                }
            },
            else => {},
        },
        .local => {
            const c = ctx.env.cells.items[r.cell];
            if (c.kind == .thunk) {
                try stk.append(ctx.gpa, .{ .node = c.a, .env = c.b });
            } else if (c.kind == .let_val or c.kind == .op_let) {
                const d = ctx.store.defs.items[c.a];
                if (d.body != none) try stk.append(ctx.gpa, .{ .node = d.body, .env = c.b });
            }
        },
        .expr => try stk.append(ctx.gpa, .{ .node = r.node, .env = r.env }),
        .builtin => {
            const nm = ctx.env.strings.get(name);
            if (std.mem.eql(u8, nm, "Print") or std.mem.eql(u8, nm, "PrintT") or
                std.mem.eql(u8, nm, "Assert") or std.mem.eql(u8, nm, "TLCSet") or
                std.mem.eql(u8, nm, "TLCGet") or std.mem.eql(u8, nm, "RandomElement") or
                std.mem.eql(u8, nm, "JavaTime"))
            {
                res.impure = true;
            }
        },
        else => {},
    }
    assert(t.env < ctx.env.cells.items.len);
}

pub const BuiltHostDoms = struct {
    doms: []const HostDom = &.{},
    var_doms: []const HostVarDom = &.{},
};

pub fn build_host_doms(
    scratch: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
) Err!BuiltHostDoms {
    assert(pool.nodes.items.len > 0);
    assert(vars.len == ctx.env.var_count());
    const doms = try scratch.alloc(HostDom, pool.nodes.items.len);
    for (pool.nodes.items, doms) |src, *dst| {
        dst.* = .{
            .bits = src.bits,
            .kind = switch (src.kind) {
                .boolean => .boolean,
                .integer => |r| .{ .integer = r },
                .enumeration => |xs| .{ .enumeration = try promote_slice(scratch, ctx, xs) },
                .subset => |xs| .{ .subset = try promote_slice(scratch, ctx, xs) },
                .record => |fields| blk: {
                    const out_f = try scratch.alloc(gpu_ir.HostRecField, fields.len);
                    for (fields, out_f) |rf, *df| {
                        df.* = .{ .name = rf.name, .dom = rf.dom, .rel_off = rf.rel_off };
                    }
                    break :blk .{ .record = out_f };
                },
                .function => |f| .{ .function = .{
                    .keys = try promote_slice(scratch, ctx, f.keys),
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

fn promote_slice(scratch: Allocator, ctx: ExtCtx, xs: []const Id) Err![]const Id {
    assert(xs.len <= lower.max_items);
    const out = try scratch.alloc(Id, xs.len);
    for (xs, out) |v, *dv| {
        dv.* = ctx.env.pool.promote(v) catch |err| return lower.map_eval_err(err);
    }
    assert(out.len == xs.len);
    return out;
}
