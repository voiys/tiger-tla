//! Iterative lambda-lifting of `RECURSIVE` local `LET` operators into top-level `CoreDef`s.
//!
//! Takes `*const eval.ModelEnv` through `self`: ZERO writes to `env.cells` / `env.scopes`.
//! Zero recursion: free-identifier discovery uses an explicit heap worklist.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ast_kids = @import("ast_kids.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const res_mod = @import("core_desugar_res.zig");

const StrId = intern.StrId;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const AstStore = ast.AstStore;
const SymId = core_ir.SymId;
const Phase = core_ir.Phase;
const invalid = core_ir.invalid_id;
const DesugarError = res_mod.ResError;

pub const max_captures: usize = 8;

pub const LiftedRecDef = struct {
    sym: SymId,
    def_id: DefId,
    scope: u32,
    phase: Phase,
    explicit_arity: u16,
    cap_count: u8,
    cap_names: [max_captures]StrId = @splat(invalid),
    cap_syms: [max_captures]SymId = @splat(invalid),
};

const FreeWork = union(enum) {
    node: NodeId,
    pop_shadow: usize,
    enter_params: struct { params: ast.RangeSlice, node: NodeId },
};

const FreeRef = struct { name: StrId, alias: StrId };

fn is_shadowed(shadows: []const StrId, nm: StrId) bool {
    return std.mem.indexOfScalar(StrId, shadows, nm) != null;
}

fn push_scoped_bounds(
    self: anytype,
    bs: []const ast.Bound,
    body: NodeId,
    rec_name: StrId,
    work: *std.ArrayList(FreeWork),
    shadows: *std.ArrayList(StrId),
) DesugarError!void {
    for (bs) |b| {
        if (b.set_node != invalid) try work.append(self.gpa, .{ .node = b.set_node });
    }
    try work.append(self.gpa, .{ .pop_shadow = shadows.items.len });
    if (rec_name != invalid) try shadows.append(self.gpa, rec_name);
    for (bs) |b| {
        for (self.strs_of(b.names)) |nm| try shadows.append(self.gpa, nm);
    }
    try work.append(self.gpa, .{ .node = body });
}

fn push_let_in(
    self: anytype,
    li: anytype,
    work: *std.ArrayList(FreeWork),
    shadows: *std.ArrayList(StrId),
) DesugarError!void {
    const st = self.env.store;
    try work.append(self.gpa, .{ .pop_shadow = shadows.items.len });
    const lds = AstStore.get_slice(DefId, &st.def_ids, li.defs);
    for (lds) |ld| try shadows.append(self.gpa, st.defs.items[ld].name);
    const lis = AstStore.get_slice(ast.InstId, &st.inst_ids, li.insts);
    for (lis) |ii| {
        const al = st.insts.items[ii].alias;
        if (al != invalid) try shadows.append(self.gpa, al);
    }
    try work.append(self.gpa, .{ .node = li.body });
    for (lds) |ld| {
        const d = st.defs.items[ld];
        if (d.body == invalid) continue;
        const item: FreeWork = if (d.params.len > 0)
            .{ .enter_params = .{ .params = d.params, .node = d.body } }
        else
            .{ .node = d.body };
        try work.append(self.gpa, item);
    }
    for (lis) |ii| {
        const inst = st.insts.items[ii];
        for (AstStore.get_slice(ast.Subst, &st.substs, inst.substs)) |sb| {
            const item: FreeWork = if (inst.params.len > 0)
                .{ .enter_params = .{ .params = inst.params, .node = sb.expr } }
            else
                .{ .node = sb.expr };
            try work.append(self.gpa, item);
        }
    }
}

fn record_free(
    gpa: std.mem.Allocator,
    nm: StrId,
    alias: StrId,
    shadows: []const StrId,
    out: *std.ArrayList(FreeRef),
) DesugarError!void {
    if (alias != invalid) return;
    if (is_shadowed(shadows, nm)) return;
    for (out.items) |prev| {
        if (prev.name == nm and prev.alias == alias) return;
    }
    try out.append(gpa, .{ .name = nm, .alias = alias });
}

fn visit_free_node(
    self: anytype,
    nid: NodeId,
    work: *std.ArrayList(FreeWork),
    sh: *std.ArrayList(StrId),
    ctx: anytype,
    comptime on_ref: anytype,
) DesugarError!void {
    const st = self.env.store;
    const g = self.gpa;
    switch (st.node(nid)) {
        .ident => |idn| try on_ref(self, idn.name, idn.module_alias, sh.items, ctx),
        .apply => |a| {
            try on_ref(self, a.op_name, a.module_alias, sh.items, ctx);
            for (AstStore.get_slice(NodeId, &st.node_ids, a.args)) |arg| {
                try work.append(g, .{ .node = arg });
            }
        },
        .quant => |q| {
            const bs = AstStore.get_slice(ast.Bound, &st.bounds, q.bounds);
            try push_scoped_bounds(self, bs, q.body, invalid, work, sh);
        },
        .choose => |ch| try push_scoped_bounds(self, &.{ch.bound}, ch.body, invalid, work, sh),
        .set_filter => |sf| try push_scoped_bounds(
            self,
            &.{sf.bound},
            sf.pred,
            invalid,
            work,
            sh,
        ),
        .set_map => |sm| {
            const bs = AstStore.get_slice(ast.Bound, &st.bounds, sm.bounds);
            try push_scoped_bounds(self, bs, sm.elem, invalid, work, sh);
        },
        .fcn_def => |fd| {
            const bs = AstStore.get_slice(ast.Bound, &st.bounds, fd.bounds);
            try push_scoped_bounds(self, bs, fd.body, fd.rec_name, work, sh);
        },
        .lambda => |lm| {
            try work.append(g, .{ .pop_shadow = sh.items.len });
            for (AstStore.get_slice(ast.Param, &st.params, lm.params)) |p| try sh.append(g, p.name);
            try work.append(g, .{ .node = lm.body });
        },
        .temporal_quant => |tq| {
            try work.append(g, .{ .pop_shadow = sh.items.len });
            for (self.strs_of(tq.names)) |nm| try sh.append(g, nm);
            try work.append(g, .{ .node = tq.body });
        },
        .let_in => |li| try push_let_in(self, li, work, sh),
        else => {
            var kids: std.ArrayList(NodeId) = .empty;
            defer kids.deinit(g);
            try ast_kids.push_children_list(st, g, &kids, nid, .{});
            for (kids.items) |kid| try work.append(g, .{ .node = kid });
        },
    }
}

/// Shared iterative scoped AST reference walker used by `LET` dependency sorting and
/// recursive-`LET` capture discovery.
pub fn walk_scoped_refs(
    self: anytype,
    root: NodeId,
    init_shadows: []const StrId,
    ctx: anytype,
    comptime on_ref: anytype,
) DesugarError!void {
    var shadows: std.ArrayList(StrId) = .empty;
    defer shadows.deinit(self.gpa);
    try shadows.appendSlice(self.gpa, init_shadows);
    var work: std.ArrayList(FreeWork) = .empty;
    defer work.deinit(self.gpa);
    try work.append(self.gpa, .{ .node = root });
    while (work.pop()) |item| {
        switch (item) {
            .pop_shadow => |mark| shadows.shrinkRetainingCapacity(mark),
            .enter_params => |ep| {
                try work.append(self.gpa, .{ .pop_shadow = shadows.items.len });
                for (AstStore.get_slice(ast.Param, &self.env.store.params, ep.params)) |p| {
                    try shadows.append(self.gpa, p.name);
                }
                try work.append(self.gpa, .{ .node = ep.node });
            },
            .node => |nid| try visit_free_node(self, nid, &work, &shadows, ctx, on_ref),
        }
    }
}

fn on_free_cap_ref(
    self: anytype,
    nm: StrId,
    alias: StrId,
    shadows: []const StrId,
    out: *std.ArrayList(FreeRef),
) DesugarError!void {
    try record_free(self.gpa, nm, alias, shadows, out);
}

fn collect_caps(
    self: anytype,
    d: ast.DefNode,
    params: []const ast.Param,
    lenv: u32,
    lr: *LiftedRecDef,
) DesugarError!void {
    assert(d.body != invalid);
    assert(d.is_recursive);
    var init_sh: std.ArrayList(StrId) = .empty;
    defer init_sh.deinit(self.gpa);
    try init_sh.append(self.gpa, d.name);
    for (params) |p| try init_sh.append(self.gpa, p.name);
    var refs: std.ArrayList(FreeRef) = .empty;
    defer refs.deinit(self.gpa);
    try walk_scoped_refs(self, d.body, init_sh.items, &refs, on_free_cap_ref);
    for (refs.items) |fr| {
        const r = try self.res.resolve_ref(fr.name, fr.alias, lenv, &.{});
        switch (r.kind) {
            .sym_val => {
                if (lr.cap_count >= max_captures) return error.Unsupported;
                lr.cap_names[lr.cap_count] = fr.name;
                lr.cap_syms[lr.cap_count] = r.sym_id;
                lr.cap_count += 1;
            },
            .sym, .builtin, .value, .frozen_val => {},
            else => return error.Unsupported,
        }
    }
}

pub const RecCell = struct { did: DefId, cell_idx: usize };

/// Binds `LET` instances, patches sibling environment links, and lifts recursive local operators.
pub fn finish_let_env(
    self: anytype,
    defs: []const DefId,
    insts: []const ast.InstId,
    first_cell: usize,
    rec_cells: []const RecCell,
    ninsts: *std.ArrayList(ast.InstId),
    lenv_in: u32,
    caller_env: u32,
    phase: Phase,
) DesugarError!u32 {
    var lenv = lenv_in;
    for (insts) |ii| {
        const alias = self.env.store.insts.items[ii].alias;
        if (alias == invalid) {
            lenv = try self.res.bind(lenv, .inst_open, invalid, ii, 0);
        } else {
            var is_def = false;
            for (defs) |did| {
                if (self.env.store.defs.items[did].inst_id == ii) is_def = true;
            }
            if (!is_def) {
                lenv = try self.res.bind(lenv, .inst_def, alias, ii, 0);
                try ninsts.append(self.gpa, ii);
            }
        }
    }
    for (self.res.cells.items[first_cell..]) |*cell| {
        if (cell.kind == .inst_def or cell.kind == .op_def or cell.kind == .inst_open) {
            cell.b = lenv;
        }
    }
    for (rec_cells) |rc| try lift_let_rec_def(self, rc.did, rc.cell_idx, lenv, caller_env, phase);
    return lenv;
}

/// Lifts a `RECURSIVE` local `LET` operator into a top-level `CoreDef` with captured `sym_val`
/// bindings appended as explicit parameters.
pub fn lift_let_rec_def(
    self: anytype,
    did: DefId,
    cell_idx: usize,
    lenv: u32,
    caller_env: u32,
    phase: Phase,
) DesugarError!void {
    assert(did < self.env.store.defs.items.len);
    assert(cell_idx < self.res.cells.items.len);
    const d = self.env.store.defs.items[did];
    assert(d.is_recursive);
    if (d.body == invalid) return error.Unsupported;
    const params = AstStore.get_slice(ast.Param, &self.env.store.params, d.params);
    for (params) |p| {
        if (p.arity > 0) return error.Unsupported;
    }
    if (params.len > max_captures) return error.Unsupported;
    const scope = self.res.scope_of(caller_env);
    var lr: LiftedRecDef = .{
        .sym = invalid,
        .def_id = did,
        .scope = scope,
        .phase = phase,
        .explicit_arity = @intCast(params.len),
        .cap_count = 0,
    };
    try collect_caps(self, d, params, lenv, &lr);
    if (params.len + lr.cap_count > max_captures) return error.Unsupported;
    const def_idx: u32 = @intCast(self.defs.items.len);
    const sym = try self.ir.add_sym(self.gpa, .{
        .name = d.name,
        .kind = .user_def,
        .arity = @intCast(params.len + lr.cap_count),
        .is_rec = true,
        .def_idx = def_idx,
    });
    lr.sym = sym;
    try self.defs.append(self.gpa, .{
        .sym = sym,
        .name = d.name,
        .body = 0,
        .is_recursive = true,
    });
    const li: u32 = @intCast(self.lifted_recs.items.len);
    try self.lifted_recs.append(self.gpa, lr);
    self.res.cells.items[cell_idx].kind = .lifted_rec;
    self.res.cells.items[cell_idx].a = li;
    self.res.cells.items[cell_idx].b = 0;
    try self.def_queue.append(self.gpa, .{
        .def_id = did,
        .scope = scope,
        .sym = sym,
        .def_idx = def_idx,
        .env = lenv,
        .phase = phase,
        .lifted_idx = li,
    });
}
