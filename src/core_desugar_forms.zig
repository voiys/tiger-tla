//! Compound-form desugaring helpers (`CASE`, `LET`, binders, `fcn_def`, `record`, `EXCEPT`,
//! `LAMBDA`, temporal quantifiers) for `core_desugar.zig`.
//!
//! Takes `*const eval.ModelEnv` through `self`: ZERO writes to `env.cells` / `env.scopes`.
//! Zero recursion: every helper pushes continuation frames onto `self.work`.

const std = @import("std");
const assert = std.debug.assert;
const ana = @import("core_desugar_ana.zig");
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
const SrcLoc = core_ir.SrcLoc;
const Phase = core_ir.Phase;
const invalid = core_ir.invalid_id;
const LowerReq = ana.LowerReq;
const DesugarError = res_mod.ResError;

const case_trap_msg =
    "Attempted to evaluate a CASE expression in which none of the conditions were true.";

pub const BoundItem = struct { sym: SymId, set_node: NodeId, ts: u32, tc: u32 };

pub fn lower_case(
    self: anytype,
    arms_r: ast.RangeSlice,
    other: NodeId,
    env_ref: u32,
    phase: Phase,
    loc: SrcLoc,
) DesugarError!void {
    const arms = AstStore.get_slice(ast.CaseArm, &self.env.store.case_arms, arms_r);
    assert(env_ref != invalid);
    assert(arms.len < 65536);
    for (arms) |_| try self.push_w(.{ .finish_if = loc });
    if (other != invalid) {
        try self.push_lowers(&.{other}, env_ref, phase);
    } else {
        if (self.case_trap_id == invalid) {
            self.case_trap_id = self.env.strings.lookup(case_trap_msg) orelse 0;
        }
        const trap = try self.ir.emit_trap(self.gpa, self.case_trap_id, loc);
        try self.push_w(.{ .push_expr = trap });
    }
    var k = arms.len;
    while (k > 0) {
        k -= 1;
        try self.push_lowers(&.{ arms[k].guard, arms[k].body }, env_ref, phase);
    }
}

fn let_def_inst(self: anytype, defs: []const DefId, inst: ast.InstId) bool {
    for (defs) |d| {
        if (self.env.store.defs.items[d].inst_id == inst) return true;
    }
    return false;
}

const DepWork = union(enum) {
    node: NodeId,
    pop_shadow: usize,
    enter_params: struct { params: ast.RangeSlice, node: NodeId },
};

fn is_shadowed(shadows: []const StrId, nm: StrId) bool {
    return std.mem.indexOfScalar(StrId, shadows, nm) != null;
}

fn match_name(
    all_names: []const StrId,
    nm: StrId,
    gpa: std.mem.Allocator,
    out: *std.ArrayList(usize),
) DesugarError!void {
    for (all_names, 0..) |cand, j| {
        if (cand == nm and std.mem.indexOfScalar(usize, out.items, j) == null) {
            try out.append(gpa, j);
        }
    }
}

fn match_ref(
    self: anytype,
    nm: StrId,
    alias: StrId,
    shadows: []const StrId,
    all_names: []const StrId,
    out: *std.ArrayList(usize),
) DesugarError!void {
    const key = if (alias != invalid) blk: {
        const txt = self.env.strings.get(alias);
        const bang = std.mem.indexOfScalar(u8, txt, '!') orelse break :blk alias;
        break :blk self.env.strings.lookup(txt[0..bang]) orelse return;
    } else nm;
    if (!is_shadowed(shadows, key)) try match_name(all_names, key, self.gpa, out);
}

fn push_dep_children(self: anytype, nid: NodeId, work: *std.ArrayList(DepWork)) DesugarError!void {
    var kids: std.ArrayList(NodeId) = .empty;
    defer kids.deinit(self.gpa);
    try ast_kids.push_children_list(self.env.store, self.gpa, &kids, nid, .{});
    for (kids.items) |kid| try work.append(self.gpa, .{ .node = kid });
}

fn push_dep_scoped_bounds(
    self: anytype,
    bs: []const ast.Bound,
    body: NodeId,
    rec_name: StrId,
    work: *std.ArrayList(DepWork),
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

fn push_dep_let_in(
    self: anytype,
    li: anytype,
    work: *std.ArrayList(DepWork),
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
        const item: DepWork = if (d.params.len > 0)
            .{ .enter_params = .{ .params = d.params, .node = d.body } }
        else
            .{ .node = d.body };
        try work.append(self.gpa, item);
    }
    for (lis) |ii| {
        const inst = st.insts.items[ii];
        const subs = AstStore.get_slice(ast.Subst, &st.substs, inst.substs);
        for (subs) |sb| {
            const item: DepWork = if (inst.params.len > 0)
                .{ .enter_params = .{ .params = inst.params, .node = sb.expr } }
            else
                .{ .node = sb.expr };
            try work.append(self.gpa, item);
        }
    }
}

fn visit_dep_node(
    self: anytype,
    nid: NodeId,
    names: []const StrId,
    work: *std.ArrayList(DepWork),
    sh: *std.ArrayList(StrId),
    out: *std.ArrayList(usize),
) DesugarError!void {
    const st = self.env.store;
    const g = self.gpa;
    switch (st.node(nid)) {
        .ident => |idn| try match_ref(self, idn.name, idn.module_alias, sh.items, names, out),
        .apply => |a| {
            try match_ref(self, a.op_name, a.module_alias, sh.items, names, out);
            for (AstStore.get_slice(NodeId, &st.node_ids, a.args)) |arg| {
                try work.append(g, .{ .node = arg });
            }
        },
        .quant => |q| {
            const bs = AstStore.get_slice(ast.Bound, &st.bounds, q.bounds);
            try push_dep_scoped_bounds(self, bs, q.body, invalid, work, sh);
        },
        .choose => |ch| try push_dep_scoped_bounds(self, &.{ch.bound}, ch.body, invalid, work, sh),
        .set_filter => |sf| try push_dep_scoped_bounds(
            self,
            &.{sf.bound},
            sf.pred,
            invalid,
            work,
            sh,
        ),
        .set_map => |sm| {
            const bs = AstStore.get_slice(ast.Bound, &st.bounds, sm.bounds);
            try push_dep_scoped_bounds(self, bs, sm.elem, invalid, work, sh);
        },
        .fcn_def => |fd| {
            const bs = AstStore.get_slice(ast.Bound, &st.bounds, fd.bounds);
            try push_dep_scoped_bounds(self, bs, fd.body, fd.rec_name, work, sh);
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
        .let_in => |li| try push_dep_let_in(self, li, work, sh),
        else => try push_dep_children(self, nid, work),
    }
}

fn collect_let_deps(
    self: anytype,
    root: NodeId,
    init_shadows: []const StrId,
    all_names: []const StrId,
    deps_out: *std.ArrayList(usize),
) DesugarError!void {
    var shadows: std.ArrayList(StrId) = .empty;
    defer shadows.deinit(self.gpa);
    try shadows.appendSlice(self.gpa, init_shadows);
    var work: std.ArrayList(DepWork) = .empty;
    defer work.deinit(self.gpa);
    try work.append(self.gpa, .{ .node = root });
    while (work.pop()) |item| {
        switch (item) {
            .pop_shadow => |mark| shadows.shrinkRetainingCapacity(mark),
            .enter_params => |ep| {
                try work.append(self.gpa, .{ .pop_shadow = shadows.items.len });
                const prms = AstStore.get_slice(ast.Param, &self.env.store.params, ep.params);
                for (prms) |p| try shadows.append(self.gpa, p.name);
                try work.append(self.gpa, .{ .node = ep.node });
            },
            .node => |nid| try visit_dep_node(self, nid, all_names, &work, &shadows, deps_out),
        }
    }
}

fn fill_let_graph(
    self: anytype,
    bdefs: []const DefId,
    opdefs: []const DefId,
    ninsts: []const ast.InstId,
    all_names: []const StrId,
    direct: []std.ArrayList(usize),
) DesugarError!void {
    const store = self.env.store;
    const m = bdefs.len;
    const o = opdefs.len;
    var psh: std.ArrayList(StrId) = .empty;
    defer psh.deinit(self.gpa);
    for (bdefs, 0..) |did, i| {
        try collect_let_deps(self, store.defs.items[did].body, &.{}, all_names, &direct[i]);
    }
    for (opdefs, 0..) |did, i| {
        psh.clearRetainingCapacity();
        const d = store.defs.items[did];
        for (AstStore.get_slice(ast.Param, &store.params, d.params)) |p| {
            try psh.append(self.gpa, p.name);
        }
        try collect_let_deps(self, d.body, psh.items, all_names, &direct[m + i]);
    }
    for (ninsts, 0..) |ii, i| {
        psh.clearRetainingCapacity();
        const inst = store.insts.items[ii];
        for (AstStore.get_slice(ast.Param, &store.params, inst.params)) |p| {
            try psh.append(self.gpa, p.name);
        }
        const subs = AstStore.get_slice(ast.Subst, &store.substs, inst.substs);
        for (subs) |sb| {
            try collect_let_deps(self, sb.expr, psh.items, all_names, &direct[m + o + i]);
        }
    }
}

fn kahn_order_vals(
    gpa: std.mem.Allocator,
    m: usize,
    direct: []const std.ArrayList(usize),
) DesugarError![]usize {
    const total = direct.len;
    const indeg = try gpa.alloc(u32, m);
    defer gpa.free(indeg);
    @memset(indeg, 0);
    const adj = try gpa.alloc(std.ArrayList(usize), m);
    defer {
        for (adj) |*a| a.deinit(gpa);
        gpa.free(adj);
    }
    @memset(adj, .empty);
    const seen = try gpa.alloc(bool, total);
    defer gpa.free(seen);
    var stk: std.ArrayList(usize) = .empty;
    defer stk.deinit(gpa);
    for (0..m) |i| {
        @memset(seen, false);
        stk.clearRetainingCapacity();
        for (direct[i].items) |d| {
            if (!seen[d]) {
                seen[d] = true;
                try stk.append(gpa, d);
            }
        }
        while (stk.pop()) |u| {
            if (u < m) {
                if (u == i) return error.Cycle;
                if (std.mem.indexOfScalar(usize, adj[u].items, i) == null) {
                    try adj[u].append(gpa, i);
                    indeg[i] += 1;
                }
            } else {
                for (direct[u].items) |d| {
                    if (!seen[d]) {
                        seen[d] = true;
                        try stk.append(gpa, d);
                    }
                }
            }
        }
    }
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(gpa);
    for (indeg, 0..) |dg, i| if (dg == 0) try queue.append(gpa, i);
    const order = try gpa.alloc(usize, m);
    errdefer gpa.free(order);
    var out_len: usize = 0;
    var qi: usize = 0;
    while (qi < queue.items.len) : (qi += 1) {
        const u = queue.items[qi];
        order[out_len] = u;
        out_len += 1;
        for (adj[u].items) |v| {
            indeg[v] -= 1;
            if (indeg[v] == 0) try queue.append(gpa, v);
        }
    }
    if (out_len < m) return error.Cycle;
    return order;
}

fn topo_order_let_vals(
    self: anytype,
    bsyms: *std.ArrayList(SymId),
    bdefs: *std.ArrayList(DefId),
    opdefs: []const DefId,
    ninsts: []const ast.InstId,
) DesugarError!void {
    const m = bdefs.items.len;
    if (m <= 1) return;
    const total = m + opdefs.len + ninsts.len;
    const all_names = try self.gpa.alloc(StrId, total);
    defer self.gpa.free(all_names);
    for (bdefs.items, 0..) |did, i| all_names[i] = self.env.store.defs.items[did].name;
    for (opdefs, 0..) |did, i| all_names[m + i] = self.env.store.defs.items[did].name;
    for (ninsts, 0..) |ii, i| {
        all_names[m + opdefs.len + i] = self.env.store.insts.items[ii].alias;
    }
    const direct = try self.gpa.alloc(std.ArrayList(usize), total);
    defer {
        for (direct) |*d| d.deinit(self.gpa);
        self.gpa.free(direct);
    }
    @memset(direct, .empty);
    try fill_let_graph(self, bdefs.items, opdefs, ninsts, all_names, direct);
    const order = try kahn_order_vals(self.gpa, m, direct);
    defer self.gpa.free(order);
    const os = try self.gpa.dupe(SymId, bsyms.items);
    defer self.gpa.free(os);
    const od = try self.gpa.dupe(DefId, bdefs.items);
    defer self.gpa.free(od);
    for (order, 0..) |idx, k| {
        bsyms.items[k] = os[idx];
        bdefs.items[k] = od[idx];
    }
}

pub fn lower_let(
    self: anytype,
    defs_r: ast.RangeSlice,
    insts_r: ast.RangeSlice,
    body: NodeId,
    env_ref: u32,
    phase: Phase,
    loc: SrcLoc,
) DesugarError!void {
    const defs = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
    const insts = AstStore.get_slice(ast.InstId, &self.env.store.inst_ids, insts_r);
    assert(env_ref != invalid);
    var lenv = env_ref;
    const first_cell = self.res.cells.items.len;
    var bsyms: std.ArrayList(SymId) = .empty;
    defer bsyms.deinit(self.gpa);
    var bdefs: std.ArrayList(DefId) = .empty;
    defer bdefs.deinit(self.gpa);
    var opdefs: std.ArrayList(DefId) = .empty;
    defer opdefs.deinit(self.gpa);
    var ninsts: std.ArrayList(ast.InstId) = .empty;
    defer ninsts.deinit(self.gpa);
    for (defs) |did| {
        const d = self.env.store.defs.items[did];
        if (d.inst_id != invalid) {
            lenv = try self.res.bind(lenv, .inst_def, d.name, d.inst_id, 0);
            try ninsts.append(self.gpa, d.inst_id);
        } else if (d.params.len == 0) {
            const sym = try self.ir.add_sym(self.gpa, .{
                .name = d.name,
                .kind = .let_val,
                .is_rec = d.is_recursive,
                .def_in_nxt = phase == .nxt,
            });
            lenv = try self.res.bind(lenv, .sym_val, d.name, sym, 0);
            try bsyms.append(self.gpa, sym);
            try bdefs.append(self.gpa, did);
        } else {
            lenv = try self.res.bind(lenv, .op_def, d.name, did, 0);
            try opdefs.append(self.gpa, did);
        }
    }
    for (insts) |ii| {
        const alias = self.env.store.insts.items[ii].alias;
        if (alias == invalid) {
            lenv = try self.res.bind(lenv, .inst_open, invalid, ii, 0);
        } else if (!let_def_inst(self, defs, ii)) {
            lenv = try self.res.bind(lenv, .inst_def, alias, ii, 0);
            try ninsts.append(self.gpa, ii);
        }
    }
    for (self.res.cells.items[first_cell..]) |*cell| {
        if (cell.kind == .inst_def or cell.kind == .op_def or cell.kind == .inst_open) {
            cell.b = lenv;
        }
    }
    try topo_order_let_vals(self, &bsyms, &bdefs, opdefs.items, ninsts.items);
    for (bsyms.items) |sym| try self.push_w(.{ .finish_let = .{ .sym = sym, .loc = loc } });
    try self.push_lowers(&.{body}, lenv, phase);
    var k = bdefs.items.len;
    while (k > 0) {
        k -= 1;
        try self.push_lowers(&.{self.env.store.defs.items[bdefs.items[k]].body}, lenv, phase);
    }
}

fn bind_one(
    self: anytype,
    b: ast.Bound,
    parent_env: u32,
) DesugarError!struct { sym: SymId, env: u32, ts: u32, tc: u32 } {
    const names = self.strs_of(b.names);
    assert(names.len >= 1);
    assert(parent_env != invalid);
    if (!b.is_tuple) {
        const sym = try self.ir.add_sym(self.gpa, .{ .name = names[0], .kind = .binder });
        const env = try self.res.bind(parent_env, .sym_val, names[0], sym, 0);
        return .{ .sym = sym, .env = env, .ts = 0, .tc = 0 };
    }
    const tsym = try self.ir.add_sym(self.gpa, .{ .name = names[0], .kind = .binder });
    const start: u32 = @intCast(self.tmp_syms.items.len);
    var lenv = parent_env;
    for (names) |nm| {
        const psym = try self.ir.add_sym(self.gpa, .{ .name = nm, .kind = .binder });
        try self.tmp_syms.append(self.gpa, psym);
        lenv = try self.res.bind(lenv, .sym_val, nm, psym, 0);
    }
    return .{ .sym = tsym, .env = lenv, .ts = start, .tc = @intCast(names.len) };
}

fn flatten_bounds(
    self: anytype,
    bounds_r: ast.RangeSlice,
    env0: u32,
    out: *std.ArrayList(BoundItem),
) DesugarError!u32 {
    const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
    assert(bs.len >= 1);
    var cur = env0;
    for (bs) |b| {
        if (b.set_node == invalid) return error.Unsupported;
        const names = self.strs_of(b.names);
        if (!b.is_tuple and names.len > 1) {
            for (names) |nm| {
                const sym = try self.ir.add_sym(self.gpa, .{ .name = nm, .kind = .binder });
                try out.append(self.gpa, .{
                    .sym = sym,
                    .set_node = b.set_node,
                    .ts = 0,
                    .tc = 0,
                });
                cur = try self.res.bind(cur, .sym_val, nm, sym, 0);
            }
        } else {
            const bi = try bind_one(self, b, cur);
            try out.append(self.gpa, .{
                .sym = bi.sym,
                .set_node = b.set_node,
                .ts = bi.ts,
                .tc = bi.tc,
            });
            cur = bi.env;
        }
    }
    return cur;
}

pub fn lower_one_b(
    self: anytype,
    tag: core_ir.ExprTag,
    b: ast.Bound,
    body: NodeId,
    req: LowerReq,
    loc: SrcLoc,
) DesugarError!void {
    if (b.set_node == invalid) return error.Unsupported;
    const bi = try bind_one(self, b, req.env);
    try self.push_w(.{ .finish_binder = .{ .tag = tag, .sym = bi.sym, .loc = loc } });
    if (bi.tc > 0) {
        try self.push_w(.{ .finish_tuple_binds = .{
            .tsym = bi.sym,
            .ss = bi.ts,
            .count = bi.tc,
            .loc = loc,
        } });
    }
    try self.push_lowers(&.{body}, bi.env, req.phase);
    try self.push_lowers(&.{b.set_node}, req.env, req.phase);
}

pub fn lower_bounds(
    self: anytype,
    tag: core_ir.ExprTag,
    bounds_r: ast.RangeSlice,
    body: NodeId,
    union_wrap: bool,
    req: LowerReq,
    loc: SrcLoc,
) DesugarError!void {
    assert(req.env != invalid);
    assert(self.env.frozen);
    var flat: std.ArrayList(BoundItem) = .empty;
    defer flat.deinit(self.gpa);
    const cur_env = try flatten_bounds(self, bounds_r, req.env, &flat);
    for (flat.items, 0..) |it, idx| {
        if (union_wrap and idx + 1 < flat.items.len) {
            try self.push_w(.{ .finish_op = .{
                .kind = .big_union,
                .count = 1,
                .loc = loc,
            } });
        }
        try self.push_w(.{ .finish_binder = .{ .tag = tag, .sym = it.sym, .loc = loc } });
    }
    for (flat.items) |it| {
        if (it.tc > 0) {
            try self.push_w(.{ .finish_tuple_binds = .{
                .tsym = it.sym,
                .ss = it.ts,
                .count = it.tc,
                .loc = loc,
            } });
        }
    }
    try self.push_lowers(&.{body}, cur_env, req.phase);
    var m = flat.items.len;
    while (m > 0) {
        m -= 1;
        try self.push_lowers(&.{flat.items[m].set_node}, req.env, req.phase);
    }
}

pub fn lower_fcn_def(
    self: anytype,
    bounds_r: ast.RangeSlice,
    body: NodeId,
    rec_name: StrId,
    req: LowerReq,
    loc: SrcLoc,
) DesugarError!void {
    const bs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, bounds_r);
    assert(bs.len >= 1);
    var cur_env = req.env;
    var rec_sym: SymId = invalid;
    if (rec_name != invalid) {
        rec_sym = try self.ir.add_sym(self.gpa, .{
            .name = rec_name,
            .kind = .rec_fcn,
            .is_rec = true,
            .def_in_nxt = req.phase == .nxt,
        });
        cur_env = try self.res.bind(cur_env, .sym_val, rec_name, rec_sym, 0);
    }
    if (bs.len == 1 and !bs[0].is_tuple and bs[0].names.len == 1) {
        const nm = self.strs_of(bs[0].names)[0];
        const sym = try self.ir.add_sym(self.gpa, .{ .name = nm, .kind = .binder });
        cur_env = try self.res.bind(cur_env, .sym_val, nm, sym, 0);
        try self.push_w(.{ .finish_fcn_def = .{ .sym = sym, .rec_sym = rec_sym, .loc = loc } });
        try self.push_lowers(&.{body}, cur_env, req.phase);
        try self.push_lowers(&.{bs[0].set_node}, req.env, req.phase);
        return;
    }
    var flat: std.ArrayList(BoundItem) = .empty;
    defer flat.deinit(self.gpa);
    cur_env = try flatten_bounds(self, bounds_r, cur_env, &flat);
    if (flat.items.len == 1) {
        const it = flat.items[0];
        try self.push_w(.{ .finish_fcn_def = .{ .sym = it.sym, .rec_sym = rec_sym, .loc = loc } });
        try self.push_w(.{ .finish_tuple_binds = .{
            .tsym = it.sym,
            .ss = it.ts,
            .count = it.tc,
            .loc = loc,
        } });
        try self.push_lowers(&.{body}, cur_env, req.phase);
        try self.push_lowers(&.{it.set_node}, req.env, req.phase);
        return;
    }
    try lower_fcn_multi(self, flat.items, body, bs[0], rec_sym, cur_env, req, loc);
}

fn lower_fcn_multi(
    self: anytype,
    items: []const BoundItem,
    body: NodeId,
    first_b: ast.Bound,
    rec_sym: SymId,
    cur_env: u32,
    req: LowerReq,
    loc: SrcLoc,
) DesugarError!void {
    var dom_nodes: std.ArrayList(NodeId) = .empty;
    defer dom_nodes.deinit(self.gpa);
    const outer_ss: u32 = @intCast(self.tmp_syms.items.len);
    const arg_sym = try self.ir.add_sym(self.gpa, .{
        .name = self.strs_of(first_b.names)[0],
        .kind = .binder,
    });
    for (items) |it| {
        try dom_nodes.append(self.gpa, it.set_node);
        try self.tmp_syms.append(self.gpa, it.sym);
    }
    try self.push_w(.{ .finish_fcn_def = .{ .sym = arg_sym, .rec_sym = rec_sym, .loc = loc } });
    try self.push_w(.{ .finish_tuple_binds = .{
        .tsym = arg_sym,
        .ss = outer_ss,
        .count = @intCast(items.len),
        .loc = loc,
    } });
    for (items) |it| {
        if (it.tc > 0) {
            try self.push_w(.{ .finish_tuple_binds = .{
                .tsym = it.sym,
                .ss = it.ts,
                .count = it.tc,
                .loc = loc,
            } });
        }
    }
    try self.push_lowers(&.{body}, cur_env, req.phase);
    try self.push_w(.{ .finish_op = .{
        .kind = .cross,
        .count = @intCast(dom_nodes.items.len),
        .loc = loc,
    } });
    try self.push_lowers(dom_nodes.items, req.env, req.phase);
}

fn record_field_names(
    self: anytype,
    fs: []const ast.FieldNode,
) DesugarError!u32 {
    const start: u32 = @intCast(self.tmp_names.items.len);
    for (fs) |fd| try self.tmp_names.append(self.gpa, fd.name);
    return start;
}

pub fn lower_record(
    self: anytype,
    r: ast.RangeSlice,
    is_set: bool,
    req: LowerReq,
    loc: SrcLoc,
) DesugarError!void {
    assert(req.env != invalid);
    assert(self.env.frozen);
    const fs = AstStore.get_slice(ast.FieldNode, &self.env.store.field_nodes, r);
    const start = try record_field_names(self, fs);
    try self.push_w(.{ .finish_record = .{
        .ns = start,
        .count = @intCast(fs.len),
        .is_set = is_set,
        .loc = loc,
    } });
    var k = fs.len;
    while (k > 0) {
        k -= 1;
        try self.push_lowers(&.{fs[k].node}, req.env, req.phase);
    }
}

pub fn lower_except(
    self: anytype,
    base: NodeId,
    ups_r: ast.RangeSlice,
    req: LowerReq,
    loc: SrcLoc,
) DesugarError!void {
    const ups = AstStore.get_slice(ast.ExceptUpdate, &self.env.store.except_updates, ups_r);
    assert(base != invalid);
    var ui = ups.len;
    while (ui > 0) {
        ui -= 1;
        const u = ups[ui];
        const path = AstStore.get_slice(
            ast.ExceptPathElem,
            &self.env.store.except_paths,
            u.path,
        );
        assert(path.len >= 1);
        var syms: std.ArrayList(SymId) = .empty;
        defer syms.deinit(self.gpa);
        var val_env = req.env;
        for (path) |pe| {
            const vs = try self.ir.add_sym(
                self.gpa,
                .{ .name = pe.field_name, .kind = .at_val, .def_in_nxt = req.phase == .nxt },
            );
            try syms.append(self.gpa, vs);
            val_env = try self.res.bind(req.env, .at_val, invalid, vs, 0);
        }
        for (path, 0..) |pe, j| {
            try self.push_w(.{ .finish_except = .{
                .is_field = pe.is_field,
                .field = pe.field_name,
                .val_sym = syms.items[j],
                .base_sym = if (j == 0) invalid else syms.items[j - 1],
                .loc = loc,
            } });
        }
        try self.push_lowers(&.{u.value}, val_env, req.phase);
        var j = path.len;
        while (j > 0) {
            j -= 1;
            if (!path[j].is_field) {
                try self.push_lowers(&.{path[j].key_node}, req.env, req.phase);
            }
        }
    }
    try self.push_lowers(&.{base}, req.env, req.phase);
}

pub fn lower_lambda(
    self: anytype,
    params_r: ast.RangeSlice,
    body: NodeId,
    req: LowerReq,
    loc: SrcLoc,
) DesugarError!void {
    assert(req.env != invalid);
    assert(self.env.frozen);
    const prms = AstStore.get_slice(ast.Param, &self.env.store.params, params_r);
    const start: u32 = @intCast(self.tmp_syms.items.len);
    var lenv = req.env;
    for (prms) |p| {
        const sym = try self.ir.add_sym(self.gpa, .{
            .name = p.name,
            .kind = .param_val,
            .arity = p.arity,
        });
        try self.tmp_syms.append(self.gpa, sym);
        lenv = try self.res.bind(lenv, .sym_val, p.name, sym, p.arity);
    }
    try self.push_w(.{ .finish_lambda = .{
        .ss = start,
        .count = @intCast(prms.len),
        .loc = loc,
    } });
    try self.push_lowers(&.{body}, lenv, req.phase);
}

pub fn lower_tquant(
    self: anytype,
    is_forall: bool,
    names_r: ast.RangeSlice,
    body: NodeId,
    req: LowerReq,
    loc: SrcLoc,
) DesugarError!void {
    assert(req.env != invalid);
    assert(self.env.frozen);
    const names = self.strs_of(names_r);
    var lenv = req.env;
    var k = names.len;
    while (k > 0) {
        k -= 1;
        const sym = try self.ir.add_sym(self.gpa, .{ .name = names[k], .kind = .temporal_var });
        lenv = try self.res.bind(lenv, .sym_val, names[k], sym, 0);
        try self.push_w(.{ .finish_tquant = .{
            .sym = sym,
            .is_forall = is_forall,
            .loc = loc,
        } });
    }
    try self.push_lowers(&.{body}, lenv, req.phase);
}

pub fn map_op(k: ast.OpKind) ?core_ir.CoreOp {
    const info = @typeInfo(ast.OpKind).@"enum";
    inline for (info.field_names, info.field_values) |name, val| {
        const ok: ast.OpKind = @fromBackingInt(val);
        if (comptime @hasField(core_ir.CoreOp, name)) {
            if (k == ok) return @field(core_ir.CoreOp, name);
        }
    }
    return switch (k) {
        .and_op => .and_,
        .or_op => .or_,
        else => null,
    };
}

pub const ExtraExpr = struct {
    node: NodeId,
    env: u32,
    kind: core_ir.PinsKind = .invariant,
    name: StrId = invalid,
};

pub fn collect_extra(d: anytype, extra: []const ExtraExpr) DesugarError!void {
    assert(d.env.frozen);
    assert(d.groups.items.len == 0);
    for (extra) |ex| {
        assert(ex.node != invalid);
        assert(ex.env != invalid);
        try d.add_group(ex.kind, ex.name, ex.node, ex.env);
    }
}

fn emit_ho_sym_body(
    self: anytype,
    r: res_mod.Res,
    qualified: bool,
    refs: []const core_ir.ExprId,
    arity: u8,
    env_ref: u32,
    phase: Phase,
    loc: SrcLoc,
) DesugarError!core_ir.ExprId {
    var def_id = r.sym.id;
    var osc = r.scope;
    if (r.scope != invalid) {
        if (self.res.res_override_in(r, self.res.scope_of(env_ref), qualified)) |ov| {
            if (ov.builtin != invalid) {
                const ids = try self.ir.add_ids(self.gpa, refs[0..arity]);
                return self.ir.emit(self.gpa, .builtin_call, ov.builtin, ids.start, ids.len, loc);
            }
            if (ov.def == invalid) return error.Unsupported;
            def_id = ov.def;
            osc = if (ov.scope != invalid) ov.scope else self.env.root_scope;
        } else if (r.sym.kind != .def) return error.Unsupported;
    } else return error.Unsupported;
    if (self.env.store.defs.items[def_id].params.len != arity) return error.Unsupported;
    if ((osc & res_mod.local_bit) != 0 and self.scope_captures_local(osc)) {
        return error.Unsupported;
    }
    const sym = try self.ensure_def(def_id, osc, self.res.scope_view(osc).root, phase);
    const ids = try self.ir.add_ids(self.gpa, refs[0..arity]);
    return self.ir.emit(self.gpa, .op_call, sym, ids.start, ids.len, loc);
}

fn emit_ho_lambda_wrap(
    self: anytype,
    arg_node: NodeId,
    arity: u8,
    env_ref: u32,
    phase: Phase,
    loc: SrcLoc,
) DesugarError!core_ir.ExprId {
    assert(arg_node != invalid);
    assert(arity >= 1);
    assert(arity <= 4);
    const e = self.env.store.node(arg_node);
    if (e != .ident) return error.Unsupported;
    const id = e.ident;
    const orig = ana.frozen_origin(arg_node, env_ref, phase);
    const r = try self.res.resolve_ref(id.name, id.module_alias, env_ref, &.{});
    var ps: [4]SymId = undefined;
    var refs: [4]core_ir.ExprId = undefined;
    for (0..arity) |j| {
        ps[j] = try self.ir.add_sym(self.gpa, .{ .name = invalid, .kind = .param_val });
        refs[j] = try self.ir.emit(self.gpa, .local_ref, ps[j], 0, 0, loc);
        try ana.record_origin(self, refs[j], orig);
    }
    const q = id.module_alias != invalid;
    const body = switch (r.kind) {
        .builtin => blk: {
            const ids = try self.ir.add_ids(self.gpa, refs[0..arity]);
            const bi = r.builtin;
            break :blk try self.ir.emit(self.gpa, .builtin_call, bi, ids.start, ids.len, loc);
        },
        .sym => try emit_ho_sym_body(self, r, q, &refs, arity, env_ref, phase, loc),
        .sym_val => blk: {
            if (r.arity != arity) return error.Unsupported;
            const ids = try self.ir.add_ids(self.gpa, refs[0..arity]);
            break :blk try self.ir.emit(self.gpa, .op_call, r.sym_id, ids.start, ids.len, loc);
        },
        .missing => blk: {
            if (id.module_alias != invalid or arity != 2) return error.Unresolved;
            const ck = core_ir.CoreIr.op_from_text(self.env.strings.get(id.name)) orelse
                return error.Unresolved;
            break :blk try self.ir.emit_op(self.gpa, ck, refs[0..2], loc);
        },
        else => return error.Unsupported,
    };
    try ana.record_origin(self, body, orig);
    const pr = try self.ir.add_syms(self.gpa, ps[0..arity]);
    const lam = try self.ir.emit(self.gpa, .lambda, pr.start, pr.len, body, loc);
    try ana.record_origin(self, lam, orig);
    return lam;
}

pub fn lower_builtin_call(
    self: anytype,
    bi: u32,
    args: []const NodeId,
    env_ref: u32,
    phase: Phase,
    loc: SrcLoc,
) DesugarError!void {
    const stdlib = @import("stdlib.zig");
    assert(bi < stdlib.table.len);
    assert(env_ref != invalid);
    const info = stdlib.table[bi].info;
    try self.push_w(.{ .finish_builtin = .{ .bi = bi, .count = @intCast(args.len), .loc = loc } });
    if (info.kind != .higher_order or info.ops == 0) {
        return self.push_lowers(args, env_ref, phase);
    }
    var k = args.len;
    while (k > 0) {
        k -= 1;
        const is_op = k < 8 and (info.ops & (@as(u8, 1) << @intCast(k))) != 0;
        if (is_op and self.env.store.node(args[k]) != .lambda) {
            const ar: u8 = switch (info.id) {
                .select_seq, .select_in_seq, .select_last_in_seq => 1,
                .map_then_fold_set => if (k == 0) 2 else 1,
                else => 2,
            };
            const lam = try emit_ho_lambda_wrap(self, args[k], ar, env_ref, phase, loc);
            try self.push_w(.{ .push_expr = lam });
        } else {
            try self.push_lowers(&.{args[k]}, env_ref, phase);
        }
    }
}

pub fn push_call_args_ho(
    self: anytype,
    params: []const ast.Param,
    args: []const NodeId,
    env_ref: u32,
    phase: Phase,
    loc: SrcLoc,
) DesugarError!void {
    assert(env_ref != invalid);
    if (params.len != args.len) return self.push_lowers(args, env_ref, phase);
    var k = args.len;
    while (k > 0) {
        k -= 1;
        if (params[k].arity > 0 and self.env.store.node(args[k]) != .lambda) {
            const lam = try emit_ho_lambda_wrap(
                self,
                args[k],
                params[k].arity,
                env_ref,
                phase,
                loc,
            );
            try self.push_w(.{ .push_expr = lam });
        } else {
            try self.push_lowers(&.{args[k]}, env_ref, phase);
        }
    }
}
