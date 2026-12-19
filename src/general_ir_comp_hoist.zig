//! Compiler action quantifier guard hoisting and flat bound filters.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const ir_match = @import("general_ir_match.zig");
const push_expr_children_cap = ir_match.push_expr_children_cap;
const push_nodes_cap = ir_match.push_nodes_cap;
const is_plain_ident = ir_match.is_plain_ident;
const ir_types = @import("general_ir_types.zig");
const Op = ir_types.Op;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_powerset = @import("general_ir_comp_powerset.zig");
const ActionHoistItem = ir_comp_powerset.ActionHoistItem;
const ir_comp_quant = @import("general_ir_comp_quant.zig");
const ir_comp_pure = @import("general_ir_comp_pure.zig");
const FlatPrep = ir_comp_pure.FlatPrep;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;
const str_in_slice = Compiler.str_in_slice;

pub fn is_bound_arg_in_forbid(self: *const Compiler, n: NodeId, forbid: []const StrId) bool {
    assert(n != invalid);
    assert(forbid.len <= 32);
    return switch (self.env.node(n)) {
        .ident => |i| i.module_alias == invalid and str_in_slice(forbid, i.name),
        else => false,
    };
}

pub fn push_action_hoist_tasks(
    self: *Compiler,
    items: []const ActionHoistItem,
) error{OutOfMemory}!void {
    assert(items.len > 0);
    assert(items.len <= 4);
    assert(self.tasks.items.len > 0);
    var k: usize = items.len;
    while (k > 0) {
        k -= 1;
        const it = items[k];
        switch (it.kind) {
            .expr => {
                try self.push_task(.{ .kind = .emit_guard_check, .node = it.lhs });
                try self.push_at(.expr, it.lhs, it.env, false, it.bind_limit);
            },
            .cmp_ne, .cmp_le => {
                const op: Op = if (it.kind == .cmp_ne) .ne else .le;
                try self.push_task(.{
                    .kind = .emit_cmp_guard,
                    .node = it.lhs,
                    .slot = @backingInt(op),
                });
                try self.push_at(.expr, it.rhs, it.env, false, it.bind_limit);
                try self.push_at(.expr, it.lhs, it.env, false, it.bind_limit);
            },
        }
    }
}

pub fn try_hoist_action_quant_guards(
    self: *Compiler,
    ti: usize,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    assert(self.code.items.len == self.spans.items.len);
    const t = self.tasks.items[ti];
    if (t.lazy) return false;
    var forbid: [32]StrId = undefined;
    var nf: usize = 0;
    for (bounds) |b| {
        if (b.set_node == invalid or
            !try self.is_safe_hoist_bound_set(b.set_node, t.env)) return false;
        const nms = self.env.str_ids(b.names);
        if (nf + nms.len > forbid.len) return false;
        for (nms) |nm| {
            forbid[nf] = nm;
            nf += 1;
        }
    }
    var items: [4]ActionHoistItem = undefined;
    const ni =
        try self.collect_action_hoist_items(body, t.env, t.bind_limit, &forbid, &nf, &items);
    if (ni == 0) return false;
    self.tasks.items[ti].lazy = true;
    try self.push_action_hoist_tasks(items[0..ni]);
    return true;
}

pub fn push_not_in_enum_hoists(
    self: *Compiler,
    ca: NodeId,
    env_id: u32,
    forbid: []const StrId,
    bl: u16,
    out: *[4]ActionHoistItem,
    count: *usize,
) void {
    assert(ca != invalid);
    assert(count.* <= out.len);
    const ce = self.env.node(ca);
    if (ce != .op or ce.op.kind != .not_in_set) return;
    const na = self.env.node_ids(ce.op.args);
    if (na.len != 2 or !self.is_pure_indep_expr(na[0], env_id, forbid, bl)) return;
    const rhs_e = self.env.node(na[1]);
    if (rhs_e != .op or rhs_e.op.kind != .set_enum) return;
    for (self.env.node_ids(rhs_e.op.args)) |ek| {
        if (count.* >= out.len) break;
        if (self.is_pure_indep_expr(ek, env_id, forbid, bl)) {
            out[count.*] = .{
                .kind = .cmp_ne,
                .lhs = na[0],
                .rhs = ek,
                .env = env_id,
                .bind_limit = bl,
            };
            count.* += 1;
        }
    }
}

pub fn collect_action_hoist_items(
    self: *Compiler,
    body: NodeId,
    env_id: u32,
    bind_limit: u16,
    forbid: *[32]StrId,
    nf: *usize,
    out: *[4]ActionHoistItem,
) error{OutOfMemory}!usize {
    assert(body != invalid);
    assert(env_id < self.env.cells.items.len);
    var count: usize = 0;
    if (self.env.node(body) == .quant) {
        const iq = self.env.node(body).quant;
        if (!iq.is_forall) {
            const ibs = AstStore.get_slice(ast.Bound, &self.env.store.bounds, iq.bounds);
            if (ibs.len == 1 and ibs[0].set_node != invalid) {
                const se = self.env.node(ibs[0].set_node);
                if (se == .op and se.op.kind == .dot_dot) {
                    const da = self.env.node_ids(se.op.args);
                    if (da.len == 2 and
                        self.is_pure_indep_expr(da[0], env_id, forbid[0..nf.*], bind_limit) and
                        self.is_pure_indep_expr(da[1], env_id, forbid[0..nf.*], bind_limit))
                    {
                        out[0] = .{
                            .kind = .cmp_le,
                            .lhs = da[0],
                            .rhs = da[1],
                            .env = env_id,
                            .bind_limit = bind_limit,
                        };
                        return 1;
                    }
                }
            }
        }
    }
    const resolved = self.resolve_hoist_body(body, env_id, bind_limit, forbid, nf) orelse
        return 0;
    const re = self.env.node(resolved.node);
    if (re != .op or (re.op.kind != .conj_list and re.op.kind != .and_op)) return 0;
    for (self.env.node_ids(re.op.args)) |ca| {
        if (count >= out.len) break;
        if (try self.is_pure_indep_guard(ca, resolved.env, forbid[0..nf.*], resolved.bl)) {
            out[count] = .{
                .kind = .expr,
                .lhs = ca,
                .env = resolved.env,
                .bind_limit = resolved.bl,
            };
            count += 1;
            continue;
        }
        self.push_not_in_enum_hoists(
            ca,
            resolved.env,
            forbid[0..nf.*],
            resolved.bl,
            out,
            &count,
        );
    }
    return count;
}

pub fn is_pure_indep_expr(
    self: *Compiler,
    root: NodeId,
    env_id: u32,
    forbid: []const StrId,
    bind_limit: u16,
) bool {
    assert(root != invalid);
    assert(env_id < self.env.cells.items.len);
    if (self.expr_refs_any_name(root, env_id, forbid)) return false;
    var bnames: [16]StrId = undefined;
    const nb = if (bind_limit != 0)
        (self.collect_pure_bind_names(bind_limit, &bnames) orelse return false)
    else
        0;
    const mi = self.note_mask(MaskAnalyzer.analyze_with_bounds(
        self.env,
        root,
        env_id,
        false,
        bnames[0..nb],
    ));
    return mi.closed and mi.pure_total and mi.read_nxt == 0 and mi.write == 0;
}

pub fn is_pure_indep_guard(
    self: *Compiler,
    root: NodeId,
    env_id: u32,
    forbid: []const StrId,
    bind_limit: u16,
) error{OutOfMemory}!bool {
    assert(root != invalid);
    assert(env_id < self.env.cells.items.len);
    if (!self.is_pure_indep_expr(root, env_id, forbid, bind_limit)) return false;
    return self.expr_is_pure_guard(root, env_id, bind_limit);
}

pub fn expr_refs_any_name(
    self: *const Compiler,
    root: NodeId,
    env_id: u32,
    forbid: []const StrId,
) bool {
    assert(root != invalid);
    assert(env_id < self.env.cells.items.len);
    if (forbid.len == 0) return false;
    var stk: [128]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 192) : (steps += 1) {
        sp -= 1;
        const nid = stk[sp];
        switch (self.env.node(nid)) {
            .ident => |i| {
                if (i.module_alias == invalid and str_in_slice(forbid, i.name)) return true;
            },
            .apply => |a| {
                if (a.module_alias == invalid and str_in_slice(forbid, a.op_name)) return true;
                if (!push_nodes_cap(&stk, &sp, self.env.node_ids(a.args))) return true;
            },
            else => {
                if (!push_expr_children_cap(self.env, &stk, &sp, nid)) return true;
            },
        }
    }
    return sp > 0;
}

pub fn step_action_helper(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(ti + 1 == self.tasks.items.len);
    assert(t.node != invalid);
    _ = self.tasks.pop();
    switch (t.kind) {
        .emit_guard_check => _ = try self.emit(.{ .op = .guard_check }, t.node),
        .emit_cmp_guard => {
            _ = try self.emit(.{ .op = @fromBackingInt(@intCast(t.slot)) }, t.node);
            _ = try self.emit(.{ .op = .guard_check }, t.node);
        },
        .emit_load_cur_var => {
            _ = try self.emit(.{ .op = .load_cur_var, .a = t.slot }, t.node);
        },
        .emit_narrow_check => {
            _ = try self.emit(.{ .op = .load_local, .a = t.slot }, t.node);
            _ = try self.emit(.{ .op = .load_const, .a = @intCast(t.aux1) }, t.node);
            _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.node);
            _ = try self.emit(.{ .op = .guard_check }, t.node);
        },
        .action_second_bound => {
            assert(t.aux1 + 1 < self.flat_bounds.items.len);
            assert(t.env < self.env.cells.items.len);
            const fb1 = self.flat_bounds.items[t.aux1 + 1];
            _ = try self.emit(.{ .op = .load_local, .a = fb1.set_slot }, t.node);
            const dflag: u8 = if (fb1.is_domain) domain_loop_flag else 0;
            _ = try self.emit_fa(.choice_iter_init, fb1.arity | dflag, fb1.val_slot, t.node);
            const br1 = (try self.bind_flat_bounds(t.aux1 + 1, 1, t.bind_limit)) orelse return;
            try self.push_task(.{ .kind = .pop_binds, .aux1 = br1.base });
            try self.push_child(t, .{
                .kind = .action,
                .node = t.node,
                .primed = false,
                .bind_limit = br1.head,
            });
        },
        else => unreachable,
    }
}

const InterBoundGuard = struct {
    node: NodeId,
    env: u32,
    param: StrId,
    is_def: bool,
};

pub fn peel_2arg_def_body(
    self: *Compiler,
    node: NodeId,
    env_id: u32,
    n0: StrId,
    n1: StrId,
) ?struct { body: NodeId, env: u32, p0: StrId, p1: StrId } {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    const ap = self.env.node(node).apply;
    const args = self.env.node_ids(ap.args);
    const res = self.resolve_ref_or_flag(ap.op_name, ap.module_alias, env_id, args) orelse
        return null;
    if (res.kind != .sym or res.sym.kind != .def or res.scope == invalid) return null;
    const def = self.env.def_of(res.sym.id);
    const prms = self.env.def_params(res.sym.id);
    const eff = args[res.skip..];
    if (def.is_recursive or def.body == invalid or prms.len != 2 or eff.len != 2 or
        self.env.def_impure.items[res.sym.id] or prms[0].arity != 0 or prms[1].arity != 0 or
        !is_plain_ident(self.env, eff[0], n0) or !is_plain_ident(self.env, eff[1], n1))
    {
        return null;
    }
    return .{
        .body = def.body,
        .env = self.env.scopes.items[res.scope].root,
        .p0 = prms[0].name,
        .p1 = prms[1].name,
    };
}

pub fn find_inter_bound_guard(
    self: *Compiler,
    body: NodeId,
    env_id: u32,
    bind_limit: u16,
    n0: StrId,
    n1: StrId,
) ?InterBoundGuard {
    assert(body != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(n0 != invalid);
    assert(n1 != invalid);
    var cur = body;
    var cur_env = env_id;
    var p0 = n0;
    var p1 = n1;
    var is_def = false;
    if (self.env.node(cur) == .apply) {
        const d = self.peel_2arg_def_body(cur, cur_env, n0, n1) orelse return null;
        cur = d.body;
        cur_env = d.env;
        p0 = d.p0;
        p1 = d.p1;
        is_def = true;
    }
    const ce = self.env.node(cur);
    if (ce != .op or (ce.op.kind != .conj_list and ce.op.kind != .and_op)) return null;
    var bnames: [16]StrId = undefined;
    var nb: usize = if (!is_def and bind_limit != 0)
        (self.collect_pure_bind_names(bind_limit, &bnames) orelse return null)
    else
        0;
    if (nb >= bnames.len) return null;
    bnames[nb] = p0;
    nb += 1;
    for (self.env.node_ids(ce.op.args)) |ca| {
        if (self.match_one_bound_guard(ca, cur_env, p0, p1, bnames[0..nb], is_def)) |hit| {
            return hit;
        }
        if (self.env.node(ca) == .apply) {
            if (self.peel_conj_2arg_guard(ca, cur_env, p0, p1)) |hit| return hit;
        }
    }
    return null;
}

pub fn match_one_bound_guard(
    self: *Compiler,
    ca: NodeId,
    cur_env: u32,
    p0: StrId,
    p1: StrId,
    bnames: []const StrId,
    is_def: bool,
) ?InterBoundGuard {
    assert(ca != invalid);
    assert(cur_env < self.env.cells.items.len);
    assert(p0 != invalid);
    assert(p1 != invalid);
    if (!self.expr_refs_any_name(ca, cur_env, &.{p0}) or
        self.expr_refs_any_name(ca, cur_env, &.{p1})) return null;
    const mi = self.note_mask(
        MaskAnalyzer.analyze_with_bounds(self.env, ca, cur_env, false, bnames),
    );
    if (mi.closed and mi.pure_total and mi.read_nxt == 0 and mi.write == 0) {
        return .{ .node = ca, .env = cur_env, .param = p0, .is_def = is_def };
    }
    return null;
}

pub fn peel_conj_2arg_guard(
    self: *Compiler,
    ca: NodeId,
    cur_env: u32,
    p0: StrId,
    p1: StrId,
) ?InterBoundGuard {
    assert(ca != invalid);
    assert(cur_env < self.env.cells.items.len);
    assert(p0 != invalid);
    assert(p1 != invalid);
    const d = self.peel_2arg_def_body(ca, cur_env, p0, p1) orelse return null;
    const se = self.env.node(d.body);
    if (se != .op or (se.op.kind != .conj_list and se.op.kind != .and_op)) return null;
    for (self.env.node_ids(se.op.args)) |sa| {
        if (self.match_one_bound_guard(sa, d.env, d.p0, d.p1, &.{d.p0}, true)) |hit| return hit;
    }
    return null;
}

pub fn try_emit_inter_bound_guard(
    self: *Compiler,
    ti: usize,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (t.aux2 != 2) return false;
    const fbs = self.flat_bounds.items[t.aux1..][0..2];
    if (fbs[0].arity != 0 or fbs[1].arity != 0) return false;
    const n0 = self.env.str_ids(fbs[0].names)[fbs[0].name_idx];
    const n1 = self.env.str_ids(fbs[1].names)[fbs[1].name_idx];
    const hit = self.find_inter_bound_guard(body, t.env, t.bind_limit, n0, n1) orelse
        return false;
    const fb0 = fbs[0];
    _ = try self.emit(.{ .op = .load_local, .a = fb0.set_slot }, t.node);
    const dflag0: u8 = if (fb0.is_domain) domain_loop_flag else 0;
    _ = try self.emit_fa(.choice_iter_init, fb0.arity | dflag0, fb0.val_slot, t.node);
    const br0 = (try self.bind_flat_bounds(t.aux1, 1, t.bind_limit)) orelse return true;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_fbounds, .aux1 = t.aux1 });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = br0.base });
    try self.push_child(t, .{
        .kind = .action_second_bound,
        .node = body,
        .primed = false,
        .aux1 = t.aux1,
        .bind_limit = br0.head,
    });
    const g_bl: u16 = if (hit.is_def) blk: {
        const pbase: u32 = @intCast(self.binds.items.len);
        const ph = (try self.bind_slot(hit.param, 0, fb0.val_slot)) orelse return true;
        try self.push_task(.{ .kind = .pop_binds, .aux1 = pbase });
        break :blk ph;
    } else br0.head;
    try self.push_task(.{ .kind = .emit_guard_check, .node = hit.node });
    try self.push_at(.expr, hit.node, hit.env, false, g_bl);
    return true;
}

pub fn flatten_pred_conjs(self: *const Compiler, root: NodeId, out: *[8]NodeId) usize {
    assert(root != invalid);
    assert(self.env.frozen);
    var stk: [16]NodeId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var n: usize = 0;
    while (sp > 0) {
        sp -= 1;
        var cur = stk[sp];
        while (self.env.node(cur) == .label) cur = self.env.node(cur).label.body;
        const e = self.env.node(cur);
        if (e == .op and (e.op.kind == .and_op or e.op.kind == .conj_list)) {
            const args = self.env.node_ids(e.op.args);
            if (n + sp + args.len <= out.len and sp + args.len <= stk.len) {
                var k: usize = args.len;
                while (k > 0) {
                    k -= 1;
                    stk[sp] = args[k];
                    sp += 1;
                }
                continue;
            }
        }
        if (n >= out.len) {
            out[0] = root;
            return 1;
        }
        out[n] = cur;
        n += 1;
    }
    return n;
}

pub fn prepare_and_bind_flat_bounds(
    self: *Compiler,
    ti: usize,
    bounds: []const ast.Bound,
) error{OutOfMemory}!?FlatPrep {
    assert(ti < self.tasks.items.len);
    assert(bounds.len > 0);
    const prep = (try self.prepare_flat_bounds(bounds)) orelse return null;
    const tk = &self.tasks.items[ti];
    tk.slot = prep.saved_local;
    tk.aux1 = prep.fbase;
    tk.aux2 = prep.fcount;
    tk.aux3 = prep.set_slots_base;
    return prep;
}

pub fn is_single_simple_bound(bounds: []const ast.Bound) bool {
    assert(bounds.len < invalid);
    if (bounds.len != 1) return false;
    return !bounds[0].is_tuple and bounds[0].names.len == 1 and bounds[0].set_node != invalid;
}

pub fn try_compile_action_quant_filter(
    self: *Compiler,
    ti: usize,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    if (!is_single_simple_bound(bounds)) return false;
    const t = self.tasks.items[ti];
    const src = (try self.resolve_quant_filter_src(bounds[0].set_node, t)) orelse return false;
    const mi_set = self.note_mask(
        MaskAnalyzer.analyze(self.env, src.bound.set_node, src.env, false),
    );
    if (mi_set.read_cur == 0 and mi_set.read_nxt == 0) {
        if (src.pushed_apply) self.binds.shrinkRetainingCapacity(src.apply_bbase);
        return false;
    }
    try self.push_single_qf_task(
        t,
        bounds,
        src,
        false,
        false,
        self.env.str_ids(src.bound.names)[0],
        body,
        invalid,
        invalid,
        .action_quant_filter,
        false,
    );
    return true;
}

pub fn step_action_quant_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.qf_ctxs.items.len);
    const ctx = self.qf_ctxs.items[ci];
    if (t.step == 0) {
        const val_slot = self.alloc_locals(1) orelse return;
        self.qf_ctxs.items[ci].val_slot = val_slot;
        self.tasks.items[ti].step = 1;
        try self.push_task(.{
            .kind = .expr,
            .node = ctx.sf_set,
            .env = ctx.sf_env,
            .enum_const_set = true,
            .bind_limit = ctx.sf_bind,
        });
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .choice_iter_init, .flags = 0, .a = ctx.val_slot }, t.node);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(ctx.sf_name, ctx.sf_bind, ctx.val_slot)) orelse return;
        self.qf_ctxs.items[ci].bind_base = bbase;
        self.tasks.items[ti].step = 2;
        var conjs: [8]NodeId = undefined;
        const nc = self.flatten_pred_conjs(ctx.sf_pred, &conjs);
        var k: usize = nc;
        while (k > 0) {
            k -= 1;
            try self.push_task(.{ .kind = .emit_guard_check, .node = conjs[k] });
            try self.push_at(.expr, conjs[k], ctx.sf_env, false, head);
        }
        return;
    }
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    const obase: u32 = @intCast(self.binds.items.len);
    const ohead = (try self.bind_slot(
        ctx.outer_name,
        ctx.outer_bind,
        ctx.val_slot,
    )) orelse return;
    assert(ci + 1 == self.qf_ctxs.items.len);
    _ = self.qf_ctxs.pop();
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_binds, .aux1 = obase });
    try self.push_at(.action, ctx.outer_body, ctx.outer_env, false, ohead);
}

pub fn start_action_quant(
    self: *Compiler,
    ti: usize,
    bounds: []const ast.Bound,
    body: NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (try self.try_hoist_action_quant_guards(ti, bounds, body)) return;
    if (try self.try_unroll_bitset_quant(ti, false, true, bounds, body)) return;
    if (try self.try_unroll_const_dep_quant(ti, false, true, bounds, body)) return;
    if (try self.try_compile_action_quant_filter(ti, bounds, body)) return;
    if (try ir_comp_quant.try_compile_action_powerset_one_point(self, ti, bounds, body)) return;
    const prep = (try self.prepare_and_bind_flat_bounds(ti, bounds)) orelse return;
    const single_var = bounds.len == 1 and prep.fcount == 1 and
        !bounds[0].is_tuple and bounds[0].names.len == 1;
    const ps_base: ?NodeId = if (single_var)
        self.unwrap_powerset_base(bounds[0].set_node)
    else
        null;
    const narrow = if (single_var and ps_base == null)
        try self.try_find_narrow_bitset_var(
            bounds[0].set_node,
            self.env.str_ids(bounds[0].names)[0],
            body,
            t.env,
        )
    else
        null;
    self.tasks.items[ti].aux4 = if (ps_base != null)
        1
    else if (narrow) |nw|
        2 + @as(u32, nw.dom_cid)
    else
        0;
    self.tasks.items[ti].step = 1;
    if (ps_base) |ps| {
        try self.push_child(t, .{ .kind = .expr, .node = ps, .primed = false });
    } else if (narrow) |nw| {
        try self.push_task(.{
            .kind = .emit_load_cur_var,
            .node = bounds[0].set_node,
            .slot = nw.vi,
        });
    } else {
        try self.push_bound_set_expr(bounds[0].set_node, t);
    }
}
