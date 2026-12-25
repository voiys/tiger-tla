//! CoreIR action quantifier guard hoisting and existential action compilation.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;

pub fn flatten_pred_conjs(
    self: *const Compiler,
    root: ExprId,
    out: *[32]ExprId,
) ?usize {
    const ci = self.ir();
    assert(root < ci.tags.len);
    var stk: [64]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var n: usize = 0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 128) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        if (ci.tags[e] == .op and ci.op_of(e) == .and_) {
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (args.len == 0 or sp + args.len > stk.len) return null;
            var k = args.len;
            while (k > 0) : (sp += 1) {
                k -= 1;
                stk[sp] = args[k];
            }
            continue;
        }
        if (n >= out.len) return null;
        out[n] = e;
        n += 1;
    }
    return if (sp == 0) n else null;
}

const HoistItem = struct {
    is_ne: bool,
    lhs: ExprId,
    rhs: ExprId = core_ir.invalid_id,
};

fn is_pure_indep_guard(
    self: *const Compiler,
    c: ExprId,
    sym: SymId,
) bool {
    if (self.expr_refs_sym(c, sym)) return false;
    if (!self.is_error_free_expr(c)) return false;
    const mi = self.analyze_mask(c, true);
    return mi.write == 0 and mi.read_nxt == 0 and mi.parallel_safe and !mi.nxt_loss;
}

fn try_collect_not_in_set(
    self: *const Compiler,
    c: ExprId,
    sym: SymId,
    items: *[4]HoistItem,
    ni: *usize,
) bool {
    const ci = self.ir();
    if (ci.tags[c] != .op or ci.op_of(c) != .not_in_set) return false;
    const na = ci.ids_slice(ci.b[c], ci.c[c]);
    if (na.len != 2 or !is_pure_indep_guard(self, na[0], sym)) return false;
    if (ci.tags[na[1]] != .op or ci.op_of(na[1]) != .set_enum) return false;
    const elems = ci.ids_slice(ci.b[na[1]], ci.c[na[1]]);
    for (elems) |ek| {
        if (!is_pure_indep_guard(self, ek, sym)) return false;
    }
    for (elems) |ek| {
        if (ni.* >= items.len) break;
        items[ni.*] = .{ .is_ne = true, .lhs = na[0], .rhs = ek };
        ni.* += 1;
    }
    return true;
}

pub fn try_hoist_action_quant_guards(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .quant_ex);
    if (t.lazy) return false;
    const sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    const quant_mod = @import("general_ir_comp_quant.zig");
    if (!try quant_mod.is_safe_hoist_bound_set(self, set_expr)) return false;
    var conjs: [32]ExprId = undefined;
    const cn = self.flatten_pred_conjs(body, &conjs) orelse return false;
    var items: [4]HoistItem = undefined;
    var ni: usize = 0;
    for (conjs[0..cn]) |c| {
        if (ni >= items.len) break;
        if (ci.meta[c].dom == core_ir.DomStore.bool_id and is_pure_indep_guard(self, c, sym)) {
            items[ni] = .{ .is_ne = false, .lhs = c };
            ni += 1;
            continue;
        }
        if (try_collect_not_in_set(self, c, sym, &items, &ni)) continue;
        break;
    }
    if (ni == 0) return false;
    self.tasks.items[ti].lazy = true;
    var k = ni;
    while (k > 0) {
        k -= 1;
        const it = items[k];
        if (!it.is_ne) {
            try self.push_task(.{ .kind = .emit_guard_check, .expr = it.lhs });
            try self.push_expr_lazy(it.lhs, false, false, t.bind_limit);
        } else {
            try self.push_task(.{
                .kind = .emit_cmp_guard,
                .expr = it.lhs,
                .aux1 = @backingInt(ir_comp_ctx.Op.ne),
            });
            try self.push_expr_lazy(it.rhs, false, false, t.bind_limit);
            try self.push_expr_lazy(it.lhs, false, false, t.bind_limit);
        }
    }
    return true;
}

const ActionDom = struct {
    inner: ExprId,
    bl: u16,
    def_idx: u32 = core_ir.invalid_id,
    args_start: u32 = 0,
    args_len: u32 = 0,
};

fn resolve_action_dom(self: *const Compiler, set_expr0: ExprId, bl0: u16) ?ActionDom {
    const ci = self.ir();
    assert(set_expr0 < ci.tags.len);
    assert(bl0 <= self.binds.items.len);
    var cur = self.unwrap_pure_expr(set_expr0);
    var bl = bl0;
    var hops: u8 = 0;
    while (hops < 6 and ci.tags[cur] == .local_ref) : (hops += 1) {
        const sym = ci.a[cur];
        if (ci.syms[sym].nxt_phase_lost) return null;
        const lb = self.lookup_bind(sym, bl) orelse return null;
        if (lb.kind != .thunk or lb.cache_slot != ir_types.invalid_u16) return null;
        cur = self.unwrap_pure_expr(lb.expr);
        bl = lb.bind_base;
    }
    if (ci.tags[cur] == .op and ci.op_of(cur) == .domain and ci.c[cur] == 1) {
        return .{ .inner = ci.ids_slice(ci.b[cur], ci.c[cur])[0], .bl = bl };
    }
    if (ci.tags[cur] != .op_call) return null;
    const sym = ci.a[cur];
    const sinfo = ci.syms[sym];
    if (sinfo.nxt_phase_lost or self.lookup_bind(sym, bl) != null) return null;
    if (sinfo.def_idx == core_ir.invalid_id or sinfo.def_idx >= self.model.defs.len) return null;
    const def = self.def_of(sinfo.def_idx);
    if (def.is_recursive or def.impure or def.body == core_ir.invalid_id) return null;
    const params = self.def_params(sinfo.def_idx);
    const argc = ci.c[cur];
    if (params.len != argc or self.inline_depth >= ir_common.max_inline_depth) return null;
    const db = self.unwrap_pure_expr(def.body);
    if (ci.tags[db] != .op or ci.op_of(db) != .domain or ci.c[db] != 1) return null;
    return .{
        .inner = ci.ids_slice(ci.b[db], ci.c[db])[0],
        .bl = bl,
        .def_idx = sinfo.def_idx,
        .args_start = ci.b[cur],
        .args_len = argc,
    };
}

fn push_action_dom(self: *Compiler, dom: ActionDom) error{OutOfMemory}!void {
    const ci = self.ir();
    assert(dom.inner < ci.tags.len);
    assert(dom.bl <= self.binds.items.len);
    if (dom.def_idx == core_ir.invalid_id) {
        try self.push_expr_lazy(dom.inner, false, true, dom.bl);
        return;
    }
    const params = self.def_params(dom.def_idx);
    const args = ci.ids_slice(dom.args_start, dom.args_len);
    assert(params.len == args.len);
    const pbase: u32 = @intCast(self.binds.items.len);
    var head: u16 = 0;
    for (params, args) |psym, arg| {
        const kind: ir_comp_ctx.LexBindKind = if (ci.tags[arg] == .lambda)
            .op_lambda
        else
            .thunk;
        head = (try self.push_bind(.{
            .sym = psym,
            .kind = kind,
            .prev = head,
            .expr = arg,
            .bind_base = dom.bl,
        })) orelse return;
    }
    self.inline_depth += 1;
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = pbase });
    try self.push_expr_lazy(dom.inner, false, true, head);
}

pub fn start_action_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .quant_ex);
    assert(ti < self.tasks.items.len);
    const q_sym = ci.a[t.expr];
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    const unroll_mod = @import("general_ir_comp_unroll.zig");
    if (try unroll_mod.try_unroll_bitset_quant(self, ti, false, true, q_sym, set_expr, body)) {
        return;
    }
    if (try unroll_mod.try_unroll_const_dep_quant(self, ti, false, true, q_sym, set_expr, body)) {
        return;
    }
    if (try self.try_compile_action_quant_filter(ti)) return;
    if (try @import("general_ir_comp_quant.zig").try_compile_action_powerset_one_point(self, ti)) {
        return;
    }
    const saved = self.next_local;
    const slot = self.alloc_locals(1) orelse return;
    const bbase: u32 = @intCast(self.binds.items.len);
    const dom_opt = resolve_action_dom(self, set_expr, t.bind_limit);
    const is_dom = dom_opt != null;
    const ps_base = if (!is_dom) self.unwrap_powerset_base(set_expr) else null;
    const pf_idx: u32 = if (ps_base != null)
        (try self.find_ps_filter_in_body(q_sym, body)) orelse core_ir.invalid_id
    else
        core_ir.invalid_id;
    self.tasks.items[ti].step = 1;
    self.tasks.items[ti].slot = slot;
    self.tasks.items[ti].aux1 = saved;
    self.tasks.items[ti].aux2 = bbase;
    self.tasks.items[ti].aux3 = @intFromBool(is_dom);
    self.tasks.items[ti].aux4 = pf_idx;
    if (dom_opt) |dom| {
        try push_action_dom(self, dom);
        return;
    }
    const push_set = if (pf_idx != core_ir.invalid_id) ps_base.? else set_expr;
    try self.push_expr_lazy(push_set, false, false, t.bind_limit);
}

pub fn try_compile_action_quant_filter(self: *Compiler, ti: usize) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    if (self.in_enabled) return false;
    const set_expr = self.unwrap_pure_expr(ci.b[t.expr]);
    if (ci.tags[set_expr] != .set_filter) return false;
    const sf_set = ci.b[set_expr];
    const mi_set = self.analyze_mask(sf_set, false);
    if (mi_set.read_cur == 0 and mi_set.read_nxt == 0) return false;
    const cidx: u32 = @intCast(self.qf_ctxs.items.len);
    try self.qf_ctxs.append(self.gpa, .{
        .is_forall = false,
        .is_diff = false,
        .outer_sym = ci.a[t.expr],
        .outer_body = ci.c[t.expr],
        .outer_bind = t.bind_limit,
        .sf_sym = ci.a[set_expr],
        .sf_set = sf_set,
        .sf_pred = ci.c[set_expr],
        .sf_bind = t.bind_limit,
    });
    self.tasks.items[ti] = .{ .kind = .action_quant_filter, .expr = t.expr, .aux1 = cidx };
    return true;
}

pub fn step_action_quant_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .action_quant_filter);
    assert(cidx < self.qf_ctxs.items.len);
    const ctx = self.qf_ctxs.items[cidx];
    if (t.step == 0) {
        const val_slot = self.alloc_locals(1) orelse return;
        self.qf_ctxs.items[cidx].val_slot = val_slot;
        self.tasks.items[ti].step = 1;
        try self.push_task(.{
            .kind = .expr,
            .expr = ctx.sf_set,
            .primed = false,
            .enum_const_set = true,
            .bind_limit = ctx.sf_bind,
        });
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .choice_iter_init, .flags = 0, .a = ctx.val_slot }, t.expr);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(ctx.sf_sym, ctx.sf_bind, ctx.val_slot)) orelse return;
        self.qf_ctxs.items[cidx].bind_base = bbase;
        self.tasks.items[ti].step = 2;
        var conjs: [32]ExprId = undefined;
        const cn = self.flatten_pred_conjs(ctx.sf_pred, &conjs) orelse blk: {
            conjs[0] = ctx.sf_pred;
            break :blk 1;
        };
        var k = cn;
        while (k > 0) {
            k -= 1;
            try self.push_task(.{ .kind = .emit_guard_check, .expr = conjs[k] });
            try self.push_expr_lazy(conjs[k], false, false, head);
        }
        return;
    }
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    const obase: u32 = @intCast(self.binds.items.len);
    const ohead = (try self.bind_slot(ctx.outer_sym, ctx.outer_bind, ctx.val_slot)) orelse return;
    assert(cidx + 1 == self.qf_ctxs.items.len);
    _ = self.qf_ctxs.pop();
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_binds, .aux1 = obase });
    try self.push_at(.action, ctx.outer_body, false, ohead);
}

comptime {
    _ = SymId;
    _ = ir_comp_ctx;
}
