//! Forward `DomId` lattice propagation, bottom-up `may_error` tightening, and PINS analysis
//! over immutable `core_ir.CoreModel`.
//!
//! Zero imports of `ast.zig`, `eval.zig`, or `eval_levels.zig`. Zero recursion.

const std = @import("std");
const core_ir = @import("core_ir.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const pins = @import("core_opt_pins.zig");

const assert = std.debug.assert;
const CoreModel = core_ir.CoreModel;
const CoreIr = core_ir.CoreIr;
const ExprId = core_ir.ExprId;
const DomId = core_ir.DomId;
const DomStore = core_ir.DomStore;
const ExprFlags = core_ir.ExprFlags;
const CoreOp = core_ir.CoreOp;
const ValuePool = value.ValuePool;
const NodeMask = pins.NodeMask;
const invalid = core_ir.invalid_id;

pub fn analyze_and_pins(
    gpa: std.mem.Allocator,
    model: *CoreModel,
    pool: ?*const ValuePool,
) !void {
    assert(model.var_names.len == model.var_count);
    assert(model.ir.tags.len == model.ir.meta.len);
    const n = model.ir.tags.len;
    const masks = try gpa.alloc(NodeMask, n);
    defer gpa.free(masks);
    @memset(masks, .{});
    const def_masks = try gpa.alloc(NodeMask, model.defs.len);
    defer gpa.free(def_masks);
    @memset(def_masks, .{});
    const sym_doms = try gpa.alloc(DomId, model.ir.syms.len);
    defer gpa.free(sym_doms);
    @memset(sym_doms, DomStore.top_id);
    const effective_pool = model.ir.const_pool orelse pool;
    const max_rounds: usize = @max(@as(usize, 4), @min(model.defs.len + 2, 32));
    var r: usize = 0;
    while (r < max_rounds) : (r += 1) {
        const schg = try run_one_round(gpa, model, effective_pool, sym_doms, def_masks, masks);
        const refined = if (effective_pool != null)
            try refine_var_doms(gpa, model, model.var_doms)
        else
            false;
        const dchg = pins.update_defs(model, def_masks, masks);
        if (!schg and !refined and !dchg) break;
    }
    pins.fill_pins(model, masks);
}

fn run_one_round(
    gpa: std.mem.Allocator,
    model: *CoreModel,
    pool: ?*const ValuePool,
    sym_doms: []DomId,
    def_masks: []const NodeMask,
    masks: []NodeMask,
) !bool {
    assert(sym_doms.len == model.ir.syms.len);
    assert(masks.len == model.ir.tags.len);
    const ir = &model.ir;
    var sym_changed = false;
    for (ir.tags, 0..) |tag, i| {
        const id: ExprId = @intCast(i);
        var fl: ExprFlags = .{ .may_error = false, .closed = true };
        var mk: NodeMask = .{};
        var dom: DomId = DomStore.top_id;
        try analyze_node(
            gpa,
            ir,
            pool,
            tag,
            id,
            model.defs,
            def_masks,
            sym_doms,
            masks,
            &fl,
            &mk,
            &dom,
        );
        ir.meta[i] = .{ .dom = dom, .flags = fl };
        masks[i] = mk;
        if (update_sym_dom_from_binder(ir, tag, id, sym_doms)) sym_changed = true;
    }
    return sym_changed;
}

fn dom_equiv(doms: *const DomStore, x: DomId, y: DomId) bool {
    if (x == y) return true;
    const a = doms.nodes.items[x];
    const b = doms.nodes.items[y];
    if (a.kind != b.kind) return false;
    return switch (a.kind) {
        .bot, .top, .boolean, .int_any => true,
        .int_range => a.lo == b.lo and a.hi == b.hi,
        else => false,
    };
}

fn update_sym_dom_from_binder(
    ir: *const CoreIr,
    tag: core_ir.ExprTag,
    id: ExprId,
    sym_doms: []DomId,
) bool {
    assert(id < ir.tags.len);
    assert(sym_doms.len == ir.syms.len);
    const pair: ?struct { sym: u32, dom: DomId } = switch (tag) {
        .let_bind => .{ .sym = ir.a[id], .dom = ir.meta[ir.b[id]].dom },
        .quant_all, .quant_ex, .choose, .set_filter, .set_map => .{
            .sym = ir.a[id],
            .dom = pins.set_elem_dom(&ir.doms, ir.meta[ir.b[id]].dom),
        },
        .fcn_def => blk: {
            const fd = ir.fcn_defs[ir.a[id]];
            const ed = pins.set_elem_dom(&ir.doms, ir.meta[fd.set_expr].dom);
            break :blk .{ .sym = fd.sym, .dom = ed };
        },
        else => null,
    };
    const p = pair orelse return false;
    if (dom_equiv(&ir.doms, sym_doms[p.sym], p.dom)) return false;
    sym_doms[p.sym] = p.dom;
    return true;
}

fn refine_var_doms(gpa: std.mem.Allocator, model: *CoreModel, var_doms: []DomId) !bool {
    assert(var_doms.len == model.var_count);
    assert(model.ir.tags.len == model.ir.meta.len);
    var changed = false;
    for (model.groups) |g| {
        if (g.kind != .invariant and g.kind != .constraint) continue;
        if (try refine_from_pred(gpa, &model.ir, g.root, var_doms)) changed = true;
    }
    return changed;
}

fn refine_from_pred(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    root: ExprId,
    var_doms: []DomId,
) !bool {
    assert(root < ir.tags.len);
    assert(var_doms.len < invalid);
    var stack: std.ArrayList(ExprId) = .empty;
    defer stack.deinit(gpa);
    try stack.append(gpa, root);
    var changed = false;
    while (stack.pop()) |id| {
        if (ir.tags[id] != .op) continue;
        assert(id < ir.tags.len);
        assert(ir.tags[id] == .op);
        const op = ir.op_of(id);
        const args = ir.ids_slice(ir.b[id], ir.c[id]);
        if (op == .and_) {
            for (args) |c| try stack.append(gpa, c);
            continue;
        }
        if (args.len != 2 or ir.tags[args[0]] != .state_var or ir.b[args[0]] != 0) continue;
        const vi = ir.a[args[0]];
        if (vi >= var_doms.len) continue;
        const rhs_dom = ir.meta[args[1]].dom;
        const cand: DomId = switch (op) {
            .in_set => pins.set_elem_dom(&ir.doms, rhs_dom),
            .subseteq => blk: {
                const ed = pins.set_elem_dom(&ir.doms, rhs_dom);
                if (ed == DomStore.top_id) continue;
                break :blk try ir.doms.add(gpa, .{ .kind = .subset, .a = ed });
            },
            else => continue,
        };
        if (cand == DomStore.top_id or cand == DomStore.bot_id) continue;
        const met = try ir.doms.meet(gpa, var_doms[vi], cand);
        if (met != DomStore.bot_id and met != var_doms[vi]) {
            var_doms[vi] = met;
            changed = true;
        }
    }
    return changed;
}

fn analyze_node(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    pool: ?*const ValuePool,
    tag: core_ir.ExprTag,
    id: ExprId,
    defs: []const core_ir.CoreDef,
    def_masks: []const NodeMask,
    sym_doms: []const DomId,
    masks: []const NodeMask,
    fl: *ExprFlags,
    mk: *NodeMask,
    dom: *DomId,
) !void {
    const i: usize = id;
    assert(i < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    switch (tag) {
        .bool_lit => dom.* = DomStore.bool_id,
        .int_lit => {
            const iv = ir.int_lit_val(id);
            if (iv < value.tlc_int_min or iv > value.tlc_int_max) {
                fl.may_error = true;
            } else {
                dom.* = try pins.add_int_range(gpa, &ir.doms, iv, iv);
            }
        },
        .str_lit => {},
        .const_val => try analyze_const(gpa, ir, pool, id, dom),
        .state_var => {
            const is_nxt = ir.b[i] == 1;
            fl.level = if (is_nxt) 2 else 1;
            fl.may_error = is_nxt;
            if (is_nxt)
                mk.read_nxt = pins.var_bit(ir.a[i])
            else
                mk.read_cur = pins.var_bit(ir.a[i]);
            dom.* = DomStore.top_id;
        },
        .local_ref => {
            fl.closed = false;
            dom.* = sym_doms[ir.a[i]];
        },
        .trap => fl.may_error = true,
        .op => try analyze_op(gpa, ir, id, masks, fl, mk, dom),
        .builtin_call, .op_call => {
            analyze_call(ir, tag, id, defs, def_masks, masks, fl, mk);
            if (tag == .builtin_call) mk.copy_mask = 0;
        },
        .apply_expr => {
            fl.may_error = true;
            pins.merge_child(ir, masks, ir.a[i], fl, mk);
            for (ir.ids_slice(ir.b[i], ir.c[i])) |cid| pins.merge_child(ir, masks, cid, fl, mk);
            mk.copy_mask = 0;
        },
        .fcn_apply => {
            analyze_fcn_apply(ir, id, masks, fl, mk, dom);
            mk.copy_mask = 0;
        },
        .field_get, .tuple_proj => {
            if (tag == .field_get)
                analyze_field_get(ir, id, masks, fl, mk, dom)
            else
                analyze_tuple_proj(ir, id, masks, fl, mk, dom);
            mk.copy_mask = 0;
        },
        else => try analyze_compound(gpa, ir, tag, id, masks, fl, mk, dom),
    }
}

fn analyze_const(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    pool: ?*const ValuePool,
    id: ExprId,
    dom: *DomId,
) !void {
    const p = pool orelse return;
    const cv = ir.consts[ir.a[id]];
    if (pins.safe_bool_of(p, cv) != null) dom.* = DomStore.bool_id;
    if (pins.safe_int_of(p, cv)) |iv| {
        dom.* = try pins.add_int_range(gpa, &ir.doms, iv, iv);
    }
}

fn analyze_record(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    tag: core_ir.ExprTag,
    id: ExprId,
    masks: []const NodeMask,
    fl: *ExprFlags,
    mk: *NodeMask,
    dom: *DomId,
) !void {
    const fs = ir.fields_slice(ir.a[id], ir.b[id]);
    const start: u32 = @intCast(ir.doms.fields.items.len);
    for (fs) |f| {
        pins.merge_child(ir, masks, f.expr, fl, mk);
        if (tag == .record_set and !pins.is_set_dom(&ir.doms, ir.meta[f.expr].dom)) {
            fl.may_error = true;
        }
        const fd = if (tag == .record)
            ir.meta[f.expr].dom
        else
            pins.set_elem_dom(&ir.doms, ir.meta[f.expr].dom);
        try ir.doms.fields.append(gpa, .{ .name = f.name, .dom = fd });
    }
    const rd = try ir.doms.add(gpa, .{
        .kind = .record,
        .range = .{ .start = start, .len = @intCast(fs.len) },
    });
    mk.copy_mask = 0;
    dom.* = if (tag == .record) rd else try pins.add_unknown_set_dom(gpa, &ir.doms, rd);
}

fn analyze_compound(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    tag: core_ir.ExprTag,
    id: ExprId,
    masks: []const NodeMask,
    fl: *ExprFlags,
    mk: *NodeMask,
    dom: *DomId,
) !void {
    const i: usize = id;
    assert(i < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    switch (tag) {
        .if_expr => {
            pins.merge_child(ir, masks, ir.a[i], fl, mk);
            pins.merge_child(ir, masks, ir.b[i], fl, mk);
            pins.merge_child(ir, masks, ir.c[i], fl, mk);
            mk.copy_mask = masks[ir.b[i]].copy_mask & masks[ir.c[i]].copy_mask;
            if (ir.meta[ir.a[i]].dom != DomStore.bool_id) fl.may_error = true;
            dom.* = try ir.doms.join(gpa, ir.meta[ir.b[i]].dom, ir.meta[ir.c[i]].dom);
        },
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            if (tag != .let_bind) fl.may_error = true;
            pins.merge_child(ir, masks, ir.b[i], fl, mk);
            pins.merge_child(ir, masks, ir.c[i], fl, mk);
            mk.copy_mask = if (tag == .let_bind) masks[ir.c[i]].copy_mask else 0;
            if (tag == .quant_all or tag == .quant_ex) dom.* = DomStore.bool_id;
            if (tag == .let_bind) dom.* = ir.meta[ir.c[i]].dom;
        },
        .fcn_def => {
            const fd = ir.fcn_defs[ir.a[i]];
            pins.merge_child(ir, masks, fd.set_expr, fl, mk);
            pins.merge_child(ir, masks, fd.body, fl, mk);
            mk.copy_mask = 0;
            const sd = ir.meta[fd.set_expr].dom;
            const sd_node = ir.doms.nodes.items[sd];
            const exact_dom = sd_node.kind == .fin_set and sd_node.b == 1;
            const ed = if (exact_dom) pins.set_elem_dom(&ir.doms, sd) else invalid;
            if (!exact_dom or fd.rec_sym != invalid) fl.may_error = true;
            dom.* = try ir.doms.add(gpa, .{ .kind = .fcn, .a = ed, .b = ir.meta[fd.body].dom });
        },
        .record, .record_set => try analyze_record(gpa, ir, tag, id, masks, fl, mk, dom),
        .except_one => {
            const es = ir.except_steps[ir.a[i]];
            fl.may_error = true;
            pins.merge_child(ir, masks, es.base, fl, mk);
            if (!es.is_field) pins.merge_child(ir, masks, es.key_or_field, fl, mk);
            pins.merge_child(ir, masks, es.val_expr, fl, mk);
            mk.copy_mask = 0;
        },
        .lambda => {
            pins.merge_child(ir, masks, ir.c[i], fl, mk);
            mk.copy_mask = 0;
        },
        .temporal_quant => {
            fl.level = 3;
            pins.merge_child(ir, masks, ir.b[i], fl, mk);
            mk.copy_mask = 0;
        },
        else => unreachable,
    }
}

fn analyze_fcn_apply(
    ir: *const CoreIr,
    id: ExprId,
    masks: []const NodeMask,
    fl: *ExprFlags,
    mk: *NodeMask,
    dom: *DomId,
) void {
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .fcn_apply);
    const f_id = ir.a[id];
    const args = ir.ids_slice(ir.b[id], ir.c[id]);
    pins.merge_child(ir, masks, f_id, fl, mk);
    for (args) |cid| pins.merge_child(ir, masks, cid, fl, mk);
    const fd = ir.doms.nodes.items[ir.meta[f_id].dom];
    const ok_dom = fd.a != invalid and fd.a != DomStore.top_id and fd.a != DomStore.bot_id;
    if (args.len == 1 and fd.kind == .fcn and ok_dom and fd.b != invalid) {
        if (pins.dom_is_subtype(&ir.doms, ir.meta[args[0]].dom, fd.a)) {
            dom.* = fd.b;
            return;
        }
    }
    fl.may_error = true;
}

fn analyze_field_get(
    ir: *const CoreIr,
    id: ExprId,
    masks: []const NodeMask,
    fl: *ExprFlags,
    mk: *NodeMask,
    dom: *DomId,
) void {
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .field_get);
    pins.merge_child(ir, masks, ir.a[id], fl, mk);
    if (pins.lookup_rec_field(&ir.doms, ir.meta[ir.a[id]].dom, ir.b[id])) |fdom| {
        dom.* = fdom;
        return;
    }
    fl.may_error = true;
}

fn analyze_tuple_proj(
    ir: *const CoreIr,
    id: ExprId,
    masks: []const NodeMask,
    fl: *ExprFlags,
    mk: *NodeMask,
    dom: *DomId,
) void {
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .tuple_proj);
    pins.merge_child(ir, masks, ir.a[id], fl, mk);
    const td = ir.doms.nodes.items[ir.meta[ir.a[id]].dom];
    if (td.kind == .tuple and ir.b[id] < td.range.len) {
        dom.* = ir.doms.elems.items[td.range.start + ir.b[id]];
        return;
    }
    fl.may_error = true;
}

pub fn analyze_call(
    ir: *const CoreIr,
    tag: core_ir.ExprTag,
    id: ExprId,
    defs: []const core_ir.CoreDef,
    def_masks: []const NodeMask,
    masks: []const NodeMask,
    fl: *ExprFlags,
    mk: *NodeMask,
) void {
    assert(id < ir.tags.len);
    assert(ir.tags.len == ir.meta.len);
    const i: usize = id;
    fl.may_error = true;
    var def_copy: u64 = 0;
    if (tag == .builtin_call) {
        const bi = ir.a[i];
        if (bi < stdlib.table.len) fl.impure = pins.is_impure_builtin(stdlib.table[bi].info.id);
    } else {
        const sinfo = ir.syms[ir.a[i]];
        if (sinfo.def_idx != invalid and sinfo.def_idx < defs.len) {
            const dm = def_masks[sinfo.def_idx];
            mk.read_cur |= dm.read_cur;
            mk.read_nxt |= dm.read_nxt;
            mk.write_nxt |= dm.write_nxt;
            def_copy = dm.copy_mask;
            fl.level = @max(fl.level, defs[sinfo.def_idx].level);
            fl.impure = fl.impure or defs[sinfo.def_idx].impure;
        }
    }
    for (ir.ids_slice(ir.b[i], ir.c[i])) |cid| pins.merge_child(ir, masks, cid, fl, mk);
    mk.copy_mask = def_copy;
}

fn analyze_op(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    id: ExprId,
    masks: []const NodeMask,
    fl: *ExprFlags,
    mk: *NodeMask,
    dom: *DomId,
) !void {
    assert(id < ir.tags.len);
    assert(ir.tags[id] == .op);
    const op = ir.op_of(id);
    const args = ir.ids_slice(ir.b[id], ir.c[id]);
    for (args) |cid| pins.merge_child(ir, masks, cid, fl, mk);
    switch (op) {
        .not_op, .and_, .or_, .imp, .eqv => {
            dom.* = DomStore.bool_id;
            for (args) |cid| {
                if (ir.meta[cid].dom != DomStore.bool_id) fl.may_error = true;
            }
            if (op == .or_) {
                var cm: u64 = if (args.len > 0) masks[args[0]].copy_mask else 0;
                for (args[1..]) |cid| cm &= masks[cid].copy_mask;
                mk.copy_mask = cm;
            } else if (op != .and_) {
                mk.copy_mask = 0;
            }
        },
        .eq, .ne => {
            dom.* = DomStore.bool_id;
            mk.copy_mask = 0;
            if (args.len != 2) {
                fl.may_error = true;
            } else {
                const d0 = ir.meta[args[0]].dom;
                const d1 = ir.meta[args[1]].dom;
                const same_int = pins.dom_is_int(&ir.doms, d0) and pins.dom_is_int(&ir.doms, d1);
                const same_bool = d0 == DomStore.bool_id and d1 == DomStore.bool_id;
                if (!same_int and !same_bool) fl.may_error = true;
                if (op == .eq) mark_eq_write_copy(ir, args[0], args[1], mk);
            }
        },
        .tuple_check_len => {
            dom.* = DomStore.bool_id;
            mk.copy_mask = 0;
            fl.may_error = true;
        },
        .in_set, .not_in_set, .subseteq => {
            dom.* = DomStore.bool_id;
            mk.copy_mask = 0;
            fl.may_error = true;
            if (op != .not_in_set and args.len == 2 and ir.tags[args[0]] == .state_var and
                ir.b[args[0]] == 1 and ir.c[args[0]] == 0)
            {
                mk.write_nxt |= pins.var_bit(ir.a[args[0]]);
            }
        },
        .lt, .le, .gt, .ge => {
            dom.* = DomStore.bool_id;
            mk.copy_mask = 0;
            if (args.len != 2 or !pins.dom_is_int(&ir.doms, ir.meta[args[0]].dom) or
                !pins.dom_is_int(&ir.doms, ir.meta[args[1]].dom)) fl.may_error = true;
        },
        else => {
            mk.copy_mask = 0;
            try analyze_op_rest(gpa, ir, op, args, fl, dom);
        },
    }
}

fn analyze_op_rest(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    op: CoreOp,
    args: []const ExprId,
    fl: *ExprFlags,
    dom: *DomId,
) !void {
    assert(args.len < invalid);
    assert(ir.tags.len == ir.meta.len);
    switch (op) {
        .add, .sub, .mul, .div_floor, .mod_op => {
            fl.has_arith = true;
            if (args.len == 2) {
                const r = try pins.int_bin_dom(
                    gpa,
                    &ir.doms,
                    op,
                    ir.meta[args[0]].dom,
                    ir.meta[args[1]].dom,
                );
                dom.* = r.dom;
                if (!r.total) fl.may_error = true;
            } else fl.may_error = true;
        },
        .neg, .div_real, .pow_op => {
            fl.has_arith = true;
            fl.may_error = true;
        },
        .fcn_set => {
            fl.may_error = true;
            if (args.len == 2) {
                const ed = pins.set_elem_dom(&ir.doms, ir.meta[args[0]].dom);
                const ec = pins.set_elem_dom(&ir.doms, ir.meta[args[1]].dom);
                const fd = try ir.doms.add(gpa, .{ .kind = .fcn, .a = ed, .b = ec });
                dom.* = try pins.add_unknown_set_dom(gpa, &ir.doms, fd);
            }
        },
        .powerset => {
            fl.may_error = true;
            if (args.len == 1) {
                const ed = pins.set_elem_dom(&ir.doms, ir.meta[args[0]].dom);
                const sd = try ir.doms.add(gpa, .{ .kind = .subset, .a = ed });
                dom.* = try pins.add_unknown_set_dom(gpa, &ir.doms, sd);
            }
        },
        .dot_dot => try analyze_dot_dot(gpa, ir, args, fl, dom),
        .set_enum => try analyze_set_enum(gpa, ir, args, dom),
        .tuple => try analyze_tuple(gpa, ir, args, dom),
        .check_enum_seq => {
            dom.* = if (args.len >= 1) ir.meta[args[0]].dom else DomStore.top_id;
            fl.may_error = true;
        },
        .box_act, .angle_act => {
            dom.* = DomStore.bool_id;
            fl.level = 2;
            fl.may_error = true;
        },
        .always, .eventually, .leads_to, .wf, .sf, .guarantee => {
            fl.level = 3;
            fl.may_error = true;
        },
        .enabled => {
            fl.level = @min(fl.level, 1);
            fl.may_error = true;
        },
        else => fl.may_error = true,
    }
}

fn analyze_dot_dot(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    args: []const ExprId,
    fl: *ExprFlags,
    dom: *DomId,
) !void {
    assert(args.len < invalid);
    assert(ir.tags.len == ir.meta.len);
    if (args.len != 2 or ir.tags[args[0]] != .int_lit or ir.tags[args[1]] != .int_lit) {
        fl.may_error = true;
        return;
    }
    const lo = ir.int_lit_val(args[0]);
    const hi = ir.int_lit_val(args[1]);
    if (lo < value.tlc_int_min or lo > value.tlc_int_max or
        hi < value.tlc_int_min or hi > value.tlc_int_max)
    {
        fl.may_error = true;
        return;
    }
    if (hi < lo) {
        dom.* = try pins.add_exact_range_dom(gpa, &ir.doms, DomStore.bot_id, 0);
        return;
    }
    const span: i128 = @as(i128, hi) - @as(i128, lo) + 1;
    if (span > value.interval_enum_max) {
        fl.may_error = true;
        return;
    }
    const elem = try pins.add_int_range(gpa, &ir.doms, lo, hi);
    dom.* = try pins.add_exact_range_dom(gpa, &ir.doms, elem, @intCast(span));
}

fn mark_eq_write_copy(ir: *const CoreIr, lhs: ExprId, rhs: ExprId, mk: *NodeMask) void {
    const pairs = [_][2]ExprId{ .{ lhs, rhs }, .{ rhs, lhs } };
    for (pairs) |pair| {
        const a = pair[0];
        const b = pair[1];
        if (ir.tags[a] == .state_var and ir.b[a] == 1 and ir.c[a] == 0) {
            const bit = pins.var_bit(ir.a[a]);
            mk.write_nxt |= bit;
            if (ir.tags[b] == .state_var and ir.b[b] == 0 and ir.a[b] == ir.a[a]) {
                mk.copy_mask |= bit;
            }
        }
    }
}

fn analyze_set_enum(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    args: []const ExprId,
    dom: *DomId,
) !void {
    assert(args.len < invalid);
    assert(ir.tags.len == ir.meta.len);
    if (args.len == 0) {
        dom.* = try pins.add_exact_range_dom(gpa, &ir.doms, DomStore.bot_id, 0);
        return;
    }
    var elem = ir.meta[args[0]].dom;
    for (args[1..]) |cid| elem = try ir.doms.join(gpa, elem, ir.meta[cid].dom);
    var all_int_lits = true;
    for (args) |cid| {
        if (ir.tags[cid] != .int_lit) {
            all_int_lits = false;
            break;
        }
        const iv = ir.int_lit_val(cid);
        if (iv < value.tlc_int_min or iv > value.tlc_int_max) {
            all_int_lits = false;
            break;
        }
    }
    if (all_int_lits) {
        var ints = try gpa.alloc(i64, args.len);
        defer gpa.free(ints);
        for (args, 0..) |cid, idx| ints[idx] = ir.int_lit_val(cid);
        std.mem.sort(i64, ints, {}, std.sort.asc(i64));
        var uniq: usize = 1;
        for (ints[1..]) |v| {
            if (v != ints[uniq - 1]) {
                ints[uniq] = v;
                uniq += 1;
            }
        }
        const lo = ints[0];
        const hi = ints[uniq - 1];
        const span: i128 = @as(i128, hi) - @as(i128, lo) + 1;
        if (span == uniq) {
            const rng = try pins.add_int_range(gpa, &ir.doms, lo, hi);
            dom.* = try pins.add_exact_range_dom(gpa, &ir.doms, rng, uniq);
            return;
        }
        dom.* = try pins.add_elem_dom(gpa, &ir.doms, elem, uniq);
        return;
    }
    dom.* = try pins.add_elem_dom(gpa, &ir.doms, elem, args.len);
}

fn analyze_tuple(
    gpa: std.mem.Allocator,
    ir: *CoreIr,
    args: []const ExprId,
    dom: *DomId,
) !void {
    assert(args.len < invalid);
    assert(ir.tags.len == ir.meta.len);
    const start: u32 = @intCast(ir.doms.elems.items.len);
    for (args) |cid| try ir.doms.elems.append(gpa, ir.meta[cid].dom);
    dom.* = try ir.doms.add(gpa, .{
        .kind = .tuple,
        .range = .{ .start = start, .len = @intCast(args.len) },
    });
}
