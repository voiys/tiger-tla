//! Bottom-up PINS, `may_error`, `level`, `closed`, `impure`, and literal `DomId` analysis
//! over immutable CoreIR. Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const dom_mod = @import("core_opt_dom.zig");

const ExprId = core_ir.ExprId;
const CoreModel = core_ir.CoreModel;
const invalid = core_ir.invalid_id;

pub fn analyze_model(gpa: std.mem.Allocator, model: *CoreModel) !void {
    return dom_mod.analyze_and_pins(gpa, model, null);
}

pub const AstOrigin = struct {
    node: u32 = invalid,
    env: u32 = invalid,
};

pub fn push_work_origin(d: anytype, origin: AstOrigin) !void {
    if (d.opts.origins == null) return;
    assert(d.work_origins.items.len + 1 == d.work.items.len);
    try d.work_origins.append(d.gpa, origin);
}

pub fn pop_work_origin(d: anytype) AstOrigin {
    if (d.opts.origins == null) return .{};
    assert(d.work_origins.items.len == d.work.items.len + 1);
    return d.work_origins.pop().?;
}

pub fn record_origin(d: anytype, id: ExprId, origin: AstOrigin) !void {
    const out = d.opts.origins orelse return;
    assert(id < d.ir.tags.items.len);
    assert(out.items.len <= d.ir.tags.items.len);
    while (out.items.len <= id) try out.append(d.gpa, .{});
    out.items[id] = origin;
}

pub fn pad_origins(d: anytype) !void {
    const out = d.opts.origins orelse return;
    const total = d.ir.tags.items.len;
    assert(out.items.len <= total);
    while (out.items.len < total) try out.append(d.gpa, .{});
}

pub fn frozen_origin(res: anytype, node: u32, env_ref: u32, phase: core_ir.Phase) AstOrigin {
    const local_bit: u32 = 1 << 31;
    assert(node != invalid);
    if (phase == .nxt or env_ref == invalid) return .{ .node = node, .env = invalid };
    var cur = env_ref;
    var hops: u32 = 0;
    while ((cur & local_bit) != 0 and hops < 128) : (hops += 1) {
        const cv = res.cell_view(cur);
        if (cv.kind != .sym_val and cv.kind != .thunk and cv.kind != .at_val) {
            return .{ .node = node, .env = invalid };
        }
        if (cv.next == invalid) return .{ .node = node, .env = invalid };
        cur = cv.next;
    }
    const base_env = if ((cur & local_bit) != 0) invalid else cur;
    return .{ .node = node, .env = base_env };
}

pub fn emit_int_push(d: anytype, v: i64, loc: core_ir.SrcLoc) !void {
    assert(d.ir.tags.items.len == d.ir.locs.items.len);
    const id = try d.ir.emit_int(d.gpa, v, loc);
    try record_origin(d, id, d.cur_origin);
    try d.out.append(d.gpa, id);
    assert(d.out.items.len > 0);
}

pub fn loc_of(env: anytype, n: u32) core_ir.SrcLoc {
    assert(n < env.store.locs.items.len);
    assert(env.store.nodes.items.len == env.store.locs.items.len);
    const l = env.store.loc_of(n);
    return .{
        .line_start = l.line_start,
        .col_start = l.col_start,
        .line_end = l.line_end,
        .col_end = l.col_end,
        .module_name = l.module_name,
    };
}

fn emit_o(
    d: anytype,
    tag: core_ir.ExprTag,
    a: u32,
    b: u32,
    c: u32,
    loc: core_ir.SrcLoc,
) !ExprId {
    const id = try d.ir.emit(d.gpa, tag, a, b, c, loc);
    try record_origin(d, id, d.cur_origin);
    return id;
}

pub const LowerReq = struct {
    node: u32,
    env: u32,
    phase: core_ir.Phase,
};

pub const Work = union(enum) {
    lower: LowerReq,
    push_expr: ExprId,
    finish_op: struct { kind: core_ir.CoreOp, count: u32, loc: core_ir.SrcLoc },
    finish_builtin: struct { bi: u32, count: u32, loc: core_ir.SrcLoc },
    finish_op_call: struct { sym: core_ir.SymId, count: u32, loc: core_ir.SrcLoc },
    finish_apply_expr: struct { count: u32, loc: core_ir.SrcLoc },
    finish_fcn_apply: struct { count: u32, loc: core_ir.SrcLoc },
    finish_field: struct { field: core_ir.StrId, loc: core_ir.SrcLoc },
    finish_if: core_ir.SrcLoc,
    finish_let: struct { sym: core_ir.SymId, loc: core_ir.SrcLoc },
    finish_binder: struct { tag: core_ir.ExprTag, sym: core_ir.SymId, loc: core_ir.SrcLoc },
    finish_fcn_def: struct { sym: core_ir.SymId, rec_sym: core_ir.SymId, loc: core_ir.SrcLoc },
    finish_record: struct { ns: u32, count: u32, is_set: bool, loc: core_ir.SrcLoc },
    finish_except: struct {
        is_field: bool,
        field: core_ir.StrId,
        val_sym: core_ir.SymId,
        base_sym: core_ir.SymId,
        loc: core_ir.SrcLoc,
    },
    finish_lambda: struct { ss: u32, count: u32, loc: core_ir.SrcLoc },
    finish_tquant: struct { sym: core_ir.SymId, is_forall: bool, loc: core_ir.SrcLoc },
    finish_tuple_binds: struct { tsym: core_ir.SymId, ss: u32, count: u32, loc: core_ir.SrcLoc },
    finish_eq_swap: core_ir.SrcLoc,
    finish_non_assign_var,
    finish_ov_table: struct { table_start: u32, table_len: u32, count: u32, loc: core_ir.SrcLoc },
};

pub fn dispatch_finish(d: anytype, w: Work) !void {
    assert(d.ir.tags.items.len == d.ir.locs.items.len);
    switch (w) {
        .lower => unreachable,
        .push_expr => |id| try d.out.append(d.gpa, id),
        .finish_op => |fo| {
            const e = try d.ir.emit_op(d.gpa, fo.kind, d.pop_out(fo.count), fo.loc);
            try record_origin(d, e, d.cur_origin);
            try d.out.append(d.gpa, e);
        },
        .finish_builtin => |fb| {
            const r = try d.ir.add_ids(d.gpa, d.pop_out(fb.count));
            try d.emit_push(.builtin_call, fb.bi, r.start, r.len, fb.loc);
        },
        .finish_op_call => |fc| {
            const r = try d.ir.add_ids(d.gpa, d.pop_out(fc.count));
            try d.emit_push(.op_call, fc.sym, r.start, r.len, fc.loc);
        },
        .finish_apply_expr => |fa| {
            const all = d.pop_out(fa.count + 1);
            const r = try d.ir.add_ids(d.gpa, all[1..]);
            try d.emit_push(.apply_expr, all[0], r.start, r.len, fa.loc);
        },
        .finish_fcn_apply => |fa| {
            const all = d.pop_out(fa.count + 1);
            const r = try d.ir.add_ids(d.gpa, all[1..]);
            try d.emit_push(.fcn_apply, all[0], r.start, r.len, fa.loc);
        },
        .finish_field => |ff| try d.emit_push(.field_get, d.out.pop().?, ff.field, 0, ff.loc),
        .finish_if => |loc| {
            const a = d.pop_out(3);
            try d.emit_push(.if_expr, a[0], a[1], a[2], loc);
        },
        .finish_let => |fl| {
            const a = d.pop_out(2);
            try d.emit_push(.let_bind, fl.sym, a[0], a[1], fl.loc);
        },
        .finish_binder => |fb| {
            const a = d.pop_out(2);
            try d.emit_push(fb.tag, fb.sym, a[0], a[1], fb.loc);
        },
        else => try dispatch_extra(d, w),
    }
}

fn dispatch_extra(d: anytype, w: Work) !void {
    assert(d.out.items.len >= 1);
    switch (w) {
        .finish_fcn_def => |fd| {
            const a = d.pop_out(2);
            const idx: u32 = @intCast(d.ir.fcn_defs.items.len);
            try d.ir.fcn_defs.append(d.gpa, .{
                .sym = fd.sym,
                .set_expr = a[0],
                .body = a[1],
                .rec_sym = fd.rec_sym,
            });
            try d.emit_push(.fcn_def, idx, 0, 0, fd.loc);
        },
        .finish_record => |fr| {
            const vals = d.pop_out(fr.count);
            const names = d.tmp_names.items[fr.ns .. fr.ns + fr.count];
            var fs: std.ArrayList(core_ir.CoreField) = .empty;
            defer fs.deinit(d.gpa);
            for (names, vals) |nm, v| try fs.append(d.gpa, .{ .name = nm, .expr = v });
            const rng = try d.ir.add_fields(d.gpa, fs.items);
            const tag: core_ir.ExprTag = if (fr.is_set) .record_set else .record;
            try d.emit_push(tag, rng.start, rng.len, 0, fr.loc);
        },
        .finish_except => |fe| {
            const val = d.out.pop().?;
            const key = if (fe.is_field) fe.field else d.out.pop().?;
            const base = if (fe.base_sym != invalid)
                try emit_o(d, .local_ref, fe.base_sym, 0, 0, fe.loc)
            else
                d.out.pop().?;
            const idx: u32 = @intCast(d.ir.except_steps.items.len);
            try d.ir.except_steps.append(d.gpa, .{
                .base = base,
                .is_field = fe.is_field,
                .key_or_field = key,
                .val_sym = fe.val_sym,
                .val_expr = val,
            });
            try d.emit_push(.except_one, idx, 0, 0, fe.loc);
        },
        .finish_lambda => |fl| {
            const body = d.out.pop().?;
            const syms = d.tmp_syms.items[fl.ss .. fl.ss + fl.count];
            const rng = try d.ir.add_syms(d.gpa, syms);
            try d.emit_push(.lambda, rng.start, rng.len, body, fl.loc);
        },
        .finish_tquant => |ft| {
            const body = d.out.pop().?;
            const flag: u32 = @intFromBool(ft.is_forall);
            try d.emit_push(.temporal_quant, ft.sym, body, flag, ft.loc);
        },
        .finish_tuple_binds => |ft| try finish_tuple_binds(d, ft.tsym, ft.ss, ft.count, ft.loc),
        .finish_eq_swap => |loc| {
            const a = d.pop_out(2);
            const e = try d.ir.emit_op(d.gpa, .eq, &.{ a[1], a[0] }, loc);
            try record_origin(d, e, d.cur_origin);
            try d.out.append(d.gpa, e);
        },
        .finish_non_assign_var => try finish_non_assign_var(d),
        .finish_ov_table => |ft| try finish_ov_table(
            d,
            ft.table_start,
            ft.table_len,
            ft.count,
            ft.loc,
        ),
        else => unreachable,
    }
}

fn finish_non_assign_var(d: anytype) !void {
    assert(d.out.items.len >= 1);
    const top_e = d.out.items[d.out.items.len - 1];
    assert(top_e < d.ir.tags.items.len);
    if (d.ir.tags.items[top_e] == .state_var and d.ir.c.items[top_e] == 0) {
        const clone = try d.ir.emit(
            d.gpa,
            .state_var,
            d.ir.a.items[top_e],
            d.ir.b.items[top_e],
            1,
            d.ir.locs.items[top_e],
        );
        try record_origin(d, clone, d.cur_origin);
        d.out.items[d.out.items.len - 1] = clone;
    }
}

fn finish_ov_table(
    d: anytype,
    table_start: u32,
    table_len: u32,
    count: u32,
    loc: core_ir.SrcLoc,
) !void {
    assert(table_len > 0);
    assert(count > 0);
    const args = d.pop_out(count);
    var arg_syms: std.ArrayList(core_ir.SymId) = .empty;
    defer arg_syms.deinit(d.gpa);
    for (0..count) |_| {
        const s = try d.ir.add_sym(d.gpa, .{ .name = invalid, .kind = .binder });
        try arg_syms.append(d.gpa, s);
    }
    const trap_msg = d.env.strings.lookup("No matching constant operator override.") orelse 0;
    var acc = try d.ir.emit_trap(d.gpa, trap_msg, loc);
    try record_origin(d, acc, d.cur_origin);
    const ents = d.env.const_op_entries.items[table_start..][0..table_len];
    var ei: usize = ents.len;
    while (ei > 0) {
        ei -= 1;
        const ent = ents[ei];
        if (ent.arity != count) continue;
        var eqs: std.ArrayList(ExprId) = .empty;
        defer eqs.deinit(d.gpa);
        for (0..ent.arity) |j| {
            const ref = try emit_o(d, .local_ref, arg_syms.items[j], 0, 0, loc);
            const kv = d.env.const_op_vals.items[ent.args_start + j];
            const ci = try d.add_env_const(kv);
            const ke = try emit_o(d, .const_val, ci, 0, 0, loc);
            const eq = try d.ir.emit_op(d.gpa, .eq, &.{ ref, ke }, loc);
            try record_origin(d, eq, d.cur_origin);
            try eqs.append(d.gpa, eq);
        }
        const cond = if (eqs.items.len == 1)
            eqs.items[0]
        else
            try d.ir.emit_op(d.gpa, .and_, eqs.items, loc);
        try record_origin(d, cond, d.cur_origin);
        const vi = try d.add_env_const(ent.val);
        const ve = try emit_o(d, .const_val, vi, 0, 0, loc);
        acc = try emit_o(d, .if_expr, cond, ve, acc, loc);
    }
    var j: usize = count;
    while (j > 0) {
        j -= 1;
        acc = try emit_o(d, .let_bind, arg_syms.items[j], args[j], acc, loc);
    }
    try d.out.append(d.gpa, acc);
}

fn finish_tuple_binds(
    d: anytype,
    tsym: core_ir.SymId,
    ss: u32,
    count: u32,
    loc: core_ir.SrcLoc,
) !void {
    assert(d.out.items.len >= 1);
    assert(ss + count <= d.tmp_syms.items.len);
    var body = d.out.pop().?;
    var k: usize = count;
    while (k > 0) {
        k -= 1;
        const ref = try emit_o(d, .local_ref, tsym, 0, 0, loc);
        const pr = try emit_o(d, .tuple_proj, ref, @intCast(k), 0, loc);
        const sym = d.tmp_syms.items[ss + k];
        body = try emit_o(d, .let_bind, sym, pr, body, loc);
    }
    const chk_ref = try emit_o(d, .local_ref, tsym, 0, 0, loc);
    const chk_len = try d.ir.emit_int(d.gpa, @intCast(count), loc);
    try record_origin(d, chk_len, d.cur_origin);
    const chk = try d.ir.emit_op(d.gpa, .tuple_check_len, &.{ chk_ref, chk_len }, loc);
    try record_origin(d, chk, d.cur_origin);
    const trap_msg = d.env.strings.lookup("Tuple pattern arity mismatch.") orelse 0;
    const trap = try d.ir.emit_trap(d.gpa, trap_msg, loc);
    try record_origin(d, trap, d.cur_origin);
    body = try emit_o(d, .if_expr, chk, body, trap, loc);
    try d.out.append(d.gpa, body);
}

pub fn collect_groups(d: anytype, env: anytype) !void {
    assert(env.frozen);
    assert(d.groups.items.len == 0);
    for (env.init_preds.items) |p| try d.add_group(.init, p.name, p.node, p.env);
    if (d.opts.use_next_root and env.next_root != null) {
        const nr = env.next_root.?;
        try d.add_group(.action, nr.name, nr.node, nr.env);
    } else {
        for (env.actions.items) |a| try d.add_group(.action, a.name, a.node, a.env);
    }
    for (env.invariants.items) |p| try d.add_group(.invariant, p.name, p.node, p.env);
    for (env.constraints.items) |p| try d.add_group(.constraint, p.name, p.node, p.env);
    for (env.action_constraints.items) |p| {
        try d.add_group(.action_constraint, p.name, p.node, p.env);
    }
    for (env.implied_inits.items) |p| try d.add_group(.implied_init, p.name, p.node, p.env);
    for (env.implied_actions.items) |p| {
        try d.add_group(.implied_action, p.name, p.node, p.env);
    }
    for (env.live_props.items) |p| try d.add_group(.live_prop, p.name, p.node, p.env);
    for (env.fairness.items) |p| try d.add_group(.fairness, p.name, p.node, p.env);
    for (env.postconditions.items) |p| try d.add_group(.postcondition, p.name, p.node, p.env);
    for (env.possible.items) |p| try d.add_group(.possible, p.name, p.node, p.env);
    if (env.view) |p| try d.add_group(.view, p.name, p.node, p.env);
    if (env.alias) |p| try d.add_group(.alias, p.name, p.node, p.env);
    if (env.symmetry) |p| try d.add_group(.symmetry, p.name, p.node, p.env);
    if (env.rl_reward) |p| try d.add_group(.rl_reward, p.name, p.node, p.env);
    if (d.opts.include_type_ok) try collect_type_ok(d, env);
}

fn collect_type_ok(d: anytype, env: anytype) !void {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    const name = env.strings.lookup("TypeOK") orelse return;
    const r = d.res.resolve_ref(name, invalid, env.root_env(), &.{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return,
    };
    if (r.kind != .sym or r.sym.kind != .def) return;
    const def = env.store.defs.items[r.sym.id];
    if (def.params.len != 0 or def.body == invalid or def.inst_id != invalid) return;
    const root = d.res.scope_view(r.scope).root;
    _ = try d.ensure_def(r.sym.id, r.scope, root, .cur);
}
