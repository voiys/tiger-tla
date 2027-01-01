//! CoreIR set-filter membership fusion, structural record/tuple equality and simple ops.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const CoreOp = core_ir.CoreOp;
const Op = ir_types.Op;
const invalid = core_ir.invalid_id;
const max_inline_depth = ir_common.max_inline_depth;

fn is_lazy_set_expr(self: *const Compiler, expr0: ExprId, bind_limit0: u16) bool {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    var cur = expr0;
    var bl = bind_limit0;
    var hops: u8 = 0;
    while (hops < 12) : (hops += 1) {
        switch (ci.tags[cur]) {
            .op => switch (ci.op_of(cur)) {
                .powerset, .fcn_set, .big_union, .cross => return true,
                else => return false,
            },
            .record_set => return true,
            .set_filter => cur = ci.b[cur],
            .builtin_call => {
                const bi = ci.a[cur];
                return bi < stdlib.table.len and stdlib.table[bi].info.id == .seq;
            },
            .const_val => {
                const cp = ci.const_pool orelse self.pool;
                const v = ci.consts[ci.a[cur]];
                return switch (cp.tag(v)) {
                    .subset,
                    .k_subset,
                    .fcn_set,
                    .union_set,
                    .cross,
                    .rec_set,
                    .seq_set,
                    .filter_set,
                    .inf_nat,
                    .inf_int,
                    .inf_real,
                    .inf_string,
                    .any_set,
                    => true,
                    else => false,
                };
            },
            .local_ref => {
                const sym = ci.a[cur];
                if (ci.syms[sym].nxt_phase_lost) return false;
                const lb = self.lookup_bind(sym, bl) orelse return false;
                if (lb.kind != .thunk) return false;
                cur = lb.expr;
                bl = lb.bind_base;
            },
            .op_call => {
                const sinfo = ci.syms[ci.a[cur]];
                if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return false;
                const def = self.def_of(sinfo.def_idx);
                if (def.is_recursive) return false;
                cur = def.body;
                bl = 0;
            },
            else => return false,
        }
    }
    return false;
}

fn is_safe_in_filter(self: *const Compiler, sf: ExprId, sf_bind: u16) bool {
    const ci = self.ir();
    assert(ci.tags[sf] == .set_filter);
    const sf_set = ci.b[sf];
    const sf_pred = ci.c[sf];
    if (!ci.meta[sf_pred].flags.may_error) return true;
    return is_lazy_set_expr(self, sf_set, sf_bind);
}

pub const ThunkFilter = struct {
    sf: ExprId,
    bl: u16,
};

fn step_local_thunk(
    self: *const Compiler,
    cur: ExprId,
    bl: u16,
    allow_cached: bool,
    unwrap_pure: bool,
) ?ThunkFilter {
    const ci = self.ir();
    assert(cur < ci.tags.len);
    assert(ci.tags[cur] == .local_ref);
    const sym = ci.a[cur];
    if (ci.syms[sym].nxt_phase_lost) return null;
    const lb = self.lookup_bind(sym, bl) orelse return null;
    if (lb.kind != .thunk) return null;
    if (!allow_cached and lb.cache_slot != ir_types.invalid_u16) return null;
    const next_e = if (unwrap_pure) self.unwrap_pure_expr(lb.expr) else lb.expr;
    return .{ .sf = next_e, .bl = lb.bind_base };
}

pub fn resolve_set_filter_thunk(
    self: *const Compiler,
    expr0: ExprId,
    bl0: u16,
    allow_cached: bool,
) ?ThunkFilter {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(bl0 <= self.binds.items.len);
    var cur = expr0;
    var bl = bl0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        switch (ci.tags[cur]) {
            .set_filter => return .{ .sf = cur, .bl = bl },
            .local_ref => {
                const nxt = step_local_thunk(self, cur, bl, allow_cached, false) orelse return null;
                cur = nxt.sf;
                bl = nxt.bl;
            },
            .op_call => {
                const sym = ci.a[cur];
                const sinfo = ci.syms[sym];
                if (sinfo.nxt_phase_lost or ci.c[cur] != 0) return null;
                if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return null;
                const def = self.def_of(sinfo.def_idx);
                if (def.is_recursive or def.impure or def.params.len != 0 or def.body == invalid) {
                    return null;
                }
                cur = def.body;
                bl = 0;
            },
            else => return null,
        }
    }
    return null;
}

const InFilterTarget = struct {
    sf: ExprId,
    sf_bind: u16,
    call_def: u32 = invalid,
    call_args_start: u32 = 0,
    call_args_len: u32 = 0,
    call_arg_bl: u16 = 0,
};

fn resolve_in_filter_target(
    self: *const Compiler,
    set_expr0: ExprId,
    bind_limit0: u16,
) ?InFilterTarget {
    const ci = self.ir();
    assert(set_expr0 < ci.tags.len);
    var cur = self.unwrap_pure_expr(set_expr0);
    var bl = bind_limit0;
    var hops: u8 = 0;
    while (hops < 8) : (hops += 1) {
        switch (ci.tags[cur]) {
            .set_filter => return .{ .sf = cur, .sf_bind = bl },
            .local_ref => {
                const nxt = step_local_thunk(self, cur, bl, true, true) orelse return null;
                cur = nxt.sf;
                bl = nxt.bl;
            },
            .op_call => {
                const sinfo = ci.syms[ci.a[cur]];
                if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return null;
                const def = self.def_of(sinfo.def_idx);
                if (def.is_recursive) return null;
                const argc = ci.c[cur];
                if (argc == 0 and def.params.len == 0) {
                    cur = self.unwrap_pure_expr(def.body);
                    bl = 0;
                    continue;
                }
                if (argc == def.params.len and ci.tags[def.body] == .set_filter) {
                    return .{
                        .sf = def.body,
                        .sf_bind = 0,
                        .call_def = sinfo.def_idx,
                        .call_args_start = ci.b[cur],
                        .call_args_len = argc,
                        .call_arg_bl = bl,
                    };
                }
                return null;
            },
            else => return null,
        }
    }
    return null;
}

pub fn try_compile_in_filter(
    self: *Compiler,
    ti: usize,
    negate: bool,
    elem_expr: ExprId,
    set_expr0: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    const t = self.tasks.items[ti];
    const tgt = resolve_in_filter_target(self, set_expr0, t.bind_limit) orelse return false;
    assert(ci.tags[tgt.sf] == .set_filter);
    if (!is_safe_in_filter(self, tgt.sf, tgt.sf_bind)) return false;
    if (tgt.call_def != invalid) {
        if (self.inline_depth >= max_inline_depth) return false;
        const params = self.def_params(tgt.call_def);
        const args = ci.ids_slice(tgt.call_args_start, tgt.call_args_len);
        assert(params.len == args.len);
        const bbase: u32 = @intCast(self.binds.items.len);
        var head: u16 = 0;
        for (params, args) |psym, arg| {
            const kind: @import("general_ir_comp_ctx.zig").LexBindKind =
                if (ci.tags[arg] == .lambda) .op_lambda else .thunk;
            head = (try self.push_bind(.{
                .sym = psym,
                .kind = kind,
                .prev = head,
                .expr = arg,
                .bind_base = tgt.call_arg_bl,
            })) orelse return true;
        }
        self.inline_depth += 1;
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_task(.{
            .kind = .in_filter,
            .expr = t.expr,
            .primed = t.primed,
            .bind_limit = t.bind_limit,
            .aux1 = @as(u32, @intFromBool(negate)) | (@as(u32, head) << 16),
            .aux2 = elem_expr,
            .aux3 = tgt.sf,
        });
        return true;
    }
    self.tasks.items[ti] = .{
        .kind = .in_filter,
        .expr = t.expr,
        .primed = t.primed,
        .bind_limit = t.bind_limit,
        .aux1 = @as(u32, @intFromBool(negate)) | (@as(u32, tgt.sf_bind) << 16),
        .aux2 = elem_expr,
        .aux3 = tgt.sf,
    };
    return true;
}

pub fn step_compile_in_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .in_filter);
    const negate = (t.aux1 & 1) != 0;
    const sf_bind: u16 = @intCast(t.aux1 >> 16);
    const elem_expr = t.aux2;
    const sf = t.aux3;
    const sf_sym = ci.a[sf];
    const sf_set = ci.b[sf];
    const sf_pred = ci.c[sf];
    if (t.step == 0) {
        const saved = self.next_local;
        const slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = slot;
        self.tasks.items[ti].aux4 = saved;
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(elem_expr, t.primed, false, t.bind_limit);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit_loc(.store_local, t.slot, t.expr);
        _ = try self.emit_loc(.load_local, t.slot, t.expr);
        self.tasks.items[ti].step = 2;
        try self.push_expr_lazy(sf_set, t.primed, true, sf_bind);
        return;
    }
    if (t.step == 2) {
        _ = try self.emit(.{ .op = .check_set }, sf_set);
        _ = try self.emit(.{ .op = .in_set, .a = 2 }, t.expr);
        const jfalse = try self.emit(.{ .op = .jmp_false_keep }, t.expr);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(sf_sym, sf_bind, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = jfalse;
        self.tasks.items[ti].aux3 = bbase;
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(sf_pred, t.primed, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(t.aux3);
    _ = try self.emit(.{ .op = .to_bool }, t.expr);
    self.code.items[t.aux2].a = self.rel_pc();
    if (negate) _ = try self.emit(.{ .op = .not_op }, t.expr);
    self.release_locals(@intCast(t.aux4));
    _ = self.tasks.pop();
}

const RecWrapKind = enum(u8) { let_bind, op_call };

const RecWrap = struct {
    kind: RecWrapKind,
    expr: ExprId,
    def_idx: u32 = invalid,
};

const PeeledRec = struct {
    rec: ExprId = invalid,
    is_const_rec: bool = false,
    wraps: [12]RecWrap = undefined,
    nw: usize = 0,
};

fn peel_rec_lit(self: *const Compiler, expr0: ExprId) ?PeeledRec {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    var out: PeeledRec = .{};
    var cur = expr0;
    var hops: u8 = 0;
    while (hops < 16) : (hops += 1) {
        switch (ci.tags[cur]) {
            .record => {
                out.rec = cur;
                return out;
            },
            .const_val => {
                out.rec = cur;
                out.is_const_rec = true;
                return out;
            },
            .let_bind => {
                if (ci.syms[ci.a[cur]].is_rec or out.nw >= out.wraps.len) return null;
                out.wraps[out.nw] = .{ .kind = .let_bind, .expr = cur };
                out.nw += 1;
                cur = ci.c[cur];
            },
            .op_call => {
                const sinfo = ci.syms[ci.a[cur]];
                if (sinfo.nxt_phase_lost or sinfo.def_idx == invalid or
                    sinfo.def_idx >= self.model.defs.len) return null;
                const def = self.def_of(sinfo.def_idx);
                if (def.is_recursive or def.impure or def.body == invalid) return null;
                if (ci.c[cur] != def.params.len) return null;
                if (out.nw >= out.wraps.len) return null;
                out.wraps[out.nw] = .{
                    .kind = .op_call,
                    .expr = cur,
                    .def_idx = sinfo.def_idx,
                };
                out.nw += 1;
                cur = def.body;
            },
            else => return null,
        }
    }
    return null;
}

fn push_rec_wraps(
    self: *Compiler,
    wraps: []const RecWrap,
    bl0: u16,
    span: ExprId,
    body_expr: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(wraps.len > 0);
    assert(bl0 <= self.binds.items.len);
    const bbase: u32 = @intCast(self.binds.items.len);
    var head: u16 = bl0;
    for (wraps) |w| {
        if (w.kind == .let_bind) {
            const val = ci.b[w.expr];
            const kind: ir_comp_ctx.LexBindKind =
                if (ci.tags[val] == .lambda) .op_lambda else .thunk;
            head = (try self.push_bind(.{
                .sym = ci.a[w.expr],
                .kind = kind,
                .prev = head,
                .expr = val,
                .bind_base = head,
            })) orelse return false;
        } else {
            const params = self.def_params(w.def_idx);
            const args = ci.ids_slice(ci.b[w.expr], ci.c[w.expr]);
            const caller_bl = head;
            head = 0;
            for (params, args) |psym, arg| {
                const kind: ir_comp_ctx.LexBindKind =
                    if (ci.tags[arg] == .lambda) .op_lambda else .thunk;
                head = (try self.push_bind(.{
                    .sym = psym,
                    .kind = kind,
                    .prev = head,
                    .expr = arg,
                    .bind_base = caller_bl,
                })) orelse return false;
            }
        }
    }
    const bend: u32 = @intCast(self.binds.items.len);
    const cbase_opt = try self.alloc_let_caches(bbase, span, true);
    const pbase: u32 = @intCast(self.thunk_patches.items.len);
    self.inline_depth += 1;
    try self.push_apply_cleanup(bbase);
    if (cbase_opt) |cbase| {
        try self.push_task(.{ .kind = .pop_local, .slot = cbase });
        try self.push_task(.{
            .kind = .emit_let_thunks,
            .expr = span,
            .slot = cbase,
            .aux1 = bbase,
            .aux2 = bend,
            .aux3 = pbase,
            .aux4 = invalid,
        });
    }
    try self.push_expr_lazy(body_expr, false, false, head);
    return true;
}

fn emit_eq_fixed_rec1_const(
    self: *Compiler,
    t: ir_comp_ctx.Task,
    var_e: ExprId,
    rec_e: ExprId,
    vi: u32,
    is_nxt: bool,
    fname: core_ir.StrId,
    lit_first: bool,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ci.tags[rec_e] == .const_val);
    assert(vi < self.fixed_rec_vars.len);
    const cp = ci.const_pool orelse self.pool;
    const cv = ci.consts[ci.a[rec_e]];
    if (cp.tag(cv) != .record or cp.get(cv).n != 1) return false;
    const kids = cp.kids_slice(cv);
    if (kids[0] != fname) return false;
    const fval = (try self.promote_const_or_null(kids[1])) orelse return false;
    const cidx = (try self.intern_const(fval)) orelse return false;
    const fi = (try self.intern_field(fname)) orelse return false;
    _ = self.tasks.pop();
    const fld_inst: ir_types.Inst = .{
        .op = .load_cur_var_field,
        .flags = @intFromBool(is_nxt),
        .a = @intCast(vi),
        .b = fi,
    };
    if (lit_first) {
        _ = try self.emit(.{ .op = .load_const, .a = cidx }, rec_e);
        _ = try self.emit(fld_inst, var_e);
    } else {
        _ = try self.emit(fld_inst, var_e);
        _ = try self.emit(.{ .op = .load_const, .a = cidx }, rec_e);
    }
    _ = try self.emit(.{ .op = .eq, .a = 2 }, t.expr);
    return true;
}

fn emit_eq_fixed_rec1_lit(
    self: *Compiler,
    t: ir_comp_ctx.Task,
    var_e: ExprId,
    peeled: PeeledRec,
    vi: u32,
    is_nxt: bool,
    fname: core_ir.StrId,
    lit_first: bool,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ci.tags[peeled.rec] == .record);
    assert(vi < self.fixed_rec_vars.len);
    const fs = ci.fields_slice(ci.a[peeled.rec], ci.b[peeled.rec]);
    if (fs.len != 1 or fs[0].name != fname) return false;
    if (peeled.nw > 0 and self.inline_depth >= max_inline_depth) return false;
    const fi = (try self.intern_field(fname)) orelse return false;
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_bin_op,
        .expr = t.expr,
        .aux1 = @backingInt(Op.eq),
        .aux3 = 2,
    });
    const load_task: ir_comp_ctx.Task = .{
        .kind = .emit_load_var_field,
        .expr = var_e,
        .slot = @intCast(vi),
        .aux1 = @intFromBool(is_nxt),
        .aux2 = fi,
    };
    if (peeled.nw == 0) {
        if (lit_first) {
            try self.push_task(load_task);
            try self.push_child(t, .{ .kind = .expr, .expr = fs[0].expr });
        } else {
            try self.push_child(t, .{ .kind = .expr, .expr = fs[0].expr });
            try self.push_task(load_task);
        }
        return true;
    }
    if (lit_first) {
        try self.push_task(load_task);
    } else {
        _ = try self.emit(.{
            .op = .load_cur_var_field,
            .flags = @intFromBool(is_nxt),
            .a = @intCast(vi),
            .b = fi,
        }, var_e);
    }
    if (!try push_rec_wraps(self, peeled.wraps[0..peeled.nw], t.bind_limit, t.expr, fs[0].expr)) {
        self.aborted = true;
    }
    return true;
}

fn try_compile_eq_fixed_rec_side(
    self: *Compiler,
    ti: usize,
    var_e: ExprId,
    rec_src: ExprId,
    lit_first: bool,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(var_e < ci.tags.len);
    const t = self.tasks.items[ti];
    if (t.primed) return false;
    const vr = self.as_var_ref(self.unwrap_pure_expr(var_e), true) orelse return false;
    if (vr.vi >= self.fixed_rec_vars.len) return false;
    if (vr.is_nxt and (self.is_action_unit or self.in_enabled or self.in_enabled_def)) return false;
    const shape = self.fixed_rec_vars[vr.vi];
    if (shape.len == 0) return false;
    if (shape.len == 1) {
        const peeled = peel_rec_lit(self, rec_src) orelse return false;
        if (peeled.is_const_rec) {
            if (peeled.nw > 0) return false;
            return emit_eq_fixed_rec1_const(
                self,
                t,
                var_e,
                peeled.rec,
                vr.vi,
                vr.is_nxt,
                shape.names[0],
                lit_first,
            );
        }
        return emit_eq_fixed_rec1_lit(
            self,
            t,
            var_e,
            peeled,
            vr.vi,
            vr.is_nxt,
            shape.names[0],
            lit_first,
        );
    }
    const rec_e = self.unwrap_pure_expr(rec_src);
    if (ci.tags[rec_e] != .record) return false;
    const fs = ci.fields_slice(ci.a[rec_e], ci.b[rec_e]);
    if (fs.len != shape.len) return false;
    for (fs, 0..) |f, i| {
        if (f.name != shape.names[i]) return false;
        const ff = ci.meta[f.expr].flags;
        if (ff.may_error or ff.impure) return false;
    }
    self.tasks.items[ti] = .{
        .kind = .eq_fixed_rec,
        .expr = t.expr,
        .primed = false,
        .slot = @intCast(vr.vi),
        .aux1 = @intFromBool(vr.is_nxt),
        .aux2 = rec_e,
        .bind_limit = t.bind_limit,
    };
    return true;
}

pub fn step_eq_fixed_rec(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.kind == .eq_fixed_rec);
    assert(ci.tags[t.aux2] == .record);
    const fs = ci.fields_slice(ci.a[t.aux2], ci.b[t.aux2]);
    const is_nxt: u8 = @intCast(t.aux1);
    if (t.step == 0) {
        self.tasks.items[ti].aux3 = @intCast(self.patches.items.len);
        const fi = (try self.intern_field(fs[0].name)) orelse {
            self.aborted = true;
            return;
        };
        _ = try self.emit(.{
            .op = .load_cur_var_field,
            .flags = is_nxt,
            .a = t.slot,
            .b = fi,
        }, t.expr);
        self.tasks.items[ti].step = 1;
        try self.push_expr_lazy(fs[0].expr, false, false, t.bind_limit);
        return;
    }
    _ = try self.emit(.{ .op = .eq, .a = 2 }, t.expr);
    if (t.step < fs.len) {
        const jpc = try self.emit(.{ .op = .jmp_false_keep }, t.expr);
        try self.patches.append(self.gpa, jpc);
        const fi = (try self.intern_field(fs[t.step].name)) orelse {
            self.aborted = true;
            return;
        };
        _ = try self.emit(.{
            .op = .load_cur_var_field,
            .flags = is_nxt,
            .a = t.slot,
            .b = fi,
        }, t.expr);
        const fexpr = fs[t.step].expr;
        self.tasks.items[ti].step = t.step + 1;
        try self.push_expr_lazy(fexpr, false, false, t.bind_limit);
        return;
    }
    const pbase = t.aux3;
    const end_rel = self.rel_pc();
    for (self.patches.items[pbase..]) |jpc| self.code.items[jpc].a = end_rel;
    self.patches.shrinkRetainingCapacity(pbase);
    _ = self.tasks.pop();
}

fn try_compile_eq_peeled_rec1(
    self: *Compiler,
    ti: usize,
    other_e: ExprId,
    rec_src: ExprId,
    lit_first: bool,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(other_e < ci.tags.len);
    const t = self.tasks.items[ti];
    if (t.primed or self.inline_depth >= max_inline_depth) return false;
    const peeled = peel_rec_lit(self, rec_src) orelse return false;
    if (peeled.is_const_rec or peeled.nw == 0) return false;
    const fs = ci.fields_slice(ci.a[peeled.rec], ci.b[peeled.rec]);
    if (fs.len != 1) return false;
    if (self.field_names.items.len + 1 >= std.math.maxInt(u16)) return false;
    const fstart: u16 = @intCast(self.field_names.items.len);
    try self.field_names.append(self.gpa, fs[0].name);
    const flags: u8 = 1 | (@as(u8, @intFromBool(lit_first)) << 2) | (1 << 3);
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_bin_op,
        .expr = t.expr,
        .aux1 = @backingInt(Op.eq),
        .aux2 = flags,
        .aux3 = 1,
        .aux4 = fstart,
    });
    const wraps = peeled.wraps[0..peeled.nw];
    if (lit_first) {
        try self.push_child(t, .{ .kind = .expr, .expr = other_e });
        if (!try push_rec_wraps(self, wraps, t.bind_limit, t.expr, fs[0].expr)) {
            self.aborted = true;
        }
    } else {
        if (!try push_rec_wraps(self, wraps, t.bind_limit, t.expr, fs[0].expr)) {
            self.aborted = true;
            return true;
        }
        try self.push_child(t, .{ .kind = .expr, .expr = other_e });
    }
    return true;
}

pub fn try_compile_eq_struct(
    self: *Compiler,
    ti: usize,
    lhs0: ExprId,
    rhs0: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(lhs0 < ci.tags.len);
    assert(rhs0 < ci.tags.len);
    if (try try_compile_eq_fixed_rec_side(self, ti, lhs0, rhs0, false)) return true;
    if (try try_compile_eq_fixed_rec_side(self, ti, rhs0, lhs0, true)) return true;
    const lhs = self.unwrap_pure_expr(lhs0);
    const rhs = self.unwrap_pure_expr(rhs0);
    const lit_first = ci.tags[lhs] == .record and ci.tags[rhs] != .record;
    const rec_e = if (lit_first) lhs else if (ci.tags[rhs] == .record) rhs else {
        if (try try_compile_eq_peeled_rec1(self, ti, lhs0, rhs0, false)) return true;
        return try_compile_eq_peeled_rec1(self, ti, rhs0, lhs0, true);
    };
    const rec_src = if (lit_first) lhs0 else rhs0;
    if (self.const_fold_candidate(rec_e) or self.const_fold_candidate(rec_src)) return false;
    const other_e = if (lit_first) rhs0 else lhs0;
    const fs = ci.fields_slice(ci.a[rec_e], ci.b[rec_e]);
    if (fs.len == 0 or fs.len > 16) return false;
    const t = self.tasks.items[ti];
    if (self.field_names.items.len + fs.len >= std.math.maxInt(u16)) return false;
    const fstart: u16 = @intCast(self.field_names.items.len);
    var sorted = true;
    var prev_name: u32 = 0;
    for (fs, 0..) |f, i| {
        if (i > 0 and f.name <= prev_name) sorted = false;
        prev_name = f.name;
        try self.field_names.append(self.gpa, f.name);
    }
    const flags: u8 = 1 | (@as(u8, @intFromBool(lit_first)) << 2) |
        (@as(u8, @intFromBool(sorted)) << 3);
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_bin_op,
        .expr = t.expr,
        .aux1 = @backingInt(Op.eq),
        .aux2 = flags,
        .aux3 = @intCast(fs.len),
        .aux4 = fstart,
    });
    if (lit_first) {
        try self.push_child(t, .{ .kind = .expr, .expr = other_e });
    }
    var k = fs.len;
    while (k > 0) {
        k -= 1;
        try self.push_child(t, .{ .kind = .expr, .expr = fs[k].expr });
    }
    if (!lit_first) {
        try self.push_child(t, .{ .kind = .expr, .expr = other_e });
    }
    return true;
}

pub fn compile_simple_op(
    self: *Compiler,
    ti: usize,
    op: CoreOp,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .op);
    const vm_op = Compiler.expr_op_to_vm(op) orelse {
        self.aborted = true;
        return;
    };
    if (t.step < args.len) {
        const is_lazy_rhs = t.step == 1 and
            (op == .in_set or op == .not_in_set or op == .subseteq);
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{
            .kind = .expr,
            .expr = args[t.step],
            .lazy = is_lazy_rhs or (op == .domain and t.lazy),
        });
        return;
    }
    _ = self.tasks.pop();
    _ = try self.emit(.{ .op = vm_op, .a = @intCast(args.len) }, t.expr);
}

pub fn short_circuit_arg_cost(self: *const Compiler, expr: ExprId) u32 {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    return switch (ci.tags[expr]) {
        .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .local_ref => 1,
        .field_get, .tuple_proj => 2,
        .op => 3,
        .builtin_call, .op_call, .fcn_apply => 4,
        else => 8,
    };
}

test "T1675: forall guard hoisting preserves empty-domain and error order" {
    const testing = std.testing;
    const dyadic = @import("general_ir_comp_dyadic.zig");
    const tla =
        \\---- MODULE T1675Hoist ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE y
        \\Init == y = 1
        \\Next == y' = y
        \\Array(T, n) == [elems : [1..n -> T]]
        \\InvEmpty1 == \A x \in {} : (1 \div 0 = 0)
        \\InvEmpty2 == \A x \in {} : ((1 \div 0 = 0) => FALSE)
        \\InvNoHoistPastDep == \A x \in {1, 2} : ((x = 99 /\ (1 \div 0 = 0)) => FALSE)
        \\InvDepRecSet ==
        \\  \A n \in 1..2 : \A d \in Array({1, 2}, n) : (y = 0 /\ Len(d.elems) = n) => FALSE
        \\InvErrLead == \A x \in {1, 2} : (((1 \div 0 = 0) /\ y = 0) => FALSE)
        \\InvErrDep == \A x \in {1, 2} : (((x \div 0 = 0) /\ y = 0) => FALSE)
        \\====
    ;
    const cfg =
        \\INIT Init
        \\NEXT Next
        \\INVARIANT InvEmpty1
        \\INVARIANT InvEmpty2
        \\INVARIANT InvNoHoistPastDep
        \\INVARIANT InvDepRecSet
        \\INVARIANT InvErrLead
        \\INVARIANT InvErrDep
    ;
    const want_err = [_]bool{ false, false, false, false, true, true };
    try dyadic.check_inv_matrix(testing.allocator, false, tla, cfg, &want_err, null);
}

test "T1675: fixed_rec_vars proves 1-field/multi-field records and rejects mixed vars" {
    const testing = std.testing;
    const tc = @import("general_ir_tests_common.zig");
    const tla =
        \\---- MODULE T1675RecShape ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES r1, r2, mixed
        \\ArrSet(a, i, v) == [a EXCEPT !.elems[i] = v]
        \\Init == r1 = [elems |-> <<1, 2>>] /\ r2 = [a |-> 1, b |-> 2] /\ mixed = [k |-> 0]
        \\Next ==
        \\  \/ /\ r1' = ArrSet(r1, 1, 2) /\ r2' = [a |-> 2, b |-> r2.b] /\ mixed' = 0
        \\  \/ /\ r1' = [elems |-> <<2, 1>>] /\ UNCHANGED <<r2, mixed>>
        \\Inv ==
        \\  /\ (r1 = [elems |-> <<1, 2>>] \/ r1 = [elems |-> <<2, 2>>] \/ r1 = [elems |-> <<2, 1>>])
        \\  /\ (r2 = [a |-> 1, b |-> 2] \/ r2 = [a |-> 2, b |-> 2])
        \\  /\ (mixed = [k |-> 0] \/ mixed = 0)
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT Inv\n";
    try tc.check_oracle_model(testing.allocator, tla, cfg, true);
}
