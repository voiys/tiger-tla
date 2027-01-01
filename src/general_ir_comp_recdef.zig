//! CoreIR recursive and memoized definition compilation.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const Task = ir_comp_ctx.Task;
const invalid = core_ir.invalid_id;
const invalid_pc = ir_types.invalid_pc;

pub fn get_or_register_rec_def(
    self: *Compiler,
    def_idx: u32,
    arity: u8,
    is_recursive: bool,
) error{OutOfMemory}!?u16 {
    assert(def_idx < self.model.defs.len);
    for (self.rec_defs.items, 0..) |rd, i| {
        if (rd.kind == .def and rd.def_id == def_idx) return @intCast(i);
    }
    if (self.rec_defs.items.len >= ir_common.max_rec_defs) return null;
    const idx: u16 = @intCast(self.rec_defs.items.len);
    try self.rec_defs.append(self.gpa, .{
        .kind = .def,
        .def_id = def_idx,
        .arity = arity,
        .is_recursive = is_recursive,
    });
    try self.rec_exprs.append(self.gpa, self.def_of(def_idx).body);
    try self.rec_caps.append(self.gpa, .{});
    return idx;
}

fn push_expr_small(stk: *[32]ExprId, sp: *usize, items: []const ExprId) void {
    assert(sp.* <= stk.len);
    assert(items.len <= std.math.maxInt(u32));
    for (items) |e| {
        if (e != invalid and sp.* < stk.len) {
            stk[sp.*] = e;
            sp.* += 1;
        }
    }
}

fn is_fold_builtin(bi: u32) bool {
    assert(stdlib.table.len > 0);
    assert(bi < invalid);
    if (bi >= stdlib.table.len) return false;
    return switch (stdlib.table[bi].info.id) {
        .fold_set, .fold_function, .fold_function_on_set, .map_then_fold_set => true,
        else => false,
    };
}

fn has_memo_worthy_body(self: *const Compiler, root: ExprId, choose_only: bool) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(self.model.var_names.len == self.model.var_count);
    var stk: [32]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    var def_hops: u8 = 0;
    while (sp > 0 and steps < 48) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        switch (ci.tags[e]) {
            .choose => {
                if (self.match_choose_extrema(ci.a[e], ci.b[e], ci.c[e]) == null) return true;
                push_expr_small(&stk, &sp, &.{ci.b[e]});
            },
            .let_bind, .set_filter, .set_map, .quant_all, .quant_ex => {
                if (!choose_only) return true;
                push_expr_small(&stk, &sp, &.{ ci.b[e], ci.c[e] });
            },
            .fcn_def => {
                if (!choose_only) return true;
                const fd = ci.fcn_defs[ci.a[e]];
                push_expr_small(&stk, &sp, &.{ fd.set_expr, fd.body });
            },
            .record, .record_set => {
                if (!choose_only and ci.tags[e] == .record_set) return true;
                for (ci.fields_slice(ci.a[e], ci.b[e])) |f| push_expr_small(&stk, &sp, &.{f.expr});
            },
            .if_expr => push_expr_small(&stk, &sp, &.{ ci.a[e], ci.b[e], ci.c[e] }),
            .op, .builtin_call => {
                if (!choose_only and ci.tags[e] == .builtin_call and is_fold_builtin(ci.a[e])) {
                    return true;
                }
                push_expr_small(&stk, &sp, ci.ids_slice(ci.b[e], ci.c[e]));
            },
            .apply_expr, .fcn_apply => {
                push_expr_small(&stk, &sp, &.{ci.a[e]});
                push_expr_small(&stk, &sp, ci.ids_slice(ci.b[e], ci.c[e]));
            },
            .field_get, .tuple_proj => push_expr_small(&stk, &sp, &.{ci.a[e]}),
            .op_call => {
                const sinfo = ci.syms[ci.a[e]];
                if (!choose_only and def_hops < 4 and sinfo.def_idx != invalid and
                    sinfo.def_idx < self.model.defs.len)
                {
                    const callee = self.def_of(sinfo.def_idx);
                    if (!callee.is_recursive and callee.body != invalid) {
                        def_hops += 1;
                        push_expr_small(&stk, &sp, &.{callee.body});
                    }
                }
                push_expr_small(&stk, &sp, ci.ids_slice(ci.b[e], ci.c[e]));
            },
            else => {},
        }
    }
    return false;
}

fn emit_call_def_with_args(
    self: *Compiler,
    def_idx: u32,
    args: []const ExprId,
    is_recursive: bool,
    t: Task,
) error{OutOfMemory}!bool {
    assert(def_idx < self.model.defs.len);
    assert(args.len <= 8);
    const rd_idx = (try self.get_or_register_rec_def(
        def_idx,
        @intCast(args.len),
        is_recursive,
    )) orelse return false;
    _ = self.tasks.pop();
    try self.push_task(.{
        .kind = .emit_call_def,
        .expr = t.expr,
        .primed = t.primed,
        .slot = rd_idx,
    });
    var k = args.len;
    while (k > 0) {
        k -= 1;
        try self.push_child(t, .{ .kind = .expr, .expr = args[k] });
    }
    return true;
}

fn is_zero_arg_memo_worthy(self: *const Compiler, body: ExprId) bool {
    assert(body < self.ir().tags.len);
    assert(self.model.var_names.len == self.model.var_count);
    const btag = self.tag_of(body);
    return btag == .fcn_def or btag == .let_bind or
        ((btag == .if_expr or btag == .op_call or btag == .record) and
            has_memo_worthy_body(self, body, false));
}

fn try_compile_primed_peer_call(
    self: *Compiler,
    def: core_ir.CoreDef,
    t: Task,
) error{OutOfMemory}!bool {
    if (self.is_action_unit or !self.allow_nxt_reads or t.primed or def.cur_peer == invalid) {
        return false;
    }
    const cur_def = self.def_of(def.cur_peer);
    if (cur_def.level != 1 or cur_def.is_recursive or cur_def.impure) return false;
    if (!is_zero_arg_memo_worthy(self, cur_def.body)) return false;
    const mi = self.analyze_mask(cur_def.body, false);
    if (!mi.parallel_safe or !mi.closed or mi.read_nxt != 0 or mi.nxt_loss) return false;
    const rd_idx = (try self.get_or_register_rec_def(def.cur_peer, 0, false)) orelse return false;
    _ = self.tasks.pop();
    _ = try self.emit(.{ .op = .call_def, .flags = 1, .a = rd_idx, .b = 0 }, t.expr);
    return true;
}

fn rec_args_ok(
    self: *const Compiler,
    def: core_ir.CoreDef,
    params: []const SymId,
    args: []const ExprId,
    bl0: u16,
) bool {
    assert(params.len == args.len);
    assert(bl0 <= self.binds.items.len);
    var unsafe_count: usize = 0;
    var unsafe_idx: usize = 0;
    for (args, 0..) |a, k| {
        if (!arg_safe_cbv(self, a, bl0)) {
            unsafe_count += 1;
            unsafe_idx = k;
            if (unsafe_count > 1) return false;
        }
    }
    if (unsafe_count == 0) return true;
    return param_is_strict(self, def.body, params[unsafe_idx]);
}

fn params_all_val(self: *const Compiler, params: []const SymId) bool {
    const syms = self.ir().syms;
    assert(params.len <= 8);
    assert(syms.len < invalid);
    for (params) |ps| {
        assert(ps < syms.len);
        if (syms[ps].arity != 0) return false;
    }
    return true;
}

fn is_param_memo_worthy(self: *const Compiler, def: core_ir.CoreDef) bool {
    assert(def.body < self.ir().tags.len);
    assert(def.params.len >= 1);
    if (def.level == 1) {
        // Level-1 memo keys hash both read state vars and args: keep high-arity ops, set
        // aliases, and non-CHOOSE predicates inlined so guard splitting and filter fusion fire.
        if (def.params.len > 2) return false;
        switch (self.tag_of(def.body)) {
            .set_filter, .set_map, .fcn_def, .op => return false,
            else => {},
        }
        return has_memo_worthy_body(self, def.body, true);
    }
    return has_memo_worthy_body(self, def.body, false);
}

pub fn try_compile_def_special(
    self: *Compiler,
    def_idx: u32,
    args: []const ExprId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(def_idx < self.model.defs.len);
    assert(t.expr < self.ir().tags.len);
    const def = self.def_of(def_idx);
    const params = self.def_params(def_idx);
    if (params.len != args.len or params.len > 8 or def.impure) return false;
    if (def.is_recursive) {
        if (!params_all_val(self, params)) return false;
        var has_cur_var_arg = false;
        for (args) |a| {
            if (self.as_cur_var_id_bound(a, t.bind_limit) != null) {
                has_cur_var_arg = true;
                break;
            }
        }
        if (has_cur_var_arg and self.tasks.items.len > 0 and
            try self.try_compile_rec_def_set_fold(self.tasks.items.len - 1))
        {
            return true;
        }
        if (!t.primed and def.level == 0 and params.len >= 1 and params.len <= 4 and
            rec_args_ok(self, def, params, args, t.bind_limit))
        {
            if (try emit_call_def_with_args(self, def_idx, args, true, t)) return true;
        }
        if (!has_cur_var_arg and self.tasks.items.len > 0 and
            try self.try_compile_rec_def_set_fold(self.tasks.items.len - 1))
        {
            return true;
        }
        return emit_call_def_with_args(self, def_idx, args, true, t);
    }
    if (params.len == 0 and try try_compile_primed_peer_call(self, def, t)) return true;
    if (params.len == 0 and !t.primed and def.level == 1) {
        const btag = self.tag_of(def.body);
        if (btag == .set_filter or btag == .set_map) {
            if (try self.try_compile_def_thunk(def_idx, def.body, t)) return true;
        }
    }
    if (params.len > 4) return false;
    if (params.len == 0 and !t.primed and def.level == 1 and
        is_zero_arg_memo_worthy(self, def.body))
    {
        const rd_idx = (try self.get_or_register_rec_def(def_idx, 0, false)) orelse return false;
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .call_def, .flags = 0, .a = rd_idx, .b = 0 }, t.expr);
        return true;
    }
    if (params.len == 0 and t.primed and self.allow_nxt_reads and !self.is_action_unit) {
        const rd_idx = (try self.get_or_register_rec_def(def_idx, 0, false)) orelse return false;
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .call_def, .flags = 1, .a = rd_idx, .b = 0 }, t.expr);
        return true;
    }
    if (params.len >= 1 and !t.primed and def.level <= 1 and params_all_val(self, params) and
        is_param_memo_worthy(self, def) and rec_args_ok(self, def, params, args, t.bind_limit))
    {
        return emit_call_def_with_args(self, def_idx, args, false, t);
    }
    return false;
}

fn arg_safe_cbv(self: *const Compiler, arg0: ExprId, bl0: u16) bool {
    const ci = self.ir();
    assert(arg0 < ci.tags.len);
    assert(bl0 <= self.binds.items.len);
    const Work = struct { expr: ExprId, bl: u16 };
    var stk: [16]Work = undefined;
    var sp: usize = 1;
    stk[0] = .{ .expr = arg0, .bl = bl0 };
    var steps: u32 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        const w = stk[sp];
        if (ci.meta[w.expr].flags.may_error) return false;
        var cur_b = w.bl;
        var hops: u16 = 0;
        while (cur_b != 0 and hops < 128) : (hops += 1) {
            const b = self.binds.items[cur_b - 1];
            cur_b = b.prev;
            if (b.kind != .thunk or !self.expr_refs_sym(w.expr, b.sym)) continue;
            if (sp >= stk.len) return false;
            stk[sp] = .{ .expr = b.expr, .bl = b.bind_base };
            sp += 1;
        }
    }
    return sp == 0;
}

fn is_eager_strict_op(op: core_ir.CoreOp) bool {
    return switch (op) {
        .eq, .ne, .lt, .le, .gt, .ge, .add, .sub, .mul, .div_floor, .mod_op, .pow_op => true,
        .in_set, .not_in_set, .subseteq, .cup, .cap, .set_diff, .dot_dot, .neg => true,
        .not_op, .powerset, .big_union, .domain, .tuple, .set_enum, .fcn_set, .cross => true,
        else => false,
    };
}

fn strict_may_error(self: *const Compiler, expr: ExprId, err_syms: []const SymId) bool {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    assert(err_syms.len <= 8);
    if (ci.meta[expr].flags.may_error) return true;
    if (err_syms.len == 0) return false;
    return self.expr_refs_any_sym(expr, err_syms);
}

fn const_int_of(self: *const Compiler, expr: ExprId) ?i64 {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    assert(self.pool.consistent());
    switch (ci.tags[expr]) {
        .int_lit => {
            const iv = ci.int_lit_val(expr);
            return if (iv >= value.tlc_int_min and iv <= value.tlc_int_max) iv else null;
        },
        .const_val => {
            const cp = ci.const_pool orelse self.pool;
            const cv = ci.consts[ci.a[expr]];
            const iv: i64 = if (value.ValuePool.is_small_int(cv))
                value.ValuePool.small_int_of(cv)
            else if (value.ValuePool.is_bool(cv) or cp.get(cv).tag != .int_v)
                return null
            else
                cp.get(cv).i;
            return if (iv >= value.tlc_int_min and iv <= value.tlc_int_max) iv else null;
        },
        else => return null,
    }
}

fn is_nonempty_const_set(self: *const Compiler, expr: ExprId, err_syms: []const SymId) bool {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    assert(err_syms.len <= 8);
    const s = self.unwrap_pure_expr(expr);
    switch (ci.tags[s]) {
        .const_val => {
            const cp = ci.const_pool orelse self.pool;
            const cv = ci.consts[ci.a[s]];
            return cp.is_set(cv) and cp.known_size(cv) > 0;
        },
        .op => {
            const op = ci.op_of(s);
            if (op == .set_enum) return ci.c[s] > 0 and !strict_may_error(self, s, err_syms);
            if (op == .dot_dot and ci.c[s] == 2) {
                const args = ci.ids_slice(ci.b[s], ci.c[s]);
                const lo = const_int_of(self, args[0]) orelse return false;
                const hi = const_int_of(self, args[1]) orelse return false;
                if (lo > hi) return false;
                const span: i128 = @as(i128, hi) - @as(i128, lo) + 1;
                return span <= value.interval_enum_max;
            }
            return false;
        },
        else => return false,
    }
}

fn push_strict_one(stk: []ExprId, sp: *usize, id: ExprId) void {
    assert(sp.* <= stk.len);
    assert(id != invalid);
    if (sp.* < stk.len) {
        stk[sp.*] = id;
        sp.* += 1;
    }
}

fn push_strict_args(
    self: *const Compiler,
    args: []const ExprId,
    err_syms: []const SymId,
    stk: []ExprId,
    sp: *usize,
) void {
    assert(sp.* <= stk.len);
    assert(err_syms.len <= 8);
    for (args) |a| {
        push_strict_one(stk, sp, a);
        if (strict_may_error(self, a, err_syms)) break;
    }
}

fn push_strict_children_core(
    self: *const Compiler,
    e: ExprId,
    sym: SymId,
    stk: []ExprId,
    sp: *usize,
    err_buf: *[8]SymId,
    err_len: *usize,
) void {
    const ci = self.ir();
    assert(e < ci.tags.len);
    assert(err_len.* <= err_buf.len);
    const err_syms = err_buf[0..err_len.*];
    switch (ci.tags[e]) {
        .field_get, .tuple_proj => push_strict_one(stk, sp, ci.a[e]),
        .fcn_apply => {
            push_strict_one(stk, sp, ci.a[e]);
            if (!strict_may_error(self, ci.a[e], err_syms)) {
                push_strict_args(self, ci.ids_slice(ci.b[e], ci.c[e]), err_syms, stk, sp);
            }
        },
        .quant_all, .quant_ex, .choose => {
            push_strict_one(stk, sp, ci.b[e]);
            if (ci.a[e] != sym and is_nonempty_const_set(self, ci.b[e], err_syms)) {
                push_strict_one(stk, sp, ci.c[e]);
            }
        },
        .set_filter, .set_map => push_strict_one(stk, sp, ci.b[e]),
        .if_expr => push_strict_one(stk, sp, ci.a[e]),
        .fcn_def => push_strict_one(stk, sp, ci.fcn_defs[ci.a[e]].set_expr),
        .record, .record_set => {
            for (ci.fields_slice(ci.a[e], ci.b[e])) |f| {
                push_strict_one(stk, sp, f.expr);
                if (strict_may_error(self, f.expr, err_syms)) break;
            }
        },
        .builtin_call => {
            const bi = ci.a[e];
            if (bi < stdlib.table.len and stdlib.table[bi].info.kind == .pure) {
                push_strict_args(self, ci.ids_slice(ci.b[e], ci.c[e]), err_syms, stk, sp);
            }
        },
        .let_bind => if (ci.a[e] != sym) {
            if (!strict_may_error(self, ci.b[e], err_syms)) {
                push_strict_one(stk, sp, ci.c[e]);
            } else if (err_len.* < err_buf.len) {
                err_buf[err_len.*] = ci.a[e];
                err_len.* += 1;
                push_strict_one(stk, sp, ci.c[e]);
            }
        },
        .op => {
            const op = ci.op_of(e);
            const oa = ci.ids_slice(ci.b[e], ci.c[e]);
            if (op == .and_ or op == .or_ or op == .imp) {
                if (oa.len > 0) push_strict_one(stk, sp, oa[0]);
            } else if (is_eager_strict_op(op)) {
                push_strict_args(self, oa, err_syms, stk, sp);
            }
        },
        else => {},
    }
}

fn param_is_strict_shallow(
    self: *const Compiler,
    root: ExprId,
    sym: SymId,
    init_err: []const SymId,
) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(init_err.len <= 8);
    var err_buf: [8]SymId = undefined;
    @memcpy(err_buf[0..init_err.len], init_err);
    var err_len: usize = init_err.len;
    var stk: [32]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        if (ci.tags[e] == .local_ref) {
            if (ci.a[e] == sym) return true;
        } else push_strict_children_core(self, e, sym, &stk, &sp, &err_buf, &err_len);
    }
    return false;
}

fn push_strict_op_call(
    self: *const Compiler,
    e: ExprId,
    err_syms: []const SymId,
    stk: []ExprId,
    sp: *usize,
) void {
    const ci = self.ir();
    assert(e < ci.tags.len);
    assert(ci.tags[e] == .op_call);
    const sinfo = ci.syms[ci.a[e]];
    if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return;
    const callee = self.def_of(sinfo.def_idx);
    const cparams = self.def_params(sinfo.def_idx);
    const args = ci.ids_slice(ci.b[e], ci.c[e]);
    if (callee.impure or cparams.len != args.len or cparams.len > 8) return;
    var arg_err: [8]bool = @splat(false);
    for (args, 0..) |a, j| arg_err[j] = strict_may_error(self, a, err_syms);
    for (args, 0..) |a, k| {
        if (ci.syms[cparams[k]].arity != 0) continue;
        var other_err: [8]SymId = undefined;
        var other_n: usize = 0;
        for (cparams, 0..) |cp, j| {
            if (j != k and arg_err[j]) {
                other_err[other_n] = cp;
                other_n += 1;
            }
        }
        if (param_is_strict_shallow(self, callee.body, cparams[k], other_err[0..other_n])) {
            push_strict_one(stk, sp, a);
        }
    }
}

fn param_is_strict(self: *const Compiler, root: ExprId, sym: SymId) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(sym < ci.syms.len);
    var err_buf: [8]SymId = undefined;
    var err_len: usize = 0;
    var stk: [64]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        switch (ci.tags[e]) {
            .local_ref => if (ci.a[e] == sym) return true,
            .let_bind => {
                if (param_is_strict_shallow(self, ci.c[e], ci.a[e], err_buf[0..err_len])) {
                    push_strict_one(&stk, &sp, ci.b[e]);
                }
                push_strict_children_core(self, e, sym, &stk, &sp, &err_buf, &err_len);
            },
            .op_call => push_strict_op_call(self, e, err_buf[0..err_len], &stk, &sp),
            else => push_strict_children_core(self, e, sym, &stk, &sp, &err_buf, &err_len),
        }
    }
    return false;
}

pub fn try_compile_op_call(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .op_call);
    const sym = ci.a[t.expr];
    const sinfo = ci.syms[sym];
    const args = ci.ids_slice(ci.b[t.expr], ci.c[t.expr]);
    if (sinfo.nxt_phase_lost) {
        self.aborted = true;
        return;
    }
    if (self.lookup_bind(sym, t.bind_limit)) |lb| {
        if (lb.kind == .op_lambda) {
            if (try self.inline_lambda_body(lb.expr, args, lb.bind_base, false, t)) return;
        }
        self.aborted = true;
        return;
    }
    if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) {
        self.aborted = true;
        return;
    }
    if (try self.try_compile_def_special(sinfo.def_idx, args, t)) return;
    if (try self.inline_def_body(sinfo.def_idx, args, false, t)) return;
    self.aborted = true;
}

pub fn compile_one_rec_def(self: *Compiler, idx: u16) error{OutOfMemory}!void {
    assert(idx < self.rec_defs.items.len);
    const rd = self.rec_defs.items[idx];
    switch (rd.kind) {
        .def => {
            const def_idx = rd.def_id;
            const def = self.def_of(def_idx);
            const params = self.def_params(def_idx);
            self.reset_unit(true, false);
            const entry: u32 = @intCast(self.code.items.len);
            var head: u16 = 0;
            for (params, 0..) |ps, k| {
                head = (try self.bind_slot(ps, head, @intCast(k))) orelse {
                    self.rec_defs.items[idx].entry = invalid_pc;
                    _ = self.rollback_unit();
                    return;
                };
            }
            self.next_local = @intCast(params.len);
            self.max_unit_local = self.next_local;
            if (!try self.try_compile_rec_body_set_fold(def_idx, head)) {
                try self.push_at(.expr, def.body, false, head);
            }
            try self.run_tasks();
            if (self.aborted) {
                _ = try self.rollback_checked();
                self.rec_defs.items[idx].entry = invalid_pc;
                return;
            }
            _ = try self.emit(.{ .op = .ret_def }, def.body);
            self.rec_defs.items[idx].entry = entry;
            self.rec_defs.items[idx].code_len = @intCast(self.code.items.len - entry);
            self.rec_defs.items[idx].num_locals = self.max_unit_local;
        },
        .rec_fcn => try self.compile_rec_fcn_def(idx),
        .enabled_act => try self.compile_enabled_act_def(idx),
    }
}

pub fn compile_rec_fcn_def(self: *Compiler, idx: u16) error{OutOfMemory}!void {
    assert(idx < self.rec_defs.items.len);
    const rd = self.rec_defs.items[idx];
    const fcn_expr = self.rec_exprs.items[idx];
    const cap = if (idx < self.rec_caps.items.len)
        self.rec_caps.items[idx]
    else
        ir_comp_ctx.RecCap{};
    const ci = self.ir();
    assert(ci.tags[fcn_expr] == .fcn_def);
    const fd = ci.fcn_defs[ci.a[fcn_expr]];
    self.reset_unit(true, false);
    const entry: u32 = @intCast(self.code.items.len);
    const arg_slot: u16 = 0;
    self.next_local = 1 + cap.count;
    self.max_unit_local = self.next_local;
    var head: u16 = 0;
    for (cap.syms[0..cap.count], 0..) |cs, k| {
        head = (try self.bind_slot(cs, head, @intCast(1 + k))) orelse {
            _ = self.rollback_unit();
            return;
        };
    }
    const set_head = head;
    head = (try self.bind_slot(fd.sym, head, arg_slot)) orelse {
        _ = self.rollback_unit();
        return;
    };
    if (fd.rec_sym != invalid) {
        head = (try self.push_bind(.{
            .sym = fd.rec_sym,
            .kind = .rec_fcn,
            .prev = head,
            .slot = idx,
        })) orelse {
            _ = self.rollback_unit();
            return;
        };
    }
    _ = try self.emit_loc(.load_local, arg_slot, fcn_expr);
    try self.push_expr_lazy(fd.set_expr, rd.primed, false, set_head);
    try self.run_tasks();
    if (self.aborted) {
        _ = try self.rollback_checked();
        self.rec_defs.items[idx].entry = invalid_pc;
        return;
    }
    _ = try self.emit(.{ .op = .check_in_set }, fcn_expr);
    try self.push_expr_lazy(fd.body, rd.primed, false, head);
    try self.run_tasks();
    if (self.aborted) {
        _ = try self.rollback_checked();
        self.rec_defs.items[idx].entry = invalid_pc;
        return;
    }
    _ = try self.emit(.{ .op = .ret_def }, fd.body);
    self.rec_defs.items[idx].entry = entry;
    self.rec_defs.items[idx].code_len = @intCast(self.code.items.len - entry);
    self.rec_defs.items[idx].num_locals = self.max_unit_local;
}

pub fn compile_enabled_act_def(self: *Compiler, idx: u16) error{OutOfMemory}!void {
    assert(idx < self.rec_defs.items.len);
    const act_expr = self.rec_exprs.items[idx];
    const entry = try self.compile_unit_action_mode(act_expr, true);
    if (entry == invalid_pc) {
        self.rec_defs.items[idx].entry = invalid_pc;
        return;
    }
    self.rec_defs.items[idx].entry = entry;
    self.rec_defs.items[idx].code_len = @intCast(self.code.items.len - entry);
    self.rec_defs.items[idx].num_locals = self.max_unit_local;
}

comptime {
    _ = SymId;
}
