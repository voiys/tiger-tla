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

fn has_memo_worthy_body(self: *const Compiler, root: ExprId) bool {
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
            .fcn_def,
            .let_bind,
            .set_filter,
            .set_map,
            .record_set,
            .quant_all,
            .quant_ex,
            .choose,
            => return true,
            .if_expr => push_expr_small(&stk, &sp, &.{ ci.a[e], ci.b[e], ci.c[e] }),
            .op, .builtin_call => {
                if (ci.tags[e] == .builtin_call) {
                    const bi = ci.a[e];
                    if (bi < stdlib.table.len) switch (stdlib.table[bi].info.id) {
                        .fold_set,
                        .fold_function,
                        .fold_function_on_set,
                        .map_then_fold_set,
                        => return true,
                        else => {},
                    };
                }
                push_expr_small(&stk, &sp, ci.ids_slice(ci.b[e], ci.c[e]));
            },
            .record => {
                for (ci.fields_slice(ci.a[e], ci.b[e])) |f| {
                    push_expr_small(&stk, &sp, &.{f.expr});
                }
            },
            .apply_expr, .fcn_apply => {
                push_expr_small(&stk, &sp, &.{ci.a[e]});
                push_expr_small(&stk, &sp, ci.ids_slice(ci.b[e], ci.c[e]));
            },
            .field_get, .tuple_proj => push_expr_small(&stk, &sp, &.{ci.a[e]}),
            .op_call => {
                const sinfo = ci.syms[ci.a[e]];
                if (def_hops < 4 and sinfo.def_idx != invalid and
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
    const btag = self.tag_of(body);
    return btag == .fcn_def or btag == .let_bind or
        ((btag == .if_expr or btag == .op_call or btag == .record) and
            has_memo_worthy_body(self, body));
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

fn is_param_memo_worthy(self: *const Compiler, def: core_ir.CoreDef) bool {
    if (def.level == 1) {
        // Keep set-valued aliases inlined so quantifier-filter fusion and tuple-proj folding fire.
        switch (self.tag_of(def.body)) {
            .set_filter, .set_map, .fcn_def, .op => return false,
            else => {},
        }
    }
    return has_memo_worthy_body(self, def.body);
}

pub fn try_compile_def_special(
    self: *Compiler,
    def_idx: u32,
    args: []const ExprId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(def_idx < self.model.defs.len);
    const def = self.def_of(def_idx);
    const params = self.def_params(def_idx);
    if (params.len != args.len or params.len > 8 or def.impure) return false;
    if (def.is_recursive) {
        if (!t.primed and def.level == 0 and params.len >= 1 and params.len <= 4 and
            rec_args_ok(self, def, params, args, t.bind_limit))
        {
            if (try emit_call_def_with_args(self, def_idx, args, true, t)) return true;
        }
        if (self.tasks.items.len > 0 and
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
    if (params.len >= 1 and !t.primed and def.level == 0 and
        is_param_memo_worthy(self, def) and rec_args_ok(self, def, params, args, t.bind_limit))
    {
        return emit_call_def_with_args(self, def_idx, args, false, t);
    }
    return false;
}

fn arg_safe_cbv(self: *const Compiler, arg: ExprId, bl0: u16) bool {
    const ci = self.ir();
    assert(arg < ci.tags.len);
    if (ci.meta[arg].flags.may_error) return false;
    var cur_b = bl0;
    var hops: u16 = 0;
    while (cur_b != 0 and hops < 128) : (hops += 1) {
        const b = self.binds.items[cur_b - 1];
        cur_b = b.prev;
        if (b.kind == .thunk and self.expr_refs_sym(arg, b.sym)) return false;
    }
    return true;
}

fn is_eager_strict_op(op: core_ir.CoreOp) bool {
    return switch (op) {
        .eq, .ne, .lt, .le, .gt, .ge, .add, .sub, .mul, .div_floor, .mod_op, .pow_op => true,
        .in_set, .not_in_set, .subseteq, .cup, .cap, .set_diff, .dot_dot, .neg => true,
        .not_op, .powerset, .big_union, .domain, .tuple, .set_enum, .fcn_set, .cross => true,
        else => false,
    };
}

fn push_strict_args(
    ci: *const core_ir.CoreIr,
    args: []const ExprId,
    stk: *[64]ExprId,
    sp: *usize,
) void {
    for (args) |a| {
        if (sp.* < stk.len) {
            stk[sp.*] = a;
            sp.* += 1;
        }
        if (ci.meta[a].flags.may_error) break;
    }
}

fn push_strict_one(stk: *[64]ExprId, sp: *usize, id: ExprId) void {
    assert(sp.* <= stk.len);
    if (sp.* < stk.len) {
        stk[sp.*] = id;
        sp.* += 1;
    }
}

fn push_strict_children(
    ci: *const core_ir.CoreIr,
    e: ExprId,
    sym: SymId,
    stk: *[64]ExprId,
    sp: *usize,
) void {
    assert(e < ci.tags.len);
    switch (ci.tags[e]) {
        .field_get, .tuple_proj => push_strict_one(stk, sp, ci.a[e]),
        .fcn_apply => {
            push_strict_one(stk, sp, ci.a[e]);
            if (!ci.meta[ci.a[e]].flags.may_error) {
                push_strict_args(ci, ci.ids_slice(ci.b[e], ci.c[e]), stk, sp);
            }
        },
        .quant_all, .quant_ex, .set_filter, .set_map, .choose => push_strict_one(stk, sp, ci.b[e]),
        .if_expr => push_strict_one(stk, sp, ci.a[e]),
        .fcn_def => push_strict_one(stk, sp, ci.fcn_defs[ci.a[e]].set_expr),
        .record, .record_set => {
            for (ci.fields_slice(ci.a[e], ci.b[e])) |f| {
                push_strict_one(stk, sp, f.expr);
                if (ci.meta[f.expr].flags.may_error) break;
            }
        },
        .builtin_call => {
            const bi = ci.a[e];
            if (bi < stdlib.table.len and stdlib.table[bi].info.kind == .pure) {
                push_strict_args(ci, ci.ids_slice(ci.b[e], ci.c[e]), stk, sp);
            }
        },
        .let_bind => if (ci.a[e] != sym and !ci.meta[ci.b[e]].flags.may_error) {
            push_strict_one(stk, sp, ci.c[e]);
        },
        .op => {
            const op = ci.op_of(e);
            const oa = ci.ids_slice(ci.b[e], ci.c[e]);
            if (op == .and_ or op == .or_ or op == .imp) {
                if (oa.len > 0) push_strict_one(stk, sp, oa[0]);
            } else if (is_eager_strict_op(op)) push_strict_args(ci, oa, stk, sp);
        },
        else => {},
    }
}

fn param_is_strict(self: *const Compiler, root: ExprId, sym: SymId) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    var stk: [64]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        if (ci.tags[e] == .local_ref) {
            if (ci.a[e] == sym) return true;
        } else push_strict_children(ci, e, sym, &stk, &sp);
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
