//! Compiler fold/card filters, expression ops and captured binds.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const ModelEnv = eval.ModelEnv;
const ir_match = @import("general_ir_match.zig");
const push_expr_children_cap = ir_match.push_expr_children_cap;
const ir_types = @import("general_ir_types.zig");
const Op = ir_types.Op;
const ir_common = @import("general_ir_common.zig");
const fold_bin_op = ir_common.fold_bin_op;
const max_inline_depth = ir_common.max_inline_depth;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const LexBind = ir_comp_ctx.LexBind;
const ir_comp_qfilter = @import("general_ir_comp_qfilter.zig");
const QuantFilterSrc = ir_comp_qfilter.QuantFilterSrc;
const ir_vm = @import("general_ir_vm.zig");
const domain_loop_flag = ir_vm.domain_loop_flag;

pub fn step_fold_filter_pred(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.ff_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.ff_ctxs.items[ci];
    _ = try self.emit(.{ .op = .check_set }, t.node);
    const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = ctx.acc_slot + 1 }, t.node);
    const loop_pc = self.rel_pc();
    const bbase: u32 = @intCast(self.binds.items.len);
    const head = (try self.bind_slot(ctx.sf_name, ctx.sf_bind, ctx.acc_slot + 1)) orelse return;
    self.ff_ctxs.items[ci].ipc = ipc;
    self.ff_ctxs.items[ci].loop_pc = loop_pc;
    self.ff_ctxs.items[ci].bind_base = bbase;
    self.tasks.items[ti].step = 4;
    try self.push_at(.expr, ctx.sf_pred, ctx.sf_env, t.primed, head);
}

pub fn compile_fold_builtin(
    self: *Compiler,
    ti: usize,
    id: stdlib.Fn,
    args: []const NodeId,
) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    const bin_op = fold_bin_op(self.env, args[0]).?;
    const t = self.tasks.items[ti];
    const is_set = id == .fold_set;
    const is_fcn = id == .fold_function;
    if (t.step == 0) {
        if (!is_fcn and try self.try_compile_fold_filter(ti, id, bin_op, args)) return;
        const saved = self.next_local;
        const vbase = self.alloc_locals(3) orelse return;
        const fvar: u32 = if (!is_set and !is_fcn and !t.primed)
            (self.as_cur_var_id(args[2], t.env, t.bind_limit) orelse invalid)
        else
            invalid;
        self.tasks.items[ti].slot = saved;
        self.tasks.items[ti].aux1 = vbase;
        self.tasks.items[ti].aux2 = fvar;
        try self.step_push(ti, 1, t, .{ .kind = .expr, .node = args[1] });
        return;
    }
    const acc_slot: u16 = @intCast(t.aux1);
    const fvar = t.aux2;
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
        if (!is_set and fvar != invalid) {
            _ = try self.emit(.{ .op = .check_cur_fcn, .a = @intCast(fvar) }, t.node);
        }
        const next_step: u16 = if (is_set or fvar != invalid) 3 else 2;
        const next_node = if (!is_set and fvar != invalid) args[3] else args[2];
        self.tasks.items[ti].step = next_step;
        try self.push_child(t, .{ .kind = .expr, .node = next_node });
        return;
    }
    return self.compile_fold_finish(ti, id, bin_op, args);
}

pub fn compile_fold_finish(
    self: *Compiler,
    ti: usize,
    id: stdlib.Fn,
    bin_op: Op,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    assert(t.step >= 2);
    const acc_slot: u16 = @intCast(t.aux1);
    const key_slot: u16 = acc_slot + 1;
    const fun_slot: u16 = acc_slot + 2;
    if (t.step == 2) {
        if (id == .fold_function) {
            _ = try self.emit(.{ .op = .dup }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = fun_slot }, t.node);
        } else {
            _ = try self.emit(.{ .op = .dup }, t.node);
            _ = try self.emit(.{ .op = .domain, .a = 1 }, t.node);
            _ = try self.emit(.{ .op = .pop }, t.node);
            _ = try self.emit(.{ .op = .store_local, .a = fun_slot }, t.node);
            try self.step_push(ti, 3, t, .{ .kind = .expr, .node = args[3] });
            return;
        }
    }
    const is_dom_fold = id == .fold_function;
    if (!is_dom_fold) _ = try self.emit(.{ .op = .check_set }, t.node);
    const ipc = try self.emit(.{
        .op = .iter_push,
        .flags = if (is_dom_fold) domain_loop_flag else 0,
        .a = key_slot,
    }, t.node);
    const loop_pc = self.rel_pc();
    if (id == .fold_set) {
        _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
    } else if (t.aux2 != invalid) {
        _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
        _ = try self.emit(.{ .op = .load_cur_var_idx1, .a = @intCast(t.aux2) }, t.node);
    } else {
        _ = try self.emit(.{ .op = .load_local, .a = fun_slot }, t.node);
        _ = try self.emit(.{ .op = .load_local, .a = key_slot }, t.node);
        _ = try self.emit(.{ .op = .fcn_apply, .a = 1 }, t.node);
    }
    _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
    _ = try self.emit(.{ .op = bin_op, .a = 2 }, t.node);
    _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
    _ = try self.emit(.{ .op = .iter_next, .a = loop_pc }, t.node);
    self.code.items[ipc].b = self.rel_pc();
    _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
    self.release_locals(t.slot);
    _ = self.tasks.pop();
}

pub fn try_compile_card_filter(self: *Compiler, ti: usize, arg: NodeId) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(arg != invalid);
    const t = self.tasks.items[ti];
    const outer = (try self.resolve_quant_filter_src(arg, t)) orelse return self.aborted;
    var inner_opt: ?QuantFilterSrc = null;
    const depth_after = self.inline_depth + @intFromBool(outer.pushed_apply);
    if (depth_after < max_inline_depth) {
        const saved_d = self.inline_depth;
        self.inline_depth = depth_after;
        inner_opt = try self.resolve_quant_filter_src(outer.bound.set_node, .{
            .kind = .expr,
            .node = outer.bound.set_node,
            .env = outer.env,
            .primed = t.primed,
            .bind_limit = outer.bind,
        });
        self.inline_depth = saved_d;
        if (self.aborted) return true;
    }
    const ci: u32 = @intCast(self.cf_ctxs.items.len);
    try self.cf_ctxs.append(self.gpa, .{
        .outer_bound = outer.bound,
        .outer_pred = outer.pred,
        .outer_env = outer.env,
        .outer_bind = outer.bind,
        .has_inner = inner_opt != null,
        .inner_bound = if (inner_opt) |in| in.bound else outer.bound,
        .inner_pred = if (inner_opt) |in| in.pred else invalid,
        .inner_env = if (inner_opt) |in| in.env else invalid,
        .inner_bind = if (inner_opt) |in| in.bind else 0,
    });
    _ = self.tasks.pop();
    if (outer.pushed_apply) {
        self.inline_depth += 1;
        try self.push_task(.{ .kind = .pop_depth });
        try self.push_task(.{ .kind = .pop_binds, .aux1 = outer.apply_bbase });
    }
    if (inner_opt) |in| {
        if (in.pushed_apply) {
            self.inline_depth += 1;
            try self.push_task(.{ .kind = .pop_depth });
            try self.push_task(.{ .kind = .pop_binds, .aux1 = in.apply_bbase });
        }
    }
    try self.push_task(.{
        .kind = .card_filter,
        .node = t.node,
        .primed = t.primed,
        .aux1 = ci,
    });
    return true;
}

pub fn step_card_filter_init(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.cf_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.cf_ctxs.items[ci];
    if (t.step == 0) {
        const saved = self.next_local;
        const vbase = self.alloc_locals(2) orelse return;
        const zero_v = self.env.pool.mk_int(0) catch {
            self.aborted = true;
            return;
        };
        const zci = (try self.intern_const(zero_v)) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = zci }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = vbase }, t.node);
        self.cf_ctxs.items[ci].saved_local = saved;
        self.cf_ctxs.items[ci].acc_slot = vbase;
        self.tasks.items[ti].step = 1;
        try self.push_task(.{
            .kind = .expr,
            .node = if (ctx.has_inner) ctx.inner_bound.set_node else ctx.outer_bound.set_node,
            .env = if (ctx.has_inner) ctx.inner_env else ctx.outer_env,
            .primed = t.primed,
            .bind_limit = if (ctx.has_inner) ctx.inner_bind else ctx.outer_bind,
        });
        return;
    }
    const vslot: u16 = ctx.acc_slot + 1;
    _ = try self.emit(.{ .op = .check_set }, t.node);
    self.cf_ctxs.items[ci].init_pc = try self.emit(
        .{ .op = .iter_push, .flags = 0, .a = vslot },
        t.node,
    );
    self.cf_ctxs.items[ci].body_rel = self.rel_pc();
    const bnd = if (ctx.has_inner) ctx.inner_bound else ctx.outer_bound;
    const bl = if (ctx.has_inner) ctx.inner_bind else ctx.outer_bind;
    const br = (try self.bind_single_bound(bnd, vslot, 0, bl)) orelse return;
    self.cf_ctxs.items[ci].bind_base = br.base;
    self.tasks.items[ti].step = if (ctx.has_inner) 2 else 3;
    try self.push_task(.{
        .kind = .expr,
        .node = if (ctx.has_inner) ctx.inner_pred else ctx.outer_pred,
        .env = if (ctx.has_inner) ctx.inner_env else ctx.outer_env,
        .primed = t.primed,
        .bind_limit = br.head,
    });
}

pub fn step_card_filter(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(t.kind == .card_filter);
    assert(ci < self.cf_ctxs.items.len);
    if (t.step <= 1) return self.step_card_filter_init(ti, ci);
    const ctx = self.cf_ctxs.items[ci];
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    if (t.step == 2) {
        self.cf_ctxs.items[ci].skip_pc1 = try self.emit(.{ .op = .jmp_false }, t.node);
        const vslot: u16 = ctx.acc_slot + 1;
        const br = (try self.bind_single_bound(
            ctx.outer_bound,
            vslot,
            0,
            ctx.outer_bind,
        )) orelse return;
        self.cf_ctxs.items[ci].bind_base = br.base;
        self.tasks.items[ti].step = 3;
        try self.push_at(.expr, ctx.outer_pred, ctx.outer_env, t.primed, br.head);
        return;
    }
    const jskip2 = try self.emit(.{ .op = .jmp_false }, t.node);
    const one_v = self.env.pool.mk_int(1) catch {
        self.aborted = true;
        return;
    };
    const oci = (try self.intern_const(one_v)) orelse return;
    _ = try self.emit(.{ .op = .load_local, .a = ctx.acc_slot }, t.node);
    _ = try self.emit(.{ .op = .load_const, .a = oci }, t.node);
    _ = try self.emit(.{ .op = .add, .a = 2 }, t.node);
    _ = try self.emit(.{ .op = .store_local, .a = ctx.acc_slot }, t.node);
    const skip_rel = self.rel_pc();
    self.code.items[jskip2].a = skip_rel;
    if (ctx.has_inner) self.code.items[ctx.skip_pc1].a = skip_rel;
    _ = try self.emit(.{ .op = .iter_next, .a = ctx.body_rel }, t.node);
    self.code.items[ctx.init_pc].b = self.rel_pc();
    _ = try self.emit(.{ .op = .load_local, .a = ctx.acc_slot }, t.node);
    self.release_locals(ctx.saved_local);
    _ = self.tasks.pop();
}

pub fn expr_op_to_vm(kind: ast.OpKind) ?Op {
    assert(@backingInt(kind) <= std.math.maxInt(u8));
    assert(@sizeOf(Op) == 1);
    return switch (kind) {
        .eq => .eq,
        .ne => .ne,
        .lt => .lt,
        .le => .le,
        .gt => .gt,
        .ge => .ge,
        .add => .add,
        .sub => .sub,
        .mul => .mul,
        .div_floor => .div_floor,
        .mod_op => .mod_op,
        .pow_op => .pow_op,
        .neg => .neg,
        .dot_dot => .dot_dot,
        .not_op => .not_op,
        .in_set => .in_set,
        .not_in_set => .not_in_set,
        .subseteq => .subseteq,
        .cup => .set_cup,
        .cap => .set_cap,
        .set_diff => .set_diff,
        .powerset => .powerset,
        .big_union => .big_union,
        .domain => .domain,
        .seq_cat => .seq_cat,
        .fcn_single => .fcn_single,
        .fcn_combine => .fcn_combine,
        .cross => .cross,
        .fcn_set => .fcn_set,
        .tuple => .mk_tuple,
        .set_enum => .mk_set,
        else => null,
    };
}

pub fn try_compile_expr_in_set(
    self: *Compiler,
    ti: usize,
    args: []const NodeId,
    is_not_in: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(args.len == 2);
    const t = self.tasks.items[ti];
    if (self.resolve_in_filter(args[1], t.env, t.bind_limit)) |fl| {
        try self.compile_in_filter(ti, args[0], fl, is_not_in);
        return true;
    }
    if (t.step == 0 and try self.try_compile_in_apply_filter(ti, args[0], args[1], is_not_in)) {
        return true;
    }
    if (t.step == 0 and !t.primed and try self.try_compile_in_small_set_lit(
        ti,
        args[1],
        is_not_in,
    )) return true;
    return t.step == 0 and !t.primed and self.try_compile_in_bin_set(ti, args[1], is_not_in);
}

pub fn compile_expr_op(
    self: *Compiler,
    ti: usize,
    kind: ast.OpKind,
    args: []const NodeId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.node != invalid);
    assert(t.kind == .expr);
    assert(self.env.node(t.node) == .op);
    switch (kind) {
        .and_op, .conj_list => return self.compile_short_circuit(ti, args, true),
        .or_op, .disj_list => return self.compile_short_circuit(ti, args, false),
        .imp => return self.compile_implies(ti, args),
        .prime => {
            if (t.primed or !self.allow_nxt_reads) {
                self.aborted = true;
                return;
            }
            self.tasks.items[ti].node = args[0];
            self.tasks.items[ti].primed = true;
            return;
        },
        .unchanged => return self.compile_expr_unchanged(ti, args[0]),
        .box_act => return self.compile_expr_sub_act(ti, args[0], args[1], true),
        .angle_act => return self.compile_expr_sub_act(ti, args[0], args[1], false),
        .enabled => return self.compile_expr_enabled(ti, args),
        .in_set, .not_in_set => {
            if (try self.try_compile_expr_in_set(ti, args, kind == .not_in_set)) return;
        },
        .subseteq => {
            if (try self.try_compile_set_enum_subseteq(ti, args[0], args[1])) return;
        },
        .eq, .ne => {
            if (t.step == 0 and !t.primed) {
                if (try self.try_compile_set_empty_cmp(ti, args[0], args[1], kind == .eq)) {
                    return;
                }
                if (kind == .eq) {
                    if (try self.try_compile_eq_nxt_var_except1(ti, args[0], args[1])) return;
                    if (try self.try_compile_eq_fcn_except1(ti, args[0], args[1])) return;
                }
            }
        },
        .eqv => return self.compile_simple_op(ti, .eqv, args),
        else => {},
    }
    const vm_op = expr_op_to_vm(kind) orelse {
        self.aborted = true;
        return;
    };
    try self.compile_simple_op(ti, vm_op, args);
}

pub const CapturedBinds = struct {
    count: u8 = 0,
    names: [4]StrId = @splat(invalid),
    binds: [4]LexBind = undefined,
};

const CapFrame = struct {
    node: NodeId,
    restore_sh: u8 = 0,
};

pub fn is_shadowed(shadows: []const StrId, nm: StrId) bool {
    assert(nm != invalid);
    for (shadows) |s| if (s == nm) return true;
    return false;
}

pub fn push_cap_bound_names(
    env: *const ModelEnv,
    shadows: *[64]StrId,
    sh_len: *u8,
    b: ast.Bound,
) bool {
    assert(sh_len.* <= shadows.len);
    const names = env.str_ids(b.names);
    if (@as(usize, sh_len.*) + names.len > shadows.len) return false;
    for (names) |nm| {
        shadows[sh_len.*] = nm;
        sh_len.* += 1;
    }
    return true;
}

pub fn push_cap_bounds_slice(
    env: *const ModelEnv,
    stack: *[128]CapFrame,
    sp: *usize,
    shadows: *[64]StrId,
    sh_len: *u8,
    bs: []const ast.Bound,
    body: NodeId,
) bool {
    assert(sp.* <= stack.len);
    assert(body != invalid);
    if (sp.* + bs.len + 2 > stack.len) return false;
    for (bs) |b| {
        if (b.set_node != invalid) {
            stack[sp.*] = .{ .node = b.set_node };
            sp.* += 1;
        }
    }
    const saved = sh_len.*;
    for (bs) |b| if (!push_cap_bound_names(env, shadows, sh_len, b)) return false;
    stack[sp.*] = .{ .node = invalid, .restore_sh = saved };
    stack[sp.* + 1] = .{ .node = body };
    sp.* += 2;
    return true;
}

pub fn push_cap_children(
    env: *const ModelEnv,
    stack: *[128]CapFrame,
    sp: *usize,
    shadows: *[64]StrId,
    sh_len: *u8,
    nid: NodeId,
) bool {
    assert(sp.* <= stack.len);
    assert(nid != invalid);
    const br: ast.RangeSlice, const body: NodeId = switch (env.node(nid)) {
        .quant => |q| .{ q.bounds, q.body },
        .set_map => |sm| .{ sm.bounds, sm.elem },
        .fcn_def => |fd| .{ fd.bounds, fd.body },
        .choose => |c| return push_cap_bounds_slice(
            env,
            stack,
            sp,
            shadows,
            sh_len,
            &.{c.bound},
            c.body,
        ),
        .set_filter => |sf| return push_cap_bounds_slice(
            env,
            stack,
            sp,
            shadows,
            sh_len,
            &.{sf.bound},
            sf.pred,
        ),
        .lambda => |lb| return push_cap_lambda(env, stack, sp, shadows, sh_len, lb),
        .let_in => |l| return push_cap_let(env, stack, sp, shadows, sh_len, l),
        else => {
            var tmp: [128]NodeId = undefined;
            var tsp: usize = 0;
            if (!push_expr_children_cap(env, &tmp, &tsp, nid)) return false;
            if (sp.* + tsp > stack.len) return false;
            for (tmp[0..tsp]) |c| {
                stack[sp.*] = .{ .node = c };
                sp.* += 1;
            }
            return true;
        },
    };
    const bs = AstStore.get_slice(ast.Bound, &env.store.bounds, br);
    return push_cap_bounds_slice(env, stack, sp, shadows, sh_len, bs, body);
}

pub fn push_cap_lambda(
    env: *const ModelEnv,
    stack: *[128]CapFrame,
    sp: *usize,
    shadows: *[64]StrId,
    sh_len: *u8,
    lb: @FieldType(ast.Expr, "lambda"),
) bool {
    assert(sp.* <= stack.len);
    assert(lb.body != invalid);
    const prms = ast.AstStore.get_slice(ast.Param, &env.store.params, lb.params);
    if (sp.* + 2 > stack.len or @as(usize, sh_len.*) + prms.len > shadows.len) return false;
    const saved = sh_len.*;
    for (prms) |pr| {
        shadows[sh_len.*] = pr.name;
        sh_len.* += 1;
    }
    stack[sp.*] = .{ .node = invalid, .restore_sh = saved };
    sp.* += 1;
    stack[sp.*] = .{ .node = lb.body };
    sp.* += 1;
    return true;
}

pub fn push_cap_let(
    env: *const ModelEnv,
    stack: *[128]CapFrame,
    sp: *usize,
    shadows: *[64]StrId,
    sh_len: *u8,
    l: @FieldType(ast.Expr, "let_in"),
) bool {
    assert(sp.* <= stack.len);
    assert(l.body != invalid);
    if (l.insts.len > 0) return false;
    const dids = AstStore.get_slice(DefId, &env.store.def_ids, l.defs);
    if (sp.* + dids.len + 2 > stack.len) return false;
    const saved = sh_len.*;
    for (dids) |did| {
        if (env.def_params(did).len > 0) return false;
        if (sh_len.* >= shadows.len) return false;
        shadows[sh_len.*] = env.def_of(did).name;
        sh_len.* += 1;
    }
    stack[sp.*] = .{ .node = invalid, .restore_sh = saved };
    sp.* += 1;
    stack[sp.*] = .{ .node = l.body };
    sp.* += 1;
    for (dids) |did| {
        const db = env.def_of(did).body;
        if (db == invalid) return false;
        stack[sp.*] = .{ .node = db };
        sp.* += 1;
    }
    return true;
}

pub fn collect_captured_binds(
    self: *const Compiler,
    root: NodeId,
    bind_limit: u16,
    max_caps: u8,
    skip_name: StrId,
) ?CapturedBinds {
    assert(root != invalid);
    assert(max_caps <= 4);
    var out: CapturedBinds = .{};
    if (bind_limit == 0) return out;
    var stack: [128]CapFrame = undefined;
    var shadows: [64]StrId = undefined;
    var sh_len: u8 = 0;
    var sp: usize = 1;
    stack[0] = .{ .node = root };
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const fr = stack[sp];
        if (fr.node == invalid) {
            sh_len = fr.restore_sh;
            continue;
        }
        const nm: StrId = switch (self.env.node(fr.node)) {
            .ident => |i| if (i.module_alias == invalid) i.name else invalid,
            .apply => |a| if (a.module_alias == invalid) a.op_name else invalid,
            else => invalid,
        };
        if (nm != invalid and nm != skip_name and !is_shadowed(shadows[0..sh_len], nm)) {
            if (self.lookup_bind(nm, bind_limit)) |lb| {
                if (lb.kind != .slot and lb.kind != .const_val and lb.kind != .thunk) {
                    return null;
                }
                var dup = false;
                for (out.names[0..out.count]) |ex| if (ex == nm) {
                    dup = true;
                    break;
                };
                if (!dup) {
                    if (out.count >= max_caps) return null;
                    out.names[out.count] = nm;
                    out.binds[out.count] = lb;
                    out.count += 1;
                }
            }
        }
        if (!push_cap_children(self.env, &stack, &sp, &shadows, &sh_len, fr.node)) return null;
    }
    return if (sp == 0) out else null;
}
