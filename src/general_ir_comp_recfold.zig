//! Compiler LET caches and recursive set fold lowering.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const DefId = ast.DefId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const none = value.none;
const ir_match = @import("general_ir_match.zig");
const stdlib = @import("stdlib.zig");
const is_vm_pure_builtin = ir_match.is_vm_pure_builtin;
const RecSetExtrema = ir_match.RecSetExtrema(Op);
const fcn_is_self_recursive = ir_match.fcn_is_self_recursive;
const ir_types = @import("general_ir_types.zig");
const invalid_u16 = ir_types.invalid_u16;
const Op = ir_types.Op;
const ir_common = @import("general_ir_common.zig");
const fold_ast_bin_op = ir_common.fold_ast_bin_op;
const fold_bin_op_name = ir_common.fold_bin_op_name;
const match_rec_def_set_fold = ir_common.match_rec_def_set_fold;
const match_rec_set_fold = ir_common.match_rec_set_fold;
const max_inline_depth = ir_common.max_inline_depth;
const max_rec_defs = ir_common.max_rec_defs;
const max_unit_locals = ir_common.max_unit_locals;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_comp_capture = @import("general_ir_comp_capture.zig");
const CapturedBinds = ir_comp_capture.CapturedBinds;
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const RecSetFoldCtx = ir_comp_ctx.RecSetFoldCtx;
const Task = ir_comp_ctx.Task;

pub fn step_emit_let_thunks(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const bbase: usize = t.aux1;
    const bend: usize = t.aux2;
    const pbase: usize = t.aux3;
    assert(bbase <= bend);
    assert(bend <= self.binds.items.len);
    assert(pbase <= self.thunk_patches.items.len);
    const patches = self.thunk_patches.items[pbase..];
    for (self.binds.items[bbase..bend], bbase..) |b, bi| {
        if (b.cache_slot == invalid_u16 or b.val != none) continue;
        var used = false;
        for (patches) |p| {
            if (p.slot == b.cache_slot) {
                used = true;
                break;
            }
        }
        if (!used) continue;
        if (t.step == 0) {
            const jpc = try self.emit(.{ .op = .jmp }, t.node);
            self.tasks.items[ti].aux4 = jpc;
            self.tasks.items[ti].step = 1;
        }
        const next_l = @max(self.next_local, self.max_unit_local);
        if (@as(usize, next_l) + self.top_local_len() > max_unit_locals) {
            self.aborted = true;
            return;
        }
        self.next_local = next_l;
        self.binds.items[bi].val = self.rel_pc();
        try self.push_task(.{
            .kind = .finish_thunk_ret,
            .node = t.node,
            .slot = b.cache_slot,
        });
        try self.push_expr_lazy(b.node, b.env, false, false, b.bind_base);
        return;
    }
    if (t.step == 1) {
        self.code.items[t.aux4].a = self.rel_pc();
        var write_idx: usize = pbase;
        for (self.thunk_patches.items[pbase..]) |p| {
            var matched = false;
            for (self.binds.items[bbase..bend]) |b| {
                if (b.cache_slot == p.slot) {
                    assert(b.val != none);
                    self.code.items[p.pc].b = @intCast(b.val);
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                self.thunk_patches.items[write_idx] = p;
                write_idx += 1;
            }
        }
        self.thunk_patches.shrinkRetainingCapacity(write_idx);
    }
    _ = self.tasks.pop();
}

pub fn is_always_eager_let(self: *const Compiler, node: NodeId, env_id: u32) bool {
    assert(node != invalid);
    assert(env_id < self.env.cells.items.len);
    assert(self.env.store.nodes.items.len > 0);
    return switch (self.env.node(node)) {
        .set_filter, .set_map, .choose, .quant, .let_in => true,
        .if_expr, .case_expr, .int_lit, .bool_lit, .str_lit => true,
        .apply => |a| blk: {
            const info = stdlib.find(self.env.strings.get(a.op_name)) orelse break :blk true;
            break :blk switch (info.id) {
                .fold_set, .fold_function, .fold_function_on_set, .sort_seq => true,
                else => false,
            };
        },
        .op => |o| switch (o.kind) {
            .cup, .cap, .set_diff, .big_union, .seq_cat => true,
            .fcn_combine, .tuple, .set_enum => true,
            else => false,
        },
        else => false,
    };
}

pub fn is_let_cache_worthy(self: *const Compiler, node: NodeId, env: u32, is_let: bool) bool {
    assert(node != invalid);
    assert(env < self.env.cells.items.len);
    return switch (self.env.node(node)) {
        .set_filter, .set_map, .choose, .quant, .let_in, .if_expr, .case_expr => true,
        .fcn_apply => is_let,
        .ident => |id| blk: {
            if (!is_let) break :blk false;
            const res = self.env.resolve_ref(id.name, id.module_alias, env, &.{}) catch
                break :blk false;
            if (res.kind != .sym or res.sym.kind != .def) break :blk false;
            const d = self.env.def_of(res.sym.id);
            break :blk d.body != invalid and self.env.def_params(res.sym.id).len == 0;
        },
        .apply => |a| blk: {
            const info = stdlib.find(self.env.strings.get(a.op_name)) orelse break :blk true;
            if (is_let) break :blk true;
            break :blk switch (info.id) {
                .fold_set, .fold_function, .fold_function_on_set, .sort_seq => true,
                else => false,
            };
        },
        .op => |o| switch (o.kind) {
            .cup, .cap, .set_diff, .big_union, .powerset, .seq_cat, .fcn_combine => true,
            .set_enum => o.args.len >= 2,
            else => false,
        },
        else => false,
    };
}

pub fn alloc_let_caches(
    self: *Compiler,
    bbase: u32,
    span: NodeId,
    is_let: bool,
) error{OutOfMemory}!?u16 {
    assert(bbase <= self.binds.items.len);
    assert(span != invalid);
    const slice = self.binds.items[bbase..];
    const n_chk: usize = @min(slice.len, 32);
    var count: u16 = 0;
    for (slice[0..n_chk], 0..) |b, idx| {
        if (b.kind != .thunk or !self.is_let_cache_worthy(b.node, b.env, is_let)) continue;
        if (!try self.expr_is_pure_guard(b.node, b.env, b.bind_base)) continue;
        self.binds.items[bbase + idx].cache_slot = 0;
        count += 1;
    }
    if (count == 0) return null;
    if (@as(usize, self.next_local) + count + self.top_local_len() > max_unit_locals) {
        for (self.binds.items[bbase..][0..n_chk]) |*b| b.cache_slot = invalid_u16;
        return null;
    }
    const cbase = self.alloc_locals(count).?;
    var off: u16 = 0;
    for (self.binds.items[bbase..][0..n_chk]) |*b| {
        if (b.cache_slot == invalid_u16) continue;
        b.cache_slot = cbase + off;
        off += 1;
    }
    assert(off == count);
    _ = try self.emit(.{ .op = .clear_locals, .a = cbase, .b = count }, span);
    return cbase;
}

pub fn try_compile_rec_fcn_let(
    self: *Compiler,
    ti: usize,
    defs_r: ast.RangeSlice,
    body: NodeId,
    is_action: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const t = self.tasks.items[ti];
    if (defs_r.len != 1 or t.env >= self.env.cells_frozen or
        self.rec_defs.items.len >= max_rec_defs) return false;
    if (t.primed and (is_action or !self.allow_nxt_reads)) return false;
    const did = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r)[0];
    const d = self.env.def_of(did);
    if (self.env.def_params(did).len != 0 or d.body == invalid) return false;
    const fd = switch (self.env.node(d.body)) {
        .fcn_def => |f| f,
        else => return false,
    };
    if (!fcn_is_self_recursive(self.env, fd) or fd.bounds.len != 1) return false;
    const b = AstStore.get_slice(ast.Bound, &self.env.store.bounds, fd.bounds)[0];
    if (b.is_tuple or b.names.len != 1 or b.set_node == invalid) return false;
    const caps = self.collect_captured_binds(d.body, t.bind_limit, 3, d.name) orelse {
        return false;
    };
    if (t.primed and caps.count > 0) return false;
    var pnames: [4]StrId = @splat(invalid);
    for (0..caps.count) |k| pnames[k] = caps.names[k];
    pnames[caps.count] = self.env.str_ids(b.names)[0];
    const rec_idx: u16 = @intCast(self.rec_defs.items.len);
    try self.rec_defs.append(self.gpa, .{
        .kind = .rec_fcn,
        .node = d.body,
        .env = t.env,
        .arity = caps.count + 1,
        .is_recursive = true,
        .primed = t.primed,
        .rec_fcn_name = d.name,
        .param_names = pnames,
    });
    try self.emit_rec_fcn_let_tasks(t, d.name, rec_idx, caps, body, is_action);
    return true;
}

pub fn emit_rec_fcn_let_tasks(
    self: *Compiler,
    t: Task,
    name: StrId,
    rec_idx: u16,
    caps: CapturedBinds,
    body: NodeId,
    is_action: bool,
) error{OutOfMemory}!void {
    assert(name != invalid);
    assert(body != invalid);
    const saved = self.next_local;
    const cap_base: u16 = if (caps.count > 0)
        (self.alloc_locals(caps.count) orelse return)
    else
        saved;
    const bbase: u32 = @intCast(self.binds.items.len);
    const head = (try self.push_bind(.{
        .name = name,
        .kind = .rec_fcn,
        .prev = t.bind_limit,
        .def_id = rec_idx,
        .slot = cap_base,
        .aux = caps.count,
    })) orelse return;
    self.inline_depth += 1;
    _ = self.tasks.pop();
    try self.push_task(.{ .kind = .pop_depth });
    try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
    if (caps.count > 0) try self.push_task(.{ .kind = .pop_local, .slot = saved });
    try self.push_child(t, .{
        .kind = if (is_action) .action else .expr,
        .node = body,
        .bind_limit = head,
    });
    var k: usize = caps.count;
    while (k > 0) {
        k -= 1;
        try self.push_task(.{
            .kind = .emit_store_local,
            .node = t.node,
            .slot = cap_base + @as(u16, @intCast(k)),
        });
        if (!(try self.push_captured_eval_task(caps.binds[k], t.node))) {
            self.aborted = true;
            return;
        }
    }
}

pub fn compile_rec_set_extrema(
    self: *Compiler,
    ti: usize,
    ex: RecSetExtrema,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    assert(ex.set_node != invalid);
    assert(ex.base_node != invalid);
    if (t.step == 0) {
        const saved = self.next_local;
        const vbase = self.alloc_locals(2) orelse return;
        self.tasks.items[ti].slot = saved;
        self.tasks.items[ti].aux1 = vbase;
        try self.step_push(ti, 1, t, .{ .kind = .expr, .node = ex.base_node });
        return;
    }
    const acc_slot: u16 = @intCast(t.aux1);
    const elem_slot: u16 = acc_slot + 1;
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
        try self.step_push(ti, 2, t, .{ .kind = .expr, .node = ex.set_node });
        return;
    }
    _ = try self.emit(.{ .op = .check_set }, t.node);
    const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = elem_slot }, t.node);
    const loop_pc = self.rel_pc();
    _ = try self.emit(.{ .op = .load_local, .a = elem_slot }, t.node);
    _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
    _ = try self.emit(.{ .op = ex.cmp_op }, t.node);
    const jskip = try self.emit(.{ .op = .jmp_false }, t.node);
    _ = try self.emit(.{ .op = .load_local, .a = elem_slot }, t.node);
    _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, t.node);
    self.code.items[jskip].a = self.rel_pc();
    _ = try self.emit(.{ .op = .iter_next, .a = loop_pc }, t.node);
    self.code.items[ipc].b = self.rel_pc();
    _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, t.node);
    self.release_locals(t.slot);
    _ = self.tasks.pop();
}

const FoldCombiner = struct {
    is_builtin: bool,
    op: Op = .add,
    builtin: stdlib.Fn = .plus,
};

pub fn resolve_fold_combiner(
    self: *const Compiler,
    comb_node: NodeId,
    env: u32,
    bl: u16,
) ?FoldCombiner {
    assert(comb_node != invalid);
    assert(env < self.env.cells.items.len);
    switch (self.env.node(comb_node)) {
        .op => |o| {
            const bin_op = fold_ast_bin_op(o.kind) orelse return null;
            return .{ .is_builtin = false, .op = bin_op };
        },
        .apply => |a| {
            if (a.module_alias == invalid) {
                if (self.lookup_bind(a.op_name, bl)) |lb| {
                    if (lb.kind == .op_bin) {
                        return .{ .is_builtin = false, .op = @fromBackingInt(lb.aux) };
                    }
                    return null;
                }
            }
            const res = self.env.resolve_ref(a.op_name, a.module_alias, env, &.{}) catch {
                if (a.module_alias == invalid) {
                    if (fold_bin_op_name(self.env, a.op_name)) |bin_op| {
                        return .{ .is_builtin = false, .op = bin_op };
                    }
                }
                return null;
            };
            if (res.kind == .builtin) {
                const info = stdlib.table[res.builtin].info;
                if (info.arity == 2 and is_vm_pure_builtin(info)) {
                    return .{ .is_builtin = true, .builtin = info.id };
                }
                return null;
            }
            if (res.kind != .sym or res.sym.kind != .def) return null;
            const ov = self.env.def_over.get(res.sym.id) orelse return null;
            if (!self.env.override_applies(
                ov,
                self.env.scope_of(env),
                a.module_alias != invalid,
            )) return null;
            if (ov.builtin == invalid) return null;
            const info = stdlib.table[ov.builtin].info;
            if (info.arity == 2 and is_vm_pure_builtin(info)) {
                return .{ .is_builtin = true, .builtin = info.id };
            }
            return null;
        },
        else => return null,
    }
}

pub fn try_compile_rec_set_fold(
    self: *Compiler,
    ti: usize,
    defs_r: ast.RangeSlice,
    body: NodeId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(body != invalid);
    const rf = match_rec_set_fold(self.env, defs_r, body) orelse return false;
    const t = self.tasks.items[ti];
    const comb = self.resolve_fold_combiner(rf.comb_node, t.env, t.bind_limit) orelse
        return false;
    const ci: u32 = @intCast(self.rf_ctxs.items.len);
    try self.rf_ctxs.append(self.gpa, .{
        .is_def_fold = false,
        .acc_first = rf.acc_first,
        .comb_is_builtin = comb.is_builtin,
        .comb_op = comb.op,
        .comb_builtin = comb.builtin,
        .set_node = rf.set_node,
        .base_node = rf.base_node,
        .call_env = t.env,
        .call_bl = t.bind_limit,
        .primed = t.primed,
    });
    self.tasks.items[ti] = t.child(.{ .kind = .rec_set_fold, .node = t.node, .aux1 = ci });
    return true;
}

pub fn try_compile_rec_def_set_fold(
    self: *Compiler,
    d: DefId,
    scope: u32,
    args: []const NodeId,
    t: Task,
) error{OutOfMemory}!bool {
    assert(d < self.env.store.defs.items.len);
    assert(scope < self.env.scopes.items.len);
    assert(!t.primed);
    assert(self.tasks.items.len > 0);
    if (self.inline_depth >= max_inline_depth) return false;
    const rd = match_rec_def_set_fold(self.env, d) orelse return false;
    const def_env = self.env.scopes.items[scope].root;
    const comb = self.resolve_fold_combiner(rd.comb_node, def_env, 0) orelse return false;
    const prms = self.env.def_params(d);
    assert(prms.len == args.len);
    assert(rd.set_idx < prms.len);
    const saved = self.next_local;
    const s0 = self.alloc_locals(4) orelse return false;
    const bbase: u32 = @intCast(self.binds.items.len);
    var head: u16 = 0;
    for (prms, args, 0..) |p, a, k| {
        if (k == rd.set_idx) continue;
        head = (try self.push_bind(.{
            .name = p.name,
            .kind = .thunk,
            .prev = head,
            .node = a,
            .env = t.env,
            .bind_base = t.bind_limit,
        })) orelse {
            self.binds.shrinkRetainingCapacity(bbase);
            self.release_locals(saved);
            return false;
        };
    }
    const ci: u32 = @intCast(self.rf_ctxs.items.len);
    try self.rf_ctxs.append(self.gpa, .{
        .is_def_fold = true,
        .comb_is_builtin = comb.is_builtin,
        .comb_op = comb.op,
        .comb_builtin = comb.builtin,
        .set_node = args[rd.set_idx],
        .base_node = rd.base_node,
        .item_node = rd.item_node,
        .x_name = rd.x_name,
        .call_env = t.env,
        .call_bl = t.bind_limit,
        .def_env = def_env,
        .saved_local = saved,
        .slot0 = s0,
        .bind_base = bbase,
        .param_head = head,
    });
    self.inline_depth += 1;
    const ti = self.tasks.items.len - 1;
    self.tasks.items[ti] = t.child(.{
        .kind = .rec_set_fold,
        .node = t.node,
        .primed = false,
        .aux1 = ci,
    });
    return true;
}

pub fn emit_rec_fold_comb(
    self: *Compiler,
    ctx: RecSetFoldCtx,
    span: NodeId,
) error{OutOfMemory}!void {
    assert(span != invalid);
    assert(self.code.items.len == self.spans.items.len);
    if (ctx.comb_is_builtin) {
        _ = try self.emit_ab(.call_builtin, @backingInt(ctx.comb_builtin), 2, span);
    } else {
        _ = try self.emit(.{ .op = ctx.comb_op, .a = 2 }, span);
    }
}

pub fn step_rec_set_fold(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci: usize = t.aux1;
    assert(ci < self.rf_ctxs.items.len);
    const ctx = self.rf_ctxs.items[ci];
    if (ctx.is_def_fold) return self.step_rec_def_fold(ti, ci);
    if (t.step == 0) {
        const saved = self.next_local;
        const s0 = self.alloc_locals(3) orelse return;
        self.rf_ctxs.items[ci].saved_local = saved;
        self.rf_ctxs.items[ci].slot0 = s0;
        self.tasks.items[ti].step = 1;
        try self.push_at(.expr, ctx.set_node, ctx.call_env, ctx.primed, ctx.call_bl);
        return;
    }
    const flag_slot = ctx.slot0;
    const acc_slot = ctx.slot0 + 1;
    const elem_slot = ctx.slot0 + 2;
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .check_set }, t.node);
        const ipc = try self.emit(
            .{ .op = .seq_iter_push, .flags = 5, .a = elem_slot },
            t.node,
        );
        const c_true = (try self.intern_const(value.true_id)) orelse return;
        const c_false = (try self.intern_const(value.false_id)) orelse return;
        _ = try self.emit(.{ .op = .load_const, .a = c_true }, t.node);
        const j_base = try self.emit(.{ .op = .jmp }, t.node);
        self.code.items[ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .load_const, .a = c_false }, t.node);
        self.code.items[j_base].a = self.rel_pc();
        _ = try self.emit(.{ .op = .store_local, .a = flag_slot }, t.node);
        self.tasks.items[ti].step = 2;
        try self.push_at(.expr, ctx.base_node, ctx.call_env, ctx.primed, ctx.call_bl);
        return;
    }
    _ = try self.emit_loc(.store_local, acc_slot, t.node);
    _ = try self.emit_loc(.load_local, flag_slot, t.node);
    const j_done = try self.emit_op(.jmp_false, t.node);
    const loop_pc = self.rel_pc();
    _ = try self.emit_loc(.load_local, if (ctx.acc_first) acc_slot else elem_slot, t.node);
    _ = try self.emit_loc(.load_local, if (ctx.acc_first) elem_slot else acc_slot, t.node);
    try self.emit_rec_fold_comb(ctx, t.node);
    _ = try self.emit_loc(.store_local, acc_slot, t.node);
    _ = try self.emit_loc(.iter_next, loop_pc, t.node);
    self.patch_a(j_done);
    _ = try self.emit_loc(.load_local, acc_slot, t.node);
    self.pop_ctx_task(&self.rf_ctxs, ci, ctx.saved_local);
}

pub fn step_rec_def_fold(self: *Compiler, ti: usize, ci: usize) error{OutOfMemory}!void {
    assert(ti < self.tasks.items.len);
    assert(ci < self.rf_ctxs.items.len);
    const t = self.tasks.items[ti];
    const ctx = self.rf_ctxs.items[ci];
    const vec_slot = ctx.slot0;
    const x_slot = ctx.slot0 + 3;
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_at(.expr, ctx.set_node, ctx.call_env, false, ctx.call_bl);
        return;
    }
    if (t.step == 1) {
        _ = try self.emit(.{ .op = .check_set }, t.node);
        _ = try self.emit(.{ .op = .build_begin, .flags = 3 }, t.node);
        const ipc = try self.emit(.{ .op = .iter_push, .flags = 0, .a = x_slot }, t.node);
        const loop_pc = self.rel_pc();
        const xb: u32 = @intCast(self.binds.items.len);
        const xhead = (try self.bind_slot(ctx.x_name, ctx.param_head, x_slot)) orelse return;
        self.rf_ctxs.items[ci].ipc = ipc;
        self.rf_ctxs.items[ci].loop_pc = loop_pc;
        self.rf_ctxs.items[ci].x_bind_base = xb;
        self.tasks.items[ti].step = 2;
        try self.push_at(.expr, ctx.item_node, ctx.def_env, false, xhead);
        return;
    }
    if (t.step == 2) {
        self.binds.shrinkRetainingCapacity(ctx.x_bind_base);
        _ = try self.emit(.{ .op = .build_push_val }, t.node);
        _ = try self.emit(.{ .op = .iter_next, .a = ctx.loop_pc }, t.node);
        self.code.items[ctx.ipc].b = self.rel_pc();
        _ = try self.emit(.{ .op = .build_end }, t.node);
        _ = try self.emit(.{ .op = .store_local, .a = vec_slot }, t.node);
        self.tasks.items[ti].step = 3;
        try self.push_at(.expr, ctx.base_node, ctx.def_env, false, ctx.param_head);
        return;
    }
    return self.finish_rec_def_fold(ctx, t.node, ci);
}

pub fn finish_rec_def_fold(
    self: *Compiler,
    ctx: RecSetFoldCtx,
    span: NodeId,
    ci: usize,
) error{OutOfMemory}!void {
    assert(span != invalid);
    assert(ci + 1 == self.rf_ctxs.items.len);
    const vec_slot = ctx.slot0;
    const acc_slot = ctx.slot0 + 1;
    const elem_slot = ctx.slot0 + 2;
    self.binds.shrinkRetainingCapacity(ctx.bind_base);
    self.inline_depth -= 1;
    _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, span);
    _ = try self.emit(.{ .op = .load_local, .a = vec_slot }, span);
    const sipc = try self.emit(.{ .op = .seq_iter_push, .flags = 1, .a = elem_slot }, span);
    const comb_pc = self.rel_pc();
    _ = try self.emit(.{ .op = .load_local, .a = elem_slot }, span);
    _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, span);
    try self.emit_rec_fold_comb(ctx, span);
    _ = try self.emit(.{ .op = .store_local, .a = acc_slot }, span);
    _ = try self.emit(.{ .op = .iter_next, .a = comb_pc }, span);
    self.code.items[sipc].b = self.rel_pc();
    _ = try self.emit(.{ .op = .load_local, .a = acc_slot }, span);
    self.release_locals(ctx.saved_local);
    _ = self.rf_ctxs.pop();
    _ = self.tasks.pop();
}
