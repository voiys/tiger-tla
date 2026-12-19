//! MaskAnalyzer let/lambda/symbol references and read/write mask recording.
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
const eval = @import("eval.zig");
const stdlib = @import("stdlib.zig");
const ModelEnv = eval.ModelEnv;
const ir_match = @import("general_ir_match.zig");
const is_vm_pure_builtin = ir_match.is_vm_pure_builtin;
const is_parallel_unsafe_builtin = ir_match.is_parallel_unsafe_builtin;
const general_ir = @import("general_ir.zig");
const max_mask_vars = general_ir.max_mask_vars;
const ir_common = @import("general_ir_common.zig");
const fold_bin_op = ir_common.fold_bin_op;
const fold_bin_op_name = ir_common.fold_bin_op_name;
const is_vm_fold_builtin = ir_common.is_vm_fold_builtin;
const match_rec_set_extrema = ir_common.match_rec_set_extrema;
const max_inline_depth = ir_common.max_inline_depth;
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const is_pure_bin_builtin_id = MaskAnalyzer.is_pure_bin_builtin_id;

pub fn step_let(
    self: *MaskAnalyzer,
    defs_r: ast.RangeSlice,
    insts_r: ast.RangeSlice,
    body: NodeId,
    env: u32,
    is_action: bool,
    primed: bool,
) void {
    assert(body != invalid);
    assert(env < self.env.cells.items.len);
    if (insts_r.len == 0 and !is_action) {
        if (match_rec_set_extrema(self.env, defs_r, body)) |ex| {
            self.push(.{ .kind = .expr, .node = ex.base_node, .env = env, .primed = primed });
            self.push(.{ .kind = .expr, .node = ex.set_node, .env = env, .primed = primed });
            return;
        }
    }
    const dids = AstStore.get_slice(DefId, &self.env.store.def_ids, defs_r);
    var names_buf: [32]StrId = undefined;
    var n_names: usize = 0;
    for (dids) |did| {
        const d = self.env.def_of(did);
        if (d.inst_id != invalid) continue;
        if (n_names >= names_buf.len) {
            self.mark_opaque();
            return;
        }
        names_buf[n_names] = d.name;
        n_names += 1;
        if (d.is_recursive) {
            self.mark_opaque();
            self.info.has_partial = true;
        }
    }
    var let_env = env;
    if (insts_r.len > 0) {
        let_env = self.bind_mask_let_insts(defs_r, insts_r, names_buf[0..n_names], env) orelse {
            self.mark_opaque();
            self.info.parallel_safe = false;
            return;
        };
    }
    if (n_names > 0 and !self.push_bound_names(names_buf[0..n_names], true)) return;
    self.push(.{
        .kind = if (is_action) .action else .expr,
        .node = body,
        .env = let_env,
        .primed = primed,
    });
    for (dids) |did| {
        const d = self.env.def_of(did);
        if (d.inst_id == invalid and d.body != invalid) {
            self.push(.{ .kind = .let_def, .node = did, .env = let_env, .primed = primed });
        }
    }
}

pub fn step_let_def(self: *MaskAnalyzer, did: DefId, env: u32, primed: bool) void {
    assert(did < self.env.store.defs.items.len);
    assert(env < self.env.cells.items.len);
    const d = self.env.def_of(did);
    if (d.body == invalid) return;
    const prms = self.env.def_params(did);
    if (prms.len > 0) {
        var pbuf: [32]StrId = undefined;
        if (prms.len > pbuf.len) {
            self.mark_opaque();
            return;
        }
        for (prms, 0..) |p, k| pbuf[k] = p.name;
        if (!self.push_bound_names(pbuf[0..prms.len], true)) return;
    }
    self.push(.{ .kind = .expr, .node = d.body, .env = env, .primed = primed });
}

pub fn step_ref(
    self: *MaskAnalyzer,
    name: StrId,
    alias: StrId,
    args: []const NodeId,
    env: u32,
    primed: bool,
) void {
    assert(name != invalid);
    assert(env < self.env.cells.items.len);
    if (alias == invalid) {
        if (self.bound_thunk(name)) |is_thunk| {
            self.push_args(args, env, primed);
            if (primed and is_thunk) self.mark_opaque();
            return;
        }
    }
    const res = self.env.resolve_ref(name, alias, env, args) catch |err| {
        self.note_oom(err);
        self.push_args(args, env, primed);
        if (alias == invalid and self.env.any_shadowed_ops == 0 and
            fold_bin_op_name(self.env, name) != null)
        {
            self.info.has_partial = true;
            return;
        }
        self.mark_opaque();
        return;
    };
    if (res.kind == .builtin and
        self.try_step_ho_fold(stdlib.table[res.builtin].info, args, env, primed))
    {
        return;
    }
    const is_fold = res.kind == .builtin and
        is_vm_fold_builtin(self.env, stdlib.table[res.builtin].info, args);
    self.push_args(if (is_fold) args[1..] else args, env, primed);
    switch (res.kind) {
        .local => self.step_local_ref(res.cell, primed),
        .value => {},
        .builtin => {
            const info = stdlib.table[res.builtin].info;
            if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
            if (info.kind != .constant) {
                self.info.has_partial = true;
            }
            if (info.kind == .higher_order and !is_parallel_unsafe_builtin(info)) {
                self.info.has_partial = true;
            } else if (!is_fold and !is_vm_pure_builtin(info) and info.kind != .constant) {
                self.mark_opaque();
            }
        },
        .expr, .lambda => {
            if (self.depth >= max_inline_depth) {
                self.mark_opaque();
                if (res.kind == .lambda) self.info.parallel_safe = false;
                return;
            }
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            self.push(.{ .kind = .expr, .node = res.node, .env = res.env, .primed = primed });
        },
        .sym => self.step_sym(res, env, primed, alias != invalid),
        else => self.mark_opaque(),
    }
}

pub fn try_step_ho_fold(
    self: *MaskAnalyzer,
    info: stdlib.Info,
    args: []const NodeId,
    env: u32,
    primed: bool,
) bool {
    assert(env < self.env.cells.items.len);
    assert(info.arity <= 5);
    const is_fold = info.id == .fold_function or
        info.id == .fold_function_on_set or info.id == .fold_set;
    if (!is_fold or args.len != info.arity or args.len < 3) return false;
    if (fold_bin_op(self.env, args[0]) != null) return false;
    if (self.depth >= max_inline_depth) return false;
    switch (self.env.node(args[0])) {
        .lambda => |lb| {
            const prms = AstStore.get_slice(ast.Param, &self.env.store.params, lb.params);
            if (prms.len != 2 or prms[0].arity != 0 or prms[1].arity != 0) return false;
            self.push_args(args[1..], env, primed);
            self.depth += 1;
            self.push(.{ .kind = .pop_depth });
            const nms = [_]StrId{ prms[0].name, prms[1].name };
            if (self.push_bound_names(&nms, false)) {
                self.push(.{ .kind = .expr, .node = lb.body, .env = env, .primed = primed });
            }
            return true;
        },
        .ident => |id| {
            if (id.module_alias == invalid and self.bound_thunk(id.name) != null) return false;
            const op_res = self.env.resolve_ref(
                id.name,
                id.module_alias,
                env,
                &.{},
            ) catch |err| switch (err) {
                error.EvalFailed => return false,
                error.OutOfMemory => {
                    // The analysis cannot finish without memory: its result turns opaque.
                    self.info.parallel_safe = false;
                    self.mark_opaque();
                    return true;
                },
            };
            if (op_res.kind == .builtin) {
                if (!is_pure_bin_builtin_id(op_res.builtin)) return false;
                self.push_args(args[1..], env, primed);
                return true;
            }
            if (op_res.kind != .sym or op_res.sym.kind != .def) return false;
            const d = op_res.sym.id;
            if (self.env.def_over.get(d)) |ov| {
                if (ov.builtin == invalid or !is_pure_bin_builtin_id(ov.builtin)) return false;
                self.push_args(args[1..], env, primed);
                return true;
            }
            const def = self.env.def_of(d);
            if (def.body == invalid or def.is_recursive or self.env.def_impure.items[d]) {
                return false;
            }
            const ps = self.env.def_params(d);
            if (ps.len != 2 or ps[0].arity != 0 or ps[1].arity != 0) return false;
            self.push_args(args[1..], env, primed);
            self.push_def_body(d, op_res.scope, primed);
            return true;
        },
        else => return false,
    }
}

pub fn step_local_ref(self: *MaskAnalyzer, cell_idx: u32, primed: bool) void {
    assert(cell_idx < self.env.cells.items.len);
    assert(self.depth <= max_inline_depth);
    const cell = self.env.cells.items[cell_idx];
    if (cell.kind == .val) return;
    if (cell.kind == .thunk and self.depth < max_inline_depth) {
        self.depth += 1;
        self.push(.{ .kind = .pop_depth });
        self.push(.{ .kind = .expr, .node = cell.a, .env = cell.b, .primed = primed });
        return;
    }
    if (primed) {
        self.mark_opaque();
        return;
    }
    if ((cell.kind == .let_val or cell.kind == .op_let) and self.depth < max_inline_depth) {
        const def = self.env.def_of(cell.a);
        if (def.body != invalid and !def.is_recursive) {
            self.step_local_let(cell.a, cell.b, false);
            return;
        }
    }
    self.mark_opaque();
}

pub fn step_lambda(
    self: *MaskAnalyzer,
    params_r: ast.RangeSlice,
    body: NodeId,
    env: u32,
    primed: bool,
) void {
    assert(body != invalid);
    assert(env < self.env.cells.items.len);
    self.info.has_partial = true;
    const prms = AstStore.get_slice(ast.Param, &self.env.store.params, params_r);
    var names_buf: [32]StrId = undefined;
    if (prms.len > names_buf.len) {
        self.info.parallel_safe = false;
        return;
    }
    for (prms, 0..) |p, k| names_buf[k] = p.name;
    if (!self.push_bound_names(names_buf[0..prms.len], true)) {
        self.info.parallel_safe = false;
        return;
    }
    self.push(.{ .kind = .expr, .node = body, .env = env, .primed = primed });
}

pub fn push_args(self: *MaskAnalyzer, args: []const NodeId, env: u32, primed: bool) void {
    assert(env < self.env.cells.items.len);
    assert(args.len <= std.math.maxInt(u32));
    for (args) |arg| self.push_expr(arg, env, primed);
}

pub fn step_local_let(self: *MaskAnalyzer, d: DefId, env: u32, primed: bool) void {
    const def = self.env.def_of(d);
    assert(def.body != invalid);
    assert(env < self.env.cells.items.len);
    const prms = self.env.def_params(d);
    if (self.bsp + prms.len > self.bound.len) {
        self.mark_opaque();
        return;
    }
    self.depth += 1;
    self.push(.{ .kind = .pop_depth });
    if (prms.len > 0) {
        self.push(.{ .kind = .pop_bound, .count = @intCast(prms.len) });
        for (prms) |p| {
            self.bound[self.bsp] = p.name;
            self.bound_is_thunk[self.bsp] = true;
            self.bsp += 1;
        }
    }
    self.push(.{ .kind = .expr, .node = def.body, .env = env, .primed = primed });
}

/// Folds a stdlib builtin used through an operator override into the analysis result.
pub fn note_builtin_override(self: *MaskAnalyzer, bid: u32) void {
    assert(bid < stdlib.table.len);
    assert(self.wsp <= self.work.len);
    const info = stdlib.table[bid].info;
    if (is_parallel_unsafe_builtin(info)) self.info.parallel_safe = false;
    if (info.kind != .constant) self.info.has_partial = true;
    if (info.kind == .higher_order and !is_parallel_unsafe_builtin(info)) {
        self.info.has_partial = true;
    } else if (info.kind == .impure or
        (!is_vm_pure_builtin(info) and info.kind != .constant))
    {
        self.mark_opaque();
    }
}

pub fn step_sym(
    self: *MaskAnalyzer,
    res: ModelEnv.Res,
    env: u32,
    primed: bool,
    qualified: bool,
) void {
    assert(res.kind == .sym);
    assert(env < self.env.cells.items.len);
    switch (res.sym.kind) {
        .variable => {
            if (self.env.var_index.get(res.name)) |vi| {
                self.record_read(vi, primed);
            } else self.mark_opaque();
        },
        .constant => {
            if (self.env.const_vals.get(res.name)) |ov| {
                if (ov.val != none) return;
                if (ov.table_len > 0) {
                    self.mark_opaque();
                    return;
                }
                if (ov.builtin != invalid) {
                    self.note_builtin_override(ov.builtin);
                    return;
                }
                if (ov.def != invalid) {
                    const os = self.env.over_scope(ov);
                    self.step_def_sym(ov.def, os, primed, os, false);
                    return;
                }
                self.mark_opaque();
            }
        },
        .def => self.step_def_sym(
            res.sym.id,
            res.scope,
            primed,
            self.env.scope_of(env),
            qualified,
        ),
        else => self.mark_opaque(),
    }
}

pub fn note_rec_def_visit(self: *MaskAnalyzer, d: DefId, scope: u32, primed: bool) bool {
    assert(d < self.env.store.defs.items.len);
    assert(scope < self.env.scopes.items.len);
    assert(self.visited_rec_len <= self.visited_rec.len);
    const key = (@as(u64, d) << 32) | (@as(u64, scope) << 1) | @intFromBool(primed);
    for (self.visited_rec[0..self.visited_rec_len]) |seen| {
        if (seen == key) return false;
    }
    if (self.visited_rec_len >= self.visited_rec.len) {
        self.mark_opaque();
        return false;
    }
    self.visited_rec[self.visited_rec_len] = key;
    self.visited_rec_len += 1;
    return true;
}

pub fn step_def_sym(
    self: *MaskAnalyzer,
    d: DefId,
    scope: u32,
    primed: bool,
    caller_scope: u32,
    qualified: bool,
) void {
    assert(d < self.env.store.defs.items.len);
    assert(scope < self.env.scopes.items.len);
    assert(caller_scope < self.env.scopes.items.len);
    var target_d = d;
    var target_scope = scope;
    var cur_caller = caller_scope;
    var cur_qual = qualified;
    var hops: u8 = 0;
    while (hops < 16) : (hops += 1) {
        if (self.env.def_impure.items[target_d]) {
            self.info.parallel_safe = false;
            self.mark_opaque();
            return;
        }
        const ov = self.env.def_over.get(target_d) orelse break;
        if (!self.env.override_applies(ov, cur_caller, cur_qual)) break;
        if (ov.val != none) return;
        if (ov.table_len > 0) {
            self.mark_opaque();
            return;
        }
        if (ov.builtin != invalid) {
            self.note_builtin_override(ov.builtin);
            return;
        }
        if (ov.def == invalid) {
            self.mark_opaque();
            return;
        }
        target_d = ov.def;
        target_scope = self.env.over_scope(ov);
        cur_caller = target_scope;
        cur_qual = false;
    } else {
        self.mark_opaque();
        return;
    }
    if (self.env.def_params(target_d).len == 0) {
        const ckey = (@as(u64, target_d) << 32) | target_scope;
        if (self.env.def_cache.contains(ckey)) return;
    }
    if (self.depth >= max_inline_depth) {
        self.mark_opaque();
        return;
    }
    if (self.env.def_of(target_d).is_recursive and
        !self.note_rec_def_visit(target_d, target_scope, primed))
    {
        return;
    }
    self.push_def_body(target_d, target_scope, primed);
}

pub fn push_def_body(self: *MaskAnalyzer, d: DefId, scope: u32, primed: bool) void {
    assert(d < self.env.store.defs.items.len);
    assert(scope < self.env.scopes.items.len);
    const def = self.env.def_of(d);
    if (def.body == invalid) {
        self.mark_opaque();
        return;
    }
    const prms = self.env.def_params(d);
    var pnames: [16]StrId = undefined;
    if (prms.len > pnames.len) {
        self.mark_opaque();
        return;
    }
    for (prms, 0..) |p, k| {
        if (p.arity != 0) self.info.has_partial = true;
        pnames[k] = p.name;
    }
    self.depth += 1;
    self.push(.{ .kind = .pop_depth });
    if (prms.len > 0) {
        if (!self.push_bound_names(pnames[0..prms.len], true)) return;
    }
    const denv = self.env.scopes.items[scope].root;
    self.push(.{ .kind = .expr, .node = def.body, .env = denv, .primed = primed });
}

pub fn record_read(self: *MaskAnalyzer, vi: u32, primed: bool) void {
    assert(vi < self.env.var_count());
    assert(self.wsp <= self.work.len);
    if (vi >= max_mask_vars) {
        self.info.closed = false;
        return;
    }
    const bit = @as(u64, 1) << @intCast(vi);
    if (primed) {
        if (self.in_enabled == 0) self.info.read_nxt |= bit;
    } else {
        self.info.read_cur |= bit;
    }
}

pub fn record_write(self: *MaskAnalyzer, vi: u32) void {
    assert(vi < self.env.var_count());
    assert(self.wsp <= self.work.len);
    if (self.in_enabled > 0) return;
    if (vi >= max_mask_vars) {
        self.info.closed = false;
        return;
    }
    self.info.write |= @as(u64, 1) << @intCast(vi);
}
