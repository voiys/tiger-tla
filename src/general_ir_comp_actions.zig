//! CoreIR compiler action units and indexed dispatch-target walking.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const CoreOp = core_ir.CoreOp;
const CompiledAction = ir_types.CompiledAction;
const DispatchOp = ir_types.DispatchOp;
const invalid = core_ir.invalid_id;
const invalid_pc = ir_types.invalid_pc;
const invalid_u16 = ir_types.invalid_u16;
const none = value.none;
const max_mask_vars = general_ir.max_mask_vars;

pub fn compile_actions(
    self: *Compiler,
    action_roots: []const ExprId,
    parallel_safe: *bool,
) error{OutOfMemory}![]CompiledAction {
    assert(self.code.items.len == self.spans.items.len);
    const out = try self.gpa.alloc(CompiledAction, action_roots.len);
    errdefer self.gpa.free(out);
    for (action_roots, 0..) |root, i| {
        const mi = self.analyze_mask(root, true);
        if (!mi.parallel_safe) parallel_safe.* = false;
        var ca: CompiledAction = .{
            .action_id = @intCast(i),
            .read_cur_mask = mi.read_cur,
            .read_nxt_mask = mi.read_nxt,
            .write_mask = mi.write,
            .masks_closed = mi.closed,
            .is_pure_total = mi.pure_total,
        };
        if (self.model.any_shadowed_ops == 0 and mi.parallel_safe and mi.closed) {
            try self.extract_dispatch_index(&ca, root);
            ca.fast_body_entry = try self.compile_unit_action(root);
            if (ca.fast_body_entry != invalid_pc) {
                ca.fast_body_len = @as(u32, @intCast(self.code.items.len)) - ca.fast_body_entry;
            } else {
                ca.guard_entry = try self.compile_guard_prefix(root);
                if (ca.guard_entry != invalid_pc) {
                    ca.guard_len = @as(u32, @intCast(self.code.items.len)) - ca.guard_entry;
                }
            }
        }
        out[i] = ca;
    }
    return out;
}

pub const VarPath = struct {
    var_idx: u16,
    key1: value.ValueId = none,
    key2: value.ValueId = none,
};

pub fn match_var_path(self: *Compiler, expr0: ExprId) error{OutOfMemory}!?VarPath {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    const expr = self.unwrap_pure_expr(expr0);
    if (self.as_cur_var_id(expr)) |vi| {
        if (vi >= max_mask_vars) return null;
        return .{ .var_idx = @intCast(vi) };
    }
    if (ci.tags[expr] != .fcn_apply) return null;
    const fcn = self.unwrap_pure_expr(ci.a[expr]);
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len == 1) {
        if (self.as_cur_var_id(fcn)) |vi| {
            if (vi >= max_mask_vars) return null;
            const k1 = (try self.eval_promoted_const(args[0])) orelse return null;
            return .{ .var_idx = @intCast(vi), .key1 = k1 };
        }
        if (ci.tags[fcn] == .fcn_apply) {
            const inner_args = ci.ids_slice(ci.b[fcn], ci.c[fcn]);
            if (inner_args.len != 1) return null;
            if (self.as_cur_var_id(ci.a[fcn])) |vi| {
                if (vi >= max_mask_vars) return null;
                const k1 = (try self.eval_promoted_const(inner_args[0])) orelse return null;
                const k2 = (try self.eval_promoted_const(args[0])) orelse return null;
                return .{ .var_idx = @intCast(vi), .key1 = k1, .key2 = k2 };
            }
        }
    }
    return null;
}

fn refine_ne_head_fields(
    self: *Compiler,
    ca: *CompiledAction,
    args: []const ExprId,
    skip: ExprId,
) error{OutOfMemory}!void {
    if (ca.index_op != .ne) return;
    const ci = self.ir();
    for (args) |b| {
        if (b == skip) continue;
        try self.try_refine_head_field(ca, b);
        if (ca.index_op == .head_field_eq) return;
        if (ci.meta[b].flags.may_error or ci.meta[b].dom != core_ir.DomStore.bool_id) return;
    }
}

pub fn extract_dispatch_index(
    self: *Compiler,
    ca: *CompiledAction,
    root: ExprId,
) error{OutOfMemory}!void {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(ca.index_op == .none);
    var cur = root;
    var hops: u32 = 0;
    while (hops < 32) : (hops += 1) {
        if (ci.tags[cur] == .let_bind) {
            cur = ci.c[cur];
            continue;
        }
        if (ci.tags[cur] != .op or ci.op_of(cur) != .and_) {
            _ = try self.match_index_cmp(ca, cur);
            return;
        }
        const args = ci.ids_slice(ci.b[cur], ci.c[cur]);
        if (args.len == 0) return;
        for (args) |a| {
            if (try self.match_index_cmp(ca, a)) {
                try refine_ne_head_fields(self, ca, args, a);
                return;
            }
            if (ci.meta[a].flags.may_error or ci.meta[a].dom != core_ir.DomStore.bool_id) return;
        }
        cur = args[0];
    }
}

pub fn match_index_cmp(
    self: *Compiler,
    ca: *CompiledAction,
    expr: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    if (ci.tags[expr] != .op) return false;
    const op = ci.op_of(expr);
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len != 2) return false;
    if (op == .eq or op == .ne) {
        const dop: DispatchOp = if (op == .eq) .eq else .ne;
        if (try self.match_index_side(ca, dop, args[0], args[1])) return true;
        return self.match_index_side(ca, dop, args[1], args[0]);
    }
    if (op == .in_set) {
        try self.match_index_in_set(ca, args[0], args[1]);
        return ca.index_op != .none;
    }
    return false;
}

pub fn match_index_side(
    self: *Compiler,
    ca: *CompiledAction,
    dop: DispatchOp,
    var_side: ExprId,
    val_side: ExprId,
) error{OutOfMemory}!bool {
    assert(dop == .eq or dop == .ne);
    assert(var_side < self.ir().tags.len);
    const vp = (try self.match_var_path(var_side)) orelse return false;
    const pval = (try self.eval_promoted_const(val_side)) orelse return false;
    ca.index_var = vp.var_idx;
    ca.index_op = dop;
    ca.index_key = vp.key1;
    ca.index_key2 = vp.key2;
    ca.index_val = pval;
    return true;
}

pub fn match_index_in_set(
    self: *Compiler,
    ca: *CompiledAction,
    elem_expr: ExprId,
    set_expr: ExprId,
) error{OutOfMemory}!void {
    assert(elem_expr < self.ir().tags.len);
    assert(set_expr < self.ir().tags.len);
    const vp = (try self.match_var_path(set_expr)) orelse return;
    const pelem = (try self.eval_promoted_const(elem_expr)) orelse return;
    ca.index_var = vp.var_idx;
    ca.index_op = .elem_in_var;
    ca.index_key = vp.key1;
    ca.index_key2 = vp.key2;
    ca.index_val = pelem;
}

fn is_head_of_path(
    self: *Compiler,
    ca: *const CompiledAction,
    expr: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(expr < ci.tags.len);
    assert(ca.index_var != invalid_u16);
    if (ci.tags[expr] != .builtin_call) return false;
    const bi = ci.a[expr];
    if (bi >= stdlib.table.len or stdlib.table[bi].info.id != .head) return false;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len != 1) return false;
    const vp = (try self.match_var_path(args[0])) orelse return false;
    return vp.var_idx == ca.index_var and vp.key1 == ca.index_key and
        vp.key2 == ca.index_key2;
}

pub fn try_refine_head_field(
    self: *Compiler,
    ca: *CompiledAction,
    expr0: ExprId,
) error{OutOfMemory}!void {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    if (ca.index_op != .ne or ca.index_var == invalid_u16) return;
    var head_alias: SymId = invalid;
    var cur = expr0;
    if (ci.tags[cur] == .let_bind) {
        if (try is_head_of_path(self, ca, ci.b[cur])) head_alias = ci.a[cur];
        cur = ci.c[cur];
    }
    var hops: u32 = 0;
    while (hops < 8) : (hops += 1) {
        if (ci.tags[cur] == .op and ci.op_of(cur) == .and_) {
            const args = ci.ids_slice(ci.b[cur], ci.c[cur]);
            if (args.len == 0) return;
            cur = args[0];
            continue;
        }
        if (ci.tags[cur] != .op or ci.op_of(cur) != .eq) return;
        const args = ci.ids_slice(ci.b[cur], ci.c[cur]);
        if (args.len != 2) return;
        if (try match_head_field_eq(self, ca, args[0], args[1], head_alias)) return;
        _ = try match_head_field_eq(self, ca, args[1], args[0], head_alias);
        return;
    }
}

fn match_head_field_eq(
    self: *Compiler,
    ca: *CompiledAction,
    field_side: ExprId,
    val_side: ExprId,
    head_alias: SymId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(field_side < ci.tags.len);
    assert(val_side < ci.tags.len);
    if (ci.tags[field_side] != .field_get) return false;
    const rec = ci.a[field_side];
    const ok = if (head_alias != invalid and ci.tags[rec] == .local_ref and ci.a[rec] == head_alias)
        true
    else
        try is_head_of_path(self, ca, rec);
    if (!ok) return false;
    const pval = (try self.eval_promoted_const(val_side)) orelse return false;
    ca.index_op = .head_field_eq;
    ca.index_head_field = ci.b[field_side];
    ca.index_head_val = pval;
    return true;
}

pub const IndexedTarget = struct {
    var_idx: u16,
    target_mask: u64 = 0,
    target_mask2: u64 = 0,
    is_pair: bool = false,
    swapped: bool = false,
    value_only: bool = false,
};

fn sym_matches_idx(self: *const Compiler, expr: ExprId, target: SymId) bool {
    const ci = self.ir();
    const cur = self.unwrap_pure_expr(expr);
    return ci.tags[cur] == .local_ref and ci.a[cur] == target;
}

const IdxVarCall = struct { vi: u16, idx: u8, is_pair: bool };

fn is_indexed_var_call(
    self: *const Compiler,
    expr: ExprId,
    syms: []const SymId,
) ?IdxVarCall {
    const ci = self.ir();
    if (ci.tags[expr] != .fcn_apply) return null;
    const vi = self.as_cur_var_id(ci.a[expr]) orelse return null;
    if (vi >= max_mask_vars) return null;
    const args = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (args.len == 1) {
        if (sym_matches_idx(self, args[0], syms[0])) {
            return .{ .vi = @intCast(vi), .idx = 0, .is_pair = false };
        }
        if (syms.len == 2 and sym_matches_idx(self, args[0], syms[1])) {
            return .{ .vi = @intCast(vi), .idx = 1, .is_pair = false };
        }
    }
    if (args.len == 2 and syms.len == 2) {
        if (sym_matches_idx(self, args[0], syms[0]) and sym_matches_idx(self, args[1], syms[1])) {
            return .{ .vi = @intCast(vi), .idx = 0, .is_pair = true };
        }
        if (sym_matches_idx(self, args[0], syms[1]) and sym_matches_idx(self, args[1], syms[0])) {
            return .{ .vi = @intCast(vi), .idx = 1, .is_pair = true };
        }
    }
    return null;
}

fn push_idx_children(ci: *const core_ir.CoreIr, e: ExprId, stk: *[128]ExprId, sp: *usize) bool {
    if (ci.tags[e] == .apply_expr or ci.tags[e] == .op_call) return false;
    return @import("general_ir_comp_pure.zig").push_basic_children(ci, e, stk, sp) orelse false;
}

pub fn find_indexed_target(
    self: *const Compiler,
    root: ExprId,
    syms: []const SymId,
) ?IndexedTarget {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(syms.len >= 1);
    assert(syms.len <= 2);
    var stk: [128]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var indexed_mask: u64 = 0;
    var swapped_mask: u64 = 0;
    var idx1_mask: u64 = 0;
    var idx2_mask: u64 = 0;
    var unindexed_mask: u64 = 0;
    var uses_key_directly = false;
    var steps: u32 = 0;
    while (sp > 0 and steps < 512) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        switch (ci.tags[e]) {
            .bool_lit, .int_lit, .str_lit, .const_val, .trap => {},
            .state_var => {
                const vi = ci.a[e];
                if (vi < 64) unindexed_mask |= @as(u64, 1) << @intCast(vi);
            },
            .local_ref => {
                const s = ci.a[e];
                if (s == syms[0] or (syms.len == 2 and s == syms[1])) uses_key_directly = true;
            },
            .fcn_apply => {
                if (is_indexed_var_call(self, e, syms)) |m| {
                    const bit = @as(u64, 1) << @intCast(m.vi);
                    indexed_mask |= bit;
                    if (m.is_pair) {
                        if (m.idx == 1) swapped_mask |= bit;
                    } else if (m.idx == 0) {
                        idx1_mask |= bit;
                    } else {
                        idx2_mask |= bit;
                    }
                    continue;
                }
                if (!push_idx_children(ci, e, &stk, &sp)) return null;
            },
            else => if (!push_idx_children(ci, e, &stk, &sp)) return null,
        }
    }
    if (sp > 0 or unindexed_mask != 0 or @popCount(indexed_mask) != 1) return null;
    if (syms.len == 2) {
        if ((idx1_mask & idx2_mask) != 0 or (idx1_mask | idx2_mask) != 0) return null;
        return .{
            .var_idx = @intCast(@ctz(indexed_mask)),
            .target_mask = indexed_mask,
            .is_pair = true,
            .swapped = swapped_mask != 0,
            .value_only = !uses_key_directly,
        };
    }
    return .{
        .var_idx = @intCast(@ctz(indexed_mask)),
        .target_mask = indexed_mask,
        .value_only = !uses_key_directly,
    };
}

comptime {
    _ = CoreOp;
}
