//! CoreIR ENABLED, UNCHANGED equality peeling and single-EXCEPT matching.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_types = @import("general_ir_types.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const invalid = core_ir.invalid_id;
const max_mask_vars = general_ir.max_mask_vars;

pub fn unwrap_pure_expr(self: *const Compiler, expr0: ExprId) ExprId {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    var cur = expr0;
    var hops: u32 = 0;
    while (hops < 8) : (hops += 1) {
        if (ci.tags[cur] != .op_call or ci.c[cur] != 0) return cur;
        const sym = ci.a[cur];
        const sinfo = ci.syms[sym];
        if (sinfo.nxt_phase_lost or sinfo.def_idx == invalid or
            sinfo.def_idx >= self.model.defs.len) return cur;
        const def = self.def_of(sinfo.def_idx);
        if (def.is_recursive or def.impure or def.params.len != 0) return cur;
        cur = def.body;
    }
    return cur;
}

pub fn is_empty_set_lit(self: *const Compiler, expr0: ExprId) bool {
    const ci = self.ir();
    const expr = self.unwrap_pure_expr(expr0);
    if (ci.tags[expr] == .op and ci.op_of(expr) == .set_enum and ci.c[expr] == 0) return true;
    if (ci.tags[expr] == .const_val) {
        const cv = ci.consts[ci.a[expr]];
        if (ci.const_pool) |cp| return cv == cp.empty_set;
        return cv == self.pool.empty_set;
    }
    return false;
}

pub fn compile_expr_enabled(
    self: *Compiler,
    ti: usize,
    args: []const ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .expr);
    if (t.primed or args.len != 1 or self.model.var_count > max_mask_vars or
        self.rec_defs.items.len >= ir_common.max_rec_defs)
    {
        self.aborted = true;
        return;
    }
    const mi = self.analyze_mask(args[0], true);
    if (!mi.parallel_safe) {
        self.aborted = true;
        return;
    }
    if (!mi.nxt_loss and mi.read_nxt == 0 and can_inline_enabled(self, args[0])) {
        self.tasks.items[ti] = t.child(.{
            .kind = .enabled_guard,
            .expr = args[0],
            .primed = false,
        });
        return;
    }
    if (mi.closed and t.bind_limit == 0) {
        const ridx: u16 = @intCast(self.rec_defs.items.len);
        try self.rec_defs.append(self.gpa, .{
            .kind = .enabled_act,
            .arity = 0,
            .is_recursive = false,
        });
        try self.rec_exprs.append(self.gpa, args[0]);
        try self.rec_caps.append(self.gpa, .{});
        _ = self.tasks.pop();
        _ = try self.emit(.{ .op = .eval_enabled, .a = ridx, .b = 0 }, t.expr);
        return;
    }
    self.aborted = true;
}

fn check_enabled_conj_var(self: *const Compiler, a: ExprId, seen_w: *u64) bool {
    const ci = self.ir();
    assert(a < ci.tags.len);
    assert(self.model.var_count <= max_mask_vars);
    if (self.is_simple_primed_assign(a)) {
        const vi = self.as_primed_var_id(ci.ids_slice(ci.b[a], ci.c[a])[0]) orelse return false;
        if (vi >= max_mask_vars) return false;
        const bit = @as(u64, 1) << @intCast(vi);
        if ((seen_w.* & bit) != 0) return false;
        seen_w.* |= bit;
        return true;
    }
    const ami = self.analyze_mask(a, true);
    if (ami.read_nxt == 0 and ami.write == 0) return true;
    if (ci.tags[a] != .op or ci.op_of(a) != .eq or ci.c[a] != 2) return false;
    var dummy: [max_mask_vars]u16 = undefined;
    const ea = ci.ids_slice(ci.b[a], ci.c[a]);
    const un = self.emit_unch_eq_vars(ea[0], ea[1], &dummy) orelse return false;
    for (dummy[0..un]) |vi| {
        const bit = @as(u64, 1) << @intCast(vi);
        if ((seen_w.* & bit) != 0) return false;
        seen_w.* |= bit;
    }
    return true;
}

fn can_inline_enabled(self: *const Compiler, root: ExprId) bool {
    const ci = self.ir();
    var cur = root;
    var hops: u32 = 0;
    while (hops < 8) : (hops += 1) {
        switch (ci.tags[cur]) {
            .op_call => {
                const sinfo = ci.syms[ci.a[cur]];
                if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) return false;
                const def = self.def_of(sinfo.def_idx);
                if (def.is_recursive) return false;
                cur = def.body;
            },
            .let_bind => cur = ci.c[cur],
            .op => {
                if (ci.op_of(cur) != .and_) return false;
                var conjs: [32]ExprId = undefined;
                const cn = self.flatten_pred_conjs(cur, &conjs) orelse return false;
                var seen_w: u64 = 0;
                for (conjs[0..cn]) |a| {
                    if (!check_enabled_conj_var(self, a, &seen_w)) return false;
                }
                return true;
            },
            else => return false,
        }
    }
    return false;
}

fn peel_def0(self: *const Compiler, expr0: ExprId) ExprId {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(self.model.var_names.len == self.model.var_count);
    var cur = self.unwrap_pure_expr(expr0);
    var hops: u8 = 0;
    while (hops < 8 and ci.tags[cur] == .op_call and ci.c[cur] == 0) : (hops += 1) {
        const sinfo = ci.syms[ci.a[cur]];
        if (sinfo.nxt_phase_lost or sinfo.def_idx == invalid or
            sinfo.def_idx >= self.model.defs.len) break;
        const def = self.def_of(sinfo.def_idx);
        if (def.is_recursive or def.impure or def.params.len != 0 or def.body == invalid) break;
        cur = self.unwrap_pure_expr(def.body);
    }
    return cur;
}

const TuplePair = struct {
    l: ExprId,
    r: ExprId,
    plain_vi: u16 = ir_types.invalid_u16,
};

fn plain_unch_var(self: *const Compiler, l0: ExprId, r0: ExprId) ?u16 {
    assert(l0 < self.ir().tags.len);
    assert(r0 < self.ir().tags.len);
    if (!self.allow_nxt_reads) return null;
    const l = peel_def0(self, l0);
    const r = peel_def0(self, r0);
    if (self.as_primed_var_id(l)) |vp| {
        const vc = self.as_cur_var_id(r) orelse return null;
        return if (vp == vc and vp < max_mask_vars) @intCast(vp) else null;
    }
    const vc = self.as_cur_var_id(l) orelse return null;
    const vp = self.as_primed_var_id(r) orelse return null;
    return if (vp == vc and vp < max_mask_vars) @intCast(vp) else null;
}

fn expr_strict_total(self: *const Compiler, e: ExprId, bl: u16) bool {
    const ci = self.ir();
    assert(e < ci.tags.len);
    assert(bl <= self.binds.items.len);
    const fl = ci.meta[e].flags;
    if (fl.may_error or fl.has_arith or fl.impure) return false;
    const mi = self.analyze_mask(e, self.allow_nxt_reads);
    if (!mi.pure_total or !mi.parallel_safe or mi.nxt_loss or mi.write != 0) return false;
    if (!self.allow_nxt_reads and mi.read_nxt != 0) return false;
    if (!fl.closed) {
        var cur_b = bl;
        var hops: u16 = 0;
        while (cur_b != 0 and hops < 128) : (hops += 1) {
            const b = self.binds.items[cur_b - 1];
            cur_b = b.prev;
            if (b.kind != .slot and b.kind != .const_val and self.expr_refs_sym(e, b.sym)) {
                return false;
            }
        }
        if (cur_b != 0) return false;
    }
    return true;
}

const PairItem = struct { l: ExprId, r: ExprId };

fn try_push_tuple_kids(
    ci: *const core_ir.CoreIr,
    l: ExprId,
    r: ExprId,
    stk: []PairItem,
    sp: *usize,
    allow_empty: bool,
) ?bool {
    assert(l < ci.tags.len);
    assert(r < ci.tags.len);
    if (ci.tags[l] != .op or ci.op_of(l) != .tuple or
        ci.tags[r] != .op or ci.op_of(r) != .tuple) return false;
    const la = ci.ids_slice(ci.b[l], ci.c[l]);
    const ra = ci.ids_slice(ci.b[r], ci.c[r]);
    if (la.len != ra.len or (!allow_empty and la.len == 0) or sp.* + la.len > stk.len) return null;
    var k = la.len;
    while (k > 0) : (sp.* += 1) {
        k -= 1;
        stk[sp.*] = .{ .l = la[k], .r = ra[k] };
    }
    return true;
}

fn collect_tuple_eq_pairs(
    self: *const Compiler,
    lhs0: ExprId,
    rhs0: ExprId,
    out: *[16]TuplePair,
) ?usize {
    const ci = self.ir();
    assert(lhs0 < ci.tags.len);
    assert(rhs0 < ci.tags.len);
    const rl = peel_def0(self, lhs0);
    const rr = peel_def0(self, rhs0);
    if (ci.tags[rl] != .op or ci.op_of(rl) != .tuple or
        ci.tags[rr] != .op or ci.op_of(rr) != .tuple) return null;
    var stk: [16]PairItem = undefined;
    var sp: usize = 1;
    stk[0] = .{ .l = lhs0, .r = rhs0 };
    var n: usize = 0;
    var steps: u32 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        const p = stk[sp];
        const l = peel_def0(self, p.l);
        const r = peel_def0(self, p.r);
        if (try_push_tuple_kids(ci, l, r, &stk, &sp, false) orelse return null) continue;
        if (n >= out.len) return null;
        out[n] = .{
            .l = p.l,
            .r = p.r,
            .plain_vi = plain_unch_var(self, p.l, p.r) orelse ir_types.invalid_u16,
        };
        n += 1;
    }
    return if (sp == 0 and n > 0) n else null;
}

fn emit_tuple_eq_head(
    self: *Compiler,
    t: ir_comp_ctx.Task,
    is_last: bool,
    has_acc: bool,
    op_inst: ir_types.Inst,
) error{OutOfMemory}!void {
    assert(t.expr < self.ir().tags.len);
    assert(!has_acc or t.slot != ir_types.invalid_u16);
    _ = try self.emit(op_inst, t.expr);
    if (!has_acc) {
        if (!is_last) {
            const jpc = try self.emit(.{ .op = .jmp_false_keep }, t.expr);
            try self.patches.append(self.gpa, jpc);
        }
    } else {
        _ = try self.emit_loc(.store_local, t.slot, t.expr);
    }
}

fn emit_tuple_eq_tail_sc(
    self: *Compiler,
    t: ir_comp_ctx.Task,
    idx: usize,
    n: usize,
) error{OutOfMemory}!void {
    assert(idx < n);
    assert(t.slot != ir_types.invalid_u16);
    const strict_mask: u16 = @intCast(t.aux3);
    const can_sc = (strict_mask & (@as(u16, 1) << @intCast(idx))) == 0;
    if (idx + 1 < n and can_sc) {
        _ = try self.emit_loc(.load_local, t.slot, t.expr);
        const jpc = try self.emit(.{ .op = .jmp_false_keep }, t.expr);
        try self.patches.append(self.gpa, jpc);
    }
}

fn emit_tuple_eq_plain(
    self: *Compiler,
    t: ir_comp_ctx.Task,
    idx: usize,
    n: usize,
    vi: u16,
) error{OutOfMemory}!void {
    assert(idx < n);
    assert(vi < max_mask_vars);
    const has_acc = t.slot != ir_types.invalid_u16;
    const op_inst: ir_types.Inst = .{ .op = .eq_cur_nxt_var, .a = vi };
    if (!has_acc or idx == 0) return emit_tuple_eq_head(self, t, idx + 1 == n, has_acc, op_inst);
    _ = try self.emit_loc(.load_local, t.slot, t.expr);
    const jskip = try self.emit(.{ .op = .jmp_false }, t.expr);
    _ = try self.emit(op_inst, t.expr);
    _ = try self.emit_loc(.store_local, t.slot, t.expr);
    if (!self.aborted) self.code.items[jskip].a = self.rel_pc();
    try emit_tuple_eq_tail_sc(self, t, idx, n);
}

fn emit_tuple_eq_cmp(
    self: *Compiler,
    t: ir_comp_ctx.Task,
    idx: usize,
    n: usize,
) error{OutOfMemory}!void {
    assert(idx < n);
    assert(t.expr < self.ir().tags.len);
    const has_acc = t.slot != ir_types.invalid_u16;
    const op_inst: ir_types.Inst = .{ .op = .eq, .a = 2 };
    if (!has_acc or idx == 0) return emit_tuple_eq_head(self, t, idx + 1 == n, has_acc, op_inst);
    _ = try self.emit_loc(.load_local, t.slot, t.expr);
    const jskip = try self.emit(.{ .op = .jmp_false }, t.expr);
    _ = try self.emit(op_inst, t.expr);
    _ = try self.emit_loc(.store_local, t.slot, t.expr);
    const jdone = try self.emit(.{ .op = .jmp }, t.expr);
    if (!self.aborted) self.code.items[jskip].a = self.rel_pc();
    _ = try self.emit_op(.pop, t.expr);
    _ = try self.emit_op(.pop, t.expr);
    if (!self.aborted) self.code.items[jdone].a = self.rel_pc();
    try emit_tuple_eq_tail_sc(self, t, idx, n);
}

pub fn step_compile_unch_eq(
    self: *Compiler,
    ti: usize,
    lhs: ExprId,
    rhs: ExprId,
) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.step >= 10);
    assert(lhs < self.ir().tags.len);
    assert(rhs < self.ir().tags.len);
    var pairs: [16]TuplePair = undefined;
    const n = collect_tuple_eq_pairs(self, lhs, rhs, &pairs) orelse {
        self.aborted = true;
        return;
    };
    var idx: usize = (t.step - 10) >> 2;
    const phase: u16 = (t.step - 10) & 3;
    if (phase == 1) {
        assert(idx < n);
        self.tasks.items[ti].step = @intCast(10 + (idx << 2) + 2);
        try self.push_child(t, .{ .kind = .expr, .expr = pairs[idx].r });
        return;
    }
    if (phase == 2) {
        assert(idx < n);
        try emit_tuple_eq_cmp(self, t, idx, n);
        idx += 1;
    }
    while (idx < n and !self.aborted) : (idx += 1) {
        const p = pairs[idx];
        if (p.plain_vi != ir_types.invalid_u16) {
            try emit_tuple_eq_plain(self, t, idx, n, p.plain_vi);
            continue;
        }
        self.tasks.items[ti].step = @intCast(10 + (idx << 2) + 1);
        try self.push_child(t, .{ .kind = .expr, .expr = p.l });
        return;
    }
    if (t.slot != ir_types.invalid_u16) _ = try self.emit_loc(.load_local, t.slot, t.expr);
    if (!self.aborted) {
        const end_rel = self.rel_pc();
        for (self.patches.items[t.aux1..]) |jpc| self.code.items[jpc].a = end_rel;
    }
    self.patches.shrinkRetainingCapacity(t.aux1);
    if (t.slot != ir_types.invalid_u16) self.release_locals(@intCast(t.aux2));
    _ = self.tasks.pop();
}

pub fn emit_unch_eq_vars(
    self: *const Compiler,
    lhs0: ExprId,
    rhs0: ExprId,
    out: *[max_mask_vars]u16,
) ?usize {
    const ci = self.ir();
    assert(lhs0 < ci.tags.len);
    assert(rhs0 < ci.tags.len);
    var n: usize = 0;
    var stk: [32]PairItem = undefined;
    var sp: usize = 1;
    stk[0] = .{ .l = lhs0, .r = rhs0 };
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const p = stk[sp];
        const l = peel_def0(self, p.l);
        const r = peel_def0(self, p.r);
        if (try_push_tuple_kids(ci, l, r, &stk, &sp, true) orelse return null) continue;
        const vl = self.as_primed_var_id(l) orelse blk: {
            const c = self.as_cur_var_id(l) orelse return null;
            const rp = self.as_primed_var_id(r) orelse return null;
            if (c != rp) return null;
            break :blk rp;
        };
        if (self.as_cur_var_id(l) == null) {
            const cr = self.as_cur_var_id(r) orelse return null;
            if (vl != cr) return null;
        }
        if (vl >= max_mask_vars or n >= out.len) return null;
        out[n] = @intCast(vl);
        n += 1;
    }
    return if (sp == 0 and n > 0) n else null;
}

fn try_start_mixed_tuple_eq(
    self: *Compiler,
    ti: usize,
    lhs: ExprId,
    rhs: ExprId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(lhs < self.ir().tags.len);
    assert(rhs < self.ir().tags.len);
    const t = self.tasks.items[ti];
    var pairs: [16]TuplePair = undefined;
    const n = collect_tuple_eq_pairs(self, lhs, rhs, &pairs) orelse return false;
    var trail_safe = true;
    var strict_mask: u16 = 0;
    var k = n;
    while (k > 0) {
        k -= 1;
        if (!trail_safe) strict_mask |= @as(u16, 1) << @intCast(k);
        const p = pairs[k];
        const safe = p.plain_vi != ir_types.invalid_u16 or
            (expr_strict_total(self, p.l, t.bind_limit) and
                expr_strict_total(self, p.r, t.bind_limit));
        trail_safe = trail_safe and safe;
    }
    var acc_slot: u16 = ir_types.invalid_u16;
    const saved = self.next_local;
    if (strict_mask != 0) {
        assert((strict_mask & 1) != 0);
        if (@as(usize, self.next_local) + 1 + self.def_thunk_len > ir_common.max_unit_locals) {
            return false;
        }
        acc_slot = self.alloc_locals(1).?;
    }
    const pbase: u32 = @intCast(self.patches.items.len);
    self.tasks.items[ti].step = 10;
    self.tasks.items[ti].slot = acc_slot;
    self.tasks.items[ti].aux1 = pbase;
    self.tasks.items[ti].aux2 = saved;
    self.tasks.items[ti].aux3 = strict_mask;
    self.tasks.items[ti].aux4 = 0;
    try step_compile_unch_eq(self, ti, lhs, rhs);
    return true;
}

pub fn try_compile_unch_eq(
    self: *Compiler,
    ti: usize,
    lhs: ExprId,
    rhs: ExprId,
    is_action: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(lhs < self.ir().tags.len);
    assert(rhs < self.ir().tags.len);
    var vars: [max_mask_vars]u16 = undefined;
    if (self.emit_unch_eq_vars(lhs, rhs, &vars)) |n| {
        const t = self.tasks.items[ti];
        _ = self.tasks.pop();
        if (is_action) {
            for (vars[0..n]) |vi| _ = try self.emit(.{ .op = .unchanged_var, .a = vi }, t.expr);
            return true;
        }
        var jpcs: [max_mask_vars]u32 = undefined;
        var jn: usize = 0;
        for (vars[0..n], 0..) |vi, i| {
            _ = try self.emit(.{ .op = .eq_cur_nxt_var, .a = vi }, t.expr);
            if (i + 1 < n) {
                jpcs[jn] = try self.emit(.{ .op = .jmp_false_keep, .a = 0 }, t.expr);
                jn += 1;
            }
        }
        if (!self.aborted and jn > 0) {
            const end_rel = self.rel_pc();
            for (jpcs[0..jn]) |jpc| self.code.items[jpc].a = end_rel;
        }
        return true;
    }
    if (is_action) return false;
    return try_start_mixed_tuple_eq(self, ti, lhs, rhs);
}

pub const Except1Match = struct {
    vi: u16 = 0,
    mode: u8,
    key: ExprId,
    rhs: ExprId,
};

pub fn match_single_except1(self: *const Compiler, ex_expr: ExprId) ?Except1Match {
    const ci = self.ir();
    assert(ci.tags[ex_expr] == .except_one);
    const es = ci.except_steps[ci.a[ex_expr]];
    if (es.is_field) return null;
    if (ci.tags[es.base] == .except_one) return null;
    if (!self.expr_refs_sym(es.val_expr, es.val_sym)) {
        return .{ .mode = 0, .key = es.key_or_field, .rhs = es.val_expr };
    }
    if (ci.tags[es.val_expr] == .op) {
        const op = ci.op_of(es.val_expr);
        const args = ci.ids_slice(ci.b[es.val_expr], ci.c[es.val_expr]);
        if (args.len == 2 and ci.tags[args[0]] == .local_ref and ci.a[args[0]] == es.val_sym and
            !self.expr_refs_sym(args[1], es.val_sym))
        {
            if (op == .add) return .{ .mode = 1, .key = es.key_or_field, .rhs = args[1] };
            if (op == .sub) return .{ .mode = 2, .key = es.key_or_field, .rhs = args[1] };
        }
    }
    return null;
}

pub fn match_except1_rhs(self: *const Compiler, lhs0: ExprId, rhs0: ExprId) ?Except1Match {
    const ci = self.ir();
    const lhs = self.unwrap_pure_expr(lhs0);
    const rhs = self.unwrap_pure_expr(rhs0);
    const vi = self.as_primed_var_id(lhs) orelse return null;
    if (vi >= max_mask_vars or ci.tags[rhs] != .except_one) return null;
    const es = ci.except_steps[ci.a[rhs]];
    if ((self.as_cur_var_id(es.base) orelse invalid) != vi) return null;
    var m = self.match_single_except1(rhs) orelse return null;
    m.vi = @intCast(vi);
    return m;
}
