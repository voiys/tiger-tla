//! CoreIR ENABLED, UNCHANGED equality peeling and single-EXCEPT matching.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");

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
    var cur = self.unwrap_pure_expr(expr0);
    var hops: u8 = 0;
    while (hops < 8 and ci.tags[cur] == .op_call and ci.c[cur] == 0) : (hops += 1) {
        const sinfo = ci.syms[ci.a[cur]];
        if (sinfo.def_idx == invalid or sinfo.def_idx >= self.model.defs.len) break;
        const def = self.def_of(sinfo.def_idx);
        if (def.is_recursive or def.params.len != 0) break;
        cur = self.unwrap_pure_expr(def.body);
    }
    return cur;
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
    var stk: [32]struct { l: ExprId, r: ExprId } = undefined;
    var sp: usize = 1;
    stk[0] = .{ .l = lhs0, .r = rhs0 };
    var steps: u32 = 0;
    while (sp > 0 and steps < 64) : (steps += 1) {
        sp -= 1;
        const p = stk[sp];
        const l = peel_def0(self, p.l);
        const r = peel_def0(self, p.r);
        if (ci.tags[l] == .op and ci.op_of(l) == .tuple and
            ci.tags[r] == .op and ci.op_of(r) == .tuple)
        {
            const la = ci.ids_slice(ci.b[l], ci.c[l]);
            const ra = ci.ids_slice(ci.b[r], ci.c[r]);
            if (la.len != ra.len or sp + la.len > stk.len) return null;
            var k = la.len;
            while (k > 0) : (sp += 1) {
                k -= 1;
                stk[sp] = .{ .l = la[k], .r = ra[k] };
            }
            continue;
        }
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

pub fn try_compile_unch_eq(
    self: *Compiler,
    ti: usize,
    lhs: ExprId,
    rhs: ExprId,
    is_action: bool,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    var vars: [max_mask_vars]u16 = undefined;
    const n = self.emit_unch_eq_vars(lhs, rhs, &vars) orelse return false;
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
