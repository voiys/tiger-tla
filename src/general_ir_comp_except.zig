//! CoreIR function apply, field access, records and EXCEPT lowering.
//! Zero imports of `ast.zig` or `eval.zig`.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const ir_comp_varref = @import("general_ir_comp_varref.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const StrId = core_ir.StrId;
const VarRef = ir_comp_varref.VarRef;
const invalid = core_ir.invalid_id;
const max_mask_vars = general_ir.max_mask_vars;

const UnwrappedExpr = struct {
    expr: ExprId,
    bl: u16,
    unwrapped: bool,
};

fn is_total_proj_expr(self: *const Compiler, expr0: ExprId, bl0: u16) bool {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(bl0 <= self.binds.items.len);
    var cur = expr0;
    var bl = bl0;
    var hops: u8 = 0;
    while (hops < 6) : (hops += 1) {
        const e = self.unwrap_pure_expr(cur);
        if (ci.meta[e].flags.may_error) return false;
        switch (ci.tags[e]) {
            .bool_lit, .int_lit, .str_lit, .const_val => return true,
            .state_var => return ci.b[e] == 0 and ci.a[e] < self.model.var_count,
            .local_ref => {
                const sym = ci.a[e];
                if (ci.syms[sym].nxt_phase_lost) return false;
                const lb = self.lookup_bind(sym, bl) orelse return false;
                if (lb.kind == .slot or lb.kind == .const_val) return true;
                if (lb.kind != .thunk) return false;
                cur = lb.expr;
                bl = lb.bind_base;
            },
            else => return false,
        }
    }
    return false;
}

fn unwrap_thunk_chain(self: *const Compiler, expr0: ExprId, bl0: u16) UnwrappedExpr {
    const ci = self.ir();
    assert(expr0 < ci.tags.len);
    assert(bl0 <= self.binds.items.len);
    var cur = self.unwrap_pure_expr(expr0);
    var bl = bl0;
    var unwrapped = false;
    var hops: u8 = 0;
    while (hops < 6 and ci.tags[cur] == .local_ref) : (hops += 1) {
        const sym = ci.a[cur];
        if (ci.syms[sym].nxt_phase_lost) break;
        const lb = self.lookup_bind(sym, bl) orelse break;
        if (lb.kind != .thunk) break;
        cur = self.unwrap_pure_expr(lb.expr);
        bl = lb.bind_base;
        unwrapped = true;
    }
    return .{ .expr = cur, .bl = bl, .unwrapped = unwrapped };
}

fn as_var_ref_bound(
    self: *const Compiler,
    expr0: ExprId,
    bl0: u16,
    primed: bool,
    allow_any: bool,
) ?VarRef {
    assert(expr0 < self.ir().tags.len);
    assert(bl0 <= self.binds.items.len);
    if (primed) return self.as_var_ref(expr0, allow_any);
    const u = unwrap_thunk_chain(self, expr0, bl0);
    return self.as_var_ref(u.expr, allow_any);
}

pub fn compile_fcn_apply(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .fcn_apply);
    const fcn = ci.a[t.expr];
    const args_start = ci.b[t.expr];
    const args_len = ci.c[t.expr];
    const args = ci.ids_slice(args_start, args_len);
    if (args.len == 0) {
        self.aborted = true;
        return;
    }
    if (t.step == 0) {
        if (try self.try_compile_rec_fcn_apply(ti, fcn, args)) return;
        if (try self.try_compile_beta_fcn_apply(ti, fcn, args_start, args_len)) return;
        if (try try_compile_fused_fcn_apply(self, ti, fcn, args)) return;
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = fcn, .lazy = true });
        return;
    }
    if (t.step == 10 or t.step == 11) {
        _ = self.tasks.pop();
        const op: ir_comp_ctx.Op = if (t.step == 10) .load_cur_var_idx1 else .load_cur_var_idx2;
        _ = try self.emit(.{
            .op = op,
            .flags = @intCast(t.aux2),
            .a = @intCast(t.aux1),
        }, t.expr);
        return;
    }
    const idx: usize = t.step - 1;
    if (idx < args.len) {
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{ .kind = .expr, .expr = args[idx] });
        return;
    }
    _ = self.tasks.pop();
    if (args.len > 1) _ = try self.emit(.{ .op = .mk_tuple, .a = @intCast(args.len) }, t.expr);
    _ = try self.emit(.{ .op = .fcn_apply, .a = 1 }, t.expr);
}

fn try_compile_fused_fcn_apply(
    self: *Compiler,
    ti: usize,
    fcn: ExprId,
    args: []const ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(fcn < ci.tags.len);
    const t = self.tasks.items[ti];
    if (args.len == 1) {
        if (as_var_ref_bound(self, fcn, t.bind_limit, t.primed, true)) |vr| {
            if (vr.vi >= max_mask_vars) return false;
            self.tasks.items[ti].step = 10;
            self.tasks.items[ti].aux1 = vr.vi;
            self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
            try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
            return true;
        }
        return try_compile_fused_idx2_apply(self, ti, fcn, args[0]);
    }
    if (args.len == 2) {
        if (as_var_ref_bound(self, fcn, t.bind_limit, t.primed, true)) |vr| {
            if (vr.vi >= max_mask_vars) return false;
            self.tasks.items[ti].step = 11;
            self.tasks.items[ti].aux1 = vr.vi;
            self.tasks.items[ti].aux2 = 2 | @as(u32, @intFromBool(vr.is_nxt));
            try self.push_child(t, .{ .kind = .expr, .expr = args[1] });
            try self.push_child(t, .{ .kind = .expr, .expr = args[0] });
            return true;
        }
    }
    return false;
}

fn try_compile_fused_idx2_apply(
    self: *Compiler,
    ti: usize,
    fcn: ExprId,
    arg0: ExprId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(fcn < ci.tags.len);
    const t = self.tasks.items[ti];
    var f = self.unwrap_pure_expr(fcn);
    var f_bl = t.bind_limit;
    var from_thunk = false;
    if (!t.primed and ci.tags[f] == .local_ref and !ci.syms[ci.a[f]].nxt_phase_lost) {
        if (self.lookup_bind(ci.a[f], f_bl)) |lb| {
            if (lb.kind == .thunk) {
                f = self.unwrap_pure_expr(lb.expr);
                f_bl = lb.bind_base;
                from_thunk = true;
            }
        }
    }
    if (ci.tags[f] != .fcn_apply) return false;
    const a2 = ci.ids_slice(ci.b[f], ci.c[f]);
    if (a2.len != 1) return false;
    if (from_thunk and !is_total_proj_expr(self, a2[0], f_bl)) return false;
    const vr = as_var_ref_bound(self, ci.a[f], f_bl, t.primed, true) orelse return false;
    if (vr.vi >= max_mask_vars) return false;
    self.tasks.items[ti].step = 11;
    self.tasks.items[ti].aux1 = vr.vi;
    self.tasks.items[ti].aux2 = @intFromBool(vr.is_nxt);
    // LIFO stack: evaluate k1 (a2[0]) before k2 (arg0).
    try self.push_child(t, .{ .kind = .expr, .expr = arg0 });
    try self.push_child(t, .{ .kind = .expr, .expr = a2[0], .bind_limit = f_bl });
    return true;
}

fn try_emit_fused_idx_field(
    self: *Compiler,
    ti: usize,
    expr: ExprId,
    bl: u16,
    field: StrId,
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(expr < ci.tags.len);
    if (ci.tags[expr] != .fcn_apply) return false;
    const fargs = ci.ids_slice(ci.b[expr], ci.c[expr]);
    if (fargs.len != 1) return false;
    const t = self.tasks.items[ti];
    if (as_var_ref_bound(self, ci.a[expr], bl, t.primed, true)) |vr| {
        if (vr.vi >= max_mask_vars) return false;
        const fi = (try self.intern_field(field)) orelse return false;
        self.tasks.items[ti] = .{
            .kind = .field_proj,
            .expr = t.expr,
            .primed = t.primed,
            .step = 10,
            .aux1 = vr.vi,
            .aux2 = @intFromBool(vr.is_nxt),
            .aux4 = fi,
        };
        try self.push_expr_lazy(fargs[0], t.primed, false, bl);
        return true;
    }
    const inner = if (t.primed)
        UnwrappedExpr{ .expr = self.unwrap_pure_expr(ci.a[expr]), .bl = bl, .unwrapped = false }
    else
        unwrap_thunk_chain(self, ci.a[expr], bl);
    if (ci.tags[inner.expr] != .fcn_apply) return false;
    const a1 = ci.ids_slice(ci.b[inner.expr], ci.c[inner.expr]);
    if (a1.len != 1) return false;
    if (inner.unwrapped and !is_total_proj_expr(self, a1[0], inner.bl)) return false;
    const vr = as_var_ref_bound(self, ci.a[inner.expr], inner.bl, t.primed, true) orelse
        return false;
    if (vr.vi >= max_mask_vars) return false;
    const fi = (try self.intern_field(field)) orelse return false;
    self.tasks.items[ti] = .{
        .kind = .field_proj,
        .expr = t.expr,
        .primed = t.primed,
        .step = 11,
        .aux1 = vr.vi,
        .aux2 = @intFromBool(vr.is_nxt),
        .aux4 = fi,
    };
    // LIFO stack: evaluate k1 (a1[0]) before k2 (fargs[0]).
    try self.push_expr_lazy(fargs[0], t.primed, false, bl);
    try self.push_expr_lazy(a1[0], t.primed, false, inner.bl);
    return true;
}

pub fn try_compile_fused_field_access(
    self: *Compiler,
    ti: usize,
    rec0: ExprId,
    field: StrId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(rec0 < self.ir().tags.len);
    const t = self.tasks.items[ti];
    const base = if (t.primed)
        UnwrappedExpr{
            .expr = self.unwrap_pure_expr(rec0),
            .bl = t.bind_limit,
            .unwrapped = false,
        }
    else
        unwrap_thunk_chain(self, rec0, t.bind_limit);
    if (self.as_var_ref(base.expr, true)) |vr| {
        if (vr.vi >= max_mask_vars) return false;
        const fi = (try self.intern_field(field)) orelse return false;
        _ = self.tasks.pop();
        _ = try self.emit(.{
            .op = .load_cur_var_field,
            .flags = @intFromBool(vr.is_nxt),
            .a = @intCast(vr.vi),
            .b = fi,
        }, t.expr);
        return true;
    }
    return try_emit_fused_idx_field(self, ti, base.expr, base.bl, field);
}

fn match_total_record_field(
    self: *const Compiler,
    rec: ExprId,
    bl: u16,
    field: StrId,
) ?ExprId {
    const ci = self.ir();
    assert(ci.tags[rec] == .record);
    assert(bl <= self.binds.items.len);
    const fs = ci.fields_slice(ci.a[rec], ci.b[rec]);
    var match_e: ExprId = invalid;
    for (fs) |f| {
        if (f.name == field) {
            if (match_e != invalid) return null;
            match_e = f.expr;
        } else if (!is_total_proj_expr(self, f.expr, bl)) {
            return null;
        }
    }
    return if (match_e != invalid) match_e else null;
}

pub fn compile_field_access(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .field_get);
    assert(ti < self.tasks.items.len);
    const rec = ci.a[t.expr];
    const field = ci.b[t.expr];
    if (t.step == 0) {
        if (try self.try_compile_fused_field_access(ti, rec, field)) return;
        const proj = if (t.primed)
            UnwrappedExpr{
                .expr = self.unwrap_pure_expr(rec),
                .bl = t.bind_limit,
                .unwrapped = false,
            }
        else
            unwrap_thunk_chain(self, rec, t.bind_limit);
        if (ci.tags[proj.expr] == .record) {
            if (match_total_record_field(self, proj.expr, proj.bl, field)) |match_e| {
                self.tasks.items[ti].expr = match_e;
                self.tasks.items[ti].bind_limit = proj.bl;
                return;
            }
        }
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = rec, .lazy = t.lazy });
        return;
    }
    const fi = (try self.intern_field(field)) orelse return;
    _ = self.tasks.pop();
    _ = try self.emit(.{ .op = .field_access, .a = fi }, t.expr);
}

pub fn step_compile_field_proj(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    assert(t.kind == .field_proj);
    assert(ti < self.tasks.items.len);
    if (t.step == 10 or t.step == 11) {
        _ = self.tasks.pop();
        const op: ir_comp_ctx.Op = if (t.step == 10)
            .load_cur_var_idx1_field
        else
            .load_cur_var_idx2_field;
        _ = try self.emit(.{
            .op = op,
            .flags = @intCast(t.aux2),
            .a = @intCast(t.aux1),
            .b = @intCast(t.aux4),
        }, t.expr);
        return;
    }
    self.aborted = true;
}

pub fn compile_record_like(self: *Compiler, ti: usize, is_set: bool) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ti < self.tasks.items.len);
    assert(ci.tags[t.expr] == (if (is_set) core_ir.ExprTag.record_set else core_ir.ExprTag.record));
    const fs = ci.fields_slice(ci.a[t.expr], ci.b[t.expr]);
    if ((is_set and fs.len > 32) or fs.len > std.math.maxInt(u16)) {
        self.aborted = true;
        return;
    }
    if (t.step < fs.len) {
        const f = fs[t.step];
        const fi = (try self.intern_field(f.name)) orelse return;
        if (t.step == 0) {
            self.tasks.items[ti].aux1 = @intCast(self.patches.items.len);
        }
        try self.patches.append(self.gpa, fi);
        self.tasks.items[ti].step = t.step + 1;
        try self.push_child(t, .{ .kind = .expr, .expr = f.expr, .lazy = !is_set and t.lazy });
        return;
    }
    const fbase = t.aux1;
    const fids = self.patches.items[fbase..];
    var fstart: u16 = 0;
    if (fids.len > 0) {
        fstart = @intCast(self.field_names.items.len);
        for (fids) |fi| {
            const s = self.field_names.items[fi];
            if (self.field_names.items.len >= std.math.maxInt(u16)) {
                self.aborted = true;
                return;
            }
            try self.field_names.append(self.gpa, s);
        }
    }
    self.patches.shrinkRetainingCapacity(fbase);
    _ = self.tasks.pop();
    _ = try self.emit(.{
        .op = if (is_set) .mk_rec_set else .mk_record,
        .a = @intCast(fs.len),
        .b = fstart,
    }, t.expr);
}

const FlatFrame = struct {
    rev: [16]core_ir.ExceptStep = undefined,
    rem: usize = 0,
};

fn collect_except_chain_on_sym(
    self: *const Compiler,
    root: ExprId,
    outer_syms: []const SymId,
    out_rev: *[16]core_ir.ExceptStep,
) ?usize {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(outer_syms.len >= 1);
    if (ci.tags[root] != .except_one) return null;
    const base_sym = outer_syms[outer_syms.len - 1];
    var n: usize = 0;
    var cur = root;
    while (ci.tags[cur] == .except_one and n < out_rev.len) {
        const es = ci.except_steps[ci.a[cur]];
        out_rev[n] = es;
        n += 1;
        cur = es.base;
    }
    if (ci.tags[cur] != .local_ref or ci.a[cur] != base_sym) return null;
    for (out_rev[0..n]) |es| {
        if (!es.is_field and self.expr_refs_any_sym(es.key_or_field, outer_syms)) return null;
    }
    return n;
}

fn leaf_val_aliases_outer(
    self: *const Compiler,
    val_expr: ExprId,
    val_sym: SymId,
    outer_syms: []const SymId,
) bool {
    assert(val_expr < self.ir().tags.len);
    assert(outer_syms.len >= 1);
    for (outer_syms) |os| {
        if (os != val_sym and self.expr_refs_sym(val_expr, os)) return true;
    }
    return false;
}

fn try_collect_nested_except(
    self: *const Compiler,
    root: ExprId,
    outer_sym: SymId,
    prefix: ir_comp_ctx.ExceptPathKey,
    out_steps: *std.ArrayList(ir_comp_ctx.FlatExceptStep),
) error{OutOfMemory}!bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(outer_sym != invalid);
    var path: [8]ir_comp_ctx.ExceptPathKey = undefined;
    var outer_syms: [8]SymId = undefined;
    var frames: [7]FlatFrame = undefined;
    path[0] = prefix;
    outer_syms[0] = outer_sym;
    const n0 = collect_except_chain_on_sym(self, root, outer_syms[0..1], &frames[0].rev) orelse
        return false;
    frames[0].rem = n0;
    const saved_len = out_steps.items.len;
    var sp: usize = 1;
    var steps: u32 = 0;
    while (sp > 0 and steps < 128) : (steps += 1) {
        const d = sp - 1;
        if (frames[d].rem == 0) {
            sp -= 1;
            continue;
        }
        frames[d].rem -= 1;
        const es = frames[d].rev[frames[d].rem];
        const next_depth = d + 2;
        path[d + 1] = .{ .is_field = es.is_field, .key_or_field = es.key_or_field };
        outer_syms[d + 1] = es.val_sym;
        if (next_depth < path.len and ci.tags[es.val_expr] == .except_one) {
            if (collect_except_chain_on_sym(
                self,
                es.val_expr,
                outer_syms[0..next_depth],
                &frames[sp].rev,
            )) |nc| {
                frames[sp].rem = nc;
                sp += 1;
                continue;
            }
        }
        if (leaf_val_aliases_outer(self, es.val_expr, es.val_sym, outer_syms[0 .. d + 1]) or
            out_steps.items.len - saved_len >= 64)
        {
            out_steps.shrinkRetainingCapacity(saved_len);
            return false;
        }
        var fs: ir_comp_ctx.FlatExceptStep = .{
            .path_len = @intCast(next_depth),
            .val_sym = es.val_sym,
            .val_expr = es.val_expr,
        };
        @memcpy(fs.path[0..next_depth], path[0..next_depth]);
        try out_steps.append(self.gpa, fs);
    }
    if (sp > 0) {
        out_steps.shrinkRetainingCapacity(saved_len);
        return false;
    }
    assert(out_steps.items.len > saved_len);
    return true;
}

pub fn flatten_except_chain(
    self: *Compiler,
    root: ExprId,
    out_steps: *std.ArrayList(ir_comp_ctx.FlatExceptStep),
) error{OutOfMemory}!ExprId {
    const ci = self.ir();
    assert(root < ci.tags.len);
    var rev: [32]core_ir.ExceptStep = undefined;
    var n: usize = 0;
    var cur = root;
    while (ci.tags[cur] == .except_one and n < rev.len) {
        const es = ci.except_steps[ci.a[cur]];
        rev[n] = es;
        n += 1;
        cur = es.base;
    }
    var k = n;
    while (k > 0) {
        k -= 1;
        const es = rev[k];
        const pkey: ir_comp_ctx.ExceptPathKey = .{
            .is_field = es.is_field,
            .key_or_field = es.key_or_field,
        };
        if (try try_collect_nested_except(self, es.val_expr, es.val_sym, pkey, out_steps)) {
            continue;
        }
        var fs: ir_comp_ctx.FlatExceptStep = .{
            .path_len = 1,
            .val_sym = es.val_sym,
            .val_expr = es.val_expr,
        };
        fs.path[0] = pkey;
        try out_steps.append(self.gpa, fs);
    }
    return cur;
}

pub fn compile_except_one(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(ci.tags[t.expr] == .except_one);
    const es = ci.except_steps[ci.a[t.expr]];
    if (t.step == 0) {
        self.tasks.items[ti].step = 1;
        try self.push_child(t, .{ .kind = .expr, .expr = es.base });
        return;
    }
    if (t.step == 1) {
        const saved = self.next_local;
        const at_slot = self.alloc_locals(1) orelse return;
        self.tasks.items[ti].slot = at_slot;
        self.tasks.items[ti].aux1 = saved;
        self.tasks.items[ti].step = 2;
        if (es.is_field) {
            const kv = self.pool.mk_str(es.key_or_field) catch {
                self.aborted = true;
                return;
            };
            const kci = (try self.intern_const(kv)) orelse return;
            _ = try self.emit(.{ .op = .load_const, .a = kci }, t.expr);
            return;
        }
        try self.push_child(t, .{ .kind = .expr, .expr = es.key_or_field });
        return;
    }
    if (t.step == 2) {
        const spc = try self.emit(.{ .op = .except_step, .flags = 1, .a = t.slot, .c = 0 }, t.expr);
        const bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.push_bind(.{
            .sym = es.val_sym,
            .kind = .slot,
            .prev = t.bind_limit,
            .slot = t.slot,
        })) orelse return;
        self.tasks.items[ti].aux2 = spc;
        self.tasks.items[ti].aux3 = bbase;
        self.tasks.items[ti].step = 3;
        try self.push_expr_lazy(es.val_expr, t.primed, false, head);
        return;
    }
    if (t.step == 3) {
        self.binds.shrinkRetainingCapacity(t.aux3);
        _ = try self.emit(.{ .op = .except_unwind, .a = 1 }, t.expr);
        self.code.items[t.aux2].b = self.rel_pc();
        self.release_locals(@intCast(t.aux1));
        _ = self.tasks.pop();
        return;
    }
    self.aborted = true;
}

pub fn try_compile_except_var(
    self: *Compiler,
    ti: usize,
    vi: u16,
    ex_expr: ExprId,
) error{OutOfMemory}!bool {
    assert(ti < self.tasks.items.len);
    assert(vi < max_mask_vars);
    const t = self.tasks.items[ti];
    const ubase: u32 = @intCast(self.flat_except.items.len);
    const base = try self.flatten_except_chain(ex_expr, &self.flat_except);
    if ((self.as_cur_var_id_bound(base, t.bind_limit) orelse invalid) != vi) {
        self.flat_except.shrinkRetainingCapacity(ubase);
        return false;
    }
    const uend: u32 = @intCast(self.flat_except.items.len);
    if (uend == ubase) return false;
    const saved = self.next_local;
    const at_slot = self.alloc_locals(1) orelse {
        self.flat_except.shrinkRetainingCapacity(ubase);
        return false;
    };
    const cidx: u32 = @intCast(self.ev_ctxs.items.len);
    try self.ev_ctxs.append(self.gpa, .{ .var_idx = vi, .ubase = ubase, .uend = uend });
    _ = try self.emit(.{ .op = .except_var_begin, .flags = 0, .a = vi }, ex_expr);
    const pbase: u32 = @intCast(self.patches.items.len);
    self.tasks.items[ti] = .{
        .kind = .except_var,
        .expr = ex_expr,
        .bind_limit = t.bind_limit,
        .slot = at_slot,
        .aux1 = cidx,
        .aux2 = 0, // phase: 0=key, 1=step, 2=after val
        .aux3 = saved,
        .aux4 = pbase,
    };
    return true;
}

pub fn step_compile_except_var(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const cidx: usize = t.aux1;
    assert(t.kind == .except_var);
    assert(cidx < self.ev_ctxs.items.len);
    const ctx = self.ev_ctxs.items[cidx];
    const n_steps: u16 = @intCast(ctx.uend - ctx.ubase);
    const u_idx = t.step >> 4;
    const p_idx = t.step & 0xF;
    const phase = t.aux2 & 3;
    const bbase = t.aux2 >> 2;
    if (u_idx >= n_steps) {
        _ = try self.emit(.{ .op = .except_var_end, .a = ctx.var_idx }, t.expr);
        self.release_locals(@intCast(t.aux3));
        self.flat_except.shrinkRetainingCapacity(ctx.ubase);
        _ = self.ev_ctxs.pop();
        _ = self.tasks.pop();
        return;
    }
    const st = self.flat_except.items[ctx.ubase + u_idx];
    assert(p_idx < st.path_len);
    if (phase == 0) {
        self.tasks.items[ti].aux2 = (bbase << 2) | 1;
        const pk = st.path[p_idx];
        if (pk.is_field) {
            const kv = self.pool.mk_str(pk.key_or_field) catch {
                self.aborted = true;
                return;
            };
            const kci = (try self.intern_const(kv)) orelse return;
            _ = try self.emit(.{ .op = .load_const, .a = kci }, t.expr);
        } else {
            try self.push_child(t, .{ .kind = .expr, .expr = pk.key_or_field, .primed = false });
        }
        return;
    }
    if (phase == 1) {
        const is_last = p_idx + 1 == st.path_len;
        const uses_at = self.expr_refs_sym(st.val_expr, st.val_sym);
        const fl: u8 = if (!is_last) 0 else if (uses_at) 1 else 2;
        const spc = try self.emit(.{
            .op = .except_var_step,
            .flags = fl,
            .a = t.slot,
            .c = @intCast(p_idx),
        }, t.expr);
        try self.patches.append(self.gpa, spc);
        if (!is_last) {
            self.tasks.items[ti].step = (u_idx << 4) | (p_idx + 1);
            self.tasks.items[ti].aux2 = (bbase << 2) | 0;
            return;
        }
        const new_bbase: u32 = @intCast(self.binds.items.len);
        const head = (try self.bind_slot(st.val_sym, t.bind_limit, t.slot)) orelse return;
        self.tasks.items[ti].aux2 = (new_bbase << 2) | 2;
        try self.push_expr_lazy(st.val_expr, false, false, head);
        return;
    }
    self.binds.shrinkRetainingCapacity(bbase);
    _ = try self.emit_loc(.except_var_write, st.path_len, t.expr);
    const skip_rel = self.rel_pc();
    for (self.patches.items[t.aux4..]) |spc| self.code.items[spc].b = skip_rel;
    self.patches.shrinkRetainingCapacity(t.aux4);
    self.tasks.items[ti].step = (u_idx + 1) << 4;
    self.tasks.items[ti].aux2 = 0;
}
