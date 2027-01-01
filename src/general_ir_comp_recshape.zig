//! Inductive `fixed_record` and `fixed_fcn -> fixed_record` variable shape prover over
//! `Init` and `Next` actions. Proves exact record field sets without relying on invariants,
//! enabling sound decomposition of `v' = [f |-> e]` and zero-materialization dyadic folds.
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.
const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const general_ir = @import("general_ir.zig");
const intern = @import("intern.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_types = @import("general_ir_types.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const StrId = intern.StrId;
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const invalid = core_ir.invalid_id;
const invalid_u16 = ir_types.invalid_u16;
const max_mask_vars = general_ir.max_mask_vars;

pub const max_fields: usize = 8;

pub const FixedRecShape = struct {
    len: u8 = 0,
    names: [max_fields]StrId = @splat(invalid),

    pub fn eql(a: FixedRecShape, b: FixedRecShape) bool {
        assert(a.len <= max_fields);
        assert(b.len <= max_fields);
        if (a.len != b.len) return false;
        return std.mem.eql(StrId, a.names[0..a.len], b.names[0..b.len]);
    }

    pub fn matches_fields(self: FixedRecShape, fs: []const core_ir.CoreField) bool {
        assert(self.len <= max_fields);
        assert(fs.len <= std.math.maxInt(u16));
        if (self.len == 0 or fs.len != self.len) return false;
        const other = shape_from_fields(fs) orelse return false;
        return self.eql(other);
    }

    pub fn is_dyadic_shape(self: FixedRecShape, den_s: StrId, num_s: StrId) bool {
        assert(self.len <= max_fields);
        assert(den_s != num_s);
        if (self.len != 2) return false;
        const lo = @min(den_s, num_s);
        const hi = @max(den_s, num_s);
        return self.names[0] == lo and self.names[1] == hi;
    }
};

fn dyadic_shape(self: *const Compiler) ?FixedRecShape {
    assert(self.model.var_names.len == self.model.var_count);
    assert(max_fields >= 2);
    const den_s = self.strings.lookup("den") orelse return null;
    const num_s = self.strings.lookup("num") orelse return null;
    if (den_s == num_s) return null;
    var sh: FixedRecShape = .{ .len = 2 };
    sh.names[0] = @min(den_s, num_s);
    sh.names[1] = @max(den_s, num_s);
    return sh;
}

fn shape_from_fields(fs: []const core_ir.CoreField) ?FixedRecShape {
    assert(fs.len <= std.math.maxInt(u16));
    assert(max_fields <= 16);
    if (fs.len == 0 or fs.len > max_fields) return null;
    var sh: FixedRecShape = .{ .len = @intCast(fs.len) };
    for (fs, 0..) |f, i| {
        if (f.name == invalid) return null;
        var j = i;
        while (j > 0 and sh.names[j - 1] > f.name) : (j -= 1) {
            sh.names[j] = sh.names[j - 1];
        }
        sh.names[j] = f.name;
    }
    var k: usize = 1;
    while (k < fs.len) : (k += 1) {
        if (sh.names[k - 1] == sh.names[k]) return null;
    }
    return sh;
}

fn nonrec_def_idx(self: *const Compiler, e: ExprId) ?u32 {
    const ci = self.ir();
    assert(e < ci.tags.len);
    assert(ci.tags[e] == .op_call);
    const sinfo = ci.syms[ci.a[e]];
    if (sinfo.nxt_phase_lost or sinfo.def_idx == invalid) return null;
    if (sinfo.def_idx >= self.model.defs.len) return null;
    const def = self.def_of(sinfo.def_idx);
    if (def.is_recursive or def.impure or def.body == invalid) return null;
    return sinfo.def_idx;
}

fn nonrec_def_body(self: *const Compiler, e: ExprId) ?ExprId {
    const di = nonrec_def_idx(self, e) orelse return null;
    return self.def_of(di).body;
}

fn merge_shape(dst: *?FixedRecShape, cand: FixedRecShape) bool {
    assert(cand.len > 0);
    assert(cand.len <= max_fields);
    if (dst.*) |prev| return prev.eql(cand);
    dst.* = cand;
    return true;
}

fn shape_from_val(pool: *const ValuePool, v: ValueId, allow_rec_set: bool) ?FixedRecShape {
    assert(v != value.none);
    assert(pool.consistent());
    const e = pool.get(v);
    if (e.tag != .record and !(allow_rec_set and e.tag == .rec_set)) return null;
    if (e.n == 0 or e.n > max_fields) return null;
    const kids = pool.kids_slice(v);
    var sh: FixedRecShape = .{ .len = @intCast(e.n) };
    for (0..e.n) |i| {
        const nm: StrId = kids[i];
        if (nm == invalid or (i > 0 and nm <= sh.names[i - 1])) return null;
        sh.names[i] = nm;
    }
    return sh;
}

fn shape_from_const_set(pool: *const ValuePool, v: ValueId) ?FixedRecShape {
    assert(v != value.none);
    assert(pool.consistent());
    const e = pool.get(v);
    if (e.tag == .rec_set) return shape_from_val(pool, v, true);
    if (e.tag != .set_enum or !e.fin or e.n == 0) return null;
    const kids = pool.kids_slice(v);
    var out: ?FixedRecShape = null;
    for (kids) |k| {
        const sh = shape_from_val(pool, k, false) orelse return null;
        if (!merge_shape(&out, sh)) return null;
    }
    return out;
}

fn shape_from_const_fcn(pool: *const ValuePool, v: ValueId) ?FixedRecShape {
    assert(v != value.none);
    assert(pool.consistent());
    const e = pool.get(v);
    if (e.tag != .fcn and e.tag != .tuple) return null;
    if (e.n == 0) return null;
    const kids = pool.kids_slice(v);
    const vals = if (e.tag == .fcn) kids[e.n .. e.n * 2] else kids[0..e.n];
    var out: ?FixedRecShape = null;
    for (vals) |vl| {
        const sh = shape_from_val(pool, vl, false) orelse return null;
        if (!merge_shape(&out, sh)) return null;
    }
    return out;
}

const ShapeSub = struct {
    sym: SymId,
    expr: ExprId,
    eval_head: i8,
    prev: i8,
};

const ShapeItem = struct {
    expr: ExprId,
    head: i8 = -1,
};

fn lookup_shape_sub(subs: []const ShapeSub, head0: i8, sym: SymId) ?ShapeItem {
    assert(sym != invalid);
    assert(subs.len <= 24);
    var cur = head0;
    var hops: u8 = 0;
    while (cur >= 0 and hops < 24) : (hops += 1) {
        const idx: usize = @intCast(cur);
        if (idx >= subs.len) return null;
        if (subs[idx].sym == sym) {
            return .{ .expr = subs[idx].expr, .head = subs[idx].eval_head };
        }
        cur = subs[idx].prev;
    }
    return null;
}

fn bind_call_subs(
    self: *const Compiler,
    call_e: ExprId,
    caller_head: i8,
    subs: *[24]ShapeSub,
    n_subs: *usize,
) ?ShapeItem {
    const ci = self.ir();
    assert(ci.tags[call_e] == .op_call);
    assert(n_subs.* <= subs.len);
    const di = nonrec_def_idx(self, call_e) orelse return null;
    const def = self.def_of(di);
    const params = self.def_params(di);
    const args = ci.ids_slice(ci.b[call_e], ci.c[call_e]);
    if (params.len != args.len or n_subs.* + params.len > subs.len) return null;
    var head: i8 = -1;
    for (params, args) |psym, arg| {
        const idx: i8 = @intCast(n_subs.*);
        subs[n_subs.*] = .{
            .sym = psym,
            .expr = arg,
            .eval_head = caller_head,
            .prev = head,
        };
        n_subs.* += 1;
        head = idx;
    }
    return .{ .expr = def.body, .head = head };
}

fn push_shape_let(
    ci: *const core_ir.CoreIr,
    it: ShapeItem,
    subs: *[24]ShapeSub,
    n_subs: *usize,
    stk: *[32]ShapeItem,
    sp: *usize,
) bool {
    const e = it.expr;
    assert(ci.tags[e] == .let_bind);
    assert(sp.* <= stk.len);
    if (sp.* >= stk.len) return false;
    var nhead = it.head;
    if (!ci.syms[ci.a[e]].is_rec and n_subs.* < subs.len) {
        const idx: i8 = @intCast(n_subs.*);
        subs[n_subs.*] = .{
            .sym = ci.a[e],
            .expr = ci.b[e],
            .eval_head = it.head,
            .prev = it.head,
        };
        n_subs.* += 1;
        nhead = idx;
    }
    stk[sp.*] = .{ .expr = ci.c[e], .head = nhead };
    sp.* += 1;
    return true;
}

fn push_shape_except(
    ci: *const core_ir.CoreIr,
    it: ShapeItem,
    stk: *[32]ShapeItem,
    sp: *usize,
) bool {
    assert(ci.tags[it.expr] == .except_one);
    assert(sp.* <= stk.len);
    var cur = it.expr;
    var hops: u8 = 0;
    while (ci.tags[cur] == .except_one and hops < 16) : (hops += 1) {
        cur = ci.except_steps[ci.a[cur]].base;
    }
    if (ci.tags[cur] == .except_one or sp.* >= stk.len) return false;
    stk[sp.*] = .{ .expr = cur, .head = it.head };
    sp.* += 1;
    return true;
}

fn push_shape_step(
    self: *const Compiler,
    it: ShapeItem,
    self_vi: u16,
    self_shape: FixedRecShape,
    self_val_sym: SymId,
    subs: *[24]ShapeSub,
    n_subs: *usize,
    stk: *[32]ShapeItem,
    sp: *usize,
    out: *?FixedRecShape,
) bool {
    const ci = self.ir();
    const e = it.expr;
    assert(e < ci.tags.len);
    assert(sp.* <= stk.len);
    switch (ci.tags[e]) {
        .const_val => {
            const cp = ci.const_pool orelse self.pool;
            const sh = shape_from_val(cp, ci.consts[ci.a[e]], false) orelse return false;
            return merge_shape(out, sh);
        },
        .record => {
            const sh = shape_from_fields(ci.fields_slice(ci.a[e], ci.b[e])) orelse return false;
            return merge_shape(out, sh);
        },
        .builtin_call => {
            const bi = ci.a[e];
            if (bi >= stdlib.table.len) return false;
            const id = stdlib.table[bi].info.id;
            if (id != .dyadic_add and id != .dyadic_half and id != .dyadic_reduce) return false;
            const sh = dyadic_shape(self) orelse return false;
            return merge_shape(out, sh);
        },
        .state_var => {
            if (ci.b[e] != 0 or ci.a[e] != self_vi or self_shape.len == 0) return false;
            return merge_shape(out, self_shape);
        },
        .local_ref => {
            const sym = ci.a[e];
            if (sym == self_val_sym and self_shape.len > 0) return merge_shape(out, self_shape);
            const sub = lookup_shape_sub(subs[0..n_subs.*], it.head, sym) orelse return false;
            if (sp.* >= stk.len) return false;
            stk[sp.*] = sub;
            sp.* += 1;
            return true;
        },
        .except_one => return push_shape_except(ci, it, stk, sp),
        .let_bind => return push_shape_let(ci, it, subs, n_subs, stk, sp),
        .if_expr => {
            if (sp.* + 2 > stk.len) return false;
            stk[sp.*] = .{ .expr = ci.b[e], .head = it.head };
            stk[sp.* + 1] = .{ .expr = ci.c[e], .head = it.head };
            sp.* += 2;
            return true;
        },
        .op_call => {
            const sub = bind_call_subs(self, e, it.head, subs, n_subs) orelse return false;
            if (sp.* >= stk.len) return false;
            stk[sp.*] = sub;
            sp.* += 1;
            return true;
        },
        else => return false,
    }
}

fn expr_rec_shape(
    self: *const Compiler,
    root: ExprId,
    self_vi: u16,
    self_shape: FixedRecShape,
    self_val_sym: SymId,
) ?FixedRecShape {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(self_shape.len <= max_fields);
    var subs: [24]ShapeSub = undefined;
    var n_subs: usize = 0;
    var stk: [32]ShapeItem = undefined;
    var sp: usize = 1;
    stk[0] = .{ .expr = root, .head = -1 };
    var out: ?FixedRecShape = null;
    var steps: u32 = 0;
    while (sp > 0 and steps < 128) : (steps += 1) {
        sp -= 1;
        if (!push_shape_step(
            self,
            stk[sp],
            self_vi,
            self_shape,
            self_val_sym,
            &subs,
            &n_subs,
            &stk,
            &sp,
            &out,
        )) return null;
    }
    return if (sp == 0) out else null;
}

const WalkMode = enum { set_rec, fcn_rec };

fn walk_expr_shapes(
    comptime mode: WalkMode,
    self: *const Compiler,
    root: ExprId,
    self_vi: u16,
    self_shape: FixedRecShape,
) ?FixedRecShape {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(self_shape.len <= max_fields);
    var stk: [32]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var out: ?FixedRecShape = null;
    var steps: u32 = 0;
    while (sp > 0 and steps < 128) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        if (ci.tags[e] == .let_bind) {
            if (sp >= stk.len) return null;
            stk[sp] = ci.c[e];
            sp += 1;
            continue;
        }
        if (ci.tags[e] == .op_call) {
            const body = nonrec_def_body(self, e) orelse return null;
            if (sp >= stk.len) return null;
            stk[sp] = body;
            sp += 1;
            continue;
        }
        if (ci.tags[e] == .const_val) {
            const cp = ci.const_pool orelse self.pool;
            const cv = ci.consts[ci.a[e]];
            const sh = (if (mode == .set_rec)
                shape_from_const_set(cp, cv)
            else
                shape_from_const_fcn(cp, cv)) orelse return null;
            if (!merge_shape(&out, sh)) return null;
            continue;
        }
        const ok = if (mode == .set_rec)
            step_set_rec_shape(self, e, &stk, &sp, &out)
        else
            step_fcn_rec_shape(self, e, self_vi, self_shape, &stk, &sp, &out);
        if (!ok) return null;
    }
    return if (sp == 0) out else null;
}

fn step_set_rec_shape(
    self: *const Compiler,
    e: ExprId,
    stk: *[32]ExprId,
    sp: *usize,
    out: *?FixedRecShape,
) bool {
    const ci = self.ir();
    assert(e < ci.tags.len);
    assert(sp.* <= stk.len);
    switch (ci.tags[e]) {
        .record_set => {
            const sh = shape_from_fields(ci.fields_slice(ci.a[e], ci.b[e])) orelse return false;
            return merge_shape(out, sh);
        },
        .set_filter => {
            if (sp.* >= stk.len) return false;
            stk[sp.*] = ci.b[e];
            sp.* += 1;
            return true;
        },
        .set_map => {
            const sh = expr_rec_shape(self, ci.c[e], invalid_u16, .{}, invalid) orelse return false;
            return merge_shape(out, sh);
        },
        .op => {
            const op = ci.op_of(e);
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if (op == .set_enum and args.len >= 1) {
                for (args) |a| {
                    const sh = expr_rec_shape(self, a, invalid_u16, .{}, invalid) orelse
                        return false;
                    if (!merge_shape(out, sh)) return false;
                }
                return true;
            }
            if (op == .cup and args.len == 2 and sp.* + 2 <= stk.len) {
                stk[sp.*] = args[0];
                stk[sp.* + 1] = args[1];
                sp.* += 2;
                return true;
            }
            if ((op == .set_diff or op == .cap) and args.len == 2 and sp.* < stk.len) {
                stk[sp.*] = args[0];
                sp.* += 1;
                return true;
            }
            return false;
        },
        else => return false,
    }
}

fn set_rec_shape(self: *const Compiler, root: ExprId) ?FixedRecShape {
    assert(root < self.ir().tags.len);
    assert(self.ir().tags.len == self.ir().meta.len);
    return walk_expr_shapes(.set_rec, self, root, invalid_u16, .{});
}

fn fcn_except_rec_shape(
    self: *const Compiler,
    e0: ExprId,
    self_vi: u16,
    self_shape: FixedRecShape,
) ?FixedRecShape {
    const ci = self.ir();
    assert(ci.tags[e0] == .except_one);
    assert(self_shape.len <= max_fields);
    if (self_shape.len == 0) return null;
    var cur = e0;
    var hops: u8 = 0;
    while (ci.tags[cur] == .except_one and hops < 16) : (hops += 1) {
        const es = ci.except_steps[ci.a[cur]];
        if (es.is_field) return null;
        const vsh = expr_rec_shape(self, es.val_expr, invalid_u16, self_shape, es.val_sym) orelse
            return null;
        if (!vsh.eql(self_shape)) return null;
        cur = es.base;
    }
    if (ci.tags[cur] != .state_var or ci.b[cur] != 0 or ci.a[cur] != self_vi) return null;
    return self_shape;
}

fn step_fcn_rec_shape(
    self: *const Compiler,
    e: ExprId,
    self_vi: u16,
    self_shape: FixedRecShape,
    stk: *[32]ExprId,
    sp: *usize,
    out: *?FixedRecShape,
) bool {
    const ci = self.ir();
    assert(e < ci.tags.len);
    assert(sp.* <= stk.len);
    switch (ci.tags[e]) {
        .fcn_def => {
            const fd = ci.fcn_defs[ci.a[e]];
            if (fd.rec_sym != invalid) return false;
            const sh = expr_rec_shape(self, fd.body, invalid_u16, .{}, invalid) orelse return false;
            return merge_shape(out, sh);
        },
        .state_var => {
            if (ci.b[e] != 0 or ci.a[e] != self_vi or self_shape.len == 0) return false;
            return merge_shape(out, self_shape);
        },
        .except_one => {
            const sh = fcn_except_rec_shape(self, e, self_vi, self_shape) orelse return false;
            return merge_shape(out, sh);
        },
        .if_expr => {
            if (sp.* + 2 > stk.len) return false;
            stk[sp.*] = ci.b[e];
            stk[sp.* + 1] = ci.c[e];
            sp.* += 2;
            return true;
        },
        else => return false,
    }
}

fn expr_fcn_rec_shape(
    self: *const Compiler,
    root: ExprId,
    self_vi: u16,
    self_shape: FixedRecShape,
) ?FixedRecShape {
    assert(root < self.ir().tags.len);
    assert(self_shape.len <= max_fields);
    return walk_expr_shapes(.fcn_rec, self, root, self_vi, self_shape);
}

fn set_fcn_rec_shape(self: *const Compiler, root: ExprId) ?FixedRecShape {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    var cur = root;
    var hops: u8 = 0;
    while (hops < 12) : (hops += 1) {
        switch (ci.tags[cur]) {
            .const_val => {
                const cp = ci.const_pool orelse self.pool;
                const cv = ci.consts[ci.a[cur]];
                if (cp.tag(cv) != .fcn_set) return null;
                return shape_from_const_set(cp, cp.get(cv).b);
            },
            .let_bind => cur = ci.c[cur],
            .set_filter => cur = ci.b[cur],
            .op_call => cur = nonrec_def_body(self, cur) orelse return null,
            .op => {
                if (ci.op_of(cur) != .fcn_set) return null;
                const args = ci.ids_slice(ci.b[cur], ci.c[cur]);
                if (args.len != 2) return null;
                return set_rec_shape(self, args[1]);
            },
            else => return null,
        }
    }
    return null;
}

fn match_var_eq_or_in(
    comptime is_fcn: bool,
    self: *const Compiler,
    e: ExprId,
    vi: u16,
    want_primed: bool,
    self_shape: FixedRecShape,
) ?FixedRecShape {
    const ci = self.ir();
    assert(e < ci.tags.len);
    assert(vi < max_mask_vars);
    if (ci.tags[e] != .op) return null;
    const op = ci.op_of(e);
    const args = ci.ids_slice(ci.b[e], ci.c[e]);
    if (args.len != 2) return null;
    const sv = if (want_primed) self_vi_primed(self, args[0], args[1], vi) else self_vi_cur(
        self,
        args[0],
        args[1],
        vi,
    );
    if (op == .eq) {
        if (want_primed) {
            var unch: [max_mask_vars]u16 = undefined;
            if (self.emit_unch_eq_vars(args[0], args[1], &unch)) |n| {
                for (unch[0..n]) |u| {
                    if (u == vi and self_shape.len > 0) return self_shape;
                }
            }
        }
        const rhs = sv orelse return null;
        const pvi = if (want_primed) vi else invalid_u16;
        return if (is_fcn)
            expr_fcn_rec_shape(self, rhs, pvi, self_shape)
        else
            expr_rec_shape(self, rhs, pvi, self_shape, invalid);
    }
    if (op == .in_set) {
        const hit_lhs = if (want_primed)
            (self.as_primed_var_id(args[0]) orelse invalid) == vi
        else
            (self.as_cur_var_id(args[0]) orelse invalid) == vi;
        if (!hit_lhs) return null;
        return if (is_fcn) set_fcn_rec_shape(self, args[1]) else set_rec_shape(self, args[1]);
    }
    return null;
}

fn self_vi_cur(self: *const Compiler, a0: ExprId, a1: ExprId, vi: u16) ?ExprId {
    assert(a0 < self.ir().tags.len);
    assert(vi < max_mask_vars);
    if ((self.as_cur_var_id(a0) orelse invalid) == vi) return a1;
    if ((self.as_cur_var_id(a1) orelse invalid) == vi) return a0;
    return null;
}

fn self_vi_primed(self: *const Compiler, a0: ExprId, a1: ExprId, vi: u16) ?ExprId {
    assert(a0 < self.ir().tags.len);
    assert(vi < max_mask_vars);
    if ((self.as_primed_var_id(a0) orelse invalid) == vi) return a1;
    if ((self.as_primed_var_id(a1) orelse invalid) == vi) return a0;
    return null;
}

fn init_var_shape(
    comptime is_fcn: bool,
    self: *const Compiler,
    root: ExprId,
    vi: u16,
) ?FixedRecShape {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(vi < max_mask_vars);
    var stk: [64]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 128) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        switch (ci.tags[e]) {
            .let_bind, .quant_ex => {
                if (sp >= stk.len) return null;
                stk[sp] = ci.c[e];
                sp += 1;
            },
            .op_call => {
                const body = nonrec_def_body(self, e) orelse continue;
                if (sp >= stk.len) return null;
                stk[sp] = body;
                sp += 1;
            },
            .op => {
                if (ci.op_of(e) == .and_) {
                    const args = ci.ids_slice(ci.b[e], ci.c[e]);
                    if (sp + args.len > stk.len) return null;
                    for (args) |a| {
                        stk[sp] = a;
                        sp += 1;
                    }
                    continue;
                }
                if (match_var_eq_or_in(is_fcn, self, e, vi, false, .{})) |sh| return sh;
            },
            else => {},
        }
    }
    return null;
}

const ActWork = union(enum) {
    visit: ExprId,
    and_c: u16,
    or_c: u16,
};

fn action_preserves_shape(
    comptime is_fcn: bool,
    self: *const Compiler,
    root: ExprId,
    vi: u16,
    shape: FixedRecShape,
) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(shape.len > 0);
    var work: [128]ActWork = undefined;
    var wp: usize = 1;
    work[0] = .{ .visit = root };
    var vals: [128]bool = undefined;
    var vp: usize = 0;
    var steps: u32 = 0;
    while (wp > 0 and steps < 512) : (steps += 1) {
        wp -= 1;
        switch (work[wp]) {
            .and_c => |n| {
                if (vp < n) return false;
                var any = false;
                for (vals[vp - n .. vp]) |b| any = any or b;
                vp -= n;
                vals[vp] = any;
                vp += 1;
            },
            .or_c => |n| {
                if (vp < n or n == 0) return false;
                var all = true;
                for (vals[vp - n .. vp]) |b| all = all and b;
                vp -= n;
                vals[vp] = all;
                vp += 1;
            },
            .visit => |e| if (!push_act_visit(
                is_fcn,
                self,
                e,
                vi,
                shape,
                &work,
                &wp,
                &vals,
                &vp,
            )) {
                return false;
            },
        }
    }
    return wp == 0 and vp == 1 and vals[0];
}

fn push_act_visit(
    comptime is_fcn: bool,
    self: *const Compiler,
    e: ExprId,
    vi: u16,
    shape: FixedRecShape,
    work: *[128]ActWork,
    wp: *usize,
    vals: *[128]bool,
    vp: *usize,
) bool {
    const ci = self.ir();
    assert(e < ci.tags.len);
    assert(wp.* <= work.len);
    switch (ci.tags[e]) {
        .let_bind, .quant_ex => {
            if (wp.* >= work.len) return false;
            work[wp.*] = .{ .visit = ci.c[e] };
            wp.* += 1;
            return true;
        },
        .if_expr => {
            if (wp.* + 3 > work.len) return false;
            work[wp.*] = .{ .or_c = 2 };
            work[wp.* + 1] = .{ .visit = ci.b[e] };
            work[wp.* + 2] = .{ .visit = ci.c[e] };
            wp.* += 3;
            return true;
        },
        .op_call => {
            if (nonrec_def_body(self, e)) |body| {
                if (wp.* >= work.len) return false;
                work[wp.*] = .{ .visit = body };
                wp.* += 1;
                return true;
            }
        },
        .op => {
            const op = ci.op_of(e);
            const args = ci.ids_slice(ci.b[e], ci.c[e]);
            if ((op == .and_ or op == .or_) and args.len > 0) {
                if (wp.* + args.len + 1 > work.len) return false;
                work[wp.*] = if (op == .and_)
                    .{ .and_c = @intCast(args.len) }
                else
                    .{ .or_c = @intCast(args.len) };
                wp.* += 1;
                for (args) |a| {
                    work[wp.*] = .{ .visit = a };
                    wp.* += 1;
                }
                return true;
            }
            if (match_var_eq_or_in(is_fcn, self, e, vi, true, shape)) |got| {
                if (vp.* >= vals.len) return false;
                vals[vp.*] = got.eql(shape);
                vp.* += 1;
                return true;
            }
        },
        else => {},
    }
    if (vp.* >= vals.len) return false;
    vals[vp.*] = false;
    vp.* += 1;
    return true;
}

fn compute_var_shapes(
    comptime is_fcn: bool,
    self: *Compiler,
    dst: *[max_mask_vars]FixedRecShape,
) void {
    assert(self.model.var_names.len == self.model.var_count);
    assert(dst.len == max_mask_vars);
    if (!self.model.has_next or self.model.any_shadowed_ops != 0) return;
    const n_vars: usize = @min(self.model.var_count, max_mask_vars);
    var n_init: usize = 0;
    var n_act: usize = 0;
    for (self.model.groups) |g| {
        if (g.kind == .init) n_init += 1;
        if (g.kind == .action) n_act += 1;
    }
    if (n_init == 0 or n_act == 0) return;
    for (0..n_vars) |i| {
        const vi: u16 = @intCast(i);
        var sh_opt: ?FixedRecShape = null;
        var init_ok = true;
        for (self.model.groups) |g| {
            if (g.kind != .init) continue;
            const gsh = init_var_shape(is_fcn, self, g.root, vi) orelse {
                init_ok = false;
                break;
            };
            if (!merge_shape(&sh_opt, gsh)) {
                init_ok = false;
                break;
            }
        }
        if (!init_ok or sh_opt == null) continue;
        const sh = sh_opt.?;
        var all_ok = true;
        for (self.model.groups) |g| {
            if (g.kind != .action) continue;
            if (!action_preserves_shape(is_fcn, self, g.root, vi, sh)) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) dst[vi] = sh;
    }
}

pub fn compute_fixed_rec_vars(self: *Compiler) void {
    assert(self.model.var_names.len == self.model.var_count);
    assert(self.fixed_rec_vars.len == max_mask_vars);
    compute_var_shapes(false, self, &self.fixed_rec_vars);
}

pub fn compute_fixed_fcn_rec_vars(self: *Compiler) void {
    assert(self.model.var_names.len == self.model.var_count);
    assert(self.fixed_fcn_rec_vars.len == max_mask_vars);
    compute_var_shapes(true, self, &self.fixed_fcn_rec_vars);
}
