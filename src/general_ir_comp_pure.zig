//! CoreIR mask/purity analyzer, symbol ref walkers, lexical bind helpers and action quantifiers.
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.
const std = @import("std");
const assert = std.debug.assert;
const community = @import("community.zig");
const core_ir = @import("core_ir.zig");
const ir_common = @import("general_ir_common.zig");
const ir_comp = @import("general_ir_comp.zig");
const ir_comp_ctx = @import("general_ir_comp_ctx.zig");
const stdlib = @import("stdlib.zig");

const Compiler = ir_comp.Compiler;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const LexBind = ir_comp_ctx.LexBind;
const MaskInfo = ir_comp_ctx.MaskInfo;
const invalid = core_ir.invalid_id;

pub fn push_bind(self: *Compiler, b: LexBind) error{OutOfMemory}!?u16 {
    assert(b.sym < self.ir().syms.len);
    assert(self.binds.items.len <= std.math.maxInt(u16));
    if (self.binds.items.len >= std.math.maxInt(u16) - 1) {
        self.aborted = true;
        return null;
    }
    try self.binds.append(self.gpa, b);
    return @intCast(self.binds.items.len);
}

pub fn bind_slot(self: *Compiler, sym: SymId, prev: u16, slot: u16) error{OutOfMemory}!?u16 {
    assert(sym < self.ir().syms.len);
    assert(prev <= self.binds.items.len);
    return self.push_bind(.{ .sym = sym, .kind = .slot, .prev = prev, .slot = slot });
}

fn var_bit(vi: u32) u64 {
    return if (vi < 64) @as(u64, 1) << @intCast(vi) else 0;
}

fn sym_in_slice(syms: []const SymId, target: SymId) bool {
    for (syms) |s| {
        if (s == target) return true;
    }
    return false;
}

const MaskWork = struct {
    kind: enum(u8) { expr, pop_sym, pop_def },
    expr: ExprId = invalid,
    sym: SymId = invalid,
    def_idx: u32 = invalid,
    is_act: bool = false,
};

const MaskWalker = struct {
    c: *const Compiler,
    allow_nxt: bool,
    out: MaskInfo = .{},
    bound: [96]SymId = undefined,
    bsp: usize = 0,
    active_defs: [32]u32 = undefined,
    dsp: usize = 0,
    work: [256]MaskWork = undefined,
    wsp: usize = 0,
    steps: u32 = 0,

    fn push_w(self: *MaskWalker, w: MaskWork) void {
        if (self.wsp >= self.work.len) {
            self.out.closed = false;
            self.out.parallel_safe = false;
            self.out.pure_total = false;
            return;
        }
        self.work[self.wsp] = w;
        self.wsp += 1;
    }

    fn push_bound(self: *MaskWalker, s: SymId) void {
        if (s == invalid) return;
        if (self.bsp >= self.bound.len) {
            self.out.closed = false;
            self.out.parallel_safe = false;
            return;
        }
        self.bound[self.bsp] = s;
        self.bsp += 1;
        self.push_w(.{ .kind = .pop_sym, .sym = s });
    }

    fn is_bound(self: *const MaskWalker, s: SymId) bool {
        if (sym_in_slice(self.bound[0..self.bsp], s)) return true;
        return false;
    }

    fn step_op(self: *MaskWalker, e: ExprId, is_act: bool) void {
        const ci = self.c.ir();
        const op = ci.op_of(e);
        const args = ci.ids_slice(ci.b[e], ci.c[e]);
        switch (op) {
            .always, .eventually, .leads_to, .wf, .sf, .cdot, .guarantee, .div_real => {
                self.out.parallel_safe = false;
                self.out.pure_total = false;
            },
            .enabled => {
                for (args) |a| self.push_w(.{ .kind = .expr, .expr = a, .is_act = true });
                return;
            },
            .box_act, .angle_act => {
                if (args.len == 2) {
                    self.push_w(.{ .kind = .expr, .expr = args[0], .is_act = is_act });
                    self.push_w(.{ .kind = .expr, .expr = args[1], .is_act = false });
                    return;
                }
            },
            else => {},
        }
        if (is_act and op == .and_) {
            for (args) |a| self.push_w(.{ .kind = .expr, .expr = a, .is_act = true });
            return;
        }
        if (is_act and op == .or_) {
            for (args) |a| self.push_w(.{ .kind = .expr, .expr = a, .is_act = true });
            return;
        }
        if (is_act and (op == .eq or op == .in_set or op == .subseteq) and args.len == 2) {
            if (ci.tags[args[0]] == .state_var and ci.b[args[0]] == 1 and ci.c[args[0]] == 0) {
                self.out.write |= var_bit(ci.a[args[0]]);
                self.push_w(.{ .kind = .expr, .expr = args[1], .is_act = false });
                return;
            }
        }
        for (args) |a| self.push_w(.{ .kind = .expr, .expr = a, .is_act = false });
    }

    fn step_node_compound(self: *MaskWalker, e: ExprId, is_act: bool) void {
        const ci = self.c.ir();
        switch (ci.tags[e]) {
            .apply_expr, .fcn_apply => {
                self.push_w(.{ .kind = .expr, .expr = ci.a[e], .is_act = false });
                for (ci.ids_slice(ci.b[e], ci.c[e])) |a| {
                    self.push_w(.{ .kind = .expr, .expr = a, .is_act = false });
                }
            },
            .field_get, .tuple_proj => {
                self.push_w(.{ .kind = .expr, .expr = ci.a[e], .is_act = false });
            },
            .if_expr => {
                self.push_w(.{ .kind = .expr, .expr = ci.b[e], .is_act = is_act });
                self.push_w(.{ .kind = .expr, .expr = ci.c[e], .is_act = is_act });
                self.push_w(.{ .kind = .expr, .expr = ci.a[e], .is_act = false });
            },
            .let_bind => {
                self.push_bound(ci.a[e]);
                self.push_w(.{ .kind = .expr, .expr = ci.c[e], .is_act = is_act });
                self.push_w(.{ .kind = .expr, .expr = ci.b[e], .is_act = false });
            },
            .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
                const body_act = is_act and ci.tags[e] == .quant_ex;
                self.push_bound(ci.a[e]);
                self.push_w(.{ .kind = .expr, .expr = ci.c[e], .is_act = body_act });
                self.push_w(.{ .kind = .expr, .expr = ci.b[e], .is_act = false });
            },
            .fcn_def => {
                const fd = ci.fcn_defs[ci.a[e]];
                if (fd.rec_sym != invalid) self.push_bound(fd.rec_sym);
                self.push_bound(fd.sym);
                self.push_w(.{ .kind = .expr, .expr = fd.body, .is_act = false });
                self.push_w(.{ .kind = .expr, .expr = fd.set_expr, .is_act = false });
            },
            .record, .record_set => {
                for (ci.fields_slice(ci.a[e], ci.b[e])) |f| {
                    self.push_w(.{ .kind = .expr, .expr = f.expr, .is_act = false });
                }
            },
            .except_one => {
                const es = ci.except_steps[ci.a[e]];
                self.push_bound(es.val_sym);
                self.push_w(.{ .kind = .expr, .expr = es.val_expr, .is_act = false });
                if (!es.is_field) {
                    self.push_w(.{ .kind = .expr, .expr = es.key_or_field, .is_act = false });
                }
                self.push_w(.{ .kind = .expr, .expr = es.base, .is_act = false });
            },
            .lambda => {
                for (ci.syms_slice(ci.a[e], ci.b[e])) |ps| self.push_bound(ps);
                self.push_w(.{ .kind = .expr, .expr = ci.c[e], .is_act = false });
            },
            else => {
                self.out.parallel_safe = false;
                self.out.pure_total = false;
            },
        }
    }

    fn step_node(self: *MaskWalker, e: ExprId, is_act: bool) void {
        const ci = self.c.ir();
        switch (ci.tags[e]) {
            .bool_lit, .int_lit, .str_lit, .const_val => {},
            .trap => self.out.pure_total = false,
            .state_var => {
                const vi = ci.a[e];
                if (ci.b[e] == 1) {
                    if (!self.allow_nxt) {
                        self.out.pure_total = false;
                    }
                    self.out.read_nxt |= var_bit(vi);
                } else {
                    self.out.read_cur |= var_bit(vi);
                }
                if (vi >= 64) self.out.closed = false;
            },
            .local_ref => {
                const s = ci.a[e];
                if (ci.syms[s].nxt_phase_lost) {
                    self.out.nxt_loss = true;
                    self.out.closed = false;
                    self.out.parallel_safe = false;
                    self.out.pure_total = false;
                }
                if (!self.is_bound(s)) self.out.closed = false;
            },
            .op => self.step_op(e, is_act),
            .builtin_call => {
                const bi = ci.a[e];
                if (bi < stdlib.table.len) {
                    const info = stdlib.table[bi].info;
                    if (info.id == .tlc_get or info.id == .tlc_set or info.id == .random_element or
                        community.is_impure(info.id) or
                        (info.kind == .impure and info.id != .assert_op))
                    {
                        self.out.parallel_safe = false;
                        self.out.pure_total = false;
                    }
                } else {
                    self.out.closed = false;
                    self.out.pure_total = false;
                }
                for (ci.ids_slice(ci.b[e], ci.c[e])) |a| {
                    self.push_w(.{ .kind = .expr, .expr = a, .is_act = false });
                }
            },
            .op_call => self.step_op_call(e, is_act),
            else => self.step_node_compound(e, is_act),
        }
    }

    fn step_op_call(self: *MaskWalker, e: ExprId, is_act: bool) void {
        const ci = self.c.ir();
        assert(e < ci.tags.len);
        assert(ci.tags[e] == .op_call);
        const s = ci.a[e];
        const sinfo = ci.syms[s];
        if (sinfo.nxt_phase_lost) {
            self.out.nxt_loss = true;
            self.out.closed = false;
            self.out.parallel_safe = false;
            self.out.pure_total = false;
        }
        for (ci.ids_slice(ci.b[e], ci.c[e])) |a| {
            self.push_w(.{ .kind = .expr, .expr = a, .is_act = false });
        }
        if (sinfo.def_idx != invalid and sinfo.def_idx < self.c.model.defs.len) {
            const did = sinfo.def_idx;
            for (self.active_defs[0..self.dsp]) |ad| {
                if (ad == did) return;
            }
            if (self.dsp >= self.active_defs.len) {
                self.out.closed = false;
                self.out.parallel_safe = false;
                self.out.pure_total = false;
                return;
            }
            self.active_defs[self.dsp] = did;
            self.dsp += 1;
            self.push_w(.{ .kind = .pop_def, .def_idx = did });
            const def = self.c.model.defs[did];
            if (def.impure) {
                self.out.parallel_safe = false;
                self.out.pure_total = false;
            }
            for (ci.syms_slice(def.params.start, def.params.len)) |ps| self.push_bound(ps);
            self.push_w(.{ .kind = .expr, .expr = def.body, .is_act = is_act });
        } else if (!self.is_bound(s)) {
            self.out.closed = false;
            self.out.pure_total = false;
        }
    }
};

pub fn analyze_mask(self: *const Compiler, root: ExprId, allow_nxt: bool) MaskInfo {
    return analyze_mask_bounds(self, root, allow_nxt, &.{});
}

pub fn analyze_mask_bounds(
    self: *const Compiler,
    root: ExprId,
    allow_nxt: bool,
    extra_bounds: []const SymId,
) MaskInfo {
    assert(root < self.ir().tags.len);
    assert(extra_bounds.len <= 96);
    var mw: MaskWalker = .{ .c = self, .allow_nxt = allow_nxt };
    for (extra_bounds) |s| {
        if (s != invalid and mw.bsp < mw.bound.len) {
            mw.bound[mw.bsp] = s;
            mw.bsp += 1;
        }
    }
    mw.push_w(.{ .kind = .expr, .expr = root, .is_act = allow_nxt });
    while (mw.wsp > 0 and mw.steps < 8192) : (mw.steps += 1) {
        mw.wsp -= 1;
        const w = mw.work[mw.wsp];
        switch (w.kind) {
            .pop_sym => if (mw.bsp > 0) {
                mw.bsp -= 1;
            },
            .pop_def => if (mw.dsp > 0) {
                mw.dsp -= 1;
            },
            .expr => mw.step_node(w.expr, w.is_act),
        }
    }
    if (mw.wsp > 0) {
        mw.out.closed = false;
        mw.out.parallel_safe = false;
        mw.out.pure_total = false;
    }
    return mw.out;
}

pub fn expr_is_pure_guard(self: *const Compiler, root: ExprId, allow_nxt: bool) bool {
    assert(root < self.ir().tags.len);
    assert(self.model.var_names.len == self.model.var_count);
    const mi = self.analyze_mask(root, allow_nxt);
    return mi.parallel_safe and mi.write == 0 and (allow_nxt or mi.read_nxt == 0);
}

pub fn expr_refs_sym(self: *const Compiler, root: ExprId, sym: SymId) bool {
    return self.expr_refs_any_sym(root, &.{sym});
}

pub fn push_basic_children(
    ci: *const core_ir.CoreIr,
    e: ExprId,
    stk: *[128]ExprId,
    sp: *usize,
) ?bool {
    assert(e < ci.tags.len);
    assert(sp.* <= stk.len);
    switch (ci.tags[e]) {
        .op, .builtin_call, .op_call => {
            for (ci.ids_slice(ci.b[e], ci.c[e])) |k| {
                if (sp.* >= stk.len) return false;
                stk[sp.*] = k;
                sp.* += 1;
            }
        },
        .apply_expr, .fcn_apply => {
            if (sp.* + 1 >= stk.len) return false;
            stk[sp.*] = ci.a[e];
            sp.* += 1;
            for (ci.ids_slice(ci.b[e], ci.c[e])) |k| {
                if (sp.* >= stk.len) return false;
                stk[sp.*] = k;
                sp.* += 1;
            }
        },
        .field_get, .tuple_proj => {
            if (sp.* >= stk.len) return false;
            stk[sp.*] = ci.a[e];
            sp.* += 1;
        },
        .if_expr => {
            if (sp.* + 3 > stk.len) return false;
            stk[sp.*] = ci.a[e];
            stk[sp.* + 1] = ci.b[e];
            stk[sp.* + 2] = ci.c[e];
            sp.* += 3;
        },
        .let_bind, .quant_all, .quant_ex, .choose, .set_filter, .set_map => {
            if (sp.* + 2 > stk.len) return false;
            stk[sp.*] = ci.b[e];
            stk[sp.* + 1] = ci.c[e];
            sp.* += 2;
        },
        else => return null,
    }
    return true;
}

fn push_refs_children(
    ci: *const core_ir.CoreIr,
    e: ExprId,
    stk: *[128]ExprId,
    sp: *usize,
) bool {
    if (push_basic_children(ci, e, stk, sp)) |ok| return ok;
    switch (ci.tags[e]) {
        .fcn_def => {
            const fd = ci.fcn_defs[ci.a[e]];
            if (sp.* + 2 > stk.len) return false;
            stk[sp.*] = fd.set_expr;
            stk[sp.* + 1] = fd.body;
            sp.* += 2;
        },
        .record, .record_set => {
            for (ci.fields_slice(ci.a[e], ci.b[e])) |f| {
                if (sp.* >= stk.len) return false;
                stk[sp.*] = f.expr;
                sp.* += 1;
            }
        },
        .except_one => {
            const es = ci.except_steps[ci.a[e]];
            if (sp.* + 3 > stk.len) return false;
            stk[sp.*] = es.base;
            stk[sp.* + 1] = es.val_expr;
            sp.* += 2;
            if (!es.is_field) {
                stk[sp.*] = es.key_or_field;
                sp.* += 1;
            }
        },
        .lambda => {
            if (sp.* >= stk.len) return false;
            stk[sp.*] = ci.c[e];
            sp.* += 1;
        },
        .temporal_quant => {
            if (sp.* >= stk.len) return false;
            stk[sp.*] = ci.b[e];
            sp.* += 1;
        },
        else => {},
    }
    return true;
}

pub fn expr_refs_any_sym(self: *const Compiler, root: ExprId, syms: []const SymId) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    if (syms.len == 0) return false;
    var stk: [128]ExprId = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    while (sp > 0 and steps < 2048) : (steps += 1) {
        sp -= 1;
        const e = stk[sp];
        switch (ci.tags[e]) {
            .bool_lit, .int_lit, .str_lit, .const_val, .state_var, .trap => {},
            .local_ref => if (sym_in_slice(syms, ci.a[e])) return true,
            .op_call => {
                if (sym_in_slice(syms, ci.a[e])) return true;
                if (!push_refs_children(ci, e, &stk, &sp)) return true;
            },
            else => if (!push_refs_children(ci, e, &stk, &sp)) return true,
        }
    }
    return sp > 0;
}

pub fn is_error_free_expr(self: *const Compiler, root: ExprId) bool {
    const ci = self.ir();
    assert(root < ci.tags.len);
    assert(ci.tags.len == ci.meta.len);
    return !ci.meta[root].flags.may_error;
}

pub fn compile_action_quant(self: *Compiler, ti: usize) error{OutOfMemory}!void {
    const t = self.task_at(ti);
    const ci = self.ir();
    assert(t.expr < ci.tags.len);
    const tag = ci.tags[t.expr];
    if (tag == .quant_all) {
        return self.compile_action_guard(ti);
    }
    assert(tag == .quant_ex);
    if (t.step == 0) {
        if (try self.try_hoist_action_quant_guards(ti)) return;
        return self.start_action_quant(ti);
    }
    const slot: u16 = t.slot;
    const bbase: u32 = t.aux2;
    const is_dom = t.aux3 != 0;
    const set_expr = ci.b[t.expr];
    const body = ci.c[t.expr];
    if (t.step == 1) {
        const flags: u8 = if (is_dom) 0x80 else 0;
        if (t.aux4 != invalid) {
            try self.finish_action_powerset(set_expr, slot, @intCast(t.aux4));
        } else {
            _ = try self.emit(.{ .op = .choice_iter_init, .flags = flags, .a = slot }, set_expr);
        }
        const head = (try self.bind_slot(ci.a[t.expr], t.bind_limit, slot)) orelse {
            self.aborted = true;
            return;
        };
        _ = self.tasks.pop();
        try self.push_task(.{ .kind = .pop_binds, .aux1 = bbase });
        try self.push_at(.action, body, false, head);
        return;
    }
    self.aborted = true;
}

pub fn emit_choice_iters(
    self: *Compiler,
    expr: ExprId,
    slot: u16,
    is_dom: bool,
) error{OutOfMemory}!void {
    assert(expr < self.ir().tags.len);
    assert(slot < ir_common.max_unit_locals);
    const flags: u8 = if (is_dom) 0x80 else 0;
    _ = try self.emit(.{ .op = .choice_iter_init, .flags = flags, .a = slot }, expr);
}
