//! Bounded 2-arg tail-recursive `op_call`, constant-set `CHOOSE`, partial-enum index LUT,
//! and sequence-prepend CoreIR lowering helpers for `ExtCompiler`.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero runtime recursion.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ExprWork = std.ArrayList(lower_types.ExprTask);
const core_ir = @import("core_ir.zig");
const ctx_mod = @import("gpu_lower_ctx.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const static_mod = @import("gpu_lower_static.zig");
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ExtCompiler = lower.ExtCompiler;
const ExtCtx = ctx_mod.ExtCtx;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const StrId = intern.StrId;
const Id = value.ValueId;
const none = intern.invalid_id;
const Err = lower_types.Err;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;

pub const max_tailrec_iters: usize = 16;

const LetPair = struct { sym: SymId, val: ExprId };

pub const TailRec2Spec = struct {
    self_sym: SymId,
    var_sym: SymId,
    inv_sym: SymId,
    var_idx: u1,
    inv_idx: u1,
    cond: ExprId,
    base_expr: ExprId,
    step_expr: ExprId,
    rec_on_true: bool,
    lets: [4]LetPair = undefined,
    let_len: usize = 0,
};

fn expr_calls_sym(ctx: ExtCtx, root: ExprId, target: SymId) Err!bool {
    assert(root < ctx.node_count());
    assert(target < ctx.model.ir.syms.len);
    var work: std.ArrayList(ExprId) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |id| {
        steps += 1;
        if (steps > 512) return true;
        const n = ctx.expr_id(id);
        if (n == .op_call and n.op_call.sym == target) return true;
        try static_mod.push_expr_kids(ctx, n, &work);
    }
    return false;
}

/// Matches a 2-arg directly tail-recursive operator with 1 varying and 1 invariant parameter:
/// `F(a, b) == [LET ... IN] IF cond THEN base ELSE F(step, b)` (or swapped arms/parameters).
pub fn match_tailrec_2arg(ctx: ExtCtx, sym: SymId, d: core_ir.CoreDef) Err!?TailRec2Spec {
    assert(sym < ctx.model.ir.syms.len);
    assert(d.body < ctx.node_count());
    if (!d.is_recursive) return null;
    const params = ctx.def_params(d);
    if (params.len != 2) return null;
    var lets: [4]LetPair = undefined;
    var let_len: usize = 0;
    var cur = d.body;
    while (let_len < lets.len) {
        const cn = ctx.expr_id(cur);
        if (cn != .let_bind) break;
        lets[let_len] = .{ .sym = cn.let_bind.sym, .val = cn.let_bind.val };
        let_len += 1;
        cur = cn.let_bind.body;
    }
    const bn = ctx.expr_id(cur);
    if (bn != .if_expr) return null;
    const ie = bn.if_expr;
    const tn = ctx.expr_id(ie.then_br);
    const en = ctx.expr_id(ie.else_br);
    const rec_then = tn == .op_call and tn.op_call.sym == sym and tn.op_call.args.len == 2;
    const rec_else = en == .op_call and en.op_call.sym == sym and en.op_call.args.len == 2;
    if (rec_then == rec_else) return null;
    const rec_args = if (rec_then) tn.op_call.args else en.op_call.args;
    const base_expr = if (rec_then) ie.else_br else ie.then_br;
    if (try expr_calls_sym(ctx, ie.cond, sym)) return null;
    if (try expr_calls_sym(ctx, base_expr, sym)) return null;
    if (try expr_calls_sym(ctx, rec_args[0], sym)) return null;
    if (try expr_calls_sym(ctx, rec_args[1], sym)) return null;
    for (lets[0..let_len]) |lp| if (try expr_calls_sym(ctx, lp.val, sym)) return null;
    const a0 = ctx.expr_id(rec_args[0]);
    const a1 = ctx.expr_id(rec_args[1]);
    var var_idx: u1 = 0;
    if (a1 == .local_ref and a1.local_ref == params[1]) {
        var_idx = 0;
    } else if (a0 == .local_ref and a0.local_ref == params[0]) {
        var_idx = 1;
    } else {
        return null;
    }
    const inv_idx: u1 = 1 - var_idx;
    return .{
        .self_sym = sym,
        .var_sym = params[var_idx],
        .inv_sym = params[inv_idx],
        .var_idx = var_idx,
        .inv_idx = inv_idx,
        .cond = ie.cond,
        .base_expr = base_expr,
        .step_expr = rec_args[var_idx],
        .rec_on_true = rec_then,
        .lets = lets,
        .let_len = let_len,
    };
}

/// Checks whether a recursive operator call cannot be lowered without a host region.
pub fn is_unlowerable_rec_call(ctx: ExtCtx, sym: SymId, arity: usize) Err!bool {
    assert(sym < ctx.model.ir.syms.len);
    const d = ctx.def_of_sym(sym) orelse return false;
    assert(d.body < ctx.node_count());
    if (!d.is_recursive) return false;
    if (arity == 1) return false;
    if (arity == 2) {
        if (is_sum_like_rec(ctx, d)) return false;
        if ((try match_tailrec_2arg(ctx, sym, d)) != null) return false;
    }
    return true;
}

fn is_sum_like_rec(ctx: ExtCtx, d: core_ir.CoreDef) bool {
    assert(d.body < ctx.node_count());
    const params = ctx.def_params(d);
    assert(params.len == 2);
    const n = ctx.expr_id(d.body);
    return n == .if_expr and ctx.expr_id(n.if_expr.else_br) == .let_bind;
}

/// True when `root` (and up to 16 transitively called user defs) references a `state_var`.
pub fn def_body_reads_state_var(ctx: ExtCtx, root: ExprId) Err!bool {
    assert(root < ctx.node_count());
    assert(ctx.model.defs.len > 0);
    var work: std.ArrayList(ExprId) = .empty;
    defer work.deinit(ctx.gpa);
    var seen_defs: [16]u32 = undefined;
    var n_defs: usize = 0;
    try work.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |id| {
        steps += 1;
        if (steps > 1024) return false;
        const n = ctx.expr_id(id);
        if (n == .state_var) return true;
        if (n == .op_call) {
            for (n.op_call.args) |a| try work.append(ctx.gpa, a);
            const si = ctx.sym_info(n.op_call.sym);
            if (si.kind == .user_def and si.def_idx != none) {
                var dup = false;
                for (seen_defs[0..n_defs]) |sd| if (sd == si.def_idx) {
                    dup = true;
                    break;
                };
                if (!dup and n_defs < seen_defs.len) {
                    seen_defs[n_defs] = si.def_idx;
                    n_defs += 1;
                    try work.append(ctx.gpa, ctx.def_at(si.def_idx).body);
                }
            }
            continue;
        }
        try static_mod.push_expr_kids(ctx, n, &work);
    }
    return false;
}

/// Extracts the exact key domain of `f[var_sym]` if `cond` unconditionally indexes a state
/// function `f` with `var_sym` at the top of each iteration (so out-of-domain values error).
fn infer_cond_fcn_key_kind(
    self: *ExtCompiler,
    cond_node: ExprId,
    var_sym: SymId,
) Err!?ValKind {
    assert(cond_node < self.ctx.node_count());
    assert(var_sym < self.ctx.model.ir.syms.len);
    var stack: [8]ExprId = undefined;
    stack[0] = cond_node;
    var sp: usize = 1;
    while (sp > 0) {
        sp -= 1;
        const n = self.ctx.expr_id(stack[sp]);
        switch (n) {
            .fcn_apply => |fa| {
                if (fa.args.len != 1) continue;
                const an = self.ctx.expr_id(fa.args[0]);
                if (an != .local_ref or an.local_ref != var_sym) continue;
                const pl = (try self.resolve_place(.{ .node = fa.fcn, .env = 0 })) orelse
                    continue;
                const dn = self.pool.nodes.items[pl.dom];
                if (dn.kind != .function) continue;
                return try layout_mod.infer_slice_val_kind(
                    self.ctx.gpa,
                    self.ctx.pool,
                    dn.kind.function.keys,
                );
            },
            .op => |o| {
                if (o.kind == .not_op and o.args.len == 1 and sp < stack.len) {
                    stack[sp] = o.args[0];
                    sp += 1;
                } else if ((o.kind == .eq or o.kind == .ne) and o.args.len == 2 and
                    sp + 2 <= stack.len)
                {
                    stack[sp] = o.args[0];
                    stack[sp + 1] = o.args[1];
                    sp += 2;
                }
            },
            else => {},
        }
    }
    return null;
}

fn infer_tailrec_var_kind(
    self: *ExtCompiler,
    t: Term,
    args: []const ExprId,
    spec: TailRec2Spec,
) Err!?ValKind {
    assert(args.len == 2);
    assert(t.env < self.ctx.cell_count());
    if (try infer_cond_fcn_key_kind(self, spec.cond, spec.var_sym)) |ck| {
        const card = layout_mod.val_kind_card(ck) orelse return null;
        if (card >= 1 and card <= max_tailrec_iters) return ck;
    }
    const init_vk = (try self.peek_kind_or_null(t.with(args[spec.var_idx]))) orelse return null;
    const card = layout_mod.val_kind_card(init_vk) orelse return null;
    if (card < 1 or card > max_tailrec_iters) return null;
    return init_vk;
}

/// Lowers a 2-arg bounded tail-recursive `op_call` into a forward-jump unrolled chain of at
/// most `|D|` iterations (pigeonhole exactness; `.bail` on cycle or out-of-domain step).
pub fn try_compile_tailrec_2arg(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    sym: SymId,
    args: []const ExprId,
    hint: ?ValKind,
) Err!bool {
    assert(args.len == 2);
    assert(sym < self.ctx.model.ir.syms.len);
    const d = self.ctx.def_of_sym(sym) orelse return false;
    const spec = (try match_tailrec_2arg(self.ctx, sym, d)) orelse return false;
    const var_kind = (try infer_tailrec_var_kind(self, t, args, spec)) orelse return false;
    const max_iters = layout_mod.val_kind_card(var_kind) orelse return false;
    assert(max_iters >= 1);
    assert(max_iters <= max_tailrec_iters);

    const inv_const = try self.ctx.eval_const(t.with(args[spec.inv_idx]));
    const need_slots: u4 = if (inv_const == null) 2 else 1;
    if (@as(u8, self.next_local) + need_slots > 14) return false;

    const save_binds = self.binds.items.len;
    const save_loc = self.next_local;
    var prog = try self.new_prog();
    var body_env: u32 = 0;
    const var_slot = try bind_tailrec_args(
        self,
        &prog,
        t,
        args,
        spec,
        var_kind,
        inv_const,
        save_loc,
        &body_env,
    );
    const cond_t: Term = .{ .node = spec.cond, .env = body_env };
    const step_t: Term = .{ .node = spec.step_expr, .env = body_env };
    const base_t: Term = .{ .node = spec.base_expr, .env = body_env };
    const base_jop: lower_types.JumpOp = if (spec.rec_on_true) .if_false else .if_true;
    for (0..max_iters) |iter| {
        try prog.sub(cond_t, .boolean, .boolean);
        try prog.jump(0, base_jop);
        if (iter + 1 < max_iters) {
            try prog.sub(step_t, var_kind, var_kind);
            try prog.op(.{ .store_local = var_slot });
        } else {
            try prog.op(.bail);
        }
    }
    try prog.patch(0);
    try prog.sub(base_t, hint, null);
    try prog.free_locals(save_binds, save_loc);
    try self.push_prog(work, &prog);
    self.next_local = save_loc + need_slots;
    return true;
}

fn bind_tailrec_args(
    self: *ExtCompiler,
    prog: *lower_types.ExprProg,
    t: Term,
    args: []const ExprId,
    spec: TailRec2Spec,
    var_kind: ValKind,
    inv_const: ?Id,
    save_loc: u4,
    body_env: *u32,
) Err!u4 {
    assert(args.len == 2);
    assert(save_loc < 14);
    var var_slot: u4 = save_loc;
    if (inv_const) |icv| {
        body_env.* = try self.ctx.emit_cell(body_env.*, spec.inv_sym, .val, icv, 0);
    } else {
        var_slot = save_loc + 1;
        try prog.sub(t.with(args[spec.inv_idx]), null, null);
        try prog.add(.{ .store_let = .{
            .sym = spec.inv_sym,
            .name = self.ctx.sym_name(spec.inv_sym),
            .slot = save_loc,
        } });
    }
    try prog.sub(t.with(args[spec.var_idx]), var_kind, var_kind);
    try prog.add(.{ .store_let = .{
        .sym = spec.var_sym,
        .name = self.ctx.sym_name(spec.var_sym),
        .slot = var_slot,
    } });
    for (spec.lets[0..spec.let_len]) |lp| {
        body_env.* = try self.ctx.emit_cell(body_env.*, lp.sym, .thunk, lp.val, body_env.*);
    }
    return var_slot;
}

/// Lowers `CHOOSE x \in CONST_SET : body` (and `(CHOOSE x \in CONST_SET : body).field`) for
/// constant finite sets `|CONST_SET| <= 64`, picking the first canonical matching witness.
pub fn try_compile_const_choose(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    bound: lower_types.CoreBound,
    body: ExprId,
    proj_field: ?StrId,
    hint: ?ValKind,
    last_kind: *ValKind,
) Err!bool {
    assert(body < self.ctx.node_count());
    if (bound.set_node == none) return false;
    const elems = (try self.resolve_const_set_elems(t.with(bound.set_node), 64)) orelse
        return false;
    if (elems.len == 0) return error.Bail;
    const p = self.ctx.pool;
    const sample = try self.ctx.gpa.alloc(Id, elems.len);
    for (elems, sample) |el, *dst| {
        dst.* = if (proj_field) |fnm| try layout_mod.extract_record_field(p, el, fnm) else el;
    }
    const out_kind = hint orelse try layout_mod.infer_slice_val_kind(self.ctx.gpa, p, sample);
    var prog = try self.new_prog();
    var any_hit = false;
    var guaranteed_hit = false;
    for (elems, sample) |el, sv| {
        const bt = try self.ctx.bind_bound(t, bound, el);
        const st = try self.eval_static_filter(bt.with(body));
        if (st) |ok| {
            if (!ok) continue;
            const code = try self.encode_const_for_kind(sv, out_kind);
            try prog.op(.{ .push = code });
            try prog.jump(0, .always);
            any_hit = true;
            guaranteed_hit = true;
            break;
        }
        try prog.sub(bt.with(body), .boolean, .boolean);
        try prog.jump(1, .if_false);
        const code = try self.encode_const_for_kind(sv, out_kind);
        try prog.op(.{ .push = code });
        try prog.jump(0, .always);
        try prog.patch(1);
        any_hit = true;
    }
    if (!guaranteed_hit) try prog.op(.bail);
    if (any_hit) try prog.patch(0);
    try prog.add(.{ .set_kind = out_kind });
    try self.push_prog(work, &prog);
    last_kind.* = out_kind;
    assert(elems.len <= 64);
    return true;
}

/// Peeks the finite `[]const Id` element list of an enum-valued container term (`args`, a
/// local slot, or `Head(seq)`).
fn peek_enum_container(self: *ExtCompiler, raw: Term) Err!?[]const Id {
    assert(raw.node < self.ctx.node_count());
    assert(raw.env < self.ctx.cell_count());
    var cur = raw;
    for (0..16) |_| {
        const t = try self.ctx.expand(cur);
        const n = self.ctx.expr(t);
        if (n == .local_ref) {
            if (self.lookup_sym_id(n.local_ref)) |sb| {
                if (sb.kind == .local_val and sb.kind.local_val.vk == .enum_vals) {
                    return sb.kind.local_val.vk.enum_vals;
                }
                if (sb.kind == .term_alias) {
                    cur = sb.kind.term_alias;
                    continue;
                }
            }
        }
        if (try self.resolve_place(t)) |pl| {
            const dn = self.pool.nodes.items[pl.dom];
            if (dn.kind == .enumeration) return dn.kind.enumeration;
            return null;
        }
        if (n == .builtin_call and n.builtin_call.args.len == 1 and
            self.ctx.is_builtin_named(n.builtin_call.bi, "Head"))
        {
            if (try self.resolve_place(t.with(n.builtin_call.args[0]))) |pl| {
                const dn = self.pool.nodes.items[pl.dom];
                if (dn.kind == .sequence) {
                    const ed = self.pool.nodes.items[dn.kind.sequence.elem];
                    if (ed.kind == .enumeration) return ed.kind.enumeration;
                }
            }
        }
        if (try self.peek_kind_or_null(t)) |vk| {
            if (vk == .enum_vals) return vk.enum_vals;
        }
        return null;
    }
    return null;
}

/// Lowers `container[const_key]` when `container` evaluates to a partial enum containing
/// tuples/records/functions (e.g. `args \in {NIL, <<1>>, <<1, x>>, ...}`), emitting a
/// validity guard + `.bail` for non-tuple/short variants before the value `lut_lookup`.
pub fn try_compile_partial_enum_index(
    self: *ExtCompiler,
    work: *ExprWork,
    container_t: Term,
    key_v: Id,
    last_kind: *ValKind,
) Err!bool {
    assert(container_t.node < self.ctx.node_count());
    assert(key_v != none);
    const elems = (try peek_enum_container(self, container_t)) orelse return false;
    if (elems.len == 0) return false;
    const p = self.ctx.pool;
    const proj_vals = try self.ctx.gpa.alloc(?Id, elems.len);
    var valid: std.ArrayList(Id) = .empty;
    var valid_mask: u64 = 0;
    for (elems, proj_vals, 0..) |el, *dst, idx| {
        if (try extract_const_index_opt(p, el, key_v)) |ov| {
            dst.* = ov;
            try valid.append(self.ctx.gpa, ov);
            if (idx < 64) valid_mask |= @as(u64, 1) << @intCast(idx);
        } else {
            dst.* = null;
        }
    }
    if (valid.items.len == 0) return false;
    const out_kind = try layout_mod.infer_slice_val_kind(self.ctx.gpa, p, valid.items);
    const ck: ValKind = .{ .enum_vals = elems };
    try emit_partial_lut_prog(
        self,
        work,
        container_t,
        ck,
        proj_vals,
        valid.items,
        valid_mask,
        out_kind,
    );
    last_kind.* = out_kind;
    return true;
}

/// Shared partial/total LUT emitter: encodes `results` into `tables.values`, guards absent
/// entries via bitmask (`<= 64`) or validity LUT (`> 64`), and emits `.lut_lookup`.
pub fn emit_partial_lut_prog(
    self: *ExtCompiler,
    work: *ExprWork,
    idx_t: Term,
    idx_kind: ValKind,
    results: []const ?Id,
    valid: []const Id,
    valid_mask: u64,
    out_kind: ValKind,
) Err!void {
    assert(results.len > 0);
    assert(valid.len > 0);
    const is_partial = valid.len < results.len;
    const ok_start: u32 = @intCast(self.tables.values.items.len);
    if (is_partial and results.len > 64) {
        for (results) |rv| {
            try self.tables.values.append(self.ctx.gpa, @intFromBool(rv != null));
        }
    }
    const val_start: u32 = @intCast(self.tables.values.items.len);
    for (results) |rv| {
        const enc: u64 = if (rv) |v| try self.encode_const_for_kind(v, out_kind) else 0;
        try self.tables.values.append(self.ctx.gpa, enc);
    }
    var prog = try self.new_prog();
    try prog.sub(idx_t, idx_kind, idx_kind);
    if (is_partial) {
        try prog.op(.dup);
        if (results.len <= 64) {
            try prog.op(.{ .int_in_bit_mask = .{ .base = 0, .mask = valid_mask } });
        } else {
            try prog.op(.{ .lut_lookup = .{ .start = ok_start, .len = @intCast(results.len) } });
        }
        try prog.jump(0, .if_true);
        try prog.op(.bail);
        try prog.patch(0);
    }
    try prog.op(.{ .lut_lookup = .{ .start = val_start, .len = @intCast(results.len) } });
    try prog.add(.{ .set_kind = out_kind });
    try self.push_prog(work, &prog);
}

fn extract_const_index_opt(p: *value.ValuePool, container: Id, key: Id) Err!?Id {
    assert(container != none);
    assert(key != none);
    return ExtCompiler.extract_const_index(p, container, key) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => null,
    };
}

/// Lowers CoreIR `.tuple_proj` (`e[idx+1]`) for sequence places, function places, and partial
/// enum containers (`NIL` / short tuples bail at runtime).
pub fn compile_tuple_proj_node(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    tuple_node: ExprId,
    idx: u32,
    last_kind: *ValKind,
) Err!void {
    assert(tuple_node < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    const tt = t.with(tuple_node);
    const key_v = try self.ctx.mk_int(@as(i64, idx) + 1);
    if (try try_compile_partial_enum_index(self, work, tt, key_v, last_kind)) return;
    if (try self.resolve_place(tt)) |pl| {
        const dn = self.pool.nodes.items[pl.dom];
        if (pl.source != .current or self.prime_depth > 0) return error.Bail;
        if (dn.kind == .sequence) {
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            try self.emit(.{ .push = ir.int_value(@intCast(idx + 1)) });
            try self.emit(.{ .seq_index = .{ .layout = lid, .source = pl.source } });
            last_kind.* = try self.val_kind_of_dom(dn.kind.sequence.elem);
            return;
        }
        if (dn.kind == .function) {
            const entry = self.tables.find_fcn_entry(pl.off) orelse return error.Bail;
            const code = try self.encode_const_for_kind(key_v, entry.key_kind);
            try self.emit(.{ .push = code });
            try self.emit(.{ .fcn_index = .{ .layout = entry.layout_id, .source = pl.source } });
            last_kind.* = try self.val_kind_of_dom(dn.kind.function.elem);
            return;
        }
    }
    return error.Bail;
}

const PrependMatch = struct {
    cat_id: ExprId,
    lhs_elems: []const ExprId,
    seq_node: ExprId,
    cap: u16,
};

fn find_len_builtin_id() ?u32 {
    assert(stdlib.table.len > 0);
    assert(stdlib.table.len < 4096);
    for (stdlib.table, 0..) |entry, i| {
        if (std.mem.eql(u8, entry.name, "Len")) return @intCast(i);
    }
    return null;
}

fn find_prepend_cats(
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const dompool_mod.DomPool,
    vars: []const lower_types.VarLayoutInfo,
    out: *std.ArrayList(PrependMatch),
) Err!void {
    assert(vars.len == ctx.var_count());
    assert(ctx.node_count() > 0);
    const cir = &ctx.model.ir;
    for (cir.tags, 0..) |tag, raw_id| {
        if (tag != .op) continue;
        const id: ExprId = @intCast(raw_id);
        const o = ctx.expr_id(id).op;
        if (o.kind != .seq_cat or o.args.len != 2) continue;
        const ln = ctx.expr_id(o.args[0]);
        const rn = ctx.expr_id(o.args[1]);
        if (ln != .op or ln.op.kind != .tuple or ln.op.args.len == 0) continue;
        if (rn != .state_var or rn.state_var.primed) continue;
        const vi = rn.state_var.idx;
        if (vi >= vars.len or vars[vi].dom == none) continue;
        const dn = pool.nodes.items[vars[vi].dom];
        if (dn.kind != .sequence) continue;
        const cap = if (vars[vi].seq_cap > 0) vars[vi].seq_cap else dn.kind.sequence.capacity;
        if (cap == 0 or cap > 16 or ln.op.args.len > cap) continue;
        try out.append(gpa, .{
            .cat_id = id,
            .lhs_elems = ln.op.args,
            .seq_node = o.args[1],
            .cap = cap,
        });
    }
}

const ScratchIr = struct {
    gpa: Allocator,
    tags: std.ArrayList(core_ir.ExprTag) = .empty,
    a: std.ArrayList(u32) = .empty,
    b: std.ArrayList(u32) = .empty,
    c: std.ArrayList(u32) = .empty,
    locs: std.ArrayList(core_ir.SrcLoc) = .empty,
    meta: std.ArrayList(core_ir.ExprMeta) = .empty,
    extra_ids: std.ArrayList(ExprId) = .empty,

    fn add_node(self: *ScratchIr, tag: core_ir.ExprTag, av: u32, bv: u32, cv: u32) Err!ExprId {
        assert(self.tags.items.len == self.a.items.len);
        const id: ExprId = @intCast(self.tags.items.len);
        try self.tags.append(self.gpa, tag);
        try self.a.append(self.gpa, av);
        try self.b.append(self.gpa, bv);
        try self.c.append(self.gpa, cv);
        try self.locs.append(self.gpa, .{});
        try self.meta.append(self.gpa, .{});
        assert(self.tags.items.len == id + 1);
        return id;
    }

    fn add_ids(self: *ScratchIr, ids: []const ExprId) Err!u32 {
        assert(ids.len <= 32);
        const start: u32 = @intCast(self.extra_ids.items.len);
        try self.extra_ids.appendSlice(self.gpa, ids);
        assert(self.extra_ids.items.len == start + ids.len);
        return start;
    }
};

fn build_prepend_if_chain(sir: *ScratchIr, m: PrependMatch, len_bi: u32) Err!ExprId {
    assert(m.lhs_elems.len > 0);
    assert(m.lhs_elems.len <= m.cap);
    const len_arg = try sir.add_ids(&.{m.seq_node});
    const len_call = try sir.add_node(.builtin_call, len_bi, len_arg, 1);
    var else_id = try sir.add_node(.trap, 0, 0, 0);
    const max_tail = m.cap - @as(u16, @intCast(m.lhs_elems.len));
    var tlen: isize = @intCast(max_tail);
    while (tlen >= 0) : (tlen -= 1) {
        const k: usize = @intCast(tlen);
        var tup_buf: [32]ExprId = undefined;
        @memcpy(tup_buf[0..m.lhs_elems.len], m.lhs_elems);
        for (0..k) |j| {
            const idx_lit = try sir.add_node(.int_lit, @intCast(j + 1), 0, 0);
            const a_start = try sir.add_ids(&.{idx_lit});
            tup_buf[m.lhs_elems.len + j] = try sir.add_node(.fcn_apply, m.seq_node, a_start, 1);
        }
        const total = m.lhs_elems.len + k;
        const t_start = try sir.add_ids(tup_buf[0..total]);
        const tup_id = try sir.add_node(
            .op,
            @backingInt(core_ir.CoreOp.tuple),
            t_start,
            @intCast(total),
        );
        const k_lit = try sir.add_node(.int_lit, @intCast(k), 0, 0);
        const eq_start = try sir.add_ids(&.{ len_call, k_lit });
        const cond_id = try sir.add_node(.op, @backingInt(core_ir.CoreOp.eq), eq_start, 2);
        else_id = try sir.add_node(.if_expr, cond_id, tup_id, else_id);
    }
    return else_id;
}

/// Rewrites `<<e_1, ..., e_k>> \o seq_var` into a bounded `IF Len(seq_var) = j THEN ... ELSE trap`
/// chain on a scratch-cloned `CoreModel` so sequence prepend lowers without host regions.
pub fn rewrite_prepend_seq_cat(
    scratch: Allocator,
    ctx: *ExtCtx,
    pool: *const dompool_mod.DomPool,
    vars: []const lower_types.VarLayoutInfo,
) Err!void {
    assert(vars.len == ctx.var_count());
    assert(ctx.node_count() > 0);
    var matches: std.ArrayList(PrependMatch) = .empty;
    try find_prepend_cats(scratch, ctx.*, pool, vars, &matches);
    if (matches.items.len == 0) return;
    const len_bi = find_len_builtin_id() orelse return;
    const orig = &ctx.model.ir;
    var sir: ScratchIr = .{ .gpa = scratch };
    try sir.tags.appendSlice(scratch, orig.tags);
    try sir.a.appendSlice(scratch, orig.a);
    try sir.b.appendSlice(scratch, orig.b);
    try sir.c.appendSlice(scratch, orig.c);
    try sir.locs.appendSlice(scratch, orig.locs);
    try sir.meta.appendSlice(scratch, orig.meta);
    try sir.extra_ids.appendSlice(scratch, orig.extra_ids);
    for (matches.items) |m| {
        const repl = try build_prepend_if_chain(&sir, m, len_bi);
        sir.tags.items[m.cat_id] = sir.tags.items[repl];
        sir.a.items[m.cat_id] = sir.a.items[repl];
        sir.b.items[m.cat_id] = sir.b.items[repl];
        sir.c.items[m.cat_id] = sir.c.items[repl];
    }
    const new_model = try scratch.create(core_ir.CoreModel);
    new_model.* = ctx.model.*;
    new_model.ir.tags = sir.tags.items;
    new_model.ir.a = sir.a.items;
    new_model.ir.b = sir.b.items;
    new_model.ir.c = sir.c.items;
    new_model.ir.locs = sir.locs.items;
    new_model.ir.meta = sir.meta.items;
    new_model.ir.extra_ids = sir.extra_ids.items;
    const closed_cache = try scratch.alloc(Id, sir.tags.items.len);
    @memset(closed_cache, value.none);
    const closed_state = try scratch.alloc(u8, sir.tags.items.len);
    @memset(closed_state, 0);
    ctx.model = new_model;
    ctx.closed_const_cache = closed_cache;
    ctx.closed_const_state = closed_state;
}

fn expect_tailrec_sim(
    tla: []const u8,
    cfg: []const u8,
    want_viol: @import("gpu_sim.zig").GpuViolationKind,
    want_distinct: ?u64,
) !void {
    const testing = std.testing;
    const gpu_ir = @import("gpu_ir.zig");
    const gpu_sim = @import("gpu_sim.zig");
    assert(tla.len > 0);
    assert(cfg.len > 0);
    var env: gpu_ir.LoadedEnv = undefined;
    try env.load_buffers(testing.allocator, testing.io, tla, cfg);
    defer env.deinit(testing.allocator);
    var diag: gpu_ir.LowerDiag = .{};
    var prog = try lower.try_lower_extended(testing.allocator, &env.env, .{}, &diag);
    defer prog.deinit(testing.allocator);
    if (want_viol == .none) try testing.expectEqual(@as(usize, 0), prog.host_regions.len);
    const res = try gpu_sim.run_sim(testing.allocator, &prog, .{ .check_deadlock = false });
    try testing.expectEqual(want_viol, res.violation);
    if (want_distinct) |d| try testing.expectEqual(d, res.distinct);
}

test "gpu_lower_tailrec: 2-arg tailrec cycle bail, lazy LET, enum tuple_proj, doomed LiveObs" {
    const cfg_std = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const cfg_nil = "CONSTANT NIL = NIL\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";

    // (1) Bounded 2-arg tail-rec succeeds on acyclic tree and bails cleanly on cycle.
    const tr_tla =
        \\---- MODULE TailRecSound ----
        \\EXTENDS Naturals
        \\VARIABLES nxt, isLeaf, cur, res
        \\Nodes == 1..3
        \\RECURSIVE Walk(_, _)
        \\Walk(n, k) == IF isLeaf[n] THEN n + k ELSE Walk(nxt[n], k)
        \\Init == nxt = [n \in Nodes |-> IF n < 3 THEN n + 1 ELSE 3]
        \\     /\ isLeaf = [n \in Nodes |-> n = 3]
        \\     /\ cur = 1 /\ res = 0
        \\Next == res = 0 /\ res' = Walk(cur, 10) /\ UNCHANGED <<nxt, isLeaf, cur>>
        \\TypeOK == nxt \in [Nodes -> Nodes] /\ isLeaf \in [Nodes -> BOOLEAN]
        \\       /\ cur \in Nodes /\ res \in 0..20
        \\====
    ;
    try expect_tailrec_sim(tr_tla, cfg_std, .none, 2);

    const cyc_tla =
        \\---- MODULE TailRecCycle ----
        \\EXTENDS Naturals
        \\VARIABLES nxt, isLeaf, res
        \\Nodes == 1..2
        \\RECURSIVE Walk(_, _)
        \\Walk(n, k) == IF isLeaf[n] THEN n + k ELSE Walk(nxt[n], k)
        \\Init == nxt = [n \in Nodes |-> IF n = 1 THEN 2 ELSE 1]
        \\     /\ isLeaf = [n \in Nodes |-> FALSE] /\ res = 0
        \\Next == res = 0 /\ res' = Walk(1, 0) /\ UNCHANGED <<nxt, isLeaf>>
        \\TypeOK == nxt \in [Nodes -> Nodes] /\ isLeaf \in [Nodes -> BOOLEAN] /\ res \in 0..5
        \\====
    ;
    try expect_tailrec_sim(cyc_tla, cfg_std, .runtime_bail, null);

    // (2) Lazy LET (unused CHOOSE / empty CHOOSE behind guard) + enum tuple_proj bail on NIL.
    const let_tla =
        \\---- MODULE LazyLetEnumProj ----
        \\EXTENDS Naturals, Sequences
        \\CONSTANT NIL
        \\VARIABLES a, x
        \\Init == a = NIL /\ x = 0
        \\Next ==
        \\  \/ (a = NIL /\ a' = <<1, 2>> /\ x' = LET bad == CHOOSE k \in {} : TRUE IN 1)
        \\  \/ (a # NIL /\ a' = a /\ x' = a[2])
        \\TypeOK == a \in {NIL, <<1>>, <<1, 2>>} /\ x \in 0..2
        \\====
    ;
    try expect_tailrec_sim(let_tla, cfg_nil, .none, 3);

    const bad_proj =
        \\---- MODULE ShortTupleProj ----
        \\EXTENDS Naturals, Sequences
        \\CONSTANT NIL
        \\VARIABLES a, x
        \\Init == a = <<1>> /\ x = 0
        \\Next == x = 0 /\ x' = a[2] /\ a' = a
        \\TypeOK == a \in {NIL, <<1>>, <<1, 2>>} /\ x \in 0..2
        \\====
    ;
    try expect_tailrec_sim(bad_proj, cfg_nil, .runtime_bail, null);
}
