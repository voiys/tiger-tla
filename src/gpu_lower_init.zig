//! Sound bit-space `Init` synthesis for the extended GPU lowerer.
//! Mode A enumerates pure Cartesian products into one exact `scratch` allocation.
//! Mode B compiles remaining pure conjuncts onto a temp `ExtCompiler`, orders fields greedily,
//! and backtracks with exact TLC error precedence. Returns `null` to fall back to `eval_init`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const ctx_mod = @import("gpu_lower_ctx.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const init_par = @import("gpu_lower_init_par.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const lower = @import("gpu_lower.zig");
const lower_types = @import("gpu_lower_types.zig");
const static_mod = @import("gpu_lower_static.zig");
const value = @import("value.zig");

const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const Err = lower_types.Err;
const Term = lower_types.Term;
const Id = value.ValueId;
const max_init_fields = init_par.max_init_fields;
const max_init_conjuncts = init_par.max_init_conjuncts;
const max_unroll_elems: u32 = 32;
const max_bt_nodes = init_par.max_bt_nodes;

pub const InitCtx = struct {
    gpa: Allocator,
    scratch: Allocator,
    ctx: ctx_mod.ExtCtx,
    pool: *dompool_mod.DomPool,
    vars: []const lower_types.VarLayoutInfo,
    tables: *layout_mod.LayoutTables,
    word_kind: WordKind,
    total_bits: u32,
    state_mask: WordVal,
    workers: u32 = 1,
};

const ChoiceField = init_par.ChoiceField;
const FTerm = struct { tm: Term, bound_mask: WordVal, covered_vars: u64 };
const Filter = init_par.Filter;
const Sched = init_par.Sched;
const eval_filters = init_par.eval_filters;
const DecompTask = struct { dom: lower_types.DomId, off: u16, set_v: Id };

const InitBuilder = struct {
    ic: InitCtx,
    fixed_word: WordVal = gpu_ir.word_zero,
    fixed_mask: WordVal = gpu_ir.word_zero,
    choice_mask: WordVal = gpu_ir.word_zero,
    covered_vars: u64 = 0,
    fields: std.ArrayList(ChoiceField) = .empty,
    pack_work: std.ArrayList(layout_mod.PackTask) = .empty,

    fn mark_fixed(self: *InitBuilder, off: u16, width: u16, val: u64) void {
        const wk = self.ic.word_kind;
        assert(width > 0);
        assert(width <= 64);
        const fm = bit_mask(wk, off, width);
        assert(mask_zero(wk, gpu_ir.word_and(wk, self.fixed_mask, fm)));
        assert(mask_zero(wk, gpu_ir.word_and(wk, self.choice_mask, fm)));
        self.fixed_word = gpu_ir.word_set_field(wk, self.fixed_word, off, width, val);
        self.fixed_mask = gpu_ir.word_or(wk, self.fixed_mask, fm);
    }

    fn add_field(s: *InitBuilder, off: u16, w: u16, base: u64, n: u32, cs: []const u64) Err!bool {
        const wk = s.ic.word_kind;
        assert(n > 0);
        assert(cs.len == 0 or cs.len == n);
        if (n == 1) {
            if (w > 0) s.mark_fixed(off, w, if (cs.len == 0) base else cs[0]);
            return true;
        }
        if (w == 0 or w > 64 or s.fields.items.len >= max_init_fields) return false;
        const fm = bit_mask(wk, off, w);
        assert(mask_zero(wk, gpu_ir.word_and(wk, s.fixed_mask, fm)));
        assert(mask_zero(wk, gpu_ir.word_and(wk, s.choice_mask, fm)));
        s.choice_mask = gpu_ir.word_or(wk, s.choice_mask, fm);
        const cf: ChoiceField = .{ .off = off, .width = w, .base = base, .count = n, .codes = cs };
        try s.fields.append(s.ic.scratch, cf);
        return true;
    }
};

fn bit_mask(wk: WordKind, off: u16, width: u16) WordVal {
    assert(width <= 64);
    assert(@as(u32, off) + width <= gpu_ir.kind_bits(wk));
    return gpu_ir.word_set_field(wk, gpu_ir.word_zero, off, width, ir.mask64(width));
}

fn mask_zero(wk: WordKind, m: WordVal) bool {
    assert(@backingInt(wk) <= @backingInt(WordKind.w512));
    assert(gpu_ir.kind_bits(wk) >= 32);
    return gpu_ir.word_eql(wk, m, gpu_ir.word_zero);
}

fn mask_sub(wk: WordKind, sub: WordVal, sup: WordVal) bool {
    assert(@backingInt(wk) <= @backingInt(WordKind.w512));
    assert(gpu_ir.kind_bits(wk) >= 32);
    return mask_zero(wk, gpu_ir.word_and(wk, sub, gpu_ir.word_not(wk, sup)));
}

/// Attempts sound bit-space synthesis of all initial states; returns `null` on any bail.
pub fn try_synthesize_inits(ic: InitCtx) Allocator.Error!?[]const WordVal {
    return try_synthesize_inits_mode(WordVal, ic);
}

/// Same as `try_synthesize_inits`, emitting flat `u64` rows at `kind_lanes(ic.word_kind)` stride.
pub fn try_synthesize_inits_packed(ic: InitCtx) Allocator.Error!?gpu_ir.InitSeedSlice {
    assert(ic.vars.len == ic.ctx.var_count());
    assert(ic.total_bits < gpu_ir.kind_bits(ic.word_kind));
    const words = (try try_synthesize_inits_mode(u64, ic)) orelse return null;
    const stride = gpu_ir.kind_lanes(ic.word_kind);
    assert(words.len % stride == 0);
    return .{ .words = words, .count = words.len / stride, .stride = stride };
}

fn try_synthesize_inits_mode(OutT: type, ic: InitCtx) Allocator.Error!?[]const OutT {
    assert(ic.vars.len == ic.ctx.var_count());
    assert(ic.total_bits < gpu_ir.kind_bits(ic.word_kind));
    if (ic.vars.len > 64) return null;
    var has_init = false;
    for (ic.ctx.model.groups) |g| if (g.kind == .init) {
        has_init = true;
        break;
    };
    if (!has_init) return null;
    return synthesize_inner(OutT, ic) catch |err| switch (err) {
        error.Bail => null,
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn synthesize_inner(OutT: type, ic: InitCtx) Err!?[]const OutT {
    assert(ic.vars.len > 0);
    assert(ic.vars.len <= 64);
    var conjs: std.ArrayList(Term) = .empty;
    try collect_init_conjuncts(ic.ctx, &conjs);
    if (conjs.items.len == 0) return null;
    var b: InitBuilder = .{ .ic = ic };
    defer b.pack_work.deinit(ic.scratch);
    var fterms: std.ArrayList(FTerm) = .empty;
    for (conjs.items) |tm| {
        if (try try_bind_eq(&b, tm)) continue;
        var used = false;
        if (!try try_bind_mem_or_sub(&b, tm, &used)) return null;
        if (used) continue;
        const bm = gpu_ir.word_or(ic.word_kind, b.fixed_mask, b.choice_mask);
        const ft: FTerm = .{ .tm = tm, .bound_mask = bm, .covered_vars = b.covered_vars };
        try fterms.append(ic.scratch, ft);
    }
    if (b.covered_vars != ir.mask64(@intCast(ic.vars.len))) return null;
    if (fterms.items.len == 0) return enum_cartesian(OutT, ic, b.fixed_word, b.fields.items);
    return run_filtered_synth(OutT, &b, fterms.items);
}

fn collect_init_conjuncts(ctx: ctx_mod.ExtCtx, out: *std.ArrayList(Term)) Err!void {
    assert(ctx.model.groups.len > 0);
    assert(ctx.var_count() > 0);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    var pi = ctx.model.groups.len;
    while (pi > 0) : (pi -= 1) {
        const g = ctx.model.groups[pi - 1];
        if (g.kind == .init) try work.append(ctx.gpa, .{ .node = g.root, .env = 0 });
    }
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > lower_types.max_work or out.items.len >= max_init_conjuncts) return error.Bail;
        const t = try ctx.expand_shallow(raw);
        const n = ctx.expr(t);
        if (n == .op and n.op.kind == .and_) {
            var xi = n.op.args.len;
            while (xi > 0) : (xi -= 1) try work.append(ctx.gpa, t.with(n.op.args[xi - 1]));
            continue;
        }
        if (n == .quant and n.quant.is_forall) {
            const room = max_init_conjuncts -| (out.items.len + work.items.len);
            if (try try_unroll_forall(ctx, t, n.quant.bound, n.quant.body, room, &work)) continue;
        }
        try out.append(ctx.gpa, t);
    }
}

fn try_unroll_forall(
    ctx: ctx_mod.ExtCtx,
    t: Term,
    b0: lower_types.CoreBound,
    body: core_ir.ExprId,
    room: usize,
    work: *std.ArrayList(Term),
) Err!bool {
    assert(body < ctx.node_count());
    assert(t.env < ctx.cell_count());
    if (b0.set_node == intern.invalid_id) return false;
    const sv = (try ctx.eval_const(t.with(b0.set_node))) orelse return false;
    const es = ctx.enumerate_set(sv, max_unroll_elems) catch |err| switch (err) {
        error.Bail => return false,
        error.OutOfMemory => return error.OutOfMemory,
    };
    if (es.len == 0) return ctx.expr(t.with(body)) != .quant;
    if (es.len > room) return false;
    var bts: [max_unroll_elems]Term = undefined;
    for (es, 0..) |el, i| {
        const bt = ctx.bind_bound(t, b0, el) catch |err| switch (err) {
            error.Bail => return false,
            error.OutOfMemory => return error.OutOfMemory,
        };
        bts[i] = bt.with(body);
    }
    var i = es.len;
    while (i > 0) : (i -= 1) try work.append(ctx.gpa, bts[i - 1]);
    return true;
}

fn try_bind_eq(b: *InitBuilder, tm: Term) Err!bool {
    const ctx = b.ic.ctx;
    assert(tm.node < ctx.node_count());
    const n = ctx.expr(tm);
    if (n != .op or n.op.kind != .eq) return false;
    const xs = n.op.args;
    if (xs.len != 2) return false;
    const lhs = try ctx.expand_shallow(tm.with(xs[0]));
    const rhs_t = try ctx.expand_shallow(tm.with(xs[1]));
    const vi = ctx.variable_of(lhs) orelse return false;
    assert(vi < b.ic.vars.len);
    if ((b.covered_vars & (@as(u64, 1) << @intCast(vi))) != 0) return false;
    const cv = (try ctx.eval_const(rhs_t)) orelse return false;
    const v, const wk = .{ b.ic.vars[vi], b.ic.word_kind };
    const w_ptr, const pw, const sc = .{ &b.fixed_word, &b.pack_work, b.ic.scratch };
    try layout_mod.pack_val_into_word_buf(ctx, b.ic.pool, wk, v.dom, v.offset, cv, w_ptr, sc, pw);
    var pos: u16 = 0;
    while (pos < v.width) : (pos += 64) {
        const w = @min(@as(u16, 64), v.width - pos);
        b.fixed_mask = gpu_ir.word_or(wk, b.fixed_mask, bit_mask(wk, v.offset + pos, w));
    }
    b.covered_vars |= @as(u64, 1) << @intCast(vi);
    return true;
}

fn try_bind_mem_or_sub(b: *InitBuilder, tm: Term, used: *bool) Err!bool {
    const ctx = b.ic.ctx;
    assert(tm.node < ctx.node_count());
    const n = ctx.expr(tm);
    if (n != .op or (n.op.kind != .in_set and n.op.kind != .subseteq)) return true;
    const xs = n.op.args;
    if (xs.len != 2) return true;
    const vi = ctx.variable_of(try ctx.expand_shallow(tm.with(xs[0]))) orelse return true;
    assert(vi < b.ic.vars.len);
    if ((b.covered_vars & (@as(u64, 1) << @intCast(vi))) != 0) return true;
    const rhs_v = (try ctx.eval_const(tm.with(xs[1]))) orelse return true;
    const v = b.ic.vars[vi];
    const kind = b.ic.pool.nodes.items[v.dom].kind;
    const ok = if (n.op.kind == .subseteq)
        (kind == .subset and try pin_subset_bits(b, kind.subset, v.offset, rhs_v))
    else
        try decompose_dom_set(b, v.dom, v.offset, rhs_v);
    if (!ok) return false;
    b.covered_vars |= @as(u64, 1) << @intCast(vi);
    used.* = true;
    return true;
}

fn pin_subset_bits(b: *InitBuilder, xs: []const Id, off: u16, base_set: Id) Err!bool {
    const ctx = b.ic.ctx;
    assert(xs.len <= lower.max_subset_elems);
    assert(base_set != intern.invalid_id);
    const elems = try ctx.enumerate_set(base_set, lower.max_subset_elems);
    var used: [lower.max_subset_elems]bool = @splat(false);
    for (elems) |el| {
        const idx = (try ctx.find_val(xs, el)) orelse return false;
        if (used[idx]) continue;
        used[idx] = true;
        if (!try b.add_field(off + @as(u16, @intCast(idx)), 1, 0, 2, &.{})) return false;
    }
    for (0..xs.len) |idx| if (!used[idx]) b.mark_fixed(off + @as(u16, @intCast(idx)), 1, 0);
    return true;
}

fn decompose_dom_set(
    b: *InitBuilder,
    root_dom: lower_types.DomId,
    root_off: u16,
    root_set: Id,
) Err!bool {
    assert(root_dom < b.ic.pool.nodes.items.len);
    assert(root_set != intern.invalid_id);
    var work: std.ArrayList(DecompTask) = .empty;
    defer work.deinit(b.ic.scratch);
    try work.append(b.ic.scratch, .{ .dom = root_dom, .off = root_off, .set_v = root_set });
    var steps: u32 = 0;
    while (work.pop()) |tk| {
        steps += 1;
        if (steps > 1024 or !try decompose_one_dom(b, &work, tk)) return false;
    }
    return true;
}

fn decompose_one_dom(b: *InitBuilder, work: *std.ArrayList(DecompTask), tk: DecompTask) Err!bool {
    const ctx = b.ic.ctx;
    const p = ctx.pool;
    assert(tk.dom < b.ic.pool.nodes.items.len);
    assert(tk.set_v != intern.invalid_id);
    const node = b.ic.pool.nodes.items[tk.dom];
    const se = p.get(tk.set_v);
    switch (node.kind) {
        .boolean, .integer, .enumeration => return decompose_scalar(b, node, tk.off, tk.set_v),
        .subset => |xs| return decompose_subset(b, xs, tk.off, node.bits, tk.set_v),
        .record => |fields| {
            if (se.tag != .rec_set or se.n != fields.len) return false;
            for (fields) |rf| {
                const fv = rec_field_val(p, tk.set_v, se.n, rf.name) orelse return false;
                const c: DecompTask = .{ .dom = rf.dom, .off = tk.off + rf.rel_off, .set_v = fv };
                try work.append(b.ic.scratch, c);
            }
            return true;
        },
        .function => |f| {
            if (se.tag != .fcn_set or !try fcn_keys_match(ctx, f.keys, se.a)) return false;
            for (0..f.keys.len) |ki| {
                const off = tk.off + @as(u16, @intCast(ki)) * f.elem_bits;
                try work.append(b.ic.scratch, .{ .dom = f.elem, .off = off, .set_v = se.b });
            }
            return true;
        },
        .sequence => return false,
    }
}

fn rec_field_val(p: *const value.ValuePool, rec: Id, n: u32, name: intern.StrId) ?Id {
    assert(n > 0);
    assert(rec != intern.invalid_id);
    for (0..n) |k| if (p.kid(rec, @intCast(k)) == name) return p.kid(rec, @intCast(n + k));
    return null;
}

fn fcn_keys_match(ctx: ctx_mod.ExtCtx, expected: []const Id, dom_set: Id) Err!bool {
    assert(expected.len > 0);
    assert(dom_set != intern.invalid_id);
    const got = try ctx.enumerate_set(dom_set, lower.max_items);
    if (got.len != expected.len) return false;
    for (expected, 0..) |ek, i| {
        if (got[i] == ek or try ctx.same(got[i], ek)) continue;
        if ((try ctx.find_val(got, ek)) == null) return false;
    }
    return true;
}

fn decompose_scalar(b: *InitBuilder, node: lower_types.DomNode, off: u16, set_v: Id) Err!bool {
    const ctx = b.ic.ctx;
    const p = ctx.pool;
    assert(node.bits <= 64);
    assert(set_v != intern.invalid_id);
    if (node.kind == .integer and p.tag(set_v) == .interval) {
        const r = node.kind.integer;
        const lo, const hi = .{ p.get(set_v).i, p.interval_hi(set_v) };
        const span: i128 = @as(i128, hi) - @as(i128, lo) + 1;
        if (lo > hi or lo < r.lo or hi > r.hi or span > lower.max_items) return false;
        return b.add_field(off, node.bits, @intCast(lo - r.lo), @intCast(span), &.{});
    }
    const elems = try ctx.enumerate_set(set_v, lower.max_items);
    if (elems.len == 0) return false;
    if (node.kind == .integer) if (dompool_mod.range_of_ints(p, elems)) |er| {
        const r = node.kind.integer;
        if (er.lo < r.lo or er.hi > r.hi) return false;
        const base: u64 = @intCast(@as(i64, er.lo) - r.lo);
        return b.add_field(off, node.bits, base, @intCast(elems.len), &.{});
    };
    const codes = try ctx.gpa.alloc(u64, elems.len);
    for (elems, codes) |el, *dst| dst.* = switch (node.kind) {
        .boolean => if (p.tag(el) == .bool_v) @intFromBool(p.get(el).i != 0) else return false,
        .integer => |r| if (p.tag(el) == .int_v and p.int_of(el) >= r.lo and p.int_of(el) <= r.hi)
            @intCast(p.int_of(el) - r.lo)
        else
            return false,
        .enumeration => |xs| (try ctx.find_val(xs, el)) orelse return false,
        else => unreachable,
    };
    return b.add_field(off, node.bits, 0, @intCast(codes.len), codes);
}

fn decompose_subset(b: *InitBuilder, xs: []const Id, off: u16, width: u16, set_v: Id) Err!bool {
    const ctx = b.ic.ctx;
    const p = ctx.pool;
    assert(xs.len <= lower.max_subset_elems);
    assert(set_v != intern.invalid_id);
    if (p.tag(set_v) == .subset) return pin_subset_bits(b, xs, off, p.get(set_v).a);
    const elems = try ctx.enumerate_set(set_v, lower.max_items);
    if (elems.len == 0) return false;
    if (width == 0) return elems.len == 1 and (try ctx.enumerate_set(elems[0], 1)).len == 0;
    if (width > 64) return false;
    const codes = try ctx.gpa.alloc(u64, elems.len);
    for (elems, codes) |el, *dst| {
        var mask: u64 = 0;
        for (try ctx.enumerate_set(el, lower.max_subset_elems)) |m| {
            const idx = (try ctx.find_val(xs, m)) orelse return false;
            if (idx >= 64) return false;
            mask |= @as(u64, 1) << @intCast(idx);
        }
        dst.* = mask;
    }
    return b.add_field(off, width, 0, @intCast(codes.len), codes);
}

fn run_filtered_synth(
    OutT: type,
    b: *InitBuilder,
    fterms: []const FTerm,
) Err!?[]const OutT {
    const ic = b.ic;
    assert(fterms.len > 0);
    assert(ic.vars.len > 0);
    var tmp: lower.ExtCompiler = .{
        .ctx = ic.ctx,
        .pool = ic.pool,
        .vars = ic.vars,
        .tables = ic.tables,
        .word_kind = ic.word_kind,
        .total_bits = ic.total_bits,
        .state_mask = ic.state_mask,
    };
    var fs: std.ArrayList(Filter) = .empty;
    if (!try compile_init_filters(&tmp, fterms, &fs)) return null;
    if (fs.items.len == 0) return enum_cartesian(OutT, ic, b.fixed_word, b.fields.items);
    const prog = make_eval_prog(&tmp);
    const ord = try order_fields(ic, b.fixed_mask, b.fields.items, fs.items);
    const sc = try schedule_filters(ic, b.fixed_mask, b.fields.items, ord, fs.items);
    const pre_ok = if (sc.pre.len > 0) eval_filters(&prog, sc.pre, b.fixed_word) else true;
    if (!(pre_ok orelse return null)) return null;
    return bt_enum(OutT, b, &prog, ord, sc);
}

fn compile_init_filters(
    c: *lower.ExtCompiler,
    terms: []const FTerm,
    out: *std.ArrayList(Filter),
) Err!bool {
    assert(terms.len > 0);
    assert(c.host_regions.items.len == 0);
    var seen_err = false;
    for (terms) |ft| {
        if (!try static_mod.init_filter_ast_ok(c.ctx, ft.tm, ft.covered_vars)) return false;
        if (try c.is_tautology_type_conj(ft.tm)) continue;
        c.begin_tape();
        try c.compile_bool_expr(ft.tm);
        if (c.host_regions.items.len > 0 or c.ops.items.len > lower.max_total_ops) return false;
        const rg = c.end_tape();
        const ops = c.ops.items[rg.start..][0..rg.len];
        if (ops.len == 0 or ops[0] == .bail) return false;
        for (ops) |op| if (!pure_init_op(op)) return false;
        const rm = c.tape_read_bits(ops);
        if (!mask_sub(c.word_kind, rm, ft.bound_mask)) return false;
        const me = lower.ExtCompiler.tape_may_error(ops);
        const fast = if (!me) try c.try_fold_fast_pred(ops) else null;
        if (!me and fast != null and fast.? == .constant) {
            if (fast.?.constant) continue;
            if (!seen_err) return false;
        }
        seen_err = seen_err or me;
        try out.append(c.ctx.gpa, .{ .ops = rg, .fast = fast, .rm = rm, .me = me });
    }
    return true;
}

// Keep this exhaustive. tape_read_bits covers direct reads, masks, pop rules and every
// possible strided element (including sequence length). Index expressions and all loop
// bodies are on the same tape. Stack, locals and @ are private to each fresh predicate VM.
// Fast folding only narrows these fields/masks or combines their tests in a Boolean program.
fn pure_init_op(op: gpu_ir.GpuOp) bool {
    return switch (op) {
        .read_field => |rd| rd.source == .current,
        .seq_len, .seq_head, .seq_index => |rd| rd.source == .current,
        .fcn_index => |rd| rd.source == .current,
        .read_bit, .pop_count, .pop_rule => true,
        .test_mask_any, .test_mask_all, .test_mask_none => true,
        .push, .drop, .dup, .load_local, .store_local, .eq, .bool_not => true,
        .int_cmp, .int_add, .int_sub, .int_mul, .int_div_floor, .int_mod, .int_neg => true,
        .int_in_range, .int_in_bit_mask, .int_in_slice => true,
        .set_union, .set_inter, .set_diff, .set_card, .set_subseteq => true,
        .set_bit_test, .set_add_int, .set_rem_int => true,
        .at, .save_at, .jump, .jump_if_false, .jump_if_true => true,
        .loop_int, .loop_idx, .loop_set_bit, .loop_end => true,
        .guard_bail_if_false, .lut_lookup, .bail => true,
        // Sequence writes can also read a source layout absent from tape_read_bits.
        .seq_tail, .seq_append, .seq_copy, .except_update => false,
        .assign_field, .patch_field, .or_bit, .clear_bit => false,
        .patch_bit_set, .patch_bit_clear, .patch_bit_set_dyn => false,
        .read_next_bit, .unchanged, .copy_unchanged, .mark_assigned, .write_zero_mask => false,
        .emit_state, .emit_state_mult, .bool_pop_grid => false,
        .host_eval_scalar, .host_write_place => false,
    };
}

test "Init filters exclude indirect sequence writes and next-state reads" {
    const write: ir.SequenceWrite = .{ .from = .{ .layout = 0 }, .to = 1 };
    try std.testing.expect(!pure_init_op(.{ .seq_copy = write }));
    try std.testing.expect(!pure_init_op(.{ .seq_tail = write }));
    try std.testing.expect(!pure_init_op(.{ .seq_append = write }));
    try std.testing.expect(!pure_init_op(.{ .fcn_index = .{ .layout = 0, .source = .next } }));
    try std.testing.expect(!pure_init_op(.{ .except_update = 0 }));
}

fn make_eval_prog(c: *const lower.ExtCompiler) gpu_ir.GpuProgram {
    assert(c.total_bits < gpu_ir.kind_bits(c.word_kind));
    assert(c.vars.len > 0);
    return .{
        .spec_name = "",
        .word_kind = c.word_kind,
        .total_bits = c.total_bits,
        .state_mask = c.state_mask,
        .required_assignments = 0,
        .check_deadlock = false,
        .trusted_domains = false,
        .hash_layout = gpu_ir.HashLayout.for_word_kind(c.word_kind),
        .vars = &.{},
        .init_states = &.{},
        .bit_rules = &.{},
        .delta_rules = &.{},
        .actions = &.{},
        .ops = c.ops.items,
        .compact_guards = &.{},
        .rule_guards = &.{},
        .rule_updates = &.{},
        .pred_ops = c.pred_ops.items,
        .pattern_masks = c.pattern_masks.items,
        .pattern_values = c.pattern_values.items,
        .reject_bits = &.{},
        .pop_grid_cells = &.{},
        .sequences = c.tables.sequences.items,
        .functions = c.tables.functions.items,
        .values = c.tables.values.items,
        .invariants = &.{},
        .except_invs = &.{},
        .action_inv_indices = &.{},
        .inv_indices = &.{},
        .constraints = null,
        .constraints_fast = null,
        .implied_inits = &.{},
        .implied_actions = &.{},
        .state_fields = &.{},
        .state_sequences = &.{},
        .state_domain = null,
        .view = null,
        .symmetry = null,
        .arena = undefined,
    };
}

fn order_fields(
    ic: InitCtx,
    fixed_mask: WordVal,
    fields: []const ChoiceField,
    filters: []const Filter,
) Err![]const usize {
    const wk = ic.word_kind;
    assert(fields.len <= max_init_fields);
    assert(filters.len <= max_init_conjuncts);
    const order = try ic.scratch.alloc(usize, fields.len);
    var used: [max_init_fields]bool = @splat(false);
    var assigned = fixed_mask;
    for (order) |*slot| {
        var best: usize = 0;
        var bcomp: u32 = 0;
        var bcard: u32 = std.math.maxInt(u32);
        var has = false;
        for (fields, 0..) |fld, fi| {
            if (used[fi]) continue;
            const cand = gpu_ir.word_or(wk, assigned, bit_mask(wk, fld.off, fld.width));
            var comp: u32 = 0;
            for (filters) |f| {
                const need = !mask_sub(wk, f.rm, assigned);
                if (need and mask_sub(wk, f.rm, cand)) comp += 1;
            }
            const rk: u1 = @intFromBool(comp > 0);
            const brk: u1 = @intFromBool(bcomp > 0);
            const pick = !has or rk > brk or
                (rk == brk and (fld.count < bcard or (fld.count == bcard and comp > bcomp)));
            if (!pick) continue;
            has = true;
            best = fi;
            bcomp = comp;
            bcard = fld.count;
        }
        used[best] = true;
        slot.* = best;
        assigned = gpu_ir.word_or(wk, assigned, bit_mask(wk, fields[best].off, fields[best].width));
    }
    return order;
}

fn schedule_filters(
    ic: InitCtx,
    fixed_mask: WordVal,
    fields: []const ChoiceField,
    order: []const usize,
    filters: []const Filter,
) Err!Sched {
    const wk = ic.word_kind;
    assert(fields.len == order.len);
    assert(filters.len <= max_init_conjuncts);
    const after = try ic.scratch.alloc(WordVal, fields.len);
    var cur = fixed_mask;
    for (order, after) |fi, *dst| {
        cur = gpu_ir.word_or(wk, cur, bit_mask(wk, fields[fi].off, fields[fi].width));
        dst.* = cur;
    }
    const f_steps = try ic.scratch.alloc(i32, filters.len);
    const rgs = try ic.scratch.alloc(ir.Range, fields.len);
    @memset(rgs, .{ .start = 0, .len = 0 });
    var pre_n: usize = 0;
    var seen_err = false;
    var pmax: i32 = -1;
    for (filters, f_steps) |f, *dst| {
        var st: i32 = if (mask_sub(wk, f.rm, fixed_mask)) -1 else @intCast(after.len - 1);
        if (st >= 0) for (after, 0..) |am, si| if (mask_sub(wk, f.rm, am)) {
            st = @intCast(si);
            break;
        };
        if (f.me or seen_err) st = @max(st, pmax);
        seen_err = seen_err or f.me;
        pmax = @max(pmax, st);
        dst.* = st;
        if (st < 0) pre_n += 1 else rgs[@intCast(st)].len += 1;
    }
    var off: u32 = 0;
    for (rgs) |*rg| {
        const len = rg.len;
        rg.* = .{ .start = off, .len = 0 };
        off += len;
    }
    const pre = try ic.scratch.alloc(Filter, pre_n);
    const flat = try ic.scratch.alloc(Filter, off);
    var pi: usize = 0;
    for (filters, f_steps) |f, st| if (st < 0) {
        pre[pi] = f;
        pi += 1;
    } else {
        flat[rgs[@intCast(st)].start + rgs[@intCast(st)].len] = f;
        rgs[@intCast(st)].len += 1;
    };
    return .{ .pre = pre, .flat = flat, .ranges = rgs };
}

fn enum_cartesian(
    OutT: type,
    ic: InitCtx,
    fixed: WordVal,
    fields: []const ChoiceField,
) Err!?[]const OutT {
    const wk = ic.word_kind;
    assert(fields.len <= max_init_fields);
    var prod: u64 = 1;
    for (fields) |f| {
        const res = std.math.mul(u64, prod, f.count) catch |err| switch (err) {
            error.Overflow => return null,
        };
        if (res == 0 or res > gpu_ir.max_init_states) return null;
        prod = res;
    }
    assert(prod <= gpu_ir.max_init_states);
    const n_rows: usize = @intCast(prod);
    const stride: usize = if (comptime OutT == u64) gpu_ir.kind_lanes(wk) else 8;
    const out = try ic.scratch.alloc(OutT, if (comptime OutT == u64) n_rows * stride else n_rows);
    var idxs: [max_init_fields]u32 = @splat(0);
    var word = fixed;
    for (fields) |f| word = gpu_ir.word_set_field(wk, word, f.off, f.width, f.code_at(0));
    for (0..n_rows) |ri| {
        if (comptime OutT == u64) {
            @memcpy(out[ri * stride ..][0..stride], word[0..stride]);
        } else {
            out[ri] = word;
        }
        var k = fields.len;
        while (k > 0) : (k -= 1) {
            const f = fields[k - 1];
            idxs[k - 1] += 1;
            if (idxs[k - 1] < f.count) {
                word = gpu_ir.word_set_field(wk, word, f.off, f.width, f.code_at(idxs[k - 1]));
                break;
            }
            idxs[k - 1] = 0;
            word = gpu_ir.word_set_field(wk, word, f.off, f.width, f.code_at(0));
        }
    }
    return out;
}

fn bt_enum(
    OutT: type,
    b: *const InitBuilder,
    prog: *const gpu_ir.GpuProgram,
    ord: []const usize,
    sc: Sched,
) Err!?[]const OutT {
    assert(b.fields.items.len == ord.len);
    assert(b.ic.workers >= 1);
    if (comptime OutT == u64) {
        return init_par.bt_enum_parallel_packed(
            b.ic.gpa,
            b.ic.scratch,
            b.ic.word_kind,
            b.fixed_word,
            b.fields.items,
            prog,
            ord,
            sc,
            b.ic.workers,
            max_bt_nodes,
            gpu_ir.kind_lanes(b.ic.word_kind),
        );
    }
    return init_par.bt_enum_parallel(
        b.ic.gpa,
        b.ic.scratch,
        b.ic.word_kind,
        b.fixed_word,
        b.fields.items,
        prog,
        ord,
        sc,
        b.ic.workers,
        max_bt_nodes,
    );
}

pub fn pack_rows_into_words(
    scratch: Allocator,
    ctx: ctx_mod.ExtCtx,
    env_pool: *const value.ValuePool,
    pool: *const dompool_mod.DomPool,
    vars: []const lower_types.VarLayoutInfo,
    word_kind: WordKind,
    rows: []const Id,
) Err![]WordVal {
    return pack_rows_mode(WordVal, scratch, ctx, env_pool, pool, vars, word_kind, rows);
}

pub fn pack_rows_into_packed(
    scratch: Allocator,
    ctx: ctx_mod.ExtCtx,
    env_pool: *const value.ValuePool,
    pool: *const dompool_mod.DomPool,
    vars: []const lower_types.VarLayoutInfo,
    word_kind: WordKind,
    rows: []const Id,
) Err!gpu_ir.InitSeedSlice {
    assert(vars.len > 0);
    const words = try pack_rows_mode(u64, scratch, ctx, env_pool, pool, vars, word_kind, rows);
    const stride = gpu_ir.kind_lanes(word_kind);
    assert(words.len % stride == 0);
    return .{ .words = words, .count = words.len / stride, .stride = stride };
}

fn pack_rows_mode(
    OutT: type,
    scratch: Allocator,
    ctx: ctx_mod.ExtCtx,
    env_pool: *const value.ValuePool,
    pool: *const dompool_mod.DomPool,
    vars: []const lower_types.VarLayoutInfo,
    word_kind: WordKind,
    rows: []const Id,
) Err![]OutT {
    const nvars = vars.len;
    assert(nvars > 0);
    if (rows.len == 0 or rows.len % nvars != 0) return error.Bail;
    const n_rows = rows.len / nvars;
    const stride: usize = if (comptime OutT == u64) gpu_ir.kind_lanes(word_kind) else 8;
    const out = try scratch.alloc(OutT, if (comptime OutT == u64) n_rows * stride else n_rows);
    var work: std.ArrayList(layout_mod.PackTask) = .empty;
    defer work.deinit(scratch);
    for (0..n_rows) |ri| {
        var w = gpu_ir.word_zero;
        for (vars, 0..) |v, vi| {
            const vid = try ctx.import_val(env_pool, rows[ri * nvars + vi]);
            try layout_mod.pack_val_into_word_buf(
                ctx,
                pool,
                word_kind,
                v.dom,
                v.offset,
                vid,
                &w,
                scratch,
                &work,
            );
        }
        if (comptime OutT == u64) {
            @memcpy(out[ri * stride ..][0..stride], w[0..stride]);
        } else {
            out[ri] = w;
        }
    }
    return out;
}
