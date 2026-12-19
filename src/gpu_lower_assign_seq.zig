//! Sequence and wide-subset assignment lowering for `gpu_lower.zig`.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const value = @import("value.zig");

const Id = value.ValueId;
const none = ast.invalid_id;
const Err = lower.Err;
const Term = lower.Term;
const DomPool = lower.DomPool;
const Place = lower.Place;
const ExtCompiler = lower.ExtCompiler;
const max_subset_elems = lower.max_subset_elems;

pub fn seq_elems_match(self: *ExtCompiler, src_pl: Place, dst_pl: Place) Err!bool {
    assert(src_pl.dom < self.pool.nodes.items.len);
    assert(dst_pl.dom < self.pool.nodes.items.len);
    const sn = self.pool.nodes.items[src_pl.dom];
    const dn = self.pool.nodes.items[dst_pl.dom];
    if (sn.kind != .sequence or dn.kind != .sequence) return false;
    return self.dom_exact_equal(sn.kind.sequence.elem, dn.kind.sequence.elem);
}

pub fn emit_seq_empty(self: *ExtCompiler, dst_id: u32, patch: bool) Err!void {
    assert(dst_id < self.tables.sequences.items.len);
    const sq = self.tables.sequences.items[dst_id];
    assert(sq.capacity <= 64);
    try self.emit(.{ .push = 0 });
    try self.emit_write_field(sq.len, patch);
    for (0..sq.capacity) |i| {
        try self.emit(.{ .push = 0 });
        try self.emit_write_field(ExtCompiler.seq_elem_field(sq, i, true), patch);
    }
}

pub fn assign_seq_tuple(
    self: *ExtCompiler,
    pl: Place,
    dst_id: u32,
    rhs: Term,
    xs: []const ast.NodeId,
    patch: bool,
) Err!void {
    assert(dst_id < self.tables.sequences.items.len);
    const sq = self.tables.sequences.items[dst_id];
    if (xs.len > sq.capacity) return error.Bail;
    if (xs.len == 0) return emit_seq_empty(self, dst_id, patch);
    const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
    const ek = try self.val_kind_of_dom(sdom.elem);
    try self.emit(.{ .push = xs.len });
    try self.emit_write_field(sq.len, patch);
    for (0..sq.capacity) |i| {
        if (i < xs.len) {
            const got = try self.compile_expr(rhs.with(xs[i]), ek);
            try self.emit_coerce_kind(got, ek);
        } else {
            try self.emit(.{ .push = 0 });
        }
        try self.emit_write_field(ExtCompiler.seq_elem_field(sq, i, i >= xs.len), patch);
    }
    assert(xs.len <= sq.capacity);
}

pub fn assign_seq_subseq_const(
    self: *ExtCompiler,
    src_pl: Place,
    src_id: u32,
    dst_id: u32,
    m: i64,
    n_val: i64,
    patch: bool,
) Err!void {
    assert(src_id < self.tables.sequences.items.len);
    assert(dst_id < self.tables.sequences.items.len);
    if (m > n_val) return emit_seq_empty(self, dst_id, patch);
    if (m < 1) return error.Bail;
    const out_len = n_val - m + 1;
    const dst_sq = self.tables.sequences.items[dst_id];
    const src_sq = self.tables.sequences.items[src_id];
    if (out_len > dst_sq.capacity or n_val > src_sq.capacity) return error.Bail;
    try self.emit(.{ .seq_len = .{ .layout = src_id, .source = src_pl.source } });
    try self.emit_push_cmp(ir.int_value(@intCast(n_val)), .ge);
    try self.emit_bail_unless();
    try self.emit(.{ .push = @intCast(out_len) });
    try self.emit_write_field(dst_sq.len, patch);
    for (0..dst_sq.capacity) |i| {
        if (i < @as(usize, @intCast(out_len))) {
            const si: usize = @intCast(m - 1 + @as(i64, @intCast(i)));
            const sf = ExtCompiler.seq_elem_field(src_sq, si, true);
            try self.emit(.{ .read_field = .{ .field = sf, .source = src_pl.source } });
        } else {
            try self.emit(.{ .push = 0 });
        }
        try self.emit_write_field(ExtCompiler.seq_elem_field(dst_sq, i, true), patch);
    }
}

const SeqSliceArg = struct {
    src_pl: Place,
    src_id: u32,
    m_term: ?Term = null,
    n_term: ?Term = null,
};

pub fn parse_seq_slice_arg(self: *ExtCompiler, pl: Place, raw: Term) Err!?SeqSliceArg {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(raw.node < self.ctx.store.nodes.items.len);
    const t = try self.ctx.expand(raw);
    if (try self.resolve_matching_seq(t, pl)) |s| {
        return .{ .src_pl = s.pl, .src_id = s.id };
    }
    const n = self.ctx.expr(t);
    if (n == .apply and n.apply.module_alias == none and
        std.mem.eql(u8, self.ctx.str(n.apply.op_name), "SubSeq"))
    {
        const xs = self.ctx.args(n.apply.args);
        if (xs.len != 3) return null;
        const s = (try self.resolve_matching_seq(t.with(xs[0]), pl)) orelse return null;
        return .{
            .src_pl = s.pl,
            .src_id = s.id,
            .m_term = t.with(xs[1]),
            .n_term = t.with(xs[2]),
        };
    }
    return null;
}

/// Evaluates a `SeqSliceArg` into `(m_slot, len_slot)` with exact TLC `SubSeq` bounds checks.
pub fn emit_seq_slice_bounds(
    self: *ExtCompiler,
    arg: SeqSliceArg,
    m_slot: u4,
    len_slot: u4,
) Err!void {
    assert(arg.src_id < self.tables.sequences.items.len);
    assert(m_slot != len_slot);
    const rd: ir.SequenceRead = .{ .layout = arg.src_id, .source = arg.src_pl.source };
    if (arg.m_term == null) {
        try self.emit(.{ .push = ir.int_value(1) });
        try self.emit(.{ .store_local = m_slot });
        try self.emit(.{ .seq_len = rd });
        try self.emit(.{ .store_local = len_slot });
        return;
    }
    try self.compile_int_expr(arg.m_term.?);
    try self.emit(.{ .store_local = m_slot });
    try self.compile_int_expr(arg.n_term.?);
    try self.emit(.{ .store_local = len_slot });
    try self.emit(.{ .load_local = m_slot });
    try self.emit(.{ .load_local = len_slot });
    try self.emit(.{ .int_cmp = .gt });
    const j_nonempty = try self.emit_jump(.{ .jump_if_false = 0 });
    try self.emit(.{ .push = 0 });
    try self.emit(.{ .store_local = len_slot });
    const j_done = try self.emit_jump(.{ .jump = 0 });
    self.patch_jump(j_nonempty);
    try self.emit(.{ .load_local = m_slot });
    try self.emit_push_cmp(ir.int_value(1), .ge);
    try self.emit_bail_unless();
    try self.emit(.{ .load_local = len_slot });
    try self.emit(.{ .seq_len = rd });
    try self.emit(.{ .int_cmp = .le });
    try self.emit_bail_unless();
    try self.emit(.{ .load_local = len_slot });
    try self.emit(.{ .load_local = m_slot });
    try self.emit(.int_sub);
    try self.emit(.{ .push = ir.int_value(1) });
    try self.emit(.int_add);
    try self.emit(.{ .store_local = len_slot });
    self.patch_jump(j_done);
}

pub fn emit_pop_write_seq_slots(
    self: *ExtCompiler,
    dst_sq: ir.Sequence,
    len_slot: u4,
    patch: bool,
) Err!void {
    assert(dst_sq.capacity > 0);
    assert(dst_sq.capacity <= 32);
    assert(dst_sq.len.width > 0);
    var i: usize = dst_sq.capacity;
    while (i > 0) {
        i -= 1;
        try self.emit_write_field(ExtCompiler.seq_elem_field(dst_sq, i, false), patch);
    }
    try self.emit(.{ .load_local = len_slot });
    try self.emit_write_field(dst_sq.len, patch);
}

pub fn assign_seq_subseq_dyn(
    self: *ExtCompiler,
    src_pl: Place,
    src_id: u32,
    dst_id: u32,
    m_term: Term,
    n_term: Term,
    patch: bool,
) Err!void {
    assert(src_id < self.tables.sequences.items.len);
    assert(dst_id < self.tables.sequences.items.len);
    const dst_sq = self.tables.sequences.items[dst_id];
    if (dst_sq.capacity > 32 or self.next_local >= 14) return error.Bail;
    const m_slot = self.next_local;
    const len_slot = self.next_local + 1;
    self.next_local += 2;
    defer self.next_local -= 2;
    try emit_seq_slice_bounds(self, .{
        .src_pl = src_pl,
        .src_id = src_id,
        .m_term = m_term,
        .n_term = n_term,
    }, m_slot, len_slot);
    try self.emit_seq_cap_guard(len_slot, dst_sq.capacity);
    const zero_v: u64 = if (dst_sq.first.int_base) |b| ir.int_value(b) else 0;
    const rd: ir.SequenceRead = .{ .layout = src_id, .source = src_pl.source };
    for (0..dst_sq.capacity) |i| {
        try self.emit(.{ .push = ir.int_value(@intCast(i)) });
        try self.emit(.{ .load_local = len_slot });
        try self.emit(.{ .int_cmp = .lt });
        const j_zero = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit_seq_slice_load(rd, m_slot, i);
        try self.emit_else_push(j_zero, zero_v);
    }
    try emit_pop_write_seq_slots(self, dst_sq, len_slot, patch);
}

pub fn assign_seq_cat_slices(
    self: *ExtCompiler,
    dst_id: u32,
    lhs: SeqSliceArg,
    rhs: SeqSliceArg,
    patch: bool,
) Err!void {
    assert(dst_id < self.tables.sequences.items.len);
    const dst_sq = self.tables.sequences.items[dst_id];
    if (dst_sq.capacity > 32 or self.next_local >= 11) return error.Bail;
    const lm = self.next_local;
    const ll = self.next_local + 1;
    const rm = self.next_local + 2;
    const rl = self.next_local + 3;
    const tl = self.next_local + 4;
    self.next_local += 5;
    defer self.next_local -= 5;
    try emit_seq_slice_bounds(self, lhs, lm, ll);
    try emit_seq_slice_bounds(self, rhs, rm, rl);
    try self.emit(.{ .load_local = ll });
    try self.emit(.{ .load_local = rl });
    try self.emit(.int_add);
    try self.emit(.{ .store_local = tl });
    try self.emit_seq_cap_guard(tl, dst_sq.capacity);
    const zero_v: u64 = if (dst_sq.first.int_base) |b| ir.int_value(b) else 0;
    const lrd: ir.SequenceRead = .{ .layout = lhs.src_id, .source = lhs.src_pl.source };
    const rrd: ir.SequenceRead = .{ .layout = rhs.src_id, .source = rhs.src_pl.source };
    for (0..dst_sq.capacity) |i| {
        const iv = ir.int_value(@intCast(i));
        try self.emit(.{ .push = iv });
        try self.emit(.{ .load_local = ll });
        try self.emit(.{ .int_cmp = .lt });
        const j_not_l = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit_seq_slice_load(lrd, lm, i);
        const j_done1 = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(j_not_l);
        try self.emit(.{ .push = iv });
        try self.emit(.{ .load_local = tl });
        try self.emit(.{ .int_cmp = .lt });
        const j_zero = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .load_local = rm });
        try self.emit(.{ .push = iv });
        try self.emit(.{ .load_local = ll });
        try self.emit(.int_sub);
        try self.emit(.int_add);
        try self.emit(.{ .seq_index = rrd });
        const j_done2 = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(j_zero);
        try self.emit(.{ .push = zero_v });
        self.patch_jump(j_done1);
        self.patch_jump(j_done2);
    }
    try emit_pop_write_seq_slots(self, dst_sq, tl, patch);
}

pub fn try_assign_subseq_tail(
    self: *ExtCompiler,
    src_pl: Place,
    src_id: u32,
    dst_id: u32,
    hi_raw: Term,
    patch: bool,
) Err!bool {
    const hi_t = try self.ctx.expand(hi_raw);
    const hi_n = self.ctx.expr(hi_t);
    if (hi_n != .apply or hi_n.apply.module_alias != none) return false;
    if (!std.mem.eql(u8, self.ctx.str(hi_n.apply.op_name), "Len")) return false;
    const la = self.ctx.args(hi_n.apply.args);
    if (la.len != 1) return false;
    const lpl = (try self.resolve_place(hi_t.with(la[0]))) orelse return false;
    if (lpl.off != src_pl.off or lpl.source != src_pl.source) return false;
    const lrd: ir.SequenceRead = .{ .layout = src_id, .source = src_pl.source };
    try self.emit(.{ .seq_len = lrd });
    try self.emit_push_cmp(0, .eq);
    const j_ne = try self.emit_jump(.{ .jump_if_false = 0 });
    try emit_seq_empty(self, dst_id, patch);
    const j_end = try self.emit_jump(.{ .jump = 0 });
    self.patch_jump(j_ne);
    try self.emit(.{ .seq_tail = .{ .from = lrd, .to = dst_id, .patch = patch } });
    self.patch_jump(j_end);
    return true;
}

pub fn assign_seq_subseq(
    self: *ExtCompiler,
    pl: Place,
    dst_id: u32,
    rhs: Term,
    xs: []const ast.NodeId,
    patch: bool,
) Err!void {
    assert(xs.len == 3);
    assert(dst_id < self.tables.sequences.items.len);
    const src = (try self.resolve_matching_seq(rhs.with(xs[0]), pl)) orelse return error.Bail;
    if (try self.ctx.eval_const(rhs.with(xs[1]))) |mv| {
        if (self.ctx.env.pool.tag(mv) != .int_v) return error.Bail;
        const m = self.ctx.env.pool.int_of(mv);
        if (try self.ctx.eval_const(rhs.with(xs[2]))) |nv| {
            if (self.ctx.env.pool.tag(nv) != .int_v) return error.Bail;
            return assign_seq_subseq_const(
                self,
                src.pl,
                src.id,
                dst_id,
                m,
                self.ctx.env.pool.int_of(nv),
                patch,
            );
        }
        if (m == 2 and
            try try_assign_subseq_tail(self, src.pl, src.id, dst_id, rhs.with(xs[2]), patch))
        {
            return;
        }
    }
    return assign_seq_subseq_dyn(
        self,
        src.pl,
        src.id,
        dst_id,
        rhs.with(xs[1]),
        rhs.with(xs[2]),
        patch,
    );
}

pub fn is_empty_tuple_term(self: *const ExtCompiler, t: Term) bool {
    assert(t.node < self.ctx.store.nodes.items.len);
    const n = self.ctx.expr(t);
    assert(t.env < self.ctx.env.cells.items.len);
    return n == .op and n.op.kind == .tuple and self.ctx.args(n.op.args).len == 0;
}

pub fn try_assign_seq_cat_tuple(
    self: *ExtCompiler,
    pl: Place,
    dst_id: u32,
    lt: Term,
    rt: Term,
    items: []const ast.NodeId,
    patch: bool,
) Err!bool {
    const src_pl = (try self.resolve_place(lt)) orelse return false;
    if (!try seq_elems_match(self, src_pl, pl)) return error.Bail;
    const src_id = self.tables.find_seq(src_pl.off) orelse return error.Bail;
    const ek = try self.val_kind_of_dom(self.pool.nodes.items[pl.dom].kind.sequence.elem);
    for (items, 0..) |item, i| {
        const got = try self.compile_expr(rt.with(item), ek);
        try self.emit_coerce_kind(got, ek);
        const from: ir.SequenceRead = if (i == 0)
            .{ .layout = src_id, .source = src_pl.source }
        else
            .{ .layout = dst_id, .source = .next };
        try self.emit(.{ .seq_append = .{
            .from = from,
            .to = dst_id,
            .patch = if (i == 0) patch else true,
        } });
    }
    return true;
}

pub fn assign_seq_cat(
    self: *ExtCompiler,
    pl: Place,
    dst_id: u32,
    rhs: Term,
    xs: []const ast.NodeId,
    patch: bool,
) Err!void {
    assert(xs.len == 2);
    assert(dst_id < self.tables.sequences.items.len);
    const lt = try self.ctx.expand(rhs.with(xs[0]));
    const rt = try self.ctx.expand(rhs.with(xs[1]));
    const rn = self.ctx.expr(rt);
    if (rn == .op and rn.op.kind == .tuple and self.ctx.args(rn.op.args).len > 0) {
        const r_args = self.ctx.args(rn.op.args);
        if (try try_assign_seq_cat_tuple(self, pl, dst_id, lt, rt, r_args, patch)) {
            return;
        }
    }
    if (try parse_seq_slice_arg(self, pl, lt)) |la| {
        if (try parse_seq_slice_arg(self, pl, rt)) |ra| {
            return assign_seq_cat_slices(self, dst_id, la, ra, patch);
        }
    }
    return error.Bail;
}

pub fn strip_empty_seq_cat(self: *const ExtCompiler, rhs0: Term) Err!Term {
    assert(rhs0.node < self.ctx.store.nodes.items.len);
    var rhs = rhs0;
    for (0..8) |_| {
        const cur_n = self.ctx.expr(rhs);
        if (cur_n == .op and cur_n.op.kind == .seq_cat) {
            const cxs = self.ctx.args(cur_n.op.args);
            if (cxs.len == 2) {
                const lt = try self.ctx.expand(rhs.with(cxs[0]));
                const rt = try self.ctx.expand(rhs.with(cxs[1]));
                if (is_empty_tuple_term(self, rt)) {
                    rhs = lt;
                    continue;
                }
                if (is_empty_tuple_term(self, lt)) {
                    rhs = rt;
                    continue;
                }
            }
        }
        break;
    }
    assert(rhs.env < self.ctx.env.cells.items.len);
    return rhs;
}

pub fn try_assign_seq_apply(
    self: *ExtCompiler,
    pl: Place,
    dst_id: u32,
    rhs: Term,
    ap: @FieldType(ast.Expr, "apply"),
    patch: bool,
) Err!bool {
    const nm = self.ctx.str(ap.op_name);
    const xs = self.ctx.args(ap.args);
    if (std.mem.eql(u8, nm, "SubSeq") and xs.len == 3) {
        try assign_seq_subseq(self, pl, dst_id, rhs, xs, patch);
        return true;
    }
    if (std.mem.eql(u8, nm, "Tail") and xs.len == 1) {
        const s = (try self.resolve_matching_seq(rhs.with(xs[0]), pl)) orelse
            return error.Bail;
        try self.emit(.{ .seq_tail = .{
            .from = .{ .layout = s.id, .source = s.pl.source },
            .to = dst_id,
            .patch = patch,
        } });
        return true;
    }
    if (std.mem.eql(u8, nm, "Append") and xs.len == 2) {
        const s = (try self.resolve_matching_seq(rhs.with(xs[0]), pl)) orelse
            return error.Bail;
        const ek = try self.val_kind_of_dom(self.pool.nodes.items[pl.dom].kind.sequence.elem);
        const got = try self.compile_expr(rhs.with(xs[1]), ek);
        try self.emit_coerce_kind(got, ek);
        try self.emit(.{ .seq_append = .{
            .from = .{ .layout = s.id, .source = s.pl.source },
            .to = dst_id,
            .patch = patch,
        } });
        return true;
    }
    return false;
}

pub fn assign_sequence(self: *ExtCompiler, pl: Place, rhs0: Term, patch: bool) Err!void {
    const dst_id = self.tables.find_seq(pl.off) orelse return error.Bail;
    assert(dst_id < self.tables.sequences.items.len);
    assert(pl.dom < self.pool.nodes.items.len);
    const rhs = try strip_empty_seq_cat(self, rhs0);
    const n = self.ctx.expr(rhs);
    if (n == .op and n.op.kind == .tuple) {
        return assign_seq_tuple(self, pl, dst_id, rhs, self.ctx.args(n.op.args), patch);
    }
    if (n == .fcn_def) {
        return assign_seq_fcn_def(self, pl, dst_id, rhs, n.fcn_def, patch);
    }
    if (n == .except) {
        return assign_seq_except(self, pl, dst_id, rhs, n.except, patch);
    }
    if (n == .op and n.op.kind == .seq_cat) {
        return assign_seq_cat(self, pl, dst_id, rhs, self.ctx.args(n.op.args), patch);
    }
    if (n == .apply and n.apply.module_alias == none) {
        if (try try_assign_seq_apply(self, pl, dst_id, rhs, n.apply, patch)) return;
    }
    if (try self.resolve_matching_seq(rhs, pl)) |s| {
        if (patch and s.id == dst_id and s.pl.source == .current) return;
        try self.emit(.{ .seq_copy = .{
            .from = .{ .layout = s.id, .source = s.pl.source },
            .to = dst_id,
            .patch = patch,
        } });
        return;
    }
    return error.Bail;
}

pub fn assign_seq_fcn_def(
    self: *ExtCompiler,
    pl: Place,
    dst_id: u32,
    rhs: Term,
    fd: @FieldType(ast.Expr, "fcn_def"),
    patch: bool,
) Err!void {
    assert(dst_id < self.tables.sequences.items.len);
    assert(pl.dom < self.pool.nodes.items.len);
    const bs = self.ctx.bounds(fd.bounds);
    if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return error.Bail;
    const dom_v = (try self.ctx.eval_const(rhs.with(bs[0].set_node))) orelse return error.Bail;
    const seq_len = (try DomPool.fcn_set_seq_len(self.ctx, dom_v)) orelse return error.Bail;
    const sq = self.tables.sequences.items[dst_id];
    if (seq_len > sq.capacity) return error.Bail;
    const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
    const ek = try self.val_kind_of_dom(sdom.elem);
    try self.emit(.{ .push = seq_len });
    try self.emit_write_field(sq.len, patch);
    for (0..sq.capacity) |i| {
        if (i < seq_len) {
            const kv = try self.ctx.mk_int(@intCast(i + 1));
            const bt = try self.ctx.bind_bound(rhs, bs[0], kv);
            const got = try self.compile_expr(bt.with(fd.body), ek);
            try self.emit_coerce_kind(got, ek);
        } else {
            try self.emit(.{ .push = 0 });
        }
        try self.emit_write_field(ExtCompiler.seq_elem_field(sq, i, i >= seq_len), patch);
    }
    assert(seq_len <= sq.capacity);
}

pub fn emit_seq_patch_at_idx(self: *ExtCompiler, dst_id: u32, idx_slot: u4, val_slot: u4) Err!void {
    assert(dst_id < self.tables.sequences.items.len);
    assert(idx_slot != val_slot);
    const sq = self.tables.sequences.items[dst_id];
    var done_jmps: [64]u32 = undefined;
    if (sq.capacity > done_jmps.len) return error.Bail;
    for (0..sq.capacity) |i| {
        try self.emit(.{ .load_local = idx_slot });
        try self.emit(.{ .push = ir.int_value(@intCast(i + 1)) });
        try self.emit(.eq);
        const skip = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .load_local = val_slot });
        try self.emit(.{ .patch_field = ExtCompiler.seq_elem_field(sq, i, false) });
        done_jmps[i] = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(skip);
    }
    self.patch_all(done_jmps[0..sq.capacity]);
}

pub fn assign_seq_except(
    self: *ExtCompiler,
    pl: Place,
    dst_id: u32,
    rhs: Term,
    ex: @FieldType(ast.Expr, "except"),
    patch: bool,
) Err!void {
    assert(dst_id < self.tables.sequences.items.len);
    assert(pl.dom < self.pool.nodes.items.len);
    const upds = self.ctx.ex_upds(ex.updates);
    if (upds.len != 1) return error.Bail;
    const path = self.ctx.ex_paths(upds[0].path);
    if (path.len != 1 or path[0].is_field) return error.Bail;
    if (try self.has_at_in_term(rhs.with(upds[0].value))) return error.Bail;
    const base_t = try self.ctx.expand(rhs.with(ex.base));
    const base_n = self.ctx.expr(base_t);
    if (base_n == .fcn_def) {
        try assign_seq_fcn_def(self, pl, dst_id, base_t, base_n.fcn_def, patch);
    } else if (try self.resolve_matching_seq(base_t, pl)) |s| {
        try self.emit(.{ .seq_copy = .{
            .from = .{ .layout = s.id, .source = s.pl.source },
            .to = dst_id,
            .patch = patch,
        } });
    } else return error.Bail;
    if (self.next_local >= 14) return error.Bail;
    const idx_slot = self.next_local;
    const val_slot = self.next_local + 1;
    self.next_local += 2;
    defer self.next_local -= 2;
    try self.compile_int_expr(rhs.with(path[0].key_node));
    try self.emit(.{ .store_local = idx_slot });
    try self.emit(.{ .load_local = idx_slot });
    try self.emit_push_cmp(ir.int_value(1), .ge);
    const j_lo = try self.emit_jump(.{ .jump_if_false = 0 });
    try self.emit(.{ .load_local = idx_slot });
    try self.emit(.{ .seq_len = .{ .layout = dst_id, .source = .next } });
    try self.emit(.{ .int_cmp = .le });
    const j_hi = try self.emit_jump(.{ .jump_if_false = 0 });
    const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
    const ek = try self.val_kind_of_dom(sdom.elem);
    const got = try self.compile_expr(rhs.with(upds[0].value), ek);
    try self.emit_coerce_kind(got, ek);
    try self.emit(.{ .store_local = val_slot });
    try emit_seq_patch_at_idx(self, dst_id, idx_slot, val_slot);
    self.patch_jump(j_lo);
    self.patch_jump(j_hi);
}

pub fn assign_wide_subset(
    self: *ExtCompiler,
    pl: Place,
    elems: []const Id,
    rhs: Term,
    patch: bool,
) Err!void {
    const n = self.ctx.expr(rhs);
    assert(elems.len > 64);
    assert(elems.len <= max_subset_elems);
    if (n != .op or n.op.kind != .cup) return error.Bail;
    const xs = self.ctx.args(n.op.args);
    if (xs.len != 2) return error.Bail;
    const base_pl = (try self.resolve_place(rhs.with(xs[0]))) orelse return error.Bail;
    if (base_pl.dom != pl.dom or base_pl.off != pl.off) return error.Bail;
    if (!patch) try self.emit(.{ .unchanged = self.dom_mask(pl.off, @intCast(elems.len)) });
    const add_t = try self.ctx.expand(rhs.with(xs[1]));
    const an = self.ctx.expr(add_t);
    if (an != .op or an.op.kind != .set_enum) return error.Bail;
    const items = self.ctx.args(an.op.args);
    for (items) |item_node| {
        const it_t = try self.ctx.expand(add_t.with(item_node));
        if (try self.ctx.eval_const(it_t)) |cv| {
            const idx = (try self.ctx.find_val(elems, cv)) orelse return error.Bail;
            try self.emit(.{ .patch_bit_set = pl.off + @as(u16, @intCast(idx)) });
        } else {
            const in_expr = self.ctx.expr(it_t);
            if (in_expr != .record) return error.Bail;
            try self.compile_dyn_record_wide(it_t, in_expr.record, elems, pl.off);
        }
    }
    assert(items.len > 0);
}
