//! Kind coercion and equality lowering for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(ExprTask);
const core_ir = @import("core_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const CompProj = ctx_mod.CompProj;
const PointEqCollect = ctx_mod.PointEqCollect;
const max_lut_prod = ctx_mod.max_lut_prod;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const branch_eval_hint = layout_mod.branch_eval_hint;
const non_i32_sentinel = layout_mod.non_i32_sentinel;
const val_kind_card = layout_mod.val_kind_card;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const Place = lower_types.Place;
const PointEqPair = lower_types.PointEqPair;
const PointEqState = lower_types.PointEqState;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const value = @import("value.zig");
const Id = value.ValueId;

pub fn emit_bail_if_sentinel(self: *ExtCompiler) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    try self.emit(.dup);
    try self.emit(.{ .push = non_i32_sentinel });
    try self.emit(.eq);
    try self.emit_bail_if();
    assert(self.ops.items.len > self.tape_start);
}

pub fn emit_coerce_lut(
    self: *ExtCompiler,
    from: ValKind,
    comptime is_bool: bool,
    r: ir.IntRange,
) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    const want_tag: std.meta.Tag(ValKind) = if (is_bool) .boolean else .int;
    if (from == want_tag) return;
    if (from != .enum_vals) return error.Bail;
    const p = self.ctx.pool;
    const start: u32 = @intCast(self.tables.values.items.len);
    var any_ok = false;
    var any_bad = false;
    for (from.enum_vals) |ev| {
        const code: ?u64 = if (is_bool)
            (if (p.tag(ev) == .bool_v) @intFromBool(p.get(ev).i != 0) else null)
        else if (p.tag(ev) == .int_v) blk: {
            const iv = std.math.cast(i32, p.int_of(ev)) orelse break :blk null;
            break :blk if (iv >= r.lo and iv <= r.hi) ir.int_value(iv) else null;
        } else null;
        if (code) |c| {
            any_ok = true;
            try self.tables.values.append(self.ctx.gpa, c);
        } else {
            any_bad = true;
            try self.tables.values.append(self.ctx.gpa, non_i32_sentinel);
        }
    }
    if (!any_ok) {
        self.tables.values.shrinkRetainingCapacity(start);
        return error.Bail;
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(from.enum_vals.len) } });
    if (any_bad) try self.emit_bail_if_sentinel();
    assert(self.ops.items.len > self.tape_start);
}

pub fn emit_unbounded_int_to_enum(self: *ExtCompiler, ws: []const Id) Err!void {
    assert(ws.len > 0);
    assert(ws.len <= max_items);
    const p = self.ctx.pool;
    var min_iv: i32 = std.math.maxInt(i32);
    var max_iv: i32 = std.math.minInt(i32);
    var any_int = false;
    for (ws) |ev| {
        if (p.tag(ev) == .int_v) {
            const iv = std.math.cast(i32, p.int_of(ev)) orelse return error.Bail;
            min_iv = @min(min_iv, iv);
            max_iv = @max(max_iv, iv);
            any_int = true;
        } else if (p.tag(ev) != .model_v or p.get(ev).b != 0) {
            return error.Bail;
        }
    }
    if (!any_int) return error.Bail;
    const span: i64 = @as(i64, max_iv) - @as(i64, min_iv) + 1;
    if (span <= 0 or span > max_lut_prod) return error.Bail;
    try self.emit(.dup);
    try self.emit(.{ .int_in_range = .{ .lo = min_iv, .hi = max_iv } });
    try self.emit_bail_unless();
    if (min_iv != 0) {
        try self.emit(.{ .push = ir.int_value(min_iv) });
        try self.emit(.int_sub);
    }
    const start: u32 = @intCast(self.tables.values.items.len);
    for (0..@as(usize, @intCast(span))) |k| {
        const v = try self.ctx.mk_int(@as(i64, min_iv) + @as(i64, @intCast(k)));
        const code: u64 = if (try self.ctx.find_val(ws, v)) |idx| idx else 0xFFFF;
        try self.tables.values.append(self.ctx.gpa, code);
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(span) } });
    assert(self.ops.items.len > self.tape_start);
}

pub fn emit_coerce_to_enum(self: *ExtCompiler, from: ValKind, ws: []const Id) Err!void {
    assert(ws.len > 0);
    assert(ws.len <= max_items);
    assert(self.tape_start <= self.ops.items.len);
    if (from == .enum_vals and try self.enum_vals_equal(from.enum_vals, ws)) return;
    if (from == .narrow_set) return error.Bail;
    const card = val_kind_card(from) orelse {
        if (from == .int) return self.emit_unbounded_int_to_enum(ws);
        return error.Bail;
    };
    if (from == .int and from.int.lo != 0) {
        try self.emit(.{ .push = ir.int_value(from.int.lo) });
        try self.emit(.int_sub);
    }
    const p = self.ctx.pool;
    const start: u32 = @intCast(self.tables.values.items.len);
    for (0..card) |i| {
        const v: Id = switch (from) {
            .boolean => p.mk_bool(i != 0),
            .int => |r| try self.ctx.mk_int(@as(i64, r.lo) + @as(i64, @intCast(i))),
            .enum_vals => |xs| xs[i],
            .narrow_set => unreachable,
        };
        const code: u64 = if (try self.ctx.find_val(ws, v)) |idx| idx else 0xFFFF;
        try self.tables.values.append(self.ctx.gpa, code);
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(card) } });
}

pub fn emit_coerce_kind(self: *ExtCompiler, from: ValKind, want: ValKind) Err!void {
    assert(@sizeOf(ValKind) <= 32);
    assert(self.tape_start <= self.ops.items.len);
    switch (want) {
        .boolean => try self.emit_coerce_lut(from, true, any_int_kind.int),
        .int => |r| try self.emit_coerce_lut(from, false, r),
        .narrow_set => |ws| {
            if (from != .narrow_set) return error.Bail;
            if (!try self.enum_vals_equal(from.narrow_set, ws)) return error.Bail;
        },
        .enum_vals => |ws| try self.emit_coerce_to_enum(from, ws),
    }
}

pub fn can_coerce_lossless(self: *ExtCompiler, from: ValKind, want: ValKind) Err!bool {
    assert(@sizeOf(ValKind) <= 32);
    assert(self.tape_start <= self.ops.items.len);
    const p = self.ctx.pool;
    switch (want) {
        .boolean => {
            if (from == .boolean) return true;
            if (from != .enum_vals) return false;
            for (from.enum_vals) |ev| if (p.tag(ev) != .bool_v) return false;
            return true;
        },
        .int => |r| {
            if (from == .int) return true;
            if (from != .enum_vals) return false;
            for (from.enum_vals) |ev| {
                if (p.tag(ev) != .int_v) return false;
                const iv = std.math.cast(i32, p.int_of(ev)) orelse return false;
                if (iv < r.lo or iv > r.hi) return false;
            }
            return true;
        },
        .narrow_set => |ws| {
            if (from != .narrow_set) return false;
            return self.enum_vals_equal(from.narrow_set, ws) catch |err| switch (err) {
                error.Bail => false,
                error.OutOfMemory => error.OutOfMemory,
            };
        },
        .enum_vals => |ws| {
            if (from == .enum_vals) return self.all_members(from.enum_vals, ws);
            const card = val_kind_card(from) orelse return false;
            for (0..card) |i| {
                const v: Id = switch (from) {
                    .boolean => p.mk_bool(i != 0),
                    .int => |r| try self.ctx.mk_int(@as(i64, r.lo) + @as(i64, @intCast(i))),
                    else => return false,
                };
                const hit = self.ctx.find_val(ws, v) catch |err| switch (err) {
                    error.Bail => return false,
                    error.OutOfMemory => return error.OutOfMemory,
                };
                if (hit == null) return false;
            }
            return true;
        },
    }
}

pub fn emit_coerce_lossless(self: *ExtCompiler, from: ValKind, want: ValKind) Err!void {
    assert(@sizeOf(ValKind) <= 32);
    assert(self.tape_start <= self.ops.items.len);
    if (!try self.can_coerce_lossless(from, want)) return error.Bail;
    try self.emit_coerce_kind(from, want);
}

pub fn step_eq_after_lhs(
    self: *ExtCompiler,
    work: *ExprWork,
    rhs: Term,
    neg: bool,
    last_kind: *ValKind,
) Err!void {
    assert(rhs.node < self.ctx.node_count());
    assert(self.tape_start <= self.ops.items.len);
    const lhs_kind = last_kind.*;
    if (try self.ctx.eval_const(rhs)) |cv| {
        try self.emit_eq_const(lhs_kind, cv, neg, last_kind);
        return;
    }
    try work.append(self.ctx.gpa, .{ .eq_finish = .{ .lhs_kind = lhs_kind, .neg = neg } });
    try self.push_eval(work, rhs, branch_eval_hint(lhs_kind));
}

pub fn emit_eq_const(
    self: *ExtCompiler,
    lhs_kind: ValKind,
    cv: Id,
    neg: bool,
    last_kind: *ValKind,
) Err!void {
    assert(cv != none);
    assert(self.tape_start <= self.ops.items.len);
    const p = self.ctx.pool;
    const ctag = p.tag(cv);
    const is_untyped_mv = ctag == .model_v and p.get(cv).b == 0;
    switch (lhs_kind) {
        .boolean => if (ctag == .bool_v) {
            try self.emit(.{ .push = @intFromBool(p.get(cv).i != 0) });
            try self.emit(.eq);
            if (neg) try self.emit(.bool_not);
        } else if (is_untyped_mv) {
            try self.emit(.drop);
            try self.emit(.{ .push = @intFromBool(neg) });
        } else return error.Bail,
        .int => if (ctag == .int_v) {
            if (std.math.cast(i32, p.int_of(cv))) |iv| {
                try self.emit(.{ .push = ir.int_value(iv) });
                try self.emit(.eq);
                if (neg) try self.emit(.bool_not);
            } else {
                try self.emit(.drop);
                try self.emit(.{ .push = @intFromBool(neg) });
            }
        } else if (is_untyped_mv) {
            try self.emit(.drop);
            try self.emit(.{ .push = @intFromBool(neg) });
        } else return error.Bail,
        .enum_vals => |xs| if (try self.ctx.find_val(xs, cv)) |idx| {
            try self.emit(.{ .push = idx });
            try self.emit(.eq);
            if (neg) try self.emit(.bool_not);
        } else {
            try self.emit(.drop);
            try self.emit(.{ .push = @intFromBool(neg) });
        },
        .narrow_set => |xs| try self.emit_eq_const_narrow(xs, cv, is_untyped_mv, neg),
    }
    last_kind.* = .boolean;
}

pub fn emit_eq_const_narrow(
    self: *ExtCompiler,
    xs: []const Id,
    cv: Id,
    is_untyped_mv: bool,
    neg: bool,
) Err!void {
    assert(xs.len <= 64);
    assert(cv != none);
    if (is_untyped_mv) {
        try self.emit(.drop);
        try self.emit(.{ .push = @intFromBool(neg) });
        return;
    }
    if (!value.ValuePool.is_set_tag(self.ctx.pool.tag(cv))) return error.Bail;
    const elems = try self.ctx.enumerate_set(cv, max_items);
    var mask: u64 = 0;
    var all_in = true;
    for (elems) |el| {
        if (try self.ctx.find_val(xs, el)) |idx| {
            mask |= @as(u64, 1) << @intCast(idx);
        } else {
            all_in = false;
        }
    }
    if (all_in) {
        try self.emit(.{ .push = mask });
        try self.emit(.eq);
        if (neg) try self.emit(.bool_not);
    } else {
        try self.emit(.drop);
        try self.emit(.{ .push = @intFromBool(neg) });
    }
}

pub fn emit_enum_to_scalar_eq_lut(
    self: *ExtCompiler,
    xs: []const Id,
    comptime is_bool: bool,
) Err!void {
    assert(xs.len > 0);
    assert(xs.len <= max_items);
    const p = self.ctx.pool;
    const start: u32 = @intCast(self.tables.values.items.len);
    for (xs) |ev| {
        const code: u64 = if (p.tag(ev) == .model_v and p.get(ev).b == 0)
            non_i32_sentinel
        else if (is_bool and p.tag(ev) == .bool_v)
            @intFromBool(p.get(ev).i != 0)
        else if (!is_bool and p.tag(ev) == .int_v)
            if (std.math.cast(i32, p.int_of(ev))) |iv| ir.int_value(iv) else non_i32_sentinel
        else {
            self.tables.values.shrinkRetainingCapacity(start);
            return error.Bail;
        };
        try self.tables.values.append(self.ctx.gpa, code);
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(xs.len) } });
    assert(self.ops.items.len > self.tape_start);
}

pub fn emit_eq_enum_enum(self: *ExtCompiler, lhs_xs: []const Id, rhs_xs: []const Id) Err!void {
    assert(lhs_xs.len > 0);
    assert(rhs_xs.len > 0);
    assert(self.tape_start <= self.ops.items.len);
    if (try self.enum_vals_equal(lhs_xs, rhs_xs)) return;
    const start: u32 = @intCast(self.tables.values.items.len);
    for (rhs_xs) |rv| {
        const code: u64 = if (try self.ctx.find_val(lhs_xs, rv)) |idx|
            idx
        else
            non_i32_sentinel;
        try self.tables.values.append(self.ctx.gpa, code);
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(rhs_xs.len) } });
}

pub fn emit_eq_kinds(
    self: *ExtCompiler,
    lhs_kind: ValKind,
    rhs_kind: ValKind,
    neg: bool,
    last_kind: *ValKind,
) Err!void {
    assert(@sizeOf(ValKind) <= 32);
    assert(self.tape_start <= self.ops.items.len);
    switch (lhs_kind) {
        .boolean => switch (rhs_kind) {
            .boolean => {},
            .enum_vals => |rs| try self.emit_enum_to_scalar_eq_lut(rs, true),
            else => return error.Bail,
        },
        .int => switch (rhs_kind) {
            .int => {},
            .enum_vals => |rs| try self.emit_enum_to_scalar_eq_lut(rs, false),
            else => return error.Bail,
        },
        .narrow_set => |ls| {
            if (rhs_kind != .narrow_set) return error.Bail;
            if (!try self.enum_vals_equal(ls, rhs_kind.narrow_set)) return error.Bail;
        },
        .enum_vals => |ls| switch (rhs_kind) {
            .enum_vals => |rs| try self.emit_eq_enum_enum(ls, rs),
            .int, .boolean => {
                if (self.next_local >= 15) return error.Bail;
                const tmp = self.next_local;
                try self.emit(.{ .store_local = tmp });
                if (rhs_kind == .int) {
                    try self.emit_enum_to_scalar_eq_lut(ls, false);
                } else {
                    try self.emit_enum_to_scalar_eq_lut(ls, true);
                }
                try self.emit(.{ .load_local = tmp });
            },
            else => return error.Bail,
        },
    }
    try self.emit(.eq);
    if (neg) try self.emit(.bool_not);
    last_kind.* = .boolean;
}

pub fn emit_word_chunks_cmp(
    self: *ExtCompiler,
    l_off: u16,
    l_src: ir.StateSource,
    r_off: u16,
    r_src: ir.StateSource,
    total_bits: u16,
    cmp_op: gpu_ir.GpuOp,
    neg: bool,
) Err!void {
    assert(@as(u32, l_off) + total_bits <= self.total_bits);
    assert(@as(u32, r_off) + total_bits <= self.total_bits);
    if (total_bits == 0 and
        (l_src != .current or r_src != .current or self.prime_depth > 0))
    {
        return error.Bail;
    }
    if (total_bits == 0 or (l_off == r_off and l_src == r_src)) {
        try self.emit(.{ .push = @intFromBool(!neg) });
        return;
    }
    var exits: [16]u32 = undefined;
    var n_exits: usize = 0;
    var done: u16 = 0;
    while (done < total_bits) {
        const w: u8 = @intCast(@min(@as(u16, 64), total_bits - done));
        const lf: ir.Field = .{ .offset = l_off + done, .width = w, .max_code = ir.mask64(w) };
        const rf: ir.Field = .{ .offset = r_off + done, .width = w, .max_code = ir.mask64(w) };
        try self.emit(.{ .read_field = .{ .field = lf, .source = l_src } });
        try self.emit(.{ .read_field = .{ .field = rf, .source = r_src } });
        try self.emit(cmp_op);
        if (done + w < total_bits) {
            exits[n_exits] = try self.emit_jump(.{ .jump_if_false = 0 });
            n_exits += 1;
        }
        done += w;
    }
    if (n_exits > 0) {
        const end_j = try self.emit_jump(.{ .jump = 0 });
        self.patch_all(exits[0..n_exits]);
        try self.emit(.{ .push = 0 });
        self.patch_jump(end_j);
    }
    if (neg) try self.emit(.bool_not);
}

pub fn emit_word_chunks_eq(
    self: *ExtCompiler,
    l_off: u16,
    l_src: ir.StateSource,
    r_off: u16,
    r_src: ir.StateSource,
    total_bits: u16,
    neg: bool,
) Err!void {
    assert(@as(u32, l_off) + total_bits <= self.total_bits);
    assert(@as(u32, r_off) + total_bits <= self.total_bits);
    return emit_word_chunks_cmp(self, l_off, l_src, r_off, r_src, total_bits, .eq, neg);
}

fn try_compile_tuple_eq(
    self: *ExtCompiler,
    work: *ExprWork,
    lhs_t: Term,
    rhs_t: Term,
    lhs_p: bool,
    rhs_p: bool,
    neg: bool,
    last_kind: *ValKind,
) Err!bool {
    const ln = self.ctx.expr(lhs_t);
    const rn = self.ctx.expr(rhs_t);
    if (ln != .op or ln.op.kind != .tuple or rn != .op or rn.op.kind != .tuple or
        ln.op.args.len != rn.op.args.len or ln.op.args.len == 0)
    {
        return false;
    }
    var pairs: std.ArrayList(PointEqPair) = .empty;
    for (ln.op.args, rn.op.args) |la, ra| {
        const le = try self.ctx.expand(lhs_t.with(la));
        const re = try self.ctx.expand(rhs_t.with(ra));
        const lpl = try self.resolve_place_at(le, lhs_p);
        const rpl = try self.resolve_place_at(re, rhs_p);
        if (lpl != null and rpl != null and try self.dom_exact_equal(lpl.?.dom, rpl.?.dom)) {
            try pairs.append(self.ctx.gpa, .{
                .lhs = le,
                .lhs_prime = lhs_p,
                .lhs_pl = lpl,
                .rhs = re,
                .rhs_prime = rhs_p,
                .rhs_pl = rpl,
            });
            continue;
        }
        const sub = try self.collect_point_eq_pairs(le, lhs_p, re, rhs_p, &pairs);
        if (sub == .mismatch) {
            try self.emit(.{ .push = @intFromBool(neg) });
            last_kind.* = .boolean;
            return true;
        }
        if (sub == .not_composite) {
            try pairs.append(self.ctx.gpa, .{
                .lhs = le,
                .lhs_prime = lhs_p,
                .rhs = re,
                .rhs_prime = rhs_p,
            });
        }
    }
    const st = try self.ctx.gpa.create(PointEqState);
    st.* = .{ .pairs = pairs.items, .neg = neg };
    try work.append(self.ctx.gpa, .{ .point_eq = st });
    last_kind.* = .boolean;
    return true;
}

pub fn try_compile_composite_eq(
    self: *ExtCompiler,
    work: *ExprWork,
    lhs_t: Term,
    rhs_t: Term,
    lhs_p: bool,
    rhs_p: bool,
    neg: bool,
    last_kind: *ValKind,
) Err!bool {
    assert(lhs_t.node < self.ctx.node_count());
    assert(rhs_t.node < self.ctx.node_count());
    const lpl = try self.resolve_place_at(lhs_t, lhs_p);
    const rpl = try self.resolve_place_at(rhs_t, rhs_p);
    if (lpl != null and rpl != null) {
        const ld = self.pool.nodes.items[lpl.?.dom];
        const is_comp = ld.kind == .function or ld.kind == .record or
            ld.kind == .sequence or (ld.kind == .subset and ld.kind.subset.len > 64);
        if (is_comp and try self.dom_exact_equal(lpl.?.dom, rpl.?.dom)) {
            try self.emit_word_chunks_eq(
                lpl.?.off,
                lpl.?.source,
                rpl.?.off,
                rpl.?.source,
                ld.bits,
                neg,
            );
            last_kind.* = .boolean;
            return true;
        }
    }
    if (try try_compile_tuple_eq(self, work, lhs_t, rhs_t, lhs_p, rhs_p, neg, last_kind)) {
        return true;
    }
    var pairs: std.ArrayList(PointEqPair) = .empty;
    const ok = try self.collect_point_eq_pairs(lhs_t, lhs_p, rhs_t, rhs_p, &pairs);
    if (ok == .not_composite) return false;
    if (ok == .mismatch) {
        try self.emit(.{ .push = @intFromBool(neg) });
        last_kind.* = .boolean;
        return true;
    }
    const st = try self.ctx.gpa.create(PointEqState);
    st.* = .{ .pairs = pairs.items, .neg = neg };
    try work.append(self.ctx.gpa, .{ .point_eq = st });
    last_kind.* = .boolean;
    return true;
}

pub fn collect_point_eq_pairs(
    self: *ExtCompiler,
    lhs_root: Term,
    lhs_p: bool,
    rhs_root: Term,
    rhs_p: bool,
    out: *std.ArrayList(PointEqPair),
) Err!PointEqCollect {
    assert(lhs_root.node < self.ctx.node_count());
    assert(rhs_root.node < self.ctx.node_count());
    const lkeys = try self.resolve_static_domain(lhs_root, false);
    const rkeys = try self.resolve_static_domain(rhs_root, false);
    if (lkeys == null or rkeys == null) return .not_composite;
    const lk = lkeys.?;
    const rk = rkeys.?;
    const l_is_rec = try self.is_record_term(lhs_root, lhs_p);
    const r_is_rec = try self.is_record_term(rhs_root, rhs_p);
    if (l_is_rec != r_is_rec) return error.Bail;
    var mismatch = lk.len != rk.len;
    if (!mismatch) {
        for (lk) |k| if ((try self.ctx.find_val(rk, k)) == null) {
            mismatch = true;
            break;
        };
    }
    if (mismatch) {
        if (!lhs_p and !rhs_p and
            (try self.resolve_static_domain(lhs_root, true)) != null and
            (try self.resolve_static_domain(rhs_root, true)) != null)
        {
            return .mismatch;
        }
        return error.Bail;
    }
    for (lk) |k| {
        const lp = (try self.project_comp_at(lhs_root, lhs_p, k, l_is_rec)) orelse
            return error.Bail;
        const rp = (try self.project_comp_at(rhs_root, rhs_p, k, r_is_rec)) orelse
            return error.Bail;
        try out.append(self.ctx.gpa, .{
            .lhs = lp.term,
            .lhs_prime = lp.primed,
            .lhs_pl = lp.place,
            .lhs_at = lp.at_pl,
            .rhs = rp.term,
            .rhs_prime = rp.primed,
            .rhs_pl = rp.place,
            .rhs_at = rp.at_pl,
        });
    }
    return .ok;
}

pub fn is_record_term(self: *ExtCompiler, raw: Term, primed: bool) Err!bool {
    assert(raw.node < self.ctx.node_count());
    var cur = raw;
    for (0..16) |_| {
        cur = try self.ctx.expand(cur);
        if (try self.resolve_place_at(cur, primed)) |pl| {
            return self.pool.nodes.items[pl.dom].kind == .record;
        }
        const n = self.ctx.expr(cur);
        if (n == .except_one) {
            cur = cur.with(n.except_one.base);
            continue;
        }
        assert(cur.env < self.ctx.cell_count());
        return n == .record;
    }
    return false;
}

pub fn project_comp_at(
    self: *ExtCompiler,
    raw: Term,
    primed: bool,
    key: Id,
    is_rec: bool,
) Err!?CompProj {
    assert(raw.node < self.ctx.node_count());
    assert(key != none);
    var cur = raw;
    for (0..16) |_| {
        cur = try self.ctx.expand(cur);
        if (try self.resolve_place_at(cur, primed)) |pl| {
            const sub = (try self.sub_place_for_key(pl, key, is_rec)) orelse return null;
            return .{ .term = cur, .primed = primed, .place = sub };
        }
        const n = self.ctx.expr(cur);
        if (n == .fcn_def and !is_rec and n.fcn_def.rec_sym == none) {
            const fd = n.fcn_def;
            const b: lower_types.CoreBound = .{ .sym = fd.sym, .set_node = fd.set_expr };
            const bt = try self.ctx.bind_bound(cur, b, key);
            return .{ .term = bt.with(fd.body), .primed = primed };
        }
        if (n == .record and is_rec) {
            if (self.ctx.pool.tag(key) != .str_v) return null;
            const kstr = self.ctx.pool.str_of(key);
            for (n.record) |fn_n| {
                if (fn_n.name == kstr) {
                    return .{ .term = cur.with(fn_n.expr), .primed = primed };
                }
            }
            return null;
        }
        if (n == .except_one) {
            if (try self.match_except_key(cur, n.except_one, primed, key, is_rec)) |hit| {
                return hit;
            }
            cur = cur.with(n.except_one.base);
            continue;
        }
        return null;
    }
    return null;
}

pub fn match_except_key(
    self: *ExtCompiler,
    cur: Term,
    ex: core_ir.ExceptStep,
    primed: bool,
    key: Id,
    is_rec: bool,
) Err!?CompProj {
    assert(cur.node < self.ctx.node_count());
    assert(key != none);
    const hit = if (is_rec)
        ex.is_field and self.ctx.pool.tag(key) == .str_v and
            ex.key_or_field == self.ctx.pool.str_of(key)
    else blk: {
        if (ex.is_field) break :blk false;
        const kv = (try self.ctx.eval_const(cur.with(ex.key_or_field))) orelse
            return error.Bail;
        break :blk try self.ctx.same(kv, key);
    };
    if (hit) {
        const base_pl = try self.resolve_place_at(cur.with(ex.base), primed);
        const at_pl: ?Place = if (base_pl) |bp|
            try self.sub_place_for_key(bp, key, is_rec)
        else
            null;
        return .{ .term = cur.with(ex.val_expr), .primed = primed, .at_pl = at_pl };
    }
    return null;
}

pub fn sub_place_for_key(self: *const ExtCompiler, base: Place, key: Id, is_rec: bool) Err!?Place {
    assert(base.dom < self.pool.nodes.items.len);
    assert(key != none);
    const node = self.pool.nodes.items[base.dom];
    if (!is_rec and node.kind == .function) {
        const f = node.kind.function;
        const found = self.ctx.find_val(f.keys, key) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return null,
        };
        const ki = found orelse return null;
        return .{
            .dom = f.elem,
            .off = base.off + @as(u16, @intCast(ki)) * f.elem_bits,
            .source = base.source,
        };
    }
    if (is_rec and node.kind == .record and self.ctx.pool.tag(key) == .str_v) {
        const kstr = self.ctx.pool.str_of(key);
        for (node.kind.record) |rf| {
            if (rf.name == kstr) {
                return .{ .dom = rf.dom, .off = base.off + rf.rel_off, .source = base.source };
            }
        }
    }
    return null;
}
