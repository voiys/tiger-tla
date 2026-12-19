//! Dynamic record/function/tuple application lowering for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(ExprTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const infer_slice_val_kind = layout_mod.infer_slice_val_kind;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const lower_types = @import("gpu_lower_types.zig");
const DomKind = lower_types.DomKind;
const DynDefState = lower_types.DynDefState;
const DynRecState = lower_types.DynRecState;
const DynTupleState = lower_types.DynTupleState;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const Place = lower_types.Place;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const value = @import("value.zig");
const Id = value.ValueId;

pub fn make_dyn_rec_state(
    self: *ExtCompiler,
    t: Term,
    fields_r: ast.RangeSlice,
    target_elems: []const Id,
    target_base_off: u16,
    is_wide_bitset: bool,
    patch_bit_after: bool,
) Err!*DynRecState {
    const fns = self.ctx.field_nodes(fields_r);
    assert(fns.len > 0);
    assert(target_elems.len > 0);
    const dr = try self.ctx.gpa.create(DynRecState);
    dr.* = .{
        .term = t,
        .field_nodes = fns,
        .target_elems = target_elems,
        .target_base_off = target_base_off,
        .is_wide_bitset = is_wide_bitset,
        .patch_bit_after = patch_bit_after,
        .field_names = try self.ctx.gpa.alloc(ast.StrId, fns.len),
        .const_vals = try self.ctx.gpa.alloc(?Id, fns.len),
    };
    return dr;
}

pub fn compile_dyn_record(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    fields_r: ast.RangeSlice,
    hint: ?ValKind,
) Err!void {
    if (hint == null or hint.? != .enum_vals) return error.Bail;
    const dr = try self.make_dyn_rec_state(t, fields_r, hint.?.enum_vals, 0, false, false);
    assert(dr.field_nodes.len > 0);
    try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
    assert(work.items.len > 0);
}

pub fn compile_dyn_record_wide(
    self: *ExtCompiler,
    t: Term,
    fields_r: ast.RangeSlice,
    target_elems: []const Id,
    target_base_off: u16,
) Err!void {
    const dr = try self.make_dyn_rec_state(
        t,
        fields_r,
        target_elems,
        target_base_off,
        true,
        true,
    );
    assert(dr.patch_bit_after);
    var work: ExprWork = .empty;
    defer work.deinit(self.ctx.gpa);
    try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
    var lk: ValKind = .{ .int = .{ .lo = 0, .hi = 511 } };
    try self.drive_expr_work(&work, &lk);
    assert(work.items.len == 0);
}

pub fn compile_dyn_fcn_apply(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    fa: @FieldType(ast.Expr, "fcn_apply"),
    hint: ?ValKind,
) Err!void {
    const fargs = self.ctx.args(fa.args);
    if (fargs.len == 0) return error.Bail;
    const pl = (try self.resolve_place(t.with(fa.fcn))) orelse {
        if (fargs.len != 1) return error.Bail;
        if (try self.try_compile_dyn_fcn_def(work, t, fa.fcn, fargs[0], hint)) return;
        return self.compile_enum_index_lut(work, t, fa.fcn, fargs[0]);
    };
    const dnode = self.pool.nodes.items[pl.dom];
    if (fargs.len > 1) {
        if (dnode.kind != .function) return error.Bail;
        return self.compile_dyn_tuple_fcn(work, t, pl, dnode.kind.function, fargs);
    }
    var prog = try self.new_prog();
    if (dnode.kind == .sequence) {
        const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
        try prog.sub(t.with(fargs[0]), any_int_kind, any_int_kind);
        try prog.op(.{ .seq_index = .{ .layout = lid, .source = pl.source } });
        try prog.add(.{ .set_kind = try self.val_kind_of_dom(dnode.kind.sequence.elem) });
        assert(lid < self.tables.sequences.items.len);
        return self.push_prog(work, &prog);
    }
    if (dnode.kind != .function) return error.Bail;
    const entry = self.tables.find_fcn_entry(pl.off) orelse return error.Bail;
    try prog.sub(t.with(fargs[0]), entry.key_kind, entry.key_kind);
    try prog.op(.{ .fcn_index = .{ .layout = entry.layout_id, .source = pl.source } });
    try prog.add(.{ .set_kind = try self.val_kind_of_dom(dnode.kind.function.elem) });
    assert(entry.layout_id < self.tables.functions.items.len);
    try self.push_prog(work, &prog);
}

/// Lowers `([x \in CONST_SET |-> body])[arg]` by dispatching over the finite constant domain.
pub fn try_compile_dyn_fcn_def(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    fcn_node: ast.NodeId,
    arg_node: ast.NodeId,
    hint: ?ValKind,
) Err!bool {
    assert(fcn_node < self.ctx.store.nodes.items.len);
    assert(arg_node < self.ctx.store.nodes.items.len);
    const ft = try self.ctx.expand(t.with(fcn_node));
    const fn_e = self.ctx.expr(ft);
    if (fn_e != .fcn_def) return false;
    const bs = self.ctx.bounds(fn_e.fcn_def.bounds);
    if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return false;
    const dom_v = (try self.ctx.eval_const(ft.with(bs[0].set_node))) orelse return false;
    const keys = (try self.enumerate_or_bail(dom_v, 16)) orelse return false;
    if (keys.len == 0) return false;
    var prog = try self.new_prog();
    if (try self.ctx.eval_const(t.with(arg_node))) |cv| {
        if ((try self.ctx.find_val(keys, cv)) == null) {
            try prog.op(.bail);
            try prog.add(.{ .set_kind = hint orelse .boolean });
        } else {
            const bt = try self.ctx.bind_bound(ft, bs[0], cv);
            try prog.sub(bt.with(fn_e.fcn_def.body), hint, hint);
        }
        try self.push_prog(work, &prog);
        return true;
    }
    if (self.next_local >= 15) return false;
    const dd = try self.ctx.gpa.create(DynDefState);
    dd.* = .{
        .ft = ft,
        .b0 = bs[0],
        .body = fn_e.fcn_def.body,
        .keys = keys,
        .slot = self.next_local,
        .res_k = hint,
    };
    try prog.sub(t.with(arg_node), null, null);
    try prog.add(.{ .dyn_def_arg = dd });
    try self.push_prog(work, &prog);
    self.next_local += 1;
    return true;
}

pub fn step_dyn_def_arg(
    self: *ExtCompiler,
    work: *ExprWork,
    dd: *DynDefState,
    last_kind: *const ValKind,
) Err!void {
    assert(dd.idx == 0);
    assert(dd.slot < 15);
    dd.arg_k = last_kind.*;
    try self.emit(.{ .store_local = dd.slot });
    try work.append(self.ctx.gpa, .{ .dyn_def_item = dd });
}

/// Next key of `try_compile_dyn_fcn_def`: a key test plus its body as a sub-expression, or
/// the closing `bail` once every key that encodes under the argument's kind is done.
pub fn step_dyn_def_item(
    self: *ExtCompiler,
    work: *ExprWork,
    dd: *DynDefState,
    last_kind: *ValKind,
) Err!void {
    assert(dd.idx <= dd.keys.len);
    assert(dd.keys.len <= 16);
    while (dd.idx < dd.keys.len) {
        const kv = dd.keys[dd.idx];
        dd.idx += 1;
        const enc = self.encode_const_for_kind(kv, dd.arg_k) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => continue,
        };
        try self.emit(.{ .load_local = dd.slot });
        try self.emit(.{ .push = enc });
        try self.emit(.eq);
        dd.skip = try self.emit_jump(.{ .jump_if_false = 0 });
        const bt = try self.ctx.bind_bound(dd.ft, dd.b0, kv);
        try work.append(self.ctx.gpa, .{ .dyn_def_body = dd });
        return self.push_sub_expr(work, bt.with(dd.body), dd.res_k);
    }
    try self.emit(.bail);
    self.patch_all(dd.done.items);
    self.next_local = dd.slot;
    last_kind.* = dd.res_k orelse return error.Bail;
}

pub fn step_dyn_def_body(
    self: *ExtCompiler,
    work: *ExprWork,
    dd: *DynDefState,
    last_kind: *const ValKind,
) Err!void {
    assert(dd.idx > 0);
    assert(dd.skip < self.pc());
    if (dd.res_k) |rk| try self.emit_coerce_kind(last_kind.*, rk) else dd.res_k = last_kind.*;
    try dd.done.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
    self.patch_jump(dd.skip);
    try work.append(self.ctx.gpa, .{ .dyn_def_item = dd });
}

pub fn match_tuple_key_const(p: *value.ValuePool, kv: Id, const_vals: []const ?Id) Err!bool {
    assert(const_vals.len >= 2);
    assert(const_vals.len <= 8);
    assert(kv != none);
    if (p.tag(kv) != .tuple or p.get(kv).n != const_vals.len) return false;
    for (const_vals, 0..) |cv_opt, j| {
        const cv = cv_opt orelse continue;
        const eq = p.value_eq(p.kid(kv, @intCast(j)), cv) catch |err|
            return map_eval_err(err);
        if (!eq) return false;
    }
    return true;
}

/// Lowers `f[a_0, ..., a_{k-1}]` on a function place whose keys are `k`-tuples with 1 or more
/// dynamic arguments (e.g. `NetworkPath[Leader, dst]` or `NetworkPath[Leader, lease.node]`).
pub fn compile_dyn_tuple_fcn(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    pl: Place,
    fdom: @FieldType(DomKind, "function"),
    fargs: []const ast.NodeId,
) Err!void {
    assert(fargs.len >= 2);
    assert(fargs.len <= 8);
    assert(pl.dom < self.pool.nodes.items.len);
    const dt = try self.ctx.gpa.create(DynTupleState);
    dt.* = .{ .t = t, .pl = pl, .fdom = fdom, .fargs = fargs, .save_loc = self.next_local };
    var prog = try self.new_prog();
    for (fargs, 0..) |an, idx| {
        if (try self.ctx.eval_const(t.with(an))) |cv| {
            dt.const_vals[idx] = cv;
            continue;
        }
        const slot: usize = @as(usize, dt.save_loc) + dt.n_dyn;
        if (dt.n_dyn >= dt.dyn_pos.len or slot >= 15) return error.Bail;
        dt.dyn_pos[dt.n_dyn] = idx;
        dt.dyn_slots[dt.n_dyn] = @intCast(slot);
        const bind_len = self.binds.items.len;
        try prog.add(.{ .let_pop = .{ .bind_len = bind_len, .next_loc = @intCast(slot + 1) } });
        try prog.sub(t.with(an), null, null);
        try prog.add(.{ .save_kind = &dt.dyn_kinds[dt.n_dyn] });
        try prog.op(.{ .store_local = @intCast(slot) });
        dt.n_dyn += 1;
    }
    if (dt.n_dyn == 0) return error.Bail;
    try prog.add(.{ .dyn_tuple_after = dt });
    try self.push_prog(work, &prog);
}

/// Resumes `compile_dyn_tuple_fcn` once every dynamic argument sits in its local slot.
pub fn step_dyn_tuple_after(
    self: *ExtCompiler,
    dt: *const DynTupleState,
    last_kind: *ValKind,
) Err!void {
    assert(dt.n_dyn > 0);
    assert(dt.n_dyn <= dt.dyn_pos.len);
    self.next_local = dt.save_loc;
    const fdom = dt.fdom;
    const elem_field0 = self.pool.scalar_field(fdom.elem, dt.pl.off, null) orelse
        return error.Bail;
    var done_jmps: [64]u32 = undefined;
    var n_done: usize = 0;
    const p = &self.ctx.env.pool;
    for (fdom.keys, 0..) |kv, ki| {
        if (!try match_tuple_key_const(p, kv, dt.const_vals[0..dt.fargs.len])) continue;
        var encs: [4]u64 = undefined;
        if (!try self.encode_dyn_tuple_key(dt, kv, &encs)) continue;
        if (n_done >= done_jmps.len) return error.Bail;
        var skips: [4]u32 = undefined;
        for (0..dt.n_dyn) |di| {
            try self.emit(.{ .load_local = dt.dyn_slots[di] });
            try self.emit(.{ .push = encs[di] });
            try self.emit(.eq);
            skips[di] = try self.emit_jump(.{ .jump_if_false = 0 });
        }
        var ef = elem_field0;
        ef.offset = dt.pl.off + @as(u16, @intCast(ki)) * fdom.elem_bits;
        try self.emit(.{ .read_field = .{ .field = ef, .source = dt.pl.source } });
        done_jmps[n_done] = try self.emit_jump(.{ .jump = 0 });
        n_done += 1;
        self.patch_all(skips[0..dt.n_dyn]);
    }
    try self.emit(.bail);
    self.patch_all(done_jmps[0..n_done]);
    last_kind.* = try self.val_kind_of_dom(fdom.elem);
}

/// Encodes the dynamic components of tuple key `kv`; false when one does not fit its kind.
pub fn encode_dyn_tuple_key(
    self: *ExtCompiler,
    dt: *const DynTupleState,
    kv: Id,
    encs: *[4]u64,
) Err!bool {
    assert(kv != none);
    assert(dt.n_dyn <= encs.len);
    const p = &self.ctx.env.pool;
    for (0..dt.n_dyn) |di| {
        const dk = p.kid(kv, @intCast(dt.dyn_pos[di]));
        encs[di] = self.encode_const_for_kind(dk, dt.dyn_kinds[di]) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return false,
        };
    }
    return true;
}

pub fn extract_const_index(p: *value.ValuePool, container: Id, key: Id) Err!Id {
    assert(container != none);
    assert(key != none);
    const e = p.get(container);
    switch (e.tag) {
        .tuple => {
            if (p.tag(key) != .int_v) return error.Bail;
            const iv = p.int_of(key);
            if (iv < 1 or iv > e.n) return error.Bail;
            return p.kid(container, @intCast(iv - 1));
        },
        .record => {
            if (p.tag(key) != .str_v) return error.Bail;
            const s = p.get(key).a;
            for (0..e.n) |k| {
                if (p.kid(container, @intCast(k)) == s) {
                    return p.kid(container, @intCast(e.n + k));
                }
            }
            return error.Bail;
        },
        .fcn => {
            for (0..e.n) |k| {
                const eq = p.value_eq(p.kid(container, @intCast(k)), key) catch |err|
                    return map_eval_err(err);
                if (eq) return p.kid(container, @intCast(e.n + k));
            }
            return error.Bail;
        },
        else => return error.Bail,
    }
}

/// Lowers `expr[const_key]` when `expr` evaluates to a finite enum of tuples/records/functions
/// (e.g. `Head(waiting)[1]` or `Head(waiting)[2]`) onto a single `lut_lookup` op.
pub fn compile_enum_index_lut(
    self: *ExtCompiler,
    work: *ExprWork,
    t: Term,
    fcn_node: ast.NodeId,
    arg_node: ast.NodeId,
) Err!void {
    assert(fcn_node < self.ctx.store.nodes.items.len);
    assert(arg_node < self.ctx.store.nodes.items.len);
    const key_v = (try self.ctx.eval_const(t.with(arg_node))) orelse return error.Bail;
    var prog = try self.new_prog();
    try prog.sub(t.with(fcn_node), null, null);
    try prog.add(.{ .enum_lut_after = key_v });
    try self.push_prog(work, &prog);
}

/// Resumes `compile_enum_index_lut` once the enum-valued container sits on the stack.
pub fn step_enum_lut_after(self: *ExtCompiler, key_v: Id, last_kind: *ValKind) Err!void {
    assert(key_v != none);
    assert(self.tape_start <= self.ops.items.len);
    const got = last_kind.*;
    if (got != .enum_vals or got.enum_vals.len == 0) return error.Bail;
    const elems = got.enum_vals;
    const outs = try self.ctx.gpa.alloc(Id, elems.len);
    for (elems, outs) |el, *dst| {
        dst.* = try extract_const_index(&self.ctx.env.pool, el, key_v);
    }
    const out_kind = try infer_slice_val_kind(self.ctx.gpa, &self.ctx.env.pool, outs);
    const start: u32 = @intCast(self.tables.values.items.len);
    for (outs) |ov| {
        const enc = try self.encode_const_for_kind(ov, out_kind);
        try self.tables.values.append(self.ctx.gpa, enc);
    }
    try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(elems.len) } });
    last_kind.* = out_kind;
}
