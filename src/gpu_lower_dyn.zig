//! Dynamic record/function/tuple application lowering for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const ExprWork = std.ArrayList(lower_types.ExprTask);
const ast = @import("ast.zig");
const none = ast.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const ExtCtx = ctx_mod.ExtCtx;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const layout_mod = @import("gpu_lower_layout.zig");
const any_int_kind = layout_mod.any_int_kind;
const infer_slice_val_kind = layout_mod.infer_slice_val_kind;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const value = @import("value.zig");
const Id = value.ValueId;

pub fn make_dyn_rec_state(
    self: *ExtCompiler,
    t: lower_types.Term,
    fields_r: ast.RangeSlice,
    target_elems: []const Id,
    target_base_off: u16,
    is_wide_bitset: bool,
    patch_bit_after: bool,
) lower_types.Err!*lower_types.DynRecState {
    const fns = self.ctx.field_nodes(fields_r);
    assert(fns.len > 0);
    assert(target_elems.len > 0);
    const dr = try self.ctx.gpa.create(lower_types.DynRecState);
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
    t: lower_types.Term,
    fields_r: ast.RangeSlice,
    hint: ?lower_types.ValKind,
) lower_types.Err!void {
    if (hint == null or hint.? != .enum_vals) return error.Bail;
    const dr = try self.make_dyn_rec_state(t, fields_r, hint.?.enum_vals, 0, false, false);
    assert(dr.field_nodes.len > 0);
    try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
    assert(work.items.len > 0);
}

pub fn compile_dyn_record_wide(
    self: *ExtCompiler,
    t: lower_types.Term,
    fields_r: ast.RangeSlice,
    target_elems: []const Id,
    target_base_off: u16,
) lower_types.Err!void {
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
    var lk: lower_types.ValKind = .{ .int = .{ .lo = 0, .hi = 511 } };
    try self.drive_expr_work(&work, &lk);
    assert(work.items.len == 0);
}

pub fn compile_dyn_fcn_apply(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    fa: @FieldType(ast.Expr, "fcn_apply"),
    hint: ?lower_types.ValKind,
) lower_types.Err!void {
    const fargs = self.ctx.args(fa.args);
    if (fargs.len == 0) return error.Bail;
    const pl = (try self.resolve_place(t.with(fa.fcn))) orelse {
        if (fargs.len != 1) return error.Bail;
        if (try try_compile_dyn_lit_proj(self, work, t, fa.fcn, fargs[0], hint)) return;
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
    t: lower_types.Term,
    fcn_node: ast.NodeId,
    arg_node: ast.NodeId,
    hint: ?lower_types.ValKind,
) lower_types.Err!bool {
    assert(fcn_node < self.ctx.store.nodes.items.len);
    assert(arg_node < self.ctx.store.nodes.items.len);
    const ft = try self.ctx.expand(t.with(fcn_node));
    const fn_e = self.ctx.expr(ft);
    if (fn_e != .fcn_def) return false;
    const bs = self.ctx.bounds(fn_e.fcn_def.bounds);
    if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1 or bs[0].set_node == none) {
        return false;
    }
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
    const dd = try self.ctx.gpa.create(lower_types.DynDefState);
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
    dd: *lower_types.DynDefState,
    last_kind: *const lower_types.ValKind,
) lower_types.Err!void {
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
    dd: *lower_types.DynDefState,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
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
    dd: *lower_types.DynDefState,
    last_kind: *const lower_types.ValKind,
) lower_types.Err!void {
    assert(dd.idx > 0);
    assert(dd.skip < self.pc());
    if (dd.res_k) |rk| try self.emit_coerce_kind(last_kind.*, rk) else dd.res_k = last_kind.*;
    try dd.done.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
    self.patch_jump(dd.skip);
    try work.append(self.ctx.gpa, .{ .dyn_def_item = dd });
}

pub fn match_tuple_key_const(
    p: *value.ValuePool,
    kv: Id,
    const_vals: []const ?Id,
) lower_types.Err!bool {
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
    t: lower_types.Term,
    pl: lower_types.Place,
    fdom: @FieldType(lower_types.DomKind, "function"),
    fargs: []const ast.NodeId,
) lower_types.Err!void {
    assert(fargs.len >= 2);
    assert(fargs.len <= 8);
    assert(pl.dom < self.pool.nodes.items.len);
    const dt = try self.ctx.gpa.create(lower_types.DynTupleState);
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
    dt: *const lower_types.DynTupleState,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
    assert(dt.n_dyn > 0);
    assert(dt.n_dyn <= dt.dyn_pos.len);
    self.next_local = dt.save_loc;
    const fdom = dt.fdom;
    const elem_field0 = self.pool.scalar_field(fdom.elem, dt.pl.off, null) orelse
        return error.Bail;
    if (elem_field0.width == 0 and (dt.pl.source != .current or self.prime_depth > 0)) {
        return error.Bail;
    }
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
    dt: *const lower_types.DynTupleState,
    kv: Id,
    encs: *[4]u64,
) lower_types.Err!bool {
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

pub fn extract_const_index(p: *value.ValuePool, container: Id, key: Id) lower_types.Err!Id {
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
    t: lower_types.Term,
    fcn_node: ast.NodeId,
    arg_node: ast.NodeId,
) lower_types.Err!void {
    assert(fcn_node < self.ctx.store.nodes.items.len);
    assert(arg_node < self.ctx.store.nodes.items.len);
    const key_v = (try self.ctx.eval_const(t.with(arg_node))) orelse return error.Bail;
    var prog = try self.new_prog();
    try prog.sub(t.with(fcn_node), null, null);
    try prog.add(.{ .enum_lut_after = key_v });
    try self.push_prog(work, &prog);
}

/// Resumes `compile_enum_index_lut` once the enum-valued container sits on the stack.
pub fn step_enum_lut_after(
    self: *ExtCompiler,
    key_v: Id,
    last_kind: *lower_types.ValKind,
) lower_types.Err!void {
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

/// Lowers `<<e_0, ..., e_{n-1}>>[k]` (int `k` in `1..n`) and `[f_0 |-> e_0, ...]["f_k"]`
/// without dropping errors in non-total siblings: evaluates each non-total sibling and drops
/// its value, then evaluates and keeps the selected element. Out-of-bounds or missing keys
/// return false so existing bail paths preserve TLC runtime errors.
fn try_compile_dyn_lit_proj(
    self: *ExtCompiler,
    work: *ExprWork,
    t: lower_types.Term,
    fcn_node: ast.NodeId,
    arg_node: ast.NodeId,
    hint: ?lower_types.ValKind,
) lower_types.Err!bool {
    assert(fcn_node < self.ctx.store.nodes.items.len);
    assert(arg_node < self.ctx.store.nodes.items.len);
    const arg_v = (try self.ctx.eval_const(t.with(arg_node))) orelse return false;
    const ft = try self.ctx.expand(t.with(fcn_node));
    const fe = self.ctx.expr(ft);
    const p = &self.ctx.env.pool;
    if (fe == .op and fe.op.kind == .tuple and p.tag(arg_v) == .int_v) {
        const k = p.int_of(arg_v);
        const elems = self.ctx.args(fe.op.args);
        if (k < 1 or @as(u64, @intCast(k)) > elems.len) return false;
        const idx: usize = @intCast(k - 1);
        var prog = try self.new_prog();
        for (elems, 0..) |el, i| {
            if (i != idx) try emit_nontotal_sibling(self, &prog, ft.with(el));
        }
        try prog.sub(ft.with(elems[idx]), hint, null);
        try self.push_prog(work, &prog);
        return true;
    }
    if (fe == .record and p.tag(arg_v) == .str_v) {
        const want = p.get(arg_v).a;
        const fs = self.ctx.field_nodes(fe.record);
        var idx: ?usize = null;
        for (fs, 0..) |f, i| {
            if (f.name == want) idx = i;
        }
        const sel = idx orelse return false;
        var prog = try self.new_prog();
        for (fs, 0..) |f, i| {
            if (i != sel) try emit_nontotal_sibling(self, &prog, ft.with(f.node));
        }
        try prog.sub(ft.with(fs[sel].node), hint, null);
        try self.push_prog(work, &prog);
        return true;
    }
    return false;
}

fn emit_drop_sub(
    self: *const ExtCompiler,
    prog: *lower_types.ExprProg,
    term: lower_types.Term,
) lower_types.Err!void {
    assert(term.node < self.ctx.store.nodes.items.len);
    assert(term.env < self.ctx.env.cells.items.len);
    try prog.sub(term, null, null);
    try prog.op(.drop);
}

fn push_lit_children(
    ctx: ExtCtx,
    work: *std.ArrayList(lower_types.Term),
    t: lower_types.Term,
    n: ast.Expr,
) lower_types.Err!bool {
    assert(t.node < ctx.store.nodes.items.len);
    assert(t.env < ctx.env.cells.items.len);
    if (n == .record) {
        const fs = ctx.field_nodes(n.record);
        var i = fs.len;
        while (i > 0) {
            i -= 1;
            try work.append(ctx.gpa, t.with(fs[i].node));
        }
        return true;
    }
    if (n == .op) {
        const xs = ctx.args(n.op.args);
        if (n.op.kind == .tuple or (n.op.kind == .set_enum and xs.len <= 1)) {
            var i = xs.len;
            while (i > 0) {
                i -= 1;
                try work.append(ctx.gpa, t.with(xs[i]));
            }
            return true;
        }
    }
    return false;
}

fn emit_nontotal_sibling(
    self: *ExtCompiler,
    prog: *lower_types.ExprProg,
    root: lower_types.Term,
) lower_types.Err!void {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(root.env < self.ctx.env.cells.items.len);
    var work: std.ArrayList(lower_types.Term) = .empty;
    defer work.deinit(self.ctx.gpa);
    try work.append(self.ctx.gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |it| {
        steps += 1;
        if (steps > max_items) return error.Bail;
        if (try is_total_in_state(self, it)) continue;
        const t = self.ctx.expand_shallow(it) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => {
                try emit_drop_sub(self, prog, it);
                continue;
            },
        };
        if (try push_lit_children(self.ctx, &work, t, self.ctx.expr(t))) continue;
        try emit_drop_sub(self, prog, t);
    }
}

/// True when `root` cannot fail in the current state: either syntactically total via
/// `ExtCtx.term_is_total`, a non-speculative current-state place, or a total single-arg
/// application of a non-speculative current-state function whose key domain fits `keys`.
fn is_total_in_state(self: *ExtCompiler, root: lower_types.Term) lower_types.Err!bool {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(root.env < self.ctx.env.cells.items.len);
    if (try self.ctx.term_is_total(root, 8)) return true;
    if ((try trusted_current_place(self, root)) != null) return true;
    const t = self.ctx.expand_shallow(root) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    const n = self.ctx.expr(t);
    if (n != .fcn_apply) return false;
    const fargs = self.ctx.args(n.fcn_apply.args);
    if (fargs.len != 1) return false;
    const fpl = (try trusted_current_place(self, t.with(n.fcn_apply.fcn))) orelse return false;
    const fnode = self.pool.nodes.items[fpl.dom];
    if (fnode.kind != .function) return false;
    const apl = (try trusted_current_place(self, t.with(fargs[0]))) orelse return false;
    return dom_in_keys(self, apl.dom, fnode.kind.function.keys);
}

fn trusted_current_place(
    self: *ExtCompiler,
    root: lower_types.Term,
) lower_types.Err!?lower_types.Place {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(root.env < self.ctx.env.cells.items.len);
    if (self.prime_depth != 0) return null;
    var cur = root;
    for (0..32) |_| {
        cur = self.ctx.expand(cur) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return null,
        };
        switch (self.ctx.expr(cur)) {
            .fcn_apply => |fa| cur = cur.with(fa.fcn),
            .field_access => |fa| cur = cur.with(fa.rec),
            .ident => |id| {
                if (id.module_alias != none) return null;
                if (self.lookup_sym(id.name)) |sb| {
                    if (sb.kind != .term_alias) return null;
                    cur = sb.kind.term_alias;
                    continue;
                }
                const vi = self.ctx.variable_of(cur) orelse return null;
                if (self.vars[vi].dom == none or self.vars[vi].speculative) return null;
                const pl = self.resolve_place(root) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Bail => return null,
                };
                if (pl) |p| assert(p.source == .current);
                return pl;
            },
            else => return null,
        }
    }
    return null;
}

fn dom_in_keys(
    self: *const ExtCompiler,
    dom_id: lower_types.DomId,
    keys: []const Id,
) lower_types.Err!bool {
    assert(dom_id < self.pool.nodes.items.len);
    assert(self.pool.nodes.items.len > 0);
    const p = &self.ctx.env.pool;
    switch (self.pool.nodes.items[dom_id].kind) {
        .boolean => {
            var seen_f = false;
            var seen_t = false;
            for (keys) |kv| {
                if (p.tag(kv) != .bool_v) continue;
                if (p.get(kv).i != 0) seen_t = true else seen_f = true;
            }
            return seen_f and seen_t;
        },
        .enumeration => |xs| {
            if (keys.len > max_items) return false;
            for (xs) |x| {
                if ((try self.ctx.find_val(keys, x)) == null) return false;
            }
            return true;
        },
        .integer => |r| {
            const span: i64 = @as(i64, r.hi) - @as(i64, r.lo) + 1;
            if (span <= 0 or span > 64) return false;
            var seen: u64 = 0;
            for (keys) |kv| {
                if (p.tag(kv) != .int_v) continue;
                const iv = p.int_of(kv);
                if (iv >= r.lo and iv <= r.hi) seen |= @as(u64, 1) << @intCast(iv - r.lo);
            }
            const want: u64 = if (span == 64)
                std.math.maxInt(u64)
            else
                (@as(u64, 1) << @intCast(span)) - 1;
            return seen == want;
        },
        else => return false,
    }
}
