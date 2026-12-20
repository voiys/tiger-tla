//! Dynamic EXCEPT assignment and tape state masks for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const AssignWork = std.ArrayList(AssignTask);
const ast = @import("ast.zig");
const gpu_ir = @import("gpu_ir.zig");
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const ir = @import("bitpack_ir.zig");
const layout_mod = @import("gpu_lower_layout.zig");
const FcnEntry = layout_mod.FcnEntry;
const infer_slice_val_kind = layout_mod.infer_slice_val_kind;
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const lower_types = @import("gpu_lower_types.zig");
const AssignTask = lower_types.AssignTask;
const DomId = lower_types.DomId;
const DynExceptState = lower_types.DynExceptState;
const Err = lower_types.Err;
const Place = lower_types.Place;
const Term = lower_types.Term;
const max_work = lower_types.max_work;
const static_mod = @import("gpu_lower_static.zig");
const AtScan = static_mod.AtScan;
const term_any = static_mod.term_any;

pub fn assign_except_one(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs: Term,
    ex: @FieldType(ast.Expr, "except"),
    bits: u16,
    patch: bool,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(bits <= 511);
    const upds = self.ctx.ex_upds(ex.updates);
    var need_base_task = false;
    if (try self.resolve_place(rhs.with(ex.base))) |base_pl| {
        if (base_pl.dom == pl.dom and base_pl.off == pl.off and base_pl.source == .current) {
            if (!patch) try self.emit(.{ .unchanged = self.dom_mask(pl.off, bits) });
        } else if (try self.dom_exact_equal(base_pl.dom, pl.dom)) {
            try self.emit_copy_raw_place(base_pl, pl, bits, patch);
        } else {
            need_base_task = true;
        }
    } else {
        need_base_task = true;
    }
    var ui = upds.len;
    while (ui > 0) {
        ui -= 1;
        try work.append(self.ctx.gpa, .{ .except_upd = .{
            .pl = pl,
            .rhs = rhs,
            .upd = upds[ui],
        } });
    }
    if (need_base_task) {
        try self.push_assign(work, pl, rhs.with(ex.base), patch);
    }
}

pub fn has_at_in_term(self: *const ExtCompiler, root: Term) Err!bool {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(root.env < self.ctx.env.cells.items.len);
    var scan: AtScan = .{ .c = self };
    return term_any(self.ctx, root, .{ .max_steps = 512, .max_work = 512 }, AtScan, &scan);
}

pub fn step_except_static_elem(
    self: *ExtCompiler,
    pl: *Place,
    t: Term,
    pe: ast.ExceptPathElem,
) Err!bool {
    assert(pl.dom < self.pool.nodes.items.len);
    const node = self.pool.nodes.items[pl.dom];
    if (pe.is_field) {
        if (node.kind != .record) return error.Bail;
        for (node.kind.record) |rf| if (rf.name == pe.field_name) {
            pl.dom = rf.dom;
            pl.off += rf.rel_off;
            return true;
        };
        return error.Bail;
    }
    if (node.kind == .sequence) {
        const kv = (try self.ctx.eval_const(t.with(pe.key_node))) orelse return error.Bail;
        if (self.ctx.env.pool.tag(kv) != .int_v) return error.Bail;
        const k = self.ctx.env.pool.int_of(kv);
        const sq = node.kind.sequence;
        if (k < 1 or k > sq.capacity) return error.Bail;
        const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
        try self.emit(.{ .seq_len = .{ .layout = lid, .source = .next } });
        try self.emit_push_cmp(ir.int_value(@intCast(k)), .ge);
        try self.emit_bail_unless();
        pl.dom = sq.elem;
        pl.off += sq.len_bits + @as(u16, @intCast(k - 1)) * sq.elem_bits;
        return true;
    }
    if (node.kind != .function) return error.Bail;
    const f = node.kind.function;
    const kv = (try self.ctx.eval_const(t.with(pe.key_node))) orelse return false;
    const ki = (try self.ctx.find_val(f.keys, kv)) orelse return error.Bail;
    pl.dom = f.elem;
    pl.off += @as(u16, @intCast(ki)) * f.elem_bits;
    assert(pl.off <= self.total_bits);
    return true;
}

pub fn run_except_update(
    self: *ExtCompiler,
    work: *AssignWork,
    base: Place,
    rhs: Term,
    upd: ast.ExceptUpdate,
) Err!void {
    const elems = self.ctx.ex_paths(upd.path);
    assert(elems.len > 0);
    assert(base.dom < self.pool.nodes.items.len);
    var pl = base;
    for (elems, 0..) |pe, pi| {
        if (try self.step_except_static_elem(&pl, rhs, pe)) continue;
        const f = self.pool.nodes.items[pl.dom].kind.function;
        if (pi == elems.len - 1) {
            if (self.tables.find_fcn_entry(pl.off)) |entry| {
                return self.emit_leaf_dyn_except(
                    pl,
                    entry,
                    f.elem,
                    rhs.with(pe.key_node),
                    rhs.with(upd.value),
                );
            }
        }
        if (f.keys.len > 32 or self.next_local >= 15) return error.Bail;
        const kk = try infer_slice_val_kind(self.ctx.gpa, &self.ctx.env.pool, f.keys);
        const got_k = try self.compile_expr(rhs.with(pe.key_node), kk);
        try self.emit_coerce_kind(got_k, kk);
        const ks = self.next_local;
        self.next_local += 1;
        try self.emit(.{ .store_local = ks });
        const de = try self.ctx.gpa.create(DynExceptState);
        de.* = .{
            .pl = pl,
            .rhs = rhs,
            .suffix = elems[pi + 1 ..],
            .val_node = upd.value,
            .key_slot = ks,
            .key_kind = kk,
        };
        try work.append(self.ctx.gpa, .{ .dyn_except_step = de });
        return;
    }
    try self.push_assign_at(work, pl, rhs.with(upd.value), true, pl);
}

pub fn emit_leaf_dyn_except(
    self: *ExtCompiler,
    pl: Place,
    entry: FcnEntry,
    elem_dom: DomId,
    key_t: Term,
    val_t: Term,
) Err!void {
    assert(pl.dom < self.pool.nodes.items.len);
    assert(entry.layout_id < self.tables.functions.items.len);
    const got_k = try self.compile_expr(key_t, entry.key_kind);
    try self.emit_coerce_kind(got_k, entry.key_kind);
    const evk = try self.val_kind_of_dom(elem_dom);
    const uses_at = try self.has_at_in_term(val_t);
    if (uses_at) {
        try self.emit(.dup);
        try self.emit(.{ .fcn_index = .{ .layout = entry.layout_id, .source = .next } });
        try self.emit(.save_at);
    }
    const prev_at_pl = self.at_place;
    const prev_at_vk = self.at_val_kind;
    self.at_place = null;
    self.at_val_kind = if (uses_at) evk else null;
    defer {
        self.at_place = prev_at_pl;
        self.at_val_kind = prev_at_vk;
    }
    const got_v = try self.compile_expr(val_t, evk);
    try self.emit_coerce_kind(got_v, evk);
    try self.emit(.{ .except_update = entry.layout_id });
}

pub fn step_dyn_except(
    self: *ExtCompiler,
    work: *AssignWork,
    de: *DynExceptState,
) Err!void {
    const f = self.pool.nodes.items[de.pl.dom].kind.function;
    assert(de.idx <= f.keys.len);
    if (de.idx == f.keys.len) {
        self.next_local -= 1;
        try self.emit(.bail);
        self.patch_all(de.end_jumps.items);
        return;
    }
    const ki = de.idx;
    de.idx += 1;
    const kc = try self.encode_const_for_kind(f.keys[ki], de.key_kind);
    try self.emit(.{ .load_local = de.key_slot });
    try self.emit(.{ .push = kc });
    try self.emit(.eq);
    de.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
    var sub: Place = .{
        .dom = f.elem,
        .off = de.pl.off + @as(u16, @intCast(ki)) * f.elem_bits,
        .source = .next,
    };
    for (de.suffix) |pe| {
        if (!try self.step_except_static_elem(&sub, de.rhs, pe)) return error.Bail;
    }
    try work.append(self.ctx.gpa, .{ .dyn_except_after = de });
    try self.push_assign_at(work, sub, de.rhs.with(de.val_node), true, sub);
    assert(de.skip_jump != null);
}

pub fn field_word_mask(self: *const ExtCompiler, f: ir.Field) WordVal {
    assert(f.width <= 64);
    assert(@as(u32, f.offset) + f.width <= self.total_bits);
    return self.dom_mask(f.offset, f.width);
}

pub fn strided_mask(
    self: *const ExtCompiler,
    init: WordVal,
    first: ir.Field,
    count: u32,
    stride_bits: u16,
) WordVal {
    assert(first.width <= 64);
    assert(self.total_bits <= gpu_ir.kind_bits(self.word_kind));
    var m = init;
    const stride: u32 = if (stride_bits == 0) first.width else stride_bits;
    for (0..count) |i| {
        const off: u16 = @intCast(@as(u32, first.offset) + @as(u32, @intCast(i)) * stride);
        m = gpu_ir.word_or(self.word_kind, m, self.dom_mask(off, first.width));
    }
    return m;
}

pub fn seq_layout_mask(self: *const ExtCompiler, layout: u32) WordVal {
    assert(layout < self.tables.sequences.items.len);
    const sq = self.tables.sequences.items[layout];
    assert(sq.len.offset <= self.total_bits);
    return self.strided_mask(self.field_word_mask(sq.len), sq.first, sq.capacity, sq.stride);
}

pub fn fcn_layout_mask(self: *const ExtCompiler, layout: u32) WordVal {
    assert(layout < self.tables.functions.items.len);
    const fc = self.tables.functions.items[layout];
    assert(fc.count > 0);
    return self.strided_mask(gpu_ir.word_zero, fc.first, fc.count, fc.stride);
}

pub fn tape_read_bits(self: *const ExtCompiler, ops: []const GpuOp) WordVal {
    assert(ops.len <= max_work);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    const wk = self.word_kind;
    var reads = gpu_ir.word_zero;
    for (ops) |op| {
        switch (op) {
            .read_bit => |b| reads = gpu_ir.word_set_bit(wk, reads, b),
            .read_field => |rd| {
                if (rd.source != .current) return self.state_mask;
                reads = gpu_ir.word_or(wk, reads, self.field_word_mask(rd.field));
            },
            .pop_count => |m| reads = gpu_ir.word_or(wk, reads, m),
            .pop_rule => |r| {
                reads = gpu_ir.word_set_bit(wk, reads, r.self_bit);
                reads = gpu_ir.word_or(wk, reads, r.nbr_mask);
            },
            .test_mask_any, .test_mask_all, .test_mask_none => |m| {
                reads = gpu_ir.word_or(wk, reads, m);
            },
            .seq_len => |rd| {
                if (rd.source != .current) return self.state_mask;
                const sq = self.tables.sequences.items[rd.layout];
                reads = gpu_ir.word_or(wk, reads, self.field_word_mask(sq.len));
            },
            .seq_head, .seq_index => |rd| {
                if (rd.source != .current) return self.state_mask;
                reads = gpu_ir.word_or(wk, reads, self.seq_layout_mask(rd.layout));
            },
            .fcn_index => |rd| {
                if (rd.source != .current) return self.state_mask;
                reads = gpu_ir.word_or(wk, reads, self.fcn_layout_mask(rd.layout));
            },
            .host_eval_scalar => |rid| {
                const reg = self.host_regions.items[rid];
                if (reg.reads_primed) return self.state_mask;
                reads = gpu_ir.word_or(wk, reads, reg.read_word_mask);
            },
            .bool_pop_grid, .read_next_bit, .unchanged, .copy_unchanged, .host_write_place => {
                return self.state_mask;
            },
            else => {},
        }
    }
    return reads;
}

pub fn tape_may_error(ops: []const GpuOp) bool {
    assert(ops.len <= max_work);
    for (ops) |op| {
        switch (op) {
            .bail,
            .int_add,
            .int_sub,
            .int_mul,
            .int_neg,
            .int_div_floor,
            .int_mod,
            .set_add_int,
            .set_rem_int,
            .seq_head,
            .seq_index,
            .fcn_index,
            .lut_lookup,
            .host_eval_scalar,
            .host_write_place,
            => return true,
            else => {},
        }
    }
    assert(ops.len == 0 or ops[0] != .bail);
    return false;
}

pub fn tape_write_bits(self: *const ExtCompiler, ops: []const GpuOp) WordVal {
    assert(ops.len <= max_work);
    assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
    const wk = self.word_kind;
    var writes = gpu_ir.word_zero;
    for (ops) |op| {
        switch (op) {
            .assign_field, .patch_field => |f| {
                writes = gpu_ir.word_or(wk, writes, self.field_word_mask(f));
            },
            .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => |b| {
                writes = gpu_ir.word_set_bit(wk, writes, b);
            },
            .write_zero_mask => |m| writes = gpu_ir.word_or(wk, writes, m),
            .seq_tail, .seq_append, .seq_copy => |w| {
                writes = gpu_ir.word_or(wk, writes, self.seq_layout_mask(w.to));
            },
            .except_update => |layout| {
                writes = gpu_ir.word_or(wk, writes, self.fcn_layout_mask(layout));
            },
            .host_write_place => |rid| {
                const reg = self.host_regions.items[rid];
                if (reg.target_bits == 0) return self.state_mask;
                const hm = self.dom_mask(reg.target_off, reg.target_bits);
                writes = gpu_ir.word_or(wk, writes, hm);
            },
            .patch_bit_set_dyn, .bool_pop_grid => return self.state_mask,
            else => {},
        }
    }
    return writes;
}

pub fn compute_action_inv_masks(self: *ExtCompiler, invs: []gpu_ir.GpuInvariant) Err!void {
    const wk = self.word_kind;
    const n_roots = self.ctx.env.actions.items.len;
    assert(n_roots > 0);
    assert(self.actions.items.len > 0);
    for (invs) |*inv| {
        const ops = self.ops.items[inv.ops.start..][0..inv.ops.len];
        inv.read_mask = self.tape_read_bits(ops);
        inv.has_read_mask = true;
        inv.may_error = tape_may_error(ops) or
            gpu_ir.word_eql(wk, inv.read_mask, gpu_ir.word_zero);
    }
    const root_writes = try self.ctx.gpa.alloc(WordVal, n_roots);
    @memset(root_writes, gpu_ir.word_zero);
    for (self.actions.items) |*act| {
        const ops = self.ops.items[act.ops.start..][0..act.ops.len];
        const wb = self.tape_write_bits(ops);
        act.write_mask = wb;
        act.has_write_mask = true;
        if (act.action_id < n_roots) {
            root_writes[act.action_id] = gpu_ir.word_or(wk, root_writes[act.action_id], wb);
        }
        if (invs.len == 0) {
            act.inv_mask = 0;
        } else if (invs.len <= 64) {
            var mask: u64 = 0;
            for (invs, 0..) |inv, idx| {
                const dirty = inv.may_error or !gpu_ir.word_eql(
                    wk,
                    gpu_ir.word_and(wk, inv.read_mask, wb),
                    gpu_ir.word_zero,
                );
                if (dirty) mask |= @as(u64, 1) << @intCast(idx);
            }
            act.inv_mask = mask;
        } else {
            act.inv_mask = gpu_ir.all_invariants;
        }
    }
    if (invs.len == 0) return;
    const ranges = try self.ctx.gpa.alloc(ir.Range, n_roots);
    var idxs: std.ArrayList(u32) = .empty;
    for (root_writes, ranges) |rw, *dst| {
        const start: u32 = @intCast(idxs.items.len);
        for (invs, 0..) |inv, ii| {
            const dirty = inv.may_error or !gpu_ir.word_eql(
                wk,
                gpu_ir.word_and(wk, inv.read_mask, rw),
                gpu_ir.word_zero,
            );
            if (dirty) try idxs.append(self.ctx.gpa, @intCast(ii));
        }
        dst.* = .{ .start = start, .len = @intCast(idxs.items.len - start) };
    }
    self.action_inv_indices = ranges;
    self.inv_indices = idxs.items;
}
