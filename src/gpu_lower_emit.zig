//! Op emission, tape bookkeeping, place resolution and constant encoding for `ExtCompiler`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const AssignWork = std.ArrayList(AssignTask);
const ExprWork = std.ArrayList(ExprTask);
const assign_seq_mod = @import("gpu_lower_assign_seq.zig");
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const BitSetLayer = ctx_mod.BitSetLayer;
const PlaceStep = ctx_mod.PlaceStep;
const SymBitRes = ctx_mod.SymBitRes;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const gpu_ir = @import("gpu_ir.zig");
const GpuOp = gpu_ir.GpuOp;
const WordVal = gpu_ir.WordVal;
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const ExtCompiler = lower.ExtCompiler;
const max_host_regions = lower.max_host_regions;
const max_host_root_actions = lower.max_host_root_actions;
const max_items = lower.max_items;
const max_subset_elems = lower.max_subset_elems;
const lower_types = @import("gpu_lower_types.zig");
const AssignTask = lower_types.AssignTask;
const BitItem = lower_types.BitItem;
const DomId = lower_types.DomId;
const Err = lower_types.Err;
const ExprTask = lower_types.ExprTask;
const Place = lower_types.Place;
const RecFieldDom = lower_types.RecFieldDom;
const SymBinding = lower_types.SymBinding;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const max_work = lower_types.max_work;
const value = @import("value.zig");
const Id = value.ValueId;
const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;

pub const host_region_auto_skip_reason = "host-runtime region skipped in auto mode";

pub fn host_region_budget_ok(self: *ExtCompiler) bool {
    var action_count: usize = 0;
    for (self.ctx.model.groups) |g| if (g.kind == .action) {
        action_count += 1;
    };
    assert(action_count > 0);
    assert(self.host_regions.items.len <= max_host_regions);
    if (action_count >= max_host_root_actions) {
        self.decline_reason = "JIT lowering budget exceeded (high-action host-runtime spec)";
        return false;
    }
    if (self.host_regions.items.len >= max_host_regions) {
        self.decline_reason = "JIT lowering budget exceeded (host-region count)";
        return false;
    }
    if (!self.allow_host_regions) {
        self.decline_reason = host_region_auto_skip_reason;
        return false;
    }
    return true;
}

pub fn emit(self: *ExtCompiler, op: GpuOp) Allocator.Error!void {
    assert(self.ops.items.len < max_work);
    assert(self.tape_start <= self.ops.items.len);
    try self.ops.append(self.ctx.gpa, op);
}

pub fn pc(self: *const ExtCompiler) u32 {
    assert(self.tape_start <= self.ops.items.len);
    const rel: u32 = @intCast(self.ops.items.len - self.tape_start);
    assert(rel <= self.ops.items.len);
    return rel;
}

pub fn emit_jump(self: *ExtCompiler, op: GpuOp) Allocator.Error!u32 {
    const at = self.pc();
    try self.emit(op);
    assert(at < self.pc());
    return at;
}

pub fn patch_jump(self: *ExtCompiler, at: u32) void {
    const target = self.pc();
    assert(at < target);
    const slot = &self.ops.items[self.tape_start + at];
    switch (slot.*) {
        .jump => |*j| j.* = target,
        .jump_if_false => |*j| j.* = target,
        .jump_if_true => |*j| j.* = target,
        else => unreachable,
    }
    assert(target == self.pc());
}

pub fn begin_tape(self: *ExtCompiler) void {
    assert(self.ops.items.len <= std.math.maxInt(u32));
    self.tape_start = @intCast(self.ops.items.len);
    assert(self.pc() == 0);
}

pub fn end_tape(self: *const ExtCompiler) ir.Range {
    assert(self.tape_start <= self.ops.items.len);
    const len: u32 = @intCast(self.ops.items.len - self.tape_start);
    assert(self.tape_start + len == self.ops.items.len);
    return .{ .start = self.tape_start, .len = len };
}

pub fn read_bit_op(self: *const ExtCompiler, bit: u16) GpuOp {
    assert(bit < 512);
    assert(self.prime_depth <= 8);
    return if (self.prime_depth > 0) .{ .read_next_bit = bit } else .{ .read_bit = bit };
}

pub fn read_bit_item_op(self: *const ExtCompiler, bi: BitItem) GpuOp {
    assert(bi.bit_off < 512);
    assert(self.prime_depth <= 8);
    return if (bi.source == .next)
        .{ .read_next_bit = bi.bit_off }
    else
        self.read_bit_op(bi.bit_off);
}

pub fn find_bit_item(self: *const ExtCompiler, items: []const BitItem, needle: Id) Err!?BitItem {
    assert(needle != none);
    assert(items.len <= max_subset_elems);
    for (items) |it| {
        if (try self.ctx.same(it.val, needle)) return it;
    }
    return null;
}

pub fn patch_all(self: *ExtCompiler, jumps: []const u32) void {
    assert(self.ops.items.len <= max_work);
    for (jumps) |j| self.patch_jump(j);
}

pub fn emit_quant_finish(self: *ExtCompiler, is_forall: bool, exits: []const u32) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    try self.emit(.{ .push = @intFromBool(is_forall) });
    if (exits.len > 0) {
        const end_j = try self.emit_jump(.{ .jump = 0 });
        self.patch_all(exits);
        try self.emit(.{ .push = @intFromBool(!is_forall) });
        self.patch_jump(end_j);
    }
}

pub fn push_eval(
    self: *ExtCompiler,
    work: *ExprWork,
    term: Term,
    hint: ?ValKind,
) Allocator.Error!void {
    assert(term.node < self.ctx.node_count());
    try work.append(self.ctx.gpa, .{ .eval = .{ .term = term, .hint = hint } });
}

pub fn push_assign(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs: Term,
    patch: bool,
) Allocator.Error!void {
    return self.push_assign_at(work, pl, rhs, patch, self.at_place);
}

pub fn emit_bail_unless(self: *ExtCompiler) Err!void {
    const ok = try self.emit_jump(.{ .jump_if_true = 0 });
    try self.emit(.bail);
    self.patch_jump(ok);
}

pub fn emit_bail_if(self: *ExtCompiler) Err!void {
    const ok = try self.emit_jump(.{ .jump_if_false = 0 });
    try self.emit(.bail);
    self.patch_jump(ok);
}

pub fn emit_else_push(self: *ExtCompiler, jf: u32, val: u64) Err!void {
    const jend = try self.emit_jump(.{ .jump = 0 });
    self.patch_jump(jf);
    try self.emit(.{ .push = val });
    self.patch_jump(jend);
}

pub fn emit_push_cmp(self: *ExtCompiler, val: u64, cmp: ir.IntCmp) Err!void {
    assert(self.tape_start <= self.ops.items.len);
    try self.emit(.{ .push = val });
    try self.emit(.{ .int_cmp = cmp });
}

pub fn emit_write_field(self: *ExtCompiler, f: ir.Field, patch: bool) Err!void {
    assert(f.width <= 64);
    try self.emit(if (patch) .{ .patch_field = f } else .{ .assign_field = f });
}

pub fn seq_elem_field(sq: ir.Sequence, i: usize, raw: bool) ir.Field {
    assert(i < sq.capacity);
    const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
    var f = sq.first;
    f.offset = @intCast(@as(u32, sq.first.offset) + @as(u32, @intCast(i)) * stride);
    if (raw) {
        f.int_base = null;
        f.max_code = ir.mask64(f.width);
    }
    return f;
}

pub fn resolve_matching_seq(
    self: *ExtCompiler,
    src_t: Term,
    dst_pl: Place,
) Err!?struct { pl: Place, id: u32 } {
    const src_pl = (try self.resolve_place(src_t)) orelse return null;
    if (!try assign_seq_mod.seq_elems_match(self, src_pl, dst_pl)) return null;
    const src_id = self.tables.find_seq(src_pl.off) orelse return null;
    return .{ .pl = src_pl, .id = src_id };
}

pub fn emit_seq_cap_guard(self: *ExtCompiler, len_slot: u4, cap: u16) Err!void {
    assert(cap > 0);
    assert(cap <= 64);
    try self.emit(.{ .load_local = len_slot });
    try self.emit_push_cmp(ir.int_value(@intCast(cap)), .le);
    try self.emit_bail_unless();
}

pub fn emit_seq_slice_load(
    self: *ExtCompiler,
    rd: ir.SequenceRead,
    m_slot: u4,
    i: usize,
) Err!void {
    try self.emit(.{ .load_local = m_slot });
    if (i > 0) {
        try self.emit(.{ .push = ir.int_value(@intCast(i)) });
        try self.emit(.int_add);
    }
    try self.emit(.{ .seq_index = rd });
}

pub fn push_assign_at(
    self: *ExtCompiler,
    work: *AssignWork,
    pl: Place,
    rhs: Term,
    patch: bool,
    at_pl: ?Place,
) Allocator.Error!void {
    assert(pl.dom < self.pool.nodes.items.len);
    try work.append(self.ctx.gpa, .{
        .assign = .{ .pl = pl, .rhs = rhs, .patch = patch, .at_pl = at_pl },
    });
}

pub fn lookup_sym_id(self: *const ExtCompiler, sym: SymId) ?*const SymBinding {
    assert(sym < self.ctx.model.ir.syms.len);
    var i = self.binds.items.len;
    while (i > 0) {
        i -= 1;
        if (self.binds.items[i].sym == sym) return &self.binds.items[i];
    }
    assert(i == 0);
    return null;
}

pub fn lookup_sym(self: *const ExtCompiler, name: intern.StrId) ?*const SymBinding {
    assert(name < self.ctx.strings.count());
    var i = self.binds.items.len;
    while (i > 0) {
        i -= 1;
        if (self.binds.items[i].name == name) return &self.binds.items[i];
    }
    assert(i == 0);
    return null;
}

pub fn has_local_bind(self: *const ExtCompiler) bool {
    assert(self.binds.items.len <= max_work);
    for (self.binds.items) |b| {
        if (b.kind == .local_val) return true;
    }
    assert(self.next_local <= 15);
    return false;
}

pub fn var_mask(self: *const ExtCompiler, vi: u32) WordVal {
    assert(vi < self.vars.len);
    const v = self.vars[vi];
    assert(v.offset + v.width <= self.total_bits);
    var m = gpu_ir.word_zero;
    var off: u32 = v.offset;
    const end: u32 = v.offset + v.width;
    while (off < end) : (off += 1) {
        m = gpu_ir.word_set_bit(self.word_kind, m, off);
    }
    return m;
}

pub fn dom_mask(self: *const ExtCompiler, off: u16, bits: u16) WordVal {
    assert(off + bits <= self.total_bits);
    var m = gpu_ir.word_zero;
    var i: u32 = 0;
    while (i < bits) : (i += 1) {
        m = gpu_ir.word_set_bit(self.word_kind, m, off + i);
    }
    assert(bits == 0 or !gpu_ir.word_eql(self.word_kind, m, gpu_ir.word_zero));
    return m;
}

/// Resolves a static state place like `v`, `v[k1]`, `v[k1][k2].field`, or `@`.
pub fn eval_const_fcn_key(self: *const ExtCompiler, cur: Term, fargs: []const ExprId) Err!?Id {
    assert(fargs.len > 0);
    assert(fargs.len <= 8);
    assert(cur.env < self.ctx.cell_count());
    if (fargs.len == 1) return self.ctx.eval_const(cur.with(fargs[0]));
    var tvals: [8]Id = undefined;
    for (fargs, 0..) |fa, fi| {
        tvals[fi] = (try self.ctx.eval_const(cur.with(fa))) orelse return null;
    }
    return self.ctx.pool.mk_tuple(tvals[0..fargs.len]) catch |err|
        return map_eval_err(err);
}

pub fn resolve_place(self: *ExtCompiler, root: Term) Err!?Place {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    var steps: [16]PlaceStep = undefined;
    var step_len: usize = 0;
    var cur = root;
    var base_place: ?Place = null;
    const is_primed = self.prime_depth > 0;

    for (0..32) |_| {
        cur = try self.ctx.expand(cur);
        const n = self.ctx.expr(cur);
        if (n == .local_ref) {
            const si = self.ctx.sym_info(n.local_ref);
            if (si.kind == .at_val) {
                base_place = self.at_place orelse return null;
                break;
            }
            if (self.lookup_sym_id(n.local_ref)) |sb| {
                if (sb.kind == .term_alias) {
                    cur = sb.kind.term_alias;
                    continue;
                }
                return null;
            }
            return null;
        }
        if (n == .state_var) {
            const vi = n.state_var.idx;
            base_place = .{
                .dom = self.vars[vi].dom,
                .off = self.vars[vi].offset,
                .source = if (is_primed or n.state_var.primed) .next else .current,
                .var_idx = @intCast(vi),
            };
            break;
        }
        if (n == .fcn_apply) {
            const fargs = n.fcn_apply.args;
            if (fargs.len == 0 or fargs.len > 8 or step_len >= steps.len) return null;
            const kv = (try self.eval_const_fcn_key(cur, fargs)) orelse return null;
            steps[step_len] = .{ .key = kv };
            step_len += 1;
            cur = cur.with(n.fcn_apply.fcn);
            continue;
        }
        if (n == .field_get) {
            if (step_len >= steps.len) return null;
            steps[step_len] = .{ .field = n.field_get.field };
            step_len += 1;
            cur = cur.with(n.field_get.rec);
            continue;
        }
        return null;
    }
    const base = base_place orelse return null;
    return self.apply_place_steps(base, steps[0..step_len]);
}

pub fn apply_place_steps(
    self: *const ExtCompiler,
    base: Place,
    steps: []const PlaceStep,
) Err!?Place {
    assert(base.dom < self.pool.nodes.items.len);
    assert(steps.len <= 16);
    var place = base;
    var i = steps.len;
    while (i > 0) {
        i -= 1;
        const node = self.pool.nodes.items[place.dom];
        switch (steps[i]) {
            .key => |kv| {
                if (node.kind != .function) return null;
                const f = node.kind.function;
                const ki = (try self.ctx.find_val(f.keys, kv)) orelse return error.Bail;
                place.dom = f.elem;
                place.off += @as(u16, @intCast(ki)) * f.elem_bits;
                place.var_idx = null;
            },
            .field => |fname| {
                if (node.kind != .record) return null;
                var found: ?RecFieldDom = null;
                for (node.kind.record) |rf| {
                    if (rf.name == fname) {
                        found = rf;
                        break;
                    }
                }
                const rf = found orelse return error.Bail;
                place.dom = rf.dom;
                place.off += rf.rel_off;
                place.var_idx = null;
            },
        }
    }
    assert(place.off <= self.total_bits);
    return place;
}

/// Resolves a term to a finite `[]const BitItem` (wide/narrow subset place, nested static
/// `set_filter`, `set_map`, `set_diff`, or LET-bound `filtered_set` / `term_alias`). Iterative.
pub fn resolve_bit_set(self: *ExtCompiler, root: Term) Err!?[]const BitItem {
    assert(root.node < self.ctx.node_count());
    assert(root.env < self.ctx.cell_count());
    var layers: [16]BitSetLayer = undefined;
    var depth: usize = 0;
    var cur = root;
    var base: ?[]const BitItem = null;
    for (0..32) |_| {
        if (self.lookup_bit_set_sym(cur)) |res| switch (res) {
            .items => |it| {
                base = it;
                break;
            },
            .alias => |al| {
                cur = al;
                continue;
            },
            .stop => return null,
        };
        const t = try self.ctx.expand(cur);
        if (self.lookup_bit_set_sym(t)) |res| switch (res) {
            .items => |it| {
                base = it;
                break;
            },
            .alias => |al| {
                cur = al;
                continue;
            },
            .stop => return null,
        };
        if (try peel_bit_set_layer(self, t, &layers, &depth)) |next_cur| {
            cur = next_cur;
            continue;
        }
        if (try self.resolve_place(t)) |pl| {
            const bnode = self.pool.nodes.items[pl.dom];
            if (bnode.kind != .subset) return null;
            if (bnode.kind.subset.len == 0 and pl.source != .current) return null;
            base = try self.place_bit_items(pl, bnode.kind.subset);
            break;
        }
        return null;
    }
    return self.apply_bit_set_layers(base orelse return null, layers[0..depth]);
}

fn peel_bit_set_layer(
    self: *ExtCompiler,
    t: Term,
    layers: *[16]BitSetLayer,
    depth: *usize,
) Err!?Term {
    assert(t.node < self.ctx.node_count());
    assert(depth.* <= layers.len);
    const n = self.ctx.expr(t);
    if (n == .set_filter) {
        if (depth.* >= layers.len or n.set_filter.bound.set_node == none) return null;
        layers[depth.*] = .{ .filter = .{
            .term = t,
            .bound = n.set_filter.bound,
            .pred = n.set_filter.pred,
        } };
        depth.* += 1;
        return t.with(n.set_filter.bound.set_node);
    }
    if (n == .set_map) {
        if (depth.* >= layers.len or n.set_map.bound.set_node == none) return null;
        layers[depth.*] = .{ .map = .{
            .term = t,
            .bound = n.set_map.bound,
            .elem = n.set_map.elem,
        } };
        depth.* += 1;
        return t.with(n.set_map.bound.set_node);
    }
    if (n == .op and n.op.kind == .set_diff) {
        if (n.op.args.len != 2 or depth.* >= layers.len) return null;
        const rv = (try self.ctx.eval_const(t.with(n.op.args[1]))) orelse return null;
        layers[depth.*] = .{ .diff = try self.ctx.enumerate_set(rv, max_items) };
        depth.* += 1;
        return t.with(n.op.args[0]);
    }
    return null;
}

pub fn lookup_bit_set_sym(self: *const ExtCompiler, t: Term) ?SymBitRes {
    assert(t.node < self.ctx.node_count());
    assert(t.env < self.ctx.cell_count());
    const n = self.ctx.expr(t);
    if (n != .local_ref) return null;
    const sb = self.lookup_sym_id(n.local_ref) orelse return null;
    return switch (sb.kind) {
        .filtered_set => |items| .{ .items = items },
        .term_alias => |al| .{ .alias = al },
        .local_val => .stop,
    };
}

pub fn place_bit_items(self: *ExtCompiler, pl: Place, elems: []const Id) Err![]const BitItem {
    assert(pl.off <= self.total_bits);
    assert(elems.len <= max_subset_elems);
    const out = try self.ctx.gpa.alloc(BitItem, elems.len);
    for (elems, out, 0..) |el, *dst, idx| {
        dst.* = .{
            .bit_off = pl.off + @as(u16, @intCast(idx)),
            .val = el,
            .source = pl.source,
        };
    }
    return out;
}

pub fn apply_bit_set_layers(
    self: *ExtCompiler,
    base: []const BitItem,
    layers: []const BitSetLayer,
) Err!?[]const BitItem {
    assert(layers.len <= 16);
    assert(base.len <= max_subset_elems);
    var items = base;
    var has_next = self.prime_depth > 0;
    for (base) |bi| if (bi.source != .current) {
        has_next = true;
        break;
    };
    var k = layers.len;
    while (k > 0) {
        k -= 1;
        var out: std.ArrayList(BitItem) = .empty;
        switch (layers[k]) {
            .filter => |fl| {
                for (items) |bi| {
                    const bt = try self.ctx.bind_bound(fl.term, fl.bound, bi.val);
                    const keep = (try self.eval_static_filter(bt.with(fl.pred))) orelse
                        return null;
                    if (keep) try out.append(self.ctx.gpa, bi);
                }
            },
            .diff => |rem| {
                for (items) |bi| {
                    if ((try self.ctx.find_val(rem, bi.val)) == null) {
                        try out.append(self.ctx.gpa, bi);
                    }
                }
            },
            .map => |mp| {
                if (!try apply_bit_set_map_layer(self, items, mp.term, mp.bound, mp.elem, &out)) {
                    return null;
                }
            },
        }
        items = out.items;
    }
    if (items.len == 0 and has_next) return null;
    return items;
}

fn apply_bit_set_map_layer(
    self: *ExtCompiler,
    items: []const BitItem,
    term: Term,
    bound: lower_types.CoreBound,
    elem: ExprId,
    out: *std.ArrayList(BitItem),
) Err!bool {
    assert(elem < self.ctx.node_count());
    assert(out.items.len == 0);
    for (items) |bi| {
        const bt = try self.ctx.bind_bound(term, bound, bi.val);
        const mv = (try self.ctx.eval_const(bt.with(elem))) orelse return false;
        // Require injectivity so every BitItem caller (Cardinality, witness, \E) stays exact.
        for (out.items) |prev| {
            if (try self.ctx.same(prev.val, mv)) return false;
        }
        try out.append(self.ctx.gpa, .{
            .bit_off = bi.bit_off,
            .val = mv,
            .source = bi.source,
        });
    }
    return true;
}

/// Evaluates a predicate that may be constant (returns true/false) or state-dependent (null).
pub fn eval_static_filter(self: *ExtCompiler, pred: Term) Err!?bool {
    assert(pred.node < self.ctx.node_count());
    const val = (try self.ctx.eval_const(pred)) orelse return null;
    if (self.ctx.pool.tag(val) != .bool_v) return error.Bail;
    const b = self.ctx.pool.get(val).i != 0;
    assert(self.ctx.pool.tag(val) == .bool_v);
    return b;
}

pub fn val_kind_of_dom(self: *const ExtCompiler, id: DomId) Err!ValKind {
    assert(id < self.pool.nodes.items.len);
    const node = self.pool.nodes.items[id];
    assert(node.bits < 512);
    return switch (node.kind) {
        .boolean => .boolean,
        .integer => |r| .{ .int = r },
        .enumeration => |xs| .{ .enum_vals = xs },
        .subset => |xs| if (xs.len <= 64) .{ .narrow_set = xs } else error.Bail,
        else => error.Bail,
    };
}

pub fn encode_const_for_kind(self: *ExtCompiler, val: Id, want: ValKind) Err!u64 {
    const p = self.ctx.pool;
    assert(val != none);
    switch (want) {
        .boolean => {
            if (p.tag(val) != .bool_v) return error.Bail;
            return @intFromBool(p.get(val).i != 0);
        },
        .int => |r| {
            if (p.tag(val) != .int_v) return error.Bail;
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            if (iv < r.lo or iv > r.hi) return error.Bail;
            return ir.int_value(iv);
        },
        .enum_vals => |xs| {
            const idx = (try self.ctx.find_val(xs, val)) orelse return error.Bail;
            assert(idx < xs.len);
            return idx;
        },
        .narrow_set => |xs| {
            const elems = try self.ctx.enumerate_set(val, 64);
            var mask: u64 = 0;
            for (elems) |el| {
                const idx = (try self.ctx.find_val(xs, el)) orelse return error.Bail;
                mask |= @as(u64, 1) << @intCast(idx);
            }
            return mask;
        },
    }
}

pub fn infer_const_val_kind(self: *ExtCompiler, val: Id) Err!ValKind {
    const p = self.ctx.pool;
    assert(val != none);
    const tag = p.tag(val);
    assert(tag != .set_enum or p.get(val).n <= max_items);
    return switch (tag) {
        .bool_v => .boolean,
        .int_v => blk: {
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            break :blk .{ .int = .{ .lo = iv, .hi = iv } };
        },
        else => error.Bail,
    };
}
