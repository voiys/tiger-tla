//! Domain scanning, value packing and layout tables for the extended GPU lowerer.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const core_ir = @import("core_ir.zig");
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const ExtCtx = ctx_mod.ExtCtx;
const max_lut_prod = ctx_mod.max_lut_prod;
const dompool_mod = @import("gpu_lower_dompool.zig");
const DomPool = dompool_mod.DomPool;
const map_eval_err = dompool_mod.map_eval_err;
const range_of_ints = dompool_mod.range_of_ints;
const gpu_ir = @import("gpu_ir.zig");
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const max_subset_elems = lower.max_subset_elems;
const lower_types = @import("gpu_lower_types.zig");
const CoreBound = lower_types.CoreBound;
const DomId = lower_types.DomId;
const DomKind = lower_types.DomKind;
const Err = lower_types.Err;
const RecFieldDom = lower_types.RecFieldDom;
const Term = lower_types.Term;
const ValKind = lower_types.ValKind;
const VarLayoutInfo = lower_types.VarLayoutInfo;
const max_work = lower_types.max_work;
const value = @import("value.zig");
const Id = value.ValueId;

fn root_var_of_expr(ctx: ExtCtx, term0: Term) Err!?u32 {
    assert(term0.node < ctx.node_count());
    var t = term0;
    for (0..16) |_| {
        t = try ctx.expand(t);
        if (ctx.variable_of(t)) |vi| return vi;
        const n = ctx.expr(t);
        switch (n) {
            .fcn_apply => |fa| t = t.with(fa.fcn),
            .field_get => |fg| t = t.with(fg.rec),
            else => return null,
        }
    }
    assert(t.env < ctx.cell_count());
    return null;
}

pub fn scan_term_for_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    root: Term,
    from_inv: bool,
) Err!void {
    assert(vars.len == ctx.var_count());
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        const t = try ctx.expand(raw);
        const n = ctx.expr(t);
        if (n == .op and n.op.kind == .and_) {
            for (n.op.args) |a| try work.append(ctx.gpa, t.with(a));
            continue;
        }
        if (n == .quant and n.quant.is_forall) {
            const body = (try probe_forall_body(
                ctx,
                t,
                n.quant.bound,
                n.quant.body,
            )) orelse continue;
            try work.append(ctx.gpa, body);
            continue;
        }
        if (n == .op and (n.op.kind == .in_set or n.op.kind == .subseteq)) {
            try try_record_var_dom(ctx, pool, vars, t, n.op.kind, n.op.args, from_inv);
            if (n.op.kind == .in_set) {
                try try_record_len_in_bound(ctx, vars, t, n.op.args, from_inv);
            }
            continue;
        }
        if (n == .op and (n.op.kind == .le or n.op.kind == .lt or
            n.op.kind == .ge or n.op.kind == .gt or n.op.kind == .eq))
        {
            try try_record_len_bound(ctx, vars, t, n.op.kind, n.op.args, from_inv);
        }
    }
    assert(steps > 0);
}

fn probe_forall_body(
    ctx: ExtCtx,
    t: Term,
    bound: CoreBound,
    body: core_ir.ExprId,
) Err!?Term {
    assert(body < ctx.node_count());
    assert(t.env < ctx.cell_count());
    if (bound.set_node == none) return null;
    const set_v = (try ctx.eval_const(t.with(bound.set_node))) orelse return null;
    const elems = ctx.enumerate_set(set_v, 32) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return null,
    };
    if (elems.len == 0) return null;
    const bterm = ctx.bind_bound(t, bound, elems[0]) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return null,
    };
    return bterm.with(body);
}

fn try_record_var_dom(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    t: Term,
    kind: core_ir.CoreOp,
    xs: []const core_ir.ExprId,
    from_inv: bool,
) Err!void {
    assert(kind == .in_set or kind == .subseteq);
    if (xs.len != 2) return;
    const lhs = try ctx.expand(t.with(xs[0]));
    const vi = ctx.variable_of(lhs) orelse return;
    assert(vi < vars.len);
    if (vars[vi].dom != none or (!from_inv and vars[vi].skip_init_dom)) return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    if (kind == .subseteq) {
        if (ctx.enumerate_set(rhs_v, max_subset_elems)) |es| {
            vars[vi].dom = try pool.add(.{ .subset = es });
        } else |err| switch (err) {
            error.Bail => if (from_inv) {
                vars[vi].skip_init_dom = true;
            },
            error.OutOfMemory => return error.OutOfMemory,
        }
        return;
    }
    const mark = pool.nodes.items.len;
    if (pool.build_from_val(ctx, rhs_v)) |did| {
        vars[vi].dom = did;
    } else |err| switch (err) {
        error.Bail => {
            pool.nodes.shrinkRetainingCapacity(mark);
            if (from_inv) vars[vi].skip_init_dom = true;
        },
        error.OutOfMemory => return error.OutOfMemory,
    }
}

fn len_var_of_term(ctx: ExtCtx, raw: Term) Err!?u32 {
    assert(raw.node < ctx.node_count());
    const t = try ctx.expand(raw);
    const n = ctx.expr(t);
    if (n != .builtin_call or !ctx.is_builtin_named(n.builtin_call.bi, "Len")) return null;
    if (n.builtin_call.args.len != 1) return null;
    assert(n.builtin_call.args[0] < ctx.node_count());
    return root_var_of_expr(ctx, t.with(n.builtin_call.args[0]));
}

pub fn record_seq_cap(vars: []VarLayoutInfo, vi: u32, max_len: i64, from_inv: bool) void {
    assert(vi < vars.len);
    if (max_len < 0 or max_len >= 64) return;
    const cap: u16 = @intCast(max_len + 1);
    assert(cap <= 64);
    if (vars[vi].seq_cap == 0 or cap < vars[vi].seq_cap) {
        vars[vi].seq_cap = cap;
        vars[vi].seq_from_inv = from_inv;
    }
}

fn try_record_len_in_bound(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    t: Term,
    xs: []const core_ir.ExprId,
    from_inv: bool,
) Err!void {
    assert(vars.len == ctx.var_count());
    if (xs.len != 2) return;
    const vi = (try len_var_of_term(ctx, t.with(xs[0]))) orelse return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    const p = ctx.pool;
    assert(vi < vars.len);
    if (p.tag(rhs_v) == .interval) {
        record_seq_cap(vars, vi, p.interval_hi(rhs_v), from_inv);
        return;
    }
    const es = ctx.enumerate_set(rhs_v, 65) catch return;
    if (range_of_ints(p, es)) |r| record_seq_cap(vars, vi, r.hi, from_inv);
}

fn try_record_len_bound(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    t: Term,
    kind: core_ir.CoreOp,
    xs: []const core_ir.ExprId,
    from_inv: bool,
) Err!void {
    assert(kind == .le or kind == .lt or kind == .ge or kind == .gt or kind == .eq);
    if (xs.len != 2) return;
    const p = ctx.pool;
    if (try len_var_of_term(ctx, t.with(xs[0]))) |vi| {
        if (kind == .ge or kind == .gt) return;
        const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
        if (p.tag(rhs_v) != .int_v) return;
        const bound = p.int_of(rhs_v);
        const eff = if (kind == .lt) std.math.sub(i64, bound, 1) catch return else bound;
        record_seq_cap(vars, vi, eff, from_inv);
        return;
    }
    if (try len_var_of_term(ctx, t.with(xs[1]))) |vi| {
        if (kind == .le or kind == .lt) return;
        const lhs_v = (try ctx.eval_const(t.with(xs[0]))) orelse return;
        if (p.tag(lhs_v) != .int_v) return;
        const bound = p.int_of(lhs_v);
        const eff = if (kind == .gt) std.math.sub(i64, bound, 1) catch return else bound;
        record_seq_cap(vars, vi, eff, from_inv);
    }
    assert(vars.len <= 64);
}

pub const PackTask = struct { dom: DomId, off: u16, val: Id };

pub fn pack_val_into_word(
    ctx: ExtCtx,
    pool: *const DomPool,
    kind: WordKind,
    root_dom: DomId,
    root_off: u16,
    root_val: Id,
    word: *WordVal,
) Err!void {
    assert(root_dom < pool.nodes.items.len);
    assert(root_val != none);
    var work: std.ArrayList(PackTask) = .empty;
    defer work.deinit(ctx.gpa);
    return pack_val_into_word_buf(
        ctx,
        pool,
        kind,
        root_dom,
        root_off,
        root_val,
        word,
        ctx.gpa,
        &work,
    );
}

/// Packs `root_val` using `wgpa` consistently for the reusable `work` stack.
pub fn pack_val_into_word_buf(
    ctx: ExtCtx,
    pool: *const DomPool,
    kind: WordKind,
    root_dom: DomId,
    root_off: u16,
    root_val: Id,
    word: *WordVal,
    wgpa: Allocator,
    work: *std.ArrayList(PackTask),
) Err!void {
    assert(root_dom < pool.nodes.items.len);
    assert(root_val != none);
    work.clearRetainingCapacity();
    try work.append(wgpa, .{ .dom = root_dom, .off = root_off, .val = root_val });
    const p = ctx.pool;
    while (work.pop()) |t| {
        const node = pool.nodes.items[t.dom];
        switch (node.kind) {
            .boolean => {
                if (p.tag(t.val) != .bool_v) return error.Bail;
                const bit: u64 = @intFromBool(p.get(t.val).i != 0);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, 1, bit);
            },
            .integer => |r| {
                if (p.tag(t.val) != .int_v) return error.Bail;
                const v = p.int_of(t.val);
                if (v < r.lo or v > r.hi) return error.Bail;
                const code: u64 = @intCast(v - r.lo);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, node.bits, code);
            },
            .enumeration => |xs| {
                const idx = (try ctx.find_val(xs, t.val)) orelse return error.Bail;
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, node.bits, idx);
            },
            .subset => |xs| {
                const elems = try ctx.enumerate_set(t.val, max_subset_elems);
                for (elems) |el| {
                    const idx = (try ctx.find_val(xs, el)) orelse return error.Bail;
                    word.* = gpu_ir.word_set_bit(kind, word.*, t.off + idx);
                }
            },
            .record => |fields| try pack_rec_children(ctx, wgpa, work, fields, t.off, t.val),
            .function => |f| try pack_fcn_children(
                ctx,
                wgpa,
                work,
                f.keys,
                f.elem,
                f.elem_bits,
                t.off,
                t.val,
            ),
            .sequence => |s| try pack_seq_children(ctx, wgpa, work, kind, s, t.off, t.val, word),
        }
    }
}

fn pack_rec_children(
    ctx: ExtCtx,
    work_gpa: Allocator,
    work: *std.ArrayList(PackTask),
    fields: []const RecFieldDom,
    base_off: u16,
    val: Id,
) Err!void {
    const p = ctx.pool;
    assert(fields.len > 0);
    assert(val != none);
    if (p.tag(val) != .record) return error.Bail;
    const re = p.get(val);
    if (re.n != fields.len) return error.Bail;
    for (fields) |rf| {
        var found: ?Id = null;
        for (0..re.n) |k| {
            if (p.kid(val, @intCast(k)) == rf.name) {
                found = p.kid(val, @intCast(re.n + k));
                break;
            }
        }
        const fv = found orelse return error.Bail;
        const off = base_off + rf.rel_off;
        try work.append(work_gpa, .{ .dom = rf.dom, .off = off, .val = fv });
    }
}

fn pack_seq_children(
    ctx: ExtCtx,
    work_gpa: Allocator,
    work: *std.ArrayList(PackTask),
    kind: WordKind,
    s: @FieldType(DomKind, "sequence"),
    base_off: u16,
    val: Id,
    word: *WordVal,
) Err!void {
    const p = ctx.pool;
    assert(s.capacity > 0);
    assert(val != none);
    if (p.tag(val) != .tuple) return error.Bail;
    const te = p.get(val);
    if (te.n > s.capacity) return error.Bail;
    word.* = gpu_ir.word_set_field(kind, word.*, base_off, s.len_bits, te.n);
    for (0..te.n) |k| {
        const eoff: u16 = base_off + s.len_bits + @as(u16, @intCast(k)) * s.elem_bits;
        try work.append(work_gpa, .{
            .dom = s.elem,
            .off = eoff,
            .val = p.kid(val, @intCast(k)),
        });
    }
}

fn find_fcn_val(
    p: *value.ValuePool,
    val: Id,
    n: u32,
    k_id: Id,
    ki: usize,
) Err!?Id {
    assert(n > 0);
    assert(ki < n);
    const k_at = p.kid(val, @intCast(ki));
    if (k_at == k_id) return p.kid(val, @intCast(n + ki));
    const eq_at = p.value_eq(k_at, k_id) catch |err| return map_eval_err(err);
    if (eq_at) return p.kid(val, @intCast(n + ki));
    for (0..n) |j| {
        if (j == ki) continue;
        const kj = p.kid(val, @intCast(j));
        if (kj == k_id) return p.kid(val, @intCast(n + j));
        const eq = p.value_eq(kj, k_id) catch |err| return map_eval_err(err);
        if (eq) return p.kid(val, @intCast(n + j));
    }
    return null;
}

fn pack_fcn_children(
    ctx: ExtCtx,
    work_gpa: Allocator,
    work: *std.ArrayList(PackTask),
    keys: []const Id,
    elem_dom: DomId,
    elem_bits: u16,
    base_off: u16,
    val: Id,
) Err!void {
    const p = ctx.pool;
    assert(keys.len > 0);
    assert(val != none);
    if (p.tag(val) == .fcn) {
        const fe = p.get(val);
        if (fe.n != keys.len) return error.Bail;
        for (keys, 0..) |k_id, ki| {
            const ev = (try find_fcn_val(p, val, fe.n, k_id, ki)) orelse return error.Bail;
            const eoff: u16 = base_off + @as(u16, @intCast(ki)) * elem_bits;
            try work.append(work_gpa, .{ .dom = elem_dom, .off = eoff, .val = ev });
        }
        return;
    }
    if (p.tag(val) == .tuple) {
        const te = p.get(val);
        if (te.n != keys.len) return error.Bail;
        for (keys, 0..) |k_id, ki| {
            if (p.tag(k_id) != .int_v or p.int_of(k_id) != @as(i64, @intCast(ki + 1))) {
                return error.Bail;
            }
        }
        for (0..te.n) |ki| {
            const eoff: u16 = base_off + @as(u16, @intCast(ki)) * elem_bits;
            try work.append(work_gpa, .{
                .dom = elem_dom,
                .off = eoff,
                .val = p.kid(val, @intCast(ki)),
            });
        }
        return;
    }
    return error.Bail;
}

const SeqEntry = struct { off: u16, layout_id: u32 };

pub const FcnEntry = struct { off: u16, layout_id: u32, key_kind: ValKind };

pub const LayoutTables = struct {
    sequences: std.ArrayList(ir.Sequence) = .empty,
    functions: std.ArrayList(ir.Function) = .empty,
    values: std.ArrayList(u64) = .empty,
    seq_by_off: std.ArrayList(SeqEntry) = .empty,
    fcn_by_off: std.ArrayList(FcnEntry) = .empty,

    pub fn find_seq(self: *const LayoutTables, off: u16) ?u32 {
        assert(self.seq_by_off.items.len == self.sequences.items.len);
        assert(off < 512);
        for (self.seq_by_off.items) |e| if (e.off == off) return e.layout_id;
        return null;
    }

    pub fn find_fcn_entry(self: *const LayoutTables, off: u16) ?FcnEntry {
        assert(self.fcn_by_off.items.len <= self.functions.items.len);
        assert(off < 512);
        for (self.fcn_by_off.items) |e| if (e.off == off) return e;
        return null;
    }

    pub fn register_fcn_layout(
        self: *LayoutTables,
        gpa: Allocator,
        p: *const value.ValuePool,
        ef: ir.Field,
        keys: []const Id,
        stride: u16,
    ) Err!struct { id: u32, key_kind: ValKind } {
        assert(keys.len > 0);
        assert(ef.width <= 64);
        const lid: u32 = @intCast(self.functions.items.len);
        if (range_of_ints(p, keys)) |r| {
            try self.functions.append(gpa, .{
                .first = ef,
                .count = @intCast(keys.len),
                .key_base = r.lo,
                .stride = stride,
            });
            return .{ .id = lid, .key_kind = .{ .int = r } };
        }
        var all_int = true;
        var all_bool = true;
        for (keys) |k| {
            if (p.tag(k) != .int_v) all_int = false;
            if (p.tag(k) != .bool_v) all_bool = false;
        }
        if (all_int) {
            const ks: u32 = @intCast(self.values.items.len);
            for (keys) |k| {
                const iv = std.math.cast(i32, p.int_of(k)) orelse return error.Bail;
                try self.values.append(gpa, ir.int_value(iv));
            }
            try self.functions.append(gpa, .{
                .first = ef,
                .count = @intCast(keys.len),
                .keys = .{ .start = ks, .len = @intCast(keys.len) },
                .stride = stride,
            });
            return .{ .id = lid, .key_kind = any_int_kind };
        }
        if (all_bool) {
            const ks: u32 = @intCast(self.values.items.len);
            for (keys) |k| try self.values.append(gpa, @intFromBool(p.get(k).i != 0));
            try self.functions.append(gpa, .{
                .first = ef,
                .count = @intCast(keys.len),
                .keys = .{ .start = ks, .len = @intCast(keys.len) },
                .stride = stride,
            });
            return .{ .id = lid, .key_kind = .boolean };
        }
        try self.functions.append(gpa, .{
            .first = ef,
            .count = @intCast(keys.len),
            .key_base = 0,
            .stride = stride,
        });
        return .{ .id = lid, .key_kind = .{ .enum_vals = keys } };
    }

    fn try_register_fcn_entry(
        self: *LayoutTables,
        gpa: Allocator,
        pool: *const DomPool,
        p: *const value.ValuePool,
        f: @FieldType(DomKind, "function"),
        off: u16,
    ) Err!void {
        const ef = pool.scalar_field(f.elem, off, null) orelse return;
        const reg = self.register_fcn_layout(gpa, p, ef, f.keys, f.elem_bits) catch |err|
            switch (err) {
                error.Bail => return,
                error.OutOfMemory => return error.OutOfMemory,
            };
        try self.fcn_by_off.append(gpa, .{
            .off = off,
            .layout_id = reg.id,
            .key_kind = reg.key_kind,
        });
    }

    pub fn register_var(
        self: *LayoutTables,
        gpa: Allocator,
        pool: *const DomPool,
        p: *const value.ValuePool,
        root_dom: DomId,
        root_off: u16,
    ) Err!void {
        assert(root_dom < pool.nodes.items.len);
        assert(root_off < 512);
        const Item = struct { dom: DomId, off: u16 };
        var stack: std.ArrayList(Item) = .empty;
        defer stack.deinit(gpa);
        try stack.append(gpa, .{ .dom = root_dom, .off = root_off });
        while (stack.pop()) |it| {
            const node = pool.nodes.items[it.dom];
            switch (node.kind) {
                .sequence => |s| {
                    const ef = pool.scalar_field(s.elem, it.off + s.len_bits, null) orelse
                        return error.Bail;
                    const lid: u32 = @intCast(self.sequences.items.len);
                    try self.sequences.append(gpa, .{
                        .len = .{ .offset = it.off, .width = s.len_bits, .max_code = s.capacity },
                        .first = ef,
                        .capacity = s.capacity,
                        .stride = s.elem_bits,
                    });
                    try self.seq_by_off.append(gpa, .{ .off = it.off, .layout_id = lid });
                },
                .function => |f| {
                    try self.try_register_fcn_entry(gpa, pool, p, f, it.off);
                    for (0..f.keys.len) |ki| {
                        try stack.append(gpa, .{
                            .dom = f.elem,
                            .off = it.off + @as(u16, @intCast(ki)) * f.elem_bits,
                        });
                    }
                },
                .record => |fields| {
                    for (fields) |rf| {
                        try stack.append(gpa, .{ .dom = rf.dom, .off = it.off + rf.rel_off });
                    }
                },
                else => {},
            }
        }
    }
};

pub const any_int_kind: ValKind = .{
    .int = .{ .lo = std.math.minInt(i32), .hi = std.math.maxInt(i32) },
};

/// 64-bit sentinel strictly outside signed `i32` (`[-2^31, 2^31 - 1]`), `0..1`, and enum codes.
pub const non_i32_sentinel: u64 = @as(u64, 1) << 33;

pub fn union_int_range(a: ir.IntRange, b: ir.IntRange) ir.IntRange {
    assert(a.lo <= a.hi);
    assert(b.lo <= b.hi);
    return .{ .lo = @min(a.lo, b.lo), .hi = @max(a.hi, b.hi) };
}

pub fn branch_eval_hint(k: ?ValKind) ?ValKind {
    assert(k == null or @sizeOf(ValKind) <= 32);
    assert(any_int_kind.int.lo == std.math.minInt(i32));
    const v = k orelse return null;
    return if (v == .int) any_int_kind else v;
}

pub fn choose_branch_hint(outer: ?ValKind, inferred: ?ValKind) ?ValKind {
    assert(outer == null or @sizeOf(ValKind) <= 32);
    assert(inferred == null or @sizeOf(ValKind) <= 32);
    if (outer) |o| {
        if (inferred != null and inferred.? == .enum_vals and (o == .int or o == .boolean)) {
            return inferred;
        }
        return branch_eval_hint(o);
    }
    return branch_eval_hint(inferred);
}

pub fn extract_record_field(p: *const value.ValuePool, rec_val: Id, fname: intern.StrId) Err!Id {
    assert(rec_val != none);
    if (p.tag(rec_val) != .record) return error.Bail;
    const re = p.get(rec_val);
    assert(re.n > 0);
    for (0..re.n) |k| {
        if (p.kid(rec_val, @intCast(k)) == fname) return p.kid(rec_val, @intCast(re.n + k));
    }
    return error.Bail;
}

pub fn infer_slice_val_kind(gpa: Allocator, p: *value.ValuePool, vals: []const Id) Err!ValKind {
    assert(vals.len > 0);
    var all_int = true;
    var all_bool = true;
    var lo: i32 = std.math.maxInt(i32);
    var hi: i32 = std.math.minInt(i32);
    for (vals) |v| {
        const tg = p.tag(v);
        if (tg != .int_v) all_int = false else {
            const iv = std.math.cast(i32, p.int_of(v)) orelse return error.Bail;
            lo = @min(lo, iv);
            hi = @max(hi, iv);
        }
        if (tg != .bool_v) all_bool = false;
    }
    if (all_bool) return .boolean;
    if (all_int) return .{ .int = .{ .lo = lo, .hi = hi } };
    // Collect unique enum values preserving first-seen order
    var uniq: std.ArrayList(Id) = .empty;
    for (vals) |v| {
        var dup = false;
        for (uniq.items) |u| {
            if (p.value_eq(u, v) catch |err| return map_eval_err(err)) {
                dup = true;
                break;
            }
        }
        if (!dup) try uniq.append(gpa, v);
    }
    assert(uniq.items.len > 0);
    return .{ .enum_vals = uniq.items };
}

pub fn val_kind_card(vk: ValKind) ?u32 {
    assert(@sizeOf(ValKind) <= 32);
    const c: ?u32 = switch (vk) {
        .boolean => 2,
        .int => |r| blk: {
            const span = @as(i64, r.hi) - @as(i64, r.lo) + 1;
            if (span <= 0 or span > max_lut_prod) break :blk null;
            break :blk @intCast(span);
        },
        .enum_vals => |xs| if (xs.len > 0 and xs.len <= max_lut_prod) @intCast(xs.len) else null,
        .narrow_set => null,
    };
    assert(c == null or c.? > 0);
    return c;
}

pub fn append_u16(gpa: Allocator, src: []const u16, extra: u16) Allocator.Error![]const u16 {
    assert(src.len < 64);
    const out = try gpa.alloc(u16, src.len + 1);
    @memcpy(out[0..src.len], src);
    out[src.len] = extra;
    assert(out.len == src.len + 1);
    return out;
}

/// Priority bucket for symmetry-aware bit layout (lower bucket = LSB lane 0, higher = MSB lane):
/// quarantines expensive sequences and invariant scalars into low lanes so cheap fixed symmetric
/// fields fill the MSB lane for immediate early-reject in `compile_sym_canon`.
fn sym_var_priority(pool: *const DomPool, dom_id: DomId, width: u16) u32 {
    assert(dom_id < pool.nodes.items.len);
    assert(width <= 512);
    var stack: [64]DomId = undefined;
    var sp: usize = 1;
    stack[0] = dom_id;
    var has_seq = false;
    var has_wide = false;
    var has_sym_atom = false;
    var steps: u32 = 0;
    while (sp > 0 and steps < 256) : (steps += 1) {
        sp -= 1;
        const nd = pool.nodes.items[stack[sp]];
        switch (nd.kind) {
            .sequence => has_seq = true,
            .subset => {
                if (nd.bits > 32) has_wide = true else has_sym_atom = true;
            },
            .enumeration => has_sym_atom = true,
            .function => |f| {
                has_sym_atom = true;
                if (sp < stack.len) {
                    stack[sp] = f.elem;
                    sp += 1;
                }
            },
            .record => |fields| {
                for (fields) |rf| if (sp < stack.len) {
                    stack[sp] = rf.dom;
                    sp += 1;
                };
            },
            .boolean, .integer => {},
        }
    }
    const root_kind = pool.nodes.items[dom_id].kind;
    const bucket: u32 = if (has_seq)
        0
    else if (has_wide)
        1
    else if (!has_sym_atom)
        2
    else if ((root_kind == .enumeration or root_kind == .subset) and width <= 32)
        4
    else
        3;
    // Within bucket 3/4, place narrower fields higher so compact high-entropy fields top MSB.
    const sub: u32 = 512 - @as(u32, @min(width, 512));
    return (bucket << 16) | sub;
}

/// Reassigns `vars[vi].offset` for multi-lane `SYMMETRY` models without changing `vars` order.
pub fn assign_sym_aware_offsets(
    pool: *const DomPool,
    vars: []VarLayoutInfo,
    total_bits: u32,
) void {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    assert(total_bits > 64);
    var order: [64]usize = undefined;
    var prio: [64]u32 = undefined;
    for (vars, 0..) |v, vi| {
        order[vi] = vi;
        prio[vi] = sym_var_priority(pool, v.dom, v.width);
    }
    for (1..vars.len) |i| {
        const key_vi = order[i];
        const key_p = prio[key_vi];
        var j: usize = i;
        while (j > 0 and prio[order[j - 1]] > key_p) : (j -= 1) {
            order[j] = order[j - 1];
        }
        order[j] = key_vi;
    }
    var off: u32 = 0;
    for (order[0..vars.len]) |vi| {
        vars[vi].offset = @intCast(off);
        off += vars[vi].width;
    }
    assert(off == total_bits);
}

test "assign_sym_aware_offsets places sequences in LSB and cheap enums in MSB" {
    const testing = std.testing;
    var pool: DomPool = .{ .gpa = testing.allocator };
    defer pool.nodes.deinit(testing.allocator);
    const d_bool = try pool.add(.boolean);
    const d_int = try pool.add(.{ .integer = .{ .lo = 0, .hi = 3 } });
    const d_enum = try pool.add(.{ .enumeration = &.{ 1, 2, 3, 4 } });
    const d_seq = try pool.add(.{ .sequence = .{
        .elem = d_enum,
        .elem_bits = 2,
        .len_bits = 2,
        .capacity = 3,
    } });
    const d_fcn = try pool.add(.{ .function = .{
        .keys = &.{ 1, 2, 3 },
        .elem = d_bool,
        .elem_bits = 1,
    } });
    try pool.compute_bits();
    // Place variables in deliberately unfavorable order: enum first, seq last.
    var vars = [_]VarLayoutInfo{
        .{ .dom = d_enum, .offset = 0, .width = 2 },
        .{ .dom = d_int, .offset = 2, .width = 2 },
        .{ .dom = d_fcn, .offset = 4, .width = 3 },
        .{ .dom = d_seq, .offset = 7, .width = 64 },
    };
    assign_sym_aware_offsets(&pool, &vars, 71);
    // Sequence must land at offset 0 (LSB); invariant int next; fcn above; scalar enum at MSB.
    try testing.expectEqual(@as(u16, 0), vars[3].offset);
    try testing.expectEqual(@as(u16, 64), vars[1].offset);
    try testing.expectEqual(@as(u16, 66), vars[2].offset);
    try testing.expectEqual(@as(u16, 69), vars[0].offset);
}
