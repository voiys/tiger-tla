//! Reject-pattern invariant folding: expands junctions and quantifiers into mask paths.

const ast = @import("ast.zig");
const gpu_ir = @import("gpu_ir.zig");
const lower = @import("gpu_lower.zig");
const std = @import("std");
const value = @import("value.zig");

const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const WordVal = gpu_ir.WordVal;
const Err = lower.Err;
const Term = lower.Term;
const ExtCompiler = lower.ExtCompiler;
const FoldVal = ExtCompiler.FoldVal;

const PatCond = struct { term: Term, want: bool, next: ?*const PatCond = null };
const PatState = struct {
    mask: WordVal = gpu_ir.word_zero,
    val: WordVal = gpu_ir.word_zero,
};
const PatPath = struct { pending: ?*const PatCond, pat: PatState = .{} };

pub fn try_fold_reject_patterns(self: *ExtCompiler, root: Term) Err!?gpu_ir.GpuFastPred {
    assert(root.node < self.ctx.store.nodes.items.len);
    assert(self.pattern_masks.items.len == self.pattern_values.items.len);
    const start = self.pattern_masks.items.len;
    var ok = false;
    defer if (!ok) {
        self.pattern_masks.shrinkRetainingCapacity(start);
        self.pattern_values.shrinkRetainingCapacity(start);
    };
    var paths: std.ArrayList(PatPath) = .empty;
    defer paths.deinit(self.ctx.gpa);
    const init_c = try pat_push_cond(self, root, false, null);
    try paths.append(self.ctx.gpa, .{ .pending = init_c });
    var steps: u32 = 0;
    while (paths.pop()) |path| {
        steps += 1;
        if (steps > 2048 or self.pattern_masks.items.len - start > 256) return null;
        if (path.pending) |cond| {
            pat_step(self, cond, path.pat, &paths) catch |err| switch (err) {
                error.Bail => return null,
                error.OutOfMemory => return error.OutOfMemory,
            };
        } else {
            try self.pattern_masks.append(self.ctx.gpa, path.pat.mask);
            try self.pattern_values.append(self.ctx.gpa, path.pat.val);
        }
    }
    const count = self.pattern_masks.items.len - start;
    if (count == 0) return .{ .constant = true };
    if (count == 1) {
        return .{ .test_ = .{ .mask = .{
            .mask = self.pattern_masks.items[start],
            .value = self.pattern_values.items[start],
            .negate = true,
        } } };
    }
    ok = true;
    return .{ .reject_patterns = .{ .start = @intCast(start), .len = @intCast(count) } };
}

fn pat_push_cond(
    self: *ExtCompiler,
    t: Term,
    want: bool,
    next: ?*const PatCond,
) Allocator.Error!*const PatCond {
    assert(t.node < self.ctx.store.nodes.items.len);
    assert(t.env < self.ctx.env.cells.items.len);
    const item = try self.ctx.gpa.create(PatCond);
    item.* = .{ .term = t, .want = want, .next = next };
    return item;
}

const max_pat_paths: usize = 4096;

fn pat_push_path(
    self: *ExtCompiler,
    paths: *std.ArrayList(PatPath),
    item: PatPath,
) Err!void {
    assert(paths.items.len <= max_pat_paths);
    assert(self.pattern_masks.items.len == self.pattern_values.items.len);
    if (paths.items.len >= max_pat_paths) return error.Bail;
    try paths.append(self.ctx.gpa, item);
}

fn pat_bind_cartesian(
    self: *ExtCompiler,
    base: Term,
    names: []const ast.StrId,
    elems: []const Id,
    out: *std.ArrayList(Term),
) Err!void {
    assert(names.len > 0);
    assert(out.items.len <= 256);
    var acc: std.ArrayList(Term) = .empty;
    defer acc.deinit(self.ctx.gpa);
    var tmp: std.ArrayList(Term) = .empty;
    defer tmp.deinit(self.ctx.gpa);
    try acc.append(self.ctx.gpa, base);
    for (names) |nm| {
        tmp.clearRetainingCapacity();
        for (acc.items) |item| {
            for (elems) |el| {
                if (out.items.len + tmp.items.len >= 256) return error.Bail;
                const e = try self.ctx.emit_cell(item.env, nm, .val, el, 0);
                try tmp.append(self.ctx.gpa, .{ .node = item.node, .env = e });
            }
        }
        std.mem.swap(std.ArrayList(Term), &acc, &tmp);
    }
    try out.appendSlice(self.ctx.gpa, acc.items);
}

fn pat_bind_bound(
    self: *ExtCompiler,
    cur: *std.ArrayList(Term),
    next_list: *std.ArrayList(Term),
    outer: Term,
    b: ast.Bound,
) Err!void {
    assert(b.set_node != none);
    assert(cur.items.len <= 256);
    next_list.clearRetainingCapacity();
    const sv = (try self.ctx.eval_const(outer.with(b.set_node))) orelse return error.Bail;
    const elems = try self.ctx.enumerate_set(sv, 64);
    const names = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, b.names);
    for (cur.items) |base| {
        if (b.is_tuple) {
            for (elems) |el| {
                if (next_list.items.len >= 256) return error.Bail;
                try next_list.append(self.ctx.gpa, try self.ctx.bind_bound(base, b, el));
            }
        } else {
            try pat_bind_cartesian(self, base, names, elems, next_list);
        }
    }
    std.mem.swap(std.ArrayList(Term), cur, next_list);
}

fn pat_expand_quant(
    self: *ExtCompiler,
    t: Term,
    q: @FieldType(ast.Expr, "quant"),
) Err![]const Term {
    const bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds);
    assert(bounds.len > 0);
    assert(q.body < self.ctx.store.nodes.items.len);
    var cur: std.ArrayList(Term) = .empty;
    defer cur.deinit(self.ctx.gpa);
    var next_list: std.ArrayList(Term) = .empty;
    defer next_list.deinit(self.ctx.gpa);
    try cur.append(self.ctx.gpa, t.with(q.body));
    for (bounds) |b| {
        if (b.set_node == none) return error.Bail;
        try pat_bind_bound(self, &cur, &next_list, t, b);
    }
    return try self.ctx.gpa.dupe(Term, cur.items);
}

fn pat_junction(
    self: *ExtCompiler,
    paths: *std.ArrayList(PatPath),
    pat: PatState,
    next: ?*const PatCond,
    terms: []const Term,
    want: bool,
    is_all: bool,
) Err!void {
    assert(terms.len <= 256);
    assert(paths.items.len <= max_pat_paths);
    if (want == is_all) {
        var chain = next;
        var i = terms.len;
        while (i > 0) {
            i -= 1;
            chain = try pat_push_cond(self, terms[i], want, chain);
        }
        return pat_push_path(self, paths, .{ .pending = chain, .pat = pat });
    }
    for (terms) |tm| {
        const c = try pat_push_cond(self, tm, want, next);
        try pat_push_path(self, paths, .{ .pending = c, .pat = pat });
    }
}

fn pat_step(
    self: *ExtCompiler,
    cond: *const PatCond,
    pat: PatState,
    paths: *std.ArrayList(PatPath),
) Err!void {
    assert(cond.term.node < self.ctx.store.nodes.items.len);
    assert(paths.items.len <= max_pat_paths);
    const t = try self.ctx.expand(cond.term);
    const n = self.ctx.expr(t);
    if (n == .quant) {
        const terms = try pat_expand_quant(self, t, n.quant);
        return pat_junction(self, paths, pat, cond.next, terms, cond.want, n.quant.is_forall);
    }
    if (n == .op) {
        const xs = self.ctx.args(n.op.args);
        switch (n.op.kind) {
            .not_op => {
                const c = try pat_push_cond(self, t.with(xs[0]), !cond.want, cond.next);
                return pat_push_path(self, paths, .{ .pending = c, .pat = pat });
            },
            .and_op, .conj_list, .or_op, .disj_list => {
                if (xs.len > 256) return error.Bail;
                const terms = try self.ctx.gpa.alloc(Term, xs.len);
                for (xs, terms) |a, *dst| dst.* = t.with(a);
                const is_all = n.op.kind == .and_op or n.op.kind == .conj_list;
                return pat_junction(self, paths, pat, cond.next, terms, cond.want, is_all);
            },
            .imp => {
                const right = try pat_push_cond(self, t.with(xs[1]), cond.want, cond.next);
                if (cond.want) {
                    try pat_push_path(self, paths, .{ .pending = right, .pat = pat });
                }
                const left_next = if (cond.want) cond.next else right;
                const left = try pat_push_cond(self, t.with(xs[0]), !cond.want, left_next);
                return pat_push_path(self, paths, .{ .pending = left, .pat = pat });
            },
            else => {},
        }
    }
    try pat_leaf_merge(self, t, cond.want, cond.next, pat, paths);
}

fn pat_leaf_merge(
    self: *ExtCompiler,
    t: Term,
    want: bool,
    next: ?*const PatCond,
    pat: PatState,
    paths: *std.ArrayList(PatPath),
) Err!void {
    assert(t.node < self.ctx.store.nodes.items.len);
    assert(paths.items.len <= max_pat_paths);
    const save = self.ops.items.len;
    const save_tape = self.tape_start;
    const save_host = self.host_regions.items.len;
    const save_reason = self.decline_reason;
    defer {
        self.ops.shrinkRetainingCapacity(save);
        self.tape_start = save_tape;
        self.host_regions.shrinkRetainingCapacity(save_host);
        self.decline_reason = save_reason;
    }
    self.begin_tape();
    try self.compile_bool_expr(t);
    const ops = self.ops.items[save..];
    var stack: [16]FoldVal = undefined;
    var sp: u8 = 0;
    for (ops) |op| {
        if (!self.fold_gpu_op(op, &stack, &sp)) return error.Bail;
    }
    if (sp != 1) return error.Bail;
    if (stack[0] == .constant) {
        if (stack[0].constant > 1) return error.Bail;
        if ((stack[0].constant == 1) == want) {
            try pat_push_path(self, paths, .{ .pending = next, .pat = pat });
        }
        return;
    }
    var mt = ExtCompiler.fold_val_to_mask_test(self.word_kind, stack[0]) orelse return error.Bail;
    mt.negate = mt.negate != !want;
    try pat_apply_mask(self, mt, next, pat, paths);
}

fn pat_apply_mask(
    self: *ExtCompiler,
    mt: gpu_ir.GpuMaskTest,
    next: ?*const PatCond,
    pat: PatState,
    paths: *std.ArrayList(PatPath),
) Err!void {
    const wk = self.word_kind;
    assert(gpu_ir.word_eql(wk, gpu_ir.word_and(wk, mt.mask, mt.value), mt.value));
    assert(paths.items.len <= max_pat_paths);
    if (!mt.negate) {
        var gm = pat.mask;
        var gv = pat.val;
        if (ExtCompiler.fold_mask_into_guard(wk, &gm, &gv, mt) == .merged) {
            try pat_push_path(self, paths, .{
                .pending = next,
                .pat = .{ .mask = gm, .val = gv },
            });
        }
        return;
    }
    var prefix = pat;
    const total = gpu_ir.kind_bits(wk);
    var b: u32 = 0;
    while (b < total) : (b += 1) {
        if (!gpu_ir.word_test_bit(wk, mt.mask, b)) continue;
        const bm = gpu_ir.word_set_bit(wk, gpu_ir.word_zero, b);
        const bv = if (gpu_ir.word_test_bit(wk, mt.value, b)) bm else gpu_ir.word_zero;
        const flip_v = gpu_ir.word_and(wk, gpu_ir.word_not(wk, bv), bm);
        var alt_m = prefix.mask;
        var alt_v = prefix.val;
        const alt_mt: gpu_ir.GpuMaskTest = .{ .mask = bm, .value = flip_v };
        if (ExtCompiler.fold_mask_into_guard(wk, &alt_m, &alt_v, alt_mt) == .merged) {
            try pat_push_path(self, paths, .{
                .pending = next,
                .pat = .{ .mask = alt_m, .val = alt_v },
            });
        }
        const cur_mt: gpu_ir.GpuMaskTest = .{ .mask = bm, .value = bv };
        if (ExtCompiler.fold_mask_into_guard(wk, &prefix.mask, &prefix.val, cur_mt) != .merged) {
            break;
        }
    }
}
