//! Totality and bounded-union checks for CoreIR constant projection.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const core_ir = @import("core_ir.zig");
const ctx_mod = @import("gpu_lower_ctx.zig");
const ExtCtx = ctx_mod.ExtCtx;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const Err = lower_types.Err;
const Term = lower_types.Term;
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const StrId = intern.StrId;
const Id = value.ValueId;
const none = intern.invalid_id;

const TotalItem = struct { t: Term, depth: u8 };

/// True when evaluating `root` cannot fail at runtime, so projecting away `root` preserves
/// TLC evaluation errors. Explicit worklist bounded by `max_items`.
pub fn term_is_total(ctx: ExtCtx, root: Term, depth: u8) Err!bool {
    assert(root.node < ctx.model.ir.tags.len);
    assert(root.env < ctx.cells.items.len);
    var work: std.ArrayList(TotalItem) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .t = root, .depth = depth });
    var steps: u32 = 0;
    while (work.pop()) |it| {
        steps += 1;
        if (steps > max_items) return false;
        if (!try term_total_step(ctx, it, &work)) return false;
    }
    assert(steps > 0);
    return true;
}

fn term_total_step(ctx: ExtCtx, it: TotalItem, work: *std.ArrayList(TotalItem)) Err!bool {
    assert(it.t.node < ctx.model.ir.tags.len);
    assert(it.t.env < ctx.cells.items.len);
    if (it.depth == 0) return false;
    const t = ctx.expand_shallow(it.t) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    switch (ctx.expr(t)) {
        .bool_lit, .str_lit, .const_val => return true,
        .int_lit => |x| return x >= value.tlc_int_min and x <= value.tlc_int_max,
        .state_var => |sv| return !sv.primed,
        .local_ref => |sym| {
            const ci = ctx.lookup_local(t, sym) orelse return false;
            if (ctx.cells.items[ci].kind == .val) return true;
        },
        .record => |fs| {
            for (fs) |f| try work.append(ctx.gpa, .{ .t = t.with(f.expr), .depth = it.depth - 1 });
            return true;
        },
        .op => |o| {
            if (o.kind == .tuple or (o.kind == .set_enum and o.args.len <= 1)) {
                for (o.args) |x| {
                    try work.append(ctx.gpa, .{ .t = t.with(x), .depth = it.depth - 1 });
                }
                return true;
            }
        },
        .fcn_apply => |fa| {
            if (try fcn_apply_is_total(ctx, t, fa.fcn, fa.args, it.depth, work)) return true;
        },
        .field_get => |fg| {
            const rec_t = ctx.expand_shallow(t.with(fg.rec)) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => return false,
            };
            const rn = ctx.expr(rec_t);
            if (rn == .record and
                try rec_fields_total(ctx, rec_t, rn.record, fg.field, it.depth, work))
            {
                return true;
            }
        },
        .trap => return false,
        else => {},
    }
    const cv = ctx.eval_const(t) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    return cv != null;
}

fn rec_fields_total(
    ctx: ExtCtx,
    rec_t: Term,
    fs: []const core_ir.CoreField,
    want: StrId,
    depth: u8,
    work: *std.ArrayList(TotalItem),
) Err!bool {
    assert(depth > 0);
    assert(want < ctx.strings.count());
    var found = false;
    for (fs) |f| {
        if (f.name == want) found = true;
        try work.append(ctx.gpa, .{ .t = rec_t.with(f.expr), .depth = depth - 1 });
    }
    return found;
}

fn fcn_apply_is_total(
    ctx: ExtCtx,
    t: Term,
    fcn: ExprId,
    fargs: []const ExprId,
    depth: u8,
    work: *std.ArrayList(TotalItem),
) Err!bool {
    assert(depth > 0);
    assert(t.env < ctx.cells.items.len);
    if (fargs.len != 1) return false;
    const arg_v = (ctx.eval_const(t.with(fargs[0])) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    }) orelse return false;
    const fcn_t = ctx.expand_shallow(t.with(fcn)) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Bail => return false,
    };
    const fe = ctx.expr(fcn_t);
    if (fe == .op and fe.op.kind == .tuple and ctx.pool.tag(arg_v) == .int_v) {
        const k = ctx.pool.int_of(arg_v);
        if (k < 1 or @as(u64, @intCast(k)) > fe.op.args.len) return false;
        for (fe.op.args) |el| {
            try work.append(ctx.gpa, .{ .t = fcn_t.with(el), .depth = depth - 1 });
        }
        return true;
    }
    if (fe == .record and ctx.pool.tag(arg_v) == .str_v) {
        return rec_fields_total(ctx, fcn_t, fe.record, ctx.pool.get(arg_v).a, depth, work);
    }
    return false;
}

pub fn check_union_kids_bounded(ctx: ExtCtx, id: Id, limit: u32) Err!void {
    const p = ctx.pool;
    assert(id != none);
    assert(limit > 0);
    assert(limit <= max_items);
    var stack: [32]Id = undefined;
    var sp: usize = 1;
    stack[0] = id;
    var steps: u32 = 0;
    while (sp > 0) {
        steps += 1;
        if (steps > 256) return error.Bail;
        sp -= 1;
        const cur = stack[sp];
        if (!p.is_set(cur) or !p.enumerable(cur)) return error.Bail;
        const ce = p.get(cur);
        if (ce.tag == .union_set) {
            if (sp + ce.n > stack.len and ce.n > limit) return error.Bail;
            for (0..ce.n) |i| {
                const kv = p.kid(cur, @intCast(i));
                const kt = p.tag(kv);
                if (kt == .union_set or kt == .cup) {
                    if (sp >= stack.len) return error.Bail;
                    stack[sp] = kv;
                    sp += 1;
                } else {
                    if (!p.is_set(kv) or !p.enumerable(kv)) return error.Bail;
                    const ks = p.set_size(kv) catch |err| return map_eval_err(err);
                    if (ks < 0 or ks > limit) return error.Bail;
                }
            }
        } else if (ce.tag == .cup) {
            if (sp + 2 > stack.len) return error.Bail;
            stack[sp] = ce.a;
            stack[sp + 1] = ce.b;
            sp += 2;
        } else {
            const ks = p.set_size(cur) catch |err| return map_eval_err(err);
            if (ks < 0 or ks > limit) return error.Bail;
        }
    }
}
