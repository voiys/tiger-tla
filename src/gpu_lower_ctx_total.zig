//! Totality and bounded-union checks for CoreIR constant projection.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Zero recursion.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const ctx_mod = @import("gpu_lower_ctx.zig");
const ExtCtx = ctx_mod.ExtCtx;
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const max_const_steps = lower.max_const_steps;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const Err = lower_types.Err;
const Term = lower_types.Term;
const max_work = lower_types.max_work;
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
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
    if (fe == .fcn_def and fe.fcn_def.rec_sym == none and fe.fcn_def.set_expr != none) {
        const fd = fe.fcn_def;
        const dom_v = (ctx.eval_const(fcn_t.with(fd.set_expr)) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return false,
        }) orelse return false;
        const keys = ctx.enumerate_set(dom_v, max_items) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return false,
        };
        if ((try ctx.find_val(keys, arg_v)) == null) return false;
        const b: lower_types.CoreBound = .{ .sym = fd.sym, .set_node = fd.set_expr };
        for (keys) |k| {
            const bt = ctx.bind_bound(fcn_t, b, k) catch |e| switch (e) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => return false,
            };
            try work.append(ctx.gpa, .{ .t = bt.with(fd.body), .depth = depth - 1 });
        }
        return true;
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

const max_stack_cells: usize = 64;

const VisCells = struct {
    buf: [max_stack_cells]u32 = undefined,
    list: std.ArrayList(u32) = .empty,
    len: usize = 0,
    has_thunk: bool = false,
    use_heap: bool = false,

    fn slice(self: *const @This()) []const u32 {
        return if (self.use_heap) self.list.items else self.buf[0..self.len];
    }
};

fn collect_visible_cells(self: ExtCtx, ea: Allocator, env: u32, out: *VisCells) Err!void {
    assert(env < self.cells.items.len);
    assert(self.cells.items[0].kind == .root);
    out.* = .{};
    var seen_buf: [max_stack_cells]SymId = undefined;
    var seen_len: usize = 0;
    var seen_heap: std.AutoHashMapUnmanaged(SymId, void) = .empty;
    var cur = env;
    var hops: u32 = 0;
    while (cur != none and self.cells.items[cur].kind != .root) : (hops += 1) {
        if (hops >= max_work) return error.Bail;
        const c = self.cells.items[cur];
        assert(c.next < cur);
        const ci = cur;
        cur = c.next;
        if (c.sym == none) continue;
        if (!out.use_heap) {
            var dup = false;
            for (seen_buf[0..seen_len]) |s| {
                if (s == c.sym) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            if (seen_len < max_stack_cells) {
                seen_buf[seen_len] = c.sym;
                seen_len += 1;
                out.buf[out.len] = ci;
                out.len += 1;
                if (c.kind == .thunk) out.has_thunk = true;
                continue;
            }
            out.use_heap = true;
            try out.list.appendSlice(ea, out.buf[0..out.len]);
            for (seen_buf[0..seen_len]) |s| try seen_heap.put(ea, s, {});
        }
        const gop = try seen_heap.getOrPut(ea, c.sym);
        if (!gop.found_existing) {
            try out.list.append(ea, ci);
            if (c.kind == .thunk) out.has_thunk = true;
        }
    }
}

fn gather_visible_binds(
    self: ExtCtx,
    ea: Allocator,
    env: u32,
    cache: *const std.AutoHashMapUnmanaged(u32, ?Id),
    out: *std.ArrayList(core_eval.InitBind),
) Err!void {
    assert(env < self.cells.items.len);
    out.clearRetainingCapacity();
    var vis: VisCells = undefined;
    try collect_visible_cells(self, ea, env, &vis);
    for (vis.slice()) |ci| {
        const c = self.cells.items[ci];
        const mv: ?Id = switch (c.kind) {
            .val => c.a,
            .thunk => cache.get(ci) orelse null,
            else => null,
        };
        if (mv) |v| try out.append(ea, .{ .sym = c.sym, .val = v });
    }
}

const ThunkFrame = struct { ci: u32, done: bool };

fn push_env_thunks(
    self: ExtCtx,
    ea: Allocator,
    env: u32,
    cache: *const std.AutoHashMapUnmanaged(u32, ?Id),
    stk: *std.ArrayList(ThunkFrame),
) Err!void {
    assert(env < self.cells.items.len);
    var vis: VisCells = undefined;
    try collect_visible_cells(self, ea, env, &vis);
    if (!vis.has_thunk) return;
    for (vis.slice()) |ci| {
        if (self.cells.items[ci].kind == .thunk and !cache.contains(ci)) {
            try stk.append(ea, .{ .ci = ci, .done = false });
        }
    }
}

fn collect_eval_binds(
    self: ExtCtx,
    ea: Allocator,
    env: u32,
    out: *std.ArrayList(core_eval.InitBind),
) Err!void {
    assert(env < self.cells.items.len);
    var vis: VisCells = undefined;
    try collect_visible_cells(self, ea, env, &vis);
    if (!vis.has_thunk) {
        out.clearRetainingCapacity();
        for (vis.slice()) |ci| {
            const c = self.cells.items[ci];
            if (c.kind == .val) try out.append(ea, .{ .sym = c.sym, .val = c.a });
        }
        return;
    }
    const cache = self.thunk_const_cache;
    var stk: std.ArrayList(ThunkFrame) = .empty;
    for (vis.slice()) |ci| {
        if (self.cells.items[ci].kind == .thunk and !cache.contains(ci)) {
            try stk.append(ea, .{ .ci = ci, .done = false });
        }
    }
    var tmp: std.ArrayList(core_eval.InitBind) = .empty;
    const ir = &self.model.ir;
    var steps: u32 = 0;
    while (stk.pop()) |fr| : (steps += 1) {
        if (steps >= 512) return error.Bail;
        if (cache.contains(fr.ci)) continue;
        const c = self.cells.items[fr.ci];
        if (ir.meta[c.a].flags.level >= 1 and
            has_strict_state_var(self, .{ .node = c.a, .env = c.b }))
        {
            try cache.put(self.pool_gpa, fr.ci, null);
            continue;
        }
        if (!fr.done) {
            try stk.append(ea, .{ .ci = fr.ci, .done = true });
            try push_env_thunks(self, ea, c.b, cache, &stk);
            continue;
        }
        try gather_visible_binds(self, ea, c.b, cache, &tmp);
        try cache.put(self.pool_gpa, fr.ci, try run_core_eval(self, ea, c.a, tmp.items));
    }
    out.clearRetainingCapacity();
    for (vis.slice()) |ci| {
        const c = self.cells.items[ci];
        const mv: ?Id = switch (c.kind) {
            .val => c.a,
            .thunk => cache.get(ci) orelse null,
            else => null,
        };
        if (mv) |v| try out.append(ea, .{ .sym = c.sym, .val = v });
    }
}

fn run_core_eval(
    self: ExtCtx,
    ea: Allocator,
    root: ExprId,
    binds: []const core_eval.InitBind,
) Err!?Id {
    assert(root < self.model.ir.tags.len);
    assert(self.pool.consistent());
    const mark = self.pool.push_scratch_mark();
    defer {
        self.pool.rewind_scratch(mark);
        self.pool.pop_scratch_mark(mark);
    }
    self.std_ctx.assert_failed = false;
    const out = core_eval.eval_expr_with_binds(
        ea,
        self.model,
        self.pool,
        self.std_ctx,
        root,
        null,
        null,
        binds,
        .{ .step_budget = max_const_steps },
    ) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        error.MayErrorSoundnessViolation => return error.Bail,
    };
    return switch (out) {
        .ok => |v| blk: {
            if (value.ValuePool.is_scratch(v)) {
                const prom = self.pool.promote_preserve_derived(v) catch |err|
                    return map_eval_err(err);
                break :blk prom;
            }
            break :blk v;
        },
        .err => null,
    };
}

fn push_strict_term(stk: *[32]Term, sp: *usize, tm: Term) void {
    if (sp.* < stk.len) {
        stk[sp.*] = tm;
        sp.* += 1;
    }
}

fn push_strict_op(ir: *const core_ir.CoreIr, cur: Term, stk: *[32]Term, sp: *usize) void {
    const e = cur.node;
    const args = ir.ids_slice(ir.b[e], ir.c[e]);
    switch (ir.op_of(e)) {
        .and_, .or_, .imp => if (args.len > 0) push_strict_term(stk, sp, cur.with(args[0])),
        .box_act, .angle_act, .enabled, .always, .eventually, .leads_to, .wf, .sf, .cdot => {},
        else => for (args) |a| push_strict_term(stk, sp, cur.with(a)),
    }
}

fn has_strict_state_var(self: ExtCtx, root: Term) bool {
    const ir = &self.model.ir;
    var stk: [32]Term = undefined;
    var sp: usize = 1;
    stk[0] = root;
    var steps: u32 = 0;
    var hops: u8 = 0;
    while (sp > 0 and steps < 32) : (steps += 1) {
        sp -= 1;
        const cur = stk[sp];
        const e = cur.node;
        switch (ir.tags[e]) {
            .state_var => return true,
            .if_expr => push_strict_term(&stk, &sp, cur.with(ir.a[e])),
            .let_bind => push_strict_term(&stk, &sp, cur.with(ir.c[e])),
            .local_ref => if (hops < 8) {
                if (self.lookup_local(cur, ir.a[e])) |ci| {
                    const c = self.cells.items[ci];
                    if (c.kind == .thunk) {
                        hops += 1;
                        push_strict_term(&stk, &sp, .{ .node = c.a, .env = c.b });
                    }
                }
            },
            .op_call => {
                for (ir.ids_slice(ir.b[e], ir.c[e])) |a| push_strict_term(&stk, &sp, cur.with(a));
                const sinfo = ir.syms[ir.a[e]];
                if (hops < 8 and sinfo.def_idx != none and sinfo.def_idx < self.model.defs.len) {
                    const def = self.model.defs[sinfo.def_idx];
                    if (def.level >= 1 and !def.is_recursive and def.body != none) {
                        hops += 1;
                        push_strict_term(&stk, &sp, .{ .node = def.body, .env = 0 });
                    }
                }
            },
            .field_get, .tuple_proj => push_strict_term(&stk, &sp, cur.with(ir.a[e])),
            .fcn_apply => {
                push_strict_term(&stk, &sp, cur.with(ir.a[e]));
                for (ir.ids_slice(ir.b[e], ir.c[e])) |a| push_strict_term(&stk, &sp, cur.with(a));
            },
            .quant_all, .quant_ex, .set_filter, .set_map, .choose => push_strict_term(
                &stk,
                &sp,
                cur.with(ir.b[e]),
            ),
            .fcn_def => push_strict_term(&stk, &sp, cur.with(ir.fcn_defs[ir.a[e]].set_expr)),
            .except_one => push_strict_term(&stk, &sp, cur.with(ir.except_steps[ir.a[e]].base)),
            .record, .record_set => {
                for (ir.fields_slice(ir.a[e], ir.b[e])) |f| {
                    push_strict_term(&stk, &sp, cur.with(f.expr));
                }
            },
            .op => push_strict_op(ir, cur, &stk, &sp),
            else => {},
        }
    }
    return false;
}

pub fn eval_const(self: ExtCtx, t: Term) Err!?Id {
    const ir = &self.model.ir;
    assert(t.node < ir.tags.len);
    assert(t.env < self.cells.items.len);
    switch (ir.tags[t.node]) {
        .state_var => return null,
        .bool_lit => return self.pool.mk_bool(ir.a[t.node] != 0),
        .int_lit => return try self.mk_int(ir.int_lit_val(t.node)),
        .str_lit => return self.pool.mk_str(ir.a[t.node]) catch |err| return map_eval_err(err),
        .const_val => return try self.const_val(ir.a[t.node]),
        .local_ref => {
            const ci = self.lookup_local(t, ir.a[t.node]) orelse return null;
            const c = self.cells.items[ci];
            if (c.kind == .val) return c.a;
        },
        else => {},
    }
    if (ir.meta[t.node].flags.level >= 1 and has_strict_state_var(self, t)) return null;
    const is_closed = self.cells.items[t.env].kind == .root or ir.meta[t.node].flags.closed;
    if (is_closed) {
        const st = self.closed_const_state[t.node];
        if (st == 1) return null;
        if (st == 2) return self.closed_const_cache[t.node];
        defer _ = self.eval_arena.reset(.retain_capacity);
        const res = try run_core_eval(self, self.eval_arena.allocator(), t.node, &.{});
        self.closed_const_state[t.node] = if (res == null) 1 else 2;
        if (res) |v| self.closed_const_cache[t.node] = v;
        return res;
    }
    const key: u64 = (@as(u64, t.env) << 32) | t.node;
    if (self.term_const_cache.get(key)) |cached| return cached;
    defer _ = self.eval_arena.reset(.retain_capacity);
    const ea = self.eval_arena.allocator();
    var binds: std.ArrayList(core_eval.InitBind) = .empty;
    try collect_eval_binds(self, ea, t.env, &binds);
    const res = try run_core_eval(self, ea, t.node, binds.items);
    try self.term_const_cache.put(self.pool_gpa, key, res);
    return res;
}
