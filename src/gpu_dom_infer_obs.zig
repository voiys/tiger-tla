//! Stage C observer shapes for `gpu_dom_infer.zig`: accumulates the shape of every value seen
//! during the bounded interpreter pre-run and computes packed-bit lower bounds.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const value = @import("value.zig");
const lower = @import("gpu_lower.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const Err = lower.Err;
const ExtCtx = lower.ExtCtx;
const DomId = lower.DomId;
const DomPool = lower.DomPool;
const RecFieldDom = lower.RecFieldDom;

pub const ObsRecField = struct {
    name: ast.StrId,
    shape: *ObsShape,
};

pub const ObsShape = union(enum) {
    empty,
    boolean,
    integer: struct { lo: i32, hi: i32 },
    enumeration: std.ArrayList(Id),
    subset: std.ArrayList(Id),
    record: []ObsRecField,
    function: struct { keys: []const Id, elem: *ObsShape },
    sequence: struct { elem: *ObsShape, max_len: u16 },
};

pub fn new_obs(gpa: Allocator) Allocator.Error!*ObsShape {
    const p = try gpa.create(ObsShape);
    p.* = .empty;
    assert(p.* == .empty);
    return p;
}

const ObsTask = struct {
    shape: *ObsShape,
    val: Id,
};

pub fn observe_val(ctx: ExtCtx, root_shape: *ObsShape, root_val: Id) Err!bool {
    assert(root_val != none);
    var work: std.ArrayList(ObsTask) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .shape = root_shape, .val = root_val });
    var steps: u32 = 0;
    var grew = false;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > 4096) return error.Bail;
        if (try observe_one(ctx, &work, task.shape, task.val)) grew = true;
    }
    assert(steps > 0);
    return grew;
}

fn promote_int_to_enum(ctx: ExtCtx, shape: *ObsShape, lo: i32, hi: i32, extra_val: Id) Err!void {
    assert(lo <= hi);
    assert(extra_val != none);
    const span: i64 = @as(i64, hi) - lo + 1;
    if (span <= 0 or span > 64) return error.Bail;
    var list: std.ArrayList(Id) = .empty;
    var iv: i64 = lo;
    while (iv <= hi) : (iv += 1) {
        const vid = ctx.env.pool.mk_int(iv) catch |err| return lower.map_eval_err(err);
        try list.append(ctx.gpa, vid);
    }
    try list.append(ctx.gpa, extra_val);
    shape.* = .{ .enumeration = list };
}

fn observe_one(ctx: ExtCtx, work: *std.ArrayList(ObsTask), shape: *ObsShape, val: Id) Err!bool {
    assert(val != none);
    const p = &ctx.env.pool;
    const tag = p.tag(val);
    if (shape.* == .empty) {
        try init_obs_shape(ctx, work, shape, val, tag);
        return true;
    }
    var grew = false;
    switch (shape.*) {
        .empty => unreachable,
        .boolean => if (tag != .bool_v) return error.Bail,
        .integer => |*r| {
            // Only untyped model values (`b == 0`) compare cleanly against ints in TLC;
            // mixing ints with strings or typed model values would throw `EvalFailed` on `=`.
            if (tag == .model_v and p.get(val).b == 0) {
                try promote_int_to_enum(ctx, shape, r.lo, r.hi, val);
                return true;
            }
            if (tag != .int_v) return error.Bail;
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            if (iv < r.lo or iv > r.hi) grew = true;
            r.lo = @min(r.lo, iv);
            r.hi = @max(r.hi, iv);
        },
        .enumeration => |*xs| {
            if ((try ctx.find_val(xs.items, val)) == null) {
                if (xs.items.len >= lower.max_items) return error.Bail;
                try xs.append(ctx.gpa, val);
                grew = true;
            }
        },
        .subset => |*xs| {
            if (!value.ValuePool.is_set_tag(tag)) return error.Bail;
            const elems = try ctx.enumerate_set(val, lower.max_subset_elems);
            for (elems) |el| {
                if ((try ctx.find_val(xs.items, el)) == null) {
                    if (xs.items.len >= lower.max_subset_elems) return error.Bail;
                    try xs.append(ctx.gpa, el);
                    grew = true;
                }
            }
        },
        .record => |fields| try observe_record_into(ctx, work, fields, val),
        .function => |f| try observe_fcn_into(ctx, work, f.keys, f.elem, val),
        .sequence => |*s| {
            if (s.max_len == 0 and s.elem.* == .empty and tag == .tuple and
                is_hetero_tuple(p, val))
            {
                const empty_tup = p.mk_tuple(&.{}) catch |err| return lower.map_eval_err(err);
                var list: std.ArrayList(Id) = .empty;
                try list.append(ctx.gpa, empty_tup);
                try list.append(ctx.gpa, val);
                shape.* = .{ .enumeration = list };
                return true;
            }
            const prev_len = s.max_len;
            try observe_seq_into(ctx, work, s.elem, &s.max_len, val);
            if (s.max_len > prev_len) grew = true;
        },
    }
    assert(val != none);
    return grew;
}

fn init_obs_shape(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    shape: *ObsShape,
    val: Id,
    tag: value.Tag,
) Err!void {
    assert(shape.* == .empty);
    const p = &ctx.env.pool;
    switch (tag) {
        .bool_v => shape.* = .boolean,
        .int_v => {
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            shape.* = .{ .integer = .{ .lo = iv, .hi = iv } };
        },
        .str_v, .model_v => {
            var list: std.ArrayList(Id) = .empty;
            try list.append(ctx.gpa, val);
            shape.* = .{ .enumeration = list };
        },
        .record => {
            const e = p.get(val);
            if (e.n == 0 or e.n > lower.max_items) return error.Bail;
            const fields = try ctx.gpa.alloc(ObsRecField, e.n);
            for (fields, 0..) |*f, i| {
                f.* = .{ .name = p.kid(val, @intCast(i)), .shape = try new_obs(ctx.gpa) };
                const kv = p.kid(val, @intCast(e.n + i));
                try work.append(ctx.gpa, .{ .shape = f.shape, .val = kv });
            }
            shape.* = .{ .record = fields };
        },
        .fcn => {
            const e = p.get(val);
            if (e.n == 0 or e.n > lower.max_items) return error.Bail;
            const keys = try ctx.gpa.alloc(Id, e.n);
            const elem = try new_obs(ctx.gpa);
            for (0..e.n) |i| {
                keys[i] = p.kid(val, @intCast(i));
                try work.append(ctx.gpa, .{ .shape = elem, .val = p.kid(val, @intCast(e.n + i)) });
            }
            shape.* = .{ .function = .{ .keys = keys, .elem = elem } };
        },
        .tuple => try init_obs_tuple(ctx, work, shape, val),
        else => {
            if (!value.ValuePool.is_set_tag(tag)) return error.Bail;
            var list: std.ArrayList(Id) = .empty;
            const elems = try ctx.enumerate_set(val, lower.max_subset_elems);
            try list.appendSlice(ctx.gpa, elems);
            shape.* = .{ .subset = list };
        },
    }
    assert(shape.* != .empty);
}

fn init_obs_tuple(ctx: ExtCtx, work: *std.ArrayList(ObsTask), shape: *ObsShape, val: Id) Err!void {
    const p = &ctx.env.pool;
    assert(shape.* == .empty);
    assert(p.tag(val) == .tuple);
    const e = p.get(val);
    if (is_hetero_tuple(p, val)) {
        var list: std.ArrayList(Id) = .empty;
        try list.append(ctx.gpa, val);
        shape.* = .{ .enumeration = list };
        return;
    }
    const elem = try new_obs(ctx.gpa);
    for (0..e.n) |i| {
        const kid = p.kid(val, @intCast(i));
        // Sequence elements cannot themselves pack as nested sequences; enumerate tuples up front.
        if (elem.* == .empty and p.tag(kid) == .tuple) {
            elem.* = .{ .enumeration = .empty };
        }
        try work.append(ctx.gpa, .{ .shape = elem, .val = kid });
    }
    shape.* = .{ .sequence = .{ .elem = elem, .max_len = @intCast(e.n) } };
}

fn is_hetero_tuple(p: *const value.ValuePool, val: Id) bool {
    assert(p.tag(val) == .tuple);
    const e = p.get(val);
    if (e.n < 2) return false;
    const t0 = p.tag(p.kid(val, 0));
    for (1..e.n) |i| {
        if (p.tag(p.kid(val, @intCast(i))) != t0) return true;
    }
    assert(e.n >= 2);
    return false;
}

fn observe_record_into(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    fields: []ObsRecField,
    val: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(fields.len > 0);
    if (p.tag(val) != .record) return error.Bail;
    const e = p.get(val);
    if (e.n != fields.len) return error.Bail;
    for (fields, 0..) |f, i| {
        if (p.kid(val, @intCast(i)) != f.name) return error.Bail;
        try work.append(ctx.gpa, .{ .shape = f.shape, .val = p.kid(val, @intCast(e.n + i)) });
    }
    assert(e.n == fields.len);
}

fn observe_fcn_into(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    keys: []const Id,
    elem: *ObsShape,
    val: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(keys.len > 0);
    assert(val != none);
    if (p.tag(val) == .fcn) {
        const e = p.get(val);
        if (e.n != keys.len) return error.Bail;
        for (keys, 0..) |k, i| {
            const eq = p.value_eq(p.kid(val, @intCast(i)), k) catch |err|
                return lower.map_eval_err(err);
            if (!eq) return error.Bail;
            try work.append(ctx.gpa, .{ .shape = elem, .val = p.kid(val, @intCast(e.n + i)) });
        }
        return;
    }
    if (p.tag(val) == .tuple) {
        const e = p.get(val);
        if (e.n != keys.len) return error.Bail;
        for (0..e.n) |i| {
            try work.append(ctx.gpa, .{ .shape = elem, .val = p.kid(val, @intCast(i)) });
        }
        return;
    }
    return error.Bail;
}

fn observe_seq_into(
    ctx: ExtCtx,
    work: *std.ArrayList(ObsTask),
    elem: *ObsShape,
    max_len: *u16,
    val: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(val != none);
    if (p.tag(val) != .tuple) return error.Bail;
    const e = p.get(val);
    if (e.n > 64) return error.Bail;
    if (e.n > max_len.*) max_len.* = @intCast(e.n);
    for (0..e.n) |i| {
        const kid = p.kid(val, @intCast(i));
        if (elem.* == .empty and p.tag(kid) == .tuple) {
            elem.* = .{ .enumeration = .empty };
        } else if (elem.* == .sequence) {
            return error.Bail;
        }
        try work.append(ctx.gpa, .{ .shape = elem, .val = kid });
    }
    assert(max_len.* <= 64);
}

fn bit_width_lb(max_code: u64) u32 {
    assert(max_code < std.math.maxInt(u64));
    const w: u32 = if (max_code == 0) 0 else @intCast(64 - @clz(max_code));
    assert(w <= 64);
    return w;
}

/// Returns strict lower bound on packed bits for `root`, or `null` if shape is not GPU-lowerable
/// (e.g. a sequence whose element is composite or a wide subset > 64 elements).
pub fn obs_min_bits(root: *const ObsShape) ?u32 {
    const Item = struct { shape: *const ObsShape, mult: u32 };
    var stack: [64]Item = undefined;
    var sp: usize = 1;
    stack[0] = .{ .shape = root, .mult = 1 };
    var total: u32 = 0;
    while (sp > 0) {
        sp -= 1;
        const cur = stack[sp];
        assert(cur.mult > 0);
        assert(sp < stack.len);
        switch (cur.shape.*) {
            .empty => {},
            .boolean => total +|= cur.mult,
            .integer => |r| {
                const span: u64 = @intCast(@as(i64, r.hi) - r.lo);
                total +|= cur.mult *| bit_width_lb(span);
            },
            .enumeration => |xs| if (xs.items.len > 1) {
                total +|= cur.mult *| bit_width_lb(xs.items.len - 1);
            },
            .subset => |xs| total +|= cur.mult *| @as(u32, @intCast(xs.items.len)),
            .record => |fields| for (fields) |rf| if (sp < stack.len) {
                stack[sp] = .{ .shape = rf.shape, .mult = cur.mult };
                sp += 1;
            },
            .function => |f| if (sp < stack.len) {
                stack[sp] = .{
                    .shape = f.elem,
                    .mult = cur.mult *| @as(u32, @intCast(f.keys.len)),
                };
                sp += 1;
            },
            .sequence => |s| {
                switch (s.elem.*) {
                    .record, .function => return null,
                    .subset => |xs| if (xs.items.len > 64) return null,
                    else => {},
                }
                const cap = @max(s.max_len, 1);
                total +|= cur.mult *| bit_width_lb(cap);
                if (s.max_len > 0 and sp < stack.len) {
                    stack[sp] = .{ .shape = s.elem, .mult = cur.mult *| s.max_len };
                    sp += 1;
                }
            },
        }
    }
    assert(sp == 0);
    return total;
}

const SeqLenItem = struct { dom: DomId, val: Id };

/// Fixed work stack for `observe_seq_len_into`; pushes past capacity are dropped (the matching
/// sub-values are simply not observed, which only lowers the observed length lower bound).
const SeqLenStack = struct {
    items: [64]SeqLenItem = undefined,
    len: usize = 0,

    fn push(self: *SeqLenStack, item: SeqLenItem) void {
        assert(item.val != none);
        assert(self.len <= self.items.len);
        if (self.len < self.items.len) {
            self.items[self.len] = item;
            self.len += 1;
        }
    }
};

pub fn observe_seq_len_into(
    ctx: ExtCtx,
    pool: *const DomPool,
    root_dom: DomId,
    root_val: Id,
    max_len: *u16,
) Err!bool {
    assert(root_dom < pool.nodes.items.len);
    assert(root_val != none);
    const p = &ctx.env.pool;
    var work: SeqLenStack = .{};
    work.push(.{ .dom = root_dom, .val = root_val });
    var grew = false;
    while (work.len > 0) {
        work.len -= 1;
        const cur = work.items[work.len];
        switch (pool.nodes.items[cur.dom].kind) {
            .sequence => {
                if (p.tag(cur.val) != .tuple) return error.Bail;
                const n = p.get(cur.val).n;
                if (n > 64) return error.Bail;
                if (n > max_len.*) {
                    max_len.* = @intCast(n);
                    grew = true;
                }
            },
            .function => |f| try push_seq_len_fcn(p, &work, f.elem, cur.val),
            .record => |fields| try push_seq_len_record(p, &work, fields, cur.val),
            else => {},
        }
    }
    return grew;
}

fn push_seq_len_fcn(
    p: *const value.ValuePool,
    work: *SeqLenStack,
    elem: DomId,
    val: Id,
) Err!void {
    assert(val != none);
    assert(work.len < work.items.len);
    const tag = p.tag(val);
    const e = p.get(val);
    if (tag == .fcn) {
        for (0..e.n) |i| work.push(.{ .dom = elem, .val = p.kid(val, @intCast(e.n + i)) });
    } else if (tag == .tuple) {
        for (0..e.n) |i| work.push(.{ .dom = elem, .val = p.kid(val, @intCast(i)) });
    } else return error.Bail;
}

fn push_seq_len_record(
    p: *const value.ValuePool,
    work: *SeqLenStack,
    fields: []const RecFieldDom,
    val: Id,
) Err!void {
    assert(val != none);
    assert(work.len < work.items.len);
    if (p.tag(val) != .record) return error.Bail;
    const e = p.get(val);
    for (fields) |rf| {
        for (0..e.n) |k| {
            if (p.kid(val, @intCast(k)) != rf.name) continue;
            work.push(.{ .dom = rf.dom, .val = p.kid(val, @intCast(e.n + k)) });
            break;
        }
    }
}
