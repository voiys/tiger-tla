//! Stage C observer shapes for `gpu_dom_infer.zig`: accumulates the shape of every value seen
//! during the bounded interpreter pre-run and computes packed-bit lower bounds.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lower = @import("gpu_lower.zig");
const value = @import("value.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const Err = lower.Err;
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

/// Deep-clones a slice of `ObsShape` trees into `dst_gpa` (typically a scratch arena)
/// using an explicit bounded work stack (zero recursion) so the caller's live shapes
/// are never mutated or tied to scratch allocations.
pub fn clone_obs_slice(dst_gpa: Allocator, src: []const *ObsShape) Err![]*ObsShape {
    assert(src.len > 0);
    assert(src.len <= 64);
    const out = try dst_gpa.alloc(*ObsShape, src.len);
    for (src, out) |s, *d| d.* = try clone_obs(dst_gpa, s);
    return out;
}

const CloneTask = struct { src: *const ObsShape, dst: *ObsShape };

fn clone_obs(dst_gpa: Allocator, root: *const ObsShape) Err!*ObsShape {
    const out = try new_obs(dst_gpa);
    var work: std.ArrayList(CloneTask) = .empty;
    defer work.deinit(dst_gpa);
    try work.append(dst_gpa, .{ .src = root, .dst = out });
    var steps: u32 = 0;
    while (work.pop()) |t| {
        steps += 1;
        if (steps > 4096) return error.Bail;
        try clone_obs_one(dst_gpa, &work, t.src, t.dst);
    }
    assert(steps > 0);
    return out;
}

fn clone_obs_one(
    dst_gpa: Allocator,
    work: *std.ArrayList(CloneTask),
    src: *const ObsShape,
    dst: *ObsShape,
) Err!void {
    assert(dst.* == .empty);
    switch (src.*) {
        .empty => dst.* = .empty,
        .boolean => dst.* = .boolean,
        .integer => |r| dst.* = .{ .integer = r },
        .enumeration => |xs| {
            var list: std.ArrayList(Id) = .empty;
            try list.appendSlice(dst_gpa, xs.items);
            dst.* = .{ .enumeration = list };
        },
        .subset => |xs| {
            var list: std.ArrayList(Id) = .empty;
            try list.appendSlice(dst_gpa, xs.items);
            dst.* = .{ .subset = list };
        },
        .record => |fields| {
            const copy = try dst_gpa.alloc(ObsRecField, fields.len);
            for (fields, copy) |sf, *df| {
                df.* = .{ .name = sf.name, .shape = try new_obs(dst_gpa) };
                try work.append(dst_gpa, .{ .src = sf.shape, .dst = df.shape });
            }
            dst.* = .{ .record = copy };
        },
        .function => |f| {
            const keys = try dst_gpa.alloc(Id, f.keys.len);
            @memcpy(keys, f.keys);
            const elem = try new_obs(dst_gpa);
            try work.append(dst_gpa, .{ .src = f.elem, .dst = elem });
            dst.* = .{ .function = .{ .keys = keys, .elem = elem } };
        },
        .sequence => |s| {
            const elem = try new_obs(dst_gpa);
            try work.append(dst_gpa, .{ .src = s.elem, .dst = elem });
            dst.* = .{ .sequence = .{ .elem = elem, .max_len = s.max_len } };
        },
    }
}

const max_obs_nodes: usize = 4096;
pub const PromoteObsError = value.Error || error{Bail};

/// Promotes any scratch `ValueId` retained inside an `ObsShape` tree (zero recursion)
/// so observed shapes remain valid across `Frontier.advance()` arena swaps.
pub fn promote_obs_ids(
    env_pool: *value.ValuePool,
    scratch_gpa: Allocator,
    root: *ObsShape,
) PromoteObsError!void {
    var stack: std.ArrayListUnmanaged(*ObsShape) = .empty;
    defer stack.deinit(scratch_gpa);
    try stack.append(scratch_gpa, root);
    var visited: usize = 0;
    while (stack.pop()) |cur| {
        visited += 1;
        if (visited > max_obs_nodes) return error.Bail;
        switch (cur.*) {
            .empty, .boolean, .integer => {},
            .enumeration => |*xs| try promote_id_slice(env_pool, xs.items),
            .subset => |*xs| try promote_id_slice(env_pool, xs.items),
            .record => |fields| {
                if (fields.len > max_obs_nodes - stack.items.len) return error.Bail;
                for (fields) |rf| try stack.append(scratch_gpa, rf.shape);
            },
            .function => |f| {
                try promote_id_slice(env_pool, @constCast(f.keys));
                if (stack.items.len >= max_obs_nodes) return error.Bail;
                try stack.append(scratch_gpa, f.elem);
            },
            .sequence => |s| {
                if (stack.items.len >= max_obs_nodes) return error.Bail;
                try stack.append(scratch_gpa, s.elem);
            },
        }
    }
    assert(visited > 0);
}

fn promote_id_slice(env_pool: *value.ValuePool, ids: []Id) value.Error!void {
    for (ids) |*id| {
        if (value.ValuePool.is_scratch(id.*)) {
            id.* = try env_pool.promote(id.*);
        }
    }
}

const ObsTask = struct {
    shape: *ObsShape,
    val: Id,
};

const ObsCtx = struct {
    gpa: Allocator,
    pool: *value.ValuePool,
    scratch: Allocator,

    fn same(self: ObsCtx, a: Id, b: Id) Err!bool {
        assert(a != none);
        assert(b != none);
        return self.pool.value_eq(a, b) catch |err| return lower.map_eval_err(err);
    }

    fn find_val(self: ObsCtx, items: []const Id, needle: Id) Err!?u32 {
        assert(needle != none);
        for (items, 0..) |id, i| if (try self.same(id, needle)) return @intCast(i);
        return null;
    }

    fn enumerate_set(self: ObsCtx, id: Id, limit: u32) Err![]const Id {
        assert(id != none);
        assert(limit > 0);
        const p = self.pool;
        if (!p.is_set(id) or !p.enumerable(id)) return error.Bail;
        const size = p.set_size(id) catch |err| return lower.map_eval_err(err);
        if (size < 0 or size > limit) return error.Bail;
        const set = p.elems(id) catch |err| return lower.map_eval_err(err);
        const len = p.elem_count(set);
        const out = try self.scratch.alloc(Id, len);
        for (out, 0..) |*slot, i| slot.* = p.elem_at(set, @intCast(i));
        return out;
    }
};

pub fn observe_val(
    gpa: Allocator,
    pool: *value.ValuePool,
    root_shape: *ObsShape,
    root_val: Id,
) Err!bool {
    return observe_val_with_scratch(gpa, pool, gpa, root_shape, root_val);
}

pub fn observe_val_with_scratch(
    gpa: Allocator,
    pool: *value.ValuePool,
    scratch_gpa: Allocator,
    root_shape: *ObsShape,
    root_val: Id,
) Err!bool {
    assert(root_val != none);
    const oc: ObsCtx = .{ .gpa = gpa, .pool = pool, .scratch = scratch_gpa };
    var work: std.ArrayList(ObsTask) = .empty;
    defer work.deinit(scratch_gpa);
    try work.append(scratch_gpa, .{ .shape = root_shape, .val = root_val });
    var steps: u32 = 0;
    var grew = false;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > max_obs_nodes) return error.Bail;
        if (try observe_one(oc, &work, task.shape, task.val)) grew = true;
    }
    assert(steps > 0);
    return grew;
}

fn promote_int_to_enum(oc: ObsCtx, shape: *ObsShape, lo: i32, hi: i32, extra_val: Id) Err!void {
    assert(lo <= hi);
    assert(extra_val != none);
    const span: i64 = @as(i64, hi) - lo + 1;
    if (span <= 0 or span > 64) return error.Bail;
    var list: std.ArrayList(Id) = .empty;
    var iv: i64 = lo;
    while (iv <= hi) : (iv += 1) {
        const vid = oc.pool.mk_int(iv) catch |err| return lower.map_eval_err(err);
        try list.append(oc.gpa, vid);
    }
    try list.append(oc.gpa, extra_val);
    shape.* = .{ .enumeration = list };
}

fn observe_one(oc: ObsCtx, work: *std.ArrayList(ObsTask), shape: *ObsShape, val: Id) Err!bool {
    assert(val != none);
    const p = oc.pool;
    const tag = p.tag(val);
    if (shape.* == .empty) {
        try init_obs_shape(oc, work, shape, val, tag);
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
                try promote_int_to_enum(oc, shape, r.lo, r.hi, val);
                return true;
            }
            if (tag != .int_v) return error.Bail;
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            if (iv < r.lo or iv > r.hi) grew = true;
            r.lo = @min(r.lo, iv);
            r.hi = @max(r.hi, iv);
        },
        .enumeration => |*xs| {
            if ((try oc.find_val(xs.items, val)) == null) {
                if (xs.items.len >= lower.max_items) return error.Bail;
                try xs.append(oc.gpa, val);
                grew = true;
            }
        },
        .subset => |*xs| {
            if (!value.ValuePool.is_set_tag(tag)) return error.Bail;
            const elems = try oc.enumerate_set(val, lower.max_subset_elems);
            defer oc.scratch.free(elems);
            for (elems) |el| {
                if ((try oc.find_val(xs.items, el)) == null) {
                    if (xs.items.len >= lower.max_subset_elems) return error.Bail;
                    try xs.append(oc.gpa, el);
                    grew = true;
                }
            }
        },
        .record => |fields| try observe_record_into(oc, work, fields, val),
        .function => |f| try observe_fcn_into(oc, work, f.keys, f.elem, val),
        .sequence => |*s| {
            if (s.max_len == 0 and s.elem.* == .empty and tag == .tuple and
                is_hetero_tuple(p, val))
            {
                const empty_tup = p.mk_tuple(&.{}) catch |err| return lower.map_eval_err(err);
                var list: std.ArrayList(Id) = .empty;
                try list.append(oc.gpa, empty_tup);
                try list.append(oc.gpa, val);
                shape.* = .{ .enumeration = list };
                return true;
            }
            const prev_len = s.max_len;
            try observe_seq_into(oc, work, s.elem, &s.max_len, val);
            if (s.max_len > prev_len) grew = true;
        },
    }
    assert(val != none);
    return grew;
}

fn init_obs_shape(
    oc: ObsCtx,
    work: *std.ArrayList(ObsTask),
    shape: *ObsShape,
    val: Id,
    tag: value.Tag,
) Err!void {
    assert(shape.* == .empty);
    const p = oc.pool;
    switch (tag) {
        .bool_v => shape.* = .boolean,
        .int_v => {
            const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
            shape.* = .{ .integer = .{ .lo = iv, .hi = iv } };
        },
        .str_v, .model_v => {
            var list: std.ArrayList(Id) = .empty;
            try list.append(oc.gpa, val);
            shape.* = .{ .enumeration = list };
        },
        .record => {
            const e = p.get(val);
            if (e.n == 0 or e.n > lower.max_items) return error.Bail;
            const fields = try oc.gpa.alloc(ObsRecField, e.n);
            for (fields, 0..) |*f, i| {
                f.* = .{ .name = p.kid(val, @intCast(i)), .shape = try new_obs(oc.gpa) };
                const kv = p.kid(val, @intCast(e.n + i));
                try work.append(oc.scratch, .{ .shape = f.shape, .val = kv });
            }
            shape.* = .{ .record = fields };
        },
        .fcn => {
            const e = p.get(val);
            if (e.n == 0 or e.n > lower.max_items) return error.Bail;
            const keys = try oc.gpa.alloc(Id, e.n);
            const elem = try new_obs(oc.gpa);
            for (0..e.n) |i| {
                keys[i] = p.kid(val, @intCast(i));
                const kv = p.kid(val, @intCast(e.n + i));
                try work.append(oc.scratch, .{ .shape = elem, .val = kv });
            }
            shape.* = .{ .function = .{ .keys = keys, .elem = elem } };
        },
        .tuple => try init_obs_tuple(oc, work, shape, val),
        else => {
            if (!value.ValuePool.is_set_tag(tag)) return error.Bail;
            var list: std.ArrayList(Id) = .empty;
            const elems = try oc.enumerate_set(val, lower.max_subset_elems);
            defer oc.scratch.free(elems);
            try list.appendSlice(oc.gpa, elems);
            shape.* = .{ .subset = list };
        },
    }
    assert(shape.* != .empty);
}

fn init_obs_tuple(
    oc: ObsCtx,
    work: *std.ArrayList(ObsTask),
    shape: *ObsShape,
    val: Id,
) Err!void {
    const p = oc.pool;
    assert(shape.* == .empty);
    assert(p.tag(val) == .tuple);
    const e = p.get(val);
    if (is_hetero_tuple(p, val)) {
        var list: std.ArrayList(Id) = .empty;
        try list.append(oc.gpa, val);
        shape.* = .{ .enumeration = list };
        return;
    }
    const elem = try new_obs(oc.gpa);
    for (0..e.n) |i| {
        const kid = p.kid(val, @intCast(i));
        // Sequence elements cannot themselves pack as nested sequences; enumerate tuples up front.
        if (elem.* == .empty and p.tag(kid) == .tuple) {
            elem.* = .{ .enumeration = .empty };
        }
        try work.append(oc.scratch, .{ .shape = elem, .val = kid });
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
    oc: ObsCtx,
    work: *std.ArrayList(ObsTask),
    fields: []ObsRecField,
    val: Id,
) Err!void {
    const p = oc.pool;
    assert(fields.len > 0);
    if (p.tag(val) != .record) return error.Bail;
    const e = p.get(val);
    if (e.n != fields.len) return error.Bail;
    for (fields, 0..) |f, i| {
        if (p.kid(val, @intCast(i)) != f.name) return error.Bail;
        try work.append(oc.scratch, .{ .shape = f.shape, .val = p.kid(val, @intCast(e.n + i)) });
    }
    assert(e.n == fields.len);
}

fn observe_fcn_into(
    oc: ObsCtx,
    work: *std.ArrayList(ObsTask),
    keys: []const Id,
    elem: *ObsShape,
    val: Id,
) Err!void {
    const p = oc.pool;
    assert(keys.len > 0);
    assert(val != none);
    if (p.tag(val) == .fcn) {
        const e = p.get(val);
        if (e.n != keys.len) return error.Bail;
        for (keys, 0..) |k, i| {
            const eq = p.value_eq(p.kid(val, @intCast(i)), k) catch |err|
                return lower.map_eval_err(err);
            if (!eq) return error.Bail;
            try work.append(oc.scratch, .{ .shape = elem, .val = p.kid(val, @intCast(e.n + i)) });
        }
        return;
    }
    if (p.tag(val) == .tuple) {
        const e = p.get(val);
        if (e.n != keys.len) return error.Bail;
        for (0..e.n) |i| {
            try work.append(oc.scratch, .{ .shape = elem, .val = p.kid(val, @intCast(i)) });
        }
        return;
    }
    return error.Bail;
}

fn observe_seq_into(
    oc: ObsCtx,
    work: *std.ArrayList(ObsTask),
    elem: *ObsShape,
    max_len: *u16,
    val: Id,
) Err!void {
    const p = oc.pool;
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
        try work.append(oc.scratch, .{ .shape = elem, .val = kid });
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
    p: *const value.ValuePool,
    pool: *const DomPool,
    root_dom: DomId,
    root_val: Id,
    max_len: *u16,
) Err!bool {
    assert(root_dom < pool.nodes.items.len);
    assert(root_val != none);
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

test "gpu_dom_infer_obs: static seq length inference and lane-boundary headroom tightening" {
    const testing = std.testing;
    const gpu_ir = @import("gpu_ir.zig");
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;
    // (1) BlankLog + SubSeq + prefix-splice lowers statically to exact cap=3 (speculative).
    const static_tla =
        \\---- MODULE StaticSeqCap ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES logs, cp
        \\LogIdx == 1..3
        \\Blank == [i \in LogIdx |-> 0]
        \\Init == logs = [n \in 1..2 |-> Blank] /\ cp = [log |-> Blank, cnt |-> 1]
        \\Next ==
        \\  \/ (logs' = [logs EXCEPT ![1] = [[i \in LogIdx |-> 1] EXCEPT ![2] = 0]] /\ cp' = cp)
        \\  \/ (cp' = [log |-> SubSeq(logs[1], 1, cp.cnt), cnt |-> 2] /\ logs' = logs)
        \\  \/ (logs' = [logs EXCEPT ![2] =
        \\        SubSeq(cp.log, 1, cp.cnt - 1) \o SubSeq(@, cp.cnt, Len(@))]
        \\      /\ cp' = cp)
        \\TypeOK == logs \in [1..2 -> Seq(0..1)] /\ cp \in [log : Seq(0..1), cnt : 1..3]
        \\====
    ;
    var env1: gpu_ir.LoadedEnv = undefined;
    try env1.load_buffers(gpa, io, static_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env1.deinit(gpa);
    var d1: gpu_ir.LowerDiag = .{};
    const out1 = try lower.try_lower_extended_mode(gpa, &env1.env, .{}, &d1, .{});
    var p1 = switch (out1) {
        .ok => |p| p,
        .needs_obs => return error.TestUnexpectedResult,
    };
    defer p1.deinit(gpa);
    try testing.expect(!p1.trusted_domains);
    try testing.expectEqual(@as(usize, 3), p1.sequences.len);
    for (p1.sequences) |sq| try testing.expectEqual(@as(u16, 3), sq.capacity);
    const r1 = try gpu_sim.run_sim(gpa, &p1, .{ .check_deadlock = false });
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, r1.violation);

    // (2) Observed seqs crossing w64 at +6 tighten to fit w64, and overflow bails cleanly.
    const grow_tla =
        \\---- MODULE ObsSeqTighten ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLES s, pad
        \\Init == s = [k \in 1..3 |-> <<1, 2, 3>>] /\ pad = 0
        \\Next == (Len(s[1]) < 8 /\ s' = [s EXCEPT ![1] = Append(@, 1)] /\ pad' = pad)
        \\TypeOK == s \in [1..3 -> Seq(0..3)] /\ pad \in 0..255
        \\====
    ;
    var env2: gpu_ir.LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, grow_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env2.deinit(gpa);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const agpa = arena.allocator();
    const obs = try agpa.alloc(*ObsShape, 2);
    for (0..2) |i| obs[i] = try new_obs(agpa);
    const seq_lens = try agpa.alloc(u16, 2);
    seq_lens[0] = 3;
    seq_lens[1] = 0;
    var d2: gpu_ir.LowerDiag = .{};
    const out2 = try lower.try_lower_extended_mode(gpa, &env2.env, .{}, &d2, .{
        .obs_in = .{ .obs = obs, .seq_lens = seq_lens },
    });
    var p2 = switch (out2) {
        .ok => |p| p,
        .needs_obs => return error.TestUnexpectedResult,
    };
    defer p2.deinit(gpa);
    try testing.expect(!p2.trusted_domains);
    // At +6 (cap=9): 3*(4+18)+8 = 74 bits (>63). Tightening picks h=4 (cap=7: 59 <= 63) -> w64.
    try testing.expectEqual(gpu_ir.WordKind.w64, p2.word_kind);
    try testing.expectEqual(@as(u16, 7), p2.sequences[0].capacity);
    // Growing past tightened cap=7 triggers clean runtime_bail (never silent truncation).
    const r2 = try gpu_sim.run_sim(gpa, &p2, .{ .check_deadlock = false });
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, r2.violation);
}
