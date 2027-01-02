//! Domain pool and error mapping for the extended GPU lowerer.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const intern = @import("intern.zig");
const none = intern.invalid_id;
const ctx_mod = @import("gpu_lower_ctx.zig");
const ExtCtx = ctx_mod.ExtCtx;
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const max_items = lower.max_items;
const max_subset_elems = lower.max_subset_elems;
const lower_types = @import("gpu_lower_types.zig");
const DomId = lower_types.DomId;
const DomKind = lower_types.DomKind;
const DomNode = lower_types.DomNode;
const Err = lower_types.Err;
const RecFieldDom = lower_types.RecFieldDom;
const max_work = lower_types.max_work;
const value = @import("value.zig");
const Id = value.ValueId;

pub fn map_eval_err(err: value.Error) Err {
    return switch (err) {
        error.EvalFailed => error.Bail,
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn bit_width_u64(max_code: u64) u8 {
    assert(max_code < std.math.maxInt(u64));
    const w: u8 = if (max_code == 0) 0 else @intCast(64 - @clz(max_code));
    assert(w <= 64);
    return w;
}

pub fn range_of_ints(pool: *const value.ValuePool, xs: []const Id) ?ir.IntRange {
    assert(xs.len <= max_items);
    if (xs.len == 0) return null;
    if (pool.tag(xs[0]) != .int_v) return null;
    const lo = std.math.cast(i32, pool.int_of(xs[0])) orelse return null;
    for (xs, 0..) |id, i| {
        if (pool.tag(id) != .int_v or pool.int_of(id) != @as(i64, lo) + @as(i64, @intCast(i))) {
            return null;
        }
    }
    const hi = std.math.cast(i32, @as(i64, lo) + @as(i64, @intCast(xs.len)) - 1) orelse return null;
    assert(hi >= lo);
    return .{ .lo = lo, .hi = hi };
}

pub const DomPool = struct {
    gpa: Allocator,
    nodes: std.ArrayList(DomNode) = .empty,

    pub fn add(self: *DomPool, k: DomKind) Allocator.Error!DomId {
        assert(self.nodes.items.len < max_work);
        const id: DomId = @intCast(self.nodes.items.len);
        try self.nodes.append(self.gpa, .{ .kind = k });
        assert(self.nodes.items.len == id + 1);
        return id;
    }

    const BuildSlot = union(enum) {
        root,
        fcn: DomId,
        seq: DomId,
        rec: struct { id: DomId, i: usize },
    };
    const BuildWork = struct { slot: BuildSlot, val: Id };

    pub fn build_from_val(self: *DomPool, ctx: ExtCtx, root_val: Id) Err!DomId {
        assert(root_val != none);
        var root_id: DomId = none;
        var work: std.ArrayList(BuildWork) = .empty;
        defer work.deinit(self.gpa);
        try work.append(self.gpa, .{ .slot = .root, .val = root_val });
        var steps: u32 = 0;
        while (work.pop()) |task| {
            steps += 1;
            if (steps > 1024) return error.Bail;
            const new_id = try self.build_one_dom(ctx, &work, task.val);
            switch (task.slot) {
                .root => root_id = new_id,
                .fcn => |fid| self.nodes.items[fid].kind.function.elem = new_id,
                .seq => |sid| self.nodes.items[sid].kind.sequence.elem = new_id,
                .rec => |rc| self.nodes.items[rc.id].kind.record[rc.i].dom = new_id,
            }
        }
        assert(root_id != none);
        return root_id;
    }

    const BoundedSeqSpec = struct { elem: Id, cap: u16 };

    pub fn fcn_set_seq_len(ctx: ExtCtx, dom_v: Id) Err!?u16 {
        assert(dom_v != none);
        const p = ctx.pool;
        const de = p.get(dom_v);
        if (de.tag == .interval) {
            const hi = p.interval_hi(dom_v);
            if (de.i == 1 and hi >= 0 and hi <= 64) return @intCast(hi);
            if (de.i > hi) return 0;
            return null;
        }
        const es = ctx.enumerate_set(dom_v, 65) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return null,
        };
        if (es.len == 0) return 0;
        const r = range_of_ints(p, es) orelse return null;
        assert(r.lo <= r.hi);
        if (r.lo == 1 and r.hi <= 64) return @intCast(r.hi);
        return null;
    }

    fn match_bounded_seq_union(ctx: ExtCtx, val: Id) Err!?BoundedSeqSpec {
        const p = ctx.pool;
        const e = p.get(val);
        assert(e.tag == .union_set);
        if (e.n == 0 or e.n > 65) return null;
        var elem_opt: ?Id = null;
        var max_cap: u16 = 0;
        for (0..e.n) |i| {
            const kv = p.kid(val, @intCast(i));
            const ke = p.get(kv);
            if (ke.tag == .set_enum and ke.n == 1) {
                const single = p.kid(kv, 0);
                if (p.tag(single) == .tuple and p.get(single).n == 0) continue;
                return null;
            }
            if (ke.tag != .fcn_set) return null;
            const len = (try fcn_set_seq_len(ctx, ke.a)) orelse return null;
            if (elem_opt) |ev| {
                const eq = try ctx.same(ev, ke.b);
                if (!eq) return null;
            } else {
                elem_opt = ke.b;
            }
            if (len > max_cap) max_cap = len;
        }
        const elem = elem_opt orelse return null;
        if (max_cap == 0) return null;
        assert(max_cap <= 64);
        return .{ .elem = elem, .cap = max_cap };
    }

    fn build_one_dom(
        self: *DomPool,
        ctx: ExtCtx,
        work: *std.ArrayList(BuildWork),
        val0: Id,
    ) Err!DomId {
        assert(val0 != none);
        assert(self.nodes.items.len < max_work);
        const p = ctx.pool;
        var val = val0;
        for (0..4) |_| {
            const ue = p.get(val);
            if (ue.tag == .union_set and ue.n == 1) {
                val = p.kid(val, 0);
                continue;
            }
            break;
        }
        const e = p.get(val);
        return switch (e.tag) {
            .interval => blk: {
                const lo = std.math.cast(i32, e.i) orelse return error.Bail;
                const hi = std.math.cast(i32, p.interval_hi(val)) orelse return error.Bail;
                if (lo > hi) return error.Bail;
                break :blk try self.add(.{ .integer = .{ .lo = lo, .hi = hi } });
            },
            .subset => try self.add(.{ .subset = try ctx.enumerate_set(e.a, max_subset_elems) }),
            .fcn_set => blk: {
                const keys = try ctx.enumerate_set(e.a, max_items);
                if (keys.len == 0) return error.Bail;
                const fid = try self.add(.{ .function = .{ .keys = keys, .elem = none } });
                try work.append(self.gpa, .{ .slot = .{ .fcn = fid }, .val = e.b });
                break :blk fid;
            },
            .rec_set => blk: {
                if (e.n == 0 or e.n > max_items) return error.Bail;
                const fields = try self.gpa.alloc(RecFieldDom, e.n);
                const rid = try self.add(.{ .record = fields });
                for (fields, 0..) |*f, i| {
                    f.* = .{ .name = p.kid(val, @intCast(i)), .dom = none };
                    const sl: BuildSlot = .{ .rec = .{ .id = rid, .i = i } };
                    const dv = p.kid(val, @intCast(e.n + i));
                    try work.append(self.gpa, .{ .slot = sl, .val = dv });
                }
                break :blk rid;
            },
            .seq_set => blk: {
                const sid = try self.add(.{ .sequence = .{ .elem = none } });
                try work.append(self.gpa, .{ .slot = .{ .seq = sid }, .val = e.a });
                break :blk sid;
            },
            .union_set => try self.build_union_dom(ctx, work, val),
            .cross => try self.build_cross_dom(ctx, work, val),
            else => try self.build_enum_dom(ctx, val),
        };
    }

    fn build_enum_dom(self: *DomPool, ctx: ExtCtx, val: Id) Err!DomId {
        assert(val != none);
        assert(self.nodes.items.len < max_work);
        const p = ctx.pool;
        const elems = try ctx.enumerate_set(val, max_items);
        if (elems.len == 0) return error.Bail;
        if (range_of_ints(p, elems)) |r| return self.add(.{ .integer = r });
        if (elems.len == 2 and p.tag(elems[0]) == .bool_v and p.tag(elems[1]) == .bool_v) {
            return self.add(.boolean);
        }
        return self.add(.{ .enumeration = elems });
    }

    fn build_union_dom(
        self: *DomPool,
        ctx: ExtCtx,
        work: *std.ArrayList(BuildWork),
        val: Id,
    ) Err!DomId {
        const p = ctx.pool;
        const e = p.get(val);
        assert(e.tag == .union_set);
        assert(self.nodes.items.len < max_work);
        if (try match_bounded_seq_union(ctx, val)) |bs| {
            const sid = try self.add(.{ .sequence = .{ .elem = none, .capacity = bs.cap } });
            try work.append(self.gpa, .{ .slot = .{ .seq = sid }, .val = bs.elem });
            return sid;
        }
        return self.build_enum_dom(ctx, val);
    }

    fn build_cross_dom(
        self: *DomPool,
        ctx: ExtCtx,
        work: *std.ArrayList(BuildWork),
        val: Id,
    ) Err!DomId {
        const p = ctx.pool;
        const e = p.get(val);
        assert(e.tag == .cross);
        assert(self.nodes.items.len < max_work);
        if (e.n >= 2 and e.n <= 64) {
            const k0 = p.kid(val, 0);
            var same = true;
            for (1..e.n) |i| {
                const eq = p.value_eq(k0, p.kid(val, @intCast(i))) catch {
                    same = false;
                    break;
                };
                if (!eq) {
                    same = false;
                    break;
                }
            }
            if (same) {
                const keys = try self.gpa.alloc(Id, e.n);
                for (keys, 0..) |*dst, ki| {
                    dst.* = try ctx.mk_int(@intCast(ki + 1));
                }
                const fid = try self.add(.{ .function = .{ .keys = keys, .elem = none } });
                try work.append(self.gpa, .{ .slot = .{ .fcn = fid }, .val = k0 });
                return fid;
            }
        }
        return self.build_enum_dom(ctx, val);
    }

    pub fn has_uncapped_seq(self: *const DomPool, root: DomId) bool {
        assert(root < self.nodes.items.len);
        assert(self.nodes.items.len <= max_work);
        var stack: [64]DomId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        while (sp > 0) {
            sp -= 1;
            switch (self.nodes.items[stack[sp]].kind) {
                .sequence => |s| if (s.capacity == 0) return true,
                .function => |f| if (sp < stack.len) {
                    stack[sp] = f.elem;
                    sp += 1;
                },
                .record => |fields| for (fields) |rf| if (sp < stack.len) {
                    stack[sp] = rf.dom;
                    sp += 1;
                },
                else => {},
            }
        }
        return false;
    }

    pub fn min_dom_bits(self: *const DomPool, root: DomId, seq_cap_override: u16) u32 {
        return self.min_dom_bits_with_cap(root, seq_cap_override, false);
    }

    pub fn min_dom_bits_with_cap(
        self: *const DomPool,
        root: DomId,
        seq_cap_override: u16,
        force_override: bool,
    ) u32 {
        assert(root < self.nodes.items.len);
        assert(self.nodes.items.len <= max_work);
        const Item = struct { id: DomId, mult: u32 };
        var stack: [64]Item = undefined;
        var sp: usize = 1;
        stack[0] = .{ .id = root, .mult = 1 };
        var total: u32 = 0;
        while (sp > 0) {
            sp -= 1;
            const cur = stack[sp];
            const node = self.nodes.items[cur.id];
            switch (node.kind) {
                .boolean => total +|= cur.mult,
                .integer => |r| {
                    total +|= cur.mult *| bit_width_u64(@intCast(@as(i64, r.hi) - r.lo));
                },
                .enumeration => |xs| total +|= cur.mult *| bit_width_u64(xs.len - 1),
                .subset => |xs| total +|= cur.mult *| @as(u32, @intCast(xs.len)),
                .function => |f| if (sp < stack.len) {
                    const mult = cur.mult *| @as(u32, @intCast(f.keys.len));
                    stack[sp] = .{ .id = f.elem, .mult = mult };
                    sp += 1;
                },
                .record => |fields| {
                    for (fields) |rf| {
                        if (sp >= stack.len) break;
                        stack[sp] = .{ .id = rf.dom, .mult = cur.mult };
                        sp += 1;
                    }
                },
                .sequence => |s| {
                    const cap = if (!force_override and s.capacity > 0)
                        s.capacity
                    else
                        seq_cap_override;
                    total +|= cur.mult *| if (cap > 0) bit_width_u64(cap) else @as(u32, 1);
                    if (cap > 0 and sp < stack.len) {
                        stack[sp] = .{ .id = s.elem, .mult = cur.mult *| cap };
                        sp += 1;
                    }
                },
            }
        }
        return total;
    }

    pub fn apply_seq_cap(self: *DomPool, root: DomId, cap: u16) Err!void {
        assert(root < self.nodes.items.len);
        assert(cap > 0);
        var stack: [64]DomId = undefined;
        var sp: usize = 1;
        stack[0] = root;
        while (sp > 0) {
            sp -= 1;
            const id = stack[sp];
            switch (self.nodes.items[id].kind) {
                .function => |f| {
                    if (sp >= stack.len) return error.Bail;
                    stack[sp] = f.elem;
                    sp += 1;
                },
                .record => |fields| {
                    for (fields) |f| {
                        if (sp >= stack.len) return error.Bail;
                        stack[sp] = f.dom;
                        sp += 1;
                    }
                },
                .sequence => |*s| if (s.capacity == 0 or cap < s.capacity) {
                    s.capacity = cap;
                },
                else => {},
            }
        }
    }

    fn try_compute_node_bits(self: *DomPool, i: usize, done: []const bool) Err!bool {
        assert(i < self.nodes.items.len);
        assert(done.len == self.nodes.items.len);
        const node = &self.nodes.items[i];
        const b: u32 = switch (node.kind) {
            .boolean => 1,
            .integer => |r| bit_width_u64(@intCast(@as(i64, r.hi) - r.lo)),
            .enumeration => |xs| bit_width_u64(xs.len - 1),
            .subset => |xs| @intCast(xs.len),
            .record => |fields| blk: {
                for (fields) |f| if (!done[f.dom]) return false;
                var off: u32 = 0;
                for (fields) |*f| {
                    const fw = self.nodes.items[f.dom].bits;
                    f.rel_off = @intCast(off);
                    f.width = fw;
                    off += fw;
                }
                break :blk off;
            },
            .function => |*f| blk: {
                if (!done[f.elem]) return false;
                const ew = self.nodes.items[f.elem].bits;
                f.elem_bits = ew;
                break :blk @as(u32, @intCast(f.keys.len)) * ew;
            },
            .sequence => |*s| blk: {
                if (!done[s.elem]) return false;
                if (s.capacity == 0 or s.capacity > 64) return error.Bail;
                const ew = self.nodes.items[s.elem].bits;
                if (ew > 64) return error.Bail;
                s.elem_bits = ew;
                s.len_bits = bit_width_u64(s.capacity);
                break :blk @as(u32, s.len_bits) + @as(u32, s.capacity) * ew;
            },
        };
        if (b >= 512) return error.Bail;
        node.bits = @intCast(b);
        return true;
    }

    pub fn compute_bits(self: *DomPool) Err!void {
        assert(self.nodes.items.len <= max_work);
        const n = self.nodes.items.len;
        if (n == 0) return;
        const done = try self.gpa.alloc(bool, n);
        defer self.gpa.free(done);
        @memset(done, false);
        var rem = n;
        var passes: u32 = 0;
        while (rem > 0) {
            passes += 1;
            if (passes > 64) return error.Bail;
            var progressed = false;
            var i = n;
            while (i > 0) {
                i -= 1;
                if (done[i]) continue;
                if (try self.try_compute_node_bits(i, done)) {
                    done[i] = true;
                    rem -= 1;
                    progressed = true;
                }
            }
            if (!progressed) return error.Bail;
        }
        assert(self.nodes.items[0].bits < 512);
    }

    pub fn scalar_field(self: *const DomPool, id: DomId, off: u16, slot: ?u6) ?ir.Field {
        assert(id < self.nodes.items.len);
        const node = self.nodes.items[id];
        assert(node.bits < 512);
        return switch (node.kind) {
            .boolean => .{ .offset = off, .width = 1, .max_code = 1, .assignment = slot },
            .integer => |r| .{
                .offset = off,
                .width = @intCast(node.bits),
                .max_code = @intCast(@as(i64, r.hi) - r.lo),
                .int_base = r.lo,
                .assignment = slot,
            },
            .enumeration => |xs| .{
                .offset = off,
                .width = @intCast(node.bits),
                .max_code = xs.len - 1,
                .assignment = slot,
            },
            .subset => |xs| if (xs.len <= 64) .{
                .offset = off,
                .width = @intCast(xs.len),
                .max_code = ir.mask64(@intCast(xs.len)),
                .assignment = slot,
            } else null,
            else => null,
        };
    }
};

/// Canonical bit-packed layout for a partial/dynamic-domain function `[K -> V \cup {absent}]`
/// (bags and partial maps over a finite observed key universe `|K| <= 64`).
///
/// Layout: `n_keys` presence bits at `base_off`, followed by `n_keys` element slots of
/// `elem_field.width` bits each. Invariant: whenever presence bit `i` is `0` (absent),
/// element slot `i` MUST hold raw `0`, guaranteeing exact TLC function equality (no aliasing
/// between an absent key and a key mapped to default value `0`).
pub const PartialFcnLayout = struct {
    n_keys: u8,
    base_off: u16,
    elem_field: ir.Field,

    pub fn total_bits(self: PartialFcnLayout) u16 {
        assert(self.n_keys <= 64);
        assert(self.elem_field.width <= 64);
        return @as(u16, self.n_keys) + @as(u16, self.n_keys) * @as(u16, self.elem_field.width);
    }

    pub fn slot_field(self: PartialFcnLayout, idx: u8) ir.Field {
        assert(idx < self.n_keys);
        assert(self.n_keys <= 64);
        var f = self.elem_field;
        f.offset = self.base_off + @as(u16, self.n_keys) +
            @as(u16, idx) * @as(u16, self.elem_field.width);
        return f;
    }

    pub fn domain_mask(self: PartialFcnLayout, word: u64) u64 {
        assert(self.total_bits() <= 64);
        assert(self.n_keys <= 64);
        if (self.n_keys == 0) return 0;
        return (word >> @intCast(self.base_off)) & ir.mask64(self.n_keys);
    }

    pub fn encode(
        self: PartialFcnLayout,
        present_mask: u64,
        vals: []const u64,
    ) error{Bail}!u64 {
        assert(self.total_bits() <= 64);
        assert(vals.len == self.n_keys);
        if (self.n_keys == 0) {
            return if (present_mask == 0) 0 else error.Bail;
        }
        if ((present_mask & ~ir.mask64(self.n_keys)) != 0) return error.Bail;
        var word: u64 = present_mask << @intCast(self.base_off);
        const w = self.elem_field.width;
        for (0..self.n_keys) |i| {
            if ((present_mask & (@as(u64, 1) << @intCast(i))) == 0) continue;
            const raw = try self.elem_field.encode(vals[i]);
            if (w > 0) {
                const sf = self.slot_field(@intCast(i));
                word |= raw << @intCast(sf.offset);
            }
        }
        return word;
    }

    pub fn decode(
        self: PartialFcnLayout,
        word: u64,
        vals_out: []u64,
    ) error{Bail}!u64 {
        assert(self.total_bits() <= 64);
        assert(vals_out.len == self.n_keys);
        if (self.total_bits() < 64 and
            (word & ~ir.mask64(@intCast(self.base_off + self.total_bits()))) != 0)
        {
            return error.Bail;
        }
        const mask = self.domain_mask(word);
        const w = self.elem_field.width;
        for (0..self.n_keys) |i| {
            const sf = self.slot_field(@intCast(i));
            const raw: u64 = if (w == 0)
                0
            else
                (word >> @intCast(sf.offset)) & ir.mask64(w);
            if ((mask & (@as(u64, 1) << @intCast(i))) == 0) {
                if (raw != 0) return error.Bail;
                vals_out[i] = 0;
            } else {
                vals_out[i] = try self.elem_field.decode(raw);
            }
        }
        return mask;
    }

    pub fn apply(self: PartialFcnLayout, word: u64, key_idx: u8) error{Bail}!u64 {
        assert(self.total_bits() <= 64);
        assert(self.n_keys <= 64);
        if (key_idx >= self.n_keys) return error.Bail;
        if ((self.domain_mask(word) & (@as(u64, 1) << @intCast(key_idx))) == 0) {
            return error.Bail;
        }
        const sf = self.slot_field(key_idx);
        const raw: u64 = if (sf.width == 0)
            0
        else
            (word >> @intCast(sf.offset)) & ir.mask64(sf.width);
        return self.elem_field.decode(raw);
    }

    pub fn combine_single(
        self: PartialFcnLayout,
        word: u64,
        key_idx: u8,
        val: u64,
    ) error{Bail}!u64 {
        assert(self.total_bits() <= 64);
        assert(self.n_keys <= 64);
        if (key_idx >= self.n_keys) return error.Bail;
        const raw = try self.elem_field.encode(val);
        const sf = self.slot_field(key_idx);
        var out = word | (@as(u64, 1) << @intCast(self.base_off + key_idx));
        if (sf.width > 0) {
            out &= ~(ir.mask64(sf.width) << @intCast(sf.offset));
            out |= raw << @intCast(sf.offset);
        }
        return out;
    }

    pub fn restrict_remove(self: PartialFcnLayout, word: u64, key_idx: u8) u64 {
        assert(self.total_bits() <= 64);
        assert(self.n_keys <= 64);
        if (key_idx >= self.n_keys) return word;
        const sf = self.slot_field(key_idx);
        var out = word & ~(@as(u64, 1) << @intCast(self.base_off + key_idx));
        if (sf.width > 0) {
            out &= ~(ir.mask64(sf.width) << @intCast(sf.offset));
        }
        return out;
    }
};
