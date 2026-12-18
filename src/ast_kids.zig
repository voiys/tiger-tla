//! Canonical non-recursive, allocation-free child enumerator for `ast.Expr`. The `switch` has no
//! `else`, so a new `Expr` tag is a compile error here only. Source/field order; no invalid ids.
const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const AstStore = ast.AstStore;
const NodeId = ast.NodeId;
const invalid = ast.invalid_id;
const Range = ast.RangeSlice;

/// Comptime knobs; `false` drops that child class at zero runtime cost.
pub const VisitOpts = struct {
    /// `let_in` definition bodies.
    include_let_defs: bool = true,
    /// `let_in` instance substitution expressions (`Subst.expr`).
    include_let_insts: bool = true,
    /// Bound domain sets of quant, choose, set_filter, set_map and fcn_def.
    include_bound_domains: bool = true,
    /// EXCEPT index keys inside update paths (`![k]`); field names are never nodes.
    include_except_keys: bool = true,
    /// `push_children_*` only: reverse the pushed run so a LIFO stack pops in source order.
    reverse: bool = false,
};

/// Appends to a caller buffer; `Overflow` when full.
pub const SliceSink = struct {
    buf: []NodeId,
    len: *usize,

    pub const Error = error{Overflow};

    pub fn emit(self: *SliceSink, id: NodeId) Error!void {
        assert(id != invalid);
        assert(self.len.* <= self.buf.len);
        if (self.len.* == self.buf.len) return error.Overflow;
        self.buf[self.len.*] = id;
        self.len.* += 1;
        assert(self.len.* <= self.buf.len);
    }
};

pub const ListSink = struct {
    gpa: Allocator,
    list: *std.ArrayList(NodeId),

    pub const Error = Allocator.Error;

    pub fn emit(self: *ListSink, id: NodeId) Error!void {
        assert(id != invalid);
        const before = self.list.items.len;
        try self.list.append(self.gpa, id);
        assert(self.list.items.len == before + 1);
    }
};

/// Calls `sink.emit(id)` for each child of `id`. `Sink` needs `pub const Error` and
/// `fn emit(*Sink, NodeId) Sink.Error!void`; `opts.reverse` is ignored here.
pub fn visit_children(
    store: *const AstStore,
    id: NodeId,
    comptime opts: VisitOpts,
    comptime Sink: type,
    sink: *Sink,
) Sink.Error!void {
    assert(id < store.nodes.items.len);
    assert(store.nodes.items.len == store.locs.items.len);
    const w: Walker(opts, Sink) = .{ .store = store, .sink = sink };
    switch (store.node(id)) {
        .bool_lit, .int_lit, .str_lit, .ident, .at_val => {},
        .op => |o| try w.range(o.args),
        .apply => |a| try w.range(a.args),
        .apply_expr => |a| try w.head_range(a.callee, a.args),
        .fcn_apply => |a| try w.head_range(a.fcn, a.args),
        .field_access => |f| try w.emit(f.rec),
        .if_expr => |i| try w.emit_all(&.{ i.cond, i.then_br, i.else_br }),
        .case_expr => |c| try w.case(c.arms, c.other),
        .let_in => |l| try w.let(l.defs, l.insts, l.body),
        .quant => |q| try w.bounds_then(q.bounds, q.body),
        .choose => |c| try w.domain_then(c.bound, c.body),
        .set_filter => |s| try w.domain_then(s.bound, s.pred),
        .set_map => |s| try w.bounds_then(s.bounds, s.elem),
        .fcn_def => |f| try w.bounds_then(f.bounds, f.body),
        .record, .record_set => |r| try w.fields(r),
        .except => |x| try w.except(x.base, x.updates),
        .lambda => |l| try w.emit(l.body),
        .temporal_quant => |t| try w.emit(t.body),
        .label => |l| try w.emit(l.body),
        .subexpr => |s| {
            try w.emit(s.base);
            if (s.part == .bind_args) try w.range(s.part.bind_args);
        },
    }
}

/// Pushes the children of `id` onto `stack[sp.*..]`. On `Overflow` `sp` is restored, so a
/// caller can bail out (or fall back) with its stack intact.
pub fn push_children_slice(
    store: *const AstStore,
    id: NodeId,
    comptime opts: VisitOpts,
    stack: []NodeId,
    sp: *usize,
) error{Overflow}!void {
    assert(sp.* <= stack.len);
    const start = sp.*;
    errdefer sp.* = start;
    var sink: SliceSink = .{ .buf = stack, .len = sp };
    try visit_children(store, id, opts, SliceSink, &sink);
    if (opts.reverse) std.mem.reverse(NodeId, stack[start..sp.*]);
    assert(sp.* >= start and sp.* <= stack.len);
}

/// Appends the children of `id` to `list`; on OOM the list is left as it was.
pub fn push_children_list(
    store: *const AstStore,
    gpa: Allocator,
    list: *std.ArrayList(NodeId),
    id: NodeId,
    comptime opts: VisitOpts,
) Allocator.Error!void {
    const start = list.items.len;
    errdefer list.shrinkRetainingCapacity(start);
    var sink: ListSink = .{ .gpa = gpa, .list = list };
    try visit_children(store, id, opts, ListSink, &sink);
    if (opts.reverse) std.mem.reverse(NodeId, list.items[start..]);
    assert(list.items.len >= start);
}

/// Per-node helpers behind the exhaustive switch; every method is a flat loop (no recursion).
fn Walker(comptime opts: VisitOpts, comptime Sink: type) type {
    return struct {
        const Self = @This();
        const Err = Sink.Error;

        store: *const AstStore,
        sink: *Sink,

        fn emit(w: Self, id: NodeId) Err!void {
            assert(w.store.nodes.items.len == w.store.locs.items.len);
            if (id == invalid) return;
            assert(id < w.store.nodes.items.len);
            try w.sink.emit(id);
        }

        fn emit_all(w: Self, nodes: []const NodeId) Err!void {
            assert(nodes.len > 0);
            assert(w.store.nodes.items.len == w.store.locs.items.len);
            for (nodes) |n| try w.emit(n);
        }

        fn slice(w: Self, comptime T: type, l: *const std.ArrayList(T), r: Range) []const T {
            assert(w.store.nodes.items.len == w.store.locs.items.len);
            assert(@as(usize, r.start) + @as(usize, r.len) <= l.items.len);
            return AstStore.get_slice(T, l, r);
        }

        fn range(w: Self, r: Range) Err!void {
            assert(@as(usize, r.start) + @as(usize, r.len) <= w.store.node_ids.items.len);
            for (w.slice(NodeId, &w.store.node_ids, r)) |n| try w.emit(n);
        }

        fn head_range(w: Self, head: NodeId, r: Range) Err!void {
            assert(head == invalid or head < w.store.nodes.items.len);
            assert(@as(usize, r.start) + @as(usize, r.len) <= w.store.node_ids.items.len);
            try w.emit(head);
            try w.range(r);
        }

        fn bounds_then(w: Self, r: Range, body: NodeId) Err!void {
            assert(@as(usize, r.start) + @as(usize, r.len) <= w.store.bounds.items.len);
            assert(body == invalid or body < w.store.nodes.items.len);
            if (opts.include_bound_domains) {
                for (w.slice(ast.Bound, &w.store.bounds, r)) |b| try w.emit(b.set_node);
            }
            try w.emit(body);
        }

        fn domain_then(w: Self, b: ast.Bound, body: NodeId) Err!void {
            assert(b.set_node == invalid or b.set_node < w.store.nodes.items.len);
            assert(body == invalid or body < w.store.nodes.items.len);
            if (opts.include_bound_domains) try w.emit(b.set_node);
            try w.emit(body);
        }

        fn fields(w: Self, r: Range) Err!void {
            assert(@as(usize, r.start) + @as(usize, r.len) <= w.store.field_nodes.items.len);
            for (w.slice(ast.FieldNode, &w.store.field_nodes, r)) |f| try w.emit(f.node);
        }

        fn case(w: Self, arms: Range, other: NodeId) Err!void {
            assert(@as(usize, arms.start) + @as(usize, arms.len) <= w.store.case_arms.items.len);
            assert(other == invalid or other < w.store.nodes.items.len);
            for (w.slice(ast.CaseArm, &w.store.case_arms, arms)) |arm| {
                try w.emit_all(&.{ arm.guard, arm.body });
            }
            try w.emit(other);
        }

        fn let(w: Self, defs: Range, insts: Range, body: NodeId) Err!void {
            assert(@as(usize, defs.start) + @as(usize, defs.len) <= w.store.def_ids.items.len);
            assert(@as(usize, insts.start) + @as(usize, insts.len) <= w.store.inst_ids.items.len);
            if (opts.include_let_defs) {
                for (w.slice(ast.DefId, &w.store.def_ids, defs)) |did| {
                    assert(did < w.store.defs.items.len);
                    try w.emit(w.store.defs.items[did].body);
                }
            }
            if (opts.include_let_insts) {
                for (w.slice(ast.InstId, &w.store.inst_ids, insts)) |iid| {
                    assert(iid < w.store.insts.items.len);
                    const subs = w.store.insts.items[iid].substs;
                    for (w.slice(ast.Subst, &w.store.substs, subs)) |sub| try w.emit(sub.expr);
                }
            }
            try w.emit(body);
        }

        fn except(w: Self, base: NodeId, updates: Range) Err!void {
            assert(base == invalid or base < w.store.nodes.items.len);
            assert(
                @as(usize, updates.start) + @as(usize, updates.len) <=
                    w.store.except_updates.items.len,
            );
            try w.emit(base);
            for (w.slice(ast.ExceptUpdate, &w.store.except_updates, updates)) |u| {
                if (opts.include_except_keys) {
                    const path = w.slice(ast.ExceptPathElem, &w.store.except_paths, u.path);
                    for (path) |el| {
                        if (!el.is_field) try w.emit(el.key_node);
                    }
                }
                try w.emit(u.value);
            }
        }
    };
}

const Fx = struct {
    gpa: Allocator,
    store: AstStore,

    fn init(gpa: Allocator) Fx {
        var f: Fx = .{ .gpa = gpa, .store = undefined };
        AstStore.init_in_place(&f.store);
        assert(f.store.nodes.items.len == 0);
        return f;
    }

    fn deinit(f: *Fx) void {
        assert(f.store.nodes.items.len == f.store.locs.items.len);
        f.store.deinit(f.gpa);
    }

    fn add(f: *Fx, e: ast.Expr) !NodeId {
        const before = f.store.nodes.items.len;
        const id = try f.store.add_node(f.gpa, e, .{});
        assert(f.store.nodes.items.len == before + 1);
        return id;
    }

    fn lit(f: *Fx, v: i64) !NodeId {
        const id = try f.add(.{ .int_lit = v });
        assert(id < f.store.nodes.items.len);
        return id;
    }

    fn ids(f: *Fx, items: []const NodeId) !Range {
        const r = try AstStore.add_slice(NodeId, &f.store.node_ids, f.gpa, items);
        assert(r.len == items.len);
        return r;
    }

    /// Appends `items` to the store list named `field`, returning its range.
    fn put(f: *Fx, comptime T: type, comptime field: []const u8, items: []const T) !Range {
        const r = try AstStore.add_slice(T, &@field(f.store, field), f.gpa, items);
        assert(r.len == items.len);
        return r;
    }

    fn check(f: *Fx, e: ast.Expr, comptime opts: VisitOpts, want: []const NodeId) !void {
        const id = try f.add(e);
        assert(id < f.store.nodes.items.len);
        try f.expect(id, opts, want);
    }

    fn bound(f: *Fx, set_node: NodeId) !ast.Bound {
        assert(set_node == invalid or set_node < f.store.nodes.items.len);
        const names = try f.put(ast.StrId, "str_ids", &.{0});
        return .{ .names = names, .is_tuple = false, .set_node = set_node };
    }

    fn bounds(f: *Fx, set_node: NodeId) !Range {
        assert(set_node == invalid or set_node < f.store.nodes.items.len);
        return f.put(ast.Bound, "bounds", &.{try f.bound(set_node)});
    }

    /// Checks both push entry points agree on `want`.
    fn expect(f: *Fx, id: NodeId, comptime opts: VisitOpts, want: []const NodeId) !void {
        assert(id < f.store.nodes.items.len);
        var list: std.ArrayList(NodeId) = .empty;
        defer list.deinit(f.gpa);
        try push_children_list(&f.store, f.gpa, &list, id, opts);
        try std.testing.expectEqualSlices(NodeId, want, list.items);
        var buf: [16]NodeId = undefined;
        var sp: usize = 0;
        try push_children_slice(&f.store, id, opts, &buf, &sp);
        try std.testing.expectEqualSlices(NodeId, want, buf[0..sp]);
        assert(sp == list.items.len);
    }
};

test "leaf, unary, binary, field_access, apply and if_then_else" {
    var f = Fx.init(std.testing.allocator);
    defer f.deinit();
    const a = try f.lit(1);
    const b = try f.lit(2);
    const c = try f.lit(3);
    try f.expect(a, .{}, &.{});
    const neg = try f.add(.{ .op = .{ .kind = .neg, .args = try f.ids(&.{a}) } });
    try f.expect(neg, .{}, &.{a});
    const sum = try f.add(.{ .op = .{ .kind = .add, .args = try f.ids(&.{ a, b }) } });
    try f.expect(sum, .{}, &.{ a, b });
    try f.expect(sum, .{ .reverse = true }, &.{ b, a });
    try f.check(.{ .field_access = .{ .rec = sum, .field = 0 } }, .{}, &.{sum});
    const args = try f.ids(&.{ b, c });
    const ap: ast.Expr = .{ .apply = .{ .op_name = 0, .module_alias = invalid, .args = args } };
    try f.check(ap, .{}, &.{ b, c });
    try f.check(.{ .if_expr = .{ .cond = a, .then_br = b, .else_br = c } }, .{}, &.{ a, b, c });
}

test "record_lit and case_expr (invalid other is skipped)" {
    var f = Fx.init(std.testing.allocator);
    defer f.deinit();
    const g1 = try f.lit(1);
    const b1 = try f.lit(2);
    const g2 = try f.lit(3);
    const fns = [_]ast.FieldNode{ .{ .name = 0, .node = g1 }, .{ .name = 1, .node = b1 } };
    try f.check(.{ .record = try f.put(ast.FieldNode, "field_nodes", &fns) }, .{}, &.{ g1, b1 });
    const arms = try f.put(ast.CaseArm, "case_arms", &.{.{ .guard = g1, .body = b1 }});
    try f.check(.{ .case_expr = .{ .arms = arms, .other = g2 } }, .{}, &.{ g1, b1, g2 });
    try f.check(.{ .case_expr = .{ .arms = arms, .other = invalid } }, .{}, &.{ g1, b1 });
}

test "let_in honours include_let_defs and include_let_insts" {
    var f = Fx.init(std.testing.allocator);
    defer f.deinit();
    const def_body = try f.lit(1);
    const subst_expr = try f.lit(2);
    const body = try f.lit(3);
    const did = try f.store.add_def(f.gpa, .{
        .name = 0,
        .params = .{},
        .body = def_body,
        .is_local = true,
        .is_recursive = false,
        .inst_id = invalid,
        .loc = .{},
    });
    const subs = try f.put(ast.Subst, "substs", &.{.{ .target = 0, .expr = subst_expr }});
    const iid = try f.store.add_inst(f.gpa, .{
        .alias = 0,
        .module_name = 0,
        .params = .{},
        .substs = subs,
        .is_local = true,
        .loc = .{},
    });
    const defs = try f.put(ast.DefId, "def_ids", &.{did});
    const insts = try f.put(ast.InstId, "inst_ids", &.{iid});
    const let = try f.add(.{ .let_in = .{ .defs = defs, .insts = insts, .body = body } });
    try f.expect(let, .{}, &.{ def_body, subst_expr, body });
    try f.expect(let, .{ .include_let_insts = false }, &.{ def_body, body });
    try f.expect(let, .{ .include_let_defs = false }, &.{ subst_expr, body });
    try f.expect(let, .{ .include_let_defs = false, .include_let_insts = false }, &.{body});
}

test "except emits base, index keys and values but never field names" {
    var f = Fx.init(std.testing.allocator);
    defer f.deinit();
    const base = try f.lit(0);
    const key = try f.lit(1);
    const val = try f.lit(2);
    const path = try f.put(ast.ExceptPathElem, "except_paths", &.{
        .{ .is_field = false, .key_node = key, .field_name = invalid },
        .{ .is_field = true, .key_node = invalid, .field_name = 0 },
    });
    const up = try f.put(ast.ExceptUpdate, "except_updates", &.{.{ .path = path, .value = val }});
    const ex = try f.add(.{ .except = .{ .base = base, .updates = up } });
    try f.expect(ex, .{}, &.{ base, key, val });
    try f.expect(ex, .{ .include_except_keys = false }, &.{ base, val });
}

test "binders: quant, set_filter, fcn_def and choose" {
    var f = Fx.init(std.testing.allocator);
    defer f.deinit();
    const dom = try f.lit(1);
    const body = try f.lit(2);
    const qb = try f.bounds(dom);
    const qe: ast.Expr = .{ .quant = .{ .is_forall = true, .bounds = qb, .body = body } };
    try f.check(qe, .{}, &.{ dom, body });
    try f.check(qe, .{ .include_bound_domains = false }, &.{body});
    const sf: ast.Expr = .{ .set_filter = .{ .bound = try f.bound(dom), .pred = body } };
    try f.check(sf, .{}, &.{ dom, body });
    const fd: ast.Expr = .{ .fcn_def = .{ .bounds = qb, .body = body, .rec_name = invalid } };
    try f.check(fd, .{}, &.{ dom, body });
    try f.check(.{ .choose = .{ .bound = try f.bound(invalid), .body = body } }, .{}, &.{body});
}

test "fixed buffer overflow restores sp and leaves the stack intact" {
    var f = Fx.init(std.testing.allocator);
    defer f.deinit();
    const a = try f.lit(1);
    const b = try f.lit(2);
    const sum = try f.add(.{ .op = .{ .kind = .add, .args = try f.ids(&.{ a, b }) } });
    var buf: [2]NodeId = .{ 99, 0 };
    var sp: usize = 1;
    try std.testing.expectError(error.Overflow, push_children_slice(&f.store, sum, .{}, &buf, &sp));
    try std.testing.expectEqual(@as(usize, 1), sp);
    try std.testing.expectEqual(@as(NodeId, 99), buf[0]);
}
