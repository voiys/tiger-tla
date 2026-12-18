const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const value = @import("value.zig");
const intern = @import("intern.zig");
const stdlib = @import("stdlib.zig");
const ir = @import("bitpack_ir.zig");
const bfs = @import("bitpack_bfs.zig");
const types = @import("types.zig");
const parser = @import("parser.zig");
const cfg_parser = @import("cfg_parser.zig");
const general_bfs = @import("general_bfs.zig");

const Allocator = std.mem.Allocator;
const Error = ir.Bail || error{OutOfMemory};
const Id = value.ValueId;
const none = ast.invalid_id;
const max_items = 512;
const max_work = 1 << 18;
const max_const_steps: u64 = 1 << 17;
const max_const_enum: u32 = 16_384;

const Term = struct {
    node: ast.NodeId,
    env: u32,

    fn with(self: Term, id: ast.NodeId) Term {
        assert(self.env != none);
        assert(id != none);
        return .{ .node = id, .env = self.env };
    }
};

pub const RecordField = struct {
    name: ast.StrId,
    scalar: Scalar,
    offset: u16 = 0,
    width: u8 = 0,
};

pub const Domain = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
    function: struct { keys: []const Id, elem: Scalar },
    sequence: struct { elem: Scalar, capacity: u16 },
    record: []const RecordField,
};

pub const Scalar = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,

    fn from(domain: Domain) Error!Scalar {
        if (domain == .integer) assert(domain.integer.lo <= domain.integer.hi);
        if (domain == .subset) assert(domain.subset.len <= 64);
        return switch (domain) {
            .boolean => .boolean,
            .integer => |x| .{ .integer = x },
            .enumeration => |x| .{ .enumeration = x },
            .subset => |x| .{ .subset = x },
            else => error.Bail,
        };
    }

    pub fn max_code(self: Scalar) u64 {
        if (self == .subset) assert(self.subset.len <= 64);
        return switch (self) {
            .boolean => 1,
            .integer => |r| code: {
                assert(r.lo <= r.hi);
                break :code @intCast(@as(i64, r.hi) - r.lo);
            },
            .enumeration => |xs| code: {
                assert(xs.len > 0 and xs.len <= max_items);
                break :code xs.len - 1;
            },
            .subset => |xs| ir.mask64(@intCast(xs.len)),
        };
    }

    pub fn field(self: Scalar, offset: u16, slot: u6) ir.Field {
        const max = self.max_code();
        const width: u8 = @intCast(64 - @clz(max));
        assert((width == 0) == (max == 0));
        assert(offset < 512);
        return .{
            .offset = offset,
            .width = width,
            .max_code = max,
            .int_base = if (self == .integer) self.integer.lo else null,
            .assignment = slot,
        };
    }
};

pub const Variable = struct {
    domain: Domain,
    offset: u16,
    width: u16,
    layout: u32 = none,
};

pub const StateLayout = struct {
    variables: []const Variable,
    total_bits: u32 = 0,

    fn required(self: StateLayout) u64 {
        assert(self.variables.len > 0);
        assert(self.variables.len <= 64);
        return ir.mask64(@intCast(self.variables.len));
    }
};

const ScalarHint = struct {
    lo: i32 = std.math.maxInt(i32),
    hi: i32 = std.math.minInt(i32),
    bool_seen: bool = false,
    enums: std.ArrayList(Id) = .empty,
    empty_set_seen: bool = false,
    subset_elems: std.ArrayList(Id) = .empty,
    subset_from_vars: u64 = 0,

    fn finish(self: ScalarHint) Error!Scalar {
        assert(self.enums.items.len <= max_items);
        assert(self.subset_elems.items.len <= 64);
        const has_int = self.lo <= self.hi;
        const has_enum = self.enums.items.len > 0;
        const has_set = self.empty_set_seen or self.subset_elems.items.len > 0;
        if (self.bool_seen and !has_int and !has_enum and !has_set) return .boolean;
        if (self.bool_seen) return error.Bail;
        if (has_int and !has_enum and !has_set) {
            return .{ .integer = .{ .lo = self.lo, .hi = self.hi } };
        }
        if (!has_int and has_enum and !has_set) {
            return .{ .enumeration = self.enums.items };
        }
        if (!has_int and !has_enum and self.subset_elems.items.len > 0) {
            return .{ .subset = self.subset_elems.items };
        }
        return error.Bail;
    }
};

const Hint = struct {
    domain: ?Domain = null,
    sequence_elem: ?Scalar = null,
    length: ?u16 = null,
    scalar: ScalarHint = .{},
    fcn_keys: ?[]const Id = null,
    fcn_elem: ?*ScalarHint = null,
    rec_names: ?[]const ast.StrId = null,
    rec_elems: ?[]ScalarHint = null,

    fn finish(self: Hint, gpa: Allocator) Error!Domain {
        assert(self.scalar.enums.items.len <= max_items);
        if (self.length) |len| assert(len <= 512);
        if (self.domain) |domain| return domain;
        if (self.sequence_elem) |elem| return .{
            .sequence = .{ .elem = elem, .capacity = self.length orelse 6 },
        };
        if (self.fcn_keys) |keys| {
            const elem = try self.fcn_elem.?.finish();
            return .{ .function = .{ .keys = keys, .elem = elem } };
        }
        if (self.rec_names) |names| {
            const elems = self.rec_elems.?;
            assert(names.len == elems.len and names.len > 0);
            const fields = try gpa.alloc(RecordField, names.len);
            for (fields, names, elems) |*f, name, eh| {
                f.* = .{ .name = name, .scalar = try eh.finish() };
            }
            return .{ .record = fields };
        }
        return switch (try self.scalar.finish()) {
            .boolean => .boolean,
            .integer => |r| .{ .integer = r },
            .enumeration => |xs| .{ .enumeration = xs },
            .subset => |xs| .{ .subset = xs },
        };
    }
};

const Context = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    store: *const ast.AstStore,

    fn expr(self: Context, t: Term) ast.Expr {
        assert(t.env < self.env.cells.items.len);
        return self.store.node(t.node);
    }

    fn args(self: Context, r: ast.RangeSlice) []const ast.NodeId {
        assert(r.start <= self.store.node_ids.items.len);
        assert(r.len <= self.store.node_ids.items.len - r.start);
        return ast.AstStore.get_slice(ast.NodeId, &self.store.node_ids, r);
    }

    fn constant(self: Context, t: Term) Error!?Id {
        assert(t.node < self.store.nodes.items.len);
        assert(t.env < self.env.cells.items.len);
        if (self.env.step_budget) |rem| if (rem == 0) return error.Bail;
        const pred: eval.Pred = .{ .name = none, .node = t.node, .env = t.env };
        return self.env.eval_value(pred, null, null) catch |err| switch (err) {
            error.EvalFailed => if (self.env.step_budget != null and self.env.step_budget.? == 0)
                error.Bail
            else
                null,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    fn emit_cell(
        self: Context,
        parent: u32,
        name: ast.StrId,
        kind: @FieldType(@TypeOf(self.env.cells.items[0]), "kind"),
        a: u32,
        b: u32,
    ) Error!u32 {
        assert(parent < self.env.cells.items.len);
        assert(name < self.env.strings.count());
        if (self.env.cells.items.len >= max_work) return error.Bail;
        const id: u32 = @intCast(self.env.cells.items.len);
        try self.env.cells.append(self.env.gpa, .{
            .kind = kind,
            .name = name,
            .next = parent,
            .scope = self.env.cells.items[parent].scope,
            .a = a,
            .b = b,
        });
        return id;
    }

    fn let_scope(self: Context, scope: u32, l: @FieldType(ast.Expr, "let_in")) Error!u32 {
        if (l.insts.len != 0) return error.Bail;
        assert(scope < self.env.cells.items.len);
        const first = self.env.cells.items.len;
        var head = scope;
        for (ast.AstStore.get_slice(ast.DefId, &self.store.def_ids, l.defs)) |id| {
            const d = self.store.defs.items[id];
            if (d.inst_id != none) return error.Bail;
            const kind: @FieldType(@TypeOf(self.env.cells.items[0]), "kind") =
                if (d.params.len == 0) .let_val else .op_let;
            head = try self.emit_cell(head, d.name, kind, id, 0);
        }
        for (self.env.cells.items[first..]) |*cell| cell.b = head;
        assert(head == scope or head >= first);
        return head;
    }

    fn bind_def(
        self: Context,
        id: ast.DefId,
        base: u32,
        t: Term,
        args_r: ast.RangeSlice,
    ) Error!?Term {
        const d = self.store.defs.items[id];
        if (d.is_recursive) return null;
        if (d.body == none or d.inst_id != none or d.params.len != args_r.len) return error.Bail;
        assert(base < self.env.cells.items.len);
        assert(d.body < self.store.nodes.items.len);
        var head = base;
        const params = ast.AstStore.get_slice(ast.Param, &self.store.params, d.params);
        for (params, self.args(args_r)) |p, arg| {
            if (p.arity != 0) return error.Bail;
            head = try self.emit_cell(head, p.name, .thunk, arg, t.env);
        }
        return .{ .node = d.body, .env = head };
    }

    fn lookup(self: Context, t: Term, name: ast.StrId) ?u32 {
        assert(name < self.env.strings.count());
        var cursor = t.env;
        while (self.env.cells.items[cursor].kind != .root) {
            const cell = self.env.cells.items[cursor];
            if (cell.name == name) return cursor;
            assert(cell.next < cursor);
            cursor = cell.next;
        }
        return null;
    }

    fn resolve_override_def(
        self: Context,
        def_id0: ast.DefId,
        scope0: u32,
    ) Error!?struct { def: ast.DefId, scope: u32 } {
        assert(def_id0 < self.store.defs.items.len);
        assert(scope0 < self.env.scopes.items.len);
        var def_id = def_id0;
        var scope = scope0;
        for (0..32) |_| {
            const ov = self.env.def_over.get(def_id) orelse
                return .{ .def = def_id, .scope = scope };
            if (ov.val != value.none or ov.builtin != none) return null;
            if (ov.table_len > 0 or ov.def == none) return error.Bail;
            def_id = ov.def;
            scope = self.env.over_scope(ov);
        }
        return error.Bail;
    }

    fn expand_name(
        self: Context,
        t: Term,
        name: ast.StrId,
        alias: ast.StrId,
        args_r: ast.RangeSlice,
    ) Error!?Term {
        assert(t.env < self.env.cells.items.len);
        assert(name < self.env.strings.count());
        const r = self.env.resolve_ref(name, alias, t.env, self.args(args_r)) catch |err|
            return eval_error(err);
        if (r.skip > args_r.len) return error.Bail;
        const rem: ast.RangeSlice = .{ .start = args_r.start + r.skip, .len = args_r.len - r.skip };
        switch (r.kind) {
            .local => {
                if (r.skip != 0) return error.Bail;
                const c = self.env.cells.items[r.cell];
                return switch (c.kind) {
                    .thunk => if (rem.len == 0) .{ .node = c.a, .env = c.b } else error.Bail,
                    .let_val, .op_let => self.bind_def(c.a, c.b, t, rem),
                    .val => null,
                    else => error.Bail,
                };
            },
            .expr => {
                if (rem.len != 0) return error.Bail;
                return .{ .node = r.node, .env = r.env };
            },
            .sym => switch (r.sym.kind) {
                .def => {
                    const target_def = (try self.resolve_override_def(r.sym.id, r.scope)) orelse
                        return null;
                    const base = self.env.scopes.items[target_def.scope].root;
                    return self.bind_def(target_def.def, base, t, rem);
                },
                .constant => {
                    const ov = self.env.const_vals.get(r.name) orelse return null;
                    if (ov.val != value.none or ov.builtin != none) return null;
                    if (ov.table_len > 0 or ov.def == none) return error.Bail;
                    const target_def = (try self.resolve_override_def(
                        ov.def,
                        self.env.over_scope(ov),
                    )) orelse return null;
                    const base = self.env.scopes.items[target_def.scope].root;
                    return self.bind_def(target_def.def, base, t, rem);
                },
                else => return null,
            },
            else => return null,
        }
    }

    fn is_recursive_call(self: Context, t: Term) bool {
        assert(t.node < self.store.nodes.items.len);
        assert(t.env < self.env.cells.items.len);
        const name, const alias, const args_r = switch (self.expr(t)) {
            .ident => |n| .{ n.name, n.module_alias, ast.RangeSlice{} },
            .apply => |n| .{ n.op_name, n.module_alias, n.args },
            else => return false,
        };
        const r = self.env.resolve_ref(name, alias, t.env, self.args(args_r)) catch return false;
        return switch (r.kind) {
            .local => blk: {
                const c = self.env.cells.items[r.cell];
                break :blk (c.kind == .let_val or c.kind == .op_let) and
                    self.store.defs.items[c.a].is_recursive;
            },
            .sym => switch (r.sym.kind) {
                .def => blk: {
                    const td = (self.resolve_override_def(
                        r.sym.id,
                        r.scope,
                    ) catch return false) orelse break :blk false;
                    break :blk self.store.defs.items[td.def].is_recursive;
                },
                .constant => blk: {
                    const ov = self.env.const_vals.get(r.name) orelse break :blk false;
                    if (ov.val != value.none or ov.builtin != none or ov.def == none) {
                        break :blk false;
                    }
                    const td = (self.resolve_override_def(
                        ov.def,
                        self.env.over_scope(ov),
                    ) catch return false) orelse break :blk false;
                    break :blk self.store.defs.items[td.def].is_recursive;
                },
                else => false,
            },
            else => false,
        };
    }

    fn expand(self: Context, first: Term) Error!Term {
        var t = first;
        for (0..256) |_| {
            const next: ?Term = switch (self.expr(t)) {
                .ident => |n| try self.expand_name(t, n.name, n.module_alias, .{}),
                .apply => |n| try self.expand_name(t, n.op_name, n.module_alias, n.args),
                .let_in => |l| .{ .node = l.body, .env = try self.let_scope(t.env, l) },
                else => null,
            };
            t = next orelse return t;
            assert(t.node < self.store.nodes.items.len);
            assert(t.env < self.env.cells.items.len);
        }
        return error.Bail;
    }

    fn variable(self: Context, t: Term) ?u6 {
        const n = self.expr(t);
        const name, const alias = switch (n) {
            .ident => |x| .{ x.name, x.module_alias },
            .apply => |x| if (x.args.len == 0) .{ x.op_name, x.module_alias } else return null,
            else => return null,
        };
        const r = self.env.resolve_ref(name, alias, t.env, &.{}) catch return null;
        if (r.kind != .sym or r.sym.kind != .variable) return null;
        if (self.env.scopes.items[r.scope].inst != none) return null;
        const index = self.env.var_index.get(r.name) orelse return null;
        assert(index < self.env.vars.items.len);
        assert(index < 64);
        return @intCast(index);
    }

    fn target(self: Context, term: Term, init: bool) Error!?u6 {
        assert(term.node != none);
        assert(self.env.var_count() <= 64);
        var t = try self.expand(term);
        const n = self.expr(t);
        if (!init) {
            if (n != .op or n.op.kind != .prime) return null;
            assert(n.op.args.len == 1);
            t = try self.expand(t.with(self.args(n.op.args)[0]));
        }
        if (self.variable(t)) |index| {
            assert(index < self.env.vars.items.len);
            return index;
        }
        return null;
    }

    fn elements(self: Context, id: Id, cap: u32) Error![]const Id {
        const p = &self.env.pool;
        if (id == none or !p.is_set(id) or !p.enumerable(id)) return error.Bail;
        const size = p.set_size(id) catch |err| return eval_error(err);
        if (size < 0 or size > cap) return error.Bail;
        const set = p.elems(id) catch |err| return eval_error(err);
        const len = p.elem_count(set);
        assert(len == size);
        assert(len <= cap);
        const out = try self.gpa.alloc(Id, len);
        for (out, 0..) |*item, i| item.* = p.elem_at(set, @intCast(i));
        return out;
    }

    fn same(self: Context, a: Id, b: Id) Error!bool {
        assert(a != value.none);
        assert(b != value.none);
        return self.env.pool.value_eq(a, b) catch |err| return eval_error(err);
    }

    fn find(self: Context, xs: []const Id, needle: Id) Error!?u32 {
        assert(xs.len <= max_items);
        assert(needle != value.none);
        for (xs, 0..) |id, i| if (try self.same(id, needle)) return @intCast(i);
        return null;
    }

    fn equal_items(self: Context, lhs: []const Id, rhs: []const Id) Error!bool {
        assert(lhs.len <= max_items);
        assert(rhs.len <= max_items);
        if (lhs.len != rhs.len) return false;
        for (lhs, rhs) |a, b| if (!try self.same(a, b)) return false;
        return true;
    }

    fn bind_element(self: Context, t: Term, b: ast.Bound, id: Id) Error!Term {
        assert(t.env < self.env.cells.items.len);
        assert(id != none);
        const names = ast.AstStore.get_slice(ast.StrId, &self.store.str_ids, b.names);
        if (!b.is_tuple and names.len != 1) return error.Bail;
        const p = &self.env.pool;
        if (b.is_tuple and (p.tag(id) != .tuple or p.get(id).n != names.len)) return error.Bail;
        assert(names.len > 0);
        var result = t;
        for (names, 0..) |name, i| {
            const v = if (b.is_tuple) p.kid(id, @intCast(i)) else id;
            assert(v != none);
            result.env = try self.emit_cell(result.env, name, .val, v, 0);
        }
        return result;
    }

    fn flatten(self: Context, root: Term, out: *std.ArrayList(Term)) Error!void {
        assert(root.node < self.store.nodes.items.len);
        assert(root.env < self.env.cells.items.len);
        var pending: std.ArrayList(Term) = .empty;
        defer pending.deinit(self.gpa);
        try pending.append(self.gpa, root);
        var visits: u32 = 0;
        while (pending.pop()) |term| {
            visits += 1;
            if (visits > max_work) return error.Bail;
            const t = try self.expand(term);
            const n = self.expr(t);
            if (n == .op and (n.op.kind == .and_op or n.op.kind == .conj_list)) {
                const args_ = self.args(n.op.args);
                assert(args_.len > 0);
                var i = args_.len;
                while (i > 0) {
                    i -= 1;
                    try pending.append(self.gpa, t.with(args_[i]));
                }
            } else try out.append(self.gpa, t);
        }
        assert(visits > 0);
    }
};

fn eval_error(err: eval.Error) Error {
    return switch (err) {
        error.EvalFailed => error.Bail,
        error.OutOfMemory => error.OutOfMemory,
    };
}

fn range_int(ctx: Context, xs: []const Id) ?ir.IntRange {
    assert(xs.len <= max_items);
    if (xs.len == 0) return null;
    const pool = &ctx.env.pool;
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

fn scalar_domain(ctx: Context, id: Id) Error!Scalar {
    const p = &ctx.env.pool;
    assert(id != none);
    const e = p.get(id);
    if (e.tag == .interval) {
        const lo = std.math.cast(i32, e.i) orelse return error.Bail;
        const hi = std.math.cast(i32, p.interval_hi(id)) orelse return error.Bail;
        if (lo > hi) return error.Bail;
        return .{ .integer = .{ .lo = lo, .hi = hi } };
    }
    if (e.tag == .subset) {
        return .{ .subset = try ctx.elements(e.a, 64) };
    }
    const xs = try ctx.elements(id, max_items);
    if (xs.len == 0) return error.Bail;
    assert(xs.len <= max_items);
    if (range_int(ctx, xs)) |r| return .{ .integer = r };
    const tag = p.tag(xs[0]);
    for (xs) |x| if (p.tag(x) != tag) return error.Bail;
    if (tag == .bool_v and xs.len == 2) return .boolean;
    if (tag != .str_v and tag != .model_v and tag != .int_v) return error.Bail;
    assert(xs[0] != none);
    return .{ .enumeration = xs };
}

fn membership_hint(ctx: Context, hint: *Hint, kind: ast.OpKind, id: Id) Error!void {
    assert(kind == .in_set or kind == .subseteq);
    if (hint.domain != null) return;
    const p = &ctx.env.pool;
    const e = p.get(id);
    if (kind == .subseteq or e.tag == .subset) {
        const elems = try ctx.elements(if (kind == .subseteq) id else e.a, 64);
        hint.domain = .{ .subset = elems };
        return;
    }
    switch (e.tag) {
        .fcn_set => {
            const keys = try ctx.elements(e.a, max_items);
            const elem = try scalar_domain(ctx, e.b);
            hint.domain = .{ .function = .{ .keys = keys, .elem = elem } };
        },
        .rec_set => {
            if (e.n == 0 or e.n > max_items) return error.Bail;
            const fields = try ctx.gpa.alloc(RecordField, e.n);
            for (fields, 0..) |*f, i| {
                const name = p.kid(id, @intCast(i));
                const dom_id = p.kid(id, @intCast(e.n + i));
                f.* = .{ .name = name, .scalar = try scalar_domain(ctx, dom_id) };
            }
            hint.domain = .{ .record = fields };
        },
        .seq_set => {
            const elem = try scalar_domain(ctx, e.a);
            hint.sequence_elem = elem;
        },
        else => {
            const scalar = try scalar_domain(ctx, id);
            hint.domain = switch (scalar) {
                .boolean => .boolean,
                .integer => |r| .{ .integer = r },
                .enumeration => |xs| .{ .enumeration = xs },
                .subset => |xs| .{ .subset = xs },
            };
        },
    }
    assert(hint.domain != null or hint.sequence_elem != null);
}

const VarElemBind = struct { name: ast.StrId, var_idx: u6 };

fn add_subset_elem(ctx: Context, sh: *ScalarHint, id: Id) Error!void {
    assert(sh.subset_elems.items.len <= 64);
    assert(id != none);
    if (try ctx.find(sh.subset_elems.items, id) != null) return;
    if (sh.subset_elems.items.len == 64) return error.Bail;
    try sh.subset_elems.append(ctx.gpa, id);
}

fn scalar_literal_hint(ctx: Context, sh: *ScalarHint, id: Id) Error!void {
    assert(sh.enums.items.len <= max_items);
    assert(id != none);
    const p = &ctx.env.pool;
    const e = p.get(id);
    switch (e.tag) {
        .bool_v => sh.bool_seen = true,
        .int_v => {
            const v = std.math.cast(i32, e.i) orelse return error.Bail;
            sh.lo = @min(sh.lo, v);
            sh.hi = @max(sh.hi, v);
            assert(sh.lo <= sh.hi);
        },
        .str_v, .model_v => {
            if (try ctx.find(sh.enums.items, id) != null) return;
            if (sh.enums.items.len == max_items) return error.Bail;
            try sh.enums.append(ctx.gpa, id);
        },
        .set_enum, .interval, .cross, .cup, .cap, .diff, .union_set, .filter_set => {
            const xs = ctx.elements(id, 64) catch |err| switch (err) {
                error.Bail => return,
                error.OutOfMemory => return err,
            };
            if (xs.len == 0) {
                sh.empty_set_seen = true;
            } else {
                for (xs) |x| try add_subset_elem(ctx, sh, x);
            }
        },
        else => {},
    }
}

fn ensure_fcn_hint(ctx: Context, hint: *Hint, keys: []const Id) Error!*ScalarHint {
    assert(keys.len <= max_items);
    assert(hint.domain == null);
    if (hint.fcn_keys) |have| {
        if (!try ctx.equal_items(have, keys)) return error.Bail;
        return hint.fcn_elem.?;
    }
    const sh = try ctx.gpa.create(ScalarHint);
    sh.* = .{};
    hint.fcn_keys = keys;
    hint.fcn_elem = sh;
    return sh;
}

fn ensure_rec_hint(ctx: Context, hint: *Hint, names: []const ast.StrId) Error![]ScalarHint {
    assert(names.len > 0 and names.len <= max_items);
    assert(hint.domain == null);
    if (hint.rec_names) |have| {
        if (!std.mem.eql(ast.StrId, have, names)) return error.Bail;
        return hint.rec_elems.?;
    }
    const dup = try ctx.gpa.dupe(ast.StrId, names);
    const elems = try ctx.gpa.alloc(ScalarHint, names.len);
    @memset(elems, .{});
    hint.rec_names = dup;
    hint.rec_elems = elems;
    return elems;
}

fn constant_compound_hint(ctx: Context, hint: *Hint, id: Id) Error!bool {
    assert(hint.domain == null);
    assert(id != none);
    const p = &ctx.env.pool;
    const e = p.get(id);
    if (e.tag == .record and e.n > 0 and e.n <= max_items) {
        var names: [max_items]ast.StrId = undefined;
        for (0..e.n) |i| names[i] = p.kid(id, @intCast(i));
        const elems = ensure_rec_hint(ctx, hint, names[0..e.n]) catch |err| switch (err) {
            error.Bail => return true,
            error.OutOfMemory => return err,
        };
        for (0..e.n) |i| try scalar_literal_hint(ctx, &elems[i], p.kid(id, @intCast(e.n + i)));
        return true;
    }
    if (e.tag == .fcn and e.n > 0 and e.n <= max_items) {
        const keys = try ctx.gpa.alloc(Id, e.n);
        for (0..e.n) |i| keys[i] = p.kid(id, @intCast(i));
        const sh = ensure_fcn_hint(ctx, hint, keys) catch |err| switch (err) {
            error.Bail => return true,
            error.OutOfMemory => return err,
        };
        for (0..e.n) |i| try scalar_literal_hint(ctx, sh, p.kid(id, @intCast(e.n + i)));
        return true;
    }
    return false;
}

fn literal_hint(ctx: Context, hint: *Hint, id: Id) Error!void {
    assert(hint.scalar.enums.items.len <= max_items);
    assert(id != none);
    if (hint.domain != null) return;
    if (try constant_compound_hint(ctx, hint, id)) return;
    try scalar_literal_hint(ctx, &hint.scalar, id);
}

fn collect_hint(
    ctx: Context,
    hints: []Hint,
    t: Term,
    is_action: bool,
    binds: []const VarElemBind,
) Error!void {
    const n = ctx.expr(t);
    if (n != .op or n.op.args.len != 2) return;
    const kind = n.op.kind;
    const xs = ctx.args(n.op.args);
    assert(xs.len == 2);
    assert(hints.len == ctx.env.var_count());
    const lhs = t.with(xs[0]);
    const rhs = t.with(xs[1]);
    switch (kind) {
        .lt, .le, .gt, .ge => {
            const expanded = try ctx.expand(lhs);
            if (kind == .lt or kind == .le) try length_hint(ctx, hints, expanded, rhs, kind);
            if (!is_action) return;
            const id = (try ctx.constant(rhs)) orelse return;
            if (ctx.env.pool.tag(id) != .int_v) return;
            if (ctx.variable(expanded)) |index| {
                try scalar_literal_hint(ctx, &hints[index].scalar, id);
                return;
            }
            const en = ctx.expr(expanded);
            if (en == .fcn_apply) {
                const f_idx = ctx.variable(try ctx.expand(expanded.with(en.fcn_apply.fcn))) orelse
                    return;
                if (hints[f_idx].fcn_elem) |sh| try scalar_literal_hint(ctx, sh, id);
            } else if (en == .field_access) {
                const r_idx = ctx.variable(
                    try ctx.expand(expanded.with(en.field_access.rec)),
                ) orelse return;
                const names = hints[r_idx].rec_names orelse return;
                for (names, 0..) |nm, k| {
                    if (nm == en.field_access.field) {
                        try scalar_literal_hint(ctx, &hints[r_idx].rec_elems.?[k], id);
                        break;
                    }
                }
            }
        },
        .eq, .in_set, .subseteq => {
            const index = (try ctx.target(lhs, !is_action)) orelse return;
            if (kind == .eq) return assignment_hint(ctx, &hints[index], rhs, binds);
            var rhs_base = rhs;
            if (kind == .in_set) {
                for (0..8) |_| {
                    const exp = try ctx.expand(rhs_base);
                    const en = ctx.expr(exp);
                    if (en != .set_filter or en.set_filter.bound.set_node == none) break;
                    rhs_base = exp.with(en.set_filter.bound.set_node);
                }
            }
            const id = (try ctx.constant(rhs_base)) orelse return;
            membership_hint(ctx, &hints[index], kind, id) catch |err| switch (err) {
                error.Bail => {},
                error.OutOfMemory => return err,
            };
        },
        else => {},
    }
}

fn lookup_elem_bind(ctx: Context, t: Term, binds: []const VarElemBind) ?u6 {
    const n = ctx.expr(t);
    const name = switch (n) {
        .ident => |x| if (x.module_alias == none) x.name else return null,
        else => return null,
    };
    if (ctx.lookup(t, name) != null) return null;
    assert(name < ctx.env.strings.count());
    var i = binds.len;
    while (i > 0) {
        i -= 1;
        if (binds[i].name == name) return binds[i].var_idx;
    }
    return null;
}

fn scalar_term_hint(
    ctx: Context,
    sh: *ScalarHint,
    rhs: Term,
    binds: []const VarElemBind,
) Error!void {
    assert(rhs.node < ctx.store.nodes.items.len);
    assert(rhs.env < ctx.env.cells.items.len);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, rhs);
    var visits: u32 = 0;
    while (work.pop()) |term| {
        visits += 1;
        if (visits > max_work) return error.Bail;
        const t = try ctx.expand(term);
        if (try ctx.constant(t)) |id| {
            try scalar_literal_hint(ctx, sh, id);
            continue;
        }
        const n = ctx.expr(t);
        if (n == .if_expr) {
            try work.append(ctx.gpa, t.with(n.if_expr.else_br));
            try work.append(ctx.gpa, t.with(n.if_expr.then_br));
            continue;
        }
        if (n == .op) switch (n.op.kind) {
            .cup, .set_diff, .cap => {
                const args_ = ctx.args(n.op.args);
                if (args_.len == 2) {
                    try work.append(ctx.gpa, t.with(args_[1]));
                    try work.append(ctx.gpa, t.with(args_[0]));
                }
            },
            .set_enum => {
                const args_ = ctx.args(n.op.args);
                if (args_.len == 0) sh.empty_set_seen = true;
                for (args_) |arg| {
                    const at = try ctx.expand(t.with(arg));
                    if (try ctx.constant(at)) |id| {
                        try add_subset_elem(ctx, sh, id);
                    } else if (lookup_elem_bind(ctx, at, binds)) |vi| {
                        sh.subset_from_vars |= var_bit(vi);
                    }
                }
            },
            else => {},
        };
    }
}

fn fcn_def_hint(
    ctx: Context,
    hint: *Hint,
    t: Term,
    ctor: @FieldType(ast.Expr, "fcn_def"),
    binds: []const VarElemBind,
) Error!void {
    assert(hint.domain == null);
    assert(ctor.body != none);
    if (ctor.rec_name != none or ctor.bounds.len != 1) return;
    const b = ctx.store.bounds.items[ctor.bounds.start];
    if (b.set_node == none) return;
    const set = (try ctx.constant(t.with(b.set_node))) orelse return;
    const keys = ctx.elements(set, max_items) catch |err| switch (err) {
        error.Bail => return,
        error.OutOfMemory => return err,
    };
    if (keys.len == 0) return;
    const sh = ensure_fcn_hint(ctx, hint, keys) catch |err| switch (err) {
        error.Bail => return,
        error.OutOfMemory => return err,
    };
    for (keys) |key| {
        const body = ctx.bind_element(t.with(ctor.body), b, key) catch |err| switch (err) {
            error.Bail => continue,
            error.OutOfMemory => return err,
        };
        try scalar_term_hint(ctx, sh, body, binds);
    }
}

fn record_ctor_hint(
    ctx: Context,
    hint: *Hint,
    t: Term,
    r: ast.RangeSlice,
    binds: []const VarElemBind,
) Error!void {
    assert(hint.domain == null);
    assert(r.start <= ctx.store.field_nodes.items.len);
    const fns = ast.AstStore.get_slice(ast.FieldNode, &ctx.store.field_nodes, r);
    if (fns.len == 0 or fns.len > max_items) return;
    var order: [max_items]u32 = undefined;
    for (fns, 0..) |fd, k| {
        var j = k;
        while (j > 0 and fns[order[j - 1]].name > fd.name) : (j -= 1) order[j] = order[j - 1];
        order[j] = @intCast(k);
    }
    var names: [max_items]ast.StrId = undefined;
    for (0..fns.len) |i| names[i] = fns[order[i]].name;
    const elems = ensure_rec_hint(ctx, hint, names[0..fns.len]) catch |err| switch (err) {
        error.Bail => return,
        error.OutOfMemory => return err,
    };
    for (0..fns.len) |i| {
        try scalar_term_hint(ctx, &elems[i], t.with(fns[order[i]].node), binds);
    }
}

fn except_hint(
    ctx: Context,
    hint: *Hint,
    t: Term,
    ex: @FieldType(ast.Expr, "except"),
    binds: []const VarElemBind,
) Error!void {
    assert(hint.domain == null);
    assert(ex.base != none);
    const updates = ast.AstStore.get_slice(ast.ExceptUpdate, &ctx.store.except_updates, ex.updates);
    for (updates) |u| {
        if (u.path.len != 1) continue;
        const path = ctx.store.except_paths.items[u.path.start];
        if (path.is_field) {
            const names = hint.rec_names orelse continue;
            const elems = hint.rec_elems.?;
            for (names, 0..) |nm, i| {
                if (nm == path.field_name) {
                    try scalar_term_hint(ctx, &elems[i], t.with(u.value), binds);
                    break;
                }
            }
        } else if (hint.fcn_elem) |sh| {
            try scalar_term_hint(ctx, sh, t.with(u.value), binds);
        }
    }
}

fn assignment_hint(
    ctx: Context,
    hint: *Hint,
    rhs: Term,
    binds: []const VarElemBind,
) Error!void {
    if (hint.domain != null) return;
    assert(rhs.node < ctx.store.nodes.items.len);
    assert(rhs.env < ctx.env.cells.items.len);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, rhs);
    var visits: u32 = 0;
    while (work.pop()) |term| {
        visits += 1;
        if (visits > max_work) return error.Bail;
        const t = try ctx.expand(term);
        if (try ctx.constant(t)) |id| {
            try literal_hint(ctx, hint, id);
            continue;
        }
        const n = ctx.expr(t);
        switch (n) {
            .if_expr => |b| {
                try work.append(ctx.gpa, t.with(b.else_br));
                try work.append(ctx.gpa, t.with(b.then_br));
            },
            .fcn_def => |c| try fcn_def_hint(ctx, hint, t, c, binds),
            .record => |r| try record_ctor_hint(ctx, hint, t, r, binds),
            .except => |ex| try except_hint(ctx, hint, t, ex, binds),
            .op => try scalar_term_hint(ctx, &hint.scalar, t, binds),
            else => {},
        }
    }
    assert(visits > 0);
}

fn builtin_call(ctx: Context, t: Term) ?stdlib.Fn {
    const n = ctx.expr(t);
    if (n != .apply) return null;
    assert(n.apply.op_name < ctx.env.strings.count());
    const r = ctx.env.resolve_ref(
        n.apply.op_name,
        n.apply.module_alias,
        t.env,
        ctx.args(n.apply.args),
    ) catch return null;
    if (r.skip != 0) return null;
    if (r.kind == .builtin) {
        assert(r.builtin < stdlib.table.len);
        return stdlib.table[r.builtin].info.id;
    }
    if (r.kind == .sym and r.sym.kind == .def) {
        if (ctx.env.def_over.get(r.sym.id)) |ov| {
            if (ov.builtin != none) return stdlib.table[ov.builtin].info.id;
        }
    } else if (r.kind == .sym and r.sym.kind == .constant) {
        if (ctx.env.const_vals.get(r.name)) |ov| {
            if (ov.builtin != none) return stdlib.table[ov.builtin].info.id;
        }
    }
    return null;
}

fn length_hint(ctx: Context, hints: []Hint, lhs: Term, rhs: Term, kind: ast.OpKind) Error!void {
    if (builtin_call(ctx, lhs) != .len) return;
    const n = ctx.expr(lhs);
    if (n.apply.args.len != 1) return;
    const index = ctx.variable(try ctx.expand(lhs.with(ctx.args(n.apply.args)[0]))) orelse return;
    const raw = (try ctx.constant(rhs)) orelse return;
    const v = ctx.env.pool.get(raw);
    if (v.tag != .int_v or v.i < 0 or v.i > 510) return;
    assert(index < hints.len);
    const slack: u16 = if (kind == .lt) 1 else 2;
    hints[index].length = @max(hints[index].length orelse 0, @as(u16, @intCast(v.i)) + slack);
    assert(hints[index].length.? >= v.i);
}

const InferItem = struct { term: Term, bind_len: u32 };

fn infer_pred_quant(
    ctx: Context,
    t: Term,
    q: @FieldType(ast.Expr, "quant"),
    bind_len: u32,
    work: *std.ArrayList(InferItem),
    binds: *std.ArrayList(VarElemBind),
) Error!void {
    assert(q.body != none);
    assert(bind_len <= binds.items.len);
    const terms = bound_terms(ctx, t.with(q.body), q.bounds) catch |err| switch (err) {
        error.Bail => null,
        error.OutOfMemory => return err,
    };
    if (terms) |xs| {
        var i = xs.len;
        while (i > 0) {
            i -= 1;
            try work.append(ctx.gpa, .{ .term = xs[i], .bind_len = bind_len });
        }
        return;
    }
    const b = ctx.store.bounds.items[q.bounds.start];
    if (q.bounds.len != 1 or b.is_tuple or b.set_node == none) return;
    const set_t = try ctx.expand(t.with(b.set_node));
    const vi = ctx.variable(set_t) orelse return;
    const names = ast.AstStore.get_slice(ast.StrId, &ctx.store.str_ids, b.names);
    for (names) |nm| try binds.append(ctx.gpa, .{ .name = nm, .var_idx = vi });
    try work.append(ctx.gpa, .{ .term = t.with(q.body), .bind_len = @intCast(binds.items.len) });
}

fn infer_pred(ctx: Context, hints: []Hint, root: Term, is_action: bool) Error!void {
    assert(hints.len == ctx.env.var_count());
    assert(root.node < ctx.store.nodes.items.len);
    var work: std.ArrayList(InferItem) = .empty;
    defer work.deinit(ctx.gpa);
    var binds: std.ArrayList(VarElemBind) = .empty;
    defer binds.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .term = root, .bind_len = 0 });
    var visits: u32 = 0;
    while (work.pop()) |item| {
        visits += 1;
        if (visits > max_work) return error.Bail;
        binds.shrinkRetainingCapacity(item.bind_len);
        const t = try ctx.expand(item.term);
        const n = ctx.expr(t);
        if (n == .op) switch (n.op.kind) {
            .and_op, .conj_list, .or_op, .disj_list => {
                const args = ctx.args(n.op.args);
                var i = args.len;
                while (i > 0) {
                    i -= 1;
                    try work.append(ctx.gpa, .{
                        .term = t.with(args[i]),
                        .bind_len = item.bind_len,
                    });
                }
                continue;
            },
            else => {},
        };
        if (n == .if_expr) {
            try work.append(ctx.gpa, .{
                .term = t.with(n.if_expr.else_br),
                .bind_len = item.bind_len,
            });
            try work.append(ctx.gpa, .{
                .term = t.with(n.if_expr.then_br),
                .bind_len = item.bind_len,
            });
            continue;
        }
        if (n == .quant) {
            try infer_pred_quant(ctx, t, n.quant, item.bind_len, &work, &binds);
            continue;
        }
        try collect_hint(ctx, hints, t, is_action, binds.items);
    }
    assert(visits > 0);
}

fn propagate_subsets(ctx: Context, hints: []Hint) Error!void {
    assert(hints.len == ctx.env.var_count());
    assert(hints.len <= 64);
    for (0..hints.len) |_| {
        var changed = false;
        for (hints) |*dst| {
            var mask = dst.scalar.subset_from_vars;
            while (mask != 0) {
                const src_i: u6 = @intCast(@ctz(mask));
                mask &= mask - 1;
                const elems: []const Id = if (hints[src_i].domain) |d|
                    (if (d == .subset) d.subset else continue)
                else
                    hints[src_i].scalar.subset_elems.items;
                for (elems) |id| {
                    const before = dst.scalar.subset_elems.items.len;
                    add_subset_elem(ctx, &dst.scalar, id) catch |err| switch (err) {
                        error.Bail => break,
                        error.OutOfMemory => return err,
                    };
                    if (dst.scalar.subset_elems.items.len != before) changed = true;
                }
            }
        }
        if (!changed) break;
    }
}

fn infer_layout(ctx: Context) Error!StateLayout {
    const num = ctx.env.var_count();
    assert(num > 0);
    assert(num <= 64);
    var hints: [64]Hint = @splat(.{});
    const env = ctx.env;
    if (env.strings.lookup("TypeOK")) |name| {
        const r = env.resolve_ref(name, none, env.root_env(), &.{}) catch null;
        if (r) |res| if (res.kind == .sym and res.sym.kind == .def) {
            const def = ctx.store.defs.items[res.sym.id];
            if (def.params.len == 0 and def.body != none and def.inst_id == none) {
                try infer_pred(ctx, hints[0..num], .{
                    .node = def.body,
                    .env = env.scopes.items[res.scope].root,
                }, false);
            }
        };
    }
    inline for (.{ env.invariants.items, env.constraints.items, env.init_preds.items }) |preds| {
        for (preds) |p| {
            try infer_pred(ctx, hints[0..num], .{ .node = p.node, .env = p.env }, false);
        }
    }
    for (env.actions.items) |a| {
        try infer_pred(ctx, hints[0..num], .{ .node = a.node, .env = a.env }, true);
    }
    try propagate_subsets(ctx, hints[0..num]);
    const vars = try ctx.gpa.alloc(Variable, num);
    var offset: u32 = 0;
    for (vars, hints[0..num], 0..) |*v, hint, i| {
        var d = try hint.finish(ctx.gpa);
        const slot: u6 = @intCast(i);
        const width: u32 = switch (d) {
            .function => |f| @as(u32, f.elem.field(0, slot).width) * @as(u32, @intCast(f.keys.len)),
            .sequence => |s| @as(u32, s.elem.field(0, slot).width) * s.capacity +
                @as(u32, 16 - @clz(s.capacity)),
            .record => |fields| rec_w: {
                const mut = @constCast(fields);
                var w: u32 = 0;
                for (mut) |*f| {
                    const fw = f.scalar.field(0, slot).width;
                    if (offset + w + fw >= 512) return error.Bail;
                    f.offset = @intCast(offset + w);
                    f.width = fw;
                    w += fw;
                }
                d = .{ .record = mut };
                break :rec_w w;
            },
            else => (try Scalar.from(d)).field(0, slot).width,
        };
        if (offset + width >= 512) return error.Bail;
        v.* = .{ .domain = d, .offset = @intCast(offset), .width = @intCast(width) };
        offset += width;
    }
    return .{ .variables = vars, .total_bits = offset };
}

const int_type: Scalar = .{ .integer = .{
    .lo = std.math.minInt(i32),
    .hi = std.math.maxInt(i32),
} };

fn var_bit(index: u6) u64 {
    return @as(u64, 1) << index;
}

fn narrow_int(ctx: Context, id: Id) Error!i32 {
    assert(id != none);
    if (ctx.env.pool.tag(id) != .int_v) return error.Bail;
    const raw = ctx.env.pool.int_of(id);
    const n = std.math.cast(i32, raw) orelse return error.Bail;
    assert(@as(i64, n) == raw);
    return n;
}

fn scalar_compatible(ctx: Context, have: Scalar, want: Scalar) Error!bool {
    assert(have != .enumeration or have.enumeration.len > 0);
    assert(want != .enumeration or want.enumeration.len > 0);
    if (std.meta.activeTag(have) != std.meta.activeTag(want)) return false;
    return switch (have) {
        .integer, .boolean => true,
        .enumeration => |xs| ctx.equal_items(xs, want.enumeration),
        .subset => |xs| ctx.equal_items(xs, want.subset),
    };
}

fn scalar_code(ctx: Context, scalar: Scalar, id: Id) Error!u64 {
    assert(id != none);
    const p = &ctx.env.pool;
    switch (scalar) {
        .boolean => {
            if (p.tag(id) != .bool_v) return error.Bail;
            return @intFromBool(p.bool_of(id));
        },
        .integer => return ir.int_value(try narrow_int(ctx, id)),
        .enumeration => |xs| {
            const n = (try ctx.find(xs, id)) orelse return error.Bail;
            assert(n < xs.len);
            return n;
        },
        .subset => |xs| {
            var bits: u64 = 0;
            for (try ctx.elements(id, 64)) |x| {
                const index = (try ctx.find(xs, x)) orelse return error.Bail;
                assert(index < xs.len);
                bits |= var_bit(@intCast(index));
            }
            return bits;
        },
    }
}

fn term_list(ctx: Context, t: Term, xs: []const ast.NodeId) Error![]const Term {
    assert(t.env < ctx.env.cells.items.len);
    const out = try ctx.gpa.alloc(Term, xs.len);
    for (out, xs) |*o, id| o.* = t.with(id);
    assert(out.len == xs.len);
    return out;
}

fn check_binders(ctx: Context, bounds: []const ast.Bound) Error!void {
    assert(bounds.len <= ctx.store.bounds.items.len);
    var names: [64]ast.StrId = undefined;
    var count: u32 = 0;
    for (bounds) |b| {
        const ids = ast.AstStore.get_slice(ast.StrId, &ctx.store.str_ids, b.names);
        if (ids.len == 0 or ids.len > names.len - count) return error.Bail;
        for (ids) |id| {
            if (std.mem.indexOfScalar(ast.StrId, names[0..count], id) != null) return error.Bail;
            names[count] = id;
            count += 1;
        }
    }
    assert(count <= names.len);
}

fn bound_terms(ctx: Context, t: Term, bounds: ast.RangeSlice) Error![]const Term {
    const bs = ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, bounds);
    assert(bs.len == bounds.len);
    try check_binders(ctx, bs);
    var terms: []const Term = try ctx.gpa.dupe(Term, &.{t});
    // Bind sets in reverse odometer order, evaluating each in the outer environment.
    var b = bs.len;
    while (b > 0) {
        b -= 1;
        var bound = bs[b];
        if (bound.set_node == none or bound.names.len == 0) return error.Bail;
        const set = (try ctx.constant(t.with(bound.set_node))) orelse return error.Bail;
        const elements = try ctx.elements(set, max_items);
        if (bound.is_tuple) {
            terms = try expand_bound(ctx, terms, bound, elements);
        } else {
            var name = bound.names.len;
            bound.names.len = 1;
            const start = bound.names.start;
            while (name > 0) {
                name -= 1;
                bound.names.start = start + name;
                terms = try expand_bound(ctx, terms, bound, elements);
            }
        }
    }
    assert(terms.len <= max_items);
    return terms;
}

fn expand_bound(
    ctx: Context,
    terms: []const Term,
    bound: ast.Bound,
    elements: []const Id,
) Error![]const Term {
    if (elements.len * terms.len > max_items) return error.Bail;
    const next = try ctx.gpa.alloc(Term, elements.len * terms.len);
    var i: u32 = 0;
    for (terms) |base| for (elements) |id| {
        next[i] = try ctx.bind_element(base, bound, id);
        i += 1;
    };
    assert(i == next.len);
    assert(next.len <= max_items);
    return next;
}

const VarRead = struct { index: u6, source: ir.StateSource };

// The comptime factory specializes the flat tape builder for the selected word size.
noinline fn Compiler(comptime Word: type) type {
    return struct {
        const Self = @This();
        const Op = ir.BytecodeOp(Word);
        const Ops = ir.PackedOps(Word);
        const Rule = ir.BitRule(Word);

        const DynQuant = struct {
            set_t: Term,
            scalar: Scalar,
            bound: ast.Bound,
            body_t: Term,
            index: u32,
            is_forall: bool,
            exits: *std.ArrayList(u32),
        };

        const ExprTask = union(enum) {
            expression: struct { term: Term, want: Scalar },
            emit: Op,
            junction: Junction,
            junction_guard: Junction,
            dyn_quant: DynQuant,
            dyn_quant_test: DynQuant,
            dyn_quant_after: struct { next: DynQuant, skip: u32 },
            box_after_a: Term,
            leave_prime,
            patch: u32,
            after_if: struct { yes: Term, no: Term, want: Scalar },
            after_yes: struct { no: Term, want: Scalar, guard: u32 },
        };

        const Junction = struct {
            terms: []const Term,
            is_all: bool,
            exits: *std.ArrayList(u32),
        };

        const SumBitKey = struct { fn_node: ast.NodeId, fn_env: u32, key: Id };
        const SumBitVal = struct { bit: ?u16, var_idx: ?u6 };
        const PopCallKey = struct { op_name: ast.StrId, scope: u32, arg: Id };
        const PopCallVal = struct { mask: Word, reads: u64 };
        const QuantLocal = struct { name: ast.StrId, slot: u4 };

        ctx: Context,
        layout: StateLayout,
        ops: std.ArrayList(Op) = .empty,
        tape: u32 = 0,
        det: std.ArrayList(ir.DetAction) = .empty,
        rules: std.ArrayList(Rule) = .empty,
        delta_rules: std.ArrayList(ir.DeltaRule(Word)) = .empty,
        rule_updates: std.ArrayList(ir.RuleUpdate(Word)) = .empty,
        rule_guards: std.ArrayList(ir.FastPred(Word)) = .empty,
        functions: std.ArrayList(ir.Function) = .empty,
        sequences: std.ArrayList(ir.Sequence) = .empty,
        values: std.ArrayList(u64) = .empty,
        fields: std.ArrayList(ir.Field) = .empty,
        grids: std.ArrayList(ir.PopGridCell(Word)) = .empty,
        grid_blocks: std.ArrayList(ir.PopGridBlock(Word)) = .empty,
        state_sequences: std.ArrayList(u32) = .empty,
        inv_reads: std.ArrayList(u64) = .empty,
        inv_names: std.ArrayList(ast.StrId) = .empty,
        cur_inv_name: ast.StrId = none,
        inv_read_bits: std.ArrayList(Word) = .empty,
        inv_fast: std.ArrayList(?ir.FastPred(Word)) = .empty,
        except_invs: std.ArrayList(ir.ExceptInv) = .empty,
        except_other_reads: std.ArrayList(u64) = .empty,
        quant_local: ?QuantLocal = null,
        constraints_fast: ?ir.FastPred(Word) = null,
        pattern_masks: std.ArrayList(Word) = .empty,
        pattern_values: std.ArrayList(Word) = .empty,
        action_masks: std.ArrayList(Word) = .empty,
        action_values: std.ArrayList(Word) = .empty,
        det_guard_masks: std.ArrayList(Word) = .empty,
        det_guard_vals: std.ArrayList(Word) = .empty,
        det_compact: std.ArrayList(ir.CompactGuard) = .empty,
        det_ranges: std.ArrayList(ir.CompactRange) = .empty,
        sum_domains: std.AutoHashMapUnmanaged(u64, Id) = .empty,
        sum_bits: std.AutoHashMapUnmanaged(SumBitKey, SumBitVal) = .empty,
        pop_calls: std.AutoHashMapUnmanaged(PopCallKey, PopCallVal) = .empty,
        inv_indices: std.ArrayList(u32) = .empty,
        action_invs: std.ArrayList(ast.RangeSlice) = .empty,
        reads: u64 = 0,
        assigned: u64 = 0,
        writes: u64 = 0,
        initial: bool = false,
        action_pred: bool = false,
        prime_depth: u32 = 0,
        at_type: ?Scalar = null,
        sym_ops: std.ArrayList(ir.SymOp) = .empty,
        sym_maps: std.ArrayList(u16) = .empty,
        /// CPU BFS only: try the sort-based `ir.ColumnSym` canonicalizer before enumerating the
        /// group. Other consumers (GPU lowering) need the enumerated `perm_count > 0` form.
        column_symmetry: bool = false,
        work: std.ArrayList(ExprTask) = .empty,
        expr_steps: u32 = 0,
        goals: std.ArrayList(Goal) = .empty,
        loops: u32 = 0,
        choices: u32 = 0,

        fn setup(self: *Self) Error!void {
            assert(self.layout.total_bits < Ops.bits);
            assert(self.functions.items.len == 0 and self.sequences.items.len == 0);
            const vars = @constCast(self.layout.variables);
            for (vars, 0..) |*v, i| {
                const slot: u6 = @intCast(i);
                switch (v.domain) {
                    .function => |f| {
                        const first = f.elem.field(v.offset, slot);
                        v.layout = @intCast(self.functions.items.len);
                        const key_range = range_int(self.ctx, f.keys);
                        try self.functions.append(self.ctx.gpa, .{
                            .first = first,
                            .count = @intCast(f.keys.len),
                            .key_base = if (key_range) |r| r.lo else 0,
                            .keys = if (key_range == null) try self.key_codes(f.keys) else null,
                        });
                        for (0..f.keys.len) |k| {
                            try self.fields.append(self.ctx.gpa, entry_field(first, @intCast(k)));
                        }
                    },
                    .sequence => |s| {
                        v.layout = @intCast(self.sequences.items.len);
                        const width: u8 = @intCast(16 - @clz(s.capacity));
                        try self.sequences.append(self.ctx.gpa, .{
                            .len = .{
                                .offset = v.offset,
                                .width = width,
                                .max_code = s.capacity,
                                .assignment = slot,
                            },
                            .first = s.elem.field(v.offset + width, slot),
                            .capacity = s.capacity,
                        });
                        try self.state_sequences.append(self.ctx.gpa, v.layout);
                    },
                    .record => |fields| {
                        for (fields) |f| {
                            try self.fields.append(self.ctx.gpa, f.scalar.field(f.offset, slot));
                        }
                    },
                    else => {
                        const field = (try Scalar.from(v.domain)).field(v.offset, slot);
                        try self.fields.append(self.ctx.gpa, field);
                    },
                }
            }
        }

        fn key_codes(self: *Self, keys: []const Id) Error!ast.RangeSlice {
            assert(keys.len <= max_items);
            const start: u32 = @intCast(self.values.items.len);
            for (keys, 0..) |_, i| try self.values.append(self.ctx.gpa, i);
            assert(self.values.items.len == start + keys.len);
            return .{ .start = start, .len = @intCast(keys.len) };
        }

        fn entry_field(first: ir.Field, index: u32) ir.Field {
            assert(index < max_items);
            var field = first;
            assert(first.width <= 64);
            const offset = @as(u32, first.offset) + index * first.width;
            assert(offset < 512);
            field.offset = @intCast(offset);
            return field;
        }

        fn emit(self: *Self, op: Op) Error!void {
            assert(self.tape <= self.ops.items.len);
            if (self.ops.items.len >= max_work) return error.Bail;
            try self.ops.append(self.ctx.gpa, op);
            assert(self.ops.items.len > self.tape);
        }

        fn pc(self: *const Self) u32 {
            assert(self.tape <= self.ops.items.len);
            assert(self.ops.items.len <= max_work);
            return @as(u32, @intCast(self.ops.items.len)) - self.tape;
        }

        fn patch(self: *Self, at: u32) void {
            assert(at < self.pc());
            const op = &self.ops.items[self.tape + at];
            switch (op.*) {
                .jump => op.jump = self.pc(),
                .jump_if_true => op.jump_if_true = self.pc(),
                .jump_if_false => op.jump_if_false = self.pc(),
                .loop_idx => op.loop_idx.loop.end = self.pc(),
                .loop_int => op.loop_int.end = self.pc(),
                else => unreachable,
            }
            assert(self.tape + at < self.ops.items.len);
        }

        fn jump(self: *Self, op: Op) Error!u32 {
            assert(op == .jump or op == .jump_if_false or op == .jump_if_true);
            const at = self.pc();
            try self.emit(op);
            assert(self.pc() == at + 1);
            return at;
        }

        fn push_task(self: *Self, task: ExprTask) Error!void {
            if (self.work.items.len >= max_work) return error.Bail;
            try self.work.append(self.ctx.gpa, task);
            assert(self.work.items.len > 0);
            assert(self.work.items.len <= max_work);
        }

        fn push_expr(self: *Self, term: Term, want: Scalar) Error!void {
            assert(term.node < self.ctx.store.nodes.items.len);
            assert(term.env < self.ctx.env.cells.items.len);
            try self.push_task(.{ .expression = .{ .term = term, .want = want } });
        }

        fn compile_expr(self: *Self, t: Term, want: Scalar) Error!void {
            assert(self.work.items.len == 0);
            assert(self.prime_depth == 0);
            errdefer self.prime_depth = 0;
            assert(self.tape <= self.ops.items.len);
            self.expr_steps = 0;
            try self.push_expr(t, want);
            errdefer self.work.clearRetainingCapacity();
            while (self.work.pop()) |task| {
                self.expr_steps += 1;
                if (self.expr_steps > max_work) return error.Bail;
                try self.expr_task(task);
            }
            assert(self.expr_steps > 0);
        }

        fn expr_task(self: *Self, task: ExprTask) Error!void {
            assert(self.tape <= self.ops.items.len);
            assert(self.expr_steps > 0);
            switch (task) {
                .expression => |e| try self.expr_node(e.term, e.want),
                .emit => |op| try self.emit(op),
                .patch => |at| self.patch(at),
                .junction => |j| try self.junction_step(j),
                .junction_guard => |j| {
                    const op: Op = if (j.is_all)
                        .{ .jump_if_false = 0 }
                    else
                        .{ .jump_if_true = 0 };
                    try j.exits.append(self.ctx.gpa, try self.jump(op));
                    try self.push_task(.{ .junction = j });
                },
                .after_if => |b| {
                    const guard = try self.jump(.{ .jump_if_false = 0 });
                    try self.push_task(.{ .after_yes = .{
                        .no = b.no,
                        .want = b.want,
                        .guard = guard,
                    } });
                    try self.push_expr(b.yes, b.want);
                },
                .after_yes => |b| {
                    assert(b.guard < self.pc());
                    const end = try self.jump(.{ .jump = 0 });
                    self.patch(b.guard);
                    try self.push_task(.{ .patch = end });
                    try self.push_expr(b.no, b.want);
                },
                .leave_prime => {
                    assert(self.prime_depth > 0);
                    self.prime_depth -= 1;
                },
                .box_after_a => |v_term| {
                    const hit = try self.jump(.{ .jump_if_true = 0 });
                    try self.expr_unchanged(v_term);
                    const done = try self.jump(.{ .jump = 0 });
                    self.patch(hit);
                    try self.emit(.{ .push = 1 });
                    self.patch(done);
                },
                .dyn_quant => |dq| try self.dyn_quant_step(dq),
                .dyn_quant_test => |dq| {
                    try self.emit(.{ .push = var_bit(@intCast(dq.index)) });
                    try self.emit(.set_inter);
                    try self.emit(.{ .push = 0 });
                    try self.emit(.eq);
                    const skip = try self.jump(.{ .jump_if_true = 0 });
                    var next = dq;
                    next.index += 1;
                    const elem_id = dq.scalar.subset[dq.index];
                    const body = try self.ctx.bind_element(dq.body_t, dq.bound, elem_id);
                    try self.push_task(.{ .dyn_quant_after = .{ .next = next, .skip = skip } });
                    try self.push_expr(body, .boolean);
                },
                .dyn_quant_after => |dqa| {
                    const exit_j = if (dqa.next.is_forall)
                        try self.jump(.{ .jump_if_false = 0 })
                    else
                        try self.jump(.{ .jump_if_true = 0 });
                    try dqa.next.exits.append(self.ctx.gpa, exit_j);
                    self.patch(dqa.skip);
                    try self.push_task(.{ .dyn_quant = dqa.next });
                },
            }
        }

        fn dyn_quant_step(self: *Self, dq: DynQuant) Error!void {
            assert(dq.scalar == .subset);
            assert(dq.index <= dq.scalar.subset.len);
            if (dq.index < dq.scalar.subset.len) {
                try self.push_task(.{ .dyn_quant_test = dq });
                return self.push_expr(dq.set_t, dq.scalar);
            }
            try self.emit(.{ .push = @intFromBool(dq.is_forall) });
            if (dq.exits.items.len == 0) return;
            const done = try self.jump(.{ .jump = 0 });
            for (dq.exits.items) |at| self.patch(at);
            try self.emit(.{ .push = @intFromBool(!dq.is_forall) });
            self.patch(done);
        }

        fn junction_step(self: *Self, j: Junction) Error!void {
            assert(j.exits.items.len <= max_work);
            if (j.terms.len > 0) {
                const rest: Junction = .{
                    .terms = j.terms[1..],
                    .is_all = j.is_all,
                    .exits = j.exits,
                };
                try self.push_task(.{ .junction_guard = rest });
                return self.push_expr(j.terms[0], .boolean);
            }
            try self.emit(.{ .push = @intFromBool(j.is_all) });
            if (j.exits.items.len == 0) return;
            const end = try self.jump(.{ .jump = 0 });
            for (j.exits.items) |at| {
                assert(at < end);
                self.patch(at);
            }
            try self.emit(.{ .push = @intFromBool(!j.is_all) });
            self.patch(end);
        }

        fn junction(self: *Self, terms: []const Term, is_all: bool) Error!void {
            assert(terms.len <= max_work);
            const exits = try self.ctx.gpa.create(std.ArrayList(u32));
            exits.* = .empty;
            try self.push_task(.{ .junction = .{
                .terms = terms,
                .is_all = is_all,
                .exits = exits,
            } });
            assert(self.work.items[self.work.items.len - 1] == .junction);
        }

        fn read_ref(self: *Self, term: Term) Error!?VarRead {
            assert(term.env < self.ctx.env.cells.items.len);
            assert(term.node != none);
            const ctx = self.ctx;
            var t = try ctx.expand(term);
            const n = ctx.expr(t);
            var source: ir.StateSource = if (self.initial or self.prime_depth > 0)
                .next
            else
                .current;
            if (n == .op and n.op.kind == .prime) {
                if (self.initial or n.op.args.len != 1) return error.Bail;
                t = try ctx.expand(t.with(ctx.args(n.op.args)[0]));
                source = .next;
            }
            const index = ctx.variable(t) orelse return null;
            assert(index < self.layout.variables.len);
            return .{ .index = index, .source = source };
        }

        fn note_read(self: *Self, read: VarRead) Error!void {
            assert(self.reads & ~self.layout.required() == 0);
            assert(read.index < self.layout.variables.len);
            const bit = var_bit(read.index);
            if (read.source == .next and !self.action_pred and self.assigned & bit == 0) {
                return error.Bail;
            }
            self.reads |= bit;
            assert(self.reads & bit != 0);
        }

        fn scalar_read(self: *Self, read: VarRead, want: Scalar) Error!void {
            assert(read.index < self.layout.variables.len);
            const v = self.layout.variables[read.index];
            const have = try Scalar.from(v.domain);
            if (!try scalar_compatible(self.ctx, have, want)) return error.Bail;
            const field = have.field(v.offset, read.index);
            assert(field.width == v.width);
            try self.note_read(read);
            try self.emit(.{ .read_field = .{ .field = field, .source = read.source } });
        }

        fn try_quant_local(self: *Self, t: Term, want: Scalar) Error!bool {
            const ql = self.quant_local orelse return false;
            assert(t.node < self.ctx.store.nodes.items.len);
            const n = self.ctx.expr(t);
            if (n != .ident or n.ident.name != ql.name) return false;
            if (self.ctx.lookup(t, ql.name) != null) return false;
            if (want != .integer) return error.Bail;
            try self.emit(.{ .load_local = ql.slot });
            return true;
        }

        fn expr_node(self: *Self, term: Term, want: Scalar) Error!void {
            const ctx = self.ctx;
            if (try self.try_cached_pop_call(term, want)) return;
            if (try self.try_quant_local(term, want)) return;
            const t = try ctx.expand(term);
            if (try self.try_quant_local(t, want)) return;
            if (try self.read_ref(t)) |read| return self.scalar_read(read, want);
            const n = ctx.expr(t);
            if (n == .at_val) {
                const have = self.at_type orelse return error.Bail;
                if (!try scalar_compatible(ctx, have, want)) return error.Bail;
                return self.emit(.at);
            }
            if (n == .apply and want == .integer and !self.initial and self.sum_definition(t)) {
                return self.expr_sum(t, want);
            }
            if (try ctx.constant(t)) |id| {
                const code = try scalar_code(ctx, want, id);
                return self.emit(.{ .push = code });
            }
            assert(t.node != none);
            assert(self.work.items.len <= max_work);
            switch (n) {
                .op => |o| try self.expr_op(t, o.kind, ctx.args(o.args), want),
                .apply => try self.expr_call(t, want),
                .fcn_apply => |a| try self.expr_index(t, a, want),
                .field_access => |fa| try self.expr_field_access(t, fa, want),
                .if_expr => |b| try self.expr_if(t, b, want),
                .quant => |q| {
                    if (want != .boolean) return error.Bail;
                    const terms = bound_terms(ctx, t.with(q.body), q.bounds) catch |err|
                        switch (err) {
                            error.Bail => return self.expr_dynamic_quant(t, q),
                            error.OutOfMemory => return err,
                        };
                    try self.junction(terms, q.is_forall);
                },
                else => return error.Bail,
            }
        }

        fn expr_dynamic_quant(
            self: *Self,
            t: Term,
            q: @FieldType(ast.Expr, "quant"),
        ) Error!void {
            const ctx = self.ctx;
            assert(q.body != none);
            if (q.bounds.len != 1) return error.Bail;
            const b = ctx.store.bounds.items[q.bounds.start];
            const names = ast.AstStore.get_slice(ast.StrId, &ctx.store.str_ids, b.names);
            if (b.is_tuple or names.len != 1 or b.set_node == none) return error.Bail;
            const set_t = t.with(b.set_node);
            const s = (try self.shape(set_t)) orelse return error.Bail;
            if (s != .subset) return error.Bail;
            assert(s.subset.len <= 64);
            const exits = try ctx.gpa.create(std.ArrayList(u32));
            exits.* = .empty;
            try self.push_task(.{ .dyn_quant = .{
                .set_t = set_t,
                .scalar = s,
                .bound = b,
                .body_t = t.with(q.body),
                .index = 0,
                .is_forall = q.is_forall,
                .exits = exits,
            } });
        }

        fn expr_field_access(
            self: *Self,
            t: Term,
            fa: @FieldType(ast.Expr, "field_access"),
            want: Scalar,
        ) Error!void {
            const read = (try self.read_ref(t.with(fa.rec))) orelse return error.Bail;
            const v = self.layout.variables[read.index];
            if (v.domain != .record) return error.Bail;
            for (v.domain.record) |f| {
                if (f.name == fa.field) {
                    if (!try scalar_compatible(self.ctx, f.scalar, want)) return error.Bail;
                    try self.note_read(read);
                    const field = f.scalar.field(f.offset, read.index);
                    return self.emit(.{ .read_field = .{ .field = field, .source = read.source } });
                }
            }
            return error.Bail;
        }

        fn emit_var_unchanged_expr(self: *Self, index: u6) Error!void {
            assert(index < self.layout.variables.len);
            assert(self.action_pred);
            const v = self.layout.variables[index];
            var count: u32 = 0;
            var exits: std.ArrayList(u32) = .empty;
            defer exits.deinit(self.ctx.gpa);
            switch (v.domain) {
                .function => |f| {
                    const spec = self.functions.items[v.layout];
                    for (0..f.keys.len) |k| {
                        const fld = entry_field(spec.first, @intCast(k));
                        try self.emit(.{ .read_field = .{ .field = fld, .source = .current } });
                        try self.emit(.{ .read_field = .{ .field = fld, .source = .next } });
                        try self.emit(.eq);
                        try exits.append(self.ctx.gpa, try self.jump(.{ .jump_if_false = 0 }));
                        count += 1;
                    }
                },
                .record => |fields| {
                    for (fields) |f| {
                        const fld = f.scalar.field(f.offset, index);
                        try self.emit(.{ .read_field = .{ .field = fld, .source = .current } });
                        try self.emit(.{ .read_field = .{ .field = fld, .source = .next } });
                        try self.emit(.eq);
                        try exits.append(self.ctx.gpa, try self.jump(.{ .jump_if_false = 0 }));
                        count += 1;
                    }
                },
                .sequence => |s| {
                    const spec = self.sequences.items[v.layout];
                    try self.emit(.{ .read_field = .{ .field = spec.len, .source = .current } });
                    try self.emit(.{ .read_field = .{ .field = spec.len, .source = .next } });
                    try self.emit(.eq);
                    try exits.append(self.ctx.gpa, try self.jump(.{ .jump_if_false = 0 }));
                    count += 1;
                    for (0..s.capacity) |k| {
                        const fld = entry_field(spec.first, @intCast(k));
                        try self.emit(.{ .read_field = .{ .field = fld, .source = .current } });
                        try self.emit(.{ .read_field = .{ .field = fld, .source = .next } });
                        try self.emit(.eq);
                        try exits.append(self.ctx.gpa, try self.jump(.{ .jump_if_false = 0 }));
                        count += 1;
                    }
                },
                else => {
                    const fld = (try Scalar.from(v.domain)).field(v.offset, index);
                    try self.emit(.{ .read_field = .{ .field = fld, .source = .current } });
                    try self.emit(.{ .read_field = .{ .field = fld, .source = .next } });
                    return self.emit(.eq);
                },
            }
            if (count == 0) return self.emit(.{ .push = 1 });
            try self.emit(.{ .push = 1 });
            const done = try self.jump(.{ .jump = 0 });
            for (exits.items) |at| self.patch(at);
            try self.emit(.{ .push = 0 });
            self.patch(done);
        }

        fn expr_unchanged(self: *Self, target_t: Term) Error!void {
            assert(self.action_pred);
            const ctx = self.ctx;
            const t = try ctx.expand(target_t);
            const n = ctx.expr(t);
            if (n == .op and n.op.kind == .tuple) {
                const args = ctx.args(n.op.args);
                if (args.len == 0) return self.emit(.{ .push = 1 });
                var exits: std.ArrayList(u32) = .empty;
                defer exits.deinit(ctx.gpa);
                for (args) |id| {
                    const idx = ctx.variable(try ctx.expand(t.with(id))) orelse return error.Bail;
                    try self.emit_var_unchanged_expr(idx);
                    try exits.append(ctx.gpa, try self.jump(.{ .jump_if_false = 0 }));
                }
                try self.emit(.{ .push = 1 });
                const done = try self.jump(.{ .jump = 0 });
                for (exits.items) |at| self.patch(at);
                try self.emit(.{ .push = 0 });
                self.patch(done);
                return;
            }
            const idx = ctx.variable(t) orelse return error.Bail;
            try self.emit_var_unchanged_expr(idx);
        }

        fn expr_if(
            self: *Self,
            t: Term,
            b: @FieldType(ast.Expr, "if_expr"),
            want: Scalar,
        ) Error!void {
            const cond = t.with(b.cond);
            if (try self.ctx.constant(cond)) |id| {
                if (self.ctx.env.pool.tag(id) != .bool_v) return error.Bail;
                const node = if (self.ctx.env.pool.bool_of(id)) b.then_br else b.else_br;
                return self.push_expr(t.with(node), want);
            }
            assert(b.then_br != none);
            assert(b.else_br != none);
            try self.push_task(.{ .after_if = .{
                .yes = t.with(b.then_br),
                .no = t.with(b.else_br),
                .want = want,
            } });
            try self.push_expr(cond, .boolean);
        }

        fn expr_op(
            self: *Self,
            t: Term,
            kind: ast.OpKind,
            args: []const ast.NodeId,
            want: Scalar,
        ) Error!void {
            assert(args.len > 0 or kind == .set_enum or kind == .tuple);
            switch (kind) {
                .and_op, .conj_list, .or_op, .disj_list => {
                    if (want != .boolean) return error.Bail;
                    return self.junction(
                        try term_list(self.ctx, t, args),
                        kind == .and_op or kind == .conj_list,
                    );
                },
                .imp => {
                    if (want != .boolean or args.len != 2) return error.Bail;
                    const exits = try self.ctx.gpa.create(std.ArrayList(u32));
                    exits.* = .empty;
                    // If the antecedent is false, branch to a true constant.
                    try self.push_task(.{ .junction_guard = .{
                        .terms = try term_list(self.ctx, t, args[1..]),
                        .is_all = false,
                        .exits = exits,
                    } });
                    try self.push_task(.{ .emit = .bool_not });
                    return self.push_expr(t.with(args[0]), .boolean);
                },
                .eq, .ne, .eqv => {
                    if (want != .boolean or args.len != 2) return error.Bail;
                    return self.equality(t.with(args[0]), t.with(args[1]), kind);
                },
                .in_set, .not_in_set, .subseteq => {
                    if (want != .boolean or args.len != 2) return error.Bail;
                    return self.membership(t.with(args[0]), t.with(args[1]), kind);
                },
                .cup, .cap, .set_diff, .set_enum => return self.set_expr(t, kind, args, want),
                .unchanged, .box_act => return self.expr_action_op(t, kind, args, want),
                .prime => {
                    if (self.initial or args.len != 1) return error.Bail;
                    self.prime_depth += 1;
                    try self.push_task(.leave_prime);
                    return self.push_expr(t.with(args[0]), want);
                },
                else => {},
            }
            const op: Op, const have: Scalar, const input: Scalar = switch (kind) {
                .not_op => .{ .bool_not, .boolean, .boolean },
                .neg => .{ .int_neg, int_type, int_type },
                .add => .{ .int_add, int_type, int_type },
                .sub => .{ .int_sub, int_type, int_type },
                .mul => .{ .int_mul, int_type, int_type },
                .div_floor => .{ .int_div_floor, int_type, int_type },
                .mod_op => .{ .int_mod, int_type, int_type },
                .lt => .{ .{ .int_cmp = .lt }, .boolean, int_type },
                .le => .{ .{ .int_cmp = .le }, .boolean, int_type },
                .gt => .{ .{ .int_cmp = .gt }, .boolean, int_type },
                .ge => .{ .{ .int_cmp = .ge }, .boolean, int_type },
                else => return error.Bail,
            };
            const unary = kind == .not_op or kind == .neg;
            if (args.len != (if (unary) @as(u32, 1) else 2)) return error.Bail;
            if (!try scalar_compatible(self.ctx, have, want)) return error.Bail;
            assert(args[0] != none);
            try self.push_task(.{ .emit = op });
            if (!unary) try self.push_expr(t.with(args[1]), input);
            try self.push_expr(t.with(args[0]), input);
        }

        fn expr_action_op(
            self: *Self,
            t: Term,
            kind: ast.OpKind,
            args: []const ast.NodeId,
            want: Scalar,
        ) Error!void {
            assert(kind == .unchanged or kind == .box_act);
            if (!self.action_pred or want != .boolean) return error.Bail;
            if (kind == .unchanged) {
                if (args.len != 1) return error.Bail;
                return self.expr_unchanged(t.with(args[0]));
            }
            if (args.len != 2) return error.Bail;
            try self.push_task(.{ .box_after_a = t.with(args[1]) });
            return self.push_expr(t.with(args[0]), .boolean);
        }

        fn total_int_bounds(self: *Self, t0: Term, depth: u8) ?ir.IntRange {
            assert(t0.env < self.ctx.env.cells.items.len);
            assert(t0.node < self.ctx.store.nodes.items.len);
            if (depth == 0) return null;
            const ctx = self.ctx;
            const t = ctx.expand(t0) catch return null;
            switch (ctx.expr(t)) {
                .int_lit => |x| {
                    if (x < value.tlc_int_min or x > value.tlc_int_max) return null;
                    return .{ .lo = @intCast(x), .hi = @intCast(x) };
                },
                .ident => {
                    if (self.read_ref(t) catch null) |read| {
                        const d = self.layout.variables[read.index].domain;
                        if (d == .integer) return d.integer;
                    }
                    if (ctx.constant(t) catch null) |id| {
                        if (ctx.env.pool.tag(id) == .int_v) {
                            const x = ctx.env.pool.int_of(id);
                            if (x >= value.tlc_int_min and x <= value.tlc_int_max) {
                                return .{ .lo = @intCast(x), .hi = @intCast(x) };
                            }
                        }
                    }
                },
                .field_access => |fa| {
                    const read = (self.read_ref(t.with(fa.rec)) catch null) orelse return null;
                    const v = self.layout.variables[read.index];
                    if (v.domain != .record) return null;
                    for (v.domain.record) |f| {
                        if (f.name == fa.field and f.scalar == .integer) return f.scalar.integer;
                    }
                },
                .op => |o| {
                    if (o.kind != .add and o.kind != .sub) return null;
                    const xs = ctx.args(o.args);
                    if (xs.len != 2) return null;
                    const a = self.total_int_bounds(t.with(xs[0]), depth - 1) orelse return null;
                    const b = self.total_int_bounds(t.with(xs[1]), depth - 1) orelse return null;
                    const lo: i64 = if (o.kind == .add)
                        @as(i64, a.lo) + @as(i64, b.lo)
                    else
                        @as(i64, a.lo) - @as(i64, b.hi);
                    const hi: i64 = if (o.kind == .add)
                        @as(i64, a.hi) + @as(i64, b.hi)
                    else
                        @as(i64, a.hi) - @as(i64, b.lo);
                    if (lo < value.tlc_int_min or hi > value.tlc_int_max) return null;
                    return .{ .lo = @intCast(lo), .hi = @intCast(hi) };
                },
                else => {},
            }
            return null;
        }

        fn tuple_sibling_total(self: *Self, t0: Term, depth: u8) bool {
            assert(t0.env < self.ctx.env.cells.items.len);
            assert(t0.node < self.ctx.store.nodes.items.len);
            if (depth == 0) return false;
            if (self.total_int_bounds(t0, depth) != null) return true;
            const ctx = self.ctx;
            const t = ctx.expand(t0) catch return false;
            switch (ctx.expr(t)) {
                .bool_lit, .str_lit => return true,
                .ident => if ((self.read_ref(t) catch null) != null) return true,
                .field_access => |fa| {
                    if (self.read_ref(t.with(fa.rec)) catch null) |read| {
                        const v = self.layout.variables[read.index];
                        if (v.domain == .record) {
                            for (v.domain.record) |f| if (f.name == fa.field) return true;
                        }
                    }
                },
                .record => |fields| {
                    const fs = ast.AstStore.get_slice(
                        ast.FieldNode,
                        &ctx.store.field_nodes,
                        fields,
                    );
                    for (fs) |f| {
                        if (!self.tuple_sibling_total(t.with(f.node), depth - 1)) return false;
                    }
                    return true;
                },
                .op => |o| {
                    const xs = ctx.args(o.args);
                    if (o.kind == .tuple) {
                        for (xs) |x| {
                            if (!self.tuple_sibling_total(t.with(x), depth - 1)) return false;
                        }
                        return true;
                    }
                    if (o.kind == .set_enum and xs.len <= 1) {
                        return xs.len == 0 or self.tuple_sibling_total(t.with(xs[0]), depth - 1);
                    }
                },
                else => {},
            }
            return (ctx.constant(t) catch null) != null;
        }

        fn tuple_index_elem(
            self: *Self,
            t: Term,
            a: @FieldType(ast.Expr, "fcn_apply"),
        ) Error!?Term {
            assert(t.env < self.ctx.env.cells.items.len);
            if (a.args.len != 1) return null;
            const ft = try self.ctx.expand(t.with(a.fcn));
            const fn_expr = self.ctx.expr(ft);
            if (fn_expr != .op or fn_expr.op.kind != .tuple) return null;
            const idx_id = (try self.ctx.constant(t.with(self.ctx.args(a.args)[0]))) orelse
                return null;
            if (self.ctx.env.pool.tag(idx_id) != .int_v) return null;
            const k = self.ctx.env.pool.int_of(idx_id);
            const elems = self.ctx.args(fn_expr.op.args);
            if (k < 1 or k > @as(i64, @intCast(elems.len))) return null;
            const idx: usize = @intCast(k - 1);
            for (elems, 0..) |elem, i| {
                if (i != idx and !self.tuple_sibling_total(ft.with(elem), 8)) return null;
            }
            return ft.with(elems[idx]);
        }

        fn op_shape(self: *Self, t: Term, kind: ast.OpKind) Error!?Scalar {
            assert(t.node < self.ctx.store.nodes.items.len);
            assert(t.env < self.ctx.env.cells.items.len);
            return switch (kind) {
                .neg, .add, .sub, .mul, .mod_op, .div_floor => int_type,
                .not_op,
                .eq,
                .ne,
                .eqv,
                .lt,
                .le,
                .gt,
                .ge,
                .in_set,
                .not_in_set,
                .subseteq,
                .and_op,
                .conj_list,
                .or_op,
                .disj_list,
                .imp,
                => .boolean,
                .cup, .cap, .set_diff => try self.set_shape(t),
                else => null,
            };
        }

        fn shape(self: *Self, term: Term) Error!?Scalar {
            var cur = term;
            for (0..32) |_| {
                const t = try self.ctx.expand(cur);
                if (try self.read_ref(t)) |read| {
                    return Scalar.from(self.layout.variables[read.index].domain) catch null;
                }
                const n = self.ctx.expr(t);
                switch (n) {
                    .op => |o| {
                        if (o.kind == .prime and o.args.len == 1) {
                            cur = t.with(self.ctx.args(o.args)[0]);
                            continue;
                        }
                        return self.op_shape(t, o.kind);
                    },
                    .quant, .bool_lit => return .boolean,
                    .int_lit => return int_type,
                    .at_val => return self.at_type,
                    .fcn_apply => |a| {
                        if (try self.tuple_index_elem(t, a)) |elem| {
                            cur = elem;
                            continue;
                        }
                        const read = (try self.read_ref(t.with(a.fcn))) orelse return null;
                        assert(read.index < self.layout.variables.len);
                        return switch (self.layout.variables[read.index].domain) {
                            .function => |f| f.elem,
                            .sequence => |seq| seq.elem,
                            else => null,
                        };
                    },
                    .field_access => |fa| {
                        const read = (try self.read_ref(t.with(fa.rec))) orelse return null;
                        const v = self.layout.variables[read.index];
                        if (v.domain != .record) return null;
                        for (v.domain.record) |f| if (f.name == fa.field) return f.scalar;
                        return null;
                    },
                    .apply => switch (builtin_call(self.ctx, t) orelse {
                        return if (self.sum_definition(t)) int_type else null;
                    }) {
                        .len, .cardinality => return int_type,
                        .head => {
                            const arg0 = t.with(self.ctx.args(n.apply.args)[0]);
                            const r = (try self.seq_ref(arg0)) orelse return null;
                            return self.layout.variables[r.index].domain.sequence.elem;
                        },
                        else => return null,
                    },
                    else => return null,
                }
            }
            return null;
        }

        fn set_shape(self: *Self, root: Term) Error!?Scalar {
            const ctx = self.ctx;
            assert(root.node < ctx.store.nodes.items.len);
            assert(root.env < ctx.env.cells.items.len);
            var pending: std.ArrayList(Term) = .empty;
            defer pending.deinit(ctx.gpa);
            try pending.append(ctx.gpa, root);
            var visited: u32 = 0;
            while (pending.pop()) |task| {
                visited += 1;
                if (visited > max_work) return error.Bail;
                const t = try ctx.expand(task);
                if (try self.read_ref(t)) |read| {
                    const v = self.layout.variables[read.index];
                    if (v.domain == .subset) return .{ .subset = v.domain.subset };
                }
                const n = ctx.expr(t);
                if (n == .fcn_apply) {
                    if (try self.read_ref(t.with(n.fcn_apply.fcn))) |read| {
                        const v = self.layout.variables[read.index];
                        if (v.domain == .function and v.domain.function.elem == .subset) {
                            return v.domain.function.elem;
                        }
                    }
                    continue;
                }
                if (n == .field_access) {
                    if (try self.read_ref(t.with(n.field_access.rec))) |read| {
                        const v = self.layout.variables[read.index];
                        if (v.domain == .record) {
                            for (v.domain.record) |f| {
                                if (f.name == n.field_access.field and f.scalar == .subset) {
                                    return f.scalar;
                                }
                            }
                        }
                    }
                    continue;
                }
                if (n != .op) continue;
                if (n.op.kind != .cap and n.op.kind != .cup and n.op.kind != .set_diff) continue;
                for (ctx.args(n.op.args)) |child| try pending.append(ctx.gpa, t.with(child));
            }
            return null;
        }

        fn equality(self: *Self, lhs: Term, rhs: Term, kind: ast.OpKind) Error!void {
            assert(kind == .eq or kind == .ne or kind == .eqv);
            assert(lhs.node != none and rhs.node != none);
            if (kind == .ne) try self.push_task(.{ .emit = .bool_not });
            try self.push_task(.{ .emit = .eq });
            if (kind != .eqv) {
                if (try self.empty_seq_equality(lhs, rhs)) return;
                if (try self.empty_seq_equality(rhs, lhs)) return;
            }
            const scalar = if (kind == .eqv) .boolean else try self.equality_scalar(lhs, rhs);
            try self.push_expr(rhs, scalar);
            try self.push_expr(lhs, scalar);
        }

        fn equality_scalar(self: *Self, lhs: Term, rhs: Term) Error!Scalar {
            assert(lhs.node != none);
            assert(rhs.node != none);
            const l = try self.shape(lhs);
            const r = try self.shape(rhs);
            if (l == null) return r orelse error.Bail;
            if (r == null or try scalar_compatible(self.ctx, l.?, r.?)) return l.?;
            if (l.? == .enumeration and (try self.ctx.constant(rhs)) != null) return l.?;
            if (r.? == .enumeration and (try self.ctx.constant(lhs)) != null) return r.?;
            return error.Bail;
        }

        fn empty_seq_equality(self: *Self, lhs: Term, rhs: Term) Error!bool {
            const read = (try self.seq_ref(lhs)) orelse return false;
            const id = (try self.ctx.constant(rhs)) orelse return false;
            const e = self.ctx.env.pool.get(id);
            if (e.tag != .tuple or e.n != 0) return false;
            const v = self.layout.variables[read.index];
            assert(v.domain == .sequence);
            assert(v.layout < self.sequences.items.len);
            try self.note_read(read);
            try self.emit(.{ .seq_len = .{ .layout = v.layout, .source = read.source } });
            try self.emit(.{ .push = 0 });
            return true;
        }

        fn seq_ref(self: *Self, t: Term) Error!?VarRead {
            assert(t.node != none);
            const read = (try self.read_ref(t)) orelse return null;
            assert(read.index < self.layout.variables.len);
            if (self.layout.variables[read.index].domain != .sequence) return null;
            return read;
        }

        fn expr_call(self: *Self, t: Term, want: Scalar) Error!void {
            const n = self.ctx.expr(t);
            assert(n == .apply);
            const args = self.ctx.args(n.apply.args);
            const call = builtin_call(self.ctx, t) orelse {
                if (n.apply.module_alias != none) return error.Bail;
                return self.expr_sum(t, want);
            };
            if (args.len != 1) return error.Bail;
            const child = t.with(args[0]);
            switch (call) {
                .len, .head => |which| {
                    const read = (try self.seq_ref(child)) orelse return error.Bail;
                    try self.note_read(read);
                    const v = self.layout.variables[read.index];
                    const have = if (which == .head) v.domain.sequence.elem else int_type;
                    if (!try scalar_compatible(self.ctx, have, want)) return error.Bail;
                    const spec: ir.SequenceRead = .{ .layout = v.layout, .source = read.source };
                    if (which == .len) return self.emit(.{ .seq_len = spec });
                    try self.emit(.{ .seq_head = spec });
                },
                .cardinality => {
                    if (want != .integer) return error.Bail;
                    const s = (try self.shape(child)) orelse return error.Bail;
                    if (s != .subset) return error.Bail;
                    try self.push_task(.{ .emit = .set_card });
                    try self.push_expr(child, s);
                },
                else => return error.Bail,
            }
        }

        fn expr_index(
            self: *Self,
            t: Term,
            a: @FieldType(ast.Expr, "fcn_apply"),
            want: Scalar,
        ) Error!void {
            if (a.args.len != 1) return error.Bail;
            if (try self.tuple_index_elem(t, a)) |elem| {
                return self.push_expr(elem, want);
            }
            const read = (try self.read_ref(t.with(a.fcn))) orelse return error.Bail;
            try self.note_read(read);
            const idx = t.with(self.ctx.args(a.args)[0]);
            const v = self.layout.variables[read.index];
            switch (v.domain) {
                .function => |f| {
                    if (!try scalar_compatible(self.ctx, f.elem, want)) return error.Bail;
                    assert(v.layout < self.functions.items.len);
                    const spec = self.functions.items[v.layout];
                    if (try self.ctx.constant(idx)) |id| {
                        const k = (try self.ctx.find(f.keys, id)) orelse return error.Bail;
                        return self.emit(.{ .read_field = .{
                            .field = entry_field(spec.first, k),
                            .source = read.source,
                        } });
                    }
                    if (spec.keys != null) return error.Bail;
                    try self.push_task(.{ .emit = .{ .fcn_index = .{
                        .layout = v.layout,
                        .source = read.source,
                    } } });
                },
                .sequence => |seq| {
                    if (!try scalar_compatible(self.ctx, seq.elem, want)) return error.Bail;
                    assert(v.layout < self.sequences.items.len);
                    try self.push_task(.{ .emit = .{ .seq_index = .{
                        .layout = v.layout,
                        .source = read.source,
                    } } });
                },
                else => return error.Bail,
            }
            try self.push_expr(idx, int_type);
        }

        fn set_expr(
            self: *Self,
            t: Term,
            kind: ast.OpKind,
            args: []const ast.NodeId,
            want: Scalar,
        ) Error!void {
            if (want != .subset) return error.Bail;
            assert(want.subset.len <= 64);
            if (args.len != 2) return error.Bail;
            const lhs = t.with(args[0]);
            const rhs = t.with(args[1]);
            const n = self.ctx.expr(rhs);
            if ((kind == .cup or kind == .set_diff) and n == .op and
                n.op.kind == .set_enum and n.op.args.len == 1)
            {
                const key = rhs.with(self.ctx.args(n.op.args)[0]);
                if ((try self.ctx.constant(key)) == null) {
                    const span = range_int(self.ctx, want.subset) orelse return error.Bail;
                    const op: Op = if (kind == .cup)
                        .{ .set_add_int = span }
                    else
                        .{ .set_rem_int = span };
                    try self.push_task(.{ .emit = op });
                    try self.push_expr(key, int_type);
                    return self.push_expr(lhs, want);
                }
            }
            const op: Op = switch (kind) {
                .cup => .set_union,
                .cap => .set_inter,
                .set_diff => .set_diff,
                else => return error.Bail,
            };
            assert(lhs.node != none and rhs.node != none);
            try self.push_task(.{ .emit = op });
            try self.push_expr(rhs, want);
            try self.push_expr(lhs, want);
        }

        fn membership(self: *Self, lhs: Term, rhs: Term, kind: ast.OpKind) Error!void {
            assert(lhs.node != none and rhs.node != none);
            assert(kind == .in_set or kind == .not_in_set or kind == .subseteq);
            if (kind == .not_in_set) try self.push_task(.{ .emit = .bool_not });
            if (try self.ctx.constant(rhs)) |set| {
                if (try self.domain_membership(lhs, set, kind)) return self.emit(.{ .push = 1 });
                if (kind == .subseteq) {
                    const s = (try self.shape(lhs)) orelse return error.Bail;
                    if (s != .subset) return error.Bail;
                    try self.push_task(.{ .emit = .set_subseteq });
                    try self.push_task(.{ .emit = .{ .push = try scalar_code(self.ctx, s, set) } });
                    return self.push_expr(lhs, s);
                }
                return self.scalar_membership(lhs, set);
            }
            if (kind == .subseteq) {
                const s = (try self.shape(rhs)) orelse (try self.shape(lhs)) orelse
                    return error.Bail;
                if (s != .subset) return error.Bail;
                try self.push_task(.{ .emit = .set_subseteq });
                try self.push_expr(rhs, s);
                return self.push_expr(lhs, s);
            }
            const s = (try self.shape(rhs)) orelse return error.Bail;
            if (s != .subset) return error.Bail;
            if (try self.ctx.constant(lhs)) |key| {
                const k = (try self.ctx.find(s.subset, key)) orelse return error.Bail;
                try self.push_task(.{ .emit = .bool_not });
                try self.push_task(.{ .emit = .eq });
                try self.push_task(.{ .emit = .{ .push = 0 } });
                try self.push_task(.{ .emit = .set_inter });
                try self.push_task(.{ .emit = .{ .push = var_bit(@intCast(k)) } });
                return self.push_expr(rhs, s);
            }
            const span = range_int(self.ctx, s.subset) orelse return error.Bail;
            try self.push_task(.{ .emit = .{ .set_bit_test = span } });
            try self.push_expr(lhs, int_type);
            try self.push_expr(rhs, s);
        }

        fn domain_membership(self: *Self, lhs: Term, set: Id, kind: ast.OpKind) Error!bool {
            const read = (try self.read_ref(lhs)) orelse return false;
            assert(read.index < self.layout.variables.len);
            const v = self.layout.variables[read.index];
            const e = self.ctx.env.pool.get(set);
            if (try self.contains_domain(v.domain, set, e, kind)) {
                try self.note_read(read);
                return true;
            }
            return false;
        }

        fn contains_domain(
            self: *Self,
            d: Domain,
            set: Id,
            e: value.Entry,
            kind: ast.OpKind,
        ) Error!bool {
            const ctx = self.ctx;
            assert(set != none);
            if (d == .subset) {
                if (kind != .subseteq and e.tag != .subset) return false;
                const base = if (kind == .subseteq) set else e.a;
                for (d.subset) |x| {
                    if (!(ctx.env.pool.contains(base, x) catch |err| return eval_error(err))) {
                        return false;
                    }
                }
                return true;
            }
            if (kind == .subseteq) return false;
            switch (d) {
                .function => |f| {
                    if (e.tag != .fcn_set) return false;
                    const keys = try ctx.elements(e.a, max_items);
                    if (!try ctx.equal_items(keys, f.keys)) return false;
                    return scalar_contains(ctx, try scalar_domain(ctx, e.b), f.elem);
                },
                .sequence => |seq| {
                    if (e.tag != .seq_set) return false;
                    return scalar_contains(ctx, try scalar_domain(ctx, e.a), seq.elem);
                },
                .record => |fields| {
                    if (e.tag != .rec_set or e.n != fields.len) return false;
                    const p = &ctx.env.pool;
                    for (fields, 0..) |f, i| {
                        if (p.kid(set, @intCast(i)) != f.name) return false;
                        const dom = try scalar_domain(ctx, p.kid(set, @intCast(e.n + i)));
                        if (!try scalar_contains(ctx, dom, f.scalar)) return false;
                    }
                    return true;
                },
                else => {
                    const dom = scalar_domain(ctx, set) catch |err| switch (err) {
                        error.Bail => return false,
                        error.OutOfMemory => return err,
                    };
                    return scalar_contains(ctx, dom, try Scalar.from(d));
                },
            }
        }

        fn scalar_membership(self: *Self, lhs: Term, set: Id) Error!void {
            const ctx = self.ctx;
            assert(set != none);
            const have = (try self.shape(lhs)) orelse return error.Bail;
            const e = ctx.env.pool.get(set);
            if (have == .integer and e.tag == .interval) {
                const lo = std.math.cast(i32, e.i) orelse return error.Bail;
                const upper = ctx.env.pool.interval_hi(set);
                const hi = std.math.cast(i32, upper) orelse return error.Bail;
                try self.push_task(.{ .emit = .{ .int_in_range = .{ .lo = lo, .hi = hi } } });
                return self.push_expr(lhs, int_type);
            }
            const xs = try ctx.elements(set, max_items);
            const start: u32 = @intCast(self.values.items.len);
            for (xs) |id| {
                const code = try scalar_code(ctx, have, id);
                try self.values.append(ctx.gpa, code);
            }
            assert(self.values.items.len == start + xs.len);
            try self.push_task(.{ .emit = .{ .int_in_slice = .{
                .start = start,
                .len = @intCast(xs.len),
            } } });
            try self.push_expr(lhs, have);
        }

        const FoldTest = struct { field: ir.Field, mask: u64, raw: u64, negate: bool = false };

        const FoldValue = union(enum) {
            constant: u64,
            field: ir.Field,
            match: FoldTest,
            limit: ir.FieldLimit,
            relation: ir.FieldRelation,
            membership: ir.FieldMembership,
            head: u32,
            logic: []const ir.PredOp(Word),
            intersection: struct { field: ir.Field, mask: u64 },
            update: struct { field: ir.Field, keep: u64, set: u64 },
            delta: struct { field: ir.Field, step: i8 },
            select: struct {
                condition: ir.FastPred(Word),
                yes: *const FoldValue,
                no: *const FoldValue,
            },
        };

        const FoldStack = std.ArrayList(FoldValue);
        const FoldTests = std.ArrayList(FoldTest);

        const FoldAction = struct {
            rule: Rule,
            stack: FoldStack = .empty,
            tests: FoldTests = .empty,
            at: ?FoldValue = null,
            assigned: Word = Ops.zero,
            dynamic: Word = Ops.zero,
            update_start: usize,
        };

        fn seq_layout_mask(self: *const Self, layout: u32) Word {
            assert(layout < self.sequences.items.len);
            const seq = self.sequences.items[layout];
            assert(seq.len.width <= 64);
            const lmask = ir.mask64(seq.len.width);
            var mask = Ops.set_field(Ops.zero, seq.len.offset, seq.len.width, lmask);
            const stride: u32 = if (seq.stride == 0) seq.first.width else seq.stride;
            for (0..seq.capacity) |i| {
                const off: u32 = seq.first.offset + @as(u32, @intCast(i)) * stride;
                mask = Ops.set_field(mask, off, seq.first.width, ir.mask64(seq.first.width));
            }
            return mask;
        }

        fn fcn_layout_mask(self: *const Self, layout: u32) Word {
            assert(layout < self.functions.items.len);
            const fcn = self.functions.items[layout];
            assert(fcn.first.width <= 64);
            var mask = Ops.zero;
            const stride: u32 = if (fcn.stride == 0) fcn.first.width else fcn.stride;
            for (0..fcn.count) |i| {
                const off: u32 = fcn.first.offset + @as(u32, @intCast(i)) * stride;
                mask = Ops.set_field(mask, off, fcn.first.width, ir.mask64(fcn.first.width));
            }
            return mask;
        }

        fn tape_read_bits(self: *const Self, ops: []const Op) Word {
            assert(self.layout.total_bits < Ops.bits);
            assert(ops.len <= max_work);
            var mask = Ops.zero;
            for (ops) |op| switch (op) {
                .read_bit => |bit| mask = Ops.set_bit(mask, bit),
                .read_field => |r| if (r.source == .current) {
                    const w = r.field.width;
                    mask = Ops.set_field(mask, r.field.offset, w, ir.mask64(w));
                },
                .pop_count => |m| mask = Ops.bit_or(mask, m),
                .pop_rule => |r| mask = Ops.set_bit(Ops.bit_or(mask, r.nbr_mask), r.self_bit),
                .bool_pop_grid => |rg| {
                    for (self.grids.items[rg.start..][0..rg.len]) |cell| {
                        const nbr = Ops.bit_or(mask, cell.rule.nbr_mask);
                        mask = Ops.set_bit(nbr, cell.rule.self_bit);
                    }
                },
                .seq_len, .seq_head, .seq_index => |r| if (r.source == .current) {
                    mask = Ops.bit_or(mask, self.seq_layout_mask(r.layout));
                },
                .seq_tail, .seq_append => |w| if (w.from.source == .current) {
                    mask = Ops.bit_or(mask, self.seq_layout_mask(w.from.layout));
                },
                .fcn_index => |r| if (r.source == .current) {
                    mask = Ops.bit_or(mask, self.fcn_layout_mask(r.layout));
                },
                .unchanged => |m| mask = Ops.bit_or(mask, m),
                .copy_unchanged => |cu| mask = Ops.bit_or(mask, cu.mask),
                else => {},
            };
            return mask;
        }

        fn tape_write_bits(self: *const Self, ops: []const Op) Word {
            assert(self.layout.total_bits < Ops.bits);
            assert(ops.len <= max_work);
            var mask = Ops.zero;
            for (ops) |op| switch (op) {
                .assign_field, .patch_field => |f| {
                    mask = Ops.set_field(mask, f.offset, f.width, ir.mask64(f.width));
                },
                .or_bit, .clear_bit => |b| mask = Ops.set_bit(mask, b),
                .seq_tail, .seq_append => |w| mask = Ops.bit_or(mask, self.seq_layout_mask(w.to)),
                .except_update => |l| mask = Ops.bit_or(mask, self.fcn_layout_mask(l)),
                .bool_pop_grid => |rg| {
                    for (self.grids.items[rg.start..][0..rg.len]) |cell| {
                        mask = Ops.set_bit(mask, cell.output_bit);
                    }
                },
                else => {},
            };
            return mask;
        }

        fn inv_mask_for_write_bits(self: *const Self, write_bits: Word) u64 {
            assert(self.inv_read_bits.items.len <= 64);
            assert(self.inv_read_bits.items.len == self.inv_reads.items.len);
            var inv_mask: u64 = 0;
            for (self.inv_read_bits.items, 0..) |rbits, i| {
                if (!Ops.eql(Ops.bit_and(rbits, write_bits), Ops.zero)) {
                    inv_mask |= var_bit(@intCast(i));
                }
            }
            return inv_mask;
        }

        fn test_disproven_by_post(
            t: ir.PredicateTest(Word),
            post_mask: Word,
            post_val: Word,
        ) bool {
            assert(Ops.eql(Ops.bit_and(post_mask, post_val), post_val));
            return switch (t) {
                .mask => |m| blk: {
                    assert(Ops.eql(Ops.bit_and(m.mask, m.value), m.value));
                    const common = Ops.bit_and(post_mask, m.mask);
                    if (!m.negate) {
                        break :blk !Ops.eql(
                            Ops.bit_and(post_val, common),
                            Ops.bit_and(m.value, common),
                        );
                    }
                    break :blk Ops.eql(common, m.mask) and
                        Ops.eql(Ops.bit_and(post_val, m.mask), m.value);
                },
                .membership => |m| blk: {
                    assert(m.field.max_code < 64);
                    const f = m.field;
                    const fmask = Ops.set_field(Ops.zero, f.offset, f.width, ir.mask64(f.width));
                    if (!Ops.eql(Ops.bit_and(post_mask, fmask), fmask)) break :blk false;
                    const raw = Ops.get_field(post_val, f.offset, f.width);
                    const contains = m.codes & (@as(u64, 1) << @as(u6, @intCast(raw))) != 0;
                    break :blk (contains != m.negate) == false;
                },
                else => false,
            };
        }

        fn inv_proven_by_post(
            self: *const Self,
            inv_idx: usize,
            post_mask: Word,
            post_val: Word,
        ) bool {
            assert(inv_idx < self.inv_fast.items.len);
            assert(Ops.eql(Ops.bit_and(post_mask, post_val), post_val));
            const fast = self.inv_fast.items[inv_idx] orelse return false;
            return switch (fast) {
                .constant => |c| c,
                .test_ => |t| switch (t) {
                    .mask => |m| blk: {
                        const common = Ops.bit_and(post_mask, m.mask);
                        if (m.negate) {
                            break :blk !Ops.eql(
                                Ops.bit_and(post_val, common),
                                Ops.bit_and(m.value, common),
                            );
                        }
                        break :blk Ops.eql(common, m.mask) and
                            Ops.eql(Ops.bit_and(post_val, m.mask), m.value);
                    },
                    else => false,
                },
                .reject_patterns => |rg| blk: {
                    const masks = self.pattern_masks.items[rg.start..][0..rg.len];
                    const vals = self.pattern_values.items[rg.start..][0..rg.len];
                    for (masks, vals) |pm, pv| {
                        if (Ops.eql(pm, Ops.empty)) continue;
                        const common = Ops.bit_and(post_mask, pm);
                        if (Ops.eql(Ops.bit_and(post_val, common), Ops.bit_and(pv, common))) {
                            break :blk false;
                        }
                    }
                    break :blk true;
                },
                .guarded_inv => |gi| test_disproven_by_post(gi.guard, post_mask, post_val) or
                    (if (gi.guard2) |g2|
                        test_disproven_by_post(g2, post_mask, post_val)
                    else
                        false),
                else => false,
            };
        }

        fn inv_preserved_by_table(
            self: *const Self,
            inv_idx: usize,
            rule: *const Rule,
            dynamic: Word,
        ) bool {
            assert(inv_idx < self.inv_fast.items.len);
            assert(self.layout.total_bits < Ops.bits);
            const fast = self.inv_fast.items[inv_idx] orelse return false;
            if (fast != .reject_table) return false;
            const table = fast.reject_table;
            if (table.width == 0 or table.width > 14) return false;
            const tm = ir.mask64(table.width);
            const tmask = Ops.set_field(Ops.zero, table.offset, table.width, tm);
            if (!Ops.eql(Ops.bit_and(dynamic, tmask), Ops.zero)) return false;
            const pre_m: u32 = @intCast(Ops.get_field(rule.guard_mask, table.offset, table.width));
            const pre_v: u32 = @intCast(Ops.get_field(rule.guard_val, table.offset, table.width));
            const keep: u32 = @intCast(Ops.get_field(rule.write_keep, table.offset, table.width));
            const set: u32 = @intCast(Ops.get_field(rule.write_set, table.offset, table.width));
            const count = @as(u32, 1) << @intCast(table.width);
            var x: u32 = 0;
            while (x < count) : (x += 1) {
                if ((x & pre_m) != pre_v) continue;
                const bit = @as(u64, 1) << @as(u6, @truncate(x));
                if (table.rejects[x / 64] & bit != 0) continue;
                const nx = (x & keep) | set;
                const nbit = @as(u64, 1) << @as(u6, @truncate(nx));
                if (table.rejects[nx / 64] & nbit != 0) return false;
            }
            return true;
        }

        fn prune_rule_invs(self: *const Self, rule: *Rule, dynamic: Word) void {
            assert(self.layout.total_bits < Ops.bits);
            assert(self.inv_read_bits.items.len == self.inv_fast.items.len);
            if (rule.check_inv_mask == 0) return;
            const state_mask = Ops.low_mask(self.layout.total_bits);
            const static_bits = Ops.bit_and(state_mask, Ops.bit_not(dynamic));
            const preserved = Ops.bit_and(
                Ops.bit_and(rule.write_keep, Ops.bit_not(rule.write_set)),
                static_bits,
            );
            const from_guard = Ops.bit_and(rule.guard_mask, preserved);
            const from_write = Ops.bit_and(
                Ops.bit_or(Ops.bit_not(rule.write_keep), rule.write_set),
                static_bits,
            );
            const post_mask = Ops.bit_or(from_guard, from_write);
            const post_val = Ops.bit_or(
                Ops.bit_and(rule.guard_val, from_guard),
                Ops.bit_and(rule.write_set, from_write),
            );
            var mask = rule.check_inv_mask;
            while (mask != 0) {
                const i: usize = @ctz(mask);
                mask &= mask - 1;
                if (self.inv_proven_by_post(i, post_mask, post_val) or
                    self.inv_preserved_by_table(i, rule, dynamic))
                {
                    rule.check_inv_mask &= ~var_bit(@intCast(i));
                }
            }
        }

        fn fold_rule(self: *Self, action_id: u32) Error!bool {
            assert(self.assigned == self.layout.required());
            assert(!self.initial);
            if (self.inv_reads.items.len > 64) return false;
            const rule: Rule = .{
                .guard_mask = Ops.zero,
                .guard_val = Ops.zero,
                .write_keep = Ops.low_mask(self.layout.total_bits),
                .write_set = Ops.zero,
                .check_inv_mask = 0,
                .action_id = action_id,
            };
            const start = self.rule_updates.items.len;
            const guard_start = self.rule_guards.items.len;
            var action: FoldAction = .{ .rule = rule, .update_start = start };
            defer action.stack.deinit(self.ctx.gpa);
            defer action.tests.deinit(self.ctx.gpa);
            const tape = self.ops.items[self.tape..];
            var pc_: u32 = 0;
            var folded = false;
            defer if (!folded) {
                self.rule_updates.shrinkRetainingCapacity(start);
                self.rule_guards.shrinkRetainingCapacity(guard_start);
            };
            while (pc_ < tape.len) {
                const op = tape[pc_];
                pc_ += 1;
                if (op == .jump_if_false or op == .jump_if_true) {
                    const target = if (op == .jump_if_false) op.jump_if_false else op.jump_if_true;
                    pc_ = (try self.fold_branch(
                        tape,
                        pc_,
                        target,
                        op == .jump_if_false,
                        &action,
                    )) orelse return false;
                } else if (!try self.fold_op(op, &action)) {
                    return false;
                }
            }
            if (action.stack.items.len != 0) return false;
            const state_mask = Ops.low_mask(self.layout.total_bits);
            const write_bits = Ops.bit_and(
                Ops.bit_or(
                    Ops.bit_or(Ops.bit_not(action.rule.write_keep), action.rule.write_set),
                    action.dynamic,
                ),
                state_mask,
            );
            action.rule.check_inv_mask = self.inv_mask_for_write_bits(write_bits);
            const rule_start = self.rules.items.len;
            if (!try self.fold_expand(action.rule, action.tests.items)) return false;
            for (self.rules.items[rule_start..]) |*r| self.prune_rule_invs(r, action.dynamic);
            if (self.rule_updates.items.len > start or self.rule_guards.items.len > guard_start) {
                try self.finalize_delta_rules(rule_start, start, guard_start);
            }
            folded = true;
            return true;
        }

        fn finalize_delta_rules(
            self: *Self,
            rule_start: usize,
            update_start: usize,
            guard_start: usize,
        ) Allocator.Error!void {
            assert(rule_start < self.rules.items.len);
            assert(update_start <= self.rule_updates.items.len);
            assert(guard_start <= self.rule_guards.items.len);
            const updates: ir.Range = .{
                .start = @intCast(update_start),
                .len = @intCast(self.rule_updates.items.len - update_start),
            };
            const guards: ir.Range = .{
                .start = @intCast(guard_start),
                .len = @intCast(self.rule_guards.items.len - guard_start),
            };
            for (self.rules.items[rule_start..]) |rule| {
                try self.delta_rules.append(self.ctx.gpa, .{
                    .rule = rule,
                    .updates = updates,
                    .guards = guards,
                });
            }
            self.rules.shrinkRetainingCapacity(rule_start);
        }

        fn fold_op(self: *Self, op: Op, action: *FoldAction) Error!bool {
            assert(!self.initial);
            assert(action.stack.items.len <= self.ops.items.len - self.tape);
            const rule = &action.rule;
            switch (op) {
                .guard_bail_if_false => {
                    // A later guard must not hide an out-of-domain arithmetic write.
                    if (self.rule_updates.items.len != action.update_start) return false;
                    const x = action.stack.pop() orelse return false;
                    if (x == .constant) return x.constant == 1;
                    return self.fold_action_guard(action, x);
                },
                .assign_field, .patch_field => |f| {
                    const x = action.stack.pop() orelse return false;
                    return self.fold_assignment(action, f, x, op == .patch_field);
                },
                .unchanged, .copy_unchanged => {
                    const mask = if (op == .unchanged) op.unchanged else op.copy_unchanged.mask;
                    if (!Ops.eql(Ops.bit_and(action.assigned, mask), Ops.zero)) return false;
                    action.assigned = Ops.bit_or(action.assigned, mask);
                    rule.write_keep = Ops.bit_or(rule.write_keep, mask);
                    rule.write_set = Ops.bit_and(rule.write_set, Ops.bit_not(mask));
                },
                .read_field => |read| {
                    if (read.source == .current) {
                        return self.fold_value(op, &action.stack, action.at);
                    }
                    const f = read.field;
                    const mask = Ops.set_field(Ops.zero, f.offset, f.width, ir.mask64(f.width));
                    const overwritten = Ops.bit_or(rule.write_set, action.dynamic);
                    if (!Ops.eql(Ops.bit_and(action.assigned, mask), mask) or
                        !Ops.eql(Ops.bit_and(rule.write_keep, mask), mask) or
                        !Ops.eql(Ops.bit_and(overwritten, mask), Ops.zero))
                    {
                        return false;
                    }
                    if (f.width == 0) return false;
                    try action.stack.append(self.ctx.gpa, .{ .field = f });
                },
                .seq_append, .seq_tail => |write| {
                    return self.fold_sequence(action, write, op == .seq_append);
                },
                .save_at => action.at = action.stack.pop() orelse return false,
                .mark_assigned, .emit_state => {},
                else => return self.fold_value(op, &action.stack, action.at),
            }
            return true;
        }

        fn fold_action_guard(self: *Self, action: *FoldAction, x: FoldValue) Error!bool {
            assert(!self.initial);
            assert(self.rule_updates.items.len == action.update_start);
            const condition = fold_match(x) orelse {
                const guard = fold_condition(x) orelse return false;
                try self.rule_guards.append(self.ctx.gpa, guard);
                return true;
            };
            if (condition.negate and @popCount(condition.mask) > 1) {
                try action.tests.append(self.ctx.gpa, condition);
                return true;
            }
            const mask = condition.mask;
            const raw = if (condition.negate) condition.raw ^ mask else condition.raw;
            return self.fold_guard(&action.rule, condition.field, mask, raw);
        }

        fn fold_value(self: *Self, op: Op, stack: *FoldStack, at: ?FoldValue) Error!bool {
            assert(!self.initial);
            assert(stack.items.len <= max_work);
            const gpa = self.ctx.gpa;
            switch (op) {
                .push => |code| try stack.append(gpa, .{ .constant = code }),
                .at => try stack.append(gpa, at orelse return false),
                .seq_head => |read| {
                    if (read.source != .current) return false;
                    try stack.append(gpa, .{ .head = read.layout });
                },
                .seq_len => |read| {
                    if (read.source != .current) return false;
                    var field = self.sequences.items[read.layout].len;
                    field.int_base = 0;
                    try stack.append(gpa, .{ .field = field });
                },
                .read_field => |read| {
                    if (read.source != .current) return false;
                    try stack.append(gpa, .{ .field = read.field });
                },
                .eq, .set_inter, .set_union, .set_diff, .set_bit_test, .int_cmp => {
                    const b = stack.pop() orelse return false;
                    const a = stack.pop() orelse return false;
                    try stack.append(gpa, fold_binary(op, a, b) orelse return false);
                },
                .int_in_slice => |range_| {
                    const x = stack.pop() orelse return false;
                    if (x != .field or x.field.max_code >= 64) return false;
                    const values = self.values.items[range_.start..][0..range_.len];
                    var codes: u64 = 0;
                    for (values) |value_| {
                        const raw = field_code(x.field, value_) orelse continue;
                        codes |= var_bit(@intCast(raw));
                    }
                    try stack.append(gpa, .{ .membership = .{ .field = x.field, .codes = codes } });
                },
                .int_add, .int_sub => {
                    const b = stack.pop() orelse return false;
                    const a = stack.pop() orelse return false;
                    try stack.append(gpa, fold_delta(op, a, b) orelse return false);
                },
                .bool_not => {
                    const x = stack.pop() orelse return false;
                    try stack.append(gpa, fold_not(x) orelse return false);
                },
                else => return false,
            }
            return true;
        }

        fn fold_delta(op: Op, a: FoldValue, b: FoldValue) ?FoldValue {
            assert(op == .int_add or op == .int_sub);
            const source, const other = if (op == .int_add and a == .constant)
                .{ b, a }
            else
                .{ a, b };
            if (source != .field or source.field.int_base == null or other != .constant) {
                return null;
            }
            const c = std.math.cast(i32, @as(i64, @bitCast(other.constant))) orelse return null;
            const step = std.math.cast(i8, if (op == .int_sub) -@as(i64, c) else c) orelse
                return null;
            assert(source.field.max_code <= std.math.maxInt(u32));
            return .{ .delta = .{ .field = source.field, .step = step } };
        }

        const FoldJump = struct { value: FoldValue, end: u32 };

        fn fold_branch(
            self: *Self,
            tape: []const Op,
            first: u32,
            target: u32,
            all: bool,
            action: *FoldAction,
        ) Error!?u32 {
            assert(first > 0 and first <= tape.len);
            assert(tape[first - 1] == .jump_if_false or tape[first - 1] == .jump_if_true);
            if (try self.fold_junction(tape, first, target, all, action)) |result| {
                action.stack.items[action.stack.items.len - 1] = result.value;
                return result.end;
            }
            if (!all or target <= first or target > tape.len or tape[target - 1] != .jump) {
                return null;
            }
            const end = tape[target - 1].jump;
            if (end <= target or end > tape.len) return null;
            const x = action.stack.getLastOrNull() orelse return null;
            const condition = fold_condition(x) orelse return null;
            const yes = tape[first .. target - 1];
            const no = tape[target..end];
            if (try self.fold_select(yes, no, condition, action.at)) |value_| {
                action.stack.items[action.stack.items.len - 1] = value_;
            } else {
                if (!try self.fold_conditional(action, condition, yes, no)) return null;
                _ = action.stack.pop();
            }
            return end;
        }

        fn fold_junction(
            self: *Self,
            tape: []const Op,
            first: u32,
            target: u32,
            all: bool,
            action: *const FoldAction,
        ) Error!?FoldJump {
            assert(first > 0 and first <= tape.len);
            assert(tape[first - 1] == .jump_if_false or tape[first - 1] == .jump_if_true);
            if (target < first + 2 or target >= tape.len) return null;
            const default, const skip, const short = .{
                tape[target - 2], tape[target - 1], tape[target],
            };
            if (default != .push or default.push != @intFromBool(all) or
                short != .push or short.push != @intFromBool(!all) or
                skip != .jump or skip.jump != target + 1) return null;
            var program: std.ArrayList(PredOp) = .empty;
            var keep = false;
            defer if (!keep) program.deinit(self.ctx.gpa);
            const first_value = action.stack.getLastOrNull() orelse return null;
            if (first_value == .logic) {
                try program.appendSlice(self.ctx.gpa, first_value.logic);
            } else {
                try program.append(self.ctx.gpa, predicate_op(first_value) orelse return null);
            }
            const jump_kind: std.meta.Tag(Op) = if (all) .jump_if_false else .jump_if_true;
            var start = first;
            for (first..target - 2) |index| {
                const op = tape[index];
                if (op != jump_kind) continue;
                if ((if (all) op.jump_if_false else op.jump_if_true) != target) return null;
                const x = (try self.fold_expression(tape[start..index], action.at)) orelse
                    return null;
                try program.append(self.ctx.gpa, predicate_op(x) orelse return null);
                try program.append(self.ctx.gpa, if (all) .and_ else .or_);
                start = @intCast(index + 1);
            }
            if (start != target - 2 or program.items.len > 64) return null;
            keep = true;
            return .{ .value = .{ .logic = program.items }, .end = target + 1 };
        }

        fn predicate_op(value_: FoldValue) ?PredOp {
            assert(value_ != .limit or value_.limit.cutoff <= value_.limit.field.max_code);
            assert(value_ != .membership or value_.membership.field.max_code < 64);
            if (value_ == .constant and value_.constant <= 1) {
                return .{ .constant = value_.constant == 1 };
            }
            return .{ .test_ = fold_test(value_) orelse return null };
        }

        fn fold_condition(x: FoldValue) ?ir.FastPred(Word) {
            assert(x != .logic or x.logic.len > 0);
            assert(x != .match or x.match.raw & ~x.match.mask == 0);
            if (x == .logic) return .{ .program = x.logic };
            const op = predicate_op(x) orelse return null;
            return switch (op) {
                .test_ => |test_| .{ .test_ = test_ },
                .constant => |constant| .{ .constant = constant },
                else => unreachable,
            };
        }

        fn fold_select(
            self: *Self,
            yes: []const Op,
            no: []const Op,
            condition: ir.FastPred(Word),
            at: ?FoldValue,
        ) Error!?FoldValue {
            assert(!self.initial);
            assert(yes.len + no.len <= self.ops.items.len - self.tape);
            const a = (try self.fold_expression(yes, at)) orelse return null;
            const b = (try self.fold_expression(no, at)) orelse return null;
            const arms = try self.ctx.gpa.alloc(FoldValue, 2);
            arms[0] = a;
            arms[1] = b;
            return .{ .select = .{ .condition = condition, .yes = &arms[0], .no = &arms[1] } };
        }

        const FoldWrites = struct {
            assigned: Word = Ops.zero,
            write_keep: Word = Ops.zero,
            write_set: Word = Ops.zero,
        };

        fn fold_conditional(
            self: *Self,
            action: *FoldAction,
            condition: ir.FastPred(Word),
            yes: []const Op,
            no: []const Op,
        ) Error!bool {
            assert(!self.initial);
            assert(yes.len + no.len <= self.ops.items.len - self.tape);
            const a = (try self.fold_write_arm(yes, action.at)) orelse return false;
            const b = (try self.fold_write_arm(no, action.at)) orelse return false;
            if (!Ops.eql(a.assigned, b.assigned) or
                !Ops.eql(Ops.bit_and(action.assigned, a.assigned), Ops.zero)) return false;
            action.assigned = Ops.bit_or(action.assigned, a.assigned);
            action.dynamic = Ops.bit_or(action.dynamic, a.assigned);
            try self.rule_updates.append(self.ctx.gpa, .{ .conditional = .{
                .condition = condition,
                .mask = a.assigned,
                .yes_keep = a.write_keep,
                .yes_set = a.write_set,
                .no_keep = b.write_keep,
                .no_set = b.write_set,
            } });
            return true;
        }

        fn fold_write_arm(self: *Self, tape: []const Op, at: ?FoldValue) Error!?FoldWrites {
            assert(!self.initial);
            assert(tape.len <= self.ops.items.len - self.tape);
            var writes: FoldWrites = .{};
            var stack: FoldStack = .empty;
            defer stack.deinit(self.ctx.gpa);
            for (tape) |op| {
                const mask = switch (op) {
                    .assign_field => |field| field_mask: {
                        const x = stack.pop() orelse return null;
                        if (!fold_write(&writes, field, x)) return null;
                        const raw = ir.mask64(field.width);
                        break :field_mask Ops.set_field(Ops.zero, field.offset, field.width, raw);
                    },
                    .unchanged, .copy_unchanged => keep: {
                        const mask = if (op == .unchanged) op.unchanged else op.copy_unchanged.mask;
                        writes.write_keep = Ops.bit_or(writes.write_keep, mask);
                        break :keep mask;
                    },
                    .mark_assigned => continue,
                    else => {
                        if (!try self.fold_value(op, &stack, at)) return null;
                        continue;
                    },
                };
                if (!Ops.eql(Ops.bit_and(writes.assigned, mask), Ops.zero)) return null;
                writes.assigned = Ops.bit_or(writes.assigned, mask);
            }
            if (stack.items.len != 0) return null;
            return writes;
        }

        fn fold_assignment(
            self: *Self,
            action: *FoldAction,
            f: ir.Field,
            x: FoldValue,
            is_patch: bool,
        ) Error!bool {
            assert(f.width <= 64);
            assert(@as(u32, f.offset) + f.width <= self.layout.total_bits);
            const mask = Ops.set_field(Ops.zero, f.offset, f.width, ir.mask64(f.width));
            const overlap = Ops.bit_and(action.assigned, mask);
            if (!Ops.eql(overlap, if (is_patch) mask else Ops.zero)) return false;
            if (!Ops.eql(Ops.bit_and(action.dynamic, mask), Ops.zero)) return false;
            action.assigned = Ops.bit_or(action.assigned, mask);
            if (x == .constant or x == .update or
                (x == .field and std.meta.eql(x.field, f))) return fold_write(&action.rule, f, x);
            if (f.width == 0) return false;
            const update = fold_field_update(f, x) orelse return false;
            // Both the unchanged arm and delta read the original packed field.
            action.rule.write_keep = Ops.bit_or(action.rule.write_keep, mask);
            action.rule.write_set = Ops.bit_and(action.rule.write_set, Ops.bit_not(mask));
            action.dynamic = Ops.bit_or(action.dynamic, mask);
            try self.rule_updates.append(self.ctx.gpa, .{ .field = update });
            return true;
        }

        fn fold_sequence(
            self: *Self,
            action: *FoldAction,
            write: ir.SequenceWrite,
            append: bool,
        ) Error!bool {
            assert(write.from.layout < self.sequences.items.len);
            assert(write.to < self.sequences.items.len);
            if (write.from.source != .current or write.patch) return false;
            const src = &self.sequences.items[write.from.layout];
            const dst = &self.sequences.items[write.to];
            const width = ir.dense_sequence_width(src, dst) orelse return false;
            const mask = Ops.set_field(Ops.zero, dst.len.offset, width, ir.mask64(width));
            if (!Ops.eql(Ops.bit_and(action.assigned, mask), Ops.zero)) return false;
            var update: ir.SequenceUpdate = .{ .write = write, .operation = .tail };
            if (append) {
                const value_ = action.stack.pop() orelse return false;
                update.operation = switch (value_) {
                    .constant => |code| .{ .append_constant = code },
                    .head => |layout| .{ .append_head = layout },
                    else => return false,
                };
            }
            action.assigned = Ops.bit_or(action.assigned, mask);
            action.dynamic = Ops.bit_or(action.dynamic, mask);
            try self.rule_updates.append(self.ctx.gpa, .{ .sequence = update });
            return true;
        }

        fn fold_field_update(field: ir.Field, x: FoldValue) ?ir.FieldUpdate(Word) {
            assert(field.width > 0);
            assert(field.max_code <= ir.mask64(field.width));
            if (x == .select) return .{
                .field = field,
                .condition = x.select.condition,
                .yes = fold_update_value(field, x.select.yes.*) orelse return null,
                .no = fold_update_value(field, x.select.no.*) orelse return null,
            };
            if (fold_update_value(field, x)) |value_| return .{ .field = field, .yes = value_ };
            if (field.width != 1 or field.max_code != 1 or field.int_base != null) return null;
            return .{
                .field = field,
                .condition = fold_condition(x) orelse return null,
                .yes = .{ .constant = 1 },
                .no = .{ .constant = 0 },
            };
        }

        fn fold_update_value(field: ir.Field, x: FoldValue) ?ir.UpdateValue {
            assert(field.width > 0);
            assert(field.max_code <= ir.mask64(field.width));
            return switch (x) {
                .constant => |c| .{ .constant = field_code(field, c) orelse return null },
                .field => |f| if (std.meta.eql(field, f)) .keep else .{ .copy = f },
                .delta => |d| if (field.int_base != null)
                    .{ .delta = .{ .source = d.field, .step = d.step } }
                else
                    null,
                else => null,
            };
        }

        fn fold_test(x: FoldValue) ?ir.PredicateTest(Word) {
            assert(x != .limit or x.limit.field.int_base != null);
            assert(x != .membership or x.membership.field.max_code < 64);
            return switch (x) {
                .limit => |limit| .{ .limit = limit },
                .relation => |relation| .{ .relation = relation },
                .membership => |members| .{ .membership = members },
                else => .{ .mask = mask_test(fold_match(x) orelse return null) },
            };
        }

        fn fold_match(x: FoldValue) ?FoldTest {
            return switch (x) {
                .match => |m| condition: {
                    assert(m.raw & ~m.mask == 0);
                    assert(m.mask <= ir.mask64(m.field.width));
                    break :condition m;
                },
                .field => |f| if (f.width == 1 and f.int_base == null)
                    .{ .field = f, .mask = 1, .raw = 1 }
                else
                    null,
                else => null,
            };
        }

        fn fold_not(x: FoldValue) ?FoldValue {
            if (x == .constant) {
                if (x.constant > 1) return null;
                return .{ .constant = x.constant ^ 1 };
            }
            if (x == .relation) {
                var relation = x.relation;
                relation.cmp = switch (relation.cmp) {
                    .eq => .ne,
                    .ne => .eq,
                    .lt => .ge,
                    .le => .gt,
                    .gt => .le,
                    .ge => .lt,
                };
                return .{ .relation = relation };
            }
            if (x == .membership) {
                var members = x.membership;
                members.negate = !members.negate;
                return .{ .membership = members };
            }
            if (x == .limit) {
                var limit = x.limit;
                limit.lower = !limit.lower;
                return .{ .limit = limit };
            }
            var condition = fold_match(x) orelse return null;
            assert(condition.raw <= condition.mask);
            assert(condition.mask <= ir.mask64(condition.field.width));
            if (condition.mask == 0) return .{ .constant = @intFromBool(condition.negate) };
            condition.negate = !condition.negate;
            return .{ .match = condition };
        }

        fn fold_binary(op: Op, a: FoldValue, b: FoldValue) ?FoldValue {
            assert(op == .eq or op == .set_inter or op == .set_union or op == .set_diff or
                op == .set_bit_test or op == .int_cmp);
            if (a == .field and b == .field and (op == .eq or op == .int_cmp)) {
                if ((a.field.int_base == null) != (b.field.int_base == null)) return null;
                return .{ .relation = .{
                    .lhs = a.field,
                    .rhs = b.field,
                    .cmp = if (op == .eq) .eq else op.int_cmp,
                } };
            }
            if (op == .int_cmp) return fold_cmp(op.int_cmp, a, b);
            if (a == .constant and b == .constant) {
                return .{ .constant = switch (op) {
                    .eq => @intFromBool(a.constant == b.constant),
                    .set_inter => a.constant & b.constant,
                    .set_union => a.constant | b.constant,
                    .set_diff => a.constant & ~b.constant,
                    .set_bit_test => @intFromBool(a.constant & fold_element(op, b.constant) != 0),
                    else => unreachable,
                } };
            }
            const c, const x = if (b == .constant) .{ b.constant, a } else swap: {
                if (a != .constant or op == .set_diff or op == .set_bit_test) return null;
                break :swap .{ a.constant, b };
            };
            assert(x != .constant);
            if (op == .eq and x == .intersection) {
                const f = x.intersection.field;
                const mask = x.intersection.mask;
                if (c & ~mask != 0) return .{ .constant = 0 };
                return .{ .match = .{ .field = f, .mask = mask, .raw = c } };
            }
            if (x != .field) return null;
            const f = x.field;
            const mask = ir.mask64(f.width);
            if (op == .eq) {
                const raw = field_code(f, c) orelse return .{ .constant = 0 };
                return .{ .match = .{ .field = f, .mask = mask, .raw = raw } };
            }
            // Set fields have a full-width bit domain. The bytecode is typed by the compiler.
            if (f.int_base != null or f.max_code != mask) return null;
            return switch (op) {
                .set_inter => .{ .intersection = .{ .field = f, .mask = c & mask } },
                .set_union => if (c & ~mask == 0)
                    .{ .update = .{ .field = f, .keep = mask & ~c, .set = c } }
                else
                    null,
                .set_diff => .{ .update = .{ .field = f, .keep = mask & ~c, .set = 0 } },
                .set_bit_test => bit_test: {
                    const bit = fold_element(op, c);
                    if (bit & mask == 0) break :bit_test .{ .constant = 0 };
                    break :bit_test .{ .match = .{ .field = f, .mask = bit, .raw = bit } };
                },
                else => unreachable,
            };
        }

        fn fold_cmp(cmp: ir.IntCmp, a: FoldValue, b: FoldValue) ?FoldValue {
            if (a != .field and b != .field) return null;
            if (a != .constant and b != .constant) return null;
            const field = if (a == .field) a.field else b.field;
            const base = field.int_base orelse return null;
            const raw_limit: i64 = @bitCast(if (a == .constant) a.constant else b.constant);
            const limit = std.math.cast(i32, raw_limit) orelse return null;
            const inclusive, const lower = switch (cmp) {
                .lt => .{ b == .field, a == .field },
                .le => .{ a == .field, a == .field },
                .gt => .{ a == .field, b == .field },
                .ge => .{ b == .field, b == .field },
                else => return null,
            };
            // Partition the raw domain at the boundary between the two intervals.
            const cutoff = @as(i64, limit) - base + @intFromBool(inclusive);
            assert(field.max_code <= std.math.maxInt(u32));
            assert(field.max_code <= ir.mask64(field.width));
            if (cutoff <= 0) return .{ .constant = @intFromBool(!lower) };
            if (cutoff > field.max_code) return .{ .constant = @intFromBool(lower) };
            const split: u64 = @intCast(cutoff);
            if (!std.math.isPowerOfTwo(split)) {
                return .{ .limit = .{ .field = field, .cutoff = split, .lower = lower } };
            }
            return .{ .match = .{
                .field = field,
                .mask = ir.mask64(field.width) & ~(split - 1),
                .raw = 0,
                .negate = !lower,
            } };
        }

        fn fold_element(op: Op, code: u64) u64 {
            assert(op == .set_bit_test);
            const span = op.set_bit_test;
            assert(@as(i64, span.hi) - span.lo < 64 and span.hi >= span.lo);
            const signed: i64 = @bitCast(code);
            if (signed < span.lo or signed > span.hi) return 0;
            return var_bit(@intCast(signed - span.lo));
        }

        fn fold_write(rule: anytype, f: ir.Field, value_: FoldValue) bool {
            const width_mask = ir.mask64(f.width);
            const keep, const raw = switch (value_) {
                .constant => |c| .{ @as(u64, 0), field_code(f, c) orelse return false },
                .field => |source| if (std.meta.eql(source, f))
                    .{ width_mask, @as(u64, 0) }
                else
                    return false,
                .update => |u| update: {
                    if (!std.meta.eql(u.field, f)) return false;
                    // Every input combination is legal for these fields, as is every output.
                    if (f.int_base != null or f.max_code != width_mask) return false;
                    break :update .{ u.keep, u.set };
                },
                else => return false,
            };
            assert(raw <= f.max_code);
            assert((keep | raw) <= width_mask);
            rule.write_keep = Ops.set_field(rule.write_keep, f.offset, f.width, keep);
            rule.write_set = Ops.set_field(rule.write_set, f.offset, f.width, raw);
            return true;
        }

        fn fold_guard(self: *Self, rule: anytype, f: ir.Field, raw_mask: u64, raw: u64) bool {
            assert(raw & ~raw_mask == 0 and raw_mask <= ir.mask64(f.width));
            assert(@as(u32, f.offset) + f.width <= self.layout.total_bits);
            const mask = Ops.set_field(Ops.zero, f.offset, f.width, raw_mask);
            const candidate = Ops.set_field(Ops.zero, f.offset, f.width, raw);
            const overlap = Ops.bit_and(rule.guard_mask, mask);
            if (!Ops.eql(Ops.bit_and(rule.guard_val, overlap), Ops.bit_and(candidate, overlap))) {
                return false;
            }
            rule.guard_mask = Ops.bit_or(rule.guard_mask, mask);
            rule.guard_val = Ops.bit_or(rule.guard_val, candidate);
            return true;
        }

        fn fold_expand(self: *Self, rule: Rule, tests: []const FoldTest) Error!bool {
            assert(!self.initial);
            const start = self.rules.items.len;
            try self.rules.append(self.ctx.gpa, rule);
            for (tests) |condition| {
                assert(condition.negate and @popCount(condition.mask) > 1);
                const end = self.rules.items.len;
                for (start..end) |i| {
                    var prefix = self.rules.items[i];
                    var bits = condition.mask;
                    var first = true;
                    // Partition inequality by the first bit which differs from the target.
                    while (bits != 0) {
                        const bit = var_bit(@intCast(@ctz(bits)));
                        bits &= bits - 1;
                        var candidate = prefix;
                        const differs = (condition.raw ^ bit) & bit;
                        if (self.fold_guard(&candidate, condition.field, bit, differs)) {
                            if (first) {
                                self.rules.items[i] = candidate;
                                first = false;
                            } else {
                                try self.rules.append(self.ctx.gpa, candidate);
                            }
                        }
                        const agrees = condition.raw & bit;
                        if (!self.fold_guard(&prefix, condition.field, bit, agrees)) break;
                    }
                    if (first or self.rules.items.len - start > 1024) {
                        self.rules.shrinkRetainingCapacity(start);
                        return false;
                    }
                }
            }
            return true;
        }

        fn pack_rules(self: *Self) Error!ir.BitRules(Word) {
            const rules = self.rules.items;
            const len: u32 = @intCast(rules.len);
            const padded = (len + 3) & ~@as(u32, 3);
            assert(padded % 4 == 0);
            assert(padded >= rules.len and padded - rules.len < 4);
            const gpa = self.ctx.gpa;
            const masks = try gpa.alloc(Word, padded);
            const vals = try gpa.alloc(Word, padded);
            const keeps = try gpa.alloc(Word, padded);
            const sets = try gpa.alloc(Word, padded);
            const ids = try gpa.alloc(u32, padded);
            const invs = try gpa.alloc(u64, padded);
            for (0..padded) |i| {
                const r: Rule = if (i < rules.len) rules[i] else .{
                    .guard_mask = Ops.empty,
                    .guard_val = Ops.empty,
                    .write_keep = Ops.zero,
                    .write_set = Ops.zero,
                    .check_inv_mask = 0,
                    .action_id = 0,
                };
                masks[i] = r.guard_mask;
                vals[i] = r.guard_val;
                keeps[i] = r.write_keep;
                sets[i] = r.write_set;
                ids[i] = r.action_id;
                invs[i] = r.check_inv_mask;
            }
            return .{
                .len = len,
                .guard_masks = masks,
                .guard_vals = vals,
                .write_keeps = keeps,
                .write_sets = sets,
                .action_ids = ids,
                .inv_masks = invs,
            };
        }

        fn to_compact_guard(pred: ir.FastPred(Word)) ?ir.CompactGuard {
            assert(pred != .program or pred.program.len > 0);
            if (pred != .test_) return null;
            return switch (pred.test_) {
                .membership => |m| mem: {
                    if (m.field.width == 0 or m.field.width > 6 or m.field.max_code >= 64) {
                        break :mem null;
                    }
                    assert(m.field.max_code < 64);
                    const full = ir.mask64(@intCast(m.field.max_code + 1));
                    const allowed = if (m.negate) (~m.codes & full) else (m.codes & full);
                    break :mem .{
                        .kind = .membership,
                        .off_a = m.field.offset,
                        .width_a = m.field.width,
                        .imm = allowed,
                    };
                },
                .limit => |l| lim: {
                    if (l.field.width == 0 or l.field.width > 64) break :lim null;
                    assert(l.cutoff <= l.field.max_code);
                    break :lim .{
                        .kind = if (l.lower) .limit_lt else .limit_ge,
                        .off_a = l.field.offset,
                        .width_a = l.field.width,
                        .imm = l.cutoff,
                    };
                },
                .relation => |r| rel: {
                    if (r.lhs.width == 0 or r.rhs.width == 0) break :rel null;
                    if (!std.meta.eql(r.lhs.int_base, r.rhs.int_base)) break :rel null;
                    const kind: ir.GuardKind, const swap: bool = switch (r.cmp) {
                        .eq => .{ .rel_eq, false },
                        .ne => .{ .rel_ne, false },
                        .lt => .{ .rel_lt, false },
                        .le => .{ .rel_le, false },
                        .gt => .{ .rel_lt, true },
                        .ge => .{ .rel_le, true },
                    };
                    const a = if (swap) r.rhs else r.lhs;
                    const b = if (swap) r.lhs else r.rhs;
                    break :rel .{
                        .kind = kind,
                        .off_a = a.offset,
                        .off_b = b.offset,
                        .width_a = a.width,
                        .width_b = b.width,
                    };
                },
                .mask => null,
            };
        }

        fn pack_delta_guards(self: *Self) Error!ir.FastGuards(Word) {
            const deltas = self.delta_rules.items;
            const len: u32 = @intCast(deltas.len);
            if (len == 0) return .{};
            const padded = (len + 3) & ~@as(u32, 3);
            assert(padded >= len and padded % 4 == 0);
            const gpa = self.ctx.gpa;
            const masks = try gpa.alloc(Word, padded);
            const vals = try gpa.alloc(Word, padded);
            const ranges = try gpa.alloc(ir.CompactRange, len);
            var compact: std.ArrayList(ir.CompactGuard) = .empty;
            var slow: std.ArrayList(ir.FastPred(Word)) = .empty;
            for (0..padded) |i| {
                if (i >= len) {
                    masks[i] = Ops.empty;
                    vals[i] = Ops.empty;
                    continue;
                }
                const delta = &deltas[i];
                masks[i] = delta.rule.guard_mask;
                vals[i] = delta.rule.guard_val;
                const c_start = compact.items.len;
                const s_start = slow.items.len;
                for (self.rule_guards.items[delta.guards.start..][0..delta.guards.len]) |g| {
                    if (c_start <= std.math.maxInt(u16) and compact.items.len - c_start < 255) {
                        if (to_compact_guard(g)) |cg| {
                            try compact.append(gpa, cg);
                            continue;
                        }
                    }
                    try slow.append(gpa, g);
                }
                delta.guards = .{
                    .start = @intCast(s_start),
                    .len = @intCast(slow.items.len - s_start),
                };
                ranges[i] = .{
                    .start = @intCast(c_start),
                    .len = @intCast(compact.items.len - c_start),
                    .has_slow = delta.guards.len != 0,
                };
            }
            self.rule_guards = slow;
            assert(ranges.len == len);
            return .{
                .len = len,
                .guard_masks = masks,
                .guard_vals = vals,
                .compact = compact.items,
                .ranges = ranges,
            };
        }

        fn pack_det_guards(self: *Self) Error!ir.FastGuards(Word) {
            const len: u32 = @intCast(self.det.items.len);
            if (len == 0) return .{};
            assert(self.det_guard_masks.items.len == len);
            assert(self.det_guard_vals.items.len == len and self.det_ranges.items.len == len);
            const padded = (len + 3) & ~@as(u32, 3);
            const gpa = self.ctx.gpa;
            const masks = try gpa.alloc(Word, padded);
            const vals = try gpa.alloc(Word, padded);
            for (0..padded) |i| {
                masks[i] = if (i < len) self.det_guard_masks.items[i] else Ops.empty;
                vals[i] = if (i < len) self.det_guard_vals.items[i] else Ops.empty;
            }
            return .{
                .len = len,
                .guard_masks = masks,
                .guard_vals = vals,
                .compact = self.det_compact.items,
                .ranges = self.det_ranges.items,
            };
        }

        const Goal = union(enum) {
            term: Term,
            neg_guard: Term,
            assign: struct { index: u6, rhs: Term },
            end_loop: u32,
            disjunction: Disjunction,
            after_arm: struct { rest: Disjunction, skip: ?u32 },
            after_then: struct {
                no: Term,
                index: ?u6,
                guard: u32,
                before: u64,
            },
            after_else: struct { jump: u32, then_assigned: u64 },
        };

        const Disjunction = struct {
            terms: []const Term,
            index: u32,
            slot: u4,
            before: u64,
            after: ?u64 = null,
            exits: *std.ArrayList(u32),
        };

        const BranchTerm = struct { term: Term, negate: bool = false };
        const Selection = struct { set_t: Term, scalar: Scalar, element: u6 };
        const Branch = struct {
            terms: []const BranchTerm,
            selections: []const Selection = &.{},
        };

        fn goal_push(self: *Self, goal: Goal) Error!void {
            if (self.goals.items.len >= max_work) return error.Bail;
            try self.goals.append(self.ctx.gpa, goal);
            assert(self.goals.items.len > 0);
            assert(self.goals.items.len <= max_work);
        }

        fn action_body_terms(self: *Self, roots: []const BranchTerm) Error!void {
            assert(self.goals.items.len == 0);
            assert(self.loops == 0);
            var i = roots.len;
            while (i > 0) {
                i -= 1;
                const g: Goal = if (roots[i].negate)
                    .{ .neg_guard = roots[i].term }
                else
                    .{ .term = roots[i].term };
                try self.goal_push(g);
            }
            var steps: u32 = 0;
            while (self.goals.pop()) |goal| {
                steps += 1;
                if (steps > max_work) return error.Bail;
                if (goal == .end_loop) {
                    if (self.assigned != self.layout.required()) return error.Bail;
                    if (self.loops == self.choices) try self.emit(.emit_state);
                    try self.close_choice(goal.end_loop);
                } else try self.goal_step(goal);
            }
            if (self.assigned != self.layout.required()) return error.Bail;
            assert(self.loops == 0);
            if (self.choices == 0) try self.emit(.emit_state);
        }

        fn action_body(self: *Self, roots: []const Term) Error!void {
            assert(self.goals.items.len == 0);
            assert(self.loops == 0);
            const items = try self.ctx.gpa.alloc(BranchTerm, roots.len);
            for (items, roots) |*o, r| o.* = .{ .term = r };
            return self.action_body_terms(items);
        }

        fn goal_step(self: *Self, goal: Goal) Error!void {
            assert(self.assigned & ~self.layout.required() == 0);
            switch (goal) {
                .term => |t| try self.compile_goal(t),
                .neg_guard => |t| {
                    try self.compile_expr(t, .boolean);
                    try self.emit(.bool_not);
                    try self.emit(.guard_bail_if_false);
                },
                .assign => |a| try self.assignment(a.index, a.rhs),
                .after_then => |b| {
                    const end = try self.jump(.{ .jump = 0 });
                    self.patch(b.guard);
                    const then_assigned = self.assigned;
                    self.assigned = b.before;
                    try self.goal_push(.{ .after_else = .{
                        .jump = end,
                        .then_assigned = then_assigned,
                    } });
                    try self.goal_push(assignment_goal(b.index, b.no));
                },
                .after_else => |b| {
                    if (self.assigned != b.then_assigned) return error.Bail;
                    assert(b.jump < self.pc());
                    self.patch(b.jump);
                },
                .disjunction => |d| try self.disjunction_arm(d),
                .after_arm => |arm| {
                    var rest = arm.rest;
                    if (rest.after) |assigned| {
                        if (self.assigned != assigned) return error.Bail;
                    } else rest.after = self.assigned;
                    if (arm.skip) |skip| {
                        const exit = try self.jump(.{ .jump = 0 });
                        try rest.exits.append(self.ctx.gpa, exit);
                        self.patch(skip);
                    }
                    try self.goal_push(.{ .disjunction = rest });
                },
                .end_loop => unreachable,
            }
        }

        fn compile_goal(self: *Self, term: Term) Error!void {
            assert(self.work.items.len == 0);
            const ctx = self.ctx;
            const t = try ctx.expand(term);
            const n = ctx.expr(t);
            assert(t.node != none);
            if (n == .if_expr) return self.goal_if(t, n.if_expr, null);
            const complete = self.assigned == self.layout.required();
            if (n == .quant and !complete) return self.goal_quant(t, n.quant);
            if (n == .op) {
                const args = ctx.args(n.op.args);
                switch (n.op.kind) {
                    .and_op, .conj_list => {
                        var i = args.len;
                        while (i > 0) {
                            i -= 1;
                            try self.goal_push(.{ .term = t.with(args[i]) });
                        }
                        return;
                    },
                    .or_op, .disj_list => {
                        if (!complete) {
                            const terms = try term_list(ctx, t, args);
                            return self.goal_disjunction(terms);
                        }
                    },
                    .imp => if (!complete) return error.Bail,
                    .eq, .in_set, .subseteq => {
                        assert(args.len == 2);
                        if (try ctx.target(t.with(args[0]), self.initial)) |i| {
                            if (self.assigned & var_bit(i) == 0) {
                                if (n.op.kind == .eq) {
                                    return self.goal_push(.{ .assign = .{
                                        .index = i,
                                        .rhs = t.with(args[1]),
                                    } });
                                }
                                return self.choose_assignment(
                                    i,
                                    t.with(args[0]),
                                    t.with(args[1]),
                                    n.op.kind,
                                );
                            }
                        }
                    },
                    .unchanged => {
                        assert(args.len == 1);
                        if (self.initial) return error.Bail;
                        return self.unchanged(t.with(args[0]));
                    },
                    else => {},
                }
            }
            try self.compile_expr(t, .boolean);
            try self.emit(.guard_bail_if_false);
        }

        fn forall_body_needs_bool(ctx: Context, root: Term) bool {
            assert(root.node < ctx.store.nodes.items.len);
            var stack: [64]Term = undefined;
            var sp: usize = 1;
            stack[0] = root;
            var steps: u32 = 0;
            while (sp > 0) : (steps += 1) {
                if (steps >= 128) return true;
                sp -= 1;
                const t = ctx.expand(stack[sp]) catch return true;
                const n = ctx.expr(t);
                switch (n) {
                    .quant => |q| {
                        if (!q.is_forall) return true;
                        if (sp < stack.len) {
                            stack[sp] = t.with(q.body);
                            sp += 1;
                        } else return true;
                    },
                    .op => |o| switch (o.kind) {
                        .or_op, .disj_list, .imp => return true,
                        .and_op, .conj_list => {
                            for (ctx.args(o.args)) |a| {
                                if (sp >= stack.len) return true;
                                stack[sp] = t.with(a);
                                sp += 1;
                            }
                        },
                        else => {},
                    },
                    .if_expr => |ie| {
                        if (sp + 2 > stack.len) return true;
                        stack[sp] = t.with(ie.then_br);
                        stack[sp + 1] = t.with(ie.else_br);
                        sp += 2;
                    },
                    .label => |lb| {
                        if (sp >= stack.len) return true;
                        stack[sp] = t.with(lb.body);
                        sp += 1;
                    },
                    else => {},
                }
            }
            assert(steps > 0);
            return false;
        }

        fn goal_quant(self: *Self, t: Term, quant: @FieldType(ast.Expr, "quant")) Error!void {
            assert(self.assigned != self.layout.required());
            if (!self.initial and quant.is_forall and
                forall_body_needs_bool(self.ctx, t.with(quant.body)))
            {
                const lvl = self.ctx.env.node_level_in_env(t.node, t.env) catch return error.Bail;
                if (lvl <= 1) {
                    try self.compile_expr(t, .boolean);
                    return self.emit(.guard_bail_if_false);
                }
            }
            const terms = try bound_terms(self.ctx, t.with(quant.body), quant.bounds);
            assert(terms.len <= max_items);
            if (!quant.is_forall) return self.goal_disjunction(terms);
            var i = terms.len;
            while (i > 0) {
                i -= 1;
                try self.goal_push(.{ .term = terms[i] });
            }
        }

        fn goal_disjunction(self: *Self, terms: []const Term) Error!void {
            if (terms.len > max_items) return error.Bail;
            assert(self.assigned != self.layout.required());
            if (terms.len == 0) {
                try self.emit(.{ .push = 0 });
                return self.emit(.guard_bail_if_false);
            }
            const codes = try self.ctx.gpa.alloc(u64, terms.len);
            for (codes, 0..) |*code, i| code.* = i;
            const slot = try self.open_loop(codes);
            const exits = try self.ctx.gpa.create(std.ArrayList(u32));
            exits.* = .empty;
            assert(terms.len == codes.len);
            try self.goal_push(.{ .disjunction = .{
                .terms = terms,
                .index = 0,
                .slot = slot,
                .before = self.assigned,
                .exits = exits,
            } });
        }

        fn disjunction_arm(self: *Self, d: Disjunction) Error!void {
            assert(d.index <= d.terms.len);
            assert(d.slot < self.loops);
            if (d.index == d.terms.len) {
                assert(d.after == self.assigned);
                for (d.exits.items) |at| self.patch(at);
                return;
            }
            self.assigned = d.before;
            var skip: ?u32 = null;
            if (d.index + 1 < d.terms.len) {
                try self.emit(.{ .load_local = d.slot });
                try self.emit(.{ .push = d.index });
                try self.emit(.eq);
                skip = try self.jump(.{ .jump_if_false = 0 });
            }
            var rest = d;
            rest.index += 1;
            try self.goal_push(.{ .after_arm = .{ .rest = rest, .skip = skip } });
            try self.goal_push(.{ .term = d.terms[d.index] });
        }

        fn assignment_goal(index: ?u6, t: Term) Goal {
            assert(t.node != none);
            assert(t.env != none);
            return if (index) |i| .{ .assign = .{ .index = i, .rhs = t } } else .{ .term = t };
        }

        fn goal_if(
            self: *Self,
            t: Term,
            b: @FieldType(ast.Expr, "if_expr"),
            index: ?u6,
        ) Error!void {
            assert(b.then_br != none);
            assert(b.else_br != none);
            if (try self.ctx.constant(t.with(b.cond))) |id| {
                if (self.ctx.env.pool.tag(id) != .bool_v) return error.Bail;
                const branch = t.with(if (self.ctx.env.pool.bool_of(id)) b.then_br else b.else_br);
                return self.goal_push(assignment_goal(index, branch));
            }
            try self.compile_expr(t.with(b.cond), .boolean);
            const guard = try self.jump(.{ .jump_if_false = 0 });
            try self.goal_push(.{ .after_then = .{
                .no = t.with(b.else_br),
                .index = index,
                .guard = guard,
                .before = self.assigned,
            } });
            const yes = t.with(b.then_br);
            try self.goal_push(assignment_goal(index, yes));
        }

        fn unchanged(self: *Self, t: Term) Error!void {
            const ctx = self.ctx;
            const target = try ctx.expand(t);
            const n = ctx.expr(target);
            assert(!self.initial);
            if (n == .op and n.op.kind == .tuple) {
                const args = ctx.args(n.op.args);
                var bits: u64 = 0;
                for (args) |id| {
                    const index = ctx.variable(try ctx.expand(target.with(id))) orelse
                        return error.Bail;
                    bits |= var_bit(index);
                }
                return self.copy_unchanged(bits);
            }
            const index = ctx.variable(target) orelse return error.Bail;
            assert(index < self.layout.variables.len);
            return self.copy_unchanged(var_bit(index));
        }

        fn copy_unchanged(self: *Self, mask: u64) Error!void {
            assert(mask & ~self.layout.required() == 0);
            if (self.assigned & mask != 0) return error.Bail;
            var bits = mask;
            var packed_mask = Ops.zero;
            while (bits != 0) {
                const i: u6 = @intCast(@ctz(bits));
                bits &= bits - 1;
                const v = self.layout.variables[i];
                assert(@as(u32, v.offset) + v.width <= self.layout.total_bits);
                packed_mask = Ops.bit_or(packed_mask, self.var_mask(v));
            }
            try self.emit(.{ .copy_unchanged = .{ .mask = packed_mask, .logical = mask } });
            self.assigned |= mask;
        }

        fn var_mask(self: *const Self, v: Variable) Word {
            assert(@as(u32, v.offset) + v.width <= self.layout.total_bits);
            assert(self.layout.total_bits < Ops.bits);
            // Prefix masks avoid shifting an array word or crossing field-width limits.
            return Ops.bit_and(
                Ops.low_mask(@as(u32, v.offset) + v.width),
                Ops.bit_not(Ops.low_mask(v.offset)),
            );
        }

        fn mark_write(self: *Self, index: u6) Error!void {
            const bit = var_bit(index);
            assert(index < self.layout.variables.len);
            assert(self.assigned & bit == 0);
            self.assigned |= bit;
            self.writes |= bit;
            try self.emit(.{ .mark_assigned = index });
        }

        fn assignment(self: *Self, index: u6, rhs: Term) Error!void {
            assert(index < self.layout.variables.len);
            assert(self.assigned & var_bit(index) == 0);
            const v = self.layout.variables[index];
            const t = try self.ctx.expand(rhs);
            const n = self.ctx.expr(t);
            if (n == .if_expr and
                (v.domain == .sequence or v.domain == .function or v.domain == .record))
            {
                return self.goal_if(t, n.if_expr, index);
            }
            switch (v.domain) {
                .function => try self.function_assignment(index, t),
                .sequence => try self.sequence_assignment(index, t),
                .record => try self.record_assignment(index, t),
                else => {
                    const scalar = try Scalar.from(v.domain);
                    try self.compile_expr(t, scalar);
                    try self.emit(.{ .assign_field = scalar.field(v.offset, index) });
                },
            }
            try self.mark_write(index);
        }

        fn record_assignment(self: *Self, index: u6, t: Term) Error!void {
            const ctx = self.ctx;
            const v = self.layout.variables[index];
            assert(v.domain == .record);
            const fields = v.domain.record;
            const e = ctx.expr(t);
            if (e == .record) {
                const fns = ast.AstStore.get_slice(ast.FieldNode, &ctx.store.field_nodes, e.record);
                if (fns.len != fields.len) return error.Bail;
                for (fields) |rf| {
                    var found: ?ast.NodeId = null;
                    for (fns) |fd| if (fd.name == rf.name) {
                        found = fd.node;
                        break;
                    };
                    const node_id = found orelse return error.Bail;
                    try self.compile_expr(t.with(node_id), rf.scalar);
                    try self.emit(.{ .assign_field = rf.scalar.field(rf.offset, index) });
                }
                return;
            }
            if (e == .except) {
                const base = (try self.read_ref(t.with(e.except.base))) orelse return error.Bail;
                try self.copy_record(index, base);
                const updates = ast.AstStore.get_slice(
                    ast.ExceptUpdate,
                    &ctx.store.except_updates,
                    e.except.updates,
                );
                for (updates) |u| try self.record_except_update(index, t, u);
                return;
            }
            if (try self.read_ref(t)) |read| return self.copy_record(index, read);
            const id = (try ctx.constant(t)) orelse return error.Bail;
            const ent = ctx.env.pool.get(id);
            if (ent.tag != .record or ent.n != fields.len) return error.Bail;
            for (fields, 0..) |rf, k| {
                if (ctx.env.pool.kid(id, @intCast(k)) != rf.name) return error.Bail;
                const val = ctx.env.pool.kid(id, @intCast(ent.n + k));
                try self.assign_const(
                    rf.scalar.field(rf.offset, index),
                    try scalar_code(ctx, rf.scalar, val),
                );
            }
        }

        fn copy_record(self: *Self, index: u6, read: VarRead) Error!void {
            const v = self.layout.variables[index];
            const src = self.layout.variables[read.index];
            if (src.domain != .record or src.domain.record.len != v.domain.record.len) {
                return error.Bail;
            }
            for (src.domain.record, v.domain.record) |sf, df| {
                if (sf.name != df.name or !try scalar_compatible(self.ctx, sf.scalar, df.scalar)) {
                    return error.Bail;
                }
            }
            try self.note_read(read);
            if (read.source == .current and read.index == index) {
                return self.emit(.{ .unchanged = self.var_mask(v) });
            }
            for (src.domain.record, v.domain.record) |sf, df| {
                try self.emit(.{ .read_field = .{
                    .field = sf.scalar.field(sf.offset, read.index),
                    .source = read.source,
                } });
                try self.emit(.{ .assign_field = df.scalar.field(df.offset, index) });
            }
        }

        fn record_except_update(
            self: *Self,
            index: u6,
            t: Term,
            update: ast.ExceptUpdate,
        ) Error!void {
            if (update.path.len != 1) return error.Bail;
            const ctx = self.ctx;
            const path = ctx.store.except_paths.items[update.path.start];
            if (!path.is_field) return error.Bail;
            const v = self.layout.variables[index];
            assert(v.domain == .record);
            for (v.domain.record) |rf| {
                if (rf.name != path.field_name) continue;
                const field = rf.scalar.field(rf.offset, index);
                assert(self.at_type == null);
                self.at_type = rf.scalar;
                defer self.at_type = null;
                if (try ctx.constant(t.with(update.value))) |val| {
                    try self.emit(.{ .push = try scalar_code(ctx, rf.scalar, val) });
                } else {
                    if (field.width == 0) try self.emit(.{ .mark_assigned = index });
                    try self.emit(.{ .read_field = .{ .field = field, .source = .next } });
                    try self.emit(.save_at);
                    try self.compile_expr(t.with(update.value), rf.scalar);
                }
                return self.emit(.{ .patch_field = field });
            }
            return error.Bail;
        }

        fn assign_const(self: *Self, f: ir.Field, x: u64) Error!void {
            assert(f.width <= 64);
            assert(@as(u32, f.offset) + f.width <= self.layout.total_bits);
            try self.emit(.{ .push = x });
            try self.emit(.{ .assign_field = f });
        }

        fn sequence_assignment(self: *Self, index: u6, t: Term) Error!void {
            const v = self.layout.variables[index];
            const d = v.domain.sequence;
            assert(v.layout < self.sequences.items.len);
            const dest = self.sequences.items[v.layout];
            const ctx = self.ctx;
            if (try ctx.constant(t)) |id| {
                const e = ctx.env.pool.get(id);
                if (e.tag != .tuple or e.n > d.capacity) return error.Bail;
                try self.assign_const(dest.len, e.n);
                for (0..d.capacity) |i| {
                    const field = entry_field(dest.first, @intCast(i));
                    const x = if (i < e.n)
                        try scalar_code(ctx, d.elem, ctx.env.pool.kid(id, @intCast(i)))
                    else if (field.int_base) |base| ir.int_value(base) else 0;
                    try self.assign_const(field, x);
                }
                return;
            }
            if (try self.seq_ref(t)) |read| {
                if (read.source != .current or read.index != index) return error.Bail;
                try self.note_read(read);
                return self.emit(.{ .unchanged = self.var_mask(v) });
            }
            const call = builtin_call(ctx, t) orelse return error.Bail;
            if (call != .append and call != .tail) return error.Bail;
            const n = ctx.expr(t);
            const args = ctx.args(n.apply.args);
            if (args.len != (if (call == .append) @as(u32, 2) else 1)) return error.Bail;
            const read = (try self.seq_ref(t.with(args[0]))) orelse return error.Bail;
            try self.note_read(read);
            const src = self.layout.variables[read.index];
            if (!try scalar_compatible(ctx, src.domain.sequence.elem, d.elem)) return error.Bail;
            const write: ir.SequenceWrite = .{
                .from = .{ .layout = src.layout, .source = read.source },
                .to = v.layout,
            };
            assert(write.from.layout < self.sequences.items.len);
            if (call == .append) try self.compile_expr(t.with(args[1]), d.elem);
            if (call == .append) return self.emit(.{ .seq_append = write });
            try self.emit(.{ .seq_tail = write });
        }

        fn function_assignment(self: *Self, index: u6, t: Term) Error!void {
            const ctx = self.ctx;
            const v = self.layout.variables[index];
            assert(v.domain == .function);
            assert(v.layout < self.functions.items.len);
            const e = ctx.expr(t);
            if (e == .fcn_def) return self.function_constructor(index, t, e.fcn_def);
            if (e == .except) {
                const base = (try self.read_ref(t.with(e.except.base))) orelse return error.Bail;
                try self.copy_function(index, base);
                const updates = ast.AstStore.get_slice(
                    ast.ExceptUpdate,
                    &ctx.store.except_updates,
                    e.except.updates,
                );
                for (updates) |update| try self.except_update(index, t, update);
                return;
            }
            if (try self.read_ref(t)) |read| return self.copy_function(index, read);
            const id = (try ctx.constant(t)) orelse return error.Bail;
            if (!ctx.env.pool.is_fcn_like(id)) return error.Bail;
            if (ctx.env.pool.fcn_len(id) != v.domain.function.keys.len) return error.Bail;
            const spec = self.functions.items[v.layout];
            for (v.domain.function.keys, 0..) |key, k| {
                const val = ctx.env.pool.fcn_apply(id, key) catch |err| return eval_error(err);
                try self.assign_const(
                    entry_field(spec.first, @intCast(k)),
                    try scalar_code(ctx, v.domain.function.elem, val),
                );
            }
        }

        fn function_constructor(
            self: *Self,
            index: u6,
            t: Term,
            ctor: @FieldType(ast.Expr, "fcn_def"),
        ) Error!void {
            if (ctor.rec_name != none or ctor.bounds.len != 1) return error.Bail;
            const ctx = self.ctx;
            const b = ctx.store.bounds.items[ctor.bounds.start];
            if (b.set_node == none) return error.Bail;
            const set = (try ctx.constant(t.with(b.set_node))) orelse return error.Bail;
            const keys = try ctx.elements(set, max_items);
            const v = self.layout.variables[index];
            const f = v.domain.function;
            if (!try ctx.equal_items(keys, f.keys)) return error.Bail;
            const spec = self.functions.items[v.layout];
            assert(spec.count == keys.len);
            if (f.elem == .boolean and try self.try_pop_grid(t.with(ctor.body), b, keys, spec)) {
                return;
            }
            for (keys, 0..) |key, k| {
                const body = try ctx.bind_element(t.with(ctor.body), b, key);
                try self.compile_expr(body, f.elem);
                try self.emit(.{ .assign_field = entry_field(spec.first, @intCast(k)) });
            }
        }

        fn copy_function(self: *Self, index: u6, read: VarRead) Error!void {
            const v = self.layout.variables[index];
            const src = self.layout.variables[read.index];
            if (src.domain != .function) return error.Bail;
            if (!try self.ctx.equal_items(src.domain.function.keys, v.domain.function.keys)) {
                return error.Bail;
            }
            const elem = src.domain.function.elem;
            if (!try scalar_compatible(self.ctx, elem, v.domain.function.elem)) {
                return error.Bail;
            }
            try self.note_read(read);
            const a = self.functions.items[src.layout];
            const b = self.functions.items[v.layout];
            assert(a.count == b.count);
            assert(b.count == v.domain.function.keys.len);
            if (read.source == .current and read.index == index) {
                return self.emit(.{ .unchanged = self.var_mask(v) });
            }
            for (0..b.count) |k| {
                try self.emit(.{ .read_field = .{
                    .field = entry_field(a.first, @intCast(k)),
                    .source = read.source,
                } });
                try self.emit(.{ .assign_field = entry_field(b.first, @intCast(k)) });
            }
        }

        fn except_update(self: *Self, index: u6, t: Term, update: ast.ExceptUpdate) Error!void {
            if (update.path.len != 1) return error.Bail;
            const ctx = self.ctx;
            const path = ctx.store.except_paths.items[update.path.start];
            if (path.is_field) return error.Bail;
            const v = self.layout.variables[index];
            const spec = self.functions.items[v.layout];
            const key = t.with(path.key_node);
            const elem = v.domain.function.elem;
            assert(v.domain == .function);
            assert(self.at_type == null);
            self.at_type = elem;
            defer self.at_type = null;
            if (try ctx.constant(key)) |id| {
                const k = (try ctx.find(v.domain.function.keys, id)) orelse return;
                const field = entry_field(spec.first, k);
                // The copied base supplies @, including when a later update reuses the key.
                const start = self.ops.items.len;
                if (try ctx.constant(t.with(update.value))) |val| {
                    try self.emit(.{ .push = try scalar_code(ctx, elem, val) });
                } else {
                    if (field.width == 0) try self.emit(.{ .mark_assigned = index });
                    try self.emit(.{ .read_field = .{ .field = field, .source = .next } });
                    try self.emit(.save_at);
                    try self.compile_expr(t.with(update.value), elem);
                }
                assert(self.ops.items.len > start);
                return self.emit(.{ .patch_field = field });
            }
            const span = range_int(ctx, v.domain.function.keys) orelse return error.Bail;
            if (spec.first.width == 0) try self.emit(.{ .mark_assigned = index });
            try self.compile_expr(key, int_type);
            try self.emit(.dup);
            try self.emit(.{ .int_in_range = span });
            const skip = try self.jump(.{ .jump_if_false = 0 });
            try self.emit(.dup);
            try self.emit(.{ .fcn_index = .{ .layout = v.layout, .source = .next } });
            try self.emit(.save_at);
            try self.compile_expr(t.with(update.value), elem);
            try self.emit(.{ .except_update = v.layout });
            const end = try self.jump(.{ .jump = 0 });
            self.patch(skip);
            try self.emit(.drop);
            self.patch(end);
        }

        fn open_loop(self: *Self, values_: []const u64) Error!u4 {
            if (self.loops == 16 or self.loops != self.choices) return error.Bail;
            for (self.goals.items) |goal| {
                if (goal == .after_then or goal == .after_else or goal == .after_arm) {
                    return error.Bail;
                }
            }
            if (values_.len == 0) return error.Bail;
            assert(values_.len <= max_items);
            const start: u32 = @intCast(self.values.items.len);
            try self.values.appendSlice(self.ctx.gpa, values_);
            const slot: u4 = @intCast(self.loops);
            const pc_ = self.pc();
            try self.emit(.{ .loop_idx = .{
                .loop = .{ .mode = .emit, .slot = slot, .end = 0 },
                .values = .{ .start = start, .len = @intCast(values_.len) },
            } });
            // Place loop cleanup below all remaining goals so every choice sees the full suffix.
            try self.goals.insert(self.ctx.gpa, self.choices, .{ .end_loop = pc_ });
            self.loops += 1;
            self.choices += 1;
            assert(self.loops <= 16);
            assert(self.loops == self.choices);
            return slot;
        }

        fn open_int_loop(self: *Self, lo: i32, hi: i32) Error!u4 {
            if (self.loops >= 16) return error.Bail;
            for (self.goals.items) |goal| {
                if (goal == .after_then or goal == .after_else or goal == .after_arm) {
                    return error.Bail;
                }
            }
            const slot: u4 = @intCast(self.loops);
            try self.emit(.{ .push = ir.int_value(lo) });
            try self.emit(.{ .push = ir.int_value(hi) });
            const pc_ = self.pc();
            try self.emit(.{ .loop_int = .{ .mode = .emit, .slot = slot, .end = 0 } });
            try self.goals.insert(self.ctx.gpa, self.choices, .{ .end_loop = pc_ });
            self.loops += 1;
            self.choices += 1;
            assert(self.loops <= 16);
            assert(self.loops == self.choices);
            return slot;
        }

        fn open_choice_set(self: *Self, s: Scalar, set_id: Id, field: ir.Field) Error!void {
            assert(set_id != none);
            assert(@as(u32, field.offset) + field.width <= self.layout.total_bits);
            const p = &self.ctx.env.pool;
            const e = p.get(set_id);
            if (s == .integer and e.tag == .interval) {
                const lo = std.math.cast(i32, e.i) orelse return error.Bail;
                const hi = std.math.cast(i32, p.interval_hi(set_id)) orelse return error.Bail;
                const slot = try self.open_int_loop(lo, hi);
                try self.emit(.{ .load_local = slot });
                return self.emit(.{ .assign_field = field });
            }
            try self.open_choice(try self.choice_codes(s, set_id), field);
        }

        fn open_choice(self: *Self, values_: []const u64, field: ir.Field) Error!void {
            assert(values_.len <= max_items);
            assert(@as(u32, field.offset) + field.width <= self.layout.total_bits);
            const slot = try self.open_loop(values_);
            try self.emit(.{ .load_local = slot });
            try self.emit(.{ .assign_field = field });
        }

        fn close_choice(self: *Self, opener: u32) Error!void {
            assert(self.loops > 0);
            assert(opener < self.pc());
            try self.emit(.loop_end);
            self.patch(opener);
            self.loops -= 1;
        }

        fn choose_assignment(
            self: *Self,
            index: u6,
            lhs: Term,
            rhs: Term,
            kind: ast.OpKind,
        ) Error!void {
            assert(self.assigned & var_bit(index) == 0);
            assert(index < self.layout.variables.len);
            const ctx = self.ctx;
            const v = self.layout.variables[index];
            assert(kind == .in_set or kind == .subseteq);
            var filters: [8]Term = undefined;
            var n_filters: usize = 0;
            var cur_rhs = rhs;
            if (kind == .in_set) {
                while (n_filters < filters.len) {
                    const exp = try ctx.expand(cur_rhs);
                    const en = ctx.expr(exp);
                    if (en != .set_filter) break;
                    const sf = en.set_filter;
                    const names = ast.AstStore.get_slice(
                        ast.StrId,
                        &ctx.store.str_ids,
                        sf.bound.names,
                    );
                    if (sf.bound.is_tuple or names.len != 1 or sf.bound.set_node == none) {
                        return error.Bail;
                    }
                    const penv = try ctx.emit_cell(exp.env, names[0], .thunk, lhs.node, lhs.env);
                    filters[n_filters] = .{ .node = sf.pred, .env = penv };
                    n_filters += 1;
                    cur_rhs = exp.with(sf.bound.set_node);
                }
            }
            const bound = (try ctx.constant(cur_rhs)) orelse return error.Bail;
            const set = if (kind == .subseteq) set: {
                if (v.domain != .subset) return error.Bail;
                break :set ctx.env.pool.mk_subset(bound) catch |err| return eval_error(err);
            } else bound;
            try self.choose_open_domain(index, v, set);
            try self.mark_write(index);
            var fi = n_filters;
            while (fi > 0) {
                fi -= 1;
                try self.goal_push(.{ .term = filters[fi] });
            }
        }

        fn choose_open_domain(self: *Self, index: u6, v: Variable, set: Id) Error!void {
            assert(index < self.layout.variables.len);
            assert(set != none);
            const ctx = self.ctx;
            const e = ctx.env.pool.get(set);
            if (v.domain == .function) {
                if (e.tag != .fcn_set) return error.Bail;
                const f = v.domain.function;
                const keys = try ctx.elements(e.a, max_items);
                if (!try ctx.equal_items(f.keys, keys)) return error.Bail;
                const spec = self.functions.items[v.layout];
                for (0..spec.count) |i| {
                    try self.open_choice_set(f.elem, e.b, entry_field(spec.first, @intCast(i)));
                }
            } else if (v.domain == .record) {
                if (e.tag != .rec_set or e.n != v.domain.record.len) return error.Bail;
                for (v.domain.record, 0..) |rf, i| {
                    if (ctx.env.pool.kid(set, @intCast(i)) != rf.name) return error.Bail;
                    const dom_id = ctx.env.pool.kid(set, @intCast(e.n + i));
                    try self.open_choice_set(rf.scalar, dom_id, rf.scalar.field(rf.offset, index));
                }
            } else {
                const s = try Scalar.from(v.domain);
                try self.open_choice_set(s, set, s.field(v.offset, index));
            }
        }

        fn choice_codes(self: *Self, s: Scalar, set: Id) Error![]const u64 {
            assert(set != none);
            const ids = try self.ctx.elements(set, max_items);
            const codes = try self.ctx.gpa.alloc(u64, ids.len);
            for (codes, ids) |*code, id| code.* = try scalar_code(self.ctx, s, id);
            assert(codes.len == ids.len);
            return codes;
        }

        fn begin_tape(self: *Self) void {
            assert(self.work.items.len == 0 and self.goals.items.len == 0);
            assert(self.loops == 0 and self.at_type == null);
            self.tape = @intCast(self.ops.items.len);
            self.reads = 0;
            self.assigned = 0;
            self.writes = 0;
            self.choices = 0;
        }

        fn range(self: *const Self) ast.RangeSlice {
            assert(self.tape < self.ops.items.len);
            assert(self.pc() > 0);
            return .{ .start = self.tape, .len = self.pc() };
        }

        fn compile_init(self: *Self) Error!ast.RangeSlice {
            self.begin_tape();
            self.initial = true;
            defer self.initial = false;
            const preds = self.ctx.env.init_preds.items;
            assert(preds.len > 0);
            const roots = try self.ctx.gpa.alloc(Term, preds.len);
            for (roots, preds) |*term, p| term.* = .{ .node = p.node, .env = p.env };
            try self.action_body(roots);
            assert(self.assigned == self.layout.required());
            return self.range();
        }

        fn init_product(self: *Self, range_: ast.RangeSlice) Error!?ir.InitProduct(Word) {
            assert(!self.initial and range_.len > 0);
            const tape = self.ops.items[range_.start..][0..range_.len];
            var fixed = Ops.zero;
            var fields: std.ArrayList(ir.InitField) = .empty;
            var written = Ops.zero;
            var pc_: usize = 0;
            while (pc_ < tape.len) {
                switch (tape[pc_]) {
                    .mark_assigned => pc_ += 1,
                    .push => |code| {
                        if (tape.len - pc_ < 2 or tape[pc_ + 1] != .assign_field) return null;
                        const f = tape[pc_ + 1].assign_field;
                        if (!product_field(&written, f)) return null;
                        const raw = field_code(f, code) orelse return null;
                        fixed = Ops.set_field(fixed, f.offset, f.width, raw);
                        pc_ += 2;
                    },
                    .loop_idx => |loop| {
                        if (tape.len - pc_ < 3 or tape[pc_ + 1] != .load_local or
                            tape[pc_ + 1].load_local != loop.loop.slot or
                            tape[pc_ + 2] != .assign_field or loop.loop.mode != .emit or
                            loop.loop.end != tape.len - fields.items.len) return null;
                        const f = tape[pc_ + 2].assign_field;
                        if (!product_field(&written, f)) return null;
                        const values = self.values.items[loop.values.start..][0..loop.values.len];
                        try fields.append(self.ctx.gpa, (try self.init_field(f, values)) orelse
                            return null);
                        pc_ += 3;
                    },
                    .emit_state => {
                        const suffix = tape[pc_ + 1 ..];
                        if (suffix.len != fields.items.len) return null;
                        for (suffix) |op| if (op != .loop_end) return null;
                        assert(fields.items.len <= 16);
                        return .{ .fixed = fixed, .fields = fields.items };
                    },
                    else => return null,
                }
            }
            return null;
        }

        fn product_field(written: *Word, f: ir.Field) bool {
            assert(f.width <= 64);
            assert(@as(u32, f.offset) + f.width < Ops.bits);
            const mask = Ops.set_field(Ops.zero, f.offset, f.width, ir.mask64(f.width));
            if (!Ops.eql(Ops.bit_and(written.*, mask), Ops.zero)) return false;
            written.* = Ops.bit_or(written.*, mask);
            return true;
        }

        fn init_field(self: *Self, f: ir.Field, values: []const u64) Error!?ir.InitField {
            assert(values.len > 0 and values.len <= max_items);
            const first = field_code(f, values[0]) orelse return null;
            var consecutive = true;
            for (values, 0..) |value_, i| {
                const raw = field_code(f, value_) orelse return null;
                if (raw < first or raw - first != i) consecutive = false;
            }
            var field: ir.InitField = .{
                .offset = f.offset,
                .width = f.width,
                .first = first,
                .count = @intCast(values.len),
            };
            assert(first <= f.max_code);
            if (!consecutive) {
                const raw_values = try self.ctx.gpa.alloc(u64, values.len);
                for (raw_values, values) |*raw, code| raw.* = field_code(f, code).?;
                field.codes = raw_values;
            }
            return field;
        }

        fn add_branch(self: *Self, branch: Branch, action_id: u32) Error!u64 {
            assert(action_id < self.ctx.env.actions.items.len);
            self.begin_tape();
            for (branch.selections) |sel| {
                assert(sel.scalar == .subset);
                assert(sel.element < sel.scalar.subset.len);
                try self.compile_expr(sel.set_t, sel.scalar);
                try self.emit(.{ .push = var_bit(sel.element) });
                try self.emit(.set_inter);
                try self.emit(.{ .push = 0 });
                try self.emit(.eq);
                try self.emit(.bool_not);
                try self.emit(.guard_bail_if_false);
            }
            try self.action_body_terms(branch.terms);
            assert(self.assigned == self.layout.required());
            if (try self.fold_rule(action_id)) {
                self.ops.shrinkRetainingCapacity(self.tape);
            } else {
                try self.det.append(self.ctx.gpa, try self.det_action(action_id));
            }
            return self.writes;
        }

        fn det_action(self: *Self, action_id: u32) Error!ir.DetAction {
            const range_ = self.range();
            assert(self.assigned == self.layout.required());
            const ops = self.ops.items[self.tape..];
            assert(ops.len == range_.len);
            var action: ir.DetAction = .{ .ops = range_, .action_id = action_id };
            if (ops[0] == .bool_pop_grid and ops[0].bool_pop_grid.len == self.layout.total_bits) {
                const is_pure_grid = pure: {
                    for (ops[1..]) |op| {
                        if (op != .mark_assigned and op != .emit_state) break :pure false;
                    }
                    break :pure true;
                };
                if (is_pure_grid) {
                    action.pop_grid = ops[0].bool_pop_grid;
                    if (Word == u32 or Word == u64) {
                        action.pop_blocks = try self.pack_grid(action.pop_grid.?);
                    }
                }
                try self.record_det_guard(Ops.zero, Ops.zero, .{});
                return action;
            }
            var stack: FoldStack = .empty;
            defer stack.deinit(self.ctx.gpa);
            var pattern: Pattern = .{};
            const c_start = self.det_compact.items.len;
            for (ops, 0..) |op, i| {
                switch (op) {
                    .push,
                    .read_field,
                    .eq,
                    .set_inter,
                    .set_bit_test,
                    .bool_not,
                    .int_cmp,
                    .int_in_slice,
                    .seq_len,
                    => {
                        if (!try self.fold_value(op, &stack, null)) break;
                    },
                    .guard_bail_if_false => {
                        if (stack.items.len != 1) break;
                        const x = stack.pop().?;
                        if (!try self.hoist_det_guard(&pattern, x, c_start)) break;
                        action.entry = @intCast(i + 1);
                    },
                    else => break,
                }
            }
            const c_len = self.det_compact.items.len - c_start;
            if (action.entry != 0 and c_len == 0) {
                action.guard = @intCast(self.action_masks.items.len);
                try self.action_masks.append(self.ctx.gpa, pattern.guard_mask);
                try self.action_values.append(self.ctx.gpa, pattern.guard_val);
            }
            if (self.inv_read_bits.items.len <= 64) {
                action.inv_mask = self.inv_mask_for_write_bits(self.tape_write_bits(ops));
            }
            self.attach_det_except(&action, ops);
            try self.record_det_guard(pattern.guard_mask, pattern.guard_val, .{
                .start = @intCast(c_start),
                .len = @intCast(c_len),
            });
            return action;
        }

        fn attach_det_except(self: *const Self, action: *ir.DetAction, ops: []const Op) void {
            assert(ops.len == action.ops.len);
            assert(self.except_invs.items.len == self.except_other_reads.items.len);
            if (self.except_invs.items.len == 0 or self.inv_read_bits.items.len > 64) return;
            var target: ?u32 = null;
            for (ops) |op| {
                if (op == .except_update) {
                    if (target != null) return;
                    target = op.except_update;
                }
            }
            const layout = target orelse return;
            const fmask = self.fcn_layout_mask(layout);
            for (ops) |op| switch (op) {
                .assign_field, .patch_field => |f| {
                    const m = Ops.set_field(Ops.zero, f.offset, f.width, ir.mask64(f.width));
                    if (!Ops.eql(Ops.bit_and(m, fmask), Ops.zero)) return;
                },
                .or_bit, .clear_bit => |b| if (Ops.test_bit(fmask, b)) return,
                else => {},
            };
            var mask: u64 = 0;
            for (self.except_invs.items, self.except_other_reads.items) |ei, other| {
                if (ei.fcn_layout == layout and (other & self.writes) == 0) {
                    mask |= ei.inv_mask;
                }
            }
            if (mask != 0) {
                action.except_layout = @intCast(layout);
                action.except_inv_mask = mask;
            }
        }

        fn hoist_det_guard(
            self: *Self,
            pattern: *Pattern,
            x: FoldValue,
            c_start: usize,
        ) Error!bool {
            assert(c_start <= self.det_compact.items.len);
            assert(self.layout.total_bits < Ops.bits);
            if (fold_match(x)) |comparison| {
                if (!(comparison.negate and @popCount(comparison.mask) != 1)) {
                    const f = comparison.field;
                    const mask = comparison.mask;
                    const equal = comparison.raw;
                    const raw = if (comparison.negate) equal ^ mask else equal;
                    return self.fold_guard(pattern, f, mask, raw);
                }
            }
            if (c_start > std.math.maxInt(u16) or self.det_compact.items.len - c_start >= 255) {
                return false;
            }
            const pred = fold_condition(x) orelse return false;
            const cg = to_compact_guard(pred) orelse return false;
            try self.det_compact.append(self.ctx.gpa, cg);
            return true;
        }

        fn record_det_guard(
            self: *Self,
            mask: Word,
            val: Word,
            range_: ir.CompactRange,
        ) Allocator.Error!void {
            assert(self.det_guard_masks.items.len == self.det_guard_vals.items.len);
            assert(self.det_guard_masks.items.len == self.det_ranges.items.len);
            try self.det_guard_masks.append(self.ctx.gpa, mask);
            try self.det_guard_vals.append(self.ctx.gpa, val);
            try self.det_ranges.append(self.ctx.gpa, range_);
        }

        fn pack_grid(self: *Self, range_: ir.Range) Allocator.Error!ir.Range {
            comptime assert(Word == u32 or Word == u64);
            const cells = self.grids.items[range_.start..][0..range_.len];
            const start: u32 = @intCast(self.grid_blocks.items.len);
            const count = (range_.len + 3) / 4;
            assert(range_.len == self.layout.total_bits and range_.len > 0);
            for (0..count) |group| {
                var block: ir.PopGridBlock(Word) = .{
                    .neighbors = @splat(0),
                    .self_bits = @splat(0),
                    .output_bits = @splat(0),
                    .alive_luts = @splat(0),
                    .dead_luts = @splat(0),
                };
                for (cells[group * 4 ..][0..@min(cells.len - group * 4, 4)], 0..) |cell, lane| {
                    assert(cell.output_bit < self.layout.total_bits);
                    block.neighbors[lane] = cell.rule.nbr_mask;
                    block.self_bits[lane] = Ops.set_bit(0, cell.rule.self_bit);
                    block.output_bits[lane] = Ops.set_bit(0, cell.output_bit);
                    block.alive_luts[lane] = @truncate(cell.rule.alive_lut);
                    block.dead_luts[lane] = @truncate(cell.rule.dead_lut);
                }
                try self.grid_blocks.append(self.ctx.gpa, block);
            }
            return .{ .start = start, .len = count };
        }

        const max_branches = 4096;

        fn has_nondet(ctx: Context, root: Term) Error!bool {
            assert(root.node < ctx.store.nodes.items.len);
            assert(root.env < ctx.env.cells.items.len);
            var work: std.ArrayList(Term) = .empty;
            defer work.deinit(ctx.gpa);
            try work.append(ctx.gpa, root);
            var steps: u32 = 0;
            while (work.pop()) |term| {
                steps += 1;
                if (steps > 1024) return true;
                const t = try ctx.expand(term);
                const n = ctx.expr(t);
                switch (n) {
                    .op => |o| switch (o.kind) {
                        .or_op, .disj_list => return true,
                        .and_op, .conj_list => {
                            for (ctx.args(o.args)) |a| try work.append(ctx.gpa, t.with(a));
                        },
                        .in_set, .subseteq => {
                            const xs = ctx.args(o.args);
                            if (xs.len == 2 and try ctx.target(t.with(xs[0]), false) != null) {
                                return true;
                            }
                        },
                        else => {},
                    },
                    .quant => |q| if (!q.is_forall) return true,
                    .if_expr => |b| {
                        try work.append(ctx.gpa, t.with(b.else_br));
                        try work.append(ctx.gpa, t.with(b.then_br));
                    },
                    else => {},
                }
            }
            return false;
        }

        fn replace_branch_terms(
            gpa: Allocator,
            src: []const BranchTerm,
            idx: usize,
            rep: []const BranchTerm,
        ) Allocator.Error![]const BranchTerm {
            assert(idx < src.len);
            const out = try gpa.alloc(BranchTerm, src.len - 1 + rep.len);
            @memcpy(out[0..idx], src[0..idx]);
            @memcpy(out[idx..][0..rep.len], rep);
            @memcpy(out[idx + rep.len ..], src[idx + 1 ..]);
            assert(out.len == src.len - 1 + rep.len);
            return out;
        }

        fn append_selections(
            gpa: Allocator,
            src: []const Selection,
            extra: []const Selection,
        ) Allocator.Error![]const Selection {
            assert(src.len + extra.len <= 16);
            const out = try gpa.alloc(Selection, src.len + extra.len);
            @memcpy(out[0..src.len], src);
            @memcpy(out[src.len..], extra);
            assert(out.len == src.len + extra.len);
            return out;
        }

        fn action_branches(self: *Self, root: Term, action_id: u32) Error!u64 {
            assert(action_id < self.ctx.env.actions.items.len);
            assert(root.node != none);
            const ctx = self.ctx;
            var work: std.ArrayList(Branch) = .empty;
            defer work.deinit(ctx.gpa);
            const init_terms = try ctx.gpa.alloc(BranchTerm, 1);
            init_terms[0] = .{ .term = root };
            try work.append(ctx.gpa, .{ .terms = init_terms });
            var writes: u64 = 0;
            var visits: u32 = 0;
            var emitted: u32 = 0;
            while (work.pop()) |branch| {
                visits += 1;
                if (visits > max_work) return error.Bail;
                if (try self.split_branch(branch, &work)) continue;
                emitted += 1;
                if (emitted > max_branches) return error.Bail;
                writes |= try self.add_branch(branch, action_id);
            }
            assert(visits > 0);
            assert(writes & ~self.layout.required() == 0);
            return writes;
        }

        fn term_assigned_mask(self: *Self, root: Term) Error!u64 {
            const ctx = self.ctx;
            assert(root.node < ctx.store.nodes.items.len);
            const t = try ctx.expand(root);
            const n = ctx.expr(t);
            if (n == .op) switch (n.op.kind) {
                .eq, .in_set, .subseteq => {
                    const args = ctx.args(n.op.args);
                    if (args.len == 2) {
                        if (try ctx.target(t.with(args[0]), false)) |i| return var_bit(i);
                    }
                },
                .unchanged => {
                    const args = ctx.args(n.op.args);
                    if (args.len == 1) return self.unchanged_mask(t.with(args[0]));
                },
                else => {},
            };
            if (n == .if_expr) {
                const yes = try self.term_assigned_flat(t.with(n.if_expr.then_br));
                const no = try self.term_assigned_flat(t.with(n.if_expr.else_br));
                return yes & no;
            }
            return 0;
        }

        fn term_assigned_flat(self: *Self, root: Term) Error!u64 {
            const ctx = self.ctx;
            assert(root.node < ctx.store.nodes.items.len);
            var work: std.ArrayList(Term) = .empty;
            defer work.deinit(ctx.gpa);
            try work.append(ctx.gpa, root);
            var mask: u64 = 0;
            var steps: u32 = 0;
            while (work.pop()) |term| {
                steps += 1;
                if (steps > 256) break;
                const t = try ctx.expand(term);
                const n = ctx.expr(t);
                if (n != .op) continue;
                const args = ctx.args(n.op.args);
                switch (n.op.kind) {
                    .and_op, .conj_list => for (args) |a| try work.append(ctx.gpa, t.with(a)),
                    .eq, .in_set, .subseteq => if (args.len == 2) {
                        if (try ctx.target(t.with(args[0]), false)) |i| mask |= var_bit(i);
                    },
                    .unchanged => if (args.len == 1) {
                        mask |= try self.unchanged_mask(t.with(args[0]));
                    },
                    else => {},
                }
            }
            return mask;
        }

        fn unchanged_mask(self: *Self, term: Term) Error!u64 {
            const ctx = self.ctx;
            assert(term.node < ctx.store.nodes.items.len);
            const target = try ctx.expand(term);
            const n = ctx.expr(target);
            if (n == .op and n.op.kind == .tuple) {
                var bits: u64 = 0;
                for (ctx.args(n.op.args)) |id| {
                    const idx = ctx.variable(try ctx.expand(target.with(id))) orelse return 0;
                    bits |= var_bit(idx);
                }
                return bits;
            }
            const idx = ctx.variable(target) orelse return 0;
            assert(idx < self.layout.variables.len);
            return var_bit(idx);
        }

        fn split_branch(
            self: *Self,
            branch: Branch,
            work: *std.ArrayList(Branch),
        ) Error!bool {
            const ctx = self.ctx;
            assert(branch.terms.len > 0);
            assert(branch.selections.len <= 16);
            var assigned: u64 = 0;
            const req = self.layout.required();
            for (branch.terms, 0..) |bt, idx| {
                if (bt.negate) continue;
                const t = try ctx.expand(bt.term);
                if (assigned != req and ctx.is_recursive_call(t)) return error.Bail;
                const n = ctx.expr(t);
                if (n == .op) switch (n.op.kind) {
                    .and_op, .conj_list => {
                        const args = ctx.args(n.op.args);
                        const rep = try ctx.gpa.alloc(BranchTerm, args.len);
                        for (rep, args) |*r, a| r.* = .{ .term = t.with(a) };
                        const next = try replace_branch_terms(ctx.gpa, branch.terms, idx, rep);
                        try work.append(ctx.gpa, .{
                            .terms = next,
                            .selections = branch.selections,
                        });
                        return true;
                    },
                    .or_op, .disj_list => if (assigned != req) {
                        const args = ctx.args(n.op.args);
                        var i = args.len;
                        while (i > 0) {
                            i -= 1;
                            const rep = [_]BranchTerm{.{ .term = t.with(args[i]) }};
                            const next = try replace_branch_terms(ctx.gpa, branch.terms, idx, &rep);
                            try work.append(ctx.gpa, .{
                                .terms = next,
                                .selections = branch.selections,
                            });
                        }
                        return true;
                    },
                    else => {},
                };
                if (n == .quant and !n.quant.is_forall and assigned != req) {
                    try self.action_exists(branch, idx, t, n.quant, work);
                    return true;
                }
                if (n == .if_expr and assigned != req) {
                    if (try self.split_if_branch(branch, idx, t, n.if_expr, work)) return true;
                }
                assigned |= try self.term_assigned_mask(t);
            }
            return false;
        }

        fn split_if_branch(
            self: *Self,
            branch: Branch,
            idx: usize,
            t: Term,
            b: @FieldType(ast.Expr, "if_expr"),
            work: *std.ArrayList(Branch),
        ) Error!bool {
            const ctx = self.ctx;
            assert(b.then_br != none and b.else_br != none);
            const cond = t.with(b.cond);
            if (try ctx.constant(cond)) |id| {
                if (ctx.env.pool.tag(id) != .bool_v) return error.Bail;
                const arm = t.with(if (ctx.env.pool.bool_of(id)) b.then_br else b.else_br);
                const rep = [_]BranchTerm{.{ .term = arm }};
                const next = try replace_branch_terms(ctx.gpa, branch.terms, idx, &rep);
                try work.append(ctx.gpa, .{ .terms = next, .selections = branch.selections });
                return true;
            }
            const yes = t.with(b.then_br);
            const no = t.with(b.else_br);
            if (!try has_nondet(ctx, yes) and !try has_nondet(ctx, no)) return false;
            const no_rep = [_]BranchTerm{ .{ .term = cond, .negate = true }, .{ .term = no } };
            const yes_rep = [_]BranchTerm{ .{ .term = cond, .negate = false }, .{ .term = yes } };
            const no_terms = try replace_branch_terms(ctx.gpa, branch.terms, idx, &no_rep);
            const yes_terms = try replace_branch_terms(ctx.gpa, branch.terms, idx, &yes_rep);
            try work.append(ctx.gpa, .{ .terms = no_terms, .selections = branch.selections });
            try work.append(ctx.gpa, .{ .terms = yes_terms, .selections = branch.selections });
            return true;
        }

        fn action_exists(
            self: *Self,
            branch: Branch,
            idx: usize,
            t: Term,
            q: @FieldType(ast.Expr, "quant"),
            work: *std.ArrayList(Branch),
        ) Error!void {
            const ctx = self.ctx;
            assert(!q.is_forall);
            const terms = bound_terms(ctx, t.with(q.body), q.bounds) catch |err| switch (err) {
                error.Bail => null,
                error.OutOfMemory => return err,
            };
            if (terms) |xs| {
                var i = xs.len;
                while (i > 0) {
                    i -= 1;
                    const rep = [_]BranchTerm{.{ .term = xs[i] }};
                    const next = try replace_branch_terms(ctx.gpa, branch.terms, idx, &rep);
                    try work.append(ctx.gpa, .{ .terms = next, .selections = branch.selections });
                }
                return;
            }
            if (try self.action_exists_filter(branch, idx, t, q, work)) return;
            try self.action_exists_subset(branch, idx, t, q, work);
        }

        fn action_exists_filter(
            self: *Self,
            branch: Branch,
            idx: usize,
            t: Term,
            q: @FieldType(ast.Expr, "quant"),
            work: *std.ArrayList(Branch),
        ) Error!bool {
            const ctx = self.ctx;
            assert(!q.is_forall);
            assert(idx < branch.terms.len);
            if (q.bounds.len != 1) return false;
            const b = ctx.store.bounds.items[q.bounds.start];
            if (b.is_tuple or b.set_node == none) return false;
            const exp_set = try ctx.expand(t.with(b.set_node));
            const en = ctx.expr(exp_set);
            if (en != .set_filter) return false;
            const sf = en.set_filter;
            if (sf.bound.is_tuple or sf.bound.set_node == none) return false;
            const base_id = (try ctx.constant(exp_set.with(sf.bound.set_node))) orelse return false;
            const elems = ctx.elements(base_id, max_items) catch |err| switch (err) {
                error.Bail => return false,
                error.OutOfMemory => return err,
            };
            var i = elems.len;
            while (i > 0) {
                i -= 1;
                const pred_t = try ctx.bind_element(exp_set.with(sf.pred), sf.bound, elems[i]);
                const body_t = try ctx.bind_element(t.with(q.body), b, elems[i]);
                const rep = [_]BranchTerm{ .{ .term = pred_t }, .{ .term = body_t } };
                const next = try replace_branch_terms(ctx.gpa, branch.terms, idx, &rep);
                try work.append(ctx.gpa, .{ .terms = next, .selections = branch.selections });
            }
            return true;
        }

        fn filter_contains(ctx: Context, filter_set: ?Id, elem: Id) Error!bool {
            assert(elem != none);
            const fs = filter_set orelse return true;
            assert(fs != none);
            return ctx.env.pool.contains(fs, elem) catch |err| return eval_error(err);
        }

        fn push_subset_branch(
            ctx: Context,
            branch: Branch,
            idx: usize,
            body_node: ast.NodeId,
            env_id: u32,
            sel: []const Selection,
            work: *std.ArrayList(Branch),
        ) Error!void {
            assert(sel.len > 0 and sel.len <= 2);
            const rep = [_]BranchTerm{.{ .term = .{ .node = body_node, .env = env_id } }};
            const next = try replace_branch_terms(ctx.gpa, branch.terms, idx, &rep);
            try work.append(ctx.gpa, .{
                .terms = next,
                .selections = try append_selections(ctx.gpa, branch.selections, sel),
            });
        }

        fn action_exists_subset(
            self: *Self,
            branch: Branch,
            idx: usize,
            t: Term,
            q: @FieldType(ast.Expr, "quant"),
            work: *std.ArrayList(Branch),
        ) Error!void {
            const ctx = self.ctx;
            assert(!q.is_forall);
            if (q.bounds.len != 1) return error.Bail;
            const b = ctx.store.bounds.items[q.bounds.start];
            if (b.is_tuple or b.set_node == none) return error.Bail;
            const names = ast.AstStore.get_slice(ast.StrId, &ctx.store.str_ids, b.names);
            if (names.len == 0 or names.len > 2 or branch.selections.len + names.len > 16) {
                return error.Bail;
            }
            const set_t = t.with(b.set_node);
            const s = (try self.shape(set_t)) orelse return error.Bail;
            if (s != .subset) return error.Bail;
            const univ = s.subset;
            assert(univ.len <= 64);
            const filter_set = try self.cap_const_filter(set_t);
            if (names.len == 1) {
                var i = univ.len;
                while (i > 0) {
                    i -= 1;
                    if (!try filter_contains(ctx, filter_set, univ[i])) continue;
                    const env1 = try ctx.emit_cell(t.env, names[0], .val, univ[i], 0);
                    const sel = [_]Selection{.{
                        .set_t = set_t,
                        .scalar = s,
                        .element = @intCast(i),
                    }};
                    try push_subset_branch(ctx, branch, idx, q.body, env1, &sel, work);
                }
                return;
            }
            if (univ.len * univ.len > max_items) return error.Bail;
            var i = univ.len;
            while (i > 0) {
                i -= 1;
                if (!try filter_contains(ctx, filter_set, univ[i])) continue;
                const env1 = try ctx.emit_cell(t.env, names[0], .val, univ[i], 0);
                var j = univ.len;
                while (j > 0) {
                    j -= 1;
                    if (!try filter_contains(ctx, filter_set, univ[j])) continue;
                    const env2 = try ctx.emit_cell(env1, names[1], .val, univ[j], 0);
                    const sel = [_]Selection{
                        .{ .set_t = set_t, .scalar = s, .element = @intCast(i) },
                        .{ .set_t = set_t, .scalar = s, .element = @intCast(j) },
                    };
                    try push_subset_branch(ctx, branch, idx, q.body, env2, &sel, work);
                }
            }
        }

        fn cap_const_filter(self: *Self, set_t: Term) Error!?Id {
            const ctx = self.ctx;
            assert(set_t.node < ctx.store.nodes.items.len);
            const t = try ctx.expand(set_t);
            const n = ctx.expr(t);
            if (n != .op or n.op.kind != .cap or n.op.args.len != 2) return null;
            const args = ctx.args(n.op.args);
            if (try ctx.constant(t.with(args[1]))) |id| return id;
            if (try ctx.constant(t.with(args[0]))) |id| return id;
            return null;
        }

        const Pattern = struct { guard_mask: Word = Ops.zero, guard_val: Word = Ops.zero };
        const Condition = struct { term: Term, want: bool, next: ?*const Condition = null };
        const PatternWork = struct { pending: ?*const Condition, pattern: Pattern = .{} };
        const PatternPaths = std.ArrayList(PatternWork);

        fn optimize_predicate(self: *Self, terms: []const Term) Error!?ir.FastPred(Word) {
            assert(!self.initial);
            assert(terms.len > 0);
            const tape = self.ops.items[self.tape..];
            if (try self.fold_expression(tape, null)) |value_| {
                if (value_ == .constant and value_.constant <= 1) {
                    return .{ .constant = value_.constant == 1 };
                }
                if (fold_test(value_)) |condition| return .{ .test_ = condition };
            }
            if (try self.optimize_patterns(terms)) |fast| return fast;
            const tape_ = self.predicate_program(terms) catch |err| switch (err) {
                error.Bail => return null,
                error.OutOfMemory => return err,
            };
            return .{ .program = tape_ };
        }

        fn optimize_patterns(self: *Self, terms: []const Term) Error!?ir.FastPred(Word) {
            assert(terms.len > 0 and terms.len <= max_work);
            assert(self.pattern_masks.items.len == self.pattern_values.items.len);
            var paths: PatternPaths = .empty;
            defer paths.deinit(self.ctx.gpa);
            const start = self.pattern_masks.items.len;
            var completed = false;
            defer if (!completed) {
                self.pattern_masks.shrinkRetainingCapacity(start);
                self.pattern_values.shrinkRetainingCapacity(start);
            };
            const old_reads = self.reads;
            const old_tape = self.tape;
            defer {
                self.reads = old_reads;
                self.tape = old_tape;
            }
            try self.pattern_junction(&paths, .{}, null, terms, false, true);
            var steps: u32 = 0;
            while (paths.pop()) |path| {
                steps += 1;
                if (steps > 2048 or self.pattern_masks.items.len - start > 256) return null;
                if (path.pending) |condition| {
                    self.pattern_step(condition, path.pattern, &paths) catch |err| switch (err) {
                        error.Bail => return null,
                        error.OutOfMemory => return err,
                    };
                } else {
                    try self.append_pattern(path.pattern);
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
            while (self.pattern_masks.items.len % 4 != 0) {
                try self.append_pattern(.{ .guard_mask = Ops.empty, .guard_val = Ops.empty });
            }
            completed = true;
            const range_: ir.Range = .{
                .start = @intCast(start),
                .len = @intCast(self.pattern_masks.items.len - start),
            };
            if (try self.truth_table(range_)) |table| {
                completed = false;
                return .{ .reject_table = table };
            }
            return .{ .reject_patterns = range_ };
        }

        const PredOp = ir.PredOp(Word);
        const PredTerm = struct { term: Term, iterations: u32 };
        const PredTask = union(enum) { term: PredTerm, logic: PredOp };
        const pred_unroll_max = 16;
        const PredWork = std.ArrayList(PredTask);

        fn predicate_program(self: *Self, terms: []const Term) Error![]const PredOp {
            assert(!self.initial);
            assert(terms.len > 0);
            const gpa = self.ctx.gpa;
            const old_reads = self.reads;
            const old_tape = self.tape;
            defer {
                self.reads = old_reads;
                self.tape = old_tape;
            }
            var work: PredWork = .empty;
            defer work.deinit(gpa);
            try self.pred_junction(&work, terms, .and_, 1);
            var out: std.ArrayList(PredOp) = .empty;
            errdefer out.deinit(gpa);
            var depth: u32 = 0;
            for (0..256) |_| {
                const task = work.pop() orelse {
                    assert(depth == 1 and out.items.len > 0);
                    return out.items;
                };
                const op = switch (task) {
                    .logic => |op| op,
                    .term => |term| (try self.pred_step(term, &work)) orelse continue,
                };
                switch (op) {
                    .test_, .constant => {
                        depth += 1;
                        if (depth > 64) return error.Bail;
                    },
                    .not => assert(depth > 0),
                    .and_, .or_, .implies => {
                        assert(depth >= 2);
                        depth -= 1;
                    },
                }
                try out.append(gpa, op);
            }
            return error.Bail;
        }

        fn pred_step(self: *Self, root: PredTerm, work: *PredWork) Error!?PredOp {
            const ctx = self.ctx;
            const t = try ctx.expand(root.term);
            const n = ctx.expr(t);
            assert(root.term.node != none);
            assert(root.iterations <= pred_unroll_max and root.iterations > 0);
            assert(work.items.len <= max_work);
            if (n == .quant) {
                const terms = try bound_terms(ctx, t.with(n.quant.body), n.quant.bounds);
                const iterations = @max(terms.len, 1) * root.iterations;
                if (iterations > pred_unroll_max) return error.Bail;
                const op: PredOp = if (n.quant.is_forall) .and_ else .or_;
                try self.pred_junction(work, terms, op, @intCast(iterations));
                return null;
            }
            if (n == .op) {
                const args = ctx.args(n.op.args);
                switch (n.op.kind) {
                    .not_op => {
                        try work.append(ctx.gpa, .{ .logic = .not });
                        try work.append(ctx.gpa, .{ .term = .{
                            .term = t.with(args[0]),
                            .iterations = root.iterations,
                        } });
                        return null;
                    },
                    .and_op, .conj_list, .or_op, .disj_list, .imp => {
                        const op: PredOp = switch (n.op.kind) {
                            .or_op, .disj_list => .or_,
                            .imp => .implies,
                            else => .and_,
                        };
                        const terms = try term_list(ctx, t, args);
                        try self.pred_junction(work, terms, op, root.iterations);
                        return null;
                    },
                    else => {},
                }
            }
            const leaf = try self.pattern_leaf(t);
            if (leaf == .constant and leaf.constant <= 1) {
                return .{ .constant = leaf.constant == 1 };
            }
            return .{ .test_ = fold_test(leaf) orelse return error.Bail };
        }

        fn pred_junction(
            self: *Self,
            work: *PredWork,
            terms: []const Term,
            logic: PredOp,
            iterations: u32,
        ) Error!void {
            assert(logic == .and_ or logic == .or_ or logic == .implies);
            assert(logic != .implies or terms.len == 2);
            assert(iterations <= pred_unroll_max and iterations > 0);
            const gpa = self.ctx.gpa;
            if (terms.len == 0) {
                return work.append(gpa, .{ .logic = .{ .constant = logic == .and_ } });
            }
            if (terms.len > 64) return error.Bail;
            var i = terms.len;
            while (i > 0) {
                i -= 1;
                if (i != 0) try work.append(gpa, .{ .logic = logic });
                try work.append(gpa, .{ .term = .{ .term = terms[i], .iterations = iterations } });
            }
        }

        fn truth_table(self: *Self, range_: ir.Range) Allocator.Error!?ir.TruthTable {
            assert(range_.len % 4 == 0);
            assert(self.pattern_masks.items.len == self.pattern_values.items.len);
            const masks = self.pattern_masks.items[range_.start..][0..range_.len];
            const values = self.pattern_values.items[range_.start..][0..range_.len];
            var union_mask = Ops.zero;
            for (masks) |mask| {
                if (!Ops.eql(mask, Ops.empty)) union_mask = Ops.bit_or(union_mask, mask);
            }
            var low: u32 = 0;
            var high = self.layout.total_bits;
            while (low < high and !Ops.test_bit(union_mask, low)) low += 1;
            while (high > low and !Ops.test_bit(union_mask, high - 1)) high -= 1;
            const width = high - low;
            if (width > 14 or masks.len < 12) return null;
            const count = @as(u32, 1) << @intCast(width);
            const rejects = try self.ctx.gpa.alloc(u64, (count + 63) / 64);
            @memset(rejects, 0);
            for (masks, values) |mask, target| {
                if (Ops.eql(mask, Ops.empty)) continue;
                const fixed: u32 = @intCast(Ops.get_field(mask, low, width));
                const value_: u32 = @intCast(Ops.get_field(target, low, width));
                const free = (count - 1) & ~fixed;
                table_rejects(rejects, free, value_);
            }
            return .{ .offset = @intCast(low), .width = @intCast(width), .rejects = rejects };
        }

        fn table_rejects(table: []u64, free: u32, target: u32) void {
            assert(free & target == 0);
            assert((free | target) / 64 < table.len);
            var cursor = free;
            while (true) {
                const key = cursor | target;
                table[key / 64] |= var_bit(@truncate(key));
                if (cursor == 0) break;
                cursor = (cursor - 1) & free;
            }
        }

        fn append_pattern(self: *Self, pattern: Pattern) Allocator.Error!void {
            assert(self.pattern_masks.items.len == self.pattern_values.items.len);
            assert(Ops.eql(Ops.bit_and(pattern.guard_mask, pattern.guard_val), pattern.guard_val));
            try self.pattern_masks.append(self.ctx.gpa, pattern.guard_mask);
            try self.pattern_values.append(self.ctx.gpa, pattern.guard_val);
        }

        fn push_condition(
            self: *Self,
            term: Term,
            want: bool,
            next: ?*const Condition,
        ) Allocator.Error!*const Condition {
            assert(term.node < self.ctx.store.nodes.items.len);
            assert(term.env < self.ctx.env.cells.items.len);
            const item = try self.ctx.gpa.create(Condition);
            item.* = .{ .term = term, .want = want, .next = next };
            return item;
        }

        fn pattern_step(
            self: *Self,
            condition: *const Condition,
            pattern: Pattern,
            paths: *PatternPaths,
        ) Error!void {
            const ctx = self.ctx;
            const t = try ctx.expand(condition.term);
            const n = ctx.expr(t);
            const want = condition.want;
            const next = condition.next;
            assert(!self.initial);
            assert(paths.items.len <= max_work);
            if (n == .quant) {
                const terms = try bound_terms(ctx, t.with(n.quant.body), n.quant.bounds);
                return self.pattern_junction(paths, pattern, next, terms, want, n.quant.is_forall);
            }
            if (n == .op) {
                const args = ctx.args(n.op.args);
                switch (n.op.kind) {
                    .not_op => {
                        const pending = try self.push_condition(t.with(args[0]), !want, next);
                        return paths.append(ctx.gpa, .{ .pending = pending, .pattern = pattern });
                    },
                    .and_op, .conj_list, .or_op, .disj_list => {
                        const terms = try term_list(ctx, t, args);
                        const is_all = n.op.kind == .and_op or n.op.kind == .conj_list;
                        return self.pattern_junction(paths, pattern, next, terms, want, is_all);
                    },
                    .imp => {
                        const lhs = t.with(args[0]);
                        const rhs = t.with(args[1]);
                        const right = try self.push_condition(rhs, want, next);
                        if (want) {
                            try paths.append(ctx.gpa, .{ .pending = right, .pattern = pattern });
                        }
                        const left = try self.push_condition(lhs, !want, if (want) next else right);
                        return paths.append(ctx.gpa, .{ .pending = left, .pattern = pattern });
                    },
                    else => {},
                }
            }
            const x = try self.pattern_leaf(t);
            if (x == .constant) {
                if (x.constant > 1) return error.Bail;
                if ((x.constant == 1) == want) {
                    try paths.append(ctx.gpa, .{ .pending = next, .pattern = pattern });
                }
                return;
            }
            var comparison = fold_match(x) orelse return error.Bail;
            comparison.negate = comparison.negate != !want;
            try self.pattern_compare(paths, .{ .pending = next, .pattern = pattern }, comparison);
        }

        fn pattern_junction(
            self: *Self,
            paths: *PatternPaths,
            pattern: Pattern,
            next: ?*const Condition,
            terms: []const Term,
            want: bool,
            is_all: bool,
        ) Error!void {
            assert(terms.len <= max_work);
            assert(paths.items.len <= max_work);
            if (want == is_all) {
                var chain = next;
                var i = terms.len;
                while (i != 0) {
                    i -= 1;
                    chain = try self.push_condition(terms[i], want, chain);
                }
                return paths.append(self.ctx.gpa, .{ .pending = chain, .pattern = pattern });
            }
            for (terms) |term| {
                const condition = try self.push_condition(term, want, next);
                try paths.append(self.ctx.gpa, .{ .pending = condition, .pattern = pattern });
            }
        }

        fn pattern_leaf(self: *Self, t: Term) Error!FoldValue {
            assert(t.node < self.ctx.store.nodes.items.len);
            assert(self.work.items.len == 0);
            const start = self.ops.items.len;
            self.tape = @intCast(start);
            defer self.ops.shrinkRetainingCapacity(start);
            try self.compile_expr(t, .boolean);
            return (try self.fold_expression(self.ops.items[start..], null)) orelse error.Bail;
        }

        fn fold_expression(self: *Self, tape: []const Op, at: ?FoldValue) Error!?FoldValue {
            assert(!self.initial);
            assert(tape.len <= max_work);
            var stack: FoldStack = .empty;
            defer stack.deinit(self.ctx.gpa);
            for (tape) |op| {
                if (!try self.fold_value(op, &stack, at)) return null;
            }
            if (stack.items.len != 1) return null;
            return stack.items[0];
        }

        fn mask_test(condition: FoldTest) ir.MaskTest(Word) {
            assert(condition.raw & ~condition.mask == 0);
            assert(condition.mask <= ir.mask64(condition.field.width));
            const f = condition.field;
            return .{
                .mask = Ops.set_field(Ops.zero, f.offset, f.width, condition.mask),
                .value = Ops.set_field(Ops.zero, f.offset, f.width, condition.raw),
                .negate = condition.negate,
            };
        }

        fn pattern_compare(
            self: *Self,
            paths: *PatternPaths,
            path: PatternWork,
            comparison: FoldTest,
        ) Error!void {
            assert(comparison.raw & ~comparison.mask == 0);
            assert(comparison.mask <= ir.mask64(comparison.field.width));
            var prefix = path;
            const f = comparison.field;
            if (!comparison.negate) {
                if (self.fold_guard(&prefix.pattern, f, comparison.mask, comparison.raw)) {
                    try paths.append(self.ctx.gpa, prefix);
                }
                return;
            }
            var bits = comparison.mask;
            while (bits != 0) {
                const bit = var_bit(@intCast(@ctz(bits)));
                bits &= bits - 1;
                var alternative = prefix;
                if (self.fold_guard(&alternative.pattern, f, bit, (comparison.raw ^ bit) & bit)) {
                    try paths.append(self.ctx.gpa, alternative);
                }
                if (!self.fold_guard(&prefix.pattern, f, bit, comparison.raw & bit)) break;
            }
        }

        fn compile_predicates(
            self: *Self,
            preds: []const eval.Pred,
            inv: bool,
        ) Error![]const ast.RangeSlice {
            var out: std.ArrayList(ast.RangeSlice) = .empty;
            const ctx = self.ctx;
            assert(!self.initial);
            for (preds) |p| {
                self.cur_inv_name = p.name;
                var terms: std.ArrayList(Term) = .empty;
                defer terms.deinit(ctx.gpa);
                try ctx.flatten(.{ .node = p.node, .env = p.env }, &terms);
                for (terms.items, 0..) |term, ti| {
                    const rem = terms.items.len - ti - 1;
                    if (inv and try self.try_decompose_forall(&out, term, rem)) continue;
                    const idx = out.items.len;
                    if (!try self.compile_one_pred(&out, term, inv)) continue;
                    if (inv and idx < 64) {
                        try self.try_register_except_inv(var_bit(@intCast(idx)), term);
                    }
                }
            }
            assert(!inv or out.items.len == self.inv_reads.items.len);
            assert(!inv or out.items.len == self.inv_read_bits.items.len);
            return out.items;
        }

        fn compile_one_pred(
            self: *Self,
            out: *std.ArrayList(ast.RangeSlice),
            term: Term,
            inv: bool,
        ) Error!bool {
            assert(!self.initial);
            assert(term.node < self.ctx.store.nodes.items.len);
            self.begin_tape();
            try self.compile_expr(term, .boolean);
            if (self.pc() == 1 and self.ops.items[self.tape] == .push and
                self.ops.items[self.tape].push == 1)
            {
                self.ops.shrinkRetainingCapacity(self.tape);
                return false;
            }
            const rg = self.range();
            try out.append(self.ctx.gpa, rg);
            if (inv) {
                try self.inv_reads.append(self.ctx.gpa, self.reads);
                try self.inv_names.append(self.ctx.gpa, self.cur_inv_name);
                try self.inv_read_bits.append(
                    self.ctx.gpa,
                    self.tape_read_bits(self.ops.items[rg.start..][0..rg.len]),
                );
                const fast = (try self.optimize_predicate(&.{term})) orelse
                    try self.optimize_guarded_inv(term, rg);
                try self.inv_fast.append(self.ctx.gpa, fast);
            }
            return true;
        }

        fn optimize_guarded_inv(
            self: *Self,
            term: Term,
            tape_rg: ir.Range,
        ) Error!?ir.FastPred(Word) {
            assert(!self.initial and tape_rg.len > 0);
            const ctx = self.ctx;
            const t = try ctx.expand(term);
            const n = ctx.expr(t);
            if (n != .op or n.op.kind != .imp or n.op.args.len != 2) return null;
            const args = ctx.args(n.op.args);
            var ante_terms: std.ArrayList(Term) = .empty;
            defer ante_terms.deinit(ctx.gpa);
            try ctx.flatten(t.with(args[0]), &ante_terms);
            const old_reads = self.reads;
            const old_tape = self.tape;
            defer {
                self.reads = old_reads;
                self.tape = old_tape;
            }
            var g1: ?ir.PredicateTest(Word) = null;
            var g2: ?ir.PredicateTest(Word) = null;
            for (ante_terms.items) |at| {
                const leaf = self.pattern_leaf(at) catch |err| switch (err) {
                    error.Bail => continue,
                    error.OutOfMemory => return err,
                };
                const tst = fold_test(leaf) orelse continue;
                if (g1 == null) {
                    g1 = tst;
                } else {
                    g2 = tst;
                    break;
                }
            }
            const first = g1 orelse return null;
            return .{ .guarded_inv = .{ .guard = first, .guard2 = g2, .tape = tape_rg } };
        }

        fn try_decompose_forall(
            self: *Self,
            out: *std.ArrayList(ast.RangeSlice),
            term: Term,
            remaining: usize,
        ) Error!bool {
            assert(!self.initial);
            const ctx = self.ctx;
            const t = try ctx.expand(term);
            const n = ctx.expr(t);
            if (n != .quant or !n.quant.is_forall) return false;
            const elems = bound_terms(ctx, t.with(n.quant.body), n.quant.bounds) catch |err|
                switch (err) {
                    error.Bail => return false,
                    error.OutOfMemory => return err,
                };
            if (elems.len == 0) return true;
            if (elems.len < 2 or elems.len > 16 or out.items.len + elems.len + remaining > 64) {
                return false;
            }
            var flat: std.ArrayList(Term) = .empty;
            defer flat.deinit(ctx.gpa);
            for (elems) |elem| try ctx.flatten(elem, &flat);
            const use_flat = flat.items.len > elems.len and
                out.items.len + flat.items.len + remaining <= 64;
            const items = if (use_flat) flat.items else elems;
            const start = out.items.len;
            for (items) |elem| _ = try self.compile_one_pred(out, elem, true);
            const added = out.items.len - start;
            assert(start + added <= 64);
            if (added != 0) {
                const covered: u64 = ir.mask64(@intCast(added)) << @intCast(start);
                try self.try_register_except_inv(covered, term);
            }
            return true;
        }

        fn try_register_except_inv(self: *Self, inv_mask: u64, term: Term) Error!void {
            assert(inv_mask != 0 and !self.initial);
            const ctx = self.ctx;
            const t = try ctx.expand(term);
            const n = ctx.expr(t);
            if (n != .quant or !n.quant.is_forall or n.quant.bounds.len != 1) return;
            const b = ctx.store.bounds.items[n.quant.bounds.start];
            if (b.is_tuple or b.set_node == none or b.names.len != 1) return;
            const q_name = ctx.store.str_ids.items[b.names.start];
            if (ctx.lookup(t, q_name) != null) return;
            const scope = ctx.env.scopes.items[ctx.env.cells.items[t.env].scope];
            if (ctx.env.mod_syms.items[scope.module].get(q_name) != null) return;
            if (ctx.env.const_vals.get(q_name) != null) return;
            const dom_val = (try ctx.constant(t.with(b.set_node))) orelse return;
            const dom_elems = ctx.elements(dom_val, max_items) catch return;
            if (dom_elems.len == 0) return;
            const op_start = self.ops.items.len;
            const old_tape = self.tape;
            const old_reads = self.reads;
            const old_loops = self.loops;
            const old_choices = self.choices;
            self.begin_tape();
            self.quant_local = .{ .name = q_name, .slot = 0 };
            self.loops = 1;
            self.choices = 1;
            var keep = false;
            defer {
                self.quant_local = null;
                self.loops = old_loops;
                self.choices = old_choices;
                self.tape = old_tape;
                self.reads = old_reads;
                if (!keep) self.ops.shrinkRetainingCapacity(op_start);
            }
            self.compile_expr(t.with(n.quant.body), .boolean) catch |err| switch (err) {
                error.Bail => return,
                error.OutOfMemory => return err,
            };
            const body_rg = self.range();
            const body_ops = self.ops.items[body_rg.start..][0..body_rg.len];
            keep = try self.emit_except_invs(inv_mask, dom_elems, body_rg, body_ops, self.reads);
        }

        fn emit_except_invs(
            self: *Self,
            inv_mask: u64,
            dom_elems: []const Id,
            body_rg: ast.RangeSlice,
            body_ops: []const Op,
            body_reads: u64,
        ) Error!bool {
            assert(inv_mask != 0 and dom_elems.len > 0);
            assert(body_ops.len == body_rg.len);
            var kept = false;
            var v_idx: u6 = 0;
            while (v_idx < self.layout.variables.len) : (v_idx += 1) {
                if (body_reads & var_bit(v_idx) == 0) continue;
                const v = self.layout.variables[v_idx];
                if (v.domain != .function) continue;
                const spec = self.functions.items[v.layout];
                if (spec.keys != null) continue;
                if (!self.is_pure_single_index_body(v.layout, body_ops)) continue;
                const fkeys = v.domain.function.keys;
                const kr, const dk = (try self.except_domain_spec(fkeys, dom_elems)) orelse
                    continue;
                try self.except_invs.append(self.ctx.gpa, .{
                    .inv_mask = inv_mask,
                    .fcn_layout = v.layout,
                    .key_range = kr,
                    .domain_keys = dk,
                    .body_ops = body_rg,
                });
                try self.except_other_reads.append(self.ctx.gpa, body_reads & ~var_bit(v_idx));
                kept = true;
            }
            return kept;
        }

        fn except_domain_spec(
            self: *Self,
            fcn_keys: []const Id,
            dom_elems: []const Id,
        ) Error!?struct { ?ir.IntRange, ir.Range } {
            assert(fcn_keys.len > 0 and dom_elems.len > 0);
            const ctx = self.ctx;
            const span = range_int(ctx, fcn_keys) orelse return null;
            for (dom_elems) |id| {
                const k = narrow_int(ctx, id) catch return null;
                if (k < span.lo or k > span.hi) return null;
            }
            if (range_int(ctx, dom_elems)) |kr| return .{ kr, .{} };
            const start: u32 = @intCast(self.values.items.len);
            for (dom_elems) |id| {
                const k = narrow_int(ctx, id) catch return null;
                try self.values.append(ctx.gpa, ir.int_value(k));
            }
            return .{ null, .{ .start = start, .len = @intCast(dom_elems.len) } };
        }

        fn is_pure_single_index_body(self: *const Self, layout: u32, ops: []const Op) bool {
            assert(layout < self.functions.items.len);
            assert(ops.len <= max_work);
            const fmask = self.fcn_layout_mask(layout);
            var indexed_count: u32 = 0;
            for (ops, 0..) |op, i| switch (op) {
                .store_local => |slot| if (slot == 0) return false,
                .loop_int => |l| if (l.slot == 0) return false,
                .loop_idx => |l| if (l.loop.slot == 0) return false,
                .loop_set_bit => |l| if (l.loop.slot == 0) return false,
                .read_bit => |b| if (Ops.test_bit(fmask, b)) return false,
                .read_field => |r| if (r.source == .current) {
                    const rw = r.field.width;
                    const m = Ops.set_field(Ops.zero, r.field.offset, rw, ir.mask64(rw));
                    if (!Ops.eql(Ops.bit_and(m, fmask), Ops.zero)) return false;
                },
                .pop_count => |m| if (!Ops.eql(Ops.bit_and(m, fmask), Ops.zero)) return false,
                .pop_rule => |r| {
                    if (!Ops.eql(Ops.bit_and(r.nbr_mask, fmask), Ops.zero) or
                        Ops.test_bit(fmask, r.self_bit)) return false;
                },
                .fcn_index => |r| if (r.source == .current and r.layout == layout) {
                    if (i == 0 or ops[i - 1] != .load_local or ops[i - 1].load_local != 0) {
                        return false;
                    }
                    if (has_jump_target(ops, @intCast(i))) return false;
                    indexed_count += 1;
                },
                else => {},
            };
            return indexed_count > 0;
        }

        fn has_jump_target(ops: []const Op, pc_target: u32) bool {
            assert(pc_target < ops.len);
            assert(ops.len <= max_work);
            for (ops) |op| switch (op) {
                .jump, .jump_if_false, .jump_if_true => |t| if (t == pc_target) return true,
                .loop_int => |l| if (l.end == pc_target) return true,
                .loop_idx => |l| if (l.loop.end == pc_target) return true,
                .loop_set_bit => |l| if (l.loop.end == pc_target) return true,
                else => {},
            };
            return false;
        }

        fn compile_constraints(self: *Self) Error!?ast.RangeSlice {
            assert(!self.initial);
            assert(self.goals.items.len == 0);
            const ctx = self.ctx;
            const preds = ctx.env.constraints.items;
            if (preds.len == 0) return null;
            var exits: std.ArrayList(u32) = .empty;
            defer exits.deinit(ctx.gpa);
            self.begin_tape();
            const terms = try ctx.gpa.alloc(Term, preds.len);
            for (terms, preds) |*term, p| term.* = .{ .node = p.node, .env = p.env };
            for (terms) |term| {
                try self.compile_expr(term, .boolean);
                if (terms.len > 1) {
                    try exits.append(ctx.gpa, try self.jump(.{ .jump_if_false = 0 }));
                }
            }
            if (terms.len > 1) {
                try self.junction_step(.{ .terms = &.{}, .is_all = true, .exits = &exits });
            }
            self.constraints_fast = try self.optimize_predicate(terms);
            assert(exits.items.len == 0 or exits.items.len == preds.len);
            return self.range();
        }

        fn compile_implied_actions(self: *Self) Error![]const ast.RangeSlice {
            const preds = self.ctx.env.implied_actions.items;
            if (preds.len == 0) return &.{};
            assert(!self.initial and !self.action_pred);
            self.action_pred = true;
            defer self.action_pred = false;
            var out: std.ArrayList(ast.RangeSlice) = .empty;
            for (preds) |p| {
                self.begin_tape();
                self.assigned = self.layout.required();
                try self.compile_expr(.{ .node = p.node, .env = p.env }, .boolean);
                try out.append(self.ctx.gpa, self.range());
            }
            assert(out.items.len == preds.len);
            return out.items;
        }

        fn compile_view(self: *Self) Error!?ir.ViewSpec(Word) {
            const vp = self.ctx.env.view orelse return null;
            assert(!self.initial and !self.action_pred);
            const ctx = self.ctx;
            const t = try ctx.expand(.{ .node = vp.node, .env = vp.env });
            const n = ctx.expr(t);
            const items: []const ast.NodeId = if (n == .op and n.op.kind == .tuple)
                ctx.args(n.op.args)
            else
                &.{t.node};
            var mask = Ops.zero;
            var seen_vars: u64 = 0;
            var all_vars = items.len > 0;
            for (items) |id| {
                const elem_t = try ctx.expand(t.with(id));
                const vi = ctx.variable(elem_t) orelse {
                    all_vars = false;
                    break;
                };
                if (seen_vars & var_bit(vi) != 0) {
                    all_vars = false;
                    break;
                }
                seen_vars |= var_bit(vi);
                mask = Ops.bit_or(mask, self.var_mask(self.layout.variables[vi]));
            }
            if (all_vars) return .{ .mask = mask };
            var parts: std.ArrayList(ir.ViewPart) = .empty;
            var offset: u32 = 0;
            for (items) |id| {
                const elem_t = try ctx.expand(t.with(id));
                const s = (try self.shape(elem_t)) orelse return error.Bail;
                const fld = s.field(@intCast(offset), 0);
                if (offset + fld.width >= Ops.bits) return error.Bail;
                self.begin_tape();
                try self.compile_expr(elem_t, s);
                try parts.append(ctx.gpa, .{ .ops = self.range(), .field = fld });
                offset += fld.width;
            }
            return .{ .parts = parts.items };
        }

        const SymPair = struct { src: Id, dst: Id };
        const SymPerm = []const SymPair;
        const max_sym_perms = 256;

        fn perm_lookup(ctx: Context, perm: SymPerm, id: Id) Error!?Id {
            assert(id != none);
            for (perm) |pair| {
                if (try ctx.same(pair.src, id)) return pair.dst;
            }
            return null;
        }

        fn rebuild_permuted(
            p: *value.ValuePool,
            id: Id,
            kids: []const Id,
        ) Error!Id {
            const e = p.get(id);
            assert(kids.len == e.n);
            return switch (e.tag) {
                .tuple => p.mk_tuple(kids) catch |err| return eval_error(err),
                .set_enum => p.mk_set(kids) catch |err| return eval_error(err),
                .record => rec: {
                    var names: [max_items]ast.StrId = undefined;
                    if (e.n > max_items) return error.Bail;
                    for (0..e.n) |k| names[k] = p.kid(id, @intCast(k));
                    break :rec p.mk_record(names[0..e.n], kids) catch |err|
                        return eval_error(err);
                },
                else => unreachable,
            };
        }

        fn permute_value(ctx: Context, perm: SymPerm, root: Id) Error!Id {
            assert(root != none);
            const p = &ctx.env.pool;
            if (try perm_lookup(ctx, perm, root)) |mapped| return mapped;
            switch (p.get(root).tag) {
                .bool_v, .int_v, .str_v, .model_v, .interval => return root,
                else => {},
            }
            const Step = struct { id: Id, build: bool = false };
            var work: std.ArrayList(Step) = .empty;
            defer work.deinit(ctx.gpa);
            var vals: std.ArrayList(Id) = .empty;
            defer vals.deinit(ctx.gpa);
            try work.append(ctx.gpa, .{ .id = root });
            var steps: u32 = 0;
            while (work.pop()) |step| {
                steps += 1;
                if (steps > max_work) return error.Bail;
                const id = step.id;
                const e = p.get(id);
                if (!step.build) {
                    if (try perm_lookup(ctx, perm, id)) |mapped| {
                        try vals.append(ctx.gpa, mapped);
                        continue;
                    }
                    switch (e.tag) {
                        .bool_v, .int_v, .str_v, .model_v, .interval => {
                            try vals.append(ctx.gpa, id);
                        },
                        .tuple, .set_enum, .record => {
                            try work.append(ctx.gpa, .{ .id = id, .build = true });
                            const off: u32 = if (e.tag == .record) e.n else 0;
                            var k = e.n;
                            while (k > 0) {
                                k -= 1;
                                try work.append(ctx.gpa, .{ .id = p.kid(id, off + k) });
                            }
                        },
                        else => return error.Bail,
                    }
                    continue;
                }
                assert(vals.items.len >= e.n);
                const start = vals.items.len - e.n;
                const built = try rebuild_permuted(p, id, vals.items[start..]);
                vals.shrinkRetainingCapacity(start);
                try vals.append(ctx.gpa, built);
            }
            assert(vals.items.len == 1);
            return vals.items[0];
        }

        fn load_sym_perms(ctx: Context, sp: eval.Pred) Error![]const SymPerm {
            assert(sp.node < ctx.store.nodes.items.len);
            const set = ctx.env.eval_value(sp, null, null) catch |err| return eval_error(err);
            const gens_ids = try ctx.elements(set, max_sym_perms);
            var perms: std.ArrayList(SymPerm) = .empty;
            for (gens_ids) |fid| {
                const perm = try extract_sym_perm(ctx, fid);
                if (perm.len > 0 and !try has_sym_perm(ctx, perms.items, perm)) {
                    if (perms.items.len >= max_sym_perms) return error.Bail;
                    try perms.append(ctx.gpa, perm);
                }
            }
            const gen_count = perms.items.len;
            var i: usize = 0;
            while (i < perms.items.len) : (i += 1) {
                for (0..gen_count) |j| {
                    const comp = try compose_sym_perm(ctx, perms.items[i], perms.items[j]);
                    if (comp.len > 0 and !try has_sym_perm(ctx, perms.items, comp)) {
                        if (perms.items.len >= max_sym_perms) return error.Bail;
                        try perms.append(ctx.gpa, comp);
                    }
                }
            }
            return perms.items;
        }

        fn extract_sym_perm(ctx: Context, fid: Id) Error!SymPerm {
            assert(fid != none);
            const p = &ctx.env.pool;
            if (!p.is_fcn_like(fid)) return error.Bail;
            const n = p.fcn_len(fid);
            if (n > max_items) return error.Bail;
            var srcs: [max_items]Id = undefined;
            var seen: [max_items]bool = @splat(false);
            for (0..n) |k| {
                const src = p.fcn_dom_at(fid, @intCast(k)) catch |err| return eval_error(err);
                if (p.tag(src) != .model_v) return error.Bail;
                srcs[k] = src;
            }
            var out: std.ArrayList(SymPair) = .empty;
            for (0..n) |k| {
                const dst = p.fcn_val_at(fid, @intCast(k));
                if (p.tag(dst) != .model_v) return error.Bail;
                const idx = (try ctx.find(srcs[0..n], dst)) orelse return error.Bail;
                if (seen[idx]) return error.Bail;
                seen[idx] = true;
                if (idx != k) try out.append(ctx.gpa, .{ .src = srcs[k], .dst = dst });
            }
            assert(out.items.len <= n);
            return out.items;
        }

        fn compose_sym_perm(ctx: Context, a: SymPerm, b: SymPerm) Error!SymPerm {
            assert(a.len <= max_items and b.len <= max_items);
            var out: std.ArrayList(SymPair) = .empty;
            for (b) |bp| {
                const img = (try perm_lookup(ctx, a, bp.dst)) orelse bp.dst;
                if (!try ctx.same(bp.src, img)) {
                    try out.append(ctx.gpa, .{ .src = bp.src, .dst = img });
                }
            }
            for (a) |ap| {
                if (try perm_lookup(ctx, b, ap.src) != null) continue;
                try out.append(ctx.gpa, ap);
            }
            return out.items;
        }

        fn has_sym_perm(ctx: Context, list: []const SymPerm, cand: SymPerm) Error!bool {
            assert(cand.len <= max_items);
            for (list) |p| {
                if (p.len != cand.len) continue;
                var match = true;
                for (cand) |cp| {
                    const dst = (try perm_lookup(ctx, p, cp.src)) orelse {
                        match = false;
                        break;
                    };
                    if (!try ctx.same(dst, cp.dst)) {
                        match = false;
                        break;
                    }
                }
                if (match) return true;
            }
            return false;
        }

        fn build_elem_sym_map(
            self: *Self,
            perms: []const SymPerm,
            items: []const Id,
        ) Error!?u32 {
            assert(perms.len > 0 and items.len <= max_items);
            const start: u32 = @intCast(self.sym_maps.items.len);
            var changed = false;
            for (perms) |perm| {
                for (items, 0..) |id, i| {
                    const img = try permute_value(self.ctx, perm, id);
                    const dst = (try self.ctx.find(items, img)) orelse return error.Bail;
                    if (dst != i) changed = true;
                    try self.sym_maps.append(self.ctx.gpa, @intCast(dst));
                }
            }
            if (!changed) {
                self.sym_maps.shrinkRetainingCapacity(start);
                return null;
            }
            return start;
        }

        fn add_scalar_sym_op(
            self: *Self,
            perms: []const SymPerm,
            scalar: Scalar,
            field: ir.Field,
            invariant: *Word,
        ) Error!void {
            assert(perms.len > 0);
            const items: []const Id = switch (scalar) {
                .boolean, .integer => return,
                .enumeration => |xs| xs,
                .subset => |xs| xs,
            };
            const map_start = (try self.build_elem_sym_map(perms, items)) orelse return;
            const fmask = Ops.set_field(
                Ops.zero,
                field.offset,
                field.width,
                ir.mask64(field.width),
            );
            invariant.* = Ops.bit_and(invariant.*, Ops.bit_not(fmask));
            if (scalar == .enumeration) {
                try self.sym_ops.append(self.ctx.gpa, .{ .enum_field = .{
                    .field = field,
                    .table_start = map_start,
                    .domain_len = @intCast(items.len),
                } });
            } else {
                try self.sym_ops.append(self.ctx.gpa, .{ .subset_field = .{
                    .field = field,
                    .map_start = map_start,
                    .len = @intCast(items.len),
                } });
            }
        }

        fn add_var_sym_op(
            self: *Self,
            perms: []const SymPerm,
            v: Variable,
            slot: u6,
            invariant: *Word,
        ) Error!void {
            assert(perms.len > 0);
            switch (v.domain) {
                .boolean, .integer => {},
                .enumeration, .subset => {
                    const s = try Scalar.from(v.domain);
                    try self.add_scalar_sym_op(perms, s, s.field(v.offset, slot), invariant);
                },
                .record => |fields| {
                    for (fields) |rf| {
                        try self.add_scalar_sym_op(
                            perms,
                            rf.scalar,
                            rf.scalar.field(rf.offset, slot),
                            invariant,
                        );
                    }
                },
                .function => |f| try self.add_fcn_sym_op(perms, v, f.keys, f.elem, invariant),
                .sequence => |s| {
                    const elem_items: []const Id = switch (s.elem) {
                        .boolean, .integer => return,
                        .enumeration => |xs| xs,
                        .subset => |xs| xs,
                    };
                    const emap = (try self.build_elem_sym_map(perms, elem_items)) orelse return;
                    invariant.* = Ops.bit_and(invariant.*, Ops.bit_not(self.var_mask(v)));
                    try self.sym_ops.append(self.ctx.gpa, .{ .seq_remap = .{
                        .seq = self.sequences.items[v.layout],
                        .elem_kind = if (s.elem == .enumeration) .enum_val else .subset_val,
                        .elem_map_start = emap,
                        .elem_len = @intCast(elem_items.len),
                    } });
                },
            }
        }

        fn add_fcn_sym_op(
            self: *Self,
            perms: []const SymPerm,
            v: Variable,
            keys: []const Id,
            elem: Scalar,
            invariant: *Word,
        ) Error!void {
            assert(v.domain == .function and perms.len > 0);
            const kmap_opt = try self.build_elem_sym_map(perms, keys);
            const elem_items: []const Id = switch (elem) {
                .boolean, .integer => &.{},
                .enumeration => |xs| xs,
                .subset => |xs| xs,
            };
            const emap_opt = if (elem_items.len > 0)
                try self.build_elem_sym_map(perms, elem_items)
            else
                null;
            if (kmap_opt == null and emap_opt == null) return;
            const kmap = kmap_opt orelse id_map: {
                const start: u32 = @intCast(self.sym_maps.items.len);
                for (0..perms.len) |_| {
                    for (0..keys.len) |k| try self.sym_maps.append(self.ctx.gpa, @intCast(k));
                }
                break :id_map start;
            };
            invariant.* = Ops.bit_and(invariant.*, Ops.bit_not(self.var_mask(v)));
            const ekind: ir.SymElemKind = if (emap_opt == null)
                .identity
            else if (elem == .enumeration)
                .enum_val
            else
                .subset_val;
            try self.sym_ops.append(self.ctx.gpa, .{ .fcn_permute = .{
                .first = self.functions.items[v.layout].first,
                .count = @intCast(keys.len),
                .key_map_start = kmap,
                .elem_kind = ekind,
                .elem_map_start = emap_opt orelse 0,
                .elem_len = if (emap_opt != null) @intCast(elem_items.len) else 0,
            } });
        }

        // ------------------------------------------------ column-decomposable symmetry

        const SymNode = struct { node: ast.NodeId, env: u32 };

        /// Symmetric blocks of model values from `Permutations(S1) \cup ...`. `gens[e]` is the
        /// star transposition swapping element `e` with its block's first element.
        const ColBlocks = struct {
            elems: [ir.max_col_elems]Id = undefined,
            elem_block: [ir.max_col_elems]u8 = undefined,
            count: u8 = 0,
            block_count: u8 = 0,
            block_start: [ir.max_col_blocks]u8 = @splat(0),
            block_len: [ir.max_col_blocks]u8 = @splat(0),
            gens: [ir.max_col_elems]SymPerm = undefined,
            group_order: u64 = 1,

            fn start_of(self: *const ColBlocks, e: u16) u16 {
                assert(e < self.count);
                assert(self.elem_block[e] < self.block_count);
                return self.block_start[self.elem_block[e]];
            }

            fn is_start(self: *const ColBlocks, e: u16) bool {
                assert(e < self.count);
                assert(self.block_count > 0);
                return self.start_of(e) == e;
            }

            /// Image of element `o` under the star transposition of non-start element `e`.
            fn swap(self: *const ColBlocks, e: u16, o: u16) u16 {
                assert(e < self.count and o < self.count);
                assert(!self.is_start(e));
                const s = self.start_of(e);
                return if (o == e) s else if (o == s) e else o;
            }
        };

        const ColBuild = struct {
            blocks: ColBlocks,
            ops: std.ArrayList(ir.ColOp) = .empty,
            doms: std.ArrayList(ir.ColDomain) = .empty,
            owner: std.ArrayList(u16) = .empty,
            class: std.ArrayList(u16) = .empty,
            inv: std.ArrayList(u16) = .empty,
        };

        const ColAttempt = struct {
            no_ops: bool = false,
            group_order: u64 = 0,
        };

        fn col_push(
            stack: *[32]SymNode,
            sp: *usize,
            nodes: []const ast.NodeId,
            e: u32,
        ) Error!void {
            assert(sp.* <= stack.len);
            assert(nodes.len <= std.math.maxInt(u32));
            if (sp.* + nodes.len > stack.len) return error.Bail;
            var idx = nodes.len;
            while (idx > 0) {
                idx -= 1;
                stack[sp.*] = .{ .node = nodes[idx], .env = e };
                sp.* += 1;
            }
        }

        fn col_permutations_arg(ctx: Context, cur: SymNode) Error!?ast.NodeId {
            assert(cur.env < ctx.env.cells.items.len);
            const e = ctx.env.node(cur.node);
            if (e != .apply) return null;
            const args = ctx.env.node_ids(e.apply.args);
            assert(args.len <= std.math.maxInt(u32));
            const ap = e.apply;
            const res = ctx.env.resolve_ref(ap.op_name, ap.module_alias, cur.env, args) catch |err|
                return eval_error(err);
            if (res.kind != .builtin) return null;
            if (stdlib.table[res.builtin].info.id != .permutations) return null;
            if (args.len != 1) return error.Bail;
            return args[0];
        }

        /// Walks `SYMMETRY` without evaluating it: only `Permutations(S)`, `\cup`, labels, and
        /// definitions expanding to them are accepted.
        fn col_perm_sets(
            ctx: Context,
            root: eval.Pred,
            out: *[ir.max_col_blocks]SymNode,
        ) Error!usize {
            assert(root.node != none);
            assert(root.env < ctx.env.cells.items.len);
            var stack: [32]SymNode = undefined;
            stack[0] = .{ .node = root.node, .env = root.env };
            var sp: usize = 1;
            var count: usize = 0;
            var hops: u32 = 0;
            while (sp > 0) : (hops += 1) {
                if (hops >= 64) return error.Bail;
                sp -= 1;
                const cur = stack[sp];
                switch (ctx.env.node(cur.node)) {
                    .label => |l| try col_push(&stack, &sp, &.{l.body}, cur.env),
                    .op => |o| {
                        if (o.kind != .cup) return error.Bail;
                        try col_push(&stack, &sp, ctx.env.node_ids(o.args), cur.env);
                    },
                    .ident, .apply => {
                        if (try col_permutations_arg(ctx, cur)) |arg| {
                            if (count >= out.len) return error.Bail;
                            out[count] = .{ .node = arg, .env = cur.env };
                            count += 1;
                            continue;
                        }
                        const exp = (ctx.env.expand_goal(cur.node, cur.env) catch |err|
                            return eval_error(err)) orelse return error.Bail;
                        try col_push(&stack, &sp, &.{exp.node}, exp.env);
                    },
                    else => return error.Bail,
                }
            }
            if (count == 0) return error.Bail;
            return count;
        }

        fn col_load_blocks(ctx: Context, sp: eval.Pred) Error!ColBlocks {
            assert(sp.node != none);
            var sets: [ir.max_col_blocks]SymNode = undefined;
            const n_sets = try col_perm_sets(ctx, sp, &sets);
            assert(n_sets >= 1 and n_sets <= ir.max_col_blocks);
            var out: ColBlocks = .{};
            for (sets[0..n_sets]) |sn| {
                const pred: eval.Pred = .{ .name = sp.name, .node = sn.node, .env = sn.env };
                const sv = ctx.env.eval_value(pred, null, null) catch |err| return eval_error(err);
                const items = try ctx.elements(sv, ir.max_col_elems);
                if (items.len <= 1) continue;
                if (out.count + items.len > ir.max_col_elems) return error.Bail;
                const b = out.block_count;
                out.block_start[b] = out.count;
                out.block_len[b] = @intCast(items.len);
                for (items, 1..) |id, k| {
                    if (ctx.env.pool.tag(id) != .model_v) return error.Bail;
                    if (try ctx.find(out.elems[0..out.count], id) != null) return error.Bail;
                    out.elems[out.count] = id;
                    out.elem_block[out.count] = b;
                    out.count += 1;
                    out.group_order = out.group_order *| k;
                }
                out.block_count += 1;
            }
            if (out.block_count == 0) return error.Bail;
            try col_star_gens(ctx, &out);
            return out;
        }

        fn col_star_gens(ctx: Context, blocks: *ColBlocks) Error!void {
            assert(blocks.block_count >= 1);
            assert(blocks.count <= ir.max_col_elems);
            for (0..blocks.count) |e| {
                if (blocks.is_start(@intCast(e))) continue;
                const s = blocks.start_of(@intCast(e));
                const pairs = try ctx.gpa.alloc(SymPair, 2);
                pairs[0] = .{ .src = blocks.elems[s], .dst = blocks.elems[e] };
                pairs[1] = .{ .src = blocks.elems[e], .dst = blocks.elems[s] };
                blocks.gens[e] = pairs;
            }
        }

        /// `img[e * n + i]` = index of the image of `items[i]` under generator `e`.
        fn col_images(self: *Self, blocks: *const ColBlocks, items: []const Id) Error![]u16 {
            assert(items.len > 0 and items.len <= max_items);
            assert(blocks.count >= 2);
            const n = items.len;
            const img = try self.ctx.gpa.alloc(u16, @as(usize, blocks.count) * n);
            for (0..blocks.count) |e| {
                for (0..n) |i| {
                    if (blocks.is_start(@intCast(e))) {
                        img[e * n + i] = @intCast(i);
                        continue;
                    }
                    const v = try permute_value(self.ctx, blocks.gens[e], items[i]);
                    const dst = (try self.ctx.find(items, v)) orelse return error.Bail;
                    img[e * n + i] = @intCast(dst);
                }
            }
            return img;
        }

        /// Assigns each item the unique element it moves with (or `col_none` when fixed).
        fn col_owners(blocks: *const ColBlocks, img: []const u16, owner: []u16) Error!void {
            const n = owner.len;
            assert(img.len == @as(usize, blocks.count) * n);
            for (0..n) |i| {
                var moved: u16 = 0;
                var moved_block: ?u8 = null;
                var last: u16 = 0;
                for (0..blocks.count) |e| {
                    if (img[e * n + i] == i) continue;
                    const b = blocks.elem_block[e];
                    if (moved_block != null and moved_block.? != b) return error.Bail;
                    moved_block = b;
                    moved += 1;
                    last = @intCast(e);
                }
                const b = moved_block orelse {
                    owner[i] = ir.col_none;
                    continue;
                };
                const start = blocks.block_start[b];
                const len = blocks.block_len[b];
                assert(moved >= 1 and moved < len);
                if (len == 2) {
                    owner[i] = if (i < img[@as(usize, start + 1) * n + i]) start else start + 1;
                } else if (moved == len - 1) {
                    owner[i] = start;
                } else if (moved == 1) {
                    owner[i] = last;
                } else return error.Bail;
            }
        }

        fn col_classes(
            blocks: *const ColBlocks,
            img: []const u16,
            owner: []const u16,
            class: []u16,
        ) Error!u16 {
            const n = owner.len;
            assert(class.len == n);
            assert(img.len == @as(usize, blocks.count) * n);
            var classes: u16 = 0;
            for (owner, class) |o, *c| {
                if (o == ir.col_none or !blocks.is_start(o)) continue;
                c.* = classes;
                classes += 1;
            }
            for (owner, class, 0..) |o, *c, i| {
                if (o == ir.col_none or blocks.is_start(o)) continue;
                const partner = img[@as(usize, o) * n + i];
                if (owner[partner] != blocks.start_of(o)) return error.Bail;
                c.* = class[partner];
            }
            return classes;
        }

        /// Builds the (element, class) -> item table and checks it is total and injective.
        fn col_inverse(
            self: *Self,
            blocks: *const ColBlocks,
            owner: []const u16,
            class: []const u16,
            classes: u16,
        ) Error![]u16 {
            assert(owner.len == class.len);
            assert(classes >= 1);
            const inv = try self.ctx.gpa.alloc(u16, @as(usize, blocks.count) * classes);
            @memset(inv, ir.col_none);
            for (owner, class, 0..) |o, c, i| {
                if (o == ir.col_none) continue;
                const slot = @as(usize, o) * classes + c;
                if (inv[slot] != ir.col_none) return error.Bail;
                inv[slot] = @intCast(i);
            }
            for (owner, class) |o, c| {
                if (o == ir.col_none or !blocks.is_start(o)) continue;
                const b = blocks.elem_block[o];
                const s = blocks.block_start[b];
                for (s..s + blocks.block_len[b]) |e| {
                    if (inv[e * classes + c] == ir.col_none) return error.Bail;
                }
            }
            return inv;
        }

        /// The relabeling action agrees with the true action on every generator, so (both being
        /// group actions) it agrees on the whole generated group.
        fn col_verify(
            blocks: *const ColBlocks,
            img: []const u16,
            owner: []const u16,
            class: []const u16,
            inv: []const u16,
            classes: u16,
        ) Error!void {
            const n = owner.len;
            assert(img.len == @as(usize, blocks.count) * n);
            assert(classes == 0 or inv.len == @as(usize, blocks.count) * classes);
            for (0..blocks.count) |e| {
                if (blocks.is_start(@intCast(e))) continue;
                for (0..n) |i| {
                    const want: u16 = if (owner[i] == ir.col_none) @intCast(i) else want: {
                        const o = blocks.swap(@intCast(e), owner[i]);
                        break :want inv[@as(usize, o) * classes + class[i]];
                    };
                    if (want != img[e * n + i]) return error.Bail;
                }
            }
        }

        /// Registers `items` as a column domain, `null` when the group fixes every item, or
        /// `error.Bail` when some item relates two symmetric elements.
        fn col_domain(self: *Self, cb: *ColBuild, items: []const Id) Error!?u16 {
            assert(items.len <= max_items);
            assert(cb.blocks.count >= 2);
            if (items.len == 0) return null;
            const n = items.len;
            const img = try self.col_images(&cb.blocks, items);
            const owner = try self.ctx.gpa.alloc(u16, n);
            const class = try self.ctx.gpa.alloc(u16, n);
            @memset(class, 0);
            try col_owners(&cb.blocks, img, owner);
            const classes = try col_classes(&cb.blocks, img, owner, class);
            if (classes == 0) {
                for (owner) |o| assert(o == ir.col_none);
                return null;
            }
            const inv = try self.col_inverse(&cb.blocks, owner, class, classes);
            try col_verify(&cb.blocks, img, owner, class, inv, classes);
            if (cb.doms.items.len >= std.math.maxInt(u16)) return error.Bail;
            const gpa = self.ctx.gpa;
            try cb.doms.append(gpa, .{
                .start = @intCast(cb.owner.items.len),
                .len = @intCast(n),
                .classes = classes,
                .inv_start = @intCast(cb.inv.items.len),
            });
            try cb.owner.appendSlice(gpa, owner);
            try cb.class.appendSlice(gpa, class);
            try cb.inv.appendSlice(gpa, inv);
            return @intCast(cb.doms.items.len - 1);
        }

        fn col_add_scalar(
            self: *Self,
            cb: *ColBuild,
            scalar: Scalar,
            field: ir.Field,
            invariant: *Word,
        ) Error!void {
            assert(cb.blocks.count >= 2);
            assert(field.width <= 64);
            const items: []const Id = switch (scalar) {
                .boolean, .integer => return,
                .enumeration => |xs| xs,
                .subset => |xs| xs,
            };
            const dom = (try self.col_domain(cb, items)) orelse return;
            const fbits = ir.mask64(field.width);
            const fmask = Ops.set_field(Ops.zero, field.offset, field.width, fbits);
            invariant.* = Ops.bit_and(invariant.*, Ops.bit_not(fmask));
            try cb.ops.append(self.ctx.gpa, if (scalar == .enumeration)
                .{ .scalar_enum = .{ .field = field, .dom = dom } }
            else
                .{ .scalar_subset = .{ .field = field, .dom = dom } });
        }

        fn col_add_fcn(
            self: *Self,
            cb: *ColBuild,
            v: Variable,
            keys: []const Id,
            elem: Scalar,
            invariant: *Word,
        ) Error!void {
            assert(v.domain == .function);
            assert(cb.blocks.count >= 2);
            const kdom = try self.col_domain(cb, keys);
            const elem_items: []const Id = switch (elem) {
                .boolean, .integer => &.{},
                .enumeration => |xs| xs,
                .subset => |xs| xs,
            };
            const edom = try self.col_domain(cb, elem_items);
            if (kdom == null and edom == null) return;
            // A function between two symmetric sets relates two elements: not a column.
            if (kdom != null and edom != null) return error.Bail;
            const fl = self.functions.items[v.layout];
            if (fl.stride != 0 and fl.stride != fl.first.width) return error.Bail;
            if (fl.count != keys.len or keys.len > std.math.maxInt(u16)) return error.Bail;
            invariant.* = Ops.bit_and(invariant.*, Ops.bit_not(self.var_mask(v)));
            const count: u16 = @intCast(keys.len);
            try cb.ops.append(self.ctx.gpa, if (kdom) |d|
                .{ .fcn_keys = .{ .first = fl.first, .count = count, .dom = d } }
            else if (elem == .enumeration)
                .{ .fcn_enum = .{ .first = fl.first, .count = count, .dom = edom.? } }
            else
                .{ .fcn_subset = .{ .first = fl.first, .count = count, .dom = edom.? } });
        }

        fn col_add_var(
            self: *Self,
            cb: *ColBuild,
            v: Variable,
            slot: u6,
            invariant: *Word,
        ) Error!void {
            assert(cb.blocks.count >= 2);
            assert(v.offset < 512);
            switch (v.domain) {
                .boolean, .integer => {},
                .enumeration, .subset => {
                    const s = try Scalar.from(v.domain);
                    try self.col_add_scalar(cb, s, s.field(v.offset, slot), invariant);
                },
                .record => |fields| for (fields) |rf| {
                    const fld = rf.scalar.field(rf.offset, slot);
                    try self.col_add_scalar(cb, rf.scalar, fld, invariant);
                },
                .function => |f| try self.col_add_fcn(cb, v, f.keys, f.elem, invariant),
                .sequence => |s| {
                    const elem_items: []const Id = switch (s.elem) {
                        .boolean, .integer => return,
                        .enumeration => |xs| xs,
                        .subset => |xs| xs,
                    };
                    // Sequence slots are ordered positions: leave them to the enumerated path.
                    if (try self.col_domain(cb, elem_items) != null) return error.Bail;
                },
            }
        }

        /// `null` (with `col` filled in) when the model is not column-decomposable or has no
        /// symmetric data; `error.OutOfMemory` only on allocation failure.
        fn compile_column_symmetry(
            self: *Self,
            sp: eval.Pred,
            view: ?ir.ViewSpec(Word),
            col: *ColAttempt,
        ) error{OutOfMemory}!?ir.SymmetrySpec(Word) {
            assert(self.column_symmetry);
            assert(!self.initial and !self.action_pred);
            return self.compile_column_symmetry_inner(sp, view, col) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return null,
            };
        }

        fn compile_column_symmetry_inner(
            self: *Self,
            sp: eval.Pred,
            view: ?ir.ViewSpec(Word),
            col: *ColAttempt,
        ) Error!?ir.SymmetrySpec(Word) {
            assert(col.group_order == 0);
            assert(self.layout.total_bits < Ops.bits);
            var cb: ColBuild = .{ .blocks = try col_load_blocks(self.ctx, sp) };
            col.group_order = cb.blocks.group_order;
            if (cb.blocks.count < 2) return error.Bail;
            var invariant = Ops.low_mask(self.layout.total_bits);
            for (self.layout.variables, 0..) |v, i| {
                try self.col_add_var(&cb, v, @intCast(i), &invariant);
            }
            if (cb.ops.items.len == 0) {
                col.no_ops = true;
                return null;
            }
            if (view) |vw| switch (vw) {
                .mask => |m| if (!Ops.eql(Ops.bit_and(m, invariant), m)) return error.Bail,
                .parts => return error.Bail,
            };
            return .{
                .invariant_mask = invariant,
                .perm_count = 0,
                .columns = .{
                    .elem_count = cb.blocks.count,
                    .block_count = cb.blocks.block_count,
                    .block_start = cb.blocks.block_start,
                    .block_len = cb.blocks.block_len,
                    .ops = cb.ops.items,
                    .doms = cb.doms.items,
                    .owner = cb.owner.items,
                    .class = cb.class.items,
                    .inv = cb.inv.items,
                },
            };
        }

        fn compile_symmetry(
            self: *Self,
            view: ?ir.ViewSpec(Word),
        ) Error!?ir.SymmetrySpec(Word) {
            const sp = self.ctx.env.symmetry orelse return null;
            assert(!self.initial and !self.action_pred);
            if (self.column_symmetry) {
                var col: ColAttempt = .{};
                if (try self.compile_column_symmetry(sp, view, &col)) |spec| return spec;
                if (col.no_ops) return null;
                // Enumerating a group this large cannot fit `max_sym_perms`; decline before
                // materializing it (the general tier's canonicalizer takes over).
                if (col.group_order > max_sym_perms) return error.Bail;
            }
            const perms = try load_sym_perms(self.ctx, sp);
            if (perms.len == 0) return null;
            var invariant = Ops.low_mask(self.layout.total_bits);
            for (self.layout.variables, 0..) |v, i| {
                try self.add_var_sym_op(perms, v, @intCast(i), &invariant);
            }
            if (self.sym_ops.items.len == 0) return null;
            if (view) |vw| switch (vw) {
                .mask => |m| if (!Ops.eql(Ops.bit_and(m, invariant), m)) return error.Bail,
                .parts => return error.Bail,
            };
            return .{
                .invariant_mask = invariant,
                .perm_count = @intCast(perms.len),
                .ops = self.sym_ops.items,
                .maps = self.sym_maps.items,
            };
        }

        fn compile(self: *Self) Error!ir.CompiledModel(Word) {
            const ctx = self.ctx;
            try self.setup();
            const init = try self.compile_init();
            const product = try self.init_product(init);
            if (product != null) self.ops.shrinkRetainingCapacity(init.start);
            const constraints = try self.compile_constraints();
            const invariants_ = try self.compile_predicates(ctx.env.invariants.items, true);
            const implied = try self.compile_predicates(ctx.env.implied_inits.items, false);
            const implied_acts = try self.compile_implied_actions();
            const view = try self.compile_view();
            const symmetry = try self.compile_symmetry(view);
            for (ctx.env.actions.items, 0..) |a, i| {
                const root: Term = .{ .node = a.node, .env = a.env };
                const writes_ = try self.action_branches(root, @intCast(i));
                const start: u32 = @intCast(self.inv_indices.items.len);
                for (self.inv_reads.items, 0..) |reads_, j| {
                    if (reads_ & writes_ != 0) try self.inv_indices.append(ctx.gpa, @intCast(j));
                }
                try self.action_invs.append(ctx.gpa, .{
                    .start = start,
                    .len = @as(u32, @intCast(self.inv_indices.items.len)) - start,
                });
            }
            assert(self.action_invs.items.len == ctx.env.actions.items.len);
            assert(self.inv_reads.items.len == invariants_.len);
            const bit_rules = try self.pack_rules();
            const delta_guards = try self.pack_delta_guards();
            const det_guards = try self.pack_det_guards();
            return .{
                .total_bits = self.layout.total_bits,
                .init_ops = if (product == null) init else null,
                .init_product = product,
                .ops = self.ops.items,
                .bit_rules = bit_rules,
                .delta_guards = delta_guards,
                .delta_rules = self.delta_rules.items,
                .rule_updates = self.rule_updates.items,
                .rule_guards = self.rule_guards.items,
                .det_guards = det_guards,
                .det_actions = self.det.items,
                .action_masks = self.action_masks.items,
                .action_values = self.action_values.items,
                .constraints = constraints,
                .invariants = invariants_,
                .invariants_fast = self.inv_fast.items,
                .except_invs = self.except_invs.items,
                .constraints_fast = self.constraints_fast,
                .pattern_masks = self.pattern_masks.items,
                .pattern_values = self.pattern_values.items,
                .implied_inits = implied,
                .implied_actions = implied_acts,
                .view = view,
                .symmetry = symmetry,
                .action_inv_indices = self.action_invs.items,
                .inv_indices = self.inv_indices.items,
                .values = self.values.items,
                .pop_grid_cells = self.grids.items,
                .pop_grid_blocks = self.grid_blocks.items,
                .sequences = self.sequences.items,
                .functions = self.functions.items,
                .trusted_domains = true,
                .state_fields = self.fields.items,
                .state_sequences = self.state_sequences.items,
                .required_assignments = self.layout.required(),
            };
        }

        fn try_cached_pop_call(self: *Self, term: Term, want: Scalar) Error!bool {
            if (want != .integer or self.initial) return false;
            const ctx = self.ctx;
            const n = ctx.expr(term);
            if (n != .apply or n.apply.module_alias != none or n.apply.args.len != 1) return false;
            if (ctx.lookup(term, n.apply.op_name) != null) return false;
            const scope = ctx.env.cells.items[term.env].scope;
            const arg_id = (try ctx.constant(term.with(ctx.args(n.apply.args)[0]))) orelse
                return false;
            const key: PopCallKey = .{ .op_name = n.apply.op_name, .scope = scope, .arg = arg_id };
            assert(key.op_name != none);
            if (self.pop_calls.get(key)) |hit| {
                self.reads |= hit.reads;
                try self.emit(.{ .pop_count = hit.mask });
                return true;
            }
            const expanded = try ctx.expand(term);
            const exp_n = ctx.expr(expanded);
            if (exp_n != .apply or !self.sum_definition(expanded)) return false;
            const reads_before = self.reads;
            const op_before = self.ops.items.len;
            try self.expr_sum(expanded, want);
            assert(self.ops.items.len == op_before + 1);
            if (self.ops.items[op_before] == .pop_count) {
                try self.pop_calls.put(ctx.gpa, key, .{
                    .mask = self.ops.items[op_before].pop_count,
                    .reads = self.reads & ~reads_before,
                });
            }
            return true;
        }

        fn expr_sum(self: *Self, t: Term, want: Scalar) Error!void {
            const ctx = self.ctx;
            assert(t.node < ctx.store.nodes.items.len);
            assert(ctx.expr(t) == .apply);
            const call = ctx.expr(t).apply;
            if (call.module_alias != none) return error.Bail;
            if (want != .integer or call.args.len != 2 or self.initial) return error.Bail;
            if (!self.sum_definition(t)) return error.Bail;
            const args = ctx.args(call.args);
            const fn_term = try ctx.expand(t.with(args[0]));
            const fn_expr = ctx.expr(fn_term);
            if (fn_expr != .fcn_def or fn_expr.fcn_def.bounds.len != 1) return error.Bail;
            const f = fn_expr.fcn_def;
            const bound = ctx.store.bounds.items[f.bounds.start];
            if (bound.set_node == none) return error.Bail;
            const keys = (try ctx.constant(t.with(args[1]))) orelse return error.Bail;
            const domain_term = fn_term.with(bound.set_node);
            const dom_key = (@as(u64, domain_term.node) << 32) | domain_term.env;
            const domain = self.sum_domains.get(dom_key) orelse dom: {
                const v = (try ctx.constant(domain_term)) orelse return error.Bail;
                try self.sum_domains.put(ctx.gpa, dom_key, v);
                break :dom v;
            };
            var mask = Ops.zero;
            for (try ctx.elements(keys, 63)) |key| {
                if (!(ctx.env.pool.contains(domain, key) catch |err| return eval_error(err))) {
                    return error.Bail;
                }
                const bit = (try self.cached_sum_indicator(fn_term, f.body, bound, key)) orelse
                    continue;
                if (Ops.test_bit(mask, bit)) return error.Bail;
                mask = Ops.set_bit(mask, bit);
            }
            assert(Ops.popcount(mask, mask) < 64);
            try self.emit(.{ .pop_count = mask });
        }

        fn cached_sum_indicator(
            self: *Self,
            fn_term: Term,
            body_node: ast.NodeId,
            bound: ast.Bound,
            key: Id,
        ) Error!?u16 {
            assert(body_node != none);
            assert(fn_term.node != none);
            const bkey: SumBitKey = .{ .fn_node = fn_term.node, .fn_env = fn_term.env, .key = key };
            if (self.sum_bits.get(bkey)) |cached| {
                if (cached.var_idx) |vi| self.reads |= var_bit(vi);
                return cached.bit;
            }
            const reads_before = self.reads;
            const body = try self.ctx.bind_element(fn_term.with(body_node), bound, key);
            const bit = try self.sum_indicator(body);
            const added = self.reads & ~reads_before;
            const var_idx: ?u6 = if (added != 0 and @popCount(added) == 1)
                @intCast(@ctz(added))
            else
                null;
            if (added == 0 or var_idx != null) {
                try self.sum_bits.put(self.ctx.gpa, bkey, .{ .bit = bit, .var_idx = var_idx });
            }
            return bit;
        }

        fn sum_definition(self: *Self, t: Term) bool {
            const ctx = self.ctx;
            const call = ctx.expr(t).apply;
            if (call.module_alias != none or call.args.len != 2) return false;
            if (ctx.lookup(t, call.op_name) != null) return false;
            const scope = ctx.env.scopes.items[ctx.env.cells.items[t.env].scope];
            const sym = ctx.env.mod_syms.items[scope.module].get(call.op_name) orelse return false;
            if (sym.kind != .def or sym.scope != none) return false;
            assert(sym.id < ctx.store.defs.items.len);
            const def = ctx.store.defs.items[sym.id];
            assert(def.name == call.op_name);
            return self.is_recursive_sum(def);
        }

        fn is_recursive_sum(self: *Self, def: ast.DefNode) bool {
            const ctx = self.ctx;
            if (!def.is_recursive or def.params.len != 2 or def.body == none) return false;
            const ps = ast.AstStore.get_slice(ast.Param, &ctx.store.params, def.params);
            if (ps[0].arity != 0 or ps[1].arity != 0 or ps[0].name == ps[1].name) return false;
            if (ps[0].name == def.name or ps[1].name == def.name) return false;
            const body = ctx.store.node(def.body);
            if (body != .if_expr or !literal_int(ctx.store, body.if_expr.then_br, 0)) return false;
            const cond = match_op(ctx, body.if_expr.cond, .eq, 2) orelse return false;
            if (!plain_ident(ctx.store, cond[0], ps[1].name) or
                match_op(ctx, cond[1], .set_enum, 0) == null) return false;
            const let_ = ctx.store.node(body.if_expr.else_br);
            if (let_ != .let_in or let_.let_in.defs.len != 1 or let_.let_in.insts.len != 0) {
                return false;
            }
            const l = let_.let_in;
            const local = ctx.store.defs.items[ctx.store.def_ids.items[l.defs.start]];
            if (local.params.len != 0 or local.is_recursive or local.inst_id != none or
                local.body == none) return false;
            const name = local.name;
            if (name == def.name or name == ps[0].name or name == ps[1].name) return false;
            if (!self.sum_choose(local.body, ps[1].name)) return false;
            const plus = match_op(ctx, l.body, .add, 2) orelse return false;
            const lookup = ctx.store.node(plus[0]);
            if (lookup != .fcn_apply or lookup.fcn_apply.args.len != 1 or
                !plain_ident(ctx.store, lookup.fcn_apply.fcn, ps[0].name)) return false;
            if (!plain_ident(ctx.store, ctx.args(lookup.fcn_apply.args)[0], name)) return false;
            const step = ctx.store.node(plus[1]);
            if (step != .apply or step.apply.op_name != def.name or
                step.apply.module_alias != none or step.apply.args.len != 2) return false;
            const actuals = ctx.args(step.apply.args);
            if (!plain_ident(ctx.store, actuals[0], ps[0].name)) return false;
            const diff = match_op(ctx, actuals[1], .set_diff, 2) orelse return false;
            const one = match_op(ctx, diff[1], .set_enum, 1) orelse return false;
            assert(actuals.len == 2);
            assert(one.len == 1);
            return plain_ident(ctx.store, diff[0], ps[1].name) and
                plain_ident(ctx.store, one[0], name);
        }

        fn sum_choose(self: *Self, node: ast.NodeId, set_name: ast.StrId) bool {
            assert(set_name < self.ctx.env.strings.count());
            const ctx = self.ctx;
            const term = ctx.store.node(node);
            if (term != .choose) return false;
            const c = term.choose;
            if (c.bound.set_node == none or c.bound.is_tuple or c.bound.names.len != 1) {
                return false;
            }
            const predicate = ctx.store.node(c.body);
            assert(c.body != none);
            assert(c.bound.set_node < ctx.store.nodes.items.len);
            return predicate == .bool_lit and predicate.bool_lit and
                plain_ident(ctx.store, c.bound.set_node, set_name);
        }

        fn sum_indicator(self: *Self, first: Term) Error!?u16 {
            const ctx = self.ctx;
            const t = try ctx.expand(first);
            if (try ctx.constant(t)) |id| {
                if (try narrow_int(ctx, id) == 0) return null;
                return error.Bail;
            }
            const n = ctx.expr(t);
            const cond, const positive = switch (n) {
                .if_expr => |b| pair: {
                    if (literal_int(ctx.store, b.then_br, 1) and
                        literal_int(ctx.store, b.else_br, 0))
                        break :pair .{ b.cond, true };
                    if (literal_int(ctx.store, b.then_br, 0) and
                        literal_int(ctx.store, b.else_br, 1))
                        break :pair .{ b.cond, false };
                    return error.Bail;
                },
                .case_expr => |c| pair: {
                    if (c.arms.len != 1 or c.other == none) return error.Bail;
                    const arm = ctx.store.case_arms.items[c.arms.start];
                    if (literal_int(ctx.store, arm.body, 0) and literal_int(ctx.store, c.other, 1))
                        break :pair .{ arm.guard, false };
                    if (literal_int(ctx.store, arm.body, 1) and literal_int(ctx.store, c.other, 0))
                        break :pair .{ arm.guard, true };
                    return error.Bail;
                },
                else => return error.Bail,
            };
            assert(cond != none);
            return self.indicator_bit(t.with(cond), positive);
        }

        const Indicator = struct { term: Term, positive: bool };

        fn indicator_bit(self: *Self, term: Term, positive: bool) Error!?u16 {
            assert(term.node != none);
            assert(!self.initial);
            const ctx = self.ctx;
            var work: std.ArrayList(Indicator) = .empty;
            defer work.deinit(ctx.gpa);
            try work.append(ctx.gpa, .{ .term = term, .positive = positive });
            var bit: ?u16 = null;
            var visits: u32 = 0;
            while (work.pop()) |item| {
                visits += 1;
                if (visits > max_work) return error.Bail;
                const t = try ctx.expand(item.term);
                if (try ctx.constant(t)) |id| {
                    if (ctx.env.pool.tag(id) != .bool_v) return error.Bail;
                    if (ctx.env.pool.bool_of(id) != item.positive) return error.Bail;
                    continue;
                }
                const n = ctx.expr(t);
                if (n == .op) {
                    const op = n.op;
                    const xs = ctx.args(op.args);
                    if (op.kind == .not_op and xs.len == 1) {
                        try work.append(ctx.gpa, .{
                            .term = t.with(xs[0]),
                            .positive = !item.positive,
                        });
                        continue;
                    }
                    const all = op.kind == .and_op or op.kind == .conj_list;
                    const any = op.kind == .or_op or op.kind == .disj_list;
                    if ((item.positive and all) or (!item.positive and any)) {
                        for (xs) |id| try work.append(ctx.gpa, .{
                            .term = t.with(id),
                            .positive = item.positive,
                        });
                        continue;
                    }
                }
                if (!item.positive or bit != null or n != .fcn_apply) return error.Bail;
                bit = try self.boolean_index(t, n.fcn_apply);
            }
            assert(visits > 0);
            return bit orelse error.Bail;
        }

        fn boolean_index(self: *Self, t: Term, app: @FieldType(ast.Expr, "fcn_apply")) Error!u16 {
            if (app.args.len != 1) return error.Bail;
            const ctx = self.ctx;
            const read = (try self.read_ref(t.with(app.fcn))) orelse return error.Bail;
            if (read.source != .current) return error.Bail;
            const v = self.layout.variables[read.index];
            if (v.domain != .function or v.domain.function.elem != .boolean) return error.Bail;
            const key = (try ctx.constant(t.with(ctx.args(app.args)[0]))) orelse return error.Bail;
            const k = (try ctx.find(v.domain.function.keys, key)) orelse return error.Bail;
            assert(k < v.domain.function.keys.len);
            const field = entry_field(self.functions.items[v.layout].first, k);
            assert(field.width == 1);
            try self.note_read(read);
            return field.offset;
        }

        fn try_pop_grid(
            self: *Self,
            body: Term,
            bound: ast.Bound,
            keys: []const Id,
            spec: ir.Function,
        ) Error!bool {
            if (self.initial or keys.len == 0) return false;
            assert(keys.len == spec.count);
            assert(spec.first.width == 1);
            const op_start: u32 = @intCast(self.ops.items.len);
            const grid_start: u32 = @intCast(self.grids.items.len);
            const tape = self.tape;
            var folded = false;
            defer {
                self.tape = tape;
                if (!folded) self.ops.shrinkRetainingCapacity(op_start);
                if (!folded) self.grids.shrinkRetainingCapacity(grid_start);
            }
            for (keys, 0..) |key, k| {
                self.tape = op_start;
                const term = try self.ctx.bind_element(body, bound, key);
                try self.compile_expr(term, .boolean);
                const rule = (try self.prove_pop_rule(self.range())) orelse return false;
                const field = entry_field(spec.first, @intCast(k));
                try self.grids.append(self.ctx.gpa, .{ .output_bit = field.offset, .rule = rule });
                self.ops.shrinkRetainingCapacity(op_start);
            }
            folded = true;
            self.tape = tape;
            try self.emit(.{ .bool_pop_grid = .{ .start = grid_start, .len = spec.count } });
            // Keep the emitted grid instruction after restoring the action's tape origin.
            return true;
        }

        const pop_proof_bits = 12;

        fn prove_pop_rule(self: *Self, tape: ast.RangeSlice) Error!?ir.PopRule(Word) {
            assert(tape.start == self.tape);
            assert(tape.len == self.pc());
            var used = Ops.zero;
            for (self.ops.items[tape.start..][0..tape.len]) |op| {
                switch (op) {
                    .read_field => |r| {
                        if (r.source != .current or r.field.width != 1 or
                            r.field.max_code != 1 or r.field.int_base != null) return null;
                        used = Ops.set_bit(used, r.field.offset);
                    },
                    .pop_count => |mask| used = Ops.bit_or(used, mask),
                    .push,
                    .eq,
                    .bool_not,
                    .int_add,
                    .int_sub,
                    .int_mul,
                    .int_div_floor,
                    .int_mod,
                    .int_neg,
                    .int_cmp,
                    .int_in_range,
                    .int_in_slice,
                    .jump_if_false,
                    .jump_if_true,
                    .jump,
                    => {},
                    else => return null,
                }
            }
            const n = Ops.popcount(used, used);
            if (n == 0 or n > pop_proof_bits) return null;
            var bits: [pop_proof_bits]u16 = undefined;
            var bit_count: u32 = 0;
            for (0..self.layout.total_bits) |bit| {
                if (Ops.test_bit(used, @intCast(bit))) {
                    bits[bit_count] = @intCast(bit);
                    bit_count += 1;
                }
            }
            assert(bit_count == n);
            const model: ir.CompiledModel(Word) = .{
                .total_bits = self.layout.total_bits,
                .values = self.values.items,
                .ops = self.ops.items,
            };
            if (self.prove_pop_count(&model, tape, bits[0..n])) |rule| return rule;
            var truth: [1 << pop_proof_bits]bool = undefined;
            const table = truth[0 .. @as(u32, 1) << @intCast(n)];
            for (table, 0..) |*entry, sample| {
                var state = Ops.zero;
                for (bits[0..n], 0..) |bit, i| {
                    if (sample & (@as(u32, 1) << @intCast(i)) != 0) state = Ops.set_bit(state, bit);
                }
                entry.* = ir.eval_predicate(Word, &model, state, tape) catch return null;
            }
            for (bits[0..n], 0..) |bit, i| {
                for ([_]bool{ false, true }) |with_self| {
                    const luts = pop_luts(table, @intCast(i), with_self) orelse continue;
                    return .{
                        .self_bit = bit,
                        .nbr_mask = if (with_self) used else Ops.clear_bit(used, bit),
                        .alive_lut = luts[1],
                        .dead_lut = luts[0],
                    };
                }
            }
            return null;
        }

        fn prove_pop_count(
            self: *const Self,
            model: *const ir.CompiledModel(Word),
            tape: ir.Range,
            bits: []const u16,
        ) ?ir.PopRule(Word) {
            assert(bits.len != 0 and bits.len <= pop_proof_bits);
            assert(tape.start == self.tape);
            var mask: ?Word = null;
            var direct_bit: ?u16 = null;
            for (model.ops[tape.start..][0..tape.len]) |op| {
                switch (op) {
                    .read_field => |read| {
                        if (direct_bit) |bit| if (bit != read.field.offset) return null;
                        direct_bit = read.field.offset;
                    },
                    .pop_count => |found| {
                        if (mask) |known| if (!Ops.eql(known, found)) return null;
                        mask = found;
                    },
                    else => {},
                }
            }
            const neighbors = mask orelse return null;
            const self_bit = direct_bit orelse bits[0];
            const includes_self: u32 = @intFromBool(Ops.test_bit(neighbors, self_bit));
            var rule: ir.PopRule(Word) = .{
                .self_bit = self_bit,
                .nbr_mask = neighbors,
                .alive_lut = 0,
                .dead_lut = 0,
            };
            // These are all equivalence classes of (neighbor count, self bit).
            var state = Ops.zero;
            var count: u32 = 0;
            if (!pop_sample(model, tape, &rule, state, count, includes_self)) return null;
            for (bits) |bit| {
                if (bit == self_bit or !Ops.test_bit(neighbors, bit)) continue;
                state = Ops.set_bit(state, bit);
                count += 1;
                if (!pop_sample(model, tape, &rule, state, count, includes_self)) return null;
            }
            return rule;
        }

        fn pop_sample(
            model: *const ir.CompiledModel(Word),
            tape: ir.Range,
            rule: *ir.PopRule(Word),
            state: Word,
            count: u32,
            includes_self: u32,
        ) bool {
            assert(!Ops.test_bit(state, rule.self_bit));
            assert(count + includes_self <= pop_proof_bits);
            const dead = ir.eval_predicate(Word, model, state, tape) catch return false;
            const alive_state = Ops.set_bit(state, rule.self_bit);
            const alive = ir.eval_predicate(Word, model, alive_state, tape) catch return false;
            if (dead) rule.dead_lut |= var_bit(@intCast(count));
            if (alive) rule.alive_lut |= var_bit(@intCast(count + includes_self));
            return true;
        }
    };
}

fn field_code(f: ir.Field, code: u64) ?u64 {
    assert(f.width <= 64);
    assert(f.offset < 512);
    const raw = if (f.int_base) |base| distance: {
        const signed: i64 = @bitCast(code);
        if (signed < base or signed > std.math.maxInt(i32)) return null;
        break :distance @as(u64, @intCast(signed - base));
    } else code;
    if (raw > f.max_code or raw > ir.mask64(f.width)) return null;
    return raw;
}

pub const PackedWords = union(ir.WordKind) {
    w32: []u32,
    w64: []u64,
    w128: []u128,
    w256: [][4]u64,
    w512: [][8]u64,
};

fn AtomPlan(comptime kind: ir.WordKind) type {
    return struct {
        model: ir.CompiledModel(kind.word()),
        predicate: ?ir.Range = null,
        fast_predicate: ?ir.FastPred(kind.word()) = null,
        changed: ?kind.word() = null,
    };
}

const AtomWords = union(ir.WordKind) {
    w32: AtomPlan(.w32),
    w64: AtomPlan(.w64),
    w128: AtomPlan(.w128),
    w256: AtomPlan(.w256),
    w512: AtomPlan(.w512),
};

pub const PackedAtom = struct {
    plan: AtomWords,
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *PackedAtom, gpa: Allocator) void {
        switch (self.plan) {
            inline else => |p| assert(p.model.total_bits < 512),
        }
        assert(self.arena.child_allocator.ptr == gpa.ptr);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

pub const PackedActionAtom = struct {
    atom: PackedAtom,

    pub fn deinit(self: *PackedActionAtom, gpa: Allocator) void {
        switch (self.atom.plan) {
            inline else => |p| assert(p.predicate == null),
        }
        assert(self.atom.arena.child_allocator.ptr == gpa.ptr);
        self.atom.deinit(gpa);
        self.* = undefined;
    }
};

const AtomRequest = struct {
    term: Term,
    generate: bool = false,
    vars: ast.NodeId = none,
};

/// Owns the graph, packed rows, and domain metadata used to reconstruct evaluator values.
pub const PackedGraphData = struct {
    graph: types.CsrGraph,
    words: PackedWords,
    layout: StateLayout,
    decode_pool: *const value.ValuePool,
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *PackedGraphData, gpa: Allocator) void {
        assert(self.layout.variables.len <= 64);
        switch (self.words) {
            inline else => |words| {
                assert(words.len == self.graph.state_count);
                gpa.free(words);
            },
        }
        self.graph.deinit(gpa);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }

    pub fn try_compile_state_atom(
        self: *const PackedGraphData,
        gpa: Allocator,
        env: *eval.ModelEnv,
        node: ast.NodeId,
        env_id: u32,
    ) !?PackedAtom {
        assert(self.graph.state_count == 0 or self.layout.variables.len > 0);
        assert(env.var_count() == self.layout.variables.len);
        return self.compile_atom(gpa, env, .{ .term = .{ .node = node, .env = env_id } });
    }

    pub fn eval_state_atom(self: *const PackedGraphData, s: u32, atom: *const PackedAtom) !bool {
        if (s >= self.graph.state_count or
            std.meta.activeTag(atom.plan) != std.meta.activeTag(self.words))
        {
            return error.Bail;
        }
        assert(s < self.graph.state_count);
        switch (self.words) {
            inline else => |words, kind| {
                assert(words.len == self.graph.state_count);
                const plan = &@field(atom.plan, @tagName(kind));
                const range = plan.predicate orelse return error.Bail;
                if (plan.fast_predicate) |*fast| return fast.eval(&plan.model, words[s]);
                return ir.eval_predicate(kind.word(), &plan.model, words[s], range);
            },
        }
    }

    pub fn try_compile_action_atom(
        self: *const PackedGraphData,
        gpa: Allocator,
        env: *eval.ModelEnv,
        action_node: ast.NodeId,
        var_node: ast.NodeId,
        env_id: u32,
    ) !?PackedActionAtom {
        assert(self.layout.variables.len == env.var_count());
        assert(var_node == none or var_node < env.store.nodes.items.len);
        const atom = try self.compile_atom(gpa, env, .{
            .term = .{ .node = action_node, .env = env_id },
            .generate = true,
            .vars = var_node,
        });
        return .{ .atom = atom orelse return null };
    }

    pub fn eval_action_atom(
        self: *const PackedGraphData,
        src: u32,
        dst: u32,
        act_id: i32,
        atom: *const PackedActionAtom,
    ) !bool {
        assert(act_id >= 0 or src == dst);
        assert(self.layout.total_bits < 512);
        if (dst >= self.graph.state_count) return error.Bail;
        return self.match_action(src, dst, atom);
    }

    pub fn eval_enabled_atom(
        self: *const PackedGraphData,
        s: u32,
        atom: *const PackedActionAtom,
    ) !bool {
        assert(self.layout.variables.len > 0);
        assert(self.layout.total_bits < 512);
        return self.match_action(s, null, atom);
    }

    pub fn unchanged_mask(
        self: *const PackedGraphData,
        env: *eval.ModelEnv,
        var_node: ast.NodeId,
        env_id: u32,
    ) !?[8]u64 {
        assert(self.layout.variables.len == env.var_count());
        assert(self.layout.total_bits < 512);
        if (var_node >= env.store.nodes.items.len or env_id >= env.cells.items.len) return null;
        var arena_ = std.heap.ArenaAllocator.init(env.gpa);
        defer arena_.deinit();
        const scratch = arena_.allocator();
        const scope = try CompileScope.begin(scratch, env);
        defer scope.restore(env);
        const ctx = compile_context(scratch, env);
        return atom_variable_mask([8]u64, ctx, self.layout, .{
            .node = var_node,
            .env = env_id,
        }) catch |err| switch (err) {
            error.Bail => null,
            error.OutOfMemory => return err,
        };
    }

    fn match_action(
        self: *const PackedGraphData,
        src: u32,
        dst: ?u32,
        atom: *const PackedActionAtom,
    ) !bool {
        assert(dst == null or dst.? < self.graph.state_count);
        if (src >= self.graph.state_count or
            std.meta.activeTag(atom.atom.plan) != std.meta.activeTag(self.words))
        {
            return error.Bail;
        }
        switch (self.words) {
            inline else => |words, kind| {
                assert(words.len == self.graph.state_count);
                const Word = kind.word();
                const plan = &@field(atom.atom.plan, @tagName(kind));
                if (plan.predicate != null) return error.Bail;
                const source = words[src];
                const target = if (dst) |id| words[id] else null;
                if (target) |next| {
                    if (!atom_changes(Word, source, next, plan.changed)) return false;
                }
                if (plan.model.det_actions.len == 0) {
                    return match_rules(Word, &plan.model, source, target, plan.changed);
                }
                var matcher: ActionMatch(Word) = .{
                    .current = source,
                    .target = target,
                    .changed = plan.changed,
                };
                ir.successors(
                    Word,
                    &plan.model,
                    source,
                    &matcher,
                    ActionMatch(Word).emit,
                ) catch |err| if (!matcher.matched) return err;
                return matcher.matched;
            },
        }
    }

    fn compile_atom(
        self: *const PackedGraphData,
        gpa: Allocator,
        env: *eval.ModelEnv,
        request: AtomRequest,
    ) !?PackedAtom {
        assert(self.layout.variables.len == env.var_count());
        assert(env.frozen);
        if (request.term.node >= env.store.nodes.items.len or
            request.term.env >= env.cells.items.len) return null;
        const arena_ = try gpa.create(std.heap.ArenaAllocator);
        var retained = false;
        defer if (!retained) gpa.destroy(arena_);
        arena_.* = std.heap.ArenaAllocator.init(gpa);
        defer if (!retained) arena_.deinit();
        const scratch = arena_.allocator();
        const scope = try CompileScope.begin(scratch, env);
        defer scope.restore(env);
        const ctx = compile_context(scratch, env);
        const plan = self.atom_plan(ctx, request) catch |err| switch (err) {
            error.Bail => return null,
            error.OutOfMemory => return err,
        };
        retained = true;
        return .{ .plan = plan, .arena = arena_ };
    }

    fn atom_plan(self: *const PackedGraphData, ctx: Context, request: AtomRequest) Error!AtomWords {
        assert(self.layout.variables.len == ctx.env.var_count());
        assert(self.layout.total_bits < 512);
        const layout = try copy_layout(ctx.gpa, self.layout, self.decode_pool, &ctx.env.pool);
        return switch (std.meta.activeTag(self.words)) {
            inline else => |kind| @unionInit(
                AtomWords,
                @tagName(kind),
                try compile_atom_plan(kind, ctx, layout, request),
            ),
        };
    }

    /// The decoded values belong to the destination evaluator's current scratch epoch.
    pub fn decode(
        self: *const PackedGraphData,
        env: *eval.ModelEnv,
        index: u32,
        out: []Id,
    ) (eval.Error || ir.Bail)!void {
        if (index >= self.graph.state_count or out.len != self.layout.variables.len or
            out.len != env.var_count()) return error.Bail;
        switch (self.words) {
            inline else => |words| {
                assert(words.len == self.graph.state_count);
                assert(index < words.len);
                const word = words[index];
                const Word = @TypeOf(word);
                for (self.layout.variables, out, 0..) |v, *target, slot| {
                    target.* = try decode_var(
                        Word,
                        word,
                        v,
                        @intCast(slot),
                        self.decode_pool,
                        &env.pool,
                    );
                }
            },
        }
    }
};

fn match_rules(
    comptime Word: type,
    model: *const ir.CompiledModel(Word),
    source: Word,
    target: ?Word,
    changed: ?Word,
) ir.Bail!bool {
    const Ops = ir.PackedOps(Word);
    const rules = &model.bit_rules;
    assert(model.det_actions.len == 0);
    assert(rules.len <= rules.guard_masks.len);
    for (0..rules.len) |i| {
        if (!Ops.eql(Ops.bit_and(source, rules.guard_masks[i]), rules.guard_vals[i])) continue;
        const next = Ops.bit_or(Ops.bit_and(source, rules.write_keeps[i]), rules.write_sets[i]);
        if (target) |word| {
            if (!Ops.eql(word, next)) continue;
        }
        if (atom_changes(Word, source, next, changed)) return true;
    }
    const dg = &model.delta_guards;
    if (dg.len != 0) {
        for (0..dg.len) |i| {
            if (!Ops.eql(Ops.bit_and(source, dg.guard_masks[i]), dg.guard_vals[i])) continue;
            if (!ir.compact_guards_match(Word, dg, i, source)) continue;
            const delta = &model.delta_rules[i];
            if (target == null and !dg.ranges[i].has_slow and delta.updates.len == 0) {
                const next = Ops.bit_or(
                    Ops.bit_and(source, delta.rule.write_keep),
                    delta.rule.write_set,
                );
                if (atom_changes(Word, source, next, changed)) return true;
                continue;
            }
            const next = (try ir.delta_body(
                Word,
                model,
                source,
                delta,
                dg.ranges[i].has_slow,
            )) orelse continue;
            if (target) |word| if (!Ops.eql(word, next)) continue;
            if (atom_changes(Word, source, next, changed)) return true;
        }
        return false;
    }
    for (model.delta_rules) |*delta| {
        const next = (try ir.delta_successor(Word, model, source, delta)) orelse continue;
        if (target) |word| if (!Ops.eql(word, next)) continue;
        if (atom_changes(Word, source, next, changed)) return true;
    }
    return false;
}

inline fn atom_changes(comptime Word: type, source: Word, target: Word, changed: ?Word) bool {
    const Ops = ir.PackedOps(Word);
    assert(!Ops.eql(source, Ops.empty));
    assert(!Ops.eql(target, Ops.empty));
    const mask = changed orelse return true;
    return !Ops.eql(Ops.bit_and(source, mask), Ops.bit_and(target, mask));
}

fn ActionMatch(comptime Word: type) type {
    return struct {
        const Ops = ir.PackedOps(Word);
        current: Word,
        target: ?Word,
        changed: ?Word,
        matched: bool = false,

        fn emit(self: *@This(), transition: ir.Transition(Word)) ir.Bail!void {
            assert(!self.matched);
            assert(!Ops.eql(transition.state, Ops.empty));
            if (self.target) |target| if (!Ops.eql(target, transition.state)) return;
            if (!atom_changes(Word, self.current, transition.state, self.changed)) return;
            self.matched = true;
            return error.Bail; // Stop after the first matching successor.
        }
    };
}

fn atom_variable_mask(
    comptime Word: type,
    ctx: Context,
    layout: StateLayout,
    root: Term,
) Error!Word {
    const Ops = ir.PackedOps(Word);
    assert(root.node != none);
    assert(layout.total_bits < Ops.bits);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root);
    var mask = Ops.zero;
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        const t = try ctx.expand(task);
        const n = ctx.expr(t);
        if (n == .op and n.op.kind == .tuple) {
            for (ctx.args(n.op.args)) |child| try work.append(ctx.gpa, t.with(child));
            continue;
        }
        const index = ctx.variable(t) orelse return error.Bail;
        const v = layout.variables[index];
        const high = Ops.low_mask(@as(u32, v.offset) + v.width);
        mask = Ops.bit_or(mask, Ops.bit_and(high, Ops.bit_not(Ops.low_mask(v.offset))));
    }
    return mask;
}

fn compile_atom_plan(
    comptime kind: ir.WordKind,
    ctx: Context,
    layout: StateLayout,
    request: AtomRequest,
) Error!AtomPlan(kind) {
    const Word = kind.word();
    assert(layout.total_bits < ir.PackedOps(Word).bits);
    assert(request.generate or request.vars == none);
    var compiler: Compiler(Word) = .{ .ctx = ctx, .layout = layout };
    try compiler.setup();
    const changed = if (request.vars == none)
        null
    else
        try atom_variable_mask(Word, ctx, layout, request.term.with(request.vars));
    const predicate = if (request.generate) predicate: {
        _ = try compiler.action_branches(request.term, 0);
        break :predicate null;
    } else predicate: {
        compiler.begin_tape();
        try compiler.compile_expr(request.term, .boolean);
        break :predicate compiler.range();
    };
    const fast_predicate = if (predicate != null)
        try compiler.optimize_predicate(&.{request.term})
    else
        null;
    const bit_rules = try compiler.pack_rules();
    const delta_guards = try compiler.pack_delta_guards();
    const det_guards = try compiler.pack_det_guards();
    return .{
        .predicate = predicate,
        .fast_predicate = fast_predicate,
        .changed = changed,
        .model = .{
            .total_bits = layout.total_bits,
            .ops = compiler.ops.items,
            .pattern_masks = compiler.pattern_masks.items,
            .pattern_values = compiler.pattern_values.items,
            .values = compiler.values.items,
            .pop_grid_cells = compiler.grids.items,
            .pop_grid_blocks = compiler.grid_blocks.items,
            .sequences = compiler.sequences.items,
            .functions = compiler.functions.items,
            .bit_rules = bit_rules,
            .delta_guards = delta_guards,
            .delta_rules = compiler.delta_rules.items,
            .rule_updates = compiler.rule_updates.items,
            .rule_guards = compiler.rule_guards.items,
            .det_guards = det_guards,
            .det_actions = compiler.det.items,
            .trusted_domains = true,
            .action_masks = compiler.action_masks.items,
            .action_values = compiler.action_values.items,
            .required_assignments = layout.required(),
        },
    };
}

pub const PackedRunOutcome = struct {
    result: types.CheckResult,
    graph: ?PackedGraphData,
};

fn decoded_scalar(
    scalar: Scalar,
    raw: u64,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
) (eval.Error || ir.Bail)!Id {
    if (raw > scalar.max_code()) return error.Bail;
    assert(src != dst);
    switch (scalar) {
        .boolean => return dst.mk_bool(raw != 0),
        .integer => |r| return dst.mk_int(@as(i64, r.lo) + @as(i64, @intCast(raw))),
        .enumeration => |ids| {
            assert(raw < ids.len);
            return copy_value(src, dst, ids[@intCast(raw)]);
        },
        .subset => |ids| {
            var items: [64]Id = undefined;
            var count: u32 = 0;
            var mask = raw;
            while (mask != 0) {
                const bit = @ctz(mask);
                assert(bit < ids.len);
                items[count] = try copy_value(src, dst, ids[bit]);
                count += 1;
                mask &= mask - 1;
            }
            return dst.mk_set(items[0..count]);
        },
    }
}

fn decode_var(
    comptime Word: type,
    word: Word,
    v: Variable,
    slot: u6,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
) (eval.Error || ir.Bail)!Id {
    const Ops = ir.PackedOps(Word);
    assert(@as(u32, v.offset) + v.width < Ops.bits);
    assert(src != dst);
    var items: [max_items]Id = undefined;
    switch (v.domain) {
        .function => |f| {
            const field = f.elem.field(v.offset, slot);
            var keys: [max_items]Id = undefined;
            for (f.keys, 0..) |key, k| {
                keys[k] = try copy_value(src, dst, key);
                const offset = @as(u32, field.offset) + @as(u32, @intCast(k)) * field.width;
                const raw = Ops.get_field(word, offset, field.width);
                items[k] = try decoded_scalar(f.elem, raw, src, dst);
            }
            return dst.mk_fcn_pairs(keys[0..f.keys.len], items[0..f.keys.len]);
        },
        .sequence => |s| {
            const width: u8 = @intCast(16 - @clz(s.capacity));
            const len = Ops.get_field(word, v.offset, width);
            if (len > s.capacity) return error.Bail;
            const elem = s.elem.field(v.offset + width, slot);
            for (items[0..@intCast(len)], 0..) |*item, k| {
                const offset = @as(u32, elem.offset) + @as(u32, @intCast(k)) * elem.width;
                const raw = Ops.get_field(word, offset, elem.width);
                item.* = try decoded_scalar(s.elem, raw, src, dst);
            }
            return dst.mk_tuple(items[0..@intCast(len)]);
        },
        .record => |fields| {
            var names: [max_items]ast.StrId = undefined;
            for (fields, 0..) |rf, k| {
                names[k] = try translate_name(src, dst, rf.name);
                const raw = Ops.get_field(word, rf.offset, rf.width);
                items[k] = try decoded_scalar(rf.scalar, raw, src, dst);
            }
            return dst.mk_record(names[0..fields.len], items[0..fields.len]);
        },
        else => return decoded_scalar(
            try Scalar.from(v.domain),
            Ops.get_field(word, v.offset, v.width),
            src,
            dst,
        ),
    }
}

fn translate_name(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    name: ast.StrId,
) (eval.Error || ir.Bail)!ast.StrId {
    assert(name < src.strings.count());
    assert(src != dst);
    const text = src.strings.get(name);
    if (dst.strings.lookup(text)) |id| return id;
    if (dst.strings.read_only) return error.Bail;
    return dst.strings.intern(dst.gpa, text);
}

fn copy_value_leaf(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: Id,
    entry: value.Entry,
) (eval.Error || ir.Bail)!?Id {
    assert(src != dst);
    assert(id != none);
    return switch (entry.tag) {
        .bool_v => dst.mk_bool(entry.i != 0),
        .int_v => try dst.mk_int(entry.i),
        .str_v => try dst.mk_str(try translate_name(src, dst, entry.a)),
        .model_v => try dst.mk_model(try translate_name(src, dst, entry.a)),
        .interval => try dst.mk_interval(entry.i, src.interval_hi(id)),
        else => null,
    };
}

fn copy_value(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    root: Id,
) (eval.Error || ir.Bail)!Id {
    if (try copy_value_leaf(src, dst, root, src.get(root))) |leaf| return leaf;
    const Copy = struct { id: Id, build: bool = false };
    const gpa = dst.gpa;
    var work: std.ArrayList(Copy) = .empty;
    defer work.deinit(gpa);
    var vals: std.ArrayList(Id) = .empty;
    defer vals.deinit(gpa);
    try work.append(gpa, .{ .id = root });
    var steps: u32 = 0;
    while (work.pop()) |task| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        const id = task.id;
        const e = src.get(id);
        if (try copy_value_leaf(src, dst, id, e)) |leaf| {
            try vals.append(gpa, leaf);
            continue;
        }
        const result = switch (e.tag) {
            .tuple, .record, .set_enum, .fcn => blk: {
                const child_count = if (e.tag == .fcn) e.n * 2 else e.n;
                if (child_count > max_work or vals.items.len > max_work) return error.Bail;
                const start = if (e.tag == .record) e.n else 0;
                if (!task.build) {
                    try work.append(gpa, .{ .id = id, .build = true });
                    var k = child_count + start;
                    while (k > start) {
                        k -= 1;
                        try work.append(gpa, .{ .id = src.kid(id, k) });
                    }
                    continue;
                }
                assert(vals.items.len >= child_count);
                const base = vals.items.len - child_count;
                const result = try build_value(src, dst, id, e, vals.items[base..]);
                vals.shrinkRetainingCapacity(base);
                break :blk result;
            },
            else => return error.Bail,
        };
        try vals.append(gpa, result);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

fn build_value(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: Id,
    e: value.Entry,
    children: []const Id,
) (eval.Error || ir.Bail)!Id {
    assert(src.tag(id) == e.tag);
    assert(children.len == e.n or children.len == 2 * e.n);
    switch (e.tag) {
        .tuple => return dst.mk_tuple(children),
        .set_enum => return dst.mk_set(children),
        .fcn => return dst.mk_fcn_pairs(children[0..e.n], children[e.n..]),
        .record => {
            if (e.n > max_items) return error.Bail;
            var names: [max_items]ast.StrId = undefined;
            for (names[0..e.n], 0..) |*name, i| {
                name.* = try translate_name(src, dst, src.kid(id, @intCast(i)));
            }
            return dst.mk_record(names[0..e.n], children);
        },
        else => unreachable,
    }
}

fn typed_model_value(env: *const eval.ModelEnv, name: ast.StrId) bool {
    assert(name < env.strings.count());
    const text = env.strings.get(name);
    // TLC treats a single character followed by an underscore as a model-value type prefix.
    return text.len > 2 and text[1] == '_';
}

fn eligible(env: *const eval.ModelEnv, opts: types.CheckOptions) bool {
    if (opts.tier_mode == .force_general or env.vars.items.len == 0 or env.vars.items.len > 64 or
        env.init_preds.items.len == 0 or env.actions.items.len == 0) return false;
    assert(env.frozen);
    if (opts.record_graph and (env.symmetry != null or env.view != null)) return false;
    if (env.cfg.postconditions.items.len != 0 or env.cfg.possible.items.len != 0 or
        env.action_constraints.items.len != 0) return false;
    if (env.any_shadowed_ops != 0) return false;
    for (env.cfg.constants.items) |c| {
        if (c.kind == .model_set_typed) return false;
        if (c.kind == .model_val and typed_model_value(env, c.str_val)) return false;
    }
    for (env.cfg.const_items.items) |item| {
        if (item == .model_val and typed_model_value(env, item.model_val)) return false;
    }
    assert(env.var_count() <= 64);
    return !has_impure_calls(env);
}

fn has_impure_calls(env: *const eval.ModelEnv) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    const count = comptime count: {
        var n: u32 = 0;
        for (stdlib.table) |entry| {
            if (entry.info.kind == .impure) n += 1;
        }
        break :count n;
    };
    comptime assert(count > 0);
    var ids: [count]ast.StrId = undefined;
    comptime var index = 0;
    inline for (stdlib.table) |entry| {
        if (entry.info.kind == .impure) {
            ids[index] = env.strings.lookup(entry.name) orelse none;
            index += 1;
        }
    }
    const Names = @Vector(count, ast.StrId);
    const blocked: Names = ids;
    // Scan the whole module closure, including operators reached through higher-order calls.
    for (env.store.nodes.items) |node| {
        const name = switch (node) {
            .ident => |n| n.name,
            .apply => |n| n.op_name,
            else => continue,
        };
        assert(name != none);
        const names: Names = @splat(name);
        if (@reduce(.Or, names == blocked)) return true;
    }
    return false;
}

fn compile_run(
    comptime kind: ir.WordKind,
    gpa: Allocator,
    ctx: Context,
    layout: StateLayout,
    opts: types.CheckOptions,
    states_out: ?*?PackedStates,
) !PackedRunOutcome {
    const Word = kind.word();
    assert(layout.total_bits < @bitSizeOf(Word));
    assert(layout.variables.len == ctx.env.var_count());
    var compiler: Compiler(Word) = .{ .ctx = ctx, .layout = layout, .column_symmetry = true };
    const model = try compiler.compile();
    const keep = states_out != null and !opts.record_graph;
    var result = try bfs.run(Word, gpa, &model, .{ .check = opts, .keep_states = keep });
    errdefer result.deinit(gpa);
    if (result.stats.status != .ok) return error.Bail;
    const graph = result.graph orelse {
        defer gpa.free(result.all_states);
        if (keep and result.all_states.len == result.stats.distinct) {
            // No snapshot (rather than a declined run) when the layout cannot be digested.
            const digest = layout_digest(ctx.env, layout) catch |err| switch (err) {
                error.Bail => return .{ .result = result.stats, .graph = null },
                else => |e| return e,
            };
            states_out.?.* = .{
                .kind = kind,
                .bytes = try gpa.dupe(u8, std.mem.sliceAsBytes(result.all_states)),
                .count = @intCast(result.all_states.len),
                .digest = digest,
            };
        }
        return .{ .result = result.stats, .graph = null };
    };
    assert(opts.record_graph);
    assert(graph.state_count == result.all_states.len);
    const words = @unionInit(PackedWords, @tagName(kind), result.all_states);
    return .{
        .result = result.stats,
        .graph = try retain_graph(gpa, layout, &ctx.env.pool, graph, words),
    };
}

fn retain_graph(
    gpa: Allocator,
    layout: StateLayout,
    src: *const value.ValuePool,
    graph: types.CsrGraph,
    words: PackedWords,
) !PackedGraphData {
    assert(layout.variables.len > 0);
    assert(layout.total_bits < 512);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const scratch = arena.allocator();
    const strings = try scratch.create(intern.StringPool);
    try intern.StringPool.init_in_place(strings, scratch);
    const pool = try scratch.create(value.ValuePool);
    try value.ValuePool.init_in_place(pool, scratch, strings);
    const retained_layout = try copy_layout(scratch, layout, src, pool);
    strings.freeze();
    return .{
        .graph = graph,
        .words = words,
        .layout = retained_layout,
        .decode_pool = pool,
        .arena = arena,
    };
}

fn copy_layout(
    scratch: Allocator,
    layout: StateLayout,
    src: *const value.ValuePool,
    pool: *value.ValuePool,
) Error!StateLayout {
    assert(src != pool);
    assert(layout.total_bits < 512);
    const vars = try scratch.dupe(Variable, layout.variables);
    for (vars) |*v| {
        switch (v.domain) {
            .boolean, .integer => {},
            .enumeration => |ids| v.domain.enumeration = try copy_ids(scratch, src, pool, ids),
            .subset => |ids| v.domain.subset = try copy_ids(scratch, src, pool, ids),
            .sequence => |*seq| seq.elem = try copy_scalar(scratch, src, pool, seq.elem),
            .function => |*f| {
                f.keys = try copy_ids(scratch, src, pool, f.keys);
                f.elem = try copy_scalar(scratch, src, pool, f.elem);
            },
            .record => |fields| {
                const copy = try scratch.dupe(RecordField, fields);
                for (copy) |*rf| {
                    rf.name = translate_name(src, pool, rf.name) catch |err| switch (err) {
                        error.Bail, error.EvalFailed => return error.Bail,
                        error.OutOfMemory => return error.OutOfMemory,
                    };
                    rf.scalar = try copy_scalar(scratch, src, pool, rf.scalar);
                }
                v.domain.record = copy;
            },
        }
    }
    return .{ .variables = vars, .total_bits = layout.total_bits };
}

fn copy_ids(
    scratch: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    ids: []const Id,
) Error![]const Id {
    assert(ids.len <= max_items);
    assert(src != dst);
    const out = try scratch.alloc(Id, ids.len);
    for (out, ids) |*o, id| {
        o.* = copy_value(src, dst, id) catch |err| switch (err) {
            error.Bail, error.EvalFailed => return error.Bail,
            error.OutOfMemory => return error.OutOfMemory,
        };
    }
    return out;
}

fn copy_scalar(
    scratch: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    s: Scalar,
) Error!Scalar {
    assert(src != dst);
    assert(s != .enumeration or s.enumeration.len > 0);
    return switch (s) {
        .integer, .boolean => s,
        .enumeration => |ids| .{ .enumeration = try copy_ids(scratch, src, dst, ids) },
        .subset => |ids| .{ .subset = try copy_ids(scratch, src, dst, ids) },
    };
}

const CompileScope = struct {
    cell_count: usize,
    scope_count: usize,
    scopes_frozen: u32,
    lazy_count: usize,
    epoch: u32,
    reads_cur: u64,
    reads_nxt: u64,
    step_budget: ?u64,
    enum_cap: u32,
    err_node: ast.NodeId,
    err_text: []const u8,
    assert_failed: bool,
    scratch_ids: usize,
    scratch_entries: []const value.Entry,
    scratch_enums: []const Id,
    scratch_fps: []const value.Fp128,

    fn begin(scratch: Allocator, env: *eval.ModelEnv) Allocator.Error!CompileScope {
        assert(env.frozen and env.frames.items.len == 0);
        assert(env.drivers.items.len == 0);
        const pool = &env.pool.arenas[1];
        const saved: CompileScope = .{
            .cell_count = env.cells.items.len,
            .scope_count = env.scopes.items.len,
            .scopes_frozen = env.scopes_frozen,
            .lazy_count = env.lazy_fns.items.len,
            .epoch = env.epoch,
            .reads_cur = env.reads_cur,
            .reads_nxt = env.reads_nxt,
            .step_budget = env.step_budget,
            .enum_cap = env.pool.enum_cap,
            .err_node = env.err_node,
            .err_text = try scratch.dupe(u8, env.pool.err_msg.items),
            .assert_failed = env.ctx.assert_failed,
            .scratch_ids = pool.ids.items.len,
            .scratch_entries = try scratch.dupe(value.Entry, pool.entries.items),
            .scratch_enums = try scratch.dupe(Id, pool.enums.items),
            .scratch_fps = try scratch.dupe(value.Fp128, pool.fps.items),
        };
        // Suppress new permanent definition-cache entries during speculative evaluation.
        env.scopes_frozen = 0;
        env.step_budget = max_const_steps;
        env.pool.enum_cap = max_const_enum;
        return saved;
    }

    fn restore(self: CompileScope, env: *eval.ModelEnv) void {
        assert(self.cell_count >= env.cells_frozen);
        assert(self.scope_count >= self.scopes_frozen);
        assert(env.scopes_frozen == 0);
        env.scopes_frozen = self.scopes_frozen;
        env.step_budget = self.step_budget;
        env.pool.enum_cap = self.enum_cap;
        env.scratch_op_memo.clear();
        if (self.cell_count == env.cells_frozen and self.scope_count == env.scopes_frozen and
            self.lazy_count == env.lazy_frozen and self.scratch_entries.len == 0)
        {
            env.reset_scratch();
        } else {
            env.abort();
            env.cells.shrinkRetainingCapacity(self.cell_count);
            env.scopes.shrinkRetainingCapacity(self.scope_count);
            env.lazy_fns.shrinkRetainingCapacity(self.lazy_count);
            env.lazy_index.clear();
            env.memo.clear();
            env.goals.clearRetainingCapacity();
            env.scope_tmp.clear();
            for (env.cells.items[env.cells_frozen..]) |*cell| cell.cache = none;
            self.restore_values(&env.pool);
        }
        env.epoch = self.epoch;
        env.reads_cur = self.reads_cur;
        env.reads_nxt = self.reads_nxt;
        env.err_node = self.err_node;
        env.ctx.assert_failed = self.assert_failed;
        env.pool.err_msg.items.len = self.err_text.len;
        @memcpy(env.pool.err_msg.items, self.err_text);
    }

    fn restore_values(self: CompileScope, values: *value.ValuePool) void {
        const pool = &values.arenas[1];
        assert(self.scratch_entries.len == self.scratch_fps.len);
        assert(self.scratch_entries.len == self.scratch_enums.len);
        pool.ids.shrinkRetainingCapacity(self.scratch_ids);
        pool.entries.shrinkRetainingCapacity(self.scratch_entries.len);
        pool.enums.shrinkRetainingCapacity(self.scratch_enums.len);
        pool.fps.shrinkRetainingCapacity(self.scratch_fps.len);
        @memcpy(pool.entries.items, self.scratch_entries);
        @memcpy(pool.enums.items, self.scratch_enums);
        @memcpy(pool.fps.items, self.scratch_fps);
    }
};

fn compile_context(scratch: Allocator, env: *eval.ModelEnv) Context {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    return .{ .gpa = scratch, .env = env, .store = env.store };
}

fn attempt(
    gpa: Allocator,
    original: *eval.ModelEnv,
    opts: types.CheckOptions,
    states_out: ?*?PackedStates,
) !PackedRunOutcome {
    assert(original.frozen and original.var_count() > 0);
    assert(opts.tier_mode != .force_general);
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const scratch = arena.allocator();
    const scope = try CompileScope.begin(scratch, original);
    defer scope.restore(original);
    const ctx = compile_context(scratch, original);
    const layout = try infer_layout(ctx);
    const word_bits = if (original.view != null) @max(layout.total_bits, 63) else layout.total_bits;
    const kind = try ir.WordKind.from_bits(word_bits);
    assert(layout.total_bits < 512);
    return switch (kind) {
        inline else => |k| try compile_run(k, gpa, ctx, layout, opts, states_out),
    };
}

/// Declines transactionally. Callers can pass uninitialized output storage.
pub fn try_run_bitpack(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    out_result: *types.CheckResult,
    out_graph: ?*PackedGraphData,
) !bool {
    if (!eligible(env, opts)) return false;
    assert(env.var_count() > 0);
    var check = opts;
    check.record_graph = opts.record_graph and out_graph != null;
    check.check_deadlock = opts.check_deadlock and env.check_deadlock;
    const result = attempt(gpa, env, check, null) catch |err| switch (err) {
        error.Bail => return false,
        else => |e| return e,
    };
    assert(result.result.used_bitpack);
    assert(result.result.status == .ok);
    out_result.* = result.result;
    if (result.graph) |graph| out_graph.?.* = graph;
    return true;
}

/// Reachable packed states of a passing bitpack run, plus a digest of the layout encoding them
/// (the `--cache` Stage 2 snapshot). `bytes` holds `count` native-endian words of `kind`.
pub const PackedStates = struct {
    kind: ir.WordKind,
    bytes: []u8,
    count: u32,
    digest: [32]u8,

    pub fn deinit(self: *PackedStates, gpa: Allocator) void {
        assert(self.bytes.len == @as(usize, self.count) * word_size(self.kind));
        assert(self.count > 0 or self.bytes.len == 0);
        gpa.free(self.bytes);
        self.* = undefined;
    }
};

/// Nonzero on-disk tag of `kind` (zero marks a non-packed cache entry).
pub fn packed_tag(kind: ir.WordKind) u8 {
    const tag: u8 = @as(u8, @backingInt(kind)) + 1;
    assert(tag >= 1);
    assert(tag - 1 <= @backingInt(ir.WordKind.w512));
    return tag;
}

/// Borrowed view of cached packed states, or null when `tag`/sizes are inconsistent.
pub fn packed_view(tag: u8, bytes: []u8, count: u32, digest: [32]u8) ?PackedStates {
    assert(bytes.len <= std.math.maxInt(u32) * @as(usize, 64));
    assert(digest.len == 32);
    if (tag == 0) return null;
    if (tag - 1 > @backingInt(ir.WordKind.w512)) return null;
    const kind: ir.WordKind = @fromBackingInt(@intCast(tag - 1));
    if (bytes.len != @as(usize, count) * word_size(kind)) return null;
    return .{ .kind = kind, .bytes = bytes, .count = count, .digest = digest };
}

pub fn word_size(kind: ir.WordKind) usize {
    const size: usize = switch (kind) {
        inline else => |k| @sizeOf(k.word()),
    };
    assert(size >= 4 and size <= 64);
    assert(std.math.isPowerOfTwo(size));
    return size;
}

/// Like `try_run_bitpack`, but also returns every reachable packed state (no graph).
/// `out_states` stays null when the run declines.
pub fn try_run_bitpack_states(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    out_result: *types.CheckResult,
    out_states: *?PackedStates,
) !bool {
    assert(out_states.* == null);
    if (!eligible(env, opts)) return false;
    assert(env.var_count() > 0);
    var check = opts;
    check.record_graph = false;
    check.check_deadlock = opts.check_deadlock and env.check_deadlock;
    const result = attempt(gpa, env, check, out_states) catch |err| switch (err) {
        error.Bail => {
            if (out_states.*) |*st| st.deinit(gpa);
            out_states.* = null;
            return false;
        },
        else => |e| return e,
    };
    assert(result.result.used_bitpack and result.graph == null);
    out_result.* = result.result;
    return true;
}

fn digest_int(h: *std.crypto.hash.Blake3, v: i64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(i64, &buf, v, .little);
    h.update(&buf);
}

fn digest_items(h: *std.crypto.hash.Blake3, pool: *value.ValuePool, ids: []const Id) Error!void {
    assert(ids.len <= max_items);
    assert(pool.consistent());
    digest_int(h, @intCast(ids.len));
    for (ids) |id| {
        const fp = pool.value_fp(id) catch |err| return eval_error(err);
        digest_int(h, @bitCast(fp.lo));
        digest_int(h, @bitCast(fp.hi));
    }
}

fn digest_scalar(h: *std.crypto.hash.Blake3, pool: *value.ValuePool, sc: Scalar) Error!void {
    assert(pool.consistent());
    digest_int(h, @backingInt(std.meta.activeTag(sc)));
    switch (sc) {
        .boolean => {},
        .integer => |r| {
            assert(r.lo <= r.hi);
            digest_int(h, r.lo);
            digest_int(h, r.hi);
        },
        .enumeration, .subset => |ids| try digest_items(h, pool, ids),
    }
}

/// Identifies the packed encoding: equal digests mean equal words decode to equal states.
fn layout_digest(env: *eval.ModelEnv, layout: StateLayout) Error![32]u8 {
    assert(layout.variables.len == env.var_count());
    assert(layout.total_bits < 512);
    const pool = &env.pool;
    var h = std.crypto.hash.Blake3.init(.{});
    h.update("tiger-tla:bitpack-layout:v1");
    digest_int(&h, layout.total_bits);
    for (layout.variables, 0..) |v, idx| {
        h.update(env.name_text(env.vars.items[idx]));
        digest_int(&h, v.offset);
        digest_int(&h, v.width);
        digest_int(&h, @backingInt(std.meta.activeTag(v.domain)));
        switch (v.domain) {
            .boolean => {},
            .integer => |r| {
                digest_int(&h, r.lo);
                digest_int(&h, r.hi);
            },
            .enumeration, .subset => |ids| try digest_items(&h, pool, ids),
            .function => |f| {
                try digest_items(&h, pool, f.keys);
                try digest_scalar(&h, pool, f.elem);
            },
            .sequence => |sq| {
                digest_int(&h, sq.capacity);
                try digest_scalar(&h, pool, sq.elem);
            },
            .record => |fields| for (fields) |rf| {
                h.update(env.name_text(rf.name));
                digest_int(&h, rf.offset);
                digest_int(&h, rf.width);
                try digest_scalar(&h, pool, rf.scalar);
            },
        }
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

pub const PackedRecheck = enum { miss, ok, violated };

/// Re-evaluates `env`'s invariants over cached packed states without re-running BFS. `.miss`
/// when the layout (and so the encoding) differs, a predicate does not compile, or evaluation
/// fails; `.violated` when some cached state breaks an invariant.
pub fn recheck_packed_invariants(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    cached: *const PackedStates,
    skip: []const []const u8,
) !PackedRecheck {
    assert(env.frozen);
    assert(cached.bytes.len == @as(usize, cached.count) * word_size(cached.kind));
    if (!eligible(env, opts) or env.view != null or env.symmetry != null) return .miss;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const scratch = arena.allocator();
    const scope = try CompileScope.begin(scratch, env);
    defer scope.restore(env);
    const ctx = compile_context(scratch, env);
    const layout = infer_layout(ctx) catch |err| switch (err) {
        error.Bail => return .miss,
        else => |e| return e,
    };
    const kind = ir.WordKind.from_bits(layout.total_bits) catch return .miss;
    if (kind != cached.kind) return .miss;
    const digest = layout_digest(env, layout) catch |err| switch (err) {
        error.Bail => return .miss,
        else => |e| return e,
    };
    if (!std.mem.eql(u8, &digest, &cached.digest)) return .miss;
    return switch (kind) {
        inline else => |k| {
            return recheck_kind(k, ctx, layout, opts, cached, skip) catch |err| switch (err) {
                error.Bail => return .miss,
                else => |e| return e,
            };
        },
    };
}

fn recheck_kind(
    comptime kind: ir.WordKind,
    ctx: Context,
    layout: StateLayout,
    opts: types.CheckOptions,
    cached: *const PackedStates,
    skip: []const []const u8,
) Error!PackedRecheck {
    const Word = kind.word();
    assert(layout.total_bits < @bitSizeOf(Word));
    assert(cached.kind == kind);
    var compiler: Compiler(Word) = .{ .ctx = ctx, .layout = layout };
    // `model.invariants` holds every non-trivial conjunct of every invariant (conjuncts that
    // compile to TRUE are dropped), so checking them all is the full invariant check.
    const model = try compiler.compile();
    if (model.invariants.len == 0) return .ok;
    assert(compiler.inv_reads.items.len == model.invariants.len);
    assert(compiler.inv_names.items.len == model.invariants.len);
    // Conjuncts of invariants already verified on this state space (and unchanged) are skipped.
    const active = try ctx.gpa.alloc(u32, model.invariants.len);
    var active_len: usize = 0;
    for (compiler.inv_names.items, 0..) |sid, j| {
        const name = if (sid == none) "" else ctx.env.name_text(sid);
        var verified = false;
        for (skip) |sk| verified = verified or std.mem.eql(u8, sk, name);
        if (verified) continue;
        active[active_len] = @intCast(j);
        active_len += 1;
    }
    if (active_len == 0) return .ok;
    const masks = try recheck_masks(Word, &compiler, model.invariants.len);
    const want = bfs.worker_count(opts) catch 1;
    const by_size: u32 = @intCast(@min(cached.count / recheck_chunk_min + 1, bfs.workers_max));
    const workers: u32 = @max(1, @min(want, by_size));
    return run_recheck_tasks(Word, ctx.gpa, &model, cached, active[0..active_len], masks, workers);
}

fn run_recheck_tasks(
    comptime Word: type,
    gpa: Allocator,
    model: *const ir.CompiledModel(Word),
    cached: *const PackedStates,
    active: []const u32,
    masks: []const Word,
    workers: u32,
) Error!PackedRecheck {
    const Task = RecheckTask(Word);
    assert(workers >= 1 and workers <= bfs.workers_max);
    assert(active.len > 0 and active.len <= model.invariants.len);
    var verdict: std.atomic.Value(u8) = .init(Task.verdict_ok);
    var tasks: [bfs.workers_max]Task = undefined;
    var threads: [bfs.workers_max]?std.Thread = @splat(null);
    const per = (cached.count + workers - 1) / workers;
    const memo_len = masks.len * recheck_memo_slots;
    // Allocate every worker's memo table before spawning any thread so an OOM can never
    // unwind the stack while sibling worker threads still hold pointers to `tasks`/`model`.
    for (0..workers) |w| {
        const lo = @min(cached.count, w * per);
        const hi = @min(cached.count, lo + per);
        tasks[w] = .{
            .model = model,
            .bytes = cached.bytes,
            .lo = lo,
            .hi = hi,
            .verdict = &verdict,
            .active = active,
            .masks = masks,
            .memo_keys = try gpa.alloc(Word, memo_len),
            .memo_used = try gpa.alloc(bool, memo_len),
        };
        @memset(tasks[w].memo_used, false);
    }
    defer {
        verdict.store(Task.verdict_bail, .release);
        for (threads[0..workers]) |t| if (t) |thread| thread.join();
    }
    for (1..workers) |w| {
        threads[w] = std.Thread.spawn(.{}, Task.run, .{&tasks[w]}) catch null;
        if (threads[w] == null) tasks[w].run();
    }
    tasks[0].run();
    for (threads[0..workers]) |*slot| {
        if (slot.*) |thread| {
            thread.join();
            slot.* = null;
        }
    }
    return switch (verdict.load(.acquire)) {
        Task.verdict_ok => .ok,
        Task.verdict_violated => .violated,
        else => error.Bail,
    };
}

const recheck_chunk_min: u32 = 1 << 16;
const recheck_memo_slots: usize = 1024;
const recheck_memo_max: usize = 16;

/// Variable bits each compiled invariant conjunct reads (its `inv_reads`, which the engine
/// already trusts to skip re-checking conjuncts an action cannot affect). Only conjuncts that
/// read part of the state get a memo; `masks.len` is the number of leading memoized conjuncts.
fn recheck_masks(comptime Word: type, compiler: anytype, conjuncts: usize) Error![]Word {
    const Ops = ir.PackedOps(Word);
    assert(compiler.inv_reads.items.len == conjuncts);
    assert(compiler.layout.variables.len <= 64);
    const full = Ops.low_mask(compiler.layout.total_bits);
    const n = @min(conjuncts, recheck_memo_max);
    const masks = try compiler.ctx.gpa.alloc(Word, n);
    for (masks, compiler.inv_reads.items[0..n]) |*m, reads| {
        m.* = Ops.zero;
        for (compiler.layout.variables, 0..) |v, vi| {
            if (reads & var_bit(@intCast(vi)) != 0) m.* = Ops.bit_or(m.*, compiler.var_mask(v));
        }
        // A conjunct reading the whole state never repeats a projection: skip its memo.
        if (Ops.eql(m.*, full)) m.* = Ops.zero;
    }
    return masks;
}

fn memo_slot(comptime Word: type, key: Word) usize {
    const bytes = std.mem.asBytes(&key);
    assert(bytes.len >= 4);
    var acc: u64 = 0;
    var i: usize = 0;
    while (i < bytes.len) : (i += 4) {
        const lane: u64 = std.mem.readInt(u32, bytes[i..][0..4], .little);
        acc = (acc ^ lane) *% 0x9E37_79B9_7F4A_7C15;
    }
    const slot: usize = @intCast(acc >> (64 - 10));
    assert(slot < recheck_memo_slots);
    return slot;
}

/// Evaluates every compiled invariant conjunct over cached states `[lo, hi)`; any worker that
/// sees a violation or an evaluation bail publishes it and the others stop early.
fn RecheckTask(comptime Word: type) type {
    return struct {
        const verdict_ok: u8 = 0;
        const verdict_violated: u8 = 1;
        const verdict_bail: u8 = 2;

        model: *const ir.CompiledModel(Word),
        bytes: []const u8,
        lo: usize,
        hi: usize,
        verdict: *std.atomic.Value(u8),
        /// Indices of the compiled conjuncts to evaluate.
        active: []const u32,
        masks: []const Word,
        /// Per memoized conjunct, a direct-mapped set of read-projections already proven TRUE.
        memo_keys: []Word,
        memo_used: []bool,

        fn run(task: *const @This()) void {
            const size = @sizeOf(Word);
            assert(task.lo <= task.hi);
            assert(task.hi * size <= task.bytes.len);
            var i = task.lo;
            while (i < task.hi) : (i += 1) {
                if (i % 4096 == 0 and task.verdict.load(.monotonic) != verdict_ok) return;
                var state: Word = undefined;
                @memcpy(std.mem.asBytes(&state), task.bytes[i * size ..][0..size]);
                for (task.active) |index| {
                    const verdict = task.check(state, index);
                    if (verdict == verdict_ok) continue;
                    task.verdict.store(verdict, .release);
                    return;
                }
            }
        }

        fn check(task: *const @This(), state: Word, index: usize) u8 {
            const Ops = ir.PackedOps(Word);
            assert(index < task.model.invariants.len);
            assert(task.memo_keys.len == task.masks.len * recheck_memo_slots);
            const memo = index < task.masks.len and !Ops.eql(task.masks[index], Ops.zero);
            var at: usize = 0;
            var key: Word = Ops.zero;
            if (memo) {
                key = Ops.bit_and(state, task.masks[index]);
                at = index * recheck_memo_slots + memo_slot(Word, key);
                if (task.memo_used[at] and Ops.eql(task.memo_keys[at], key)) return verdict_ok;
            }
            const holds = ir.eval_invariant(Word, task.model, state, @intCast(index)) catch
                return verdict_bail;
            if (!holds) return verdict_violated;
            if (memo) {
                task.memo_keys[at] = key;
                task.memo_used[at] = true;
            }
            return verdict_ok;
        }
    };
}

/// Read-only inferred finite-domain layout and its self-contained decoding value pool.
pub const RetainedLayout = struct {
    layout: StateLayout,
    decode_pool: *const value.ValuePool,
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *RetainedLayout, gpa: Allocator) void {
        assert(self.layout.variables.len <= 64);
        assert(self.arena.child_allocator.vtable == gpa.vtable);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

/// Transactionally infers the bitpack `StateLayout` without mutating `original`.
pub fn infer_state_layout(gpa: Allocator, original: *eval.ModelEnv) Error!RetainedLayout {
    assert(original.frozen);
    if (original.var_count() == 0 or original.var_count() > 64) return error.Bail;
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    const scope = try CompileScope.begin(scratch, original);
    defer scope.restore(original);
    const ctx = compile_context(scratch, original);
    const layout = try infer_layout(ctx);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const dst = arena.allocator();
    const strings = try dst.create(intern.StringPool);
    try intern.StringPool.init_in_place(strings, dst);
    const pool = try dst.create(value.ValuePool);
    value.ValuePool.init_in_place(pool, dst, strings) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.Bail,
    };
    const retained = try copy_layout(dst, layout, &original.pool, pool);
    strings.freeze();
    assert(retained.variables.len == original.var_count());
    return .{ .layout = retained, .decode_pool = pool, .arena = arena };
}

pub const VarInfo = struct {
    name: []const u8,
    offset: u16,
    width: u16,
};

pub const CompiledModelUnion = union(ir.WordKind) {
    w32: ir.CompiledModel(u32),
    w64: ir.CompiledModel(u64),
    w128: ir.CompiledModel(u128),
    w256: ir.CompiledModel([4]u64),
    w512: ir.CompiledModel([8]u64),
};

pub const CompiledBitpack = struct {
    model: CompiledModelUnion,
    vars: []const VarInfo,
    inv_names: []const []const u8,
    check_deadlock: bool,
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *CompiledBitpack, gpa: Allocator) void {
        assert(self.vars.len > 0);
        assert(self.vars.len <= 64);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

fn compile_model_only(
    comptime kind: ir.WordKind,
    ctx: Context,
    layout: StateLayout,
    out_inv_ids: *[]const ast.StrId,
) Error!CompiledModelUnion {
    const Word = kind.word();
    assert(layout.total_bits < @bitSizeOf(Word));
    assert(layout.variables.len == ctx.env.var_count());
    var compiler: Compiler(Word) = .{ .ctx = ctx, .layout = layout };
    const model = try compiler.compile();
    out_inv_ids.* = compiler.inv_names.items;
    return @unionInit(CompiledModelUnion, @tagName(kind), model);
}

fn copy_compiled_meta(
    scratch: Allocator,
    env: *const eval.ModelEnv,
    layout: StateLayout,
    inv_ids: []const ast.StrId,
    out_vars: *[]const VarInfo,
    out_invs: *[]const []const u8,
) Allocator.Error!void {
    assert(layout.variables.len == env.var_count());
    assert(layout.variables.len > 0);
    const vars = try scratch.alloc(VarInfo, layout.variables.len);
    for (layout.variables, vars, 0..) |v, *out, idx| {
        out.* = .{
            .name = try scratch.dupe(u8, env.strings.get(env.vars.items[idx])),
            .offset = v.offset,
            .width = v.width,
        };
    }
    const inv_names = try scratch.alloc([]const u8, inv_ids.len);
    for (inv_ids, inv_names) |sid, *out| {
        const text = if (sid == none) "Invariant" else env.strings.get(sid);
        out.* = try scratch.dupe(u8, text);
    }
    out_vars.* = vars;
    out_invs.* = inv_names;
}

/// Compiles `env` into a self-contained arena-owned `CompiledBitpack` for read-only
/// consumers (such as GPU IR lowering). Declines transactionally with `null`.
pub fn try_compile_bitpack(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
) !?CompiledBitpack {
    if (!eligible(env, opts)) return null;
    assert(env.frozen and env.var_count() > 0);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    var keep = false;
    defer if (!keep) {
        arena.deinit();
        gpa.destroy(arena);
    };
    const scratch = arena.allocator();
    const scope = try CompileScope.begin(scratch, env);
    defer scope.restore(env);
    const ctx = compile_context(scratch, env);
    const layout = infer_layout(ctx) catch |err| switch (err) {
        error.Bail => return null,
        else => |e| return e,
    };
    const word_bits = if (env.view != null) @max(layout.total_bits, 63) else layout.total_bits;
    const kind = ir.WordKind.from_bits(word_bits) catch return null;
    var inv_ids: []const ast.StrId = &.{};
    const model = switch (kind) {
        inline else => |k| compile_model_only(k, ctx, layout, &inv_ids) catch |err| switch (err) {
            error.Bail => return null,
            else => |e| return e,
        },
    };
    var vars: []const VarInfo = &.{};
    var inv_names: []const []const u8 = &.{};
    try copy_compiled_meta(scratch, env, layout, inv_ids, &vars, &inv_names);
    keep = true;
    return .{
        .model = model,
        .vars = vars,
        .inv_names = inv_names,
        .check_deadlock = opts.check_deadlock and env.check_deadlock,
        .arena = arena,
    };
}

const testing = std.testing;

const Fixture = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: eval.ModelEnv,

    fn load(self: *Fixture, comptime dir: []const u8, comptime model: []const u8) !void {
        const gpa = testing.allocator;
        const io = testing.io;
        const spec_path = dir ++ "/" ++ model ++ ".tla";
        std.Io.Dir.cwd().access(io, spec_path, .{}) catch return error.SkipZigTest;
        try intern.StringPool.init_in_place(&self.strings, gpa);
        errdefer self.strings.deinit(gpa);
        ast.AstStore.init_in_place(&self.store);
        errdefer self.store.deinit(gpa);
        var loaded: @import("module_loader.zig").Loaded = undefined;
        try @import("module_loader.zig").load(
            gpa,
            io,
            &self.strings,
            &self.store,
            dir ++ "/" ++ model ++ ".tla",
            &loaded,
        );
        defer loaded.deinit(gpa);
        const config_text = try std.Io.Dir.cwd().readFileAlloc(
            io,
            dir ++ "/" ++ model ++ ".cfg",
            gpa,
            .limited(1 << 20),
        );
        defer gpa.free(config_text);
        try cfg_parser.parse(gpa, &self.strings, config_text, &self.cfg);
        errdefer self.cfg.deinit(gpa);
        try eval.ModelEnv.init_in_place(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            loaded.root,
            &self.cfg,
        );
        assert(self.env.root_module == loaded.root);
        assert(self.env.var_count() > 0);
    }

    fn deinit(self: *Fixture) void {
        assert(self.env.store == &self.store);
        assert(self.env.cfg == &self.cfg);
        self.env.deinit();
        self.cfg.deinit(testing.allocator);
        self.store.deinit(testing.allocator);
        self.strings.deinit(testing.allocator);
    }
};

const models = "../formal-verification/models/";
const adversarial = "../formal-verification/bench/adversarial";

fn fixture_run(
    comptime dir: []const u8,
    comptime model: []const u8,
    expect_: ?[3]u64,
    graph_record: bool,
) !void {
    var fixture: Fixture = undefined;
    try fixture.load(dir, model);
    defer fixture.deinit();
    const env = &fixture.env;
    const gpa = testing.allocator;
    var result: types.CheckResult = .{ .generated = 7 };
    defer result.deinit(gpa);
    var graph: PackedGraphData = undefined;
    const original_epoch = env.epoch;
    const opts: types.CheckOptions = .{ .record_graph = graph_record };
    const accepted = try try_run_bitpack(gpa, env, opts, &result, &graph);
    defer if (accepted and graph_record) graph.deinit(gpa);
    try testing.expectEqual(original_epoch, env.epoch);
    try testing.expectEqual(expect_ != null, accepted);
    if (expect_) |counts| {
        try testing.expect(result.status == .ok);
        try testing.expectEqual(counts[0], result.generated);
        try testing.expectEqual(counts[1], result.distinct);
        try testing.expectEqual(counts[2], result.depth);
    } else try testing.expectEqual(@as(u64, 7), result.generated);
    if (graph_record and accepted) {
        graph.graph.validate();
        try testing.expectEqual(result.distinct, graph.graph.state_count);
        try testing.expectEqual(result.generated - result.init_generated, graph.graph.edges.len);
        var state: [64]Id = undefined;
        for (graph.graph.init_indices) |index| {
            try graph.decode(env, index, state[0..env.var_count()]);
            for (env.invariants.items) |inv| {
                try testing.expect(try env.eval_pred(inv, state[0..env.var_count()], null));
            }
            env.reset_scratch();
        }
        try verify_graph_initial_edges(gpa, &graph, env);
    }
}

fn verify_graph_initial_edges(
    gpa: Allocator,
    data: *const PackedGraphData,
    env: *eval.ModelEnv,
) !void {
    const graph = &data.graph;
    const n = env.var_count();
    assert(n > 0 and n <= 64);
    assert(graph.init_indices.len > 0);
    const start = graph.init_indices[0];
    var source: [64]Id = undefined;
    try data.decode(env, start, source[0..n]);
    var rows: std.ArrayList(Id) = .empty;
    defer rows.deinit(gpa);
    var actions: std.ArrayList(u32) = .empty;
    defer actions.deinit(gpa);
    try env.eval_next(source[0..n], &rows, &actions);
    const from = graph.offsets[start];
    const to = graph.offsets[start + 1];
    try testing.expectEqual(actions.items.len, to - from);
    const matched = try gpa.alloc(bool, actions.items.len);
    defer gpa.free(matched);
    @memset(matched, false);
    assert(rows.items.len == actions.items.len * n);
    for (graph.edges[from..to], graph.edge_acts[from..to]) |dst, aid| {
        var target: [64]Id = undefined;
        try data.decode(env, dst, target[0..n]);
        try testing.expect(try match_transition(
            env,
            target[0..n],
            rows.items,
            actions.items,
            aid,
            matched,
        ));
    }
    env.reset_scratch();
}

fn match_transition(
    env: *eval.ModelEnv,
    target: []const Id,
    rows: []const Id,
    actions: []const u32,
    aid: i32,
    matched: []bool,
) !bool {
    assert(target.len == env.var_count());
    assert(rows.len == target.len * actions.len and matched.len == actions.len);
    for (actions, matched, 0..) |act, *seen, row| {
        if (aid != act or seen.*) continue;
        var equal = true;
        const values = rows[row * target.len ..][0..target.len];
        for (target, values) |actual, expected| {
            if (!try env.pool.value_eq(actual, expected)) {
                equal = false;
                break;
            }
        }
        if (equal) {
            seen.* = true;
            return true;
        }
    }
    return false;
}

test "packed Commit" {
    try fixture_run(models ++ "Commit", "Commit", .{ 2_304_538, 282_251, 23 }, false);
}

test "packed Philosophers" {
    try fixture_run(models ++ "Philosophers", "Philosophers", .{ 524_551, 128_889, 51 }, false);
}

test "packed Queue" {
    try fixture_run(models ++ "Queue", "Queue", .{ 87_361, 44_044, 15 }, false);
}

test "packed GameOfLife" {
    try fixture_run(models ++ "GameOfLife", "GameOfLife", .{ 131_072, 65_536, 1 }, false);
}

test "packed Pipeline36 and graph decoding" {
    try fixture_run(models ++ "Pipeline36", "Pipeline36", .{ 18_605, 4_209, 28 }, true);
}

test "Pipeline36 packed state, action and enabled atoms agree with the evaluator" {
    const dir = models ++ "Pipeline36";
    const gpa = testing.allocator;
    var fixture: Fixture = undefined;
    try fixture.load(dir, "Pipeline36");
    defer fixture.deinit();
    const env = &fixture.env;
    const fair = env.fairness.items[0];
    const fairness = fixture.store.nodes.items[fair.node].op;
    const args = ast.AstStore.get_slice(ast.NodeId, &fixture.store.node_ids, fairness.args);
    const angle_args = try ast.AstStore.add_slice(
        ast.NodeId,
        &fixture.store.node_ids,
        gpa,
        &.{ args[1], args[0] },
    );
    const angle_node = try fixture.store.add_node(
        gpa,
        .{ .op = .{ .kind = .angle_act, .args = angle_args } },
        fixture.store.loc_of(fair.node),
    );
    const en_args = try ast.AstStore.add_slice(
        ast.NodeId,
        &fixture.store.node_ids,
        gpa,
        &.{angle_node},
    );
    const en_node = try fixture.store.add_node(
        gpa,
        .{ .op = .{ .kind = .enabled, .args = en_args } },
        fixture.store.loc_of(fair.node),
    );
    var data: PackedGraphData = undefined;
    var result: types.CheckResult = undefined;
    try testing.expect(try try_run_bitpack(gpa, env, .{ .record_graph = true }, &result, &data));
    defer result.deinit(gpa);
    defer data.deinit(gpa);
    try verify_packed_atoms(&data, env, .{
        .plain = .{
            .node = angle_args_node(env, angle_args, 0),
            .env = fair.env,
            .name = env.vars.items[0],
        },
        .angle = .{ .node = angle_node, .env = fair.env, .name = env.vars.items[0] },
        .enabled = .{ .node = en_node, .env = fair.env, .name = env.vars.items[0] },
        .var_node = angle_args_node(env, angle_args, 1),
    });
}

fn angle_args_node(env: *eval.ModelEnv, args: ast.RangeSlice, i: u32) ast.NodeId {
    assert(args.len == 2);
    assert(i < args.len);
    return env.store.node_ids.items[args.start + i];
}

const AtomFixture = struct {
    plain: eval.Pred,
    angle: eval.Pred,
    enabled: eval.Pred,
    var_node: ast.NodeId,
};

fn verify_packed_atoms(data: *const PackedGraphData, env: *eval.ModelEnv, ps: AtomFixture) !void {
    const gpa = testing.allocator;
    var pred = env.invariants.items[1];
    const implication = env.store.node(pred.node);
    try testing.expect(implication == .op and implication.op.kind == .imp);
    pred.node = angle_args_node(env, implication.op.args, 0);
    const plain_node = ps.plain.node;
    const env_id = ps.plain.env;
    var state_atom = (try data.try_compile_state_atom(gpa, env, pred.node, pred.env)) orelse
        return error.MissingStateAtom;
    defer state_atom.deinit(gpa);
    var action_atom = (try data.try_compile_action_atom(gpa, env, plain_node, none, env_id)) orelse
        return error.MissingActionAtom;
    defer action_atom.deinit(gpa);
    const angle = try data.try_compile_action_atom(gpa, env, plain_node, ps.var_node, env_id);
    var angle_atom = angle orelse return error.MissingAngleAtom;
    defer angle_atom.deinit(gpa);
    const mask = (try data.unchanged_mask(env, ps.var_node, env_id)) orelse
        return error.MissingUnchangedMask;
    try testing.expectEqual(ir.mask64(data.layout.total_bits), mask[0]);
    try testing.expectEqualSlices(u64, &@as([7]u64, @splat(0)), mask[1..]);
    var cur: [64]Id = undefined;
    var nxt: [64]Id = undefined;
    const n = env.var_count();
    assert(n <= cur.len and data.graph.state_count > 0);
    assert(data.layout.variables.len == n);
    for (0..data.graph.state_count) |raw| {
        const src: u32 = @intCast(raw);
        env.reset_scratch();
        try data.decode(env, src, cur[0..n]);
        try testing.expectEqual(
            try env.eval_pred(pred, cur[0..n], null),
            try data.eval_state_atom(src, &state_atom),
        );
        try testing.expectEqual(
            try env.eval_pred(ps.enabled, cur[0..n], null),
            try data.eval_enabled_atom(src, &angle_atom),
        );
        for (data.graph.offsets[src]..data.graph.offsets[src + 1]) |edge| {
            const dst = data.graph.edges[edge];
            const act = data.graph.edge_acts[edge];
            env.reset_scratch();
            try data.decode(env, src, cur[0..n]);
            try data.decode(env, dst, nxt[0..n]);
            try testing.expectEqual(
                try env.eval_pred(ps.plain, cur[0..n], nxt[0..n]),
                try data.eval_action_atom(src, dst, act, &action_atom),
            );
            try testing.expectEqual(
                try env.eval_pred(ps.angle, cur[0..n], nxt[0..n]),
                try data.eval_action_atom(src, dst, act, &angle_atom),
            );
        }
    }
}

test "Store declines and the general evaluator finds NoLostUpdates" {
    const gpa = testing.allocator;
    var fixture: Fixture = undefined;
    try fixture.load(models ++ "Store", "Store");
    defer fixture.deinit();
    var result: types.CheckResult = .{ .generated = 7 };
    defer result.deinit(gpa);
    try testing.expect(!try try_run_bitpack(gpa, &fixture.env, .{}, &result, null));
    try testing.expectEqual(@as(u64, 7), result.generated);
    var fallback = try general_bfs.run_general_bfs(gpa, &fixture.env, .{}, null);
    defer fallback.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.invariant, fallback.status);
    try testing.expectEqualStrings("NoLostUpdates", fallback.violated_name.?);
}

test "AdvWideDomain and dynamic type and invalid indexing decline" {
    try fixture_run(adversarial, "AdvWideDomain", null, false);
    try fixture_run(adversarial, "AdvDynTypeChange", null, false);
    try fixture_run(adversarial, "AdvExceptOutOfDomain", null, false);
}

test "AdvSignedDomain" {
    try fixture_run(adversarial, "AdvSignedDomain", .{ 36, 35, 35 }, false);
}

test "AdvBitpackPopGrid" {
    try fixture_run(adversarial, "AdvBitpackPopGrid", .{ 4, 3, 3 }, false);
}

test "AdvQuantLicmShortCircuit" {
    try fixture_run(adversarial, "AdvQuantLicmShortCircuit", .{ 4, 3, 3 }, false);
}

fn scalar_contains(ctx: Context, outer: Scalar, inner: Scalar) Error!bool {
    assert(outer != .enumeration or outer.enumeration.len > 0);
    assert(inner != .enumeration or inner.enumeration.len > 0);
    if (outer == .integer and inner == .integer) {
        return outer.integer.lo <= inner.integer.lo and outer.integer.hi >= inner.integer.hi;
    }
    if (outer == .enumeration and inner == .enumeration) {
        for (inner.enumeration) |id| if (try ctx.find(outer.enumeration, id) == null) return false;
        return true;
    }
    if (outer == .subset and inner == .subset) {
        for (inner.subset) |id| if (try ctx.find(outer.subset, id) == null) return false;
        return true;
    }
    return scalar_compatible(ctx, outer, inner);
}

fn match_op(ctx: Context, node: ast.NodeId, kind: ast.OpKind, len: u32) ?[]const ast.NodeId {
    assert(node < ctx.store.nodes.items.len);
    const n = ctx.store.node(node);
    if (n != .op or n.op.kind != kind or n.op.args.len != len) return null;
    const args = ctx.args(n.op.args);
    assert(args.len == len);
    return args;
}

fn literal_int(store: *const ast.AstStore, node: ast.NodeId, n: i64) bool {
    assert(node < store.nodes.items.len);
    const expr = store.node(node);
    return expr == .int_lit and expr.int_lit == n;
}

fn plain_ident(store: *const ast.AstStore, node: ast.NodeId, name: ast.StrId) bool {
    assert(node < store.nodes.items.len);
    assert(name != none);
    const e = store.node(node);
    return e == .ident and e.ident.name == name and e.ident.module_alias == none;
}

fn pop_luts(table: []const bool, self_slot: u5, with_self: bool) ?[2]u64 {
    assert(std.math.isPowerOfTwo(table.len));
    assert(table.len <= 1 << 12);
    const flag = @as(u32, 1) << self_slot;
    assert(flag < table.len);
    var known: [2]u64 = .{ 0, 0 };
    var truth: [2]u64 = .{ 0, 0 };
    for (table, 0..) |entry, s| {
        const sample: u32 = @intCast(s);
        const alive = @intFromBool(sample & flag != 0);
        const count = @popCount(if (with_self) sample else sample & ~flag);
        const bit = var_bit(@intCast(count));
        if (known[alive] & bit != 0 and (truth[alive] & bit != 0) != entry) return null;
        known[alive] |= bit;
        if (entry) truth[alive] |= bit;
    }
    return truth;
}

fn check_plan(
    comptime dir: []const u8,
    comptime model_name: []const u8,
    comptime kind: ir.WordKind,
    grid_cells: u32,
    mixed: bool,
) !void {
    var fixture: Fixture = undefined;
    try fixture.load(dir, model_name);
    defer fixture.deinit();
    const env = &fixture.env;
    try testing.expect(eligible(env, .{}));
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const scope = try CompileScope.begin(arena.allocator(), env);
    defer scope.restore(env);
    const ctx = compile_context(arena.allocator(), env);
    const layout = try infer_layout(ctx);
    try testing.expectEqual(kind, try ir.WordKind.from_bits(layout.total_bits));
    var compiler: Compiler(kind.word()) = .{ .ctx = ctx, .layout = layout };
    const plan = try compiler.compile();
    try testing.expect(plan.init_ops != null or plan.init_product != null);
    try testing.expectEqual(grid_cells, plan.pop_grid_cells.len);
    if (mixed) {
        try testing.expect(plan.bit_rules.len > 0 and plan.delta_rules.len > 0);
        var seen_pick = false;
        var seen_hunger = false;
        for (plan.bit_rules.action_ids[0..plan.bit_rules.len]) |aid| {
            const name = ctx.env.name_text(ctx.env.actions.items[aid].name);
            if (std.mem.eql(u8, name, "Pick")) seen_pick = true;
            if (std.mem.eql(u8, name, "Hunger")) seen_hunger = true;
        }
        try testing.expect(seen_pick);
        try testing.expect(seen_hunger);
    }
    if (comptime std.mem.eql(u8, model_name, "Commit")) {
        try testing.expect(plan.bit_rules.len > 0 and plan.det_actions.len == 0);
    }
    if (comptime std.mem.eql(u8, model_name, "GameOfLife")) {
        try testing.expect(plan.init_product != null and plan.init_ops == null);
    }
    assert(plan.total_bits == layout.total_bits);
    assert(plan.required_assignments == layout.required());
}

test "packed plans use SIMD rules, delta rules, pop grids, and wide words" {
    try check_plan(models ++ "Commit", "Commit", .w32, 0, false);
    try check_plan(models ++ "Philosophers", "Philosophers", .w64, 0, true);
    try check_plan(models ++ "GameOfLife", "GameOfLife", .w32, 16, false);
    try check_plan(models ++ "Queue", "Queue", .w64, 0, false);
    try check_plan(models ++ "Pipeline36", "Pipeline36", .w64, 0, false);
    try check_plan(adversarial, "AdvBitpackPopGrid", .w32, 20, false);
    try check_plan(adversarial, "AdvWideDomain", .w512, 0, false);
}

fn run_source(comptime source: []const u8, expect_: ?[3]u64) !void {
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module = try parser.parse_module(gpa, &strings, &store, source);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, "INIT Init\nNEXT Next\n", &cfg);
    defer cfg.deinit(gpa);
    var env: eval.ModelEnv = undefined;
    try eval.ModelEnv.init_in_place(&env, gpa, &strings, &store, module, &cfg);
    defer env.deinit();
    var result: types.CheckResult = .{ .generated = 7 };
    defer result.deinit(gpa);
    const accepted = try try_run_bitpack(gpa, &env, .{}, &result, null);
    try testing.expectEqual(expect_ != null, accepted);
    if (expect_) |counts| {
        try testing.expectEqual(counts[0], result.generated);
        try testing.expectEqual(counts[1], result.distinct);
        try testing.expectEqual(counts[2], result.depth);
    } else try testing.expectEqual(@as(u64, 7), result.generated);
    assert(env.init_preds.items.len == 1);
    assert(env.actions.items.len > 0);
}

test "initial guards require a prior logical assignment, including zero-width variables" {
    const base =
        "---- MODULE InitGuard ----\n" ++
        "EXTENDS Naturals\n" ++
        "VARIABLE x\n";
    const tail = "Next == UNCHANGED x\n====\n";
    try run_source(base ++ "Init == x = 1 /\\ x > 0\n" ++ tail, .{ 2, 1, 1 });
    try run_source(base ++ "Init == x > 0 /\\ x = 1\n" ++ tail, null);
}

test "constraint-rejected successor still triggers invariant fallback" {
    try check_plan(adversarial, "AdvConstraintInv", .w32, 0, false);
    try fixture_run(adversarial, "AdvConstraintInv", null, false);
}

test "disjunctive and existential goals enumerate every solution before assignment completes" {
    const source =
        \\---- MODULE ChoiceGoals ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == /\ (x = 0 \/ y = 0)
        \\        /\ \E i \in 1..2 : i > 0
        \\        /\ x' = x
        \\        /\ y' = y
        \\        /\ (x = 0 \/ y = 0)
        \\====
    ;
    try run_source(source, .{ 5, 1, 1 });
}

test "initial disjunctions can supply the finite domain as well as the states" {
    const source =
        \\---- MODULE ChoiceInit ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == (x = 0) \/ (x = 1)
        \\Next == UNCHANGED x
        \\====
    ;
    try run_source(source, .{ 4, 2, 1 });
}

test "folded intersection guards preserve disjoint successors and subset updates" {
    const source =
        \\---- MODULE BitSetUpdates ----
        \\EXTENDS Naturals
        \\VARIABLES items, flag
        \\Init == items \in SUBSET {1, 2, 3} /\ flag = FALSE
        \\Hit == /\ (items \cap {1, 2}) # {}
        \\       /\ items' = items \ {2}
        \\       /\ flag' = TRUE
        \\Miss == /\ (items \cap {1, 2}) = {}
        \\        /\ items' = items \cup {3}
        \\        /\ UNCHANGED flag
        \\Next == Hit \/ Miss
        \\====
    ;
    try run_source(source, .{ 20, 12, 2 });
}

test "impure invariant declines before executing packed evaluation" {
    try fixture_run(adversarial, "AdvImpureInv", null, false);
}

fn run_compare_cfg(
    comptime source: []const u8,
    comptime cfg_src: []const u8,
    expect_packed: bool,
) !void {
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module = try parser.parse_module(gpa, &strings, &store, source);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, cfg_src, &cfg);
    defer cfg.deinit(gpa);
    var env: eval.ModelEnv = undefined;
    try eval.ModelEnv.init_in_place(&env, gpa, &strings, &store, module, &cfg);
    defer env.deinit();
    var bp: types.CheckResult = .{};
    defer bp.deinit(gpa);
    const accepted = try try_run_bitpack(gpa, &env, .{}, &bp, null);
    try testing.expectEqual(expect_packed, accepted);
    var gen = try general_bfs.run_general_bfs(gpa, &env, .{}, null);
    defer gen.deinit(gpa);
    if (accepted) {
        try testing.expect(bp.used_bitpack);
        try testing.expectEqual(gen.status, bp.status);
        try testing.expectEqual(gen.generated, bp.generated);
        try testing.expectEqual(gen.distinct, bp.distinct);
        try testing.expectEqual(gen.depth, bp.depth);
    }
    assert(env.var_count() > 0);
    assert(env.actions.items.len > 0);
}

test "widened bitpack: override_op, def_over and set-update SUBSET inference match general BFS" {
    const src =
        \\---- MODULE SetFlow ----
        \\EXTENDS FiniteSets
        \\a <: b == a
        \\CONSTANT values
        \\VARIABLES sender, medium, receiver
        \\MC_values == {"v0", "v1", "v2"}
        \\Helper(x) == x \in sender
        \\FastHelper(x) == x \in sender
        \\Init == sender = values /\ medium = {} <: {STRING} /\ receiver = {} <: {STRING}
        \\Snd == \E x \in sender :
        \\    /\ Helper(x)
        \\    /\ sender' = sender \ {x}
        \\    /\ medium' = medium \cup {x}
        \\    /\ UNCHANGED receiver
        \\Drop == \E x, y \in medium :
        \\    /\ x # y
        \\    /\ medium' = medium \ {x}
        \\    /\ UNCHANGED <<sender, receiver>>
        \\Rcv == \E x \in medium :
        \\    /\ receiver' = receiver \cup {x}
        \\    /\ UNCHANGED <<sender, medium>>
        \\Next == Snd \/ Drop \/ Rcv
        \\Inv == sender # {} \/ medium # {} \/ receiver # {}
        \\====
    ;
    const cfg =
        \\CONSTANT values <- MC_values
        \\CONSTANT Helper <- FastHelper
        \\INIT Init
        \\NEXT Next
        \\INVARIANT Inv
    ;
    try run_compare_cfg(src, cfg, true);
}

test "widened bitpack: implied_actions pass in bitpack and bail cleanly on violation" {
    const ok_src =
        \\---- MODULE ImpActOk ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 3 /\ x' = x + 1) \/ (x = 3 /\ UNCHANGED x)
        \\Monotone == [][x' >= x]_x
        \\====
    ;
    try run_compare_cfg(ok_src, "INIT Init\nNEXT Next\nPROPERTY Monotone\n", true);
    const bad_src =
        \\---- MODULE ImpActBad ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (x < 2 /\ x' = x + 1) \/ (x = 2 /\ x' = 0)
        \\Monotone == [][x' >= x]_x
        \\====
    ;
    try run_compare_cfg(bad_src, "INIT Init\nNEXT Next\nPROPERTY Monotone\n", false);
}

test "widened bitpack: VIEW, SYMMETRY and SYMMETRY+invariant VIEW match general BFS" {
    const view_src =
        \\---- MODULE ViewTest ----
        \\EXTENDS Naturals
        \\VARIABLES x, step
        \\TypeOK == x \in 0..2 /\ step \in 0..4
        \\Init == x = 0 /\ step = 0
        \\Next == x' = (x + 1) % 3 /\ step' = (step + 1) % 5
        \\V == x
        \\VExpr == <<x, x + 1>>
        \\====
    ;
    try run_compare_cfg(view_src, "INIT Init\nNEXT Next\nVIEW V\n", true);
    try run_compare_cfg(view_src, "INIT Init\nNEXT Next\nVIEW VExpr\n", true);

    const sym_src =
        \\---- MODULE SymTest ----
        \\EXTENDS Naturals, TLC
        \\CONSTANT P
        \\VARIABLES state, sent, ticks
        \\TypeOK == ticks \in 0..3
        \\Sym == Permutations(P)
        \\V == ticks
        \\Init == state = [p \in P |-> 0] /\ sent = {} /\ ticks = 0
        \\Step == \E p \in P :
        \\    /\ state[p] < 2
        \\    /\ state' = [state EXCEPT ![p] = @ + 1]
        \\    /\ sent' = sent \cup {p}
        \\    /\ ticks' = IF ticks < 3 THEN ticks + 1 ELSE ticks
        \\Next == Step \/ UNCHANGED <<state, sent, ticks>>
        \\====
    ;
    try run_compare_cfg(
        sym_src,
        "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        true,
    );
    try run_compare_cfg(
        sym_src,
        "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\nSYMMETRY Sym\nVIEW V\n",
        true,
    );
}

test "widened bitpack: function of SUBSET, flat records and nondet IF branches match general BFS" {
    const src =
        \\---- MODULE WideShapes ----
        \\EXTENDS Naturals, FiniteSets
        \\Proc == 1..2
        \\M == {"A", "B"}
        \\VARIABLES rcvd, sent, lock, waitSet
        \\TypeOK ==
        \\    /\ sent \in SUBSET (Proc \X M)
        \\    /\ rcvd \in [Proc -> SUBSET (Proc \X M)]
        \\    /\ waitSet \subseteq Proc
        \\Init ==
        \\    /\ sent = {}
        \\    /\ rcvd = [p \in Proc |-> {}]
        \\    /\ lock = [owner |-> 0, busy |-> FALSE]
        \\    /\ waitSet = {1}
        \\Send(p) ==
        \\    /\ sent' = sent \cup {<<p, "A">>}
        \\    /\ rcvd' = [rcvd EXCEPT ![p] = rcvd[p] \cup {<<p, "A">>}]
        \\    /\ lock' = [lock EXCEPT !.owner = p, !.busy = TRUE]
        \\    /\ IF waitSet \cap Proc # {}
        \\       THEN \E w \in waitSet \cap Proc : waitSet' = waitSet \ {w}
        \\       ELSE UNCHANGED waitSet
        \\Reset ==
        \\    /\ lock.busy
        \\    /\ lock' = [owner |-> 0, busy |-> FALSE]
        \\    /\ waitSet' = waitSet \cup {2}
        \\    /\ UNCHANGED <<sent, rcvd>>
        \\Next == (\E p \in Proc : Send(p)) \/ Reset
        \\Inv == \A p \in Proc : rcvd[p] \subseteq sent
        \\====
    ;
    try run_compare_cfg(src, "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n", true);
}

test "bitpack inference bails fast on huge filtered powerset in unused TypeOK" {
    const src =
        \\---- MODULE HugeTypeOK ----
        \\EXTENDS Naturals
        \\Vertices == [nodes : SUBSET (1..4), succ : 1..5, dead : BOOLEAN]
        \\Partitions == {P \in SUBSET Vertices : P = {}}
        \\VARIABLE partition
        \\TypeOK == partition \in Partitions
        \\Init == partition = {}
        \\Next == UNCHANGED partition
        \\====
    ;
    try run_compare_cfg(src, "INIT Init\nNEXT Next\n", false);
}

test "column symmetry: large groups canonicalize exactly by sorting, relations fall back" {
    // |P| = 6 has 720 permutations, above the enumerated path's `max_sym_perms = 256`: an accepted
    // run with counts equal to the general tier can only come from the column canonicalizer.
    const commit_src =
        \\---- MODULE ColCommit ----
        \\EXTENDS TLC
        \\CONSTANT P
        \\VARIABLES st, prepared, msgs
        \\Sym == Permutations(P)
        \\Init == st = [p \in P |-> "w"] /\ prepared = {} /\ msgs = {}
        \\Prepare(p) == /\ st[p] = "w"
        \\               /\ st' = [st EXCEPT ![p] = "p"]
        \\               /\ msgs' = msgs \cup {[kind |-> "prep", from |-> p]}
        \\               /\ UNCHANGED prepared
        \\Recv(p) == /\ [kind |-> "prep", from |-> p] \in msgs
        \\           /\ prepared' = prepared \cup {p}
        \\           /\ UNCHANGED <<st, msgs>>
        \\Next == \E p \in P : Prepare(p) \/ Recv(p)
        \\====
    ;
    try run_compare_cfg(
        commit_src,
        "CONSTANT P = {p1, p2, p3, p4, p5, p6}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        true,
    );
    const two_blocks_src =
        \\---- MODULE ColTwo ----
        \\EXTENDS Naturals, TLC
        \\CONSTANTS P, Q
        \\VARIABLES a, b
        \\Sym == Permutations(P) \cup Permutations(Q)
        \\Init == a = {} /\ b = [q \in Q |-> 0]
        \\Next == \/ \E p \in P : a' = a \cup {p} /\ UNCHANGED b
        \\        \/ \E q \in Q : b[q] < 2 /\ b' = [b EXCEPT ![q] = @ + 1] /\ UNCHANGED a
        \\        \/ UNCHANGED <<a, b>>
        \\====
    ;
    try run_compare_cfg(
        two_blocks_src,
        "CONSTANTS P = {p1, p2, p3, p4}\nQ = {q1, q2, q3, q4}\nINIT Init\nNEXT Next\n" ++
            "SYMMETRY Sym\n",
        true,
    );
    // A function P -> P relates two elements: no column form. Six elements exceed the enumerated
    // cap so the tier declines; three elements still use the enumerated canonicalizer.
    const rel_src =
        \\---- MODULE ColRel ----
        \\EXTENDS TLC
        \\CONSTANT P
        \\VARIABLE f
        \\Sym == Permutations(P)
        \\Init == f = [p \in P |-> p]
        \\Step == \E p, q \in P : p # q /\ f[p] = p /\ f[q] = q /\ f' = [f EXCEPT ![p] = q]
        \\Next == Step \/ UNCHANGED f
        \\====
    ;
    try run_compare_cfg(
        rel_src,
        "CONSTANT P = {p1, p2, p3, p4, p5, p6}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        false,
    );
    try run_compare_cfg(
        rel_src,
        "CONSTANT P = {p1, p2, p3}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        true,
    );
}

const RecheckEnv = struct {
    strings: intern.StringPool,
    store: ast.AstStore,
    cfg: ast.CfgSpec,
    env: eval.ModelEnv,

    fn init(self: *RecheckEnv, source: []const u8, cfg_src: []const u8) !void {
        const gpa = testing.allocator;
        assert(source.len > 0);
        assert(cfg_src.len > 0);
        try intern.StringPool.init_in_place(&self.strings, gpa);
        ast.AstStore.init_in_place(&self.store);
        const module = try parser.parse_module(gpa, &self.strings, &self.store, source);
        try cfg_parser.parse(gpa, &self.strings, cfg_src, &self.cfg);
        try eval.ModelEnv.init_in_place(
            &self.env,
            gpa,
            &self.strings,
            &self.store,
            module,
            &self.cfg,
        );
    }

    fn deinit(self: *RecheckEnv) void {
        const gpa = testing.allocator;
        assert(self.env.frozen);
        self.env.deinit();
        self.cfg.deinit(gpa);
        self.store.deinit(gpa);
        self.strings.deinit(gpa);
        assert(gpa.ptr == testing.allocator.ptr);
    }
};

test "packed Stage 2 recheck: edited invariants pass or violate, layout changes miss" {
    const gpa = testing.allocator;
    const src =
        \\---- MODULE TwoCounters ----
        \\EXTENDS Naturals
        \\CONSTANT N
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == \/ x < N /\ x' = x + 1 /\ UNCHANGED y
        \\        \/ y < N /\ y' = y + 1 /\ UNCHANGED x
        \\InvA == x + y <= 2 * N
        \\InvB == x <= N /\ y <= N
        \\InvBad == x + y < 2 * N
        \\====
    ;
    const head = "CONSTANT N = 20\nINIT Init\nNEXT Next\nCHECK_DEADLOCK FALSE\n";
    var base: RecheckEnv = undefined;
    try base.init(src, head ++ "INVARIANT InvA\n");
    defer base.deinit();
    var res: types.CheckResult = .{};
    defer res.deinit(gpa);
    var states: ?PackedStates = null;
    defer if (states) |*st| st.deinit(gpa);
    try testing.expect(try try_run_bitpack_states(gpa, &base.env, .{}, &res, &states));
    try testing.expectEqual(@as(u64, 441), res.distinct);
    try testing.expectEqual(@as(u32, 441), states.?.count);

    const cases = [_]struct { cfg: []const u8, want: PackedRecheck }{
        .{ .cfg = head ++ "INVARIANT InvB\n", .want = .ok },
        .{ .cfg = head ++ "INVARIANT InvA InvBad\n", .want = .violated },
        // N = 21 widens the inferred x/y domains: a different encoding is a clean miss.
        .{ .cfg = "CONSTANT N = 21\nINIT Init\nNEXT Next\nINVARIANT InvB\n", .want = .miss },
    };
    for (cases) |c| {
        var edited: RecheckEnv = undefined;
        try edited.init(src, c.cfg);
        defer edited.deinit();
        const got = try recheck_packed_invariants(gpa, &edited.env, .{}, &states.?, &.{});
        try testing.expectEqual(c.want, got);
    }
    // An invariant already verified on this state space is skipped: only edited ones run.
    var bad: RecheckEnv = undefined;
    try bad.init(src, head ++ "INVARIANT InvA InvBad\n");
    defer bad.deinit();
    const skip_bad: []const []const u8 = &.{"InvBad"};
    const skipped = try recheck_packed_invariants(gpa, &bad.env, .{}, &states.?, skip_bad);
    try testing.expectEqual(PackedRecheck.ok, skipped);
    // The snapshot round-trips through its on-disk tag.
    const tag = packed_tag(states.?.kind);
    const view = packed_view(tag, states.?.bytes, states.?.count, states.?.digest).?;
    try testing.expectEqual(states.?.kind, view.kind);
    try testing.expect(packed_view(tag, states.?.bytes, states.?.count + 1, view.digest) == null);
}

test "bitpack symmetry bails cleanly on integer, string, and non-bijective symmetries" {
    const int_sym =
        \\---- MODULE IntSym ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\TypeOK == x \in 1..2
        \\Sym == Permutations({1, 2})
        \\Init == x \in 1..2
        \\Next == x' = 3 - x
        \\====
    ;
    try run_compare_cfg(int_sym, "INIT Init\nNEXT Next\nSYMMETRY Sym\n", false);

    const str_rec_sym =
        \\---- MODULE StrRecSym ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE r
        \\TypeOK == r \in [a : 0..1, b : 0..1]
        \\Sym == Permutations({"a", "b"})
        \\Init == r \in [a : 0..1, b : 0..1]
        \\Next == UNCHANGED r
        \\====
    ;
    try run_compare_cfg(str_rec_sym, "INIT Init\nNEXT Next\nSYMMETRY Sym\n", false);

    const non_bij =
        \\---- MODULE NonBijSym ----
        \\CONSTANT P
        \\VARIABLE x
        \\Sym == {[p \in P |-> CHOOSE q \in P : TRUE]}
        \\Init == x \in P
        \\Next == UNCHANGED x
        \\====
    ;
    try run_compare_cfg(
        non_bij,
        "CONSTANT P = {p1, p2}\nINIT Init\nNEXT Next\nSYMMETRY Sym\n",
        false,
    );
}

fn count_except_actions(comptime source: []const u8, comptime cfg_src: []const u8) ![2]usize {
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module = try parser.parse_module(gpa, &strings, &store, source);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, cfg_src, &cfg);
    defer cfg.deinit(gpa);
    var env: eval.ModelEnv = undefined;
    try eval.ModelEnv.init_in_place(&env, gpa, &strings, &store, module, &cfg);
    defer env.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const scope = try CompileScope.begin(arena.allocator(), &env);
    defer scope.restore(&env);
    const ctx = compile_context(arena.allocator(), &env);
    const layout = try infer_layout(ctx);
    assert(layout.total_bits < 64);
    var compiler: Compiler(u64) = .{ .ctx = ctx, .layout = layout };
    const plan = try compiler.compile();
    var attached: usize = 0;
    for (plan.det_actions) |a| {
        if (a.except_inv_mask != 0) attached += 1;
    }
    assert(plan.total_bits == layout.total_bits);
    return .{ plan.except_invs.len, attached };
}

test "incremental EXCEPT invariant compiles, passes, catches violations, and falls back soundly" {
    const pass_src =
        \\---- MODULE ExceptPass ----
        \\EXTENDS Naturals
        \\VARIABLES f, idx
        \\TypeOK == f \in [1..5 -> 0..4] /\ idx \in 1..5
        \\Init == f = [q \in 1..5 |-> 0] /\ idx = 1
        \\Step ==
        \\    /\ f[idx] < 2
        \\    /\ f' = [f EXCEPT ![idx] = @ + 1]
        \\    /\ idx' = IF idx < 5 THEN idx + 1 ELSE 1
        \\Next == Step \/ UNCHANGED <<f, idx>>
        \\Inv == \A q \in 1..5 : f[q] < 4
        \\====
    ;
    const cfg_inv = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    const pass_counts = try count_except_actions(pass_src, cfg_inv);
    try testing.expect(pass_counts[0] > 0);
    try testing.expect(pass_counts[1] > 0);
    try run_compare_cfg(pass_src, cfg_inv, true);

    const viol_src =
        \\---- MODULE ExceptViol ----
        \\EXTENDS Naturals
        \\VARIABLES f, idx
        \\TypeOK == f \in [1..5 -> 0..5] /\ idx \in 1..5
        \\Init == f = [q \in 1..5 |-> 0] /\ idx = 1
        \\Next ==
        \\    /\ f[idx] < 5
        \\    /\ f' = [f EXCEPT ![idx] = @ + 1]
        \\    /\ idx' = IF idx < 5 THEN idx + 1 ELSE 1
        \\Inv == \A q \in 1..5 : f[q] < 4
        \\====
    ;
    const viol_counts = try count_except_actions(viol_src, cfg_inv);
    try testing.expect(viol_counts[0] > 0 and viol_counts[1] > 0);
    try run_compare_cfg(viol_src, cfg_inv, false);

    const init_viol =
        \\---- MODULE ExceptInitViol ----
        \\EXTENDS Naturals
        \\VARIABLES f, idx
        \\TypeOK == f \in [1..5 -> 0..5] /\ idx \in 1..5
        \\Init == f = [q \in 1..5 |-> IF q = 3 THEN 5 ELSE 0] /\ idx = 1
        \\Next == UNCHANGED <<f, idx>>
        \\Inv == \A q \in 1..5 : f[q] < 4
        \\====
    ;
    try run_compare_cfg(init_viol, cfg_inv, false);

    const sub_dom =
        \\---- MODULE ExceptSubDom ----
        \\EXTENDS Naturals
        \\VARIABLES f, idx
        \\TypeOK == f \in [1..5 -> 0..5] /\ idx \in 4..5
        \\Init == f = [q \in 1..5 |-> 0] /\ idx = 4
        \\Next ==
        \\    /\ f' = [f EXCEPT ![idx] = 5]
        \\    /\ idx' = IF idx = 4 THEN 5 ELSE 4
        \\Inv == \A q \in 1..3 : f[q] < 4
        \\====
    ;
    const sub_counts = try count_except_actions(sub_dom, cfg_inv);
    try testing.expect(sub_counts[0] > 0 and sub_counts[1] > 0);
    try run_compare_cfg(sub_dom, cfg_inv, true);

    const alias_src =
        \\---- MODULE ExceptAlias ----
        \\EXTENDS Naturals
        \\VARIABLES f, idx
        \\TypeOK == f \in [1..5 -> 0..3] /\ idx \in 1..4
        \\Init == f = [q \in 1..5 |-> 0] /\ idx = 1
        \\Next ==
        \\    /\ f' = [f EXCEPT ![idx] = 2]
        \\    /\ idx' = IF idx < 4 THEN idx + 1 ELSE 1
        \\Inv == \A q \in 1..4 : f[q] <= f[q + 1]
        \\====
    ;
    const alias_counts = try count_except_actions(alias_src, cfg_inv);
    try testing.expectEqual(@as(usize, 0), alias_counts[1]);
    try run_compare_cfg(alias_src, cfg_inv, false);

    const other_src =
        \\---- MODULE ExceptOther ----
        \\EXTENDS Naturals
        \\VARIABLES f, idx, limit
        \\TypeOK == f \in [1..5 -> 0..3] /\ idx \in 1..5 /\ limit \in 0..3
        \\Init == f = [q \in 1..5 |-> 1] /\ idx = 1 /\ limit = 2
        \\Next ==
        \\    /\ limit > 0
        \\    /\ f' = [f EXCEPT ![idx] = 0]
        \\    /\ limit' = limit - 1
        \\    /\ idx' = IF idx < 5 THEN idx + 1 ELSE 1
        \\Inv == \A q \in 1..5 : f[q] <= limit
        \\====
    ;
    const other_counts = try count_except_actions(other_src, cfg_inv);
    try testing.expectEqual(@as(usize, 0), other_counts[1]);
    try run_compare_cfg(other_src, cfg_inv, false);

    const dyn_src =
        \\---- MODULE ExceptDynDom ----
        \\EXTENDS Naturals
        \\VARIABLES f, S, idx
        \\TypeOK == f \in [1..4 -> 0..5] /\ S \subseteq 1..4 /\ idx \in 1..4
        \\Init == f = [q \in 1..4 |-> IF q = 4 THEN 5 ELSE 0] /\ S = {1, 2} /\ idx = 1
        \\Next ==
        \\    /\ f' = [f EXCEPT ![idx] = 1]
        \\    /\ S' = S \cup {4}
        \\    /\ idx' = idx
        \\Inv == \A q \in S : f[q] < 4
        \\====
    ;
    try run_compare_cfg(dyn_src, cfg_inv, false);
}

test "FastGuards compiles compact scalar preconditions on Pipeline36" {
    var fixture: Fixture = undefined;
    try fixture.load(models ++ "Pipeline36", "Pipeline36");
    defer fixture.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const scope = try CompileScope.begin(arena.allocator(), &fixture.env);
    defer scope.restore(&fixture.env);
    const ctx = compile_context(arena.allocator(), &fixture.env);
    const layout = try infer_layout(ctx);
    var compiler: Compiler(u64) = .{ .ctx = ctx, .layout = layout };
    const plan = try compiler.compile();
    try testing.expect(plan.delta_guards.len == plan.delta_rules.len);
    try testing.expect(plan.delta_guards.compact.len > 0);
    for (plan.delta_guards.ranges) |r| try testing.expect(!r.has_slow);
    try testing.expect(plan.det_guards.len == plan.det_actions.len);
}

test "FastGuards compiles inline delta and det scalar preconditions without slow guards" {
    const src =
        \\---- MODULE FastGuardInline ----
        \\EXTENDS Naturals
        \\VARIABLES x, y, mode
        \\TypeOK == x \in 0..4 /\ y \in 0..4 /\ mode \in {"a", "b", "c"}
        \\Init == x = 0 /\ y = 2 /\ mode = "a"
        \\Inc == x < y /\ mode \in {"a", "b"} /\ x' = x + 1 /\ UNCHANGED <<y, mode>>
        \\Swap == x >= 1 /\ mode = "a" /\ mode' = "b" /\ UNCHANGED <<x, y>>
        \\Next == Inc \/ Swap \/ UNCHANGED <<x, y, mode>>
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    const gpa = testing.allocator;
    var strings: intern.StringPool = undefined;
    try intern.StringPool.init_in_place(&strings, gpa);
    defer strings.deinit(gpa);
    var store: ast.AstStore = undefined;
    ast.AstStore.init_in_place(&store);
    defer store.deinit(gpa);
    const module = try parser.parse_module(gpa, &strings, &store, src);
    var cfg: ast.CfgSpec = undefined;
    try cfg_parser.parse(gpa, &strings, cfg_src, &cfg);
    defer cfg.deinit(gpa);
    var env: eval.ModelEnv = undefined;
    try eval.ModelEnv.init_in_place(&env, gpa, &strings, &store, module, &cfg);
    defer env.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const scope = try CompileScope.begin(arena.allocator(), &env);
    defer scope.restore(&env);
    const ctx = compile_context(arena.allocator(), &env);
    const layout = try infer_layout(ctx);
    var compiler: Compiler(u32) = .{ .ctx = ctx, .layout = layout };
    const plan = try compiler.compile();
    try testing.expect(plan.delta_guards.len == plan.delta_rules.len);
    try testing.expect(plan.delta_guards.compact.len > 0);
    for (plan.delta_guards.ranges) |r| try testing.expect(!r.has_slow);
    try run_compare_cfg(src, cfg_src, true);
}

test "wave30: tuple indexing, set_filter init, compound prime, and guarded_inv flatten" {
    const src =
        \\---- MODULE W30Bitpack ----
        \\EXTENDS Naturals
        \\VARIABLES c, pc
        \\Can == [a : 0..20, b : 0..20]
        \\Sum == c.a + c.b
        \\PairLt(p, q) == p[1] < q[1] \/ (p[1] = q[1] /\ p[2] < q[2])
        \\Init == c \in {x \in Can : x.a + x.b \in 1..20} /\ pc \in [1..2 -> {"go", "done"}]
        \\Step ==
        \\    /\ Sum > 1
        \\    /\ c.a >= 1
        \\    /\ c' = [c EXCEPT !.a = @ - 1]
        \\    /\ pc' = [pc EXCEPT ![1] = IF PairLt(<<c.a, 1>>, <<c.b, 2>>) THEN "go" ELSE "done"]
        \\Done == Sum = 1 /\ UNCHANGED <<c, pc>>
        \\StepB ==
        \\    /\ Sum > 1
        \\    /\ c.b >= 1
        \\    /\ c' = [c EXCEPT !.b = @ - 1]
        \\    /\ UNCHANGED pc
        \\Next == Step \/ StepB \/ Done
        \\TypeOK == c \in Can /\ pc \in [1..2 -> {"go", "done"}]
        \\Inv == \A i \in 1..2 :
        \\    /\ (pc[i] = "done") => Sum >= 1
        \\    /\ (pc[i] = "go") => PairLt(<<0, 0>>, <<c.a + 1, i>>)
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Inv\n";
    try run_compare_cfg(src, cfg_src, true);
}
