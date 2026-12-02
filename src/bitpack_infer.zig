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

const Allocator = std.mem.Allocator;
const Error = ir.Bail || error{OutOfMemory};
const Id = value.ValueId;
const none = ast.invalid_id;
const max_items = 512;
const max_work = 1 << 18;

const Term = struct {
    node: ast.NodeId,
    env: u32,

    fn with(self: Term, id: ast.NodeId) Term {
        assert(self.env != none);
        assert(id != none);
        return .{ .node = id, .env = self.env };
    }
};

const Domain = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
    function: struct { keys: []const Id, elem: Scalar },
    sequence: struct { elem: Scalar, capacity: u16 },
};

const Scalar = union(enum) {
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

    fn max_code(self: Scalar) u64 {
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

    fn field(self: Scalar, offset: u16, slot: u6) ir.Field {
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

const Variable = struct {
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

const Hint = struct {
    domain: ?Domain = null,
    sequence_elem: ?Scalar = null,
    length: ?u16 = null,
    lo: i32 = std.math.maxInt(i32),
    hi: i32 = std.math.minInt(i32),
    bool_seen: bool = false,
    enums: std.ArrayList(Id) = .empty,

    fn finish(self: Hint) Error!Domain {
        assert(self.enums.items.len <= max_items);
        if (self.length) |len| assert(len <= 512);
        if (self.domain) |domain| return domain;
        if (self.sequence_elem) |elem| return .{
            .sequence = .{ .elem = elem, .capacity = self.length orelse 6 },
        };
        if (self.bool_seen and self.lo > self.hi and self.enums.items.len == 0) return .boolean;
        if (self.bool_seen) return error.Bail;
        if (self.lo <= self.hi and self.enums.items.len == 0) {
            return .{ .integer = .{ .lo = self.lo, .hi = self.hi } };
        }
        if (self.lo > self.hi and self.enums.items.len > 0) {
            return .{ .enumeration = self.enums.items };
        }
        return error.Bail;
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
        const pred: eval.Pred = .{ .name = none, .node = t.node, .env = t.env };
        return self.env.eval_value(pred, null, null) catch |err| switch (err) {
            error.EvalFailed => null,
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

    fn expand_name(
        self: Context,
        t: Term,
        name: ast.StrId,
        alias: ast.StrId,
        args_r: ast.RangeSlice,
    ) Error!?Term {
        if (alias != none) return error.Bail;
        assert(t.env < self.env.cells.items.len);
        if (self.lookup(t, name)) |index| {
            const c = self.env.cells.items[index];
            return switch (c.kind) {
                .thunk => if (args_r.len == 0) .{ .node = c.a, .env = c.b } else error.Bail,
                .let_val, .op_let => self.bind_def(c.a, c.b, t, args_r),
                .val => null,
                else => error.Bail,
            };
        }
        const scope = self.env.scopes.items[self.env.cells.items[t.env].scope];
        if (scope.inst != none) return error.Bail;
        const sym = self.env.mod_syms.items[scope.module].get(name) orelse return null;
        if (sym.kind != .def) return null;
        if (sym.scope != none) return error.Bail;
        assert(sym.id < self.store.defs.items.len);
        return self.bind_def(sym.id, scope.root, t, args_r);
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
        const name = switch (n) {
            .ident => |x| if (x.module_alias == none) x.name else return null,
            .apply => |x| if (x.module_alias == none and x.args.len == 0)
                x.op_name
            else
                return null,
            else => return null,
        };
        if (self.lookup(t, name) != null) return null;
        const scope = self.env.scopes.items[self.env.cells.items[t.env].scope];
        if (scope.inst != none) return null;
        const sym = self.env.mod_syms.items[scope.module].get(name) orelse return null;
        if (sym.kind != .variable) return null;
        const index = self.env.var_index.get(name) orelse return null;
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
        if (!p.enumerable(id)) return error.Bail;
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
    const e = ctx.env.pool.get(id);
    if (kind == .subseteq or e.tag == .subset) {
        hint.domain = .{ .subset = try ctx.elements(if (kind == .subseteq) id else e.a, 64) };
        return;
    }
    switch (e.tag) {
        .fcn_set => hint.domain = .{ .function = .{
            .keys = try ctx.elements(e.a, max_items),
            .elem = try scalar_domain(ctx, e.b),
        } },
        .seq_set => hint.sequence_elem = try scalar_domain(ctx, e.a),
        else => {
            const scalar = try scalar_domain(ctx, id);
            hint.domain = switch (scalar) {
                .boolean => .boolean,
                .integer => |r| .{ .integer = r },
                .enumeration => |xs| .{ .enumeration = xs },
                .subset => unreachable,
            };
        },
    }
    assert(hint.domain != null or hint.sequence_elem != null);
}

fn literal_hint(ctx: Context, hint: *Hint, id: Id) Error!void {
    assert(hint.enums.items.len <= max_items);
    assert(id != none);
    if (hint.domain != null) return;
    const e = ctx.env.pool.get(id);
    switch (e.tag) {
        .bool_v => hint.bool_seen = true,
        .int_v => {
            const v = std.math.cast(i32, e.i) orelse return error.Bail;
            hint.lo = @min(hint.lo, v);
            hint.hi = @max(hint.hi, v);
            assert(hint.lo <= hint.hi);
        },
        .str_v, .model_v => {
            if (try ctx.find(hint.enums.items, id) != null) return;
            if (hint.enums.items.len == max_items) return error.Bail;
            try hint.enums.append(ctx.gpa, id);
        },
        else => {},
    }
}

fn collect_hint(ctx: Context, hints: []Hint, t: Term, is_action: bool) Error!void {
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
            const index = ctx.variable(expanded) orelse return;
            const id = (try ctx.constant(rhs)) orelse return;
            if (ctx.env.pool.tag(id) == .int_v) try literal_hint(ctx, &hints[index], id);
        },
        .eq, .in_set, .subseteq => {
            const index = (try ctx.target(lhs, !is_action)) orelse return;
            if (kind == .eq) return assignment_hint(ctx, &hints[index], rhs);
            const id = (try ctx.constant(rhs)) orelse return;
            membership_hint(ctx, &hints[index], kind, id) catch |err| switch (err) {
                error.Bail => {},
                error.OutOfMemory => return err,
            };
        },
        else => {},
    }
}

fn assignment_hint(ctx: Context, hint: *Hint, rhs: Term) Error!void {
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
        if (n == .if_expr) {
            try work.append(ctx.gpa, t.with(n.if_expr.else_br));
            try work.append(ctx.gpa, t.with(n.if_expr.then_br));
        }
    }
    assert(visits > 0);
}

fn builtin_call(ctx: Context, t: Term) ?stdlib.Fn {
    const n = ctx.expr(t);
    if (n != .apply or n.apply.module_alias != none) return null;
    const name = n.apply.op_name;
    if (ctx.lookup(t, name) != null) return null;
    const sc = ctx.env.scopes.items[ctx.env.cells.items[t.env].scope];
    if (ctx.env.mod_syms.items[sc.module].get(name)) |sym| {
        if (sym.kind != .builtin) return null;
        assert(sym.id < stdlib.table.len);
        return stdlib.table[sym.id].info.id;
    }
    const info = stdlib.find(ctx.env.strings.get(name)) orelse return null;
    if (info.arity != n.apply.args.len) return null;
    assert(name < ctx.env.strings.count());
    return info.id;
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

fn infer_pred(ctx: Context, hints: []Hint, root: Term, is_action: bool) Error!void {
    assert(hints.len == ctx.env.var_count());
    assert(root.node < ctx.store.nodes.items.len);
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root);
    var visits: u32 = 0;
    while (work.pop()) |term| {
        visits += 1;
        if (visits > max_work) return error.Bail;
        const t = try ctx.expand(term);
        const n = ctx.expr(t);
        if (n == .op) switch (n.op.kind) {
            .and_op, .conj_list, .or_op, .disj_list => {
                const args = ctx.args(n.op.args);
                var i = args.len;
                while (i > 0) {
                    i -= 1;
                    try work.append(ctx.gpa, t.with(args[i]));
                }
                continue;
            },
            else => {},
        };
        if (n == .if_expr) {
            try work.append(ctx.gpa, t.with(n.if_expr.else_br));
            try work.append(ctx.gpa, t.with(n.if_expr.then_br));
            continue;
        }
        if (n == .quant) {
            const q = n.quant;
            const terms = bound_terms(ctx, t.with(q.body), q.bounds) catch |err| switch (err) {
                error.Bail => continue,
                error.OutOfMemory => return err,
            };
            var i = terms.len;
            while (i > 0) {
                i -= 1;
                try work.append(ctx.gpa, terms[i]);
            }
            continue;
        }
        try collect_hint(ctx, hints, t, is_action);
    }
    assert(visits > 0);
}

fn infer_layout(ctx: Context) Error!StateLayout {
    const num = ctx.env.var_count();
    assert(num > 0);
    assert(num <= 64);
    var hints: [64]Hint = @splat(.{});
    const env = ctx.env;
    if (env.strings.lookup("TypeOK")) |name| {
        if (env.mod_syms.items[env.root_module].get(name)) |sym| {
            if (sym.kind == .def and sym.scope == none) {
                const def = ctx.store.defs.items[sym.id];
                if (def.params.len == 0 and def.body != none and def.inst_id == none) {
                    try infer_pred(ctx, hints[0..num], .{
                        .node = def.body,
                        .env = env.root_env(),
                    }, false);
                }
            }
        }
    }
    inline for (.{ env.invariants.items, env.constraints.items, env.init_preds.items }) |preds| {
        for (preds) |p| {
            try infer_pred(ctx, hints[0..num], .{ .node = p.node, .env = p.env }, false);
        }
    }
    for (env.actions.items) |a| {
        try infer_pred(ctx, hints[0..num], .{ .node = a.node, .env = a.env }, true);
    }
    const vars = try ctx.gpa.alloc(Variable, num);
    var offset: u32 = 0;
    for (vars, hints[0..num], 0..) |*v, hint, i| {
        const d = try hint.finish();
        const slot: u6 = @intCast(i);
        const width: u32 = switch (d) {
            .function => |f| @as(u32, f.elem.field(0, slot).width) * @as(u32, @intCast(f.keys.len)),
            .sequence => |s| @as(u32, s.elem.field(0, slot).width) * s.capacity +
                @as(u32, 16 - @clz(s.capacity)),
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

        const ExprTask = union(enum) {
            expression: struct { term: Term, want: Scalar },
            emit: Op,
            junction: Junction,
            junction_guard: Junction,
            patch: u32,
            after_if: struct { yes: Term, no: Term, want: Scalar },
            after_yes: struct { no: Term, want: Scalar, guard: u32 },
        };

        const Junction = struct {
            terms: []const Term,
            is_all: bool,
            exits: *std.ArrayList(u32),
        };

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
        inv_fast: std.ArrayList(?ir.FastPred(Word)) = .empty,
        constraints_fast: ?ir.FastPred(Word) = null,
        pattern_masks: std.ArrayList(Word) = .empty,
        pattern_values: std.ArrayList(Word) = .empty,
        action_masks: std.ArrayList(Word) = .empty,
        action_values: std.ArrayList(Word) = .empty,
        inv_indices: std.ArrayList(u32) = .empty,
        action_invs: std.ArrayList(ast.RangeSlice) = .empty,
        reads: u64 = 0,
        assigned: u64 = 0,
        writes: u64 = 0,
        initial: bool = false,
        at_type: ?Scalar = null,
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
            }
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
            var source: ir.StateSource = if (self.initial) .next else .current;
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
            if (read.source == .next and self.assigned & bit == 0) return error.Bail;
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

        fn expr_node(self: *Self, term: Term, want: Scalar) Error!void {
            const ctx = self.ctx;
            const t = try ctx.expand(term);
            if (try self.read_ref(t)) |read| return self.scalar_read(read, want);
            const n = ctx.expr(t);
            if (n == .at_val) {
                const have = self.at_type orelse return error.Bail;
                if (!try scalar_compatible(ctx, have, want)) return error.Bail;
                return self.emit(.at);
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
                .if_expr => |b| try self.expr_if(t, b, want),
                .quant => |q| {
                    if (want != .boolean) return error.Bail;
                    const terms = try bound_terms(ctx, t.with(q.body), q.bounds);
                    try self.junction(terms, q.is_forall);
                },
                else => return error.Bail,
            }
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

        fn shape(self: *Self, term: Term) Error!?Scalar {
            const t = try self.ctx.expand(term);
            if (try self.read_ref(t)) |read| {
                return Scalar.from(self.layout.variables[read.index].domain) catch null;
            }
            const n = self.ctx.expr(t);
            switch (n) {
                .op => |o| return switch (o.kind) {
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
                },
                .quant, .bool_lit => return .boolean,
                .int_lit => return int_type,
                .at_val => return self.at_type,
                .fcn_apply => |a| {
                    const read = (try self.read_ref(t.with(a.fcn))) orelse return null;
                    assert(read.index < self.layout.variables.len);
                    return switch (self.layout.variables[read.index].domain) {
                        .function => |f| f.elem,
                        .sequence => |s| s.elem,
                        else => null,
                    };
                },
                .apply => switch (builtin_call(self.ctx, t) orelse {
                    return if (self.sum_definition(t)) int_type else null;
                }) {
                    .len, .cardinality => return int_type,
                    .head => {
                        const r = (try self.seq_ref(t.with(self.ctx.args(n.apply.args)[0]))) orelse
                            return null;
                        return self.layout.variables[r.index].domain.sequence.elem;
                    },
                    else => return null,
                },
                else => return null,
            }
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
            const call = builtin_call(self.ctx, t) orelse return self.expr_sum(t, want);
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
            if (kind == .subseteq) return error.Bail;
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

        fn fold_rule(self: *Self, action_id: u32) Error!bool {
            assert(self.assigned == self.layout.required());
            assert(!self.initial);
            if (self.inv_reads.items.len > 64) return false;
            var inv_mask: u64 = 0;
            for (self.inv_reads.items, 0..) |reads, i| {
                if (reads & self.writes != 0) inv_mask |= var_bit(@intCast(i));
            }
            const rule: Rule = .{
                .guard_mask = Ops.zero,
                .guard_val = Ops.zero,
                .write_keep = Ops.low_mask(self.layout.total_bits),
                .write_set = Ops.zero,
                .check_inv_mask = inv_mask,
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
            const rule_start = self.rules.items.len;
            if (!try self.fold_expand(action.rule, action.tests.items)) return false;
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

        const Goal = union(enum) {
            term: Term,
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

        const Branch = struct { term: Term, selection: ?Selection = null };
        const Selection = struct { index: u6, element: u6 };

        fn goal_push(self: *Self, goal: Goal) Error!void {
            if (self.goals.items.len >= max_work) return error.Bail;
            try self.goals.append(self.ctx.gpa, goal);
            assert(self.goals.items.len > 0);
            assert(self.goals.items.len <= max_work);
        }

        fn action_body(self: *Self, roots: []const Term) Error!void {
            assert(self.goals.items.len == 0);
            assert(self.loops == 0);
            var i = roots.len;
            while (i > 0) {
                i -= 1;
                try self.goal_push(.{ .term = roots[i] });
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

        fn goal_step(self: *Self, goal: Goal) Error!void {
            assert(self.assigned & ~self.layout.required() == 0);
            switch (goal) {
                .term => |t| try self.compile_goal(t),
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
                                return self.choose_assignment(i, t.with(args[1]), n.op.kind);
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

        fn goal_quant(self: *Self, t: Term, quant: @FieldType(ast.Expr, "quant")) Error!void {
            assert(self.assigned != self.layout.required());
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
            if (n == .if_expr and (v.domain == .sequence or v.domain == .function)) {
                return self.goal_if(t, n.if_expr, index);
            }
            switch (v.domain) {
                .function => try self.function_assignment(index, t),
                .sequence => try self.sequence_assignment(index, t),
                else => {
                    const scalar = try Scalar.from(v.domain);
                    try self.compile_expr(t, scalar);
                    try self.emit(.{ .assign_field = scalar.field(v.offset, index) });
                },
            }
            try self.mark_write(index);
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
            rhs: Term,
            kind: ast.OpKind,
        ) Error!void {
            assert(self.assigned & var_bit(index) == 0);
            assert(index < self.layout.variables.len);
            const ctx = self.ctx;
            const v = self.layout.variables[index];
            assert(kind == .in_set or kind == .subseteq);
            const bound = (try ctx.constant(rhs)) orelse return error.Bail;
            const set = if (kind == .subseteq) set: {
                if (v.domain != .subset) return error.Bail;
                break :set ctx.env.pool.mk_subset(bound) catch |err| return eval_error(err);
            } else bound;
            const e = ctx.env.pool.get(set);
            if (v.domain == .function) {
                if (e.tag != .fcn_set) return error.Bail;
                const f = v.domain.function;
                const keys = try ctx.elements(e.a, max_items);
                if (!try ctx.equal_items(f.keys, keys)) return error.Bail;
                const codes = try self.choice_codes(f.elem, e.b);
                const spec = self.functions.items[v.layout];
                for (0..spec.count) |i| {
                    try self.open_choice(codes, entry_field(spec.first, @intCast(i)));
                }
            } else {
                const s = try Scalar.from(v.domain);
                try self.open_choice(try self.choice_codes(s, set), s.field(v.offset, index));
            }
            try self.mark_write(index);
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
            if (branch.selection) |sel| {
                const v = self.layout.variables[sel.index];
                assert(v.domain == .subset);
                const scalar = try Scalar.from(v.domain);
                assert(sel.element < scalar.subset.len);
                try self.scalar_read(.{ .index = sel.index, .source = .current }, scalar);
                try self.emit(.{ .push = var_bit(sel.element) });
                try self.emit(.set_inter);
                try self.emit(.{ .push = 0 });
                try self.emit(.eq);
                try self.emit(.bool_not);
                try self.emit(.guard_bail_if_false);
            }
            try self.action_body(&.{branch.term});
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
                for (ops[1..]) |op| {
                    if (op != .mark_assigned and op != .emit_state) return action;
                }
                action.pop_grid = ops[0].bool_pop_grid;
                if (Word == u32 or Word == u64) {
                    action.pop_blocks = try self.pack_grid(action.pop_grid.?);
                }
                return action;
            }
            var stack: FoldStack = .empty;
            defer stack.deinit(self.ctx.gpa);
            var pattern: Pattern = .{};
            for (ops, 0..) |op, i| {
                switch (op) {
                    .push, .read_field, .eq, .set_inter, .set_bit_test, .bool_not, .int_cmp => {
                        if (!try self.fold_value(op, &stack, null)) break;
                    },
                    .seq_len => |read| {
                        if (read.source != .current) break;
                        const seq = self.sequences.items[read.layout];
                        var field = seq.len;
                        field.int_base = 0;
                        try stack.append(self.ctx.gpa, .{ .field = field });
                    },
                    .guard_bail_if_false => {
                        if (stack.items.len != 1) break;
                        const comparison = fold_match(stack.pop().?) orelse break;
                        if (comparison.negate and @popCount(comparison.mask) != 1) break;
                        const f = comparison.field;
                        const mask = comparison.mask;
                        const equal = comparison.raw;
                        const raw = if (comparison.negate) equal ^ mask else equal;
                        if (!self.fold_guard(&pattern, f, mask, raw)) break;
                        action.entry = @intCast(i + 1);
                    },
                    else => break,
                }
            }
            if (action.entry != 0) {
                action.guard = @intCast(self.action_masks.items.len);
                try self.action_masks.append(self.ctx.gpa, pattern.guard_mask);
                try self.action_values.append(self.ctx.gpa, pattern.guard_val);
            }
            return action;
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

        fn action_branches(self: *Self, root: Term, action_id: u32) Error!u64 {
            assert(action_id < self.ctx.env.actions.items.len);
            assert(root.node != none);
            const ctx = self.ctx;
            var work: std.ArrayList(Branch) = .empty;
            defer work.deinit(ctx.gpa);
            try work.append(ctx.gpa, .{ .term = root });
            var writes: u64 = 0;
            var visits: u32 = 0;
            while (work.pop()) |branch| {
                visits += 1;
                if (visits > max_work) return error.Bail;
                const t = try ctx.expand(branch.term);
                const n = ctx.expr(t);
                if (n == .op and (n.op.kind == .or_op or n.op.kind == .disj_list)) {
                    const args = ctx.args(n.op.args);
                    var i = args.len;
                    while (i > 0) {
                        i -= 1;
                        try work.append(ctx.gpa, .{
                            .term = t.with(args[i]),
                            .selection = branch.selection,
                        });
                    }
                    continue;
                }
                if (n == .quant and !n.quant.is_forall) {
                    try self.action_exists(t, n.quant, branch.selection, &work);
                    continue;
                }
                const leaf: Branch = .{ .term = t, .selection = branch.selection };
                writes |= try self.add_branch(leaf, action_id);
            }
            assert(visits > 0);
            assert(writes & ~self.layout.required() == 0);
            return writes;
        }

        fn action_exists(
            self: *Self,
            t: Term,
            q: @FieldType(ast.Expr, "quant"),
            selection: ?Selection,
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
                    try work.append(ctx.gpa, .{ .term = xs[i], .selection = selection });
                }
                return;
            }
            if (q.bounds.len != 1 or selection != null) return error.Bail;
            const b = ctx.store.bounds.items[q.bounds.start];
            if (b.set_node == none) return error.Bail;
            const s = (try self.read_ref(t.with(b.set_node))) orelse return error.Bail;
            if (s.source != .current) return error.Bail;
            const d = self.layout.variables[s.index].domain;
            if (d != .subset) return error.Bail;
            var i = d.subset.len;
            while (i > 0) {
                i -= 1;
                const body = try ctx.bind_element(t.with(q.body), b, d.subset[i]);
                try work.append(ctx.gpa, .{
                    .term = body,
                    .selection = .{ .index = s.index, .element = @intCast(i) },
                });
            }
            assert(d.subset.len <= 64);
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
                var terms: std.ArrayList(Term) = .empty;
                defer terms.deinit(ctx.gpa);
                try ctx.flatten(.{ .node = p.node, .env = p.env }, &terms);
                for (terms.items) |term| {
                    self.begin_tape();
                    try self.compile_expr(term, .boolean);
                    if (self.pc() == 1 and self.ops.items[self.tape] == .push and
                        self.ops.items[self.tape].push == 1)
                    {
                        self.ops.shrinkRetainingCapacity(self.tape);
                        continue;
                    }
                    try out.append(ctx.gpa, self.range());
                    if (inv) {
                        try self.inv_reads.append(ctx.gpa, self.reads);
                        try self.inv_fast.append(ctx.gpa, try self.optimize_predicate(&.{term}));
                    }
                }
            }
            assert(!inv or out.items.len == self.inv_reads.items.len);
            return out.items;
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

        fn compile(self: *Self) Error!ir.CompiledModel(Word) {
            const ctx = self.ctx;
            try self.setup();
            const init = try self.compile_init();
            const product = try self.init_product(init);
            if (product != null) self.ops.shrinkRetainingCapacity(init.start);
            const constraints = try self.compile_constraints();
            const invariants_ = try self.compile_predicates(ctx.env.invariants.items, true);
            const implied = try self.compile_predicates(ctx.env.implied_inits.items, false);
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
            return .{
                .total_bits = self.layout.total_bits,
                .init_ops = if (product == null) init else null,
                .init_product = product,
                .ops = self.ops.items,
                .bit_rules = try self.pack_rules(),
                .delta_rules = self.delta_rules.items,
                .rule_updates = self.rule_updates.items,
                .rule_guards = self.rule_guards.items,
                .det_actions = self.det.items,
                .action_masks = self.action_masks.items,
                .action_values = self.action_values.items,
                .constraints = constraints,
                .invariants = invariants_,
                .invariants_fast = self.inv_fast.items,
                .constraints_fast = self.constraints_fast,
                .pattern_masks = self.pattern_masks.items,
                .pattern_values = self.pattern_values.items,
                .implied_inits = implied,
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

        fn expr_sum(self: *Self, t: Term, want: Scalar) Error!void {
            const ctx = self.ctx;
            const call = ctx.expr(t).apply;
            assert(call.module_alias == none);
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
            const domain = (try ctx.constant(domain_term)) orelse return error.Bail;
            var mask = Ops.zero;
            for (try ctx.elements(keys, 63)) |key| {
                if (!(ctx.env.pool.contains(domain, key) catch |err| return eval_error(err))) {
                    return error.Bail;
                }
                const body = try ctx.bind_element(fn_term.with(f.body), bound, key);
                const bit = (try self.sum_indicator(body)) orelse continue;
                if (Ops.test_bit(mask, bit)) return error.Bail;
                mask = Ops.set_bit(mask, bit);
            }
            assert(Ops.popcount(mask, mask) < 64);
            try self.emit(.{ .pop_count = mask });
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
        if (target) |word| if (!Ops.eql(word, next)) continue;
        if (atom_changes(Word, source, next, changed)) return true;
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
            .bit_rules = try compiler.pack_rules(),
            .delta_rules = compiler.delta_rules.items,
            .rule_updates = compiler.rule_updates.items,
            .rule_guards = compiler.rule_guards.items,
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
    if (env.symmetry != null or env.view != null or
        env.cfg.postconditions.items.len != 0 or env.cfg.possible.items.len != 0 or
        env.action_constraints.items.len != 0 or env.implied_actions.items.len != 0) return false;
    if (env.store.insts.items.len != 0 or env.def_over.count() != 0 or
        env.any_shadowed_ops != 0) return false;
    for (env.cfg.constants.items) |c| {
        if (c.kind == .model_set_typed or c.kind == .override_op) return false;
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
) !PackedRunOutcome {
    const Word = kind.word();
    assert(layout.total_bits < @bitSizeOf(Word));
    assert(layout.variables.len == ctx.env.var_count());
    var compiler: Compiler(Word) = .{ .ctx = ctx, .layout = layout };
    const model = try compiler.compile();
    var result = try bfs.run(Word, gpa, &model, .{ .check = opts });
    errdefer result.deinit(gpa);
    if (result.stats.status != .ok) return error.Bail;
    const graph = result.graph orelse {
        gpa.free(result.all_states);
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
    err_node: ast.NodeId,
    err_text: []const u8,
    assert_failed: bool,
    scratch_ids: usize,
    scratch_entries: []const value.Entry,
    scratch_enums: []const Id,
    scratch_fps: []const u64,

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
            .err_node = env.err_node,
            .err_text = try scratch.dupe(u8, env.pool.err_msg.items),
            .assert_failed = env.ctx.assert_failed,
            .scratch_ids = pool.ids.items.len,
            .scratch_entries = try scratch.dupe(value.Entry, pool.entries.items),
            .scratch_enums = try scratch.dupe(Id, pool.enums.items),
            .scratch_fps = try scratch.dupe(u64, pool.fps.items),
        };
        // Suppress new permanent definition-cache entries during speculative evaluation.
        env.scopes_frozen = 0;
        return saved;
    }

    fn restore(self: CompileScope, env: *eval.ModelEnv) void {
        assert(self.cell_count >= env.cells_frozen);
        assert(self.scope_count >= self.scopes_frozen);
        assert(env.scopes_frozen == 0);
        env.scopes_frozen = self.scopes_frozen;
        if (self.cell_count == env.cells_frozen and self.scope_count == env.scopes_frozen and
            self.lazy_count == env.lazy_frozen and self.scratch_entries.len == 0)
        {
            env.reset_scratch();
        } else {
            env.abort();
            env.cells.shrinkRetainingCapacity(self.cell_count);
            env.scopes.shrinkRetainingCapacity(self.scope_count);
            env.lazy_fns.shrinkRetainingCapacity(self.lazy_count);
            env.lazy_index.clearRetainingCapacity();
            env.memo.clearRetainingCapacity();
            env.goals.clearRetainingCapacity();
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
    const kind = try ir.WordKind.from_bits(layout.total_bits);
    assert(layout.total_bits < 512);
    return switch (kind) {
        inline else => |k| try compile_run(k, gpa, ctx, layout, opts),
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
    const result = attempt(gpa, env, check) catch |err| switch (err) {
        error.Bail => return false,
        else => |e| return e,
    };
    assert(result.result.used_bitpack);
    assert(result.result.status == .ok);
    out_result.* = result.result;
    if (result.graph) |graph| out_graph.?.* = graph;
    return true;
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
        try @import("cfg_parser.zig").parse(gpa, &self.strings, config_text, &self.cfg);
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
    const general = @import("general_bfs.zig");
    var fallback = try general.run_general_bfs(gpa, &fixture.env, .{}, null);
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
        const Folded = enum { Pick, Hunger };
        var seen = std.EnumSet(Folded).initEmpty();
        for (plan.bit_rules.action_ids[0..plan.bit_rules.len]) |aid| {
            const name = ctx.env.name_text(ctx.env.actions.items[aid].name);
            if (std.meta.stringToEnum(Folded, name)) |folded| seen.insert(folded);
        }
        try testing.expect(seen.contains(.Pick));
        try testing.expect(seen.contains(.Hunger));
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
    const module = try @import("parser.zig").parse_module(gpa, &strings, &store, source);
    var cfg: ast.CfgSpec = undefined;
    try @import("cfg_parser.zig").parse(gpa, &strings, "INIT Init\nNEXT Next\n", &cfg);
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
