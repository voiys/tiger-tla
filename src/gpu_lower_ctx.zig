//! Read-only AST context and shared helper types for the extended GPU lowerer.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ast = @import("ast.zig");
const none = ast.invalid_id;
const dompool_mod = @import("gpu_lower_dompool.zig");
const has_rec_fcn_let = dompool_mod.has_rec_fcn_let;
const map_eval_err = dompool_mod.map_eval_err;
const eval = @import("eval.zig");
const lower = @import("gpu_lower.zig");
const max_const_steps = lower.max_const_steps;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const BitItem = lower_types.BitItem;
const DomId = lower_types.DomId;
const Err = lower_types.Err;
const Place = lower_types.Place;
const Term = lower_types.Term;
const max_work = lower_types.max_work;
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");
const Id = value.ValueId;

/// Step budget of one expression drive, nested sub-expressions included (each used to get its own).
pub const max_expr_steps: u32 = 4 * max_work;

pub const max_branches: u32 = 1024;

pub const max_lut_prod: usize = 256;

pub const max_fold_univ: usize = 10;

pub const ExtCtx = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    store: *const ast.AstStore,

    pub fn expr(self: ExtCtx, t: Term) ast.Expr {
        assert(t.env < self.env.cells.items.len);
        assert(t.node < self.store.nodes.items.len);
        return self.store.node(t.node);
    }

    fn slice_checked(T: type, list: *const std.ArrayList(T), r: ast.RangeSlice) []const T {
        assert(r.start <= list.items.len);
        assert(r.len <= list.items.len - r.start);
        return ast.AstStore.get_slice(T, list, r);
    }

    pub fn args(self: ExtCtx, r: ast.RangeSlice) []const ast.NodeId {
        return slice_checked(ast.NodeId, &self.store.node_ids, r);
    }

    pub fn str(self: ExtCtx, id: ast.StrId) []const u8 {
        assert(id < self.env.strings.count());
        return self.env.strings.get(id);
    }

    pub fn bounds(self: ExtCtx, r: ast.RangeSlice) []const ast.Bound {
        return slice_checked(ast.Bound, &self.store.bounds, r);
    }

    pub fn arms(self: ExtCtx, r: ast.RangeSlice) []const ast.CaseArm {
        return slice_checked(ast.CaseArm, &self.store.case_arms, r);
    }

    pub fn field_nodes(self: ExtCtx, r: ast.RangeSlice) []const ast.FieldNode {
        return slice_checked(ast.FieldNode, &self.store.field_nodes, r);
    }

    pub fn defs(self: ExtCtx, r: ast.RangeSlice) []const ast.DefId {
        return slice_checked(ast.DefId, &self.store.def_ids, r);
    }

    pub fn ex_upds(self: ExtCtx, r: ast.RangeSlice) []const ast.ExceptUpdate {
        return slice_checked(ast.ExceptUpdate, &self.store.except_updates, r);
    }

    pub fn ex_paths(self: ExtCtx, r: ast.RangeSlice) []const ast.ExceptPathElem {
        return slice_checked(ast.ExceptPathElem, &self.store.except_paths, r);
    }

    pub fn eval_const(self: ExtCtx, t: Term) Err!?Id {
        assert(t.node < self.store.nodes.items.len);
        assert(t.env < self.env.cells.items.len);
        const prev_budget = self.env.step_budget;
        self.env.step_budget = max_const_steps;
        defer self.env.step_budget = prev_budget;
        const pred: eval.Pred = .{ .name = none, .node = t.node, .env = t.env };
        return self.env.eval_value(pred, null, null) catch |err| switch (err) {
            error.EvalFailed => if (self.env.step_budget != null and self.env.step_budget.? == 0)
                error.Bail
            else
                null,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    pub fn emit_cell(
        self: ExtCtx,
        parent: u32,
        name: ast.StrId,
        kind: @FieldType(@TypeOf(self.env.cells.items[0]), "kind"),
        a: u32,
        b: u32,
    ) Err!u32 {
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

    pub fn let_scope(self: ExtCtx, scope: u32, l: @FieldType(ast.Expr, "let_in")) Err!u32 {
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

    pub fn resolve_override_def(
        self: ExtCtx,
        def_id0: ast.DefId,
        scope0: u32,
    ) Err!?struct { def: ast.DefId, scope: u32 } {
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

    pub fn same(self: ExtCtx, a: Id, b: Id) Err!bool {
        assert(a != none);
        assert(b != none);
        return self.env.pool.value_eq(a, b) catch |err| return map_eval_err(err);
    }

    pub fn mk_int(self: ExtCtx, v: i64) Err!Id {
        assert(self.store.nodes.items.len > 0);
        return self.env.pool.mk_int(v) catch |err| return map_eval_err(err);
    }

    pub fn mk_set(self: ExtCtx, items: []const Id) Err!Id {
        assert(items.len <= max_items);
        return self.env.pool.mk_set(items) catch |err| return map_eval_err(err);
    }

    fn bind_def(self: ExtCtx, id: ast.DefId, base: u32, t: Term, args_r: ast.RangeSlice) Err!?Term {
        const d = self.store.defs.items[id];
        if (d.is_recursive or has_rec_fcn_let(self.store, d.body)) return null;
        if (d.body == none or d.inst_id != none or d.params.len != args_r.len) return error.Bail;
        assert(base < self.env.cells.items.len);
        assert(d.body < self.store.nodes.items.len);
        var head = base;
        const params = ast.AstStore.get_slice(ast.Param, &self.store.params, d.params);
        for (params, self.args(args_r)) |p, arg| {
            if (p.arity != 0) return null;
            head = try self.emit_cell(head, p.name, .thunk, arg, t.env);
        }
        return .{ .node = d.body, .env = head };
    }

    pub fn expand_name(
        self: ExtCtx,
        t: Term,
        name: ast.StrId,
        alias: ast.StrId,
        args_r: ast.RangeSlice,
    ) Err!?Term {
        assert(t.env < self.env.cells.items.len);
        assert(name < self.env.strings.count());
        const r = self.env.resolve_ref(name, alias, t.env, self.args(args_r)) catch |err|
            return map_eval_err(err);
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
            .expr => return if (rem.len == 0) .{ .node = r.node, .env = r.env } else error.Bail,
            .sym => switch (r.sym.kind) {
                .def => {
                    const td = (try self.resolve_override_def(
                        r.sym.id,
                        r.scope,
                    )) orelse return null;
                    const base = self.env.scopes.items[td.scope].root;
                    return self.bind_def(td.def, base, t, rem);
                },
                else => return null,
            },
            .builtin, .missing, .lambda, .value => return null,
        }
    }

    pub fn strip_labels(self: ExtCtx, root: Term) Err!Term {
        assert(root.node < self.store.nodes.items.len);
        assert(root.env < self.env.cells.items.len);
        var cur = root;
        for (0..64) |_| {
            const n = self.expr(cur);
            if (n != .label) return cur;
            cur = cur.with(n.label.body);
        }
        return error.Bail;
    }

    pub fn expand(self: ExtCtx, root: Term) Err!Term {
        assert(root.node < self.store.nodes.items.len);
        assert(root.env < self.env.cells.items.len);
        var cur = root;
        for (0..64) |_| {
            const nxt: ?Term = switch (self.expr(cur)) {
                .fcn_apply => |fa| try self.expand_fcn_apply(cur, fa),
                .field_access => |fa| try self.expand_record_proj(cur, fa),
                else => try self.step_shallow(cur),
            };
            cur = nxt orelse return cur;
        }
        return error.Bail;
    }

    /// True when `ap` resolves to the unoverridden stdlib builtin `expected`.
    pub fn is_builtin_named(
        self: ExtCtx,
        t: Term,
        ap: @FieldType(ast.Expr, "apply"),
        expected: []const u8,
    ) Err!bool {
        assert(t.env < self.env.cells.items.len);
        assert(ap.op_name < self.env.strings.count());
        assert(expected.len > 0);
        if (ap.module_alias != none) return false;
        if (!std.mem.eql(u8, self.str(ap.op_name), expected)) return false;
        const a = self.args(ap.args);
        const r0 = self.env.resolve_ref(ap.op_name, ap.module_alias, t.env, a) catch |err|
            switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.EvalFailed => return false,
            };
        const r = if (r0.kind == .builtin) self.env.builtin_res(r0) else r0;
        if (r.kind != .builtin or self.env.builtin_over.contains(r.builtin)) return false;
        return std.mem.eql(u8, stdlib.table[r.builtin].name, expected);
    }

    pub fn expand_shallow(self: ExtCtx, root: Term) Err!Term {
        assert(root.node < self.store.nodes.items.len);
        assert(root.env < self.env.cells.items.len);
        var cur = root;
        for (0..64) |_| cur = (try self.step_shallow(cur)) orelse return cur;
        return error.Bail;
    }

    fn step_shallow(self: ExtCtx, cur: Term) Err!?Term {
        assert(cur.node < self.store.nodes.items.len);
        assert(cur.env < self.env.cells.items.len);
        return switch (self.expr(cur)) {
            .ident => |id| try self.expand_name(cur, id.name, id.module_alias, .{}),
            .apply => |ap| try self.expand_name(cur, ap.op_name, ap.module_alias, ap.args),
            .label => |lb| cur.with(lb.body),
            else => null,
        };
    }

    const TotalItem = struct { t: Term, depth: u8 };

    /// True when evaluating `root` cannot fail at runtime, so projecting away `root` from an
    /// enclosing tuple or record constructor preserves TLC evaluation errors. Explicit worklist,
    /// at most `max_items` nodes; past that it answers the conservative false.
    pub fn term_is_total(self: ExtCtx, root: Term, depth: u8) Err!bool {
        assert(root.node < self.store.nodes.items.len);
        assert(root.env < self.env.cells.items.len);
        var work: std.ArrayList(TotalItem) = .empty;
        defer work.deinit(self.gpa);
        try work.append(self.gpa, .{ .t = root, .depth = depth });
        var steps: u32 = 0;
        while (work.pop()) |it| {
            steps += 1;
            if (steps > max_items) return false;
            if (!try self.term_total_step(it, &work)) return false;
        }
        assert(steps > 0);
        return true;
    }

    /// One `term_is_total` node: false when it may fail, else true after queueing its children.
    fn term_total_step(self: ExtCtx, it: TotalItem, work: *std.ArrayList(TotalItem)) Err!bool {
        assert(it.t.node < self.store.nodes.items.len);
        assert(it.t.env < self.env.cells.items.len);
        if (it.depth == 0) return false;
        const t = self.expand_shallow(it.t) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return false,
        };
        switch (self.expr(t)) {
            .bool_lit, .str_lit => return true,
            .int_lit => |x| return x >= value.tlc_int_min and x <= value.tlc_int_max,
            .ident => |id| if (self.ident_is_total(t, id)) return true,
            .record => |fields| {
                const fs = ast.AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, fields);
                for (fs) |f| {
                    try work.append(self.gpa, .{ .t = t.with(f.node), .depth = it.depth - 1 });
                }
                return true;
            },
            .op => |o| if (try self.op_is_total(t, o, it.depth, work)) |ok| return ok,
            .fcn_apply => |fa| if (try self.fcn_apply_is_total(t, fa, it.depth, work)) return true,
            .field_access => |fa| {
                const rec_t = self.expand_shallow(t.with(fa.rec)) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Bail => return false,
                };
                const rn = self.expr(rec_t);
                if (rn == .record and
                    try self.record_fields_total(rec_t, rn.record, fa.field, it.depth, work))
                {
                    return true;
                }
            },
            else => {},
        }
        const cv = self.eval_const(t) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return false,
        };
        return cv != null;
    }

    fn ident_is_total(self: ExtCtx, t: Term, id: @FieldType(ast.Expr, "ident")) bool {
        assert(t.node < self.store.nodes.items.len);
        assert(t.env < self.env.cells.items.len);
        if (self.variable_of(t) != null) return true;
        if (id.module_alias != none) return false;
        const ci = self.lookup_local(t, id.name) orelse return false;
        return self.env.cells.items[ci].kind == .val;
    }

    /// `term_is_total` for an operator node: null defers to constant evaluation.
    fn op_is_total(
        self: ExtCtx,
        t: Term,
        o: @FieldType(ast.Expr, "op"),
        depth: u8,
        work: *std.ArrayList(TotalItem),
    ) Err!?bool {
        assert(depth > 0);
        assert(t.env < self.env.cells.items.len);
        const xs = self.args(o.args);
        if (o.kind == .tuple or (o.kind == .set_enum and xs.len <= 1)) {
            for (xs) |x| try work.append(self.gpa, .{ .t = t.with(x), .depth = depth - 1 });
            return true;
        }
        if (o.kind == .prime) return false;
        return null;
    }

    fn record_fields_total(
        self: ExtCtx,
        rec_t: Term,
        fields: ast.RangeSlice,
        want: ast.StrId,
        depth: u8,
        work: *std.ArrayList(TotalItem),
    ) Err!bool {
        assert(depth > 0);
        assert(want < self.env.strings.count());
        const fs = ast.AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, fields);
        var found = false;
        for (fs) |f| {
            if (f.name == want) found = true;
            try work.append(self.gpa, .{ .t = rec_t.with(f.node), .depth = depth - 1 });
        }
        return found;
    }

    fn fcn_apply_is_total(
        self: ExtCtx,
        t: Term,
        fa: @FieldType(ast.Expr, "fcn_apply"),
        depth: u8,
        work: *std.ArrayList(TotalItem),
    ) Err!bool {
        assert(depth > 0);
        assert(t.env < self.env.cells.items.len);
        const fargs = self.args(fa.args);
        if (fargs.len != 1) return false;
        const arg_v = (self.eval_const(t.with(fargs[0])) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return false,
        }) orelse return false;
        const fcn_t = self.expand_shallow(t.with(fa.fcn)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return false,
        };
        const fe = self.expr(fcn_t);
        if (fe == .op and fe.op.kind == .tuple and self.env.pool.tag(arg_v) == .int_v) {
            const k = self.env.pool.int_of(arg_v);
            const elems = self.args(fe.op.args);
            if (k < 1 or @as(u64, @intCast(k)) > elems.len) return false;
            for (elems) |el| {
                try work.append(self.gpa, .{ .t = fcn_t.with(el), .depth = depth - 1 });
            }
            return true;
        }
        if (fe == .record and self.env.pool.tag(arg_v) == .str_v) {
            const name = self.env.pool.get(arg_v).a;
            return self.record_fields_total(fcn_t, fe.record, name, depth, work);
        }
        return false;
    }

    fn expand_record_proj(
        self: ExtCtx,
        cur: Term,
        fa: @FieldType(ast.Expr, "field_access"),
    ) Err!?Term {
        assert(cur.env < self.env.cells.items.len);
        assert(fa.rec < self.store.nodes.items.len);
        const rec_t = self.expand_shallow(cur.with(fa.rec)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return null,
        };
        const rn = self.expr(rec_t);
        if (rn != .record) return null;
        const fs = ast.AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, rn.record);
        var found: ?Term = null;
        for (fs) |fn_n| {
            if (fn_n.name == fa.field) {
                found = rec_t.with(fn_n.node);
            } else if (!try self.term_is_total(rec_t.with(fn_n.node), 8)) {
                return null;
            }
        }
        return found;
    }

    fn eval_fcn_arg_val(self: ExtCtx, cur: Term, fargs: []const ast.NodeId) Err!?Id {
        assert(cur.env < self.env.cells.items.len);
        assert(fargs.len > 0);
        if (fargs.len == 1) return self.eval_const(cur.with(fargs[0]));
        if (fargs.len > 8) return null;
        var vals: [8]Id = undefined;
        for (fargs, 0..) |a, i| {
            vals[i] = (try self.eval_const(cur.with(a))) orelse return null;
        }
        return self.env.pool.mk_tuple(vals[0..fargs.len]) catch |err| return map_eval_err(err);
    }

    fn expand_fcn_apply(self: ExtCtx, cur: Term, fa: @FieldType(ast.Expr, "fcn_apply")) Err!?Term {
        assert(cur.env < self.env.cells.items.len);
        const fargs = self.args(fa.args);
        if (fargs.len == 0) return null;
        const arg_v = (try self.eval_fcn_arg_val(cur, fargs)) orelse return null;
        const fcn_t = self.expand_shallow(cur.with(fa.fcn)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return null,
        };
        const fn_e = self.expr(fcn_t);
        if (fn_e == .op and fn_e.op.kind == .tuple and fargs.len == 1) {
            if (self.env.pool.tag(arg_v) != .int_v) return null;
            const k = self.env.pool.int_of(arg_v);
            if (k < 1) return null;
            const elems = self.args(fn_e.op.args);
            const idx: usize = @intCast(k - 1);
            if (idx >= elems.len) return null;
            for (elems, 0..) |elem, i| {
                if (i != idx and !try self.term_is_total(fcn_t.with(elem), 8)) return null;
            }
            assert(elems[idx] < self.store.nodes.items.len);
            return fcn_t.with(elems[idx]);
        }
        if (fn_e == .fcn_def and fn_e.fcn_def.rec_name == none) {
            const bs = ast.AstStore.get_slice(ast.Bound, &self.store.bounds, fn_e.fcn_def.bounds);
            if (bs.len != 1 or bs[0].set_node == none) return null;
            if (!bs[0].is_tuple and bs[0].names.len != 1) return null;
            const dom_v = (try self.eval_const(fcn_t.with(bs[0].set_node))) orelse return null;
            const keys = self.enumerate_set(dom_v, max_items) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => return null,
            };
            if ((try self.find_val(keys, arg_v)) == null) return null;
            const bt = try self.bind_bound(fcn_t, bs[0], arg_v);
            return bt.with(fn_e.fcn_def.body);
        }
        return null;
    }

    pub fn variable_of(self: ExtCtx, t: Term) ?u32 {
        assert(t.env < self.env.cells.items.len);
        assert(t.node < self.store.nodes.items.len);
        const n = self.expr(t);
        if (n != .ident or n.ident.module_alias != none) return null;
        if (self.lookup_local(t, n.ident.name) != null) return null;
        return self.env.var_index.get(n.ident.name);
    }

    pub fn lookup_local(self: ExtCtx, t: Term, name: ast.StrId) ?u32 {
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

    fn bind_element(self: ExtCtx, t: Term, b: ast.Bound, id: Id) Err!Term {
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

    pub fn bind_bound(self: ExtCtx, t: Term, b: ast.Bound, val: Id) Err!Term {
        assert(val != none);
        assert(b.names.len > 0);
        return self.bind_element(t, b, val);
    }

    fn check_union_kids_bounded(self: ExtCtx, id: Id, limit: u32) Err!void {
        const p = &self.env.pool;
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

    pub fn enumerate_set(self: ExtCtx, id: Id, limit: u32) Err![]const Id {
        assert(id != none);
        assert(limit > 0);
        assert(limit <= max_items);
        const p = &self.env.pool;
        if (!p.is_set(id) or !p.enumerable(id)) return error.Bail;
        const tag = p.tag(id);
        if (tag == .union_set or tag == .cup) try self.check_union_kids_bounded(id, limit);
        const size = p.set_size(id) catch |err| return map_eval_err(err);
        if (size < 0 or size > limit) return error.Bail;
        const set = p.elems(id) catch |err| return map_eval_err(err);
        const len = p.elem_count(set);
        assert(len == size);
        assert(len <= limit);
        const out = try self.gpa.alloc(Id, len);
        for (out, 0..) |*slot, i| slot.* = p.elem_at(set, @intCast(i));
        return out;
    }

    pub fn find_val(self: ExtCtx, items: []const Id, needle: Id) Err!?u32 {
        assert(needle != none);
        assert(items.len <= max_items);
        for (items, 0..) |id, i| if (try self.same(id, needle)) return @intCast(i);
        return null;
    }

    pub fn flatten_conj(self: ExtCtx, root: Term, out: *std.ArrayList(Term)) Err!void {
        assert(root.node < self.store.nodes.items.len);
        assert(root.env < self.env.cells.items.len);
        var work: std.ArrayList(Term) = .empty;
        defer work.deinit(self.gpa);
        try work.append(self.gpa, root);
        var steps: u32 = 0;
        while (work.pop()) |term| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            const t = try self.expand(term);
            const n = self.expr(t);
            if (n == .op and (n.op.kind == .and_op or n.op.kind == .conj_list)) {
                const xs = self.args(n.op.args);
                var i = xs.len;
                while (i > 0) {
                    i -= 1;
                    try work.append(self.gpa, t.with(xs[i]));
                }
            } else {
                try out.append(self.gpa, t);
            }
        }
    }
};

pub const PlaceStep = union(enum) { key: Id, field: ast.StrId };

pub const BitSetLayer = union(enum) {
    filter: struct { term: Term, bound: ast.Bound, pred: ast.NodeId },
    diff: []const Id,
};

pub const SymBitRes = union(enum) { items: []const BitItem, alias: Term, stop };

pub const no_quant_bit: u16 = std.math.maxInt(u16);

pub const UnwrappedTerm = struct { term: Term, primed: bool };

pub const PointEqCollect = enum { not_composite, ok, mismatch };

pub const CompProj = struct {
    term: Term,
    primed: bool,
    place: ?Place = null,
    at_pl: ?Place = null,
};

pub const DomSetPair = struct { dom: DomId, set_v: Id };

pub const DiffQuantSet = struct { items: []const Id, bit_offs: []const u16 };

pub const SeqSetSrc = struct {
    pl: Place,
    lid: u32,
    cap: u16,
    elem_dom: DomId,
    test_op: ?Term = null,
};

pub const IntBoundKind = enum { eq, ne, lt, le, gt, ge };

pub const IntBound = struct { off: u16, dom_lo: i64, dom_hi: i64, kind: IntBoundKind, val: i64 };
