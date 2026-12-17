//! General Composite-Domain GPU Lowerer (`gpu_lower.zig`).
//!
//! Invoked by `gpu_ir.lower_env` whenever `bitpack_infer.try_compile_bitpack` declines a model
//! (for example due to nested functions `[D1 -> [D2 -> T]]`, nested records, bounded sequences
//! inside functions, or wide bitsets `SUBSET M` with >64 elements).
//!
//! Lowers any finite-domain TLA+ safety specification generally (zero spec-name hacks, zero
//! runtime recursion) into `gpu_ir.GpuProgram`, ready for MSL 3.1 / CUDA codegen and `gpu_sim`.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const eval = @import("eval.zig");
const value = @import("value.zig");
const stdlib = @import("stdlib.zig");
const ir = @import("bitpack_ir.zig");
const gpu_ir = @import("gpu_ir.zig");
const types = @import("types.zig");
const dom_infer = @import("gpu_dom_infer.zig");
const host_lower = @import("gpu_host_lower.zig");
const jrt = @import("gpu_jit_rt.zig");

const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = ast.invalid_id;
const WordKind = gpu_ir.WordKind;
const WordVal = gpu_ir.WordVal;
const GpuOp = gpu_ir.GpuOp;
const GpuProgram = gpu_ir.GpuProgram;
const LowerError = gpu_ir.LowerError;
const LowerDiag = gpu_ir.LowerDiag;

pub const max_items: u32 = 512;
pub const max_subset_elems: u32 = 448;
pub const max_work: u32 = 1 << 18;
const max_branches: u32 = 1024;
pub const max_total_branches: u32 = 2048;
pub const max_total_ops: u32 = 131_072;
pub const max_host_regions: u32 = 32;
pub const max_host_root_actions: u32 = 24;
const max_const_steps: u64 = 1 << 17;
const max_const_enum: u32 = 16_384;
const max_lut_prod: usize = 256;
const max_fold_univ: usize = 10;

pub const Err = error{ Bail, OutOfMemory };

pub const Term = struct {
    node: ast.NodeId,
    env: u32,

    pub fn with(self: Term, id: ast.NodeId) Term {
        assert(self.env != none);
        assert(id != none);
        return .{ .node = id, .env = self.env };
    }
};

// =========================================================================
// Transactional Scope Guard for `eval.ModelEnv`
// =========================================================================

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
        env.scopes_frozen = 0;
        env.step_budget = max_const_steps;
        env.pool.enum_cap = max_const_enum;
        return saved;
    }

    fn restore(self: CompileScope, env: *eval.ModelEnv) void {
        assert(self.cell_count >= env.cells_frozen);
        assert(self.scope_count >= self.scopes_frozen);
        env.scopes_frozen = self.scopes_frozen;
        env.step_budget = self.step_budget;
        env.pool.enum_cap = self.enum_cap;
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
            const pool = &env.pool.arenas[1];
            pool.ids.shrinkRetainingCapacity(self.scratch_ids);
            pool.entries.shrinkRetainingCapacity(self.scratch_entries.len);
            pool.enums.shrinkRetainingCapacity(self.scratch_enums.len);
            pool.fps.shrinkRetainingCapacity(self.scratch_fps.len);
            @memcpy(pool.entries.items, self.scratch_entries);
            @memcpy(pool.enums.items, self.scratch_enums);
            @memcpy(pool.fps.items, self.scratch_fps);
        }
        env.epoch = self.epoch;
        env.reads_cur = self.reads_cur;
        env.reads_nxt = self.reads_nxt;
        env.err_node = self.err_node;
        env.ctx.assert_failed = self.assert_failed;
        env.pool.err_msg.items.len = self.err_text.len;
        @memcpy(env.pool.err_msg.items, self.err_text);
    }
};

// =========================================================================
// Read-Only AST/Value Context Helper
// =========================================================================

pub const ExtCtx = struct {
    gpa: Allocator,
    env: *eval.ModelEnv,
    store: *const ast.AstStore,

    pub fn expr(self: ExtCtx, t: Term) ast.Expr {
        assert(t.env < self.env.cells.items.len);
        assert(t.node < self.store.nodes.items.len);
        return self.store.node(t.node);
    }

    pub fn args(self: ExtCtx, r: ast.RangeSlice) []const ast.NodeId {
        assert(r.start <= self.store.node_ids.items.len);
        assert(r.len <= self.store.node_ids.items.len - r.start);
        return ast.AstStore.get_slice(ast.NodeId, &self.store.node_ids, r);
    }

    pub fn eval_const(self: ExtCtx, t: Term) Err!?Id {
        assert(t.node < self.store.nodes.items.len);
        assert(t.env < self.env.cells.items.len);
        self.env.step_budget = max_const_steps;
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
            const k: @FieldType(@TypeOf(self.env.cells.items[0]), "kind") =
                if (d.params.len == 0) .let_val else .op_let;
            head = try self.emit_cell(head, d.name, k, id, 0);
        }
        for (self.env.cells.items[first..]) |*cell| cell.b = head;
        assert(head == scope or head >= first);
        return head;
    }

    fn bind_def(
        self: ExtCtx,
        id: ast.DefId,
        base: u32,
        t: Term,
        args_r: ast.RangeSlice,
    ) Err!?Term {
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

    fn resolve_override(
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

    fn expand_name(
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
        const rem: ast.RangeSlice = .{
            .start = args_r.start + r.skip,
            .len = args_r.len - r.skip,
        };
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
                    const td = (try self.resolve_override(r.sym.id, r.scope)) orelse return null;
                    const base = self.env.scopes.items[td.scope].root;
                    return self.bind_def(td.def, base, t, rem);
                },
                else => return null,
            },
            .builtin, .missing, .lambda, .value => return null,
        }
    }

    pub fn expand(self: ExtCtx, root: Term) Err!Term {
        assert(root.node < self.store.nodes.items.len);
        assert(root.env < self.env.cells.items.len);
        var cur = root;
        for (0..64) |_| {
            const n = self.expr(cur);
            switch (n) {
                .ident => |id| {
                    if (try self.expand_name(cur, id.name, id.module_alias, .{})) |nxt| {
                        cur = nxt;
                        continue;
                    }
                    return cur;
                },
                .apply => |ap| {
                    if (try self.expand_name(cur, ap.op_name, ap.module_alias, ap.args)) |nxt| {
                        cur = nxt;
                        continue;
                    }
                    return cur;
                },
                .label => |lb| {
                    cur = cur.with(lb.body);
                    continue;
                },
                .fcn_apply => |fa| {
                    if (try self.expand_fcn_apply(cur, fa)) |nxt| {
                        cur = nxt;
                        continue;
                    }
                    return cur;
                },
                .field_access => |fa| {
                    if (try self.expand_record_proj(cur, fa)) |nxt| {
                        cur = nxt;
                        continue;
                    }
                    return cur;
                },
                else => return cur,
            }
        }
        return error.Bail;
    }

    fn expand_shallow(self: ExtCtx, root: Term) Err!Term {
        assert(root.node < self.store.nodes.items.len);
        assert(root.env < self.env.cells.items.len);
        var cur = root;
        for (0..64) |_| {
            const n = self.expr(cur);
            switch (n) {
                .ident => |id| {
                    if (try self.expand_name(cur, id.name, id.module_alias, .{})) |nxt| {
                        cur = nxt;
                        continue;
                    }
                    return cur;
                },
                .apply => |ap| {
                    if (try self.expand_name(cur, ap.op_name, ap.module_alias, ap.args)) |nxt| {
                        cur = nxt;
                        continue;
                    }
                    return cur;
                },
                .label => |lb| {
                    cur = cur.with(lb.body);
                    continue;
                },
                else => return cur,
            }
        }
        return error.Bail;
    }

    /// True when evaluating `t0` cannot fail at runtime, so projecting away `t0` from an enclosing
    /// tuple or record constructor preserves TLC evaluation errors.
    fn term_is_total(self: ExtCtx, t0: Term, depth: u8) bool {
        assert(t0.node < self.store.nodes.items.len);
        assert(t0.env < self.env.cells.items.len);
        if (depth == 0) return false;
        const t = self.expand_shallow(t0) catch return false;
        switch (self.expr(t)) {
            .bool_lit, .str_lit => return true,
            .int_lit => |x| return x >= value.tlc_int_min and x <= value.tlc_int_max,
            .ident => |id| {
                if (self.variable_of(t) != null) return true;
                if (id.module_alias == none) {
                    if (self.lookup_local(t, id.name)) |ci| {
                        if (self.env.cells.items[ci].kind == .val) return true;
                    }
                }
            },
            .record => |fields| {
                const fs = ast.AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, fields);
                for (fs) |f| {
                    if (!self.term_is_total(t.with(f.node), depth - 1)) return false;
                }
                return true;
            },
            .op => |o| {
                const xs = self.args(o.args);
                if (o.kind == .tuple) {
                    for (xs) |x| {
                        if (!self.term_is_total(t.with(x), depth - 1)) return false;
                    }
                    return true;
                }
                if (o.kind == .set_enum and xs.len <= 1) {
                    return xs.len == 0 or self.term_is_total(t.with(xs[0]), depth - 1);
                }
                if (o.kind == .prime and xs.len == 1) {
                    const inner = self.expand_shallow(t.with(xs[0])) catch return false;
                    return self.variable_of(inner) != null;
                }
            },
            else => {},
        }
        return (self.eval_const(t) catch return false) != null;
    }

    fn expand_record_proj(
        self: ExtCtx,
        cur: Term,
        fa: @FieldType(ast.Expr, "field_access"),
    ) Err!?Term {
        assert(cur.env < self.env.cells.items.len);
        assert(fa.rec < self.store.nodes.items.len);
        const rec_t = self.expand_shallow(cur.with(fa.rec)) catch return null;
        const rn = self.expr(rec_t);
        if (rn != .record) return null;
        const fs = ast.AstStore.get_slice(ast.FieldNode, &self.store.field_nodes, rn.record);
        var found: ?Term = null;
        for (fs) |fn_n| {
            if (fn_n.name == fa.field) {
                found = rec_t.with(fn_n.node);
            } else if (!self.term_is_total(rec_t.with(fn_n.node), 8)) {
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

    fn expand_fcn_apply(
        self: ExtCtx,
        cur: Term,
        fa: @FieldType(ast.Expr, "fcn_apply"),
    ) Err!?Term {
        assert(cur.env < self.env.cells.items.len);
        const fargs = self.args(fa.args);
        if (fargs.len == 0) return null;
        const arg_v = (try self.eval_fcn_arg_val(cur, fargs)) orelse return null;
        const fcn_t = self.expand_shallow(cur.with(fa.fcn)) catch return null;
        const fn_e = self.expr(fcn_t);
        if (fn_e == .op and fn_e.op.kind == .tuple and fargs.len == 1) {
            if (self.env.pool.tag(arg_v) != .int_v) return null;
            const k = self.env.pool.int_of(arg_v);
            if (k < 1) return null;
            const elems = self.args(fn_e.op.args);
            const idx: usize = @intCast(k - 1);
            if (idx >= elems.len) return null;
            for (elems, 0..) |elem, i| {
                if (i != idx and !self.term_is_total(fcn_t.with(elem), 8)) return null;
            }
            assert(elems[idx] < self.store.nodes.items.len);
            return fcn_t.with(elems[idx]);
        }
        if (fn_e == .fcn_def and fn_e.fcn_def.rec_name == none) {
            const bs = ast.AstStore.get_slice(ast.Bound, &self.store.bounds, fn_e.fcn_def.bounds);
            if (bs.len != 1 or bs[0].set_node == none) return null;
            if (!bs[0].is_tuple and bs[0].names.len != 1) return null;
            const dom_v = (try self.eval_const(fcn_t.with(bs[0].set_node))) orelse return null;
            const keys = self.enumerate_set(dom_v, max_items) catch return null;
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

    fn lookup_local(self: ExtCtx, t: Term, name: ast.StrId) ?u32 {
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

    pub fn bind_bound(self: ExtCtx, t: Term, b: ast.Bound, val: Id) Err!Term {
        const names = ast.AstStore.get_slice(ast.StrId, &self.store.str_ids, b.names);
        assert(names.len > 0);
        if (!b.is_tuple and names.len != 1) return error.Bail;
        const p = &self.env.pool;
        if (b.is_tuple and (p.tag(val) != .tuple or p.get(val).n != names.len)) {
            return error.Bail;
        }
        var res = t;
        for (names, 0..) |nm, i| {
            const v = if (b.is_tuple) p.kid(val, @intCast(i)) else val;
            assert(v != none);
            res.env = try self.emit_cell(res.env, nm, .val, v, 0);
        }
        return res;
    }

    fn check_union_kids_bounded(self: ExtCtx, id: Id, limit: u32) Err!void {
        const p = &self.env.pool;
        assert(id != none);
        assert(limit > 0 and limit <= max_items);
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
        assert(limit > 0 and limit <= max_items);
        const p = &self.env.pool;
        if (!p.is_set(id) or !p.enumerable(id)) return error.Bail;
        const tag = p.tag(id);
        if (tag == .union_set or tag == .cup) try self.check_union_kids_bounded(id, limit);
        const size = p.set_size(id) catch |err| return map_eval_err(err);
        if (size < 0 or size > limit) return error.Bail;
        const set = p.elems(id) catch |err| return map_eval_err(err);
        const len = p.elem_count(set);
        assert(len == size and len <= limit);
        const out = try self.gpa.alloc(Id, len);
        for (out, 0..) |*slot, i| slot.* = p.elem_at(set, @intCast(i));
        return out;
    }

    pub fn find_val(self: ExtCtx, items: []const Id, needle: Id) Err!?u32 {
        assert(needle != none);
        assert(items.len <= max_items);
        for (items, 0..) |it, i| {
            const eq = self.env.pool.value_eq(it, needle) catch |err| return map_eval_err(err);
            if (eq) return @intCast(i);
        }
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

fn has_rec_fcn_let(store: *const ast.AstStore, body: ast.NodeId) bool {
    assert(store.nodes.items.len <= max_work);
    if (body == none or body >= store.nodes.items.len) return false;
    const n = store.node(body);
    if (n != .let_in) return false;
    const defs = ast.AstStore.get_slice(ast.DefId, &store.def_ids, n.let_in.defs);
    for (defs) |did| {
        const d = store.defs.items[did];
        if (d.is_recursive) return true;
        if (d.body != none and store.node(d.body) == .fcn_def and
            store.node(d.body).fcn_def.rec_name != none) return true;
    }
    assert(defs.len == n.let_in.defs.len);
    return false;
}

pub fn map_eval_err(err: eval.Error) Err {
    assert(err == error.EvalFailed or err == error.OutOfMemory);
    assert(@sizeOf(eval.Error) >= 1);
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

pub fn range_of_ints(p: *const value.ValuePool, xs: []const Id) ?ir.IntRange {
    assert(xs.len <= max_items);
    if (xs.len == 0) return null;
    if (p.tag(xs[0]) != .int_v) return null;
    const lo = std.math.cast(i32, p.int_of(xs[0])) orelse return null;
    for (xs, 0..) |id, i| {
        if (p.tag(id) != .int_v or p.int_of(id) != @as(i64, lo) + @as(i64, @intCast(i))) {
            return null;
        }
    }
    const hi = std.math.cast(i32, @as(i64, lo) + @as(i64, @intCast(xs.len)) - 1) orelse return null;
    assert(hi >= lo);
    return .{ .lo = lo, .hi = hi };
}

// =========================================================================
// Recursive Composite Domain Tree (`DomPool`)
// =========================================================================

pub const DomId = u32;

pub const RecFieldDom = struct {
    name: ast.StrId,
    dom: DomId,
    rel_off: u16 = 0,
    width: u16 = 0,
};

pub const DomKind = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
    record: []RecFieldDom,
    function: struct { keys: []const Id, elem: DomId, elem_bits: u16 = 0 },
    sequence: struct { elem: DomId, elem_bits: u16 = 0, len_bits: u8 = 0, capacity: u16 = 0 },
};

pub const DomNode = struct {
    kind: DomKind,
    bits: u16 = 0,
};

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

    fn fcn_set_seq_len(ctx: ExtCtx, dom_v: Id) Err!?u16 {
        assert(dom_v != none);
        const p = &ctx.env.pool;
        const de = p.get(dom_v);
        if (de.tag == .interval) {
            const hi = p.interval_hi(dom_v);
            if (de.i == 1 and hi >= 0 and hi <= 64) return @intCast(hi);
            if (de.i > hi) return 0;
            return null;
        }
        const es = ctx.enumerate_set(dom_v, 65) catch return null;
        if (es.len == 0) return 0;
        const r = range_of_ints(p, es) orelse return null;
        assert(r.lo <= r.hi);
        if (r.lo == 1 and r.hi <= 64) return @intCast(r.hi);
        return null;
    }

    fn match_bounded_seq_union(ctx: ExtCtx, val: Id) Err!?BoundedSeqSpec {
        const p = &ctx.env.pool;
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
                const eq = p.value_eq(ev, ke.b) catch |err| return map_eval_err(err);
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
        const p = &ctx.env.pool;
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
        const p = &ctx.env.pool;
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
        const p = &ctx.env.pool;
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
        const p = &ctx.env.pool;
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
                    dst.* = p.mk_int(@intCast(ki + 1)) catch |err| return map_eval_err(err);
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
                    const w: u32 = bit_width_u64(@intCast(@as(i64, r.hi) - r.lo));
                    total +|= cur.mult *| w;
                },
                .enumeration => |xs| {
                    const w: u32 = bit_width_u64(xs.len - 1);
                    total +|= cur.mult *| w;
                },
                .subset => |xs| total +|= cur.mult *| @as(u32, @intCast(xs.len)),
                .function => |f| if (sp < stack.len) {
                    stack[sp] = .{
                        .id = f.elem,
                        .mult = cur.mult *| @as(u32, @intCast(f.keys.len)),
                    };
                    sp += 1;
                },
                .record => |fields| for (fields) |rf| if (sp < stack.len) {
                    stack[sp] = .{ .id = rf.dom, .mult = cur.mult };
                    sp += 1;
                },
                .sequence => |s| {
                    const cap = if (s.capacity > 0) s.capacity else seq_cap_override;
                    if (cap > 0) {
                        total +|= cur.mult *| @as(u32, bit_width_u64(cap));
                        if (sp < stack.len) {
                            stack[sp] = .{ .id = s.elem, .mult = cur.mult *| cap };
                            sp += 1;
                        }
                    } else {
                        total +|= cur.mult;
                    }
                },
            }
        }
        return total;
    }

    fn apply_seq_cap(self: *DomPool, root: DomId, cap: u16) Err!void {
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

    fn compute_bits(self: *DomPool) Err!void {
        assert(self.nodes.items.len <= max_work);
        var i = self.nodes.items.len;
        while (i > 0) {
            i -= 1;
            const node = &self.nodes.items[i];
            const b: u32 = switch (node.kind) {
                .boolean => 1,
                .integer => |r| bit_width_u64(@intCast(@as(i64, r.hi) - r.lo)),
                .enumeration => |xs| bit_width_u64(xs.len - 1),
                .subset => |xs| @intCast(xs.len),
                .record => |fields| blk: {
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
                    const ew = self.nodes.items[f.elem].bits;
                    f.elem_bits = ew;
                    break :blk @as(u32, @intCast(f.keys.len)) * ew;
                },
                .sequence => |*s| blk: {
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
        }
        assert(self.nodes.items.len == 0 or self.nodes.items[0].bits < 512);
    }

    fn scalar_field(self: *const DomPool, id: DomId, off: u16, slot: ?u6) ?ir.Field {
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

// =========================================================================
// Domain Inference & Layout Discovery
// =========================================================================

pub const VarLayoutInfo = struct {
    dom: DomId = none,
    offset: u16 = 0,
    width: u16 = 0,
    seq_cap: u16 = 0,
    seq_from_inv: bool = false,
    int_lo: i32 = std.math.minInt(i32),
    int_hi: i32 = std.math.maxInt(i32),
    speculative: bool = false,
    skip_init_dom: bool = false,
};

fn root_var_of_expr(ctx: ExtCtx, term0: Term) Err!?u32 {
    assert(term0.node < ctx.store.nodes.items.len);
    var t = term0;
    for (0..16) |_| {
        t = try ctx.expand(t);
        if (ctx.variable_of(t)) |vi| return vi;
        const n = ctx.expr(t);
        switch (n) {
            .fcn_apply => |fa| t = t.with(fa.fcn),
            .field_access => |fa| t = t.with(fa.rec),
            else => return null,
        }
    }
    assert(t.env < ctx.env.cells.items.len);
    return null;
}

fn bind_probe_bound(ctx: ExtCtx, t: Term, b: ast.Bound, val: Id) Err!Term {
    const names = ast.AstStore.get_slice(ast.StrId, &ctx.store.str_ids, b.names);
    assert(names.len > 0);
    assert(val != none);
    if (b.is_tuple) return ctx.bind_bound(t, b, val);
    var res = t;
    for (names) |nm| res.env = try ctx.emit_cell(res.env, nm, .val, val, 0);
    return res;
}

fn scan_term_for_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    root: Term,
    from_inv: bool,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, root);
    var steps: u32 = 0;
    while (work.pop()) |raw| {
        steps += 1;
        if (steps > max_work) return error.Bail;
        const t = try ctx.expand(raw);
        const n = ctx.expr(t);
        if (n == .op and (n.op.kind == .and_op or n.op.kind == .conj_list)) {
            for (ctx.args(n.op.args)) |a| try work.append(ctx.gpa, t.with(a));
            continue;
        }
        if (n == .quant and n.quant.is_forall) {
            const bounds = ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, n.quant.bounds);
            if (bounds.len == 1) {
                if (try ctx.eval_const(t.with(bounds[0].set_node))) |set_v| {
                    const elems = ctx.enumerate_set(set_v, 32) catch continue;
                    if (elems.len > 0) {
                        const bterm = bind_probe_bound(ctx, t, bounds[0], elems[0]) catch continue;
                        try work.append(ctx.gpa, bterm.with(n.quant.body));
                    }
                }
            }
            continue;
        }
        if (n == .op and (n.op.kind == .in_set or n.op.kind == .subseteq)) {
            const xs = ctx.args(n.op.args);
            try try_record_var_dom(ctx, pool, vars, t, n.op.kind, xs, from_inv);
            if (n.op.kind == .in_set) try try_record_len_in_bound(ctx, vars, t, xs, from_inv);
            continue;
        }
        if (n == .op and (n.op.kind == .le or n.op.kind == .lt or
            n.op.kind == .ge or n.op.kind == .gt or n.op.kind == .eq))
        {
            try try_record_len_bound(ctx, vars, t, n.op.kind, ctx.args(n.op.args), from_inv);
        }
    }
    assert(steps > 0);
}

fn try_record_var_dom(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    t: Term,
    kind: ast.OpKind,
    xs: []const ast.NodeId,
    from_inv: bool,
) Err!void {
    assert(kind == .in_set or kind == .subseteq);
    if (xs.len != 2) return;
    const lhs = try ctx.expand(t.with(xs[0]));
    const vi = ctx.variable_of(lhs) orelse return;
    assert(vi < vars.len);
    if (vars[vi].dom != none or (!from_inv and vars[vi].skip_init_dom)) return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    if (kind == .subseteq) {
        if (ctx.enumerate_set(rhs_v, max_subset_elems)) |es| {
            vars[vi].dom = try pool.add(.{ .subset = es });
        } else |err| switch (err) {
            error.Bail => if (from_inv) {
                vars[vi].skip_init_dom = true;
            },
            error.OutOfMemory => return error.OutOfMemory,
        }
        return;
    }
    const mark = pool.nodes.items.len;
    if (pool.build_from_val(ctx, rhs_v)) |did| {
        vars[vi].dom = did;
    } else |err| switch (err) {
        error.Bail => {
            pool.nodes.shrinkRetainingCapacity(mark);
            if (from_inv) vars[vi].skip_init_dom = true;
        },
        error.OutOfMemory => return error.OutOfMemory,
    }
}

fn len_var_of_term(ctx: ExtCtx, raw: Term) Err!?u32 {
    assert(raw.node < ctx.store.nodes.items.len);
    const t = try ctx.expand(raw);
    const n = ctx.expr(t);
    if (n != .apply or n.apply.module_alias != none) return null;
    if (!std.mem.eql(u8, ctx.env.strings.get(n.apply.op_name), "Len")) return null;
    const largs = ctx.args(n.apply.args);
    if (largs.len != 1) return null;
    assert(largs[0] < ctx.store.nodes.items.len);
    return root_var_of_expr(ctx, t.with(largs[0]));
}

fn record_seq_cap(vars: []VarLayoutInfo, vi: u32, max_len: i64, from_inv: bool) void {
    assert(vi < vars.len);
    if (max_len < 0) return;
    const total = max_len + @as(i64, @intFromBool(from_inv));
    if (total > 64) return;
    const cap: u16 = @intCast(total);
    assert(cap <= 64);
    if (vars[vi].seq_cap == 0 or cap < vars[vi].seq_cap) {
        vars[vi].seq_cap = cap;
        vars[vi].seq_from_inv = from_inv;
    }
}

fn try_record_len_in_bound(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    t: Term,
    xs: []const ast.NodeId,
    from_inv: bool,
) Err!void {
    assert(vars.len == ctx.env.var_count());
    if (xs.len != 2) return;
    const vi = (try len_var_of_term(ctx, t.with(xs[0]))) orelse return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    const p = &ctx.env.pool;
    assert(vi < vars.len);
    if (p.tag(rhs_v) == .interval) {
        record_seq_cap(vars, vi, p.interval_hi(rhs_v), from_inv);
        return;
    }
    const es = ctx.enumerate_set(rhs_v, 65) catch return;
    if (range_of_ints(p, es)) |r| record_seq_cap(vars, vi, r.hi, from_inv);
}

fn try_record_len_bound(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    t: Term,
    kind: ast.OpKind,
    xs: []const ast.NodeId,
    from_inv: bool,
) Err!void {
    assert(kind == .le or kind == .lt or kind == .ge or kind == .gt or kind == .eq);
    if (xs.len != 2) return;
    const p = &ctx.env.pool;
    if (try len_var_of_term(ctx, t.with(xs[0]))) |vi| {
        if (kind == .ge or kind == .gt) return;
        const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
        if (p.tag(rhs_v) != .int_v) return;
        const bound = p.int_of(rhs_v);
        record_seq_cap(vars, vi, if (kind == .lt) bound - 1 else bound, from_inv);
        return;
    }
    if (try len_var_of_term(ctx, t.with(xs[1]))) |vi| {
        if (kind == .le or kind == .lt) return;
        const lhs_v = (try ctx.eval_const(t.with(xs[0]))) orelse return;
        if (p.tag(lhs_v) != .int_v) return;
        const bound = p.int_of(lhs_v);
        record_seq_cap(vars, vi, if (kind == .gt) bound - 1 else bound, from_inv);
    }
    assert(vars.len <= 64);
}

// =========================================================================
// Exact Initial State Packing (Iterative, Zero Recursion)
// =========================================================================

const PackTask = struct { dom: DomId, off: u16, val: Id };

fn pack_val_into_word(
    ctx: ExtCtx,
    pool: *const DomPool,
    kind: WordKind,
    root_dom: DomId,
    root_off: u16,
    root_val: Id,
    word: *WordVal,
) Err!void {
    assert(root_dom < pool.nodes.items.len);
    assert(root_val != none);
    var work: std.ArrayList(PackTask) = .empty;
    defer work.deinit(ctx.gpa);
    try work.append(ctx.gpa, .{ .dom = root_dom, .off = root_off, .val = root_val });
    const p = &ctx.env.pool;
    while (work.pop()) |t| {
        const node = pool.nodes.items[t.dom];
        switch (node.kind) {
            .boolean => {
                if (p.tag(t.val) != .bool_v) return error.Bail;
                const bit: u64 = @intFromBool(p.get(t.val).i != 0);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, 1, bit);
            },
            .integer => |r| {
                if (p.tag(t.val) != .int_v) return error.Bail;
                const v = p.int_of(t.val);
                if (v < r.lo or v > r.hi) return error.Bail;
                const code: u64 = @intCast(v - r.lo);
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, node.bits, code);
            },
            .enumeration => |xs| {
                const idx = (try ctx.find_val(xs, t.val)) orelse return error.Bail;
                word.* = gpu_ir.word_set_field(kind, word.*, t.off, node.bits, idx);
            },
            .subset => |xs| {
                const elems = try ctx.enumerate_set(t.val, max_subset_elems);
                for (elems) |el| {
                    const idx = (try ctx.find_val(xs, el)) orelse return error.Bail;
                    word.* = gpu_ir.word_set_bit(kind, word.*, t.off + idx);
                }
            },
            .record => |fields| try pack_rec_children(ctx, &work, fields, t.off, t.val),
            .function => |f| try pack_fcn_children(
                ctx,
                &work,
                f.keys,
                f.elem,
                f.elem_bits,
                t.off,
                t.val,
            ),
            .sequence => |s| try pack_seq_children(ctx, &work, kind, s, t.off, t.val, word),
        }
    }
}

fn pack_rec_children(
    ctx: ExtCtx,
    work: *std.ArrayList(PackTask),
    fields: []const RecFieldDom,
    base_off: u16,
    val: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(fields.len > 0);
    assert(val != none);
    if (p.tag(val) != .record) return error.Bail;
    const re = p.get(val);
    if (re.n != fields.len) return error.Bail;
    for (fields) |rf| {
        var found: ?Id = null;
        for (0..re.n) |k| {
            if (p.kid(val, @intCast(k)) == rf.name) {
                found = p.kid(val, @intCast(re.n + k));
                break;
            }
        }
        const fv = found orelse return error.Bail;
        const off = base_off + rf.rel_off;
        try work.append(ctx.gpa, .{ .dom = rf.dom, .off = off, .val = fv });
    }
}

fn pack_seq_children(
    ctx: ExtCtx,
    work: *std.ArrayList(PackTask),
    kind: WordKind,
    s: @FieldType(DomKind, "sequence"),
    base_off: u16,
    val: Id,
    word: *WordVal,
) Err!void {
    const p = &ctx.env.pool;
    assert(s.capacity > 0);
    assert(val != none);
    if (p.tag(val) != .tuple) return error.Bail;
    const te = p.get(val);
    if (te.n > s.capacity) return error.Bail;
    word.* = gpu_ir.word_set_field(kind, word.*, base_off, s.len_bits, te.n);
    for (0..te.n) |k| {
        const eoff: u16 = base_off + s.len_bits + @as(u16, @intCast(k)) * s.elem_bits;
        try work.append(ctx.gpa, .{
            .dom = s.elem,
            .off = eoff,
            .val = p.kid(val, @intCast(k)),
        });
    }
}

fn pack_fcn_children(
    ctx: ExtCtx,
    work: anytype,
    keys: []const Id,
    elem_dom: DomId,
    elem_bits: u16,
    base_off: u16,
    val: Id,
) Err!void {
    const p = &ctx.env.pool;
    assert(keys.len > 0 and val != none);
    if (p.tag(val) == .fcn) {
        const fe = p.get(val);
        if (fe.n != keys.len) return error.Bail;
        for (keys, 0..) |k_id, ki| {
            var found: ?Id = null;
            for (0..fe.n) |j| {
                const eq = p.value_eq(p.kid(val, @intCast(j)), k_id) catch |err|
                    return map_eval_err(err);
                if (eq) {
                    found = p.kid(val, @intCast(fe.n + j));
                    break;
                }
            }
            const ev = found orelse return error.Bail;
            const eoff: u16 = base_off + @as(u16, @intCast(ki)) * elem_bits;
            try work.append(ctx.gpa, .{ .dom = elem_dom, .off = eoff, .val = ev });
        }
        return;
    }
    if (p.tag(val) == .tuple) {
        const te = p.get(val);
        if (te.n != keys.len) return error.Bail;
        for (keys, 0..) |k_id, ki| {
            if (p.tag(k_id) != .int_v or p.int_of(k_id) != @as(i64, @intCast(ki + 1))) {
                return error.Bail;
            }
        }
        for (0..te.n) |ki| {
            const eoff: u16 = base_off + @as(u16, @intCast(ki)) * elem_bits;
            try work.append(ctx.gpa, .{
                .dom = elem_dom,
                .off = eoff,
                .val = p.kid(val, @intCast(ki)),
            });
        }
        return;
    }
    return error.Bail;
}

// =========================================================================
// Layout Registration (Leaf Sequences & Scalar Functions)
// =========================================================================

const SeqEntry = struct { off: u16, layout_id: u32 };
const FcnEntry = struct { off: u16, layout_id: u32, key_kind: ValKind };

const LayoutTables = struct {
    sequences: std.ArrayList(ir.Sequence) = .empty,
    functions: std.ArrayList(ir.Function) = .empty,
    values: std.ArrayList(u64) = .empty,
    seq_by_off: std.ArrayList(SeqEntry) = .empty,
    fcn_by_off: std.ArrayList(FcnEntry) = .empty,

    fn find_seq(self: *const LayoutTables, off: u16) ?u32 {
        assert(self.seq_by_off.items.len == self.sequences.items.len);
        assert(off < 512);
        for (self.seq_by_off.items) |e| if (e.off == off) return e.layout_id;
        return null;
    }

    fn find_fcn_entry(self: *const LayoutTables, off: u16) ?FcnEntry {
        assert(self.fcn_by_off.items.len <= self.functions.items.len);
        assert(off < 512);
        for (self.fcn_by_off.items) |e| if (e.off == off) return e;
        return null;
    }

    fn register_fcn_layout(
        self: *LayoutTables,
        gpa: Allocator,
        p: *const value.ValuePool,
        ef: ir.Field,
        keys: []const Id,
        stride: u16,
    ) Err!struct { id: u32, key_kind: ValKind } {
        assert(keys.len > 0);
        assert(ef.width <= 64);
        const lid: u32 = @intCast(self.functions.items.len);
        if (range_of_ints(p, keys)) |r| {
            try self.functions.append(gpa, .{
                .first = ef,
                .count = @intCast(keys.len),
                .key_base = r.lo,
                .stride = stride,
            });
            return .{ .id = lid, .key_kind = .{ .int = r } };
        }
        var all_int = true;
        var all_bool = true;
        for (keys) |k| {
            if (p.tag(k) != .int_v) all_int = false;
            if (p.tag(k) != .bool_v) all_bool = false;
        }
        if (all_int) {
            const ks: u32 = @intCast(self.values.items.len);
            for (keys) |k| {
                const iv = std.math.cast(i32, p.int_of(k)) orelse return error.Bail;
                try self.values.append(gpa, ir.int_value(iv));
            }
            try self.functions.append(gpa, .{
                .first = ef,
                .count = @intCast(keys.len),
                .keys = .{ .start = ks, .len = @intCast(keys.len) },
                .stride = stride,
            });
            return .{ .id = lid, .key_kind = any_int_kind };
        }
        if (all_bool) {
            const ks: u32 = @intCast(self.values.items.len);
            for (keys) |k| try self.values.append(gpa, @intFromBool(p.get(k).i != 0));
            try self.functions.append(gpa, .{
                .first = ef,
                .count = @intCast(keys.len),
                .keys = .{ .start = ks, .len = @intCast(keys.len) },
                .stride = stride,
            });
            return .{ .id = lid, .key_kind = .boolean };
        }
        try self.functions.append(gpa, .{
            .first = ef,
            .count = @intCast(keys.len),
            .key_base = 0,
            .stride = stride,
        });
        return .{ .id = lid, .key_kind = .{ .enum_vals = keys } };
    }

    fn register_var(
        self: *LayoutTables,
        gpa: Allocator,
        pool: *const DomPool,
        p: *const value.ValuePool,
        root_dom: DomId,
        root_off: u16,
    ) Err!void {
        assert(root_dom < pool.nodes.items.len);
        assert(root_off < 512);
        const Item = struct { dom: DomId, off: u16 };
        var stack: std.ArrayList(Item) = .empty;
        defer stack.deinit(gpa);
        try stack.append(gpa, .{ .dom = root_dom, .off = root_off });
        while (stack.pop()) |it| {
            const node = pool.nodes.items[it.dom];
            switch (node.kind) {
                .sequence => |s| {
                    const ef = pool.scalar_field(s.elem, it.off + s.len_bits, null) orelse
                        return error.Bail;
                    const lid: u32 = @intCast(self.sequences.items.len);
                    try self.sequences.append(gpa, .{
                        .len = .{ .offset = it.off, .width = s.len_bits, .max_code = s.capacity },
                        .first = ef,
                        .capacity = s.capacity,
                        .stride = s.elem_bits,
                    });
                    try self.seq_by_off.append(gpa, .{ .off = it.off, .layout_id = lid });
                },
                .function => |f| {
                    if (pool.scalar_field(f.elem, it.off, null)) |ef| {
                        if (self.register_fcn_layout(gpa, p, ef, f.keys, f.elem_bits)) |reg| {
                            try self.fcn_by_off.append(gpa, .{
                                .off = it.off,
                                .layout_id = reg.id,
                                .key_kind = reg.key_kind,
                            });
                        } else |err| switch (err) {
                            error.Bail => {},
                            error.OutOfMemory => return error.OutOfMemory,
                        }
                    }
                    for (0..f.keys.len) |ki| {
                        try stack.append(gpa, .{
                            .dom = f.elem,
                            .off = it.off + @as(u16, @intCast(ki)) * f.elem_bits,
                        });
                    }
                },
                .record => |fields| {
                    for (fields) |rf| {
                        try stack.append(gpa, .{ .dom = rf.dom, .off = it.off + rf.rel_off });
                    }
                },
                else => {},
            }
        }
    }
};

// =========================================================================
// Extended Compiler: Actions, Invariants, Constraints, Implied Actions
// =========================================================================

const BitItem = struct { bit_off: u16, val: Id, source: ir.StateSource = .current };

const ValKind = union(enum) {
    boolean,
    int: ir.IntRange,
    enum_vals: []const Id,
    narrow_set: []const Id,
};

const any_int_kind: ValKind = .{
    .int = .{ .lo = std.math.minInt(i32), .hi = std.math.maxInt(i32) },
};

/// 64-bit sentinel strictly outside signed `i32` (`[-2^31, 2^31 - 1]`), `0..1`, and enum codes.
const non_i32_sentinel: u64 = @as(u64, 1) << 33;

fn union_int_range(a: ir.IntRange, b: ir.IntRange) ir.IntRange {
    assert(a.lo <= a.hi);
    assert(b.lo <= b.hi);
    return .{ .lo = @min(a.lo, b.lo), .hi = @max(a.hi, b.hi) };
}

fn branch_eval_hint(k: ?ValKind) ?ValKind {
    assert(k == null or @sizeOf(ValKind) <= 32);
    assert(any_int_kind.int.lo == std.math.minInt(i32));
    const v = k orelse return null;
    return if (v == .int) any_int_kind else v;
}

fn choose_branch_hint(outer: ?ValKind, inferred: ?ValKind) ?ValKind {
    assert(outer == null or @sizeOf(ValKind) <= 32);
    assert(inferred == null or @sizeOf(ValKind) <= 32);
    if (outer) |o| {
        if (inferred != null and inferred.? == .enum_vals and (o == .int or o == .boolean)) {
            return inferred;
        }
        return branch_eval_hint(o);
    }
    return branch_eval_hint(inferred);
}

const Place = struct {
    dom: DomId,
    off: u16,
    source: ir.StateSource = .current,
    var_idx: ?u6 = null,
};

const SymBinding = struct {
    name: ast.StrId,
    kind: union(enum) {
        filtered_set: []const BitItem,
        local_val: struct { slot: u4, vk: ValKind },
        term_alias: Term,
    },
};

const ExtCompiler = struct {
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    tables: *LayoutTables,
    word_kind: WordKind,
    total_bits: u32,
    state_mask: WordVal,
    ops: std.ArrayList(GpuOp) = .empty,
    actions: std.ArrayList(gpu_ir.GpuAction) = .empty,
    compact_guards: std.ArrayList(ir.CompactGuard) = .empty,
    pred_ops: std.ArrayList(gpu_ir.GpuPredOp) = .empty,
    action_inv_indices: []const ir.Range = &.{},
    inv_indices: []const u32 = &.{},
    constraints_fast: ?gpu_ir.GpuFastPred = null,
    host_regions: std.ArrayList(gpu_ir.HostRegion) = .empty,
    tape_start: u32 = 0,
    binds: std.ArrayList(SymBinding) = .empty,
    next_local: u4 = 0,
    prime_depth: u32 = 0,
    at_place: ?Place = null,
    at_val_kind: ?ValKind = null,
    exact_generated: bool = true,
    decline_reason: ?[]const u8 = null,

    fn host_region_budget_ok(self: *ExtCompiler) bool {
        assert(self.ctx.env.actions.items.len > 0);
        assert(self.host_regions.items.len <= max_host_regions);
        if (self.ctx.env.actions.items.len >= max_host_root_actions) {
            self.decline_reason = "JIT lowering budget exceeded (high-action host-runtime spec)";
            return false;
        }
        if (self.host_regions.items.len >= max_host_regions) {
            self.decline_reason = "JIT lowering budget exceeded (host-region count)";
            return false;
        }
        return true;
    }

    fn emit(self: *ExtCompiler, op: GpuOp) Allocator.Error!void {
        assert(self.ops.items.len < max_work);
        assert(self.tape_start <= self.ops.items.len);
        try self.ops.append(self.ctx.gpa, op);
    }

    fn pc(self: *const ExtCompiler) u32 {
        assert(self.tape_start <= self.ops.items.len);
        const rel: u32 = @intCast(self.ops.items.len - self.tape_start);
        assert(rel <= self.ops.items.len);
        return rel;
    }

    fn emit_jump(self: *ExtCompiler, op: GpuOp) Allocator.Error!u32 {
        const at = self.pc();
        try self.emit(op);
        assert(at < self.pc());
        return at;
    }

    fn patch_jump(self: *ExtCompiler, at: u32) void {
        const target = self.pc();
        assert(at < target);
        const slot = &self.ops.items[self.tape_start + at];
        switch (slot.*) {
            .jump => |*j| j.* = target,
            .jump_if_false => |*j| j.* = target,
            .jump_if_true => |*j| j.* = target,
            else => unreachable,
        }
        assert(target == self.pc());
    }

    fn begin_tape(self: *ExtCompiler) void {
        assert(self.ops.items.len <= std.math.maxInt(u32));
        self.tape_start = @intCast(self.ops.items.len);
        assert(self.pc() == 0);
    }

    fn end_tape(self: *const ExtCompiler) ir.Range {
        assert(self.tape_start <= self.ops.items.len);
        const len: u32 = @intCast(self.ops.items.len - self.tape_start);
        assert(self.tape_start + len == self.ops.items.len);
        return .{ .start = self.tape_start, .len = len };
    }

    fn read_bit_item_op(self: *const ExtCompiler, bi: BitItem) GpuOp {
        assert(bi.bit_off < 512);
        assert(self.prime_depth <= 8);
        return if (self.prime_depth > 0 or bi.source == .next)
            .{ .read_next_bit = bi.bit_off }
        else
            .{ .read_bit = bi.bit_off };
    }

    fn lookup_sym(self: *const ExtCompiler, name: ast.StrId) ?*const SymBinding {
        assert(name < self.ctx.env.strings.count());
        var i = self.binds.items.len;
        while (i > 0) {
            i -= 1;
            if (self.binds.items[i].name == name) return &self.binds.items[i];
        }
        assert(i == 0);
        return null;
    }

    fn has_local_bind(self: *const ExtCompiler) bool {
        assert(self.binds.items.len <= max_work);
        for (self.binds.items) |b| {
            if (b.kind == .local_val) return true;
        }
        assert(self.next_local <= 15);
        return false;
    }

    fn var_mask(self: *const ExtCompiler, vi: u32) WordVal {
        assert(vi < self.vars.len);
        const v = self.vars[vi];
        assert(v.offset + v.width <= self.total_bits);
        var m = gpu_ir.word_zero;
        var off: u32 = v.offset;
        const end: u32 = v.offset + v.width;
        while (off < end) : (off += 1) {
            m = gpu_ir.word_set_bit(self.word_kind, m, off);
        }
        return m;
    }

    fn dom_mask(self: *const ExtCompiler, off: u16, bits: u16) WordVal {
        assert(off + bits <= self.total_bits);
        var m = gpu_ir.word_zero;
        var i: u32 = 0;
        while (i < bits) : (i += 1) {
            m = gpu_ir.word_set_bit(self.word_kind, m, off + i);
        }
        assert(bits == 0 or !gpu_ir.word_eql(self.word_kind, m, gpu_ir.word_zero));
        return m;
    }

    const PlaceStep = union(enum) { key: Id, field: ast.StrId };

    /// Resolves a static state place like `v`, `v[k1]`, `v[k1][k2].field`, or `@`.
    fn eval_const_fcn_key(self: *const ExtCompiler, cur: Term, fargs: []const ast.NodeId) Err!?Id {
        assert(fargs.len > 0 and fargs.len <= 8);
        assert(cur.env < self.ctx.env.cells.items.len);
        if (fargs.len == 1) return self.ctx.eval_const(cur.with(fargs[0]));
        var tvals: [8]Id = undefined;
        for (fargs, 0..) |fa, fi| {
            tvals[fi] = (try self.ctx.eval_const(cur.with(fa))) orelse return null;
        }
        return self.ctx.env.pool.mk_tuple(tvals[0..fargs.len]) catch |err|
            return map_eval_err(err);
    }

    fn resolve_place(self: *ExtCompiler, root: Term) Err!?Place {
        assert(root.node < self.ctx.store.nodes.items.len);
        assert(root.env < self.ctx.env.cells.items.len);
        var steps: [16]PlaceStep = undefined;
        var step_len: usize = 0;
        var cur = root;
        var base_place: ?Place = null;
        var is_primed = self.prime_depth > 0;

        for (0..32) |_| {
            cur = try self.ctx.expand(cur);
            const n = self.ctx.expr(cur);
            if (n == .at_val) {
                base_place = self.at_place orelse return null;
                break;
            }
            if (n == .op and n.op.kind == .prime) {
                const xs = self.ctx.args(n.op.args);
                if (xs.len != 1) return null;
                is_primed = true;
                cur = cur.with(xs[0]);
                continue;
            }
            if (n == .ident and n.ident.module_alias == none) {
                if (self.lookup_sym(n.ident.name)) |sb| {
                    if (sb.kind == .term_alias) {
                        cur = sb.kind.term_alias;
                        continue;
                    }
                    return null;
                }
                if (self.ctx.variable_of(cur)) |vi| {
                    base_place = .{
                        .dom = self.vars[vi].dom,
                        .off = self.vars[vi].offset,
                        .source = if (is_primed) .next else .current,
                        .var_idx = @intCast(vi),
                    };
                    break;
                }
                return null;
            }
            if (n == .fcn_apply) {
                const fargs = self.ctx.args(n.fcn_apply.args);
                if (fargs.len == 0 or fargs.len > 8 or step_len >= steps.len) return null;
                const kv = (try self.eval_const_fcn_key(cur, fargs)) orelse return null;
                steps[step_len] = .{ .key = kv };
                step_len += 1;
                cur = cur.with(n.fcn_apply.fcn);
                continue;
            }
            if (n == .field_access) {
                if (step_len >= steps.len) return null;
                steps[step_len] = .{ .field = n.field_access.field };
                step_len += 1;
                cur = cur.with(n.field_access.rec);
                continue;
            }
            return null;
        }
        const base = base_place orelse return null;
        return self.apply_place_steps(base, steps[0..step_len]);
    }

    fn apply_place_steps(
        self: *const ExtCompiler,
        base: Place,
        steps: []const PlaceStep,
    ) Err!?Place {
        assert(base.dom < self.pool.nodes.items.len);
        assert(steps.len <= 16);
        var place = base;
        var i = steps.len;
        while (i > 0) {
            i -= 1;
            const node = self.pool.nodes.items[place.dom];
            switch (steps[i]) {
                .key => |kv| {
                    if (node.kind != .function) return null;
                    const f = node.kind.function;
                    const ki = (try self.ctx.find_val(f.keys, kv)) orelse return error.Bail;
                    place.dom = f.elem;
                    place.off += @as(u16, @intCast(ki)) * f.elem_bits;
                    place.var_idx = null;
                },
                .field => |fname| {
                    if (node.kind != .record) return null;
                    var found: ?RecFieldDom = null;
                    for (node.kind.record) |rf| {
                        if (rf.name == fname) {
                            found = rf;
                            break;
                        }
                    }
                    const rf = found orelse return error.Bail;
                    place.dom = rf.dom;
                    place.off += rf.rel_off;
                    place.var_idx = null;
                },
            }
        }
        assert(place.off <= self.total_bits);
        return place;
    }

    const BitSetLayer = union(enum) {
        filter: struct { term: Term, bound: ast.Bound, pred: ast.NodeId },
        diff: []const Id,
    };

    /// Resolves a term to a finite `[]const BitItem` (wide/narrow subset place, nested static
    /// `set_filter`, `set_diff`, or LET-bound `filtered_set` / `term_alias`). Iterative only.
    fn resolve_bit_set(self: *ExtCompiler, root: Term) Err!?[]const BitItem {
        assert(root.node < self.ctx.store.nodes.items.len);
        assert(root.env < self.ctx.env.cells.items.len);
        var layers: [16]BitSetLayer = undefined;
        var depth: usize = 0;
        var cur = root;
        var base: ?[]const BitItem = null;
        for (0..32) |_| {
            if (self.lookup_bit_set_sym(cur)) |res| switch (res) {
                .items => |it| {
                    base = it;
                    break;
                },
                .alias => |al| {
                    cur = al;
                    continue;
                },
                .stop => return null,
            };
            const t = try self.ctx.expand(cur);
            if (self.lookup_bit_set_sym(t)) |res| switch (res) {
                .items => |it| {
                    base = it;
                    break;
                },
                .alias => |al| {
                    cur = al;
                    continue;
                },
                .stop => return null,
            };
            const n = self.ctx.expr(t);
            if (n == .set_filter) {
                if (depth >= layers.len) return null;
                layers[depth] = .{ .filter = .{
                    .term = t,
                    .bound = n.set_filter.bound,
                    .pred = n.set_filter.pred,
                } };
                depth += 1;
                cur = t.with(n.set_filter.bound.set_node);
                continue;
            }
            if (n == .op and n.op.kind == .set_diff) {
                const xs = self.ctx.args(n.op.args);
                if (xs.len != 2 or depth >= layers.len) return null;
                const rv = (try self.ctx.eval_const(t.with(xs[1]))) orelse return null;
                layers[depth] = .{ .diff = try self.ctx.enumerate_set(rv, max_items) };
                depth += 1;
                cur = t.with(xs[0]);
                continue;
            }
            if (try self.resolve_place(t)) |pl| {
                const bnode = self.pool.nodes.items[pl.dom];
                if (bnode.kind != .subset) return null;
                base = try self.place_bit_items(pl, bnode.kind.subset);
                break;
            }
            return null;
        }
        return self.apply_bit_set_layers(base orelse return null, layers[0..depth]);
    }

    const SymBitRes = union(enum) { items: []const BitItem, alias: Term, stop };

    fn lookup_bit_set_sym(self: *const ExtCompiler, t: Term) ?SymBitRes {
        assert(t.node < self.ctx.store.nodes.items.len);
        assert(t.env < self.ctx.env.cells.items.len);
        const n = self.ctx.expr(t);
        if (n != .ident or n.ident.module_alias != none) return null;
        const sb = self.lookup_sym(n.ident.name) orelse return null;
        return switch (sb.kind) {
            .filtered_set => |items| .{ .items = items },
            .term_alias => |al| .{ .alias = al },
            .local_val => .stop,
        };
    }

    fn place_bit_items(
        self: *ExtCompiler,
        pl: Place,
        elems: []const Id,
    ) Err![]const BitItem {
        assert(pl.off <= self.total_bits);
        assert(elems.len <= max_subset_elems);
        const out = try self.ctx.gpa.alloc(BitItem, elems.len);
        for (elems, out, 0..) |el, *dst, idx| {
            dst.* = .{
                .bit_off = pl.off + @as(u16, @intCast(idx)),
                .val = el,
                .source = pl.source,
            };
        }
        return out;
    }

    fn apply_bit_set_layers(
        self: *ExtCompiler,
        base: []const BitItem,
        layers: []const BitSetLayer,
    ) Err!?[]const BitItem {
        assert(layers.len <= 16);
        assert(base.len <= max_subset_elems);
        var items = base;
        var k = layers.len;
        while (k > 0) {
            k -= 1;
            var out: std.ArrayList(BitItem) = .empty;
            switch (layers[k]) {
                .filter => |fl| {
                    for (items) |bi| {
                        const bt = try self.ctx.bind_bound(fl.term, fl.bound, bi.val);
                        const keep = (try self.eval_static_filter(bt.with(fl.pred))) orelse
                            return null;
                        if (keep) try out.append(self.ctx.gpa, bi);
                    }
                },
                .diff => |rem| {
                    for (items) |bi| {
                        if ((try self.ctx.find_val(rem, bi.val)) == null) {
                            try out.append(self.ctx.gpa, bi);
                        }
                    }
                },
            }
            items = out.items;
        }
        return items;
    }

    /// Evaluates a predicate that may be constant (returns true/false) or state-dependent (null).
    fn eval_static_filter(self: *ExtCompiler, pred: Term) Err!?bool {
        assert(pred.node < self.ctx.store.nodes.items.len);
        const val = (try self.ctx.eval_const(pred)) orelse return null;
        if (self.ctx.env.pool.tag(val) != .bool_v) return error.Bail;
        const b = self.ctx.env.pool.get(val).i != 0;
        assert(self.ctx.env.pool.tag(val) == .bool_v);
        return b;
    }

    fn val_kind_of_dom(self: *const ExtCompiler, id: DomId) Err!ValKind {
        assert(id < self.pool.nodes.items.len);
        const node = self.pool.nodes.items[id];
        assert(node.bits < 512);
        return switch (node.kind) {
            .boolean => .boolean,
            .integer => |r| .{ .int = r },
            .enumeration => |xs| .{ .enum_vals = xs },
            .subset => |xs| if (xs.len <= 64) .{ .narrow_set = xs } else error.Bail,
            else => error.Bail,
        };
    }

    fn encode_const_for_kind(self: *ExtCompiler, val: Id, want: ValKind) Err!u64 {
        const p = &self.ctx.env.pool;
        assert(val != none);
        switch (want) {
            .boolean => {
                if (p.tag(val) != .bool_v) return error.Bail;
                return @intFromBool(p.get(val).i != 0);
            },
            .int => |r| {
                if (p.tag(val) != .int_v) return error.Bail;
                const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
                if (iv < r.lo or iv > r.hi) return error.Bail;
                return ir.int_value(iv);
            },
            .enum_vals => |xs| {
                const idx = (try self.ctx.find_val(xs, val)) orelse return error.Bail;
                assert(idx < xs.len);
                return idx;
            },
            .narrow_set => |xs| {
                const elems = try self.ctx.enumerate_set(val, 64);
                var mask: u64 = 0;
                for (elems) |el| {
                    const idx = (try self.ctx.find_val(xs, el)) orelse return error.Bail;
                    mask |= @as(u64, 1) << @intCast(idx);
                }
                return mask;
            },
        }
    }

    fn infer_const_val_kind(self: *ExtCompiler, val: Id) Err!ValKind {
        const p = &self.ctx.env.pool;
        assert(val != none);
        const tag = p.tag(val);
        assert(tag != .set_enum or p.get(val).n <= max_items);
        return switch (tag) {
            .bool_v => .boolean,
            .int_v => blk: {
                const iv = std.math.cast(i32, p.int_of(val)) orelse return error.Bail;
                break :blk .{ .int = .{ .lo = iv, .hi = iv } };
            },
            else => error.Bail,
        };
    }

    // ---------------------------------------------------------------------
    // Iterative Scalar Expression Compiler (Zero Recursion via Explicit Stack)
    // ---------------------------------------------------------------------

    const ExprTask = union(enum) {
        eval: struct { term: Term, hint: ?ValKind = null },
        coerce: ValKind,
        emit_op: GpuOp,
        patch: u32,
        after_if: struct { yes: Term, no: Term, hint: ?ValKind },
        after_if_yes: struct { no: Term, hint: ?ValKind, j_false: u32 },
        after_if_no: struct { yes_kind: ValKind, j_end: u32 },
        case_step: *CaseState,
        case_after_guard: *CaseState,
        case_after_body: *CaseState,
        case_after_tail: *CaseState,
        imp_after_lhs: Term,
        imp_after_rhs: u32,
        junc: *JuncState,
        junc_step: *JuncState,
        eq_cmp: struct { rhs: Term },
        ne_cmp: struct { rhs: Term },
        eq_finish: struct { lhs_kind: ValKind, neg: bool },
        bin_int: struct { rhs: Term, op: GpuOp },
        set_bin: struct { rhs: Term, op: GpuOp },
        member_in_set: struct { set_term: Term },
        member_in_narrow_after: struct { elem_term: Term },
        member_in_narrow_test: []const Id,
        field_proj: ast.StrId,
        fcn_idx_after: struct {
            layout: u32,
            source: ir.StateSource,
            key_kind: ValKind,
            out_kind: ValKind,
        },
        prime_pop,
        ctx_restore: struct { prime_depth: u32, at_place: ?Place },
        unch_check: Term,
        box_after_a: Term,
        box_after_unch: u32,
        point_eq: *PointEqState,
        point_eq_rhs: struct {
            st: *PointEqState,
            rhs: Term,
            rhs_prime: bool,
            rhs_pl: ?Place,
            rhs_at: ?Place,
        },
        point_eq_check: *PointEqState,
        narrow_quant_after: *NarrowQuantState,
        narrow_quant_step: *NarrowQuantState,
        narrow_quant_body_after: *NarrowQuantState,
        choose_item: *ChooseState,
        choose_check: *ChooseState,
        set_mask_item: *SetMaskState,
        set_mask_or: *SetMaskState,
        quant_item: *QuantState,
        quant_step: *QuantState,
        mquant_item: *MultiQuantState,
        mquant_step: *MultiQuantState,
        fold_lut: struct { def_id: ast.DefId, def_scope: u32 },
        dyn_rec_idx: *DynRecState,
        dyn_rec_after: *DynRecState,
        let_pop: struct { bind_len: usize, next_loc: u4 },
        store_let: struct { name: ast.StrId, slot: u4 },
    };

    const CaseState = struct {
        term: Term,
        arms: []const ast.CaseArm,
        other: ast.NodeId,
        hint: ?ValKind,
        idx: usize = 0,
        skip_jump: ?u32 = null,
        end_jumps: std.ArrayList(u32) = .empty,
        out_kind: ?ValKind = null,
    };

    const JuncState = struct {
        terms: []const Term,
        idx: usize = 0,
        is_all: bool,
        is_unchanged: bool = false,
        exits: std.ArrayList(u32) = .empty,
    };

    const ChooseState = struct {
        items: []const BitItem,
        idx: usize = 0,
        bound: ast.Bound,
        pred: Term,
        proj_field: ?ast.StrId,
        out_kind: ValKind,
        end_jumps: std.ArrayList(u32) = .empty,
    };

    const SetMaskState = struct {
        items: []const Id,
        idx: usize = 0,
        bound: ast.Bound,
        pred: Term,
        out_kind: ValKind,
    };

    const no_quant_bit: u16 = std.math.maxInt(u16);

    const QuantState = struct {
        is_forall: bool,
        items: []const Id,
        bit_offs: ?[]const u16,
        negate_bits: bool = false,
        idx: usize = 0,
        skip_jump: ?u32 = null,
        bound: ast.Bound,
        body: Term,
        exits: std.ArrayList(u32) = .empty,
    };

    const MultiQuantState = struct {
        is_forall: bool,
        bounds: []const ast.Bound,
        body_node: ast.NodeId,
        frames: [8]QuantFrame = undefined,
        sp: usize = 0,
        bit_skips: [8]?u32 = @splat(null),
        exits: std.ArrayList(u32) = .empty,
    };

    const PointEqPair = struct {
        lhs: Term,
        lhs_prime: bool,
        lhs_pl: ?Place = null,
        lhs_at: ?Place = null,
        rhs: Term,
        rhs_prime: bool,
        rhs_pl: ?Place = null,
        rhs_at: ?Place = null,
    };

    const PointEqState = struct {
        pairs: []const PointEqPair,
        idx: usize = 0,
        neg: bool = false,
        exits: std.ArrayList(u32) = .empty,
    };

    const NarrowQuantState = struct {
        is_forall: bool,
        bound: ast.Bound,
        body: Term,
        slot: u4 = 0,
        items: []const Id = &.{},
        idx: usize = 0,
        skip_jump: ?u32 = null,
        exits: std.ArrayList(u32) = .empty,
    };

    const DynRecState = struct {
        term: Term,
        field_nodes: []const ast.FieldNode = &.{},
        tuple_nodes: []const ast.NodeId = &.{},
        is_tuple: bool = false,
        target_elems: []const Id,
        target_base_off: u16,
        is_wide_bitset: bool,
        patch_bit_after: bool = false,
        field_names: []ast.StrId = &.{},
        const_vals: []?Id,
        dyn_indices: std.ArrayList(usize) = .empty,
        dyn_kinds: std.ArrayList(ValKind) = .empty,
        dyn_cards: std.ArrayList(u32) = .empty,
        prod: usize = 1,
        idx: usize = 0,
        cur_field_idx: usize = 0,
    };

    fn compile_expr(self: *ExtCompiler, root: Term, hint: ?ValKind) Err!ValKind {
        assert(root.node < self.ctx.store.nodes.items.len);
        assert(root.env < self.ctx.env.cells.items.len);
        const saved_ops = self.ops.items.len;
        const saved_binds = self.binds.items.len;
        const saved_loc = self.next_local;
        const saved_prime = self.prime_depth;
        return self.compile_expr_inner(root, hint) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => {
                if (hint != null and saved_prime == 0) {
                    self.ops.shrinkRetainingCapacity(saved_ops);
                    self.binds.shrinkRetainingCapacity(saved_binds);
                    self.next_local = saved_loc;
                    self.prime_depth = saved_prime;
                    var lk: ValKind = hint.?;
                    if (!self.has_local_bind() and
                        try self.try_emit_host_scalar(root, hint.?, &lk))
                    {
                        return lk;
                    }
                }
                return error.Bail;
            },
        };
    }

    fn compile_bool_expr(self: *ExtCompiler, root: Term) Err!void {
        assert(root.node < self.ctx.store.nodes.items.len);
        const got = try self.compile_expr(root, .boolean);
        try self.emit_coerce_kind(got, .boolean);
        assert(self.ops.items.len >= self.tape_start);
    }

    fn compile_int_expr(self: *ExtCompiler, root: Term) Err!void {
        assert(root.node < self.ctx.store.nodes.items.len);
        const got = try self.compile_expr(root, any_int_kind);
        try self.emit_coerce_kind(got, any_int_kind);
        assert(self.ops.items.len >= self.tape_start);
    }

    fn compile_expr_inner(self: *ExtCompiler, root: Term, hint: ?ValKind) Err!ValKind {
        assert(root.node < self.ctx.store.nodes.items.len);
        assert(root.env < self.ctx.env.cells.items.len);
        var work: std.ArrayList(ExprTask) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = root, .hint = hint } });
        var last_kind: ValKind = hint orelse .boolean;
        var steps: u32 = 0;
        while (work.pop()) |task| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            try self.run_expr_task(&work, task, &last_kind);
        }
        assert(steps > 0);
        return last_kind;
    }

    fn val_kind_to_dom(self: *ExtCompiler, vk: ValKind) Err!DomId {
        assert(self.pool.nodes.items.len < max_work);
        const did: DomId = switch (vk) {
            .boolean => try self.pool.add(.boolean),
            .int => |r| try self.pool.add(.{ .integer = r }),
            .enum_vals => |xs| try self.pool.add(.{ .enumeration = xs }),
            .narrow_set => |xs| try self.pool.add(.{ .subset = xs }),
        };
        assert(did < self.pool.nodes.items.len);
        return did;
    }

    fn try_emit_host_scalar(
        self: *ExtCompiler,
        term: Term,
        hint: ValKind,
        last_kind: *ValKind,
    ) Err!bool {
        assert(term.node < self.ctx.store.nodes.items.len);
        if (self.has_local_bind() or self.prime_depth != 0) return false;
        if (try self.has_at_in_term(term)) return false;
        if (!self.host_region_budget_ok()) return false;
        const mark = self.pool.nodes.items.len;
        const tdom = self.val_kind_to_dom(hint) catch return false;
        const rid = host_lower.register_region(
            self.ctx,
            self.vars,
            self.word_kind,
            &self.host_regions,
            .{ .term = term, .kind = .eval_scalar, .target_dom = tdom },
        ) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => {
                self.pool.nodes.shrinkRetainingCapacity(mark);
                return false;
            },
        };
        try self.emit(.{ .host_eval_scalar = rid });
        last_kind.* = hint;
        assert(rid < self.host_regions.items.len);
        return true;
    }

    fn emit_host_write_place(self: *ExtCompiler, pl: Place, rhs: Term, patch: bool) Err!void {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(rhs.node < self.ctx.store.nodes.items.len);
        if (self.has_local_bind() or self.prime_depth != 0) return error.Bail;
        if (try self.has_at_in_term(rhs)) return error.Bail;
        if (!self.host_region_budget_ok()) return error.Bail;
        const bits = self.pool.nodes.items[pl.dom].bits;
        const rid = try host_lower.register_region(
            self.ctx,
            self.vars,
            self.word_kind,
            &self.host_regions,
            .{
                .term = rhs,
                .kind = .write_place,
                .target_dom = pl.dom,
                .target_off = pl.off,
                .target_bits = bits,
                .target_patch = patch,
            },
        );
        try self.emit(.{ .host_write_place = rid });
    }

    fn eval_node_or_host(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        term: Term,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(term.node < self.ctx.store.nodes.items.len);
        const saved_ops = self.ops.items.len;
        const saved_work = work.items.len;
        self.compile_node(work, term, hint, last_kind) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => {
                if (hint != null and !self.has_local_bind() and self.prime_depth == 0) {
                    self.ops.shrinkRetainingCapacity(saved_ops);
                    work.shrinkRetainingCapacity(saved_work);
                    if (try self.try_emit_host_scalar(term, hint.?, last_kind)) return;
                }
                return error.Bail;
            },
        };
        assert(self.ops.items.len >= saved_ops);
    }

    fn run_expr_task(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        task: ExprTask,
        last_kind: *ValKind,
    ) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        assert(self.prime_depth <= 8);
        switch (task) {
            .eval => |ev| try self.eval_node_or_host(work, ev.term, ev.hint, last_kind),
            .coerce => |want| {
                try self.emit_coerce_kind(last_kind.*, want);
                last_kind.* = want;
            },
            .emit_op => |op| try self.emit_expr_op(op, last_kind),
            .patch => |at| self.patch_jump(at),
            .prime_pop => {
                assert(self.prime_depth > 0);
                self.prime_depth -= 1;
            },
            .after_if => |a| try self.step_after_if(work, a.yes, a.no, a.hint, last_kind.*),
            .after_if_yes => |a| try self.step_after_if_yes(
                work,
                a.no,
                a.hint,
                a.j_false,
                last_kind.*,
            ),
            .after_if_no => |a| try self.step_after_if_no(a.yes_kind, a.j_end, last_kind),
            .case_step => |cs| try self.step_expr_case(work, cs, last_kind),
            .case_after_guard => |cs| try self.step_case_after_guard(work, cs, last_kind.*),
            .case_after_body => |cs| try self.step_case_after_body(work, cs, last_kind.*),
            .case_after_tail => |cs| try self.step_case_after_tail(cs, last_kind),
            .imp_after_lhs => |rhs| {
                try self.emit_coerce_kind(last_kind.*, .boolean);
                const jf = try self.emit_jump(.{ .jump_if_false = 0 });
                try work.append(self.ctx.gpa, .{ .imp_after_rhs = jf });
                try work.append(self.ctx.gpa, .{ .coerce = .boolean });
                try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = .boolean } });
            },
            .imp_after_rhs => |jf| {
                const jend = try self.emit_jump(.{ .jump = 0 });
                self.patch_jump(jf);
                try self.emit(.{ .push = 1 });
                self.patch_jump(jend);
                last_kind.* = .boolean;
            },
            .junc => |j| try self.step_junc(work, j, last_kind),
            .junc_step => |j| {
                try self.emit_coerce_kind(last_kind.*, .boolean);
                const jop: GpuOp = if (j.is_all)
                    .{ .jump_if_false = 0 }
                else
                    .{ .jump_if_true = 0 };
                try j.exits.append(self.ctx.gpa, try self.emit_jump(jop));
                try work.append(self.ctx.gpa, .{ .junc = j });
            },
            else => try self.run_expr_task_ext(work, task, last_kind),
        }
    }

    fn step_after_if(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        yes: Term,
        no: Term,
        hint: ?ValKind,
        cond_kind: ValKind,
    ) Err!void {
        assert(yes.node < self.ctx.store.nodes.items.len);
        assert(no.node < self.ctx.store.nodes.items.len);
        try self.emit_coerce_kind(cond_kind, .boolean);
        const jf = try self.emit_jump(.{ .jump_if_false = 0 });
        try work.append(self.ctx.gpa, .{ .after_if_yes = .{
            .no = no,
            .hint = hint,
            .j_false = jf,
        } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = yes, .hint = hint } });
    }

    fn step_after_if_yes(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        no: Term,
        hint: ?ValKind,
        j_false: u32,
        yes_got: ValKind,
    ) Err!void {
        assert(no.node < self.ctx.store.nodes.items.len);
        assert(j_false < self.ops.items.len);
        var yes_kind = yes_got;
        if (hint) |h| {
            if (h != .int and try self.can_coerce_lossless(yes_got, h)) {
                try self.emit_coerce_lossless(yes_got, h);
                yes_kind = h;
            }
        }
        const jend = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(j_false);
        try work.append(self.ctx.gpa, .{ .after_if_no = .{ .yes_kind = yes_kind, .j_end = jend } });
        try work.append(self.ctx.gpa, .{ .eval = .{
            .term = no,
            .hint = branch_eval_hint(yes_kind),
        } });
    }

    fn step_after_if_no(
        self: *ExtCompiler,
        yes_kind: ValKind,
        j_end: u32,
        last_kind: *ValKind,
    ) Err!void {
        assert(j_end < self.ops.items.len);
        const no_kind = last_kind.*;
        try self.emit_coerce_lossless(no_kind, yes_kind);
        self.patch_jump(j_end);
        last_kind.* = if (yes_kind == .int and no_kind == .int)
            .{ .int = union_int_range(yes_kind.int, no_kind.int) }
        else
            yes_kind;
        assert(self.ops.items.len > j_end);
    }

    fn run_expr_task_ext(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        task: ExprTask,
        last_kind: *ValKind,
    ) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        assert(self.prime_depth <= 8);
        switch (task) {
            .eq_cmp, .ne_cmp => {
                const rhs = if (task == .eq_cmp) task.eq_cmp.rhs else task.ne_cmp.rhs;
                try self.step_eq_after_lhs(work, rhs, task == .ne_cmp, last_kind);
            },
            .eq_finish => |ef| try self.emit_eq_kinds(ef.lhs_kind, last_kind.*, ef.neg, last_kind),
            .bin_int => |b| {
                try self.emit_coerce_kind(last_kind.*, any_int_kind);
                try work.append(self.ctx.gpa, .{ .emit_op = b.op });
                try work.append(self.ctx.gpa, .{ .coerce = any_int_kind });
                const ev: ExprTask = .{ .eval = .{ .term = b.rhs, .hint = any_int_kind } };
                try work.append(self.ctx.gpa, ev);
            },
            .set_bin => |sb| try self.step_set_bin(work, sb.rhs, sb.op, last_kind),
            .member_in_set => |m| try self.finish_member_in_set(work, m.set_term, last_kind),
            .member_in_narrow_after => |mn| try self.step_member_in_narrow(
                work,
                mn.elem_term,
                last_kind,
            ),
            .member_in_narrow_test => |univ| try self.emit_member_in_narrow_test(univ, last_kind),
            .ctx_restore => |cr| {
                self.prime_depth = cr.prime_depth;
                self.at_place = cr.at_place;
            },
            .field_proj => |fname| try self.emit_enum_field_proj(fname, last_kind),
            .unch_check => |vt| try self.push_unchanged_check(work, vt, last_kind),
            .box_after_a => |vterm| try self.begin_box_unchanged(work, vterm, last_kind),
            .box_after_unch => |hit| {
                const done = try self.emit_jump(.{ .jump = 0 });
                self.patch_jump(hit);
                try self.emit(.{ .push = 1 });
                self.patch_jump(done);
                last_kind.* = .boolean;
            },
            .point_eq => |st| try self.step_point_eq(work, st, last_kind),
            .point_eq_rhs => |pr| try self.step_point_eq_rhs(
                work,
                pr.rhs,
                pr.rhs_prime,
                pr.rhs_pl,
                pr.rhs_at,
                last_kind,
            ),
            .point_eq_check => |st| {
                try st.exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_false = 0 }));
                try work.append(self.ctx.gpa, .{ .point_eq = st });
                last_kind.* = .boolean;
            },
            else => try self.run_expr_task_quant(work, task, last_kind),
        }
    }

    fn run_expr_task_quant(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        task: ExprTask,
        last_kind: *ValKind,
    ) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        assert(self.prime_depth <= 8);
        switch (task) {
            .narrow_quant_after => |nq| try self.step_narrow_quant_after(work, nq, last_kind),
            .narrow_quant_step => |nq| try self.step_narrow_quant_item(work, nq, last_kind),
            .narrow_quant_body_after => |nq| try self.step_narrow_quant_body_after(
                work,
                nq,
                last_kind,
            ),
            .choose_item => |cs| try self.step_choose_item(work, cs, last_kind),
            .choose_check => |cs| try self.step_choose_check(work, cs, last_kind),
            .set_mask_item => |sm| try self.step_set_mask(work, sm, last_kind),
            .set_mask_or => |sm| try self.step_set_mask_or(work, sm, last_kind),
            .quant_item => |qs| try self.step_quant_item(work, qs, last_kind),
            .quant_step => |qs| try self.step_quant_after(work, qs, last_kind),
            .mquant_item => |mq| try self.step_mquant_item(work, mq, last_kind),
            .mquant_step => |mq| try self.step_mquant_after(work, mq, last_kind),
            .fold_lut => |fl| {
                if (last_kind.* != .narrow_set or last_kind.narrow_set.len > max_fold_univ) {
                    return error.Bail;
                }
                try self.emit_fold_lut(last_kind.narrow_set, fl.def_id, fl.def_scope, last_kind);
            },
            .dyn_rec_idx => |dr| try self.step_dyn_rec(work, dr, last_kind),
            .dyn_rec_after => |dr| try self.step_dyn_rec_after(work, dr, last_kind.*),
            .let_pop => |lp| {
                self.binds.shrinkRetainingCapacity(lp.bind_len);
                self.next_local = lp.next_loc;
            },
            .store_let => |sl| {
                try self.emit(.{ .store_local = sl.slot });
                try self.binds.append(self.ctx.gpa, .{
                    .name = sl.name,
                    .kind = .{ .local_val = .{ .slot = sl.slot, .vk = last_kind.* } },
                });
            },
            .fcn_idx_after => |fi| {
                try self.emit_coerce_kind(last_kind.*, fi.key_kind);
                try self.emit(.{ .fcn_index = .{ .layout = fi.layout, .source = fi.source } });
                last_kind.* = fi.out_kind;
            },
            else => unreachable,
        }
    }

    fn emit_expr_op(self: *ExtCompiler, op: GpuOp, last_kind: *ValKind) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        if (op == .set_card and last_kind.* != .narrow_set) return error.Bail;
        try self.emit(op);
        switch (op) {
            .eq, .bool_not, .int_cmp, .set_subseteq, .set_bit_test, .int_in_range => {
                last_kind.* = .boolean;
            },
            .int_add, .int_sub, .int_mul, .int_div_floor, .int_mod, .int_neg => {
                last_kind.* = any_int_kind;
            },
            .set_card => {
                last_kind.* = .{ .int = .{ .lo = 0, .hi = 64 } };
            },
            else => {},
        }
        assert(self.ops.items.len > self.tape_start);
    }

    fn step_case_after_guard(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        cs: *CaseState,
        guard_kind: ValKind,
    ) Err!void {
        assert(cs.idx > 0 and cs.idx <= cs.arms.len);
        assert(self.tape_start <= self.ops.items.len);
        try self.emit_coerce_kind(guard_kind, .boolean);
        cs.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
        try work.append(self.ctx.gpa, .{ .case_after_body = cs });
        try work.append(self.ctx.gpa, .{ .eval = .{
            .term = cs.term.with(cs.arms[cs.idx - 1].body),
            .hint = branch_eval_hint(cs.out_kind orelse cs.hint),
        } });
    }

    fn merge_case_branch_kind(
        self: *ExtCompiler,
        cs: *CaseState,
        body_kind: ValKind,
    ) Err!void {
        assert(cs.idx <= cs.arms.len);
        assert(self.tape_start <= self.ops.items.len);
        if (cs.out_kind) |target| {
            try self.emit_coerce_lossless(body_kind, target);
            if (target == .int and body_kind == .int) {
                cs.out_kind = .{ .int = union_int_range(target.int, body_kind.int) };
            }
            return;
        }
        var out_k = body_kind;
        if (cs.hint) |h| {
            if (h != .int and try self.can_coerce_lossless(body_kind, h)) {
                try self.emit_coerce_lossless(body_kind, h);
                out_k = h;
            }
        }
        cs.out_kind = out_k;
    }

    fn step_case_after_body(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        cs: *CaseState,
        body_kind: ValKind,
    ) Err!void {
        assert(cs.idx <= cs.arms.len);
        assert(self.tape_start <= self.ops.items.len);
        try self.merge_case_branch_kind(cs, body_kind);
        try cs.end_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
        if (cs.skip_jump) |sj| {
            self.patch_jump(sj);
            cs.skip_jump = null;
        }
        try work.append(self.ctx.gpa, .{ .case_step = cs });
    }

    fn step_case_after_tail(
        self: *ExtCompiler,
        cs: *CaseState,
        last_kind: *ValKind,
    ) Err!void {
        assert(cs.idx <= cs.arms.len);
        assert(self.tape_start <= self.ops.items.len);
        try self.merge_case_branch_kind(cs, last_kind.*);
        for (cs.end_jumps.items) |ej| self.patch_jump(ej);
        last_kind.* = cs.out_kind.?;
    }

    fn step_junc(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        j: *JuncState,
        last_kind: *ValKind,
    ) Err!void {
        assert(j.idx <= j.terms.len);
        assert(self.tape_start <= self.ops.items.len);
        if (j.idx == j.terms.len) {
            try self.emit(.{ .push = @intFromBool(j.is_all) });
            const end_j = try self.emit_jump(.{ .jump = 0 });
            for (j.exits.items) |ex| self.patch_jump(ex);
            try self.emit(.{ .push = @intFromBool(!j.is_all) });
            self.patch_jump(end_j);
            last_kind.* = .boolean;
            return;
        }
        const term = j.terms[j.idx];
        j.idx += 1;
        try work.append(self.ctx.gpa, .{ .junc_step = j });
        if (j.is_unchanged) {
            try work.append(self.ctx.gpa, .{ .unch_check = term });
        } else {
            try work.append(self.ctx.gpa, .{ .eval = .{ .term = term, .hint = .boolean } });
        }
    }

    fn step_quant_item(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        qs: *QuantState,
        last_kind: *ValKind,
    ) Err!void {
        assert(qs.idx <= qs.items.len);
        assert(self.tape_start <= self.ops.items.len);
        if (qs.idx == qs.items.len) {
            try self.emit(.{ .push = @intFromBool(qs.is_forall) });
            const end_j = try self.emit_jump(.{ .jump = 0 });
            for (qs.exits.items) |ex| self.patch_jump(ex);
            try self.emit(.{ .push = @intFromBool(!qs.is_forall) });
            self.patch_jump(end_j);
            last_kind.* = .boolean;
            return;
        }
        const i = qs.idx;
        qs.idx += 1;
        const bt = try self.ctx.bind_bound(qs.body, qs.bound, qs.items[i]);
        if (qs.bit_offs) |offs| {
            const bit = offs[i];
            if (bit != no_quant_bit) {
                const read_op: GpuOp = if (self.prime_depth > 0)
                    .{ .read_next_bit = bit }
                else
                    .{ .read_bit = bit };
                try self.emit(read_op);
                qs.skip_jump = try self.emit_jump(
                    if (qs.negate_bits) .{ .jump_if_true = 0 } else .{ .jump_if_false = 0 },
                );
            }
        }
        try work.append(self.ctx.gpa, .{ .quant_step = qs });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = bt, .hint = .boolean } });
    }

    fn step_quant_after(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        qs: *QuantState,
        last_kind: *ValKind,
    ) Err!void {
        assert(qs.idx <= qs.items.len);
        try self.emit_coerce_kind(last_kind.*, .boolean);
        const jop: GpuOp = if (qs.is_forall) .{ .jump_if_false = 0 } else .{ .jump_if_true = 0 };
        try qs.exits.append(self.ctx.gpa, try self.emit_jump(jop));
        if (qs.skip_jump) |sk| {
            self.patch_jump(sk);
            qs.skip_jump = null;
        }
        last_kind.* = .boolean;
        try work.append(self.ctx.gpa, .{ .quant_item = qs });
        assert(qs.exits.items.len > 0);
    }

    fn step_choose_item(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        cs: *ChooseState,
        last_kind: *ValKind,
    ) Err!void {
        assert(cs.idx <= cs.items.len);
        if (cs.idx == cs.items.len) {
            try self.emit(.bail);
            for (cs.end_jumps.items) |j| self.patch_jump(j);
            last_kind.* = cs.out_kind;
            return;
        }
        const it = cs.items[cs.idx];
        try self.emit(self.read_bit_item_op(it));
        const j_absent = try self.emit_jump(.{ .jump_if_false = 0 });
        try work.append(self.ctx.gpa, .{ .patch = j_absent });
        try work.append(self.ctx.gpa, .{ .choose_check = cs });
        const bt = try self.ctx.bind_bound(cs.pred, cs.bound, it.val);
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = bt, .hint = .boolean } });
        assert(cs.idx < cs.items.len);
    }

    fn step_choose_check(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        cs: *ChooseState,
        last_kind: *ValKind,
    ) Err!void {
        assert(cs.idx < cs.items.len);
        try self.emit_coerce_kind(last_kind.*, .boolean);
        const it = cs.items[cs.idx];
        cs.idx += 1;
        const j_no = try self.emit_jump(.{ .jump_if_false = 0 });
        const out_val = if (cs.proj_field) |fnm|
            try extract_record_field(&self.ctx.env.pool, it.val, fnm)
        else
            it.val;
        const code = try self.encode_const_for_kind(out_val, cs.out_kind);
        try self.emit(.{ .push = code });
        try cs.end_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
        self.patch_jump(j_no);
        last_kind.* = cs.out_kind;
        // Patch the outer `j_absent` before continuing to next item
        if (work.items.len > 0 and work.items[work.items.len - 1] == .patch) {
            const p_task = work.pop().?;
            self.patch_jump(p_task.patch);
        }
        try work.append(self.ctx.gpa, .{ .choose_item = cs });
        assert(cs.idx <= cs.items.len);
    }

    fn step_set_mask(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        sm: *SetMaskState,
        last_kind: *ValKind,
    ) Err!void {
        assert(sm.idx <= sm.items.len);
        if (sm.idx == sm.items.len) {
            last_kind.* = sm.out_kind;
            return;
        }
        const bt = try self.ctx.bind_bound(sm.pred, sm.bound, sm.items[sm.idx]);
        try work.append(self.ctx.gpa, .{ .set_mask_or = sm });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = bt, .hint = .boolean } });
        assert(sm.idx < sm.items.len);
    }

    fn step_set_mask_or(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        sm: *SetMaskState,
        last_kind: *ValKind,
    ) Err!void {
        assert(sm.idx < sm.items.len);
        try self.emit_coerce_kind(last_kind.*, .boolean);
        const bit = @as(u64, 1) << @intCast(sm.idx);
        sm.idx += 1;
        const skip = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .push = bit });
        try self.emit(.set_union);
        self.patch_jump(skip);
        last_kind.* = sm.out_kind;
        try work.append(self.ctx.gpa, .{ .set_mask_item = sm });
        assert(sm.idx <= sm.items.len);
    }

    fn begin_box_unchanged(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        vterm: Term,
        last_kind: *ValKind,
    ) Err!void {
        assert(vterm.node < self.ctx.store.nodes.items.len);
        assert(self.prime_depth <= 8);
        try self.emit_coerce_kind(last_kind.*, .boolean);
        const hit = try self.emit_jump(.{ .jump_if_true = 0 });
        try work.append(self.ctx.gpa, .{ .box_after_unch = hit });
        try self.push_unchanged_check(work, vterm, last_kind);
    }

    fn push_unchanged_check(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        raw_v: Term,
        last_kind: *ValKind,
    ) Err!void {
        assert(raw_v.node < self.ctx.store.nodes.items.len);
        assert(self.prime_depth < 8);
        const vt = try self.ctx.expand(raw_v);
        const n = self.ctx.expr(vt);
        if (n == .op and n.op.kind == .tuple) {
            const xs = self.ctx.args(n.op.args);
            const terms = try self.ctx.gpa.alloc(Term, xs.len);
            for (xs, terms) |x, *dst| dst.* = vt.with(x);
            const js = try self.ctx.gpa.create(JuncState);
            js.* = .{ .terms = terms, .is_all = true, .is_unchanged = true };
            try work.append(self.ctx.gpa, .{ .junc = js });
            return;
        }
        if (try self.try_compile_composite_eq(work, vt, vt, true, false, false, last_kind)) return;
        self.prime_depth += 1;
        try work.append(self.ctx.gpa, .{ .eq_cmp = .{ .rhs = vt } });
        try work.append(self.ctx.gpa, .prime_pop);
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = vt, .hint = null } });
    }

    fn emit_enum_field_proj(
        self: *ExtCompiler,
        fname: ast.StrId,
        last_kind: *ValKind,
    ) Err!void {
        assert(fname < self.ctx.env.strings.count());
        if (last_kind.* != .enum_vals) return error.Bail;
        const recs = last_kind.enum_vals;
        assert(recs.len > 0);
        const p = &self.ctx.env.pool;
        const field_vals = try self.ctx.gpa.alloc(?Id, recs.len);
        var valid: std.ArrayList(Id) = .empty;
        var valid_mask: u64 = 0;
        for (recs, field_vals, 0..) |rv, *dst, idx| {
            if (extract_record_field(p, rv, fname)) |fv| {
                dst.* = fv;
                try valid.append(self.ctx.gpa, fv);
                if (idx < 64) valid_mask |= @as(u64, 1) << @intCast(idx);
            } else |_| {
                dst.* = null;
            }
        }
        if (valid.items.len == 0) return error.Bail;
        if (valid.items.len < recs.len) {
            try self.emit(.dup);
            if (recs.len <= 64) {
                try self.emit(.{ .int_in_bit_mask = .{ .base = 0, .mask = valid_mask } });
            } else {
                const ok_start: u32 = @intCast(self.tables.values.items.len);
                for (field_vals) |fv| {
                    try self.tables.values.append(self.ctx.gpa, @intFromBool(fv != null));
                }
                try self.emit(.{ .lut_lookup = .{ .start = ok_start, .len = @intCast(recs.len) } });
            }
            const ok_jmp = try self.emit_jump(.{ .jump_if_true = 0 });
            try self.emit(.bail);
            self.patch_jump(ok_jmp);
        }
        const out_kind = try infer_slice_val_kind(self.ctx.gpa, p, valid.items);
        const start: u32 = @intCast(self.tables.values.items.len);
        for (field_vals) |fv| {
            const enc: u64 = if (fv) |v| try self.encode_const_for_kind(v, out_kind) else 0;
            try self.tables.values.append(self.ctx.gpa, enc);
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(recs.len) } });
        last_kind.* = out_kind;
    }

    fn emit_fold_lut(
        self: *ExtCompiler,
        univ: []const Id,
        def_id: ast.DefId,
        def_scope: u32,
        last_kind: *ValKind,
    ) Err!void {
        assert(univ.len <= max_fold_univ);
        const count: usize = @as(usize, 1) << @intCast(univ.len);
        const d = self.ctx.store.defs.items[def_id];
        const params = ast.AstStore.get_slice(ast.Param, &self.ctx.store.params, d.params);
        if (params.len != 1) return error.Bail;
        const base_env = self.ctx.env.scopes.items[def_scope].root;
        const results = try self.ctx.gpa.alloc(Id, count);
        var buf: [max_fold_univ]Id = undefined;
        for (0..count) |mask| {
            var n: usize = 0;
            for (univ, 0..) |u_id, bi| {
                if ((mask & (@as(usize, 1) << @intCast(bi))) != 0) {
                    buf[n] = u_id;
                    n += 1;
                }
            }
            const set_id = self.ctx.env.pool.mk_set(buf[0..n]) catch |err|
                return map_eval_err(err);
            const cell = try self.ctx.emit_cell(base_env, params[0].name, .val, set_id, 0);
            const val = (try self.ctx.eval_const(.{ .node = d.body, .env = cell })) orelse
                return error.Bail;
            results[mask] = val;
        }
        const out_kind = try infer_slice_val_kind(self.ctx.gpa, &self.ctx.env.pool, results);
        const start: u32 = @intCast(self.tables.values.items.len);
        for (results) |rv| {
            try self.tables.values.append(
                self.ctx.gpa,
                try self.encode_const_for_kind(rv, out_kind),
            );
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(count) } });
        last_kind.* = out_kind;
        assert(count == @as(usize, 1) << @intCast(univ.len));
    }

    fn step_dyn_rec(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        dr: *DynRecState,
        last_kind: *ValKind,
    ) Err!void {
        const count = if (dr.is_tuple) dr.tuple_nodes.len else dr.field_nodes.len;
        assert(dr.idx <= count);
        assert(dr.target_elems.len > 0);
        while (dr.idx < count) {
            const fi = dr.idx;
            dr.idx += 1;
            const node_id = if (dr.is_tuple) dr.tuple_nodes[fi] else blk: {
                dr.field_names[fi] = dr.field_nodes[fi].name;
                break :blk dr.field_nodes[fi].node;
            };
            const ft = dr.term.with(node_id);
            if (try self.ctx.eval_const(ft)) |cv| {
                dr.const_vals[fi] = cv;
                continue;
            }
            dr.const_vals[fi] = null;
            dr.cur_field_idx = fi;
            try work.append(self.ctx.gpa, .{ .dyn_rec_after = dr });
            try work.append(self.ctx.gpa, .{ .eval = .{ .term = ft, .hint = null } });
            return;
        }
        try self.finish_dyn_rec(dr, last_kind);
        if (dr.patch_bit_after) try self.emit(.patch_bit_set_dyn);
    }

    fn step_dyn_rec_after(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        dr: *DynRecState,
        vk: ValKind,
    ) Err!void {
        const count = if (dr.is_tuple) dr.tuple_nodes.len else dr.field_nodes.len;
        assert(dr.cur_field_idx < count);
        const card = val_kind_card(vk) orelse return error.Bail;
        dr.prod *= card;
        if (dr.prod > max_lut_prod) return error.Bail;
        if (vk == .int and vk.int.lo != 0) {
            try self.emit(.{ .push = ir.int_value(vk.int.lo) });
            try self.emit(.int_sub);
        }
        if (dr.dyn_indices.items.len > 0) {
            if (self.next_local >= 15) return error.Bail;
            const tmp = self.next_local;
            try self.emit(.{ .store_local = tmp });
            try self.emit(.{ .push = ir.int_value(@intCast(card)) });
            try self.emit(.int_mul);
            try self.emit(.{ .load_local = tmp });
            try self.emit(.int_add);
        }
        try dr.dyn_indices.append(self.ctx.gpa, dr.cur_field_idx);
        try dr.dyn_kinds.append(self.ctx.gpa, vk);
        try dr.dyn_cards.append(self.ctx.gpa, card);
        try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
        assert(dr.dyn_indices.items.len == dr.dyn_cards.items.len);
    }

    fn finish_dyn_rec(self: *ExtCompiler, dr: *const DynRecState, last_kind: *ValKind) Err!void {
        if (dr.dyn_indices.items.len == 0) return error.Bail;
        assert(dr.prod <= max_lut_prod);
        assert(dr.dyn_indices.items.len == dr.dyn_cards.items.len);
        const p = &self.ctx.env.pool;
        const count = if (dr.is_tuple) dr.tuple_nodes.len else dr.field_names.len;
        const fvals = try self.ctx.gpa.alloc(Id, count);
        const start: u32 = @intCast(self.tables.values.items.len);
        for (0..dr.prod) |flat| {
            for (dr.const_vals, fvals) |cv, *dst| {
                if (cv) |v| dst.* = v;
            }
            var rem = flat;
            var di = dr.dyn_indices.items.len;
            while (di > 0) {
                di -= 1;
                const card = dr.dyn_cards.items[di];
                const digit = rem % card;
                rem /= card;
                const fi = dr.dyn_indices.items[di];
                fvals[fi] = switch (dr.dyn_kinds.items[di]) {
                    .boolean => p.mk_bool(digit != 0),
                    .int => |r| p.mk_int(@as(i64, r.lo) + @as(i64, @intCast(digit))) catch |err|
                        return map_eval_err(err),
                    .enum_vals => |xs| xs[digit],
                    .narrow_set => return error.Bail,
                };
            }
            const item_v = if (dr.is_tuple)
                p.mk_tuple(fvals) catch |err| return map_eval_err(err)
            else
                p.mk_record(dr.field_names, fvals) catch |err| return map_eval_err(err);
            const found = try self.ctx.find_val(dr.target_elems, item_v);
            const code: u64 = if (found) |idx|
                (if (dr.is_wide_bitset) @as(u64, dr.target_base_off) + idx else idx)
            else
                0xFFFF;
            try self.tables.values.append(self.ctx.gpa, code);
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(dr.prod) } });
        last_kind.* = if (dr.is_wide_bitset)
            .{ .int = .{ .lo = 0, .hi = 511 } }
        else
            .{ .enum_vals = dr.target_elems };
    }

    fn compile_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        root: Term,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(root.node < self.ctx.store.nodes.items.len);
        assert(root.env < self.ctx.env.cells.items.len);
        const rn = self.ctx.expr(root);
        if (rn == .ident and rn.ident.module_alias == none) {
            if (self.lookup_sym(rn.ident.name)) |sb| {
                switch (sb.kind) {
                    .local_val => |lv| {
                        try self.emit(.{ .load_local = lv.slot });
                        last_kind.* = lv.vk;
                        return;
                    },
                    .term_alias => |al| {
                        try work.append(self.ctx.gpa, .{ .eval = .{ .term = al, .hint = hint } });
                        return;
                    },
                    .filtered_set => return error.Bail,
                }
            }
        }
        const t = try self.ctx.expand(root);
        const n = self.ctx.expr(t);
        if (n == .at_val and self.at_val_kind != null) {
            try self.emit(.at);
            last_kind.* = self.at_val_kind.?;
            return;
        }

        if (n == .ident and n.ident.module_alias == none) {
            if (self.lookup_sym(n.ident.name)) |sb| {
                switch (sb.kind) {
                    .local_val => |lv| {
                        try self.emit(.{ .load_local = lv.slot });
                        last_kind.* = lv.vk;
                        return;
                    },
                    .term_alias => |al| {
                        try work.append(self.ctx.gpa, .{ .eval = .{ .term = al, .hint = hint } });
                        return;
                    },
                    .filtered_set => return error.Bail,
                }
            }
        }
        if (try self.ctx.eval_const(t)) |cv| {
            const vk = hint orelse try self.infer_const_val_kind(cv);
            try self.emit(.{ .push = try self.encode_const_for_kind(cv, vk) });
            last_kind.* = if (vk == .int and self.ctx.env.pool.tag(cv) == .int_v) blk: {
                const iv: i32 = @intCast(self.ctx.env.pool.int_of(cv));
                break :blk .{ .int = .{ .lo = iv, .hi = iv } };
            } else vk;
            return;
        }
        if (try self.resolve_place(t)) |pl| {
            const field = self.pool.scalar_field(pl.dom, pl.off, null) orelse return error.Bail;
            try self.emit(.{ .read_field = .{ .field = field, .source = pl.source } });
            last_kind.* = try self.val_kind_of_dom(pl.dom);
            return;
        }
        try self.compile_compound_node(work, t, n, hint, last_kind);
    }

    fn compile_compound_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        n: ast.Expr,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(t.node < self.ctx.store.nodes.items.len);
        assert(t.env < self.ctx.env.cells.items.len);
        switch (n) {
            .op => |op| try self.compile_op_node(work, t, op.kind, op.args, hint, last_kind),
            .if_expr => |ie| {
                if (try self.eval_static_filter(t.with(ie.cond))) |cv| {
                    const chosen = if (cv) ie.then_br else ie.else_br;
                    try work.append(self.ctx.gpa, .{ .eval = .{
                        .term = t.with(chosen),
                        .hint = hint,
                    } });
                    return;
                }
                const inferred = try self.infer_if_hint(
                    t.with(ie.then_br),
                    t.with(ie.else_br),
                );
                const eff_hint = choose_branch_hint(hint, inferred);
                try work.append(self.ctx.gpa, .{ .after_if = .{
                    .yes = t.with(ie.then_br),
                    .no = t.with(ie.else_br),
                    .hint = eff_hint,
                } });
                try work.append(self.ctx.gpa, .{ .eval = .{
                    .term = t.with(ie.cond),
                    .hint = .boolean,
                } });
            },
            .case_expr => |ce| try self.compile_case_expr(work, t, ce, hint),
            .apply => |ap| try self.compile_apply_node(work, t, ap, hint, last_kind),
            .field_access => |fa| try self.compile_field_access(work, t, fa, hint, last_kind),
            .quant => |q| try self.compile_quant_node(work, t, q, last_kind),
            .set_filter => |sf| try self.compile_set_filter_node(work, t, sf, last_kind),
            .set_map => |sm| try self.compile_set_map_node(t, sm, hint, last_kind),
            .choose => |ch| try self.compile_choose_or_minmax(work, t, ch, hint, last_kind),
            .let_in => |li| try self.compile_let_expr(work, t, li, hint),
            .record => |fields_r| try self.compile_dyn_record(work, t, fields_r, hint),
            .fcn_apply => |fa| try self.compile_dyn_fcn_apply(work, t, fa, hint, last_kind),
            else => return error.Bail,
        }
    }

    fn compile_op_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        kind: ast.OpKind,
        args_r: ast.RangeSlice,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        const xs = self.ctx.args(args_r);
        assert(xs.len > 0);
        assert(t.env < self.ctx.env.cells.items.len);
        switch (kind) {
            .not_op => {
                try work.append(self.ctx.gpa, .{ .emit_op = .bool_not });
                try work.append(self.ctx.gpa, .{ .coerce = .boolean });
                const eval_t: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
                try work.append(self.ctx.gpa, eval_t);
                last_kind.* = .boolean;
            },
            .and_op, .conj_list, .or_op, .disj_list => {
                const is_all = kind == .and_op or kind == .conj_list;
                const terms = try self.ctx.gpa.alloc(Term, xs.len);
                for (xs, terms) |x, *dst| dst.* = t.with(x);
                const js = try self.ctx.gpa.create(JuncState);
                js.* = .{ .terms = terms, .is_all = is_all };
                try work.append(self.ctx.gpa, .{ .junc = js });
            },
            .imp => {
                if (try self.eval_static_filter(t.with(xs[0]))) |av| {
                    if (!av) {
                        try self.emit(.{ .push = 1 });
                    } else {
                        try work.append(self.ctx.gpa, .{ .coerce = .boolean });
                        const ev: ExprTask = .{ .eval = .{
                            .term = t.with(xs[1]),
                            .hint = .boolean,
                        } };
                        try work.append(self.ctx.gpa, ev);
                    }
                    last_kind.* = .boolean;
                    return;
                }
                try work.append(self.ctx.gpa, .{ .imp_after_lhs = t.with(xs[1]) });
                const eval_t: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
                try work.append(self.ctx.gpa, eval_t);
                last_kind.* = .boolean;
            },
            .eqv => {
                assert(xs.len == 2);
                const e1: ExprTask = .{ .eval = .{ .term = t.with(xs[1]), .hint = .boolean } };
                const e0: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
                try work.append(self.ctx.gpa, .{ .emit_op = .eq });
                try work.append(self.ctx.gpa, .{ .coerce = .boolean });
                try work.append(self.ctx.gpa, e1);
                try work.append(self.ctx.gpa, .{ .coerce = .boolean });
                try work.append(self.ctx.gpa, e0);
                last_kind.* = .boolean;
            },
            .eq, .ne => try self.compile_eq_node(work, t, kind == .ne, xs, last_kind),
            .lt, .le, .gt, .ge => try self.compile_int_cmp_op(work, t, kind, xs, last_kind),
            .add, .sub, .mul, .div_floor, .mod_op, .neg => {
                try self.compile_int_arith_op(work, t, kind, xs, last_kind);
            },
            else => try self.compile_op_node_ext(work, t, kind, xs, hint, last_kind),
        }
    }

    fn compile_int_cmp_op(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        kind: ast.OpKind,
        xs: []const ast.NodeId,
        last_kind: *ValKind,
    ) Err!void {
        assert(xs.len == 2);
        assert(t.env < self.ctx.env.cells.items.len);
        const cmp: ir.IntCmp = switch (kind) {
            .lt => .lt,
            .le => .le,
            .gt => .gt,
            .ge => .ge,
            else => unreachable,
        };
        const ih: ValKind = .{ .int = .{
            .lo = std.math.minInt(i32),
            .hi = std.math.maxInt(i32),
        } };
        try work.append(self.ctx.gpa, .{ .bin_int = .{
            .rhs = t.with(xs[1]),
            .op = .{ .int_cmp = cmp },
        } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = t.with(xs[0]), .hint = ih } });
        last_kind.* = .boolean;
    }

    fn compile_int_arith_op(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        kind: ast.OpKind,
        xs: []const ast.NodeId,
        last_kind: *ValKind,
    ) Err!void {
        assert(xs.len >= 1);
        assert(t.env < self.ctx.env.cells.items.len);
        const ih: ValKind = .{ .int = .{
            .lo = std.math.minInt(i32),
            .hi = std.math.maxInt(i32),
        } };
        if (kind == .neg) {
            try work.append(self.ctx.gpa, .{ .emit_op = .int_neg });
            try work.append(self.ctx.gpa, .{ .coerce = ih });
            try work.append(self.ctx.gpa, .{ .eval = .{ .term = t.with(xs[0]), .hint = ih } });
            last_kind.* = ih;
            return;
        }
        const bop: GpuOp = switch (kind) {
            .add => .int_add,
            .sub => .int_sub,
            .mul => .int_mul,
            .div_floor => .int_div_floor,
            .mod_op => .int_mod,
            else => unreachable,
        };
        try work.append(self.ctx.gpa, .{ .bin_int = .{ .rhs = t.with(xs[1]), .op = bop } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = t.with(xs[0]), .hint = ih } });
        last_kind.* = ih;
    }

    fn compile_op_node_ext(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        kind: ast.OpKind,
        xs: []const ast.NodeId,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(xs.len > 0);
        assert(t.env < self.ctx.env.cells.items.len);
        switch (kind) {
            .cup, .cap, .set_diff => {
                const sop: GpuOp = switch (kind) {
                    .cup => .set_union,
                    .cap => .set_inter,
                    .set_diff => .set_diff,
                    else => unreachable,
                };
                try work.append(self.ctx.gpa, .{ .set_bin = .{ .rhs = t.with(xs[1]), .op = sop } });
                const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = hint } };
                try work.append(self.ctx.gpa, ev);
            },
            .in_set, .not_in_set => {
                try self.compile_in_set(work, t, kind == .not_in_set, xs, last_kind);
            },
            .subseteq => {
                const sub_ok = try self.try_compile_const_subseteq_bitset(
                    t.with(xs[0]),
                    t.with(xs[1]),
                    last_kind,
                );
                if (sub_ok) {
                    return;
                }
                try work.append(self.ctx.gpa, .{ .set_bin = .{
                    .rhs = t.with(xs[1]),
                    .op = .set_subseteq,
                } });
                const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = null } };
                try work.append(self.ctx.gpa, ev);
                last_kind.* = .boolean;
            },
            .prime => {
                self.prime_depth += 1;
                try work.append(self.ctx.gpa, .prime_pop);
                const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = hint } };
                try work.append(self.ctx.gpa, ev);
            },
            .box_act => {
                try work.append(self.ctx.gpa, .{ .box_after_a = t.with(xs[1]) });
                const eval_t: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
                try work.append(self.ctx.gpa, eval_t);
            },
            .unchanged => try self.push_unchanged_check(work, t.with(xs[0]), last_kind),
            .set_enum => try self.compile_set_enum_node(t, xs, hint, last_kind),
            .tuple => try self.compile_dyn_tuple(work, t, xs, hint),
            else => return error.Bail,
        }
    }

    fn compile_dyn_tuple(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        xs: []const ast.NodeId,
        hint: ?ValKind,
    ) Err!void {
        if (hint == null or hint.? != .enum_vals or xs.len == 0) return error.Bail;
        const target = hint.?.enum_vals;
        assert(target.len > 0);
        const dr = try self.ctx.gpa.create(DynRecState);
        dr.* = .{
            .term = t,
            .tuple_nodes = xs,
            .is_tuple = true,
            .target_elems = target,
            .target_base_off = 0,
            .is_wide_bitset = false,
            .const_vals = try self.ctx.gpa.alloc(?Id, xs.len),
        };
        try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
        assert(work.items.len > 0);
    }

    fn compile_set_enum_node(
        self: *ExtCompiler,
        t: Term,
        xs: []const ast.NodeId,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        if (hint == null or hint.? != .narrow_set) return error.Bail;
        const univ = hint.?.narrow_set;
        assert(univ.len <= 64);
        try self.emit(.{ .push = 0 });
        for (xs) |x| {
            if (try self.ctx.eval_const(t.with(x))) |xv| {
                const idx = (try self.ctx.find_val(univ, xv)) orelse return error.Bail;
                try self.emit(.{ .push = @as(u64, 1) << @intCast(idx) });
                try self.emit(.set_union);
            } else {
                if (univ.len == 0) return error.Bail;
                const want: ValKind = .{ .enum_vals = univ };
                const got = try self.compile_expr(t.with(x), want);
                try self.emit_coerce_kind(got, want);
                try self.emit(.{ .set_add_int = .{
                    .lo = 0,
                    .hi = @intCast(univ.len - 1),
                } });
            }
        }
        last_kind.* = hint.?;
        assert(last_kind.* == .narrow_set);
    }

    fn compile_eq_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        neg: bool,
        xs: []const ast.NodeId,
        last_kind: *ValKind,
    ) Err!void {
        assert(xs.len == 2);
        const lhs = try self.ctx.expand(t.with(xs[0]));
        const rhs = try self.ctx.expand(t.with(xs[1]));
        const lp_base = self.prime_depth > 0;
        const l_un = self.unwrap_prime_term(lhs, lp_base);
        const r_un = self.unwrap_prime_term(rhs, lp_base);
        if (try self.try_compile_composite_eq(
            work,
            l_un.term,
            r_un.term,
            l_un.primed,
            r_un.primed,
            neg,
            last_kind,
        )) return;
        // Special case: `seq = <<>>` / `seq # <<>>`!
        if (try self.resolve_place(lhs)) |pl| {
            if (self.pool.nodes.items[pl.dom].kind == .sequence) {
                if (try self.ctx.eval_const(rhs)) |rv| {
                    if (self.ctx.env.pool.tag(rv) == .tuple and self.ctx.env.pool.get(rv).n == 0) {
                        const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
                        try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
                        try self.emit(.{ .push = 0 });
                        try self.emit(.{ .int_cmp = if (neg) .ne else .eq });
                        last_kind.* = .boolean;
                        return;
                    }
                }
            }
        }
        if (try self.ctx.eval_const(lhs) != null) {
            try work.append(self.ctx.gpa, if (neg)
                .{ .ne_cmp = .{ .rhs = lhs } }
            else
                .{ .eq_cmp = .{ .rhs = lhs } });
            try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = null } });
            return;
        }
        try work.append(self.ctx.gpa, if (neg)
            .{ .ne_cmp = .{ .rhs = rhs } }
        else
            .{ .eq_cmp = .{ .rhs = rhs } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = lhs, .hint = null } });
        assert(work.items.len >= 2);
    }

    const UnwrappedTerm = struct { term: Term, primed: bool };

    fn unwrap_prime_term(self: *const ExtCompiler, raw: Term, base_primed: bool) UnwrappedTerm {
        assert(raw.node < self.ctx.store.nodes.items.len);
        assert(raw.env < self.ctx.env.cells.items.len);
        const n = self.ctx.expr(raw);
        if (n == .op and n.op.kind == .prime) {
            const pxs = self.ctx.args(n.op.args);
            if (pxs.len == 1) {
                const inner = self.ctx.expand(raw.with(pxs[0])) catch raw.with(pxs[0]);
                return .{ .term = inner, .primed = true };
            }
        }
        return .{ .term = raw, .primed = base_primed };
    }

    fn resolve_place_at(self: *ExtCompiler, raw: Term, primed: bool) Err!?Place {
        assert(raw.node < self.ctx.store.nodes.items.len);
        const saved = self.prime_depth;
        self.prime_depth = @intFromBool(primed);
        defer self.prime_depth = saved;
        const pl = try self.resolve_place(raw);
        assert(self.prime_depth == @intFromBool(primed));
        return pl;
    }

    fn resolve_static_domain(self: *ExtCompiler, raw: Term) Err!?[]const Id {
        assert(raw.node < self.ctx.store.nodes.items.len);
        var cur = raw;
        for (0..16) |_| {
            cur = try self.ctx.expand(cur);
            if (try self.resolve_place(cur)) |pl| {
                const dnode = self.pool.nodes.items[pl.dom];
                if (dnode.kind == .function) return dnode.kind.function.keys;
                if (dnode.kind == .record) {
                    const out = try self.ctx.gpa.alloc(Id, dnode.kind.record.len);
                    for (dnode.kind.record, out) |rf, *dst| {
                        dst.* = self.ctx.env.pool.mk_str(rf.name) catch |err|
                            return map_eval_err(err);
                    }
                    return out;
                }
                return null;
            }
            const n = self.ctx.expr(cur);
            if (n == .except) {
                cur = cur.with(n.except.base);
                continue;
            }
            if (n == .fcn_def and n.fcn_def.rec_name == none) {
                const bs = ast.AstStore.get_slice(
                    ast.Bound,
                    &self.ctx.store.bounds,
                    n.fcn_def.bounds,
                );
                if (bs.len != 1 or bs[0].set_node == none) return null;
                const dv = (try self.ctx.eval_const(cur.with(bs[0].set_node))) orelse return null;
                return try self.ctx.enumerate_set(dv, max_items);
            }
            if (n == .record) {
                const fns = ast.AstStore.get_slice(
                    ast.FieldNode,
                    &self.ctx.store.field_nodes,
                    n.record,
                );
                const out = try self.ctx.gpa.alloc(Id, fns.len);
                for (fns, out) |fn_n, *dst| {
                    dst.* = self.ctx.env.pool.mk_str(fn_n.name) catch |err|
                        return map_eval_err(err);
                }
                return out;
            }
            return null;
        }
        assert(cur.env < self.ctx.env.cells.items.len);
        return null;
    }

    fn resolve_const_set_elems(self: *ExtCompiler, raw: Term, limit: u32) Err!?[]const Id {
        assert(raw.node < self.ctx.store.nodes.items.len);
        assert(limit > 0 and limit <= max_items);
        if (try self.ctx.eval_const(raw)) |sv| {
            return try self.ctx.enumerate_set(sv, limit);
        }
        const t = try self.ctx.expand(raw);
        const n = self.ctx.expr(t);
        if (n == .op and n.op.kind == .domain) {
            const xs = self.ctx.args(n.op.args);
            if (xs.len == 1) {
                if (try self.resolve_static_domain(t.with(xs[0]))) |keys| {
                    if (keys.len <= limit) return keys;
                }
            }
        }
        return null;
    }

    fn enum_vals_equal(self: *const ExtCompiler, a: []const Id, b: []const Id) Err!bool {
        assert(a.len <= max_items and b.len <= max_items);
        if (a.len != b.len) return false;
        for (a, b) |x, y| {
            const eq = self.ctx.env.pool.value_eq(x, y) catch |err| return map_eval_err(err);
            if (!eq) return false;
        }
        assert(a.len == b.len);
        return true;
    }

    fn emit_bail_if_sentinel(self: *ExtCompiler) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        try self.emit(.dup);
        try self.emit(.{ .push = non_i32_sentinel });
        try self.emit(.eq);
        const ok = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.bail);
        self.patch_jump(ok);
        assert(self.ops.items.len > self.tape_start);
    }

    fn emit_coerce_to_bool(self: *ExtCompiler, from: ValKind) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        if (from == .boolean) return;
        if (from != .enum_vals) return error.Bail;
        const p = &self.ctx.env.pool;
        const start: u32 = @intCast(self.tables.values.items.len);
        var any_ok = false;
        var any_bad = false;
        for (from.enum_vals) |ev| {
            if (p.tag(ev) == .bool_v) {
                any_ok = true;
                try self.tables.values.append(self.ctx.gpa, @intFromBool(p.get(ev).i != 0));
            } else {
                any_bad = true;
                try self.tables.values.append(self.ctx.gpa, non_i32_sentinel);
            }
        }
        if (!any_ok) {
            self.tables.values.shrinkRetainingCapacity(start);
            return error.Bail;
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(from.enum_vals.len) } });
        if (any_bad) try self.emit_bail_if_sentinel();
        assert(self.ops.items.len > self.tape_start);
    }

    fn emit_coerce_to_int(self: *ExtCompiler, from: ValKind, r: ir.IntRange) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        assert(r.lo <= r.hi);
        if (from == .int) return;
        if (from != .enum_vals) return error.Bail;
        const p = &self.ctx.env.pool;
        const start: u32 = @intCast(self.tables.values.items.len);
        var any_ok = false;
        var any_bad = false;
        for (from.enum_vals) |ev| {
            if (p.tag(ev) == .int_v) {
                if (std.math.cast(i32, p.int_of(ev))) |iv| {
                    if (iv >= r.lo and iv <= r.hi) {
                        any_ok = true;
                        try self.tables.values.append(self.ctx.gpa, ir.int_value(iv));
                        continue;
                    }
                }
            }
            any_bad = true;
            try self.tables.values.append(self.ctx.gpa, non_i32_sentinel);
        }
        if (!any_ok) {
            self.tables.values.shrinkRetainingCapacity(start);
            return error.Bail;
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(from.enum_vals.len) } });
        if (any_bad) try self.emit_bail_if_sentinel();
    }

    fn emit_unbounded_int_to_enum(self: *ExtCompiler, ws: []const Id) Err!void {
        assert(ws.len > 0 and ws.len <= max_items);
        const p = &self.ctx.env.pool;
        var min_iv: i32 = std.math.maxInt(i32);
        var max_iv: i32 = std.math.minInt(i32);
        var any_int = false;
        for (ws) |ev| {
            if (p.tag(ev) == .int_v) {
                const iv = std.math.cast(i32, p.int_of(ev)) orelse return error.Bail;
                min_iv = @min(min_iv, iv);
                max_iv = @max(max_iv, iv);
                any_int = true;
            } else if (p.tag(ev) != .model_v or p.get(ev).b != 0) {
                return error.Bail;
            }
        }
        if (!any_int) return error.Bail;
        const span: i64 = @as(i64, max_iv) - @as(i64, min_iv) + 1;
        if (span <= 0 or span > max_lut_prod) return error.Bail;
        try self.emit(.dup);
        try self.emit(.{ .int_in_range = .{ .lo = min_iv, .hi = max_iv } });
        const ok = try self.emit_jump(.{ .jump_if_true = 0 });
        try self.emit(.bail);
        self.patch_jump(ok);
        if (min_iv != 0) {
            try self.emit(.{ .push = ir.int_value(min_iv) });
            try self.emit(.int_sub);
        }
        const start: u32 = @intCast(self.tables.values.items.len);
        for (0..@as(usize, @intCast(span))) |k| {
            const v = p.mk_int(@as(i64, min_iv) + @as(i64, @intCast(k))) catch |err|
                return map_eval_err(err);
            const code: u64 = if (try self.ctx.find_val(ws, v)) |idx| idx else 0xFFFF;
            try self.tables.values.append(self.ctx.gpa, code);
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(span) } });
        assert(self.ops.items.len > self.tape_start);
    }

    fn emit_coerce_to_enum(self: *ExtCompiler, from: ValKind, ws: []const Id) Err!void {
        assert(ws.len > 0 and ws.len <= max_items);
        assert(self.tape_start <= self.ops.items.len);
        if (from == .enum_vals and try self.enum_vals_equal(from.enum_vals, ws)) return;
        if (from == .narrow_set) return error.Bail;
        const card = val_kind_card(from) orelse {
            if (from == .int) return self.emit_unbounded_int_to_enum(ws);
            return error.Bail;
        };
        if (from == .int and from.int.lo != 0) {
            try self.emit(.{ .push = ir.int_value(from.int.lo) });
            try self.emit(.int_sub);
        }
        const p = &self.ctx.env.pool;
        const start: u32 = @intCast(self.tables.values.items.len);
        for (0..card) |i| {
            const v: Id = switch (from) {
                .boolean => p.mk_bool(i != 0),
                .int => |r| p.mk_int(@as(i64, r.lo) + @as(i64, @intCast(i))) catch |err|
                    return map_eval_err(err),
                .enum_vals => |xs| xs[i],
                .narrow_set => unreachable,
            };
            const code: u64 = if (try self.ctx.find_val(ws, v)) |idx| idx else 0xFFFF;
            try self.tables.values.append(self.ctx.gpa, code);
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(card) } });
    }

    fn emit_coerce_kind(self: *ExtCompiler, from: ValKind, want: ValKind) Err!void {
        assert(@sizeOf(ValKind) <= 32);
        assert(self.tape_start <= self.ops.items.len);
        switch (want) {
            .boolean => try self.emit_coerce_to_bool(from),
            .int => |r| try self.emit_coerce_to_int(from, r),
            .narrow_set => |ws| {
                if (from != .narrow_set) return error.Bail;
                if (!try self.enum_vals_equal(from.narrow_set, ws)) return error.Bail;
            },
            .enum_vals => |ws| try self.emit_coerce_to_enum(from, ws),
        }
    }

    fn can_coerce_lossless(self: *ExtCompiler, from: ValKind, want: ValKind) Err!bool {
        assert(@sizeOf(ValKind) <= 32);
        assert(self.tape_start <= self.ops.items.len);
        const p = &self.ctx.env.pool;
        switch (want) {
            .boolean => {
                if (from == .boolean) return true;
                if (from != .enum_vals) return false;
                for (from.enum_vals) |ev| if (p.tag(ev) != .bool_v) return false;
                return true;
            },
            .int => |r| {
                if (from == .int) return true;
                if (from != .enum_vals) return false;
                for (from.enum_vals) |ev| {
                    if (p.tag(ev) != .int_v) return false;
                    const iv = std.math.cast(i32, p.int_of(ev)) orelse return false;
                    if (iv < r.lo or iv > r.hi) return false;
                }
                return true;
            },
            .narrow_set => |ws| {
                if (from != .narrow_set) return false;
                return self.enum_vals_equal(from.narrow_set, ws) catch |err| switch (err) {
                    error.Bail => false,
                    error.OutOfMemory => error.OutOfMemory,
                };
            },
            .enum_vals => |ws| {
                if (from == .enum_vals) {
                    for (from.enum_vals) |ev| {
                        const hit = self.ctx.find_val(ws, ev) catch |err| switch (err) {
                            error.Bail => return false,
                            error.OutOfMemory => return error.OutOfMemory,
                        };
                        if (hit == null) return false;
                    }
                    return true;
                }
                const card = val_kind_card(from) orelse return false;
                for (0..card) |i| {
                    const v: Id = switch (from) {
                        .boolean => p.mk_bool(i != 0),
                        .int => |r| p.mk_int(@as(i64, r.lo) + @as(i64, @intCast(i))) catch |err|
                            return map_eval_err(err),
                        else => return false,
                    };
                    const hit = self.ctx.find_val(ws, v) catch |err| switch (err) {
                        error.Bail => return false,
                        error.OutOfMemory => return error.OutOfMemory,
                    };
                    if (hit == null) return false;
                }
                return true;
            },
        }
    }

    fn emit_coerce_lossless(self: *ExtCompiler, from: ValKind, want: ValKind) Err!void {
        assert(@sizeOf(ValKind) <= 32);
        assert(self.tape_start <= self.ops.items.len);
        if (!try self.can_coerce_lossless(from, want)) return error.Bail;
        try self.emit_coerce_kind(from, want);
    }

    fn step_eq_after_lhs(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        rhs: Term,
        neg: bool,
        last_kind: *ValKind,
    ) Err!void {
        assert(rhs.node < self.ctx.store.nodes.items.len);
        assert(self.tape_start <= self.ops.items.len);
        const lhs_kind = last_kind.*;
        if (try self.ctx.eval_const(rhs)) |cv| {
            try self.emit_eq_const(lhs_kind, cv, neg, last_kind);
            return;
        }
        try work.append(self.ctx.gpa, .{ .eq_finish = .{ .lhs_kind = lhs_kind, .neg = neg } });
        try work.append(self.ctx.gpa, .{ .eval = .{
            .term = rhs,
            .hint = branch_eval_hint(lhs_kind),
        } });
    }

    fn emit_eq_const(
        self: *ExtCompiler,
        lhs_kind: ValKind,
        cv: Id,
        neg: bool,
        last_kind: *ValKind,
    ) Err!void {
        assert(cv != none);
        assert(self.tape_start <= self.ops.items.len);
        const p = &self.ctx.env.pool;
        const ctag = p.tag(cv);
        const is_untyped_mv = ctag == .model_v and p.get(cv).b == 0;
        switch (lhs_kind) {
            .boolean => if (ctag == .bool_v) {
                try self.emit(.{ .push = @intFromBool(p.get(cv).i != 0) });
                try self.emit(.eq);
                if (neg) try self.emit(.bool_not);
            } else if (is_untyped_mv) {
                try self.emit(.drop);
                try self.emit(.{ .push = @intFromBool(neg) });
            } else return error.Bail,
            .int => if (ctag == .int_v) {
                if (std.math.cast(i32, p.int_of(cv))) |iv| {
                    try self.emit(.{ .push = ir.int_value(iv) });
                    try self.emit(.eq);
                    if (neg) try self.emit(.bool_not);
                } else {
                    try self.emit(.drop);
                    try self.emit(.{ .push = @intFromBool(neg) });
                }
            } else if (is_untyped_mv) {
                try self.emit(.drop);
                try self.emit(.{ .push = @intFromBool(neg) });
            } else return error.Bail,
            .enum_vals => |xs| if (try self.ctx.find_val(xs, cv)) |idx| {
                try self.emit(.{ .push = idx });
                try self.emit(.eq);
                if (neg) try self.emit(.bool_not);
            } else {
                try self.emit(.drop);
                try self.emit(.{ .push = @intFromBool(neg) });
            },
            .narrow_set => |xs| try self.emit_eq_const_narrow(xs, cv, is_untyped_mv, neg),
        }
        last_kind.* = .boolean;
    }

    fn emit_eq_const_narrow(
        self: *ExtCompiler,
        xs: []const Id,
        cv: Id,
        is_untyped_mv: bool,
        neg: bool,
    ) Err!void {
        assert(xs.len <= 64);
        assert(cv != none);
        if (is_untyped_mv) {
            try self.emit(.drop);
            try self.emit(.{ .push = @intFromBool(neg) });
            return;
        }
        if (!value.ValuePool.is_set_tag(self.ctx.env.pool.tag(cv))) return error.Bail;
        const elems = try self.ctx.enumerate_set(cv, max_items);
        var mask: u64 = 0;
        var all_in = true;
        for (elems) |el| {
            if (try self.ctx.find_val(xs, el)) |idx| {
                mask |= @as(u64, 1) << @intCast(idx);
            } else {
                all_in = false;
            }
        }
        if (all_in) {
            try self.emit(.{ .push = mask });
            try self.emit(.eq);
            if (neg) try self.emit(.bool_not);
        } else {
            try self.emit(.drop);
            try self.emit(.{ .push = @intFromBool(neg) });
        }
    }

    fn emit_enum_to_int_eq_lut(self: *ExtCompiler, xs: []const Id) Err!void {
        assert(xs.len > 0 and xs.len <= max_items);
        const p = &self.ctx.env.pool;
        const start: u32 = @intCast(self.tables.values.items.len);
        for (xs) |ev| {
            if (p.tag(ev) == .int_v) {
                const code = if (std.math.cast(i32, p.int_of(ev))) |iv|
                    ir.int_value(iv)
                else
                    non_i32_sentinel;
                try self.tables.values.append(self.ctx.gpa, code);
            } else if (p.tag(ev) == .model_v and p.get(ev).b == 0) {
                try self.tables.values.append(self.ctx.gpa, non_i32_sentinel);
            } else {
                self.tables.values.shrinkRetainingCapacity(start);
                return error.Bail;
            }
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(xs.len) } });
        assert(self.ops.items.len > self.tape_start);
    }

    fn emit_enum_to_bool_eq_lut(self: *ExtCompiler, xs: []const Id) Err!void {
        assert(xs.len > 0 and xs.len <= max_items);
        const p = &self.ctx.env.pool;
        const start: u32 = @intCast(self.tables.values.items.len);
        for (xs) |ev| {
            if (p.tag(ev) == .bool_v) {
                try self.tables.values.append(self.ctx.gpa, @intFromBool(p.get(ev).i != 0));
            } else if (p.tag(ev) == .model_v and p.get(ev).b == 0) {
                try self.tables.values.append(self.ctx.gpa, non_i32_sentinel);
            } else {
                self.tables.values.shrinkRetainingCapacity(start);
                return error.Bail;
            }
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(xs.len) } });
        assert(self.ops.items.len > self.tape_start);
    }

    fn emit_eq_enum_enum(self: *ExtCompiler, lhs_xs: []const Id, rhs_xs: []const Id) Err!void {
        assert(lhs_xs.len > 0 and rhs_xs.len > 0);
        assert(self.tape_start <= self.ops.items.len);
        if (try self.enum_vals_equal(lhs_xs, rhs_xs)) return;
        const start: u32 = @intCast(self.tables.values.items.len);
        for (rhs_xs) |rv| {
            const code: u64 = if (try self.ctx.find_val(lhs_xs, rv)) |idx|
                idx
            else
                non_i32_sentinel;
            try self.tables.values.append(self.ctx.gpa, code);
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(rhs_xs.len) } });
    }

    fn emit_eq_kinds(
        self: *ExtCompiler,
        lhs_kind: ValKind,
        rhs_kind: ValKind,
        neg: bool,
        last_kind: *ValKind,
    ) Err!void {
        assert(@sizeOf(ValKind) <= 32);
        assert(self.tape_start <= self.ops.items.len);
        switch (lhs_kind) {
            .boolean => switch (rhs_kind) {
                .boolean => {},
                .enum_vals => |rs| try self.emit_enum_to_bool_eq_lut(rs),
                else => return error.Bail,
            },
            .int => switch (rhs_kind) {
                .int => {},
                .enum_vals => |rs| try self.emit_enum_to_int_eq_lut(rs),
                else => return error.Bail,
            },
            .narrow_set => |ls| {
                if (rhs_kind != .narrow_set) return error.Bail;
                if (!try self.enum_vals_equal(ls, rhs_kind.narrow_set)) return error.Bail;
            },
            .enum_vals => |ls| switch (rhs_kind) {
                .enum_vals => |rs| try self.emit_eq_enum_enum(ls, rs),
                .int, .boolean => {
                    if (self.next_local >= 15) return error.Bail;
                    const tmp = self.next_local;
                    try self.emit(.{ .store_local = tmp });
                    if (rhs_kind == .int) {
                        try self.emit_enum_to_int_eq_lut(ls);
                    } else {
                        try self.emit_enum_to_bool_eq_lut(ls);
                    }
                    try self.emit(.{ .load_local = tmp });
                },
                else => return error.Bail,
            },
        }
        try self.emit(.eq);
        if (neg) try self.emit(.bool_not);
        last_kind.* = .boolean;
    }

    fn emit_word_chunks_eq(
        self: *ExtCompiler,
        l_off: u16,
        l_src: ir.StateSource,
        r_off: u16,
        r_src: ir.StateSource,
        total_bits: u16,
        neg: bool,
    ) Err!void {
        assert(@as(u32, l_off) + total_bits <= self.total_bits);
        assert(@as(u32, r_off) + total_bits <= self.total_bits);
        if (total_bits == 0 or (l_off == r_off and l_src == r_src)) {
            try self.emit(.{ .push = @intFromBool(!neg) });
            return;
        }
        var exits: [16]u32 = undefined;
        var n_exits: usize = 0;
        var done: u16 = 0;
        while (done < total_bits) {
            const w: u8 = @intCast(@min(@as(u16, 64), total_bits - done));
            const lf: ir.Field = .{ .offset = l_off + done, .width = w, .max_code = ir.mask64(w) };
            const rf: ir.Field = .{ .offset = r_off + done, .width = w, .max_code = ir.mask64(w) };
            try self.emit(.{ .read_field = .{ .field = lf, .source = l_src } });
            try self.emit(.{ .read_field = .{ .field = rf, .source = r_src } });
            try self.emit(.eq);
            if (done + w < total_bits) {
                exits[n_exits] = try self.emit_jump(.{ .jump_if_false = 0 });
                n_exits += 1;
            }
            done += w;
        }
        if (n_exits > 0) {
            const end_j = try self.emit_jump(.{ .jump = 0 });
            for (exits[0..n_exits]) |ex| self.patch_jump(ex);
            try self.emit(.{ .push = 0 });
            self.patch_jump(end_j);
        }
        if (neg) try self.emit(.bool_not);
    }

    fn try_compile_composite_eq(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        lhs_t: Term,
        rhs_t: Term,
        lhs_p: bool,
        rhs_p: bool,
        neg: bool,
        last_kind: *ValKind,
    ) Err!bool {
        assert(lhs_t.node < self.ctx.store.nodes.items.len);
        assert(rhs_t.node < self.ctx.store.nodes.items.len);
        const lpl = try self.resolve_place_at(lhs_t, lhs_p);
        const rpl = try self.resolve_place_at(rhs_t, rhs_p);
        if (lpl != null and rpl != null) {
            const ld = self.pool.nodes.items[lpl.?.dom];
            const is_comp = ld.kind == .function or ld.kind == .record or
                ld.kind == .sequence or (ld.kind == .subset and ld.kind.subset.len > 64);
            if (is_comp and try self.dom_exact_equal(lpl.?.dom, rpl.?.dom)) {
                try self.emit_word_chunks_eq(
                    lpl.?.off,
                    lpl.?.source,
                    rpl.?.off,
                    rpl.?.source,
                    ld.bits,
                    neg,
                );
                last_kind.* = .boolean;
                return true;
            }
        }
        var pairs: std.ArrayList(PointEqPair) = .empty;
        const ok = try self.collect_point_eq_pairs(lhs_t, lhs_p, rhs_t, rhs_p, &pairs);
        if (ok == .not_composite) return false;
        if (ok == .mismatch) {
            try self.emit(.{ .push = @intFromBool(neg) });
            last_kind.* = .boolean;
            return true;
        }
        const st = try self.ctx.gpa.create(PointEqState);
        st.* = .{ .pairs = pairs.items, .neg = neg };
        try work.append(self.ctx.gpa, .{ .point_eq = st });
        last_kind.* = .boolean;
        return true;
    }

    const PointEqCollect = enum { not_composite, ok, mismatch };

    fn collect_point_eq_pairs(
        self: *ExtCompiler,
        lhs_root: Term,
        lhs_p: bool,
        rhs_root: Term,
        rhs_p: bool,
        out: *std.ArrayList(PointEqPair),
    ) Err!PointEqCollect {
        assert(lhs_root.node < self.ctx.store.nodes.items.len);
        assert(rhs_root.node < self.ctx.store.nodes.items.len);
        const lkeys = try self.resolve_static_domain(lhs_root);
        const rkeys = try self.resolve_static_domain(rhs_root);
        if (lkeys == null or rkeys == null) return .not_composite;
        const lk = lkeys.?;
        const rk = rkeys.?;
        if (lk.len != rk.len) return .mismatch;
        for (lk) |k| if ((try self.ctx.find_val(rk, k)) == null) return .mismatch;
        const l_is_rec = try self.is_record_term(lhs_root, lhs_p);
        const r_is_rec = try self.is_record_term(rhs_root, rhs_p);
        if (l_is_rec != r_is_rec) return .mismatch;
        for (lk) |k| {
            const lp = (try self.project_comp_at(lhs_root, lhs_p, k, l_is_rec)) orelse
                return error.Bail;
            const rp = (try self.project_comp_at(rhs_root, rhs_p, k, r_is_rec)) orelse
                return error.Bail;
            try out.append(self.ctx.gpa, .{
                .lhs = lp.term,
                .lhs_prime = lp.primed,
                .lhs_pl = lp.place,
                .lhs_at = lp.at_pl,
                .rhs = rp.term,
                .rhs_prime = rp.primed,
                .rhs_pl = rp.place,
                .rhs_at = rp.at_pl,
            });
        }
        return .ok;
    }

    fn is_record_term(self: *ExtCompiler, raw: Term, primed: bool) Err!bool {
        assert(raw.node < self.ctx.store.nodes.items.len);
        var cur = raw;
        for (0..16) |_| {
            cur = try self.ctx.expand(cur);
            if (try self.resolve_place_at(cur, primed)) |pl| {
                return self.pool.nodes.items[pl.dom].kind == .record;
            }
            const n = self.ctx.expr(cur);
            if (n == .except) {
                cur = cur.with(n.except.base);
                continue;
            }
            assert(cur.env < self.ctx.env.cells.items.len);
            return n == .record;
        }
        return false;
    }

    const CompProj = struct {
        term: Term,
        primed: bool,
        place: ?Place = null,
        at_pl: ?Place = null,
    };

    fn project_comp_at(
        self: *ExtCompiler,
        raw: Term,
        primed: bool,
        key: Id,
        is_rec: bool,
    ) Err!?CompProj {
        assert(raw.node < self.ctx.store.nodes.items.len);
        assert(key != none);
        var cur = raw;
        for (0..16) |_| {
            cur = try self.ctx.expand(cur);
            if (try self.resolve_place_at(cur, primed)) |pl| {
                const sub = self.sub_place_for_key(pl, key, is_rec) orelse return null;
                return .{ .term = cur, .primed = primed, .place = sub };
            }
            const n = self.ctx.expr(cur);
            if (n == .fcn_def and !is_rec and n.fcn_def.rec_name == none) {
                const bs = ast.AstStore.get_slice(
                    ast.Bound,
                    &self.ctx.store.bounds,
                    n.fcn_def.bounds,
                );
                if (bs.len != 1) return null;
                const bt = try self.ctx.bind_bound(cur, bs[0], key);
                return .{ .term = bt.with(n.fcn_def.body), .primed = primed };
            }
            if (n == .record and is_rec) {
                if (self.ctx.env.pool.tag(key) != .str_v) return null;
                const kstr = self.ctx.env.pool.str_of(key);
                for (ast.AstStore.get_slice(
                    ast.FieldNode,
                    &self.ctx.store.field_nodes,
                    n.record,
                )) |fn_n| {
                    if (fn_n.name == kstr) {
                        return .{ .term = cur.with(fn_n.node), .primed = primed };
                    }
                }
                return null;
            }
            if (n == .except) {
                if (try self.match_except_key(cur, n.except, primed, key, is_rec)) |hit| return hit;
                cur = cur.with(n.except.base);
                continue;
            }
            return null;
        }
        return null;
    }

    fn match_except_key(
        self: *ExtCompiler,
        cur: Term,
        ex: @FieldType(ast.Expr, "except"),
        primed: bool,
        key: Id,
        is_rec: bool,
    ) Err!?CompProj {
        assert(cur.node < self.ctx.store.nodes.items.len);
        assert(key != none);
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.ctx.store.except_updates,
            ex.updates,
        );
        var ui = upds.len;
        while (ui > 0) {
            ui -= 1;
            const ps = ast.AstStore.get_slice(
                ast.ExceptPathElem,
                &self.ctx.store.except_paths,
                upds[ui].path,
            );
            if (ps.len != 1) return error.Bail;
            const hit = if (is_rec)
                ps[0].is_field and self.ctx.env.pool.tag(key) == .str_v and
                    ps[0].field_name == self.ctx.env.pool.str_of(key)
            else blk: {
                if (ps[0].is_field) break :blk false;
                const kv = (try self.ctx.eval_const(cur.with(ps[0].key_node))) orelse
                    return error.Bail;
                break :blk self.ctx.env.pool.value_eq(kv, key) catch |err|
                    return map_eval_err(err);
            };
            if (hit) {
                const base_pl = try self.resolve_place_at(cur.with(ex.base), primed);
                const at_pl: ?Place = if (base_pl) |bp|
                    self.sub_place_for_key(bp, key, is_rec)
                else
                    null;
                return .{ .term = cur.with(upds[ui].value), .primed = primed, .at_pl = at_pl };
            }
        }
        return null;
    }

    fn sub_place_for_key(self: *const ExtCompiler, base: Place, key: Id, is_rec: bool) ?Place {
        assert(base.dom < self.pool.nodes.items.len);
        assert(key != none);
        const node = self.pool.nodes.items[base.dom];
        if (!is_rec and node.kind == .function) {
            const f = node.kind.function;
            const ki = (self.ctx.find_val(f.keys, key) catch return null) orelse return null;
            return .{
                .dom = f.elem,
                .off = base.off + @as(u16, @intCast(ki)) * f.elem_bits,
                .source = base.source,
            };
        }
        if (is_rec and node.kind == .record and self.ctx.env.pool.tag(key) == .str_v) {
            const kstr = self.ctx.env.pool.str_of(key);
            for (node.kind.record) |rf| {
                if (rf.name == kstr) {
                    return .{ .dom = rf.dom, .off = base.off + rf.rel_off, .source = base.source };
                }
            }
        }
        return null;
    }

    fn step_point_eq(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        st: *PointEqState,
        last_kind: *ValKind,
    ) Err!void {
        assert(st.idx <= st.pairs.len);
        assert(self.tape_start <= self.ops.items.len);
        if (st.idx == st.pairs.len) {
            try self.emit(.{ .push = @intFromBool(!st.neg) });
            if (st.exits.items.len > 0) {
                const end_j = try self.emit_jump(.{ .jump = 0 });
                for (st.exits.items) |ex| self.patch_jump(ex);
                try self.emit(.{ .push = @intFromBool(st.neg) });
                self.patch_jump(end_j);
            }
            last_kind.* = .boolean;
            return;
        }
        const pair = st.pairs[st.idx];
        st.idx += 1;
        try work.append(self.ctx.gpa, .{ .point_eq_check = st });
        try work.append(self.ctx.gpa, .{ .point_eq_rhs = .{
            .st = st,
            .rhs = pair.rhs,
            .rhs_prime = pair.rhs_prime,
            .rhs_pl = pair.rhs_pl,
            .rhs_at = pair.rhs_at,
        } });
        if (pair.lhs_pl) |lpl| {
            if (self.pool.scalar_field(lpl.dom, lpl.off, null)) |lf| {
                try self.emit(.{ .read_field = .{ .field = lf, .source = lpl.source } });
                last_kind.* = try self.val_kind_of_dom(lpl.dom);
                return;
            }
            return error.Bail;
        }
        try work.append(self.ctx.gpa, .{ .ctx_restore = .{
            .prime_depth = self.prime_depth,
            .at_place = self.at_place,
        } });
        self.prime_depth = @intFromBool(pair.lhs_prime);
        self.at_place = pair.lhs_at;
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = pair.lhs, .hint = null } });
    }

    fn step_point_eq_rhs(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        rhs: Term,
        rhs_prime: bool,
        rhs_pl: ?Place,
        rhs_at: ?Place,
        last_kind: *ValKind,
    ) Err!void {
        assert(rhs.node < self.ctx.store.nodes.items.len);
        const h = last_kind.*;
        if (rhs_pl) |rpl| {
            const rf = self.pool.scalar_field(rpl.dom, rpl.off, null) orelse return error.Bail;
            try self.emit(.{ .read_field = .{ .field = rf, .source = rpl.source } });
            const rk = try self.val_kind_of_dom(rpl.dom);
            try self.emit_eq_kinds(h, rk, false, last_kind);
            return;
        }
        if (try self.ctx.eval_const(rhs)) |cv| {
            try self.emit_eq_const(h, cv, false, last_kind);
            return;
        }
        try work.append(self.ctx.gpa, .{ .eq_finish = .{ .lhs_kind = h, .neg = false } });
        try work.append(self.ctx.gpa, .{ .ctx_restore = .{
            .prime_depth = self.prime_depth,
            .at_place = self.at_place,
        } });
        self.prime_depth = @intFromBool(rhs_prime);
        self.at_place = rhs_at;
        try work.append(self.ctx.gpa, .{ .eval = .{
            .term = rhs,
            .hint = branch_eval_hint(h),
        } });
        last_kind.* = .boolean;
        assert(work.items.len >= 3);
    }

    fn emit_member_in_narrow_test(
        self: *ExtCompiler,
        univ: []const Id,
        last_kind: *ValKind,
    ) Err!void {
        assert(univ.len > 0 and univ.len <= 64);
        assert(self.tape_start <= self.ops.items.len);
        const p = &self.ctx.env.pool;
        switch (last_kind.*) {
            .int => {
                for (univ) |u| {
                    if (p.tag(u) != .int_v and !(p.tag(u) == .model_v and p.get(u).b == 0)) {
                        return error.Bail;
                    }
                }
                if (range_of_ints(p, univ)) |r| {
                    try self.emit(.{ .set_bit_test = r });
                } else if (val_kind_card(last_kind.*) != null) {
                    try self.emit_coerce_to_enum(last_kind.*, univ);
                    try self.emit(.{ .set_bit_test = .{ .lo = 0, .hi = @intCast(univ.len - 1) } });
                } else {
                    return error.Bail;
                }
            },
            .boolean, .enum_vals => {
                try self.emit_coerce_to_enum(last_kind.*, univ);
                try self.emit(.{ .set_bit_test = .{ .lo = 0, .hi = @intCast(univ.len - 1) } });
            },
            .narrow_set => return error.Bail,
        }
        last_kind.* = .boolean;
    }

    fn step_member_in_narrow(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        elem_t: Term,
        last_kind: *ValKind,
    ) Err!void {
        assert(elem_t.node < self.ctx.store.nodes.items.len);
        if (last_kind.* != .narrow_set) return error.Bail;
        const univ = last_kind.narrow_set;
        assert(univ.len <= 64);
        if (univ.len == 0) {
            try self.emit(.drop);
            try self.emit(.{ .push = 0 });
            last_kind.* = .boolean;
            return;
        }
        if (try self.ctx.eval_const(elem_t)) |ev| {
            if (try self.ctx.find_val(univ, ev)) |idx| {
                try self.emit(.{ .push = @as(u64, 1) << @intCast(idx) });
                try self.emit(.set_inter);
                try self.emit(.{ .push = 0 });
                try self.emit(.{ .int_cmp = .ne });
            } else {
                try self.emit(.drop);
                try self.emit(.{ .push = 0 });
            }
            last_kind.* = .boolean;
            return;
        }
        try work.append(self.ctx.gpa, .{ .member_in_narrow_test = univ });
        try work.append(self.ctx.gpa, .{ .eval = .{
            .term = elem_t,
            .hint = .{ .enum_vals = univ },
        } });
    }

    fn step_narrow_quant_after(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        nq: *NarrowQuantState,
        last_kind: *ValKind,
    ) Err!void {
        assert(nq.body.node < self.ctx.store.nodes.items.len);
        if (last_kind.* != .narrow_set) return error.Bail;
        if (self.next_local >= 15) return error.Bail;
        nq.slot = self.next_local;
        self.next_local += 1;
        nq.items = last_kind.narrow_set;
        try self.emit(.{ .store_local = nq.slot });
        try work.append(self.ctx.gpa, .{ .narrow_quant_step = nq });
        assert(nq.items.len <= 64);
    }

    fn step_narrow_quant_item(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        nq: *NarrowQuantState,
        last_kind: *ValKind,
    ) Err!void {
        assert(nq.idx <= nq.items.len);
        if (nq.idx == nq.items.len) {
            self.next_local -= 1;
            try self.emit(.{ .push = @intFromBool(nq.is_forall) });
            const end_j = try self.emit_jump(.{ .jump = 0 });
            for (nq.exits.items) |ex| self.patch_jump(ex);
            try self.emit(.{ .push = @intFromBool(!nq.is_forall) });
            self.patch_jump(end_j);
            last_kind.* = .boolean;
            return;
        }
        const i = nq.idx;
        nq.idx += 1;
        try self.emit(.{ .load_local = nq.slot });
        try self.emit(.{ .push = @as(u64, 1) << @intCast(i) });
        try self.emit(.set_inter);
        try self.emit(.{ .push = 0 });
        try self.emit(.{ .int_cmp = .ne });
        nq.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
        const bt = try self.ctx.bind_bound(nq.body, nq.bound, nq.items[i]);
        try work.append(self.ctx.gpa, .{ .narrow_quant_body_after = nq });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = bt, .hint = .boolean } });
        assert(nq.skip_jump != null);
    }

    fn step_narrow_quant_body_after(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        nq: *NarrowQuantState,
        last_kind: *ValKind,
    ) Err!void {
        assert(nq.idx <= nq.items.len);
        try self.emit_coerce_kind(last_kind.*, .boolean);
        const jop: GpuOp = if (nq.is_forall) .{ .jump_if_false = 0 } else .{ .jump_if_true = 0 };
        try nq.exits.append(self.ctx.gpa, try self.emit_jump(jop));
        if (nq.skip_jump) |sk| {
            self.patch_jump(sk);
            nq.skip_jump = null;
        }
        last_kind.* = .boolean;
        try work.append(self.ctx.gpa, .{ .narrow_quant_step = nq });
        assert(nq.exits.items.len > 0);
    }

    fn compile_in_set(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        neg: bool,
        xs: []const ast.NodeId,
        last_kind: *ValKind,
    ) Err!void {
        assert(xs.len == 2);
        const elem_t = try self.ctx.expand(t.with(xs[0]));
        const set_t = try self.ctx.expand(t.with(xs[1]));
        if (neg) try work.append(self.ctx.gpa, .{ .emit_op = .bool_not });
        if (try self.try_compile_in_seq_domain(elem_t, set_t, last_kind)) return;
        if (try self.ctx.eval_const(elem_t)) |ev| {
            if (try self.compile_in_set_filter(ev, set_t, last_kind)) return;
            if (try self.resolve_bit_set(set_t)) |items| {
                for (items) |it| {
                    const eq = self.ctx.env.pool.value_eq(it.val, ev) catch |err|
                        return map_eval_err(err);
                    if (eq) {
                        try self.emit(self.read_bit_item_op(it));
                        last_kind.* = .boolean;
                        return;
                    }
                }
                try self.emit(.{ .push = 0 });
                last_kind.* = .boolean;
                return;
            }
        }
        if (self.prime_depth == 0) {
            if (try self.resolve_place(elem_t)) |pl| {
                if (pl.source == .current) {
                    if (try self.ctx.eval_const(set_t)) |sv| {
                        if (try self.try_compile_place_in_const_set(pl, sv, last_kind)) return;
                    }
                }
            }
        }
        // Dynamic narrow set membership (`elem \in set_expr` where set_expr is non-const)!
        if (try self.ctx.eval_const(set_t) == null and
            try self.resolve_const_set_elems(set_t, max_items) == null)
        {
            try work.append(self.ctx.gpa, .{ .member_in_narrow_after = .{ .elem_term = elem_t } });
            try work.append(self.ctx.gpa, .{ .eval = .{ .term = set_t, .hint = null } });
            return;
        }
        // State element in constant set (`x \in 0..5`) or static `DOMAIN f`!
        try work.append(self.ctx.gpa, .{ .member_in_set = .{ .set_term = set_t } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = elem_t, .hint = null } });
        assert(work.items.len >= 2);
    }

    const DomSetPair = struct { dom: DomId, set_v: Id };

    /// True iff every value representable by `root_dom` is guaranteed to belong to `root_set`.
    /// Uses an explicit bounded worklist (zero recursion) over `(DomId, ValueId)` pairs.
    fn dom_contained_in_const_set(
        self: *ExtCompiler,
        root_dom: DomId,
        root_set: Id,
    ) Err!bool {
        assert(root_dom < self.pool.nodes.items.len and root_set != none);
        var stack: [64]DomSetPair = undefined;
        var sp: usize = 1;
        stack[0] = .{ .dom = root_dom, .set_v = root_set };
        var steps: u32 = 0;
        while (sp > 0) {
            steps += 1;
            if (steps > 256) return false;
            sp -= 1;
            if (!try self.step_dom_contained(stack[sp], &stack, &sp)) return false;
        }
        assert(steps > 0);
        return true;
    }

    fn step_dom_contained(
        self: *ExtCompiler,
        cur: DomSetPair,
        stack: *[64]DomSetPair,
        sp: *usize,
    ) Err!bool {
        assert(cur.dom < self.pool.nodes.items.len and cur.set_v != none);
        assert(sp.* <= stack.len);
        const p = &self.ctx.env.pool;
        var set_v = cur.set_v;
        for (0..4) |_| {
            const ue = p.get(set_v);
            if (ue.tag == .union_set and ue.n == 1) {
                set_v = p.kid(set_v, 0);
                continue;
            }
            break;
        }
        const se = p.get(set_v);
        switch (self.pool.nodes.items[cur.dom].kind) {
            .function => |f| {
                if (se.tag != .fcn_set) return false;
                const dom_es = self.ctx.enumerate_set(se.a, max_items) catch return false;
                if (dom_es.len != f.keys.len) return false;
                for (f.keys) |k| if ((try self.ctx.find_val(dom_es, k)) == null) return false;
                if (sp.* >= stack.len) return false;
                stack[sp.*] = .{ .dom = f.elem, .set_v = se.b };
                sp.* += 1;
                return true;
            },
            .record => |fs| {
                if (se.tag != .rec_set or se.n != fs.len) return false;
                for (fs) |fd| {
                    var found: ?Id = null;
                    for (0..se.n) |j| {
                        if (p.kid(set_v, @intCast(j)) == fd.name) {
                            found = p.kid(set_v, @intCast(se.n + j));
                            break;
                        }
                    }
                    const sv = found orelse return false;
                    if (sp.* >= stack.len) return false;
                    stack[sp.*] = .{ .dom = fd.dom, .set_v = sv };
                    sp.* += 1;
                }
                return true;
            },
            .sequence => |sq| {
                if (se.tag != .seq_set or sp.* >= stack.len) return false;
                stack[sp.*] = .{ .dom = sq.elem, .set_v = se.a };
                sp.* += 1;
                return true;
            },
            .subset => |univ| {
                if (se.tag != .subset) return false;
                const u_es = self.ctx.enumerate_set(se.a, max_items) catch return false;
                for (univ) |el| if ((try self.ctx.find_val(u_es, el)) == null) return false;
                return true;
            },
            else => return self.scalar_dom_contained(cur.dom, set_v),
        }
    }

    fn val_in_const_set(self: *ExtCompiler, val: Id, root_set: Id) Err!bool {
        assert(val != none and root_set != none);
        const p = &self.ctx.env.pool;
        var stack: [16]Id = undefined;
        var sp: usize = 1;
        stack[0] = root_set;
        while (sp > 0) {
            sp -= 1;
            const sv = stack[sp];
            const se = p.get(sv);
            switch (se.tag) {
                .inf_int => if (p.tag(val) == .int_v) return true,
                .inf_nat => if (p.tag(val) == .int_v and p.int_of(val) >= 0) return true,
                .interval => if (p.tag(val) == .int_v) {
                    const iv = p.int_of(val);
                    if (iv >= se.i and iv <= p.interval_hi(sv)) return true;
                },
                .cup => {
                    if (sp + 2 > stack.len) return false;
                    stack[sp] = se.a;
                    stack[sp + 1] = se.b;
                    sp += 2;
                },
                else => {
                    const es = self.ctx.enumerate_set(sv, max_items) catch continue;
                    if ((try self.ctx.find_val(es, val)) != null) return true;
                },
            }
        }
        assert(sp == 0);
        return false;
    }

    fn scalar_dom_contained(self: *ExtCompiler, dom: DomId, set_v: Id) Err!bool {
        assert(dom < self.pool.nodes.items.len);
        assert(set_v != none);
        const p = &self.ctx.env.pool;
        const se = p.get(set_v);
        switch (self.pool.nodes.items[dom].kind) {
            .boolean => {
                const es = self.ctx.enumerate_set(set_v, max_items) catch return false;
                return (try self.ctx.find_val(es, value.true_id)) != null and
                    (try self.ctx.find_val(es, value.false_id)) != null;
            },
            .integer => |r| {
                if (se.tag == .inf_int) return true;
                if (se.tag == .inf_nat) return r.lo >= 0;
                const es = self.ctx.enumerate_set(set_v, max_items) catch return false;
                if (range_of_ints(p, es)) |iv_r| return r.lo >= iv_r.lo and r.hi <= iv_r.hi;
                var iv: i64 = r.lo;
                while (iv <= r.hi) : (iv += 1) {
                    const vid = p.mk_int(iv) catch |err| return map_eval_err(err);
                    if ((try self.ctx.find_val(es, vid)) == null) return false;
                }
                return true;
            },
            .enumeration => |vals| {
                for (vals) |v| if (!try self.val_in_const_set(v, set_v)) return false;
                return true;
            },
            else => return false,
        }
    }

    fn try_compile_place_in_const_set(
        self: *ExtCompiler,
        pl: Place,
        sv: Id,
        last_kind: *ValKind,
    ) Err!bool {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(sv != none);
        const dnode = self.pool.nodes.items[pl.dom];
        if (dnode.kind != .function and dnode.kind != .record and
            dnode.kind != .subset and dnode.kind != .sequence)
        {
            return false;
        }
        if (try self.dom_contained_in_const_set(pl.dom, sv)) {
            try self.emit(.{ .push = 1 });
            last_kind.* = .boolean;
            return true;
        }
        return false;
    }

    fn step_set_bin(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        rhs: Term,
        op: GpuOp,
        last_kind: *ValKind,
    ) Err!void {
        assert(rhs.node < self.ctx.store.nodes.items.len);
        if (last_kind.* != .narrow_set) return error.Bail;
        if (try self.ctx.eval_const(rhs)) |rv| {
            const re = try self.ctx.enumerate_set(rv, 64);
            var univ: std.ArrayList(Id) = .empty;
            try univ.appendSlice(self.ctx.gpa, last_kind.narrow_set);
            var rmask: u64 = 0;
            for (re) |el| {
                if (try self.ctx.find_val(univ.items, el)) |pos| {
                    rmask |= @as(u64, 1) << @intCast(pos);
                } else if (op == .set_union or op == .set_subseteq) {
                    if (univ.items.len >= 64) return error.Bail;
                    const pos = univ.items.len;
                    try univ.append(self.ctx.gpa, el);
                    rmask |= @as(u64, 1) << @intCast(pos);
                }
            }
            try self.emit(.{ .push = rmask });
            try self.emit(op);
            last_kind.* = if (op == .set_subseteq) .boolean else .{ .narrow_set = univ.items };
            return;
        }
        const h = last_kind.*;
        try work.append(self.ctx.gpa, .{ .emit_op = op });
        try work.append(self.ctx.gpa, .{ .coerce = h });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = h } });
        assert(work.items.len >= 3);
    }

    fn try_compile_const_subseteq_bitset(
        self: *ExtCompiler,
        lhs: Term,
        rhs: Term,
        last_kind: *ValKind,
    ) Err!bool {
        assert(lhs.node < self.ctx.store.nodes.items.len);
        const lv = (try self.ctx.eval_const(lhs)) orelse return false;
        const bitems = (try self.resolve_bit_set(rhs)) orelse return false;
        const elems = try self.ctx.enumerate_set(lv, max_items);
        if (elems.len == 0) {
            try self.emit(.{ .push = 1 });
            last_kind.* = .boolean;
            return true;
        }
        var first = true;
        for (elems) |el| {
            var bit_opt: ?u16 = null;
            for (bitems) |bi| {
                const eq = self.ctx.env.pool.value_eq(bi.val, el) catch |err|
                    return map_eval_err(err);
                if (eq) {
                    bit_opt = bi.bit_off;
                    break;
                }
            }
            const bit = bit_opt orelse {
                if (!first) try self.emit(.drop);
                try self.emit(.{ .push = 0 });
                last_kind.* = .boolean;
                return true;
            };
            const rop: GpuOp = if (self.prime_depth > 0)
                .{ .read_next_bit = bit }
            else
                .{ .read_bit = bit };
            try self.emit(rop);
            if (!first) try self.emit(.set_inter);
            first = false;
        }
        last_kind.* = .boolean;
        assert(!first);
        return true;
    }

    fn try_compile_in_seq_domain(
        self: *ExtCompiler,
        elem_t: Term,
        set_t: Term,
        last_kind: *ValKind,
    ) Err!bool {
        assert(elem_t.node < self.ctx.store.nodes.items.len);
        assert(set_t.node < self.ctx.store.nodes.items.len);
        const sn = self.ctx.expr(set_t);
        if (sn != .op or sn.op.kind != .domain) return false;
        const dxs = self.ctx.args(sn.op.args);
        if (dxs.len != 1) return false;
        const pl = (try self.resolve_place(set_t.with(dxs[0]))) orelse return false;
        if (self.pool.nodes.items[pl.dom].kind != .sequence) return false;
        const lid = self.tables.find_seq(pl.off) orelse return false;
        if (try self.ctx.eval_const(elem_t)) |ev| {
            if (self.ctx.env.pool.tag(ev) != .int_v) {
                try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
                try self.emit(.{ .push = 0 });
                try self.emit(.eq);
                const j_empty = try self.emit_jump(.{ .jump_if_true = 0 });
                try self.emit(.bail);
                self.patch_jump(j_empty);
                try self.emit(.{ .push = 0 });
                last_kind.* = .boolean;
                return true;
            }
            const kv = self.ctx.env.pool.int_of(ev);
            if (kv < 1 or kv > 64) {
                try self.emit(.{ .push = 0 });
            } else {
                try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
                try self.emit(.{ .push = ir.int_value(@intCast(kv)) });
                try self.emit(.{ .int_cmp = .ge });
            }
            last_kind.* = .boolean;
            return true;
        }
        if (self.next_local >= 15) return error.Bail;
        const slot = self.next_local;
        self.next_local += 1;
        defer self.next_local -= 1;
        try self.compile_int_expr(elem_t);
        try self.emit(.{ .store_local = slot });
        try self.emit(.{ .load_local = slot });
        try self.emit(.{ .push = ir.int_value(1) });
        try self.emit(.{ .int_cmp = .ge });
        const jf = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .load_local = slot });
        try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
        try self.emit(.{ .int_cmp = .le });
        const jd = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(jf);
        try self.emit(.{ .push = 0 });
        self.patch_jump(jd);
        last_kind.* = .boolean;
        return true;
    }

    fn compile_in_set_filter(
        self: *ExtCompiler,
        ev: Id,
        set_t: Term,
        last_kind: *ValKind,
    ) Err!bool {
        assert(ev != none);
        const sn = self.ctx.expr(set_t);
        if (sn != .set_filter) return false;
        const sf = sn.set_filter;
        const base_t = set_t.with(sf.bound.set_node);
        const bitems = (try self.resolve_bit_set(base_t)) orelse return false;
        var found_bit: ?u16 = null;
        for (bitems) |it| {
            const eq = self.ctx.env.pool.value_eq(it.val, ev) catch |err|
                return map_eval_err(err);
            if (eq) {
                found_bit = it.bit_off;
                break;
            }
        }
        const bit = found_bit orelse {
            try self.emit(.{ .push = 0 });
            last_kind.* = .boolean;
            return true;
        };
        const rop: GpuOp = if (self.prime_depth > 0)
            .{ .read_next_bit = bit }
        else
            .{ .read_bit = bit };
        try self.emit(rop);
        const j_skip = try self.emit_jump(.{ .jump_if_false = 0 });
        const bt = try self.ctx.bind_bound(set_t, sf.bound, ev);
        try self.compile_bool_expr(bt.with(sf.pred));
        const j_end = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(j_skip);
        try self.emit(.{ .push = 0 });
        self.patch_jump(j_end);
        last_kind.* = .boolean;
        assert(bit < 512);
        return true;
    }

    fn finish_member_in_set(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        set_t: Term,
        last_kind: *ValKind,
    ) Err!void {
        assert(set_t.node < self.ctx.store.nodes.items.len);
        assert(set_t.env < self.ctx.env.cells.items.len);
        _ = work;
        if (try self.ctx.eval_const(set_t)) |sv| {
            const stag = self.ctx.env.pool.tag(sv);
            if (stag == .inf_int and last_kind.* == .int) {
                try self.emit(.drop);
                try self.emit(.{ .push = 1 });
                last_kind.* = .boolean;
                return;
            }
            if (stag == .inf_nat and last_kind.* == .int) {
                if (last_kind.int.lo >= 0) {
                    try self.emit(.drop);
                    try self.emit(.{ .push = 1 });
                } else {
                    try self.emit(.{ .push = 0 });
                    try self.emit(.{ .int_cmp = .ge });
                }
                last_kind.* = .boolean;
                return;
            }
            const elems = try self.ctx.enumerate_set(sv, max_items);
            try self.emit_member_in_elems(elems, last_kind);
            return;
        }
        if (try self.resolve_const_set_elems(set_t, max_items)) |elems| {
            try self.emit_member_in_elems(elems, last_kind);
            return;
        }
        return error.Bail;
    }

    fn member_elem_code(self: *ExtCompiler, el: Id, kind: ValKind) Err!?u64 {
        assert(el != none);
        assert(@sizeOf(ValKind) <= 32);
        const p = &self.ctx.env.pool;
        const etag = p.tag(el);
        const is_untyped_mv = etag == .model_v and p.get(el).b == 0;
        switch (kind) {
            .boolean => {
                if (etag == .bool_v) return @intFromBool(p.get(el).i != 0);
                if (is_untyped_mv) return null;
                return error.Bail;
            },
            .int => |r| {
                if (etag == .int_v) {
                    const iv = std.math.cast(i32, p.int_of(el)) orelse return null;
                    if (iv < r.lo or iv > r.hi) return null;
                    return ir.int_value(iv);
                }
                if (is_untyped_mv) return null;
                return error.Bail;
            },
            .enum_vals => |xs| {
                const idx = (try self.ctx.find_val(xs, el)) orelse return null;
                return idx;
            },
            .narrow_set => |xs| {
                if (is_untyped_mv) return null;
                if (!value.ValuePool.is_set_tag(etag) or xs.len > 31) return error.Bail;
                const es = try self.ctx.enumerate_set(el, max_items);
                var mask: u64 = 0;
                var all_in = true;
                for (es) |item| {
                    if (try self.ctx.find_val(xs, item)) |idx| {
                        mask |= @as(u64, 1) << @intCast(idx);
                    } else {
                        all_in = false;
                    }
                }
                return if (all_in) mask else null;
            },
        }
    }

    fn emit_member_in_elems(
        self: *ExtCompiler,
        elems: []const Id,
        last_kind: *ValKind,
    ) Err!void {
        assert(elems.len <= max_items);
        if (last_kind.* == .int) {
            if (range_of_ints(&self.ctx.env.pool, elems)) |r| {
                try self.emit(.{ .int_in_range = r });
                last_kind.* = .boolean;
                return;
            }
        }
        const start: u32 = @intCast(self.tables.values.items.len);
        for (elems) |el| {
            if (try self.member_elem_code(el, last_kind.*)) |enc| {
                try self.tables.values.append(self.ctx.gpa, enc);
            }
        }
        const count = self.tables.values.items.len - start;
        if (count == 0) {
            try self.emit(.drop);
            try self.emit(.{ .push = 0 });
        } else {
            try self.emit(.{ .int_in_slice = .{ .start = start, .len = @intCast(count) } });
        }
        last_kind.* = .boolean;
        assert(last_kind.* == .boolean);
    }

    fn compile_apply_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        ap: @FieldType(ast.Expr, "apply"),
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        const xs = self.ctx.args(ap.args);
        const name = self.ctx.env.strings.get(ap.op_name);
        assert(name.len > 0);
        if (ap.module_alias == none) {
            if (std.mem.eql(u8, name, "Len") and xs.len == 1) {
                try self.compile_len_apply(t.with(xs[0]), last_kind);
                return;
            }
            if (std.mem.eql(u8, name, "Head") and xs.len == 1) {
                const pl = (try self.resolve_place(t.with(xs[0]))) orelse return error.Bail;
                const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
                const seq_dom = self.pool.nodes.items[pl.dom].kind.sequence;
                try self.emit(.{ .seq_head = .{ .layout = lid, .source = pl.source } });
                last_kind.* = try self.val_kind_of_dom(seq_dom.elem);
                return;
            }
            if (std.mem.eql(u8, name, "Cardinality") and xs.len == 1) {
                try work.append(self.ctx.gpa, .{ .emit_op = .set_card });
                const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = null } };
                try work.append(self.ctx.gpa, ev);
                last_kind.* = .{ .int = .{ .lo = 0, .hi = 64 } };
                return;
            }
            if (std.mem.eql(u8, name, "FoldFunctionOnSet") and xs.len == 4) {
                return self.compile_fold_fcn_on_set(t, xs, last_kind);
            }
        }
        // Finite-subset recursive operator fold (e.g. `Maximum(S)` over small universe).
        if (xs.len == 1) {
            const res = self.ctx.env.resolve_ref(
                ap.op_name,
                ap.module_alias,
                t.env,
                xs,
            ) catch |err| return map_eval_err(err);
            if (res.kind == .sym and res.sym.kind == .def) {
                try work.append(self.ctx.gpa, .{ .fold_lut = .{
                    .def_id = res.sym.id,
                    .def_scope = res.scope,
                } });
                const ev: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = null } };
                try work.append(self.ctx.gpa, ev);
                assert(work.items.len >= 2);
                return;
            }
        }
        _ = hint;
        return error.Bail;
    }

    fn compile_field_access(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        fa: @FieldType(ast.Expr, "field_access"),
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(fa.rec < self.ctx.store.nodes.items.len);
        const rec_t = try self.ctx.expand(t.with(fa.rec));
        const rn = self.ctx.expr(rec_t);
        if (rn == .choose) {
            try self.compile_choose_node(work, rec_t, rn.choose, fa.field, hint, last_kind);
            return;
        }
        if (rn == .fcn_apply) {
            if (try self.try_compile_fcn_rec_field(work, rec_t, rn.fcn_apply, fa.field)) {
                return;
            }
        }
        try work.append(self.ctx.gpa, .{ .field_proj = fa.field });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = rec_t, .hint = null } });
        assert(work.items.len >= 2);
    }

    fn try_compile_fcn_rec_field(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        fa: @FieldType(ast.Expr, "fcn_apply"),
        fname: ast.StrId,
    ) Err!bool {
        assert(fname < self.ctx.env.strings.count());
        const fargs = self.ctx.args(fa.args);
        if (fargs.len != 1) return false;
        const pl = (try self.resolve_place(t.with(fa.fcn))) orelse return false;
        const dnode = self.pool.nodes.items[pl.dom];
        if (dnode.kind != .function) return false;
        const fdom = dnode.kind.function;
        const enode = self.pool.nodes.items[fdom.elem];
        if (enode.kind != .record) return false;
        var found: ?RecFieldDom = null;
        for (enode.kind.record) |rf| if (rf.name == fname) {
            found = rf;
            break;
        };
        const rf = found orelse return error.Bail;
        const sf = self.pool.scalar_field(rf.dom, pl.off + rf.rel_off, null) orelse return false;
        const reg = try self.tables.register_fcn_layout(
            self.ctx.gpa,
            &self.ctx.env.pool,
            sf,
            fdom.keys,
            fdom.elem_bits,
        );
        const out_kind = try self.val_kind_of_dom(rf.dom);
        try work.append(self.ctx.gpa, .{ .fcn_idx_after = .{
            .layout = reg.id,
            .source = pl.source,
            .key_kind = reg.key_kind,
            .out_kind = out_kind,
        } });
        try work.append(self.ctx.gpa, .{ .eval = .{
            .term = t.with(fargs[0]),
            .hint = reg.key_kind,
        } });
        assert(reg.id < self.tables.functions.items.len);
        return true;
    }

    fn compile_choose_or_minmax(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        ch: @FieldType(ast.Expr, "choose"),
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(ch.body < self.ctx.store.nodes.items.len);
        assert(t.env < self.ctx.env.cells.items.len);
        if (try self.try_compile_minmax_choose(t, ch, last_kind)) return;
        try self.compile_choose_node(work, t, ch, null, hint, last_kind);
    }

    fn compile_case_expr(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        ce: @FieldType(ast.Expr, "case_expr"),
        hint: ?ValKind,
    ) Err!void {
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.ctx.store.case_arms, ce.arms);
        assert(arms.len > 0);
        const inferred = try self.infer_case_hint(t, arms, ce.other);
        const eff_hint = choose_branch_hint(hint, inferred);
        const cs = try self.ctx.gpa.create(CaseState);
        cs.* = .{ .term = t, .arms = arms, .other = ce.other, .hint = eff_hint };
        try work.append(self.ctx.gpa, .{ .case_step = cs });
        assert(work.items.len > 0);
    }

    fn infer_case_hint(
        self: *ExtCompiler,
        t: Term,
        arms: []const ast.CaseArm,
        other: ast.NodeId,
    ) Err!?ValKind {
        assert(arms.len > 0);
        var consts: std.ArrayList(Id) = .empty;
        defer consts.deinit(self.ctx.gpa);
        var dyn_kind: ?ValKind = null;
        var dyn_conflict = false;
        for (arms) |arm| {
            const bt = t.with(arm.body);
            if (try self.ctx.eval_const(bt)) |cv| {
                try consts.append(self.ctx.gpa, cv);
            } else if (self.peek_expr_kind(bt) catch null) |pk| {
                try self.accum_hint_kind(&dyn_kind, &dyn_conflict, pk);
            }
        }
        if (other != none) {
            const ot = t.with(other);
            if (try self.ctx.eval_const(ot)) |cv| {
                try consts.append(self.ctx.gpa, cv);
            } else if (self.peek_expr_kind(ot) catch null) |pk| {
                try self.accum_hint_kind(&dyn_kind, &dyn_conflict, pk);
            }
        }
        assert(consts.items.len <= arms.len + 1);
        if (dyn_conflict) return null;
        return self.finalize_inferred_hint(dyn_kind, consts.items);
    }

    fn step_expr_case(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        cs: *CaseState,
        last_kind: *ValKind,
    ) Err!void {
        assert(cs.idx <= cs.arms.len);
        while (cs.idx < cs.arms.len) {
            const arm = cs.arms[cs.idx];
            cs.idx += 1;
            if (try self.eval_static_filter(cs.term.with(arm.guard))) |cv| {
                if (!cv) continue;
                try work.append(self.ctx.gpa, .{ .case_after_tail = cs });
                try work.append(self.ctx.gpa, .{ .eval = .{
                    .term = cs.term.with(arm.body),
                    .hint = branch_eval_hint(cs.out_kind orelse cs.hint),
                } });
                return;
            }
            try work.append(self.ctx.gpa, .{ .case_after_guard = cs });
            try work.append(self.ctx.gpa, .{ .eval = .{
                .term = cs.term.with(arm.guard),
                .hint = .boolean,
            } });
            return;
        }
        if (cs.other != none) {
            try work.append(self.ctx.gpa, .{ .case_after_tail = cs });
            try work.append(self.ctx.gpa, .{ .eval = .{
                .term = cs.term.with(cs.other),
                .hint = branch_eval_hint(cs.out_kind orelse cs.hint),
            } });
            return;
        }
        try self.emit(.bail);
        for (cs.end_jumps.items) |ej| self.patch_jump(ej);
        last_kind.* = cs.out_kind orelse cs.hint orelse any_int_kind;
        assert(cs.idx == cs.arms.len);
    }

    fn compile_len_apply(self: *ExtCompiler, raw_arg: Term, last_kind: *ValKind) Err!void {
        assert(raw_arg.node < self.ctx.store.nodes.items.len);
        const arg = try self.ctx.expand(raw_arg);
        if (try self.resolve_place(arg)) |pl| {
            const dnode = self.pool.nodes.items[pl.dom];
            if (dnode.kind == .sequence) {
                const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
                try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
                const cap = self.tables.sequences.items[lid].capacity;
                last_kind.* = .{ .int = .{ .lo = 0, .hi = cap } };
                return;
            }
            if (dnode.kind == .function) {
                const f = dnode.kind.function;
                const p = &self.ctx.env.pool;
                for (f.keys, 0..) |k, ki| {
                    if (p.tag(k) != .int_v or p.int_of(k) != @as(i64, @intCast(ki + 1))) {
                        return error.Bail;
                    }
                }
                const n: i32 = @intCast(f.keys.len);
                try self.emit(.{ .push = ir.int_value(n) });
                last_kind.* = .{ .int = .{ .lo = n, .hi = n } };
                return;
            }
        }
        const n = self.ctx.expr(arg);
        if (n == .op and n.op.kind == .tuple) {
            const k: i32 = @intCast(self.ctx.args(n.op.args).len);
            try self.emit(.{ .push = ir.int_value(k) });
            last_kind.* = .{ .int = .{ .lo = k, .hi = k } };
            return;
        }
        if (n == .apply and n.apply.module_alias == none) {
            const nm = self.ctx.env.strings.get(n.apply.op_name);
            const ax = self.ctx.args(n.apply.args);
            if (std.mem.eql(u8, nm, "Append") and ax.len == 2) {
                const pl = (try self.resolve_place(arg.with(ax[0]))) orelse return error.Bail;
                const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
                try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
                try self.emit(.{ .push = 1 });
                try self.emit(.int_add);
                last_kind.* = any_int_kind;
                return;
            }
            if (std.mem.eql(u8, nm, "Tail") and ax.len == 1) {
                const pl = (try self.resolve_place(arg.with(ax[0]))) orelse return error.Bail;
                const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
                try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
                try self.emit(.dup);
                try self.emit(.{ .push = 1 });
                try self.emit(.{ .int_cmp = .ge });
                const ok = try self.emit_jump(.{ .jump_if_true = 0 });
                try self.emit(.bail);
                self.patch_jump(ok);
                try self.emit(.{ .push = 1 });
                try self.emit(.int_sub);
                last_kind.* = any_int_kind;
                return;
            }
        }
        assert(arg.env < self.ctx.env.cells.items.len);
        return error.Bail;
    }

    fn try_compile_minmax_choose(
        self: *ExtCompiler,
        t: Term,
        ch: @FieldType(ast.Expr, "choose"),
        last_kind: *ValKind,
    ) Err!bool {
        assert(ch.body < self.ctx.store.nodes.items.len);
        if (ch.bound.is_tuple) return false;
        const set_t = try self.ctx.expand(t.with(ch.bound.set_node));
        var cands: [32]Term = undefined;
        const n_cands = (try self.collect_minmax_cands(set_t, &cands)) orelse return false;
        const want_min = (try self.match_minmax_cmp(t, ch, set_t)) orelse return false;
        if (n_cands == 1) {
            try self.compile_int_expr(cands[0]);
            last_kind.* = any_int_kind;
            return true;
        }
        if (self.next_local >= 14) return error.Bail;
        const best_slot = self.next_local;
        const cur_slot = self.next_local + 1;
        self.next_local += 2;
        defer self.next_local -= 2;
        try self.compile_int_expr(cands[0]);
        try self.emit(.{ .store_local = best_slot });
        for (cands[1..n_cands]) |cand| {
            try self.compile_int_expr(cand);
            try self.emit(.{ .store_local = cur_slot });
            try self.emit(.{ .load_local = cur_slot });
            try self.emit(.{ .load_local = best_slot });
            try self.emit(.{ .int_cmp = if (want_min) .lt else .gt });
            const keep = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .load_local = cur_slot });
            try self.emit(.{ .store_local = best_slot });
            self.patch_jump(keep);
        }
        try self.emit(.{ .load_local = best_slot });
        last_kind.* = any_int_kind;
        assert(self.next_local <= 14);
        return true;
    }

    fn collect_minmax_cands(self: *ExtCompiler, set_t: Term, out: *[32]Term) Err!?usize {
        assert(set_t.node < self.ctx.store.nodes.items.len);
        assert(out.len == 32);
        const sn = self.ctx.expr(set_t);
        if (sn == .op and sn.op.kind == .set_enum) {
            const items = self.ctx.args(sn.op.args);
            if (items.len == 0 or items.len > out.len) return null;
            for (items, 0..) |it, i| out[i] = set_t.with(it);
            return items.len;
        }
        if (sn == .set_map) {
            const bs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, sn.set_map.bounds);
            if (bs.len != 1) return null;
            const elems = (try self.resolve_const_set_elems(
                set_t.with(bs[0].set_node),
                32,
            )) orelse return null;
            if (elems.len == 0 or elems.len > out.len) return null;
            for (elems, 0..) |el, i| {
                const bt = try self.ctx.bind_bound(set_t, bs[0], el);
                out[i] = bt.with(sn.set_map.elem);
            }
            return elems.len;
        }
        return null;
    }

    fn match_minmax_cmp(
        self: *ExtCompiler,
        t: Term,
        ch: @FieldType(ast.Expr, "choose"),
        set_t: Term,
    ) Err!?bool {
        assert(ch.body < self.ctx.store.nodes.items.len);
        const body_t = try self.ctx.expand(t.with(ch.body));
        const bn = self.ctx.expr(body_t);
        if (bn != .quant or !bn.quant.is_forall) return null;
        const qbs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, bn.quant.bounds);
        if (qbs.len != 1 or qbs[0].is_tuple or qbs[0].names.len != 1) return null;
        const qbn = self.ctx.expr(body_t.with(bn.quant.body));
        if (qbn != .op or (qbn.op.kind != .le and qbn.op.kind != .ge)) return null;
        const cxs = self.ctx.args(qbn.op.args);
        if (cxs.len != 2) return null;
        const xns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, ch.bound.names);
        const yns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, qbs[0].names);
        if (xns.len != 1 or yns.len != 1) return null;
        const l0 = self.ctx.expr(body_t.with(cxs[0]));
        const r0 = self.ctx.expr(body_t.with(cxs[1]));
        const x_is_lhs = l0 == .ident and l0.ident.name == xns[0];
        const x_is_rhs = r0 == .ident and r0.ident.name == xns[0];
        if (!x_is_lhs and !x_is_rhs) return null;
        const other_node = if (x_is_lhs) cxs[1] else cxs[0];
        const other_e = self.ctx.expr(body_t.with(other_node));
        var matched = other_e == .ident and other_e.ident.name == yns[0];
        if (!matched) {
            matched = try self.match_range_minmax_other(
                set_t,
                body_t,
                qbs[0],
                other_node,
                yns[0],
            );
        }
        if (!matched) return null;
        const is_min = (qbn.op.kind == .le and x_is_lhs) or (qbn.op.kind == .ge and x_is_rhs);
        assert(x_is_lhs != x_is_rhs);
        return is_min;
    }

    fn match_range_minmax_other(
        self: *ExtCompiler,
        set_t: Term,
        body_t: Term,
        qb: ast.Bound,
        other_node: ast.NodeId,
        y_name: ast.StrId,
    ) Err!bool {
        assert(other_node < self.ctx.store.nodes.items.len);
        const sn = self.ctx.expr(set_t);
        if (sn != .set_map) return false;
        const mbs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, sn.set_map.bounds);
        if (mbs.len != 1 or mbs[0].is_tuple or mbs[0].names.len != 1) return false;
        const v_name = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, mbs[0].names)[0];
        const m_elems = (try self.resolve_const_set_elems(
            set_t.with(mbs[0].set_node),
            32,
        )) orelse return false;
        const q_elems = (try self.resolve_const_set_elems(
            body_t.with(qb.set_node),
            32,
        )) orelse return false;
        if (m_elems.len != q_elems.len) return false;
        for (m_elems) |el| if ((try self.ctx.find_val(q_elems, el)) == null) return false;
        const me = self.ctx.expr(set_t.with(sn.set_map.elem));
        const oe = self.ctx.expr(body_t.with(other_node));
        if (me != .fcn_apply or oe != .fcn_apply) return false;
        const margs = self.ctx.args(me.fcn_apply.args);
        const oargs = self.ctx.args(oe.fcn_apply.args);
        if (margs.len != 1 or oargs.len != 1) return false;
        const ma = self.ctx.expr(set_t.with(margs[0]));
        const oa = self.ctx.expr(body_t.with(oargs[0]));
        if (ma != .ident or ma.ident.name != v_name or oa != .ident or oa.ident.name != y_name) {
            return false;
        }
        const mpl = (try self.resolve_place(set_t.with(me.fcn_apply.fcn))) orelse return false;
        const opl = (try self.resolve_place(body_t.with(oe.fcn_apply.fcn))) orelse return false;
        assert(mpl.dom < self.pool.nodes.items.len);
        return mpl.dom == opl.dom and mpl.off == opl.off and mpl.source == opl.source;
    }

    fn compile_choose_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        ch: @FieldType(ast.Expr, "choose"),
        proj_field: ?ast.StrId,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(ch.body < self.ctx.store.nodes.items.len);
        const items = (try self.resolve_bit_set(t.with(ch.bound.set_node))) orelse {
            return self.compile_choose_narrow(t, ch, proj_field, hint, last_kind);
        };
        if (items.len == 0) return error.Bail;
        const p = &self.ctx.env.pool;
        const sample = try self.ctx.gpa.alloc(Id, items.len);
        for (items, sample) |it, *dst| {
            dst.* = if (proj_field) |fnm| try extract_record_field(p, it.val, fnm) else it.val;
        }
        const out_kind = hint orelse try infer_slice_val_kind(self.ctx.gpa, p, sample);
        const cs = try self.ctx.gpa.create(ChooseState);
        cs.* = .{
            .items = items,
            .bound = ch.bound,
            .pred = t.with(ch.body),
            .proj_field = proj_field,
            .out_kind = out_kind,
        };
        last_kind.* = out_kind;
        try work.append(self.ctx.gpa, .{ .choose_item = cs });
        assert(cs.items.len == items.len);
    }

    fn match_narrow_minmax(
        self: *ExtCompiler,
        t: Term,
        ch: @FieldType(ast.Expr, "choose"),
    ) Err!?bool {
        assert(ch.body < self.ctx.store.nodes.items.len);
        assert(ch.bound.set_node < self.ctx.store.nodes.items.len);
        if (ch.bound.is_tuple) return null;
        const xns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, ch.bound.names);
        if (xns.len != 1) return null;
        const body_t = try self.ctx.expand(t.with(ch.body));
        const bn = self.ctx.expr(body_t);
        if (bn != .quant or !bn.quant.is_forall) return null;
        const qbs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, bn.quant.bounds);
        if (qbs.len != 1 or qbs[0].is_tuple or qbs[0].names.len != 1) return null;
        const set_t = try self.ctx.expand(t.with(ch.bound.set_node));
        const qset_t = try self.ctx.expand(body_t.with(qbs[0].set_node));
        if (set_t.node != qset_t.node or set_t.env != qset_t.env) return null;
        const qbn = self.ctx.expr(body_t.with(bn.quant.body));
        if (qbn != .op or (qbn.op.kind != .le and qbn.op.kind != .ge)) return null;
        const cxs = self.ctx.args(qbn.op.args);
        if (cxs.len != 2) return null;
        const yns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, qbs[0].names);
        const l0 = self.ctx.expr(body_t.with(cxs[0]));
        const r0 = self.ctx.expr(body_t.with(cxs[1]));
        const x_lhs = l0 == .ident and l0.ident.name == xns[0] and
            r0 == .ident and r0.ident.name == yns[0];
        const x_rhs = r0 == .ident and r0.ident.name == xns[0] and
            l0 == .ident and l0.ident.name == yns[0];
        if (!x_lhs and !x_rhs) return null;
        return (qbn.op.kind == .le and x_lhs) or (qbn.op.kind == .ge and x_rhs);
    }

    fn emit_narrow_minmax_select(
        self: *ExtCompiler,
        slot: u4,
        elems: []const Id,
        out_kind: ValKind,
        want_min: bool,
    ) Err!bool {
        assert(elems.len > 0 and elems.len <= 64);
        assert(slot < 16);
        const p = &self.ctx.env.pool;
        var vals: [64]i64 = undefined;
        var order: [64]u8 = undefined;
        for (elems, 0..) |ev, i| {
            if (p.tag(ev) != .int_v) return false;
            vals[i] = p.get(ev).i;
            order[i] = @intCast(i);
        }
        for (1..elems.len) |i| {
            const key = order[i];
            const kv = vals[key];
            var j = i;
            while (j > 0) : (j -= 1) {
                const pv = vals[order[j - 1]];
                const swap = if (want_min) kv < pv else kv > pv;
                if (!swap) break;
                order[j] = order[j - 1];
            }
            order[j] = key;
        }
        var done_jmps: [64]u32 = undefined;
        for (order[0..elems.len], 0..) |idx, k| {
            try self.emit(.{ .load_local = slot });
            try self.emit(.{ .push = @as(u64, 1) << @intCast(idx) });
            try self.emit(.set_inter);
            try self.emit(.{ .push = 0 });
            try self.emit(.{ .int_cmp = .ne });
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .push = try self.encode_const_for_kind(elems[idx], out_kind) });
            done_jmps[k] = try self.emit_jump(.{ .jump = 0 });
            self.patch_jump(skip);
        }
        try self.emit(.bail);
        for (done_jmps[0..elems.len]) |dj| self.patch_jump(dj);
        return true;
    }

    fn compile_choose_narrow(
        self: *ExtCompiler,
        t: Term,
        ch: @FieldType(ast.Expr, "choose"),
        proj_field: ?ast.StrId,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(ch.body < self.ctx.store.nodes.items.len);
        assert(ch.bound.set_node < self.ctx.store.nodes.items.len);
        if (self.next_local >= 15) return error.Bail;
        const set_kind = try self.compile_expr(t.with(ch.bound.set_node), null);
        if (set_kind != .narrow_set or set_kind.narrow_set.len == 0) return error.Bail;
        const elems = set_kind.narrow_set;
        if (elems.len > 64) return error.Bail;
        const p = &self.ctx.env.pool;
        const sample = try self.ctx.gpa.alloc(Id, elems.len);
        for (elems, sample) |ev, *dst| {
            dst.* = if (proj_field) |fnm| try extract_record_field(p, ev, fnm) else ev;
        }
        const out_kind = hint orelse try infer_slice_val_kind(self.ctx.gpa, p, sample);
        const slot = self.next_local;
        self.next_local += 1;
        defer self.next_local -= 1;
        try self.emit(.{ .store_local = slot });
        if (proj_field == null) {
            if (try self.match_narrow_minmax(t, ch)) |want_min| {
                if (try self.emit_narrow_minmax_select(slot, elems, out_kind, want_min)) {
                    last_kind.* = out_kind;
                    return;
                }
            }
        }
        var done_jmps: [64]u32 = undefined;
        var n_done: usize = 0;
        for (elems, sample, 0..) |ev, sv, idx| {
            const bt = try self.ctx.bind_bound(t, ch.bound, ev);
            if (try self.eval_static_filter(bt.with(ch.body))) |ok| {
                if (!ok) continue;
            }
            try self.emit(.{ .load_local = slot });
            try self.emit(.{ .push = @as(u64, 1) << @intCast(idx) });
            try self.emit(.set_inter);
            try self.emit(.{ .push = 0 });
            try self.emit(.{ .int_cmp = .ne });
            const skip1 = try self.emit_jump(.{ .jump_if_false = 0 });
            var skip2: ?u32 = null;
            if ((try self.eval_static_filter(bt.with(ch.body))) == null) {
                try self.compile_bool_expr(bt.with(ch.body));
                skip2 = try self.emit_jump(.{ .jump_if_false = 0 });
            }
            try self.emit(.{ .push = try self.encode_const_for_kind(sv, out_kind) });
            done_jmps[n_done] = try self.emit_jump(.{ .jump = 0 });
            n_done += 1;
            if (skip2) |s2| self.patch_jump(s2);
            self.patch_jump(skip1);
        }
        try self.emit(.bail);
        for (done_jmps[0..n_done]) |dj| self.patch_jump(dj);
        last_kind.* = out_kind;
    }

    fn flatten_bounds(
        self: *ExtCompiler,
        raw: []const ast.Bound,
        max_bounds: usize,
    ) Err![]const ast.Bound {
        assert(raw.len > 0 and max_bounds > 0);
        var total: usize = 0;
        for (raw) |b| total += if (b.is_tuple) 1 else b.names.len;
        if (total > max_bounds) return error.Bail;
        if (total == raw.len) return raw;
        const out = try self.ctx.gpa.alloc(ast.Bound, total);
        var idx: usize = 0;
        for (raw) |b| {
            if (b.is_tuple or b.names.len == 1) {
                out[idx] = b;
                idx += 1;
            } else {
                var k: u32 = 0;
                while (k < b.names.len) : (k += 1) {
                    out[idx] = .{
                        .names = .{ .start = b.names.start + k, .len = 1 },
                        .is_tuple = false,
                        .set_node = b.set_node,
                    };
                    idx += 1;
                }
            }
        }
        assert(idx == total);
        return out;
    }

    fn compile_quant_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        q: @FieldType(ast.Expr, "quant"),
        last_kind: *ValKind,
    ) Err!void {
        const raw_bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds);
        const bounds = try self.flatten_bounds(raw_bounds, 8);
        assert(bounds.len > 0);
        if (bounds.len > 1) {
            return self.compile_multi_quant(work, t, q.is_forall, bounds, q.body, last_kind);
        }
        const b0 = bounds[0];
        const inner_body = t.with(q.body);
        if (try self.resolve_bit_set(t.with(b0.set_node))) |items| {
            return self.compile_bitset_quant(
                work,
                t,
                q.is_forall,
                b0,
                items,
                inner_body,
                last_kind,
            );
        }
        if (try self.resolve_diff_quant_set(t.with(b0.set_node))) |dq| {
            const qs = try self.ctx.gpa.create(QuantState);
            qs.* = .{
                .is_forall = q.is_forall,
                .items = dq.items,
                .bit_offs = dq.bit_offs,
                .negate_bits = true,
                .bound = b0,
                .body = inner_body,
            };
            last_kind.* = .boolean;
            try work.append(self.ctx.gpa, .{ .quant_item = qs });
            assert(qs.items.len == dq.bit_offs.len);
            return;
        }
        if (try self.resolve_const_set_elems(t.with(b0.set_node), max_items)) |elems| {
            const qs = try self.ctx.gpa.create(QuantState);
            qs.* = .{
                .is_forall = q.is_forall,
                .items = elems,
                .bit_offs = null,
                .bound = b0,
                .body = inner_body,
            };
            last_kind.* = .boolean;
            try work.append(self.ctx.gpa, .{ .quant_item = qs });
            assert(qs.items.len == elems.len);
            return;
        }
        if (try self.try_compile_seq_dom_quant(t, q.is_forall, b0, inner_body, last_kind)) return;
        const set_exp = try self.ctx.expand(t.with(b0.set_node));
        if (self.ctx.expr(set_exp) == .set_filter) {
            return self.compile_filtered_const_quant(t, q.is_forall, b0, inner_body, last_kind);
        }
        const nq = try self.ctx.gpa.create(NarrowQuantState);
        nq.* = .{ .is_forall = q.is_forall, .bound = b0, .body = inner_body };
        try work.append(self.ctx.gpa, .{ .narrow_quant_after = nq });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = set_exp, .hint = null } });
        last_kind.* = .boolean;
    }

    fn try_compile_seq_dom_quant(
        self: *ExtCompiler,
        t: Term,
        is_forall: bool,
        b0: ast.Bound,
        body: Term,
        last_kind: *ValKind,
    ) Err!bool {
        assert(b0.set_node < self.ctx.store.nodes.items.len);
        const set_t = try self.ctx.expand(t.with(b0.set_node));
        const sn = self.ctx.expr(set_t);
        if (sn == .op and sn.op.kind == .domain) {
            const xs = self.ctx.args(sn.op.args);
            if (xs.len != 1) return false;
            const pl = (try self.resolve_place(set_t.with(xs[0]))) orelse return false;
            const node = self.pool.nodes.items[pl.dom];
            if (node.kind != .sequence) return false;
            const lid = self.tables.find_seq(pl.off) orelse return false;
            const cap = node.kind.sequence.capacity;
            try self.emit_bounded_int_quant(
                is_forall,
                b0,
                body,
                1,
                cap,
                .{ .seq_len = .{ .layout = lid, .source = pl.source } },
                null,
            );
            last_kind.* = .boolean;
            return true;
        }
        if (sn == .op and sn.op.kind == .dot_dot) {
            const xs = self.ctx.args(sn.op.args);
            if (xs.len != 2) return false;
            const lo_v = (try self.ctx.eval_const(set_t.with(xs[0]))) orelse return false;
            if (self.ctx.env.pool.tag(lo_v) != .int_v) return false;
            const lo = std.math.cast(i32, self.ctx.env.pool.int_of(lo_v)) orelse return false;
            const hi_t = set_t.with(xs[1]);
            const max_hi = (try self.infer_seq_hi_cap(hi_t)) orelse return false;
            if (max_hi < lo or max_hi - lo > 32) return false;
            try self.emit_bounded_int_quant(is_forall, b0, body, lo, max_hi, null, hi_t);
            last_kind.* = .boolean;
            return true;
        }
        assert(body.node < self.ctx.store.nodes.items.len);
        return false;
    }

    fn infer_seq_hi_cap(self: *ExtCompiler, hi_raw: Term) Err!?i32 {
        assert(hi_raw.node < self.ctx.store.nodes.items.len);
        const hi_t = try self.ctx.expand(hi_raw);
        const n = self.ctx.expr(hi_t);
        if (n == .apply and n.apply.module_alias == none) {
            const nm = self.ctx.env.strings.get(n.apply.op_name);
            const xs = self.ctx.args(n.apply.args);
            if (std.mem.eql(u8, nm, "Len") and xs.len == 1) {
                const pl = (try self.resolve_place(hi_t.with(xs[0]))) orelse return null;
                const d = self.pool.nodes.items[pl.dom];
                if (d.kind == .sequence) return @intCast(d.kind.sequence.capacity);
            }
        }
        if (n == .choose) {
            const s_t = try self.ctx.expand(hi_t.with(n.choose.bound.set_node));
            const sn = self.ctx.expr(s_t);
            if (sn == .op and sn.op.kind == .set_enum) {
                var cap: i32 = 0;
                for (self.ctx.args(sn.op.args)) |a| {
                    const c = (try self.infer_seq_hi_cap(s_t.with(a))) orelse return null;
                    if (c > cap) cap = c;
                }
                if (cap > 0) return cap;
            }
        }
        assert(self.pool.nodes.items.len > 0);
        return null;
    }

    fn emit_bounded_int_quant(
        self: *ExtCompiler,
        is_forall: bool,
        b0: ast.Bound,
        body: Term,
        lo: i32,
        max_hi: i32,
        len_op: ?GpuOp,
        hi_term: ?Term,
    ) Err!void {
        assert(max_hi >= lo and max_hi - lo <= 64);
        if (self.next_local >= 15) return error.Bail;
        const hi_slot = self.next_local;
        self.next_local += 1;
        defer self.next_local -= 1;
        if (len_op) |op| {
            try self.emit(op);
        } else {
            try self.compile_int_expr(hi_term.?);
        }
        try self.emit(.{ .store_local = hi_slot });
        var exits: std.ArrayList(u32) = .empty;
        defer exits.deinit(self.ctx.gpa);
        var iv: i32 = lo;
        while (iv <= max_hi) : (iv += 1) {
            try self.emit(.{ .push = @bitCast(@as(i64, iv)) });
            try self.emit(.{ .load_local = hi_slot });
            try self.emit(.{ .int_cmp = .le });
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            const val_id = self.ctx.env.pool.mk_int(iv) catch |err| return map_eval_err(err);
            const bt = try self.ctx.bind_bound(body, b0, val_id);
            try self.compile_bool_expr(bt);
            const exit_op: GpuOp = if (is_forall)
                .{ .jump_if_false = 0 }
            else
                .{ .jump_if_true = 0 };
            try exits.append(self.ctx.gpa, try self.emit_jump(exit_op));
            self.patch_jump(skip);
        }
        try self.emit(.{ .push = @intFromBool(is_forall) });
        const end_j = try self.emit_jump(.{ .jump = 0 });
        for (exits.items) |ex| self.patch_jump(ex);
        try self.emit(.{ .push = @intFromBool(!is_forall) });
        self.patch_jump(end_j);
        assert(exits.items.len <= 65);
    }

    fn compile_filtered_const_quant(
        self: *ExtCompiler,
        t: Term,
        is_forall: bool,
        b0: ast.Bound,
        body: Term,
        last_kind: *ValKind,
    ) Err!void {
        assert(b0.set_node < self.ctx.store.nodes.items.len);
        const set_t = try self.ctx.expand(t.with(b0.set_node));
        const sn = self.ctx.expr(set_t);
        if (sn != .set_filter) return error.Bail;
        const sf = sn.set_filter;
        if (try self.resolve_bit_set(set_t.with(sf.bound.set_node))) |bitems| {
            return self.compile_filtered_bitset_quant(
                set_t,
                sf,
                is_forall,
                b0,
                body,
                bitems,
                last_kind,
            );
        }
        const csv = (try self.ctx.eval_const(set_t.with(sf.bound.set_node))) orelse
            return error.Bail;
        const elems = try self.ctx.enumerate_set(csv, 64);
        var exits: std.ArrayList(u32) = .empty;
        defer exits.deinit(self.ctx.gpa);
        for (elems) |el| {
            const ft = try self.ctx.bind_bound(set_t, sf.bound, el);
            const bt = try self.ctx.bind_bound(body, b0, el);
            try self.compile_bool_expr(ft.with(sf.pred));
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.compile_bool_expr(bt);
            const exit_op: GpuOp = if (is_forall)
                .{ .jump_if_false = 0 }
            else
                .{ .jump_if_true = 0 };
            try exits.append(self.ctx.gpa, try self.emit_jump(exit_op));
            self.patch_jump(skip);
        }
        try self.emit(.{ .push = @intFromBool(is_forall) });
        const end_j = try self.emit_jump(.{ .jump = 0 });
        for (exits.items) |ex| self.patch_jump(ex);
        try self.emit(.{ .push = @intFromBool(!is_forall) });
        self.patch_jump(end_j);
        last_kind.* = .boolean;
        assert(elems.len <= 64);
    }

    fn compile_filtered_bitset_quant(
        self: *ExtCompiler,
        set_t: Term,
        sf: @FieldType(ast.Expr, "set_filter"),
        is_forall: bool,
        b0: ast.Bound,
        body: Term,
        bitems: []const BitItem,
        last_kind: *ValKind,
    ) Err!void {
        assert(bitems.len <= max_subset_elems);
        var exits: std.ArrayList(u32) = .empty;
        defer exits.deinit(self.ctx.gpa);
        for (bitems) |bi| {
            const ft = try self.ctx.bind_bound(set_t, sf.bound, bi.val);
            const bt = try self.ctx.bind_bound(body, b0, bi.val);
            if (try self.eval_static_filter(ft.with(sf.pred))) |ok| {
                if (!ok) continue;
            }
            if (try self.eval_static_filter(bt)) |bok| {
                if (is_forall and bok) continue;
                if (!is_forall and !bok) continue;
            }
            try self.emit(self.read_bit_item_op(bi));
            const skip1 = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.compile_bool_expr(ft.with(sf.pred));
            const skip2 = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.compile_bool_expr(bt);
            const exit_op: GpuOp = if (is_forall)
                .{ .jump_if_false = 0 }
            else
                .{ .jump_if_true = 0 };
            try exits.append(self.ctx.gpa, try self.emit_jump(exit_op));
            self.patch_jump(skip2);
            self.patch_jump(skip1);
        }
        try self.emit(.{ .push = @intFromBool(is_forall) });
        if (exits.items.len > 0) {
            const end_j = try self.emit_jump(.{ .jump = 0 });
            for (exits.items) |ex| self.patch_jump(ex);
            try self.emit(.{ .push = @intFromBool(!is_forall) });
            self.patch_jump(end_j);
        }
        last_kind.* = .boolean;
        assert(exits.items.len <= bitems.len);
    }

    fn resolve_fold_binop(self: *const ExtCompiler, op_t: Term) ?GpuOp {
        assert(op_t.node < self.ctx.store.nodes.items.len);
        const op_n = self.ctx.expr(op_t);
        switch (op_n) {
            .op => |o| return switch (o.kind) {
                .add => .int_add,
                .mul => .int_mul,
                else => null,
            },
            .lambda => |lam| {
                const prms = ast.AstStore.get_slice(ast.Param, &self.ctx.store.params, lam.params);
                if (prms.len != 2) return null;
                const bn = self.ctx.store.node(lam.body);
                if (bn != .op) return null;
                const bargs = self.ctx.args(bn.op.args);
                if (bargs.len != 2) return null;
                const a0 = self.ctx.store.node(bargs[0]);
                const a1 = self.ctx.store.node(bargs[1]);
                if (a0 != .ident or a1 != .ident) return null;
                const match = (a0.ident.name == prms[0].name and a1.ident.name == prms[1].name) or
                    (a0.ident.name == prms[1].name and a1.ident.name == prms[0].name);
                if (!match) return null;
                return switch (bn.op.kind) {
                    .add => .int_add,
                    .mul => .int_mul,
                    else => null,
                };
            },
            .ident => |id| {
                if (id.module_alias != none) return null;
                const op_str = self.ctx.env.strings.get(id.name);
                if (std.mem.eql(u8, op_str, "+")) return .int_add;
                if (std.mem.eql(u8, op_str, "*")) return .int_mul;
                return null;
            },
            else => return null,
        }
        assert(false);
    }

    fn compile_fold_fcn_on_set(
        self: *ExtCompiler,
        t: Term,
        xs: []const ast.NodeId,
        last_kind: *ValKind,
    ) Err!void {
        assert(xs.len == 4);
        const op_t = try self.ctx.expand(t.with(xs[0]));
        const fold_op = self.resolve_fold_binop(op_t) orelse return error.Bail;
        const f_pl = (try self.resolve_place(t.with(xs[2]))) orelse return error.Bail;
        const f_node = self.pool.nodes.items[f_pl.dom];
        if (f_node.kind != .function) return error.Bail;
        const fdom = f_node.kind.function;
        const set_t = try self.ctx.expand(t.with(xs[3]));
        const sn = self.ctx.expr(set_t);
        var elems: []const Id = &.{};
        var filt: ?@FieldType(ast.Expr, "set_filter") = null;
        if (try self.ctx.eval_const(set_t)) |sv| {
            elems = try self.ctx.enumerate_set(sv, 64);
        } else if (sn == .set_filter) {
            const csv = (try self.ctx.eval_const(set_t.with(sn.set_filter.bound.set_node))) orelse
                return error.Bail;
            elems = try self.ctx.enumerate_set(csv, 64);
            filt = sn.set_filter;
        } else {
            return error.Bail;
        }
        try self.compile_int_expr(t.with(xs[1]));
        const elem_kind = try self.val_kind_of_dom(fdom.elem);
        for (elems) |el| {
            const ki = (try self.ctx.find_val(fdom.keys, el)) orelse return error.Bail;
            const eoff: u16 = f_pl.off + @as(u16, @intCast(ki)) * fdom.elem_bits;
            const ef = self.pool.scalar_field(fdom.elem, eoff, null) orelse return error.Bail;
            var skip: ?u32 = null;
            if (filt) |sf| {
                const ft = try self.ctx.bind_bound(set_t, sf.bound, el);
                try self.compile_bool_expr(ft.with(sf.pred));
                skip = try self.emit_jump(.{ .jump_if_false = 0 });
            }
            try self.emit(.{ .read_field = .{ .field = ef, .source = f_pl.source } });
            try self.emit_coerce_kind(elem_kind, any_int_kind);
            try self.emit(fold_op);
            if (skip) |sj| self.patch_jump(sj);
        }
        last_kind.* = any_int_kind;
        assert(elems.len <= 64);
    }

    fn compile_bitset_quant(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        is_forall: bool,
        b0: ast.Bound,
        items: []const BitItem,
        body: Term,
        last_kind: *ValKind,
    ) Err!void {
        assert(body.node < self.ctx.store.nodes.items.len);
        // Static-fold check: emit one word-mask test when all elements are constant.
        var all_static = true;
        var active_mask = gpu_ir.word_zero;
        var any_active = false;
        var dyn_vals: std.ArrayList(Id) = .empty;
        var dyn_offs: std.ArrayList(u16) = .empty;
        for (items) |it| {
            const bt = try self.ctx.bind_bound(t, b0, it.val);
            if (try self.eval_static_filter(bt.with(body.node))) |res| {
                if ((!is_forall and res) or (is_forall and !res)) {
                    if (self.prime_depth == 0) {
                        active_mask = gpu_ir.word_set_bit(self.word_kind, active_mask, it.bit_off);
                        any_active = true;
                    } else {
                        all_static = false;
                        try dyn_vals.append(self.ctx.gpa, it.val);
                        try dyn_offs.append(self.ctx.gpa, it.bit_off);
                    }
                }
            } else {
                all_static = false;
                try dyn_vals.append(self.ctx.gpa, it.val);
                try dyn_offs.append(self.ctx.gpa, it.bit_off);
            }
        }
        if (all_static and self.prime_depth == 0) {
            if (!any_active) {
                try self.emit(.{ .push = @intFromBool(is_forall) });
            } else if (is_forall) {
                try self.emit(.{ .test_mask_none = active_mask });
            } else {
                try self.emit(.{ .test_mask_any = active_mask });
            }
            last_kind.* = .boolean;
            return;
        }
        const qs = try self.ctx.gpa.create(QuantState);
        qs.* = .{
            .is_forall = is_forall,
            .items = dyn_vals.items,
            .bit_offs = dyn_offs.items,
            .bound = b0,
            .body = body,
        };
        if (any_active and self.prime_depth == 0) {
            try self.emit(.{ .test_mask_any = active_mask });
            try qs.exits.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
        }
        last_kind.* = .boolean;
        try work.append(self.ctx.gpa, .{ .quant_item = qs });
        assert(dyn_vals.items.len == dyn_offs.items.len);
    }

    const DiffQuantSet = struct { items: []const Id, bit_offs: []const u16 };

    /// Resolves `ConstSet \ BitSet` (e.g. `TxId \ tx`) to enumerated elements plus negated bit
    /// offsets (`no_quant_bit` when an element of `ConstSet` is absent from `BitSet`'s universe).
    fn resolve_diff_quant_set(self: *ExtCompiler, root: Term) Err!?DiffQuantSet {
        assert(root.node < self.ctx.store.nodes.items.len);
        const t = try self.ctx.expand(root);
        const n = self.ctx.expr(t);
        if (n != .op or n.op.kind != .set_diff) return null;
        const xs = self.ctx.args(n.op.args);
        if (xs.len != 2) return null;
        const lv = (try self.ctx.eval_const(t.with(xs[0]))) orelse return null;
        const bitems = (try self.resolve_bit_set(t.with(xs[1]))) orelse return null;
        const elems = try self.ctx.enumerate_set(lv, max_items);
        const offs = try self.ctx.gpa.alloc(u16, elems.len);
        for (elems, offs) |el, *dst| {
            var bit: u16 = no_quant_bit;
            for (bitems) |bi| {
                const eq = self.ctx.env.pool.value_eq(bi.val, el) catch |err|
                    return map_eval_err(err);
                if (eq) {
                    bit = bi.bit_off;
                    break;
                }
            }
            dst.* = bit;
        }
        assert(offs.len == elems.len);
        return .{ .items = elems, .bit_offs = offs };
    }

    const QuantFrame = struct {
        term: Term,
        b_idx: usize,
        e_idx: usize,
        items: []const Id,
        bit_offs: ?[]const u16,
        negate_bits: bool = false,
    };

    fn compile_multi_quant(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        is_forall: bool,
        bounds: []const ast.Bound,
        body_node: ast.NodeId,
        last_kind: *ValKind,
    ) Err!void {
        assert(bounds.len >= 2 and bounds.len <= 8);
        assert(body_node < self.ctx.store.nodes.items.len);
        const mq = try self.ctx.gpa.create(MultiQuantState);
        mq.* = .{
            .is_forall = is_forall,
            .bounds = bounds,
            .body_node = body_node,
        };
        try self.push_quant_frame(&mq.frames, &mq.sp, t, bounds[0], 0);
        last_kind.* = .boolean;
        try work.append(self.ctx.gpa, .{ .mquant_item = mq });
    }

    fn step_mquant_item(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        mq: *MultiQuantState,
        last_kind: *ValKind,
    ) Err!void {
        assert(mq.sp <= 8);
        assert(mq.bounds.len >= 2);
        while (mq.sp > 0) {
            const top = &mq.frames[mq.sp - 1];
            if (mq.bit_skips[mq.sp - 1]) |sk| {
                self.patch_jump(sk);
                mq.bit_skips[mq.sp - 1] = null;
            }
            if (top.e_idx >= top.items.len) {
                mq.sp -= 1;
                continue;
            }
            const ei = top.e_idx;
            top.e_idx += 1;
            const bt = try self.ctx.bind_bound(top.term, mq.bounds[top.b_idx], top.items[ei]);
            if (top.bit_offs) |offs| {
                if (offs[ei] != no_quant_bit) {
                    const rop: GpuOp = if (self.prime_depth > 0)
                        .{ .read_next_bit = offs[ei] }
                    else
                        .{ .read_bit = offs[ei] };
                    try self.emit(rop);
                    mq.bit_skips[mq.sp - 1] = try self.emit_jump(
                        if (top.negate_bits) .{ .jump_if_true = 0 } else .{ .jump_if_false = 0 },
                    );
                }
            }
            if (top.b_idx + 1 < mq.bounds.len) {
                const nb = top.b_idx + 1;
                try self.push_quant_frame(&mq.frames, &mq.sp, bt, mq.bounds[nb], nb);
                continue;
            }
            const body_t = bt.with(mq.body_node);
            if (try self.eval_static_filter(body_t)) |sv| {
                if (sv == mq.is_forall) continue;
            }
            try work.append(self.ctx.gpa, .{ .mquant_step = mq });
            try work.append(self.ctx.gpa, .{ .eval = .{ .term = body_t, .hint = .boolean } });
            return;
        }
        try self.emit(.{ .push = @intFromBool(mq.is_forall) });
        const end_j = try self.emit_jump(.{ .jump = 0 });
        for (mq.exits.items) |ex| self.patch_jump(ex);
        try self.emit(.{ .push = @intFromBool(!mq.is_forall) });
        self.patch_jump(end_j);
        last_kind.* = .boolean;
    }

    fn step_mquant_after(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        mq: *MultiQuantState,
        last_kind: *ValKind,
    ) Err!void {
        assert(mq.sp > 0 and mq.sp <= 8);
        try self.emit_coerce_kind(last_kind.*, .boolean);
        const jop: GpuOp = if (mq.is_forall) .{ .jump_if_false = 0 } else .{ .jump_if_true = 0 };
        try mq.exits.append(self.ctx.gpa, try self.emit_jump(jop));
        last_kind.* = .boolean;
        try work.append(self.ctx.gpa, .{ .mquant_item = mq });
        assert(mq.exits.items.len > 0);
    }

    fn push_quant_frame(
        self: *ExtCompiler,
        frames: *[8]QuantFrame,
        sp: *usize,
        t: Term,
        b: ast.Bound,
        b_idx: usize,
    ) Err!void {
        assert(sp.* < 8);
        if (try self.resolve_bit_set(t.with(b.set_node))) |bitems| {
            const vals = try self.ctx.gpa.alloc(Id, bitems.len);
            const offs = try self.ctx.gpa.alloc(u16, bitems.len);
            for (bitems, vals, offs) |bi, *v, *o| {
                v.* = bi.val;
                o.* = bi.bit_off;
            }
            frames[sp.*] = .{
                .term = t,
                .b_idx = b_idx,
                .e_idx = 0,
                .items = vals,
                .bit_offs = offs,
            };
            sp.* += 1;
            return;
        }
        if (try self.resolve_diff_quant_set(t.with(b.set_node))) |dq| {
            frames[sp.*] = .{
                .term = t,
                .b_idx = b_idx,
                .e_idx = 0,
                .items = dq.items,
                .bit_offs = dq.bit_offs,
                .negate_bits = true,
            };
            sp.* += 1;
            return;
        }
        const elems = (try self.resolve_const_set_elems(t.with(b.set_node), max_items)) orelse
            return error.Bail;
        frames[sp.*] = .{
            .term = t,
            .b_idx = b_idx,
            .e_idx = 0,
            .items = elems,
            .bit_offs = null,
        };
        sp.* += 1;
        assert(sp.* <= 8);
    }

    fn compile_set_filter_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        sf: @FieldType(ast.Expr, "set_filter"),
        last_kind: *ValKind,
    ) Err!void {
        assert(sf.pred < self.ctx.store.nodes.items.len);
        if (try self.resolve_const_set_elems(t.with(sf.bound.set_node), 64)) |elems| {
            try self.emit(.{ .push = 0 });
            const sm = try self.ctx.gpa.create(SetMaskState);
            sm.* = .{
                .items = elems,
                .bound = sf.bound,
                .pred = t.with(sf.pred),
                .out_kind = .{ .narrow_set = elems },
            };
            last_kind.* = sm.out_kind;
            try work.append(self.ctx.gpa, .{ .set_mask_item = sm });
            assert(elems.len <= 64);
            return;
        }
        const bitems = (try self.resolve_bit_set(t.with(sf.bound.set_node))) orelse
            return error.Bail;
        if (bitems.len > 64) return error.Bail;
        const elems = try self.ctx.gpa.alloc(Id, bitems.len);
        for (bitems, elems) |bi, *dst| dst.* = bi.val;
        try self.emit(.{ .push = 0 });
        for (bitems, 0..) |bi, i| {
            try self.emit(self.read_bit_item_op(bi));
            const skip1 = try self.emit_jump(.{ .jump_if_false = 0 });
            const bt = try self.ctx.bind_bound(t, sf.bound, bi.val);
            try self.compile_bool_expr(bt.with(sf.pred));
            const skip2 = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .push = @as(u64, 1) << @intCast(i) });
            try self.emit(.set_union);
            self.patch_jump(skip2);
            self.patch_jump(skip1);
        }
        last_kind.* = .{ .narrow_set = elems };
        assert(bitems.len <= 64);
    }

    fn compile_set_map_node(
        self: *ExtCompiler,
        t: Term,
        sm: @FieldType(ast.Expr, "set_map"),
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        const bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, sm.bounds);
        if (bounds.len != 1) return error.Bail;
        assert(sm.elem < self.ctx.store.nodes.items.len);
        const items = (try self.resolve_bit_set(t.with(bounds[0].set_node))) orelse
            return self.compile_set_map_non_bitems(t, bounds[0], sm.elem, hint, last_kind);
        var any_next = self.prime_depth > 0;
        for (items) |it| if (it.source == .next) {
            any_next = true;
        };
        var univ: std.ArrayList(Id) = .empty;
        if (hint != null and hint.? == .narrow_set) {
            try univ.appendSlice(self.ctx.gpa, hint.?.narrow_set);
        }
        var masks: [64]WordVal = @splat(gpu_ir.word_zero);
        var mapped_ui: []u8 = &.{};
        var all_const = true;
        if (any_next) mapped_ui = try self.ctx.gpa.alloc(u8, items.len);
        for (items, 0..) |it, ii| {
            const bt = try self.ctx.bind_bound(t, bounds[0], it.val);
            const mv = (try self.ctx.eval_const(bt.with(sm.elem))) orelse {
                all_const = false;
                break;
            };
            const ui: usize = if (try self.ctx.find_val(univ.items, mv)) |pos| pos else blk: {
                if (hint != null and hint.? == .narrow_set) return error.Bail;
                if (univ.items.len >= 64) return error.Bail;
                const pos = univ.items.len;
                try univ.append(self.ctx.gpa, mv);
                break :blk pos;
            };
            if (any_next) {
                mapped_ui[ii] = @intCast(ui);
            } else {
                masks[ui] = gpu_ir.word_set_bit(self.word_kind, masks[ui], it.bit_off);
            }
        }
        if (!all_const) {
            return self.compile_set_map_bitems_dyn(t, bounds[0], sm.elem, items, hint, last_kind);
        }
        try self.emit_set_map_const_bits(items, any_next, &masks, mapped_ui, univ.items.len);
        last_kind.* = .{ .narrow_set = univ.items };
        assert(univ.items.len <= 64);
    }

    fn emit_set_map_const_bits(
        self: *ExtCompiler,
        items: []const BitItem,
        any_next: bool,
        masks: *const [64]WordVal,
        mapped_ui: []const u8,
        univ_len: usize,
    ) Err!void {
        assert(univ_len <= 64);
        assert(!any_next or mapped_ui.len == items.len);
        try self.emit(.{ .push = 0 });
        if (any_next) {
            for (items, mapped_ui) |it, ui| {
                try self.emit(self.read_bit_item_op(it));
                const skip = try self.emit_jump(.{ .jump_if_false = 0 });
                try self.emit(.{ .push = @as(u64, 1) << @intCast(ui) });
                try self.emit(.set_union);
                self.patch_jump(skip);
            }
            return;
        }
        for (0..univ_len) |ui| {
            if (gpu_ir.word_eql(self.word_kind, masks[ui], gpu_ir.word_zero)) continue;
            try self.emit(.{ .test_mask_any = masks[ui] });
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .push = @as(u64, 1) << @intCast(ui) });
            try self.emit(.set_union);
            self.patch_jump(skip);
        }
    }

    fn compile_set_map_non_bitems(
        self: *ExtCompiler,
        t: Term,
        b0: ast.Bound,
        elem_node: ast.NodeId,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(elem_node < self.ctx.store.nodes.items.len);
        if (try self.resolve_const_set_elems(t.with(b0.set_node), 64)) |elems| {
            if (hint != null and hint.? == .narrow_set and hint.?.narrow_set.len > 0) {
                const target = hint.?.narrow_set;
                try self.emit(.{ .push = 0 });
                for (elems) |el| {
                    const bt = try self.ctx.bind_bound(t, b0, el);
                    const want: ValKind = .{ .enum_vals = target };
                    const got = try self.compile_expr(bt.with(elem_node), want);
                    try self.emit_coerce_kind(got, want);
                    try self.emit(.{ .set_add_int = .{
                        .lo = 0,
                        .hi = @intCast(target.len - 1),
                    } });
                }
                last_kind.* = hint.?;
                assert(last_kind.* == .narrow_set);
                return;
            }
        }
        if (try self.try_compile_seq_to_set(t, b0, elem_node, last_kind)) return;
        return self.compile_set_map_narrow(t, b0, elem_node, hint, last_kind);
    }

    const SeqSetSrc = struct {
        pl: Place,
        lid: u32,
        cap: u16,
        elem_dom: DomId,
        test_op: ?Term = null,
    };

    fn resolve_seq_set_src(self: *ExtCompiler, raw: Term) Err!?SeqSetSrc {
        assert(raw.node < self.ctx.store.nodes.items.len);
        assert(raw.env < self.ctx.env.cells.items.len);
        const t = try self.ctx.expand(raw);
        if (try self.resolve_place(t)) |pl| {
            const dn = self.pool.nodes.items[pl.dom];
            if (dn.kind != .sequence) return null;
            const lid = self.tables.find_seq(pl.off) orelse return null;
            return .{
                .pl = pl,
                .lid = lid,
                .cap = dn.kind.sequence.capacity,
                .elem_dom = dn.kind.sequence.elem,
            };
        }
        const n = self.ctx.expr(t);
        if (n == .apply and n.apply.module_alias == none and
            std.mem.eql(u8, self.ctx.env.strings.get(n.apply.op_name), "SelectSeq"))
        {
            const xs = self.ctx.args(n.apply.args);
            if (xs.len != 2) return null;
            const pl = (try self.resolve_place(t.with(xs[0]))) orelse return null;
            const dn = self.pool.nodes.items[pl.dom];
            if (dn.kind != .sequence) return null;
            const lid = self.tables.find_seq(pl.off) orelse return null;
            return .{
                .pl = pl,
                .lid = lid,
                .cap = dn.kind.sequence.capacity,
                .elem_dom = dn.kind.sequence.elem,
                .test_op = t.with(xs[1]),
            };
        }
        return null;
    }

    fn resolve_seq_dom_src(self: *ExtCompiler, raw: Term) Err!?SeqSetSrc {
        assert(raw.node < self.ctx.store.nodes.items.len);
        assert(raw.env < self.ctx.env.cells.items.len);
        const st = try self.ctx.expand(raw);
        const sn = self.ctx.expr(st);
        if (sn == .op and sn.op.kind == .domain) {
            const xs = self.ctx.args(sn.op.args);
            if (xs.len == 1) return self.resolve_seq_set_src(st.with(xs[0]));
        }
        if (sn == .op and sn.op.kind == .dot_dot) {
            const xs = self.ctx.args(sn.op.args);
            if (xs.len == 2) {
                const lv = (try self.ctx.eval_const(st.with(xs[0]))) orelse return null;
                if (self.ctx.env.pool.tag(lv) != .int_v or self.ctx.env.pool.int_of(lv) != 1) {
                    return null;
                }
                const ht = try self.ctx.expand(st.with(xs[1]));
                const hn = self.ctx.expr(ht);
                if (hn == .apply and hn.apply.module_alias == none and
                    std.mem.eql(u8, self.ctx.env.strings.get(hn.apply.op_name), "Len"))
                {
                    const la = self.ctx.args(hn.apply.args);
                    if (la.len == 1) return self.resolve_seq_set_src(ht.with(la[0]));
                }
            }
        }
        return null;
    }

    fn unwrap_op_term(ctx: ExtCtx, raw: Term) Err!Term {
        assert(raw.node < ctx.store.nodes.items.len);
        assert(raw.env < ctx.env.cells.items.len);
        var cur = raw;
        for (0..32) |_| {
            const n = ctx.expr(cur);
            if (n != .ident) return cur;
            const nxt = ctx.expand_name(cur, n.ident.name, n.ident.module_alias, .{}) catch |err|
                switch (err) {
                    error.Bail => return cur,
                    error.OutOfMemory => return error.OutOfMemory,
                };
            cur = nxt orelse return cur;
        }
        return cur;
    }

    fn eval_select_seq_mask(
        self: *ExtCompiler,
        test_raw: Term,
        univ: []const Id,
    ) Err!?u64 {
        assert(univ.len > 0 and univ.len <= 64);
        assert(test_raw.node < self.ctx.store.nodes.items.len);
        const tt = try unwrap_op_term(self.ctx, test_raw);
        const tn = self.ctx.expr(tt);
        var param_name: ast.StrId = none;
        var body_node: ast.NodeId = none;
        var base_env: u32 = tt.env;
        if (tn == .lambda) {
            const ps = ast.AstStore.get_slice(ast.Param, &self.ctx.store.params, tn.lambda.params);
            if (ps.len != 1 or ps[0].arity != 0) return null;
            param_name = ps[0].name;
            body_node = tn.lambda.body;
        } else if (tn == .ident) {
            const r = self.ctx.env.resolve_ref(
                tn.ident.name,
                tn.ident.module_alias,
                tt.env,
                &.{},
            ) catch |err| return map_eval_err(err);
            const resolved = try self.resolve_unary_op_ref(r);
            if (resolved == null) return null;
            param_name = resolved.?.param;
            body_node = resolved.?.body;
            base_env = resolved.?.env;
        } else return null;
        var mask: u64 = 0;
        for (univ, 0..) |el, idx| {
            const e2 = try self.ctx.emit_cell(base_env, param_name, .val, el, 0);
            const ok = (try self.eval_static_filter(.{ .node = body_node, .env = e2 })) orelse
                return null;
            if (ok) mask |= @as(u64, 1) << @intCast(idx);
        }
        return mask;
    }

    fn resolve_unary_op_ref(
        self: *ExtCompiler,
        r: anytype,
    ) Err!?struct { param: ast.StrId, body: ast.NodeId, env: u32 } {
        assert(self.ctx.env.frozen);
        assert(self.ctx.store.defs.items.len < max_work);
        var did: ast.DefId = none;
        var base_env: u32 = 0;
        switch (r.kind) {
            .sym => if (r.sym.kind == .def) {
                const td = (try self.ctx.resolve_override(r.sym.id, r.scope)) orelse return null;
                did = td.def;
                base_env = self.ctx.env.scopes.items[td.scope].root;
            } else return null,
            .local => {
                const c = self.ctx.env.cells.items[r.cell];
                if (c.kind == .op_let or c.kind == .op_def) {
                    did = c.a;
                    base_env = c.b;
                } else return null;
            },
            else => return null,
        }
        const d = self.ctx.store.defs.items[did];
        if (d.body == none or d.is_recursive or d.inst_id != none) return null;
        const ps = ast.AstStore.get_slice(ast.Param, &self.ctx.store.params, d.params);
        if (ps.len != 1 or ps[0].arity != 0) return null;
        return .{ .param = ps[0].name, .body = d.body, .env = base_env };
    }

    fn seq_elem_univ(self: *ExtCompiler, dom: DomId) Err!?struct {
        univ: []const Id,
        lo: i32,
        hi: i32,
    } {
        assert(dom < self.pool.nodes.items.len);
        const dn = self.pool.nodes.items[dom];
        assert(dn.bits < 512);
        switch (dn.kind) {
            .enumeration => |xs| {
                if (xs.len == 0 or xs.len > 64) return null;
                return .{ .univ = xs, .lo = 0, .hi = @intCast(xs.len - 1) };
            },
            .boolean => {
                const bs = try self.ctx.gpa.alloc(Id, 2);
                bs[0] = value.false_id;
                bs[1] = value.true_id;
                return .{ .univ = bs, .lo = 0, .hi = 1 };
            },
            .integer => |r| {
                const span = @as(i64, r.hi) - @as(i64, r.lo) + 1;
                if (span <= 0 or span > 64) return null;
                const ivs = try self.ctx.gpa.alloc(Id, @intCast(span));
                for (ivs, 0..) |*dst, k| {
                    const iv: i64 = @as(i64, r.lo) + @as(i64, @intCast(k));
                    dst.* = self.ctx.env.pool.mk_int(iv) catch |err| return map_eval_err(err);
                }
                return .{ .univ = ivs, .lo = r.lo, .hi = r.hi };
            },
            else => return null,
        }
    }

    fn seq_set_srcs_equal(a: SeqSetSrc, b: SeqSetSrc) bool {
        assert(a.cap > 0 and b.cap > 0);
        if (a.pl.off != b.pl.off or a.pl.source != b.pl.source or a.lid != b.lid) return false;
        if (a.test_op == null and b.test_op == null) return true;
        const ta = a.test_op orelse return false;
        const tb = b.test_op orelse return false;
        assert(a.lid == b.lid);
        return ta.node == tb.node and ta.env == tb.env;
    }

    /// Lowers `{ s[i] : i \in DOMAIN s }` and `{ s[i] : i \in 1..Len(s) }` for both sequence
    /// places and `SelectSeq(seq, pred)` onto existing `seq_len` / `seq_index` / `set_add_int`.
    fn try_compile_seq_to_set(
        self: *ExtCompiler,
        t: Term,
        b0: ast.Bound,
        elem_node: ast.NodeId,
        last_kind: *ValKind,
    ) Err!bool {
        assert(elem_node < self.ctx.store.nodes.items.len);
        if (b0.is_tuple or b0.names.len != 1) return false;
        const dom_src = (try self.resolve_seq_dom_src(t.with(b0.set_node))) orelse return false;
        const elem_t = try self.ctx.expand(t.with(elem_node));
        const en = self.ctx.expr(elem_t);
        if (en != .fcn_apply) return false;
        const fargs = self.ctx.args(en.fcn_apply.args);
        if (fargs.len != 1) return false;
        const arg_n = self.ctx.expr(elem_t.with(fargs[0]));
        const bname = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, b0.names)[0];
        if (arg_n != .ident or arg_n.ident.module_alias != none or arg_n.ident.name != bname) {
            return false;
        }
        const elem_src = (try self.resolve_seq_set_src(elem_t.with(en.fcn_apply.fcn))) orelse
            return false;
        if (!seq_set_srcs_equal(dom_src, elem_src)) return false;
        const info = (try self.seq_elem_univ(dom_src.elem_dom)) orelse return false;
        const keep_mask: ?u64 = if (dom_src.test_op) |top|
            (try self.eval_select_seq_mask(top, info.univ)) orelse return false
        else
            null;
        if (keep_mask != null and keep_mask.? == 0) {
            try self.emit(.{ .push = 0 });
            last_kind.* = .{ .narrow_set = info.univ };
            return true;
        }
        if (self.next_local >= 15) return error.Bail;
        const len_slot = self.next_local;
        self.next_local += 1;
        defer self.next_local -= 1;
        try self.emit(.{ .seq_len = .{ .layout = dom_src.lid, .source = dom_src.pl.source } });
        try self.emit(.{ .store_local = len_slot });
        try self.emit(.{ .push = 0 });
        var done_jumps: [64]u32 = undefined;
        if (dom_src.cap > done_jumps.len) return error.Bail;
        for (0..dom_src.cap) |k| {
            const idx_v = ir.int_value(@intCast(k + 1));
            try self.emit(.{ .push = idx_v });
            try self.emit(.{ .load_local = len_slot });
            try self.emit(.{ .int_cmp = .le });
            done_jumps[k] = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .push = idx_v });
            const rd: ir.SequenceRead = .{ .layout = dom_src.lid, .source = dom_src.pl.source };
            try self.emit(.{ .seq_index = rd });
            try self.emit(.{ .set_add_int = .{ .lo = info.lo, .hi = info.hi } });
        }
        for (done_jumps[0..dom_src.cap]) |dj| self.patch_jump(dj);
        if (keep_mask) |km| {
            try self.emit(.{ .push = km });
            try self.emit(.set_inter);
        }
        last_kind.* = .{ .narrow_set = info.univ };
        assert(last_kind.* == .narrow_set);
        return true;
    }

    fn compile_set_map_bitems_dyn(
        self: *ExtCompiler,
        t: Term,
        b0: ast.Bound,
        elem_node: ast.NodeId,
        items: []const BitItem,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        if (hint == null or hint.? != .narrow_set) return error.Bail;
        const target = hint.?.narrow_set;
        assert(target.len <= 64);
        if (target.len == 0) return error.Bail;
        try self.emit(.{ .push = 0 });
        for (items) |it| {
            try self.emit(self.read_bit_item_op(it));
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            const bt = try self.ctx.bind_bound(t, b0, it.val);
            const want: ValKind = .{ .enum_vals = target };
            const got = try self.compile_expr(bt.with(elem_node), want);
            try self.emit_coerce_kind(got, want);
            try self.emit(.{ .set_add_int = .{
                .lo = 0,
                .hi = @intCast(target.len - 1),
            } });
            self.patch_jump(skip);
        }
        last_kind.* = hint.?;
        assert(last_kind.* == .narrow_set);
    }

    fn compile_set_map_narrow(
        self: *ExtCompiler,
        t: Term,
        b0: ast.Bound,
        elem_node: ast.NodeId,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        assert(elem_node < self.ctx.store.nodes.items.len);
        const src_kind = try self.compile_expr(t.with(b0.set_node), null);
        if (src_kind != .narrow_set) return error.Bail;
        const elems = src_kind.narrow_set;
        if (self.next_local >= 15) return error.Bail;
        const slot = self.next_local;
        self.next_local += 1;
        defer self.next_local -= 1;
        try self.emit(.{ .store_local = slot });
        var univ: std.ArrayList(Id) = .empty;
        var src_masks: [64]u64 = @splat(0);
        var all_const = true;
        for (elems, 0..) |el, idx| {
            const bt = try self.ctx.bind_bound(t, b0, el);
            const mv = (try self.ctx.eval_const(bt.with(elem_node))) orelse {
                all_const = false;
                break;
            };
            const ui: usize = if (try self.ctx.find_val(univ.items, mv)) |pos| pos else blk: {
                if (univ.items.len >= 64) return error.Bail;
                const pos = univ.items.len;
                try univ.append(self.ctx.gpa, mv);
                break :blk pos;
            };
            src_masks[ui] |= @as(u64, 1) << @intCast(idx);
        }
        if (!all_const) {
            return self.compile_set_map_narrow_dyn(t, b0, elem_node, slot, elems, hint, last_kind);
        }
        try self.emit(.{ .push = 0 });
        for (0..univ.items.len) |ui| {
            try self.emit(.{ .load_local = slot });
            try self.emit(.{ .push = src_masks[ui] });
            try self.emit(.set_inter);
            try self.emit(.{ .push = 0 });
            try self.emit(.{ .int_cmp = .ne });
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .push = @as(u64, 1) << @intCast(ui) });
            try self.emit(.set_union);
            self.patch_jump(skip);
        }
        last_kind.* = .{ .narrow_set = univ.items };
        assert(univ.items.len <= 64);
    }

    fn compile_set_map_narrow_dyn(
        self: *ExtCompiler,
        t: Term,
        b0: ast.Bound,
        elem_node: ast.NodeId,
        slot: u4,
        elems: []const Id,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        if (hint == null or hint.? != .narrow_set) return error.Bail;
        const target = hint.?.narrow_set;
        assert(target.len <= 64);
        if (target.len == 0) return error.Bail;
        try self.emit(.{ .push = 0 });
        for (elems, 0..) |el, idx| {
            try self.emit(.{ .load_local = slot });
            try self.emit(.{ .push = @as(u64, 1) << @intCast(idx) });
            try self.emit(.set_inter);
            try self.emit(.{ .push = 0 });
            try self.emit(.{ .int_cmp = .ne });
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            const bt = try self.ctx.bind_bound(t, b0, el);
            const want: ValKind = .{ .enum_vals = target };
            const got = try self.compile_expr(bt.with(elem_node), want);
            try self.emit_coerce_kind(got, want);
            try self.emit(.{ .set_add_int = .{
                .lo = 0,
                .hi = @intCast(target.len - 1),
            } });
            self.patch_jump(skip);
        }
        last_kind.* = hint.?;
        assert(last_kind.* == .narrow_set);
    }

    fn compile_let_expr(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        li: @FieldType(ast.Expr, "let_in"),
        hint: ?ValKind,
    ) Err!void {
        assert(li.body < self.ctx.store.nodes.items.len);
        const save_binds = self.binds.items.len;
        const save_loc = self.next_local;
        try work.append(self.ctx.gpa, .{ .let_pop = .{
            .bind_len = save_binds,
            .next_loc = save_loc,
        } });
        const let_env = try self.ctx.let_scope(t.env, li);
        const body_t: Term = .{ .node = li.body, .env = let_env };
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = body_t, .hint = hint } });
        const defs = ast.AstStore.get_slice(ast.DefId, &self.ctx.store.def_ids, li.defs);
        const Pending = struct { name: ast.StrId, slot: u4, term: Term };
        var pending: [16]Pending = undefined;
        var plen: usize = 0;
        for (defs) |did| {
            const d = self.ctx.store.defs.items[did];
            if (d.params.len != 0 or d.is_recursive) continue;
            const dt: Term = .{ .node = d.body, .env = let_env };
            if (try self.resolve_bit_set(dt)) |bitems| {
                try self.binds.append(self.ctx.gpa, .{
                    .name = d.name,
                    .kind = .{ .filtered_set = bitems },
                });
                continue;
            }
            if (try self.let_def_should_inline(dt)) {
                try self.binds.append(self.ctx.gpa, .{
                    .name = d.name,
                    .kind = .{ .term_alias = dt },
                });
                continue;
            }
            if (self.next_local >= 15 or plen >= pending.len) return error.Bail;
            const slot = self.next_local;
            self.next_local += 1;
            pending[plen] = .{ .name = d.name, .slot = slot, .term = dt };
            plen += 1;
        }
        var i = plen;
        while (i > 0) {
            i -= 1;
            const p = pending[i];
            try work.append(self.ctx.gpa, .{ .store_let = .{ .name = p.name, .slot = p.slot } });
            try work.append(self.ctx.gpa, .{ .eval = .{ .term = p.term, .hint = null } });
        }
        assert(self.next_local >= save_loc);
    }

    fn let_def_should_inline(self: *ExtCompiler, dt: Term) Err!bool {
        assert(dt.node < self.ctx.store.nodes.items.len);
        if (try self.ctx.eval_const(dt) != null) return true;
        if (try self.resolve_place(dt)) |pl| {
            const dk = self.pool.nodes.items[pl.dom].kind;
            return dk == .function or dk == .record or dk == .sequence or dk == .subset;
        }
        const exp = try self.ctx.expand(dt);
        const en = self.ctx.expr(exp);
        assert(exp.env < self.ctx.env.cells.items.len);
        return switch (en) {
            .fcn_def, .record, .except, .set_map, .set_filter => true,
            .op => |o| switch (o.kind) {
                .set_enum, .cup, .cap, .set_diff, .domain, .tuple => true,
                else => false,
            },
            else => false,
        };
    }

    fn append_unique_vals(
        self: *ExtCompiler,
        dst: *std.ArrayList(Id),
        src: []const Id,
    ) Err!bool {
        assert(dst.items.len <= max_items);
        assert(src.len <= max_items);
        for (src) |v| {
            const hit = self.ctx.find_val(dst.items, v) catch |err| switch (err) {
                error.Bail => return false,
                error.OutOfMemory => return error.OutOfMemory,
            };
            if (hit == null) {
                if (dst.items.len >= max_items) return false;
                try dst.append(self.ctx.gpa, v);
            }
        }
        return true;
    }

    fn append_kind_vals(self: *ExtCompiler, dst: *std.ArrayList(Id), vk: ValKind) Err!bool {
        assert(dst.items.len <= max_items);
        const p = &self.ctx.env.pool;
        switch (vk) {
            .enum_vals => |xs| return self.append_unique_vals(dst, xs),
            .boolean => {
                const bs = [_]Id{ value.false_id, value.true_id };
                return self.append_unique_vals(dst, &bs);
            },
            .int => |r| {
                const card = val_kind_card(vk) orelse return false;
                assert(card <= max_lut_prod);
                for (0..card) |i| {
                    const iv = p.mk_int(@as(i64, r.lo) + @as(i64, @intCast(i))) catch |err|
                        return map_eval_err(err);
                    const one = [_]Id{iv};
                    if (!try self.append_unique_vals(dst, &one)) return false;
                }
                return true;
            },
            .narrow_set => return false,
        }
    }

    fn merge_hint_kinds(self: *ExtCompiler, a: ValKind, b: ValKind) Err!?ValKind {
        assert(@sizeOf(ValKind) <= 32);
        assert(self.pool.nodes.items.len > 0);
        if (a == .boolean and b == .boolean) return .boolean;
        if (a == .int and b == .int) return .{ .int = union_int_range(a.int, b.int) };
        if (a == .narrow_set and b == .narrow_set) {
            const eq = self.enum_vals_equal(a.narrow_set, b.narrow_set) catch |err| switch (err) {
                error.Bail => return null,
                error.OutOfMemory => return error.OutOfMemory,
            };
            return if (eq) a else null;
        }
        if (a == .enum_vals or b == .enum_vals) {
            var merged: std.ArrayList(Id) = .empty;
            if (!try self.append_kind_vals(&merged, a)) return null;
            if (!try self.append_kind_vals(&merged, b)) return null;
            return .{ .enum_vals = merged.items };
        }
        return null;
    }

    fn accum_hint_kind(
        self: *ExtCompiler,
        dyn_kind: *?ValKind,
        conflict: *bool,
        pk: ValKind,
    ) Err!void {
        assert(@sizeOf(ValKind) <= 32);
        assert(!conflict.* or dyn_kind.* != null);
        if (conflict.*) return;
        if (dyn_kind.*) |prev| {
            if (try self.merge_hint_kinds(prev, pk)) |m| {
                dyn_kind.* = m;
            } else {
                conflict.* = true;
            }
        } else {
            dyn_kind.* = pk;
        }
    }

    fn finalize_inferred_hint(
        self: *ExtCompiler,
        dyn_kind: ?ValKind,
        consts: []const Id,
    ) Err!?ValKind {
        assert(consts.len <= max_items);
        const p = &self.ctx.env.pool;
        if (dyn_kind) |dk| {
            if (consts.len == 0) return dk;
            if (dk == .int) {
                var all_int = true;
                var lo = dk.int.lo;
                var hi = dk.int.hi;
                for (consts) |cv| {
                    if (p.tag(cv) != .int_v) {
                        all_int = false;
                        break;
                    }
                    const iv = std.math.cast(i32, p.int_of(cv)) orelse return dk;
                    lo = @min(lo, iv);
                    hi = @max(hi, iv);
                }
                if (all_int) return .{ .int = .{ .lo = lo, .hi = hi } };
            }
            if (dk == .boolean) {
                var all_bool = true;
                for (consts) |cv| if (p.tag(cv) != .bool_v) {
                    all_bool = false;
                    break;
                };
                if (all_bool) return .boolean;
            }
            if (dk == .enum_vals or dk == .int or dk == .boolean) {
                var merged: std.ArrayList(Id) = .empty;
                if (try self.append_kind_vals(&merged, dk) and
                    try self.append_unique_vals(&merged, consts))
                {
                    return .{ .enum_vals = merged.items };
                }
                return null;
            }
            return dk;
        }
        if (consts.len == 0) return null;
        const dup = try self.ctx.gpa.dupe(Id, consts);
        assert(dup.len == consts.len);
        return infer_slice_val_kind(self.ctx.gpa, p, dup) catch |err| switch (err) {
            error.Bail => null,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    fn infer_if_hint(self: *ExtCompiler, yes_t: Term, no_t: Term) Err!?ValKind {
        assert(yes_t.node < self.ctx.store.nodes.items.len);
        assert(no_t.node < self.ctx.store.nodes.items.len);
        var stack: [32]Term = undefined;
        stack[0] = no_t;
        stack[1] = yes_t;
        var sp: usize = 2;
        var consts: [32]Id = undefined;
        var n_consts: usize = 0;
        var dyn_kind: ?ValKind = null;
        var dyn_conflict = false;
        var steps: u32 = 0;
        while (sp > 0 and steps < 64) {
            steps += 1;
            sp -= 1;
            const cur = try self.ctx.expand(stack[sp]);
            if (try self.ctx.eval_const(cur)) |cv| {
                if (n_consts < consts.len) {
                    consts[n_consts] = cv;
                    n_consts += 1;
                }
                continue;
            }
            const cn = self.ctx.expr(cur);
            if (cn == .if_expr and sp + 2 <= stack.len) {
                stack[sp] = cur.with(cn.if_expr.else_br);
                stack[sp + 1] = cur.with(cn.if_expr.then_br);
                sp += 2;
                continue;
            }
            if (cn == .case_expr) {
                if (cn.case_expr.other != none and sp < stack.len) {
                    stack[sp] = cur.with(cn.case_expr.other);
                    sp += 1;
                }
                for (ast.AstStore.get_slice(
                    ast.CaseArm,
                    &self.ctx.store.case_arms,
                    cn.case_expr.arms,
                )) |arm| {
                    if (sp < stack.len) {
                        stack[sp] = cur.with(arm.body);
                        sp += 1;
                    }
                }
                continue;
            }
            if (self.peek_expr_kind(cur) catch null) |pk| {
                try self.accum_hint_kind(&dyn_kind, &dyn_conflict, pk);
            }
        }
        if (dyn_conflict) return null;
        return self.finalize_inferred_hint(dyn_kind, consts[0..n_consts]);
    }

    fn peek_expr_kind(self: *ExtCompiler, root: Term) Err!?ValKind {
        assert(root.node < self.ctx.store.nodes.items.len);
        const t = try self.ctx.expand(root);
        if (try self.resolve_place(t)) |pl| return try self.val_kind_of_dom(pl.dom);
        const n = self.ctx.expr(t);
        if (n == .ident and n.ident.module_alias == none) {
            if (self.lookup_sym(n.ident.name)) |sb| {
                if (sb.kind == .local_val) return sb.kind.local_val.vk;
            }
        }
        if (n == .field_access) {
            const rec_t = try self.ctx.expand(t.with(n.field_access.rec));
            const rn = self.ctx.expr(rec_t);
            if (rn == .choose) {
                const sn = rec_t.with(rn.choose.bound.set_node);
                const items = (try self.resolve_bit_set(sn)) orelse return null;
                if (items.len == 0) return null;
                const sample = try self.ctx.gpa.alloc(Id, items.len);
                for (items, sample) |it, *dst| {
                    dst.* = try extract_record_field(
                        &self.ctx.env.pool,
                        it.val,
                        n.field_access.field,
                    );
                }
                return try infer_slice_val_kind(self.ctx.gpa, &self.ctx.env.pool, sample);
            }
        }
        assert(t.env < self.ctx.env.cells.items.len);
        return null;
    }

    fn make_dyn_rec_state(
        self: *ExtCompiler,
        t: Term,
        fields_r: ast.RangeSlice,
        target_elems: []const Id,
        target_base_off: u16,
        is_wide_bitset: bool,
        patch_bit_after: bool,
    ) Err!*DynRecState {
        const fns = ast.AstStore.get_slice(ast.FieldNode, &self.ctx.store.field_nodes, fields_r);
        assert(fns.len > 0);
        assert(target_elems.len > 0);
        const dr = try self.ctx.gpa.create(DynRecState);
        dr.* = .{
            .term = t,
            .field_nodes = fns,
            .target_elems = target_elems,
            .target_base_off = target_base_off,
            .is_wide_bitset = is_wide_bitset,
            .patch_bit_after = patch_bit_after,
            .field_names = try self.ctx.gpa.alloc(ast.StrId, fns.len),
            .const_vals = try self.ctx.gpa.alloc(?Id, fns.len),
        };
        return dr;
    }

    fn compile_dyn_record(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        fields_r: ast.RangeSlice,
        hint: ?ValKind,
    ) Err!void {
        if (hint == null or hint.? != .enum_vals) return error.Bail;
        const dr = try self.make_dyn_rec_state(t, fields_r, hint.?.enum_vals, 0, false, false);
        assert(dr.field_nodes.len > 0);
        try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
        assert(work.items.len > 0);
    }

    fn compile_dyn_record_wide(
        self: *ExtCompiler,
        t: Term,
        fields_r: ast.RangeSlice,
        target_elems: []const Id,
        target_base_off: u16,
    ) Err!void {
        const dr = try self.make_dyn_rec_state(
            t,
            fields_r,
            target_elems,
            target_base_off,
            true,
            true,
        );
        assert(dr.patch_bit_after);
        var work: std.ArrayList(ExprTask) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{ .dyn_rec_idx = dr });
        var lk: ValKind = .{ .int = .{ .lo = 0, .hi = 511 } };
        var steps: u32 = 0;
        while (work.pop()) |task| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            try self.run_expr_task(&work, task, &lk);
        }
        assert(steps > 0);
    }

    fn compile_dyn_fcn_apply(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        fa: @FieldType(ast.Expr, "fcn_apply"),
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!void {
        _ = work;
        const fargs = self.ctx.args(fa.args);
        if (fargs.len == 0) return error.Bail;
        const pl = (try self.resolve_place(t.with(fa.fcn))) orelse {
            if (fargs.len != 1) return error.Bail;
            if (try self.try_compile_dyn_fcn_def(t, fa.fcn, fargs[0], hint, last_kind)) return;
            return self.compile_enum_index_lut(t, fa.fcn, fargs[0], last_kind);
        };
        const dnode = self.pool.nodes.items[pl.dom];
        if (fargs.len > 1) {
            if (dnode.kind != .function) return error.Bail;
            return self.compile_dyn_tuple_fcn(t, pl, dnode.kind.function, fargs, last_kind);
        }
        if (dnode.kind == .sequence) {
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            try self.compile_int_expr(t.with(fargs[0]));
            try self.emit(.{ .seq_index = .{ .layout = lid, .source = pl.source } });
            last_kind.* = try self.val_kind_of_dom(dnode.kind.sequence.elem);
            assert(lid < self.tables.sequences.items.len);
            return;
        }
        if (dnode.kind != .function) return error.Bail;
        const entry = self.tables.find_fcn_entry(pl.off) orelse return error.Bail;
        const fdom = dnode.kind.function;
        const got_k = try self.compile_expr(t.with(fargs[0]), entry.key_kind);
        try self.emit_coerce_kind(got_k, entry.key_kind);
        try self.emit(.{ .fcn_index = .{ .layout = entry.layout_id, .source = pl.source } });
        last_kind.* = try self.val_kind_of_dom(fdom.elem);
        assert(entry.layout_id < self.tables.functions.items.len);
    }

    /// Lowers `([x \in CONST_SET |-> body])[arg]` by dispatching over the finite constant domain.
    fn try_compile_dyn_fcn_def(
        self: *ExtCompiler,
        t: Term,
        fcn_node: ast.NodeId,
        arg_node: ast.NodeId,
        hint: ?ValKind,
        last_kind: *ValKind,
    ) Err!bool {
        assert(fcn_node < self.ctx.store.nodes.items.len);
        assert(arg_node < self.ctx.store.nodes.items.len);
        const ft = try self.ctx.expand(t.with(fcn_node));
        const fn_e = self.ctx.expr(ft);
        if (fn_e != .fcn_def) return false;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, fn_e.fcn_def.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return false;
        const dom_v = (try self.ctx.eval_const(ft.with(bs[0].set_node))) orelse return false;
        const keys = self.ctx.enumerate_set(dom_v, 16) catch return false;
        if (keys.len == 0) return false;
        if (try self.ctx.eval_const(t.with(arg_node))) |cv| {
            if ((try self.ctx.find_val(keys, cv)) == null) {
                try self.emit(.bail);
                last_kind.* = hint orelse .boolean;
                return true;
            }
            const bt = try self.ctx.bind_bound(ft, bs[0], cv);
            const bk = try self.compile_expr(bt.with(fn_e.fcn_def.body), hint);
            if (hint) |hk| {
                try self.emit_coerce_kind(bk, hk);
                last_kind.* = hk;
            } else {
                last_kind.* = bk;
            }
            return true;
        }
        if (self.next_local >= 15) return false;
        const slot = self.next_local;
        self.next_local += 1;
        defer self.next_local -= 1;
        const arg_k = try self.compile_expr(t.with(arg_node), null);
        try self.emit(.{ .store_local = slot });
        var done_jmps: [16]u32 = undefined;
        var n_done: usize = 0;
        var res_k: ?ValKind = hint;
        for (keys) |kv| {
            const enc = self.encode_const_for_kind(kv, arg_k) catch continue;
            try self.emit(.{ .load_local = slot });
            try self.emit(.{ .push = enc });
            try self.emit(.eq);
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            const bt = try self.ctx.bind_bound(ft, bs[0], kv);
            const bk = try self.compile_expr(bt.with(fn_e.fcn_def.body), res_k);
            if (res_k) |rk| {
                try self.emit_coerce_kind(bk, rk);
            } else {
                res_k = bk;
            }
            done_jmps[n_done] = try self.emit_jump(.{ .jump = 0 });
            n_done += 1;
            self.patch_jump(skip);
        }
        try self.emit(.bail);
        for (done_jmps[0..n_done]) |dj| self.patch_jump(dj);
        last_kind.* = res_k orelse return error.Bail;
        return true;
    }

    fn match_tuple_key_const(
        p: *value.ValuePool,
        kv: Id,
        const_vals: []const ?Id,
    ) Err!bool {
        assert(const_vals.len >= 2 and const_vals.len <= 8);
        assert(kv != none);
        if (p.tag(kv) != .tuple or p.get(kv).n != const_vals.len) return false;
        for (const_vals, 0..) |cv_opt, j| {
            const cv = cv_opt orelse continue;
            const eq = p.value_eq(p.kid(kv, @intCast(j)), cv) catch |err|
                return map_eval_err(err);
            if (!eq) return false;
        }
        return true;
    }

    /// Lowers `f[a_0, ..., a_{k-1}]` on a function place whose keys are `k`-tuples with 1 or more
    /// dynamic arguments (e.g. `NetworkPath[Leader, dst]` or `NetworkPath[Leader, lease.node]`).
    fn compile_dyn_tuple_fcn(
        self: *ExtCompiler,
        t: Term,
        pl: Place,
        fdom: @FieldType(DomKind, "function"),
        fargs: []const ast.NodeId,
        last_kind: *ValKind,
    ) Err!void {
        assert(fargs.len >= 2 and fargs.len <= 8);
        assert(pl.dom < self.pool.nodes.items.len);
        var const_vals: [8]?Id = @splat(null);
        var dyn_pos: [4]usize = undefined;
        var dyn_slots: [4]u4 = undefined;
        var dyn_kinds: [4]ValKind = undefined;
        var n_dyn: usize = 0;
        const save_loc = self.next_local;
        defer self.next_local = save_loc;
        for (fargs, 0..) |an, idx| {
            if (try self.ctx.eval_const(t.with(an))) |cv| {
                const_vals[idx] = cv;
            } else {
                if (n_dyn >= dyn_pos.len or self.next_local >= 15) return error.Bail;
                dyn_pos[n_dyn] = idx;
                dyn_slots[n_dyn] = self.next_local;
                self.next_local += 1;
                dyn_kinds[n_dyn] = try self.compile_expr(t.with(an), null);
                try self.emit(.{ .store_local = dyn_slots[n_dyn] });
                n_dyn += 1;
            }
        }
        if (n_dyn == 0) return error.Bail;
        const elem_field0 = self.pool.scalar_field(fdom.elem, pl.off, null) orelse
            return error.Bail;
        var done_jmps: [64]u32 = undefined;
        var n_done: usize = 0;
        const p = &self.ctx.env.pool;
        for (fdom.keys, 0..) |kv, ki| {
            if (!try match_tuple_key_const(p, kv, const_vals[0..fargs.len])) continue;
            var encs: [4]u64 = undefined;
            var ok = true;
            for (0..n_dyn) |di| {
                const dk = p.kid(kv, @intCast(dyn_pos[di]));
                encs[di] = self.encode_const_for_kind(dk, dyn_kinds[di]) catch {
                    ok = false;
                    break;
                };
            }
            if (!ok) continue;
            if (n_done >= done_jmps.len) return error.Bail;
            var skips: [4]u32 = undefined;
            for (0..n_dyn) |di| {
                try self.emit(.{ .load_local = dyn_slots[di] });
                try self.emit(.{ .push = encs[di] });
                try self.emit(.eq);
                skips[di] = try self.emit_jump(.{ .jump_if_false = 0 });
            }
            var ef = elem_field0;
            ef.offset = pl.off + @as(u16, @intCast(ki)) * fdom.elem_bits;
            try self.emit(.{ .read_field = .{ .field = ef, .source = pl.source } });
            done_jmps[n_done] = try self.emit_jump(.{ .jump = 0 });
            n_done += 1;
            for (skips[0..n_dyn]) |sk| self.patch_jump(sk);
        }
        try self.emit(.bail);
        for (done_jmps[0..n_done]) |dj| self.patch_jump(dj);
        last_kind.* = try self.val_kind_of_dom(fdom.elem);
    }

    fn extract_const_index(p: *value.ValuePool, container: Id, key: Id) Err!Id {
        assert(container != none and key != none);
        const e = p.get(container);
        switch (e.tag) {
            .tuple => {
                if (p.tag(key) != .int_v) return error.Bail;
                const iv = p.int_of(key);
                if (iv < 1 or iv > e.n) return error.Bail;
                return p.kid(container, @intCast(iv - 1));
            },
            .record => {
                if (p.tag(key) != .str_v) return error.Bail;
                const s = p.get(key).a;
                for (0..e.n) |k| {
                    if (p.kid(container, @intCast(k)) == s) {
                        return p.kid(container, @intCast(e.n + k));
                    }
                }
                return error.Bail;
            },
            .fcn => {
                for (0..e.n) |k| {
                    const eq = p.value_eq(p.kid(container, @intCast(k)), key) catch |err|
                        return map_eval_err(err);
                    if (eq) return p.kid(container, @intCast(e.n + k));
                }
                return error.Bail;
            },
            else => return error.Bail,
        }
    }

    /// Lowers `expr[const_key]` when `expr` evaluates to a finite enum of tuples/records/functions
    /// (e.g. `Head(waiting)[1]` or `Head(waiting)[2]`) onto a single `lut_lookup` op.
    fn compile_enum_index_lut(
        self: *ExtCompiler,
        t: Term,
        fcn_node: ast.NodeId,
        arg_node: ast.NodeId,
        last_kind: *ValKind,
    ) Err!void {
        assert(fcn_node < self.ctx.store.nodes.items.len);
        assert(arg_node < self.ctx.store.nodes.items.len);
        const key_v = (try self.ctx.eval_const(t.with(arg_node))) orelse return error.Bail;
        const got = try self.compile_expr(t.with(fcn_node), null);
        if (got != .enum_vals or got.enum_vals.len == 0) return error.Bail;
        const elems = got.enum_vals;
        const outs = try self.ctx.gpa.alloc(Id, elems.len);
        for (elems, outs) |el, *dst| {
            dst.* = try extract_const_index(&self.ctx.env.pool, el, key_v);
        }
        const out_kind = try infer_slice_val_kind(self.ctx.gpa, &self.ctx.env.pool, outs);
        const start: u32 = @intCast(self.tables.values.items.len);
        for (outs) |ov| {
            const enc = try self.encode_const_for_kind(ov, out_kind);
            try self.tables.values.append(self.ctx.gpa, enc);
        }
        try self.emit(.{ .lut_lookup = .{ .start = start, .len = @intCast(elems.len) } });
        last_kind.* = out_kind;
    }

    // ---------------------------------------------------------------------
    // Action Branch Splitting & Compilation
    // ---------------------------------------------------------------------

    const ActionTerm = struct {
        term: Term,
        negated: bool = false,
        no_weight: bool = false,
        is_bail: bool = false,
    };

    const ActionBranch = struct {
        terms: []const ActionTerm,
        guard_bits: []const u16 = &.{},
        guard_any_bits: []const []const u16 = &.{},
        sym_binds: []const SymBinding = &.{},
        action_id: u32,

        fn with_terms(self: ActionBranch, nt: []const ActionTerm) ActionBranch {
            assert(nt.len > 0);
            var out = self;
            out.terms = nt;
            assert(out.action_id == self.action_id);
            return out;
        }
    };

    fn compile_all_actions(self: *ExtCompiler) Err!void {
        assert(self.ctx.env.actions.items.len > 0);
        for (self.ctx.env.actions.items, 0..) |act, aid| {
            try self.compile_action_root(.{ .node = act.node, .env = act.env }, @intCast(aid));
        }
        if (self.actions.items.len == 0) {
            self.begin_tape();
            try self.emit(.{ .push = 0 });
            try self.emit(.guard_bail_if_false);
            try self.emit(.emit_state);
            try self.actions.append(self.ctx.gpa, .{
                .ops = self.end_tape(),
                .action_id = 0,
                .inv_mask = 0,
            });
        }
        assert(self.actions.items.len > 0);
    }

    fn compile_action_root(self: *ExtCompiler, root: Term, action_id: u32) Err!void {
        assert(root.node < self.ctx.store.nodes.items.len);
        var work: std.ArrayList(ActionBranch) = .empty;
        defer work.deinit(self.ctx.gpa);
        const init_t = try self.ctx.gpa.alloc(ActionTerm, 1);
        init_t[0] = .{ .term = root };
        try work.append(self.ctx.gpa, .{ .terms = init_t, .action_id = action_id });
        var emitted: u32 = 0;
        var steps: u32 = 0;
        while (work.pop()) |br| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            if (try self.split_branch(br, &work)) continue;
            emitted += 1;
            if (emitted > max_branches or self.actions.items.len >= max_total_branches) {
                self.decline_reason = "JIT lowering budget exceeded (action branch count)";
                return error.Bail;
            }
            if (self.ops.items.len >= max_total_ops) {
                self.decline_reason = "JIT lowering budget exceeded (IR op count)";
                return error.Bail;
            }
            try self.compile_flat_branch(br);
            if (self.ops.items.len > max_total_ops) {
                self.decline_reason = "JIT lowering budget exceeded (IR op count)";
                return error.Bail;
            }
        }
        assert(steps > 0);
    }

    fn flatten_action_terms(
        self: *ExtCompiler,
        src: []const ActionTerm,
        out: *std.ArrayList(ActionTerm),
    ) Err!void {
        assert(src.len > 0);
        var tmp: std.ArrayList(Term) = .empty;
        defer tmp.deinit(self.ctx.gpa);
        for (src) |at| {
            if (at.negated or at.no_weight or at.is_bail) {
                try out.append(self.ctx.gpa, at);
            } else {
                tmp.clearRetainingCapacity();
                try self.ctx.flatten_conj(at.term, &tmp);
                for (tmp.items) |t| try out.append(self.ctx.gpa, .{ .term = t });
            }
        }
        assert(out.items.len > 0);
    }

    fn remove_at(gpa: Allocator, src: []const ActionTerm, idx: usize) Err![]const ActionTerm {
        assert(idx < src.len);
        assert(src.len > 1);
        const out = try gpa.alloc(ActionTerm, src.len - 1);
        @memcpy(out[0..idx], src[0..idx]);
        @memcpy(out[idx..], src[idx + 1 ..]);
        return out;
    }

    fn replace_at(
        gpa: Allocator,
        src: []const ActionTerm,
        idx: usize,
        repl: ActionTerm,
    ) Allocator.Error![]const ActionTerm {
        assert(idx < src.len);
        const out = try gpa.dupe(ActionTerm, src);
        out[idx] = repl;
        assert(out.len == src.len);
        return out;
    }

    fn splice2_at(
        gpa: Allocator,
        src: []const ActionTerm,
        idx: usize,
        a: ActionTerm,
        b: ActionTerm,
    ) Allocator.Error![]const ActionTerm {
        assert(idx < src.len);
        const out = try gpa.alloc(ActionTerm, src.len + 1);
        @memcpy(out[0..idx], src[0..idx]);
        out[idx] = a;
        out[idx + 1] = b;
        @memcpy(out[idx + 2 ..], src[idx + 1 ..]);
        assert(out.len == src.len + 1);
        return out;
    }

    fn branch_is_unsat(self: *ExtCompiler, flat: []const ActionTerm) Err!bool {
        assert(flat.len > 0);
        const BoundEntry = struct { off: u16, lo: i64, hi: i64 };
        var entries: [16]BoundEntry = undefined;
        var count: usize = 0;
        for (flat) |at| {
            if (at.is_bail) break;
            if (try self.has_bare_case(at.term)) break;
            const c = (try self.extract_int_bound(at)) orelse continue;
            var slot: ?usize = null;
            for (entries[0..count], 0..) |e, i| {
                if (e.off == c.off) {
                    slot = i;
                    break;
                }
            }
            const idx = slot orelse blk: {
                if (count >= entries.len) continue;
                entries[count] = .{ .off = c.off, .lo = c.dom_lo, .hi = c.dom_hi };
                count += 1;
                break :blk count - 1;
            };
            apply_int_bound(&entries[idx].lo, &entries[idx].hi, c.kind, c.val);
            if (entries[idx].lo > entries[idx].hi) return true;
        }
        assert(count <= entries.len);
        return false;
    }

    const IntBoundKind = enum { eq, ne, lt, le, gt, ge };
    const IntBound = struct { off: u16, dom_lo: i64, dom_hi: i64, kind: IntBoundKind, val: i64 };

    fn extract_int_bound(self: *ExtCompiler, at: ActionTerm) Err!?IntBound {
        assert(at.term.node < self.ctx.store.nodes.items.len);
        const n = self.ctx.expr(at.term);
        if (n != .op) return null;
        const xs = self.ctx.args(n.op.args);
        if (xs.len != 2) return null;
        const raw_k: IntBoundKind = switch (n.op.kind) {
            .eq => .eq,
            .ne => .ne,
            .lt => .lt,
            .le => .le,
            .gt => .gt,
            .ge => .ge,
            else => return null,
        };
        const lt = at.term.with(xs[0]);
        const rt = at.term.with(xs[1]);
        var pl_opt: ?Place = null;
        var cv_opt: ?Id = null;
        var swapped = false;
        if (try self.ctx.eval_const(rt)) |rv| {
            pl_opt = try self.resolve_place(lt);
            cv_opt = rv;
        } else if (try self.ctx.eval_const(lt)) |lv| {
            pl_opt = try self.resolve_place(rt);
            cv_opt = lv;
            swapped = true;
        }
        const pl = pl_opt orelse return null;
        const cv = cv_opt orelse return null;
        if (pl.source != .current) return null;
        const dnode = self.pool.nodes.items[pl.dom];
        if (dnode.kind != .integer) return null;
        if (self.ctx.env.pool.tag(cv) != .int_v) return null;
        var k: IntBoundKind = if (swapped) switch (raw_k) {
            .eq => .eq,
            .ne => .ne,
            .lt => .gt,
            .le => .ge,
            .gt => .lt,
            .ge => .le,
        } else raw_k;
        if (at.negated) {
            k = switch (k) {
                .eq => .ne,
                .ne => .eq,
                .lt => .ge,
                .le => .gt,
                .gt => .le,
                .ge => .lt,
            };
        }
        assert(dnode.kind.integer.lo <= dnode.kind.integer.hi);
        return .{
            .off = pl.off,
            .dom_lo = dnode.kind.integer.lo,
            .dom_hi = dnode.kind.integer.hi,
            .kind = k,
            .val = self.ctx.env.pool.int_of(cv),
        };
    }

    fn apply_int_bound(lo: *i64, hi: *i64, kind: IntBoundKind, v: i64) void {
        assert(@intFromPtr(lo) != @intFromPtr(hi));
        switch (kind) {
            .eq => {
                lo.* = @max(lo.*, v);
                hi.* = @min(hi.*, v);
            },
            .ne => {
                if (v == lo.*) lo.* += 1;
                if (v == hi.*) hi.* -= 1;
            },
            .lt => hi.* = @min(hi.*, v - 1),
            .le => hi.* = @min(hi.*, v),
            .gt => lo.* = @max(lo.*, v + 1),
            .ge => lo.* = @max(lo.*, v),
        }
        assert(@backingInt(kind) <= 5);
    }

    fn split_branch(
        self: *ExtCompiler,
        br: ActionBranch,
        work: *std.ArrayList(ActionBranch),
    ) Err!bool {
        assert(br.terms.len > 0);
        var flat: std.ArrayList(ActionTerm) = .empty;
        try self.flatten_action_terms(br.terms, &flat);
        if (try self.branch_is_unsat(flat.items)) return true;
        for (flat.items, 0..) |at, idx| {
            if (at.is_bail) break;
            if (at.negated or at.no_weight) continue;
            const tm = at.term;
            const n = self.ctx.expr(tm);
            if (n == .op and (n.op.kind == .or_op or n.op.kind == .disj_list)) {
                try self.split_disj_branch(br, flat.items, idx, tm, n.op.args, work);
                return true;
            }
            if (n == .op and n.op.kind == .imp) {
                if (try self.try_split_imp_branch(br, flat.items, idx, tm, n.op.args, work)) {
                    return true;
                }
            }
            if (n == .if_expr) {
                try self.split_if_branch(br, flat.items, idx, tm, n.if_expr, work);
                return true;
            }
            if (n == .case_expr) {
                try self.split_case_branch(br, flat.items, idx, tm, n.case_expr, work);
                return true;
            }
            if (n == .let_in) {
                try self.split_let_branch(br, flat.items, idx, tm, n.let_in, work);
                return true;
            }
            if (n == .quant and !n.quant.is_forall) {
                if (try self.try_split_exists(br, flat.items, idx, tm, n.quant, work)) return true;
            }
        }
        assert(flat.items.len > 0);
        return false;
    }

    fn split_disj_branch(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        args_r: ast.RangeSlice,
        work: *std.ArrayList(ActionBranch),
    ) Err!void {
        const alts = self.ctx.args(args_r);
        assert(idx < flat.len and alts.len > 0);
        var i = alts.len;
        while (i > 0) {
            i -= 1;
            const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = tm.with(alts[i]) });
            try work.append(self.ctx.gpa, br.with_terms(nt));
        }
        assert(work.items.len >= alts.len);
    }

    fn try_split_imp_branch(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        args_r: ast.RangeSlice,
        work: *std.ArrayList(ActionBranch),
    ) Err!bool {
        const ixs = self.ctx.args(args_r);
        assert(idx < flat.len);
        if (ixs.len != 2) return false;
        const av = (try self.eval_static_filter(tm.with(ixs[0]))) orelse return false;
        if (!av and flat.len <= 1) return false;
        const rep: ActionTerm = .{ .term = tm.with(ixs[1]) };
        const nt = if (av)
            try replace_at(self.ctx.gpa, flat, idx, rep)
        else
            try remove_at(self.ctx.gpa, flat, idx);
        try work.append(self.ctx.gpa, br.with_terms(nt));
        assert(work.items.len > 0);
        return true;
    }

    fn split_if_branch(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        ie: @FieldType(ast.Expr, "if_expr"),
        work: *std.ArrayList(ActionBranch),
    ) Err!void {
        assert(idx < flat.len);
        const cond_t = tm.with(ie.cond);
        if (try self.eval_static_filter(cond_t)) |cv| {
            const chosen = if (cv) ie.then_br else ie.else_br;
            const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = tm.with(chosen) });
            try work.append(self.ctx.gpa, br.with_terms(nt));
            return;
        }
        const else_nt = try splice2_at(
            self.ctx.gpa,
            flat,
            idx,
            .{ .term = cond_t, .negated = true, .no_weight = true },
            .{ .term = tm.with(ie.else_br) },
        );
        const then_nt = try splice2_at(
            self.ctx.gpa,
            flat,
            idx,
            .{ .term = cond_t, .negated = false, .no_weight = true },
            .{ .term = tm.with(ie.then_br) },
        );
        try work.append(self.ctx.gpa, br.with_terms(else_nt));
        try work.append(self.ctx.gpa, br.with_terms(then_nt));
        assert(work.items.len >= 2);
    }

    fn splice_many_at(
        gpa: Allocator,
        src: []const ActionTerm,
        idx: usize,
        extra: []const ActionTerm,
    ) Allocator.Error![]const ActionTerm {
        assert(idx < src.len);
        assert(extra.len > 0);
        const out = try gpa.alloc(ActionTerm, src.len - 1 + extra.len);
        @memcpy(out[0..idx], src[0..idx]);
        @memcpy(out[idx .. idx + extra.len], extra);
        @memcpy(out[idx + extra.len ..], src[idx + 1 ..]);
        return out;
    }

    fn truncate_with_tail(
        gpa: Allocator,
        prefix: []const ActionTerm,
        tail: []const ActionTerm,
    ) Allocator.Error![]const ActionTerm {
        assert(tail.len > 0);
        const out = try gpa.alloc(ActionTerm, prefix.len + tail.len);
        @memcpy(out[0..prefix.len], prefix);
        @memcpy(out[prefix.len..], tail);
        assert(out.len == prefix.len + tail.len);
        return out;
    }

    fn split_case_branch(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        ce: @FieldType(ast.Expr, "case_expr"),
        work: *std.ArrayList(ActionBranch),
    ) Err!void {
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.ctx.store.case_arms, ce.arms);
        assert(idx < flat.len and arms.len > 0);
        if (arms.len > 16) return error.Bail;
        var negs: [16]ActionTerm = undefined;
        var n_negs: usize = 0;
        var built: [18][]const ActionTerm = undefined;
        var n_built: usize = 0;
        var hit_true = false;
        for (arms) |arm| {
            const gt = tm.with(arm.guard);
            if (ce.other == none and try self.has_prime_in_term(gt)) return error.Bail;
            if (try self.eval_static_filter(gt)) |cv| {
                if (!cv) continue;
                var seg: [18]ActionTerm = undefined;
                @memcpy(seg[0..n_negs], negs[0..n_negs]);
                seg[n_negs] = .{ .term = tm.with(arm.body) };
                built[n_built] = try splice_many_at(self.ctx.gpa, flat, idx, seg[0 .. n_negs + 1]);
                n_built += 1;
                hit_true = true;
                break;
            }
            var seg: [18]ActionTerm = undefined;
            @memcpy(seg[0..n_negs], negs[0..n_negs]);
            seg[n_negs] = .{ .term = gt, .negated = false, .no_weight = true };
            seg[n_negs + 1] = .{ .term = tm.with(arm.body) };
            built[n_built] = try splice_many_at(self.ctx.gpa, flat, idx, seg[0 .. n_negs + 2]);
            n_built += 1;
            negs[n_negs] = .{ .term = gt, .negated = true, .no_weight = true };
            n_negs += 1;
        }
        if (!hit_true) {
            var seg: [18]ActionTerm = undefined;
            @memcpy(seg[0..n_negs], negs[0..n_negs]);
            if (ce.other != none) {
                seg[n_negs] = .{ .term = tm.with(ce.other) };
                built[n_built] = try splice_many_at(self.ctx.gpa, flat, idx, seg[0 .. n_negs + 1]);
            } else {
                seg[n_negs] = .{ .term = tm, .is_bail = true };
                built[n_built] = try truncate_with_tail(
                    self.ctx.gpa,
                    flat[0..idx],
                    seg[0 .. n_negs + 1],
                );
            }
            n_built += 1;
        }
        var k = n_built;
        while (k > 0) {
            k -= 1;
            try work.append(self.ctx.gpa, br.with_terms(built[k]));
        }
        assert(n_built > 0);
    }

    fn split_let_branch(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        li: @FieldType(ast.Expr, "let_in"),
        work: *std.ArrayList(ActionBranch),
    ) Err!void {
        assert(idx < flat.len);
        const let_env = try self.ctx.let_scope(tm.env, li);
        const nt = try replace_at(
            self.ctx.gpa,
            flat,
            idx,
            .{ .term = .{ .node = li.body, .env = let_env } },
        );
        try work.append(self.ctx.gpa, br.with_terms(nt));
        assert(nt.len == flat.len);
    }

    fn try_split_exists(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        q: @FieldType(ast.Expr, "quant"),
        work: *std.ArrayList(ActionBranch),
    ) Err!bool {
        const raw_bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds);
        const bounds = try self.flatten_bounds(raw_bounds, 4);
        assert(bounds.len > 0);
        assert(idx < flat.len);
        if (!try self.has_prime_in_term(tm.with(q.body))) return false;
        const b0 = bounds[0];
        const saved_len = self.binds.items.len;
        defer self.binds.shrinkRetainingCapacity(saved_len);
        try self.binds.appendSlice(self.ctx.gpa, br.sym_binds);

        if (bounds.len == 1) {
            if (try self.resolve_bit_set(tm.with(b0.set_node))) |bitems| {
                try self.split_exists_bitset(br, flat, idx, tm, b0, q.body, bitems, work);
                return true;
            }
        }
        if (try self.resolve_const_set_elems(tm.with(b0.set_node), max_items)) |elems| {
            if (bounds.len == 1) {
                var i = elems.len;
                while (i > 0) {
                    i -= 1;
                    const bt = try self.ctx.bind_bound(tm, b0, elems[i]);
                    const rep: ActionTerm = .{ .term = bt.with(q.body) };
                    const nt = try replace_at(self.ctx.gpa, flat, idx, rep);
                    try work.append(self.ctx.gpa, br.with_terms(nt));
                }
                return true;
            }
            try self.split_multi_exists(br, flat, idx, tm, bounds, q.body, work);
            return true;
        }
        if (bounds.len == 1) {
            if (try self.try_split_exists_extra(br, flat, idx, tm, b0, q.body, work)) return true;
        }
        return false;
    }

    fn try_split_exists_extra(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        b0: ast.Bound,
        body_node: ast.NodeId,
        work: *std.ArrayList(ActionBranch),
    ) Err!bool {
        assert(idx < flat.len);
        const set_t = try self.ctx.expand(tm.with(b0.set_node));
        const sn = self.ctx.expr(set_t);
        // Case 1: `\E x \in {y \in CONST_SET : pred(y)} : body`
        if (sn == .set_filter) {
            const sf = sn.set_filter;
            const csv = (try self.ctx.eval_const(set_t.with(sf.bound.set_node))) orelse
                return false;
            const elems = try self.ctx.enumerate_set(csv, 64);
            var i = elems.len;
            while (i > 0) {
                i -= 1;
                const ft = try self.ctx.bind_bound(set_t, sf.bound, elems[i]);
                if (try self.eval_static_filter(ft.with(sf.pred))) |ok| {
                    if (!ok) continue;
                }
                const bt = try self.ctx.bind_bound(tm, b0, elems[i]);
                const nt = try splice2_at(
                    self.ctx.gpa,
                    flat,
                    idx,
                    .{ .term = ft.with(sf.pred) },
                    .{ .term = bt.with(body_node) },
                );
                try work.append(self.ctx.gpa, br.with_terms(nt));
            }
            return true;
        }
        // Case 2: `\E S \in SUBSET bitems : body` (e.g. Sailfish deliveredVertices!)
        if (sn == .op and sn.op.kind == .powerset) {
            const pxs = self.ctx.args(sn.op.args);
            if (pxs.len != 1) return false;
            const bitems = (try self.resolve_bit_set(set_t.with(pxs[0]))) orelse return false;
            if (bitems.len > 8) return false;
            try self.split_exists_powerset(br, flat, idx, tm, b0, body_node, bitems, work);
            return true;
        }
        // Case 3: `\E x \in S1 \cup S2 ... : body` (union of finite bitsets, e.g. ReadersWriters)
        if (sn == .op and sn.op.kind == .cup) {
            if (try self.split_exists_bitset_union(br, flat, idx, tm, b0, body_node, set_t, work)) {
                return true;
            }
        }
        assert(body_node < self.ctx.store.nodes.items.len);
        return false;
    }

    fn split_exists_bitset_union(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        b0: ast.Bound,
        body_node: ast.NodeId,
        root_set: Term,
        work: *std.ArrayList(ActionBranch),
    ) Err!bool {
        assert(idx < flat.len);
        assert(body_node < self.ctx.store.nodes.items.len);
        var stack: [16]Term = undefined;
        stack[0] = root_set;
        var sp: usize = 1;
        var vals: std.ArrayList(Id) = .empty;
        var bit_lists: std.ArrayList(std.ArrayList(u16)) = .empty;
        while (sp > 0) {
            sp -= 1;
            const cur = try self.ctx.expand(stack[sp]);
            const cn = self.ctx.expr(cur);
            if (cn == .op and cn.op.kind == .cup) {
                const cxs = self.ctx.args(cn.op.args);
                if (cxs.len != 2 or sp + 2 > stack.len) return false;
                stack[sp] = cur.with(cxs[1]);
                stack[sp + 1] = cur.with(cxs[0]);
                sp += 2;
                continue;
            }
            const bitems = (try self.resolve_bit_set(cur)) orelse return false;
            for (bitems) |bi| {
                if (bi.source != .current) return false;
                const pos = if (try self.ctx.find_val(vals.items, bi.val)) |p| p else blk: {
                    if (vals.items.len >= max_items) return false;
                    try vals.append(self.ctx.gpa, bi.val);
                    try bit_lists.append(self.ctx.gpa, .empty);
                    break :blk vals.items.len - 1;
                };
                try bit_lists.items[pos].append(self.ctx.gpa, bi.bit_off);
            }
        }
        var i = vals.items.len;
        while (i > 0) {
            i -= 1;
            const bt = try self.ctx.bind_bound(tm, b0, vals.items[i]);
            const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = bt.with(body_node) });
            var next_br = br.with_terms(nt);
            const bl = bit_lists.items[i].items;
            if (bl.len == 1) {
                next_br.guard_bits = try append_u16(self.ctx.gpa, br.guard_bits, bl[0]);
            } else {
                const gany = try self.ctx.gpa.alloc([]const u16, br.guard_any_bits.len + 1);
                @memcpy(gany[0..br.guard_any_bits.len], br.guard_any_bits);
                gany[br.guard_any_bits.len] = bl;
                next_br.guard_any_bits = gany;
            }
            try work.append(self.ctx.gpa, next_br);
        }
        return true;
    }

    fn split_exists_powerset(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        b0: ast.Bound,
        body_node: ast.NodeId,
        bitems: []const BitItem,
        work: *std.ArrayList(ActionBranch),
    ) Err!void {
        assert(bitems.len <= 8);
        assert(idx < flat.len);
        const total: usize = @as(usize, 1) << @intCast(bitems.len);
        var vals_buf: [8]Id = undefined;
        var body_conjs: std.ArrayList(Term) = .empty;
        defer body_conjs.deinit(self.ctx.gpa);
        var m = total;
        while (m > 0) {
            m -= 1;
            var n_sel: usize = 0;
            for (bitems, 0..) |bi, k| {
                if ((m & (@as(usize, 1) << @intCast(k))) != 0) {
                    vals_buf[n_sel] = bi.val;
                    n_sel += 1;
                }
            }
            const set_val = self.ctx.env.pool.mk_set(vals_buf[0..n_sel]) catch |err|
                return map_eval_err(err);
            const bt = try self.ctx.bind_bound(tm, b0, set_val);
            body_conjs.clearRetainingCapacity();
            try self.ctx.flatten_conj(bt.with(body_node), &body_conjs);
            var keep = true;
            for (body_conjs.items) |c| {
                const ok = (try self.eval_static_filter(c)) orelse break;
                if (!ok) {
                    keep = false;
                    break;
                }
            }
            if (!keep) continue;
            var gb = br.guard_bits;
            for (bitems, 0..) |bi, k| {
                if ((m & (@as(usize, 1) << @intCast(k))) != 0) {
                    gb = try append_u16(self.ctx.gpa, gb, bi.bit_off);
                }
            }
            const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = bt.with(body_node) });
            var next_br = br.with_terms(nt);
            next_br.guard_bits = gb;
            try work.append(self.ctx.gpa, next_br);
        }
    }

    fn split_exists_bitset(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        b0: ast.Bound,
        body_node: ast.NodeId,
        bitems: []const BitItem,
        work: *std.ArrayList(ActionBranch),
    ) Err!void {
        assert(idx < flat.len);
        assert(body_node < self.ctx.store.nodes.items.len);
        var body_conjs: std.ArrayList(Term) = .empty;
        defer body_conjs.deinit(self.ctx.gpa);
        var i = bitems.len;
        while (i > 0) {
            i -= 1;
            const it = bitems[i];
            const bt = try self.ctx.bind_bound(tm, b0, it.val);
            body_conjs.clearRetainingCapacity();
            try self.ctx.flatten_conj(bt.with(body_node), &body_conjs);
            var keep = true;
            for (body_conjs.items) |c| {
                const res = (try self.eval_static_filter(c)) orelse break;
                if (!res) {
                    keep = false;
                    break;
                }
            }
            if (!keep) continue;
            const gb = try append_u16(self.ctx.gpa, br.guard_bits, it.bit_off);
            const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = bt.with(body_node) });
            var next_br = br.with_terms(nt);
            next_br.guard_bits = gb;
            try work.append(self.ctx.gpa, next_br);
        }
    }

    fn split_multi_exists(
        self: *ExtCompiler,
        br: ActionBranch,
        flat: []const ActionTerm,
        idx: usize,
        tm: Term,
        bounds: []const ast.Bound,
        body_node: ast.NodeId,
        work: *std.ArrayList(ActionBranch),
    ) Err!void {
        assert(bounds.len >= 2 and bounds.len <= 4);
        assert(idx < flat.len);
        const Frame = struct { term: Term, b_idx: usize, e_idx: usize, items: []const Id };
        var frames: [4]Frame = undefined;
        const s0 = (try self.ctx.eval_const(tm.with(bounds[0].set_node))) orelse return error.Bail;
        frames[0] = .{
            .term = tm,
            .b_idx = 0,
            .e_idx = 0,
            .items = try self.ctx.enumerate_set(s0, max_items),
        };
        var sp: usize = 1;
        while (sp > 0) {
            const top = &frames[sp - 1];
            if (top.e_idx >= top.items.len) {
                sp -= 1;
                continue;
            }
            const el = top.items[top.e_idx];
            top.e_idx += 1;
            const bt = try self.ctx.bind_bound(top.term, bounds[top.b_idx], el);
            if (top.b_idx + 1 < bounds.len) {
                const sn = (try self.ctx.eval_const(bt.with(bounds[top.b_idx + 1].set_node))) orelse
                    return error.Bail;
                frames[sp] = .{
                    .term = bt,
                    .b_idx = top.b_idx + 1,
                    .e_idx = 0,
                    .items = try self.ctx.enumerate_set(sn, max_items),
                };
                sp += 1;
            } else {
                const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = bt.with(body_node) });
                try work.append(self.ctx.gpa, br.with_terms(nt));
            }
        }
    }

    fn has_prime_in_term(self: *ExtCompiler, root: Term) Err!bool {
        assert(root.node < self.ctx.store.nodes.items.len);
        var work: std.ArrayList(Term) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, root);
        var steps: u32 = 0;
        while (work.pop()) |raw| {
            steps += 1;
            if (steps > 4096) return true;
            const t = self.ctx.expand(raw) catch continue;
            const n = self.ctx.expr(t);
            switch (n) {
                .op => |o| {
                    if (o.kind == .prime or o.kind == .unchanged) return true;
                    for (self.ctx.args(o.args)) |a| try work.append(self.ctx.gpa, t.with(a));
                },
                .let_in => |li| {
                    const le = self.ctx.let_scope(t.env, li) catch return true;
                    const ds = ast.AstStore.get_slice(ast.DefId, &self.ctx.store.def_ids, li.defs);
                    for (ds) |did| {
                        const d = self.ctx.store.defs.items[did];
                        if (d.body != none) {
                            try work.append(self.ctx.gpa, .{ .node = d.body, .env = le });
                        }
                    }
                    try work.append(self.ctx.gpa, .{ .node = li.body, .env = le });
                },
                .apply => |ap| {
                    for (self.ctx.args(ap.args)) |a| try work.append(self.ctx.gpa, t.with(a));
                },
                else => try push_ast_children(self.ctx, t, n, &work),
            }
        }
        assert(steps > 0);
        return false;
    }

    fn has_bare_case(self: *ExtCompiler, root: Term) Err!bool {
        assert(root.node < self.ctx.store.nodes.items.len);
        var work: std.ArrayList(Term) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, root);
        var steps: u32 = 0;
        while (work.pop()) |raw| {
            steps += 1;
            if (steps > 4096) return true;
            const t = self.ctx.expand(raw) catch return true;
            const n = self.ctx.expr(t);
            switch (n) {
                .case_expr => |ce| {
                    if (ce.other == none) return true;
                    try push_ast_children(self.ctx, t, n, &work);
                },
                .let_in => |li| {
                    const le = self.ctx.let_scope(t.env, li) catch return true;
                    const ds = ast.AstStore.get_slice(ast.DefId, &self.ctx.store.def_ids, li.defs);
                    for (ds) |did| {
                        const d = self.ctx.store.defs.items[did];
                        if (d.body != none) {
                            try work.append(self.ctx.gpa, .{ .node = d.body, .env = le });
                        }
                    }
                    try work.append(self.ctx.gpa, .{ .node = li.body, .env = le });
                },
                else => try push_ast_children(self.ctx, t, n, &work),
            }
        }
        assert(steps > 0);
        return false;
    }

    fn tape_has_bail(self: *const ExtCompiler) bool {
        assert(self.tape_start <= self.ops.items.len);
        assert(self.ops.items.len <= self.ops.capacity);
        for (self.ops.items[self.tape_start..]) |op| {
            if (op == .bail) return true;
        }
        return false;
    }

    fn emit_branch_bit_guards(self: *ExtCompiler, br: ActionBranch) Err!void {
        assert(br.terms.len > 0);
        assert(self.tape_start <= self.ops.items.len);
        for (br.guard_bits) |bit| {
            try self.emit(.{ .read_bit = bit });
            try self.emit(.guard_bail_if_false);
        }
        for (br.guard_any_bits) |bits| {
            assert(bits.len > 0);
            for (bits, 0..) |bit, bi| {
                try self.emit(.{ .read_bit = bit });
                if (bi > 0) try self.emit(.set_union);
            }
            try self.emit(.guard_bail_if_false);
        }
    }

    fn compile_flat_branch(self: *ExtCompiler, br: ActionBranch) Err!void {
        assert(br.terms.len > 0);
        assert(br.action_id < self.ctx.env.actions.items.len);
        var flat: std.ArrayList(ActionTerm) = .empty;
        try self.flatten_action_terms(br.terms, &flat);
        const save_binds = self.binds.items.len;
        const save_loc = self.next_local;
        defer {
            self.binds.shrinkRetainingCapacity(save_binds);
            self.next_local = save_loc;
        }
        try self.binds.appendSlice(self.ctx.gpa, br.sym_binds);

        self.begin_tape();
        try self.emit_branch_bit_guards(br);
        var ordered: std.ArrayList(ActionTerm) = .empty;
        const all_vars_mask = ir.mask64(@intCast(self.vars.len));
        var assigned_so_far: u64 = 0;
        var ordered_bare_case = false;
        var mult_slot: ?u4 = null;
        for (flat.items) |at| {
            if (at.is_bail) {
                try self.compile_ordered_terms(ordered.items);
                try self.emit(.bail);
                try self.finish_flat_branch(br.action_id, mult_slot);
                return;
            }
            const tm = at.term;
            if (!at.negated and try self.is_assignment_term(tm)) {
                if (try self.has_bare_case(tm)) ordered_bare_case = true;
                assigned_so_far |= try self.assigned_vars_mask(tm);
                try ordered.append(self.ctx.gpa, at);
            } else if (try self.has_prime_in_term(tm)) {
                if (try self.has_bare_case(tm)) ordered_bare_case = true;
                try ordered.append(self.ctx.gpa, at);
            } else {
                if (ordered_bare_case) return error.Bail;
                if (try self.eval_static_filter(tm)) |res| {
                    const ok = if (at.negated) !res else res;
                    if (!ok) {
                        if (self.tape_has_bail()) {
                            try self.emit(.{ .push = 0 });
                            try self.emit(.guard_bail_if_false);
                            try self.finish_flat_branch(br.action_id, mult_slot);
                        } else {
                            self.ops.shrinkRetainingCapacity(self.tape_start);
                        }
                        return;
                    }
                    continue;
                }
                if (!at.negated and !at.no_weight and assigned_so_far != all_vars_mask and
                    try self.has_positive_exists(tm))
                {
                    try self.compile_weighted_guard(tm, &mult_slot);
                } else {
                    try self.compile_bool_expr(tm);
                    if (at.negated) try self.emit(.bool_not);
                    try self.emit(.guard_bail_if_false);
                }
            }
        }
        try self.compile_ordered_terms(ordered.items);
        try self.finish_flat_branch(br.action_id, mult_slot);
    }

    fn compile_ordered_terms(self: *ExtCompiler, ordered: []const ActionTerm) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        assert(ordered.len <= max_work);
        for (ordered) |at| {
            if (!at.negated and try self.is_assignment_term(at.term)) {
                try self.compile_assignment(at.term);
            } else {
                try self.compile_bool_expr(at.term);
                if (at.negated) try self.emit(.bool_not);
                try self.emit(.guard_bail_if_false);
            }
        }
    }

    fn finish_flat_branch(self: *ExtCompiler, action_id: u32, mult_slot: ?u4) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        assert(action_id < self.ctx.env.actions.items.len);
        if (mult_slot) |ms| {
            try self.emit(.{ .load_local = ms });
            try self.emit(.emit_state_mult);
        } else {
            try self.emit(.emit_state);
        }
        var act: gpu_ir.GpuAction = .{
            .ops = self.end_tape(),
            .action_id = action_id,
            .inv_mask = gpu_ir.all_invariants,
        };
        if (!try self.hoist_action_guards(&act)) {
            self.ops.shrinkRetainingCapacity(act.ops.start);
            return;
        }
        try self.actions.append(self.ctx.gpa, act);
    }

    fn assigned_vars_mask(self: *ExtCompiler, tm: Term) Err!u64 {
        assert(tm.node < self.ctx.store.nodes.items.len);
        const n = self.ctx.expr(tm);
        if (n != .op) return 0;
        if (n.op.kind == .unchanged) {
            const xs = self.ctx.args(n.op.args);
            if (xs.len != 1) return 0;
            const u = try self.ctx.expand(tm.with(xs[0]));
            const un = self.ctx.expr(u);
            var mask: u64 = 0;
            if (un == .op and un.op.kind == .tuple) {
                for (self.ctx.args(un.op.args)) |a| {
                    const el = try self.ctx.expand(u.with(a));
                    if (self.ctx.variable_of(el)) |vi| mask |= @as(u64, 1) << @intCast(vi);
                }
                return mask;
            }
            if (self.ctx.variable_of(u)) |vi| return @as(u64, 1) << @intCast(vi);
            return 0;
        }
        if (n.op.kind == .eq) {
            const xs = self.ctx.args(n.op.args);
            if (xs.len == 2) {
                const l = try self.ctx.expand(tm.with(xs[0]));
                const ln = self.ctx.expr(l);
                if (ln == .op and ln.op.kind == .prime) {
                    const px = self.ctx.args(ln.op.args);
                    if (px.len == 1) {
                        const vn = try self.ctx.expand(l.with(px[0]));
                        if (self.ctx.variable_of(vn)) |vi| return @as(u64, 1) << @intCast(vi);
                    }
                }
            }
        }
        assert(self.vars.len <= 64);
        return 0;
    }

    fn has_positive_exists(self: *ExtCompiler, root: Term) Err!bool {
        assert(root.node < self.ctx.store.nodes.items.len);
        assert(root.env < self.ctx.env.cells.items.len);
        var work: std.ArrayList(Term) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, root);
        var steps: u32 = 0;
        while (work.pop()) |raw| {
            steps += 1;
            if (steps > 2048) return true;
            const t = self.ctx.expand(raw) catch continue;
            const n = self.ctx.expr(t);
            switch (n) {
                .quant => |q| {
                    if (!q.is_forall) return true;
                },
                .op => |o| {
                    if (o.kind == .or_op or o.kind == .disj_list) {
                        const xs = self.ctx.args(o.args);
                        if (xs.len > 1) return true;
                        for (xs) |a| try work.append(self.ctx.gpa, t.with(a));
                    } else if (o.kind == .and_op or o.kind == .conj_list) {
                        for (self.ctx.args(o.args)) |a| try work.append(self.ctx.gpa, t.with(a));
                    } else if (o.kind == .imp) {
                        const xs = self.ctx.args(o.args);
                        if (xs.len == 2) try work.append(self.ctx.gpa, t.with(xs[1]));
                    }
                },
                .if_expr => |ie| {
                    try work.append(self.ctx.gpa, t.with(ie.then_br));
                    try work.append(self.ctx.gpa, t.with(ie.else_br));
                },
                .case_expr => |ce| {
                    const arms = ast.AstStore.get_slice(
                        ast.CaseArm,
                        &self.ctx.store.case_arms,
                        ce.arms,
                    );
                    for (arms) |arm| try work.append(self.ctx.gpa, t.with(arm.body));
                    if (ce.other != none) try work.append(self.ctx.gpa, t.with(ce.other));
                },
                .let_in => |li| {
                    const le = self.ctx.let_scope(t.env, li) catch continue;
                    try work.append(self.ctx.gpa, .{ .node = li.body, .env = le });
                },
                .label => |lb| try work.append(self.ctx.gpa, t.with(lb.body)),
                else => {},
            }
        }
        assert(steps > 0);
        return false;
    }

    const WAndState = struct {
        term: Term,
        args: []const ast.NodeId,
        idx: usize = 0,
        zero_jumps: std.ArrayList(u32) = .empty,
    };

    const WIfState = struct {
        else_term: Term,
        else_jump: u32 = 0,
        end_jump: u32 = 0,
    };

    const WQuantFilter = struct {
        term: Term,
        bound: ast.Bound,
        pred: ast.NodeId,
    };

    const WQuantState = struct {
        is_forall: bool,
        bounds: []const ast.Bound,
        body: Term,
        items: []const Id,
        bit_items: ?[]const BitItem = null,
        dyn_filter: ?WQuantFilter = null,
        idx: usize = 0,
        skip_jump1: ?u32 = null,
        skip_jump2: ?u32 = null,
        zero_jumps: std.ArrayList(u32) = .empty,
    };

    const WitnessTask = union(enum) {
        eval: Term,
        and_step: *WAndState,
        and_after: *WAndState,
        add_op,
        quant_step: *WQuantState,
        quant_after: *WQuantState,
        let_pop: struct { bind_len: usize, next_loc: u4 },
        if_else: *WIfState,
        if_end: *WIfState,
        imp_end: u32,
    };

    fn compile_weighted_guard(self: *ExtCompiler, tm: Term, mult_slot: *?u4) Err!void {
        assert(tm.node < self.ctx.store.nodes.items.len);
        const saved_ops = self.ops.items.len;
        const saved_binds = self.binds.items.len;
        const saved_loc = self.next_local;
        const ok = self.compile_witness_count(tm) catch |err| switch (err) {
            error.Bail => false,
            error.OutOfMemory => return error.OutOfMemory,
        };
        if (!ok) {
            self.ops.shrinkRetainingCapacity(saved_ops);
            self.binds.shrinkRetainingCapacity(saved_binds);
            self.next_local = saved_loc;
            self.exact_generated = false;
            try self.compile_bool_expr(tm);
            try self.emit(.guard_bail_if_false);
            return;
        }
        try self.emit(.dup);
        try self.emit(.{ .push = 0 });
        try self.emit(.{ .int_cmp = .gt });
        try self.emit(.guard_bail_if_false);
        if (mult_slot.*) |ms| {
            try self.emit(.{ .load_local = ms });
            try self.emit(.int_mul);
            try self.emit(.{ .store_local = ms });
        } else {
            if (self.next_local >= 15) return error.Bail;
            const ms = self.next_local;
            self.next_local += 1;
            mult_slot.* = ms;
            try self.emit(.{ .store_local = ms });
        }
        assert(mult_slot.* != null);
    }

    fn compile_witness_count(self: *ExtCompiler, root: Term) Err!bool {
        assert(root.node < self.ctx.store.nodes.items.len);
        var work: std.ArrayList(WitnessTask) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{ .eval = root });
        var steps: u32 = 0;
        while (work.pop()) |task| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            switch (task) {
                .eval => |tm| try self.step_witness_eval(&work, tm),
                .and_step => |as| try self.step_witness_and(&work, as),
                .and_after => |as| try self.after_witness_and(&work, as),
                .add_op => try self.emit(.int_add),
                .quant_step => |qs| try self.step_witness_quant(&work, qs),
                .quant_after => |qs| try self.step_witness_after(&work, qs),
                .let_pop => |lp| {
                    self.binds.shrinkRetainingCapacity(lp.bind_len);
                    self.next_local = lp.next_loc;
                },
                .if_else => |ws| {
                    ws.end_jump = try self.emit_jump(.{ .jump = 0 });
                    self.patch_jump(ws.else_jump);
                    try work.append(self.ctx.gpa, .{ .if_end = ws });
                    try work.append(self.ctx.gpa, .{ .eval = ws.else_term });
                },
                .if_end => |ws| self.patch_jump(ws.end_jump),
                .imp_end => |j_false| {
                    const j_done = try self.emit_jump(.{ .jump = 0 });
                    self.patch_jump(j_false);
                    try self.emit(.{ .push = 1 });
                    self.patch_jump(j_done);
                },
            }
        }
        assert(steps > 0);
        return true;
    }

    fn step_witness_eval(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        raw: Term,
    ) Err!void {
        assert(raw.node < self.ctx.store.nodes.items.len);
        const t = try self.ctx.expand(raw);
        if (!try self.has_positive_exists(t)) {
            try self.compile_bool_expr(t);
            return;
        }
        const n = self.ctx.expr(t);
        if (n == .label) {
            try work.append(self.ctx.gpa, .{ .eval = t.with(n.label.body) });
            return;
        }
        if (n == .let_in) return self.start_witness_let(work, t, n.let_in);
        if (n == .if_expr) return self.start_witness_if(work, t, n.if_expr);
        if (n == .op and (n.op.kind == .and_op or n.op.kind == .conj_list)) {
            const xs = self.ctx.args(n.op.args);
            assert(xs.len > 0);
            const as = try self.ctx.gpa.create(WAndState);
            as.* = .{ .term = t, .args = xs };
            try work.append(self.ctx.gpa, .{ .and_step = as });
            return;
        }
        if (n == .op and (n.op.kind == .or_op or n.op.kind == .disj_list)) {
            const xs = self.ctx.args(n.op.args);
            assert(xs.len > 0);
            var i = xs.len;
            while (i > 0) {
                i -= 1;
                if (i > 0) try work.append(self.ctx.gpa, .add_op);
                try work.append(self.ctx.gpa, .{ .eval = t.with(xs[i]) });
            }
            return;
        }
        if (n == .op and n.op.kind == .imp) {
            const xs = self.ctx.args(n.op.args);
            if (xs.len != 2) return error.Bail;
            try self.compile_bool_expr(t.with(xs[0]));
            const j_false = try self.emit_jump(.{ .jump_if_false = 0 });
            try work.append(self.ctx.gpa, .{ .imp_end = j_false });
            try work.append(self.ctx.gpa, .{ .eval = t.with(xs[1]) });
            return;
        }
        if (n == .quant and !n.quant.is_forall) return self.start_witness_quant(work, t, n.quant);
        return error.Bail;
    }

    fn step_witness_and(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        as: *WAndState,
    ) Err!void {
        assert(as.idx <= as.args.len);
        assert(as.args.len > 0);
        if (as.idx == as.args.len) {
            for (as.zero_jumps.items) |zj| self.patch_jump(zj);
            return;
        }
        const i = as.idx;
        as.idx += 1;
        try work.append(self.ctx.gpa, .{ .and_after = as });
        try work.append(self.ctx.gpa, .{ .eval = as.term.with(as.args[i]) });
    }

    fn after_witness_and(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        as: *WAndState,
    ) Err!void {
        assert(as.idx > 0 and as.idx <= as.args.len);
        assert(self.tape_start <= self.ops.items.len);
        if (as.idx > 1) try self.emit(.int_mul);
        if (as.idx < as.args.len) {
            try self.emit(.dup);
            try self.emit(.{ .push = 0 });
            try self.emit(.eq);
            try as.zero_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
        }
        try work.append(self.ctx.gpa, .{ .and_step = as });
    }

    fn start_witness_if(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        t: Term,
        ie: @FieldType(ast.Expr, "if_expr"),
    ) Err!void {
        assert(ie.cond < self.ctx.store.nodes.items.len);
        assert(ie.then_br < self.ctx.store.nodes.items.len);
        try self.compile_bool_expr(t.with(ie.cond));
        const j_else = try self.emit_jump(.{ .jump_if_false = 0 });
        const ws = try self.ctx.gpa.create(WIfState);
        ws.* = .{ .else_term = t.with(ie.else_br), .else_jump = j_else };
        try work.append(self.ctx.gpa, .{ .if_else = ws });
        try work.append(self.ctx.gpa, .{ .eval = t.with(ie.then_br) });
    }

    fn start_witness_let(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        t: Term,
        li: @FieldType(ast.Expr, "let_in"),
    ) Err!void {
        assert(li.body < self.ctx.store.nodes.items.len);
        const save_binds = self.binds.items.len;
        const save_loc = self.next_local;
        try work.append(self.ctx.gpa, .{ .let_pop = .{
            .bind_len = save_binds,
            .next_loc = save_loc,
        } });
        const let_env = try self.ctx.let_scope(t.env, li);
        const defs = ast.AstStore.get_slice(ast.DefId, &self.ctx.store.def_ids, li.defs);
        for (defs) |did| {
            const d = self.ctx.store.defs.items[did];
            if (d.params.len != 0 or d.is_recursive) continue;
            const dt: Term = .{ .node = d.body, .env = let_env };
            if (try self.resolve_bit_set(dt)) |bitems| {
                try self.binds.append(self.ctx.gpa, .{
                    .name = d.name,
                    .kind = .{ .filtered_set = bitems },
                });
                continue;
            }
            if (try self.let_def_should_inline(dt)) {
                try self.binds.append(self.ctx.gpa, .{
                    .name = d.name,
                    .kind = .{ .term_alias = dt },
                });
                continue;
            }
            if (self.next_local >= 15) return error.Bail;
            const slot = self.next_local;
            self.next_local += 1;
            const vk = try self.compile_expr(dt, null);
            try self.emit(.{ .store_local = slot });
            try self.binds.append(self.ctx.gpa, .{
                .name = d.name,
                .kind = .{ .local_val = .{ .slot = slot, .vk = vk } },
            });
        }
        try work.append(self.ctx.gpa, .{ .eval = .{ .node = li.body, .env = let_env } });
        assert(self.next_local >= save_loc);
    }

    fn start_witness_quant(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        t: Term,
        q: @FieldType(ast.Expr, "quant"),
    ) Err!void {
        const raw_bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds);
        const bounds = try self.flatten_bounds(raw_bounds, 8);
        assert(bounds.len > 0);
        try self.push_witness_quant_bounds(work, t, q.is_forall, bounds, q.body);
        assert(work.items.len > 0);
    }

    fn push_witness_quant_bounds(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        t: Term,
        is_forall: bool,
        bounds: []const ast.Bound,
        body_node: ast.NodeId,
    ) Err!void {
        assert(bounds.len > 0);
        assert(body_node < self.ctx.store.nodes.items.len);
        const b0 = bounds[0];
        var items: []const Id = &.{};
        var bit_items: ?[]const BitItem = null;
        var dyn_filter: ?WQuantFilter = null;
        if (try self.resolve_bit_set(t.with(b0.set_node))) |bitems| {
            items = try self.bit_item_vals(bitems);
            bit_items = bitems;
        } else if (try self.ctx.eval_const(t.with(b0.set_node))) |sv| {
            items = try self.ctx.enumerate_set(sv, max_items);
        } else {
            const set_t = try self.ctx.expand(t.with(b0.set_node));
            const sn = self.ctx.expr(set_t);
            if (sn != .set_filter) return error.Bail;
            const sf = sn.set_filter;
            if (try self.resolve_bit_set(set_t.with(sf.bound.set_node))) |bitems| {
                items = try self.bit_item_vals(bitems);
                bit_items = bitems;
            } else if (try self.ctx.eval_const(set_t.with(sf.bound.set_node))) |sv| {
                items = try self.ctx.enumerate_set(sv, max_items);
            } else return error.Bail;
            dyn_filter = .{ .term = set_t, .bound = sf.bound, .pred = sf.pred };
        }
        try self.emit(.{ .push = @intFromBool(is_forall) });
        const qs = try self.ctx.gpa.create(WQuantState);
        qs.* = .{
            .is_forall = is_forall,
            .bounds = bounds,
            .body = t.with(body_node),
            .items = items,
            .bit_items = bit_items,
            .dyn_filter = dyn_filter,
        };
        try work.append(self.ctx.gpa, .{ .quant_step = qs });
    }

    fn bit_item_vals(self: *ExtCompiler, bitems: []const BitItem) Err![]const Id {
        assert(bitems.len <= max_subset_elems);
        const iv = try self.ctx.gpa.alloc(Id, bitems.len);
        for (bitems, iv) |bi, *dv| dv.* = bi.val;
        assert(iv.len == bitems.len);
        return iv;
    }

    fn step_witness_quant(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        qs: *WQuantState,
    ) Err!void {
        assert(qs.idx <= qs.items.len);
        while (qs.idx < qs.items.len) {
            const i = qs.idx;
            qs.idx += 1;
            if (qs.dyn_filter) |df| {
                const ft = try self.ctx.bind_bound(df.term, df.bound, qs.items[i]);
                if (try self.eval_static_filter(ft.with(df.pred))) |keep| {
                    if (!keep) continue;
                }
            }
            const bt = try self.ctx.bind_bound(qs.body, qs.bounds[0], qs.items[i]);
            if (qs.bounds.len == 1 and qs.dyn_filter == null and
                !try self.has_positive_exists(bt))
            {
                if (try self.try_fast_witness_item(qs, i, bt)) continue;
            }
            if (qs.bit_items) |bis| {
                try self.emit(self.read_bit_item_op(bis[i]));
                qs.skip_jump1 = try self.emit_jump(.{ .jump_if_false = 0 });
            }
            if (qs.dyn_filter) |df| {
                const ft = try self.ctx.bind_bound(df.term, df.bound, qs.items[i]);
                try self.compile_bool_expr(ft.with(df.pred));
                qs.skip_jump2 = try self.emit_jump(.{ .jump_if_false = 0 });
            }
            try work.append(self.ctx.gpa, .{ .quant_after = qs });
            if (qs.bounds.len > 1) {
                try self.push_witness_quant_bounds(
                    work,
                    bt,
                    qs.is_forall,
                    qs.bounds[1..],
                    qs.body.node,
                );
            } else {
                try work.append(self.ctx.gpa, .{ .eval = bt });
            }
            assert(qs.idx <= qs.items.len);
            return;
        }
        if (qs.is_forall and qs.zero_jumps.items.len > 0) {
            const end_j = try self.emit_jump(.{ .jump = 0 });
            for (qs.zero_jumps.items) |zj| self.patch_jump(zj);
            try self.emit(.drop);
            try self.emit(.{ .push = 0 });
            self.patch_jump(end_j);
        }
        assert(qs.idx == qs.items.len);
    }

    fn try_fast_witness_item(
        self: *ExtCompiler,
        qs: *WQuantState,
        i: usize,
        bt: Term,
    ) Err!bool {
        assert(i < qs.items.len);
        assert(qs.bounds.len == 1);
        const st = (try self.eval_static_filter(bt)) orelse return false;
        if (qs.is_forall) {
            if (st) return true;
            if (qs.bit_items) |bis| {
                try self.emit(self.read_bit_item_op(bis[i]));
                try qs.zero_jumps.append(
                    self.ctx.gpa,
                    try self.emit_jump(.{ .jump_if_true = 0 }),
                );
                return true;
            }
            try qs.zero_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
            qs.idx = qs.items.len;
            return true;
        }
        if (!st) return true;
        if (qs.bit_items) |bis| {
            try self.emit(self.read_bit_item_op(bis[i]));
            try self.emit(.int_add);
            return true;
        }
        try self.emit(.{ .push = 1 });
        try self.emit(.int_add);
        return true;
    }

    fn step_witness_after(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        qs: *WQuantState,
    ) Err!void {
        assert(qs.idx > 0 and qs.idx <= qs.items.len);
        assert(self.tape_start <= self.ops.items.len);
        if (qs.is_forall) {
            try self.emit(.int_mul);
        } else {
            try self.emit(.int_add);
        }
        if (qs.skip_jump2) |sj| {
            self.patch_jump(sj);
            qs.skip_jump2 = null;
        }
        if (qs.skip_jump1) |sj| {
            self.patch_jump(sj);
            qs.skip_jump1 = null;
        }
        if (qs.is_forall) {
            try self.emit(.dup);
            try self.emit(.{ .push = 0 });
            try self.emit(.eq);
            try qs.zero_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
        }
        try work.append(self.ctx.gpa, .{ .quant_step = qs });
    }

    fn is_assignment_term(self: *ExtCompiler, tm: Term) Err!bool {
        assert(tm.node < self.ctx.store.nodes.items.len);
        const n = self.ctx.expr(tm);
        if (n != .op) return false;
        if (n.op.kind == .unchanged) return true;
        if (n.op.kind == .eq) {
            const xs = self.ctx.args(n.op.args);
            if (xs.len == 2) {
                const l = try self.ctx.expand(tm.with(xs[0]));
                const ln = self.ctx.expr(l);
                return ln == .op and ln.op.kind == .prime;
            }
        }
        assert(tm.env < self.ctx.env.cells.items.len);
        return false;
    }

    fn compile_assignment(self: *ExtCompiler, tm: Term) Err!void {
        const n = self.ctx.expr(tm);
        assert(n == .op);
        const xs = self.ctx.args(n.op.args);
        if (n.op.kind == .unchanged) {
            try self.compile_unchanged_assign(tm.with(xs[0]));
            return;
        }
        assert(n.op.kind == .eq and xs.len == 2);
        const lhs = try self.ctx.expand(tm.with(xs[0]));
        const ln = self.ctx.expr(lhs);
        assert(ln == .op and ln.op.kind == .prime);
        const pxs = self.ctx.args(ln.op.args);
        const v_term = try self.ctx.expand(lhs.with(pxs[0]));
        const vi = self.ctx.variable_of(v_term) orelse return error.Bail;
        const pl: Place = .{
            .dom = self.vars[vi].dom,
            .off = self.vars[vi].offset,
            .source = .next,
            .var_idx = @intCast(vi),
        };
        try self.assign_place(pl, tm.with(xs[1]), false);
    }

    fn compile_unchanged_assign(self: *ExtCompiler, root: Term) Err!void {
        assert(root.node < self.ctx.store.nodes.items.len);
        const t = try self.ctx.expand(root);
        const n = self.ctx.expr(t);
        if (n == .op and n.op.kind == .tuple) {
            for (self.ctx.args(n.op.args)) |a| {
                const elem = try self.ctx.expand(t.with(a));
                const vi = self.ctx.variable_of(elem) orelse return error.Bail;
                try self.emit(.{ .unchanged = self.var_mask(vi) });
            }
            return;
        }
        const vi = self.ctx.variable_of(t) orelse return error.Bail;
        try self.emit(.{ .unchanged = self.var_mask(vi) });
        assert(vi < self.vars.len);
    }

    const DynExceptState = struct {
        pl: Place,
        rhs: Term,
        suffix: []const ast.ExceptPathElem,
        val_node: ast.NodeId,
        key_slot: u4,
        key_kind: ValKind,
        idx: usize = 0,
        skip_jump: ?u32 = null,
        end_jumps: std.ArrayList(u32) = .empty,
    };

    const AssignCaseState = struct {
        pl: Place,
        rhs: Term,
        arms: []const ast.CaseArm,
        other: ast.NodeId,
        patch: bool,
        at_pl: ?Place,
        idx: usize = 0,
        skip_jump: ?u32 = null,
        end_jumps: std.ArrayList(u32) = .empty,
    };

    const AssignTask = union(enum) {
        assign: struct { pl: Place, rhs: Term, patch: bool, at_pl: ?Place },
        patch: u32,
        if_after_then: struct { pl: Place, no: Term, patch: bool, at_pl: ?Place, j_false: u32 },
        case_step: *AssignCaseState,
        case_after_body: *AssignCaseState,
        except_upd: struct { pl: Place, rhs: Term, upd: ast.ExceptUpdate },
        dyn_except_step: *DynExceptState,
        dyn_except_after: *DynExceptState,
    };

    /// Compiles `place := rhs` iteratively (EXCEPT, functions, records, sequences, bitsets).
    fn assign_place(self: *ExtCompiler, root_pl: Place, root_rhs: Term, root_patch: bool) Err!void {
        assert(root_pl.dom < self.pool.nodes.items.len);
        var work: std.ArrayList(AssignTask) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{ .assign = .{
            .pl = root_pl,
            .rhs = root_rhs,
            .patch = root_patch,
            .at_pl = self.at_place,
        } });
        var steps: u32 = 0;
        while (work.pop()) |task| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            try self.step_assign_task(&work, task);
        }
        assert(steps > 0);
    }

    fn step_assign_task(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        task: AssignTask,
    ) Err!void {
        assert(self.tape_start <= self.ops.items.len);
        assert(self.next_local <= 15);
        switch (task) {
            .assign => |a| {
                const prev_at = self.at_place;
                self.at_place = a.at_pl;
                defer self.at_place = prev_at;
                try self.assign_place_one(work, a.pl, a.rhs, a.patch);
            },
            .patch => |at| self.patch_jump(at),
            .if_after_then => |it| {
                const jend = try self.emit_jump(.{ .jump = 0 });
                self.patch_jump(it.j_false);
                try work.append(self.ctx.gpa, .{ .patch = jend });
                try work.append(self.ctx.gpa, .{ .assign = .{
                    .pl = it.pl,
                    .rhs = it.no,
                    .patch = it.patch,
                    .at_pl = it.at_pl,
                } });
            },
            .case_step => |cs| try self.step_assign_case(work, cs),
            .case_after_body => |cs| {
                try cs.end_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
                if (cs.skip_jump) |sj| {
                    self.patch_jump(sj);
                    cs.skip_jump = null;
                }
                try work.append(self.ctx.gpa, .{ .case_step = cs });
            },
            .except_upd => |eu| try self.run_except_update(work, eu.pl, eu.rhs, eu.upd),
            .dyn_except_step => |de| try self.step_dyn_except(work, de),
            .dyn_except_after => |de| {
                try de.end_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump = 0 }));
                if (de.skip_jump) |sj| {
                    self.patch_jump(sj);
                    de.skip_jump = null;
                }
                try work.append(self.ctx.gpa, .{ .dyn_except_step = de });
            },
        }
    }

    fn assign_place_one(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        pl: Place,
        rhs_raw: Term,
        patch: bool,
    ) Err!void {
        assert(pl.dom < self.pool.nodes.items.len);
        const rhs = try self.ctx.expand(rhs_raw);
        const n = self.ctx.expr(rhs);
        const dnode = self.pool.nodes.items[pl.dom];

        if (try self.try_assign_place_alias(pl, rhs, dnode, patch)) return;
        if (n == .let_in) {
            const le = try self.ctx.let_scope(rhs.env, n.let_in);
            try work.append(self.ctx.gpa, .{ .assign = .{
                .pl = pl,
                .rhs = .{ .node = n.let_in.body, .env = le },
                .patch = patch,
                .at_pl = self.at_place,
            } });
            return;
        }
        if (n == .if_expr) return self.assign_if_one(work, pl, rhs, n.if_expr, patch);
        if (n == .case_expr) return self.assign_case_one(work, pl, rhs, n.case_expr, patch);
        if ((n == .except and dnode.kind != .sequence) or
            (n == .fcn_def and dnode.kind == .function) or
            (n == .record and dnode.kind == .record) or
            (n == .op and n.op.kind == .tuple and dnode.kind == .function))
        {
            return self.assign_composite_one(work, pl, rhs, n, dnode, patch);
        }
        if (dnode.kind == .sequence) {
            const saved = self.ops.items.len;
            self.assign_sequence(pl, rhs, patch) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => {
                    self.ops.shrinkRetainingCapacity(saved);
                    return self.emit_host_write_place(pl, rhs, patch);
                },
            };
            return;
        }
        if (dnode.kind == .subset and dnode.kind.subset.len > 64) {
            const saved = self.ops.items.len;
            self.assign_wide_subset(pl, dnode.kind.subset, rhs, patch) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => {
                    self.ops.shrinkRetainingCapacity(saved);
                    return self.emit_host_write_place(pl, rhs, patch);
                },
            };
            return;
        }
        const field = self.pool.scalar_field(pl.dom, pl.off, null) orelse
            return self.emit_host_write_place(pl, rhs, patch);
        const vk = try self.val_kind_of_dom(pl.dom);
        const got = try self.compile_expr(rhs, vk);
        try self.emit_coerce_kind(got, vk);
        try self.emit(if (patch) .{ .patch_field = field } else .{ .assign_field = field });
        assert(field.width <= 64);
    }

    fn assign_if_one(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        pl: Place,
        rhs: Term,
        ie: @FieldType(ast.Expr, "if_expr"),
        patch: bool,
    ) Err!void {
        assert(ie.cond < self.ctx.store.nodes.items.len);
        assert(pl.dom < self.pool.nodes.items.len);
        if (try self.eval_static_filter(rhs.with(ie.cond))) |cv| {
            const chosen = if (cv) ie.then_br else ie.else_br;
            try work.append(self.ctx.gpa, .{ .assign = .{
                .pl = pl,
                .rhs = rhs.with(chosen),
                .patch = patch,
                .at_pl = self.at_place,
            } });
            return;
        }
        try self.compile_bool_expr(rhs.with(ie.cond));
        const jf = try self.emit_jump(.{ .jump_if_false = 0 });
        try work.append(self.ctx.gpa, .{ .if_after_then = .{
            .pl = pl,
            .no = rhs.with(ie.else_br),
            .patch = patch,
            .at_pl = self.at_place,
            .j_false = jf,
        } });
        try work.append(self.ctx.gpa, .{ .assign = .{
            .pl = pl,
            .rhs = rhs.with(ie.then_br),
            .patch = patch,
            .at_pl = self.at_place,
        } });
    }

    fn assign_case_one(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        pl: Place,
        rhs: Term,
        ce: @FieldType(ast.Expr, "case_expr"),
        patch: bool,
    ) Err!void {
        const arms = ast.AstStore.get_slice(ast.CaseArm, &self.ctx.store.case_arms, ce.arms);
        assert(arms.len > 0);
        assert(pl.dom < self.pool.nodes.items.len);
        const cs = try self.ctx.gpa.create(AssignCaseState);
        cs.* = .{
            .pl = pl,
            .rhs = rhs,
            .arms = arms,
            .other = ce.other,
            .patch = patch,
            .at_pl = self.at_place,
        };
        try work.append(self.ctx.gpa, .{ .case_step = cs });
    }

    fn step_assign_case(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        cs: *AssignCaseState,
    ) Err!void {
        assert(cs.idx <= cs.arms.len);
        while (cs.idx < cs.arms.len) {
            const arm = cs.arms[cs.idx];
            cs.idx += 1;
            const prev_at = self.at_place;
            self.at_place = cs.at_pl;
            defer self.at_place = prev_at;
            if (try self.eval_static_filter(cs.rhs.with(arm.guard))) |cv| {
                if (!cv) continue;
                for (cs.end_jumps.items) |ej| try work.append(self.ctx.gpa, .{ .patch = ej });
                try work.append(self.ctx.gpa, .{ .assign = .{
                    .pl = cs.pl,
                    .rhs = cs.rhs.with(arm.body),
                    .patch = cs.patch,
                    .at_pl = cs.at_pl,
                } });
                return;
            }
            try self.compile_bool_expr(cs.rhs.with(arm.guard));
            cs.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
            try work.append(self.ctx.gpa, .{ .case_after_body = cs });
            try work.append(self.ctx.gpa, .{ .assign = .{
                .pl = cs.pl,
                .rhs = cs.rhs.with(arm.body),
                .patch = cs.patch,
                .at_pl = cs.at_pl,
            } });
            return;
        }
        if (cs.other != none) {
            for (cs.end_jumps.items) |ej| try work.append(self.ctx.gpa, .{ .patch = ej });
            try work.append(self.ctx.gpa, .{ .assign = .{
                .pl = cs.pl,
                .rhs = cs.rhs.with(cs.other),
                .patch = cs.patch,
                .at_pl = cs.at_pl,
            } });
            return;
        }
        try self.emit(.bail);
        for (cs.end_jumps.items) |ej| self.patch_jump(ej);
        assert(cs.idx == cs.arms.len);
    }

    fn slices_val_equal(self: *ExtCompiler, a: []const Id, b: []const Id) Err!bool {
        assert(self.pool.nodes.items.len > 0);
        if (a.len != b.len) return false;
        const p = &self.ctx.env.pool;
        for (a, b) |va, vb| {
            const eq = p.value_eq(va, vb) catch |err| return map_eval_err(err);
            if (!eq) return false;
        }
        assert(a.len == b.len);
        return true;
    }

    /// True iff `a` and `b` have bit-for-bit identical domain encodings (iterative, bounded).
    fn dom_exact_equal(self: *ExtCompiler, a: DomId, b: DomId) Err!bool {
        assert(a < self.pool.nodes.items.len and b < self.pool.nodes.items.len);
        if (a == b) return true;
        const Pair = struct { a: DomId, b: DomId };
        var stack: [64]Pair = undefined;
        var sp: usize = 1;
        stack[0] = .{ .a = a, .b = b };
        var steps: u32 = 0;
        while (sp > 0) {
            steps += 1;
            if (steps > 256) return false;
            sp -= 1;
            const cur = stack[sp];
            if (cur.a == cur.b) continue;
            const na = self.pool.nodes.items[cur.a];
            const nb = self.pool.nodes.items[cur.b];
            if (na.bits != nb.bits or @as(std.meta.Tag(DomKind), na.kind) != nb.kind) return false;
            switch (na.kind) {
                .boolean => {},
                .integer => |ra| if (ra.lo != nb.kind.integer.lo or ra.hi != nb.kind.integer.hi) {
                    return false;
                },
                .enumeration => |ea| if (!try self.slices_val_equal(ea, nb.kind.enumeration)) {
                    return false;
                },
                .subset => |sa| if (!try self.slices_val_equal(sa, nb.kind.subset)) return false,
                .function => |fa| {
                    const fb = nb.kind.function;
                    if (fa.elem_bits != fb.elem_bits or
                        !try self.slices_val_equal(fa.keys, fb.keys))
                    {
                        return false;
                    }
                    if (sp >= stack.len) return false;
                    stack[sp] = .{ .a = fa.elem, .b = fb.elem };
                    sp += 1;
                },
                .record => |fa| {
                    const fb = nb.kind.record;
                    if (fa.len != fb.len) return false;
                    for (fa, fb) |xa, xb| {
                        if (xa.name != xb.name or xa.rel_off != xb.rel_off) return false;
                        if (sp >= stack.len) return false;
                        stack[sp] = .{ .a = xa.dom, .b = xb.dom };
                        sp += 1;
                    }
                },
                .sequence => |sa| {
                    const sb = nb.kind.sequence;
                    if (sa.capacity != sb.capacity or sa.len_bits != sb.len_bits or
                        sa.elem_bits != sb.elem_bits) return false;
                    if (sp >= stack.len) return false;
                    stack[sp] = .{ .a = sa.elem, .b = sb.elem };
                    sp += 1;
                },
            }
        }
        assert(steps > 0);
        return true;
    }

    fn try_assign_place_alias(
        self: *ExtCompiler,
        pl: Place,
        rhs: Term,
        dnode: DomNode,
        patch: bool,
    ) Err!bool {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(rhs.node < self.ctx.store.nodes.items.len);
        const rpl = (try self.resolve_place(rhs)) orelse return false;
        if (rpl.source == .current and rpl.dom == pl.dom and rpl.off == pl.off) {
            if (!patch) try self.emit(.{ .unchanged = self.dom_mask(pl.off, dnode.bits) });
            return true;
        }
        if ((dnode.kind == .function or dnode.kind == .record or dnode.kind == .subset) and
            try self.dom_exact_equal(rpl.dom, pl.dom))
        {
            try self.emit_copy_raw_place(rpl, pl, dnode.bits, patch);
            return true;
        }
        return false;
    }

    fn emit_copy_raw_place(
        self: *ExtCompiler,
        src: Place,
        dst: Place,
        total_bits: u16,
        patch: bool,
    ) Err!void {
        assert(src.dom < self.pool.nodes.items.len and dst.dom < self.pool.nodes.items.len);
        var done: u16 = 0;
        while (done < total_bits) {
            const w: u8 = @intCast(@min(@as(u16, 64), total_bits - done));
            const max_c = ir.mask64(w);
            const rf: ir.Field = .{ .offset = src.off + done, .width = w, .max_code = max_c };
            const wf: ir.Field = .{ .offset = dst.off + done, .width = w, .max_code = max_c };
            try self.emit(.{ .read_field = .{ .field = rf, .source = src.source } });
            try self.emit(if (patch) .{ .patch_field = wf } else .{ .assign_field = wf });
            done += w;
        }
        assert(done == total_bits);
    }

    fn assign_tuple_to_fcn(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        pl: Place,
        rhs: Term,
        xs: []const ast.NodeId,
        f: @FieldType(DomKind, "function"),
        patch: bool,
    ) Err!void {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(rhs.node < self.ctx.store.nodes.items.len);
        if (xs.len != f.keys.len) return error.Bail;
        const p = &self.ctx.env.pool;
        for (f.keys, 0..) |k_id, ki| {
            if (p.tag(k_id) != .int_v or p.int_of(k_id) != @as(i64, @intCast(ki + 1))) {
                return error.Bail;
            }
        }
        var ki = xs.len;
        while (ki > 0) {
            ki -= 1;
            const sub: Place = .{
                .dom = f.elem,
                .off = pl.off + @as(u16, @intCast(ki)) * f.elem_bits,
                .source = .next,
            };
            try work.append(self.ctx.gpa, .{ .assign = .{
                .pl = sub,
                .rhs = rhs.with(xs[ki]),
                .patch = patch,
                .at_pl = self.at_place,
            } });
        }
    }

    fn assign_composite_one(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        pl: Place,
        rhs: Term,
        n: ast.Expr,
        dnode: DomNode,
        patch: bool,
    ) Err!void {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(rhs.node < self.ctx.store.nodes.items.len);
        if (n == .except) {
            return self.assign_except_one(work, pl, rhs, n.except, dnode.bits, patch);
        }
        if (n == .op and n.op.kind == .tuple) {
            return self.assign_tuple_to_fcn(
                work,
                pl,
                rhs,
                self.ctx.args(n.op.args),
                dnode.kind.function,
                patch,
            );
        }
        if (n == .fcn_def) {
            return self.assign_fcn_def_one(work, pl, rhs, n.fcn_def, dnode.kind.function, patch);
        }
        const fns = ast.AstStore.get_slice(ast.FieldNode, &self.ctx.store.field_nodes, n.record);
        if (fns.len != dnode.kind.record.len) return error.Bail;
        for (dnode.kind.record) |rf| {
            var found: ?ast.NodeId = null;
            for (fns) |fn_n| if (fn_n.name == rf.name) {
                found = fn_n.node;
                break;
            };
            const rhs_id = found orelse return error.Bail;
            try work.append(self.ctx.gpa, .{ .assign = .{
                .pl = .{ .dom = rf.dom, .off = pl.off + rf.rel_off, .source = .next },
                .rhs = rhs.with(rhs_id),
                .patch = patch,
                .at_pl = self.at_place,
            } });
        }
    }

    fn assign_fcn_def_one(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        pl: Place,
        rhs: Term,
        fd: @FieldType(ast.Expr, "fcn_def"),
        f: @FieldType(DomKind, "function"),
        patch: bool,
    ) Err!void {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(rhs.node < self.ctx.store.nodes.items.len);
        if (fd.rec_name != none) return error.Bail;
        const bs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, fd.bounds);
        if (bs.len != 1 or bs[0].set_node == none) return error.Bail;
        if (!bs[0].is_tuple and bs[0].names.len != 1) return error.Bail;
        const dom_keys = (try self.resolve_const_set_elems(
            rhs.with(bs[0].set_node),
            max_items,
        )) orelse return error.Bail;
        if (dom_keys.len != f.keys.len) return error.Bail;
        for (f.keys) |k| if ((try self.ctx.find_val(dom_keys, k)) == null) return error.Bail;
        var ki = f.keys.len;
        while (ki > 0) {
            ki -= 1;
            const bt = try self.ctx.bind_bound(rhs, bs[0], f.keys[ki]);
            const sub: Place = .{
                .dom = f.elem,
                .off = pl.off + @as(u16, @intCast(ki)) * f.elem_bits,
                .source = .next,
            };
            try work.append(self.ctx.gpa, .{ .assign = .{
                .pl = sub,
                .rhs = bt.with(fd.body),
                .patch = patch,
                .at_pl = self.at_place,
            } });
        }
    }

    fn assign_except_one(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        pl: Place,
        rhs: Term,
        ex: @FieldType(ast.Expr, "except"),
        bits: u16,
        patch: bool,
    ) Err!void {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(bits <= 511);
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.ctx.store.except_updates,
            ex.updates,
        );
        var need_base_task = false;
        if (try self.resolve_place(rhs.with(ex.base))) |base_pl| {
            if (base_pl.dom == pl.dom and base_pl.off == pl.off and base_pl.source == .current) {
                if (!patch) try self.emit(.{ .unchanged = self.dom_mask(pl.off, bits) });
            } else if (try self.dom_exact_equal(base_pl.dom, pl.dom)) {
                try self.emit_copy_raw_place(base_pl, pl, bits, patch);
            } else {
                need_base_task = true;
            }
        } else {
            need_base_task = true;
        }
        var ui = upds.len;
        while (ui > 0) {
            ui -= 1;
            try work.append(self.ctx.gpa, .{ .except_upd = .{
                .pl = pl,
                .rhs = rhs,
                .upd = upds[ui],
            } });
        }
        if (need_base_task) {
            try work.append(self.ctx.gpa, .{ .assign = .{
                .pl = pl,
                .rhs = rhs.with(ex.base),
                .patch = patch,
                .at_pl = self.at_place,
            } });
        }
    }

    fn has_at_in_term(self: *const ExtCompiler, root: Term) Err!bool {
        assert(root.node < self.ctx.store.nodes.items.len);
        assert(root.env < self.ctx.env.cells.items.len);
        var work: std.ArrayList(Term) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, root);
        var steps: u32 = 0;
        while (work.pop()) |raw| {
            steps += 1;
            if (steps > 512 or work.items.len >= 512) return true;
            const cur = self.ctx.expand(raw) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => return true,
            };
            const n = self.ctx.expr(cur);
            if (n == .at_val) return true;
            switch (n) {
                .ident => |id| if (id.module_alias == none) {
                    if (self.lookup_sym(id.name)) |sb| {
                        if (sb.kind == .term_alias) {
                            try work.append(self.ctx.gpa, sb.kind.term_alias);
                        }
                    }
                },
                .op => |o| for (self.ctx.args(o.args)) |a| {
                    try work.append(self.ctx.gpa, cur.with(a));
                },
                .apply => |ap| for (self.ctx.args(ap.args)) |a| {
                    try work.append(self.ctx.gpa, cur.with(a));
                },
                .let_in => |li| {
                    const le = self.ctx.let_scope(cur.env, li) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        error.Bail => return true,
                    };
                    const ds = ast.AstStore.get_slice(ast.DefId, &self.ctx.store.def_ids, li.defs);
                    for (ds) |did| {
                        const d = self.ctx.store.defs.items[did];
                        if (d.body != none) {
                            try work.append(self.ctx.gpa, .{ .node = d.body, .env = le });
                        }
                    }
                    try work.append(self.ctx.gpa, .{ .node = li.body, .env = le });
                },
                else => try push_ast_children(self.ctx, cur, n, &work),
            }
        }
        assert(steps > 0);
        return false;
    }

    fn step_except_static_elem(
        self: *ExtCompiler,
        pl: *Place,
        t: Term,
        pe: ast.ExceptPathElem,
    ) Err!bool {
        assert(pl.dom < self.pool.nodes.items.len);
        const node = self.pool.nodes.items[pl.dom];
        if (pe.is_field) {
            if (node.kind != .record) return error.Bail;
            for (node.kind.record) |rf| if (rf.name == pe.field_name) {
                pl.dom = rf.dom;
                pl.off += rf.rel_off;
                return true;
            };
            return error.Bail;
        }
        if (node.kind == .sequence) {
            const kv = (try self.ctx.eval_const(t.with(pe.key_node))) orelse return error.Bail;
            if (self.ctx.env.pool.tag(kv) != .int_v) return error.Bail;
            const k = self.ctx.env.pool.int_of(kv);
            const sq = node.kind.sequence;
            if (k < 1 or k > sq.capacity) return error.Bail;
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            try self.emit(.{ .seq_len = .{ .layout = lid, .source = .next } });
            try self.emit(.{ .push = ir.int_value(@intCast(k)) });
            try self.emit(.{ .int_cmp = .ge });
            const ok = try self.emit_jump(.{ .jump_if_true = 0 });
            try self.emit(.bail);
            self.patch_jump(ok);
            pl.dom = sq.elem;
            pl.off += sq.len_bits + @as(u16, @intCast(k - 1)) * sq.elem_bits;
            return true;
        }
        if (node.kind != .function) return error.Bail;
        const f = node.kind.function;
        const kv = (try self.ctx.eval_const(t.with(pe.key_node))) orelse return false;
        const ki = (try self.ctx.find_val(f.keys, kv)) orelse return error.Bail;
        pl.dom = f.elem;
        pl.off += @as(u16, @intCast(ki)) * f.elem_bits;
        assert(pl.off <= self.total_bits);
        return true;
    }

    fn run_except_update(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        base: Place,
        rhs: Term,
        upd: ast.ExceptUpdate,
    ) Err!void {
        const elems = ast.AstStore.get_slice(
            ast.ExceptPathElem,
            &self.ctx.store.except_paths,
            upd.path,
        );
        assert(elems.len > 0);
        assert(base.dom < self.pool.nodes.items.len);
        var pl = base;
        for (elems, 0..) |pe, pi| {
            if (try self.step_except_static_elem(&pl, rhs, pe)) continue;
            const f = self.pool.nodes.items[pl.dom].kind.function;
            if (pi == elems.len - 1) {
                if (self.tables.find_fcn_entry(pl.off)) |entry| {
                    return self.emit_leaf_dyn_except(
                        pl,
                        entry,
                        f.elem,
                        rhs.with(pe.key_node),
                        rhs.with(upd.value),
                    );
                }
            }
            if (f.keys.len > 32 or self.next_local >= 15) return error.Bail;
            const kk = try infer_slice_val_kind(self.ctx.gpa, &self.ctx.env.pool, f.keys);
            const got_k = try self.compile_expr(rhs.with(pe.key_node), kk);
            try self.emit_coerce_kind(got_k, kk);
            const ks = self.next_local;
            self.next_local += 1;
            try self.emit(.{ .store_local = ks });
            const de = try self.ctx.gpa.create(DynExceptState);
            de.* = .{
                .pl = pl,
                .rhs = rhs,
                .suffix = elems[pi + 1 ..],
                .val_node = upd.value,
                .key_slot = ks,
                .key_kind = kk,
            };
            try work.append(self.ctx.gpa, .{ .dyn_except_step = de });
            return;
        }
        try work.append(self.ctx.gpa, .{ .assign = .{
            .pl = pl,
            .rhs = rhs.with(upd.value),
            .patch = true,
            .at_pl = pl,
        } });
    }

    fn emit_leaf_dyn_except(
        self: *ExtCompiler,
        pl: Place,
        entry: FcnEntry,
        elem_dom: DomId,
        key_t: Term,
        val_t: Term,
    ) Err!void {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(entry.layout_id < self.tables.functions.items.len);
        const got_k = try self.compile_expr(key_t, entry.key_kind);
        try self.emit_coerce_kind(got_k, entry.key_kind);
        const evk = try self.val_kind_of_dom(elem_dom);
        const uses_at = try self.has_at_in_term(val_t);
        if (uses_at) {
            try self.emit(.dup);
            try self.emit(.{ .fcn_index = .{ .layout = entry.layout_id, .source = .next } });
            try self.emit(.save_at);
        }
        const prev_at_pl = self.at_place;
        const prev_at_vk = self.at_val_kind;
        self.at_place = null;
        self.at_val_kind = if (uses_at) evk else null;
        defer {
            self.at_place = prev_at_pl;
            self.at_val_kind = prev_at_vk;
        }
        const got_v = try self.compile_expr(val_t, evk);
        try self.emit_coerce_kind(got_v, evk);
        try self.emit(.{ .except_update = entry.layout_id });
    }

    fn step_dyn_except(
        self: *ExtCompiler,
        work: *std.ArrayList(AssignTask),
        de: *DynExceptState,
    ) Err!void {
        const f = self.pool.nodes.items[de.pl.dom].kind.function;
        assert(de.idx <= f.keys.len);
        if (de.idx == f.keys.len) {
            self.next_local -= 1;
            try self.emit(.bail);
            for (de.end_jumps.items) |ej| self.patch_jump(ej);
            return;
        }
        const ki = de.idx;
        de.idx += 1;
        const kc = try self.encode_const_for_kind(f.keys[ki], de.key_kind);
        try self.emit(.{ .load_local = de.key_slot });
        try self.emit(.{ .push = kc });
        try self.emit(.eq);
        de.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
        var sub: Place = .{
            .dom = f.elem,
            .off = de.pl.off + @as(u16, @intCast(ki)) * f.elem_bits,
            .source = .next,
        };
        for (de.suffix) |pe| {
            if (!try self.step_except_static_elem(&sub, de.rhs, pe)) return error.Bail;
        }
        try work.append(self.ctx.gpa, .{ .dyn_except_after = de });
        try work.append(self.ctx.gpa, .{ .assign = .{
            .pl = sub,
            .rhs = de.rhs.with(de.val_node),
            .patch = true,
            .at_pl = sub,
        } });
        assert(de.skip_jump != null);
    }

    fn seq_elems_match(self: *ExtCompiler, src_pl: Place, dst_pl: Place) Err!bool {
        assert(src_pl.dom < self.pool.nodes.items.len);
        assert(dst_pl.dom < self.pool.nodes.items.len);
        const sn = self.pool.nodes.items[src_pl.dom];
        const dn = self.pool.nodes.items[dst_pl.dom];
        if (sn.kind != .sequence or dn.kind != .sequence) return false;
        return self.dom_exact_equal(sn.kind.sequence.elem, dn.kind.sequence.elem);
    }

    fn emit_seq_empty(self: *ExtCompiler, dst_id: u32, patch: bool) Err!void {
        assert(dst_id < self.tables.sequences.items.len);
        const sq = self.tables.sequences.items[dst_id];
        assert(sq.capacity <= 64);
        try self.emit(.{ .push = 0 });
        try self.emit(if (patch) .{ .patch_field = sq.len } else .{ .assign_field = sq.len });
        const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
        for (0..sq.capacity) |i| {
            var ef = sq.first;
            ef.offset = @intCast(@as(u32, sq.first.offset) + @as(u32, @intCast(i)) * stride);
            ef.int_base = null;
            ef.max_code = ir.mask64(ef.width);
            try self.emit(.{ .push = 0 });
            try self.emit(if (patch) .{ .patch_field = ef } else .{ .assign_field = ef });
        }
    }

    fn assign_seq_tuple(
        self: *ExtCompiler,
        pl: Place,
        dst_id: u32,
        rhs: Term,
        xs: []const ast.NodeId,
        patch: bool,
    ) Err!void {
        assert(dst_id < self.tables.sequences.items.len);
        const sq = self.tables.sequences.items[dst_id];
        if (xs.len > sq.capacity) return error.Bail;
        if (xs.len == 0) return self.emit_seq_empty(dst_id, patch);
        const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
        const ek = try self.val_kind_of_dom(sdom.elem);
        try self.emit(.{ .push = xs.len });
        try self.emit(if (patch) .{ .patch_field = sq.len } else .{ .assign_field = sq.len });
        const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
        for (0..sq.capacity) |i| {
            var ef = sq.first;
            ef.offset = @intCast(@as(u32, sq.first.offset) + @as(u32, @intCast(i)) * stride);
            if (i < xs.len) {
                const got = try self.compile_expr(rhs.with(xs[i]), ek);
                try self.emit_coerce_kind(got, ek);
            } else {
                ef.int_base = null;
                ef.max_code = ir.mask64(ef.width);
                try self.emit(.{ .push = 0 });
            }
            try self.emit(if (patch) .{ .patch_field = ef } else .{ .assign_field = ef });
        }
        assert(xs.len <= sq.capacity);
    }

    fn assign_seq_subseq_const(
        self: *ExtCompiler,
        src_pl: Place,
        src_id: u32,
        dst_id: u32,
        m: i64,
        n_val: i64,
        patch: bool,
    ) Err!void {
        assert(src_id < self.tables.sequences.items.len);
        assert(dst_id < self.tables.sequences.items.len);
        if (m > n_val) return self.emit_seq_empty(dst_id, patch);
        if (m < 1) return error.Bail;
        const out_len = n_val - m + 1;
        const dst_sq = self.tables.sequences.items[dst_id];
        const src_sq = self.tables.sequences.items[src_id];
        if (out_len > dst_sq.capacity or n_val > src_sq.capacity) return error.Bail;
        try self.emit(.{ .seq_len = .{ .layout = src_id, .source = src_pl.source } });
        try self.emit(.{ .push = ir.int_value(@intCast(n_val)) });
        try self.emit(.{ .int_cmp = .ge });
        const ok = try self.emit_jump(.{ .jump_if_true = 0 });
        try self.emit(.bail);
        self.patch_jump(ok);
        try self.emit(.{ .push = @intCast(out_len) });
        const len_op: GpuOp = if (patch)
            .{ .patch_field = dst_sq.len }
        else
            .{ .assign_field = dst_sq.len };
        try self.emit(len_op);
        const dstr: u32 = if (dst_sq.stride == 0) dst_sq.first.width else dst_sq.stride;
        const sstr: u32 = if (src_sq.stride == 0) src_sq.first.width else src_sq.stride;
        for (0..dst_sq.capacity) |i| {
            var df = dst_sq.first;
            df.offset = @intCast(@as(u32, dst_sq.first.offset) + @as(u32, @intCast(i)) * dstr);
            df.int_base = null;
            df.max_code = ir.mask64(df.width);
            if (i < @as(usize, @intCast(out_len))) {
                const si: usize = @intCast(m - 1 + @as(i64, @intCast(i)));
                var sf = src_sq.first;
                sf.offset = @intCast(@as(u32, src_sq.first.offset) + @as(u32, @intCast(si)) * sstr);
                sf.int_base = null;
                sf.max_code = ir.mask64(sf.width);
                try self.emit(.{ .read_field = .{ .field = sf, .source = src_pl.source } });
            } else {
                try self.emit(.{ .push = 0 });
            }
            try self.emit(if (patch) .{ .patch_field = df } else .{ .assign_field = df });
        }
    }

    const SeqSliceArg = struct {
        src_pl: Place,
        src_id: u32,
        m_term: ?Term = null,
        n_term: ?Term = null,
    };

    fn parse_seq_slice_arg(self: *ExtCompiler, pl: Place, raw: Term) Err!?SeqSliceArg {
        assert(pl.dom < self.pool.nodes.items.len);
        assert(raw.node < self.ctx.store.nodes.items.len);
        const t = try self.ctx.expand(raw);
        if (try self.resolve_place(t)) |src_pl| {
            if (!try self.seq_elems_match(src_pl, pl)) return null;
            const sid = self.tables.find_seq(src_pl.off) orelse return null;
            return .{ .src_pl = src_pl, .src_id = sid };
        }
        const n = self.ctx.expr(t);
        if (n == .apply and n.apply.module_alias == none and
            std.mem.eql(u8, self.ctx.env.strings.get(n.apply.op_name), "SubSeq"))
        {
            const xs = self.ctx.args(n.apply.args);
            if (xs.len != 3) return null;
            const src_pl = (try self.resolve_place(t.with(xs[0]))) orelse return null;
            if (!try self.seq_elems_match(src_pl, pl)) return null;
            const sid = self.tables.find_seq(src_pl.off) orelse return null;
            return .{
                .src_pl = src_pl,
                .src_id = sid,
                .m_term = t.with(xs[1]),
                .n_term = t.with(xs[2]),
            };
        }
        return null;
    }

    /// Evaluates a `SeqSliceArg` into `(m_slot, len_slot)` with exact TLC `SubSeq` bounds checks.
    fn emit_seq_slice_bounds(
        self: *ExtCompiler,
        arg: SeqSliceArg,
        m_slot: u4,
        len_slot: u4,
    ) Err!void {
        assert(arg.src_id < self.tables.sequences.items.len);
        assert(m_slot != len_slot);
        const rd: ir.SequenceRead = .{ .layout = arg.src_id, .source = arg.src_pl.source };
        if (arg.m_term == null) {
            try self.emit(.{ .push = ir.int_value(1) });
            try self.emit(.{ .store_local = m_slot });
            try self.emit(.{ .seq_len = rd });
            try self.emit(.{ .store_local = len_slot });
            return;
        }
        try self.compile_int_expr(arg.m_term.?);
        try self.emit(.{ .store_local = m_slot });
        try self.compile_int_expr(arg.n_term.?);
        try self.emit(.{ .store_local = len_slot });
        try self.emit(.{ .load_local = m_slot });
        try self.emit(.{ .load_local = len_slot });
        try self.emit(.{ .int_cmp = .gt });
        const j_nonempty = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .push = 0 });
        try self.emit(.{ .store_local = len_slot });
        const j_done = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(j_nonempty);
        try self.emit(.{ .load_local = m_slot });
        try self.emit(.{ .push = ir.int_value(1) });
        try self.emit(.{ .int_cmp = .ge });
        const j_m_ok = try self.emit_jump(.{ .jump_if_true = 0 });
        try self.emit(.bail);
        self.patch_jump(j_m_ok);
        try self.emit(.{ .load_local = len_slot });
        try self.emit(.{ .seq_len = rd });
        try self.emit(.{ .int_cmp = .le });
        const j_n_ok = try self.emit_jump(.{ .jump_if_true = 0 });
        try self.emit(.bail);
        self.patch_jump(j_n_ok);
        try self.emit(.{ .load_local = len_slot });
        try self.emit(.{ .load_local = m_slot });
        try self.emit(.int_sub);
        try self.emit(.{ .push = ir.int_value(1) });
        try self.emit(.int_add);
        try self.emit(.{ .store_local = len_slot });
        self.patch_jump(j_done);
    }

    fn emit_pop_write_seq_slots(
        self: *ExtCompiler,
        dst_sq: ir.Sequence,
        len_slot: u4,
        patch: bool,
    ) Err!void {
        assert(dst_sq.capacity > 0 and dst_sq.capacity <= 32);
        assert(dst_sq.len.width > 0);
        const dstr: u32 = if (dst_sq.stride == 0) dst_sq.first.width else dst_sq.stride;
        var i: usize = dst_sq.capacity;
        while (i > 0) {
            i -= 1;
            var df = dst_sq.first;
            df.offset = @intCast(@as(u32, dst_sq.first.offset) + @as(u32, @intCast(i)) * dstr);
            try self.emit(if (patch) .{ .patch_field = df } else .{ .assign_field = df });
        }
        try self.emit(.{ .load_local = len_slot });
        const len_op: GpuOp = if (patch)
            .{ .patch_field = dst_sq.len }
        else
            .{ .assign_field = dst_sq.len };
        try self.emit(len_op);
    }

    fn assign_seq_subseq_dyn(
        self: *ExtCompiler,
        src_pl: Place,
        src_id: u32,
        dst_id: u32,
        m_term: Term,
        n_term: Term,
        patch: bool,
    ) Err!void {
        assert(src_id < self.tables.sequences.items.len);
        assert(dst_id < self.tables.sequences.items.len);
        const dst_sq = self.tables.sequences.items[dst_id];
        if (dst_sq.capacity > 32 or self.next_local >= 14) return error.Bail;
        const m_slot = self.next_local;
        const len_slot = self.next_local + 1;
        self.next_local += 2;
        defer self.next_local -= 2;
        try self.emit_seq_slice_bounds(.{
            .src_pl = src_pl,
            .src_id = src_id,
            .m_term = m_term,
            .n_term = n_term,
        }, m_slot, len_slot);
        try self.emit(.{ .load_local = len_slot });
        try self.emit(.{ .push = ir.int_value(@intCast(dst_sq.capacity)) });
        try self.emit(.{ .int_cmp = .le });
        const j_cap = try self.emit_jump(.{ .jump_if_true = 0 });
        try self.emit(.bail);
        self.patch_jump(j_cap);
        const zero_v: u64 = if (dst_sq.first.int_base) |b| ir.int_value(b) else 0;
        const rd: ir.SequenceRead = .{ .layout = src_id, .source = src_pl.source };
        for (0..dst_sq.capacity) |i| {
            try self.emit(.{ .push = ir.int_value(@intCast(i)) });
            try self.emit(.{ .load_local = len_slot });
            try self.emit(.{ .int_cmp = .lt });
            const j_zero = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .load_local = m_slot });
            if (i > 0) {
                try self.emit(.{ .push = ir.int_value(@intCast(i)) });
                try self.emit(.int_add);
            }
            try self.emit(.{ .seq_index = rd });
            const j_end = try self.emit_jump(.{ .jump = 0 });
            self.patch_jump(j_zero);
            try self.emit(.{ .push = zero_v });
            self.patch_jump(j_end);
        }
        try self.emit_pop_write_seq_slots(dst_sq, len_slot, patch);
    }

    fn assign_seq_cat_slices(
        self: *ExtCompiler,
        dst_id: u32,
        lhs: SeqSliceArg,
        rhs: SeqSliceArg,
        patch: bool,
    ) Err!void {
        assert(dst_id < self.tables.sequences.items.len);
        const dst_sq = self.tables.sequences.items[dst_id];
        if (dst_sq.capacity > 32 or self.next_local >= 11) return error.Bail;
        const lm = self.next_local;
        const ll = self.next_local + 1;
        const rm = self.next_local + 2;
        const rl = self.next_local + 3;
        const tl = self.next_local + 4;
        self.next_local += 5;
        defer self.next_local -= 5;
        try self.emit_seq_slice_bounds(lhs, lm, ll);
        try self.emit_seq_slice_bounds(rhs, rm, rl);
        try self.emit(.{ .load_local = ll });
        try self.emit(.{ .load_local = rl });
        try self.emit(.int_add);
        try self.emit(.{ .store_local = tl });
        try self.emit(.{ .load_local = tl });
        try self.emit(.{ .push = ir.int_value(@intCast(dst_sq.capacity)) });
        try self.emit(.{ .int_cmp = .le });
        const j_cap = try self.emit_jump(.{ .jump_if_true = 0 });
        try self.emit(.bail);
        self.patch_jump(j_cap);
        const zero_v: u64 = if (dst_sq.first.int_base) |b| ir.int_value(b) else 0;
        const lrd: ir.SequenceRead = .{ .layout = lhs.src_id, .source = lhs.src_pl.source };
        const rrd: ir.SequenceRead = .{ .layout = rhs.src_id, .source = rhs.src_pl.source };
        for (0..dst_sq.capacity) |i| {
            const iv = ir.int_value(@intCast(i));
            try self.emit(.{ .push = iv });
            try self.emit(.{ .load_local = ll });
            try self.emit(.{ .int_cmp = .lt });
            const j_not_l = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .load_local = lm });
            if (i > 0) {
                try self.emit(.{ .push = iv });
                try self.emit(.int_add);
            }
            try self.emit(.{ .seq_index = lrd });
            const j_done1 = try self.emit_jump(.{ .jump = 0 });
            self.patch_jump(j_not_l);
            try self.emit(.{ .push = iv });
            try self.emit(.{ .load_local = tl });
            try self.emit(.{ .int_cmp = .lt });
            const j_zero = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .load_local = rm });
            try self.emit(.{ .push = iv });
            try self.emit(.{ .load_local = ll });
            try self.emit(.int_sub);
            try self.emit(.int_add);
            try self.emit(.{ .seq_index = rrd });
            const j_done2 = try self.emit_jump(.{ .jump = 0 });
            self.patch_jump(j_zero);
            try self.emit(.{ .push = zero_v });
            self.patch_jump(j_done1);
            self.patch_jump(j_done2);
        }
        try self.emit_pop_write_seq_slots(dst_sq, tl, patch);
    }

    fn assign_seq_subseq(
        self: *ExtCompiler,
        pl: Place,
        dst_id: u32,
        rhs: Term,
        xs: []const ast.NodeId,
        patch: bool,
    ) Err!void {
        assert(xs.len == 3);
        assert(dst_id < self.tables.sequences.items.len);
        const src_pl = (try self.resolve_place(rhs.with(xs[0]))) orelse return error.Bail;
        if (!try self.seq_elems_match(src_pl, pl)) return error.Bail;
        const src_id = self.tables.find_seq(src_pl.off) orelse return error.Bail;
        if (try self.ctx.eval_const(rhs.with(xs[1]))) |mv| {
            if (self.ctx.env.pool.tag(mv) != .int_v) return error.Bail;
            const m = self.ctx.env.pool.int_of(mv);
            if (try self.ctx.eval_const(rhs.with(xs[2]))) |nv| {
                if (self.ctx.env.pool.tag(nv) != .int_v) return error.Bail;
                return self.assign_seq_subseq_const(
                    src_pl,
                    src_id,
                    dst_id,
                    m,
                    self.ctx.env.pool.int_of(nv),
                    patch,
                );
            }
            const hi_t = try self.ctx.expand(rhs.with(xs[2]));
            const hi_n = self.ctx.expr(hi_t);
            if (m == 2 and hi_n == .apply and hi_n.apply.module_alias == none and
                std.mem.eql(u8, self.ctx.env.strings.get(hi_n.apply.op_name), "Len"))
            {
                const la = self.ctx.args(hi_n.apply.args);
                if (la.len == 1) {
                    if (try self.resolve_place(hi_t.with(la[0]))) |lpl| {
                        if (lpl.off == src_pl.off and lpl.source == src_pl.source) {
                            const lrd: ir.SequenceRead = .{
                                .layout = src_id,
                                .source = src_pl.source,
                            };
                            try self.emit(.{ .seq_len = lrd });
                            try self.emit(.{ .push = 0 });
                            try self.emit(.{ .int_cmp = .eq });
                            const j_ne = try self.emit_jump(.{ .jump_if_false = 0 });
                            try self.emit_seq_empty(dst_id, patch);
                            const j_end = try self.emit_jump(.{ .jump = 0 });
                            self.patch_jump(j_ne);
                            try self.emit(.{ .seq_tail = .{
                                .from = lrd,
                                .to = dst_id,
                                .patch = patch,
                            } });
                            self.patch_jump(j_end);
                            return;
                        }
                    }
                }
            }
        }
        return self.assign_seq_subseq_dyn(
            src_pl,
            src_id,
            dst_id,
            rhs.with(xs[1]),
            rhs.with(xs[2]),
            patch,
        );
    }

    fn is_empty_tuple_term(self: *const ExtCompiler, t: Term) bool {
        assert(t.node < self.ctx.store.nodes.items.len);
        const n = self.ctx.expr(t);
        assert(t.env < self.ctx.env.cells.items.len);
        return n == .op and n.op.kind == .tuple and self.ctx.args(n.op.args).len == 0;
    }

    fn assign_seq_cat(
        self: *ExtCompiler,
        pl: Place,
        dst_id: u32,
        rhs: Term,
        xs: []const ast.NodeId,
        patch: bool,
    ) Err!void {
        assert(xs.len == 2);
        assert(dst_id < self.tables.sequences.items.len);
        const lt = try self.ctx.expand(rhs.with(xs[0]));
        const rt = try self.ctx.expand(rhs.with(xs[1]));
        const rn = self.ctx.expr(rt);
        if (rn == .op and rn.op.kind == .tuple) {
            const items = self.ctx.args(rn.op.args);
            if (items.len > 0) {
                if (try self.resolve_place(lt)) |src_pl| {
                    if (!try self.seq_elems_match(src_pl, pl)) return error.Bail;
                    const src_id = self.tables.find_seq(src_pl.off) orelse return error.Bail;
                    const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
                    const ek = try self.val_kind_of_dom(sdom.elem);
                    for (items, 0..) |item, i| {
                        const got = try self.compile_expr(rt.with(item), ek);
                        try self.emit_coerce_kind(got, ek);
                        const from: ir.SequenceRead = if (i == 0)
                            .{ .layout = src_id, .source = src_pl.source }
                        else
                            .{ .layout = dst_id, .source = .next };
                        try self.emit(.{ .seq_append = .{
                            .from = from,
                            .to = dst_id,
                            .patch = if (i == 0) patch else true,
                        } });
                    }
                    return;
                }
            }
        }
        if (try self.parse_seq_slice_arg(pl, lt)) |la| {
            if (try self.parse_seq_slice_arg(pl, rt)) |ra| {
                return self.assign_seq_cat_slices(dst_id, la, ra, patch);
            }
        }
        return error.Bail;
    }

    fn strip_empty_seq_cat(self: *const ExtCompiler, rhs0: Term) Err!Term {
        assert(rhs0.node < self.ctx.store.nodes.items.len);
        var rhs = rhs0;
        for (0..8) |_| {
            const cur_n = self.ctx.expr(rhs);
            if (cur_n == .op and cur_n.op.kind == .seq_cat) {
                const cxs = self.ctx.args(cur_n.op.args);
                if (cxs.len == 2) {
                    const lt = try self.ctx.expand(rhs.with(cxs[0]));
                    const rt = try self.ctx.expand(rhs.with(cxs[1]));
                    if (self.is_empty_tuple_term(rt)) {
                        rhs = lt;
                        continue;
                    }
                    if (self.is_empty_tuple_term(lt)) {
                        rhs = rt;
                        continue;
                    }
                }
            }
            break;
        }
        assert(rhs.env < self.ctx.env.cells.items.len);
        return rhs;
    }

    fn assign_sequence(self: *ExtCompiler, pl: Place, rhs0: Term, patch: bool) Err!void {
        const dst_id = self.tables.find_seq(pl.off) orelse return error.Bail;
        assert(dst_id < self.tables.sequences.items.len);
        assert(pl.dom < self.pool.nodes.items.len);
        const rhs = try self.strip_empty_seq_cat(rhs0);
        const n = self.ctx.expr(rhs);
        if (n == .op and n.op.kind == .tuple) {
            return self.assign_seq_tuple(pl, dst_id, rhs, self.ctx.args(n.op.args), patch);
        }
        if (n == .fcn_def) {
            return self.assign_seq_fcn_def(pl, dst_id, rhs, n.fcn_def, patch);
        }
        if (n == .except) {
            return self.assign_seq_except(pl, dst_id, rhs, n.except, patch);
        }
        if (n == .op and n.op.kind == .seq_cat) {
            return self.assign_seq_cat(pl, dst_id, rhs, self.ctx.args(n.op.args), patch);
        }
        if (n == .apply and n.apply.module_alias == none) {
            const nm = self.ctx.env.strings.get(n.apply.op_name);
            const xs = self.ctx.args(n.apply.args);
            if (std.mem.eql(u8, nm, "SubSeq") and xs.len == 3) {
                return self.assign_seq_subseq(pl, dst_id, rhs, xs, patch);
            }
            if (std.mem.eql(u8, nm, "Tail") and xs.len == 1) {
                const src_pl = (try self.resolve_place(rhs.with(xs[0]))) orelse return error.Bail;
                if (!try self.seq_elems_match(src_pl, pl)) return error.Bail;
                const src_id = self.tables.find_seq(src_pl.off) orelse return error.Bail;
                try self.emit(.{ .seq_tail = .{
                    .from = .{ .layout = src_id, .source = src_pl.source },
                    .to = dst_id,
                    .patch = patch,
                } });
                return;
            }
            if (std.mem.eql(u8, nm, "Append") and xs.len == 2) {
                const src_pl = (try self.resolve_place(rhs.with(xs[0]))) orelse return error.Bail;
                if (!try self.seq_elems_match(src_pl, pl)) return error.Bail;
                const src_id = self.tables.find_seq(src_pl.off) orelse return error.Bail;
                const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
                const ek = try self.val_kind_of_dom(sdom.elem);
                const got = try self.compile_expr(rhs.with(xs[1]), ek);
                try self.emit_coerce_kind(got, ek);
                try self.emit(.{ .seq_append = .{
                    .from = .{ .layout = src_id, .source = src_pl.source },
                    .to = dst_id,
                    .patch = patch,
                } });
                return;
            }
        }
        if (try self.resolve_place(rhs)) |src_pl| {
            if (!try self.seq_elems_match(src_pl, pl)) return error.Bail;
            const src_id = self.tables.find_seq(src_pl.off) orelse return error.Bail;
            if (patch and src_id == dst_id and src_pl.source == .current) return;
            try self.emit(.{ .seq_copy = .{
                .from = .{ .layout = src_id, .source = src_pl.source },
                .to = dst_id,
                .patch = patch,
            } });
            return;
        }
        return error.Bail;
    }

    fn assign_seq_fcn_def(
        self: *ExtCompiler,
        pl: Place,
        dst_id: u32,
        rhs: Term,
        fd: @FieldType(ast.Expr, "fcn_def"),
        patch: bool,
    ) Err!void {
        assert(dst_id < self.tables.sequences.items.len);
        assert(pl.dom < self.pool.nodes.items.len);
        const bs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, fd.bounds);
        if (bs.len != 1 or bs[0].is_tuple or bs[0].names.len != 1) return error.Bail;
        const dom_v = (try self.ctx.eval_const(rhs.with(bs[0].set_node))) orelse return error.Bail;
        const seq_len = (try DomPool.fcn_set_seq_len(self.ctx, dom_v)) orelse return error.Bail;
        const sq = self.tables.sequences.items[dst_id];
        if (seq_len > sq.capacity) return error.Bail;
        const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
        const ek = try self.val_kind_of_dom(sdom.elem);
        try self.emit(.{ .push = seq_len });
        try self.emit(if (patch) .{ .patch_field = sq.len } else .{ .assign_field = sq.len });
        const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
        for (0..sq.capacity) |i| {
            var ef = sq.first;
            ef.offset = @intCast(@as(u32, sq.first.offset) + @as(u32, @intCast(i)) * stride);
            if (i < seq_len) {
                const kv = self.ctx.env.pool.mk_int(@intCast(i + 1)) catch |err|
                    return map_eval_err(err);
                const bt = try self.ctx.bind_bound(rhs, bs[0], kv);
                const got = try self.compile_expr(bt.with(fd.body), ek);
                try self.emit_coerce_kind(got, ek);
            } else {
                ef.int_base = null;
                ef.max_code = ir.mask64(ef.width);
                try self.emit(.{ .push = 0 });
            }
            try self.emit(if (patch) .{ .patch_field = ef } else .{ .assign_field = ef });
        }
        assert(seq_len <= sq.capacity);
    }

    fn emit_seq_patch_at_idx(
        self: *ExtCompiler,
        dst_id: u32,
        idx_slot: u4,
        val_slot: u4,
    ) Err!void {
        assert(dst_id < self.tables.sequences.items.len);
        assert(idx_slot != val_slot);
        const sq = self.tables.sequences.items[dst_id];
        const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
        var done_jmps: [64]u32 = undefined;
        if (sq.capacity > done_jmps.len) return error.Bail;
        for (0..sq.capacity) |i| {
            try self.emit(.{ .load_local = idx_slot });
            try self.emit(.{ .push = ir.int_value(@intCast(i + 1)) });
            try self.emit(.eq);
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            var ef = sq.first;
            ef.offset = @intCast(@as(u32, sq.first.offset) + @as(u32, @intCast(i)) * stride);
            try self.emit(.{ .load_local = val_slot });
            try self.emit(.{ .patch_field = ef });
            done_jmps[i] = try self.emit_jump(.{ .jump = 0 });
            self.patch_jump(skip);
        }
        for (done_jmps[0..sq.capacity]) |dj| self.patch_jump(dj);
    }

    fn assign_seq_except(
        self: *ExtCompiler,
        pl: Place,
        dst_id: u32,
        rhs: Term,
        ex: @FieldType(ast.Expr, "except"),
        patch: bool,
    ) Err!void {
        assert(dst_id < self.tables.sequences.items.len);
        assert(pl.dom < self.pool.nodes.items.len);
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.ctx.store.except_updates,
            ex.updates,
        );
        if (upds.len != 1) return error.Bail;
        const path = ast.AstStore.get_slice(
            ast.ExceptPathElem,
            &self.ctx.store.except_paths,
            upds[0].path,
        );
        if (path.len != 1 or path[0].is_field) return error.Bail;
        if (try self.has_at_in_term(rhs.with(upds[0].value))) return error.Bail;
        const base_t = try self.ctx.expand(rhs.with(ex.base));
        const base_n = self.ctx.expr(base_t);
        if (base_n == .fcn_def) {
            try self.assign_seq_fcn_def(pl, dst_id, base_t, base_n.fcn_def, patch);
        } else if (try self.resolve_place(base_t)) |src_pl| {
            if (!try self.seq_elems_match(src_pl, pl)) return error.Bail;
            const src_id = self.tables.find_seq(src_pl.off) orelse return error.Bail;
            try self.emit(.{ .seq_copy = .{
                .from = .{ .layout = src_id, .source = src_pl.source },
                .to = dst_id,
                .patch = patch,
            } });
        } else return error.Bail;
        if (self.next_local >= 14) return error.Bail;
        const idx_slot = self.next_local;
        const val_slot = self.next_local + 1;
        self.next_local += 2;
        defer self.next_local -= 2;
        try self.compile_int_expr(rhs.with(path[0].key_node));
        try self.emit(.{ .store_local = idx_slot });
        try self.emit(.{ .load_local = idx_slot });
        try self.emit(.{ .push = ir.int_value(1) });
        try self.emit(.{ .int_cmp = .ge });
        const j_lo = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .load_local = idx_slot });
        try self.emit(.{ .seq_len = .{ .layout = dst_id, .source = .next } });
        try self.emit(.{ .int_cmp = .le });
        const j_hi = try self.emit_jump(.{ .jump_if_false = 0 });
        const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
        const ek = try self.val_kind_of_dom(sdom.elem);
        const got = try self.compile_expr(rhs.with(upds[0].value), ek);
        try self.emit_coerce_kind(got, ek);
        try self.emit(.{ .store_local = val_slot });
        try self.emit_seq_patch_at_idx(dst_id, idx_slot, val_slot);
        self.patch_jump(j_lo);
        self.patch_jump(j_hi);
    }

    fn assign_wide_subset(
        self: *ExtCompiler,
        pl: Place,
        elems: []const Id,
        rhs: Term,
        patch: bool,
    ) Err!void {
        const n = self.ctx.expr(rhs);
        assert(elems.len > 64 and elems.len <= max_subset_elems);
        if (n != .op or n.op.kind != .cup) return error.Bail;
        const xs = self.ctx.args(n.op.args);
        if (xs.len != 2) return error.Bail;
        const base_pl = (try self.resolve_place(rhs.with(xs[0]))) orelse return error.Bail;
        if (base_pl.dom != pl.dom or base_pl.off != pl.off) return error.Bail;
        if (!patch) try self.emit(.{ .unchanged = self.dom_mask(pl.off, @intCast(elems.len)) });
        const add_t = try self.ctx.expand(rhs.with(xs[1]));
        const an = self.ctx.expr(add_t);
        if (an != .op or an.op.kind != .set_enum) return error.Bail;
        const items = self.ctx.args(an.op.args);
        for (items) |item_node| {
            const it_t = try self.ctx.expand(add_t.with(item_node));
            if (try self.ctx.eval_const(it_t)) |cv| {
                const idx = (try self.ctx.find_val(elems, cv)) orelse return error.Bail;
                try self.emit(.{ .patch_bit_set = pl.off + @as(u16, @intCast(idx)) });
            } else {
                const in_expr = self.ctx.expr(it_t);
                if (in_expr != .record) return error.Bail;
                try self.compile_dyn_record_wide(it_t, in_expr.record, elems, pl.off);
            }
        }
        assert(items.len > 0);
    }

    // ---------------------------------------------------------------------
    // Invariants, Constraints, Implied Inits & Actions
    // ---------------------------------------------------------------------

    fn compile_pred_list(
        self: *ExtCompiler,
        preds: []const eval.Pred,
        out_invs: ?*std.ArrayList(gpu_ir.GpuInvariant),
        out_ranges: ?*std.ArrayList(ir.Range),
    ) Err!void {
        assert(out_invs != null or out_ranges != null);
        for (preds) |pred| {
            var terms: std.ArrayList(Term) = .empty;
            defer terms.deinit(self.ctx.gpa);
            try self.ctx.flatten_conj(.{ .node = pred.node, .env = pred.env }, &terms);
            for (terms.items) |tm| {
                if (try self.is_tautology_type_conj(tm)) continue;
                self.begin_tape();
                try self.compile_bool_expr(tm);
                const rg = self.end_tape();
                if (out_invs) |oi| {
                    const ops = self.ops.items[rg.start..][0..rg.len];
                    const fast = try self.try_fold_fast_pred(ops);
                    if (vars_trusted(self.vars) and !tape_may_error(ops) and
                        fast != null and fast.? == .constant and fast.?.constant)
                    {
                        self.ops.shrinkRetainingCapacity(rg.start);
                        continue;
                    }
                    const nm = if (pred.name == none)
                        "Invariant"
                    else
                        try self.ctx.gpa.dupe(u8, self.ctx.env.strings.get(pred.name));
                    try oi.append(self.ctx.gpa, .{ .name = nm, .ops = rg, .fast = fast });
                }
                if (out_ranges) |orr| try orr.append(self.ctx.gpa, rg);
            }
        }
        assert(self.ops.items.len < max_work);
    }

    fn enumerate_or_bail(self: *const ExtCompiler, set_v: Id, limit: u32) Err!?[]const Id {
        assert(set_v != none);
        assert(limit > 0 and limit <= max_items);
        return self.ctx.enumerate_set(set_v, limit) catch |err| switch (err) {
            error.Bail => null,
            error.OutOfMemory => error.OutOfMemory,
        };
    }

    fn all_vals_in_set(
        self: *const ExtCompiler,
        items: []const Id,
        set_v: Id,
        limit: u32,
    ) Err!bool {
        assert(set_v != none);
        assert(limit > 0 and limit <= max_items);
        assert(items.len <= max_items);
        const es = (try self.enumerate_or_bail(set_v, limit)) orelse return false;
        for (items) |x| {
            const found = self.ctx.find_val(es, x) catch |err| switch (err) {
                error.Bail => return false,
                error.OutOfMemory => return error.OutOfMemory,
            };
            if (found == null) return false;
        }
        return true;
    }

    fn int_range_in_set(self: *const ExtCompiler, lo: i64, hi: i64, set_v: Id) Err!bool {
        assert(lo <= hi);
        assert(set_v != none);
        const span: i128 = @as(i128, hi) - @as(i128, lo) + 1;
        if (span > max_items) return false;
        const es = (try self.enumerate_or_bail(set_v, max_items)) orelse return false;
        const p = &self.ctx.env.pool;
        var v: i64 = lo;
        while (true) {
            var found = false;
            for (es) |x| {
                if (p.tag(x) == .int_v and p.get(x).i == v) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
            if (v == hi) break;
            v += 1;
        }
        return true;
    }

    fn fcn_keys_match(self: *const ExtCompiler, expected: []const Id, dom_set: Id) Err!bool {
        assert(expected.len > 0);
        assert(dom_set != none);
        const keys = (try self.enumerate_or_bail(dom_set, max_items)) orelse return false;
        if (keys.len != expected.len) return false;
        for (expected) |kb| {
            const found = self.ctx.find_val(keys, kb) catch |err| switch (err) {
                error.Bail => return false,
                error.OutOfMemory => return error.OutOfMemory,
            };
            if (found == null) return false;
        }
        return true;
    }

    /// Proves every value representable in `root_dom` is a member of `root_set`.
    /// Returns `false` whenever inclusion cannot be proved (or on any non-exact domain).
    fn dom_included_in_set(self: *const ExtCompiler, root_dom: DomId, root_set: Id) Err!bool {
        assert(root_dom < self.pool.nodes.items.len);
        assert(root_set != none);
        const Pair = struct { dom: DomId, set_v: Id };
        var stack: [64]Pair = undefined;
        var sp: usize = 1;
        stack[0] = .{ .dom = root_dom, .set_v = root_set };
        const p = &self.ctx.env.pool;
        while (sp > 0) {
            sp -= 1;
            const cur = stack[sp];
            const node = self.pool.nodes.items[cur.dom];
            const se = p.get(cur.set_v);
            switch (node.kind) {
                .boolean => {
                    const es = (try self.enumerate_or_bail(cur.set_v, max_items)) orelse
                        return false;
                    var has_f = false;
                    var has_t = false;
                    for (es) |x| if (p.tag(x) == .bool_v) {
                        if (p.get(x).i == 0) has_f = true else has_t = true;
                    };
                    if (!has_f or !has_t) return false;
                },
                .integer => |r| {
                    assert(r.lo <= r.hi);
                    switch (se.tag) {
                        .inf_int => {},
                        .inf_nat => if (r.lo < 0) return false,
                        .interval => if (r.lo < se.i or r.hi > p.interval_hi(cur.set_v))
                            return false,
                        else => if (!try self.int_range_in_set(r.lo, r.hi, cur.set_v))
                            return false,
                    }
                },
                .function => |f| {
                    if (se.tag != .fcn_set or sp >= stack.len) return false;
                    if (!try self.fcn_keys_match(f.keys, se.a)) return false;
                    stack[sp] = .{ .dom = f.elem, .set_v = se.b };
                    sp += 1;
                },
                .record => |fields| {
                    if (se.tag != .rec_set or se.n != fields.len) return false;
                    for (fields, 0..) |rf, i| {
                        if (p.kid(cur.set_v, @intCast(i)) != rf.name) return false;
                        if (sp >= stack.len) return false;
                        const fv = p.kid(cur.set_v, @intCast(se.n + i));
                        stack[sp] = .{ .dom = rf.dom, .set_v = fv };
                        sp += 1;
                    }
                },
                .enumeration => |xs| {
                    if (!try self.all_vals_in_set(xs, cur.set_v, max_items)) return false;
                },
                .subset => |xs| {
                    if (se.tag != .subset) return false;
                    if (!try self.all_vals_in_set(xs, se.a, max_subset_elems)) return false;
                },
                .sequence => |sq| {
                    if (se.tag != .seq_set or sp >= stack.len) return false;
                    stack[sp] = .{ .dom = sq.elem, .set_v = se.a };
                    sp += 1;
                },
            }
        }
        return true;
    }

    fn is_tautology_type_conj(self: *ExtCompiler, tm: Term) Err!bool {
        const n = self.ctx.expr(tm);
        assert(tm.node < self.ctx.store.nodes.items.len);
        assert(self.vars.len <= 64);
        if (n != .op or (n.op.kind != .in_set and n.op.kind != .subseteq)) return false;
        const xs = self.ctx.args(n.op.args);
        if (xs.len != 2) return false;
        const lhs = try self.ctx.expand(tm.with(xs[0]));
        const vi = self.ctx.variable_of(lhs) orelse return false;
        const rhs_v = (try self.ctx.eval_const(tm.with(xs[1]))) orelse return false;
        assert(vi < self.vars.len);
        if (self.vars[vi].dom == none or self.vars[vi].speculative) return false;
        if (n.op.kind == .subseteq) {
            const node = self.pool.nodes.items[self.vars[vi].dom];
            if (node.kind != .subset) return false;
            return self.all_vals_in_set(node.kind.subset, rhs_v, max_subset_elems);
        }
        return self.dom_included_in_set(self.vars[vi].dom, rhs_v);
    }

    fn compile_constraints(self: *ExtCompiler) Err!?ir.Range {
        const cs = self.ctx.env.constraints.items;
        if (cs.len == 0) return null;
        assert(cs.len > 0);
        var terms: std.ArrayList(Term) = .empty;
        defer terms.deinit(self.ctx.gpa);
        for (cs) |c| try self.ctx.flatten_conj(.{ .node = c.node, .env = c.env }, &terms);
        self.begin_tape();
        const js = try self.ctx.gpa.create(JuncState);
        js.* = .{ .terms = terms.items, .is_all = true };
        var work: std.ArrayList(ExprTask) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{ .junc = js });
        var lk: ValKind = .boolean;
        while (work.pop()) |tk| try self.run_expr_task(&work, tk, &lk);
        assert(lk == .boolean);
        const rg = self.end_tape();
        const ops = self.ops.items[rg.start..][0..rg.len];
        self.constraints_fast = try self.try_fold_fast_pred(ops);
        return rg;
    }

    // ---------------------------------------------------------------------
    // Leading-Guard Hoisting, Fast Predicates, & Dirty-Variable inv_mask
    // ---------------------------------------------------------------------

    const FoldMatch = struct {
        field: ir.Field,
        mask: u64,
        raw: u64,
        negate: bool = false,
    };

    const FoldVal = union(enum) {
        constant: u64,
        field: ir.Field,
        match: FoldMatch,
        word_mask: gpu_ir.GpuMaskTest,
        intersection: struct { field: ir.Field, mask: u64 },
        limit: ir.FieldLimit,
        relation: ir.FieldRelation,
        membership: ir.FieldMembership,
    };

    const GuardMerge = enum { merged, conflict, unsupported };

    const PredTask = union(enum) {
        slice: struct { start: u32, end: u32 },
        emit_op: gpu_ir.GpuPredOp,
    };

    fn field_code_for_val(f: ir.Field, code: u64) ?u64 {
        assert(f.width <= 64);
        assert(f.max_code <= ir.mask64(f.width));
        if (f.int_base) |base| {
            const signed: i64 = @bitCast(code);
            const dist = signed - base;
            if (dist < 0 or dist > f.max_code) return null;
            return @intCast(dist);
        }
        if (code > f.max_code) return null;
        return code;
    }

    fn fold_gpu_op(self: *const ExtCompiler, op: GpuOp, stack: *[16]FoldVal, sp: *u8) bool {
        assert(sp.* <= stack.len);
        assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
        switch (op) {
            .push => |v| {
                if (sp.* >= stack.len) return false;
                stack[sp.*] = .{ .constant = v };
                sp.* += 1;
            },
            .read_bit => |bit| {
                if (sp.* >= stack.len or bit >= self.total_bits) return false;
                stack[sp.*] = .{ .field = .{ .offset = bit, .width = 1, .max_code = 1 } };
                sp.* += 1;
            },
            .read_field => |rd| {
                if (rd.source != .current or sp.* >= stack.len) return false;
                stack[sp.*] = if (rd.field.width == 0)
                    .{ .constant = if (rd.field.int_base) |b| ir.int_value(b) else 0 }
                else
                    .{ .field = rd.field };
                sp.* += 1;
            },
            .seq_len => |rd| {
                if (rd.source != .current or sp.* >= stack.len) return false;
                var f = self.tables.sequences.items[rd.layout].len;
                f.int_base = 0;
                stack[sp.*] = if (f.width == 0) .{ .constant = 0 } else .{ .field = f };
                sp.* += 1;
            },
            .test_mask_none => |m| {
                if (sp.* >= stack.len) return false;
                stack[sp.*] = .{ .word_mask = .{ .mask = m, .value = gpu_ir.word_zero } };
                sp.* += 1;
            },
            .test_mask_all => |m| {
                if (sp.* >= stack.len) return false;
                stack[sp.*] = .{ .word_mask = .{ .mask = m, .value = m } };
                sp.* += 1;
            },
            .test_mask_any => |m| {
                if (sp.* >= stack.len) return false;
                stack[sp.*] = .{
                    .word_mask = .{ .mask = m, .value = gpu_ir.word_zero, .negate = true },
                };
                sp.* += 1;
            },
            .bool_not => {
                if (sp.* < 1) return false;
                stack[sp.* - 1] = fold_not_val(stack[sp.* - 1]) orelse return false;
            },
            .eq, .int_cmp, .set_inter, .set_bit_test => {
                if (sp.* < 2) return false;
                const res = fold_binary_val(op, stack[sp.* - 2], stack[sp.* - 1]) orelse
                    return false;
                sp.* -= 1;
                stack[sp.* - 1] = res;
            },
            .int_in_range, .int_in_bit_mask, .int_in_slice => {
                if (sp.* < 1) return false;
                stack[sp.* - 1] = self.fold_int_in_op(op, stack[sp.* - 1]) orelse return false;
            },
            else => return false,
        }
        return true;
    }

    fn fold_int_in_op(self: *const ExtCompiler, op: GpuOp, x: FoldVal) ?FoldVal {
        assert(op == .int_in_range or op == .int_in_bit_mask or op == .int_in_slice);
        if (x == .constant) return self.fold_int_in_const(op, x.constant);
        if (x != .field) return null;
        const f = x.field;
        assert(f.width > 0 and f.width <= 64);
        switch (op) {
            .int_in_slice => |r| {
                if (f.width > 6 or f.max_code >= 64) return null;
                var codes: u64 = 0;
                for (self.tables.values.items[r.start..][0..r.len]) |v| {
                    const raw = field_code_for_val(f, v) orelse continue;
                    codes |= @as(u64, 1) << @intCast(raw);
                }
                return .{ .membership = .{ .field = f, .codes = codes } };
            },
            .int_in_bit_mask => |m| {
                const base = f.int_base orelse return null;
                if (f.width > 6 or f.max_code >= 64) return null;
                var codes: u64 = 0;
                for (0..@as(usize, @intCast(f.max_code)) + 1) |c| {
                    const v: i64 = @as(i64, base) + @as(i64, @intCast(c));
                    const d = v - m.base;
                    if (d >= 0 and d < 64 and ((m.mask >> @intCast(d)) & 1) != 0) {
                        codes |= @as(u64, 1) << @intCast(c);
                    }
                }
                return .{ .membership = .{ .field = f, .codes = codes } };
            },
            .int_in_range => |r| {
                const base = f.int_base orelse return null;
                const fhi: i64 = @as(i64, base) + @as(i64, @intCast(f.max_code));
                if (r.lo <= base and r.hi >= fhi) return .{ .constant = 1 };
                if (r.hi < base or r.lo > fhi) return .{ .constant = 0 };
                if (r.lo <= base) {
                    return fold_cmp_val(.le, x, .{ .constant = ir.int_value(r.hi) });
                }
                if (r.hi >= fhi) {
                    return fold_cmp_val(.ge, x, .{ .constant = ir.int_value(r.lo) });
                }
                if (f.width > 6 or f.max_code >= 64) return null;
                var codes: u64 = 0;
                for (0..@as(usize, @intCast(f.max_code)) + 1) |c| {
                    const v: i64 = @as(i64, base) + @as(i64, @intCast(c));
                    if (v >= r.lo and v <= r.hi) codes |= @as(u64, 1) << @intCast(c);
                }
                return .{ .membership = .{ .field = f, .codes = codes } };
            },
            else => unreachable,
        }
    }

    fn fold_int_in_const(self: *const ExtCompiler, op: GpuOp, raw: u64) ?FoldVal {
        assert(op == .int_in_range or op == .int_in_bit_mask or op == .int_in_slice);
        const iv = std.math.cast(i32, @as(i64, @bitCast(raw))) orelse return null;
        assert(self.tables.values.items.len <= max_work);
        return switch (op) {
            .int_in_range => |r| .{ .constant = @intFromBool(iv >= r.lo and iv <= r.hi) },
            .int_in_bit_mask => |m| blk: {
                const d = @as(i64, iv) - m.base;
                const hit = d >= 0 and d < 64 and ((m.mask >> @intCast(d)) & 1) != 0;
                break :blk .{ .constant = @intFromBool(hit) };
            },
            .int_in_slice => |r| blk: {
                for (self.tables.values.items[r.start..][0..r.len]) |v| {
                    const cv = std.math.cast(i32, @as(i64, @bitCast(v))) orelse return null;
                    if (iv == cv) break :blk .{ .constant = 1 };
                }
                break :blk .{ .constant = 0 };
            },
            else => unreachable,
        };
    }

    fn fold_not_val(x: FoldVal) ?FoldVal {
        assert(x != .match or (x.match.raw & ~x.match.mask) == 0);
        assert(x != .membership or x.membership.field.max_code < 64);
        switch (x) {
            .constant => |c| return if (c <= 1) .{ .constant = c ^ 1 } else null,
            .word_mask => |wm| {
                var out = wm;
                out.negate = !out.negate;
                return .{ .word_mask = out };
            },
            .relation => |rel| {
                var out = rel;
                out.cmp = switch (rel.cmp) {
                    .eq => .ne,
                    .ne => .eq,
                    .lt => .ge,
                    .le => .gt,
                    .gt => .le,
                    .ge => .lt,
                };
                return .{ .relation = out };
            },
            .membership => |mem| {
                var out = mem;
                out.negate = !out.negate;
                return .{ .membership = out };
            },
            .limit => |lim| {
                var out = lim;
                out.lower = !out.lower;
                return .{ .limit = out };
            },
            .match => |m| {
                if (m.mask == 0) return .{ .constant = @intFromBool(m.negate) };
                var out = m;
                out.negate = !out.negate;
                return .{ .match = out };
            },
            .field => |f| {
                if (f.width == 1 and f.int_base == null) {
                    return .{ .match = .{ .field = f, .mask = 1, .raw = 1, .negate = true } };
                }
                return null;
            },
            else => return null,
        }
    }

    fn fold_binary_val(op: GpuOp, a: FoldVal, b: FoldVal) ?FoldVal {
        assert(op == .eq or op == .int_cmp or op == .set_inter or op == .set_bit_test);
        if (a == .field and b == .field and (op == .eq or op == .int_cmp)) {
            if ((a.field.int_base == null) != (b.field.int_base == null)) return null;
            if (op == .int_cmp and a.field.int_base == null) return null;
            return .{ .relation = .{
                .lhs = a.field,
                .rhs = b.field,
                .cmp = if (op == .eq) .eq else op.int_cmp,
            } };
        }
        if (op == .int_cmp) return fold_cmp_val(op.int_cmp, a, b);
        if (a == .constant and b == .constant) {
            return .{ .constant = switch (op) {
                .eq => @intFromBool(a.constant == b.constant),
                .set_inter => a.constant & b.constant,
                .set_bit_test => |dom| blk: {
                    const sv: i64 = @bitCast(b.constant);
                    const hit = sv >= dom.lo and sv <= dom.hi and
                        (a.constant & (@as(u64, 1) << @intCast(sv - dom.lo))) != 0;
                    break :blk @intFromBool(hit);
                },
                else => unreachable,
            } };
        }
        const c, const x = if (b == .constant) .{ b.constant, a } else blk: {
            if (a != .constant or op == .set_bit_test) return null;
            break :blk .{ a.constant, b };
        };
        assert(x != .constant);
        if (op == .eq and x == .intersection) {
            const f = x.intersection.field;
            const mask = x.intersection.mask;
            if ((c & ~mask) != 0) return .{ .constant = 0 };
            return .{ .match = .{ .field = f, .mask = mask, .raw = c } };
        }
        if (x != .field) return null;
        const f = x.field;
        const mask = ir.mask64(f.width);
        if (op == .eq) {
            const raw = field_code_for_val(f, c) orelse return .{ .constant = 0 };
            return .{ .match = .{ .field = f, .mask = mask, .raw = raw } };
        }
        if (f.int_base != null or f.max_code != mask) return null;
        if (op == .set_inter) return .{ .intersection = .{ .field = f, .mask = c & mask } };
        const dom = op.set_bit_test;
        const sv: i64 = @bitCast(c);
        if (sv < dom.lo or sv > dom.hi) return .{ .constant = 0 };
        const bit = @as(u64, 1) << @intCast(sv - dom.lo);
        if ((bit & mask) == 0) return .{ .constant = 0 };
        return .{ .match = .{ .field = f, .mask = bit, .raw = bit } };
    }

    fn fold_cmp_val(cmp: ir.IntCmp, a: FoldVal, b: FoldVal) ?FoldVal {
        assert(@backingInt(cmp) <= @backingInt(ir.IntCmp.ge));
        if (a == .constant and b == .constant) {
            const la = std.math.cast(i32, @as(i64, @bitCast(a.constant))) orelse return null;
            const lb = std.math.cast(i32, @as(i64, @bitCast(b.constant))) orelse return null;
            const res = switch (cmp) {
                .eq => la == lb,
                .ne => la != lb,
                .lt => la < lb,
                .le => la <= lb,
                .gt => la > lb,
                .ge => la >= lb,
            };
            return .{ .constant = @intFromBool(res) };
        }
        if ((a != .field and b != .field) or (a != .constant and b != .constant)) return null;
        const field = if (a == .field) a.field else b.field;
        const base = field.int_base orelse return null;
        const raw_lim: i64 = @bitCast(if (a == .constant) a.constant else b.constant);
        const lim = std.math.cast(i32, raw_lim) orelse return null;
        if (cmp == .eq or cmp == .ne) {
            const raw = field_code_for_val(field, ir.int_value(lim)) orelse
                return .{ .constant = @intFromBool(cmp == .ne) };
            return .{ .match = .{
                .field = field,
                .mask = ir.mask64(field.width),
                .raw = raw,
                .negate = cmp == .ne,
            } };
        }
        const inclusive, const lower = switch (cmp) {
            .lt => .{ b == .field, a == .field },
            .le => .{ a == .field, a == .field },
            .gt => .{ a == .field, b == .field },
            .ge => .{ b == .field, b == .field },
            else => unreachable,
        };
        const cutoff = @as(i64, lim) - base + @intFromBool(inclusive);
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

    fn fold_val_to_mask_test(kind: WordKind, x: FoldVal) ?gpu_ir.GpuMaskTest {
        assert(@backingInt(kind) <= @backingInt(WordKind.w512));
        const m: FoldMatch = switch (x) {
            .word_mask => |wm| return wm,
            .match => |mm| mm,
            .field => |f| if (f.width == 1 and f.int_base == null)
                .{ .field = f, .mask = 1, .raw = 1 }
            else
                return null,
            else => return null,
        };
        assert((m.raw & ~m.mask) == 0);
        const f = m.field;
        const wm = gpu_ir.word_set_field(kind, gpu_ir.word_zero, f.offset, f.width, m.mask);
        const wv = gpu_ir.word_set_field(kind, gpu_ir.word_zero, f.offset, f.width, m.raw);
        return .{ .mask = wm, .value = wv, .negate = m.negate };
    }

    fn fold_val_to_pred_op(kind: WordKind, x: FoldVal) ?gpu_ir.GpuPredOp {
        assert(@backingInt(kind) <= @backingInt(WordKind.w512));
        assert(x != .membership or x.membership.field.width <= 6);
        switch (x) {
            .constant => |c| return if (c <= 1) .{ .constant = c == 1 } else null,
            .limit => |lim| return .{ .test_ = .{ .limit = lim } },
            .relation => |rel| return .{ .test_ = .{ .relation = rel } },
            .membership => |mem| return .{ .test_ = .{ .membership = mem } },
            else => {
                const mt = fold_val_to_mask_test(kind, x) orelse return null;
                return .{ .test_ = .{ .mask = mt } };
            },
        }
    }

    fn to_compact_guard_val(x: FoldVal) ?ir.CompactGuard {
        assert(x != .limit or x.limit.cutoff <= x.limit.field.max_code);
        assert(x != .membership or x.membership.field.max_code < 64);
        return switch (x) {
            .membership => |m| blk: {
                if (m.field.width == 0 or m.field.width > 6 or m.field.max_code >= 64) {
                    break :blk null;
                }
                const full = ir.mask64(@intCast(m.field.max_code + 1));
                const allowed = if (m.negate) (~m.codes & full) else (m.codes & full);
                break :blk .{
                    .kind = .membership,
                    .off_a = m.field.offset,
                    .width_a = m.field.width,
                    .imm = allowed,
                };
            },
            .limit => |l| blk: {
                if (l.field.width == 0 or l.field.width > 64) break :blk null;
                break :blk .{
                    .kind = if (l.lower) .limit_lt else .limit_ge,
                    .off_a = l.field.offset,
                    .width_a = l.field.width,
                    .imm = l.cutoff,
                };
            },
            .relation => |r| blk: {
                if (r.lhs.width == 0 or r.rhs.width == 0) break :blk null;
                if (!std.meta.eql(r.lhs.int_base, r.rhs.int_base)) break :blk null;
                const k: ir.GuardKind, const swap: bool = switch (r.cmp) {
                    .eq => .{ .rel_eq, false },
                    .ne => .{ .rel_ne, false },
                    .lt => .{ .rel_lt, false },
                    .le => .{ .rel_le, false },
                    .gt => .{ .rel_lt, true },
                    .ge => .{ .rel_le, true },
                };
                const a = if (swap) r.rhs else r.lhs;
                const b = if (swap) r.lhs else r.rhs;
                break :blk .{
                    .kind = k,
                    .off_a = a.offset,
                    .off_b = b.offset,
                    .width_a = a.width,
                    .width_b = b.width,
                };
            },
            else => null,
        };
    }

    fn fold_mask_into_guard(
        kind: WordKind,
        gm: *WordVal,
        gv: *WordVal,
        mt: gpu_ir.GpuMaskTest,
    ) GuardMerge {
        assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, mt.mask, mt.value), mt.value));
        var val = mt.value;
        if (mt.negate) {
            if (gpu_ir.word_popcount(kind, mt.mask, mt.mask) != 1) return .unsupported;
            val = gpu_ir.word_and(kind, gpu_ir.word_not(kind, val), mt.mask);
        }
        const overlap = gpu_ir.word_and(kind, gm.*, mt.mask);
        const cur_ov = gpu_ir.word_and(kind, gv.*, overlap);
        const new_ov = gpu_ir.word_and(kind, val, overlap);
        if (!gpu_ir.word_eql(kind, cur_ov, new_ov)) return .conflict;
        gm.* = gpu_ir.word_or(kind, gm.*, mt.mask);
        gv.* = gpu_ir.word_or(kind, gv.*, val);
        assert(gpu_ir.word_eql(kind, gpu_ir.word_and(kind, gm.*, gv.*), gv.*));
        return .merged;
    }

    fn has_backward_jump_before(ops: []const GpuOp, entry: u32) bool {
        assert(entry <= ops.len);
        assert(ops.len <= max_work);
        for (ops[entry..]) |op| {
            const tgt: ?u32 = switch (op) {
                .jump => |t| t,
                .jump_if_false => |t| t,
                .jump_if_true => |t| t,
                .loop_int => |l| l.end,
                .loop_idx => |l| l.loop.end,
                .loop_set_bit => |l| l.loop.end,
                else => null,
            };
            if (tgt) |t| if (t < entry) return true;
        }
        return false;
    }

    fn try_hoist_one_guard(
        self: *ExtCompiler,
        x: FoldVal,
        gm: *WordVal,
        gv: *WordVal,
        c_start: u32,
    ) Err!GuardMerge {
        assert(c_start <= self.compact_guards.items.len);
        assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
        if (x == .constant) {
            if (x.constant == 0) return .conflict;
            return if (x.constant == 1) .merged else .unsupported;
        }
        if (fold_val_to_mask_test(self.word_kind, x)) |mt| {
            const res = fold_mask_into_guard(self.word_kind, gm, gv, mt);
            if (res != .unsupported) return res;
        }
        if (self.compact_guards.items.len - c_start >= 255) return .unsupported;
        const cg = to_compact_guard_val(x) orelse return .unsupported;
        if (cg.kind == .membership and cg.imm == 0) return .conflict;
        try self.compact_guards.append(self.ctx.gpa, cg);
        return .merged;
    }

    /// Hoists leading pure guards from `act.ops` into `guard_mask`/`guard_val` and
    /// `compact_guards`, advancing `act.entry`. Returns `false` if statically unsatisfiable.
    fn hoist_action_guards(self: *ExtCompiler, act: *gpu_ir.GpuAction) Err!bool {
        const ops = self.ops.items[act.ops.start..][0..act.ops.len];
        assert(ops.len > 0);
        assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
        var stack: [16]FoldVal = undefined;
        var sp: u8 = 0;
        var gm = gpu_ir.word_zero;
        var gv = gpu_ir.word_zero;
        const c_start: u32 = @intCast(self.compact_guards.items.len);
        var entry: u32 = 0;

        for (ops, 0..) |op, i| {
            if (op == .guard_bail_if_false) {
                if (sp != 1) break;
                sp = 0;
                switch (try self.try_hoist_one_guard(stack[0], &gm, &gv, c_start)) {
                    .merged => {
                        entry = @intCast(i + 1);
                        continue;
                    },
                    .conflict => {
                        self.compact_guards.shrinkRetainingCapacity(c_start);
                        return false;
                    },
                    .unsupported => break,
                }
            }
            if (!self.fold_gpu_op(op, &stack, &sp)) break;
        }
        if (entry == 0 or has_backward_jump_before(ops, entry)) {
            self.compact_guards.shrinkRetainingCapacity(c_start);
            return true;
        }
        act.entry = entry;
        act.guard_mask = gm;
        act.guard_val = gv;
        act.has_guard_mask = !gpu_ir.word_eql(self.word_kind, gm, gpu_ir.word_zero);
        act.compact_start = c_start;
        act.compact_len = @intCast(self.compact_guards.items.len - c_start);
        return true;
    }

    fn verify_pred_ops_stack(ops: []const gpu_ir.GpuPredOp) bool {
        assert(ops.len <= 64);
        if (ops.len == 0) return false;
        var depth: i32 = 0;
        for (ops) |op| {
            switch (op) {
                .test_, .constant => depth += 1,
                .not => if (depth < 1) return false,
                .and_, .or_, .implies => {
                    if (depth < 2) return false;
                    depth -= 1;
                },
            }
            if (depth <= 0 or depth > 60) return false;
        }
        assert(depth <= 60);
        return depth == 1;
    }

    fn try_fold_fast_pred(self: *ExtCompiler, tape: []const GpuOp) Err!?gpu_ir.GpuFastPred {
        assert(tape.len <= max_work);
        if (tape.len == 0) return null;
        var work: std.ArrayList(PredTask) = .empty;
        defer work.deinit(self.ctx.gpa);
        var out: std.ArrayList(gpu_ir.GpuPredOp) = .empty;
        defer out.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{ .slice = .{ .start = 0, .end = @intCast(tape.len) } });
        var steps: u32 = 0;
        while (work.pop()) |task| {
            steps += 1;
            if (steps > 256 or out.items.len > 64) return null;
            switch (task) {
                .emit_op => |po| {
                    if (out.items.len >= 64) return null;
                    try out.append(self.ctx.gpa, po);
                },
                .slice => |sl| {
                    if (!try self.step_fold_pred_slice(tape, sl.start, sl.end, &work, &out)) {
                        return null;
                    }
                },
            }
        }
        if (!verify_pred_ops_stack(out.items)) return null;
        assert(out.items.len >= 1 and out.items.len <= 64);
        if (out.items.len == 1) {
            return switch (out.items[0]) {
                .constant => |c| .{ .constant = c },
                .test_ => |t| .{ .test_ = t },
                else => null,
            };
        }
        const start: u32 = @intCast(self.pred_ops.items.len);
        try self.pred_ops.appendSlice(self.ctx.gpa, out.items);
        return .{ .program = .{ .start = start, .len = @intCast(out.items.len) } };
    }

    fn match_pred_junc_tail(
        self: *const ExtCompiler,
        tape: []const GpuOp,
        start: u32,
        end: u32,
        work: *std.ArrayList(PredTask),
    ) Err!bool {
        assert(start < end and end <= tape.len);
        assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
        if (end - start < 4 or tape[end - 1] != .push or tape[end - 2] != .jump or
            tape[end - 2].jump != end or tape[end - 3] != .push) return false;
        const a = tape[end - 3].push;
        const b = tape[end - 1].push;
        if (!((a == 1 and b == 0) or (a == 0 and b == 1))) return false;
        const is_all = a == 1;
        const tgt = end - 1;
        const body_end = end - 3;
        var arms: [64]struct { s: u32, e: u32 } = undefined;
        var n_arms: usize = 0;
        var cur = start;
        for (start..body_end) |idx| {
            const op = tape[idx];
            const hit = if (is_all)
                op == .jump_if_false and op.jump_if_false == tgt
            else
                op == .jump_if_true and op.jump_if_true == tgt;
            if (!hit) continue;
            if (idx == cur or n_arms >= arms.len) return false;
            arms[n_arms] = .{ .s = cur, .e = @intCast(idx) };
            n_arms += 1;
            cur = @intCast(idx + 1);
        }
        if (cur != body_end or n_arms == 0) return false;
        const comb: gpu_ir.GpuPredOp = if (is_all) .and_ else .or_;
        var k = n_arms;
        while (k > 1) {
            k -= 1;
            try work.append(self.ctx.gpa, .{ .emit_op = comb });
            try work.append(self.ctx.gpa, .{ .slice = .{ .start = arms[k].s, .end = arms[k].e } });
        }
        try work.append(self.ctx.gpa, .{ .slice = .{ .start = arms[0].s, .end = arms[0].e } });
        return true;
    }

    fn match_pred_imp_tail(
        self: *const ExtCompiler,
        tape: []const GpuOp,
        start: u32,
        end: u32,
        work: *std.ArrayList(PredTask),
    ) Err!bool {
        assert(start < end and end <= tape.len);
        assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
        if (end - start < 3 or tape[end - 1] != .push or tape[end - 1].push != 1 or
            tape[end - 2] != .jump or tape[end - 2].jump != end) return false;
        const tgt = end - 1;
        var split: ?u32 = null;
        for (start..end - 2) |idx| {
            if (tape[idx] == .jump_if_false and tape[idx].jump_if_false == tgt) {
                if (split != null) return false;
                split = @intCast(idx);
            }
        }
        const sp_idx = split orelse return false;
        if (sp_idx <= start or sp_idx + 1 >= end - 2) return false;
        try work.append(self.ctx.gpa, .{ .emit_op = .implies });
        try work.append(self.ctx.gpa, .{ .slice = .{ .start = sp_idx + 1, .end = end - 2 } });
        try work.append(self.ctx.gpa, .{ .slice = .{ .start = start, .end = sp_idx } });
        return true;
    }

    fn step_fold_pred_slice(
        self: *const ExtCompiler,
        tape: []const GpuOp,
        start: u32,
        end0: u32,
        work: *std.ArrayList(PredTask),
        out: *std.ArrayList(gpu_ir.GpuPredOp),
    ) Err!bool {
        assert(start <= end0 and end0 <= tape.len);
        var end = end0;
        while (end > start and tape[end - 1] == .bool_not) {
            try work.append(self.ctx.gpa, .{ .emit_op = .not });
            end -= 1;
        }
        if (end <= start) return false;
        if (try self.match_pred_junc_tail(tape, start, end, work)) return true;
        if (try self.match_pred_imp_tail(tape, start, end, work)) return true;
        var stack: [16]FoldVal = undefined;
        var sp: u8 = 0;
        for (tape[start..end]) |op| {
            if (!self.fold_gpu_op(op, &stack, &sp)) return false;
        }
        if (sp != 1 or out.items.len >= 64) return false;
        const po = fold_val_to_pred_op(self.word_kind, stack[0]) orelse return false;
        try out.append(self.ctx.gpa, po);
        assert(out.items.len <= 64);
        return true;
    }

    fn field_word_mask(self: *const ExtCompiler, f: ir.Field) WordVal {
        assert(f.width <= 64);
        assert(@as(u32, f.offset) + f.width <= self.total_bits);
        return self.dom_mask(f.offset, f.width);
    }

    fn seq_layout_mask(self: *const ExtCompiler, layout: u32) WordVal {
        assert(layout < self.tables.sequences.items.len);
        const sq = self.tables.sequences.items[layout];
        var m = self.field_word_mask(sq.len);
        const stride: u32 = if (sq.stride == 0) sq.first.width else sq.stride;
        for (0..sq.capacity) |i| {
            const off: u16 = @intCast(@as(u32, sq.first.offset) + @as(u32, @intCast(i)) * stride);
            m = gpu_ir.word_or(self.word_kind, m, self.dom_mask(off, sq.first.width));
        }
        assert(sq.len.offset <= self.total_bits);
        return m;
    }

    fn fcn_layout_mask(self: *const ExtCompiler, layout: u32) WordVal {
        assert(layout < self.tables.functions.items.len);
        const fc = self.tables.functions.items[layout];
        var m = gpu_ir.word_zero;
        const stride: u32 = if (fc.stride == 0) fc.first.width else fc.stride;
        for (0..fc.count) |i| {
            const off: u16 = @intCast(@as(u32, fc.first.offset) + @as(u32, @intCast(i)) * stride);
            m = gpu_ir.word_or(self.word_kind, m, self.dom_mask(off, fc.first.width));
        }
        assert(fc.count > 0);
        return m;
    }

    fn tape_read_bits(self: *const ExtCompiler, ops: []const GpuOp) WordVal {
        assert(ops.len <= max_work);
        assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
        const wk = self.word_kind;
        var reads = gpu_ir.word_zero;
        for (ops) |op| {
            switch (op) {
                .read_bit => |b| reads = gpu_ir.word_set_bit(wk, reads, b),
                .read_field => |rd| {
                    if (rd.source != .current) return self.state_mask;
                    reads = gpu_ir.word_or(wk, reads, self.field_word_mask(rd.field));
                },
                .pop_count => |m| reads = gpu_ir.word_or(wk, reads, m),
                .pop_rule => |r| {
                    reads = gpu_ir.word_set_bit(wk, reads, r.self_bit);
                    reads = gpu_ir.word_or(wk, reads, r.nbr_mask);
                },
                .test_mask_any, .test_mask_all, .test_mask_none => |m| {
                    reads = gpu_ir.word_or(wk, reads, m);
                },
                .seq_len => |rd| {
                    if (rd.source != .current) return self.state_mask;
                    const sq = self.tables.sequences.items[rd.layout];
                    reads = gpu_ir.word_or(wk, reads, self.field_word_mask(sq.len));
                },
                .seq_head, .seq_index => |rd| {
                    if (rd.source != .current) return self.state_mask;
                    reads = gpu_ir.word_or(wk, reads, self.seq_layout_mask(rd.layout));
                },
                .fcn_index => |rd| {
                    if (rd.source != .current) return self.state_mask;
                    reads = gpu_ir.word_or(wk, reads, self.fcn_layout_mask(rd.layout));
                },
                .host_eval_scalar => |rid| {
                    const reg = self.host_regions.items[rid];
                    if (reg.reads_primed) return self.state_mask;
                    reads = gpu_ir.word_or(wk, reads, reg.read_word_mask);
                },
                .bool_pop_grid, .read_next_bit, .unchanged, .copy_unchanged, .host_write_place => {
                    return self.state_mask;
                },
                else => {},
            }
        }
        return reads;
    }

    fn tape_may_error(ops: []const GpuOp) bool {
        assert(ops.len <= max_work);
        for (ops) |op| {
            switch (op) {
                .bail,
                .int_div_floor,
                .int_mod,
                .set_add_int,
                .set_rem_int,
                .seq_head,
                .seq_index,
                .fcn_index,
                .lut_lookup,
                .host_eval_scalar,
                .host_write_place,
                => return true,
                else => {},
            }
        }
        assert(ops.len == 0 or ops[0] != .bail);
        return false;
    }

    fn tape_write_bits(self: *const ExtCompiler, ops: []const GpuOp) WordVal {
        assert(ops.len <= max_work);
        assert(self.total_bits < gpu_ir.kind_bits(self.word_kind));
        const wk = self.word_kind;
        var writes = gpu_ir.word_zero;
        for (ops) |op| {
            switch (op) {
                .assign_field, .patch_field => |f| {
                    writes = gpu_ir.word_or(wk, writes, self.field_word_mask(f));
                },
                .or_bit, .clear_bit, .patch_bit_set, .patch_bit_clear => |b| {
                    writes = gpu_ir.word_set_bit(wk, writes, b);
                },
                .write_zero_mask => |m| writes = gpu_ir.word_or(wk, writes, m),
                .seq_tail, .seq_append, .seq_copy => |w| {
                    writes = gpu_ir.word_or(wk, writes, self.seq_layout_mask(w.to));
                },
                .except_update => |layout| {
                    writes = gpu_ir.word_or(wk, writes, self.fcn_layout_mask(layout));
                },
                .host_write_place => |rid| {
                    const reg = self.host_regions.items[rid];
                    if (reg.target_bits == 0) return self.state_mask;
                    const hm = self.dom_mask(reg.target_off, reg.target_bits);
                    writes = gpu_ir.word_or(wk, writes, hm);
                },
                .patch_bit_set_dyn, .bool_pop_grid => return self.state_mask,
                else => {},
            }
        }
        return writes;
    }

    fn compute_action_inv_masks(self: *ExtCompiler, invs: []gpu_ir.GpuInvariant) Err!void {
        const wk = self.word_kind;
        const n_roots = self.ctx.env.actions.items.len;
        assert(n_roots > 0);
        assert(self.actions.items.len > 0);
        for (invs) |*inv| {
            const ops = self.ops.items[inv.ops.start..][0..inv.ops.len];
            inv.read_mask = self.tape_read_bits(ops);
            inv.has_read_mask = true;
            inv.may_error = tape_may_error(ops) or
                gpu_ir.word_eql(wk, inv.read_mask, gpu_ir.word_zero);
        }
        const root_writes = try self.ctx.gpa.alloc(WordVal, n_roots);
        @memset(root_writes, gpu_ir.word_zero);
        for (self.actions.items) |*act| {
            const ops = self.ops.items[act.ops.start..][0..act.ops.len];
            const wb = self.tape_write_bits(ops);
            act.write_mask = wb;
            act.has_write_mask = true;
            if (act.action_id < n_roots) {
                root_writes[act.action_id] = gpu_ir.word_or(wk, root_writes[act.action_id], wb);
            }
            if (invs.len == 0) {
                act.inv_mask = 0;
            } else if (invs.len <= 64) {
                var mask: u64 = 0;
                for (invs, 0..) |inv, idx| {
                    const dirty = inv.may_error or !gpu_ir.word_eql(
                        wk,
                        gpu_ir.word_and(wk, inv.read_mask, wb),
                        gpu_ir.word_zero,
                    );
                    if (dirty) mask |= @as(u64, 1) << @intCast(idx);
                }
                act.inv_mask = mask;
            } else {
                act.inv_mask = gpu_ir.all_invariants;
            }
        }
        if (invs.len == 0) return;
        const ranges = try self.ctx.gpa.alloc(ir.Range, n_roots);
        var idxs: std.ArrayList(u32) = .empty;
        for (root_writes, ranges) |rw, *dst| {
            const start: u32 = @intCast(idxs.items.len);
            for (invs, 0..) |inv, ii| {
                const dirty = inv.may_error or !gpu_ir.word_eql(
                    wk,
                    gpu_ir.word_and(wk, inv.read_mask, rw),
                    gpu_ir.word_zero,
                );
                if (dirty) try idxs.append(self.ctx.gpa, @intCast(ii));
            }
            dst.* = .{ .start = start, .len = @intCast(idxs.items.len - start) };
        }
        self.action_inv_indices = ranges;
        self.inv_indices = idxs.items;
    }
};

fn extract_record_field(p: *const value.ValuePool, rec_val: Id, fname: ast.StrId) Err!Id {
    assert(rec_val != none);
    if (p.tag(rec_val) != .record) return error.Bail;
    const re = p.get(rec_val);
    assert(re.n > 0);
    for (0..re.n) |k| {
        if (p.kid(rec_val, @intCast(k)) == fname) return p.kid(rec_val, @intCast(re.n + k));
    }
    return error.Bail;
}

fn infer_slice_val_kind(gpa: Allocator, p: *value.ValuePool, vals: []const Id) Err!ValKind {
    assert(vals.len > 0);
    var all_int = true;
    var all_bool = true;
    var lo: i32 = std.math.maxInt(i32);
    var hi: i32 = std.math.minInt(i32);
    for (vals) |v| {
        const tg = p.tag(v);
        if (tg != .int_v) all_int = false else {
            const iv = std.math.cast(i32, p.int_of(v)) orelse return error.Bail;
            lo = @min(lo, iv);
            hi = @max(hi, iv);
        }
        if (tg != .bool_v) all_bool = false;
    }
    if (all_bool) return .boolean;
    if (all_int) return .{ .int = .{ .lo = lo, .hi = hi } };
    // Collect unique enum values preserving first-seen order
    var uniq: std.ArrayList(Id) = .empty;
    for (vals) |v| {
        var dup = false;
        for (uniq.items) |u| {
            if (p.value_eq(u, v) catch |err| return map_eval_err(err)) {
                dup = true;
                break;
            }
        }
        if (!dup) try uniq.append(gpa, v);
    }
    assert(uniq.items.len > 0);
    return .{ .enum_vals = uniq.items };
}

fn val_kind_card(vk: ValKind) ?u32 {
    assert(@sizeOf(ValKind) <= 32);
    const c: ?u32 = switch (vk) {
        .boolean => 2,
        .int => |r| blk: {
            const span = @as(i64, r.hi) - @as(i64, r.lo) + 1;
            if (span <= 0 or span > max_lut_prod) break :blk null;
            break :blk @intCast(span);
        },
        .enum_vals => |xs| if (xs.len > 0 and xs.len <= max_lut_prod) @intCast(xs.len) else null,
        .narrow_set => null,
    };
    assert(c == null or c.? > 0);
    return c;
}

fn append_u16(gpa: Allocator, src: []const u16, extra: u16) Allocator.Error![]const u16 {
    assert(src.len < 64);
    const out = try gpa.alloc(u16, src.len + 1);
    @memcpy(out[0..src.len], src);
    out[src.len] = extra;
    assert(out.len == src.len + 1);
    return out;
}

// =========================================================================
// Public Entry Point: `try_lower_extended`
// =========================================================================

fn check_eligible(env: *const eval.ModelEnv, allow_sym: bool, diag: *LowerDiag) bool {
    assert(env.frozen);
    assert(env.root_module < env.store.modules.items.len);
    if (env.var_count() == 0) {
        diag.reason = "model has no state variables";
        return false;
    }
    if (env.var_count() > 64) {
        diag.reason = "more than 64 state variables exceeds GPU bit-packed limit";
        return false;
    }
    if (env.init_preds.items.len == 0 or env.actions.items.len == 0) {
        diag.reason = "missing Init or Next predicate";
        return false;
    }
    if (env.live_props.items.len != 0) {
        diag.reason = "liveness properties require CPU evaluator";
        return false;
    }
    if (env.any_shadowed_ops != 0) {
        diag.reason = "shadowed operator requires CPU evaluator";
        return false;
    }
    if (env.cfg.postconditions.items.len != 0 or env.cfg.possible.items.len != 0 or
        env.action_constraints.items.len != 0 or env.postconditions.items.len != 0 or
        env.possible.items.len != 0 or env.rl_reward != null)
    {
        diag.reason = "action constraints or postconditions require CPU evaluator";
        return false;
    }
    if (env.view != null) {
        diag.reason = if (env.symmetry != null)
            "SYMMETRY + VIEW need the default engine"
        else
            "VIEW needs the default engine";
        return false;
    }
    if (env.symmetry != null and !allow_sym) {
        diag.reason = "extended GPU lowerer does not yet lower composite symmetry/view";
        return false;
    }
    return true;
}

fn static_ast_eligible(ctx: ExtCtx, diag: *LowerDiag) Err!bool {
    const env = ctx.env;
    assert(env.frozen);
    assert(env.actions.items.len > 0);
    var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer seen.deinit(ctx.gpa);
    if (!try static_ast_check_list(ctx, env.actions.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.invariants.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.constraints.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.implied_inits.items, false, &seen, diag)) return false;
    if (!try static_ast_check_list(ctx, env.implied_actions.items, true, &seen, diag)) return false;
    return true;
}

fn is_blocked_gpu_op(kind: ast.OpKind, allow_box: bool) bool {
    assert(@backingInt(kind) <= 255);
    const blocked = switch (kind) {
        .enabled,
        .cdot,
        .always,
        .eventually,
        .leads_to,
        .wf,
        .sf,
        .guarantee,
        .angle_act,
        => true,
        .box_act => !allow_box,
        else => false,
    };
    assert(!blocked or kind != .eq);
    return blocked;
}

fn static_ast_check_list(
    ctx: ExtCtx,
    preds: anytype,
    allow_box: bool,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    diag: *LowerDiag,
) Err!bool {
    assert(ctx.env.frozen);
    if (preds.len == 0) return true;
    var work: std.ArrayList(Term) = .empty;
    defer work.deinit(ctx.gpa);
    for (preds) |p| try work.append(ctx.gpa, .{ .node = p.node, .env = p.env });
    var steps: u32 = 0;
    while (work.pop()) |cur| {
        steps += 1;
        if (steps > 8192) break;
        const n = ctx.expr(cur);
        switch (n) {
            .op => |o| {
                if (is_blocked_gpu_op(o.kind, allow_box)) {
                    diag.reason = "specification uses ENABLED or temporal operators";
                    return false;
                }
                for (ctx.args(o.args)) |a| try work.append(ctx.gpa, cur.with(a));
            },
            .temporal_quant => {
                diag.reason = "specification uses temporal quantifiers";
                return false;
            },
            .ident => |id| {
                if (!try static_check_ref(
                    ctx,
                    cur,
                    id.name,
                    id.module_alias,
                    .{},
                    seen,
                    &work,
                    diag,
                )) return false;
            },
            .apply => |ap| {
                for (ctx.args(ap.args)) |a| try work.append(ctx.gpa, cur.with(a));
                if (!try static_check_ref(
                    ctx,
                    cur,
                    ap.op_name,
                    ap.module_alias,
                    ap.args,
                    seen,
                    &work,
                    diag,
                )) return false;
            },
            else => try push_ast_children(ctx, cur, n, &work),
        }
    }
    assert(steps > 0);
    return true;
}

fn static_check_ref(
    ctx: ExtCtx,
    cur: Term,
    name: ast.StrId,
    alias: ast.StrId,
    args_r: ast.RangeSlice,
    seen: *std.AutoHashMapUnmanaged(u64, void),
    work: *std.ArrayList(Term),
    diag: *LowerDiag,
) Err!bool {
    assert(cur.env < ctx.env.cells.items.len);
    assert(name < ctx.env.strings.count());
    const r = ctx.env.resolve_ref(name, alias, cur.env, ctx.args(args_r)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return true,
    };
    switch (r.kind) {
        .builtin => {
            if (r.builtin < stdlib.table.len and stdlib.table[r.builtin].info.kind == .impure) {
                diag.reason = "specification calls impure TLC/IO operator";
                return false;
            }
        },
        .sym => switch (r.sym.kind) {
            .builtin => {
                if (r.sym.id < stdlib.table.len and stdlib.table[r.sym.id].info.kind == .impure) {
                    diag.reason = "specification calls impure TLC/IO operator";
                    return false;
                }
            },
            .def => {
                const td = (ctx.resolve_override(r.sym.id, r.scope) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.Bail => return true,
                }) orelse {
                    if (ctx.env.def_over.get(r.sym.id)) |ov| {
                        if (ov.builtin < stdlib.table.len and
                            stdlib.table[ov.builtin].info.kind == .impure)
                        {
                            diag.reason = "specification calls impure overridden operator";
                            return false;
                        }
                    }
                    return true;
                };
                if (td.def < ctx.env.def_impure.items.len and ctx.env.def_impure.items[td.def]) {
                    diag.reason = "specification calls impure TLC/IO operator";
                    return false;
                }
                const key: u64 = (@as(u64, td.def) << 32) | td.scope;
                const gop = try seen.getOrPut(ctx.gpa, key);
                if (!gop.found_existing) {
                    const d = ctx.store.defs.items[td.def];
                    if (d.body != none) {
                        const base = ctx.env.scopes.items[td.scope].root;
                        try work.append(ctx.gpa, .{ .node = d.body, .env = base });
                    }
                }
            },
            else => {},
        },
        .expr => try work.append(ctx.gpa, .{ .node = r.node, .env = r.env }),
        .local => {
            const c = ctx.env.cells.items[r.cell];
            if (c.kind == .thunk) try work.append(ctx.gpa, .{ .node = c.a, .env = c.b });
        },
        else => {},
    }
    return true;
}

pub fn push_ast_children(
    ctx: ExtCtx,
    cur: Term,
    n: ast.Expr,
    work: *std.ArrayList(Term),
) Err!void {
    assert(cur.node < ctx.store.nodes.items.len);
    assert(cur.env < ctx.env.cells.items.len);
    switch (n) {
        .apply_expr => |ae| {
            try work.append(ctx.gpa, cur.with(ae.callee));
            for (ctx.args(ae.args)) |a| try work.append(ctx.gpa, cur.with(a));
        },
        .fcn_apply => |fa| {
            try work.append(ctx.gpa, cur.with(fa.fcn));
            for (ctx.args(fa.args)) |a| try work.append(ctx.gpa, cur.with(a));
        },
        .field_access => |fa| try work.append(ctx.gpa, cur.with(fa.rec)),
        .if_expr => |ie| {
            try work.append(ctx.gpa, cur.with(ie.cond));
            try work.append(ctx.gpa, cur.with(ie.then_br));
            try work.append(ctx.gpa, cur.with(ie.else_br));
        },
        .case_expr => |ce| {
            for (ast.AstStore.get_slice(ast.CaseArm, &ctx.store.case_arms, ce.arms)) |arm| {
                try work.append(ctx.gpa, cur.with(arm.guard));
                try work.append(ctx.gpa, cur.with(arm.body));
            }
            if (ce.other != none) try work.append(ctx.gpa, cur.with(ce.other));
        },
        .let_in => |li| {
            const le = ctx.let_scope(cur.env, li) catch cur.env;
            for (ast.AstStore.get_slice(ast.DefId, &ctx.store.def_ids, li.defs)) |did| {
                const d = ctx.store.defs.items[did];
                if (d.body != none) try work.append(ctx.gpa, .{ .node = d.body, .env = le });
            }
            try work.append(ctx.gpa, .{ .node = li.body, .env = le });
        },
        else => try push_ast_children_ext(ctx, cur, n, work),
    }
}

fn push_ast_children_ext(
    ctx: ExtCtx,
    cur: Term,
    n: ast.Expr,
    work: *std.ArrayList(Term),
) Err!void {
    assert(cur.node < ctx.store.nodes.items.len);
    assert(cur.env < ctx.env.cells.items.len);
    switch (n) {
        .quant => |q| {
            for (ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, q.bounds)) |b| {
                if (b.set_node != none) try work.append(ctx.gpa, cur.with(b.set_node));
            }
            try work.append(ctx.gpa, cur.with(q.body));
        },
        .choose => |ch| {
            if (ch.bound.set_node != none) try work.append(ctx.gpa, cur.with(ch.bound.set_node));
            try work.append(ctx.gpa, cur.with(ch.body));
        },
        .set_filter => |sf| {
            if (sf.bound.set_node != none) try work.append(ctx.gpa, cur.with(sf.bound.set_node));
            try work.append(ctx.gpa, cur.with(sf.pred));
        },
        .set_map => |sm| {
            for (ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, sm.bounds)) |b| {
                if (b.set_node != none) try work.append(ctx.gpa, cur.with(b.set_node));
            }
            try work.append(ctx.gpa, cur.with(sm.elem));
        },
        .fcn_def => |fd| {
            for (ast.AstStore.get_slice(ast.Bound, &ctx.store.bounds, fd.bounds)) |b| {
                if (b.set_node != none) try work.append(ctx.gpa, cur.with(b.set_node));
            }
            try work.append(ctx.gpa, cur.with(fd.body));
        },
        .record, .record_set => |fs| {
            for (ast.AstStore.get_slice(ast.FieldNode, &ctx.store.field_nodes, fs)) |fn_n| {
                try work.append(ctx.gpa, cur.with(fn_n.node));
            }
        },
        .except => |ex| {
            try work.append(ctx.gpa, cur.with(ex.base));
            for (ast.AstStore.get_slice(
                ast.ExceptUpdate,
                &ctx.store.except_updates,
                ex.updates,
            )) |u| {
                for (ast.AstStore.get_slice(
                    ast.ExceptPathElem,
                    &ctx.store.except_paths,
                    u.path,
                )) |pe| {
                    if (!pe.is_field and pe.key_node != none) {
                        try work.append(ctx.gpa, cur.with(pe.key_node));
                    }
                }
                try work.append(ctx.gpa, cur.with(u.value));
            }
        },
        .lambda => |lm| try work.append(ctx.gpa, cur.with(lm.body)),
        .temporal_quant => |tq| try work.append(ctx.gpa, cur.with(tq.body)),
        .label => |lb| try work.append(ctx.gpa, cur.with(lb.body)),
        .subexpr => |se| try work.append(ctx.gpa, cur.with(se.base)),
        else => {},
    }
}

/// Lowers `env` directly into an arena-owned `GpuProgram` using recursive composite-domain
/// bit-packing (supporting nested functions, records, wide bitsets up to 448 bits, and
/// bounded sequences). Returns `error.GpuUnsupported` with a diagnostic reason on bail.
pub fn try_lower_extended(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
) LowerError!GpuProgram {
    assert(env.frozen and env.var_count() > 0);
    assert(env.root_module < env.store.modules.items.len);
    return try_lower_extended_inner(gpa, env, opts, diag, null);
}

/// Same as `try_lower_extended`, plus lowers small-group (`|G| <= 24`) `SYMMETRY` into a
/// `gpa`-owned `jrt.JitSym` canonicalization plan in `out_sym`.
pub fn try_lower_extended_with_sym(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    out_sym: *?jrt.JitSym,
) LowerError!GpuProgram {
    assert(env.frozen and env.var_count() > 0);
    assert(out_sym.* == null);
    return try_lower_extended_inner(gpa, env, opts, diag, out_sym);
}

fn try_lower_extended_inner(
    gpa: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    out_sym: ?*?jrt.JitSym,
) LowerError!GpuProgram {
    assert(env.frozen and env.var_count() > 0);
    if (!check_eligible(env, out_sym != null, diag)) return error.GpuUnsupported;

    const arena = try gpa.create(std.heap.ArenaAllocator);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    var keep = false;
    defer if (!keep) {
        if (out_sym) |sp| {
            if (sp.*) |*s| {
                s.deinit(gpa);
                sp.* = null;
            }
        }
        arena.deinit();
        gpa.destroy(arena);
    };
    const scratch = arena.allocator();
    const scope = try CompileScope.begin(scratch, env);
    defer scope.restore(env);

    const prog = compile_extended_body(gpa, scratch, env, opts, diag, out_sym) catch |err|
        switch (err) {
            error.Bail => {
                if (diag.reason.len == 0) {
                    diag.reason = "specification uses unbounded domains or non-GPU TLA+ constructs";
                }
                return error.GpuUnsupported;
            },
            error.OutOfMemory => return error.OutOfMemory,
        };
    keep = true;
    var out = prog;
    out.arena = arena;
    assert(out.total_bits < gpu_ir.kind_bits(out.word_kind));
    return out;
}

fn discover_var_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
    opts: types.CheckOptions,
    diag: *LowerDiag,
) Err!void {
    const env = ctx.env;
    assert(vars.len == env.var_count());
    for (env.invariants.items) |inv| {
        try scan_term_for_domains(ctx, pool, vars, .{ .node = inv.node, .env = inv.env }, true);
    }
    for (env.constraints.items) |c| {
        try scan_term_for_domains(ctx, pool, vars, .{ .node = c.node, .env = c.env }, false);
    }
    dom_infer.infer_missing_domains(
        ctx,
        pool,
        vars,
        opts.check_deadlock and env.check_deadlock,
    ) catch |err| {
        if (err == error.Bail) {
            diag.reason = "extended domain inference could not bound every variable";
        }
        return err;
    };
    assert(vars.len > 0);
}

fn layout_var_bits(pool: *DomPool, vars: []VarLayoutInfo, diag: *LowerDiag) Err!u32 {
    assert(vars.len > 0 and vars.len <= 64);
    for (vars) |v| {
        if (v.dom == none) {
            diag.reason = "could not infer finite GPU bit-packed domain for every state variable";
            return error.Bail;
        }
        if (v.seq_cap > 0) try pool.apply_seq_cap(v.dom, v.seq_cap);
    }
    try pool.compute_bits();
    var total_bits: u32 = 0;
    for (vars) |*v| {
        const w = pool.nodes.items[v.dom].bits;
        if (total_bits + w >= 512) {
            diag.reason = "packed state bit width exceeds 511-bit GPU word limit";
            return error.Bail;
        }
        v.offset = @intCast(total_bits);
        v.width = w;
        total_bits += w;
    }
    assert(total_bits < 512);
    return total_bits;
}

fn compile_extended_body(
    gpa: Allocator,
    scratch: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
    out_sym: ?*?jrt.JitSym,
) Err!GpuProgram {
    const ctx: ExtCtx = .{ .gpa = scratch, .env = env, .store = env.store };
    const nvars = env.var_count();
    assert(env.frozen and nvars > 0 and nvars <= 64);
    const sym_perms: []const SymPerm = if (out_sym != null and env.symmetry != null)
        try load_sym_perms(ctx, env.symmetry.?, diag)
    else
        &.{};
    if (!try static_ast_eligible(ctx, diag)) return error.Bail;
    var pool: DomPool = .{ .gpa = scratch };
    const vars = try scratch.alloc(VarLayoutInfo, nvars);
    @memset(vars, .{});

    try discover_var_domains(ctx, &pool, vars, opts, diag);
    const total_bits = try layout_var_bits(&pool, vars, diag);
    const word_kind = ir.WordKind.from_bits(total_bits) catch return error.Bail;
    const state_mask = gpu_ir.word_low_mask(word_kind, total_bits);

    if (out_sym) |sp| if (sym_perms.len > 0) {
        sp.* = compile_jit_sym(
            gpa,
            ctx,
            &pool,
            vars,
            word_kind,
            state_mask,
            sym_perms,
        ) catch |err| {
            if (err == error.Bail) {
                diag.reason = "SYMMETRY domain is not closed under permutation group";
            }
            return err;
        };
    };

    var tables: LayoutTables = .{};
    for (vars) |v| try tables.register_var(scratch, &pool, &env.pool, v.dom, v.offset);

    const init_states = pack_all_inits(scratch, ctx, &pool, vars, word_kind) catch |err| {
        if (err == error.Bail) diag.reason = "initial states did not pack into inferred domain";
        return err;
    };
    return finish_extended_program(
        scratch,
        ctx,
        &pool,
        vars,
        &tables,
        word_kind,
        total_bits,
        state_mask,
        init_states,
        opts,
        diag,
    );
}

fn pack_all_inits(
    scratch: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    word_kind: WordKind,
) Err![]const WordVal {
    assert(vars.len == ctx.env.var_count());
    var rows: std.ArrayList(Id) = .empty;
    defer rows.deinit(ctx.env.gpa);
    ctx.env.eval_init(&rows) catch |err| return map_eval_err(err);
    const nvars = vars.len;
    if (rows.items.len == 0 or rows.items.len % nvars != 0) return error.Bail;
    const n_init = rows.items.len / nvars;
    if (n_init > gpu_ir.max_init_states) return error.Bail;
    const out = try scratch.alloc(WordVal, n_init);
    for (0..n_init) |ri| {
        var w = gpu_ir.word_zero;
        for (vars, 0..) |v, vi| {
            const val_id = rows.items[ri * nvars + vi];
            try pack_val_into_word(ctx, pool, word_kind, v.dom, v.offset, val_id, &w);
        }
        out[ri] = w;
    }
    assert(out.len == n_init);
    return out;
}

fn set_bail_diag(comp: *const ExtCompiler, diag: *LowerDiag, fallback: []const u8) void {
    assert(fallback.len > 0);
    assert(comp.vars.len > 0);
    diag.reason = comp.decline_reason orelse fallback;
}

fn finish_extended_program(
    scratch: Allocator,
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []const VarLayoutInfo,
    tables: *LayoutTables,
    word_kind: WordKind,
    total_bits: u32,
    state_mask: WordVal,
    init_states: []const WordVal,
    opts: types.CheckOptions,
    diag: *LowerDiag,
) Err!GpuProgram {
    assert(total_bits < gpu_ir.kind_bits(word_kind));
    assert(init_states.len > 0);
    var comp: ExtCompiler = .{
        .ctx = ctx,
        .pool = pool,
        .vars = vars,
        .tables = tables,
        .word_kind = word_kind,
        .total_bits = total_bits,
        .state_mask = state_mask,
    };
    comp.compile_all_actions() catch |err| {
        if (err == error.Bail) set_bail_diag(&comp, diag, "an action expression did not lower");
        return err;
    };
    var invs: std.ArrayList(gpu_ir.GpuInvariant) = .empty;
    comp.compile_pred_list(ctx.env.invariants.items, &invs, null) catch |err| {
        if (err == error.Bail) set_bail_diag(&comp, diag, "an invariant did not lower to GPU IR");
        return err;
    };
    var imp_inits: std.ArrayList(ir.Range) = .empty;
    comp.compile_pred_list(ctx.env.implied_inits.items, null, &imp_inits) catch |err| {
        if (err == error.Bail) set_bail_diag(&comp, diag, "an implied init did not lower");
        return err;
    };
    var imp_acts: std.ArrayList(ir.Range) = .empty;
    comp.compile_pred_list(ctx.env.implied_actions.items, null, &imp_acts) catch |err| {
        if (err == error.Bail) set_bail_diag(&comp, diag, "an implied action did not lower");
        return err;
    };
    const constraints = comp.compile_constraints() catch |err| {
        if (err == error.Bail) set_bail_diag(&comp, diag, "a CONSTRAINT did not lower to GPU IR");
        return err;
    };
    if (comp.ops.items.len > max_total_ops) {
        diag.reason = "JIT lowering budget exceeded (IR op count)";
        return error.Bail;
    }
    try comp.compute_action_inv_masks(invs.items);
    return assemble_extended_program(
        scratch,
        ctx,
        &comp,
        tables,
        try build_var_infos(scratch, ctx, vars),
        init_states,
        invs.items,
        imp_inits.items,
        imp_acts.items,
        constraints,
        opts,
    );
}

fn vars_trusted(vars: []const VarLayoutInfo) bool {
    assert(vars.len > 0 and vars.len <= 64);
    for (vars) |v| if (v.speculative) return false;
    assert(vars[0].dom != none);
    return true;
}

fn assemble_extended_program(
    scratch: Allocator,
    ctx: ExtCtx,
    comp: *const ExtCompiler,
    tables: *const LayoutTables,
    var_infos: []const gpu_ir.VarInfo,
    init_states: []const WordVal,
    invs: []const gpu_ir.GpuInvariant,
    imp_inits: []const ir.Range,
    imp_acts: []const ir.Range,
    constraints: ?ir.Range,
    opts: types.CheckOptions,
) Err!GpuProgram {
    assert(var_infos.len > 0);
    assert(comp.actions.items.len > 0);
    const spec_name = ctx.env.strings.get(ctx.env.store.modules.items[ctx.env.root_module].name);
    const has_live = ctx.env.live_props.items.len != 0;
    const hdoms: host_lower.BuiltHostDoms = if (comp.host_regions.items.len > 0)
        try host_lower.build_host_doms(scratch, ctx, comp.pool, comp.vars)
    else
        .{};
    return .{
        .spec_name = try scratch.dupe(u8, spec_name),
        .word_kind = comp.word_kind,
        .total_bits = comp.total_bits,
        .state_mask = comp.state_mask,
        .required_assignments = 0,
        .check_deadlock = opts.check_deadlock and ctx.env.check_deadlock,
        .trusted_domains = vars_trusted(comp.vars),
        .hash_layout = gpu_ir.HashLayout.for_word_kind(comp.word_kind),
        .vars = var_infos,
        .init_states = init_states,
        .bit_rules = &.{},
        .delta_rules = &.{},
        .actions = comp.actions.items,
        .ops = comp.ops.items,
        .compact_guards = comp.compact_guards.items,
        .rule_guards = &.{},
        .rule_updates = &.{},
        .pred_ops = comp.pred_ops.items,
        .pattern_masks = &.{},
        .pattern_values = &.{},
        .reject_bits = &.{},
        .pop_grid_cells = &.{},
        .sequences = tables.sequences.items,
        .functions = tables.functions.items,
        .values = tables.values.items,
        .invariants = invs,
        .except_invs = &.{},
        .action_inv_indices = comp.action_inv_indices,
        .inv_indices = comp.inv_indices,
        .constraints = constraints,
        .constraints_fast = comp.constraints_fast,
        .implied_inits = imp_inits,
        .implied_actions = imp_acts,
        .state_fields = &.{},
        .state_sequences = &.{},
        .state_domain = null,
        .view = null,
        .symmetry = null,
        .has_liveness = has_live,
        .exact_generated = comp.exact_generated,
        .lowered_from_bitpack = false,
        .host_doms = hdoms.doms,
        .host_var_doms = hdoms.var_doms,
        .host_regions = comp.host_regions.items,
        .arena = undefined,
    };
}

fn build_var_infos(
    scratch: Allocator,
    ctx: ExtCtx,
    vars: []const VarLayoutInfo,
) Allocator.Error![]const gpu_ir.VarInfo {
    assert(vars.len > 0);
    assert(vars.len == ctx.env.vars.items.len);
    const var_infos = try scratch.alloc(gpu_ir.VarInfo, vars.len);
    for (vars, var_infos, 0..) |v, *dst, idx| {
        dst.* = .{
            .name = try scratch.dupe(u8, ctx.env.strings.get(ctx.env.vars.items[idx])),
            .offset = v.offset,
            .width = v.width,
        };
    }
    return var_infos;
}

// =========================================================================
// Small-Group (|G| <= 24) Composite-Domain Packed Symmetry Lowering
// =========================================================================

const SymPair = struct { src: Id, dst: Id };
const SymPerm = []const SymPair;

fn sym_perm_lookup(ctx: ExtCtx, perm: SymPerm, id: Id) Err!?Id {
    assert(id != none);
    assert(perm.len <= max_items);
    for (perm) |pair| {
        const eq = ctx.env.pool.value_eq(pair.src, id) catch |err| return map_eval_err(err);
        if (eq) return pair.dst;
    }
    return null;
}

fn load_sym_perms(ctx: ExtCtx, sp: eval.Pred, diag: *LowerDiag) Err![]const SymPerm {
    assert(sp.node < ctx.store.nodes.items.len);
    assert(ctx.env.frozen);
    const set = ctx.env.eval_value(sp, null, null) catch |err| return map_eval_err(err);
    const gens = ctx.enumerate_set(set, jrt.max_sym_perms * 2) catch |err| {
        if (err == error.Bail) {
            diag.reason = "SYMMETRY group exceeds |G| <= 24 small-group JIT limit";
        }
        return err;
    };
    var perms: std.ArrayList(SymPerm) = .empty;
    for (gens) |fid| {
        const perm = try extract_sym_perm(ctx, fid);
        if (perm.len > 0 and !try has_sym_perm(ctx, perms.items, perm)) {
            if (perms.items.len >= jrt.max_sym_perms) {
                diag.reason = "SYMMETRY group exceeds |G| <= 24 small-group JIT limit";
                return error.Bail;
            }
            try perms.append(ctx.gpa, perm);
        }
    }
    const gen_count = perms.items.len;
    var i: usize = 0;
    while (i < perms.items.len) : (i += 1) {
        for (0..gen_count) |j| {
            const comp = try compose_sym_perm(ctx, perms.items[i], perms.items[j]);
            if (comp.len > 0 and !try has_sym_perm(ctx, perms.items, comp)) {
                if (perms.items.len >= jrt.max_sym_perms) {
                    diag.reason = "SYMMETRY group exceeds |G| <= 24 small-group JIT limit";
                    return error.Bail;
                }
                try perms.append(ctx.gpa, comp);
            }
        }
    }
    assert(perms.items.len <= jrt.max_sym_perms);
    return perms.items;
}

fn extract_sym_perm(ctx: ExtCtx, fid: Id) Err!SymPerm {
    assert(fid != none);
    const p = &ctx.env.pool;
    if (!p.is_fcn_like(fid)) return error.Bail;
    const n = p.fcn_len(fid);
    if (n > max_items) return error.Bail;
    var srcs: [max_items]Id = undefined;
    var seen: [max_items]bool = @splat(false);
    for (0..n) |k| {
        const src = p.fcn_dom_at(fid, @intCast(k)) catch |err| return map_eval_err(err);
        if (p.tag(src) != .model_v) return error.Bail;
        srcs[k] = src;
    }
    var out: std.ArrayList(SymPair) = .empty;
    for (0..n) |k| {
        const dst = p.fcn_val_at(fid, @intCast(k));
        if (p.tag(dst) != .model_v) return error.Bail;
        const idx = (try ctx.find_val(srcs[0..n], dst)) orelse return error.Bail;
        if (seen[idx]) return error.Bail;
        seen[idx] = true;
        if (idx != k) try out.append(ctx.gpa, .{ .src = srcs[k], .dst = dst });
    }
    assert(out.items.len <= n);
    return out.items;
}

fn compose_sym_perm(ctx: ExtCtx, a: SymPerm, b: SymPerm) Err!SymPerm {
    assert(a.len <= max_items and b.len <= max_items);
    var out: std.ArrayList(SymPair) = .empty;
    for (b) |bp| {
        const img = (try sym_perm_lookup(ctx, a, bp.dst)) orelse bp.dst;
        const eq = ctx.env.pool.value_eq(bp.src, img) catch |err| return map_eval_err(err);
        if (!eq) try out.append(ctx.gpa, .{ .src = bp.src, .dst = img });
    }
    for (a) |ap| {
        if (try sym_perm_lookup(ctx, b, ap.src) != null) continue;
        try out.append(ctx.gpa, ap);
    }
    assert(out.items.len <= a.len + b.len);
    return out.items;
}

fn has_sym_perm(ctx: ExtCtx, list: []const SymPerm, cand: SymPerm) Err!bool {
    assert(cand.len <= max_items);
    assert(list.len <= jrt.max_sym_perms);
    for (list) |p| {
        if (p.len != cand.len) continue;
        var match = true;
        for (cand) |cp| {
            const dst = (try sym_perm_lookup(ctx, p, cp.src)) orelse {
                match = false;
                break;
            };
            const eq = ctx.env.pool.value_eq(dst, cp.dst) catch |err| return map_eval_err(err);
            if (!eq) {
                match = false;
                break;
            }
        }
        if (match) return true;
    }
    return false;
}

fn rebuild_sym_val(p: *value.ValuePool, id: Id, kids: []const Id) Err!Id {
    const e = p.get(id);
    assert(id != none);
    return switch (e.tag) {
        .tuple => blk: {
            assert(kids.len == e.n);
            break :blk p.mk_tuple(kids) catch |err| return map_eval_err(err);
        },
        .set_enum => blk: {
            assert(kids.len == e.n);
            break :blk p.mk_set(kids) catch |err| return map_eval_err(err);
        },
        .record => blk: {
            assert(kids.len == e.n);
            var names: [max_items]ast.StrId = undefined;
            if (e.n > max_items) return error.Bail;
            for (0..e.n) |k| names[k] = p.kid(id, @intCast(k));
            break :blk p.mk_record(names[0..e.n], kids) catch |err| return map_eval_err(err);
        },
        .fcn => blk: {
            assert(kids.len == @as(usize, e.n) * 2);
            break :blk p.mk_fcn_pairs(kids[0..e.n], kids[e.n..]) catch |err|
                return map_eval_err(err);
        },
        else => unreachable,
    };
}

fn permute_sym_value(ctx: ExtCtx, perm: SymPerm, root: Id) Err!Id {
    assert(root != none);
    const p = &ctx.env.pool;
    if (try sym_perm_lookup(ctx, perm, root)) |mapped| return mapped;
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
            if (try sym_perm_lookup(ctx, perm, id)) |mapped| {
                try vals.append(ctx.gpa, mapped);
                continue;
            }
            switch (e.tag) {
                .bool_v, .int_v, .str_v, .model_v, .interval => try vals.append(ctx.gpa, id),
                .tuple, .set_enum, .record => {
                    try work.append(ctx.gpa, .{ .id = id, .build = true });
                    const off: u32 = if (e.tag == .record) e.n else 0;
                    var k = e.n;
                    while (k > 0) {
                        k -= 1;
                        try work.append(ctx.gpa, .{ .id = p.kid(id, off + k) });
                    }
                },
                .fcn => {
                    try work.append(ctx.gpa, .{ .id = id, .build = true });
                    const total: u32 = e.n * 2;
                    var k = total;
                    while (k > 0) {
                        k -= 1;
                        try work.append(ctx.gpa, .{ .id = p.kid(id, k) });
                    }
                },
                else => return error.Bail,
            }
            continue;
        }
        const cnt: usize = if (e.tag == .fcn) @as(usize, e.n) * 2 else e.n;
        assert(vals.items.len >= cnt);
        const start = vals.items.len - cnt;
        const built = try rebuild_sym_val(p, id, vals.items[start..]);
        vals.shrinkRetainingCapacity(start);
        try vals.append(ctx.gpa, built);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

const SymBitRange = struct {
    written: WordVal = gpu_ir.word_zero,
    inv: WordVal,
    kind: WordKind,

    fn mark(self: *SymBitRange, off: u16, width: u16) void {
        assert(width > 0);
        assert(@as(u32, off) + width <= gpu_ir.kind_bits(self.kind));
        var pos: u16 = 0;
        while (pos < width) : (pos += 64) {
            const chunk: u32 = @min(@as(u16, 64), width - pos);
            const cur = gpu_ir.word_get_field(self.kind, self.written, off + pos, chunk);
            assert(cur == 0);
            const ones = ir.mask64(chunk);
            self.written = gpu_ir.word_set_field(self.kind, self.written, off + pos, chunk, ones);
            self.inv = gpu_ir.word_set_field(self.kind, self.inv, off + pos, chunk, 0);
        }
    }
};

const SymWorkItem = struct {
    dom: DomId,
    src_off: u16,
    dst_off: u16,
};

const SymPermBuilder = struct {
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    perm: SymPerm,
    instrs: *std.ArrayList(jrt.SymInstr),
    seq_body: *std.ArrayList(jrt.SymInstr),
    maps: *std.ArrayList(u16),

    fn build_map(self: *SymPermBuilder, items: []const Id) Err!struct {
        vals: []u16,
        changed: bool,
    } {
        assert(items.len > 0 and items.len <= max_items);
        const out = try self.ctx.gpa.alloc(u16, items.len);
        var seen: [max_items]bool = @splat(false);
        var changed = false;
        for (items, 0..) |id, i| {
            const img = try permute_sym_value(self.ctx, self.perm, id);
            const dst = (try self.ctx.find_val(items, img)) orelse return error.Bail;
            if (seen[dst]) return error.Bail;
            seen[dst] = true;
            if (dst != i) changed = true;
            out[i] = @intCast(dst);
        }
        assert(out.len == items.len);
        return .{ .vals = out, .changed = changed };
    }

    fn emit_copy_chunks(
        self: *SymPermBuilder,
        out: *std.ArrayList(jrt.SymInstr),
        src_off: u16,
        dst_off: u16,
        bits: u16,
    ) Err!void {
        assert(bits > 0 and bits < 512);
        var pos: u16 = 0;
        while (pos < bits) : (pos += 64) {
            const w: u8 = @intCast(@min(@as(u16, 64), bits - pos));
            try out.append(self.gpa, .{ .copy_field = .{
                .src_off = src_off + pos,
                .dst_off = dst_off + pos,
                .width = w,
            } });
        }
        assert(pos >= bits);
    }

    fn lower_domain_tree(
        self: *SymPermBuilder,
        root_dom: DomId,
        root_src: u16,
        root_dst: u16,
        in_seq: bool,
        out: *std.ArrayList(jrt.SymInstr),
        bits_track: ?*SymBitRange,
    ) Err!bool {
        assert(root_dom < self.pool.nodes.items.len);
        var work: std.ArrayList(SymWorkItem) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{
            .dom = root_dom,
            .src_off = root_src,
            .dst_off = root_dst,
        });
        var any_changed = false;
        var steps: u32 = 0;
        while (work.pop()) |it| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            const node = self.pool.nodes.items[it.dom];
            if (node.bits == 0) continue;
            const changed = try self.step_dom_item(it, node, in_seq, &work, out, bits_track);
            if (changed) any_changed = true;
        }
        assert(steps > 0);
        return any_changed;
    }

    fn step_dom_item(
        self: *SymPermBuilder,
        it: SymWorkItem,
        node: DomNode,
        in_seq: bool,
        work: *std.ArrayList(SymWorkItem),
        out: *std.ArrayList(jrt.SymInstr),
        bits_track: ?*SymBitRange,
    ) Err!bool {
        assert(node.bits > 0 and node.bits < 512);
        assert(it.src_off + node.bits < 512 and it.dst_off + node.bits < 512);
        switch (node.kind) {
            .boolean, .integer => {
                if (it.src_off == it.dst_off and !in_seq) return false;
                try self.emit_copy_chunks(out, it.src_off, it.dst_off, node.bits);
                if (bits_track) |bt| bt.mark(it.dst_off, node.bits);
                return it.src_off != it.dst_off;
            },
            .enumeration => |xs| {
                const m = try self.build_map(xs);
                if (!m.changed and it.src_off == it.dst_off and !in_seq) return false;
                if (bits_track) |bt| bt.mark(it.dst_off, node.bits);
                if (!m.changed) {
                    try self.emit_copy_chunks(out, it.src_off, it.dst_off, node.bits);
                    return it.src_off != it.dst_off;
                }
                if (node.bits > 64) return error.Bail;
                const tstart: u32 = @intCast(self.maps.items.len);
                try self.maps.appendSlice(self.gpa, m.vals);
                try out.append(self.gpa, .{ .map_enum = .{
                    .src_off = it.src_off,
                    .dst_off = it.dst_off,
                    .width = @intCast(node.bits),
                    .table_start = tstart,
                    .domain_len = @intCast(xs.len),
                } });
                return true;
            },
            .subset => |xs| return self.step_subset_item(it, node, xs, in_seq, out, bits_track),
            .record => |fields| {
                var i = fields.len;
                while (i > 0) {
                    i -= 1;
                    const rf = fields[i];
                    try work.append(self.ctx.gpa, .{
                        .dom = rf.dom,
                        .src_off = it.src_off + rf.rel_off,
                        .dst_off = it.dst_off + rf.rel_off,
                    });
                }
                return false;
            },
            .function => |f| {
                const km = try self.build_map(f.keys);
                var k = f.keys.len;
                while (k > 0) {
                    k -= 1;
                    const dk: u16 = km.vals[k];
                    try work.append(self.ctx.gpa, .{
                        .dom = f.elem,
                        .src_off = it.src_off + @as(u16, @intCast(k)) * f.elem_bits,
                        .dst_off = it.dst_off + dk * f.elem_bits,
                    });
                }
                return km.changed;
            },
            .sequence => |s| return self.step_seq_item(it, node, s, in_seq, out, bits_track),
        }
    }

    fn step_subset_item(
        self: *SymPermBuilder,
        it: SymWorkItem,
        node: DomNode,
        xs: []const Id,
        in_seq: bool,
        out: *std.ArrayList(jrt.SymInstr),
        bits_track: ?*SymBitRange,
    ) Err!bool {
        assert(xs.len == node.bits);
        const m = try self.build_map(xs);
        if (!m.changed and it.src_off == it.dst_off and !in_seq) return false;
        if (bits_track) |bt| bt.mark(it.dst_off, node.bits);
        if (!m.changed) {
            try self.emit_copy_chunks(out, it.src_off, it.dst_off, node.bits);
            return it.src_off != it.dst_off;
        }
        const mstart: u32 = @intCast(self.maps.items.len);
        for (m.vals) |db| try self.maps.append(self.gpa, it.dst_off + db);
        if (xs.len <= 64) {
            try out.append(self.gpa, .{ .map_subset = .{
                .src_off = it.src_off,
                .len = @intCast(xs.len),
                .map_start = mstart,
            } });
        } else {
            if (in_seq) return error.Bail;
            try out.append(self.gpa, .{ .map_wide_subset = .{
                .src_off = it.src_off,
                .len = @intCast(xs.len),
                .map_start = mstart,
            } });
        }
        assert(self.maps.items.len == mstart + xs.len);
        return true;
    }

    fn step_seq_item(
        self: *SymPermBuilder,
        it: SymWorkItem,
        node: DomNode,
        s: @FieldType(DomKind, "sequence"),
        in_seq: bool,
        out: *std.ArrayList(jrt.SymInstr),
        bits_track: ?*SymBitRange,
    ) Err!bool {
        assert(node.bits > 0 and s.capacity > 0);
        if (in_seq) return error.Bail;
        const bstart: u32 = @intCast(self.seq_body.items.len);
        const msave = self.maps.items.len;
        const changed = try self.lower_domain_tree(
            s.elem,
            it.src_off + s.len_bits,
            it.dst_off + s.len_bits,
            true,
            self.seq_body,
            null,
        );
        if (!changed and it.src_off == it.dst_off) {
            self.seq_body.shrinkRetainingCapacity(bstart);
            self.maps.shrinkRetainingCapacity(msave);
            return false;
        }
        const blen: u16 = @intCast(self.seq_body.items.len - bstart);
        assert(blen > 0 or s.elem_bits == 0);
        if (bits_track) |bt| bt.mark(it.dst_off, node.bits);
        try out.append(self.gpa, .{ .map_seq = .{
            .src_len_off = it.src_off,
            .dst_len_off = it.dst_off,
            .len_width = s.len_bits,
            .capacity = s.capacity,
            .stride = s.elem_bits,
            .body_start = bstart,
            .body_len = blen,
        } });
        return true;
    }
};

fn coalesce_sym_copies(instrs: *std.ArrayList(jrt.SymInstr), start: usize) void {
    assert(start <= instrs.items.len);
    if (instrs.items.len <= start + 1) return;
    var w: usize = start;
    for (instrs.items[start..]) |cur| {
        if (w > start and cur == .copy_field and instrs.items[w - 1] == .copy_field) {
            const prev = &instrs.items[w - 1].copy_field;
            const cf = cur.copy_field;
            if (cf.src_off == prev.src_off + prev.width and
                cf.dst_off == prev.dst_off + prev.width and
                @as(u16, prev.width) + cf.width <= 64)
            {
                prev.width += cf.width;
                continue;
            }
        }
        instrs.items[w] = cur;
        w += 1;
    }
    instrs.shrinkRetainingCapacity(w);
    assert(instrs.items.len >= start);
}

fn compile_jit_sym_one(
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    word_kind: WordKind,
    state_mask: WordVal,
    perm: SymPerm,
    instrs: *std.ArrayList(jrt.SymInstr),
    seq_body: *std.ArrayList(jrt.SymInstr),
    maps: *std.ArrayList(u16),
    out_inv: *[8]u64,
) Err!jrt.SymPermRange {
    assert(vars.len > 0 and vars.len <= 64);
    const start: usize = instrs.items.len;
    var bits_track: SymBitRange = .{ .inv = state_mask, .kind = word_kind };
    var b: SymPermBuilder = .{
        .gpa = gpa,
        .ctx = ctx,
        .pool = pool,
        .perm = perm,
        .instrs = instrs,
        .seq_body = seq_body,
        .maps = maps,
    };
    for (vars) |v| {
        _ = try b.lower_domain_tree(v.dom, v.offset, v.offset, false, instrs, &bits_track);
    }
    coalesce_sym_copies(instrs, start);
    assert(gpu_ir.word_eql(
        word_kind,
        gpu_ir.word_and(word_kind, bits_track.written, bits_track.inv),
        gpu_ir.word_zero,
    ));
    assert(gpu_ir.word_eql(
        word_kind,
        gpu_ir.word_or(word_kind, bits_track.written, bits_track.inv),
        state_mask,
    ));
    out_inv.* = bits_track.inv;
    return .{ .start = @intCast(start), .len = @intCast(instrs.items.len - start) };
}

fn compile_jit_sym(
    gpa: Allocator,
    ctx: ExtCtx,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
    word_kind: WordKind,
    state_mask: WordVal,
    perms: []const SymPerm,
) Err!?jrt.JitSym {
    assert(perms.len >= 1 and perms.len <= jrt.max_sym_perms);
    assert(vars.len > 0 and vars.len <= 64);
    var instrs: std.ArrayList(jrt.SymInstr) = .empty;
    errdefer instrs.deinit(gpa);
    var seq_body: std.ArrayList(jrt.SymInstr) = .empty;
    errdefer seq_body.deinit(gpa);
    var maps: std.ArrayList(u16) = .empty;
    errdefer maps.deinit(gpa);
    var perm_inv: [jrt.max_sym_perms][8]u64 = @splat(@splat(0));
    var perm_ranges: [jrt.max_sym_perms]jrt.SymPermRange = @splat(.{});
    var active: u8 = 0;
    for (perms) |perm| {
        const range = try compile_jit_sym_one(
            gpa,
            ctx,
            pool,
            vars,
            word_kind,
            state_mask,
            perm,
            &instrs,
            &seq_body,
            &maps,
            &perm_inv[active],
        );
        if (range.len == 0) continue;
        perm_ranges[active] = range;
        active += 1;
    }
    if (active == 0) {
        instrs.deinit(gpa);
        seq_body.deinit(gpa);
        maps.deinit(gpa);
        return null;
    }
    const owned_instrs = try instrs.toOwnedSlice(gpa);
    errdefer gpa.free(owned_instrs);
    const owned_seq = try seq_body.toOwnedSlice(gpa);
    errdefer gpa.free(owned_seq);
    const owned_maps = try maps.toOwnedSlice(gpa);
    return .{
        .perm_count = active,
        .perm_inv = perm_inv,
        .perm_ranges = perm_ranges,
        .instrs = owned_instrs,
        .seq_body = owned_seq,
        .maps = owned_maps,
    };
}

test "gpu_lower: retains stricter range and subset invariants after wider type invariants" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const int_tla =
        \\---- MODULE WideBeforeTightInt ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x' = 1 - x
        \\Wide == x \in 0..2
        \\Tight == x \in 0..0
        \\====
    ;
    const cfg_src = "INIT Init\nNEXT Next\nINVARIANT Wide\nINVARIANT Tight\n";
    var loaded_int: gpu_ir.LoadedEnv = undefined;
    try loaded_int.load_buffers(gpa, io, int_tla, cfg_src);
    defer loaded_int.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog_int = try try_lower_extended(gpa, &loaded_int.env, .{}, &diag);
    defer prog_int.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_int.invariants.len);
    try testing.expectEqualStrings("Tight", prog_int.invariants[0].name);

    const sub_tla =
        \\---- MODULE WideBeforeTightSubset ----
        \\EXTENDS Naturals
        \\VARIABLE s
        \\Init == s = {1}
        \\Next == s' = {1, 2}
        \\Wide == s \subseteq {1, 2}
        \\Tight == s \subseteq {1}
        \\====
    ;
    var loaded_sub: gpu_ir.LoadedEnv = undefined;
    try loaded_sub.load_buffers(gpa, io, sub_tla, cfg_src);
    defer loaded_sub.deinit(gpa);
    var prog_sub = try try_lower_extended(gpa, &loaded_sub.env, .{}, &diag);
    defer prog_sub.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_sub.invariants.len);
    try testing.expectEqualStrings("Tight", prog_sub.invariants[0].name);
}

test "gpu_lower: static AST pre-decline rejects ENABLED and impure TLC calls before prerun" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const imp_tla =
        \\---- MODULE ImpureAct ----
        \\EXTENDS Naturals, TLC
        \\VARIABLE x
        \\Init == x = 0
        \\Next == PrintT(x) /\ x' = x + 1
        \\====
    ;
    var env1: gpu_ir.LoadedEnv = undefined;
    try env1.load_buffers(gpa, io, imp_tla, "INIT Init\nNEXT Next\n");
    defer env1.deinit(gpa);
    var d1: LowerDiag = .{};
    try testing.expectError(error.GpuUnsupported, try_lower_extended(gpa, &env1.env, .{}, &d1));
    try testing.expect(std.mem.indexOf(u8, d1.reason, "impure") != null);

    const en_tla =
        \\---- MODULE EnabledAct ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Step == x' = x + 1
        \\Next == ENABLED Step /\ x' = x + 1
        \\====
    ;
    var env2: gpu_ir.LoadedEnv = undefined;
    try env2.load_buffers(gpa, io, en_tla, "INIT Init\nNEXT Next\n");
    defer env2.deinit(gpa);
    var d2: LowerDiag = .{};
    try testing.expectError(error.GpuUnsupported, try_lower_extended(gpa, &env2.env, .{}, &d2));
    try testing.expect(std.mem.indexOf(u8, d2.reason, "ENABLED") != null);
}

test "gpu_lower: dirty-variable inv_mask skips disjoint invs but never skips error-throwing invs" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE DirtyInvMask ----
        \\EXTENDS Integers
        \\VARIABLES x, y
        \\Init == x = 1 /\ y = 1
        \\StepX == x < 3 /\ x' = x + 1 /\ UNCHANGED y
        \\StepY == y < 3 /\ y' = y + 1 /\ UNCHANGED x
        \\Next == StepX \/ StepY
        \\TypeOK == x \in 0..3 /\ y \in 0..3
        \\InvX == x <= 3
        \\InvY == y <= 3
        \\InvErr == (x \div y) >= 0
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK InvX InvY InvErr\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    var idx_x: ?usize = null;
    var idx_y: ?usize = null;
    var idx_err: ?usize = null;
    for (prog.invariants, 0..) |inv, i| {
        try testing.expect(inv.has_read_mask);
        if (std.mem.eql(u8, inv.name, "InvX")) idx_x = i;
        if (std.mem.eql(u8, inv.name, "InvY")) idx_y = i;
        if (std.mem.eql(u8, inv.name, "InvErr")) idx_err = i;
    }
    try testing.expect(idx_err != null);
    try testing.expect(prog.invariants[idx_err.?].may_error);
    try testing.expectEqual(@as(usize, 2), prog.actions.len);
    for (prog.actions) |act| {
        try testing.expect(act.has_write_mask);
        // Error-throwing invariant (`div_floor`) must NEVER be skipped by any action!
        try testing.expect((act.inv_mask & (@as(u64, 1) << @intCast(idx_err.?))) != 0);
    }
    if (idx_x != null and idx_y != null) {
        const bx = @as(u64, 1) << @intCast(idx_x.?);
        const by = @as(u64, 1) << @intCast(idx_y.?);
        // One action modifies only x (skips InvY), the other modifies only y (skips InvX).
        const m0 = prog.actions[0].inv_mask;
        const m1 = prog.actions[1].inv_mask;
        try testing.expect(((m0 & by) == 0 and (m1 & bx) == 0) or
            ((m0 & bx) == 0 and (m1 & by) == 0));
    }
    try testing.expect(prog.action_inv_indices.len > 0);
}

test "gpu_lower: leading-guard hoisting, compact_guards, dead-branch stub, and GpuFastPred" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE HoistAndFastPred ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\  \/ (x = 0 /\ y < 3 /\ x' = 1 /\ y' = y + 1)
        \\  \/ (x = 1 /\ x = 2 /\ x' = 0 /\ UNCHANGED y)
        \\TypeOK == x \in 0..2 /\ y \in 0..3
        \\Safety == (x = 1) => (y >= 1)
        \\Bound == y <= 3
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANTS TypeOK Safety\nCONSTRAINT Bound\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);

    // Dead branch (`x = 1 /\ x = 2`) pruned; live branch hoists `x = 0` & `y < 3`.
    try testing.expectEqual(@as(usize, 1), prog.actions.len);
    const act = prog.actions[0];
    try testing.expect(act.entry > 0);
    try testing.expect(act.has_guard_mask);
    try testing.expect(act.compact_len > 0);
    // `Safety` (`x = 1 => y >= 1`) folds into a GpuFastPred program!
    try testing.expectEqual(@as(usize, 1), prog.invariants.len);
    try testing.expect(prog.invariants[0].fast != null);
    try testing.expect(prog.constraints_fast != null);

    // All-dead deadlock spec emits 1 disabled stub action so `actions.len >= 1`.
    const dead_tla =
        \\---- MODULE AllDeadStub ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == x = 1 /\ x = 2 /\ x' = 0
        \\TypeOK == x \in 0..2
        \\====
    ;
    var loaded_d: gpu_ir.LoadedEnv = undefined;
    try loaded_d.load_buffers(gpa, io, dead_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded_d.deinit(gpa);
    var prog_d = try try_lower_extended(gpa, &loaded_d.env, .{}, &diag);
    defer prog_d.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog_d.actions.len);
}

test "gpu_lower: general constructs (IMPLIED_ACTION, dyn EXCEPT, CASE/no-OTHER, <=>, SubSeq, min)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;

    const tla =
        \\---- MODULE GeneralConstructs ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES f, q, idx, flag
        \\Range(g) == {g[k] : k \in DOMAIN g}
        \\MinF == CHOOSE m \in Range(f) : \A k \in 1..2 : m <= f[k]
        \\Inc(v) == (v + 1) % 3
        \\Init == f = [i \in 1..2 |-> 0] /\ q = <<>> /\ idx = 1 /\ flag = TRUE
        \\Next ==
        \\  LET
        \\    m == MinF
        \\    ks == DOMAIN f
        \\  IN
        \\    /\ idx \in ks
        \\    /\ f' = [f EXCEPT ![idx] = Inc(@)]
        \\    /\ flag' = (flag <=> (m = 0))
        \\    /\ idx' = CASE idx = 1 -> 2 [] idx = 2 -> 1 [] OTHER -> 1
        \\    /\ q' = IF Len(q) < 2 THEN q \o <<m>> ELSE SubSeq(q, 2, Len(q))
        \\TypeOK ==
        \\  /\ f \in [1..2 -> 0..2]
        \\  /\ q \in Seq(0..2) /\ Len(q) <= 2
        \\  /\ idx \in 1..2
        \\  /\ flag \in BOOLEAN
        \\AbsF == [i \in 1..2 |-> IF f[i] = 0 THEN "z" ELSE "nz"]
        \\Prop == [][AbsF' = AbsF \/ AbsF' /= AbsF]_AbsF
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\nPROPERTY Prop\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.actions.len > 0);
    try testing.expectEqual(@as(usize, 1), prog.implied_actions.len);
    try testing.expectEqual(@as(usize, 0), prog.host_regions.len);

    // CASE without OTHER must emit `.bail` so unmatched arms fail cleanly like TLC.
    const no_other_tla =
        \\---- MODULE CaseNoOtherBail ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == CASE x = 1 -> x' = 0
        \\TypeOK == x \in 0..1
        \\====
    ;
    var loaded_no: gpu_ir.LoadedEnv = undefined;
    try loaded_no.load_buffers(gpa, io, no_other_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded_no.deinit(gpa);
    var prog_no = try try_lower_extended(gpa, &loaded_no.env, .{}, &diag);
    defer prog_no.deinit(gpa);
    var saw_bail = false;
    for (prog_no.ops) |op| if (op == .bail) {
        saw_bail = true;
    };
    try testing.expect(saw_bail);
}

test "gpu_lower: ValKind coercion for mixed Int union NULL, distinct enums, seq index, IF/CASE" {
    const testing = std.testing;
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;
    var diag: LowerDiag = .{};

    // Mixed `Int \cup {NULL}` vs `0..1`: `NULL = 0` is FALSE, `0 = 0` is TRUE, `0 + 1 = 1` ok,
    // `s[x]` indexes by decoded int, IF/CASE branches preserve NULL properly.
    const mix_ok_tla =
        \\---- MODULE MixedIntNullOk ----
        \\EXTENDS Naturals, Sequences
        \\CONSTANT NULL
        \\VARIABLES x, y, s, ok
        \\Init == x = NULL /\ y = 0 /\ s = <<10, 20>> /\ ok = TRUE
        \\Next ==
        \\  \/ (x = NULL /\ x' = 0 /\ y' = 0 /\ UNCHANGED s /\ ok' = (~(x = y) /\ ~(y = x)))
        \\  \/ (x = 0 /\ x' = 1 /\ y' = x + 1 /\ UNCHANGED s /\ ok' = (x = y /\ y = x))
        \\  \/ (x = 1 /\ x' = 1 /\ y' = 1 /\ UNCHANGED s /\
        \\      ok' = (s[x] = 10 /\ (IF y = 1 THEN x ELSE 0) = 1))
        \\TypeOK ==
        \\  /\ x \in {NULL, 0, 1} /\ y \in 0..1
        \\  /\ s \in Seq(10..20) /\ Len(s) <= 2 /\ ok \in BOOLEAN
        \\Inv ==
        \\  /\ ok
        \\  /\ ((x = NULL) => (~(x = 0) /\ ~(0 = x) /\ ~(x = y) /\ ~(y = x) /\
        \\                     ~((IF y = 0 THEN x ELSE 0) = 0)))
        \\  /\ ((x = 0 /\ y = 0) => (x = y /\ y = x /\
        \\                           (IF y = 0 THEN x ELSE y) = 0 /\
        \\                           (CASE x = 0 -> x [] OTHER -> y) = 0))
        \\====
    ;
    const mix_cfg = "CONSTANT NULL = NULL\nINIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\n";
    var env_m: gpu_ir.LoadedEnv = undefined;
    try env_m.load_buffers(gpa, io, mix_ok_tla, mix_cfg);
    defer env_m.deinit(gpa);
    var prog_m = try try_lower_extended(gpa, &env_m.env, .{}, &diag);
    defer prog_m.deinit(gpa);
    const res_m = try gpu_sim.run_sim(gpa, &prog_m, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_m.violation);
    try testing.expectEqual(@as(u64, 3), res_m.distinct);

    // `NULL + 1` must trigger runtime_bail (never silently compute `0 + 1 = 1`).
    const null_add_tla =
        \\---- MODULE NullAddBail ----
        \\EXTENDS Naturals
        \\CONSTANT NULL
        \\VARIABLES x, y
        \\Init == x = NULL /\ y = 0
        \\Next == y' = x + 1 /\ UNCHANGED x
        \\TypeOK == x \in {NULL, 0, 1} /\ y \in 0..2
        \\====
    ;
    const null_cfg = "CONSTANT NULL = NULL\nINIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var env_na: gpu_ir.LoadedEnv = undefined;
    try env_na.load_buffers(gpa, io, null_add_tla, null_cfg);
    defer env_na.deinit(gpa);
    var prog_na = try try_lower_extended(gpa, &env_na.env, .{}, &diag);
    defer prog_na.deinit(gpa);
    const res_na = try gpu_sim.run_sim(gpa, &prog_na, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_na.violation);

    // `s[NULL]` must trigger runtime_bail (never index by raw enum code 0).
    const null_idx_tla =
        \\---- MODULE NullSeqIdxBail ----
        \\EXTENDS Naturals, Sequences
        \\CONSTANT NULL
        \\VARIABLES x, y, s
        \\Init == x = NULL /\ y = 1 /\ s = <<1, 2>>
        \\Next == y' = s[x] /\ UNCHANGED <<x, s>>
        \\TypeOK == x \in {NULL, 1, 2} /\ y \in 1..2 /\ s \in Seq(1..2) /\ Len(s) <= 2
        \\====
    ;
    var env_ni: gpu_ir.LoadedEnv = undefined;
    try env_ni.load_buffers(gpa, io, null_idx_tla, null_cfg);
    defer env_ni.deinit(gpa);
    var prog_ni = try try_lower_extended(gpa, &env_ni.env, .{}, &diag);
    defer prog_ni.deinit(gpa);
    const res_ni = try gpu_sim.run_sim(gpa, &prog_ni, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_ni.violation);

    // Distinct enum domains `{"x","y"}` vs `{"y","z"}`: `"x" = "y"` is FALSE, `"y" = "y"` TRUE.
    const enum_tla =
        \\---- MODULE DistinctEnumEq ----
        \\EXTENDS Naturals
        \\VARIABLES a, b, eq_ab
        \\Init == a = "x" /\ b = "y" /\ eq_ab = FALSE
        \\Next ==
        \\  \/ (a = "x" /\ b = "y" /\ a' = "y" /\ b' = "y" /\ eq_ab' = (a = b))
        \\  \/ (a = "y" /\ b = "y" /\ a' = "y" /\ b' = "z" /\ eq_ab' = (a = b))
        \\  \/ (a = "y" /\ b = "z" /\ a' = "y" /\ b' = "z" /\ eq_ab' = (a = b))
        \\TypeOK == a \in {"x", "y"} /\ b \in {"y", "z"} /\ eq_ab \in BOOLEAN
        \\Inv ==
        \\  /\ ((a = "x" /\ b = "y") => ~(a = b))
        \\  /\ ((a = "y" /\ b = "y") => (a = b))
        \\  /\ ((a = "y" /\ b = "z") => ~(a = b))
        \\====
    ;
    var env_e: gpu_ir.LoadedEnv = undefined;
    try env_e.load_buffers(gpa, io, enum_tla, "INIT Init\nNEXT Next\nINVARIANTS TypeOK Inv\n");
    defer env_e.deinit(gpa);
    var prog_e = try try_lower_extended(gpa, &env_e.env, .{}, &diag);
    defer prog_e.deinit(gpa);
    const res_e = try gpu_sim.run_sim(gpa, &prog_e, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_e.violation);
    try testing.expectEqual(@as(u64, 4), res_e.distinct);

    // Incomparable `int` vs `str_v` equality must bail (never silently evaluate to FALSE).
    const bad_eq_tla =
        \\---- MODULE IncompatIntStrEq ----
        \\EXTENDS Naturals
        \\VARIABLES a, n
        \\Init == a = "x" /\ n = 0
        \\Next == (a = n) /\ UNCHANGED <<a, n>>
        \\TypeOK == a \in {"x", "y"} /\ n \in 0..1
        \\====
    ;
    var env_be: gpu_ir.LoadedEnv = undefined;
    try env_be.load_buffers(gpa, io, bad_eq_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_be.deinit(gpa);
    if (try_lower_extended(gpa, &env_be.env, .{}, &diag)) |prog_be_val| {
        var prog_be = prog_be_val;
        defer prog_be.deinit(gpa);
        try testing.expect(prog_be.host_regions.len > 0);
        const res_be = try gpu_sim.run_sim(gpa, &prog_be, .{});
        try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_be.violation);
    } else |err| {
        try testing.expectEqual(error.GpuUnsupported, err);
    }
}

test "gpu_lower: CASE without OTHER emits immediate bail, seq cap >64 bails, has_at in CASE/LET" {
    const testing = std.testing;
    const gpu_sim = @import("gpu_sim.zig");
    const gpa = testing.allocator;
    const io = testing.io;
    var diag: LowerDiag = .{};

    // P0 #4a: `(CASE x = 1 -> x' = 1) /\ (y = 2)` at `x=0, y=0` must runtime_bail.
    const c1_tla =
        \\---- MODULE CaseBailBeforeLaterGuard ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == (CASE x = 1 -> x' = 1) /\ (y = 2) /\ UNCHANGED y
        \\TypeOK == x \in 0..1 /\ y \in 0..2
        \\====
    ;
    var env_c1: gpu_ir.LoadedEnv = undefined;
    try env_c1.load_buffers(gpa, io, c1_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_c1.deinit(gpa);
    var prog_c1 = try try_lower_extended(gpa, &env_c1.env, .{}, &diag);
    defer prog_c1.deinit(gpa);
    const res_c1 = try gpu_sim.run_sim(gpa, &prog_c1, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_c1.violation);

    // P0 #4b: `(CASE x = 1 -> x' = 1) /\ (x = 1)` at `x=0` must NOT be hoisted/pruned away!
    const c2_tla =
        \\---- MODULE CaseBailNotHoistPruned ----
        \\EXTENDS Naturals
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (CASE x = 1 -> x' = 1) /\ (x = 1)
        \\TypeOK == x \in 0..1
        \\====
    ;
    var env_c2: gpu_ir.LoadedEnv = undefined;
    try env_c2.load_buffers(gpa, io, c2_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_c2.deinit(gpa);
    var prog_c2 = try try_lower_extended(gpa, &env_c2.env, .{}, &diag);
    defer prog_c2.deinit(gpa);
    const res_c2 = try gpu_sim.run_sim(gpa, &prog_c2, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res_c2.violation);

    // P0 #4c: `(y = 2) /\ (CASE x = 1 -> x' = 1)` at `x=0, y=0` short-circuits FALSE (deadlock).
    const c3_tla =
        \\---- MODULE GuardBeforeCaseShortCircuits ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == (y = 2) /\ (CASE x = 1 -> x' = 1) /\ UNCHANGED y
        \\TypeOK == x \in 0..1 /\ y \in 0..2
        \\====
    ;
    var env_c3: gpu_ir.LoadedEnv = undefined;
    try env_c3.load_buffers(gpa, io, c3_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_c3.deinit(gpa);
    var prog_c3 = try try_lower_extended(gpa, &env_c3.env, .{}, &diag);
    defer prog_c3.deinit(gpa);
    const res_c3 = try gpu_sim.run_sim(gpa, &prog_c3, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.deadlock, res_c3.violation);

    // P0 #4d: primed guard in CASE without OTHER bails cleanly at lowering time.
    const c4_tla =
        \\---- MODULE CasePrimedGuardNoOther ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\Init == x = 0 /\ y = 0
        \\Next == x' = 0 /\ CASE x' = 1 -> y' = 1
        \\TypeOK == x \in 0..1 /\ y \in 0..1
        \\====
    ;
    var env_c4: gpu_ir.LoadedEnv = undefined;
    try env_c4.load_buffers(gpa, io, c4_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_c4.deinit(gpa);
    try testing.expectError(
        error.GpuUnsupported,
        try_lower_extended(gpa, &env_c4.env, .{}, &diag),
    );

    // P1 #3: capacity > 64 rejects in compute_bits, record_seq_cap, and Len(q) <= 64 invariant.
    {
        var dp: DomPool = .{ .gpa = gpa };
        defer dp.nodes.deinit(gpa);
        const elem_id = try dp.add(.boolean);
        _ = try dp.add(.{ .sequence = .{ .elem = elem_id, .capacity = 65 } });
        try testing.expectError(error.Bail, dp.compute_bits());

        var vinfo = [_]VarLayoutInfo{.{}};
        record_seq_cap(&vinfo, 0, 64, true);
        try testing.expectEqual(@as(u16, 0), vinfo[0].seq_cap);
        record_seq_cap(&vinfo, 0, 65, false);
        try testing.expectEqual(@as(u16, 0), vinfo[0].seq_cap);
        record_seq_cap(&vinfo, 0, 63, true);
        try testing.expectEqual(@as(u16, 64), vinfo[0].seq_cap);
    }

    const len64_tla =
        \\---- MODULE SeqLen64Inv ----
        \\EXTENDS Naturals, Sequences
        \\VARIABLE q
        \\Init == q = <<>>
        \\Next == IF Len(q) < 2 THEN q' = Append(q, 0) ELSE q' = <<>>
        \\TypeOK == q \in Seq(0..1) /\ Len(q) <= 64
        \\====
    ;
    var env_64: gpu_ir.LoadedEnv = undefined;
    try env_64.load_buffers(gpa, io, len64_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_64.deinit(gpa);
    try testing.expectError(
        error.GpuUnsupported,
        try_lower_extended(gpa, &env_64.env, .{}, &diag),
    );

    // P1 #5: `has_at_in_term` detects `@` inside CASE and LET defs in dynamic EXCEPT!
    const at_tla =
        \\---- MODULE AtInCaseAndLet ----
        \\EXTENDS Naturals
        \\VARIABLES f, idx
        \\Init == f = [i \in 1..2 |-> 0] /\ idx = 1
        \\Next ==
        \\  \/ (idx = 1 /\ idx' = 2 /\ f' = [f EXCEPT ![idx] = CASE @ = 0 -> 1 [] OTHER -> 0])
        \\  \/ (idx = 2 /\ idx' = 1 /\ f' = [f EXCEPT ![idx] = LET v == @ + 1 IN v % 2])
        \\TypeOK == f \in [1..2 -> 0..1] /\ idx \in 1..2
        \\====
    ;
    var env_at: gpu_ir.LoadedEnv = undefined;
    try env_at.load_buffers(gpa, io, at_tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer env_at.deinit(gpa);
    var prog_at = try try_lower_extended(gpa, &env_at.env, .{}, &diag);
    defer prog_at.deinit(gpa);
    const res_at = try gpu_sim.run_sim(gpa, &prog_at, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res_at.violation);
    try testing.expectEqual(@as(u64, 4), res_at.distinct);
}

test "gpu_lower: exact witness count through LET, nested filter, forall, and short-circuit" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const gpu_sim = @import("gpu_sim.zig");
    const tla =
        \\---- MODULE WitnessExact ----
        \\EXTENDS Integers
        \\VARIABLES msgs, val
        \\Msgs == [t: {"1b"}, b: 0..2, mb: -1..1]
        \\Init == msgs = {[t |-> "1b", b |-> 0, mb |-> 0],
        \\                [t |-> "1b", b |-> 1, mb |-> 1],
        \\                [t |-> "1b", b |-> 2, mb |-> -1]} /\ val = 0
        \\Next ==
        \\  \/ /\ LET Q == {m \in msgs : m.t = "1b"}
        \\            Qv == {m \in Q : m.mb >= 0}
        \\        IN  \E m \in Qv : val' = m.mb + 1
        \\     /\ UNCHANGED msgs
        \\  \/ /\ (\A k \in 0..1 : \E m \in msgs : m.b >= k)
        \\     /\ val' = 2
        \\     /\ UNCHANGED msgs
        \\  \/ /\ (val = 9 /\ \E m \in msgs : m.b >= 0)
        \\     /\ val' = 0
        \\     /\ UNCHANGED msgs
        \\TypeOK == msgs \subseteq Msgs /\ val \in 0..2
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, "INIT Init\nNEXT Next\nINVARIANT TypeOK\n");
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.exact_generated);
    try testing.expectEqual(@as(usize, 0), prog.host_regions.len);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expectEqual(@as(u64, 3), res.distinct);
    try testing.expectEqual(@as(u64, 10), res.generated);
}

test "gpu_lower: ReadersWriters sequence SelectSeq/ToSet/Head-tuple/bitset-union lowers pure" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const gpu_sim = @import("gpu_sim.zig");
    const tla =
        \\---- MODULE RWSmall ----
        \\EXTENDS FiniteSets, Naturals, Sequences
        \\VARIABLES readers, writers, waiting
        \\Actors == 1..2
        \\ToSet(s) == { s[i] : i \in DOMAIN s }
        \\read(s) == s[1] = "read"
        \\write(s) == s[1] = "write"
        \\WaitingToRead == { p[2] : p \in ToSet(SelectSeq(waiting, read)) }
        \\WaitingToWrite == { p[2] : p \in ToSet(SelectSeq(waiting, write)) }
        \\TryRead(a) == a \notin WaitingToRead /\ waiting' = Append(waiting, <<"read", a>>)
        \\              /\ UNCHANGED <<readers, writers>>
        \\TryWrite(a) == a \notin WaitingToWrite /\ waiting' = Append(waiting, <<"write", a>>)
        \\               /\ UNCHANGED <<readers, writers>>
        \\ReadOrWrite ==
        \\  /\ waiting /= <<>> /\ writers = {}
        \\  /\ LET pair == Head(waiting)
        \\         actor == pair[2]
        \\     IN CASE pair[1] = "read" ->
        \\               (readers' = readers \cup {actor} /\ waiting' = Tail(waiting)
        \\                /\ UNCHANGED writers)
        \\          [] pair[1] = "write" ->
        \\               (readers = {} /\ writers' = writers \cup {actor}
        \\                /\ waiting' = Tail(waiting) /\ UNCHANGED readers)
        \\Stop == \E a \in readers \cup writers :
        \\  IF a \in readers THEN readers' = readers \ {a} /\ UNCHANGED <<writers, waiting>>
        \\  ELSE writers' = writers \ {a} /\ UNCHANGED <<readers, waiting>>
        \\Init == readers = {} /\ writers = {} /\ waiting = <<>>
        \\Next == (\E a \in Actors : TryRead(a)) \/ (\E a \in Actors : TryWrite(a))
        \\        \/ ReadOrWrite \/ Stop
        \\TypeOK == readers \subseteq Actors /\ writers \subseteq Actors
        \\          /\ waiting \in Seq({"read", "write"} \times Actors)
        \\Safety == ~(readers /= {} /\ writers /= {}) /\ Cardinality(writers) <= 1
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(
        gpa,
        io,
        tla,
        "INIT Init\nNEXT Next\nINVARIANT TypeOK\nINVARIANT Safety\n",
    );
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.exact_generated);
    try testing.expectEqual(@as(usize, 0), prog.host_regions.len);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expect(res.distinct > 50);
}

test "gpu_lower: small-group symmetry lowering and >24 / SYMMETRY+VIEW declines" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const tla_ok =
        \\---- MODULE SymSmall ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N
        \\VARIABLES ldr, seen, f, q
        \\Sym == Permutations(N)
        \\Init == ldr \in N /\ seen = {ldr} /\ f = [n \in N |-> 0] /\ q = <<>>
        \\Next == \E n \in N :
        \\  /\ ldr' = n /\ seen' = seen \cup {n}
        \\  /\ f' = [f EXCEPT ![n] = (@ + 1) % 2]
        \\  /\ q' = IF Len(q) < 2 THEN Append(q, n) ELSE Tail(q)
        \\TypeOK == ldr \in N /\ seen \subseteq N /\ f \in [N -> 0..1]
        \\          /\ q \in Seq(N) /\ Len(q) <= 2
        \\====
    ;
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(
        gpa,
        io,
        tla_ok,
        "CONSTANTS N = {n1, n2, n3, n4}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
    );
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var sym: ?jrt.JitSym = null;
    defer if (sym) |*s| s.deinit(gpa);
    var prog = try try_lower_extended_with_sym(gpa, &loaded.env, .{}, &diag, &sym);
    defer prog.deinit(gpa);
    try testing.expect(sym != null);
    try testing.expectEqual(@as(u8, 23), sym.?.perm_count);

    // |G| = 120 > 24 must decline cleanly.
    var loaded5: gpu_ir.LoadedEnv = undefined;
    try loaded5.load_buffers(
        gpa,
        io,
        tla_ok,
        "CONSTANTS N = {n1,n2,n3,n4,n5}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\n",
    );
    defer loaded5.deinit(gpa);
    var diag5: LowerDiag = .{};
    var sym5: ?jrt.JitSym = null;
    defer if (sym5) |*s| s.deinit(gpa);
    try testing.expectError(
        error.GpuUnsupported,
        try_lower_extended_with_sym(gpa, &loaded5.env, .{}, &diag5, &sym5),
    );
    try testing.expect(std.mem.indexOf(u8, diag5.reason, "|G| <= 24") != null);

    // SYMMETRY + VIEW must decline cleanly.
    const tla_v =
        \\---- MODULE SymSmall ----
        \\EXTENDS Naturals, Sequences, TLC
        \\CONSTANTS N
        \\VARIABLES ldr, seen, f, q
        \\Sym == Permutations(N)
        \\V == ldr
        \\Init == ldr \in N /\ seen = {ldr} /\ f = [n \in N |-> 0] /\ q = <<>>
        \\Next == \E n \in N :
        \\  /\ ldr' = n /\ seen' = seen \cup {n}
        \\  /\ f' = [f EXCEPT ![n] = (@ + 1) % 2]
        \\  /\ q' = IF Len(q) < 2 THEN Append(q, n) ELSE Tail(q)
        \\TypeOK == ldr \in N /\ seen \subseteq N /\ f \in [N -> 0..1]
        \\          /\ q \in Seq(N) /\ Len(q) <= 2
        \\====
    ;
    var loaded_v: gpu_ir.LoadedEnv = undefined;
    try loaded_v.load_buffers(
        gpa,
        io,
        tla_v,
        "CONSTANTS N = {n1,n2}\nINIT Init\nNEXT Next\nINVARIANT TypeOK\nSYMMETRY Sym\nVIEW V\n",
    );
    defer loaded_v.deinit(gpa);
    var diag_v: LowerDiag = .{};
    var sym_v: ?jrt.JitSym = null;
    defer if (sym_v) |*s| s.deinit(gpa);
    try testing.expectError(
        error.GpuUnsupported,
        try_lower_extended_with_sym(gpa, &loaded_v.env, .{}, &diag_v, &sym_v),
    );
    try testing.expect(std.mem.indexOf(u8, diag_v.reason, "VIEW") != null);
}

test "gpu_lower: high-action host-region budget declines early while pure high-action lowers" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    var pure_buf: std.Io.Writer.Allocating = .init(gpa);
    defer pure_buf.deinit();
    var host_buf: std.Io.Writer.Allocating = .init(gpa);
    defer host_buf.deinit();
    const header =
        \\---- MODULE ManyActs ----
        \\EXTENDS Naturals
        \\VARIABLES x, y
        \\RECURSIVE RecAdd(_)
        \\RecAdd(n) == IF n = 0 THEN 0 ELSE RecAdd(n - 1) + 1
        \\TypeOK == x \in 0..27 /\ y \in 0..2
        \\Init == x = 0 /\ y = 0
        \\Next ==
        \\
    ;
    try pure_buf.writer.writeAll(header);
    try host_buf.writer.writeAll(header);
    for (0..28) |i| {
        try pure_buf.writer.print(
            "  \\/ (x = {d} /\\ x' = {d} /\\ UNCHANGED y)\n",
            .{ i, (i + 1) % 28 },
        );
        if (i == 0) {
            try host_buf.writer.writeAll(
                "  \\/ (x = 0 /\\ x' = 1 /\\ y' = RecAdd(y))\n",
            );
        } else {
            try host_buf.writer.print(
                "  \\/ (x = {d} /\\ x' = {d} /\\ UNCHANGED y)\n",
                .{ i, (i + 1) % 28 },
            );
        }
    }
    try pure_buf.writer.writeAll("====\n");
    try host_buf.writer.writeAll("====\n");
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

    var env_pure: gpu_ir.LoadedEnv = undefined;
    try env_pure.load_buffers(gpa, io, pure_buf.written(), cfg);
    defer env_pure.deinit(gpa);
    var diag_p: LowerDiag = .{};
    var prog_p = try try_lower_extended(gpa, &env_pure.env, .{}, &diag_p);
    defer prog_p.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), prog_p.host_regions.len);
    try testing.expectEqual(@as(usize, 28), prog_p.actions.len);

    var env_host: gpu_ir.LoadedEnv = undefined;
    try env_host.load_buffers(gpa, io, host_buf.written(), cfg);
    defer env_host.deinit(gpa);
    var diag_h: LowerDiag = .{};
    try testing.expectError(
        error.GpuUnsupported,
        try_lower_extended(gpa, &env_host.env, .{}, &diag_h),
    );
    try testing.expect(std.mem.indexOf(u8, diag_h.reason, "budget") != null);
}

test "gpu_lower: forall guard short-circuits without multiplying inner disjuncts" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const gpu_sim = @import("gpu_sim.zig");
    const pipeline = @import("pipeline.zig");
    const tla =
        \\---- MODULE ForallShortCircuit ----
        \\EXTENDS Integers
        \\VARIABLE x
        \\Init == x = 0
        \\Next == (\A k \in 0..1 : (k = 0 \/ 1 \div k = 1)) /\ x' = (x + 1) % 3
        \\TypeOK == x \in 0..2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expect(prog.exact_generated);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);
    try testing.expectEqual(@as(u64, 3), res.distinct);
    try testing.expectEqual(@as(u64, 4), res.generated);

    var gen = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer gen.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, gen.status);
    try testing.expectEqual(gen.distinct, res.distinct);
    try testing.expectEqual(gen.generated, res.generated);
}

test "gpu_lower: non-int in DOMAIN seq bails on non-empty and returns FALSE on empty" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const gpu_sim = @import("gpu_sim.zig");
    const pipeline = @import("pipeline.zig");
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";

    const tla_nonempty =
        \\---- MODULE NonIntDomNonEmpty ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES q, b
        \\Init == q = <<1>> /\ b = FALSE
        \\Next == b' = ("a" \in DOMAIN q) /\ q' = q
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 1 /\ b \in BOOLEAN
        \\====
    ;
    var loaded1: gpu_ir.LoadedEnv = undefined;
    try loaded1.load_buffers(gpa, io, tla_nonempty, cfg);
    defer loaded1.deinit(gpa);
    var diag1: LowerDiag = .{};
    var prog1 = try try_lower_extended(gpa, &loaded1.env, .{}, &diag1);
    defer prog1.deinit(gpa);
    const res1 = try gpu_sim.run_sim(gpa, &prog1, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.runtime_bail, res1.violation);
    var gen1 = pipeline.check_buffers(gpa, io, tla_nonempty, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer gen1.deinit(gpa);
    var auto1 = pipeline.check_buffers(gpa, io, tla_nonempty, cfg, .{
        .workers = 1,
        .tier_mode = .auto,
    });
    defer auto1.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.runtime_error, gen1.status);
    try testing.expectEqual(types.CheckStatus.runtime_error, auto1.status);
    try testing.expectEqual(@as(u8, 75), gen1.exit_code());
    try testing.expectEqual(@as(u8, 75), auto1.exit_code());

    const tla_empty =
        \\---- MODULE NonIntDomEmpty ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES q, b
        \\Init == q = <<>> /\ b = FALSE
        \\Next == b' = ("a" \in DOMAIN q) /\ q' = q
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 1 /\ b \in BOOLEAN
        \\====
    ;
    var loaded2: gpu_ir.LoadedEnv = undefined;
    try loaded2.load_buffers(gpa, io, tla_empty, cfg);
    defer loaded2.deinit(gpa);
    var diag2: LowerDiag = .{};
    var prog2 = try try_lower_extended(gpa, &loaded2.env, .{}, &diag2);
    defer prog2.deinit(gpa);
    const res2 = try gpu_sim.run_sim(gpa, &prog2, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res2.violation);
    try testing.expectEqual(@as(u64, 1), res2.distinct);
    try testing.expectEqual(@as(u64, 2), res2.generated);

    var gen2 = pipeline.check_buffers(gpa, io, tla_empty, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer gen2.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, gen2.status);
    try testing.expectEqual(gen2.distinct, res2.distinct);
    try testing.expectEqual(gen2.generated, res2.generated);
}

test "gpu_lower: seq EXCEPT guards value evaluation with 1 <= idx <= Len(seq)" {
    const testing = std.testing;
    const gpa = testing.allocator;
    const io = testing.io;
    const gpu_sim = @import("gpu_sim.zig");
    const pipeline = @import("pipeline.zig");
    const tla =
        \\---- MODULE SeqExceptOob ----
        \\EXTENDS Integers, Sequences
        \\VARIABLES q, x
        \\Init == q = <<1>> /\ x = 0
        \\Next ==
        \\  \/ (x = 0 /\ q' = [q EXCEPT ![0] = 1 \div 0] /\ x' = 1)
        \\  \/ (x = 1 /\ q' = [q EXCEPT ![2] = 1 \div 0] /\ x' = 2)
        \\  \/ (x = 2 /\ q' = [q EXCEPT ![1] = 2] /\ x' = 0)
        \\TypeOK == q \in Seq(1..2) /\ Len(q) <= 2 /\ x \in 0..2
        \\====
    ;
    const cfg = "INIT Init\nNEXT Next\nINVARIANT TypeOK\n";
    var loaded: gpu_ir.LoadedEnv = undefined;
    try loaded.load_buffers(gpa, io, tla, cfg);
    defer loaded.deinit(gpa);
    var diag: LowerDiag = .{};
    var prog = try try_lower_extended(gpa, &loaded.env, .{}, &diag);
    defer prog.deinit(gpa);
    try testing.expectEqual(@as(usize, 1), prog.sequences.len);
    const res = try gpu_sim.run_sim(gpa, &prog, .{});
    try testing.expectEqual(gpu_sim.GpuViolationKind.none, res.violation);

    var gen = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .force_general,
    });
    defer gen.deinit(gpa);
    var auto = pipeline.check_buffers(gpa, io, tla, cfg, .{
        .workers = 1,
        .tier_mode = .auto,
    });
    defer auto.deinit(gpa);
    try testing.expectEqual(types.CheckStatus.ok, gen.status);
    try testing.expectEqual(types.CheckStatus.ok, auto.status);
    try testing.expectEqual(gen.distinct, res.distinct);
    try testing.expectEqual(gen.generated, res.generated);
    try testing.expectEqual(gen.distinct, auto.distinct);
    try testing.expectEqual(gen.generated, auto.generated);
}
