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
                    if (try self.expand_tuple_proj(cur, fa)) |nxt| {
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

    fn expand_tuple_proj(
        self: ExtCtx,
        cur: Term,
        fa: @FieldType(ast.Expr, "fcn_apply"),
    ) Err!?Term {
        assert(cur.env < self.env.cells.items.len);
        const fargs = self.args(fa.args);
        if (fargs.len != 1) return null;
        const iv = (try self.eval_const(cur.with(fargs[0]))) orelse return null;
        if (self.env.pool.tag(iv) != .int_v) return null;
        const k = self.env.pool.int_of(iv);
        if (k < 1) return null;
        const fcn_t = self.expand(cur.with(fa.fcn)) catch return null;
        const fn_e = self.expr(fcn_t);
        if (fn_e != .op or fn_e.op.kind != .tuple) return null;
        const elems = self.args(fn_e.op.args);
        const idx: usize = @intCast(k - 1);
        if (idx >= elems.len) return null;
        assert(elems[idx] < self.store.nodes.items.len);
        return fcn_t.with(elems[idx]);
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

    pub fn enumerate_set(self: ExtCtx, id: Id, limit: u32) Err![]const Id {
        assert(id != none);
        assert(limit > 0 and limit <= max_items);
        const p = &self.env.pool;
        if (!p.is_set(id) or !p.enumerable(id)) return error.Bail;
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

    fn build_one_dom(
        self: *DomPool,
        ctx: ExtCtx,
        work: *std.ArrayList(BuildWork),
        val: Id,
    ) Err!DomId {
        assert(val != none);
        assert(self.nodes.items.len < max_work);
        const p = &ctx.env.pool;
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
            else => blk: {
                const elems = try ctx.enumerate_set(val, max_items);
                if (elems.len == 0) return error.Bail;
                if (range_of_ints(p, elems)) |r| break :blk try self.add(.{ .integer = r });
                if (elems.len == 2 and p.tag(elems[0]) == .bool_v and p.tag(elems[1]) == .bool_v) {
                    break :blk try self.add(.boolean);
                }
                break :blk try self.add(.{ .enumeration = elems });
            },
        };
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
                .sequence => |*s| s.capacity = cap,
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
                    if (s.capacity == 0) return error.Bail;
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
                        const bterm = try ctx.bind_bound(t, bounds[0], elems[0]);
                        try work.append(ctx.gpa, bterm.with(n.quant.body));
                    }
                }
            }
            continue;
        }
        if (n == .op and (n.op.kind == .in_set or n.op.kind == .subseteq)) {
            try try_record_var_dom(ctx, pool, vars, t, n.op.kind, ctx.args(n.op.args), from_inv);
            continue;
        }
        if (n == .op and (n.op.kind == .le or n.op.kind == .lt)) {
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

fn try_record_len_bound(
    ctx: ExtCtx,
    vars: []VarLayoutInfo,
    t: Term,
    kind: ast.OpKind,
    xs: []const ast.NodeId,
    from_inv: bool,
) Err!void {
    assert(kind == .le or kind == .lt);
    if (xs.len != 2) return;
    const lhs = try ctx.expand(t.with(xs[0]));
    const ln = ctx.expr(lhs);
    if (ln != .apply or ln.apply.module_alias != none) return;
    if (!std.mem.eql(u8, ctx.env.strings.get(ln.apply.op_name), "Len")) return;
    const largs = ctx.args(ln.apply.args);
    if (largs.len != 1) return;
    const vi = (try root_var_of_expr(ctx, lhs.with(largs[0]))) orelse return;
    const rhs_v = (try ctx.eval_const(t.with(xs[1]))) orelse return;
    if (ctx.env.pool.tag(rhs_v) != .int_v) return;
    const bound = ctx.env.pool.int_of(rhs_v);
    const max_len: i64 = if (kind == .le) bound else bound - 1;
    if (max_len < 0 or max_len > 64) return;
    const cap: u16 = @intCast(max_len + @as(i64, if (from_inv) 1 else 0));
    assert(cap <= 65);
    if (vars[vi].seq_cap == 0 or cap < vars[vi].seq_cap) {
        vars[vi].seq_cap = cap;
        vars[vi].seq_from_inv = from_inv;
    }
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
const FcnEntry = struct { off: u16, layout_id: u32 };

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

    fn find_fcn(self: *const LayoutTables, off: u16) ?u32 {
        assert(self.fcn_by_off.items.len == self.functions.items.len);
        assert(off < 512);
        for (self.fcn_by_off.items) |e| if (e.off == off) return e.layout_id;
        return null;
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
                        const lid: u32 = @intCast(self.functions.items.len);
                        const kr = range_of_ints(p, f.keys);
                        if (kr) |r| {
                            try self.functions.append(gpa, .{
                                .first = ef,
                                .count = @intCast(f.keys.len),
                                .key_base = r.lo,
                                .stride = f.elem_bits,
                            });
                            try self.fcn_by_off.append(gpa, .{ .off = it.off, .layout_id = lid });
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
    host_regions: std.ArrayList(gpu_ir.HostRegion) = .empty,
    tape_start: u32 = 0,
    binds: std.ArrayList(SymBinding) = .empty,
    next_local: u4 = 0,
    prime_depth: u32 = 0,
    at_place: ?Place = null,
    exact_generated: bool = true,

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
                if (fargs.len != 1 or step_len >= steps.len) return null;
                const kv = (try self.ctx.eval_const(cur.with(fargs[0]))) orelse return null;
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

    /// Resolves a term to a finite `[]const BitItem` (wide/narrow subset place or filtered set).
    fn resolve_bit_set(self: *ExtCompiler, root: Term) Err!?[]const BitItem {
        assert(root.node < self.ctx.store.nodes.items.len);
        const rn = self.ctx.expr(root);
        if (rn == .ident and rn.ident.module_alias == none) {
            if (self.lookup_sym(rn.ident.name)) |sb| {
                switch (sb.kind) {
                    .filtered_set => |items| return items,
                    .term_alias => |al| return self.resolve_bit_set_flat(al),
                    .local_val => return null,
                }
            }
        }
        const t = try self.ctx.expand(root);
        const n = self.ctx.expr(t);
        if (n == .ident and n.ident.module_alias == none) {
            if (self.lookup_sym(n.ident.name)) |sb| {
                switch (sb.kind) {
                    .filtered_set => |items| return items,
                    .term_alias => |al| return self.resolve_bit_set_flat(al),
                    .local_val => return null,
                }
            }
        }
        return self.resolve_bit_set_flat(t);
    }

    fn resolve_bit_set_flat(self: *ExtCompiler, root: Term) Err!?[]const BitItem {
        assert(root.node < self.ctx.store.nodes.items.len);
        const t = try self.ctx.expand(root);
        const n = self.ctx.expr(t);
        if (n == .set_filter) {
            const base_t = try self.ctx.expand(t.with(n.set_filter.bound.set_node));
            const base_place = (try self.resolve_place(base_t)) orelse return null;
            const bnode = self.pool.nodes.items[base_place.dom];
            if (bnode.kind != .subset) return null;
            const elems = bnode.kind.subset;
            var out: std.ArrayList(BitItem) = .empty;
            for (elems, 0..) |el, idx| {
                const bt = try self.ctx.bind_bound(t, n.set_filter.bound, el);
                const keep = try self.eval_static_filter(bt.with(n.set_filter.pred));
                if (keep == null) return null;
                if (keep.?) {
                    try out.append(self.ctx.gpa, .{
                        .bit_off = base_place.off + @as(u16, @intCast(idx)),
                        .val = el,
                        .source = base_place.source,
                    });
                }
            }
            return out.items;
        }
        if (n == .op and n.op.kind == .set_diff) {
            const xs = self.ctx.args(n.op.args);
            if (xs.len == 2) {
                if (try self.resolve_bit_set_flat(t.with(xs[0]))) |base_items| {
                    if (try self.ctx.eval_const(t.with(xs[1]))) |rv| {
                        const rem = try self.ctx.enumerate_set(rv, max_items);
                        var out: std.ArrayList(BitItem) = .empty;
                        for (base_items) |bi| {
                            if ((try self.ctx.find_val(rem, bi.val)) == null) {
                                try out.append(self.ctx.gpa, bi);
                            }
                        }
                        return out.items;
                    }
                }
            }
        }
        if (try self.resolve_place(t)) |pl| {
            const bnode = self.pool.nodes.items[pl.dom];
            if (bnode.kind == .subset) {
                const elems = bnode.kind.subset;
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
        }
        assert(t.env < self.ctx.env.cells.items.len);
        return null;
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
            .int_v => .{ .int = .{ .lo = std.math.minInt(i32), .hi = std.math.maxInt(i32) } },
            else => error.Bail,
        };
    }

    // ---------------------------------------------------------------------
    // Iterative Scalar Expression Compiler (Zero Recursion via Explicit Stack)
    // ---------------------------------------------------------------------

    const ExprTask = union(enum) {
        eval: struct { term: Term, hint: ?ValKind = null },
        emit_op: GpuOp,
        patch: u32,
        after_if: struct { yes: Term, no: Term, hint: ?ValKind },
        after_if_yes: struct { no: Term, hint: ?ValKind, j_false: u32 },
        imp_after_lhs: Term,
        imp_after_rhs: u32,
        junc: *JuncState,
        junc_step: *JuncState,
        eq_cmp: struct { rhs: Term },
        ne_cmp: struct { rhs: Term },
        bin_int: struct { rhs: Term, op: GpuOp },
        set_bin: struct { rhs: Term, op: GpuOp },
        member_in_set: struct { set_term: Term },
        field_proj: ast.StrId,
        prime_pop,
        unch_check: Term,
        box_after_a: Term,
        box_after_unch: u32,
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

    const QuantState = struct {
        is_forall: bool,
        items: []const Id,
        bit_offs: ?[]const u16,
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

    const DynRecState = struct {
        term: Term,
        field_nodes: []const ast.FieldNode,
        target_elems: []const Id,
        target_base_off: u16,
        is_wide_bitset: bool,
        patch_bit_after: bool = false,
        field_names: []ast.StrId,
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
            .emit_op => |op| try self.emit(op),
            .patch => |at| self.patch_jump(at),
            .prime_pop => {
                assert(self.prime_depth > 0);
                self.prime_depth -= 1;
            },
            .after_if => |a| {
                const jf = try self.emit_jump(.{ .jump_if_false = 0 });
                try work.append(self.ctx.gpa, .{ .after_if_yes = .{
                    .no = a.no,
                    .hint = a.hint,
                    .j_false = jf,
                } });
                try work.append(self.ctx.gpa, .{ .eval = .{ .term = a.yes, .hint = a.hint } });
            },
            .after_if_yes => |a| {
                const jend = try self.emit_jump(.{ .jump = 0 });
                self.patch_jump(a.j_false);
                try work.append(self.ctx.gpa, .{ .patch = jend });
                try work.append(self.ctx.gpa, .{ .eval = .{ .term = a.no, .hint = a.hint } });
            },
            .imp_after_lhs => |rhs| {
                const jf = try self.emit_jump(.{ .jump_if_false = 0 });
                try work.append(self.ctx.gpa, .{ .imp_after_rhs = jf });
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
                if (task == .ne_cmp) try work.append(self.ctx.gpa, .{ .emit_op = .bool_not });
                try work.append(self.ctx.gpa, .{ .emit_op = .eq });
                const h = last_kind.*;
                try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = h } });
                last_kind.* = .boolean;
            },
            .bin_int => |b| {
                try work.append(self.ctx.gpa, .{ .emit_op = b.op });
                const ev: ExprTask = .{ .eval = .{ .term = b.rhs, .hint = any_int_kind } };
                try work.append(self.ctx.gpa, ev);
            },
            .set_bin => |sb| try self.step_set_bin(work, sb.rhs, sb.op, last_kind),
            .member_in_set => |m| try self.finish_member_in_set(work, m.set_term, last_kind),
            .field_proj => |fname| try self.emit_enum_field_proj(fname, last_kind),
            .unch_check => |vt| try self.push_unchanged_check(work, vt),
            .box_after_a => |vterm| try self.begin_box_unchanged(work, vterm),
            .box_after_unch => |hit| {
                const done = try self.emit_jump(.{ .jump = 0 });
                self.patch_jump(hit);
                try self.emit(.{ .push = 1 });
                self.patch_jump(done);
                last_kind.* = .boolean;
            },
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
            else => unreachable,
        }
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
            const read_op: GpuOp = if (self.prime_depth > 0)
                .{ .read_next_bit = bit }
            else
                .{ .read_bit = bit };
            try self.emit(read_op);
            qs.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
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
    ) Err!void {
        assert(vterm.node < self.ctx.store.nodes.items.len);
        assert(self.prime_depth <= 8);
        const hit = try self.emit_jump(.{ .jump_if_true = 0 });
        try work.append(self.ctx.gpa, .{ .box_after_unch = hit });
        try self.push_unchanged_check(work, vterm);
    }

    fn push_unchanged_check(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        raw_v: Term,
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
        const field_vals = try self.ctx.gpa.alloc(Id, recs.len);
        for (recs, field_vals) |rv, *dst| {
            dst.* = try extract_record_field(p, rv, fname);
        }
        const out_kind = try infer_slice_val_kind(self.ctx.gpa, p, field_vals);
        const start: u32 = @intCast(self.tables.values.items.len);
        for (field_vals) |fv| {
            try self.tables.values.append(
                self.ctx.gpa,
                try self.encode_const_for_kind(fv, out_kind),
            );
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
        assert(dr.idx <= dr.field_nodes.len);
        assert(dr.target_elems.len > 0);
        while (dr.idx < dr.field_nodes.len) {
            const fi = dr.idx;
            dr.idx += 1;
            const fn_node = dr.field_nodes[fi];
            dr.field_names[fi] = fn_node.name;
            const ft = dr.term.with(fn_node.node);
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
        assert(dr.cur_field_idx < dr.field_nodes.len);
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
        const fvals = try self.ctx.gpa.alloc(Id, dr.field_names.len);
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
            const rec_v = p.mk_record(dr.field_names, fvals) catch |err| return map_eval_err(err);
            const found = try self.ctx.find_val(dr.target_elems, rec_v);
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
            last_kind.* = vk;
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
                const eff_hint = hint orelse try self.infer_if_hint(
                    t.with(ie.then_br),
                    t.with(ie.else_br),
                );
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
            .apply => |ap| try self.compile_apply_node(work, t, ap, hint, last_kind),
            .field_access => |fa| try self.compile_field_access(work, t, fa, hint, last_kind),
            .quant => |q| try self.compile_quant_node(work, t, q, last_kind),
            .set_filter => |sf| try self.compile_set_filter_node(work, t, sf, last_kind),
            .set_map => |sm| try self.compile_set_map_node(t, sm, hint, last_kind),
            .choose => |ch| try self.compile_choose_or_minmax(work, t, ch, hint, last_kind),
            .let_in => |li| try self.compile_let_expr(work, t, li, hint),
            .record => |fields_r| try self.compile_dyn_record(work, t, fields_r, hint),
            .fcn_apply => |fa| try self.compile_dyn_fcn_apply(work, t, fa, last_kind),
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
                try work.append(self.ctx.gpa, .{ .imp_after_lhs = t.with(xs[1]) });
                const eval_t: ExprTask = .{ .eval = .{ .term = t.with(xs[0]), .hint = .boolean } };
                try work.append(self.ctx.gpa, eval_t);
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
            .unchanged => try self.push_unchanged_check(work, t.with(xs[0])),
            .set_enum => try self.compile_set_enum_node(t, xs, hint, last_kind),
            else => return error.Bail,
        }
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
                _ = try self.compile_expr(t.with(x), .{ .enum_vals = univ });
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
        // Special case: `seq = <<>>` / `seq # <<>>`!
        const lhs = try self.ctx.expand(t.with(xs[0]));
        const rhs = try self.ctx.expand(t.with(xs[1]));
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
            // Put non-constant first so its ValKind guides the constant's encoding!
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
        // State element in constant set (`x \in 0..5`) or state narrow set!
        try work.append(self.ctx.gpa, .{ .member_in_set = .{ .set_term = set_t } });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = elem_t, .hint = null } });
        assert(work.items.len >= 2);
    }

    fn step_set_bin(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        rhs: Term,
        op: GpuOp,
        last_kind: *ValKind,
    ) Err!void {
        assert(rhs.node < self.ctx.store.nodes.items.len);
        if (last_kind.* == .narrow_set) {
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
        }
        try work.append(self.ctx.gpa, .{ .emit_op = op });
        const h = last_kind.*;
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = rhs, .hint = h } });
        assert(work.items.len >= 2);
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
        _ = try self.compile_expr(bt.with(sf.pred), .boolean);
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
            if (last_kind.* == .int) {
                if (range_of_ints(&self.ctx.env.pool, elems)) |r| {
                    try self.emit(.{ .int_in_range = r });
                    last_kind.* = .boolean;
                    return;
                }
            }
            const start: u32 = @intCast(self.tables.values.items.len);
            for (elems) |el| {
                const enc = self.encode_const_for_kind(el, last_kind.*) catch |err| switch (err) {
                    error.Bail => continue,
                    error.OutOfMemory => return error.OutOfMemory,
                };
                try self.tables.values.append(self.ctx.gpa, enc);
            }
            const count = self.tables.values.items.len - start;
            if (count == 0) {
                try self.emit(.drop);
                try self.emit(.{ .push = 0 });
            } else {
                try self.emit(.{ .int_in_slice = .{
                    .start = start,
                    .len = @intCast(count),
                } });
            }
            last_kind.* = .boolean;
            return;
        }
        return error.Bail;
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
                const pl = (try self.resolve_place(t.with(xs[0]))) orelse return error.Bail;
                const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
                try self.emit(.{ .seq_len = .{ .layout = lid, .source = pl.source } });
                const cap = self.tables.sequences.items[lid].capacity;
                last_kind.* = .{ .int = .{ .lo = 0, .hi = cap } };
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
        try work.append(self.ctx.gpa, .{ .field_proj = fa.field });
        try work.append(self.ctx.gpa, .{ .eval = .{ .term = rec_t, .hint = null } });
        assert(work.items.len >= 2);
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
        if (try self.try_compile_minmax_choose(t, ch, last_kind)) return;
        try self.compile_choose_node(work, t, ch, null, hint, last_kind);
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
        const sn = self.ctx.expr(set_t);
        if (sn != .op or sn.op.kind != .set_enum) return false;
        const items = self.ctx.args(sn.op.args);
        if (items.len != 2) return false;
        const want_min = (try self.match_minmax_cmp(t, ch)) orelse return false;
        if (self.next_local >= 14) return error.Bail;
        const s0 = self.next_local;
        const s1 = self.next_local + 1;
        self.next_local += 2;
        defer self.next_local -= 2;
        _ = try self.compile_expr(set_t.with(items[0]), any_int_kind);
        try self.emit(.{ .store_local = s0 });
        _ = try self.compile_expr(set_t.with(items[1]), any_int_kind);
        try self.emit(.{ .store_local = s1 });
        try self.emit(.{ .load_local = s0 });
        try self.emit(.{ .load_local = s1 });
        try self.emit(.{ .int_cmp = if (want_min) .le else .ge });
        const jf = try self.emit_jump(.{ .jump_if_false = 0 });
        try self.emit(.{ .load_local = s0 });
        const je = try self.emit_jump(.{ .jump = 0 });
        self.patch_jump(jf);
        try self.emit(.{ .load_local = s1 });
        self.patch_jump(je);
        last_kind.* = any_int_kind;
        assert(self.next_local <= 14);
        return true;
    }

    fn match_minmax_cmp(self: *ExtCompiler, t: Term, ch: @FieldType(ast.Expr, "choose")) Err!?bool {
        assert(ch.body < self.ctx.store.nodes.items.len);
        const body_t = try self.ctx.expand(t.with(ch.body));
        const bn = self.ctx.expr(body_t);
        if (bn != .quant or !bn.quant.is_forall) return null;
        const qbs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, bn.quant.bounds);
        if (qbs.len != 1 or qbs[0].is_tuple) return null;
        const qbn = self.ctx.expr(body_t.with(bn.quant.body));
        if (qbn != .op or (qbn.op.kind != .le and qbn.op.kind != .ge)) return null;
        const cxs = self.ctx.args(qbn.op.args);
        if (cxs.len != 2) return null;
        const xns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, ch.bound.names);
        const yns = ast.AstStore.get_slice(ast.StrId, &self.ctx.store.str_ids, qbs[0].names);
        if (xns.len != 1 or yns.len != 1) return null;
        const l0 = self.ctx.expr(body_t.with(cxs[0]));
        const r0 = self.ctx.expr(body_t.with(cxs[1]));
        if (l0 != .ident or r0 != .ident) return null;
        const xy = l0.ident.name == xns[0] and r0.ident.name == yns[0];
        const yx = l0.ident.name == yns[0] and r0.ident.name == xns[0];
        const is_min = (qbn.op.kind == .le and xy) or (qbn.op.kind == .ge and yx);
        const is_max = (qbn.op.kind == .le and yx) or (qbn.op.kind == .ge and xy);
        assert(!(is_min and is_max));
        if (is_min) return true;
        if (is_max) return false;
        return null;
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
        const items = (try self.resolve_bit_set(t.with(ch.bound.set_node))) orelse
            return error.Bail;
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

    fn compile_quant_node(
        self: *ExtCompiler,
        work: *std.ArrayList(ExprTask),
        t: Term,
        q: @FieldType(ast.Expr, "quant"),
        last_kind: *ValKind,
    ) Err!void {
        const bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds);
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
        if (try self.ctx.eval_const(t.with(b0.set_node))) |sv| {
            const elems = try self.ctx.enumerate_set(sv, max_items);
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
        try self.compile_filtered_const_quant(t, q.is_forall, b0, inner_body, last_kind);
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
            _ = try self.compile_expr(hi_term.?, any_int_kind);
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
            _ = try self.compile_expr(bt, .boolean);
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
            _ = try self.compile_expr(ft.with(sf.pred), .boolean);
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            _ = try self.compile_expr(bt, .boolean);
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
            _ = try self.compile_expr(ft.with(sf.pred), .boolean);
            const skip2 = try self.emit_jump(.{ .jump_if_false = 0 });
            _ = try self.compile_expr(bt, .boolean);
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
        _ = try self.compile_expr(t.with(xs[1]), any_int_kind);
        for (elems) |el| {
            const ki = (try self.ctx.find_val(fdom.keys, el)) orelse return error.Bail;
            const eoff: u16 = f_pl.off + @as(u16, @intCast(ki)) * fdom.elem_bits;
            const ef = self.pool.scalar_field(fdom.elem, eoff, null) orelse return error.Bail;
            var skip: ?u32 = null;
            if (filt) |sf| {
                const ft = try self.ctx.bind_bound(set_t, sf.bound, el);
                _ = try self.compile_expr(ft.with(sf.pred), .boolean);
                skip = try self.emit_jump(.{ .jump_if_false = 0 });
            }
            try self.emit(.{ .read_field = .{ .field = ef, .source = f_pl.source } });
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

    const QuantFrame = struct {
        term: Term,
        b_idx: usize,
        e_idx: usize,
        items: []const Id,
        bit_offs: ?[]const u16,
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
                const rop: GpuOp = if (self.prime_depth > 0)
                    .{ .read_next_bit = offs[ei] }
                else
                    .{ .read_bit = offs[ei] };
                try self.emit(rop);
                mq.bit_skips[mq.sp - 1] = try self.emit_jump(.{ .jump_if_false = 0 });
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
        const sv = (try self.ctx.eval_const(t.with(b.set_node))) orelse return error.Bail;
        const elems = try self.ctx.enumerate_set(sv, max_items);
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
        if (try self.ctx.eval_const(t.with(sf.bound.set_node))) |sv| {
            const elems = try self.ctx.enumerate_set(sv, 64);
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
            _ = try self.compile_expr(bt.with(sf.pred), .boolean);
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
            return self.compile_set_map_narrow(t, bounds[0], sm.elem, hint, last_kind);
        var any_next = false;
        for (items) |it| if (it.source == .next) {
            any_next = true;
        };
        var univ: std.ArrayList(Id) = .empty;
        var masks: [64]WordVal = @splat(gpu_ir.word_zero);
        var all_const = !any_next;
        if (all_const) {
            for (items) |it| {
                const bt = try self.ctx.bind_bound(t, bounds[0], it.val);
                const mv = (try self.ctx.eval_const(bt.with(sm.elem))) orelse {
                    all_const = false;
                    break;
                };
                const ui: usize = if (try self.ctx.find_val(univ.items, mv)) |pos| pos else blk: {
                    if (univ.items.len >= 64) return error.Bail;
                    const pos = univ.items.len;
                    try univ.append(self.ctx.gpa, mv);
                    break :blk pos;
                };
                masks[ui] = gpu_ir.word_set_bit(self.word_kind, masks[ui], it.bit_off);
            }
        }
        if (!all_const) {
            return self.compile_set_map_bitems_dyn(t, bounds[0], sm.elem, items, hint, last_kind);
        }
        try self.emit(.{ .push = 0 });
        for (0..univ.items.len) |ui| {
            try self.emit(.{ .test_mask_any = masks[ui] });
            const skip = try self.emit_jump(.{ .jump_if_false = 0 });
            try self.emit(.{ .push = @as(u64, 1) << @intCast(ui) });
            try self.emit(.set_union);
            self.patch_jump(skip);
        }
        last_kind.* = .{ .narrow_set = univ.items };
        assert(univ.items.len <= 64);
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
            _ = try self.compile_expr(bt.with(elem_node), .{ .enum_vals = target });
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
            _ = try self.compile_expr(bt.with(elem_node), .{ .enum_vals = target });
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

    fn infer_if_hint(self: *ExtCompiler, yes_t: Term, no_t: Term) Err!?ValKind {
        assert(yes_t.node < self.ctx.store.nodes.items.len);
        assert(no_t.node < self.ctx.store.nodes.items.len);
        const y_const = try self.ctx.eval_const(yes_t);
        const n_const = try self.ctx.eval_const(no_t);
        const p = &self.ctx.env.pool;
        if (y_const != null and n_const != null) {
            const pair = try self.ctx.gpa.dupe(Id, &.{ y_const.?, n_const.? });
            return try infer_slice_val_kind(self.ctx.gpa, p, pair);
        }
        const dyn_t = if (y_const == null) yes_t else no_t;
        const c_val = y_const orelse n_const;
        const dyn_kind = self.peek_expr_kind(dyn_t) catch null orelse return null;
        if (c_val) |cv| {
            if (dyn_kind == .enum_vals) {
                if (try self.ctx.find_val(dyn_kind.enum_vals, cv) != null) return dyn_kind;
                const merged = try self.ctx.gpa.alloc(Id, dyn_kind.enum_vals.len + 1);
                @memcpy(merged[0..dyn_kind.enum_vals.len], dyn_kind.enum_vals);
                merged[dyn_kind.enum_vals.len] = cv;
                return .{ .enum_vals = merged };
            }
        }
        return dyn_kind;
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
        last_kind: *ValKind,
    ) Err!void {
        _ = work;
        const fargs = self.ctx.args(fa.args);
        if (fargs.len != 1) return error.Bail;
        const pl = (try self.resolve_place(t.with(fa.fcn))) orelse return error.Bail;
        const dnode = self.pool.nodes.items[pl.dom];
        if (dnode.kind == .sequence) {
            const lid = self.tables.find_seq(pl.off) orelse return error.Bail;
            _ = try self.compile_expr(t.with(fargs[0]), any_int_kind);
            try self.emit(.{ .seq_index = .{ .layout = lid, .source = pl.source } });
            last_kind.* = try self.val_kind_of_dom(dnode.kind.sequence.elem);
            assert(lid < self.tables.sequences.items.len);
            return;
        }
        if (dnode.kind != .function) return error.Bail;
        const lid = self.tables.find_fcn(pl.off) orelse return error.Bail;
        const fdom = dnode.kind.function;
        _ = try self.compile_expr(t.with(fargs[0]), any_int_kind);
        try self.emit(.{ .fcn_index = .{ .layout = lid, .source = pl.source } });
        last_kind.* = try self.val_kind_of_dom(fdom.elem);
        assert(lid < self.tables.functions.items.len);
    }

    // ---------------------------------------------------------------------
    // Action Branch Splitting & Compilation
    // ---------------------------------------------------------------------

    const ActionTerm = struct {
        term: Term,
        negated: bool = false,
        no_weight: bool = false,
    };

    const ActionBranch = struct {
        terms: []const ActionTerm,
        guard_bits: []const u16 = &.{},
        sym_binds: []const SymBinding = &.{},
        action_id: u32,
    };

    fn compile_all_actions(self: *ExtCompiler) Err!void {
        assert(self.ctx.env.actions.items.len > 0);
        for (self.ctx.env.actions.items, 0..) |act, aid| {
            try self.compile_action_root(.{ .node = act.node, .env = act.env }, @intCast(aid));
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
            if (emitted > max_branches) return error.Bail;
            try self.compile_flat_branch(br);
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
            if (at.negated or at.no_weight) {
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
        assert(@intFromEnum(kind) <= 5);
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
            if (at.negated or at.no_weight) continue;
            const tm = at.term;
            const n = self.ctx.expr(tm);
            if (n == .op and (n.op.kind == .or_op or n.op.kind == .disj_list)) {
                const alts = self.ctx.args(n.op.args);
                var i = alts.len;
                while (i > 0) {
                    i -= 1;
                    const nt = try replace_at(
                        self.ctx.gpa,
                        flat.items,
                        idx,
                        .{ .term = tm.with(alts[i]) },
                    );
                    try work.append(self.ctx.gpa, .{
                        .terms = nt,
                        .guard_bits = br.guard_bits,
                        .sym_binds = br.sym_binds,
                        .action_id = br.action_id,
                    });
                }
                return true;
            }
            if (n == .op and n.op.kind == .imp) {
                const ixs = self.ctx.args(n.op.args);
                if (ixs.len == 2) {
                    if (try self.eval_static_filter(tm.with(ixs[0]))) |av| {
                        if (!av and flat.items.len <= 1) continue;
                        const rep: ActionTerm = .{ .term = tm.with(ixs[1]) };
                        const nt = if (av)
                            try replace_at(self.ctx.gpa, flat.items, idx, rep)
                        else
                            try remove_at(self.ctx.gpa, flat.items, idx);
                        try work.append(self.ctx.gpa, .{
                            .terms = nt,
                            .guard_bits = br.guard_bits,
                            .sym_binds = br.sym_binds,
                            .action_id = br.action_id,
                        });
                        return true;
                    }
                }
            }
            if (n == .if_expr) {
                try self.split_if_branch(br, flat.items, idx, tm, n.if_expr, work);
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
            try work.append(self.ctx.gpa, .{
                .terms = nt,
                .guard_bits = br.guard_bits,
                .sym_binds = br.sym_binds,
                .action_id = br.action_id,
            });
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
        try work.append(self.ctx.gpa, .{
            .terms = else_nt,
            .guard_bits = br.guard_bits,
            .sym_binds = br.sym_binds,
            .action_id = br.action_id,
        });
        try work.append(self.ctx.gpa, .{
            .terms = then_nt,
            .guard_bits = br.guard_bits,
            .sym_binds = br.sym_binds,
            .action_id = br.action_id,
        });
        assert(work.items.len >= 2);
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
        try work.append(self.ctx.gpa, .{
            .terms = nt,
            .guard_bits = br.guard_bits,
            .sym_binds = br.sym_binds,
            .action_id = br.action_id,
        });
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
        const bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds);
        assert(bounds.len > 0);
        assert(idx < flat.len);
        if (!try self.has_prime_in_term(tm.with(q.body))) return false;
        const b0 = bounds[0];
        const saved_len = self.binds.items.len;
        defer self.binds.shrinkRetainingCapacity(saved_len);
        try self.binds.appendSlice(self.ctx.gpa, br.sym_binds);

        if (try self.resolve_bit_set(tm.with(b0.set_node))) |bitems| {
            try self.split_exists_bitset(br, flat, idx, tm, b0, q.body, bitems, work);
            return true;
        }
        if (try self.ctx.eval_const(tm.with(b0.set_node))) |sv| {
            const elems = try self.ctx.enumerate_set(sv, max_items);
            if (bounds.len == 1) {
                var i = elems.len;
                while (i > 0) {
                    i -= 1;
                    const bt = try self.ctx.bind_bound(tm, b0, elems[i]);
                    const rep: ActionTerm = .{ .term = bt.with(q.body) };
                    const nt = try replace_at(self.ctx.gpa, flat, idx, rep);
                    try work.append(self.ctx.gpa, .{
                        .terms = nt,
                        .guard_bits = br.guard_bits,
                        .sym_binds = br.sym_binds,
                        .action_id = br.action_id,
                    });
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
                try work.append(self.ctx.gpa, .{
                    .terms = nt,
                    .guard_bits = br.guard_bits,
                    .sym_binds = br.sym_binds,
                    .action_id = br.action_id,
                });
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
        assert(body_node < self.ctx.store.nodes.items.len);
        return false;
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
                if (try self.eval_static_filter(c)) |ok| {
                    if (!ok) {
                        keep = false;
                        break;
                    }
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
            try work.append(self.ctx.gpa, .{
                .terms = nt,
                .guard_bits = gb,
                .sym_binds = br.sym_binds,
                .action_id = br.action_id,
            });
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
                if (try self.eval_static_filter(c)) |res| {
                    if (!res) {
                        keep = false;
                        break;
                    }
                }
            }
            if (!keep) continue;
            const gb = try append_u16(self.ctx.gpa, br.guard_bits, it.bit_off);
            const nt = try replace_at(self.ctx.gpa, flat, idx, .{ .term = bt.with(body_node) });
            try work.append(self.ctx.gpa, .{
                .terms = nt,
                .guard_bits = gb,
                .sym_binds = br.sym_binds,
                .action_id = br.action_id,
            });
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
                try work.append(self.ctx.gpa, .{
                    .terms = nt,
                    .guard_bits = br.guard_bits,
                    .sym_binds = br.sym_binds,
                    .action_id = br.action_id,
                });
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
                .quant => |q| {
                    for (ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds)) |b| {
                        if (b.set_node != none) {
                            try work.append(self.ctx.gpa, t.with(b.set_node));
                        }
                    }
                    try work.append(self.ctx.gpa, t.with(q.body));
                },
                .if_expr => |ie| {
                    try work.append(self.ctx.gpa, t.with(ie.cond));
                    try work.append(self.ctx.gpa, t.with(ie.then_br));
                    try work.append(self.ctx.gpa, t.with(ie.else_br));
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
                .set_filter => |sf| {
                    if (sf.bound.set_node != none) {
                        try work.append(self.ctx.gpa, t.with(sf.bound.set_node));
                    }
                    try work.append(self.ctx.gpa, t.with(sf.pred));
                },
                .set_map => |sm| {
                    for (ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, sm.bounds)) |b| {
                        if (b.set_node != none) {
                            try work.append(self.ctx.gpa, t.with(b.set_node));
                        }
                    }
                    try work.append(self.ctx.gpa, t.with(sm.elem));
                },
                .fcn_apply => |fa| {
                    try work.append(self.ctx.gpa, t.with(fa.fcn));
                    for (self.ctx.args(fa.args)) |a| try work.append(self.ctx.gpa, t.with(a));
                },
                .apply => |ap| {
                    for (self.ctx.args(ap.args)) |a| try work.append(self.ctx.gpa, t.with(a));
                },
                .field_access => |fa| try work.append(self.ctx.gpa, t.with(fa.rec)),
                else => {},
            }
        }
        assert(steps > 0);
        return false;
    }

    fn compile_flat_branch(self: *ExtCompiler, br: ActionBranch) Err!void {
        assert(br.terms.len > 0);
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
        for (br.guard_bits) |bit| {
            try self.emit(.{ .read_bit = bit });
            try self.emit(.guard_bail_if_false);
        }
        var ordered: std.ArrayList(ActionTerm) = .empty;
        const all_vars_mask = ir.mask64(@intCast(self.vars.len));
        var assigned_so_far: u64 = 0;
        var mult_slot: ?u4 = null;
        for (flat.items) |at| {
            const tm = at.term;
            if (!at.negated and try self.is_assignment_term(tm)) {
                assigned_so_far |= try self.assigned_vars_mask(tm);
                try ordered.append(self.ctx.gpa, at);
            } else if (try self.has_prime_in_term(tm)) {
                try ordered.append(self.ctx.gpa, at);
            } else {
                if (try self.eval_static_filter(tm)) |res| {
                    const ok = if (at.negated) !res else res;
                    if (!ok) {
                        self.ops.shrinkRetainingCapacity(self.tape_start);
                        return;
                    }
                    continue;
                }
                if (!at.negated and !at.no_weight and assigned_so_far != all_vars_mask and
                    try self.has_positive_exists(tm))
                {
                    try self.compile_weighted_guard(tm, &mult_slot);
                } else {
                    _ = try self.compile_expr(tm, .boolean);
                    if (at.negated) try self.emit(.bool_not);
                    try self.emit(.guard_bail_if_false);
                }
            }
        }
        for (ordered.items) |at| {
            if (!at.negated and try self.is_assignment_term(at.term)) {
                try self.compile_assignment(at.term);
            } else {
                _ = try self.compile_expr(at.term, .boolean);
                if (at.negated) try self.emit(.bool_not);
                try self.emit(.guard_bail_if_false);
            }
        }
        if (mult_slot) |ms| {
            try self.emit(.{ .load_local = ms });
            try self.emit(.emit_state_mult);
        } else {
            try self.emit(.emit_state);
        }
        try self.actions.append(self.ctx.gpa, .{
            .ops = self.end_tape(),
            .action_id = br.action_id,
            .inv_mask = gpu_ir.all_invariants,
        });
        assert(self.actions.items.len > 0);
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
        var work: std.ArrayList(Term) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, root);
        var steps: u32 = 0;
        while (work.pop()) |raw| {
            steps += 1;
            if (steps > 2048) return false;
            const t = self.ctx.expand(raw) catch continue;
            const n = self.ctx.expr(t);
            switch (n) {
                .quant => |q| {
                    if (!q.is_forall) return true;
                },
                .op => |o| {
                    if (o.kind == .and_op or o.kind == .conj_list or
                        o.kind == .or_op or o.kind == .disj_list)
                    {
                        for (self.ctx.args(o.args)) |a| try work.append(self.ctx.gpa, t.with(a));
                    }
                },
                .if_expr => |ie| {
                    try work.append(self.ctx.gpa, t.with(ie.then_br));
                    try work.append(self.ctx.gpa, t.with(ie.else_br));
                },
                .let_in => |li| {
                    const le = self.ctx.let_scope(t.env, li) catch continue;
                    try work.append(self.ctx.gpa, .{ .node = li.body, .env = le });
                },
                else => {},
            }
        }
        assert(steps > 0);
        return false;
    }

    const WQuantState = struct {
        is_forall: bool,
        bounds: []const ast.Bound,
        body: Term,
        items: []const Id,
        bit_offs: ?[]const u16,
        idx: usize = 0,
        skip_jump: ?u32 = null,
        zero_jumps: std.ArrayList(u32) = .empty,
    };

    const WitnessTask = union(enum) {
        eval: Term,
        mul_op,
        add_op,
        quant_step: *WQuantState,
        quant_after: *WQuantState,
    };

    fn compile_weighted_guard(self: *ExtCompiler, tm: Term, mult_slot: *?u4) Err!void {
        assert(tm.node < self.ctx.store.nodes.items.len);
        const saved_ops = self.ops.items.len;
        const ok = self.compile_witness_count(tm) catch |err| switch (err) {
            error.Bail => false,
            error.OutOfMemory => return error.OutOfMemory,
        };
        if (!ok) {
            self.ops.shrinkRetainingCapacity(saved_ops);
            self.exact_generated = false;
            _ = try self.compile_expr(tm, .boolean);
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
                .mul_op => try self.emit(.int_mul),
                .add_op => try self.emit(.int_add),
                .quant_step => |qs| try self.step_witness_quant(&work, qs),
                .quant_after => |qs| try self.step_witness_after(&work, qs),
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
            _ = try self.compile_expr(t, .boolean);
            return;
        }
        const n = self.ctx.expr(t);
        if (n == .op and (n.op.kind == .and_op or n.op.kind == .conj_list)) {
            const xs = self.ctx.args(n.op.args);
            assert(xs.len > 0);
            var i = xs.len;
            while (i > 0) {
                i -= 1;
                if (i > 0) try work.append(self.ctx.gpa, .mul_op);
                try work.append(self.ctx.gpa, .{ .eval = t.with(xs[i]) });
            }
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
        if (n == .quant) return self.start_witness_quant(work, t, n.quant);
        return error.Bail;
    }

    fn start_witness_quant(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        t: Term,
        q: @FieldType(ast.Expr, "quant"),
    ) Err!void {
        const bounds = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, q.bounds);
        assert(bounds.len > 0);
        const b0 = bounds[0];
        var items: []const Id = &.{};
        var bit_offs: ?[]const u16 = null;
        if (try self.resolve_bit_set(t.with(b0.set_node))) |bitems| {
            const iv = try self.ctx.gpa.alloc(Id, bitems.len);
            const bo = try self.ctx.gpa.alloc(u16, bitems.len);
            for (bitems, iv, bo) |bi, *dv, *db| {
                dv.* = bi.val;
                db.* = bi.bit_off;
            }
            items = iv;
            bit_offs = bo;
        } else {
            const sv = (try self.ctx.eval_const(t.with(b0.set_node))) orelse return error.Bail;
            items = try self.ctx.enumerate_set(sv, max_items);
        }
        try self.emit(.{ .push = @intFromBool(q.is_forall) });
        const qs = try self.ctx.gpa.create(WQuantState);
        qs.* = .{
            .is_forall = q.is_forall,
            .bounds = bounds,
            .body = t.with(q.body),
            .items = items,
            .bit_offs = bit_offs,
        };
        try work.append(self.ctx.gpa, .{ .quant_step = qs });
        assert(qs.idx == 0);
    }

    fn step_witness_quant(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        qs: *WQuantState,
    ) Err!void {
        assert(qs.idx <= qs.items.len);
        if (qs.idx == qs.items.len) {
            if (qs.is_forall and qs.zero_jumps.items.len > 0) {
                const end_j = try self.emit_jump(.{ .jump = 0 });
                for (qs.zero_jumps.items) |zj| self.patch_jump(zj);
                try self.emit(.drop);
                try self.emit(.{ .push = 0 });
                self.patch_jump(end_j);
            }
            return;
        }
        const i = qs.idx;
        qs.idx += 1;
        const bt = try self.ctx.bind_bound(qs.body, qs.bounds[0], qs.items[i]);
        if (qs.bit_offs) |bo| {
            const read_op: GpuOp = if (self.prime_depth > 0)
                .{ .read_next_bit = bo[i] }
            else
                .{ .read_bit = bo[i] };
            try self.emit(read_op);
            qs.skip_jump = try self.emit_jump(.{ .jump_if_false = 0 });
        }
        try work.append(self.ctx.gpa, .{ .quant_after = qs });
        if (qs.bounds.len > 1) {
            const nested_q: @FieldType(ast.Expr, "quant") = .{
                .is_forall = qs.is_forall,
                .bounds = .{
                    .start = @intCast((@intFromPtr(qs.bounds.ptr) -
                        @intFromPtr(self.ctx.store.bounds.items.ptr)) / @sizeOf(ast.Bound) + 1),
                    .len = @intCast(qs.bounds.len - 1),
                },
                .body = qs.body.node,
            };
            try self.start_witness_quant(work, bt, nested_q);
        } else {
            try work.append(self.ctx.gpa, .{ .eval = bt });
        }
        assert(qs.idx <= qs.items.len);
    }

    fn step_witness_after(
        self: *ExtCompiler,
        work: *std.ArrayList(WitnessTask),
        qs: *WQuantState,
    ) Err!void {
        assert(qs.idx > 0 and qs.idx <= qs.items.len);
        if (qs.is_forall) {
            try self.emit(.int_mul);
            if (qs.skip_jump) |sj| {
                self.patch_jump(sj);
                qs.skip_jump = null;
            }
            try self.emit(.dup);
            try self.emit(.{ .push = 0 });
            try self.emit(.eq);
            try qs.zero_jumps.append(self.ctx.gpa, try self.emit_jump(.{ .jump_if_true = 0 }));
        } else {
            try self.emit(.int_add);
            if (qs.skip_jump) |sj| {
                self.patch_jump(sj);
                qs.skip_jump = null;
            }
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

    const AssignTask = struct { pl: Place, rhs: Term, patch: bool, at_pl: ?Place };

    /// Compiles `place := rhs` iteratively (EXCEPT, functions, records, sequences, bitsets).
    fn assign_place(self: *ExtCompiler, root_pl: Place, root_rhs: Term, root_patch: bool) Err!void {
        assert(root_pl.dom < self.pool.nodes.items.len);
        var work: std.ArrayList(AssignTask) = .empty;
        defer work.deinit(self.ctx.gpa);
        try work.append(self.ctx.gpa, .{
            .pl = root_pl,
            .rhs = root_rhs,
            .patch = root_patch,
            .at_pl = self.at_place,
        });
        var steps: u32 = 0;
        while (work.pop()) |task| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            const prev_at = self.at_place;
            self.at_place = task.at_pl;
            defer self.at_place = prev_at;
            try self.assign_place_one(&work, task.pl, task.rhs, task.patch);
        }
        assert(steps > 0);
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

        if (try self.resolve_place(rhs)) |rpl| {
            if (rpl.source == .current and rpl.dom == pl.dom and rpl.off == pl.off) {
                if (!patch) try self.emit(.{ .unchanged = self.dom_mask(pl.off, dnode.bits) });
                return;
            }
        }
        if (n == .except or (n == .fcn_def and dnode.kind == .function) or
            (n == .record and dnode.kind == .record))
        {
            return self.assign_composite_one(work, pl, rhs, n, dnode, patch);
        }
        if (n == .if_expr and dnode.kind == .sequence) {
            const cv = (try self.eval_static_filter(rhs.with(n.if_expr.cond))) orelse
                return error.Bail;
            const chosen = if (cv) n.if_expr.then_br else n.if_expr.else_br;
            try work.append(self.ctx.gpa, .{
                .pl = pl,
                .rhs = rhs.with(chosen),
                .patch = patch,
                .at_pl = self.at_place,
            });
            assert(work.items.len > 0);
            return;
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
        _ = try self.compile_expr(rhs, vk);
        try self.emit(if (patch) .{ .patch_field = field } else .{ .assign_field = field });
        assert(field.width <= 64);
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
        if (n == .fcn_def) {
            const bs = ast.AstStore.get_slice(ast.Bound, &self.ctx.store.bounds, n.fcn_def.bounds);
            if (bs.len != 1) return error.Bail;
            const f = dnode.kind.function;
            var ki = f.keys.len;
            while (ki > 0) {
                ki -= 1;
                const bt = try self.ctx.bind_bound(rhs, bs[0], f.keys[ki]);
                const sub: Place = .{
                    .dom = f.elem,
                    .off = pl.off + @as(u16, @intCast(ki)) * f.elem_bits,
                    .source = .next,
                };
                try work.append(self.ctx.gpa, .{
                    .pl = sub,
                    .rhs = bt.with(n.fcn_def.body),
                    .patch = patch,
                    .at_pl = self.at_place,
                });
            }
            return;
        }
        const fns = ast.AstStore.get_slice(ast.FieldNode, &self.ctx.store.field_nodes, n.record);
        for (dnode.kind.record) |rf| {
            var found: ?ast.NodeId = null;
            for (fns) |fn_n| if (fn_n.name == rf.name) {
                found = fn_n.node;
                break;
            };
            const rhs_id = found orelse return error.Bail;
            try work.append(self.ctx.gpa, .{
                .pl = .{ .dom = rf.dom, .off = pl.off + rf.rel_off, .source = .next },
                .rhs = rhs.with(rhs_id),
                .patch = patch,
                .at_pl = self.at_place,
            });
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
        const base_pl = (try self.resolve_place(rhs.with(ex.base))) orelse return error.Bail;
        if (base_pl.dom != pl.dom or base_pl.off != pl.off) return error.Bail;
        if (!patch) try self.emit(.{ .unchanged = self.dom_mask(pl.off, bits) });
        const upds = ast.AstStore.get_slice(
            ast.ExceptUpdate,
            &self.ctx.store.except_updates,
            ex.updates,
        );
        var ui = upds.len;
        while (ui > 0) {
            ui -= 1;
            const u = upds[ui];
            const sub_pl = try self.walk_except_path(pl, rhs, u.path);
            try work.append(self.ctx.gpa, .{
                .pl = sub_pl,
                .rhs = rhs.with(u.value),
                .patch = true,
                .at_pl = sub_pl,
            });
        }
    }

    fn walk_except_path(
        self: *ExtCompiler,
        base: Place,
        t: Term,
        path_r: ast.RangeSlice,
    ) Err!Place {
        const elems = ast.AstStore.get_slice(
            ast.ExceptPathElem,
            &self.ctx.store.except_paths,
            path_r,
        );
        assert(elems.len > 0);
        var pl = base;
        for (elems) |pe| {
            const node = self.pool.nodes.items[pl.dom];
            if (pe.is_field) {
                if (node.kind != .record) return error.Bail;
                var found: ?RecFieldDom = null;
                for (node.kind.record) |rf| if (rf.name == pe.field_name) {
                    found = rf;
                    break;
                };
                const rf = found orelse return error.Bail;
                pl.dom = rf.dom;
                pl.off += rf.rel_off;
            } else {
                if (node.kind != .function) return error.Bail;
                const f = node.kind.function;
                const kv = (try self.ctx.eval_const(t.with(pe.key_node))) orelse return error.Bail;
                const ki = (try self.ctx.find_val(f.keys, kv)) orelse return error.Bail;
                pl.dom = f.elem;
                pl.off += @as(u16, @intCast(ki)) * f.elem_bits;
            }
        }
        assert(pl.off <= self.total_bits);
        return pl;
    }

    fn assign_sequence(self: *ExtCompiler, pl: Place, rhs: Term, patch: bool) Err!void {
        const dst_id = self.tables.find_seq(pl.off) orelse return error.Bail;
        const n = self.ctx.expr(rhs);
        assert(dst_id < self.tables.sequences.items.len);
        if (n == .apply and n.apply.module_alias == none) {
            const nm = self.ctx.env.strings.get(n.apply.op_name);
            const xs = self.ctx.args(n.apply.args);
            if (std.mem.eql(u8, nm, "Tail") and xs.len == 1) {
                const src_pl = (try self.resolve_place(rhs.with(xs[0]))) orelse return error.Bail;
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
                const src_id = self.tables.find_seq(src_pl.off) orelse return error.Bail;
                const sdom = self.pool.nodes.items[pl.dom].kind.sequence;
                const ek = try self.val_kind_of_dom(sdom.elem);
                _ = try self.compile_expr(rhs.with(xs[1]), ek);
                try self.emit(.{ .seq_append = .{
                    .from = .{ .layout = src_id, .source = src_pl.source },
                    .to = dst_id,
                    .patch = patch,
                } });
                return;
            }
        }
        if (try self.resolve_place(rhs)) |src_pl| {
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
                _ = try self.compile_expr(tm, .boolean);
                const rg = self.end_tape();
                if (out_invs) |oi| {
                    const nm = if (pred.name == none)
                        "Invariant"
                    else
                        try self.ctx.gpa.dupe(u8, self.ctx.env.strings.get(pred.name));
                    try oi.append(self.ctx.gpa, .{ .name = nm, .ops = rg, .fast = null });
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
        const p = &self.ctx.env.pool;
        for (keys, expected) |ka, kb| {
            const eq = p.value_eq(ka, kb) catch |err| switch (map_eval_err(err)) {
                error.Bail => return false,
                error.OutOfMemory => return error.OutOfMemory,
            };
            if (!eq) return false;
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
        return self.end_tape();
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
    const t0 = p.tag(vals[0]);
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
    assert(uniq.items.len > 0 and t0 != .bool_v);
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

fn replace_term(
    gpa: Allocator,
    src: []const Term,
    idx: usize,
    repl: Term,
) Allocator.Error![]const Term {
    assert(idx < src.len);
    const out = try gpa.dupe(Term, src);
    out[idx] = repl;
    assert(out.len == src.len);
    return out;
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

fn check_eligible(env: *const eval.ModelEnv, diag: *LowerDiag) bool {
    assert(env.frozen);
    assert(env.var_count() > 0);
    if (env.var_count() > 64) {
        diag.reason = "more than 64 state variables exceeds GPU bit-packed limit";
        return false;
    }
    if (env.cfg.postconditions.items.len != 0 or env.cfg.possible.items.len != 0 or
        env.action_constraints.items.len != 0)
    {
        diag.reason = "action constraints or postconditions require CPU evaluator";
        return false;
    }
    if (env.symmetry != null or env.view != null) {
        diag.reason = "extended GPU lowerer does not yet lower composite symmetry/view";
        return false;
    }
    return true;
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
    if (!check_eligible(env, diag)) return error.GpuUnsupported;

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

    const prog = compile_extended_body(scratch, env, opts, diag) catch |err| switch (err) {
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

fn compile_extended_body(
    scratch: Allocator,
    env: *eval.ModelEnv,
    opts: types.CheckOptions,
    diag: *LowerDiag,
) Err!GpuProgram {
    const ctx: ExtCtx = .{ .gpa = scratch, .env = env, .store = env.store };
    const nvars = env.var_count();
    assert(nvars > 0 and nvars <= 64);
    var pool: DomPool = .{ .gpa = scratch };
    const vars = try scratch.alloc(VarLayoutInfo, nvars);
    @memset(vars, .{});

    try discover_var_domains(ctx, &pool, vars, opts, diag);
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
    const word_kind = ir.WordKind.from_bits(total_bits) catch return error.Bail;
    const state_mask = gpu_ir.word_low_mask(word_kind, total_bits);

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
        if (err == error.Bail) diag.reason = "an action expression did not lower to GPU IR";
        return err;
    };
    var invs: std.ArrayList(gpu_ir.GpuInvariant) = .empty;
    comp.compile_pred_list(ctx.env.invariants.items, &invs, null) catch |err| {
        if (err == error.Bail) diag.reason = "an invariant expression did not lower to GPU IR";
        return err;
    };
    var imp_inits: std.ArrayList(ir.Range) = .empty;
    comp.compile_pred_list(ctx.env.implied_inits.items, null, &imp_inits) catch |err| {
        if (err == error.Bail) diag.reason = "an implied init predicate did not lower to GPU IR";
        return err;
    };
    var imp_acts: std.ArrayList(ir.Range) = .empty;
    comp.compile_pred_list(ctx.env.implied_actions.items, null, &imp_acts) catch |err| {
        if (err == error.Bail) diag.reason = "an implied action did not lower to GPU IR";
        return err;
    };
    const constraints = comp.compile_constraints() catch |err| {
        if (err == error.Bail) diag.reason = "a CONSTRAINT predicate did not lower to GPU IR";
        return err;
    };
    const var_infos = try build_var_infos(scratch, ctx, vars);
    return assemble_extended_program(
        scratch,
        ctx,
        &comp,
        tables,
        var_infos,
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
        .compact_guards = &.{},
        .rule_guards = &.{},
        .rule_updates = &.{},
        .pred_ops = &.{},
        .pattern_masks = &.{},
        .pattern_values = &.{},
        .reject_bits = &.{},
        .pop_grid_cells = &.{},
        .sequences = tables.sequences.items,
        .functions = tables.functions.items,
        .values = tables.values.items,
        .invariants = invs,
        .except_invs = &.{},
        .action_inv_indices = &.{},
        .inv_indices = &.{},
        .constraints = constraints,
        .constraints_fast = null,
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
