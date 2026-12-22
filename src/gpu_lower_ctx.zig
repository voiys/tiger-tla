//! Read-only CoreIR context and shared helper types for the extended GPU lowerer.
//!
//! Zero imports of `ast.zig` or `eval.zig`. Constant evaluation runs strictly through
//! `core_eval.eval_expr_with_binds` on an isolated `ValuePool`.

const std = @import("std");
const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const ana = @import("core_desugar_ana.zig");
const core_eval = @import("core_eval.zig");
const core_ir = @import("core_ir.zig");
const core_ir_const = @import("core_ir_const.zig");
const ctx_total = @import("gpu_lower_ctx_total.zig");
const dompool_mod = @import("gpu_lower_dompool.zig");
const map_eval_err = dompool_mod.map_eval_err;
const intern = @import("intern.zig");
const lower = @import("gpu_lower.zig");
const max_const_steps = lower.max_const_steps;
const max_items = lower.max_items;
const lower_types = @import("gpu_lower_types.zig");
const max_work = lower_types.max_work;
const stdlib = @import("stdlib.zig");
const value = @import("value.zig");

const ExprId = core_ir.ExprId;
const SymId = core_ir.SymId;
const StrId = intern.StrId;
const Id = value.ValueId;
const none = intern.invalid_id;

/// Step budget of one expression drive, nested sub-expressions included.
pub const max_expr_steps: u32 = 4 * max_work;
pub const max_branches: u32 = 1024;
pub const max_lut_prod: usize = 256;
pub const max_fold_univ: usize = 10;

pub const CoreCell = struct {
    kind: enum(u8) { root, val, thunk, op_def, at_val },
    sym: SymId = none,
    name: StrId = none,
    next: u32 = none,
    a: u32 = 0,
    b: u32 = 0,
};

pub const ExtCtx = struct {
    gpa: Allocator,
    pool_gpa: Allocator,
    eval_arena: *std.heap.ArenaAllocator,
    model: *const core_ir.CoreModel,
    pool: *value.ValuePool,
    strings: *const intern.StringPool,
    std_ctx: *stdlib.Ctx,
    cells: *std.ArrayList(CoreCell),
    const_cache: []Id,
    var_index: *const std.AutoHashMapUnmanaged(StrId, u32),
    origins: []const ana.AstOrigin = &.{},

    pub fn init(
        pool_gpa: Allocator,
        scratch: Allocator,
        model: *const core_ir.CoreModel,
        strings: *intern.StringPool,
        origins: []const ana.AstOrigin,
    ) lower_types.Err!ExtCtx {
        assert(model.var_names.len == model.var_count);
        assert(strings.buckets.items.len > 0);
        const eval_arena = try pool_gpa.create(std.heap.ArenaAllocator);
        errdefer pool_gpa.destroy(eval_arena);
        eval_arena.* = .init(pool_gpa);
        errdefer eval_arena.deinit();
        const vp = core_ir_const.init_const_pool(pool_gpa, strings) catch |e| {
            return if (e == error.OutOfMemory) error.OutOfMemory else error.Bail;
        };
        errdefer core_ir_const.destroy_const_pool(pool_gpa, vp);
        const sc = try scratch.create(stdlib.Ctx);
        sc.* = .{ .gpa = pool_gpa, .pool = vp };
        const cells = try scratch.create(std.ArrayList(CoreCell));
        cells.* = .empty;
        try cells.append(scratch, .{ .kind = .root });
        const cache = try scratch.alloc(Id, model.ir.consts.len);
        @memset(cache, value.none);
        const vi = try scratch.create(std.AutoHashMapUnmanaged(StrId, u32));
        vi.* = .empty;
        for (model.var_names, 0..) |nm, i| try vi.put(scratch, nm, @intCast(i));
        return .{
            .gpa = scratch,
            .pool_gpa = pool_gpa,
            .eval_arena = eval_arena,
            .model = model,
            .pool = vp,
            .strings = strings,
            .std_ctx = sc,
            .cells = cells,
            .const_cache = cache,
            .var_index = vi,
            .origins = origins,
        };
    }

    pub fn deinit(self: *ExtCtx, pool_gpa: Allocator) void {
        assert(self.pool_gpa.ptr == pool_gpa.ptr);
        core_ir_const.destroy_const_pool(pool_gpa, self.pool);
        self.eval_arena.deinit();
        pool_gpa.destroy(self.eval_arena);
        self.pool = undefined;
        self.eval_arena = undefined;
    }

    pub fn node_count(self: ExtCtx) usize {
        assert(self.model.ir.tags.len == self.model.ir.a.len);
        assert(self.cells.items.len > 0);
        return self.model.ir.tags.len;
    }

    pub fn cell_count(self: ExtCtx) usize {
        assert(self.cells.items.len > 0);
        assert(self.cells.items[0].kind == .root);
        return self.cells.items.len;
    }

    pub fn var_count(self: ExtCtx) usize {
        assert(self.model.var_names.len == self.model.var_count);
        assert(self.var_index.count() == self.model.var_count);
        return self.model.var_count;
    }

    pub fn expr_id(self: ExtCtx, id: ExprId) lower_types.CoreExpr {
        const ir = &self.model.ir;
        assert(id < ir.tags.len);
        assert(ir.tags.len == ir.a.len);
        const i: usize = id;
        const av = ir.a[i];
        const bv = ir.b[i];
        const cv = ir.c[i];
        return switch (ir.tags[i]) {
            .bool_lit => .{ .bool_lit = av != 0 },
            .int_lit => .{ .int_lit = ir.int_lit_val(id) },
            .str_lit => .{ .str_lit = av },
            .const_val => .{ .const_val = av },
            .state_var => .{ .state_var = .{ .idx = av, .primed = bv != 0 } },
            .local_ref => .{ .local_ref = av },
            .op => .{ .op = .{ .kind = ir.op_of(id), .args = ir.ids_slice(bv, cv) } },
            .builtin_call => .{ .builtin_call = .{ .bi = av, .args = ir.ids_slice(bv, cv) } },
            .op_call => .{ .op_call = .{ .sym = av, .args = ir.ids_slice(bv, cv) } },
            .apply_expr => .{ .apply_expr = .{ .callee = av, .args = ir.ids_slice(bv, cv) } },
            .fcn_apply => .{ .fcn_apply = .{ .fcn = av, .args = ir.ids_slice(bv, cv) } },
            .field_get => .{ .field_get = .{ .rec = av, .field = bv } },
            .tuple_proj => .{ .tuple_proj = .{ .tuple = av, .idx = bv } },
            .if_expr => .{ .if_expr = .{ .cond = av, .then_br = bv, .else_br = cv } },
            .let_bind => .{ .let_bind = .{ .sym = av, .val = bv, .body = cv } },
            .quant_all => .{ .quant = .{
                .is_forall = true,
                .bound = .{ .sym = av, .set_node = bv },
                .body = cv,
            } },
            .quant_ex => .{ .quant = .{
                .is_forall = false,
                .bound = .{ .sym = av, .set_node = bv },
                .body = cv,
            } },
            .choose => .{ .choose = .{ .bound = .{ .sym = av, .set_node = bv }, .body = cv } },
            .set_filter => .{ .set_filter = .{
                .bound = .{ .sym = av, .set_node = bv },
                .pred = cv,
            } },
            .set_map => .{ .set_map = .{
                .bound = .{ .sym = av, .set_node = bv },
                .elem = cv,
            } },
            .fcn_def => .{ .fcn_def = ir.fcn_defs[av] },
            .record => .{ .record = ir.fields_slice(av, bv) },
            .record_set => .{ .record_set = ir.fields_slice(av, bv) },
            .except_one => .{ .except_one = ir.except_steps[av] },
            .lambda => .{ .lambda = .{ .syms = ir.syms_slice(av, bv), .body = cv } },
            .temporal_quant => .{ .temporal_quant = .{
                .sym = av,
                .body = bv,
                .is_forall = cv != 0,
            } },
            .trap => .{ .trap = av },
        };
    }

    pub fn expr(self: ExtCtx, t: lower_types.Term) lower_types.CoreExpr {
        assert(t.env < self.cells.items.len);
        assert(t.node < self.model.ir.tags.len);
        return self.expr_id(t.node);
    }

    pub fn str(self: ExtCtx, id: StrId) []const u8 {
        assert(id < self.strings.count());
        assert(self.strings.buckets.items.len > 0);
        return self.strings.get(id);
    }

    pub fn sym_info(self: ExtCtx, sym: SymId) core_ir.SymInfo {
        assert(sym < self.model.ir.syms.len);
        assert(self.model.ir.syms.len > 0);
        return self.model.ir.syms[sym];
    }

    pub fn sym_name(self: ExtCtx, sym: SymId) StrId {
        assert(sym < self.model.ir.syms.len);
        assert(self.model.ir.syms.len > 0);
        return self.model.ir.syms[sym].name;
    }

    pub fn def_of_sym(self: ExtCtx, sym: SymId) ?core_ir.CoreDef {
        assert(sym < self.model.ir.syms.len);
        const si = self.model.ir.syms[sym];
        if (si.kind != .user_def or si.def_idx == none) return null;
        assert(si.def_idx < self.model.defs.len);
        return self.model.defs[si.def_idx];
    }

    pub fn def_at(self: ExtCtx, idx: u32) core_ir.CoreDef {
        assert(idx < self.model.defs.len);
        assert(self.model.defs.len > 0);
        return self.model.defs[idx];
    }

    pub fn def_params(self: ExtCtx, d: core_ir.CoreDef) []const SymId {
        assert(self.model.ir.extra_syms.len >= @as(usize, d.params.start) + d.params.len);
        assert(d.body < self.model.ir.tags.len);
        return self.model.ir.syms_slice(d.params.start, d.params.len);
    }

    pub fn origin_of(self: ExtCtx, id: ExprId) ana.AstOrigin {
        if (id >= self.origins.len) return .{};
        return self.origins[id];
    }

    pub fn const_val(self: ExtCtx, ci: core_ir.ConstIdx) lower_types.Err!Id {
        assert(ci < self.model.ir.consts.len);
        assert(ci < self.const_cache.len);
        if (self.const_cache[ci] != value.none) return self.const_cache[ci];
        const cp = self.model.ir.const_pool orelse return error.Bail;
        const raw = self.model.ir.consts[ci];
        const copied = try self.import_val(cp, raw);
        self.const_cache[ci] = copied;
        return copied;
    }

    pub fn import_val(self: ExtCtx, src: *const value.ValuePool, id: Id) lower_types.Err!Id {
        assert(id != value.none);
        if (src == self.pool) return id;
        return core_ir_const.copy_value_into(self.gpa, self.pool, src, id) catch |e| switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.Unsupported, error.EvalFailed => error.Bail,
        };
    }

    pub fn export_val(self: ExtCtx, dst: *value.ValuePool, id: Id) lower_types.Err!Id {
        assert(id != value.none);
        if (dst == self.pool) return id;
        return core_ir_const.copy_value_into(self.gpa, dst, self.pool, id) catch |e| switch (e) {
            error.OutOfMemory => error.OutOfMemory,
            error.Unsupported, error.EvalFailed => error.Bail,
        };
    }

    pub fn is_builtin_named(self: ExtCtx, bi: u32, expected: []const u8) bool {
        _ = self;
        assert(expected.len > 0);
        if (bi >= stdlib.table.len) return false;
        return std.mem.eql(u8, stdlib.table[bi].name, expected);
    }

    fn collect_visible_cells(
        self: ExtCtx,
        ea: Allocator,
        env: u32,
        out: *std.ArrayList(u32),
    ) lower_types.Err!void {
        assert(env < self.cells.items.len);
        assert(self.cells.items[0].kind == .root);
        out.clearRetainingCapacity();
        var seen: std.AutoHashMapUnmanaged(SymId, void) = .empty;
        var cur = env;
        var hops: u32 = 0;
        while (cur != none and self.cells.items[cur].kind != .root) : (hops += 1) {
            if (hops >= max_work) return error.Bail;
            const c = self.cells.items[cur];
            assert(c.next < cur);
            const ci = cur;
            cur = c.next;
            if (c.sym == none) continue;
            const gop = try seen.getOrPut(ea, c.sym);
            if (!gop.found_existing) try out.append(ea, ci);
        }
    }

    fn gather_visible_binds(
        self: ExtCtx,
        ea: Allocator,
        env: u32,
        cache: *const std.AutoHashMapUnmanaged(u32, ?Id),
        out: *std.ArrayList(core_eval.InitBind),
    ) lower_types.Err!void {
        assert(env < self.cells.items.len);
        out.clearRetainingCapacity();
        var vis: std.ArrayList(u32) = .empty;
        try self.collect_visible_cells(ea, env, &vis);
        for (vis.items) |ci| {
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

    fn collect_eval_binds(
        self: ExtCtx,
        ea: Allocator,
        env: u32,
        out: *std.ArrayList(core_eval.InitBind),
    ) lower_types.Err!void {
        assert(env < self.cells.items.len);
        var cache: std.AutoHashMapUnmanaged(u32, ?Id) = .empty;
        var stk: std.ArrayList(ThunkFrame) = .empty;
        try self.push_env_thunks(ea, env, &cache, &stk);
        var tmp: std.ArrayList(core_eval.InitBind) = .empty;
        var steps: u32 = 0;
        while (stk.pop()) |fr| : (steps += 1) {
            if (steps >= 512) return error.Bail;
            if (cache.contains(fr.ci)) continue;
            const c = self.cells.items[fr.ci];
            if (!fr.done) {
                try stk.append(ea, .{ .ci = fr.ci, .done = true });
                try self.push_env_thunks(ea, c.b, &cache, &stk);
                continue;
            }
            try self.gather_visible_binds(ea, c.b, &cache, &tmp);
            try cache.put(ea, fr.ci, try self.run_core_eval(ea, c.a, tmp.items));
        }
        try self.gather_visible_binds(ea, env, &cache, out);
    }

    fn push_env_thunks(
        self: ExtCtx,
        ea: Allocator,
        env: u32,
        cache: *const std.AutoHashMapUnmanaged(u32, ?Id),
        stk: *std.ArrayList(ThunkFrame),
    ) lower_types.Err!void {
        assert(env < self.cells.items.len);
        var vis: std.ArrayList(u32) = .empty;
        try self.collect_visible_cells(ea, env, &vis);
        for (vis.items) |ci| {
            if (self.cells.items[ci].kind == .thunk and !cache.contains(ci)) {
                try stk.append(ea, .{ .ci = ci, .done = false });
            }
        }
    }

    fn run_core_eval(
        self: ExtCtx,
        ea: Allocator,
        root: ExprId,
        binds: []const core_eval.InitBind,
    ) lower_types.Err!?Id {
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

    pub fn eval_const(self: ExtCtx, t: lower_types.Term) lower_types.Err!?Id {
        assert(t.node < self.model.ir.tags.len);
        assert(t.env < self.cells.items.len);
        defer _ = self.eval_arena.reset(.retain_capacity);
        const ea = self.eval_arena.allocator();
        if (self.cells.items[t.env].kind == .root) return self.run_core_eval(ea, t.node, &.{});
        var binds: std.ArrayList(core_eval.InitBind) = .empty;
        try self.collect_eval_binds(ea, t.env, &binds);
        return self.run_core_eval(ea, t.node, binds.items);
    }

    pub fn emit_cell(
        self: ExtCtx,
        parent: u32,
        sym: SymId,
        kind: @FieldType(CoreCell, "kind"),
        a: u32,
        b: u32,
    ) lower_types.Err!u32 {
        assert(parent < self.cells.items.len);
        assert(sym == none or sym < self.model.ir.syms.len);
        if (self.cells.items.len >= max_work) return error.Bail;
        const name = if (sym != none) self.model.ir.syms[sym].name else none;
        const id: u32 = @intCast(self.cells.items.len);
        try self.cells.append(self.gpa, .{
            .kind = kind,
            .sym = sym,
            .name = name,
            .next = parent,
            .a = a,
            .b = b,
        });
        return id;
    }

    pub fn same(self: ExtCtx, a: Id, b: Id) lower_types.Err!bool {
        assert(a != none);
        assert(b != none);
        return self.pool.value_eq(a, b) catch |err| return map_eval_err(err);
    }

    pub fn mk_int(self: ExtCtx, v: i64) lower_types.Err!Id {
        assert(self.model.ir.tags.len > 0);
        return self.pool.mk_int(v) catch |err| return map_eval_err(err);
    }

    pub fn mk_set(self: ExtCtx, items: []const Id) lower_types.Err!Id {
        assert(items.len <= max_items);
        return self.pool.mk_set(items) catch |err| return map_eval_err(err);
    }

    fn has_rec_fcn_let(self: ExtCtx, body: ExprId) bool {
        assert(body < self.model.ir.tags.len);
        const n = self.expr_id(body);
        if (n != .let_bind) return false;
        const v = self.expr_id(n.let_bind.val);
        return v == .fcn_def and v.fcn_def.rec_sym != none;
    }

    pub fn bind_def(
        self: ExtCtx,
        def_idx: u32,
        base: u32,
        t: lower_types.Term,
        args: []const ExprId,
    ) lower_types.Err!?lower_types.Term {
        const d = self.def_at(def_idx);
        if (d.is_recursive or self.has_rec_fcn_let(d.body)) return null;
        const params = self.def_params(d);
        if (params.len != args.len) return error.Bail;
        assert(base < self.cells.items.len);
        assert(d.body < self.model.ir.tags.len);
        var head = base;
        for (params, args) |psym, arg| {
            if (self.sym_info(psym).arity != 0) return null;
            head = try self.emit_cell(head, psym, .thunk, arg, t.env);
        }
        return .{ .node = d.body, .env = head };
    }

    pub fn expand_call(
        self: ExtCtx,
        t: lower_types.Term,
        sym: SymId,
        args: []const ExprId,
    ) lower_types.Err!?lower_types.Term {
        assert(t.env < self.cells.items.len);
        assert(sym < self.model.ir.syms.len);
        if (self.lookup_local(t, sym)) |ci| {
            const c = self.cells.items[ci];
            return switch (c.kind) {
                .thunk => if (args.len == 0) .{ .node = c.a, .env = c.b } else error.Bail,
                .op_def => self.bind_def(c.a, c.b, t, args),
                .val, .at_val => null,
                .root => unreachable,
            };
        }
        const si = self.model.ir.syms[sym];
        if (si.kind == .user_def and si.def_idx != none) {
            return self.bind_def(si.def_idx, 0, t, args);
        }
        return null;
    }

    pub fn expand(self: ExtCtx, root: lower_types.Term) lower_types.Err!lower_types.Term {
        assert(root.node < self.model.ir.tags.len);
        assert(root.env < self.cells.items.len);
        var cur = root;
        for (0..64) |_| {
            const nxt: ?lower_types.Term = switch (self.expr(cur)) {
                .fcn_apply => |fa| try self.expand_fcn_apply(cur, fa.fcn, fa.args),
                .field_get => |fg| try self.expand_record_proj(cur, fg.rec, fg.field),
                .tuple_proj => |tp| try self.expand_tuple_proj(cur, tp.tuple, tp.idx),
                else => try self.step_shallow(cur),
            };
            cur = nxt orelse return cur;
        }
        return error.Bail;
    }

    pub fn expand_shallow(self: ExtCtx, root: lower_types.Term) lower_types.Err!lower_types.Term {
        assert(root.node < self.model.ir.tags.len);
        assert(root.env < self.cells.items.len);
        var cur = root;
        for (0..64) |_| cur = (try self.step_shallow(cur)) orelse return cur;
        return error.Bail;
    }

    fn step_shallow(self: ExtCtx, cur: lower_types.Term) lower_types.Err!?lower_types.Term {
        assert(cur.node < self.model.ir.tags.len);
        assert(cur.env < self.cells.items.len);
        return switch (self.expr(cur)) {
            .local_ref => |sym| try self.expand_call(cur, sym, &.{}),
            .op_call => |oc| try self.expand_call(cur, oc.sym, oc.args),
            else => null,
        };
    }

    /// True when evaluating `root` cannot fail at runtime, so projecting away `root` preserves
    /// TLC evaluation errors. Explicit worklist bounded by `max_items`.
    pub fn term_is_total(self: ExtCtx, root: lower_types.Term, depth: u8) lower_types.Err!bool {
        return ctx_total.term_is_total(self, root, depth);
    }

    fn expand_shallow_opt(
        self: ExtCtx,
        cur: lower_types.Term,
        id: ExprId,
    ) lower_types.Err!?lower_types.Term {
        assert(cur.env < self.cells.items.len);
        assert(id < self.model.ir.tags.len);
        return self.expand_shallow(cur.with(id)) catch |err| switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.Bail => null,
        };
    }

    fn expand_record_proj(
        self: ExtCtx,
        cur: lower_types.Term,
        rec: ExprId,
        field: StrId,
    ) lower_types.Err!?lower_types.Term {
        const rec_t = (try self.expand_shallow_opt(cur, rec)) orelse return null;
        const rn = self.expr(rec_t);
        if (rn != .record) return null;
        var found: ?lower_types.Term = null;
        for (rn.record) |f| {
            if (f.name == field) {
                found = rec_t.with(f.expr);
            } else if (!try self.term_is_total(rec_t.with(f.expr), 8)) {
                return null;
            }
        }
        return found;
    }

    fn expand_tuple_proj(
        self: ExtCtx,
        cur: lower_types.Term,
        tuple: ExprId,
        idx: u32,
    ) lower_types.Err!?lower_types.Term {
        const tup_t = (try self.expand_shallow_opt(cur, tuple)) orelse return null;
        const tn = self.expr(tup_t);
        if (tn != .op or tn.op.kind != .tuple or idx >= tn.op.args.len) return null;
        for (tn.op.args, 0..) |el, i| {
            if (i != idx and !try self.term_is_total(tup_t.with(el), 8)) return null;
        }
        return tup_t.with(tn.op.args[idx]);
    }

    fn eval_fcn_arg_val(
        self: ExtCtx,
        cur: lower_types.Term,
        fargs: []const ExprId,
    ) lower_types.Err!?Id {
        assert(cur.env < self.cells.items.len);
        assert(fargs.len > 0);
        if (fargs.len == 1) return self.eval_const(cur.with(fargs[0]));
        if (fargs.len > 8) return null;
        var vals: [8]Id = undefined;
        for (fargs, 0..) |a, i| vals[i] = (try self.eval_const(cur.with(a))) orelse return null;
        return self.pool.mk_tuple(vals[0..fargs.len]) catch |err| return map_eval_err(err);
    }

    fn expand_fcn_apply(
        self: ExtCtx,
        cur: lower_types.Term,
        fcn: ExprId,
        fargs: []const ExprId,
    ) lower_types.Err!?lower_types.Term {
        assert(cur.env < self.cells.items.len);
        if (fargs.len == 0) return null;
        const arg_v = (try self.eval_fcn_arg_val(cur, fargs)) orelse return null;
        const fcn_t = self.expand_shallow(cur.with(fcn)) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Bail => return null,
        };
        const fe = self.expr(fcn_t);
        if (fe == .op and fe.op.kind == .tuple and fargs.len == 1) {
            if (self.pool.tag(arg_v) != .int_v) return null;
            const k = self.pool.int_of(arg_v);
            if (k < 1) return null;
            const idx: usize = @intCast(k - 1);
            if (idx >= fe.op.args.len) return null;
            for (fe.op.args, 0..) |el, i| {
                if (i != idx and !try self.term_is_total(fcn_t.with(el), 8)) return null;
            }
            return fcn_t.with(fe.op.args[idx]);
        }
        if (fe == .fcn_def and fe.fcn_def.rec_sym == none) {
            const fd = fe.fcn_def;
            const dom_v = (try self.eval_const(fcn_t.with(fd.set_expr))) orelse return null;
            const keys = self.enumerate_set(dom_v, max_items) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.Bail => return null,
            };
            if ((try self.find_val(keys, arg_v)) == null) return null;
            const b: lower_types.CoreBound = .{ .sym = fd.sym, .set_node = fd.set_expr };
            const bt = try self.bind_bound(fcn_t, b, arg_v);
            return bt.with(fd.body);
        }
        return null;
    }

    pub fn variable_of(self: ExtCtx, t: lower_types.Term) ?u32 {
        assert(t.env < self.cells.items.len);
        assert(t.node < self.model.ir.tags.len);
        return switch (self.expr(t)) {
            .state_var => |sv| sv.idx,
            else => null,
        };
    }

    pub fn lookup_local(self: ExtCtx, t: lower_types.Term, sym: SymId) ?u32 {
        assert(sym < self.model.ir.syms.len);
        var cursor = t.env;
        while (self.cells.items[cursor].kind != .root) {
            const cell = self.cells.items[cursor];
            if (cell.sym == sym) return cursor;
            assert(cell.next < cursor);
            cursor = cell.next;
        }
        return null;
    }

    pub fn bind_sym(self: ExtCtx, env: u32, sym: SymId, val: Id) lower_types.Err!u32 {
        assert(env < self.cells.items.len);
        assert(val != none);
        return self.emit_cell(env, sym, .val, val, 0);
    }

    pub fn bind_bound(
        self: ExtCtx,
        t: lower_types.Term,
        b: lower_types.CoreBound,
        val: Id,
    ) lower_types.Err!lower_types.Term {
        assert(val != none);
        assert(b.sym < self.model.ir.syms.len);
        return .{ .node = t.node, .env = try self.emit_cell(t.env, b.sym, .val, val, 0) };
    }

    pub fn enumerate_set(self: ExtCtx, id: Id, limit: u32) lower_types.Err![]const Id {
        assert(id != none);
        assert(limit > 0);
        assert(limit <= max_items);
        const p = self.pool;
        if (!p.is_set(id) or !p.enumerable(id)) return error.Bail;
        const tag = p.tag(id);
        if (tag == .union_set or tag == .cup) {
            try ctx_total.check_union_kids_bounded(self, id, limit);
        }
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

    pub fn find_val(self: ExtCtx, items: []const Id, needle: Id) lower_types.Err!?u32 {
        assert(needle != none);
        assert(items.len <= max_items);
        for (items, 0..) |id, i| if (try self.same(id, needle)) return @intCast(i);
        return null;
    }

    pub fn flatten_conj(
        self: ExtCtx,
        root: lower_types.Term,
        out: *std.ArrayList(lower_types.Term),
    ) lower_types.Err!void {
        assert(root.node < self.model.ir.tags.len);
        assert(root.env < self.cells.items.len);
        var work: std.ArrayList(lower_types.Term) = .empty;
        defer work.deinit(self.gpa);
        try work.append(self.gpa, root);
        var steps: u32 = 0;
        while (work.pop()) |term| {
            steps += 1;
            if (steps > max_work) return error.Bail;
            const t = try self.expand(term);
            const n = self.expr(t);
            if (n == .op and n.op.kind == .and_) {
                var i = n.op.args.len;
                while (i > 0) {
                    i -= 1;
                    try work.append(self.gpa, t.with(n.op.args[i]));
                }
            } else {
                try out.append(self.gpa, t);
            }
        }
    }
};

pub const PlaceStep = union(enum) { key: Id, field: StrId };

pub const BitSetLayer = union(enum) {
    filter: struct { term: lower_types.Term, bound: lower_types.CoreBound, pred: ExprId },
    diff: []const Id,
};

pub const SymBitRes = union(enum) {
    items: []const lower_types.BitItem,
    alias: lower_types.Term,
    stop,
};
pub const no_quant_bit: u16 = std.math.maxInt(u16);
pub const UnwrappedTerm = struct { term: lower_types.Term, primed: bool };
pub const PointEqCollect = enum { not_composite, ok, mismatch };

pub const CompProj = struct {
    term: lower_types.Term,
    primed: bool,
    place: ?lower_types.Place = null,
    at_pl: ?lower_types.Place = null,
};

pub const DomSetPair = struct { dom: lower_types.DomId, set_v: Id };
pub const DiffQuantSet = struct { items: []const Id, bit_offs: []const u16 };

pub const SeqSetSrc = struct {
    pl: lower_types.Place,
    lid: u32,
    cap: u16,
    elem_dom: lower_types.DomId,
    test_op: ?lower_types.Term = null,
};

pub const IntBoundKind = enum { eq, ne, lt, le, gt, ge };
pub const IntBound = struct { off: u16, dom_lo: i64, dom_hi: i64, kind: IntBoundKind, val: i64 };
