//! Transactional compile scope and retained BTOR2 static layout inference.

const core_desugar = @import("core_desugar.zig");
const dom_infer = @import("gpu_dom_infer.zig");
const eval = @import("eval.zig");
const intern = @import("intern.zig");
const ir = @import("bitpack_ir.zig");
const lower = @import("gpu_lower.zig");
const std = @import("std");
const value = @import("value.zig");

const assert = std.debug.assert;
const Allocator = std.mem.Allocator;
const Id = value.ValueId;
const none = intern.invalid_id;
const Err = lower.Err;
const ExtCtx = lower.ExtCtx;
const DomPool = lower.DomPool;
const DomId = lower.DomId;
const VarLayoutInfo = lower.VarLayoutInfo;
const max_items = lower.max_items;
const max_work = lower.max_work;
const max_const_enum: u32 = 16_384;
const scan_domains = lower.scan_term_for_domains;
const map_eval_err = lower.map_eval_err;

/// Transactional save/restore of the evaluator's mutable compile-time state.
pub const CompileScope = struct {
    cell_count: usize,
    scope_count: usize,
    scopes_frozen: u32,
    lazy_count: usize,
    epoch: u32,
    reads_cur: u64,
    reads_nxt: u64,
    step_budget: ?u64,
    enum_cap: u32,
    err_node: u32,
    err_text: []const u8,
    assert_failed: bool,
    scratch_ids: usize,
    scratch_entries: []const value.Entry,
    scratch_enums: []const Id,
    scratch_fps: []const value.Fp128,

    pub fn begin(scratch: Allocator, env: *eval.ModelEnv) Allocator.Error!CompileScope {
        assert(env.frozen);
        assert(env.frames.items.len == 0);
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
        env.step_budget = lower.max_const_steps;
        env.pool.enum_cap = max_const_enum;
        return saved;
    }

    pub fn restore(self: CompileScope, env: *eval.ModelEnv) void {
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

pub const BtorScalar = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
};

pub const BtorRecField = struct {
    name: intern.StrId,
    scalar: BtorScalar,
};

pub const BtorVarDom = union(enum) {
    boolean,
    integer: ir.IntRange,
    enumeration: []const Id,
    subset: []const Id,
    function: struct { keys: []const Id, elem: BtorScalar },
    record: []const BtorRecField,
    sequence: struct { elem: BtorScalar, capacity: u16 },
};

/// Read-only finite-domain layout with a self-contained decoding value pool.
pub const RetainedBtorLayout = struct {
    vars: []const BtorVarDom,
    decode_pool: *value.ValuePool,
    arena: *std.heap.ArenaAllocator,

    pub fn deinit(self: *RetainedBtorLayout, gpa: Allocator) void {
        assert(self.vars.len > 0);
        assert(self.vars.len <= 64);
        self.arena.deinit();
        gpa.destroy(self.arena);
        self.* = undefined;
    }
};

fn btor_translate_name(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    name: intern.StrId,
) Err!intern.StrId {
    assert(name < src.strings.count());
    assert(src != dst);
    const text = src.strings.get(name);
    if (dst.strings.lookup(text)) |id| return id;
    if (dst.strings.read_only) return error.Bail;
    return dst.strings.intern(dst.gpa, text) catch return error.OutOfMemory;
}

fn btor_copy_leaf(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: Id,
    entry: value.Entry,
) Err!?Id {
    assert(src != dst);
    assert(id != none);
    return switch (entry.tag) {
        .bool_v => dst.mk_bool(entry.i != 0),
        .int_v => dst.mk_int(entry.i) catch |err| return map_eval_err(err),
        .str_v => dst.mk_str(try btor_translate_name(src, dst, entry.a)) catch |err|
            return map_eval_err(err),
        .model_v => dst.mk_model(try btor_translate_name(src, dst, entry.a)) catch |err|
            return map_eval_err(err),
        .interval => dst.mk_interval(entry.i, src.interval_hi(id)) catch |err|
            return map_eval_err(err),
        else => null,
    };
}

fn btor_build_value(
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    id: Id,
    e: value.Entry,
    kids: []const Id,
) Err!Id {
    assert(src.tag(id) == e.tag);
    assert(kids.len == e.n or kids.len == 2 * e.n);
    switch (e.tag) {
        .tuple => return dst.mk_tuple(kids) catch |err| return map_eval_err(err),
        .set_enum => return dst.mk_set(kids) catch |err| return map_eval_err(err),
        .fcn => return dst.mk_fcn_pairs(kids[0..e.n], kids[e.n..]) catch |err|
            return map_eval_err(err),
        .record => {
            if (e.n > max_items) return error.Bail;
            var names: [max_items]intern.StrId = undefined;
            for (names[0..e.n], 0..) |*name, i| {
                name.* = try btor_translate_name(src, dst, src.kid(id, @intCast(i)));
            }
            return dst.mk_record(names[0..e.n], kids) catch |err| return map_eval_err(err);
        },
        else => return error.Bail,
    }
}

/// Iteratively imports `root` (and every nested value) from `src` into `dst`.
fn btor_copy_value(src: *const value.ValuePool, dst: *value.ValuePool, root: Id) Err!Id {
    assert(src != dst);
    if (try btor_copy_leaf(src, dst, root, src.get(root))) |leaf| return leaf;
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
        const e = src.get(task.id);
        if (try btor_copy_leaf(src, dst, task.id, e)) |leaf| {
            try vals.append(gpa, leaf);
            continue;
        }
        if (e.tag != .tuple and e.tag != .record and e.tag != .set_enum and e.tag != .fcn) {
            return error.Bail;
        }
        const count: u32 = if (e.tag == .fcn) e.n * 2 else e.n;
        if (count > max_work or vals.items.len > max_work) return error.Bail;
        if (!task.build) {
            try work.append(gpa, .{ .id = task.id, .build = true });
            const first: u32 = if (e.tag == .record) e.n else 0;
            var k = count + first;
            while (k > first) {
                k -= 1;
                try work.append(gpa, .{ .id = src.kid(task.id, k) });
            }
            continue;
        }
        const base = vals.items.len - count;
        const built = try btor_build_value(src, dst, task.id, e, vals.items[base..]);
        vals.shrinkRetainingCapacity(base);
        try vals.append(gpa, built);
    }
    assert(vals.items.len == 1);
    return vals.items[0];
}

fn btor_copy_ids(
    a: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    ids: []const Id,
) Err![]const Id {
    assert(ids.len <= max_items);
    assert(src != dst);
    const out = try a.alloc(Id, ids.len);
    for (out, ids) |*o, id| o.* = try btor_copy_value(src, dst, id);
    return out;
}

fn btor_copy_scalar(
    a: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    sc: BtorScalar,
) Err!BtorScalar {
    assert(src != dst);
    assert(sc != .enumeration or sc.enumeration.len > 0);
    return switch (sc) {
        .boolean, .integer => sc,
        .enumeration => |xs| .{ .enumeration = try btor_copy_ids(a, src, dst, xs) },
        .subset => |xs| .{ .subset = try btor_copy_ids(a, src, dst, xs) },
    };
}

fn btor_scalar_of(pool: *const DomPool, dom: DomId) Err!BtorScalar {
    assert(dom < pool.nodes.items.len);
    assert(pool.nodes.items.len < max_work);
    return switch (pool.nodes.items[dom].kind) {
        .boolean => .boolean,
        .integer => |r| .{ .integer = r },
        .enumeration => |xs| if (xs.len > 0) .{ .enumeration = xs } else error.Bail,
        .subset => |xs| if (xs.len <= 64) .{ .subset = xs } else error.Bail,
        else => error.Bail,
    };
}

fn btor_var_of_scalar(sc: BtorScalar) BtorVarDom {
    assert(sc != .subset or sc.subset.len <= 64);
    assert(sc != .enumeration or sc.enumeration.len > 0);
    return switch (sc) {
        .boolean => .boolean,
        .integer => |r| .{ .integer = r },
        .enumeration => |xs| .{ .enumeration = xs },
        .subset => |xs| .{ .subset = xs },
    };
}

const BtorCopy = struct {
    a: Allocator,
    src: *const value.ValuePool,
    dst: *value.ValuePool,
    pool: *const DomPool,

    fn scalar(self: BtorCopy, dom: DomId) Err!BtorScalar {
        assert(self.src != self.dst);
        assert(dom < self.pool.nodes.items.len);
        return btor_copy_scalar(self.a, self.src, self.dst, try btor_scalar_of(self.pool, dom));
    }

    fn var_dom(self: BtorCopy, dom: DomId) Err!BtorVarDom {
        assert(self.src != self.dst);
        assert(dom < self.pool.nodes.items.len);
        switch (self.pool.nodes.items[dom].kind) {
            .function => |f| return .{ .function = .{
                .keys = try btor_copy_ids(self.a, self.src, self.dst, f.keys),
                .elem = try self.scalar(f.elem),
            } },
            .sequence => |s| {
                if (s.capacity == 0) return error.Bail;
                const elem = try self.scalar(s.elem);
                return .{ .sequence = .{ .elem = elem, .capacity = s.capacity } };
            },
            .record => |fields| {
                const out = try self.a.alloc(BtorRecField, fields.len);
                for (fields, out) |rf, *o| o.* = .{
                    .name = try btor_translate_name(self.src, self.dst, rf.name),
                    .scalar = try self.scalar(rf.dom),
                };
                return .{ .record = out };
            },
            else => return btor_var_of_scalar(try self.scalar(dom)),
        }
    }
};

fn retain_btor_layout(
    gpa: Allocator,
    src_pool: *const value.ValuePool,
    pool: *const DomPool,
    vars: []const VarLayoutInfo,
) Err!RetainedBtorLayout {
    assert(vars.len > 0);
    assert(vars.len <= 64);
    const arena = try gpa.create(std.heap.ArenaAllocator);
    errdefer gpa.destroy(arena);
    arena.* = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const strings = try a.create(intern.StringPool);
    try intern.StringPool.init_in_place(strings, a);
    const decode = try a.create(value.ValuePool);
    value.ValuePool.init_in_place(decode, a, strings) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.EvalFailed => return error.Bail,
    };
    const copier: BtorCopy = .{ .a = a, .src = src_pool, .dst = decode, .pool = pool };
    const out = try a.alloc(BtorVarDom, vars.len);
    for (vars, out) |v, *o| o.* = try copier.var_dom(v.dom);
    strings.freeze();
    return .{ .vars = out, .decode_pool = decode, .arena = arena };
}

/// Static-only domain discovery: invariants, constraints, unconfigured `TypeOK`, extras.
fn discover_static_domains(
    ctx: ExtCtx,
    pool: *DomPool,
    vars: []VarLayoutInfo,
) Err!void {
    assert(vars.len == ctx.var_count());
    for (ctx.model.groups) |g| {
        if (g.kind == .invariant) {
            try scan_domains(ctx, pool, vars, .{ .node = g.root, .env = 0 }, true);
        } else if (g.kind == .constraint) {
            try scan_domains(ctx, pool, vars, .{ .node = g.root, .env = 0 }, false);
        }
    }
    if (lower.has_missing_dom(vars)) try lower.scan_unconfigured_type_ok(ctx, pool, vars);
    var extra: dom_infer.ExtraBounds = .{};
    try dom_infer.scan_extra_constraints(ctx, pool, vars, &extra);
    for (vars) |v| {
        if (v.dom == none) return error.Bail;
        if (v.seq_cap > 0) try pool.apply_seq_cap(v.dom, v.seq_cap);
        if (pool.has_uncapped_seq(v.dom)) return error.Bail;
    }
    assert(vars[0].dom < pool.nodes.items.len);
}

/// Infers a static finite-domain layout for BTOR2 export via CoreIR without mutating `original`.
pub fn infer_btor_layout(gpa: Allocator, original: *const eval.ModelEnv) Err!RetainedBtorLayout {
    assert(original.frozen);
    const nvars = original.var_count();
    if (nvars == 0 or nvars > 64) return error.Bail;
    var scratch_arena = std.heap.ArenaAllocator.init(gpa);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    var model = core_desugar.desugar_model_opts(
        scratch,
        original,
        .{ .include_type_ok = true },
    ) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.Bail,
    };
    defer model.deinit(scratch);
    var ctx = try ExtCtx.init(scratch, scratch, &model, original.strings, &.{});
    defer ctx.deinit(scratch);
    var pool: DomPool = .{ .gpa = scratch };
    const vars = try scratch.alloc(VarLayoutInfo, nvars);
    @memset(vars, .{});
    try discover_static_domains(ctx, &pool, vars);
    assert(pool.nodes.items.len > 0);
    return retain_btor_layout(gpa, ctx.pool, &pool, vars);
}
