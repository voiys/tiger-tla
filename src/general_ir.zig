//! Immutable resolved slot-bytecode IR, static read/write mask analyzer, action guard index,
//! and stack-allocated VM for General-Tier Mode A (100% TLC-exact) execution.
//!
//! Built once iteratively at `eval.ModelEnv.freeze()` and shared read-only thereafter. Any AST
//! construct outside the certified pure fast path (`CHOOSE`, `ENABLED`, higher-order ops,
//! recursive defs, lazy functions, shadowed ops, impure ops) falls back cleanly to
//! `eval.ModelEnv` with zero double side effects.
//!
//! Zero runtime recursion: both compilation and static analysis use explicit bounded worklists.
const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const build_options = @import("build_options");
const builtin = @import("builtin");
const core_desugar = @import("core_desugar.zig");
const core_desugar_ana = @import("core_desugar_ana.zig");
const core_ir_const = @import("core_ir_const.zig");
const NodeId = ast.NodeId;
const intern = @import("intern.zig");
const StrId = intern.StrId;
const invalid = intern.invalid_id;
const value = @import("value.zig");
const ValueId = value.ValueId;
const ValuePool = value.ValuePool;
const none = value.none;
const eval = @import("eval.zig");
const ModelEnv = eval.ModelEnv;
const packed_row = @import("packed_row.zig");
const jit_backend = if (builtin.target.cpu.arch == .aarch64)
    @import("jit_a64.zig")
else
    @import("jit_x64.zig");
const ir_common = @import("general_ir_common.zig");
const ir_types = @import("general_ir_types.zig");
const free_slice_fields = ir_common.free_slice_fields;
const ir_comp = @import("general_ir_comp.zig");
const Compiler = ir_comp.Compiler;
const ir_packed = @import("general_ir_packed.zig");
const ir_shared_memo = @import("general_ir_shared_memo.zig");
const ir_vm = @import("general_ir_vm.zig");

pub const SharedImpMemo = ir_shared_memo.SharedImpMemo;

pub const invalid_pc = ir_types.invalid_pc;
pub const invalid_u16 = ir_types.invalid_u16;

pub const max_vm_stack: usize = 512;
pub const max_vm_thunks: usize = 64;
pub const max_vm_loops: usize = 32;
pub const max_vm_steps: u64 = 500_000_000;
pub const max_mask_vars: u32 = 64;

pub const Op = ir_types.Op;
pub const Inst = ir_types.Inst;
pub const ClauseKind = ir_types.ClauseKind;
pub const CompiledInvClause = ir_types.CompiledInvClause;
pub const CompiledPred = ir_types.CompiledPred;
pub const DispatchOp = ir_types.DispatchOp;
pub const CompiledAction = ir_types.CompiledAction;
pub const PowersetProj = ir_types.PowersetProj;
pub const PowersetFilter = ir_types.PowersetFilter;
pub const DefKind = ir_types.DefKind;
pub const CompiledDef = ir_types.CompiledDef;
pub const DeadRange = ir_types.DeadRange;

pub const CompiledModel = struct {
    code: []const Inst = &.{},
    spans: []const NodeId = &.{},
    consts: []const ValueId = &.{},
    def_keys: []const u64 = &.{},
    field_names: []const StrId = &.{},
    histories: []const @import("general_ir_comp_history.zig").Plan = &.{},
    invariants: []const CompiledPred = &.{},
    constraints: []const CompiledPred = &.{},
    action_constraints: []const CompiledPred = &.{},
    implied_actions: []const CompiledPred = &.{},
    view: ?CompiledPred = null,
    actions: []const CompiledAction = &.{},
    inv_clauses: []const CompiledInvClause = &.{},
    range_sets: []const ValueId = &.{},
    range_var_masks: [packed_row.max_range_caches]u64 = @splat(0),
    rec_defs: []const CompiledDef = &.{},
    ps_filters: []const PowersetFilter = &.{},
    dead_ranges: []const DeadRange = &.{},
    var_read_inv_mask: [64]u64 = @splat(0),
    var_subset_univ: [max_mask_vars]ValueId = @splat(none),
    inv_always_check_mask: u64 = 0,
    parallel_safe: bool = false,
    jit: jit_backend.NativeJit = .empty,
    jit_tried: bool = false,

    pub const empty: CompiledModel = .{};

    pub const PerfSummary = struct {
        ir_actions_compiled: u32 = 0,
        ir_actions_total: u32 = 0,
        ir_guards_compiled: u32 = 0,
        ir_preds_compiled: u32 = 0,
        ir_preds_total: u32 = 0,
        ir_view_compiled: bool = false,
        packed_jit_active: bool = false,
        parallel_safe: bool = false,
    };

    /// Deterministic compilation coverage summary (zero runtime cost; called once on teardown).
    pub fn perf_summary(self: *const CompiledModel) PerfSummary {
        assert(self.code.len == self.spans.len);
        var out: PerfSummary = .{
            .ir_actions_total = @intCast(self.actions.len),
            .ir_view_compiled = if (self.view) |v| v.entry != invalid_pc else false,
            .packed_jit_active = self.jit.buf.code_ptr != null,
            .parallel_safe = self.parallel_safe,
        };
        for (self.actions) |a| {
            if (a.fast_body_entry != invalid_pc) out.ir_actions_compiled += 1;
            if (a.guard_entry != invalid_pc) out.ir_guards_compiled += 1;
        }
        const pred_lists = [_][]const CompiledPred{
            self.invariants,
            self.constraints,
            self.action_constraints,
            self.implied_actions,
        };
        for (pred_lists) |list| {
            out.ir_preds_total += @intCast(list.len);
            for (list) |p| {
                if (p.entry != invalid_pc) out.ir_preds_compiled += 1;
            }
        }
        assert(out.ir_actions_compiled <= out.ir_actions_total);
        assert(out.ir_preds_compiled <= out.ir_preds_total);
        return out;
    }

    pub fn deinit(self: *CompiledModel, gpa: std.mem.Allocator) void {
        assert(self.code.len == self.spans.len);
        assert(self.var_read_inv_mask.len == 64);
        free_slice_fields(self, gpa);
        self.jit.deinit(gpa);
        self.* = .empty;
    }

    pub fn build(gpa: std.mem.Allocator, env: *ModelEnv) error{OutOfMemory}!CompiledModel {
        assert(env.frozen);
        assert(env.pool.consistent());
        var origins: std.ArrayList(core_desugar_ana.AstOrigin) = .empty;
        defer origins.deinit(gpa);
        var cm = core_desugar.desugar_model_opts(gpa, env, .{ .origins = &origins }) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                else => try empty_model_for_env(gpa, env),
            };
        };
        defer cm.deinit(gpa);
        const iso_pool = core_ir_const.init_const_pool(gpa, env.strings) catch |err| {
            return if (err == error.OutOfMemory)
                error.OutOfMemory
            else
                try empty_model_for_env(gpa, env);
        };
        defer core_ir_const.destroy_const_pool(gpa, iso_pool);
        var c = Compiler.init(gpa, &cm, iso_pool, env.strings);
        c.origins = origins.items;
        defer c.deinit();
        var out = try c.compile_model();
        errdefer out.deinit(gpa);
        copy_compiled_values(gpa, &env.pool, iso_pool, &out) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.CopyFailed => blk: {
                out.deinit(gpa);
                break :blk try empty_model_for_env(gpa, env);
            },
        };
        attach_source_nodes(env, &out);
        return out;
    }

    pub fn build_host_exprs(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        preds: []const eval.Pred,
        allow_nxt: []const bool,
    ) error{OutOfMemory}!CompiledModel {
        assert(env.frozen);
        assert(preds.len == allow_nxt.len);
        if (preds.len == 0) return .empty;
        const extras = try gpa.alloc(core_desugar.ExtraExpr, preds.len);
        defer gpa.free(extras);
        for (preds, extras) |p, *dst| {
            dst.* = .{ .node = p.node, .env = p.env, .kind = .invariant, .name = p.name };
        }
        var origins: std.ArrayList(core_desugar_ana.AstOrigin) = .empty;
        defer origins.deinit(gpa);
        var cm = core_desugar.desugar_model_opts(
            gpa,
            env,
            .{ .extra = extras, .origins = &origins },
        ) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            else => .empty,
        };
        defer cm.deinit(gpa);
        const iso_pool = core_ir_const.init_const_pool(gpa, env.strings) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else .empty;
        };
        defer core_ir_const.destroy_const_pool(gpa, iso_pool);
        var c = Compiler.init(gpa, &cm, iso_pool, env.strings);
        c.origins = origins.items;
        defer c.deinit();
        var out = try c.compile_host_exprs(allow_nxt);
        errdefer out.deinit(gpa);
        copy_compiled_values(gpa, &env.pool, iso_pool, &out) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.CopyFailed => blk: {
                out.deinit(gpa);
                break :blk .empty;
            },
        };
        if (out.invariants.len == preds.len) {
            const invs: []CompiledPred = @constCast(out.invariants);
            for (invs, preds) |*cp, p| cp.source_node = p.node;
        }
        return out;
    }

    pub fn ensure_jit(
        self: *CompiledModel,
        gpa: std.mem.Allocator,
        pool: *const ValuePool,
    ) error{OutOfMemory}!void {
        assert(self.code.len == self.spans.len);
        assert(pool.empty_set != none);
        if (comptime !build_options.enable_jit) return;
        if (self.jit_tried or self.jit.buf.code_ptr != null) return;
        self.jit_tried = true;
        self.jit = try jit_backend.NativeJit.build_model(gpa, self, pool);
    }
};

/// Metadata for a specialized bitset loop. When `mask_off != invalid_u16`,
/// `bitset_masks[mask_off..][0..cnt]` holds a sound static bitmask of universe
/// elements that can satisfy leading constant field-equality guards.
pub const BitsetLoopDesc = struct {
    vi: u16,
    mask_off: u16 = invalid_u16,
    is_nxt: bool = false,
};

/// One leaf slot membership check inside a compiled packed type-membership descriptor.
pub const PackedTypeSlot = struct {
    rel_slot: u16,
    set_idx: u16,
};

/// Schema-specialized descriptor for `v \in S` (`index_depth = 0`) or `v[k] \in S` (`1`).
pub const PackedTypeCheck = struct {
    var_idx: u16,
    index_depth: u8 = 0,
    child_stride: u16 = 0,
    slot_start: u32 = 0,
    slot_len: u16 = 0,
};

/// One slot (and optional bitset word mask) read by an implied action predicate.
pub const ImpProjItem = struct {
    slot: u16,
    is_raw: bool,
    word_mask: packed_row.LeafId,
};

/// Projection descriptor of all state slots/bits observable by a compiled implied action.
pub const ImpProjMask = struct {
    active: bool = false,
    item_start: u16 = 0,
    item_len: u16 = 0,
};

pub const PackedCode = ir_packed.PackedCode;

pub const LiveAtomKind = enum(u8) { state_pred, action_pred, enabled, value_expr, skip };

pub const LiveAtomSpec = struct {
    kind: LiveAtomKind,
    node: NodeId,
    env: u32,
};

pub const LiveAtomPlan = struct {
    /// Closed source projection after cancelling independent identity assignments.
    read_cur_mask: u64 = 0,
    generator_closed: bool = false,
    entry: u32 = invalid_pc,
    code_len: u32 = 0,
    is_enabled: bool = false,
    is_value: bool = false,
    enabled_plain: bool = false,
    may_error: bool = true,
    changed_vars: [max_mask_vars]u8 = undefined,
    changed_len: u8 = 0,
};

/// Compiled bytecode table for temporal/liveness atoms (state preds, action preds, ENABLED).
pub const LiveCompiled = struct {
    model: CompiledModel = .empty,
    atoms: []LiveAtomPlan = &.{},
    packed_jit: jit_backend.NativeJit = .empty,
    packed_schema_hash: u64 = 0,
    jit_tried: bool = false,

    pub const empty: LiveCompiled = .{};

    pub fn build(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        specs: []const LiveAtomSpec,
    ) error{OutOfMemory}!LiveCompiled {
        assert(env.frozen);
        assert(env.pool.consistent());
        if (specs.len == 0 or env.any_shadowed_ops != 0) return .empty;
        const inv_n = env.invariants.items.len;
        const extras = try gpa.alloc(core_desugar.ExtraExpr, specs.len + inv_n);
        defer gpa.free(extras);
        const kinds = try gpa.alloc(LiveAtomKind, specs.len);
        defer gpa.free(kinds);
        const orig_idx = try gpa.alloc(usize, specs.len);
        defer gpa.free(orig_idx);
        var valid_n: usize = 0;
        for (specs, 0..) |sp, i| {
            if (sp.kind == .skip or sp.node == invalid or sp.env >= env.cells.items.len) continue;
            extras[valid_n] = .{ .node = sp.node, .env = sp.env, .kind = .live_prop };
            kinds[valid_n] = sp.kind;
            orig_idx[valid_n] = i;
            valid_n += 1;
        }
        var total_extra = valid_n;
        for (env.invariants.items) |inv| {
            if (inv.node == invalid or inv.env >= env.cells.items.len) continue;
            extras[total_extra] = .{ .node = inv.node, .env = inv.env, .kind = .invariant };
            total_extra += 1;
        }
        const plans = try gpa.alloc(LiveAtomPlan, specs.len);
        errdefer gpa.free(plans);
        @memset(plans, .{});
        for (specs, plans) |sp, *p| {
            if (sp.kind == .skip) p.may_error = false;
        }
        if (valid_n == 0) return .{ .model = .empty, .atoms = plans };
        var origins: std.ArrayList(core_desugar_ana.AstOrigin) = .empty;
        defer origins.deinit(gpa);
        var cm = core_desugar.desugar_model_opts(
            gpa,
            env,
            .{ .extra = extras[0..total_extra], .origins = &origins },
        ) catch |err| return if (err == error.OutOfMemory)
            error.OutOfMemory
        else
            .{ .model = .empty, .atoms = plans };
        defer cm.deinit(gpa);
        const iso_pool = core_ir_const.init_const_pool(gpa, env.strings) catch |err|
            return if (err == error.OutOfMemory)
                error.OutOfMemory
            else
                .{ .model = .empty, .atoms = plans };
        defer core_ir_const.destroy_const_pool(gpa, iso_pool);
        var c = Compiler.init(gpa, &cm, iso_pool, env.strings);
        c.origins = origins.items;
        defer c.deinit();
        var res = try c.compile_live_atoms(kinds[0..valid_n]);
        errdefer res.model.deinit(gpa);
        defer gpa.free(res.atoms);
        copy_compiled_values(gpa, &env.pool, iso_pool, &res.model) catch |err| return switch (err) {
            error.OutOfMemory => error.OutOfMemory,
            error.CopyFailed => blk: {
                res.model.deinit(gpa);
                break :blk .{ .model = .empty, .atoms = plans };
            },
        };
        for (res.atoms, 0..) |p, k| plans[orig_idx[k]] = p;
        return .{ .model = res.model, .atoms = plans };
    }

    pub fn invalidate_packed(self: *LiveCompiled, gpa: std.mem.Allocator) void {
        assert(self.model.code.len == self.model.spans.len);
        self.packed_jit.deinit(gpa);
        self.packed_schema_hash = 0;
        self.jit_tried = false;
    }

    pub fn ensure_jit(
        self: *LiveCompiled,
        gpa: std.mem.Allocator,
        pool: *const ValuePool,
        schema: ?*const packed_row.PackedSchema,
    ) error{OutOfMemory}!void {
        assert(self.model.code.len == self.model.spans.len);
        assert(pool.empty_set != none);
        if (comptime !build_options.enable_jit) return;
        if (self.model.code.len == 0 or self.atoms.len == 0) return;
        const want_hash: u64 = if (schema) |sc| sc.layout_hash() else 0;
        if (self.packed_schema_hash != 0 and want_hash != self.packed_schema_hash) {
            self.invalidate_packed(gpa);
        }
        if (self.jit_tried and (want_hash == 0 or want_hash == self.packed_schema_hash)) return;
        if (!self.model.jit_tried) {
            self.model.jit_tried = true;
            self.model.jit = try jit_backend.NativeJit.build_live(
                gpa,
                &self.model,
                self.atoms,
                pool,
                null,
            );
        }
        if (want_hash != 0 and self.packed_schema_hash != want_hash) {
            self.packed_jit.deinit(gpa);
            self.packed_schema_hash = want_hash;
            self.packed_jit = try jit_backend.NativeJit.build_live(
                gpa,
                &self.model,
                self.atoms,
                pool,
                schema.?,
            );
        }
        self.jit_tried = true;
    }

    pub fn deinit(self: *LiveCompiled, gpa: std.mem.Allocator) void {
        assert(self.model.code.len == self.model.spans.len);
        assert(self.atoms.len <= std.math.maxInt(u32));
        self.packed_jit.deinit(gpa);
        if (self.atoms.len > 0) gpa.free(self.atoms);
        self.model.deinit(gpa);
        self.* = .empty;
    }
};

/// Compiles and evaluates a level-0 constant AST node (e.g., a heavy constant `set_filter` or
/// `set_map` definition during `Init`) in the bytecode VM without touching `env`'s active
/// evaluator stacks or resetting scratch. Returns `null` to fall back to `ModelEnv`.
fn copy_one_val(
    gpa: std.mem.Allocator,
    dst: *ValuePool,
    src: *const ValuePool,
    map: *std.AutoHashMapUnmanaged(ValueId, ValueId),
    v: ValueId,
) error{ OutOfMemory, CopyFailed }!ValueId {
    if (v == none) return none;
    if (map.get(v)) |cached| return cached;
    const saved_err = dst.err_msg.items.len;
    const copied = core_ir_const.copy_value_into(gpa, dst, src, v) catch |err| {
        dst.restore_err_len(saved_err);
        return if (err == error.OutOfMemory) error.OutOfMemory else error.CopyFailed;
    };
    const norm = if (src.is_sorted_set(v)) blk: {
        break :blk dst.elems(copied) catch |err| {
            dst.restore_err_len(saved_err);
            return if (err == error.OutOfMemory) error.OutOfMemory else error.CopyFailed;
        };
    } else copied;
    const prom = dst.promote_preserve_derived(norm) catch |err| {
        dst.restore_err_len(saved_err);
        return if (err == error.OutOfMemory) error.OutOfMemory else error.CopyFailed;
    };
    if (dst.is_set(prom)) {
        dst.ensure(.prep, prom) catch |err| {
            dst.restore_err_len(saved_err);
            return if (err == error.OutOfMemory) error.OutOfMemory else error.CopyFailed;
        };
    }
    try map.put(gpa, v, prom);
    return prom;
}

fn copy_compiled_values(
    gpa: std.mem.Allocator,
    dst: *ValuePool,
    src: *const ValuePool,
    m: *CompiledModel,
) error{ OutOfMemory, CopyFailed }!void {
    assert(dst.consistent());
    assert(src.consistent());
    var map: std.AutoHashMapUnmanaged(ValueId, ValueId) = .empty;
    defer map.deinit(gpa);
    const consts: []ValueId = @constCast(m.consts);
    for (consts) |*cv| cv.* = try copy_one_val(gpa, dst, src, &map, cv.*);
    const rsets: []ValueId = @constCast(m.range_sets);
    for (rsets) |*rv| rv.* = try copy_one_val(gpa, dst, src, &map, rv.*);
    for (&m.var_subset_univ) |*uv| uv.* = try copy_one_val(gpa, dst, src, &map, uv.*);
    const clauses: []CompiledInvClause = @constCast(m.inv_clauses);
    for (clauses) |*cl| {
        cl.dom1 = try copy_one_val(gpa, dst, src, &map, cl.dom1);
        cl.dom2 = try copy_one_val(gpa, dst, src, &map, cl.dom2);
        cl.range_set = try copy_one_val(gpa, dst, src, &map, cl.range_set);
    }
    const acts: []CompiledAction = @constCast(m.actions);
    for (acts) |*a| {
        a.index_key = try copy_one_val(gpa, dst, src, &map, a.index_key);
        a.index_key2 = try copy_one_val(gpa, dst, src, &map, a.index_key2);
        a.index_val = try copy_one_val(gpa, dst, src, &map, a.index_val);
        a.index_head_val = try copy_one_val(gpa, dst, src, &map, a.index_head_val);
    }
    const pfs: []PowersetFilter = @constCast(m.ps_filters);
    for (pfs) |*pf| {
        for (pf.univ_elems[0..pf.univ_len]) |*ue| {
            ue.* = try copy_one_val(gpa, dst, src, &map, ue.*);
        }
    }
}

fn empty_model_for_env(
    gpa: std.mem.Allocator,
    env: *const ModelEnv,
) error{OutOfMemory}!CompiledModel {
    const invs = try gpa.alloc(CompiledPred, env.invariants.items.len);
    errdefer gpa.free(invs);
    @memset(invs, .{});
    const cons = try gpa.alloc(CompiledPred, env.constraints.items.len);
    errdefer gpa.free(cons);
    @memset(cons, .{});
    const acons = try gpa.alloc(CompiledPred, env.action_constraints.items.len);
    errdefer gpa.free(acons);
    @memset(acons, .{});
    const imps = try gpa.alloc(CompiledPred, env.implied_actions.items.len);
    errdefer gpa.free(imps);
    @memset(imps, .{});
    const acts = try gpa.alloc(CompiledAction, env.actions.items.len);
    errdefer gpa.free(acts);
    for (acts, 0..) |*a, i| a.* = .{ .action_id = @intCast(i) };
    var out: CompiledModel = .{
        .invariants = invs,
        .constraints = cons,
        .action_constraints = acons,
        .implied_actions = imps,
        .actions = acts,
        .view = if (env.view != null) .{} else null,
        .parallel_safe = false,
    };
    attach_source_nodes(env, &out);
    return out;
}

fn attach_source_nodes(env: *const ModelEnv, m: *CompiledModel) void {
    const invs: []CompiledPred = @constCast(m.invariants);
    for (invs, env.invariants.items) |*cp, p| cp.source_node = p.node;
    const cons: []CompiledPred = @constCast(m.constraints);
    for (cons, env.constraints.items) |*cp, p| cp.source_node = p.node;
    const acons: []CompiledPred = @constCast(m.action_constraints);
    for (acons, env.action_constraints.items) |*cp, p| cp.source_node = p.node;
    const imps: []CompiledPred = @constCast(m.implied_actions);
    for (imps, env.implied_actions.items) |*cp, p| cp.source_node = p.node;
    if (m.view) |*v| {
        if (env.view) |ev| v.source_node = ev.node;
    }
}

pub fn eval_const_node(env: *ModelEnv, node: NodeId, env_id: u32) error{OutOfMemory}!?ValueId {
    assert(env.frozen);
    assert(node != invalid);
    assert(env_id < env.cells.items.len);
    if (env.any_shadowed_ops != 0) return null;
    const extras = [_]core_desugar.ExtraExpr{.{ .node = node, .env = env_id, .kind = .invariant }};
    var cm = core_desugar.desugar_exprs(env.gpa, env, &extras) catch |err| return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        else => null,
    };
    defer cm.deinit(env.gpa);
    if (cm.groups.len != 1) return null;
    const g = cm.groups[0];
    if (g.impure or !g.closed or g.read_cur != 0 or g.read_nxt != 0) return null;
    const iso_pool = core_ir_const.init_const_pool(env.gpa, env.strings) catch |err| {
        return if (err == error.OutOfMemory) error.OutOfMemory else null;
    };
    defer core_ir_const.destroy_const_pool(env.gpa, iso_pool);
    var c = Compiler.init(env.gpa, &cm, iso_pool, env.strings);
    defer c.deinit();
    c.allow_const_fold = false;
    const entry = try c.compile_unit_expr(g.root, false, false);
    if (entry == invalid_pc) return null;
    try c.compile_pending_rec_defs();
    for (c.rec_defs.items) |rd| {
        if (rd.entry == invalid_pc) return null;
    }
    var model: CompiledModel = .{
        .code = c.code.items,
        .spans = c.spans.items,
        .consts = c.consts.items,
        .def_keys = c.def_keys.items,
        .field_names = c.field_names.items,
        .rec_defs = c.rec_defs.items,
        .ps_filters = c.ps_filters.items,
        .dead_ranges = c.dead_ranges.items,
    };
    var map: std.AutoHashMapUnmanaged(ValueId, ValueId) = .empty;
    defer map.deinit(env.gpa);
    const consts_copy = try env.gpa.alloc(ValueId, model.consts.len);
    defer env.gpa.free(consts_copy);
    for (model.consts, consts_copy) |cv, *dst| {
        const cp = copy_one_val(env.gpa, &env.pool, iso_pool, &map, cv) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.CopyFailed => null,
            };
        };
        dst.* = cp;
    }
    model.consts = consts_copy;
    var vm: VmExec = .{};
    defer vm.deinit(env.gpa);
    return switch (try vm.eval_val(&model, entry, env, &.{}, null)) {
        .ok => |v| v,
        .fallback, .eval_failed => blk: {
            env.pool.err_msg.clearRetainingCapacity();
            break :blk null;
        },
    };
}

// ==================================================================== stack-allocated VM

pub const EvalBoolResult = union(enum) { ok: bool, fallback, eval_failed };
pub const EvalValResult = union(enum) { ok: ValueId, fallback, eval_failed };
pub const ActionResult = enum(u8) { done, fallback, eval_failed };

pub const LoopFrame = struct {
    is_intv: bool,
    is_bitset: bool = false,
    is_pair: bool = false,
    is_seq: bool = false,
    is_seq_rev: bool = false,
    is_fcn_dom: bool = false,
    is_rec_dom: bool = false,
    is_forall: bool,
    slot: u16,
    arity: u8 = 0,
    sort_phase: u8 = 0,
    cur_i: i64 = 0,
    hi_i: i64 = 0,
    set_c: ValueId = none,
    idx: u32 = 0,
    len: u32 = 0,
    sort_j: u32 = 0,
    sort_base: u32 = 0,
};

pub const CpKind = enum(u8) {
    disj,
    iter_set,
    iter_intv,
    iter_bitset,
    iter_powerset,
    iter_fcn_dom,
    iter_rec_dom,
    assign_set,
    assign_intv,
};

pub const ChoicePoint = struct {
    kind: CpKind,
    alt_pc: u32,
    trail_len: u32,
    sp: u16,
    lp: u16,
    ep: u16,
    bp: u16,
    tp: u16 = 0,
    slot_or_var: u16 = 0,
    arity: u8 = 0,
    set_c: ValueId = none,
    idx: u32 = 0,
    len: u32 = 0,
    cur_i: i64 = 0,
    hi_i: i64 = 0,
};

pub const RunOutcome = union(enum) {
    val: ValueId,
    bool_v: bool,
    action_done,
    fallback,
    eval_failed,
};

pub const PackedExecCtx = struct {
    schema: *const packed_row.PackedSchema,
    leaves: *const packed_row.PackedLeafPool,
    wbuf: ?*const packed_row.WorkerLeafBuf = null,
    interner: ?packed_row.LeafInterner = null,
    op_cache: ?*packed_row.WorkerOpCache = null,
    cur_slots: []const packed_row.LeafId = &.{},
    nxt_slots: ?[]const packed_row.LeafId = null,
    out_packed_rows: ?*std.ArrayList(packed_row.LeafId) = null,
    out_packed_gpa: ?std.mem.Allocator = null,
    code: ?[]const Inst = null,
    spans: ?[]const NodeId = null,
    rec_entries: []const u32 = &.{},
    bitset_descs: []const BitsetLoopDesc = &.{},
    bitset_masks: []const packed_row.LeafId = &.{},
    pcode: ?*const PackedCode = null,
    shared_imp_memo: ?*const SharedImpMemo = null,
    live_jit: ?*const jit_backend.NativeJit = null,
    type_cache: ?*const packed_row.LeafRangeCache = null,
    dense_bits_ptr: usize = 0,
    dense_table_ptr: usize = 0,
    state_fp_slots_ptr: usize = 0,
    state_fp_len: u8 = 0,
    state_fp_masks: [4]u64 = @splat(0),
    state_fp_vals: [4]value.Fp128 = undefined,
    parent_invariant_verified: bool = false,
    // Owned by this one successor's invariant context. Both slot slices are immutable.
    append_slot: u16 = invalid_u16,
    shape_mismatch: bool = false,
    mismatch_var_mask: u64 = 0,

    pub inline fn leaf_val(self: *const PackedExecCtx, slot: packed_row.LeafId) ValueId {
        assert(self.schema.active);
        assert(self.schema.n_vars > 0);
        return packed_row.WorkerLeafBuf.val_of(self.leaves, self.wbuf, slot);
    }

    pub inline fn mat_node(
        self: *const PackedExecCtx,
        pool: *ValuePool,
        node: u16,
        slots: []const packed_row.LeafId,
    ) value.Error!ValueId {
        assert(self.schema.active);
        assert(node < self.schema.nodes.len);
        return packed_row.materialize_node(self.schema, self.leaves, self.wbuf, pool, node, slots);
    }

    pub inline fn pack_slot(
        self: *const PackedExecCtx,
        pool: *ValuePool,
        node: u16,
        val: ValueId,
        dst: []packed_row.LeafId,
    ) packed_row.PackError!void {
        assert(self.schema.active);
        assert(self.interner != null);
        assert(node < self.schema.nodes.len);
        return packed_row.pack_node(self.schema, self.interner.?, pool, node, val, dst);
    }
};

pub const TypeCheckOutcome = enum(u8) { hold, violated, fallback, eval_failed };

/// Checks all leaf slots in `tc_slots` from `base_slot`; skips slots unchanged from `s_slots`.
pub fn eval_packed_type_slots(
    pctx: *PackedExecCtx,
    pool: *ValuePool,
    base_slot: u16,
    tc_slots: []const PackedTypeSlot,
    s_slots: ?[]const packed_row.LeafId,
) error{OutOfMemory}!TypeCheckOutcome {
    const pc = pctx.pcode orelse return .fallback;
    assert(pctx.schema.active);
    assert(base_slot <= pctx.cur_slots.len);
    for (tc_slots) |ts| {
        const si: usize = base_slot + ts.rel_slot;
        const lid = pctx.cur_slots[si];
        if (s_slots) |ss| if (lid == ss[si]) continue;
        if (pctx.type_cache) |tc| {
            switch (tc.query(ts.set_idx, lid)) {
                packed_row.LeafRangeCache.is_member => continue,
                packed_row.LeafRangeCache.not_member => return .violated,
                else => {},
            }
        }
        const lvid = pctx.leaf_val(lid);
        const set_vid = pc.type_sets[ts.set_idx];
        if (pctx.parent_invariant_verified and s_slots != null and
            pool.get(set_vid).tag == .seq_set)
        {
            const parent = pctx.leaf_val(s_slots.?[si]);
            if (verified_sequence_extension(pool, parent, lvid, set_vid)) |ok| {
                if (!ok) return .violated;
                const len = pool.get(lvid).n;
                if (len <= value.tlc_int_max and len == pool.get(parent).n + 1) {
                    pctx.append_slot = @intCast(si);
                }
                continue;
            }
        }
        const m = packed_row.fast_set_mem(pool, lvid, set_vid) catch |err|
            if (err == error.OutOfMemory) return error.OutOfMemory else return .eval_failed;
        if (m) |ok| {
            if (!ok) return .violated;
        } else {
            return .fallback;
        }
    }
    return .hold;
}

const sequence = @import("general_ir_sequence.zig");
pub const appended_element = sequence.appended_element;
const verified_sequence_extension = sequence.verified_sequence_extension;

pub const VmExec = ir_vm.VmExec;

// ==================================================================== tests

test {
    _ = ir_shared_memo;
    _ = @import("general_ir_tests_01.zig");
    _ = @import("general_ir_tests_02.zig");
    _ = @import("general_ir_tests_03.zig");
    _ = @import("general_ir_tests_04.zig");
}
