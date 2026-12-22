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
const ir_mask = @import("general_ir_mask.zig");
const MaskAnalyzer = ir_mask.MaskAnalyzer;
const ir_packed = @import("general_ir_packed.zig");
const ir_vm = @import("general_ir_vm.zig");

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
        var c = Compiler.init(gpa, env);
        defer c.deinit();
        return c.compile_model();
    }

    pub fn build_host_exprs(
        gpa: std.mem.Allocator,
        env: *ModelEnv,
        preds: []const eval.Pred,
        allow_nxt: []const bool,
    ) error{OutOfMemory}!CompiledModel {
        assert(env.frozen);
        assert(preds.len == allow_nxt.len);
        var c = Compiler.init(gpa, env);
        defer c.deinit();
        return c.compile_host_exprs(preds, allow_nxt);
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
    entry: u32 = invalid_pc,
    code_len: u32 = 0,
    is_enabled: bool = false,
    is_value: bool = false,
    enabled_plain: bool = false,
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
        var c = Compiler.init(gpa, env);
        defer c.deinit();
        return c.compile_live_atoms(specs);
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
pub fn eval_const_node(env: *ModelEnv, node: NodeId, env_id: u32) error{OutOfMemory}!?ValueId {
    assert(env.frozen);
    assert(node != invalid);
    assert(env_id < env.cells.items.len);
    if (env.any_shadowed_ops != 0) return null;
    const saved_frames = env.frames.items.len;
    const saved_vstack = env.vstack.items.len;
    const mark = env.mark_scratch();
    errdefer env.restore_scratch_env(mark);
    const mi = MaskAnalyzer.analyze(env, node, env_id, false);
    if (mi.oom) return error.OutOfMemory;
    if (!mi.parallel_safe or !mi.closed or mi.read_cur != 0 or mi.read_nxt != 0) {
        env.restore_scratch_env(mark);
        return null;
    }
    var c = Compiler.init(env.gpa, env);
    defer c.deinit();
    c.allow_const_fold = false;
    c.preserve_env_scratch = true;
    const entry = try c.compile_unit_expr(node, env_id, false, false);
    if (entry == invalid_pc) {
        env.restore_scratch_env(mark);
        return null;
    }
    try c.compile_pending_rec_defs();
    env.restore_scratch_env(mark);
    for (c.rec_defs.items) |rd| {
        if (rd.entry == invalid_pc) return null;
    }
    const cm: CompiledModel = .{
        .code = c.code.items,
        .spans = c.spans.items,
        .consts = c.consts.items,
        .def_keys = c.def_keys.items,
        .field_names = c.field_names.items,
        .rec_defs = c.rec_defs.items,
    };
    var vm: VmExec = .{};
    defer vm.deinit(env.gpa);
    const res = try vm.eval_val(&cm, entry, env, &.{}, null);
    assert(env.frames.items.len == saved_frames);
    assert(env.vstack.items.len == saved_vstack);
    if (res == .ok) return res.ok;
    env.pool.err_msg.clearRetainingCapacity();
    return null;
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
    live_jit: ?*const jit_backend.NativeJit = null,
    type_cache: ?*const packed_row.LeafRangeCache = null,
    dense_bits_ptr: usize = 0,
    dense_table_ptr: usize = 0,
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
    pctx: *const PackedExecCtx,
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

pub const VmExec = ir_vm.VmExec;

// ==================================================================== tests

test {
    _ = @import("general_ir_tests_01.zig");
    _ = @import("general_ir_tests_02.zig");
    _ = @import("general_ir_tests_03.zig");
    _ = @import("general_ir_tests_04.zig");
}
